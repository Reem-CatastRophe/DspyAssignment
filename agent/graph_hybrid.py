from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json
import re

import dspy
from langgraph.graph import StateGraph, END

from agent.dspy_signatures import (
    build_router_module,
    build_sql_generator_module,
    build_doc_qa_module,
    build_answer_formatter_module,
)
from agent.rag.retrieval import TfidfRetriever
from agent.tools.sqlite_tool import SQLiteTool


@dataclass
class AgentState:
    """Shared state that flows between LangGraph nodes."""

    question: str
    format_hint: str
    route: Optional[str] = None
    docs: List[Dict[str, Any]] = field(default_factory=list)
    sql: Optional[str] = None
    sql_result: Optional[Dict[str, Any]] = None
    answer: Optional[str] = None
    citations: List[str] = field(default_factory=list)
    attempts: int = 0
    error: Optional[str] = None


class HybridRetailAgent:
    """Retail Analytics Copilot that mixes RAG over docs and SQL over Northwind."""

    def __init__(
        self,
        db_path: str = "data/northwind.sqlite",
        docs_path: str = "docs",
        # litellm expects provider in the model name, e.g. "ollama/phi3:mini"
        model: str = "ollama/phi3:mini",
    ):
        # DSPy + LLM plumbing
        lm = dspy.LM(model)
        dspy.settings.configure(lm=lm)

        self.router = build_router_module(lm)
        self.sql_gen = build_sql_generator_module(lm)
        self.doc_qa = build_doc_qa_module(lm)
        self.answer_formatter = build_answer_formatter_module(lm)

        # Tools
        self.retriever = TfidfRetriever(docs_path=docs_path)
        self.sqlite = SQLiteTool(db_path=db_path)
        self.schema_markdown = self.sqlite.get_schema_markdown()

        # Build LangGraph
        self.graph = self._build_graph()
        self.app = self.graph.compile()

    # ---- LangGraph node functions ----
    # Helper to ensure state is always a dict (LangGraph may pass dataclass instances)
    def _state_to_dict(self, state: Any) -> Dict[str, Any]:
        """Convert state to dict if it's a dataclass instance, otherwise return as-is."""
        # If it's already a dict, return as-is
        if isinstance(state, dict):
            return state
        
        # Try to use .get() method - if it works, it's dict-like enough
        try:
            _ = state.get("question")
            return state
        except (AttributeError, TypeError):
            pass
        
        # If it's an AgentState dataclass instance or has AgentState-like attributes, convert to dict
        try:
            return {
                "question": getattr(state, 'question', ''),
                "format_hint": getattr(state, 'format_hint', 'str'),
                "route": getattr(state, 'route', None),
                "docs": getattr(state, 'docs', []),
                "sql": getattr(state, 'sql', None),
                "sql_result": getattr(state, 'sql_result', None),
                "answer": getattr(state, 'answer', None),
                "citations": getattr(state, 'citations', []),
                "attempts": getattr(state, 'attempts', 0),
                "error": getattr(state, 'error', None),
            }
        except Exception:
            pass
        
        # Last resort: try to convert via __dict__
        if hasattr(state, '__dict__'):
            return state.__dict__
        
        # If all else fails, return as-is (shouldn't happen)
        return state

    def _route_node(self, state: Any) -> Dict[str, Any]:
        state = self._state_to_dict(state)
        if state.get("route"):
            return state
        route = self.router(question=state["question"])
        state["route"] = route
        return state

    def _retrieve_node(self, state: Any) -> Dict[str, Any]:
        state = self._state_to_dict(state)
        # Only retrieve if we plan to touch docs
        if state.get("route") in {"rag", "hybrid"}:
            results = self.retriever.retrieve(state["question"], k=4)
            state["docs"] = [
                {"text": chunk.text, "score": score, "citation": chunk.citation_id}
                for chunk, score in results
            ]
            citations = state.get("citations", [])
            citations.extend([d["citation"] for d in state["docs"]])
            state["citations"] = citations
        return state

    def _sql_gen_node(self, state: Any) -> Dict[str, Any]:
        state = self._state_to_dict(state)
        if state.get("route") in {"sql", "hybrid"}:
            sql = self.sql_gen(question=state["question"], schema=self.schema_markdown)
            state["sql"] = sql
        return state

    def _sql_run_node(self, state: Any) -> Dict[str, Any]:
        state = self._state_to_dict(state)
        if not state.get("sql"):
            return state
        result = self.sqlite.run_sql(state["sql"])
        state["sql_result"] = {
            "rows": result.rows,
            "columns": result.columns,
            "sql": result.sql,
            "error": result.error,
        }
        if result.error:
            state["error"] = result.error
        else:
            citations = state.get("citations", [])
            citations.append("table: " + ", ".join(result.columns or ["<unknown>"]))
            state["citations"] = citations
        return state

    def _answer_node(self, state: Any) -> Dict[str, Any]:
        state = self._state_to_dict(state)
        # Combine doc snippets into one blob
        doc_texts = [d["text"] for d in state.get("docs", [])]
        sql_snippet = ""
        sql_result = state.get("sql_result")
        format_hint = state.get("format_hint", "str")
        
        if sql_result:
            rows = sql_result.get('rows', [])
            columns = sql_result.get('columns', [])
            # Format rows nicely for the LLM, especially for list formats
            if rows:
                # For list formats, format each row as a dictionary structure
                if format_hint.startswith("list["):
                    rows_str = ""
                    for i, row in enumerate(rows[:10], 1):
                        row_dict = dict(zip(columns, row))
                        rows_str += f"Row {i}: {row_dict}\n"
                    if len(rows) > 10:
                        rows_str += f"... ({len(rows) - 10} more rows)"
                else:
                    # For other formats, use simple string representation
                    rows_str = "\n".join([str(row) for row in rows[:10]])
                    if len(rows) > 10:
                        rows_str += f"\n... ({len(rows) - 10} more rows)"
            else:
                rows_str = "No rows returned"
            sql_snippet = f"SQL: {sql_result.get('sql')}\nColumns: {columns}\nRows:\n{rows_str}"
        raw = f"Docs:\n{chr(10).join(doc_texts) if doc_texts else 'No docs'}\n\n{sql_snippet if sql_snippet else 'No SQL results'}"
        
        # Build context with format instructions
        format_examples = {
            "int": "return just the number, e.g. '14'",
            "float": "return decimal, e.g. '1234.56'",
            "str": "return the text",
        }
        
        # Add specific examples for complex formats
        format_instruction = format_examples.get(format_hint, "")
        if not format_instruction:
            if format_hint.startswith("list["):
                # Extract field names from format hint like "list[{product:str, revenue:float}]"
                match = re.search(r'list\[{([^}]+)}\]', format_hint)
                if match:
                    fields = match.group(1)
                    format_instruction = f"return valid JSON array where each element is an object with the fields: {fields}. Example: [{{\"product\": \"Name\", \"revenue\": 1234.56}}, {{\"product\": \"Name2\", \"revenue\": 7890.12}}]"
                else:
                    format_instruction = "return valid JSON array, e.g. [{\"key\": \"value\"}, {\"key2\": \"value2\"}]"
            elif format_hint.startswith("{") and format_hint.endswith("}"):
                format_instruction = f"return valid JSON object matching the format: {format_hint}. Example: {{\"key\": \"value\", \"key2\": 123}}"
            else:
                format_instruction = f"return answer in format: {format_hint}"
        
        context = (
            f"{raw}\n\n"
            f"Format required: {format_hint}\n"
            f"Format instruction: {format_instruction}\n\n"
            "Additional format examples:\n"
            "- int: return just the number, e.g. '14'\n"
            "- float: return decimal, e.g. '1234.56'\n"
            "- str: return the text\n"
            "- {{key:type, key2:type}}: return valid JSON, e.g. {{\"key\": \"value\"}}\n"
            "- list[{{...}}]: return valid JSON array, e.g. [{{\"key\": \"value\"}}, {{\"key2\": \"value2\"}}]\n\n"
            "IMPORTANT: Produce ONLY the answer in the requested format as a JSON string (for JSON formats) or plain text (for simple types). No explanation, no markdown, no code blocks."
        )
        # Use DSPy formatter module
        answer = self.answer_formatter(
            question=state["question"],
            context=context,
            format_hint=state["format_hint"]
        )
        answer = answer.strip()
        
        # Post-process: if format is list and we have SQL results, try to format directly if answer looks malformed
        if format_hint.startswith("list[") and sql_result and sql_result.get('rows'):
            # Check if answer is malformed (contains placeholders or not valid JSON)
            has_placeholders = bool(re.search(r'<[^>]+>|Amount\d+|Amount\d+', answer))
            is_valid_json = False
            try:
                parsed = json.loads(answer)
                is_valid_json = isinstance(parsed, list) and len(parsed) > 0
            except:
                pass
            
            # If malformed, try to format from SQL results
            if has_placeholders or not is_valid_json:
                rows = sql_result.get('rows', [])
                columns = sql_result.get('columns', [])
                # Extract field names from format hint like "list[{product:str, revenue:float}]"
                field_match = re.search(r'list\[{([^}]+)}\]', format_hint)
                if field_match and columns and rows:
                    # Parse field definitions from format hint
                    fields_str = field_match.group(1)
                    field_defs = {}
                    for f in fields_str.split(','):
                        f = f.strip()
                        if ':' in f:
                            field_name, field_type = f.split(':', 1)
                            field_name = field_name.strip()
                            field_type = field_type.strip()
                            field_defs[field_name] = field_type
                    
                    # Map SQL columns to format fields (try name matching first, then by position)
                    column_to_field = {}
                    field_names = list(field_defs.keys())
                    
                    for i, col_name in enumerate(columns):
                        col_lower = col_name.lower()
                        # Try exact match first
                        matched = False
                        for field_name in field_names:
                            if field_name.lower() == col_lower or field_name.lower() in col_lower or col_lower in field_name.lower():
                                column_to_field[col_name] = field_name
                                matched = True
                                break
                        # If no match, try positional mapping
                        if not matched and i < len(field_names):
                            column_to_field[col_name] = field_names[i]
                    
                    formatted_list = []
                    for row in rows[:10]:  # Limit to first 10
                        row_dict = {}
                        for i, col_name in enumerate(columns):
                            if col_name in column_to_field:
                                field_name = column_to_field[col_name]
                                field_type = field_defs.get(field_name, 'str')
                                col_value = row[i] if i < len(row) else None
                                
                                # Convert to appropriate type
                                if field_type == 'float':
                                    try:
                                        col_value = float(col_value) if col_value is not None else 0.0
                                    except:
                                        col_value = 0.0
                                elif field_type == 'int':
                                    try:
                                        col_value = int(float(col_value)) if col_value is not None else 0
                                    except:
                                        col_value = 0
                                elif field_type == 'str':
                                    col_value = str(col_value) if col_value is not None else ""
                                
                                row_dict[field_name] = col_value
                        
                        # Only add if we got at least one field
                        if row_dict:
                            formatted_list.append(row_dict)
                    
                    if formatted_list:
                        try:
                            answer = json.dumps(formatted_list)
                        except:
                            pass  # Keep original answer if JSON serialization fails
        
        state["answer"] = answer
        return state

    def _should_repair(self, state: Any) -> bool:
        """Decide whether to take another repair pass."""
        state = self._state_to_dict(state)
        if state.get("attempts", 0) >= 2:
            return False
        # Repair if there was an SQL error or answer is empty
        if state.get("error"):
            return True
        answer = state.get("answer")
        if not answer or len(answer.strip()) == 0:
            return True
        # Could also check if answer looks malformed, but keeping it simple for now
        return False

    def _repair_node(self, state: Any) -> Dict[str, Any]:
        state = self._state_to_dict(state)
        state["attempts"] = state.get("attempts", 0) + 1
        if state.get("error") and state.get("sql"):
            # Very lightweight repair: ask the SQL generator again, including the error.
            question = (
                f"{state['question']}\n\nThe previous SQL caused this error: {state['error']}\n"
                "Please fix the SQL."
            )
            fixed_sql = self.sql_gen(question=question, schema=self.schema_markdown)
            state["sql"] = fixed_sql
            state["error"] = None
            # Next iteration will re-run SQL and re-answer
        else:
            # If answer was empty, try to answer again, maybe with same inputs.
            state["answer"] = None
        return state

    # ---- Graph wiring ----

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        graph.add_node("route", self._route_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("sql_gen", self._sql_gen_node)
        graph.add_node("sql_run", self._sql_run_node)
        graph.add_node("answer", self._answer_node)
        graph.add_node("repair", self._repair_node)

        # Start: route first
        graph.set_entry_point("route")

        # Simple linear-ish flow with branches:
        graph.add_edge("route", "retrieve")
        graph.add_edge("retrieve", "sql_gen")
        graph.add_edge("sql_gen", "sql_run")
        graph.add_edge("sql_run", "answer")

        # Repair loop: from answer -> repair and then back to sql_run or answer
        def repair_cond(state: Any):
            if self._should_repair(state):
                return "repair"
            return END

        graph.add_conditional_edges(
            "answer",
            repair_cond,
            {
                "repair": "repair",
                END: END,
            },
        )

        # After repair, always go back to sql_run -> answer in another cycle
        graph.add_edge("repair", "sql_run")

        return graph

    # ---- Public API ----

    def run(self, question: str, format_hint: str) -> Dict[str, Any]:
        # Convert state to dict for LangGraph
        initial_state = {
            "question": question,
            "format_hint": format_hint,
            "route": None,
            "docs": [],
            "sql": None,
            "sql_result": None,
            "answer": None,
            "citations": [],
            "attempts": 0,
            "error": None,
        }
        final_state = self.app.invoke(initial_state)
        # LangGraph returns a dict
        return {
            "answer": final_state.get("answer"),
            "citations": list(dict.fromkeys(final_state.get("citations", []))),  # dedupe
            "route": final_state.get("route"),
            "sql": final_state.get("sql"),
            "sql_result": final_state.get("sql_result"),
            "attempts": final_state.get("attempts", 0),
            "error": final_state.get("error"),
        }


