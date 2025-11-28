from typing import List, Dict, Any

import dspy


class RouteQuestion(dspy.Signature):
    """Decide whether a question should be answered with RAG (docs), SQL (database), or Hybrid.
    
    Use 'rag' for: policy questions, definitions, calendar dates, text-based information from docs.
    Use 'sql' for: numeric calculations, aggregations, queries requiring database tables.
    Use 'hybrid' for: questions needing both docs (e.g., date ranges) AND database queries."""

    question: str = dspy.InputField()
    route: str = dspy.OutputField(desc="one of: 'rag', 'sql', 'hybrid'. Choose 'rag' for policy/definition questions, 'sql' for pure numeric queries, 'hybrid' for questions needing both.")


class GenerateSQL(dspy.Signature):
    """Generate a SQL query over the Northwind SQLite schema to answer a quantitative question.
    
    CRITICAL RULES:
    1. Table names with spaces MUST use double quotes: "Order Details" (NOT OrderDetails)
    2. Use BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD' for date ranges (quotes required)
    3. Use proper JOIN syntax
    4. Return ONLY the SQL query, no explanation"""

    question: str = dspy.InputField()
    db_schema: str = dspy.InputField()
    sql: str = dspy.OutputField(desc="Valid SQLite SQL. MUST quote table names with spaces: \"Order Details\". Use BETWEEN with quoted dates.")


class SummarizeAnswer(dspy.Signature):
    """Turn raw numeric / tabular results plus explanation into a concise, typed answer in the requested format."""

    question: str = dspy.InputField()
    raw_result: str = dspy.InputField()
    format_hint: str = dspy.InputField()
    answer: str = dspy.OutputField()


class DocQuestionAnswer(dspy.Signature):
    """Answer a question using only the retrieved documentation chunks."""

    question: str = dspy.InputField()
    docs: List[str] = dspy.InputField()
    answer: str = dspy.OutputField()


class FormatAnswer(dspy.Signature):
    """Format the final answer according to the requested format_hint.
    
    IMPORTANT: Always return the answer in the 'answer' field. For JSON formats like {category:str, quantity:int},
    return the JSON string in the answer field, e.g., answer: '{"category": "Beverages", "quantity": 1500}'
    
    For list formats like list[{product:str, revenue:float}], return a JSON array string, e.g., 
    answer: '[{"product": "Product1", "revenue": 1234.56}, {"product": "Product2", "revenue": 7890.12}]'
    
    NEVER use placeholders like <ProductName> or Amount1. Always use the actual values from the context data."""

    question: str = dspy.InputField()
    context: str = dspy.InputField()
    format_hint: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="The formatted answer as a string. For JSON formats, return the JSON string here. NEVER use placeholders - use actual values from the context.")


def build_router_module(lm: dspy.LM) -> dspy.Module:
    """Return a small DSPy module for routing with optional optimization."""

    class RouterModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(RouteQuestion)

        def forward(self, question: str) -> str:
            out = self.predict(question=question)
            route = (out.route or "").strip().lower()
            if route not in {"rag", "sql", "hybrid"}:
                route = "hybrid"
            return route

    return RouterModule()


def build_sql_generator_module(lm: dspy.LM) -> dspy.Module:
    """Return a DSPy module that generates SQL; you can later optimize this with DSPy teleprompters."""

    class SQLModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(GenerateSQL)

        def forward(self, question: str, schema: str) -> str:
            out = self.predict(question=question, db_schema=schema)
            return (out.sql or "").strip()

    return SQLModule()


def build_doc_qa_module(lm: dspy.LM) -> dspy.Module:
    """DSPy wrapper to answer questions from documentation chunks."""

    class DocQAModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(DocQuestionAnswer)

        def forward(self, question: str, docs: List[str]) -> str:
            out = self.predict(question=question, docs=docs)
            return (out.answer or "").strip()

    return DocQAModule()


def build_answer_formatter_module(lm: dspy.LM) -> dspy.Module:
    """DSPy module to format final answers according to format_hint."""

    class AnswerFormatterModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(FormatAnswer)

        def forward(self, question: str, context: str, format_hint: str) -> str:
            try:
                out = self.predict(question=question, context=context, format_hint=format_hint)
                return (out.answer or "").strip()
            except Exception as e:
                # If DSPy parsing fails, try to extract answer from error message
                # Sometimes the model returns JSON directly instead of in "answer" field
                error_str = str(e)
                import re
                import json
                
                # Try to find JSON in the error message
                if "LM Response:" in error_str:
                    # Extract everything after "LM Response:" and before any "`" or newline markers
                    response_match = re.search(r'LM Response:.*?`([^`]+)`', error_str, re.DOTALL)
                    if not response_match:
                        response_match = re.search(r'LM Response:\s*(.+?)(?:\n\n|##|Expected)', error_str, re.DOTALL)
                    
                    if response_match:
                        response_text = response_match.group(1).strip()
                        # Try to parse as JSON
                        try:
                            parsed = json.loads(response_text)
                            # If it's a dict, convert back to JSON string
                            if isinstance(parsed, dict):
                                return json.dumps(parsed)
                            return response_text
                        except:
                            # If not valid JSON, try to find JSON object within it
                            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response_text, re.DOTALL)
                            if json_match:
                                try:
                                    json_str = json_match.group(0)
                                    json.loads(json_str)  # Validate
                                    return json_str
                                except:
                                    pass
                
                # Try to find any JSON object in the entire error
                json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', error_str, re.DOTALL)
                if json_match:
                    try:
                        json_str = json_match.group(0)
                        json.loads(json_str)  # Validate
                        return json_str
                    except:
                        pass
                
                # If all else fails, return empty string and let repair loop handle it
                return ""

    return AnswerFormatterModule()



