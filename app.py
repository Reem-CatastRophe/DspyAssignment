"""
Simple Streamlit web UI for the Retail Analytics Copilot.

Run with: streamlit run app.py
"""

import streamlit as st
import json
from agent.graph_hybrid import HybridRetailAgent
from agent.utils.type_parser import parse_answer, format_answer_for_display

# Page config
st.set_page_config(
    page_title="Retail Analytics Copilot",
    page_icon="📊",
    layout="wide",
)

# Initialize agent (cached)
@st.cache_resource
def get_agent():
    return HybridRetailAgent()

agent = get_agent()

# Title
st.title("📊 Retail Analytics Copilot")
st.markdown("**Hybrid AI Agent: RAG + SQL over Northwind Database**")
st.markdown("Built with DSPy + LangGraph")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This agent answers retail analytics questions by combining:
    - **RAG** over local documentation
    - **SQL** queries over Northwind database
    
    Uses local Phi-3.5-mini model via Ollama.
    """)
    
    st.header("Example Questions")
    examples = [
        "According to the product policy, what is the return window (days) for unopened Beverages?",
        "Top 3 products by total revenue all-time.",
        "What was the Average Order Value during 'Winter Classics 1997'?",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{hash(ex)}", use_container_width=True):
            st.session_state.example_question = ex

# Main interface
col1, col2 = st.columns([2, 1])

with col1:
    # Question input
    question = st.text_area(
        "Ask a question:",
        value=st.session_state.get("example_question", ""),
        height=100,
        placeholder="e.g., What was the total revenue in 1997?",
    )
    
    # Format hint
    format_hint = st.selectbox(
        "Expected answer format:",
        ["str", "int", "float", "{category:str, quantity:int}", "list[{product:str, revenue:float}]"],
        index=0,
    )

with col2:
    st.markdown("### Quick Info")
    st.info("""
    **Routes:**
    - `rag`: Documentation only
    - `sql`: Database query only  
    - `hybrid`: Both docs + SQL
    """)

# Run button
if st.button("🚀 Ask", type="primary", use_container_width=True):
    if not question:
        st.warning("Please enter a question!")
    else:
        with st.spinner("Processing..."):
            result = agent.run(question=question, format_hint=format_hint)
            
            # Parse answer
            parsed, is_valid, parse_error = parse_answer(result["answer"], format_hint)
            
            # Display results
            st.header("Answer")
            if is_valid and parsed is not None:
                st.success(f"✅ Format Valid")
                st.code(format_answer_for_display(parsed, format_hint), language="json" if format_hint.startswith("{") or format_hint.startswith("list[") else None)
            else:
                st.warning(f"⚠️ Format validation failed")
                st.code(result["answer"])
                if parse_error:
                    st.error(f"Parse error: {parse_error}")
            
            # Details in expander
            with st.expander("🔍 Details", expanded=False):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Route", result.get("route", "unknown"))
                    st.metric("Attempts", result.get("attempts", 0))
                with col2:
                    st.metric("Citations", len(result.get("citations", [])))
                    if result.get("error"):
                        st.error(f"Error: {result['error']}")
                with col3:
                    if result.get("sql"):
                        st.code(result["sql"], language="sql")
                
                # Citations
                if result.get("citations"):
                    st.markdown("**Citations:**")
                    for citation in result["citations"]:
                        st.text(f"  • {citation}")
                
                # SQL Results
                if result.get("sql_result") and result["sql_result"].get("rows"):
                    st.markdown("**SQL Results:**")
                    rows = result["sql_result"]["rows"][:20]  # Limit display
                    cols = result["sql_result"].get("columns", [])
                    if cols and rows:
                        import pandas as pd
                        df = pd.DataFrame(rows, columns=cols)
                        st.dataframe(df, use_container_width=True)
                        if len(result["sql_result"]["rows"]) > 20:
                            st.caption(f"Showing first 20 of {len(result['sql_result']['rows'])} rows")

# Footer
st.markdown("---")
st.caption("Retail Analytics Copilot - DSPy + LangGraph Assignment")


