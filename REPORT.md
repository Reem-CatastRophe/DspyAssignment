# Retail Analytics Copilot – Write‑up

Hi, I'm Reem, and this is my write‑up of the “Retail Analytics Copilot” project based on the Northwind database.  
I tried to keep it honest and readable rather than super polished academic style.

---

## 1. Problem understanding

The idea of the assignment (the way I interpreted it) is:

- Build a **local agent** that behaves a bit like a “BI assistant” for Northwind.
- It should:
  - read some **markdown docs** (marketing calendar, KPI definitions, policy, catalog),
  - query a **SQLite copy of Northwind** for any numeric answers,
  - and return **typed answers with citations**.

There is also a very explicit requirement to:

- use **LangGraph** with at least 6 nodes and a repair loop,
- use **DSPy** to optimize (or at least structure) one or more components, like routing NL → SQL,
- stick to **local models only** (I used a small Phi‑3.5 variant via Ollama).

So I treated this basically as building a thin, explainable analytics agent that:

1. understands if a question is doc‑based, SQL‑based, or hybrid,
2. surfaces what it used (doc chunk ids and tables),
3. gives you back something you can almost treat as a typed value (int / float / list of dicts, etc.).

---

## 2. High level design

### 2.1 Components

I split the project into three main layers:

1. **Data / docs layer**
   - Northwind SQLite DB in `data/northwind.sqlite`.
   - Markdown docs in `docs/`:
     - `marketing_calendar.md`
     - `kpi_definitions.md`
     - `catalog.md`
     - `product_policy.md`

2. **Tools & models**
   - **TF‑IDF retriever** (`agent/rag/retrieval.py`) to pick relevant doc chunks.
   - **SQLite tool** (`agent/tools/sqlite_tool.py`) to introspect schema and run queries.
   - **DSPy modules** (`agent/dspy_signatures.py`) for routing, SQL generation, and doc QA.

3. **Orchestration / agent**
   - `HybridRetailAgent` in `agent/graph_hybrid.py`.
   - LangGraph nodes for:
     - routing,
     - retrieval,
     - SQL generation,
     - SQL execution,
     - answering,
     - repair.

Then a small CLI wrapper (`run_agent_hybrid.py`) to expose:

- `ask` – answer a single question.
- `eval` – run over the provided `sample_questions_hybrid_eval.jsonl`.

### 2.2 Flow diagram

Rough diagram of the flow I actually implemented:

```text
┌─────────────────────────────────────────────┐
│ User: question + expected format_hint      │
└───────────────────────────────┬────────────┘
                                │
                        ┌───────▼────────┐
                        │  route node    │  (DSPy)
                        └───────┬────────┘
                                │ route ∈ {rag, sql, hybrid}
           ┌─────────────────────┼────────────────────┐
           │                     │                    │
    ┌──────▼──────┐       ┌──────▼──────┐      (hybrid does both)
    │ retrieve    │       │  sql_gen    │
    │ (TF‑IDF)    │       │  (DSPy)     │
    └──────┬──────┘       └──────┬──────┘
           │                     │
           │               ┌─────▼─────┐
           │               │  sql_run  │ (SQLite)
           │               └─────┬─────┘
           └───────────────┬─────┴───────────┐
                           │                 │
                      ┌────▼─────┐    if error/empty answer
                      │  answer  │───────────────┐
                      └────┬─────┘               │
                           │                     │
                           └──────────►┌─────────▼───┐
                                       │  repair     │
                                       └────┬────────┘
                                            │
                                            └────► back to sql_run/answer
                                                 (max 2 attempts)
```

---

## 3. LangGraph and DSPy details

### 3.1 State

I created a small dataclass `AgentState` with the fields:

- `question`, `format_hint`
- `route`
- `docs` (list of chunks + citation ids)
- `sql`, `sql_result`
- `answer`
- `citations`
- `attempts`, `error`

This object flows between graph nodes as the single source of truth.

### 3.2 Nodes

**Route node**

- Calls a DSPy router module (`RouteQuestion` signature).
- Output is forced into one of: `"rag"`, `"sql"`, `"hybrid"`.
- If it’s weird or empty, I default to `"hybrid"` because that’s the safest for our small set of queries.

**Retrieve node**

- If route is `"rag"` or `"hybrid"`, runs TF‑IDF retrieval:
  - top‑k chunks from `docs/`,
  - each chunk has `doc_id`, `chunk_id`, `text`, and a `citation_id` like `product_policy.md#0`.
- Appends the citation ids into `state.citations` so they survive to the final answer.

**SQL generation node**

- If route is `"sql"` or `"hybrid"`, calls a DSPy SQL generator module:
  - input: `question + schema_markdown`.
  - output: a SQL string (I trim and just store it).
- The schema text comes from `SQLiteTool.get_schema_markdown()` which concatenates the `CREATE TABLE` statements.

**SQL run node**

- Calls `SQLiteTool.run_sql(sql)`.
- Fills in `state.sql_result` with:
  - rows (list of tuples),
  - columns (list of strings),
  - echo of the SQL,
  - any error message.
- On success, I also add a very rough DB citation like `table: Order Details, Orders,...`.

**Answer node**

- Builds a “raw context” string that contains:
  - the concatenated doc texts (if any),
  - a small SQL result summary: SQL text, rows, columns.
- Then asks the LLM to produce **only the answer**, following `format_hint` as well as it can.
- The answer is just stored as a string. (In a stricter version, I’d parse and validate types).

**Repair node + loop**

- Condition:
  - If `attempts >= 2` → stop.
  - Else, if `state.error` is not empty OR `state.answer` is empty → repair.
- Repair behavior:
  - If there was an SQL error and we have a previous SQL:
    - prepend the error message to the question,
    - re‑ask the SQL generator,
    - reset `error`, keep `attempts` incremented.
  - Otherwise (e.g. blank answer), just clear `answer` and allow another pass.

---

## 4. RAG and SQL choices

### 4.1 RAG for policy / marketing questions

The doc corpus is small and fairly structured (short markdown files), so I didn’t over‑engineer it:

- **Chunking**: plain word‑window, no fancy sentence splitting.
- **Retrieval**: TF‑IDF with cosine similarity.
- **k**: 4 chunks, which is enough for the assignment questions.

This is enough to:

- answer things like *“return window for unopened Beverages”* just from `product_policy.md`,
- fetch the date ranges for *“Summer Beverages 1997”* and *“Winter Classics 1997”* from `marketing_calendar.md`.

### 4.2 SQL for metrics

For numeric questions I rely on the DB:

- The KPI definitions (like AOV and Gross Margin) live in `docs/kpi_definitions.md`.
- The agent is supposed to follow those formulas when generating SQL.

Some specific pieces:

- **Average Order Value (AOV)**:
  - AOV = `SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT OrderID)`
  - Filtered by the relevant date range (e.g. Winter Classics 1997).

- **Gross Margin**:
  - GM = `SUM((UnitPrice - CostOfGoods) * Quantity * (1 - Discount))`
  - Here I explicitly assume:
    - `CostOfGoods ≈ 0.7 * UnitPrice`
      - because the sample Northwind schema usually doesn’t expose explicit cost.
      - documented both here and in the README to keep it auditable.

---

## 5. Example: how a hybrid question is answered

Take this question from `sample_questions_hybrid_eval.jsonl`:

> “During 'Summer Beverages 1997' as defined in the marketing calendar, which product category had the highest total quantity sold? Return {category:str, quantity:int}.”

Roughly what happens:

1. **Route node**:
   - Likely picks `"hybrid"` because the question references both a campaign name (docs) and sales volume (SQL).
2. **Retrieve node**:
   - RAG pulls the `marketing_calendar.md` chunk that defines:
     - “Summer Beverages 1997”
     - date range `1997-06-01` to `1997-06-30`
     - focus on Beverages and Condiments (may or may not be used directly).
3. **SQL generation node**:
   - Given the date range and the schema, the module generates something like:
     - join `Orders` + `"Order Details"` + `Products` + `Categories`,
     - filter `OrderDate` between those dates,
     - group by category name,
     - sum `Quantity`,
     - order by total quantity desc, limit 1.
4. **SQL run node**:
   - Runs the query on SQLite, gets the top category and quantity.
5. **Answer node**:
   - Turns this into something that matches `{category:str, quantity:int}`.
   - Also returns citations:
     - the marketing calendar chunk id,
     - an approximate list of DB tables touched.

So the final JSON‑like answer is both **numerical** and **traceable**.

---

## 6. Limitations and possible improvements

Some honest limitations:

- **Type enforcement**:
  - Right now I rely on the model to respect `format_hint`. For a stricter system I’d parse and validate the answer into Python types and maybe do a second repair pass if parsing fails.
- **SQL generation robustness**:
  - The repair loop helps a bit, but the SQL generator could still produce weird queries.
  - With more time I’d:
    - build a small demonstration set and actually train / optimize the DSPy SQL module,
    - add a simple SQL AST validation step to block obviously bad queries.
- **No streaming / UI**:
  - This is a CLI‑only prototype. A lightweight web UI (Streamlit or FastAPI + simple HTML) would make it nicer to demo.

Still, for the size of the assignment, it covers the main goals: local, hybrid (docs + DB), typed answers, citations, and a visible repair loop with LangGraph.

---

## 7. Quick conclusion

To sum up in plain language:

- I wired up a small local LLM agent that understands a bit of Northwind’s business context from markdown docs and pulls the actual numbers from a SQLite database.
- LangGraph handles the steps and repair loop, DSPy shapes the routing and SQL generation, and the whole flow stays transparent enough to debug by hand.
- The final answers are accompanied by citations so you can see exactly which doc slice and which tables it leaned on, which is important in analytics / BI settings where people will ask “where did this number come from?”.



