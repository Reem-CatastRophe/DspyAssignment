# Retail Analytics Copilot – Northwind (DSPy + LangGraph)

This repo is a small “retail analytics copilot” for the classic Northwind dataset.  
The goal is to answer business questions like:

- *“What’s the average order value during Winter Classics 1997?”*
- *“Which category sold the most units during the Summer Beverages push?”*
- *“What’s the return window for unopened beverages?”*

The agent combines **RAG over local markdown docs** with **SQL over a local SQLite copy of Northwind**.  
It uses **LangGraph** to wire the flow together and **DSPy** to make the routing / SQL generation pieces more structured and easier to optimize.

The code is intentionally simple and a bit “manual”, so you can read it in one sitting and follow the logic end‑to‑end.

---

## Setup (local, CPU only)

I kept everything local and free, no paid APIs.

### 1. Create environment and install deps

You can use any virtualenv / conda. Rough steps:

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the Northwind SQLite DB

The agent expects the database at `data/northwind.sqlite`.

```bash
mkdir -p data
curl -L -o data/northwind.sqlite \
  https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
```

If you want the lowercase convenience views mentioned in the assignment:

```bash
sqlite3 data/northwind.sqlite <<'SQL'
CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;
CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details";
CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;
CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;
SQL
```

### 3. Local LLM (Phi‑3.5‑mini via Ollama)

I used a light local model via Ollama:

```bash
ollama pull phi3:mini
```

The DSPy config in the code uses `ollama/phi3:mini` by default.  
If your model name is different, you can tweak the string in `HybridRetailAgent`'s constructor.

---

## How the agent is wired (high level)

The main brain lives in `agent/graph_hybrid.py` in the `HybridRetailAgent` class.

Rough architecture sketch (not UML, just how I think about it):

```text
         ┌─────────────────────────┐
         │  User question + format │
         └────────────┬────────────┘
                      │
                [LangGraph]
                      │
              ┌───────▼────────┐
              │   route node   │  (DSPy router: rag / sql / hybrid)
              └───────┬────────┘
                      │
       ┌──────────────┴───────────────┐
       │                              │
 ┌─────▼─────┐                  ┌─────▼──────┐
 │ retrieve  │                  │  sql_gen   │
 │ (TF‑IDF   │                  │  (DSPy)    │
 │ over docs)│                  └─────┬──────┘
 └─────┬─────┘                        │
       │                         ┌────▼──────┐
       │                         │  sql_run  │ (SQLite)
       │                         └────┬──────┘
       └──────────────┬───────────────┘
                      │
                 ┌────▼─────┐
                 │ answer   │ (LLM formats final answer)
                 └────┬─────┘
                      │
                 ┌────▼─────┐
                 │  repair  │ (up to 2 tries if SQL fails
                 └──────────┘  or output shape is weird)
```

Key ideas:

- **RAG node (`retrieve`)**: TF‑IDF over the small `docs/` folder. I keep chunking simple and transparent.
- **SQL nodes (`sql_gen` + `sql_run`)**: generate SQL with a DSPy module and then run it on the local Northwind DB.
- **Answer node**: merges doc snippets + SQL rows into one final answer that matches the `format_hint` as closely as possible.
- **Repair loop**: if SQL errors or the answer is suspiciously empty, the graph takes one more lap (max 2).

---

## DSPy pieces

All DSPy signatures and small modules are in `agent/dspy_signatures.py`:

- **`RouteQuestion`** → classifier that outputs `"rag"`, `"sql"` or `"hybrid"`.
- **`GenerateSQL`** → given natural language + a text version of the DB schema, propose a SQL query.
- **`DocQuestionAnswer`** → answer questions from a list of doc chunks.

Each one has a small wrapper module:

- **`build_router_module`** → wraps `RouteQuestion` using `dspy.Predict`.
- **`build_sql_generator_module`** → wraps `GenerateSQL`.
- **`build_doc_qa_module`** → wraps `DocQuestionAnswer`.

I didn’t go crazy with advanced DSPy teleprompters here, but the code is written so you could drop in an optimizer later (e.g. for SQL robustness).

**Note:** There's a skeleton optimization script at `agent/optimize_sql.py` that shows how to use `BootstrapFewShot` to optimize the SQL generator. For the assignment, this demonstrates the optimization capability even if you don't run it fully.

---

## RAG over local markdown docs

Path: `agent/rag/retrieval.py`.

What it does:

- Walks the `docs/` folder for `.md` files.
- Splits each file into simple word‑based chunks (fixed window) and builds a TF‑IDF matrix.
- At query time, it:
  - runs a TF‑IDF transform on the question,
  - scores cosine similarity against all chunks,
  - returns the top‑k chunks with a **citation id** like `marketing_calendar.md#0`.

These citation ids later get surfaced to the user so you can see *where* the answer came from.

---

## SQLite / SQL tool

Path: `agent/tools/sqlite_tool.py`.

- Uses the built‑in `sqlite3` module.
- **`get_schema_markdown()`**:
  - introspects tables and `CREATE TABLE` statements,
  - returns a markdown‑ish text blob that’s fed into the SQL generator LLM.
- **`run_sql(sql)`**:
  - executes the query,
  - returns rows, column names, and captures any error in a small `SQLResult` dataclass.

I also follow the assignment hint for missing cost data:

- If the DB doesn’t expose `CostOfGoods`, we approximate it as `0.7 * UnitPrice` when computing gross margin.
  - This logic sits in the SQL we ask the model to generate (and is also explained in this README).

---

## Agent behavior and repair loop

Path: `agent/graph_hybrid.py`, class `HybridRetailAgent`.

State is carried around in a small `AgentState` dataclass:

- **`question`** – user text.
- **`format_hint`** – string like `"float"` or `"{category:str, quantity:int}"`.
- **`route`** – `"rag" | "sql" | "hybrid"`.
- **`docs`** – retrieved doc chunks with scores + citation ids.
- **`sql` / `sql_result`** – SQL string and structured result from SQLite.
- **`answer`** – final answer text.
- **`citations`** – combined citations from docs and DB.
- **`attempts` / `error`** – track repair passes and last error.

The repair loop logic is deliberately simple:

- If there is an SQL error **or** the final answer is empty:
  - increment `attempts`,
  - if `attempts < 2`, re‑generate SQL with the error message as extra context, then re‑run SQL and re‑answer.
- Otherwise, the graph terminates and returns the final state.

---

## CLI usage

The main entrypoint is `run_agent_hybrid.py`.

### Ask a single question

```bash
python run_agent_hybrid.py ask "According to the product policy, what is the return window for unopened Beverages?" --format_hint int
```

Output is printed to stdout and includes:

- the answer (with type validation),
- which route the agent took (`rag`, `sql`, or `hybrid`),
- any SQL it ended up running,
- citations from docs / tables,
- latency and attempt count.

### Run the assignment eval questions

The assignment requires the file `sample_questions_hybrid_eval.jsonl` with 6 specific questions.  
That file is already included at the repo root.

```bash
python run_agent_hybrid.py eval --eval_file sample_questions_hybrid_eval.jsonl
```

This prints:
- A summary with metrics (success rate, format accuracy, latency, repair rate)
- Detailed JSON results for each question

You can also save results to a file:

```bash
python run_agent_hybrid.py eval --eval_file sample_questions_hybrid_eval.jsonl --output results.json
```

### Web UI (Streamlit)

For a nicer demo experience, there's a simple Streamlit UI:

```bash
streamlit run app.py
```

This opens a web interface where you can:
- Ask questions interactively
- See parsed answers with type validation
- View SQL queries and results
- See citations and route information

---

## Additional Features

### Type Validation & Parsing

The system includes automatic type validation and parsing (`agent/utils/type_parser.py`):
- Parses answers according to `format_hint` (int, float, dict, list, etc.)
- Handles edge cases like "14.0" → 14 for integers
- Extracts JSON from markdown code blocks if present
- Reports parse errors for debugging

### Evaluation Metrics

The eval command now tracks comprehensive metrics (`agent/utils/metrics.py`):
- Success rate and format accuracy
- Average latency per question
- Repair frequency
- Route distribution
- SQL error rate

### DSPy Optimization Setup

While not fully executed (requires a validated dev set), `agent/optimize_sql.py` demonstrates:
- How to set up DSPy teleprompter optimization
- Creating a dev set for SQL generation
- Using `BootstrapFewShot` to improve SQL quality

This shows the optimization capability even if you don't run the full optimization pass.

## Notes on assumptions and approximations

- **CostOfGoods approximation**:
  - I follow the assignment hint and assume `CostOfGoods ≈ 0.7 * UnitPrice` when computing gross margin if there is no explicit cost column.
  - This is mentioned both here and in‑code so it’s auditable.
- **SQL safety**:
  - This is a local DB + generated SQL for coursework; I don’t do any advanced SQL injection defense.
  - For a real system, I’d restrict the allowed SQL patterns and parse / validate them before execution.
- **Chunking / RAG**:
  - For such a tiny doc corpus, TF‑IDF is more than enough and keeps things explainable.
  - If the docs grew larger I’d probably move to embeddings, but that felt like overkill here.

---

## Very short “how I’d explain this in a demo”

In one sentence: **it’s a small local assistant that reads a few markdown docs for business context, hits a SQLite copy of Northwind for numbers, and glues everything together with LangGraph + DSPy.**

Rough spoken explanation:

- “First I downloaded the Northwind SQLite DB and created a tiny markdown corpus with the marketing calendar, KPI definitions, catalog, and return policy.”
- “Then I built a TF‑IDF retriever over those docs, and a thin SQLite tool that can introspect tables and run queries.”
- “On top of that I wired a LangGraph with nodes for routing, retrieval, SQL generation, SQL execution, answering, and a small repair loop.”
- “The whole thing stays local, uses a small Phi‑3.5 model via Ollama, and always tries to return typed answers along with citations so you can see which doc / table it relied on.”


