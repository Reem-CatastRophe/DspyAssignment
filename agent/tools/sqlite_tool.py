from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass
class SQLResult:
    rows: List[Tuple[Any, ...]]
    columns: List[str]
    sql: str
    error: str | None = None


class SQLiteTool:
    """Thin wrapper around sqlite3 with a couple of helpers for the Northwind DB."""

    def __init__(self, db_path: str | Path = "data/northwind.sqlite"):
        self.db_path = Path(db_path)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def get_schema_markdown(self) -> str:
        """Return a compact schema description to feed into the LLM / DSPy."""
        if not self.db_path.exists():
            return "Database not found at data/northwind.sqlite"

        schema_lines: List[str] = []
        schema_lines.append("IMPORTANT: Table names with spaces or special characters must be quoted with double quotes, e.g., \"Order Details\" not OrderDetails.\n")
        schema_lines.append("Key tables:\n")
        
        with self._conn() as conn:
            cursor = conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            for name, sql in cursor.fetchall():
                if name.startswith("sqlite_"):
                    continue
                # Quote table name if it has spaces
                quoted_name = f'"{name}"' if ' ' in name or '-' in name else name
                schema_lines.append(f"Table {quoted_name} (actual name: {name}):\n{sql}\n")
        
        schema_lines.append("\nNote: Always use double quotes for table/column names with spaces: \"Order Details\", not OrderDetails.")
        return "\n".join(schema_lines)

    def run_sql(self, sql: str, params: Tuple[Any, ...] | None = None) -> SQLResult:
        params = params or ()
        if not self.db_path.exists():
            return SQLResult(rows=[], columns=[], sql=sql, error="Database file missing.")

        try:
            with self._conn() as conn:
                cursor = conn.execute(sql, params)
                rows = cursor.fetchall()
                columns = [d[0] for d in cursor.description] if cursor.description else []
            return SQLResult(rows=rows, columns=columns, sql=sql)
        except Exception as e:
            return SQLResult(rows=[], columns=[], sql=sql, error=str(e))



