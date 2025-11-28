import re
from typing import Optional, Dict

COMMON_KEYWORD_FIXES: Dict[str, str] = {
    r"\bBETWE0N\b": "BETWEEN",
    r"\bbetwe0n\b": "BETWEEN",
}


def fix_sql_typos(sql: str) -> str:
    if not sql:
        return sql

    for pattern, replacement in COMMON_KEYWORD_FIXES.items():
        sql = re.sub(pattern, replacement, sql, flags=re.IGNORECASE)

    sql = re.sub(
        r"BETWEEN\s+(\d{4}-\d{2}-\d{2})\s+AND\s+(\d{4}-\d{2}-\d{2})",
        r"BETWEEN '\1' AND '\2'",
        sql,
        flags=re.IGNORECASE,
    )

    compressed_to_spaced = {
        "OrderDetails": "Order Details",
    }
    for compressed, spaced in compressed_to_spaced.items():
        pattern = rf"\b{re.escape(compressed)}\b"
        sql = re.sub(pattern, f'"{spaced}"', sql, flags=re.IGNORECASE)

    return sql.strip()


def validate_and_fix_sql(sql: str, error: Optional[str] = None) -> str:
    if not sql:
        return sql

    sql = fix_sql_typos(sql)

    if error:
        lower_err = error.lower()

        if "syntax error" in lower_err:
            for pattern, replacement in COMMON_KEYWORD_FIXES.items():
                sql = re.sub(pattern, replacement, sql, flags=re.IGNORECASE)

            if "date" in lower_err or "orderdate" in lower_err:
                sql = re.sub(
                    r"BETWEEN\s+(\d{4}-\d{2}-\d{2})\s+AND\s+(\d{4}-\d{2}-\d{2})",
                    r"BETWEEN '\1' AND '\2'",
                    sql,
                    flags=re.IGNORECASE,
                )

        if "no such table" in lower_err:
            m = re.search(r'no such table:\s*("?)([^"\n]+)\1', lower_err)
            if m:
                table_name = m.group(2).strip()
                if " " in table_name:
                    pattern = rf"\b{re.escape(table_name.replace(' ', ''))}\b"
                    sql = re.sub(pattern, f'"{table_name}"', sql, flags=re.IGNORECASE)

    return sql

