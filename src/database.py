"""SQLite analytics store and read-only SQL execution boundary."""
from __future__ import annotations

from pathlib import Path
import re
import sqlite3
import time
from datetime import datetime, timezone

import pandas as pd

TABLES = {"customers", "subscription_plans", "subscriptions", "content", "viewing_activity",
          "payments", "support_tickets", "customer_feedback", "churn_labels"}
BLOCKED = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|GRANT|REVOKE)\b", re.I)


def build_database(tables: dict[str, pd.DataFrame], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        for name, frame in tables.items():
            serial = frame.copy()
            for col in serial.columns:
                if pd.api.types.is_datetime64_any_dtype(serial[col]):
                    serial[col] = serial[col].dt.strftime("%Y-%m-%d %H:%M:%S")
            serial = serial.astype(object).where(serial.notna(), None)
            serial.to_sql(name, con, if_exists="replace", index=False, chunksize=5000)
        con.execute("CREATE INDEX IF NOT EXISTS idx_view_customer_date ON viewing_activity(customer_id, viewing_date)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_payment_customer_date ON payments(customer_id, payment_date)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_tickets_customer_date ON support_tickets(customer_id, ticket_date)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_sub_customer_start ON subscriptions(customer_id, subscription_start_date)")
        con.commit()
    finally:
        con.close()


def _authorizer(action, arg1, arg2, db_name, trigger_name):
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", -1)}
    if action not in allowed:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ and arg1 not in TABLES:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def guarded_query(path: Path, sql: str, timeout_seconds: float = 3.0, max_rows: int = 1000) -> pd.DataFrame:
    """Run one bounded SELECT; table/column checks are enforced by SQLite's authorizer."""
    statement = sql.strip().rstrip(";").strip()
    if not re.match(r"^(SELECT|WITH)\b", statement, re.I) or BLOCKED.search(statement) or ";" in statement:
        raise ValueError("Only a single read-only SELECT query is allowed.")
    uri = f"file:{path.as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, check_same_thread=False)
    started = time.monotonic()
    try:
        con.execute("PRAGMA query_only=ON")
        con.set_authorizer(_authorizer)
        con.set_progress_handler(lambda: int(time.monotonic() - started > timeout_seconds), 1000)
        bounded = f"SELECT * FROM ({statement}) AS guarded_result LIMIT {int(max_rows)}"
        return pd.read_sql_query(bounded, con)
    finally:
        con.close()


def log_query(path: Path, question: str, sql: str, status: str, detail: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"timestamp_utc": datetime.now(timezone.utc).isoformat(), "question": question,
        "sql": sql, "status": status, "detail": detail[:500]}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
