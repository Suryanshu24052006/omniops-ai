"""Defense-in-depth read-only SQL execution. Five independent layers; any one is enough
to stop a write, so a bug in one does not open the database:

1. `?mode=ro` URI          -> SQLite itself refuses writes at the file level
2. PRAGMA query_only=ON    -> refuses writes even on a connection opened rw by mistake
3. Authorizer allowlist    -> only SELECT/READ/FUNCTION/RECURSIVE actions; ATTACH, PRAGMA, etc. denied
4. Single statement        -> sqlite3 raises on multiple statements; prefix check gives clean errors
5. Progress-handler deadline + row cap -> runaway CTEs and huge dumps are cut off
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class SqlGuardError(ValueError):
    """Query rejected or aborted by the guard. Message is safe to show the LLM."""


class SqlResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    elapsed_ms: float


_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}
_PREFIX = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


def _authorizer(action: int, *_: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def readonly_uri(db_path: Path) -> str:
    return f"{Path(db_path).resolve().as_uri()}?mode=ro"


def run_readonly(db_path: Path, sql: str, max_rows: int = 200, timeout_s: float = 2.0) -> SqlResult:
    if not Path(db_path).exists():
        raise SqlGuardError("analytics database not found")
    sql = sql.strip().rstrip(";").strip()
    if not _PREFIX.match(sql):
        raise SqlGuardError("only a single SELECT (or WITH ... SELECT) statement is allowed")

    conn = sqlite3.connect(readonly_uri(db_path), uri=True, timeout=1.0)
    try:
        conn.execute("PRAGMA query_only = ON")         # set before the authorizer blocks PRAGMA
        conn.set_authorizer(_authorizer)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)

        t0 = time.perf_counter()
        try:
            cur = conn.execute(sql)
            batch = cur.fetchmany(max_rows + 1)
        except sqlite3.ProgrammingError as e:          # e.g. multiple statements
            raise SqlGuardError(f"rejected: {e}") from e
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if "interrupted" in msg:
                raise SqlGuardError(f"query exceeded {timeout_s}s limit") from e
            if "not authorized" in msg:
                raise SqlGuardError("statement not permitted (read-only)") from e
            raise SqlGuardError(f"sql error: {msg}") from e

        cols = [d[0] for d in cur.description or []]
        truncated = len(batch) > max_rows
        rows = [list(r) for r in batch[:max_rows]]
        return SqlResult(columns=cols, rows=rows, row_count=len(rows), truncated=truncated,
                         elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))
    finally:
        conn.close()


def schema_ddl(db_path: Path) -> str:
    """Compact CREATE TABLE text for the LLM prompt (read via the same ro URI)."""
    conn = sqlite3.connect(readonly_uri(db_path), uri=True)
    try:
        rows = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        return "\n".join(re.sub(r"\s+", " ", r[0]) for r in rows if r[0])
    finally:
        conn.close()
