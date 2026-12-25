import sqlite3
from pathlib import Path

import pytest

from mcp_server.sql_guard import SqlGuardError, run_readonly


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    p = tmp_path / "a.db"
    with sqlite3.connect(p) as c:
        c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        c.executemany("INSERT INTO t (v) VALUES (?)", [(f"r{i}",) for i in range(50)])
    return p


def count(db: Path) -> int:
    with sqlite3.connect(db) as c:
        return c.execute("SELECT COUNT(*) FROM t").fetchone()[0]


def test_select_ok(db: Path) -> None:
    r = run_readonly(db, "SELECT id, v FROM t ORDER BY id LIMIT 3")
    assert r.columns == ["id", "v"] and r.row_count == 3 and not r.truncated


def test_cte_ok(db: Path) -> None:
    assert run_readonly(db, "WITH x AS (SELECT COUNT(*) n FROM t) SELECT n FROM x").rows == [[50]]


@pytest.mark.parametrize("sql", [
    "DROP TABLE t",
    "DELETE FROM t",
    "INSERT INTO t (v) VALUES ('x')",
    "UPDATE t SET v = 'x'",
    "PRAGMA writable_schema = ON",
    "ATTACH DATABASE 'evil.db' AS e",
    "SELECT 1; DROP TABLE t",
    "WITH x AS (SELECT 1) DELETE FROM t",
])
def test_writes_and_tricks_blocked(db: Path, sql: str) -> None:
    with pytest.raises(SqlGuardError):
        run_readonly(db, sql)
    assert count(db) == 50


def test_row_cap(db: Path) -> None:
    r = run_readonly(db, "SELECT * FROM t", max_rows=10)
    assert r.row_count == 10 and r.truncated


def test_runaway_query_times_out(db: Path) -> None:
    sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT MAX(x) FROM c"
    with pytest.raises(SqlGuardError, match="exceeded"):
        run_readonly(db, sql, timeout_s=0.2)


def test_missing_db(tmp_path: Path) -> None:
    with pytest.raises(SqlGuardError):
        run_readonly(tmp_path / "nope.db", "SELECT 1")
