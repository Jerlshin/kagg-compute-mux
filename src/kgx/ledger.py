"""Job ledger (SQLite, WAL) and the audit log. Shared safely by several agents at once."""

from __future__ import annotations

import contextvars
import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Any
from collections.abc import Iterator

from kgx import guard, paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  created TEXT NOT NULL,
  ref TEXT NOT NULL,
  version INTEGER,
  url TEXT,
  accelerator TEXT,
  timeout_s INTEGER,
  internet INTEGER,
  source TEXT,
  status TEXT,
  status_at TEXT,
  failure TEXT,
  output_dir TEXT,
  requested_by TEXT
);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created);
"""
# Columns added after the first release; existing ledgers gain them on first use.
ADDED_COLUMNS = {
    "mode": "TEXT",            # batch (a pushed kernel version) or session (an interactive session)
    "session_id": "INTEGER",   # Kaggle kernel session id (session jobs)
    "operation": "TEXT",       # Kaggle operation name that yields the session's Jupyter address
    "started_at": "TEXT",      # first seen running
    "finished_at": "TEXT",     # first seen finished
    "hardware": "TEXT",        # what Kaggle actually provided, when kgx could observe it
}


# Who is asking: the MCP client name (claude-code, codex-mcp-client, ...) when called through
# `kgx mcp`, else an agent environment marker, else "terminal".
REQUESTER: contextvars.ContextVar[str | None] = contextvars.ContextVar("kgx_requester", default=None)


def requester() -> str:
    return REQUESTER.get() or guard.agent_context() or "terminal"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    paths.ensure_private_dirs()
    con = sqlite3.connect(paths.LEDGER, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
        have = {r[1] for r in con.execute("PRAGMA table_info(jobs)")}
        for col, typ in ADDED_COLUMNS.items():
            if col not in have:
                try:
                    con.execute(f"ALTER TABLE jobs ADD COLUMN {col} {typ}")
                except sqlite3.OperationalError as e:  # another process added it first
                    if "duplicate column" not in str(e):
                        raise
        yield con
        con.commit()
    finally:
        con.close()


def add_job(row: dict[str, Any]) -> None:
    row = {"created": now(), "requested_by": requester(), **row}
    cols = ",".join(row)
    with db() as con:
        con.execute(f"INSERT INTO jobs ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))


def update_job(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    sets = ",".join(f"{k}=?" for k in fields)
    with db() as con:
        con.execute(f"UPDATE jobs SET {sets} WHERE id=?", [*fields.values(), job_id])


def get_job(job_id: str) -> dict[str, Any]:
    with db() as con:
        r = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if r is None:  # allow a unique prefix
            rows = con.execute("SELECT * FROM jobs WHERE id LIKE ?", (job_id + "%",)).fetchall()
            if len(rows) != 1:
                raise KeyError(f"no unique job matches '{job_id}'")
            r = rows[0]
    return dict(r)


def list_jobs(limit: int = 20, active_only: bool = False) -> list[dict[str, Any]]:
    q = "SELECT * FROM jobs"
    if active_only:
        q += " WHERE status IS NULL OR status NOT IN ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED','PUSH_FAILED')"
    q += " ORDER BY created DESC LIMIT ?"
    with db() as con:
        return [dict(r) for r in con.execute(q, (limit,)).fetchall()]


def audit(event: str, **data: Any) -> None:
    """Append one line to state/audit.jsonl. Never pass tokens or file contents here."""
    paths.ensure_private_dirs()
    rec = {"ts": now(), "event": event, "by": requester(), **data}
    with open(paths.AUDIT, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
