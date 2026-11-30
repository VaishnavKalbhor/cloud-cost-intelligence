"""Helpers to load and split the SQL files in /sql."""

from __future__ import annotations

import re
from pathlib import Path

from ccip import config


def _strip_comments(sql: str) -> str:
    return "\n".join(line.split("--", 1)[0] if "--" in line else line for line in sql.splitlines())


def load(name: str, sql_dir: Path | None = None) -> str:
    return (Path(sql_dir or config.SQL_DIR) / name).read_text(encoding="utf-8")


def render(sql: str, **params: str) -> str:
    for key, value in params.items():
        sql = sql.replace("{" + key + "}", value)
    return sql


def statements(sql: str) -> list[str]:
    """Split a SQL script into statements (comments removed)."""
    return [s.strip() for s in _strip_comments(sql).split(";") if s.strip()]


def named_queries(sql: str) -> dict[str, str]:
    """Parse a file of '-- name: x' delimited queries into {name: sql}."""
    parts = re.split(r"^--\s*name:\s*(\w+)\s*$", sql, flags=re.MULTILINE)
    out = {}
    for i in range(1, len(parts), 2):
        body = statements(parts[i + 1])
        if body:
            out[parts[i]] = body[0]
    return out
