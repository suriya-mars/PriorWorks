"""Runtime configuration, read from environment variables.

TEAM_MEMORY_DB                  SQLite path, or a postgresql:// URL (see store.open_store)
TEAM_MEMORY_DEVELOPER           id of the developer this machine/session belongs to
TEAM_MEMORY_PROJECT             project name (defaults to the basename of the session cwd)
TEAM_MEMORY_SHARE               "private" (default) or "team": sharing is explicit and opt-in
TEAM_MEMORY_EMBEDDING_DIM       size of decision embedding vectors (1..2000, default 1024)
TEAM_MEMORY_PG_SCHEMA           Postgres schema holding the tables (default "team_memory")
TEAM_MEMORY_PG_CONNECT_TIMEOUT  Postgres connect timeout in seconds (default 5)
"""

from __future__ import annotations

import getpass
import os
import re
from pathlib import Path

MAX_TEAM_SIZE = 20
SHARE_PRIVATE = "private"
SHARE_TEAM = "team"
SHARE_MODES = (SHARE_PRIVATE, SHARE_TEAM)

# 1024 = native size of voyage-3 / bge-m3 / e5-large / mxbai-embed-large; 2000 = pgvector HNSW limit.
EMBEDDING_DIM = int(os.environ.get("TEAM_MEMORY_EMBEDDING_DIM", "1024"))
if not 1 <= EMBEDDING_DIM <= 2000:
    raise ValueError(f"TEAM_MEMORY_EMBEDDING_DIM must be 1..2000, got {EMBEDDING_DIM}")
PG_SCHEMA = os.environ.get("TEAM_MEMORY_PG_SCHEMA", "team_memory")
PG_CONNECT_TIMEOUT = int(os.environ.get("TEAM_MEMORY_PG_CONNECT_TIMEOUT", "5"))

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    """Developer ids are lowercase slugs: "Rohit Kumar" -> "rohit-kumar"."""
    slug = _SLUG_RE.sub("-", value.strip().lower()).strip("-")
    if not slug:
        raise ValueError(f"cannot build an id from {value!r}")
    return slug


def db_path() -> Path:
    env = os.environ.get("TEAM_MEMORY_DB")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".team_memory" / "team_memory.db"


def db_target() -> str:
    """Raw TEAM_MEMORY_DB (a SQLite path or a postgresql:// URL, no Path mangling), else the default path."""
    env = os.environ.get("TEAM_MEMORY_DB")
    if env:
        return env
    return str(db_path())


def current_developer() -> str:
    return slugify(os.environ.get("TEAM_MEMORY_DEVELOPER") or getpass.getuser())


def current_project(cwd: str | None = None) -> str:
    env = os.environ.get("TEAM_MEMORY_PROJECT")
    if env:
        return env.strip()
    if cwd:
        name = Path(cwd).name
        if name:
            return name
    return "default"


def share_default() -> str:
    value = (os.environ.get("TEAM_MEMORY_SHARE") or SHARE_PRIVATE).strip().lower()
    return value if value in SHARE_MODES else SHARE_PRIVATE
