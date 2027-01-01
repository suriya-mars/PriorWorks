"""Runtime configuration, read from environment variables.

TEAM_MEMORY_DB                  SQLite path, or a postgresql:// URL (see store.open_store)
TEAM_MEMORY_DEVELOPER           id of the developer this machine/session belongs to
TEAM_MEMORY_PROJECT             project name (defaults to the basename of the session cwd)
TEAM_MEMORY_SHARE               "private" (default) or "team": sharing is explicit and opt-in
TEAM_MEMORY_EMBEDDING_DIM       size of decision embedding vectors (1..2000, default 1024)
TEAM_MEMORY_PG_SCHEMA           Postgres schema holding the tables (default "team_memory")
TEAM_MEMORY_PG_CONNECT_TIMEOUT  Postgres connect timeout in seconds (default 5)

TEAM_MEMORY_TIMEZONE            IANA name such as Asia/Kolkata: what "today" and "13 December" mean, and the times
                                in answers (default UTC; read at call time). Events are always stored in UTC.

Optional Claude summaries (functions, read at call time):
TEAM_MEMORY_LLM_API_KEY             the team's own Anthropic key; unset = rules only, nothing is ever spent
TEAM_MEMORY_LLM_MODEL               model for the summaries (default claude-haiku-5-5)
TEAM_MEMORY_LLM_MONTHLY_BUDGET_USD  team-wide limit per UTC month (default 5; an invalid value means 0)
"""

from __future__ import annotations

import getpass
import math
import os
import re
from datetime import timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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

DEFAULT_LLM_MODEL = "claude-haiku-5-5"
DEFAULT_LLM_MONTHLY_BUDGET_USD = 5.0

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


def team_timezone() -> tzinfo:
    """The zone for days and displayed times. An unknown name raises: wrong days would go unnoticed."""
    name = (os.environ.get("TEAM_MEMORY_TIMEZONE") or "").strip()
    if not name or name.upper() == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError(f"TEAM_MEMORY_TIMEZONE={name!r} is not a known time zone; "
                         "use an IANA name such as Asia/Kolkata") from exc


def llm_api_key() -> str | None:
    """The only key that enables spending. Never falls back to ANTHROPIC_API_KEY, which Claude Code itself
    bills to. Never log, print, trace or store the returned value."""
    return (os.environ.get("TEAM_MEMORY_LLM_API_KEY") or "").strip() or None


def llm_model() -> str:
    return (os.environ.get("TEAM_MEMORY_LLM_MODEL") or "").strip() or DEFAULT_LLM_MODEL


def llm_monthly_budget() -> float:
    """USD per UTC month. Set but invalid, negative or non-finite = 0: a typo must never spend money."""
    raw = os.environ.get("TEAM_MEMORY_LLM_MONTHLY_BUDGET_USD")
    if raw is None:
        return DEFAULT_LLM_MONTHLY_BUDGET_USD
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0
