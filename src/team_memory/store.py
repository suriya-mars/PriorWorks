"""Shared team memory store: the backend-neutral API (`StoreAPI`) and its SQLite implementation.

Three layers, as in the design:
  1. private session history   -> every session/event is stored; owner always sees it
  2. team-shared knowledge     -> sessions with share="team" are visible to members of the
                                  same project (project-scoped), including their decision records
  3. retrieval interface       -> search.py / mcp_server.py, always filtered through
                                  `visible_sql()` for the requesting developer

Backends: `Store` (SQLite + FTS5, WAL mode; tests, demo, single machine) and
`store_pg.PgStore` (PostgreSQL 17 + pgvector; production). Both implement `StoreAPI`; pick one
with `open_store()`. Importing this module never imports psycopg.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
import threading
from array import array
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Protocol, Self, Sequence

from . import config
from .models import DecisionRecord, Developer, Event, Session, utcnow


class TeamFullError(RuntimeError):
    """Raised when adding a developer would exceed MAX_TEAM_SIZE."""


class PermissionDenied(RuntimeError):
    """Raised when a developer acts on a session they do not own."""


class NotFound(KeyError):
    pass


class StoreUnavailable(RuntimeError):
    """The storage backend cannot be reached, or its driver is not installed."""


class EmbeddingDimError(ValueError):
    """Wrong vector length, or the database dim differs from config with embeddings present."""


# ------------------------------------------------------------------------------ pure helpers
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_BAD_CHARS = re.compile("[\x00\ud800-\udfff]")
_FLOAT32_MAX = 3.4028234663852886e38


def _check_terms(terms: Any) -> None:
    if isinstance(terms, (str, bytes)):
        raise TypeError("terms must be a list of strings")


def fts_terms(terms: Iterable[str]) -> list[str]:
    """Search tokens: lowercase [A-Za-z0-9_]+ runs longer than one char, deduped, in input order."""
    _check_terms(terms)
    seen: list[str] = []
    for term in terms:
        for tok in _TOKEN_RE.findall(str(term).lower()):
            if len(tok) > 1 and tok not in seen:
                seen.append(tok)
    return seen


def fts_query(terms: Iterable[str]) -> str:
    """Safe FTS5 MATCH expression (OR of quoted terms); "" if no terms. SQLite-only."""
    return " OR ".join(f'"{t}"' for t in fts_terms(terms))


def sanitize_text(s: str) -> str:
    """Replace NUL and lone surrogates (rejected by Postgres) with U+FFFD."""
    if not isinstance(s, str):
        return s
    return _BAD_CHARS.sub("\ufffd", s)


def sanitize_obj(o: Any) -> Any:
    """sanitize_text applied recursively to every str in dicts/lists (keys too)."""
    if isinstance(o, str):
        return sanitize_text(o)
    if isinstance(o, dict):
        return {sanitize_obj(k): sanitize_obj(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize_obj(v) for v in o]
    return o


def to_utc_iso(value: str | datetime | None) -> str | None:
    """Parse ISO-8601 (accepts "Z"; naive means UTC) and return UTC ISO with offset +00:00."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        s = value.strip()
        if s[-1:] in ("Z", "z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError as exc:
            raise ValueError(f"invalid ISO-8601 timestamp: {value!r}") from exc
    else:
        raise ValueError(f"invalid timestamp: {value!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def validate_vector(vector: Sequence[float], dim: int) -> list[float]:
    """Length must equal dim (EmbeddingDimError); NaN/inf or a zero vector -> ValueError."""
    if isinstance(vector, (str, bytes)):
        raise ValueError("vector must be a sequence of numbers")
    try:
        vals = [float(x) for x in vector]
    except (TypeError, ValueError) as exc:
        raise ValueError("vector must be a sequence of numbers") from exc
    if len(vals) != dim:
        raise EmbeddingDimError(f"expected {dim} dimensions, got {len(vals)}")
    if not all(math.isfinite(v) and abs(v) <= _FLOAT32_MAX for v in vals):
        raise ValueError("vector contains NaN or infinite values")
    if not any(vals):
        raise ValueError("zero vector: cosine similarity is undefined")
    return vals


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def check_k(k: int) -> None:
    if not isinstance(k, int) or k < 1 or k > 1000:
        raise ValueError("k must be between 1 and 1000")


def check_ident(*values: Any) -> None:
    """Identifiers (session/developer/project ids) are never altered: NUL is an error."""
    for v in values:
        if isinstance(v, str) and "\x00" in v:
            raise ValueError(f"identifier contains a NUL byte: {v!r}")


def team_full_message(count: int, dev_id: str) -> str:
    return f"team already has {count} members (max {config.MAX_TEAM_SIZE}); cannot add {dev_id!r}"


def resolve_in(devs: Iterable[Developer], name: str) -> Developer | None:
    """Match a developer by id, full name, or first name (case-insensitive)."""
    if not name:
        return None
    key = name.strip().lower().removesuffix("'s").removesuffix("\u2019s")
    for dev in devs:
        if key in (dev.id, dev.name.lower(), (dev.name.lower().split() or [""])[0]):
            return dev
    return None


def is_pg_url(value: str | os.PathLike | None) -> bool:
    if value is None:
        return False
    return str(value).strip().lower().startswith(("postgresql://", "postgres://"))


def llm_spend_key(month: str) -> str:
    """schema_meta key of one month's spend; month must be YYYY-MM."""
    if not isinstance(month, str) or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError(f"month must be YYYY-MM, got {month!r}")
    return f"llm_spend:{month}"


def check_usd(usd: float) -> float:
    value = float(usd)
    if not math.isfinite(value):
        raise ValueError(f"usd must be a finite number, got {usd!r}")
    return value


# upsert_decision(record, resolve): `resolve(stored or None)` runs inside the write transaction, with the
# session's decision locked, and returns the record to write, or None to keep the stored one. Async hooks
# finish out of order, so "is mine newer?" must be decided under the same lock as the write.
ResolveDecision = Callable[["DecisionRecord | None"], "DecisionRecord | None"]


# ------------------------------------------------------------------------------ the API
class StoreAPI(Protocol):
    """Public API shared by `Store` (SQLite) and `store_pg.PgStore` (Postgres).

    Every read of developer activity takes a `requester` and applies the backend's
    `visible_sql()` inside the same SQL statement. The single-row getters (`get_session`,
    `get_events`, `count_events`, `get_decision`, `last_event`) are unfiltered: callers gate them
    with `can_view`. `all_session_ids`, `index_counts`, `stats` and the embedding jobs are backend
    jobs and are never exposed to users.
    """

    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: Any) -> None: ...

    # audit
    def audit(self, actor: str, action: str, target: str | None = None, detail: Any = None) -> None: ...
    def audit_entries(self, limit: int = 100) -> list[dict[str, Any]]: ...

    # developers / projects
    def team_size(self) -> int: ...
    def add_developer(self, dev_id: str, name: str | None = None, role: str = "", actor: str = "system") -> Developer: ...
    def remove_developer(self, dev_id: str, actor: str = "system") -> None: ...
    def get_developer(self, dev_id: str) -> Developer | None: ...
    def list_developers(self) -> list[Developer]: ...
    def resolve_developer(self, name: str) -> Developer | None: ...
    def add_member(self, project: str, dev_id: str) -> None: ...
    def projects_of(self, dev_id: str) -> list[str]: ...
    def members_of(self, project: str) -> list[str]: ...

    # visibility
    @staticmethod
    def visible_sql(alias: str = "s") -> str: ...
    def can_view(self, requester: str, session_id: str) -> bool: ...

    # sessions
    def upsert_session(self, session: Session) -> Session: ...
    def get_session(self, session_id: str) -> Session | None: ...
    def list_sessions(self, requester: str, developer_id: str | None = None,
                      project: str | None = None) -> list[Session]: ...
    def set_share(self, session_id: str, share: str, requester: str) -> Session: ...
    def delete_session(self, session_id: str, requester: str) -> None: ...

    # events
    def add_event(self, event: Event) -> Event: ...
    def get_events(self, session_id: str, from_seq: int | None = None,
                   limit: int | None = None) -> list[Event]: ...
    def count_events(self, session_id: str) -> int: ...
    def event_versions(self, requester: str) -> dict[str, int]: ...
    def last_event(self, session_id: str) -> Event | None: ...
    def query_events(self, requester: str, developer_id: str | None = None, project: str | None = None,
                     types: Iterable[str] | None = None, since: str | None = None, until: str | None = None,
                     session_id: str | None = None, file_path: str | None = None,
                     limit: int = 100, latest: bool = False) -> list[Event]: ...
    def search_events(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                      limit: int = 20) -> list[tuple[Event, float]]: ...

    # decisions
    def upsert_decision(self, record: DecisionRecord, resolve: ResolveDecision | None = None) -> DecisionRecord: ...
    def get_decision(self, session_id: str) -> DecisionRecord | None: ...
    def list_decisions(self, requester: str, developer_id: str | None = None,
                       project: str | None = None) -> list[DecisionRecord]: ...
    def search_decisions(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                         limit: int = 20) -> list[tuple[DecisionRecord, float]]: ...

    # backend jobs
    def all_session_ids(self) -> list[str]: ...
    def index_counts(self) -> dict[str, int]: ...
    def stats(self) -> dict[str, int]: ...

    # team-wide spend on optional Claude summaries; month = "YYYY-MM" (UTC)
    def llm_spend(self, month: str) -> float: ...
    def add_llm_spend(self, month: str, usd: float) -> float: ...

    # vectors
    def set_decision_embedding(self, decision_id: int, vector: Sequence[float], model: str | None = None) -> None: ...
    def get_decision_embedding(self, decision_id: int) -> list[float] | None: ...
    def decisions_missing_embedding(self, limit: int = 100) -> list[DecisionRecord]: ...
    def nearest_decisions(self, requester: str, vector: Sequence[float], k: int = 10,
                          project: str | None = None, developer_id: str | None = None,
                          exact: bool = False) -> list[tuple[DecisionRecord, float]]: ...


def open_store(url_or_path: str | os.PathLike | None = None, *, long_lived: bool = False) -> StoreAPI:
    """Open the configured backend: a postgresql:// URL -> PgStore, anything else -> SQLite Store.

    Never falls back from Postgres to SQLite: an unreachable server or a missing driver raises
    StoreUnavailable.
    """
    target: str | os.PathLike = config.db_target() if url_or_path is None else url_or_path
    if is_pg_url(target):
        try:
            from .store_pg import PgStore
        except ImportError as exc:
            root = (exc.name or "").split(".")[0]
            if root in ("psycopg", "psycopg_pool", "psycopg_binary", "psycopg_c"):
                raise StoreUnavailable("PostgreSQL backend requires: pip install -e .[pg]") from exc
            raise
        return PgStore(str(target), pool=long_lived)
    if url_or_path is None:
        return Store(config.db_path())
    return Store(target)


# ------------------------------------------------------------------------------ SQLite backend
_SCHEMA = """
CREATE TABLE IF NOT EXISTS developers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    joined_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS project_members (
    project TEXT NOT NULL,
    developer_id TEXT NOT NULL REFERENCES developers(id),
    PRIMARY KEY (project, developer_id)
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    developer_id TEXT NOT NULL REFERENCES developers(id),
    project TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    share TEXT NOT NULL DEFAULT 'private',
    title TEXT NOT NULL DEFAULT '',
    transcript_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_dev ON sessions(developer_id, project);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    developer_id TEXT NOT NULL,
    project TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts TEXT NOT NULL,
    type TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    tool TEXT,
    command TEXT,
    file_path TEXT,
    status TEXT,
    meta TEXT NOT NULL DEFAULT '{}',
    UNIQUE (session_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_events_dev_ts ON events(developer_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_file ON events(file_path);
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    text, event_id UNINDEXED, tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL UNIQUE REFERENCES sessions(id),
    developer_id TEXT NOT NULL,
    project TEXT NOT NULL,
    problem TEXT NOT NULL,
    verification TEXT NOT NULL,
    data TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS decisions_fts USING fts5(
    text, decision_id UNINDEXED, tokenize = 'porter unicode61'
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""

_EMBEDDING_COLUMNS = (("embedding", "BLOB"), ("embedding_model", "TEXT"), ("embedded_at", "TEXT"))


def _vec_to_blob(vec: Sequence[float]) -> bytes:
    arr = array("f", vec)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _blob_to_vec(blob: bytes) -> list[float]:
    arr = array("f")
    arr.frombytes(blob)
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def _row_to_event(row: sqlite3.Row) -> Event:
    return Event(
        id=row["id"], session_id=row["session_id"], developer_id=row["developer_id"],
        project=row["project"], seq=row["seq"], ts=row["ts"], type=row["type"],
        content=row["content"], tool=row["tool"], command=row["command"],
        file_path=row["file_path"], status=row["status"], meta=json.loads(row["meta"] or "{}"),
    )


def _row_to_session(row: sqlite3.Row) -> Session:
    return Session(
        id=row["id"], developer_id=row["developer_id"], project=row["project"],
        started_at=row["started_at"], ended_at=row["ended_at"], share=row["share"],
        title=row["title"], transcript_path=row["transcript_path"],
    )


def _row_to_decision(row: sqlite3.Row) -> DecisionRecord:
    rec = DecisionRecord.from_dict(json.loads(row["data"]))
    rec.id = row["id"]
    return rec


def clean_event(event: Event) -> Event:
    """Validate identifiers, sanitize text and normalise ts in place (shared by both backends)."""
    check_ident(event.session_id, event.developer_id, event.project)
    event.ts = to_utc_iso(event.ts)
    event.content = sanitize_text(event.content or "")
    event.tool = sanitize_text(event.tool)
    event.command = sanitize_text(event.command)
    event.file_path = sanitize_text(event.file_path)
    event.status = sanitize_text(event.status)
    event.meta = sanitize_obj(event.meta or {})
    return event


def clean_session(session: Session) -> Session:
    check_ident(session.id, session.developer_id, session.project)
    if session.share not in config.SHARE_MODES:
        raise ValueError(f"share must be one of {config.SHARE_MODES}")
    return Session(
        id=session.id, developer_id=session.developer_id, project=session.project,
        started_at=to_utc_iso(session.started_at), ended_at=to_utc_iso(session.ended_at),
        share=session.share, title=sanitize_text(session.title or ""),
        transcript_path=sanitize_text(session.transcript_path),
    )


def clean_decision(record: DecisionRecord) -> tuple[dict[str, Any], str]:
    """Sanitize a decision in place; returns (data dict without id, search_text)."""
    check_ident(record.session_id, record.developer_id, record.project)
    record.created_at = to_utc_iso(record.created_at)
    data = sanitize_obj(record.to_dict())
    data.pop("id", None)
    clean = DecisionRecord.from_dict(data)
    for name in DecisionRecord.__dataclass_fields__:
        if name != "id":
            setattr(record, name, getattr(clean, name))
    return data, clean.search_text()


def event_fts_text(event: Event) -> str:
    return " ".join(p for p in (event.content, event.command, event.file_path) if p)


class Store:
    """SQLite backend. `conn` and `tx()` are SQLite internals, not part of StoreAPI."""

    def __init__(self, path: str | Path | None = None):
        if is_pg_url(path):
            raise ValueError("use open_store() for PostgreSQL URLs")
        self.path = str(path) if path is not None else str(config.db_path())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._depth = 0
        # isolation_level=None: transactions are explicit (BEGIN IMMEDIATE in tx()), so a
        # COUNT/MAX read and the INSERT that depends on it are always in the same transaction.
        self.conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA foreign_keys = ON")
            if self.path != ":memory:":
                self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.executescript(_SCHEMA)
            self._migrate()
        except BaseException:
            self.conn.close()
            raise

    def _migrate(self) -> None:
        """Idempotent: embedding columns + embedding_dim check (same rule as Postgres)."""
        dim = config.EMBEDDING_DIM
        with self.tx() as c:
            cols = {r["name"] for r in c.execute("PRAGMA table_info(decisions)").fetchall()}
            for name, typ in _EMBEDDING_COLUMNS:
                if name not in cols:
                    c.execute(f"ALTER TABLE decisions ADD COLUMN {name} {typ}")
            row = c.execute("SELECT value FROM schema_meta WHERE key = 'embedding_dim'").fetchone()
            if row is None:
                c.execute("INSERT INTO schema_meta (key, value) VALUES ('embedding_dim', ?)", (str(dim),))
            elif int(row["value"]) != dim:
                if c.execute("SELECT 1 FROM decisions WHERE embedding IS NOT NULL LIMIT 1").fetchone():
                    raise EmbeddingDimError(
                        f"database has vector({row['value']}) embeddings; TEAM_MEMORY_EMBEDDING_DIM={dim}")
                c.execute("UPDATE schema_meta SET value = ? WHERE key = 'embedding_dim'", (str(dim),))

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Write transaction. BEGIN IMMEDIATE takes the write lock *before* any read."""
        with self._lock:
            if self._depth:
                self._depth += 1
                try:
                    yield self.conn
                finally:
                    self._depth -= 1
                return
            self.conn.execute("BEGIN IMMEDIATE")
            self._depth = 1
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                try:
                    self.conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                self._depth = 0

    def _all(self, sql: str, params: Any = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def _one(self, sql: str, params: Any = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    # ------------------------------------------------------------------ audit
    @staticmethod
    def _audit(c: sqlite3.Connection, actor: str, action: str, target: str | None, detail: Any) -> None:
        c.execute(
            "INSERT INTO audit_log (ts, actor, action, target, detail) VALUES (?,?,?,?,?)",
            (to_utc_iso(utcnow()), sanitize_text(actor), sanitize_text(action), sanitize_text(target),
             json.dumps(sanitize_obj(detail)) if detail is not None else None),
        )

    def audit(self, actor: str, action: str, target: str | None = None, detail: Any = None) -> None:
        with self.tx() as c:
            self._audit(c, actor, action, target, detail)

    def audit_entries(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._all("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    # ------------------------------------------------------------- developers
    def team_size(self) -> int:
        return self._one("SELECT COUNT(*) FROM developers")[0]

    def add_developer(self, dev_id: str, name: str | None = None, role: str = "", actor: str = "system") -> Developer:
        dev_id = config.slugify(dev_id)
        with self.tx() as c:
            row = c.execute("SELECT * FROM developers WHERE id = ?", (dev_id,)).fetchone()
            if row:
                return Developer(**dict(row))
            count = c.execute("SELECT COUNT(*) FROM developers").fetchone()[0]
            if count >= config.MAX_TEAM_SIZE:
                raise TeamFullError(team_full_message(count, dev_id))
            dev = Developer(id=dev_id, name=sanitize_text(name or dev_id.replace("-", " ").title()),
                            role=sanitize_text(role or ""))
            dev.joined_at = to_utc_iso(dev.joined_at)
            c.execute("INSERT INTO developers (id, name, role, joined_at) VALUES (?,?,?,?)",
                      (dev.id, dev.name, dev.role, dev.joined_at))
            self._audit(c, actor, "add_developer", dev_id, None)
        return dev

    def remove_developer(self, dev_id: str, actor: str = "system") -> None:
        """Remove a developer and all of their data (deletion support)."""
        for s in self.list_sessions(dev_id, developer_id=dev_id):
            self.delete_session(s.id, dev_id)
        with self.tx() as c:
            c.execute("DELETE FROM project_members WHERE developer_id = ?", (dev_id,))
            c.execute("DELETE FROM developers WHERE id = ?", (dev_id,))
            self._audit(c, actor, "remove_developer", dev_id, None)

    def get_developer(self, dev_id: str) -> Developer | None:
        row = self._one("SELECT * FROM developers WHERE id = ?", (dev_id,))
        return Developer(**dict(row)) if row else None

    def list_developers(self) -> list[Developer]:
        return [Developer(**dict(r)) for r in self._all("SELECT * FROM developers ORDER BY id")]

    def resolve_developer(self, name: str) -> Developer | None:
        """Match a developer by id, full name, or first name (case-insensitive)."""
        return resolve_in(self.list_developers(), name)

    # --------------------------------------------------------------- projects
    def add_member(self, project: str, dev_id: str) -> None:
        check_ident(project, dev_id)
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO project_members (project, developer_id) VALUES (?,?)", (project, dev_id))

    def projects_of(self, dev_id: str) -> list[str]:
        rows = self._all("SELECT project FROM project_members WHERE developer_id = ? ORDER BY project", (dev_id,))
        return [r[0] for r in rows]

    def members_of(self, project: str) -> list[str]:
        rows = self._all("SELECT developer_id FROM project_members WHERE project = ? ORDER BY developer_id",
                         (project,))
        return [r[0] for r in rows]

    # ------------------------------------------------------------- visibility
    @staticmethod
    def visible_sql(alias: str = "s") -> str:
        """SQL predicate on a sessions alias; bind :requester."""
        return (
            f"({alias}.developer_id = :requester OR ({alias}.share = 'team' AND {alias}.project IN "
            f"(SELECT project FROM project_members WHERE developer_id = :requester)))"
        )

    def can_view(self, requester: str, session_id: str) -> bool:
        row = self._one(f"SELECT 1 FROM sessions s WHERE s.id = :sid AND {self.visible_sql()}",
                        {"sid": session_id, "requester": requester})
        return row is not None

    # --------------------------------------------------------------- sessions
    def upsert_session(self, session: Session) -> Session:
        s = clean_session(session)
        with self.tx() as c:
            c.execute(
                """INSERT INTO sessions (id, developer_id, project, started_at, ended_at, share, title, transcript_path)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                     ended_at = COALESCE(excluded.ended_at, sessions.ended_at),
                     title = CASE WHEN sessions.title = '' THEN excluded.title ELSE sessions.title END,
                     transcript_path = COALESCE(excluded.transcript_path, sessions.transcript_path)""",
                (s.id, s.developer_id, s.project, s.started_at, s.ended_at, s.share, s.title, s.transcript_path),
            )
            c.execute("INSERT OR IGNORE INTO project_members (project, developer_id) VALUES (?,?)",
                      (s.project, s.developer_id))
        return self.get_session(s.id)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> Session | None:
        row = self._one("SELECT * FROM sessions WHERE id = ?", (session_id,))
        return _row_to_session(row) if row else None

    def list_sessions(self, requester: str, developer_id: str | None = None, project: str | None = None) -> list[Session]:
        sql = f"SELECT s.* FROM sessions s WHERE {self.visible_sql()}"
        params: dict[str, Any] = {"requester": requester}
        if developer_id:
            sql += " AND s.developer_id = :dev"
            params["dev"] = developer_id
        if project:
            sql += " AND s.project = :project"
            params["project"] = project
        sql += " ORDER BY s.started_at, s.id"
        return [_row_to_session(r) for r in self._all(sql, params)]

    def _owned_session(self, c: sqlite3.Connection, session_id: str, requester: str) -> None:
        row = c.execute("SELECT developer_id FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not row:
            raise NotFound(session_id)
        if row["developer_id"] != requester:
            raise PermissionDenied(f"{requester} does not own session {session_id}")

    def set_share(self, session_id: str, share: str, requester: str) -> Session:
        if share not in config.SHARE_MODES:
            raise ValueError(f"share must be one of {config.SHARE_MODES}")
        with self.tx() as c:
            self._owned_session(c, session_id, requester)
            c.execute("UPDATE sessions SET share = ? WHERE id = ?", (share, session_id))
            self._audit(c, requester, "set_share", session_id, {"share": share})
        return self.get_session(session_id)  # type: ignore[return-value]

    def delete_session(self, session_id: str, requester: str) -> None:
        with self.tx() as c:
            self._owned_session(c, session_id, requester)
            c.execute(
                "DELETE FROM events_fts WHERE event_id IN (SELECT id FROM events WHERE session_id = ?)", (session_id,)
            )
            c.execute(
                "DELETE FROM decisions_fts WHERE decision_id IN (SELECT id FROM decisions WHERE session_id = ?)",
                (session_id,),
            )
            c.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
            c.execute("DELETE FROM decisions WHERE session_id = ?", (session_id,))
            c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._audit(c, requester, "delete_session", session_id, None)

    # ----------------------------------------------------------------- events
    def add_event(self, event: Event) -> Event:
        clean_event(event)
        with self.tx() as c:
            if not c.execute("SELECT 1 FROM sessions WHERE id = ?", (event.session_id,)).fetchone():
                raise NotFound(event.session_id)
            if event.seq is None:
                row = c.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE session_id = ?",
                                (event.session_id,)).fetchone()
                event.seq = row[0]
            try:
                cur = c.execute(
                    """INSERT INTO events (session_id, developer_id, project, seq, ts, type, content, tool,
                                           command, file_path, status, meta)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (event.session_id, event.developer_id, event.project, event.seq, event.ts, event.type,
                     event.content, event.tool, event.command, event.file_path, event.status,
                     json.dumps(event.meta)),
                )
            except sqlite3.IntegrityError as exc:
                if "UNIQUE" in str(exc).upper():
                    raise ValueError(f"duplicate seq {event.seq} for session {event.session_id}") from exc
                raise
            event.id = cur.lastrowid
            c.execute("INSERT INTO events_fts (text, event_id) VALUES (?, ?)", (event_fts_text(event), event.id))
        return event

    def get_events(self, session_id: str, from_seq: int | None = None, limit: int | None = None) -> list[Event]:
        """Events by seq: all of them, or at most `limit` starting at `from_seq`."""
        sql, params = "SELECT * FROM events WHERE session_id = :sid", {"sid": session_id}
        if from_seq is not None:
            sql += " AND seq >= :from_seq"
            params["from_seq"] = from_seq
        sql += " ORDER BY seq"
        if limit is not None:
            sql += " LIMIT :limit"
            params["limit"] = limit
        return [_row_to_event(r) for r in self._all(sql, params)]

    def count_events(self, session_id: str) -> int:
        return self._one("SELECT COUNT(*) FROM events WHERE session_id = ?", (session_id,))[0]

    def event_versions(self, requester: str) -> dict[str, int]:
        """Per visible session the id of its event with the highest seq (0 without events): changes whenever
        an event is appended, or the session is deleted and recorded again."""
        rows = self._all(
            "SELECT s.id, COALESCE((SELECT e.id FROM events e WHERE e.session_id = s.id "
            f"ORDER BY e.seq DESC LIMIT 1), 0) FROM sessions s WHERE {self.visible_sql()}", {"requester": requester})
        return {r[0]: r[1] for r in rows}

    def last_event(self, session_id: str) -> Event | None:
        row = self._one("SELECT * FROM events WHERE session_id = ? ORDER BY seq DESC LIMIT 1", (session_id,))
        return _row_to_event(row) if row else None

    def query_events(
        self,
        requester: str,
        developer_id: str | None = None,
        project: str | None = None,
        types: Iterable[str] | None = None,
        since: str | None = None,
        until: str | None = None,
        session_id: str | None = None,
        file_path: str | None = None,
        limit: int = 100,
        latest: bool = False,
    ) -> list[Event]:
        """Visible events, oldest first. With `latest`, `limit` keeps the newest ones instead of the oldest."""
        sql = f"SELECT e.* FROM events e JOIN sessions s ON s.id = e.session_id WHERE {self.visible_sql()}"
        params: dict[str, Any] = {"requester": requester, "limit": limit}
        if developer_id:
            sql += " AND e.developer_id = :dev"
            params["dev"] = developer_id
        if project:
            sql += " AND e.project = :project"
            params["project"] = project
        if types:
            types = list(types)
            sql += f" AND e.type IN ({','.join(':t' + str(i) for i in range(len(types)))})"
            params.update({f"t{i}": t for i, t in enumerate(types)})
        if since:
            sql += " AND e.ts >= :since"
            params["since"] = to_utc_iso(since)
        if until:
            sql += " AND e.ts < :until"
            params["until"] = to_utc_iso(until)
        if session_id:
            sql += " AND e.session_id = :sid"
            params["sid"] = session_id
        if file_path:
            sql += " AND REPLACE(e.file_path, '\\', '/') LIKE :fp"
            params["fp"] = "%" + sanitize_text(file_path).replace("\\", "/")
        d = " DESC" if latest else ""
        sql += f" ORDER BY e.ts{d}, e.session_id{d}, e.seq{d} LIMIT :limit"
        rows = self._all(sql, params)
        return [_row_to_event(r) for r in (reversed(rows) if latest else rows)]

    def search_events(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                      limit: int = 20) -> list[tuple[Event, float]]:
        """FTS5 search over event text. Returns (event, score), higher score = better, best first."""
        toks = fts_terms(terms)
        if not toks:
            return []
        sql = (
            "SELECT e.*, -bm25(events_fts) AS score FROM events_fts f "
            "JOIN events e ON e.id = f.event_id JOIN sessions s ON s.id = e.session_id "
            f"WHERE events_fts MATCH :match AND {self.visible_sql()}"
        )
        params: dict[str, Any] = {"match": fts_query(toks), "requester": requester, "limit": limit}
        if developer_id:
            sql += " AND e.developer_id = :dev"
            params["dev"] = developer_id
        sql += " ORDER BY score DESC, e.id LIMIT :limit"
        return [(_row_to_event(r), r["score"]) for r in self._all(sql, params)]

    # -------------------------------------------------------------- decisions
    def upsert_decision(self, record: DecisionRecord, resolve: ResolveDecision | None = None) -> DecisionRecord:
        with self.tx() as c:
            if resolve is not None:
                stored = self.get_decision(record.session_id)
                chosen = resolve(stored)
                if chosen is None:
                    return stored if stored is not None else record
                record = chosen
            data, search_text = clean_decision(record)
            payload = json.dumps(data)
            old = c.execute("SELECT id, data FROM decisions WHERE session_id = ?", (record.session_id,)).fetchone()
            if old:
                stale = DecisionRecord.from_dict(json.loads(old["data"])).search_text() != search_text
                c.execute("DELETE FROM decisions_fts WHERE decision_id = ?", (old["id"],))
                c.execute(
                    "UPDATE decisions SET problem=?, verification=?, data=?, created_at=? WHERE id=?",
                    (record.problem, record.verification, payload, record.created_at, old["id"]),
                )
                if stale:
                    c.execute("UPDATE decisions SET embedding=NULL, embedding_model=NULL, embedded_at=NULL "
                              "WHERE id=?", (old["id"],))
                record.id = old["id"]
            else:
                cur = c.execute(
                    """INSERT INTO decisions (session_id, developer_id, project, problem, verification, data, created_at)
                       VALUES (?,?,?,?,?,?,?)""",
                    (record.session_id, record.developer_id, record.project, record.problem,
                     record.verification, payload, record.created_at),
                )
                record.id = cur.lastrowid
            c.execute("INSERT INTO decisions_fts (text, decision_id) VALUES (?, ?)", (search_text, record.id))
        return record

    def get_decision(self, session_id: str) -> DecisionRecord | None:
        row = self._one("SELECT id, data FROM decisions WHERE session_id = ?", (session_id,))
        return _row_to_decision(row) if row else None

    def list_decisions(self, requester: str, developer_id: str | None = None,
                       project: str | None = None) -> list[DecisionRecord]:
        sql = (f"SELECT d.id, d.data FROM decisions d JOIN sessions s ON s.id = d.session_id "
               f"WHERE {self.visible_sql()}")
        params: dict[str, Any] = {"requester": requester}
        if developer_id:
            sql += " AND d.developer_id = :dev"
            params["dev"] = developer_id
        if project:
            sql += " AND d.project = :project"
            params["project"] = project
        sql += " ORDER BY d.created_at, d.id"
        return [_row_to_decision(r) for r in self._all(sql, params)]

    def search_decisions(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                         limit: int = 20) -> list[tuple[DecisionRecord, float]]:
        toks = fts_terms(terms)
        if not toks:
            return []
        sql = (
            "SELECT d.id, d.data, -bm25(decisions_fts) AS score FROM decisions_fts f "
            "JOIN decisions d ON d.id = f.decision_id JOIN sessions s ON s.id = d.session_id "
            f"WHERE decisions_fts MATCH :match AND {self.visible_sql()}"
        )
        params: dict[str, Any] = {"match": fts_query(toks), "requester": requester, "limit": limit}
        if developer_id:
            sql += " AND d.developer_id = :dev"
            params["dev"] = developer_id
        sql += " ORDER BY score DESC, d.id LIMIT :limit"
        return [(_row_to_decision(r), r["score"]) for r in self._all(sql, params)]

    # ---------------------------------------------------------- backend jobs
    def all_session_ids(self) -> list[str]:
        return [r[0] for r in self._all("SELECT id FROM sessions ORDER BY started_at, id")]

    def index_counts(self) -> dict[str, int]:
        q = lambda sql: self._one(sql)[0]  # noqa: E731
        return {
            "events": q("SELECT COUNT(*) FROM events"),
            "events_indexed": q("SELECT COUNT(*) FROM events_fts"),
            "decisions": q("SELECT COUNT(*) FROM decisions"),
            "decisions_indexed": q("SELECT COUNT(*) FROM decisions_fts"),
        }

    def stats(self) -> dict[str, int]:
        q = lambda sql: self._one(sql)[0]  # noqa: E731
        return {
            "developers": q("SELECT COUNT(*) FROM developers"),
            "sessions": q("SELECT COUNT(*) FROM sessions"),
            "shared_sessions": q("SELECT COUNT(*) FROM sessions WHERE share = 'team'"),
            "events": q("SELECT COUNT(*) FROM events"),
            "decisions": q("SELECT COUNT(*) FROM decisions"),
        }

    # -------------------------------------------------------------- llm spend
    def llm_spend(self, month: str) -> float:
        row = self._one("SELECT value FROM schema_meta WHERE key = ?", (llm_spend_key(month),))
        return float(row["value"]) if row else 0.0

    def add_llm_spend(self, month: str, usd: float) -> float:
        """Atomically add `usd` (negative to settle a reservation); returns the new total, never below 0."""
        params = {"k": llm_spend_key(month), "u": check_usd(usd)}
        with self.tx() as c:
            row = c.execute(
                "INSERT INTO schema_meta (key, value) VALUES (:k, printf('%.10f', max(0.0, :u))) "
                "ON CONFLICT(key) DO UPDATE SET "
                "value = printf('%.10f', max(0.0, CAST(schema_meta.value AS REAL) + :u)) RETURNING value",
                params).fetchall()[0]
        return float(row["value"])

    # ---------------------------------------------------------------- vectors
    def set_decision_embedding(self, decision_id: int, vector: Sequence[float], model: str | None = None) -> None:
        vec = validate_vector(vector, config.EMBEDDING_DIM)
        with self.tx() as c:
            cur = c.execute(
                "UPDATE decisions SET embedding = ?, embedding_model = ?, embedded_at = ? WHERE id = ?",
                (_vec_to_blob(vec), sanitize_text(model), to_utc_iso(utcnow()), decision_id),
            )
            if cur.rowcount == 0:
                raise NotFound(decision_id)

    def get_decision_embedding(self, decision_id: int) -> list[float] | None:
        row = self._one("SELECT embedding FROM decisions WHERE id = ?", (decision_id,))
        if row is None or row["embedding"] is None:
            return None
        return _blob_to_vec(row["embedding"])

    def decisions_missing_embedding(self, limit: int = 100) -> list[DecisionRecord]:
        rows = self._all("SELECT id, data FROM decisions WHERE embedding IS NULL ORDER BY id LIMIT ?", (limit,))
        return [_row_to_decision(r) for r in rows]

    def nearest_decisions(self, requester: str, vector: Sequence[float], k: int = 10,
                          project: str | None = None, developer_id: str | None = None,
                          exact: bool = False) -> list[tuple[DecisionRecord, float]]:
        """Brute-force cosine over visible, in-scope decisions (visibility applied in SQL)."""
        q = validate_vector(vector, config.EMBEDDING_DIM)
        check_k(k)
        q32 = list(array("f", q))  # same precision as pgvector
        sql = (f"SELECT d.id, d.data, d.embedding FROM decisions d JOIN sessions s ON s.id = d.session_id "
               f"WHERE d.embedding IS NOT NULL AND {self.visible_sql()}")
        params: dict[str, Any] = {"requester": requester}
        if project:
            sql += " AND d.project = :project"
            params["project"] = project
        if developer_id:
            sql += " AND d.developer_id = :dev"
            params["dev"] = developer_id
        scored = []
        for r in self._all(sql, params):
            scored.append((cosine(q32, _blob_to_vec(r["embedding"])), r["id"], r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(_row_to_decision(r), sim) for sim, _, r in scored[:k]]
