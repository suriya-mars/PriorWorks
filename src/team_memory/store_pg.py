"""PostgreSQL 17 + pgvector backend (`PgStore`), implementing `store.StoreAPI`.

Same semantics as the SQLite `Store`:
  * every read of developer activity joins `sessions s` and applies `visible_sql()` for the
    requester inside the same SQL statement (including `nearest_decisions`): no post-filtering;
  * team cap (20) under concurrent processes: advisory lock + COUNT in one READ COMMITTED
    transaction, plus a BEFORE INSERT trigger so raw SQL inserts obey the cap too;
  * per-session `seq` without duplicates: `SELECT ... FOR UPDATE` on the session row first;
  * full-text search over a generated `tsvector` (non-alphanumerics split like FTS5 unicode61),
    BM25-like score (sum of idf x length-normalised ts_rank), higher = better;
  * decision embeddings in a nullable `vector(EMBEDDING_DIM)` column with an HNSW cosine index.
    Vectors travel as text literals '[v1,...]'::vector, so neither the pgvector package nor numpy
    is needed. No embedding model is chosen or called here.

Never falls back to SQLite: an unreachable server raises StoreUnavailable.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Iterator, Self, Sequence

import psycopg
from psycopg import errors, sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from . import config
from .models import DecisionRecord, Developer, Event, Session, utcnow
from .store import (
    EmbeddingDimError, NotFound, PermissionDenied, ResolveDecision, StoreUnavailable, TeamFullError, check_ident,
    check_k, check_usd, clean_decision, clean_event, clean_session, fts_terms, llm_spend_key, resolve_in,
    sanitize_obj, sanitize_text,
    team_full_message, to_utc_iso, validate_vector,
)

SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

# Advisory-lock keys. Each schema is its own team store, so the team-cap and migration locks are
# per schema (derived from its name): one team's cap lock never blocks another schema's writers.
# Only CREATE EXTENSION (database-wide) uses a global key.
EXTENSION_LOCK_KEY = 0x7EA3_0001


def _lock_key(purpose: str, schema: str) -> int:
    digest = hashlib.sha256(f"team_memory:{purpose}:{schema}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)  # bigint for pg_advisory_xact_lock(bigint)


def team_cap_lock_key(schema: str) -> int:
    """Advisory-lock key serialising add_developer (and the cap trigger) for one schema's team."""
    return _lock_key("team_cap", schema)


def migration_lock_key(schema: str) -> int:
    """Advisory-lock key serialising migrations / embedding-dim changes of one schema."""
    return _lock_key("migration", schema)

_HNSW_INDEX = ("CREATE INDEX IF NOT EXISTS idx_decisions_embedding ON decisions USING hnsw "
               "(embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")

# Postgres caps a tsvector at 1 MB and would reject the whole INSERT (losing the event). Only the
# first TSV_MAX_CHARS characters are indexed (<= ~800 KB of tsvector even for 4-byte chars); the
# full text is always stored. The collector clips tool output to 4000 chars, so real rows never hit it.
TSV_MAX_CHARS = 100_000

# Per-handle auto-ANALYZE: (1) on writes, first after ANALYZE_FIRST_AT written rows, then each
# time the count doubles (200, 400, 800, ..., 3200, 6400, ...; unbounded); (2) before reads
# (`_fresh_stats`), when rows written since the last ANALYZE reach STALE_FRACTION of the row
# count the planner saw then (at least STALE_MIN_ROWS). ANALYZE samples <= 30k rows: cheap.
ANALYZE_FIRST_AT = 200
STALE_FRACTION = 0.2
STALE_MIN_ROWS = 100

# v1 = the schema in docs/PLAN.md §9.4. Placeholders: __EMBEDDING_DIM__, __TSV_CHARS__.
_V1 = """
CREATE TABLE IF NOT EXISTS schema_meta (key text PRIMARY KEY, value text NOT NULL);
CREATE TABLE IF NOT EXISTS developers (
    id text PRIMARY KEY, name text NOT NULL, role text NOT NULL DEFAULT '',
    joined_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS project_members (
    project text NOT NULL, developer_id text NOT NULL REFERENCES developers(id),
    PRIMARY KEY (project, developer_id));
CREATE INDEX IF NOT EXISTS idx_members_dev ON project_members(developer_id);
CREATE TABLE IF NOT EXISTS sessions (
    id text PRIMARY KEY, developer_id text NOT NULL REFERENCES developers(id),
    project text NOT NULL, started_at timestamptz NOT NULL, ended_at timestamptz,
    share text NOT NULL DEFAULT 'private' CHECK (share IN ('private','team')),
    title text NOT NULL DEFAULT '', transcript_path text);
CREATE INDEX IF NOT EXISTS idx_sessions_dev ON sessions(developer_id, project);
CREATE INDEX IF NOT EXISTS idx_sessions_team ON sessions(project) WHERE share = 'team';
CREATE TABLE IF NOT EXISTS events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    developer_id text NOT NULL, project text NOT NULL, seq integer NOT NULL, ts timestamptz NOT NULL,
    type text NOT NULL, content text NOT NULL DEFAULT '', tool text, command text, file_path text, status text,
    meta json NOT NULL DEFAULT '{}',
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, regexp_replace(
        left(coalesce(content,'') || ' ' || coalesce(command,'') || ' ' || coalesce(file_path,''), __TSV_CHARS__),
        '[^[:alnum:]]+', ' ', 'g'))) STORED,
    UNIQUE (session_id, seq));
CREATE INDEX IF NOT EXISTS idx_events_dev_ts ON events(developer_id, ts);
CREATE INDEX IF NOT EXISTS idx_events_file ON events(file_path);
CREATE INDEX IF NOT EXISTS idx_events_tsv ON events USING gin (tsv);
CREATE TABLE IF NOT EXISTS decisions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL UNIQUE REFERENCES sessions(id) ON DELETE CASCADE,
    developer_id text NOT NULL, project text NOT NULL, problem text NOT NULL, verification text NOT NULL,
    data json NOT NULL, search_text text NOT NULL, created_at timestamptz NOT NULL,
    embedding vector(__EMBEDDING_DIM__), embedding_model text, embedded_at timestamptz,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig,
        regexp_replace(left(search_text, __TSV_CHARS__), '[^[:alnum:]]+', ' ', 'g'))) STORED);
CREATE INDEX IF NOT EXISTS idx_decisions_tsv ON decisions USING gin (tsv);
""" + _HNSW_INDEX + """;
CREATE TABLE IF NOT EXISTS audit_log (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, ts timestamptz NOT NULL,
    actor text NOT NULL, action text NOT NULL, target text, detail text);
"""

MIGRATIONS: list[tuple[int, str]] = [(1, _V1)]
LATEST_VERSION = MIGRATIONS[-1][0]

# Re-created on every migration run with the current cap. Placeholders: __SCHEMA__, __CAP__, __LOCK__.
_TEAM_CAP_FN = """
CREATE OR REPLACE FUNCTION __SCHEMA__.enforce_team_cap() RETURNS trigger LANGUAGE plpgsql AS $fn$
BEGIN
    PERFORM pg_advisory_xact_lock(__LOCK__);
    IF EXISTS (SELECT 1 FROM __SCHEMA__.developers WHERE id = NEW.id) THEN
        RETURN NEW;  -- lets INSERT ... ON CONFLICT DO NOTHING proceed
    END IF;
    IF (SELECT count(*) FROM __SCHEMA__.developers) >= __CAP__ THEN
        RAISE EXCEPTION 'team_full' USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END
$fn$;
CREATE OR REPLACE TRIGGER trg_team_cap BEFORE INSERT ON __SCHEMA__.developers
    FOR EACH ROW EXECUTE FUNCTION __SCHEMA__.enforce_team_cap();

-- add_event in one round trip. Each statement of a VOLATILE plpgsql function takes a fresh
-- READ COMMITTED snapshot, so MAX(seq) is read only after the session row lock is held.
CREATE OR REPLACE FUNCTION __SCHEMA__.tm_add_event(
    p_sid text, p_dev text, p_project text, p_seq integer, p_ts timestamptz, p_type text, p_content text,
    p_tool text, p_command text, p_fp text, p_status text, p_meta json, OUT o_id bigint, OUT o_seq integer)
LANGUAGE plpgsql VOLATILE AS $fn$
BEGIN
    PERFORM 1 FROM __SCHEMA__.sessions WHERE id = p_sid FOR UPDATE;
    IF NOT FOUND THEN
        RETURN;  -- o_id IS NULL -> NotFound
    END IF;
    INSERT INTO __SCHEMA__.events (session_id, developer_id, project, seq, ts, type, content, tool,
                                   command, file_path, status, meta)
    VALUES (p_sid, p_dev, p_project,
            COALESCE(p_seq, (SELECT COALESCE(MAX(seq), 0) + 1 FROM __SCHEMA__.events WHERE session_id = p_sid)),
            p_ts, p_type, p_content, p_tool, p_command, p_fp, p_status, p_meta)
    RETURNING id, seq INTO o_id, o_seq;
END
$fn$;
"""

_EV_COLS = ("e.id, e.session_id, e.developer_id, e.project, e.seq, e.ts, e.type, e.content, e.tool, "
            "e.command, e.file_path, e.status, e.meta::text AS meta")
_SESS_COLS = "s.id, s.developer_id, s.project, s.started_at, s.ended_at, s.share, s.title, s.transcript_path"
_SESS_RET = "id, developer_id, project, started_at, ended_at, share, title, transcript_path"
_DEC_COLS = "d.id, d.data::text AS data"


# ------------------------------------------------------------------------------ row mapping
def _event(r: dict) -> Event:
    return Event(
        id=r["id"], session_id=r["session_id"], developer_id=r["developer_id"], project=r["project"],
        seq=r["seq"], ts=to_utc_iso(r["ts"]), type=r["type"], content=r["content"], tool=r["tool"],
        command=r["command"], file_path=r["file_path"], status=r["status"],
        meta=json.loads(r["meta"]) if isinstance(r["meta"], str) else (r["meta"] or {}),
    )


def _session(r: dict) -> Session:
    return Session(
        id=r["id"], developer_id=r["developer_id"], project=r["project"],
        started_at=to_utc_iso(r["started_at"]), ended_at=to_utc_iso(r["ended_at"]), share=r["share"],
        title=r["title"], transcript_path=r["transcript_path"],
    )


def _decision(r: dict) -> DecisionRecord:
    data = r["data"]
    rec = DecisionRecord.from_dict(json.loads(data) if isinstance(data, str) else data)
    rec.id = r["id"]
    return rec


def _developer(r: dict) -> Developer:
    return Developer(id=r["id"], name=r["name"], role=r["role"], joined_at=to_utc_iso(r["joined_at"]))


def _vec_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vec) + "]"


def _parse_vec(text: str) -> list[float]:
    body = text.strip().strip("[]")
    return [float(x) for x in body.split(",")] if body else []


def _version_tuple(v: str | None) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", v or "0"))[:3] or (0,)


def _declared_dim(type_name: str | None) -> int | None:
    m = re.search(r"\((\d+)\)", type_name or "")
    return int(m.group(1)) if m else None


class PgStore:
    """Postgres backend; implements StoreAPI (same signatures and semantics as `store.Store`)."""

    def __init__(self, url: str, *, schema: str | None = None, pool: bool = False,
                 min_size: int = 1, max_size: int = 4, connect_timeout: int | None = None,
                 statement_timeout_ms: int | None = None):
        self.schema = schema or config.PG_SCHEMA
        if not SCHEMA_RE.match(self.schema):
            raise ValueError(f"invalid schema name {self.schema!r} (must match {SCHEMA_RE.pattern})")
        # libpq accepts only a lowercase scheme; store.is_pg_url() is case-insensitive
        url = re.sub(r"^\s*(postgres(?:ql)?)://", lambda m: m.group(1).lower() + "://", url, flags=re.IGNORECASE)
        self._url = url
        try:
            info = conninfo_to_dict(url)
        except psycopg.Error:
            raise ValueError("invalid PostgreSQL URL") from None
        self._password = info.get("password") or ""
        self._where = f"{info.get('host') or 'localhost'}:{info.get('port') or 5432}/{info.get('dbname') or ''}"
        # "localhost" resolves to ::1 first; on Windows a refused loopback connect costs ~2 s before
        # libpq falls back to 127.0.0.1 (the compose file binds IPv4 loopback). Try IPv4 first.
        self._conn_kwargs: dict[str, Any] = {}
        if (info.get("host") or "").lower() == "localhost" and not info.get("hostaddr"):
            self._conn_kwargs["host"] = "127.0.0.1,::1"
        self._connect_timeout = int(connect_timeout if connect_timeout is not None else config.PG_CONNECT_TIMEOUT)
        self._statement_timeout_ms = int(statement_timeout_ms if statement_timeout_ms is not None
                                         else (30_000 if pool else 10_000))
        self._lock = threading.RLock()
        self._pool = None
        self._closed = False
        self._vector_version: tuple[int, ...] = (0,)
        self._cap_key = team_cap_lock_key(self.schema)
        self._migration_key = migration_lock_key(self.schema)
        self._analyze_key = _lock_key("analyze", self.schema)
        self._counter_lock = threading.Lock()
        self._writes = 0                # rows written through this handle (all write methods)
        self._next_analyze = ANALYZE_FIRST_AT
        self._writes_at_analyze = 0     # value of _writes at the last ANALYZE claim
        self._rows_at_analyze = 0       # planner row estimate then (seeded from reltuples in init)
        self._c: psycopg.Connection | None = self._connect()
        try:
            self.info = self.init()
            if pool:
                self._pool = self._make_pool(min_size, max_size)
                self._c.close()
                self._c = None
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ connections
    def _scrub(self, text: Any) -> str:
        text = " ".join(str(text).split())
        if self._password:
            text = text.replace(self._password, "***")
        return text

    def _unavailable(self, exc: BaseException) -> StoreUnavailable:
        return StoreUnavailable(f"cannot connect to PostgreSQL at {self._where}: {self._scrub(exc)}. "
                                "Start it with: team-memory db-up")

    def _configure(self, conn: psycopg.Connection) -> None:
        conn.execute(sql.SQL(
            "SET search_path TO {}, public; SET TIME ZONE 'UTC'; SET statement_timeout = {}; "
            "SET lock_timeout = '5s'"
        ).format(sql.Identifier(self.schema), sql.Literal(self._statement_timeout_ms)))

    def _connect(self) -> psycopg.Connection:
        try:
            conn = psycopg.connect(self._url, autocommit=True, row_factory=dict_row,
                                   connect_timeout=self._connect_timeout, **self._conn_kwargs)
        except psycopg.OperationalError as exc:
            raise self._unavailable(exc) from None
        try:
            self._configure(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    def _make_pool(self, min_size: int, max_size: int):
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:  # pragma: no cover - psycopg[pool] is part of the pg extra
            raise StoreUnavailable("PostgreSQL backend requires: pip install -e .[pg]") from exc
        pool = ConnectionPool(
            self._url, min_size=min_size, max_size=max_size, open=True,
            check=ConnectionPool.check_connection, max_idle=300, reconnect_timeout=30,
            configure=self._configure,
            kwargs={"autocommit": True, "row_factory": dict_row, "connect_timeout": self._connect_timeout,
                    **self._conn_kwargs},
        )
        try:
            pool.wait(timeout=max(5.0, float(self._connect_timeout) * 2))
        except Exception as exc:  # PoolTimeout
            pool.close()
            raise self._unavailable(exc) from None
        return pool

    @contextmanager
    def _conn(self) -> Iterator[psycopg.Connection]:
        if self._closed:
            raise StoreUnavailable("store is closed")
        if self._pool is not None:
            with self._pool.connection() as conn:
                yield conn
            return
        with self._lock:
            if self._c is None or self._c.closed or self._c.broken:
                if self._c is not None:
                    self._c.close()
                self._c = self._connect()
            yield self._c

    @contextmanager
    def _tx(self) -> Iterator[psycopg.Connection]:
        """Write transaction (connections are autocommit; never left idle-in-transaction)."""
        with self._conn() as conn:
            with conn.transaction():
                yield conn

    def _read(self, fn: Callable[[psycopg.Connection], Any]) -> Any:
        """Run a read; a dropped connection is retried once (reads only, never writes)."""
        for attempt in (0, 1):
            try:
                with self._conn() as conn:
                    return fn(conn)
            except (errors.QueryCanceled, errors.LockNotAvailable):
                raise
            except psycopg.OperationalError as exc:
                if attempt == 0:
                    continue
                raise self._unavailable(exc) from None
        raise AssertionError("unreachable")

    def _all(self, query: Any, params: dict[str, Any] | None = None) -> list[dict]:
        params = sanitize_obj(params) if params else params
        return self._read(lambda c: c.execute(query, params).fetchall())

    def _one(self, query: Any, params: dict[str, Any] | None = None) -> dict | None:
        params = sanitize_obj(params) if params else params
        return self._read(lambda c: c.execute(query, params).fetchone())

    def close(self) -> None:
        self._closed = True
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if self._c is not None:
            self._c.close()
            self._c = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ migrations
    def _render(self, template: str, conn: psycopg.Connection) -> str:
        quoted = sql.Identifier(self.schema).as_string(conn)
        return (template.replace("__EMBEDDING_DIM__", str(int(config.EMBEDDING_DIM)))
                .replace("__TSV_CHARS__", str(TSV_MAX_CHARS))
                .replace("__SCHEMA__", quoted).replace("__CAP__", str(int(config.MAX_TEAM_SIZE)))
                .replace("__LOCK__", str(self._cap_key)))

    def _schema_version(self, conn: psycopg.Connection) -> int:
        exists = conn.execute("SELECT to_regclass(%(t)s) IS NOT NULL AS e",
                              {"t": f"{self.schema}.schema_meta"}).fetchone()["e"]
        if not exists:
            return 0
        row = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
        return int(row["value"]) if row else 0

    def _migrate(self, conn: psycopg.Connection) -> None:
        with conn.transaction():
            # the lock comes first: concurrent CREATE SCHEMA / CREATE TABLE IF NOT EXISTS can
            # otherwise fail with unique violations in pg_namespace / pg_type
            conn.execute("SELECT pg_advisory_xact_lock(%(k)s)", {"k": self._migration_key})
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema)))
            if not conn.execute("SELECT 1 AS ok FROM pg_extension WHERE extname = 'vector'").fetchone():
                conn.execute("SELECT pg_advisory_xact_lock(%(k)s)", {"k": EXTENSION_LOCK_KEY})  # DB-wide
                try:
                    with conn.transaction():
                        conn.execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public")
                except errors.InsufficientPrivilege:
                    raise StoreUnavailable(
                        "extension 'vector' missing; ask a DBA to run CREATE EXTENSION vector") from None
            current = self._schema_version(conn)
            for version, template in MIGRATIONS:
                if version > current:
                    conn.execute(self._render(template, conn))
            conn.execute(self._render(_TEAM_CAP_FN, conn))
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('schema_version', %(v)s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", {"v": str(LATEST_VERSION)})
            conn.execute("INSERT INTO schema_meta (key, value) VALUES ('created_at', %(t)s) "
                         "ON CONFLICT (key) DO NOTHING", {"t": to_utc_iso(utcnow())})
            conn.execute("INSERT INTO schema_meta (key, value) VALUES ('embedding_dim', %(d)s) "
                         "ON CONFLICT (key) DO NOTHING", {"d": str(config.EMBEDDING_DIM)})

    def _meta(self, conn: psycopg.Connection) -> dict:
        return conn.execute(
            "SELECT (SELECT value FROM schema_meta WHERE key = 'schema_version') AS version, "
            "(SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
            "  WHERE a.attrelid = to_regclass(%(t)s) AND a.attname = 'embedding' AND NOT a.attisdropped) AS emb, "
            "(SELECT extversion FROM pg_extension WHERE extname = 'vector') AS ext, "
            "(SELECT coalesce(sum(greatest(c.reltuples, 0)), 0)::bigint FROM pg_class c "
            "  WHERE c.oid IN (to_regclass(%(ev)s), to_regclass(%(t)s), to_regclass(%(se)s))) AS rows",
            {"t": f"{self.schema}.decisions", "ev": f"{self.schema}.events", "se": f"{self.schema}.sessions"},
        ).fetchone()

    def init(self) -> dict[str, Any]:
        """Idempotent migrations + embedding-dim check.

        Returns {"schema_version", "vector_version", "embedding_dim"}.
        """
        migrated = False
        with self._conn() as conn:
            if self._schema_version(conn) != LATEST_VERSION:
                self._migrate(conn)
                migrated = True
            meta = self._meta(conn)
            dim = int(config.EMBEDDING_DIM)
            if _declared_dim(meta["emb"]) != dim:
                with conn.transaction():
                    conn.execute("SELECT pg_advisory_xact_lock(%(k)s)", {"k": self._migration_key})
                    old = _declared_dim(self._meta(conn)["emb"])
                    if old != dim:
                        if conn.execute("SELECT 1 AS ok FROM decisions WHERE embedding IS NOT NULL LIMIT 1").fetchone():
                            raise EmbeddingDimError(
                                f"database has vector({old}) embeddings; TEAM_MEMORY_EMBEDDING_DIM={dim}")
                        conn.execute("DROP INDEX IF EXISTS idx_decisions_embedding")
                        conn.execute(sql.SQL("ALTER TABLE decisions ALTER COLUMN embedding TYPE vector({})")
                                     .format(sql.Literal(dim)))
                        conn.execute(_HNSW_INDEX)
                        conn.execute("UPDATE schema_meta SET value = %(d)s WHERE key = 'embedding_dim'",
                                     {"d": str(dim)})
                meta = self._meta(conn)
        self._vector_version = _version_tuple(meta["ext"])
        with self._counter_lock:
            self._rows_at_analyze = int(meta["rows"] or 0)  # planner's current row estimate
            self._writes_at_analyze = self._writes
        if migrated:
            self.analyze()
        return {"schema_version": int(meta["version"]), "vector_version": meta["ext"],
                "embedding_dim": _declared_dim(meta["emb"])}

    # ------------------------------------------------------------------ planner statistics
    _ANALYZE_TABLES = ("events", "decisions", "sessions", "project_members", "developers")

    def analyze(self) -> bool:
        """Refresh planner statistics for this schema's tables (ANALYZE).

        Without statistics, right after a bulk load, the planner picks bad plans for the
        visibility join + tsvector search (~85-120 ms vs ~3 ms analysed). Called after a
        migration, by `_note_writes()` on a doubling schedule, and by `_fresh_stats()` before
        searches. Concurrency-safe and best effort: a per-schema `pg_try_advisory_xact_lock`
        means concurrent callers skip instead of piling up (someone is already analysing), and
        an error returns False instead of failing the caller's read or write.
        """
        self._claim_analyze()
        return self._run_analyze()

    def _claim_analyze(self) -> int:
        """Mark all writes so far as analysed (before running ANALYZE, so concurrent readers of
        this handle don't start another one). Returns the number of writes claimed."""
        with self._counter_lock:
            pending = self._writes - self._writes_at_analyze
            self._writes_at_analyze = self._writes
            self._rows_at_analyze += pending
            return pending

    def _run_analyze(self) -> bool:
        try:
            with self._conn() as conn, conn.transaction():
                got = conn.execute("SELECT pg_try_advisory_xact_lock(%(k)s) AS ok",
                                   {"k": self._analyze_key}).fetchone()["ok"]
                if not got:  # another reader/process is analysing this schema right now
                    return False
                conn.execute("SET LOCAL lock_timeout = '1s'")
                conn.execute(sql.SQL("ANALYZE {}").format(
                    sql.SQL(", ").join(sql.Identifier(self.schema, t) for t in self._ANALYZE_TABLES)))
            return True
        except psycopg.Error:
            return False

    def _note_writes(self, n: int = 1) -> None:
        """Count every row written through this handle; ANALYZE at 200, 400, 800, ... writes.

        The doubling schedule never stops, so bulk loads through one handle (seed-demo,
        load_dummy_sessions, extract_all, evals) get statistics after O(log n) cheap ANALYZEs;
        between doublings `_fresh_stats()` catches stale statistics before a read. Short-lived
        hook processes never reach the threshold; autovacuum's auto-analyze covers them.
        """
        with self._counter_lock:
            self._writes += n
            due = self._writes >= self._next_analyze
            if due:
                self._next_analyze = max(self._next_analyze * 2, self._writes + 1)
        if due:
            self.analyze()

    def _fresh_stats(self) -> None:
        """Analyze-before-read guard (searches, event queries, kNN).

        If the writes made through this handle since the last ANALYZE exceed STALE_FRACTION of
        the row count the planner last saw (and at least STALE_MIN_ROWS), ANALYZE first. A plain
        counter comparison when nothing is pending; at most one ANALYZE per threshold crossing.
        """
        with self._counter_lock:
            pending = self._writes - self._writes_at_analyze
            if pending < max(STALE_MIN_ROWS, STALE_FRACTION * self._rows_at_analyze):
                return
        if self._claim_analyze():  # 0 if a concurrent reader of this handle claimed it first
            self._run_analyze()

    def drop_schema(self) -> None:
        """DROP SCHEMA <schema> CASCADE (tests and `seed-demo --force` only)."""
        with self._conn() as conn:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))

    # ------------------------------------------------------------------ audit
    @staticmethod
    def _audit(conn: psycopg.Connection, actor: str, action: str, target: str | None, detail: Any) -> None:
        conn.execute(
            "INSERT INTO audit_log (ts, actor, action, target, detail) "
            "VALUES (%(ts)s::timestamptz, %(actor)s, %(action)s, %(target)s, %(detail)s)",
            {"ts": to_utc_iso(utcnow()), "actor": sanitize_text(actor), "action": sanitize_text(action),
             "target": sanitize_text(target),
             "detail": json.dumps(sanitize_obj(detail)) if detail is not None else None},
        )

    def audit(self, actor: str, action: str, target: str | None = None, detail: Any = None) -> None:
        with self._tx() as conn:
            self._audit(conn, actor, action, target, detail)

    def audit_entries(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._all("SELECT id, ts, actor, action, target, detail FROM audit_log ORDER BY id DESC "
                         "LIMIT %(limit)s", {"limit": limit})
        return [{**r, "ts": to_utc_iso(r["ts"])} for r in rows]

    # ------------------------------------------------------------------ developers
    def team_size(self) -> int:
        return self._one("SELECT count(*) AS n FROM developers")["n"]

    def add_developer(self, dev_id: str, name: str | None = None, role: str = "", actor: str = "system") -> Developer:
        dev_id = config.slugify(dev_id)
        try:
            with self._tx() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(%(k)s)", {"k": self._cap_key})
                row = conn.execute("SELECT * FROM developers WHERE id = %(id)s", {"id": dev_id}).fetchone()
                if row:
                    return _developer(row)
                # READ COMMITTED: this statement's snapshot is taken after the lock, so it sees
                # every committed insert of the previous lock holders.
                count = conn.execute("SELECT count(*) AS n FROM developers").fetchone()["n"]
                if count >= config.MAX_TEAM_SIZE:
                    raise TeamFullError(team_full_message(count, dev_id))
                dev = Developer(id=dev_id, name=sanitize_text(name or dev_id.replace("-", " ").title()),
                                role=sanitize_text(role or ""))
                dev.joined_at = to_utc_iso(dev.joined_at)
                conn.execute(
                    "INSERT INTO developers (id, name, role, joined_at) "
                    "VALUES (%(id)s, %(name)s, %(role)s, %(j)s::timestamptz) ON CONFLICT (id) DO NOTHING",
                    {"id": dev.id, "name": dev.name, "role": dev.role, "j": dev.joined_at},
                )
                self._audit(conn, actor, "add_developer", dev_id, None)
        except errors.CheckViolation as exc:
            if "team_full" in str(exc):
                raise TeamFullError(team_full_message(config.MAX_TEAM_SIZE, dev_id)) from None
            raise
        except errors.LockNotAvailable:
            raise StoreUnavailable("timed out waiting for team lock") from None
        self._note_writes()
        return dev

    def remove_developer(self, dev_id: str, actor: str = "system") -> None:
        """Remove a developer and all of their data (each session deleted and audited)."""
        for s in self.list_sessions(dev_id, developer_id=dev_id):
            self.delete_session(s.id, dev_id)
        with self._tx() as conn:
            conn.execute("DELETE FROM project_members WHERE developer_id = %(d)s", {"d": dev_id})
            conn.execute("DELETE FROM developers WHERE id = %(d)s", {"d": dev_id})
            self._audit(conn, actor, "remove_developer", dev_id, None)

    def get_developer(self, dev_id: str) -> Developer | None:
        row = self._one("SELECT * FROM developers WHERE id = %(id)s", {"id": dev_id})
        return _developer(row) if row else None

    def list_developers(self) -> list[Developer]:
        return [_developer(r) for r in self._all('SELECT * FROM developers ORDER BY id COLLATE "C"')]

    def resolve_developer(self, name: str) -> Developer | None:
        return resolve_in(self.list_developers(), name)

    # ------------------------------------------------------------------ projects
    def add_member(self, project: str, dev_id: str) -> None:
        check_ident(project, dev_id)
        with self._tx() as conn:
            conn.execute("INSERT INTO project_members (project, developer_id) VALUES (%(p)s, %(d)s) "
                         "ON CONFLICT DO NOTHING", {"p": project, "d": dev_id})
        self._note_writes()

    def projects_of(self, dev_id: str) -> list[str]:
        rows = self._all('SELECT project FROM project_members WHERE developer_id = %(d)s '
                         'ORDER BY project COLLATE "C"', {"d": dev_id})
        return [r["project"] for r in rows]

    def members_of(self, project: str) -> list[str]:
        rows = self._all('SELECT developer_id FROM project_members WHERE project = %(p)s '
                         'ORDER BY developer_id COLLATE "C"', {"p": project})
        return [r["developer_id"] for r in rows]

    # ------------------------------------------------------------------ visibility
    @staticmethod
    def visible_sql(alias: str = "s") -> str:
        """SQL predicate on a sessions alias; bind %(requester)s."""
        return (f"({alias}.developer_id = %(requester)s OR ({alias}.share = 'team' AND {alias}.project IN "
                f"(SELECT project FROM project_members WHERE developer_id = %(requester)s)))")

    def can_view(self, requester: str, session_id: str) -> bool:
        row = self._one(f"SELECT 1 AS ok FROM sessions s WHERE s.id = %(sid)s AND {self.visible_sql()}",
                        {"sid": session_id, "requester": requester})
        return row is not None

    # ------------------------------------------------------------------ sessions
    def upsert_session(self, session: Session) -> Session:
        s = clean_session(session)
        with self._tx() as conn:
            row = conn.execute(
                f"""INSERT INTO sessions (id, developer_id, project, started_at, ended_at, share, title, transcript_path)
                    VALUES (%(id)s, %(dev)s, %(project)s, %(started)s::timestamptz, %(ended)s::timestamptz,
                            %(share)s, %(title)s, %(tp)s)
                    ON CONFLICT (id) DO UPDATE SET
                      ended_at = COALESCE(EXCLUDED.ended_at, sessions.ended_at),
                      title = CASE WHEN sessions.title = '' THEN EXCLUDED.title ELSE sessions.title END,
                      transcript_path = COALESCE(EXCLUDED.transcript_path, sessions.transcript_path)
                    RETURNING {_SESS_RET}""",
                {"id": s.id, "dev": s.developer_id, "project": s.project, "started": s.started_at,
                 "ended": s.ended_at, "share": s.share, "title": s.title, "tp": s.transcript_path},
            ).fetchone()
            conn.execute("INSERT INTO project_members (project, developer_id) VALUES (%(p)s, %(d)s) "
                         "ON CONFLICT DO NOTHING", {"p": s.project, "d": s.developer_id})
        self._note_writes()
        return _session(row)

    def get_session(self, session_id: str) -> Session | None:
        row = self._one(f"SELECT {_SESS_COLS} FROM sessions s WHERE s.id = %(id)s", {"id": session_id})
        return _session(row) if row else None

    def list_sessions(self, requester: str, developer_id: str | None = None, project: str | None = None) -> list[Session]:
        q = f"SELECT {_SESS_COLS} FROM sessions s WHERE {self.visible_sql()}"
        params: dict[str, Any] = {"requester": requester}
        if developer_id:
            q += " AND s.developer_id = %(dev)s"
            params["dev"] = developer_id
        if project:
            q += " AND s.project = %(project)s"
            params["project"] = project
        q += ' ORDER BY s.started_at, s.id COLLATE "C"'
        return [_session(r) for r in self._all(q, params)]

    @staticmethod
    def _owned_session(conn: psycopg.Connection, session_id: str, requester: str) -> None:
        row = conn.execute("SELECT developer_id FROM sessions WHERE id = %(id)s FOR UPDATE",
                           {"id": sanitize_text(session_id)}).fetchone()
        if not row:
            raise NotFound(session_id)
        if row["developer_id"] != requester:
            raise PermissionDenied(f"{requester} does not own session {session_id}")

    def set_share(self, session_id: str, share: str, requester: str) -> Session:
        if share not in config.SHARE_MODES:
            raise ValueError(f"share must be one of {config.SHARE_MODES}")
        with self._tx() as conn:
            self._owned_session(conn, session_id, requester)
            row = conn.execute(f"UPDATE sessions SET share = %(share)s WHERE id = %(id)s RETURNING {_SESS_RET}",
                               {"share": share, "id": session_id}).fetchone()
            self._audit(conn, requester, "set_share", session_id, {"share": share})
        self._note_writes()
        return _session(row)

    def delete_session(self, session_id: str, requester: str) -> None:
        with self._tx() as conn:
            self._owned_session(conn, session_id, requester)
            p = {"id": session_id}
            n = conn.execute("DELETE FROM events WHERE session_id = %(id)s", p).rowcount
            n += conn.execute("DELETE FROM decisions WHERE session_id = %(id)s", p).rowcount
            n += conn.execute("DELETE FROM sessions WHERE id = %(id)s", p).rowcount
            self._audit(conn, requester, "delete_session", session_id, None)
        self._note_writes(max(1, n))

    # ------------------------------------------------------------------ events
    def add_event(self, event: Event) -> Event:
        clean_event(event)
        params = {
            "sid": event.session_id, "dev": event.developer_id, "project": event.project, "seq": event.seq,
            "ts": event.ts, "type": event.type, "content": event.content, "tool": event.tool,
            "command": event.command, "fp": event.file_path, "status": event.status,
            "meta": json.dumps(event.meta),
        }
        try:
            # One statement = one implicit transaction and one round trip: tm_add_event() locks the
            # session row (SELECT ... FOR UPDATE), then computes MAX(seq)+1 and inserts.
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT o_id AS id, o_seq AS seq FROM tm_add_event(%(sid)s, %(dev)s, %(project)s, "
                    "%(seq)s::integer, %(ts)s::timestamptz, %(type)s, %(content)s, %(tool)s, %(command)s, "
                    "%(fp)s, %(status)s, %(meta)s::json)",
                    params,
                ).fetchone()
        except errors.UniqueViolation:
            raise ValueError(f"duplicate seq {event.seq} for session {event.session_id}") from None
        if not row or row["id"] is None:
            raise NotFound(event.session_id)
        event.id, event.seq = row["id"], row["seq"]
        self._note_writes()
        return event

    def get_events(self, session_id: str, from_seq: int | None = None, limit: int | None = None) -> list[Event]:
        """Events by seq: all of them, or at most `limit` starting at `from_seq`."""
        q = f"SELECT {_EV_COLS} FROM events e WHERE e.session_id = %(sid)s"
        params: dict[str, Any] = {"sid": session_id}
        if from_seq is not None:
            q += " AND e.seq >= %(from_seq)s"
            params["from_seq"] = from_seq
        q += " ORDER BY e.seq"
        if limit is not None:
            q += " LIMIT %(limit)s"
            params["limit"] = limit
        return [_event(r) for r in self._all(q, params)]

    def count_events(self, session_id: str) -> int:
        return self._one("SELECT count(*) AS n FROM events WHERE session_id = %(sid)s", {"sid": session_id})["n"]

    def event_versions(self, requester: str) -> dict[str, int]:
        """Per visible session the id of its event with the highest seq (0 without events): changes whenever
        an event is appended, or the session is deleted and recorded again."""
        rows = self._all(
            "SELECT s.id, COALESCE((SELECT e.id FROM events e WHERE e.session_id = s.id "
            f"ORDER BY e.seq DESC LIMIT 1), 0) AS version FROM sessions s WHERE {self.visible_sql()}",
            {"requester": requester})
        return {r["id"]: r["version"] for r in rows}

    def last_event(self, session_id: str) -> Event | None:
        row = self._one(f"SELECT {_EV_COLS} FROM events e WHERE e.session_id = %(sid)s ORDER BY e.seq DESC LIMIT 1",
                        {"sid": session_id})
        return _event(row) if row else None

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
        q = f"SELECT {_EV_COLS} FROM events e JOIN sessions s ON s.id = e.session_id WHERE {self.visible_sql()}"
        params: dict[str, Any] = {"requester": requester, "limit": limit}
        if developer_id:
            q += " AND e.developer_id = %(dev)s"
            params["dev"] = developer_id
        if project:
            q += " AND e.project = %(project)s"
            params["project"] = project
        if types:
            q += " AND e.type = ANY(%(types)s::text[])"
            params["types"] = list(types)
        if since:
            q += " AND e.ts >= %(since)s::timestamptz"
            params["since"] = to_utc_iso(since)
        if until:
            q += " AND e.ts < %(until)s::timestamptz"
            params["until"] = to_utc_iso(until)
        if session_id:
            q += " AND e.session_id = %(sid)s"
            params["sid"] = session_id
        if file_path:
            q += " AND replace(e.file_path, '\\', '/') ILIKE %(fp)s"
            params["fp"] = "%" + sanitize_text(file_path).replace("\\", "/")
        d = " DESC" if latest else ""
        q += f' ORDER BY e.ts{d}, e.session_id COLLATE "C"{d}, e.seq{d} LIMIT %(limit)s'
        self._fresh_stats()
        rows = self._all(q, params)
        return [_event(r) for r in (reversed(rows) if latest else rows)]

    def _fts(self, table: str, alias: str, cols: str, requester: str, terms: Sequence[str],
             developer_id: str | None, limit: int) -> list[dict]:
        toks = [t.replace("_", " ") for t in fts_terms(terms)]
        if not toks:
            return []
        q = f"""
        WITH q AS (SELECT t, phraseto_tsquery('english', t) AS tq FROM unnest(%(toks)s::text[]) AS t),
             qn AS (SELECT q.tq, ln(1 + (n.total - c.df + 0.5)::float8 / (c.df + 0.5)) AS idf
                    FROM q, (SELECT count(*) AS total FROM {table}) n,
                         LATERAL (SELECT count(*) AS df FROM {table} WHERE tsv @@ q.tq) c
                    WHERE numnode(q.tq) > 0)
        SELECT {cols}, sum(qn.idf * ts_rank({alias}.tsv, qn.tq, 1)) AS score
        FROM {table} {alias} JOIN sessions s ON s.id = {alias}.session_id JOIN qn ON {alias}.tsv @@ qn.tq
        WHERE {self.visible_sql()}"""
        params: dict[str, Any] = {"toks": toks, "requester": requester, "limit": limit}
        if developer_id:
            q += f" AND {alias}.developer_id = %(dev)s"
            params["dev"] = developer_id
        q += f" GROUP BY {alias}.id ORDER BY score DESC, {alias}.id LIMIT %(limit)s"
        self._fresh_stats()
        return self._all(q, params)

    def search_events(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                      limit: int = 20) -> list[tuple[Event, float]]:
        rows = self._fts("events", "e", _EV_COLS, requester, terms, developer_id, limit)
        return [(_event(r), float(r["score"])) for r in rows]

    # ------------------------------------------------------------------ decisions
    def upsert_decision(self, record: DecisionRecord, resolve: ResolveDecision | None = None) -> DecisionRecord:
        with self._tx() as conn:
            if resolve is not None:
                # the session row lock also serialises the very first insert of a decision
                conn.execute("SELECT 1 AS ok FROM sessions WHERE id = %(sid)s FOR UPDATE", {"sid": record.session_id})
                old = conn.execute(f"SELECT {_DEC_COLS} FROM decisions d WHERE d.session_id = %(sid)s",
                                   {"sid": record.session_id}).fetchone()
                stored = _decision(old) if old else None
                chosen = resolve(stored)
                if chosen is None:
                    return stored if stored is not None else record
                record = chosen
            data, search_text = clean_decision(record)
            row = conn.execute(
                """INSERT INTO decisions (session_id, developer_id, project, problem, verification, data,
                                          search_text, created_at)
                   VALUES (%(sid)s, %(dev)s, %(project)s, %(problem)s, %(verif)s, %(data)s::json, %(st)s,
                           %(created)s::timestamptz)
                   ON CONFLICT (session_id) DO UPDATE SET
                     problem = EXCLUDED.problem, verification = EXCLUDED.verification, data = EXCLUDED.data,
                     created_at = EXCLUDED.created_at,
                     embedding = CASE WHEN decisions.search_text = EXCLUDED.search_text
                                      THEN decisions.embedding END,
                     embedding_model = CASE WHEN decisions.search_text = EXCLUDED.search_text
                                            THEN decisions.embedding_model END,
                     embedded_at = CASE WHEN decisions.search_text = EXCLUDED.search_text
                                        THEN decisions.embedded_at END,
                     search_text = EXCLUDED.search_text
                   RETURNING id""",
                {"sid": record.session_id, "dev": record.developer_id, "project": record.project,
                 "problem": record.problem, "verif": record.verification, "data": json.dumps(data),
                 "st": search_text, "created": record.created_at},
            ).fetchone()
        record.id = row["id"]
        self._note_writes()
        return record

    def get_decision(self, session_id: str) -> DecisionRecord | None:
        row = self._one(f"SELECT {_DEC_COLS} FROM decisions d WHERE d.session_id = %(sid)s", {"sid": session_id})
        return _decision(row) if row else None

    def list_decisions(self, requester: str, developer_id: str | None = None,
                       project: str | None = None) -> list[DecisionRecord]:
        q = f"SELECT {_DEC_COLS} FROM decisions d JOIN sessions s ON s.id = d.session_id WHERE {self.visible_sql()}"
        params: dict[str, Any] = {"requester": requester}
        if developer_id:
            q += " AND d.developer_id = %(dev)s"
            params["dev"] = developer_id
        if project:
            q += " AND d.project = %(project)s"
            params["project"] = project
        q += " ORDER BY d.created_at, d.id"
        return [_decision(r) for r in self._all(q, params)]

    def search_decisions(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                         limit: int = 20) -> list[tuple[DecisionRecord, float]]:
        rows = self._fts("decisions", "d", _DEC_COLS, requester, terms, developer_id, limit)
        return [(_decision(r), float(r["score"])) for r in rows]

    # ------------------------------------------------------------------ backend jobs
    def all_session_ids(self) -> list[str]:
        return [r["id"] for r in self._all('SELECT id FROM sessions ORDER BY started_at, id COLLATE "C"')]

    def index_counts(self) -> dict[str, int]:
        return dict(self._one(
            "SELECT (SELECT count(*) FROM events) AS events, "
            "(SELECT count(*) FROM events WHERE tsv IS NOT NULL) AS events_indexed, "
            "(SELECT count(*) FROM decisions) AS decisions, "
            "(SELECT count(*) FROM decisions WHERE tsv IS NOT NULL) AS decisions_indexed"))

    def stats(self) -> dict[str, int]:
        return dict(self._one(
            "SELECT (SELECT count(*) FROM developers) AS developers, (SELECT count(*) FROM sessions) AS sessions, "
            "(SELECT count(*) FROM sessions WHERE share = 'team') AS shared_sessions, "
            "(SELECT count(*) FROM events) AS events, (SELECT count(*) FROM decisions) AS decisions"))

    # ------------------------------------------------------------------ llm spend
    def llm_spend(self, month: str) -> float:
        row = self._one("SELECT value FROM schema_meta WHERE key = %(k)s", {"k": llm_spend_key(month)})
        return float(row["value"]) if row else 0.0

    def add_llm_spend(self, month: str, usd: float) -> float:
        """Atomically add `usd` (negative to settle a reservation); returns the new total, never below 0."""
        with self._conn() as conn:  # one statement = one transaction; ON CONFLICT locks the row
            row = conn.execute(
                "INSERT INTO schema_meta (key, value) "
                "VALUES (%(k)s, round(greatest(0, %(u)s::float8::numeric), 10)::text) "
                "ON CONFLICT (key) DO UPDATE SET value = "
                "round(greatest(0, schema_meta.value::numeric + %(u)s::float8::numeric), 10)::text "
                "RETURNING value", {"k": llm_spend_key(month), "u": check_usd(usd)}).fetchone()
        return float(row["value"])

    # ------------------------------------------------------------------ vectors
    def set_decision_embedding(self, decision_id: int, vector: Sequence[float], model: str | None = None) -> None:
        vec = validate_vector(vector, config.EMBEDDING_DIM)
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE decisions SET embedding = %(v)s::vector, embedding_model = %(m)s, embedded_at = now() "
                "WHERE id = %(id)s", {"v": _vec_literal(vec), "m": sanitize_text(model), "id": decision_id})
            if cur.rowcount == 0:
                raise NotFound(decision_id)
        self._note_writes()

    def get_decision_embedding(self, decision_id: int) -> list[float] | None:
        row = self._one("SELECT embedding::text AS e FROM decisions WHERE id = %(id)s", {"id": decision_id})
        if row is None or row["e"] is None:
            return None
        return _parse_vec(row["e"])

    def decisions_missing_embedding(self, limit: int = 100) -> list[DecisionRecord]:
        rows = self._all(f"SELECT {_DEC_COLS} FROM decisions d WHERE d.embedding IS NULL ORDER BY d.id "
                         "LIMIT %(limit)s", {"limit": limit})
        return [_decision(r) for r in rows]

    def nearest_decisions(self, requester: str, vector: Sequence[float], k: int = 10,
                          project: str | None = None, developer_id: str | None = None,
                          exact: bool = False) -> list[tuple[DecisionRecord, float]]:
        """Cosine kNN over visible, in-scope decisions; visibility is in the same statement."""
        vec = validate_vector(vector, config.EMBEDDING_DIM)
        check_k(k)
        q = (f"SELECT {_DEC_COLS}, 1 - (d.embedding <=> %(q)s::vector) AS similarity "
             f"FROM decisions d JOIN sessions s ON s.id = d.session_id "
             f"WHERE d.embedding IS NOT NULL AND {self.visible_sql()}")
        params: dict[str, Any] = sanitize_obj({"q": _vec_literal(vec), "requester": requester, "k": k})
        if project:
            q += " AND d.project = %(project)s"
            params["project"] = sanitize_text(project)
        if developer_id:
            q += " AND d.developer_id = %(dev)s"
            params["dev"] = sanitize_text(developer_id)
        q += " ORDER BY d.embedding <=> %(q)s::vector, d.id LIMIT %(k)s"
        use_exact = exact or self._vector_version < (0, 8, 0)

        def run(conn: psycopg.Connection) -> list[dict]:
            with conn.transaction():
                if use_exact:
                    conn.execute("SELECT set_config('enable_indexscan', 'off', true)")
                else:
                    # iterative scan keeps walking the HNSW graph until k rows pass the filter
                    conn.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true), "
                                 "set_config('hnsw.ef_search', %(ef)s, true)",
                                 {"ef": str(min(1000, max(40, 4 * k)))})
                return conn.execute(q, params).fetchall()

        self._fresh_stats()
        rows = self._read(run)
        return [(_decision(r), max(-1.0, min(1.0, float(r["similarity"])))) for r in rows]
