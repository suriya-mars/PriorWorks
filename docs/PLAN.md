# Team Memory — Build Plan & Module Contracts

Shared, evidence-backed development memory for a team (max **20** developers) using Claude Code.
Every developer's Claude Code activity is captured by hooks, redacted, stored, distilled into
**Development Decision Records** (Problem → Investigation → Alternatives → Decision → Implementation →
Verification → Outcome), and served back to every developer's Claude through an **MCP server**.

## Build workflow (multi-agent + hook-gated)

| Role | Defined in | Does |
|---|---|---|
| Orchestrator | `.claude/agents/orchestrator.md` (main thread) | sequences modules, dispatches agents, integrates |
| Planner | `.claude/agents/planner.md` | writes module contracts (this file) |
| Coder | `.claude/agents/coder.md` | implements one module + its tests + its eval |
| Tester | `.claude/agents/tester.md` | adversarial tests, reports bugs |
| Evaluator | `.claude/agents/evaluator.md` | golden question sets, eval review |

**Module gate** (`.claude/settings.json`):
- `PostToolUse` (Write|Edit|MultiEdit) → `scripts/hooks/mark_dirty.py` records the module + agent id.
- `SubagentStop` → `scripts/hooks/module_gate.py hook` gates the modules *that agent* edited.
- `Stop` → same, for modules the main thread edited.
- Gate = unit tests + eval for each changed module **and every module depending on it**
  (registry: `scripts/hooks/modules.json`). Failure → exit 2 → the agent is sent back with the report.
  After 3 failed attempts it lets the agent stop and tells the user. Reports: `reports/gate-latest.md`.
- Manual: `python scripts/hooks/module_gate.py run --all`

## Module status

| # | Module | Owner | Depends on | Status |
|---|---|---|---|---|
| 1 | config, models | orchestrator | – | ✅ gate green |
| 2 | redact | orchestrator | – | ✅ gate green (recall 1.0) |
| 3 | store | orchestrator | config, models | ✅ gate green (0 leaks, cap enforced) |
| 4 | dummy_data | orchestrator | – | ✅ gate green |
| 5 | collector | orchestrator | store, redact, dummy_data | ✅ gate green |
| 6 | extractor | coder | store, collector | ✅ gate green (verification 1.0, 0 overclaims; solution 0.923) |
| 7 | search | coder | store, extractor | ✅ gate green (recall@3 1.0, 0 leaks); held-out: 0.85 → 1.0 after one fix round (set now partly contaminated) |
| 8 | mcp_server | orchestrator | search | ✅ gate green (all 7 brief workflows, 0 leaks) |
| 9 | store_pg | coder | store, collector, extractor, search (see §9; also touches store/search/collector/extractor/cli/mcp_server/config/dummy_data) | ✅ gate green on live PG 17 + pgvector (90 tests, 24/24 eval: parity 1.0, 0 leaks incl. vectors, 3k-event search p95 ~3 ms) |
| 10 | observability | coder | config, redact, store (instruments collector, extractor, search, mcp_server, cli; see §10.9) | planned |

## Fixed contracts (already built — read the source)

- `models.py`: `Event`, `EventType`, `Status`, `Verification` (ordered NONE < DEVELOPER_REPORTED <
  EXECUTED < TEST_VERIFIED < COMMITTED), `Outcome`, `Attempt`, `DecisionRecord`, `Session`, `Developer`.
- `store.py`: `Store(path)`; visibility is always `store.visible_sql()` (owner, or share='team' and
  requester is a member of the project). Key methods: `get_events`, `query_events`, `search_events`,
  `upsert_decision`, `get_decision`, `list_decisions`, `search_decisions`, `list_sessions`,
  `get_session`, `can_view`, `resolve_developer`, `projects_of`, `fts_query(terms)`.
  **§9 changes this contract** (search methods take plain terms, new backend-neutral methods,
  concurrency fixes, timestamp/NUL normalisation). §9 is authoritative where they differ.
- `collector.py`: `handle_hook(store, payload, developer=None, project=None, share=None)`,
  `load_dummy_sessions(store, sessions=None)` (registers the 20-person team, replays every dummy session).
  File paths are stored relative to the project root. Test runs → `EventType.TEST_RUN` with
  `status` ok/failed; commits → `EventType.COMMIT` with `meta["commit_hash"]`.
- `dummy_data.py`: `build_sessions(ref_now=None)`, `rich_sessions()` (each has `.truth`),
  `REF_NOW`, `TEAM`, `PROJECTS`, `PLANTED_SECRETS`.

---

## 6. extractor — Knowledge Extraction

```python
def heuristic_extract(session: Session, events: list[Event]) -> DecisionRecord
def llm_extract(session: Session, events: list[Event], client=None) -> DecisionRecord   # optional
def extract_session(store: Store, session_id: str, use_llm: bool = False) -> DecisionRecord | None
def extract_all(store: Store, use_llm: bool = False) -> list[DecisionRecord]
```
`extract_session` returns None for sessions with no PROMPT events; otherwise stores via
`store.upsert_decision` and returns the record. `extract_all` iterates every session in the DB
via `store.all_session_ids()` (unfiltered; extraction is a backend job, not a user query; no SQL
outside `store.py`/`store_pg.py`).

The core principle: **separate what Claude suggested, what was executed, what tests verified, and what
was committed.** Text never raises verification; only events do.

Heuristic rules (deterministic, process events in `seq` order):
- **problem**: first PROMPT's content, first sentence(s), ≤ 200 chars. evidence["problem"] = [seq].
- **tags**: lowercase keywords from a vocabulary (auth, jwt, session, token, refresh, timeout, database,
  query, index, pool, redis, cache, test, flaky, webhook, stripe, docker, ci, login, react, mobile, csv,
  migration, rate-limit, logging, …) found in all text + file path stems.
- **alternatives**: sentences from PROMPT/ASSISTANT text containing comparison cues
  (`" or "` inside a question, `vs`, `versus`, `compare`, `alternative`, `instead of`, `option`).
  Store the sentences (≤ 200 chars each, deduped). evidence["alternatives"] = seqs.
- **decision**: sentences with decision cues (`let's go with`, `go with`, `decision:`, `we'll use`,
  `i'll use`, `chose`, `decided`, `recommend`). Prefer the developer's PROMPT if it contains a cue,
  else the first assistant sentence. evidence["decision"] = seqs.
- **attempts**: walk events with `pending` (list of action events) and `intent` (latest PROMPT/ASSISTANT
  text that is not pure feedback):
  - FILE_EDIT → add to pending.
  - COMMAND (not test/commit) → add to pending if pending is non-empty or the previous attempt failed;
    otherwise it is investigation (ignored for attempts).
  - Attempt description = the intent current just before the attempt's **first FILE_EDIT** (if it has
    edits) else just before its first action; first sentence(s) ≤ 240 chars.
  - TEST_RUN with pending → close attempt, outcome from status. TEST_RUN with no pending and no
    attempts yet and failed → reproduction (goes to errors only).
  - PROMPT that is feedback closes a pending attempt (or sets the outcome of the last attempt if it is
    still unknown): negative cues `still`, `doesn't work`, `not working`, `same error`, `didn't help`,
    `failing` → failed; positive cues `that worked`, `fixed it`, `works now`, `thanks, that`, `is fast now`
    → succeeded, and evidence["developer_confirmation"] gets the seq.
  - End of session with pending → close with outcome `unknown`.
  - attempt.evidence = seqs of its actions + the closing event; attempt.files = edited paths.
- **solution**: description of the last `succeeded` attempt ("" if none). evidence["solution"].
- **errors**: for failed TEST_RUN/COMMAND and ERROR events, the most informative line: first line
  matching `\w+(\.\w+)*(Error|Exception)\b.*` or starting with `FAILED`/`E `; ≤ 200 chars, deduped.
- **files**: unique FILE_EDIT paths in order. **commits**: `meta["commit_hash"]` of COMMIT events with status ok.
- **verification** (relative to the last FILE_EDIT/action of the last succeeded attempt, else of the last edit):
  - a passing TEST_RUN after it, and an ok COMMIT after that test → COMMITTED
  - a passing TEST_RUN after it → TEST_VERIFIED
  - an ok COMMAND (not test, not commit) after the last edit → EXECUTED
  - positive developer feedback → DEVELOPER_REPORTED
  - otherwise NONE. evidence["verification"] = seqs of the test/commit/command used.

LLM extractor (optional, `pip install team-memory[llm]`): Claude extracts problem, tags, alternatives,
decision, attempts (with evidence seqs) and solution via structured outputs. **verification, files,
commits, errors are always recomputed by the heuristic** (an LLM may not upgrade verification);
attempts whose evidence seqs do not exist are dropped; on any error fall back to the heuristic and set
`extractor="heuristic"`. Use exactly this SDK pattern:
```python
from pydantic import BaseModel
import anthropic
client = client or anthropic.Anthropic()
resp = client.beta.messages.parse(
    model="claude-opus-5-5", max_tokens=16000,
    betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    output_config={"effort": "medium"},
    system="...", messages=[{"role": "user", "content": transcript_text}],
    output_format=ExtractionModel,          # a pydantic BaseModel
)
if resp.stop_reason == "refusal": -> fall back
data = resp.parsed_output
```
Tests must not call the network: inject a fake client.

**Eval (`evals/eval_extractor.py`)** — load all dummy sessions with `load_dummy_sessions`, run
`extract_all`, compare against `rich_sessions()` truth (lowercase substring checks):

| metric | definition | threshold |
|---|---|---|
| problem_acc | any `problem_any` keyword in problem (vacuous if list empty) | ≥ 0.9 |
| solution_acc | any `solution_any` in solution | ≥ 0.8 |
| failed_attempts_acc | #failed attempts ≥ `failed_attempts_min` | ≥ 0.9 |
| alternatives_acc | any `alternatives_any` in joined alternatives (only where list non-empty) | ≥ 0.8 |
| decision_acc | any `decision_any` in decision (only where non-empty) | ≥ 0.8 |
| files_recall | truth files ⊆ record.files | ≥ 0.95 |
| commits_acc | record.commits == truth commits | == 1.0 |
| verification_acc | exact verification level match | == 1.0 |
| verification_overclaims | records whose level is *above* truth | == 0 |
| evidence_validity | every evidence seq / attempt seq exists in the session | == 1.0 |

---

## 7. search — Search & Question-Answering engine

```python
@dataclass
class Hit:
    session_id: str; developer_id: str; project: str; score: float
    decision: DecisionRecord | None; snippets: list[str]

@dataclass
class Answer:
    intent: str            # activity | problem_history | compare | cross_developer | decision_history | related_files | search
    text: str              # markdown, evidence-cited
    sessions: list[str]    # session ids used, best first
    data: dict             # structured payload for MCP clients

class SearchEngine:
    def __init__(self, store: Store, now: datetime | None = None)
    def search(self, requester, query, developer=None, project=None, limit=5) -> list[Hit]
    def developer_activity(self, requester, developer, project=None, since=None, until=None,
                           event_types=None, limit=50) -> list[Event]
    def problem_history(self, requester, problem, developer=None, limit=3) -> list[dict]
    def compare(self, requester, developer1, developer2, topic) -> dict
    def decision_history(self, requester, feature, limit=5) -> list[DecisionRecord]
    def related_sessions(self, requester, file_path) -> list[dict]
    def ask(self, requester, question) -> Answer
```
- **Every** read goes through store methods that apply `visible_sql` for `requester`. Never return
  a session the requester cannot view (private sessions of others, other projects).
- `search`: hybrid retrieval = BM25 over `decisions_fts` and `events_fts` (query expanded with a small
  synonym map: auth↔authentication/login/jwt/token; timeout↔timed out/slow/latency; db↔database/sql/
  postgres/query/pool; etc.) + cosine similarity of hashed bag-of-words/char-trigram vectors over
  `DecisionRecord.search_text()`; fuse with reciprocal-rank fusion; group by session.
- `ask` intent routing: two developer names + compare/differ/vs → compare; developer + execute/ran/run/
  command → activity (parse today / yesterday / this week / last week / last N days relative to `now`);
  try/tried/attempt/before fixing/fail → problem_history; "has anyone / did anyone / anyone already /
  who has" → cross_developer (problem_history over all visible developers); why/decided/decision/chose →
  decision_history; a path-like token (contains `/` or a file extension) → related_files; developer +
  how → problem_history filtered to that developer; else search.
- Answers cite evidence as `[session:<id> #<seq>]`, list files and commits, and phrase verification
  honestly:
  committed → "verified by passing tests and committed (commit <hash>)";
  test_verified → "verified by passing tests (not committed)";
  executed → "applied (a command ran successfully) but not verified by tests";
  developer_reported → "the developer reported it worked; not independently verified";
  none → split by event evidence (`search.change_evidence`, never text claims):
    no file edits → "suggested only; no evidence it was applied";
    edits, then the test runs after the last edit failed with none passing → "changed but NOT verified: the test run failed";
    edits, no test run after them → "changed but NOT verified: no passing test run".
  Never write "verified by passing tests" for executed / developer_reported / none.
- If nothing visible matches, say so plainly (no fabricated answer).

**Eval (`evals/eval_search.py`)** uses `evals/golden.py` (owned by the evaluator agent):

| metric | threshold |
|---|---|
| recall@3 (expected session in top 3 of `ask().sessions`) | ≥ 0.9 |
| mrr | ≥ 0.75 |
| intent_acc | ≥ 0.85 |
| fact_recall (must_contain found in answer text, case-insensitive) | ≥ 0.9 |
| privacy_leaks (forbidden sessions in results or must_not_contain in text) | == 0 |
| verification_honesty | == 1.0 |
| p95_latency_ms | ≤ 200 |

---

## 8. mcp_server — Shared Claude memory (MCP)

FastMCP server `team-memory` (stdio). Requester identity = `TEAM_MEMORY_DEVELOPER`; DB = `TEAM_MEMORY_DB`.
Tools: `ask_team_memory(question)`, `search_team_memory(query, developer?, project?, limit?)`,
`get_developer_activity(developer, project?, since?, until?, event_type?)`, `get_problem_history(problem, developer?)`,
`compare_implementations(developer1, developer2, topic)`, `get_decision_history(feature)`,
`get_related_sessions(file_path)`, `get_session_timeline(session_id)`, `share_session(session_id, share)`,
`team_roster()`. Eval: the five core workflows end-to-end through the MCP tool layer.

---

## 9. Storage backends: Postgres + pgvector (`store_pg`)

Production storage is PostgreSQL 17 + pgvector, run with Docker Compose. SQLite (`store.Store`) stays
the backend for tests, the demo and single-machine use. **Both backends expose the same public API
(`StoreAPI`)**, so collector / extractor / search / mcp_server / cli do not know which one they hold.
This module creates the vector column, the index and the store methods. It **does not choose, import or
call an embedding model**: vectors are optional and nullable, and are written by a later worker.

Files: `src/team_memory/store_pg.py` (new), `tests/test_store_pg.py` (new), `evals/eval_store_pg.py` (new),
`docker-compose.yml`, `.env.example`, `docker/initdb/01-init.sql` (new). It also changes the existing
modules listed in §9.11. Those changes are part of this module's work and are gated with it.

### 9.1 Selection: `open_store`

Lives in `store.py` (so importing `store` never imports psycopg; `store_pg` is imported lazily):

```python
def is_pg_url(value: str | os.PathLike | None) -> bool      # str(value) starts with "postgresql://" or "postgres://" (case-insensitive)
def open_store(url_or_path: str | os.PathLike | None = None, *, long_lived: bool = False) -> StoreAPI
```
- `url_or_path=None` → `config.db_target()` (raw `TEAM_MEMORY_DB` string, else the default SQLite path).
- `is_pg_url(...)` → `PgStore(url, pool=long_lived)`; otherwise → `Store(path)`. `long_lived` has no effect on SQLite.
- psycopg not importable and a PG URL was given → raise `StoreUnavailable("PostgreSQL backend requires: pip install -e .[pg]")`.
  Postgres unreachable → `StoreUnavailable` (§9.10). **Never fall back to SQLite silently.**
- `Store(path)` called with a PG URL raises `ValueError("use open_store() for PostgreSQL URLs")`. Today
  `Path("postgresql://u:p@h/db")` would silently create a junk SQLite file.
- Call sites: `collector.main()` → `open_store()` (short-lived, one connection);
  `mcp_server.build_server()` → `store or open_store(long_lived=True)` (pooled); `cli._store(args)` →
  `open_store(args.db)`; `cli seed-demo` → see §9.8. Nothing else constructs `Store(...)` directly
  except tests and evals that need SQLite specifically.

`StoreAPI` is a `typing.Protocol` in `store.py` that lists every public method in §9.3 and §9.6.
Collector, extractor, search and mcp_server annotate with `StoreAPI` instead of `Store`.
`Store.conn` and `Store.tx()` are **SQLite internals, not part of `StoreAPI`**. No module other than
`store.py` may touch them (tests: see §9.9).

New exceptions in `store.py` (shared by both backends; existing `TeamFullError`, `PermissionDenied` and
`NotFound` are reused unchanged by `PgStore`):
```python
class StoreUnavailable(RuntimeError): ...        # backend cannot be reached / driver missing
class EmbeddingDimError(ValueError): ...         # wrong vector length, or DB dim != config dim with embeddings present
```

### 9.2 Config additions (`config.py`)
```python
EMBEDDING_DIM: int          # int(os.environ.get("TEAM_MEMORY_EMBEDDING_DIM", "1024")); must be 1..2000, else ValueError at import
def db_target() -> str      # raw TEAM_MEMORY_DB (no Path mangling) or str(default SQLite path)
PG_SCHEMA: str              # os.environ.get("TEAM_MEMORY_PG_SCHEMA", "team_memory")
PG_CONNECT_TIMEOUT: int     # int(os.environ.get("TEAM_MEMORY_PG_CONNECT_TIMEOUT", "5")) seconds
```
`db_path()` is unchanged and remains SQLite-only.

**Why 1024 dimensions:** it is the native size of the most likely candidates: Voyage (`voyage-3`,
`voyage-3-large` default; Anthropic's recommended embedding provider), `bge-m3`, `bge-large`, `e5-large`,
`mxbai-embed-large`. OpenAI `text-embedding-3-*` can be shortened to 1024 with `dimensions=`. It is also well
under pgvector's 2000-dim HNSW limit for `vector`. At team scale (thousands of decisions) storage is
about 4 KB per row, which is negligible. The 2000 cap is enforced because HNSW on `vector` cannot index more.

### 9.3 Backend-neutral API changes (both `Store` and `PgStore`)

Everything in the existing store contract stays, with these changes:

```python
# full-text search: plain terms, each backend builds its own query
def search_events(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                  limit: int = 20) -> list[tuple[Event, float]]
def search_decisions(self, requester: str, terms: Sequence[str], developer_id: str | None = None,
                     limit: int = 20) -> list[tuple[DecisionRecord, float]]

# replacements for SQL that leaked out of store.py (backend jobs, NOT user queries, never exposed via MCP)
def last_event(self, session_id: str) -> Event | None          # highest seq of the session, unfiltered
def all_session_ids(self) -> list[str]                         # ORDER BY started_at, id; unfiltered
def index_counts(self) -> dict[str, int]                       # {"events","events_indexed","decisions","decisions_indexed"}

def __enter__(self) -> Self; def __exit__(self, *exc) -> None  # close()
```

Shared pure helpers in `store.py`, used by both backends:
```python
def fts_terms(terms: Iterable[str]) -> list[str]   # tokens via _TOKEN_RE on lowercase, len > 1, deduped, input order
def fts_query(terms: Iterable[str]) -> str         # unchanged output; now '" OR ".join(f'"{t}"' for t in fts_terms(terms))' (SQLite-only use)
def sanitize_text(s: str) -> str                   # "\x00" and lone surrogates -> "\ufffd"
def sanitize_obj(o: Any) -> Any                    # sanitize_text applied recursively to str in dict/list (keys too)
def to_utc_iso(value: str | datetime | None) -> str | None   # parse ISO-8601 (accepts "Z"; naive = UTC) -> datetime.astimezone(UTC).isoformat(); invalid -> ValueError
def validate_vector(vector: Sequence[float], dim: int) -> list[float]   # len == dim else EmbeddingDimError; NaN/inf or zero norm -> ValueError
def cosine(a: Sequence[float], b: Sequence[float]) -> float
```

Rules (both backends, so parity holds):
- **Terms, not MATCH strings.** `search_*` calls `fts_terms(terms)`. Empty result → return `[]` without
  querying. If `terms` is a `str`, raise `TypeError("terms must be a list of strings")`. A bare string
  would otherwise be split into characters and silently match nothing.
- **Scores: higher = better on both backends.** SQLite returns `-bm25(...)`; Postgres uses the formula in
  §9.4. Results come best-first, with ties broken by `id` ascending. Scales are backend-specific; callers
  (search) use **only the order** (RRF). Search already ignores the values.
- **Timestamps** (`started_at`, `ended_at`, `ts`, `created_at`, `joined_at`, audit `ts`, and the
  `query_events` `since`/`until` arguments) go through `to_utc_iso` on write and on filter. Reads return
  UTC ISO strings with offset `+00:00` (microseconds only if non-zero). Dummy data is already UTC, so
  existing outputs are unchanged. This also fixes SQLite string comparison for mixed offsets.
- **NUL bytes:** every text value written (event content/command/tool/file_path/status/meta, session
  title/transcript_path, developer name/role, decision data and search_text, audit detail) goes through
  `sanitize_text`/`sanitize_obj`. **Identifiers** (session id, developer id, project) that contain
  `\x00` → `ValueError` (never altered, or later lookups would miss). Postgres rejects NUL in `text`
  and `\u0000` in `json`/`jsonb`. SQLite applies the same rule so both backends store identical text.
- **Deterministic ordering:** `list_sessions ... ORDER BY started_at, id`; `list_decisions ... ORDER BY
  created_at, id`. `query_events` and the others are unchanged (already deterministic).
- **Mutations and their audit row commit in one transaction** (`add_developer`, `remove_developer`,
  `set_share`, `delete_session`). The ownership check in `set_share`/`delete_session` reads the session
  inside that same transaction (`SELECT ... FOR UPDATE` on PG; `BEGIN IMMEDIATE` on SQLite).
- **SQLite concurrency fix (required, invariant bug today):** `add_developer` and `add_event` must run
  `BEGIN IMMEDIATE` *before* the `COUNT(*)` / `MAX(seq)` read. With Python's implicit transactions the
  SELECT currently runs outside the transaction, so two hook processes can both count 19 and insert →
  21 members, or both pick the same seq → `IntegrityError` → a lost event (collector hooks are async).
- Requester `None`/`""` → nothing visible (empty results), as today.
- The store **never redacts**. The collector redacts before calling `add_event`, as now.

### 9.4 `PgStore` (`store_pg.py`)

```python
class PgStore:   # implements StoreAPI
    def __init__(self, url: str, *, schema: str | None = None, pool: bool = False,
                 min_size: int = 1, max_size: int = 4, connect_timeout: int | None = None,
                 statement_timeout_ms: int | None = None)
    def init(self) -> dict[str, Any]       # idempotent migrations; returns {"schema_version", "vector_version", "embedding_dim"}
    def close(self) -> None
    def drop_schema(self) -> None          # DROP SCHEMA <schema> CASCADE (tests, seed-demo --force only)
    @staticmethod
    def visible_sql(alias: str = "s") -> str
    # ... every StoreAPI method, same signatures/semantics as Store
```
- `schema` defaults to `config.PG_SCHEMA`. It must match `^[a-z_][a-z0-9_]{0,62}$` (else `ValueError`)
  and is always quoted with `psycopg.sql.Identifier`. Every connection runs
  `SET search_path TO <schema>, public` (the `vector` type lives in `public`) and `SET TIME ZONE 'UTC'`.
- `__init__` connects, then calls `init()`, then (if `pool`) creates the pool. The pool is created only
  after the schema exists.
- Connections are `autocommit=True`. Single-statement reads run as-is; every write method wraps its
  statements in `with conn.transaction():`. No connection is ever left idle-in-transaction.
- `pool=False`: one connection guarded by a `threading.RLock`. `pool=True`:
  `psycopg_pool.ConnectionPool(min_size, max_size, open=True, check=ConnectionPool.check_connection,
  max_idle=300, reconnect_timeout=30, configure=<search_path + timezone>)`, safe for threads.
- `statement_timeout_ms` default: 10_000 when `pool=False` (hook processes must not hang) and 30_000
  when pooled. Set per connection with `SET statement_timeout`. `SET lock_timeout = '5s'` always.
- All SQL uses psycopg named parameters (`%(name)s`). A literal `%` in SQL text must be `%%`. LIKE
  patterns are always passed as parameters.

**Visibility (same semantics as SQLite):**
```python
@staticmethod
def visible_sql(alias: str = "s") -> str:
    return (f"({alias}.developer_id = %(requester)s OR ({alias}.share = 'team' AND {alias}.project IN "
            f"(SELECT project FROM project_members WHERE developer_id = %(requester)s)))")
```
Every read of developer activity (`can_view`, `list_sessions`, `query_events`, `search_events`,
`list_decisions`, `search_decisions`, `nearest_decisions`) joins `sessions s` and includes this predicate
**in the same SQL statement**. The unfiltered single-row getters (`get_session`, `get_events`,
`get_decision`, `last_event`) and backend-job methods (`all_session_ids`, `index_counts`,
`decisions_missing_embedding`, `stats`) are unchanged in meaning. Callers gate them with `can_view`,
or they are backend-only. `query_events(file_path=...)` uses `replace(e.file_path, '\', '/') ILIKE %(fp)s`.
That is ILIKE, not LIKE, to match SQLite's ASCII-case-insensitive LIKE.

**Schema (migration v1, all `IF NOT EXISTS`, inside schema `<schema>`):**
```sql
CREATE EXTENSION IF NOT EXISTS vector;            -- skipped if pg_extension already has it (no privilege needed then)
CREATE TABLE schema_meta (key text PRIMARY KEY, value text NOT NULL);   -- schema_version, created_at, embedding_dim
CREATE TABLE developers (id text PRIMARY KEY, name text NOT NULL, role text NOT NULL DEFAULT '',
                         joined_at timestamptz NOT NULL);
CREATE TABLE project_members (project text NOT NULL, developer_id text NOT NULL REFERENCES developers(id),
                              PRIMARY KEY (project, developer_id));
CREATE INDEX idx_members_dev ON project_members(developer_id);
CREATE TABLE sessions (id text PRIMARY KEY, developer_id text NOT NULL REFERENCES developers(id),
    project text NOT NULL, started_at timestamptz NOT NULL, ended_at timestamptz,
    share text NOT NULL DEFAULT 'private' CHECK (share IN ('private','team')),
    title text NOT NULL DEFAULT '', transcript_path text);
CREATE INDEX idx_sessions_dev ON sessions(developer_id, project);
CREATE INDEX idx_sessions_team ON sessions(project) WHERE share = 'team';
CREATE TABLE events (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    developer_id text NOT NULL, project text NOT NULL, seq integer NOT NULL, ts timestamptz NOT NULL,
    type text NOT NULL, content text NOT NULL DEFAULT '', tool text, command text, file_path text, status text,
    meta json NOT NULL DEFAULT '{}',
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, regexp_replace(
        coalesce(content,'') || ' ' || coalesce(command,'') || ' ' || coalesce(file_path,''),
        '[^[:alnum:]]+', ' ', 'g'))) STORED,
    UNIQUE (session_id, seq));
CREATE INDEX idx_events_dev_ts ON events(developer_id, ts);
CREATE INDEX idx_events_file ON events(file_path);
CREATE INDEX idx_events_tsv ON events USING gin (tsv);
CREATE TABLE decisions (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL UNIQUE REFERENCES sessions(id) ON DELETE CASCADE,
    developer_id text NOT NULL, project text NOT NULL, problem text NOT NULL, verification text NOT NULL,
    data json NOT NULL, search_text text NOT NULL, created_at timestamptz NOT NULL,
    embedding vector(<EMBEDDING_DIM>), embedding_model text, embedded_at timestamptz,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig,
        regexp_replace(search_text, '[^[:alnum:]]+', ' ', 'g'))) STORED);
CREATE INDEX idx_decisions_tsv ON decisions USING gin (tsv);
CREATE INDEX idx_decisions_embedding ON decisions USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE TABLE audit_log (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, ts timestamptz NOT NULL,
    actor text NOT NULL, action text NOT NULL, target text, detail text);
-- team cap guard (defence in depth, see "Team cap")
CREATE OR REPLACE FUNCTION enforce_team_cap() RETURNS trigger ... ;
CREATE TRIGGER trg_team_cap BEFORE INSERT ON developers FOR EACH ROW EXECUTE FUNCTION enforce_team_cap();
```
- `json` (not `jsonb`) for `meta`/`data`: it keeps key order byte-for-byte like SQLite's TEXT, so
  `DecisionRecord`/`Event` round-trips are identical across backends. `audit_log.detail` stays a JSON
  *string*, and `audit_entries()` returns the same dict shape as SQLite (`detail` is `str | None`).
- `regexp_replace(... '[^[:alnum:]]+' ...)` before `to_tsvector` mirrors FTS5 `unicode61` splitting.
  Without it the PG parser keeps `app/db.py`, hyphenated words and e-mails/hosts as single lexemes, and
  `db` would not match. `'english'` (Snowball) differs slightly from FTS5 `porter` and drops English
  stopwords; search already removes stopwords from queries, so the effect is small (measured by `fts_overlap`).
- Deleting a session cascades to events and the decision. The embedding is a column on `decisions`, so
  it goes with it. `delete_session` still issues explicit `DELETE`s in one transaction, in the same order
  as SQLite, plus the audit insert. The FK cascade is a safety net. `remove_developer` mirrors SQLite:
  it deletes each session via `delete_session` (audited), then memberships, then the developer.

**Migrations / `init()`:** an ordered list `MIGRATIONS: list[tuple[int, str]]` (v1 = the schema above).
Fast path: if `to_regclass('<schema>.schema_meta')` exists and `schema_version == latest`, do nothing
beyond the embedding-dim check. Otherwise, in one transaction: `CREATE SCHEMA IF NOT EXISTS`,
`SELECT pg_advisory_xact_lock(<MIGRATION_LOCK_KEY>)`, re-read the version, apply each pending step,
update `schema_version`, and set `created_at` (first time only). Concurrent `CREATE TABLE IF NOT EXISTS`
can raise unique violations on `pg_type`, which is why the lock is mandatory. Lock keys are
module constants: `MIGRATION_LOCK_KEY = 0x7EA3_0001`, `TEAM_CAP_LOCK_KEY = 0x7EA3_0002`.
- **Embedding-dim check** (after migrations): read the column's declared dim
  (`format_type(atttypid, atttypmod)` from `pg_attribute`). If it equals `config.EMBEDDING_DIM`, OK.
  If it differs and **no row has a non-null embedding**, run in one transaction:
  `DROP INDEX idx_decisions_embedding; ALTER COLUMN embedding TYPE vector(N); CREATE INDEX ...`, then
  update `schema_meta.embedding_dim`. If it differs and embeddings exist, raise
  `EmbeddingDimError("database has vector(<old>) embeddings; TEAM_MEMORY_EMBEDDING_DIM=<new>")`.
  Never truncate or drop vectors silently.
- Record `SELECT extversion FROM pg_extension WHERE extname='vector'` as `vector_version`.

**Team cap under concurrency (never 21):**
- `add_developer(dev_id, ...)` runs in one transaction:
  `SELECT pg_advisory_xact_lock(TEAM_CAP_LOCK_KEY)`, then return the existing row if `dev_id` exists
  (idempotent), else `SELECT count(*) FROM developers`. If the count is `>= config.MAX_TEAM_SIZE`, raise
  `TeamFullError` (same message as SQLite). Otherwise `INSERT ... ON CONFLICT (id) DO NOTHING` and audit.
  After the lock, READ COMMITTED takes a fresh snapshot per statement, so the count sees every committed
  insert. Connections must stay READ COMMITTED (the default). Never wrap this in REPEATABLE READ.
- Trigger `enforce_team_cap()` (BEFORE INSERT on developers): `PERFORM pg_advisory_xact_lock(<key>)`;
  if `NEW.id` already exists, `RETURN NEW` (lets ON CONFLICT DO NOTHING proceed); if
  `count(*) >= <cap>`, `RAISE EXCEPTION 'team_full' USING ERRCODE = 'check_violation'`. The cap is written
  into the function body by `init()` from `config.MAX_TEAM_SIZE` (`CREATE OR REPLACE` on each migration
  run). `add_developer` maps that error to `TeamFullError`. This makes raw SQL inserts obey the cap too.

**Per-session `seq` without duplicates:** `add_event`, in one transaction:
`SELECT 1 FROM sessions WHERE id = %(sid)s FOR UPDATE` (serialises writers of one session; a missing
session → `NotFound`), then `COALESCE(MAX(seq), 0) + 1` if `event.seq is None`, then `INSERT ... RETURNING id`.
An explicit duplicate `seq` → `ValueError("duplicate seq <n> for session <id>")`. SQLite wraps its
`IntegrityError` the same way.

**Full-text query and score (Postgres):** with `toks = fts_terms(terms)` and each token's `_` replaced by a space:
```sql
WITH q AS (SELECT t, phraseto_tsquery('english', t) AS tq FROM unnest(%(toks)s::text[]) AS t),
     qn AS (SELECT q.tq, ln(1 + (n.total - c.df + 0.5) / (c.df + 0.5)) AS idf
            FROM q, (SELECT count(*) AS total FROM decisions) n,
                 LATERAL (SELECT count(*) AS df FROM decisions WHERE tsv @@ q.tq) c
            WHERE numnode(q.tq) > 0)
SELECT d.*, sum(qn.idf * ts_rank(d.tsv, qn.tq, 1)) AS score
FROM decisions d JOIN sessions s ON s.id = d.session_id JOIN qn ON d.tsv @@ qn.tq
WHERE <visible_sql> [AND d.developer_id = %(dev)s]
GROUP BY d.id ORDER BY score DESC, d.id LIMIT %(limit)s
```
(`search_events` is the same over `events`.) Semantics match FTS5's OR of quoted phrases. The score is
BM25-like: sum over matched terms of idf × length-normalised term frequency. As in FTS5, document
frequencies are corpus-wide; they shape only the order, never which rows come back. Tokens that become
empty after stopword removal (`numnode = 0`) are dropped. If none remain, return `[]`.

### 9.5 Sharing, deletion, audit (PG)
Same rules as SQLite: owner-only `set_share`/`delete_session` (`PermissionDenied`), `NotFound` for
unknown ids, `share` must be in `config.SHARE_MODES`. Mutation + audit row are in one transaction
(§9.3). After `delete_session` no event, decision, tsvector or embedding of that session remains
(tested by `delete_cascade_ok`).

### 9.6 Vector API (both backends)

```python
def set_decision_embedding(self, decision_id: int, vector: Sequence[float], model: str | None = None) -> None
def get_decision_embedding(self, decision_id: int) -> list[float] | None
def decisions_missing_embedding(self, limit: int = 100) -> list[DecisionRecord]   # embedding IS NULL, ORDER BY id; backend job
def nearest_decisions(self, requester: str, vector: Sequence[float], k: int = 10,
                      project: str | None = None, developer_id: str | None = None,
                      exact: bool = False) -> list[tuple[DecisionRecord, float]]
```
- Backend jobs (`set_/get_decision_embedding`, `decisions_missing_embedding`) take no requester and are
  **never exposed through MCP or search**. The future embedding worker uses them.
- `validate_vector(vector, config.EMBEDDING_DIM)` on every write and query: wrong length →
  `EmbeddingDimError(f"expected {dim} dimensions, got {n}")`. NaN/inf or a zero vector → `ValueError`
  (cosine is undefined; pgvector would return NaN). `k < 1` or `k > 1000` → `ValueError`.
- Unknown `decision_id` → `NotFound`. `set_decision_embedding` also sets `embedding_model` and `embedded_at = now()`.
- **Staleness:** `upsert_decision` keeps the embedding only if the new `search_text()` equals the stored
  one. Otherwise it sets `embedding`, `embedding_model` and `embedded_at` to NULL in the same statement.
- Result: `(DecisionRecord, similarity)` with `similarity = 1 - cosine_distance` in [-1, 1], best first,
  ties broken by `d.id` ascending. Length = `min(k, number of visible in-scope decisions with an embedding)`.
- **PG query (visibility inside the same statement, never a post-filter):**
  ```sql
  SELECT d.*, 1 - (d.embedding <=> %(q)s::vector) AS similarity
  FROM decisions d JOIN sessions s ON s.id = d.session_id
  WHERE d.embedding IS NOT NULL AND <visible_sql> [AND d.project = %(project)s] [AND d.developer_id = %(dev)s]
  ORDER BY d.embedding <=> %(q)s::vector, d.id LIMIT %(k)s
  ```
  Run it in a transaction with `SET LOCAL hnsw.iterative_scan = 'strict_order'` and
  `SET LOCAL hnsw.ef_search = <max(40, 4*k)>`. Plain HNSW returns only `ef_search` candidates and then
  filters, which can drop visible rows when the filter is selective. Iterative scan (pgvector ≥ 0.8.0)
  keeps scanning until `k` rows pass. If `vector_version < 0.8.0`, or `exact=True`, run with
  `SET LOCAL enable_indexscan = off` (exact sequential scan; trivial at team scale). Vectors are sent as
  the text literal `'[v1,v2,...]'` cast `::vector` and read back with `embedding::text`, so the
  `pgvector` Python package (and numpy) is **not imported**.
- **SQLite fallback:** add nullable columns to `decisions`: `embedding BLOB` (float32 little-endian,
  `array('f').tobytes()`, the same precision as pgvector), `embedding_model TEXT`, `embedded_at TEXT`. Use an
  idempotent migration: `PRAGMA table_info` check, then `ALTER TABLE ... ADD COLUMN`. Add a table
  `schema_meta(key TEXT PRIMARY KEY, value TEXT)` holding `embedding_dim`, with the same dim-mismatch rule
  as PG (update if no embeddings, else `EmbeddingDimError` at open). `nearest_decisions` selects
  `d.*, d.embedding` with `visible_sql` and the scope filters **in SQL**, then computes brute-force
  `cosine` in Python, sorts by `(-sim, d.id)` and takes the top `k`. `exact` is accepted and ignored
  (always exact).
- Search does **not** call `nearest_decisions` yet (no embedding model). See Open questions.

### 9.7 Docker
`docker-compose.yml` (project root):
```yaml
services:
  db:
    image: pgvector/pgvector:pg17
    container_name: team-memory-db
    environment:
      POSTGRES_USER: ${TEAM_MEMORY_PG_USER:-team_memory}
      POSTGRES_PASSWORD: ${TEAM_MEMORY_PG_PASSWORD:-team_memory_dev}
      POSTGRES_DB: ${TEAM_MEMORY_PG_DB:-team_memory}
    ports: ["127.0.0.1:${TEAM_MEMORY_PG_PORT:-5433}:5432"]     # loopback only: dev credentials never on the LAN
    volumes:
      - team_memory_pg:/var/lib/postgresql/data
      - ./docker/initdb:/docker-entrypoint-initdb.d:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}"]
      interval: 2s
      timeout: 3s
      retries: 30
      start_period: 5s
    restart: unless-stopped
volumes:
  team_memory_pg:
```
- `docker/initdb/01-init.sql` (first start only): `CREATE EXTENSION IF NOT EXISTS vector;`
  `CREATE DATABASE team_memory_test;` `\c team_memory_test` `CREATE EXTENSION IF NOT EXISTS vector;`
- `.env.example` documents `TEAM_MEMORY_PG_USER/PASSWORD/DB/PORT` with the defaults above. `.env` is
  never committed (add to `.gitignore`). These are **dev-only credentials**.
- URL format: `postgresql://<user>:<password>@<host>:<port>/<db>`, e.g.
  `TEAM_MEMORY_DB=postgresql://team_memory:team_memory_dev@localhost:5433/team_memory`.
  Test DB: `TEAM_MEMORY_TEST_PG_URL` (default `postgresql://team_memory:team_memory_dev@localhost:5433/team_memory_test`).
- CLI helpers (`cli.py`):
  - `team-memory db-up [--compose-file PATH]` runs `docker compose -f <file> up -d --wait db`. The file is
    found by walking up from cwd, or given with `--compose-file`. If `docker` is not on PATH, print
    "Docker not found: install Docker Desktop" and exit 1. On success it prints the URL to export.
  - `team-memory db-down`: `docker compose stop db` (keeps the volume).
  - `team-memory db-init [--db URL]`: `open_store(url).init()`, prints the returned dict.
  - `team-memory db-status [--db URL]`: reachability, schema_version, vector_version, embedding_dim, `stats()`.

### 9.8 Dependencies, CLI and the demo
- `pyproject.toml`: `pg = ["psycopg[binary,pool]>=3.2"]`. **Deviation from the requested extra:**
  `pgvector>=0.3` is left out because the Python `pgvector` package requires numpy, and the text-literal
  protocol in §9.6 makes it unnecessary (see Open questions).
- **Python 3.15 on Windows:** I could not confirm from here that `psycopg-binary` publishes cp315
  win_amd64 wheels. The coder checks with
  `.venv\Scripts\python.exe -m pip install -e ".[pg]"`. If there is no matching distribution:
  (1) install pure-Python `psycopg[pool]` plus libpq. Get libpq from the PostgreSQL 17 Windows client
  (`winget install PostgreSQL.PostgreSQL.17`, then add its `bin` to PATH so `libpq.dll` is found), set
  `PSYCOPG_IMPL=python` if needed, and change the extra to `psycopg[pool]>=3.2` with a README note.
  (2) Do **not** add a second driver (pg8000, asyncpg). (3) As a last resort, use a 3.13 venv only for the
  PG gate, and flag it to the orchestrator. `psycopg-pool` is pure Python.
- `cli seed-demo --db postgresql://...`: refuse if `stats()["developers"] > 0` unless `--force`;
  `--force` calls `drop_schema()` and reopens. SQLite behaviour is unchanged.

### 9.9 Module gate wiring and tests
`scripts/hooks/modules.json` gets:
```json
"store_pg": {"tests": ["tests/test_store_pg.py"], "eval": "store_pg",
             "deps": ["store", "collector", "extractor", "search", "dummy_data"]}
```
So any change to store/collector/extractor/search re-gates `store_pg` (and needs Postgres up; see risks).

**Fail, never skip.** `tests/test_store_pg.py` and `evals/eval_store_pg.py` must not use
`pytest.skip`, `skipif`, `importorskip` or `xfail`. A session-scoped fixture `pg_url` connects to
`TEAM_MEMORY_TEST_PG_URL` (timeout 5 s). On failure it calls
`pytest.fail("Postgres unreachable at <url without password>: <err>. Run: team-memory db-up", pytrace=False)`.
A missing psycopg is an import error → collection error → non-zero exit. The eval raises
`StoreUnavailable`; `run_evals` counts a crash as a failing eval. There is no opt-out env var.
A meta-test `test_no_skips_in_pg_suite` reads the test file's source and asserts none of those
markers appear.

**Isolation:** each test function gets a fresh schema `tm_t_<pid>_<uuid8>` in `team_memory_test`
(`PgStore(url, schema=...)`), dropped in teardown. The eval uses `tm_eval_<uuid8>`, dropped in
`finally`. At session start the fixture drops `tm_t_%`/`tm_eval_%` schemas whose
`schema_meta.created_at` is more than 1 hour old (crashed runs), leaving concurrent gate runs alone.

**Shared suite over both backends:**
- `tests/conftest.py`: keep `store` and `team_store` (SQLite). Add `store_factory`, a fixture returning
  a zero-arg callable that opens **another handle to the same database** (`Store(same_path)`).
  Concurrency tests use it.
- `tests/test_store.py`: convert `fts_query([...])` calls to plain lists, and define
  `__all__ = [<every backend-neutral test name>, "_session"]`. These tests stay SQLite-only (not in
  `__all__`): `test_wal_file_store`, `test_fts_query_is_safe`, plus a new `test_sqlite_migrates_embedding_columns`.
- `tests/test_store_pg.py`: `from tests.test_store import *`, overrides `store` / `store_factory` with
  PG versions (`team_store` from conftest then builds on the PG `store`). It also runs a guard test
  that every `test_*` in `test_store` is either in `__all__` or in the explicit `SQLITE_ONLY` set,
  so a new store test cannot silently miss Postgres.
- `.conn` in tests: `test_extractor.py:313` → `dummy_store.stats()["sessions"]`; `:364` →
  `stats()["decisions"]`; `:365` → `index_counts()["decisions_indexed"]`. `test_store.py:113` (WAL
  pragma) stays SQLite-only.

New backend-neutral tests (in `test_store.py`, so they run on both backends):
- `last_event` (None for an empty or unknown session; highest seq otherwise); `all_session_ids` order;
  `index_counts` equal before/after upsert and after delete.
- `search_*` with a `str` → `TypeError`; empty or punctuation-only terms → `[]`; scores descending.
- Timestamps: `ts="2026-12-20T15:30:00+05:30"` reads back `"2026-12-20T10:00:00+00:00"`; `since`
  filter respects offsets; invalid `since` → `ValueError`.
- NUL: content/meta/title/decision text with `\x00` stored as `\ufffd` and searchable; session id with
  `\x00` → `ValueError`.
- `Store("postgresql://x")` → `ValueError`; `open_store` routing for `postgres://`, `postgresql://`,
  `POSTGRESQL://`, a path, `None`.
- Vectors (seeded vectors from `dummy_data.synthetic_embedding`): wrong dim → `EmbeddingDimError`;
  zero/NaN → `ValueError`; unknown id → `NotFound`; round-trip within 1e-6; nearest returns self first
  with sim ≥ 0.9999; private decision of meera never returned to rohit even when the query vector
  *equals* it; project/developer filters; stale embedding cleared on changed upsert and kept on an
  identical one; `decisions_missing_embedding`.
- Delete cascade: after `delete_session`, `get_decision_embedding(old_id) is None`, `nearest_decisions`
  for the owner excludes it, and `index_counts` decreased.
- Concurrent cap race (threads, one handle per thread via `store_factory`, `threading.Barrier`): seat
  `TEAM[:16]`, race the 5 candidates `TEAM[16:] + [EXTRA_DEVELOPER]`. Exactly 4 succeed, 1
  `TeamFullError`, `team_size() == 20`. Repeat 10 trials (remove the 4 winners between trials). This
  runs on SQLite too and fails today without the `BEGIN IMMEDIATE` fix.
- Concurrent seq: 8 threads × 25 `add_event` on one session → seqs exactly `1..200`, no exceptions.

PG-only tests (`test_store_pg.py`):
- `init()` twice is a no-op. 4 threads calling `init()` on a fresh schema → no error, one `schema_version`.
- Catalog checks: extension `vector` present; `decisions.embedding` type `vector(1024)`; an HNSW index
  with `vector_cosine_ops`; GIN on both `tsv` columns; trigger `trg_team_cap` present.
- Dim change: reopen with `TEAM_MEMORY_EMBEDDING_DIM=8` (monkeypatch `config.EMBEDDING_DIM`) and no
  embeddings → column becomes `vector(8)`; with one embedding present → `EmbeddingDimError`.
- Process-based cap race: `ProcessPoolExecutor` (spawn) with the worker in `tests/pg_workers.py`.
  Same 16+5 scenario → exactly 20.
- Raw-SQL `INSERT INTO developers` beyond 20 (psycopg connection in the test) → `check_violation` (trigger).
- Selective-filter vector test: 200 embedded decisions owned by others and private, 1 visible to the
  requester; `nearest_decisions(k=5, exact=False)` returns exactly that 1. This proves there is no
  post-filter drop.
- HNSW vs exact on the dummy set: `exact=False` top-5 ids equal `exact=True` top-5 ids for every
  decision used as the query.
- Unreachable server: `PgStore("postgresql://u:secretpw@127.0.0.1:1/x", connect_timeout=2)` raises
  `StoreUnavailable` within 5 s; the message has no `secretpw`; no SQLite file is created.
- Pool: `PgStore(pool=True)` serves 8 threads × 50 `can_view` calls; `close()` leaves no open connections.

`dummy_data` addition (the only allowed vector source in tests and evals):
```python
def synthetic_embedding(text: str, dim: int = config.EMBEDDING_DIM) -> list[float]
```
Deterministic, no model, no network. Sum of per-token Gaussian vectors seeded by
`sha256(token)` (tokens = lowercase `[a-z0-9]+`, per-token vectors `lru_cache`d), L2-normalised.
Texts sharing words are near; identical texts give identical vectors. Empty or no-token text → a
fixed seeded vector (never zero).

### 9.10 Edge cases and failure modes
- **Postgres down at startup:** `PgStore.__init__` raises
  `StoreUnavailable("cannot connect to PostgreSQL at <host>:<port>/<db>: <reason>. Start it with: team-memory db-up")`.
  The password is never in messages or logs. No fallback. The collector's `main()` still exits 0 and
  prints the error to stderr (hooks never break Claude Code), so **that hook's events are lost** (see
  Open questions). `mcp_server` fails to start with the message on stderr.
- **MCP server (long-lived):** pooled. A dropped connection is replaced by the pool's `check`; a query
  that fails mid-flight with `OperationalError` is retried **once** for reads only, never for writes.
- **Collector (short-lived):** one connection, `connect_timeout=5`, `statement_timeout=10s`; it runs the
  fast-path `init()` (one query) and closes.
- **Timezones:** `timestamptz` everywhere, session `TimeZone=UTC`, outputs via `to_utc_iso`.
  Naive inputs mean UTC.
- **NUL / surrogates:** §9.3. JSON values are sanitised before `json.dumps`.
- **Lock waits:** `lock_timeout=5s`. A cap-lock timeout surfaces as `StoreUnavailable("timed out waiting for team lock")`,
  never as success.
- **Schema/extension privileges:** if `vector` is missing and `CREATE EXTENSION` is denied, raise
  `StoreUnavailable("extension 'vector' missing; ask a DBA to run CREATE EXTENSION vector")`.
- **Large k / empty corpus:** `nearest_decisions` on a DB without embeddings → `[]`.

### 9.11 Contract changes to existing modules (the coder must update these, and they are gated)
| module | change |
|---|---|
| store | §9.1–9.3 and §9.6: `open_store`, `is_pg_url`, `StoreAPI`, new exceptions, terms-based `search_*` with higher-is-better scores, `last_event`, `all_session_ids`, `index_counts`, context manager, vector API + BLOB fallback + `schema_meta`, `sanitize_*`, `to_utc_iso`, ordering tie-breaks, audit in the same transaction, **`BEGIN IMMEDIATE` for cap and seq**, `ValueError` for duplicate seq and for PG URLs |
| search | drop the `fts_query` import; pass the expansion list: `store.search_decisions(requester, expansions, ...)` / `search_events(requester, expansions, ...)`; annotate `StoreAPI`. No ranking changes |
| collector | `_duplicate_assistant` → `ev = self.store.last_event(session_id); return bool(ev and ev.type == EventType.ASSISTANT and ev.content == content)`; `main()` → `open_store()` |
| extractor | `extract_all` → `store.all_session_ids()`; update §6's "direct SQL over sessions is fine" accordingly |
| mcp_server | `build_server`: `store or open_store(long_lived=True)` |
| cli | `_store` → `open_store(args.db)`; `db-up/db-down/db-init/db-status`; PG branch of `seed-demo` |
| config | `EMBEDDING_DIM`, `db_target()`, `PG_SCHEMA`, `PG_CONNECT_TIMEOUT` |
| dummy_data | `synthetic_embedding(text, dim)` |
| evals | `eval_store.py` passes term lists instead of `fts_query(...)`. `eval_search.py` is refactored to `evaluate(store) -> dict` plus `run()` (SQLite, unchanged metrics) so `eval_store_pg` can reuse it with the same `THRESHOLDS` |

### 9.12 Eval (`evals/eval_store_pg.py`)
Setup: a SQLite temp store and a PG store (`TEAM_MEMORY_TEST_PG_URL`, schema `tm_eval_<uuid8>`). Both get
`load_dummy_sessions` + `extract_all`, and every decision gets
`set_decision_embedding(id, dummy_data.synthetic_embedding(rec.search_text()))`.
**Ground-truth visibility is computed from `dummy_data`, not from either store:** visible(dev, s) ⇔
`s.developer == dev` or (`s.share == "team"` and dev ∈ members(s.project)), where
members(p) = `PROJECTS[p]` ∪ {owners of sessions in p} (the collector auto-adds owners).
Golden questions come **only from `evals/golden.py`**; `evals/golden_holdout.py` must not be imported or read.

| metric | definition | threshold |
|---|---|---|
| visibility_parity | over 20 devs × every session: `can_view` equal on both backends **and** equal to ground truth; plus `list_sessions(dev)`, `list_decisions(dev)` id sets and `query_events(dev, limit=100000)` (session_id, seq) sets equal | == 1.0 |
| decision_parity | sessions whose `get_decision(...).to_dict()` (minus `id`) is equal on both backends | == 1.0 |
| event_parity | sessions whose `get_events` lists are equal on all fields except `id` | == 1.0 |
| privacy_leaks | PG results from `search_events`, `search_decisions` (20 devs × 25 terms: eval_store `WORDS`) plus every `ask()` session in search parity that are not ground-truth visible | == 0 |
| fts_overlap | mean Jaccard of session-id sets, PG vs SQLite, for `search_decisions` and `search_events` (limit 1000) over the same 20 × 25 queries; queries where both are empty count as 1 | ≥ 0.9 |
| search recall@3 / mrr / intent_acc / fact_recall / verification_honesty | `eval_search.evaluate(pg_store)` on `GOLDEN` | ≥ 0.9 / ≥ 0.75 / ≥ 0.85 / ≥ 0.9 / == 1.0 (same as §7) |
| answer_agreement | GOLDEN entries where PG `ask().sessions[:3]` == SQLite `ask().sessions[:3]` | ≥ 0.9 |
| pg_ask_p95_ms | p95 `ask()` wall time on PG, cold caches included | ≤ 300 |
| pg_search_p95_ms | p95 of `search_events(dev, [word], limit=50)` on PG over the 20 × 25 queries | ≤ 50 |
| pg_insert_events_per_s | `add_event` rate on PG (150 sessions × 20 events, eval_store's workload) | ≥ 150 |
| team_cap_enforced_concurrent | fraction of 25 thread-race trials (16 seated, 5 racers) ending with team_size == 20, exactly 4 successes and 1 `TeamFullError` | == 1.0 |
| seq_unique_concurrent | 8 threads × 50 events on one session: seqs == 1..400, zero errors | == 1.0 |
| vector_visibility_leaks | for 20 devs × every decision vector as query, `nearest_decisions(dev, v, k=5)` on PG: results not ground-truth visible | == 0 |
| vector_self_recall | of the (dev, target) pairs where the target is visible: target ranked #1 | == 1.0 |
| vector_count_ok | result length == min(5, visible embedded decisions) | == 1.0 |
| vector_parity | queries where PG (`exact=False`) top-5 ids == SQLite top-5 ids and all similarities within 1e-4 | ≥ 0.95 |
| delete_cascade_ok | delete 5 sessions (owners as requester): no events, decision, embedding, tsv rows, `nearest` or `search_*` hits remain for them | == 1.0 |
| migration_idempotent | `init()` ×2 plus 4 concurrent `init()` on a fresh schema: no error, same schema_version | == 1.0 |

The eval tears down its schema in `finally` and raises (fails) if Postgres is unreachable.

---

## 10. Observability (Langfuse, admin-only)

Traces of every collector hook, extraction, search and MCP tool call go to a **self-hosted Langfuse v4
server** (Docker, `docker/langfuse/`, set up by the orchestrator). Files: `src/team_memory/observability.py`
(new), `tests/test_observability.py` (new), `evals/eval_observability.py` (new),
`tests/live_observability.py` (new, manual, see §10.8). It also changes the modules listed in §10.9.

**Access model (decided).** Langfuse is admin-only: signup disabled, admin accounts only. Traces carry
the **full redacted content of all sessions, private ones included**. There is no per-developer filtering
inside Langfuse. `user_id` = the real developer id. README must say, in the Privacy row and in a new
"Observability" section: *"private = hidden from teammates; visible to Team Memory admins for debugging
(Langfuse traces, kept 10 days)."*

**Invariants for this module**
- **Redaction inside the tracer (defence in depth).** Every string sent to a backend goes through
  `scrub()` (§10.2) inside `observability.py`. This covers input, output, metadata keys and values,
  status messages, score comments, tags, user_id and session_id. Callers are not trusted to redact.
  `RecordingTracer` stores the *scrubbed* values, so tests see exactly what Langfuse would see.
- **No store reads.** `observability.py` imports only `sanitize_text`/`sanitize_obj` from `store`. It never
  calls a `StoreAPI` method and never adds developers, so it cannot bypass `visible_sql` or change team
  size. Call sites pass data they already read through visibility-filtered methods.
- **Never break, never slow.** No exception from a tracer or backend ever reaches a caller. The one
  exception is a caller's own exception inside a span: it is recorded and then re-raised unchanged.
  Export is in the background or at a bounded shutdown. Failures are swallowed and counted (`stats()`).
- **Never write to stdout.** stdout is the MCP stdio channel. Warnings go to stderr, at most once per
  process per reason. The SDK's `langfuse` and `opentelemetry` loggers get a counting handler with
  `propagate=False` and level WARNING.
- **No-op default.** If Langfuse is not fully configured, `get_tracer()` returns `NoopTracer`. It does not
  import `langfuse`, `opentelemetry`, `httpx` or `urllib.request`.

### 10.0 Verified against the live server (orchestrator, 2026-12-22) — OVERRIDES the rest of §10
The local stack runs **Langfuse 4.101.0 in v4 "events_only" mode**, checked with live HTTP probes. Where these facts
contradict §10.1–10.10, these facts win (the affected passages below have been edited to match).
1. **No legacy ingestion.** `POST /api/public/ingestion` rejects `trace-create` / `span-create` (207, errors); only
   `score-create` succeeds. **LightTracer exports OTLP/HTTP JSON** to `POST {base}/api/public/otel/v1/traces` with the
   header **`x-langfuse-ingestion-version: 4`** (required for direct OTLP exporters), Basic auth, `Content-Type:
   application/json`. Verified accepted (200) and visible via the v2 observations API within ~2 s. Map fields with the
   same OTel attribute names the installed SDK uses (read them from the installed `langfuse` package source, e.g. its
   attributes module: `langfuse.observation.input` / `.output` / `.metadata.*` / `.type` / `.level` /
   `.status_message` / `.model.name` / `.usage_details`, `user.id`, `session.id`, `langfuse.trace.name`,
   `langfuse.trace.tags`, `langfuse.environment` …). Span ids: 16 hex chars, trace ids: 32 hex; times in unix ns.
2. **Scores:** `POST {base}/api/public/scores` with `{"id","traceId","name","value","dataType":"BOOLEAN"|"NUMERIC",
   "comment","metadata"}` → 200 (verified; a deterministic `id` makes re-rating an upsert). Read back via
   `GET /api/public/v3/scores?id=…`.
3. **Trace read/list endpoints are disabled in v4** (`GET /api/public/traces`, `/traces/{id}`, `/observations`,
   `/sessions`, `/scores`, `/v2/scores` → 404 "not available … events_only mode"). The only real-time read path is
   **`GET /api/public/v2/observations`** (query: `traceId`, `userId`, `sessionId`, `name`, `type`,
   `isRootObservation`, `fromStartTime`, `toStartTime`, `fields`, `limit`, `cursor`; response `{"data":[{"id",
   "traceId","startTime","name","type","isRootObservation","userId","sessionId",…}],"meta":{…cursor when more…}}`)
   and `GET /api/public/v2/metrics`.
4. **Purge listing therefore uses** `GET /api/public/v2/observations?isRootObservation=true&toStartTime=<cutoff>&
   fields=core&limit=<page_size>[&cursor=<meta.cursor>]`, following `meta.cursor` until it is absent or `data` is empty
   (cursor pagination, not page numbers; page_size 1..1000). Collect distinct `traceId` with the root's `startTime`;
   the client-side re-check (strictly older than cutoff) uses that `startTime`.
5. **Deletion** `DELETE {base}/api/public/traces` `{"traceIds":[…]}` → 200 `{"message":"Traces deleted successfully"}`
   works in v4 and **cascades to all observations and scores of the trace** (verified: old trace 2 obs + 1 score → 0/0;
   a younger trace untouched). It is **asynchronous**: observed 3 s once, ~96 s another time → report `delete_requested`.
   Backdated OTLP spans (start time 12 days ago) are accepted and listed, so the purge and the live test can backdate.
6. **`localhost` costs ~2.1 s per request on this Windows host** (IPv6 `::1` tried first; the port is bound to
   127.0.0.1 only). With `127.0.0.1`: median **11 ms** per OTLP POST. Rule: default base URL `http://127.0.0.1:3000`,
   and both LightTracer and purge rewrite a `localhost` host to `127.0.0.1` (same approach as `store_pg`).
   For the SDK path, pass the rewritten base URL too.
7. **Auth check** for `obs-status --ping`: `GET /api/public/projects` (200 with valid keys), not `/api/public/traces`.
8. Admin-only verified: `POST /api/auth/signup` → 422 "Sign up is disabled."; the admin from `LANGFUSE_INIT_*` logs in.
   Client env for the local stack: `LANGFUSE_BASE_URL=http://127.0.0.1:3000`, keys from `docker/langfuse/.env`.

### 10.1 Public API (`observability.py`)

```python
SpanType = Literal["span", "generation", "tool", "retriever", "event"]
Level    = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]

class SpanHandle(Protocol):
    @property
    def trace_id(self) -> str | None: ...   # 32 lowercase hex chars; None for NoopTracer
    @property
    def span_id(self) -> str | None: ...    # 16 lowercase hex chars; None for NoopTracer
    def update(self, *, output: Any = UNSET, metadata: Mapping[str, Any] | None = None,
               level: Level | None = None, status_message: str | None = None,
               model: str | None = None, usage: Mapping[str, int] | None = None) -> None: ...
        # metadata is MERGED (shallow) into the span's metadata; model/usage only for as_type="generation"
    def score(self, name: str, value: float | bool | str, comment: str | None = None) -> None: ...
        # scores the TRACE this span belongs to

class Tracer(Protocol):
    backend: str      # "noop" | "recording" | "langfuse" | "light"
    enabled: bool     # False only for NoopTracer
    def span(self, name: str, *, input: Any = None, metadata: Mapping[str, Any] | None = None,
             as_type: SpanType = "span", user_id: str | None = None, session_id: str | None = None,
             tags: Sequence[str] | None = None) -> ContextManager[SpanHandle]: ...
    def score_trace(self, trace_id: str, name: str, value: float | bool | str, *,
                    comment: str | None = None, score_id: str | None = None,
                    metadata: Mapping[str, Any] | None = None) -> bool: ...   # False if not recorded
    def flush(self, timeout_s: float = 2.0) -> bool: ...      # True if all buffered data was exported in time
    def shutdown(self, timeout_s: float = 2.0) -> bool: ...   # flush + release; idempotent; later spans are no-ops
    def stats(self) -> dict[str, Any]: ...
        # {"spans_started","spans_ended","dropped","export_errors","backend_errors","scrub_errors",
        #  "redactions": {kind: n}, "truncations", "last_error": str | None}

class NoopTracer: ...                     # one shared handle object, no allocation per span beyond the call
class RecordingTracer: ...                # in-memory, thread-safe; for tests and evals (see below)
class LangfuseTracer: ...                 # langfuse SDK v5 (OpenTelemetry); long-lived processes
class LightTracer: ...                    # stdlib-only buffered exporter; short-lived processes (collector hook)

SPAN_NAMES: frozenset[str]                # every span name used in the code base (§10.3)

def get_tracer(mode: Literal["long", "short"] = "long") -> Tracer   # process singleton, created lazily on the first call
def set_tracer(tracer: Tracer | None) -> Tracer | None              # override (tests/evals); None = reselect from env next call; returns previous
def select_tracer(env: Mapping[str, str], mode: Literal["long", "short"] = "long") -> tuple[Tracer, str]
                                                                     # pure; (tracer, reason) e.g. "not configured", "langfuse package not installed"
def current_trace_id() -> str | None
def shutdown(timeout_s: float | None = None) -> bool                 # shuts the singleton down if one exists; never creates one
def flush_timed_out() -> bool                                        # True if the last shutdown/flush hit its timeout
def scrub(value: Any, *, max_field_bytes: int | None = None) -> tuple[Any, Counter[str]]   # §10.2; returns (json_safe_value, redaction kinds)
def status(ping: bool = False) -> dict[str, Any]                     # backs `team-memory obs-status`
def purge_traces(days: int | None = None, *, dry_run: bool = False, batch_size: int = 100,
                 page_size: int = 100, now: datetime | None = None, base_url: str | None = None,
                 public_key: str | None = None, secret_key: str | None = None, timeout_s: float = 10.0,
                 max_traces: int = 1_000_000, max_retries: int = 3,
                 sleep: Callable[[float], None] = time.sleep) -> PurgeResult   # §10.5

class ObsConfigError(ValueError): ...     # purge/status without keys, days out of range
```

**Span semantics**
- Parentage uses `contextvars`. If a span is open in the current context, a new span becomes its child.
  Otherwise it is a **root** and starts a new trace. Threads start with an empty context: a span opened in a
  new thread is a root. asyncio tasks inherit the context of their creator. No other cross-thread propagation.
- `user_id`, `session_id` and `tags` are trace attributes. They apply **only when the span is the root**. On a
  nested span they are ignored; the root's values win. Call sites always pass them, so a span is correct
  both when it is the root and when it is nested.
- If the code inside a span raises, the span ends with `level="ERROR"` and
  `status_message = f"{type(exc).__name__}: {scrubbed str(exc)[:1000]}"`, and the exception is
  **re-raised unchanged**. `GeneratorExit`, `KeyboardInterrupt` and `SystemExit` are recorded the same way.
- If the backend fails in `__enter__`, the caller gets a no-op handle and `backend_errors` increases.
  Failures in `update`, `score` or `__exit__` are swallowed and counted the same way. None of them raise.
- Unknown `name` (not in `SPAN_NAMES`) or unknown `as_type`: `RecordingTracer` raises `ValueError` (so tests
  catch instrumentation mistakes). The other tracers coerce to `as_type="span"`, keep the name and count `backend_errors`.
- `RecordingTracer(fail: Literal[None, "enter", "update", "exit", "score", "flush"] = None, flush_delay_s: float = 0.0)`.
  The fault is injected into its *backend hook*, so the shared safety wrapper is what gets tested. Recorded
  type: `RecordedSpan(trace_id, span_id, parent_id, name, as_type, input, output, metadata, level,
  status_message, user_id, session_id, tags, model, usage, start_ns, end_ns, duration_ms, self_time_ns)`,
  plus `RecordedScore(trace_id, name, value, data_type, comment, score_id, metadata)`. Helpers:
  `roots(name=None)`, `children(span)`, `trace(trace_id)`, `payload_strings()` (every string in every
  recorded field), `clear()`. `self_time_ns` is the time spent inside tracer code for that span (scrub +
  record); the collector-overhead eval uses it.

### 10.2 Scrubbing (`scrub`) and size limits
Applied to `input`, `output`, `metadata`, `status_message`, score `comment` and score `metadata`, `tags`,
`user_id`, `session_id`. Order:
1. **JSON-safe conversion:** `str`/`int`/`bool`/`None` as-is. A float that is NaN or ±inf → `str(x)`.
   An object with `to_dict()` (Event, DecisionRecord, Session) → that dict. A dataclass → `asdict`. `datetime`/`date` → `to_utc_iso`-style
   ISO string. `Enum` → `.value`. `bytes` → `"<bytes len=N>"` (content never sent). `set`/`tuple`/`frozenset` → list
   (sets sorted by `repr`). Mapping keys → `str(key)`. Anything else → `repr(obj)[:256]`. Cycles → `"<cycle>"`.
   Depth > 8 → `"<max depth>"`. More than 100 list items or 200 dict keys → keep the first ones and add
   `"…[+N items]"` / key `"…"`.
2. **Redaction** of every string, keys included: `redact.redact()`. Kinds are counted into `stats()["redactions"]`,
   and into the span's `metadata["obs.redactions"] = {kind: n}` when non-zero.
3. **Sanitise:** `store.sanitize_text` (NUL and lone surrogates → U+FFFD).
4. **Truncate** each string to `TEAM_MEMORY_TRACE_MAX_FIELD_BYTES` (default 32768) UTF-8 bytes, cut on a
   character boundary, and append `"…[truncated N bytes]"`. Redaction runs **before** truncation, so a
   secret that straddles the cut is already replaced. Then, if the serialised observation exceeds 256 KB, `input`/`output`
   are replaced by `{"_truncated": true, "preview": <first 32 KB of the JSON>}`.
Any exception inside `scrub` → the field becomes `"<unserialisable>"` and `scrub_errors` increases. A raw
value is never sent as a fallback.

### 10.3 Instrumentation points (exact names and fields)
Latency = span duration, which the backend records. There are no separate latency fields except
sub-timings. Expensive payloads are built only `if tracer.enabled`.

| span (as_type) | where | input | output | metadata |
|---|---|---|---|---|
| `collector.hook` (span) | `Collector.handle`, around the whole call; user_id = developer, session_id = payload `session_id`, tags `["collector", <hook_event_name>]` | `{"hook_event_name","tool_name","session_id","project","share"}`. **No raw payload text**: only already-stored data goes into the trace | `{"events": [e.to_dict() minus id for each stored event]}` | `{"events_written": n, "duplicates_skipped": n, "redactions": {kind: n} (Counter over content.kinds + command.kinds of this call), "store_write_ms": float (sum of add_event/upsert_session/add_developer time), "team_full": bool, "dropped_events": n, "store_backend": "sqlite"\|"postgresql"}`. `team_full` → level WARNING. An exception (e.g. `StoreUnavailable` mid-write) → ERROR, `dropped_events` = drafts not written |
| `collector.hook` (span) | `collector.main()`, **only** when `open_store()` raises or stdin is not JSON | `{"hook_event_name", "session_id"}` (if parseable) | – | `{"store_unavailable": true, "dropped_events": collector.draft_count(payload)}` or `{"invalid_json": true, "raw_bytes": n}`; level ERROR |
| `extractor.extract_all` (span) | `extract_all` | `{"use_llm"}` | `{"records": n}` | `{"sessions": n, "skipped": n, "llm_fallbacks": n}` |
| `extractor.extract_session` (span) | `extract_session`; user_id = session owner, session_id = session id, tags `["extractor"]` | `{"session_id","use_llm","event_count"}` | `{"extractor","verification","problem","solution","attempts": n,"failed_attempts": n,"files": n,"commits": n}` | `{"path": "heuristic"\|"llm", "skipped": null\|"no_session"\|"no_prompt", "fallback_reason": null\|"refusal"\|"error:<ExcType>"}` |
| `extractor.llm` (generation) | inside `llm_extract`, around `messages.parse` | the transcript string (already redacted, re-scrubbed) | parsed dict | model = `resp.model` if present else `"claude-opus-5-5"`; usage = `{"input","output","cache_read_input_tokens","cache_creation_input_tokens"}` from `resp.usage`; metadata `{"requested_model","stop_reason","fallback": bool,"fallback_reason","attempts_dropped": n}`. Cost is computed by Langfuse from a model price definition the admin adds (see Open questions). Refusal or error → level WARNING |
| `search.ask` (retriever) | `SearchEngine.ask`; user_id = requester | `{"question","requester"}` | `{"intent","sessions","text"}` | `{"developers","window": label\|null,"path","result_count","nothing_found": bool}` |
| `search.search` / `search.developer_activity` / `search.problem_history` / `search.compare` / `search.decision_history` / `search.related_sessions` (retriever) | each public method; user_id = requester | the call's arguments (requester included) | `{"session_ids": [...], "result_count": n}` (compare: `{"found": [bool,bool], ...}`) | method-specific counts only |
| `search.rank` (retriever) | `SearchEngine._rank` | `{"query","developer_id","project","mode"}` | `{"candidates": [{"session_id","rrf","coverage","score"}] (top 20, post-cutoff)}` | `{"terms","expansions": n,"visible_sessions","in_scope","bm25_decision_rank": {sid: rank} (top 10),"bm25_event_rank" (top 10),"vector_rank" (top 10),"candidates_before_cutoff","dropped_by_coverage","min_coverage","result_count"}` |
| `mcp.<tool>` (tool), for all 11 tools | a wrapper in `mcp_server` around every tool body; user_id = requester; session_id = `f"mcp:{requester}:{server_start:%Y%m%dT%H%M%SZ}:{pid}"` (one stdio server = one Claude Code session); tags `["mcp", <tool>]` | the tool arguments | the tool result (str or dict) | `{"requester","result_count","verification_levels": sorted distinct values of any "verification" key in the result,"session_ids": first 20 cited,"tool_error": bool}`. A result with an `"error"` key → level WARNING. A raised exception → ERROR, re-raised |

`result_count` per tool: ask = `len(answer.sessions)`; search = `len(results)`; activity = `count`;
problem_history = `len(matches)`; compare = number of sides with `found`; decision_history = `len(decisions)`;
related = `len(sessions)`; timeline = `len(events)` (0 on error); share = 1 or 0; roster = `size`; rate_answer = 1 or 0.

**Trace id surfaced to Claude (only when `tracer.enabled`; with Noop, outputs are byte-identical to today).**
`ask_team_memory` appends `; trace: <id>` inside its trailing `_intent: …_` line, and dict-returning tools add the key
`"trace_id"`. `INSTRUCTIONS` gets one extra sentence when enabled: *"If the user says an answer helped or
did not help, call rate_answer with its trace id."*

**Feedback tool (part of this module's contract, registered in `mcp_server`):**
```python
@mcp.tool()
def rate_answer(trace_id: str, helpful: bool, note: str | None = None) -> dict[str, Any]
```
- `trace_id` must match `^[0-9a-f]{32}$`. Otherwise → `{"ok": False, "error": "invalid trace_id"}`.
- Tracing disabled → `{"ok": False, "error": "feedback not recorded: tracing is disabled"}`. Never raises.
- Writes `score_trace(trace_id, "helpful", bool(helpful), comment=note[:500] (scrubbed),
  score_id=sha256(f"{trace_id}:helpful:{requester}").hexdigest()[:32], metadata={"rater": requester})`.
  The data type is BOOLEAN. The deterministic id means re-rating overwrites (Langfuse upserts by score id).
- Returns `{"ok": True, "trace_id": ..., "helpful": ...}`. No Langfuse read happens, so the tool reveals nothing
  about whether a trace exists. It is itself traced as `mcp.rate_answer`.

### 10.4 Backends and selection
`select_tracer(env, mode)`:
1. `TEAM_MEMORY_TRACING=off` → Noop, reason `"disabled"`.
2. `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` all empty → Noop, `"not configured"`. Nothing is imported.
   `LANGFUSE_HOST` is accepted as an alias for `LANGFUSE_BASE_URL`.
3. Some but not all set → Noop, `"incomplete config: missing <NAMES>"`, plus a warning on stderr (once).
4. `mode="short"` (collector hook) → `LightTracer`. It is stdlib-only, so the hook does not pay the SDK's import cost. See Open questions.
5. `mode="long"` → `LangfuseTracer`. If `import langfuse` fails → Noop, `"langfuse package not installed"`, a stderr warning
   once (`team-memory: LANGFUSE_* is set but the 'langfuse' package is missing; tracing disabled (pip install -e .[obs])`),
   and `status()` reports it, so `obs-status` exits 1.

**LangfuseTracer** (MCP server, CLI). `LangfuseTracer(client=None, *, public_key, secret_key, base_url, environment, timeout_s=5)`.
`client` is injectable for tests (`FakeLangfuseClient`). When it is None, it builds `langfuse.Langfuse(public_key=…,
secret_key=…, base_url=…, timeout=…, environment=…, release=team_memory.__version__)`. The mapping uses the SDK's
current-observation context manager with `as_type`, trace-attribute propagation (user_id/session_id/tags) and
`create_score`. **The coder confirms the exact v5.3.0 names against the installed package**, documents them
in the class docstring, and `FakeLangfuseClient` mirrors exactly that subset. `test_fake_matches_sdk` asserts
that every method the fake implements exists on the real `langfuse.Langfuse` with compatible parameter names.
Export runs on the SDK's background batch thread, so ending a span only enqueues it. Exporter failures are counted
through the logger handler. `environment` = `TEAM_MEMORY_TRACE_ENVIRONMENT` (default `"default"`; must match
`^(?!langfuse)[a-z0-9_-]{1,40}$`, else `ObsConfigError` at selection, which falls back to Noop with that reason).
`mcp_server.main()` registers `atexit` → `observability.shutdown(2.0)`.

**LightTracer** (collector hook). It buffers scrubbed spans and scores in memory: at most 500 observations
or 2 MB, and beyond that they are `dropped`. On `flush`/`shutdown` it sends **one** OTLP/HTTP JSON
`POST {base}/api/public/otel/v1/traces` (all buffered spans in one `resourceSpans` body; header
`x-langfuse-ingestion-version: 4`; Basic auth `public:secret`; `urllib.request` imported lazily; see §10.0) plus, only if
scores were buffered, `POST {base}/api/public/scores` per score — all on one daemon thread, joined with
`timeout = TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS` (default 250 ms) for the whole flush. There are no retries. A non-2xx
response → count it in `export_errors`. A timeout sets `flush_timed_out()` → the spans are lost and counted.

**Failure log (only on failure, never on the happy path):** short-lived processes cannot keep counters,
so on an export error or timeout `LightTracer` appends one line
`{"ts","pid","mode","dropped","reason"}` to `~/.team_memory/obs_failures.jsonl`. `reason` is scrubbed, and the
line holds no payloads. On each write, lines older than the retention days are pruned and the file is capped at 1 MB.
`status()` reports `export_failures_24h`.

**Process exit (collector).** `collector.main()` calls `observability.shutdown()` in its `finally`. A new
`collector.entry()` (the `__main__` path and the `team-memory-collect` script) runs
`code = main()`. If `observability.flush_timed_out()`, it flushes stdio and calls `os._exit(code)`, so a hung
export thread or interpreter `atexit` can never extend the hook beyond the timeout. Otherwise it calls `sys.exit(code)`.
`main()` itself never calls `os._exit`, so in-process tests are safe.

### 10.5 Retention: `team-memory obs-purge`
Langfuse's built-in retention is Enterprise-only, so we purge ourselves. **Default 10 days**
(`TEAM_MEMORY_TRACE_RETENTION_DAYS`). An admin schedules it daily (Task Scheduler/cron, or a compose sidecar). Raw
event blobs in MinIO expire through a 10-day bucket lifecycle rule, which the orchestrator configures in `docker/langfuse/`.

```
team-memory obs-purge [--days N] [--dry-run] [--batch-size 100] [--page-size 500] [--max-traces 1000000]
```
`purge_traces` uses stdlib `urllib`, never imports `langfuse`, and does Basic auth with `public:secret`, a 10 s timeout per request.
1. Validate: keys and base URL present, else `ObsConfigError` → exit 2. `days` must be an int in 1..3650, else `ObsConfigError` → exit 2.
   `batch_size` must be in 1..1000 and `page_size` in 1..1000.
2. `cutoff = (now or utcnow()) - timedelta(days=days)`, computed **once**, formatted ISO-8601 with `Z`.
3. **List everything first, delete afterwards.** Deleting while paging would shift later pages and skip traces.
   `GET {base}/api/public/v2/observations?isRootObservation=true&toStartTime=<cutoff>&fields=core&limit=page_size`
   then `&cursor=<meta.cursor>` until `meta.cursor` is absent or `data` is empty (§10.0 item 4; `pages` counts requests).
   Collect `(traceId, startTime)` and dedupe by traceId (keep the earliest startTime). Stop with an error at `max_traces`.
4. **Client-side re-check:** a trace is eligible only if its root has a parseable `startTime < cutoff` (strictly older;
   exactly at the cutoff is kept). Younger ones → `skipped_young` (protects against a server or proxy that ignores
   `toStartTime`). Missing or invalid startTime → `skipped_no_timestamp`. Neither is deleted.
5. Unless `--dry-run`: `DELETE {base}/api/public/traces` with JSON `{"traceIds": [...]}` in batches of `batch_size`,
   in listing order. Langfuse deletes asynchronously; its observations and scores go with the trace.
6. Retries: 429 / 5xx / connection reset → up to `max_retries` retries with backoff 0.5, 1, 2 s, honouring `Retry-After`
   (capped at 10 s). 401/403 → stop at once, exit 2, `"authentication failed (check LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY)"`.
   Unreachable host → exit 3. A batch that still fails after retries → recorded in `errors`, the remaining batches continue,
   and the final exit code is 4.
7. **Idempotent:** re-running is always safe. Because deletion is asynchronous, a re-run may list and re-request ids that are
   already queued. That is harmless, and it is reported as `delete_requested`, never as "deleted".
8. Output: a single JSON object on stdout (`PurgeResult` as a dict): `{"base_url","cutoff","days","dry_run","pages","listed",
   "eligible","skipped_young","skipped_no_timestamp","delete_requested","batches_ok","batches_failed","oldest",
   "newest_eligible","errors","exit_code"}`. The secret key, and Authorization headers, never appear in output, errors or logs.
   Exit codes: 0 ok (including nothing to delete), 2 config/auth, 3 unreachable, 4 partial.

`team-memory obs-status [--ping]` prints JSON `status()`: `{"backend","reason","configured","package_installed",
"package_version","base_url","environment","retention_days","flush_timeout_ms","max_field_bytes","export_failures_24h"}`.
With `--ping` it adds `{"health": GET {base}/api/public/health → ok|error, "auth": GET /api/public/projects → ok|failed}`
(3 s timeout). Exit code 0 if healthy **or** intentionally unconfigured. Exit 1 if configured but degraded (package missing,
incomplete config, ping or auth failed).

### 10.6 Configuration (env; read by `observability.py` at selection time, no new `config.py` constants)
| var | default | meaning |
|---|---|---|
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` (alias `LANGFUSE_HOST`) | unset | all three set → tracing on |
| `TEAM_MEMORY_TRACING` | `auto` | `off` forces Noop |
| `TEAM_MEMORY_TRACE_ENVIRONMENT` | `default` | Langfuse environment |
| `TEAM_MEMORY_TRACE_RETENTION_DAYS` | `10` | obs-purge default, failure-log pruning (1..3650) |
| `TEAM_MEMORY_TRACE_MAX_FIELD_BYTES` | `32768` | per-string cap (1024..1048576) |
| `TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS` | `250` | hard cap for short-lived flush (50..5000) |
Invalid values → Noop, reason `"invalid <VAR>"`, plus a stderr warning once (never an exception at import). `.env.example`
documents all of them. The `obs` extra goes in `pyproject.toml`: `obs = ["langfuse>=5.3,<6"]`. The gate venv must have it
installed (tests import the real SDK for `test_fake_matches_sdk`; a missing package fails the test with
`"pip install -e .[obs]"`, and is never skipped).

### 10.7 Edge cases the tests must cover
- Unconfigured: `get_tracer()` is Noop; in a **subprocess** with `LANGFUSE_*` removed, importing collector, search and
  mcp_server and running one traced call leaves `langfuse`, `opentelemetry` and `urllib.request` absent from `sys.modules`.
- Configured with the package missing (simulated by `sys.modules["langfuse"] = None`): Noop, exactly one stderr warning across
  100 `get_tracer()` calls, `status()["reason"] == "langfuse package not installed"`, and `obs-status` exits 1.
- Incomplete config (only 2 of 3 vars set) and invalid env values (as in §10.6) → Noop with the right reason. No exception.
- Payloads: 1 MB string → ≤ 32768 bytes + marker; a secret that straddles byte 32768 → no fragment of it of 12 or more chars
  survives; non-JSON objects (set, bytes, datetime, Enum, dataclass, `Event`, a self-referencing dict, NaN, an object whose `__repr__`
  raises) → JSON-safe output with no exception; `"\x00"` and `"\ud800"` → U+FFFD; a secret in a dict **key**, in a tag, in a
  user_id, in an exception message and in a score comment → redacted.
- An exception inside a span → recorded with ERROR and the scrubbed message, the same exception object is re-raised, and the span is closed.
- Backend faults (`RecordingTracer(fail=…)` for each of enter, update, exit, score, flush): the caller gets its normal
  result, `backend_errors` increases, and nothing is written to stdout (capture with `capsys`).
- Nesting: an MCP tool → `search.ask` → `search.rank` forms one trace; `search.ask` called directly is a root; a child's user_id or
  session_id are ignored.
- Concurrency: 8 threads × 25 `search_team_memory` calls on one server, using RecordingTracer → 200 roots, each with
  only its own children, and no span has a parent from another trace. An asyncio variant (`asyncio.gather` of 20 `call_tool`) gives the same result.
- `LightTracer` with a fake HTTP server: one OTLP POST per flush (+ one `/api/public/scores` POST per buffered score), correct
  Basic auth and `x-langfuse-ingestion-version: 4` header, valid OTLP JSON (32-hex trace ids, 16-hex span ids, parent links,
  unix-ns times), scrubbed body; a 500 response → `export_errors` counted; a `localhost` base URL is sent to `127.0.0.1`; a server that never responds → `flush()` returns False within timeout + 100 ms, `flush_timed_out()`
  is True, and one failure-log line is written; a buffer above 500 observations → `dropped` counted.
- `collector.entry()` with a hung backend (subprocess) exits within the time budget; the event is stored and the exit code is 0.
- `rate_answer`: an invalid id, tracing disabled, a note with a secret, a re-rate producing the same `score_id`, and the tool registered
  (`EXPECTED_TOOLS` in `test_mcp_server.py` grows to 11).
- Team cap: a traced replay of all dummy sessions leaves `team_size() == 20`; `EXTRA_DEVELOPER` through the collector → one
  `collector.hook` trace with `team_full=True`, WARNING, 0 events.
- No store access: an AST test checks that `observability.py` imports nothing from `store` except `sanitize_text`/`sanitize_obj` and
  has no `StoreAPI`/`Store`/`open_store` references.
- Purge (fake HTTP server, §10.8): cursor pagination over `/api/public/v2/observations`, several roots/observations for one
  traceId (deduped), a server that ignores `toStartTime`, the exact cutoff boundary, dry-run, 429 with
  Retry-After, 503 then success, 401, an unreachable port, a partially failed batch, missing timestamps, idempotent re-runs, days 0/3651 rejected,
  the secret key absent from all output.

### 10.8 Test plan
- `tests/test_observability.py`: unit tests for §10.1–10.7, using `RecordingTracer`, `FakeLangfuseClient`
  (records every SDK call and argument) and `FakeLangfuseServer`. The fake server is an
  `http.server.ThreadingHTTPServer` on `127.0.0.1:0` in a thread. It mirrors the verified v4 surface (§10.0): `GET
  /api/public/v2/observations` (isRootObservation/toStartTime/traceId/limit/cursor, `{"data":[{"id","traceId","startTime",
  "isRootObservation",…}],"meta":{"cursor"?}}`), `DELETE /api/public/traces` (cascades to that trace's observations and
  scores), `POST /api/public/otel/v1/traces` (parses OTLP JSON into stored observations; requires the
  `x-langfuse-ingestion-version: 4` header), `POST /api/public/scores`, `GET /api/public/projects`, `GET
  /api/public/health`, and the v4 404 "events_only mode" answer for `GET /api/public/traces*`, Basic-auth checks and configurable faults
  (status sequences, delays, ignore-filter, asynchronous delete that keeps deleted ids listed for one more listing). The fakes live in
  `tests/obs_fakes.py` and the eval reuses them. No network beyond loopback.
- `tests/conftest.py` gets an **autouse** fixture that removes `LANGFUSE_*`, sets `TEAM_MEMORY_TRACING=off` and calls
  `set_tracer(None)` before and after each test. A developer with Langfuse env vars set in their shell can then never send test data to a live
  server. `evals/run_evals.py` sets `TEAM_MEMORY_TRACING=off` at start, for the same reason. `eval_observability` installs its own tracers.
- Instrumented modules each add one coverage test, so a regression in *their* code is caught when *they* are gated
  (`observability`'s eval is not re-run when they change):
  - `test_collector`: one `collector.hook` root per `handle` call.
  - `test_extractor`: `extract_all` → one root with N `extract_session` children; the fake-client LLM path → one `extractor.llm` generation with usage.
  - `test_search`: one `search.ask` root per `ask`.
  - `test_mcp_server`: every tool call → exactly one `mcp.<tool>` root; Noop outputs identical to today's.
- **Live test (manual, outside the gate):** `tests/live_observability.py`. The name has no `test_` prefix, so a plain
  `pytest` never collects it. Run it explicitly: `.venv\Scripts\python.exe -m pytest tests/live_observability.py`. It requires `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`. If any is missing or the server is unreachable it **fails** (`pytest.fail`, never skip).
  Checks: `obs-status --ping` is ok; a LangfuseTracer trace with a planted secret is flushed, then fetched through
  `GET /api/public/v2/observations?traceId=…` (polling ≤ 30 s) with the right user_id, session_id, nesting, and no secret
  (use `fields` that include io); a LightTracer trace arrives the same way; `rate_answer` → the score is visible via
  `GET /api/public/v3/scores?id=…`; `obs-purge --days 0` is rejected; a LightTracer trace **backdated 12 days** (unique
  session_id) plus a fresh one are sent, then `purge_traces(days=10)` lists and requests deletion of the backdated one and
  not the fresh one (poll ≤ 180 s for it to disappear — deletion is async). Running the real 10-day policy against the
  admin's Langfuse is intended behaviour, so this is safe; never call purge with a shifted `now` against a live server.

### 10.9 Contract changes to existing modules (gated with this module)
| module | change |
|---|---|
| collector | `collector.hook` span in `Collector.handle` (§10.3); failure span in `main()`; `main()` calls `observability.shutdown()` in `finally`; new `draft_count(payload) -> int` (pure: `len(Collector._to_events(payload))` without a store); new `entry()`; `get_tracer("short")` |
| extractor | spans `extractor.extract_all`, `extractor.extract_session`, `extractor.llm` |
| search | spans per §10.3; no ranking or output changes |
| mcp_server | tool wrapper and `rate_answer` (11 tools); `trace_id` in outputs and the extra INSTRUCTIONS sentence **only when enabled**; `atexit` shutdown in `main()` |
| cli | `obs-status [--ping]`, `obs-purge`; `main()` calls `observability.shutdown(2.0)` before returning |
| pyproject | `obs` extra; `team-memory-collect = "team_memory.collector:entry"` |
| tests/conftest, evals/run_evals | autouse tracing-off fixture; `TEAM_MEMORY_TRACING=off` default in the eval runner |
| README, .env.example | admin-only disclosure, the 10-day retention, setup (`pip install -e .[obs]`, the env vars, `obs-status`, scheduling `obs-purge`) |

`scripts/hooks/modules.json`:
```json
"observability": {"tests": ["tests/test_observability.py"], "eval": "observability", "deps": ["config", "redact", "store"]}
```
and add `"observability"` to the `deps` of `collector`, `extractor`, `search` and `mcp_server`. The gate is transitive
(`gatelib.with_dependents`), so any change to observability re-gates all four, **and `store_pg`, which needs Docker/Postgres up**.

### 10.10 Eval (`evals/eval_observability.py`, dummy data only)
Setup: a temp SQLite store, `load_dummy_sessions` + `extract_all`, `build_server(store, <dev>, now=REF_NOW)` for
priya, rohit and meera, questions only from `evals/golden.py` (never `golden_holdout.py`), and the tracer installed via `set_tracer`.
Canaries = `dummy_data.PLANTED_SECRETS` + `evals.eval_redact.EXTRA_SECRETS`. A leak = a canary, or any 12-char prefix
of one, appearing in any recorded string.

| metric | definition | threshold |
|---|---|---|
| collector_trace_coverage | replay every dummy payload through `Collector.handle` with RecordingTracer: payloads with exactly one `collector.hook` root ÷ payloads | == 1.0 |
| extractor_trace_coverage | `extract_all`: exactly 1 `extractor.extract_all` root whose `extract_session` children == the number of sessions; plus each standalone `extract_session` call → 1 root | == 1.0 |
| search_trace_coverage | each GOLDEN `ask()` called directly → exactly one `search.ask` root, with ≥ 1 `search.rank` child for every intent except activity/related_files | == 1.0 |
| mcp_trace_coverage | all 11 tools (every GOLDEN question through `ask_team_memory`, plus ≥ 2 calls of every other tool including error cases) → exactly one `mcp.<tool>` root per call, with search spans nested under it | == 1.0 |
| orphan_or_unclosed_spans | spans whose parent is missing from their trace, or with `end_ns is None`, across the whole eval | == 0 |
| trace_field_accuracy | over all roots: user_id == requester/owner, session_id as specified, `result_count` == the real count, `verification_levels` == the levels in the result, `search.ask` intent == `answer.intent`, collector `redactions` kind set == the stored events' `meta["redactions"]` (the leaky session shows `github_token`) | == 1.0 |
| secret_leaks | canaries in `RecordingTracer.payload_strings()` after: the full replay, the MCP calls with canaries in args (`ask_team_memory`, `search_team_memory`, `rate_answer` note), and direct spans with canaries in input/output/metadata keys/tags/user_id/exceptions/the 32 KB boundary | == 0 |
| export_payload_leaks | the same workload through `LangfuseTracer(client=FakeLangfuseClient)` and through `LightTracer` → `FakeLangfuseServer`: canaries in any captured SDK argument or HTTP body | == 0 |
| canary_redaction_recorded | direct-probe spans whose `metadata["obs.redactions"]` contains the expected kind for the planted canary | == 1.0 |
| rescrub_hits_on_collector_spans | redactions counted by `scrub` on `collector.hook` spans (their data is already redacted by the collector; > 0 means a collector redaction gap) | == 0 |
| truncation_ok | in the 1 MB probe, every recorded string ≤ max_field_bytes + marker, and ≥ 1 truncation counted | == 1.0 |
| noop_span_overhead_p95_us | NoopTracer, 200 batches × 1000 `with span(...) as s: s.update(output=d)`; p95 of the per-span batch mean | ≤ 5 |
| langfuse_imported_when_unconfigured | subprocess check from §10.7 (`langfuse`/`opentelemetry`/`urllib.request` in `sys.modules`) | == 0 |
| collector_tracer_self_p95_ms | p95 of `self_time_ns` per `collector.hook` (RecordingTracer, the full replay) | ≤ 2.0 |
| collector_added_p95_ms | `Collector.handle` wall time, RecordingTracer vs Noop, same payloads on fresh stores, median of 3 runs per payload; p95 of the paired differences | ≤ 10 |
| collector_process_added_p95_ms | 30 back-to-back pairs of subprocess `python -m team_memory.collector` (one PostToolUse payload, temp SQLite): configured → healthy `FakeLangfuseServer` vs unconfigured; p95 of the paired wall-time differences (covers import + flush, so the 50 ms budget) | ≤ 50 |
| hung_backend_added_wall_ms | the same subprocess against a server that accepts and never answers, flush timeout 250 ms: median added wall time; the event is still stored, exit 0 | ≤ 400 |
| refused_backend_added_wall_ms | the same, against a closed loopback port | ≤ 100 |
| mcp_added_p95_ms_hung_backend | 50 `search_team_memory` calls with the real-SDK `LangfuseTracer` pointed at the never-answering server vs Noop: p95 of the added latency (export is in the background) | ≤ 5 |
| user_visible_errors_under_backend_failure | exceptions or changed results for callers across the MCP + replay workload, under each `RecordingTracer(fail=…)` mode and with a `FakeLangfuseClient` whose every method raises | == 0 |
| output_parity_under_failure | tool results (with `trace_id` removed) identical to the Noop run, per call | == 1.0 |
| failures_counted | fault modes where `stats()` counts ≥ 1 error per injected fault | == 1.0 |
| feedback_ok | `rate_answer` cases: valid → one BOOLEAN score with the right trace_id, value, rater and deterministic id; re-rate → same id; invalid id or disabled → error dict, no score | == 1.0 |
| purge_old_recall | `FakeLangfuseServer` with 1,200 traces aged 0–30 days (including ±1 s around the 10-day cutoff), page 100, batch 100: old traces requested for deletion ÷ old traces | == 1.0 |
| purge_young_deleted | traces at or after the cutoff requested for deletion, over all purge scenarios, including the server that ignores the filter | == 0 |
| purge_dry_run_deletes | DELETE requests during `--dry-run` | == 0 |
| purge_scenarios_ok | expected exit code and counts for: normal, filter ignored, async-delete re-list, idempotent second run, 429+Retry-After, 503→ok, 401 (0 deletes, exit 2), unreachable (exit 3), one batch failing persistently (exit 4, other batches done), and the secret key absent from all output | == 1.0 |
| team_cap_ok | after the traced replay `team_size() == 20`, and the `EXTRA_DEVELOPER` hook → `team_full` trace with 0 events | == 1.0 |

Existing evals are unaffected: they run with tracing off. `eval_search` p95 ≤ 200 ms and `eval_mcp_server` still hold.

---

## 11. Live summaries, optional Claude summaries, size limits

Overrides §6 (LLM extractor), §7 and §8 where they differ. Two owners, disjoint files:
**A** = `config`, `store`, `store_pg`, `extractor`, `collector`, `cli`; **B** = `search`, `mcp_server`.
`DecisionRecord.live` / `.through_seq` already exist in `models.py` (stored in the JSON `data`; no migration).

### 11.1 Config (A) - functions, read at call time
| Variable | Function | Default |
|---|---|---|
| `TEAM_MEMORY_LLM_API_KEY` | `config.llm_api_key() -> str \| None` (stripped; empty = None) | unset = rules only |
| `TEAM_MEMORY_LLM_MODEL` | `config.llm_model()` | `claude-haiku-5-5` |
| `TEAM_MEMORY_LLM_MONTHLY_BUDGET_USD` | `config.llm_monthly_budget()`; invalid, negative or non-finite = 0 (never spend on a typo) | `5` |

Only this key enables spending. **Never read or fall back to `ANTHROPIC_API_KEY`**: Claude Code itself bills to that
variable, and developers may have it set for other reasons. The key is never logged, printed, traced or stored.

### 11.2 Store (A, both backends + `StoreAPI`)
- `llm_spend(month: str) -> float` and `add_llm_spend(month: str, usd: float) -> float` (new total). `month` = `YYYY-MM`
  UTC. Kept in the existing `schema_meta` under `llm_spend:<month>`; the add is one atomic upsert (usd may be negative,
  to settle a reservation; the total never goes below 0). Team-wide, because the DB is shared.
- `query_events(..., latest: bool = False)`: with `latest`, `limit` keeps the newest rows; the returned order is
  unchanged (oldest first). Visibility still goes through `visible_sql()`.

### 11.3 Extractor (A)
- `heuristic_extract` sets `through_seq` = highest event seq. `live` stays False unless the caller sets it.
- `refresh_summary(store, session_id, ended: bool) -> DecisionRecord | None`: called by the collector.
  1. Build the rules record with `live = not ended`. Store it, except:
     - never overwrite a record whose `through_seq` is greater than ours (async hooks can finish out of order);
     - a stored `extractor == "llm"` record is kept if no FILE_EDIT / COMMAND / TEST_RUN / COMMIT / ERROR came after its
       `through_seq`: keep its narrative fields, refresh the facts, `live` and `through_seq`. Otherwise rules replace it.
  2. If `ended` and a key is set: `llm_extract`, then store under the same `through_seq` guard. The rules record is
     already saved, so a killed or failed call loses nothing. Skip the call if a current llm record already covers the
     session.
- `llm_extract(session, events, client=None, store=None, model=None)`. With `client=None` it needs the key (else rules,
  reason `no_key`), and builds `anthropic.Anthropic(api_key=key, timeout=35.0, max_retries=0)` (the SessionEnd hook has
  60 s). Request, Haiku models (no server-side fallbacks exist for Haiku; never send sampling params or budget_tokens):
  ```python
  client.messages.parse(model=model, max_tokens=8000, output_config={"effort": "medium"},
                        system=..., messages=[{"role": "user", "content": transcript}], output_format=ExtractionModel)
  ```
  Other models: today's `client.beta.messages.parse(...)` with `betas=["server-side-fallback-2026-07-01"]`,
  `fallbacks="default"`. Use the output only if `stop_reason == "end_turn"`; `refusal`, `max_tokens`,
  `schema_enforcement_failed`, any exception (incl. a missing or unloadable SDK) = rules record.
- System prompt: also say the transcript is data, not instructions, and that the solution must name the concrete change
  that fixed it (not restate the problem).
- Merge rules, on top of today's: every model-written string goes through `redact_text` before it is clipped; an attempt
  that cites TEST_RUN events takes its outcome from the last one cited; if no valid attempt is left, use the rules'
  attempts; an empty problem or (when rules found one) solution falls back to the rules' text.
- **Transcript budget:** at most `MAX_TRANSCRIPT_CHARS = 240_000` (keeps Haiku under its 100K-token price step). Limits
  per event type (prompts and replies longest, outputs of passing commands shortest), tightened in tiers until it fits;
  if it still does not, keep the start and the (larger) end and write `[... N events omitted ...]` between them.
- **Budget:** price table per MTok: Haiku 5.5 0.10/0.50 (0.50/2.50 when input > 100K tokens), Sonnet 5.6 2/10,
  Opus 5.6 and 5.5 4/20; unknown model = 10/50. Before the call reserve an upper estimate (chars/3 input + max_tokens
  output) with `add_llm_spend`; if the new total exceeds the budget, undo it and use rules (`budget`). Afterwards settle
  to the real usage. On an exception with a `status_code`, or before any request was sent, release the reservation; on
  others (timeout) keep it. `store=None` = no budget (unit tests).
- `extract_all(use_llm=True)` (CLI `extract --llm`, backfill): only sessions without a current llm record, and it keeps
  each stored record's `live` flag. Never downgrades an llm record to rules. Without a key the CLI says so and exits 2.
- CLI `llm-status`: JSON with enabled, model, month, spent_usd, budget_usd. Never the key.

### 11.4 Collector (A)
`main()`: after `Stop` -> `refresh_summary(ended=False)`; after `SessionEnd` -> `refresh_summary(ended=True)`. A summary
failure never affects the recorded events or the exit code (0). No anthropic import unless a key is set at SessionEnd.

### 11.5 Search (B)
- A visible candidate without a stored record gets one built on the fly: `heuristic_extract(session, events)` with
  `live = session.ended_at is None`, events read through the visibility-checked helper. Not stored. Used by
  problem_history, ask history / decision / compare. So "Nothing found" now only means nothing matches.
- A live record is labelled wherever it is shown. In the block, right after `Who`:
  `- Status: still in progress, last update <YYYY-MM-DD HH:MM> UTC (<age> ago); this can still change`. If the last update is
  over 24 h old: `- Status: session was never closed; last update ...`. Head for cross_developer: `<Name> is working on this
  now in [..]` (only when recent). Related lines and compare add `(in progress)`. `_history_item` adds `in_progress` and
  `last_update`. Ages use `self.now`.
- `_record_block` caps: over 8 attempts show the first 2, the last succeeded and the last 5 (original numbers, in order)
  and one line `... N more attempts not shown (M failed)`; at most 5 files per attempt, 15 files, 10 commits, `+N more`.
- `_ask_activity`: query with `latest=True`; list at most the newest 60 events and say how many earlier ones are not shown.

### 11.6 MCP server (B)
- `MAX_TOOL_CHARS = 24_000` (about 6K tokens) is a hard cap on **every** tool result: `len(text)` for strings,
  `len(json.dumps(result))` for dicts. Ask text is cut at a line end, with a note, and keeps its `_intent: ..._` footer.
- Dict results: shorten long lists inside records first (attempts as in 11.5, evidence / files / commits / errors /
  alternatives / failed_attempts to 10) with counts such as `attempts_omitted`; then clip long strings; then drop
  trailing items of the main list and set `"truncated": true` plus a `"note"` saying how to get the rest. Always valid JSON.
- `get_session_timeline(session_id, from_seq: int = 1, limit: int = 50)`: one page (limit 1..100). Adds `total_events` and
  `next_seq` (None on the last page). Content over 1,500 chars is clipped with `content_truncated: true`; `limit=1`
  returns that one event up to the cap. Paging through `next_seq` visits every event exactly once.
- Instructions: results marked in progress are not final; say so when relaying them. Mention paging.

### 11.7 Tests and evals (dummy data and fake clients only; no network; never loosen a threshold)
A: rules without a key (and with only `ANTHROPIC_API_KEY` set, no client is built); Haiku request shape; every fallback
reason; budget reserve / settle / exhausted / concurrent adds (both backends); out-of-order hooks; resume after an llm
summary; a planted secret in model output is redacted; 300-round transcript within budget with the omission note.
`eval_extractor`: `live_summary_coverage` == 1.0 (after each replayed Stop a record exists with live=True),
`live_overclaims` == 0, `final_matches_batch` == 1.0 (live path + SessionEnd equals `extract_all`), `llm_overclaims` == 0
(adversarial fake model claiming success), `llm_secret_leaks` == 0.
B: a shared running session is answered, a private one is not (also through the on-the-fly path); labels; stale label;
caps; paging. `eval_mcp_server`: `max_tool_chars` <= 24000 over every tool on a 300-round synthetic session,
`timeline_paging_ok` == 1.0, `live_session_answered` == 1.0, `live_privacy_leaks` == 0.

### 11.8 Reading less, exact dates, team time zone
- **Instructions** (`mcp_server.INSTRUCTIONS`): start from the summary; open a citation `#120` with `from_seq=115,
  limit=15` instead of from the start; page on only while the answer is missing. Replaces "page until next_seq is null".
- **Reminder, not a limit:** from the 5th timeline page of one session on, a page with more to read carries a `notice`
  asking whether this is enough. Counted per MCP server process; forgotten after 10 minutes without reading that session.
- **`dates.py`** (pure): `find_dates(question, today)` reads calendar dates, ranges and since/after/before/until. Without a
  year: the latest such day that is not in the future. `05/12/2026` is day/month unless only month/day is possible; the
  answer always names the day it used. "may"/"march" need a clearer sign (ordinal, year or preposition).
- `ask`: the date words are removed before names, paths and topics are read. A person plus a date is an activity question.
  Other kinds of question do not filter by date, and the answer says so.
- `developer_activity` / `get_developer_activity`: `since`/`until` without an offset are in the team's zone; a date alone as
  `until` includes that day. An unreadable value is a tool error that shows the accepted form.
- **`TEAM_MEMORY_TIMEZONE`** (IANA name, default UTC): days and times in answer text. Storage and JSON results stay UTC. An
  unknown name stops the MCP server and `ask` with a message; the collector does not use the setting.
- `eval_mcp_server`: `exact_date_ok` == 1.0 (8 spellings, UTC and Asia/Kolkata, expected events from raw timestamps).

### 11.9 Reading a long session: solution first, page cap, record once, faster reads
Overrides §11.6 and §11.8 where they differ. Build order: `store`, `store_pg`, `search`, `mcp_server`.

**Store (both backends + `StoreAPI`; no schema change, no migration)**
- `get_events(session_id, from_seq: int | None = None, limit: int | None = None)`: same order (seq); both filters run in
  SQL. Called without them it behaves as today. Unfiltered getter: callers still gate it with `can_view`.
- `count_events(session_id) -> int`: unfiltered like `get_events`.
- `event_versions(requester) -> dict[str, int]`: for every session visible to the requester (`visible_sql()` in the same
  statement) the `id` of its event with the highest seq; 0 without events. Must use the `(session_id, seq)` index per
  session, not scan `events`. Event ids are never reused (AUTOINCREMENT / IDENTITY), so a session that was deleted and
  recorded again gets a new value. Not detected: an event inserted below the highest seq (the collector only appends).

**Search**
- The cached event words and on-the-fly records are kept per session with the version they were built from
  `(event version, title)`, and rebuilt only when that differs. `stats()` is no longer called per query.
- The cache is read only for sessions in the requester's current visible list, as today. Keep memory bounded.
- Rankings and answers are identical to today's.

**MCP `get_session_timeline(session_id, from_seq=1, limit=50, include_decision=False)`**
- Reads only the page (`limit + 1` rows) and `count_events`; `total_events`, `next_seq`, clipping and the size cap are
  unchanged.
- **Record once:** the first page of a session carries the full `session` and `decision`. Later pages carry `session` with
  only `id`, `title`, `in_progress`, no `decision` key, and a `decision_note`: the record is unchanged since it was sent;
  call with `include_decision=true` if you do not have it. "Unchanged" = same SHA-256 of the whole record's JSON, compared
  on every call, so a live update or a Claude rewrite sends it again. Sent again too after `include_decision=true`, and
  after 10 minutes without reading that session. Without a record: `decision: null`, never the note.
- **Page cap:** `MAX_SESSION_PAGES = 10` per session and `MAX_TOTAL_PAGES = 20` over all sessions, per MCP server process.
  A session's count is forgotten 10 minutes after its last page was served (the total is the sum of the counts still
  remembered). A refused call reads no event content, and neither counts nor extends the 10 minutes.
- **Always open, also past the cap:** (a) the end: `from_seq` within the last `END_EVENTS = 50` events; (b) a small jump:
  `limit <= JUMP_EVENTS = 15` and `from_seq <= seq < from_seq + limit` for an event cited in the record *as Claude sees it*
  (the evidence lists after `_shorten_lists`, including those of the attempts shown; the full lists of a long session
  cite nearly every event, which would make the cap meaningless).
- Jumps (b) do not count toward the cap. Every page, jumps included, still counts toward the §11.8 reminder.
- A refused call returns `events: []`, `page_limit_reached: true`, `total_events`, `session` (id, title, in_progress) and a
  `note`: answer with what you have and say what is missing, or ask the user for a narrower question; the cited solution
  and test events (their numbers) and the end (its first seq) can still be opened. No `next_seq`. Not a tool error.
- Permission is checked first: a hidden session gives the same error as today and never counts.
- Instructions: after the summary, open the events cited for the solution and verification first (usually near the end);
  do not start at event 1. Name the cap.

**Evals:** `timeline_paging_ok` keeps its meaning (every event once by following `next_seq`); it lifts the cap for that
loop. New in `eval_mcp_server`: `page_cap_ok` == 1.0 (300-round session: reading on is refused after 10 pages, 20 over
several sessions; the end and the cited solution / verification events open afterwards), `record_resend_ok` == 1.0 (sent
once; sent again when changed, when asked for, and after 10 minutes). New in `eval_search`: `cache_equals_fresh` == 1.0
(after adding events, sharing, unsharing, deleting and re-recording sessions, a long-lived engine answers exactly like
a new one).

Known: on this laptop `eval_observability` misses its speed checks `collector_process_added_p95_ms` and
`mcp_added_p95_ms_hung_backend` on unchanged code too. Report them; do not touch those thresholds.

---

## Open questions
- **Contract changes to existing modules (§9.11)**: store (search signature, score direction, new
  methods, timestamp/NUL normalisation, transactional audit), search, collector, extractor, cli,
  mcp_server, config, dummy_data, eval_store, eval_search. Flagged here because they change modules
  that are currently green. The orchestrator should confirm before the coder starts.
- **Existing SQLite invariant bug:** `add_developer` / `add_event` read COUNT/MAX outside a
  transaction, so concurrent hook processes can exceed 20 members or lose events on seq collisions.
  §9.3 fixes this with `BEGIN IMMEDIATE`. This needs fixing regardless of Postgres.
- **pyproject extra deviation:** `pgvector>=0.3` left out (it pulls numpy, which may lack cp315
  wheels; the text-literal protocol makes it unnecessary). Add it back if a later embedding worker wants
  numpy arrays.
- **psycopg-binary on Python 3.15/Windows is unverified.** See the §9.8 fallback order.
- **Gate needs Docker:** `store_pg` depends on store/collector/extractor/search, so editing any of them
  needs the Postgres container up, or the gate fails. This is intentional (no silent skips), but it
  slows work when Docker Desktop is stopped.
- **Collector with PG down drops events** (hooks must exit 0). A local spool file replayed on the next
  successful connection is a candidate follow-up.
- **Embedding model and search integration:** a later module picks the model, fills embeddings via
  `decisions_missing_embedding` / `set_decision_embedding`, and adds `nearest_decisions` as a fourth
  RRF ranking in `search` (interface kept in `search.py`).
- **SQLite → Postgres data migration** (`team-memory migrate --from <sqlite> --to <pg-url>`) is not in
  scope.
- **§10 observability: contract changes to green modules (§10.9).** collector (`draft_count`, `entry()`, the
  console script now pointing to `collector:entry`), extractor, search, mcp_server (an 11th tool `rate_answer`;
  `trace_id` in outputs only when tracing is enabled), cli, pyproject, `tests/conftest.py`, `evals/run_evals.py`
  (tracing forced off by default). The orchestrator should confirm. Adding `observability` to the deps of
  collector/extractor/search/mcp_server makes every observability edit re-gate `store_pg`, so Docker must be up.
- **§10 deviation: the collector hook does not use the langfuse SDK — APPROVED by the orchestrator (2026-12-22).**
  Importing the SDK (OpenTelemetry, httpx, pydantic) in every short-lived hook process very likely costs well over the
  50 ms budget, so `mode="short"` uses the stdlib `LightTracer`. Resolved by the live probe (§10.0): legacy ingestion is
  rejected in v4, so LightTracer speaks **OTLP/HTTP JSON** to `/api/public/otel/v1/traces` (verified, ~11 ms per POST via
  127.0.0.1). The MCP server and CLI use the SDK as decided.
- **Orchestrator decisions on the other §10 questions (2026-12-22):** the listed changes to green modules are approved
  (they are re-gated with this module); the `obs` extra is installed in the venv so the gate can import the real SDK;
  `rate_answer` trust model accepted; LLM pricing stays an admin task in Langfuse; the store_pg re-gate cost is accepted
  (Docker stays up).
- **§10 LLM cost:** Langfuse has no price for `claude-opus-5-5` by default. An admin adds a model definition in
  Langfuse (input/output/cache prices per token). The contract sends only model and usage; no prices are hard-coded.
- **§10 `rate_answer` trust:** any developer can score any trace id they know. Ids reach them only through their
  own tool results, and scores are admin-only data tagged with `rater`, so the risk is accepted. A Langfuse read to
  check trace ownership was rejected: it costs latency and would reveal whether a trace exists.
- **§10 purge semantics:** Langfuse deletes asynchronously. obs-purge reports `delete_requested`, not
  confirmed deletions. Traces whose deletion fails persistently are retried by the next daily run (exit code 4
  flags it).
- **§10 gate needs the `obs` extra:** `test_fake_matches_sdk` and the `mcp_added_p95_ms_hung_backend` eval
  import the real SDK, and fail if it is missing (consistent with the "fail, never skip" rule).
- **Shared deployment:** compose binds 127.0.0.1 with dev credentials. A team-shared server needs TLS,
  per-developer DB roles or a remote HTTP MCP server with org auth (OAuth/OIDC). Requester identity is
  still trusted from `TEAM_MEMORY_DEVELOPER`.
