"""Postgres backend tests: the whole backend-neutral store suite re-run on PgStore, plus PG-only tests.

Needs the container (team-memory db-up). An unreachable server FAILS the suite; it never skips.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import psycopg
import pytest

import tests.test_store as shared
from team_memory import config, dummy_data
from team_memory.models import DecisionRecord, Session
from team_memory.store import EmbeddingDimError, StoreUnavailable, TeamFullError
from team_memory.store_pg import PgStore
from tests.test_store import *  # noqa: F401,F403 - the shared suite, collected again here on Postgres
from tests.pg_workers import add_developer_worker
from tests.test_store import _session

DEFAULT_TEST_URL = "postgresql://team_memory:team_memory_dev@localhost:5433/team_memory_test"
TEST_URL = os.environ.get("TEAM_MEMORY_TEST_PG_URL", DEFAULT_TEST_URL)


def _redacted(url: str) -> str:
    info = psycopg.conninfo.conninfo_to_dict(url)
    return f"postgresql://{info.get('user', '')}@{info.get('host', '')}:{info.get('port', '')}/{info.get('dbname', '')}"


def _drop_stale_schemas(url: str) -> None:
    """Drop tm_t_% / tm_eval_% schemas of crashed runs (created more than 1 hour ago)."""
    with psycopg.connect(url, autocommit=True) as conn:
        names = [r[0] for r in conn.execute(
            "SELECT nspname FROM pg_namespace WHERE nspname LIKE 'tm\\_t\\_%' OR nspname LIKE 'tm\\_eval\\_%'")]
        for name in names:
            row = None
            try:
                row = conn.execute(
                    psycopg.sql.SQL("SELECT value FROM {}.schema_meta WHERE key = 'created_at'").format(
                        psycopg.sql.Identifier(name))).fetchone()
            except psycopg.Error:
                pass
            if row is None or row[0] < time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 3600)):
                conn.execute(psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(psycopg.sql.Identifier(name)))


@pytest.fixture(scope="session")
def pg_url():
    try:
        with psycopg.connect(TEST_URL, connect_timeout=5) as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"Postgres unreachable at {_redacted(TEST_URL)}: {exc}. Run: team-memory db-up", pytrace=False)
    _drop_stale_schemas(TEST_URL)
    return TEST_URL


def _new_schema() -> str:
    return f"tm_t_{os.getpid()}_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def schema(pg_url):
    name = _new_schema()
    yield name
    with psycopg.connect(pg_url, autocommit=True) as conn:
        conn.execute(psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(psycopg.sql.Identifier(name)))


@pytest.fixture
def store(pg_url, schema):
    s = PgStore(pg_url, schema=schema)
    yield s
    s.close()


@pytest.fixture
def store_factory(pg_url, schema, store):
    handles: list[PgStore] = []

    def open_handle() -> PgStore:
        h = PgStore(pg_url, schema=schema)
        handles.append(h)
        return h

    yield open_handle
    for h in handles:
        h.close()


# ------------------------------------------------------------------ meta tests
def test_no_skips_in_pg_suite():
    banned = ["pytest." + "skip", "skip" + "if", "importor" + "skip", "x" + "fail"]
    root = Path(__file__).resolve().parent.parent
    for path in (Path(__file__), root / "tests" / "pg_workers.py", root / "evals" / "eval_store_pg.py"):
        text = path.read_text(encoding="utf-8")
        for word in banned:
            assert word not in text, f"{path.name} contains {word!r}"


def test_every_store_test_runs_on_postgres():
    names = {n for n in dir(shared) if n.startswith("test_")}
    exported = set(shared.__all__)
    missing = names - exported - shared.SQLITE_ONLY
    assert not missing, f"store tests neither in __all__ nor SQLITE_ONLY: {sorted(missing)}"
    assert not (exported & shared.SQLITE_ONLY)
    for name in exported:
        assert name in globals(), name


# ------------------------------------------------------------------ schema / migrations
def test_init_is_idempotent_and_concurrent(pg_url, schema, store):
    first = store.init()
    assert store.init() == first
    assert first["schema_version"] == 1 and first["embedding_dim"] == config.EMBEDDING_DIM

    fresh = _new_schema()
    errors, infos = [], []
    barrier = threading.Barrier(4)

    def opener():
        barrier.wait()
        try:
            s = PgStore(pg_url, schema=fresh)
            infos.append(s.init())
            s.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=opener) for _ in range(4)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert errors == []
        assert len({i["schema_version"] for i in infos}) == 1 and len(infos) == 4
        with psycopg.connect(pg_url) as conn:
            n = conn.execute(psycopg.sql.SQL("SELECT count(*) FROM {}.schema_meta WHERE key='schema_version'")
                             .format(psycopg.sql.Identifier(fresh))).fetchone()[0]
            assert n == 1
    finally:
        with psycopg.connect(pg_url, autocommit=True) as conn:
            conn.execute(psycopg.sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(psycopg.sql.Identifier(fresh)))


def test_catalog(pg_url, schema, store):
    with psycopg.connect(pg_url) as conn:
        assert conn.execute("SELECT 1 FROM pg_extension WHERE extname='vector'").fetchone()
        typ = conn.execute(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = to_regclass(%s) AND attname = 'embedding'", [f"{schema}.decisions"]).fetchone()[0]
        assert typ == f"vector({config.EMBEDDING_DIM})"
        idx = {r[0]: r[1] for r in conn.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s", [schema])}
        assert "USING hnsw" in idx["idx_decisions_embedding"] and "vector_cosine_ops" in idx["idx_decisions_embedding"]
        assert "USING gin (tsv)" in idx["idx_events_tsv"] and "USING gin (tsv)" in idx["idx_decisions_tsv"]
        trig = conn.execute(
            "SELECT 1 FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
            "WHERE t.tgname = 'trg_team_cap' AND c.oid = to_regclass(%s)", [f"{schema}.developers"]).fetchone()
        assert trig


def test_invalid_schema_name_rejected(pg_url):
    for bad in ("Bad", "1abc", "x;drop", "a" * 64):
        with pytest.raises(ValueError):
            PgStore(pg_url, schema=bad)


def test_embedding_dim_change(pg_url, schema, store, monkeypatch):
    store.add_developer("rohit")
    _session(store, "s", "rohit")
    rec = store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="x"))
    monkeypatch.setattr(config, "EMBEDDING_DIM", 8)
    s8 = PgStore(pg_url, schema=schema)  # no embeddings -> column becomes vector(8)
    assert s8.init()["embedding_dim"] == 8
    with psycopg.connect(pg_url) as conn:
        typ = conn.execute("SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                           "WHERE attrelid = to_regclass(%s) AND attname='embedding'",
                           [f"{schema}.decisions"]).fetchone()[0]
        assert typ == "vector(8)"
    s8.set_decision_embedding(rec.id, dummy_data.synthetic_embedding("x", 8))
    s8.close()
    monkeypatch.setattr(config, "EMBEDDING_DIM", 16)
    with pytest.raises(EmbeddingDimError, match="vector\\(8\\)"):
        PgStore(pg_url, schema=schema)


# ------------------------------------------------------------------ team cap
def test_process_cap_race(pg_url, schema, store):
    for dev in dummy_data.TEAM[:16]:
        store.add_developer(*dev)
    racers = dummy_data.TEAM[16:] + [dummy_data.EXTRA_DEVELOPER]
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=5, mp_context=ctx) as ex:
        start_at = time.time() + 6.0
        results = list(ex.map(add_developer_worker, [pg_url] * 5, [schema] * 5, racers, [start_at] * 5))
    assert sum(r.startswith("ok:") for r in results) == 4, results
    assert results.count("full") == 1, results
    assert store.team_size() == 20


def test_event_versions_uses_the_seq_index(pg_url, schema, team_store):
    with team_store._conn() as conn:
        for i in range(40):
            _session(team_store, f"s{i}", "rohit")
        conn.execute("INSERT INTO events (session_id, developer_id, project, seq, ts, type, content) "
                     "SELECT 's' || (g % 40), 'rohit', 'PaymentAPI', g, now(), 'prompt', repeat('x', 300) "
                     "FROM generate_series(1, 8000) g")
        team_store.analyze()
        before = team_store.event_versions("priya")
        plan = "\n".join(r["QUERY PLAN"] for r in conn.execute(
            "EXPLAIN SELECT s.id, COALESCE((SELECT e.id FROM events e WHERE e.session_id = s.id "
            f"ORDER BY e.seq DESC LIMIT 1), 0) FROM sessions s WHERE {team_store.visible_sql()}",
            {"requester": "priya"}))
    assert len(before) == 40 and all(before.values())
    assert "events_session_id_seq_key" in plan and "Seq Scan on events" not in plan, plan


def test_raw_sql_insert_beyond_cap_hits_trigger(pg_url, schema, team_store):
    with psycopg.connect(pg_url, autocommit=True) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(psycopg.sql.SQL("INSERT INTO {}.developers (id, name, role, joined_at) "
                                         "VALUES ('raw-21', 'Raw', '', now())").format(psycopg.sql.Identifier(schema)))
        # an existing id passes the trigger and ON CONFLICT DO NOTHING proceeds
        conn.execute(psycopg.sql.SQL("INSERT INTO {}.developers (id, name, role, joined_at) "
                                     "VALUES ('rohit', 'Rohit', '', now()) ON CONFLICT (id) DO NOTHING")
                     .format(psycopg.sql.Identifier(schema)))
    assert team_store.team_size() == 20
    with pytest.raises(TeamFullError):
        team_store.add_developer("someone-new")


# ------------------------------------------------------------------ vectors
def test_selective_filter_has_no_post_filter_drop(store):
    for dev in dummy_data.TEAM:
        store.add_developer(*dev)
    for p, members in dummy_data.PROJECTS.items():
        for m in members:
            store.add_member(p, m)
    base = dummy_data.synthetic_embedding("shared vector space for the selective filter test")
    owners = ["meera", "sunil", "kavya", "vikram"]
    for i in range(200):
        sid = f"hid-{i}"
        _session(store, sid, owners[i % 4], project="PaymentAPI", share="private")
        rec = store.upsert_decision(DecisionRecord(sid, owners[i % 4], "PaymentAPI", problem=f"hidden {i}"))
        vec = [v + (0.001 * ((i * 7 + j) % 13)) for j, v in enumerate(base)]
        store.set_decision_embedding(rec.id, vec)
    _session(store, "visible-one", "rohit", share="private")
    rec = store.upsert_decision(DecisionRecord("visible-one", "rohit", "PaymentAPI", problem="mine"))
    store.set_decision_embedding(rec.id, dummy_data.synthetic_embedding("completely different words here"))
    hits = store.nearest_decisions("rohit", base, k=5, exact=False)
    assert [r.session_id for r, _ in hits] == ["visible-one"]


def test_hnsw_matches_exact_on_dummy_set(store):
    from team_memory.collector import load_dummy_sessions
    from team_memory.extractor import extract_all

    load_dummy_sessions(store)
    recs = extract_all(store)
    for rec in recs:
        store.set_decision_embedding(rec.id, dummy_data.synthetic_embedding(rec.search_text()))
    for rec in recs:
        q = dummy_data.synthetic_embedding(rec.search_text())
        approx = [r.id for r, _ in store.nearest_decisions(rec.developer_id, q, k=5, exact=False)]
        exact = [r.id for r, _ in store.nearest_decisions(rec.developer_id, q, k=5, exact=True)]
        assert approx == exact, rec.session_id


# ------------------------------------------------------------------ failure modes / pool
def test_unreachable_server_raises_without_secret(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    started = time.time()
    with pytest.raises(StoreUnavailable) as info:
        PgStore("postgresql://u:secretpw@127.0.0.1:1/x", connect_timeout=2)
    assert time.time() - started < 5
    assert "secretpw" not in str(info.value)
    assert "127.0.0.1:1/x" in str(info.value) and "team-memory db-up" in str(info.value)
    assert list(tmp_path.iterdir()) == []  # no SQLite fallback file


def test_open_store_unreachable_never_falls_back(tmp_path, monkeypatch):
    from team_memory.store import open_store

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEAM_MEMORY_PG_CONNECT_TIMEOUT", "2")
    with pytest.raises(StoreUnavailable):
        open_store("postgresql://u:secretpw@127.0.0.1:1/x")
    assert list(tmp_path.iterdir()) == []


def test_pool_serves_threads_and_closes(pg_url, schema, store):
    store.add_developer("rohit")
    _session(store, "s", "rohit")
    app = f"tm_pool_{uuid.uuid4().hex[:8]}"
    pooled = PgStore(f"{pg_url}?application_name={app}", schema=schema, pool=True, max_size=4)
    errors: list = []

    def worker():
        try:
            for _ in range(50):
                assert pooled.can_view("rohit", "s")
                assert not pooled.can_view("sunil", "nope")
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == []
    pooled.close()
    with psycopg.connect(pg_url) as conn:
        for _ in range(50):
            n = conn.execute("SELECT count(*) FROM pg_stat_activity WHERE application_name = %s", [app]).fetchone()[0]
            if n == 0:
                break
            time.sleep(0.1)
        assert n == 0


def test_session_share_check_constraint(store):
    store.add_developer("rohit")
    with pytest.raises(ValueError):
        store.upsert_session(Session(id="s", developer_id="rohit", project="P", share="everyone"))


# ====================================================================== adversarial / edge cases
def _q(schema: str, text: str) -> psycopg.sql.Composed:
    """Raw SQL against the test schema: '{s}' is replaced by the quoted schema name."""
    return psycopg.sql.SQL(text).format(s=psycopg.sql.Identifier(schema))


def _raw_count(pg_url: str, schema: str, text: str, params=None) -> int:
    with psycopg.connect(pg_url) as conn:
        return conn.execute(_q(schema, text), params or []).fetchone()[0]


def _seq_worker(url: str, schema: str, sid: str, n: int, start_at: float) -> list[str]:
    """Process worker (spawn pickles it by reference as tests.test_store_pg._seq_worker)."""
    from team_memory.models import Event, EventType
    from team_memory.store_pg import PgStore

    s = PgStore(url, schema=schema)
    errs: list[str] = []
    try:
        delay = start_at - time.time()
        if delay > 0:
            time.sleep(delay)
        for i in range(n):
            try:
                s.add_event(Event(sid, "rohit", "PaymentAPI", EventType.COMMAND, command=f"p{os.getpid()}-{i}"))
            except Exception as exc:  # noqa: BLE001
                errs.append(repr(exc))
    finally:
        s.close()
    return errs


# ------------------------------------------------------------------ the shared suite really runs on PG
def test_shared_fixtures_are_postgres(store, team_store, store_factory):
    assert isinstance(store, PgStore) and isinstance(team_store, PgStore)
    h = store_factory()
    assert isinstance(h, PgStore) and h.schema == store.schema
    assert store.schema.startswith("tm_t_")


def test_schemas_are_isolated(pg_url, team_store):
    other = _new_schema()
    try:
        with PgStore(pg_url, schema=other) as s2:
            assert s2.team_size() == 0
            s2.add_developer("rohit")
            _session(s2, "iso", "rohit")
            assert team_store.get_session("iso") is None
            assert s2.list_sessions("rohit")[0].id == "iso"
        assert team_store.team_size() == 20
    finally:
        with psycopg.connect(pg_url, autocommit=True) as conn:
            conn.execute(_q(other, "DROP SCHEMA IF EXISTS {s} CASCADE"))


def test_reopen_existing_schema_keeps_data_and_version(pg_url, schema, team_store):
    _session(team_store, "keep", "rohit")
    with PgStore(pg_url, schema=schema) as again:
        assert again.info["schema_version"] == 1
        assert again.get_session("keep") is not None
        assert again.team_size() == 20


# ------------------------------------------------------------------ team cap: the 21st developer
def test_thread_race_on_the_same_new_id_is_idempotent(store, store_factory):
    for dev in dummy_data.TEAM[:19]:
        store.add_developer(*dev)
    last = dummy_data.TEAM[19]
    handles = [store_factory() for _ in range(6)]
    barrier = threading.Barrier(len(handles))
    results: list = [None] * len(handles)

    def go(i):
        barrier.wait()
        try:
            results[i] = handles[i].add_developer(*last).id
        except Exception as exc:  # noqa: BLE001
            results[i] = repr(exc)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(handles))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert results == [last[0]] * len(handles), results
    assert store.team_size() == 20
    adds = [a for a in store.audit_entries(1000) if a["action"] == "add_developer" and a["target"] == last[0]]
    assert len(adds) == 1


def test_process_cap_race_heavy_contention(pg_url, schema, store):
    """10 seated, 11 processes race for 10 seats: never 21."""
    for dev in dummy_data.TEAM[:10]:
        store.add_developer(*dev)
    racers = dummy_data.TEAM[10:] + [dummy_data.EXTRA_DEVELOPER]
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(racers), mp_context=ctx) as ex:
        start_at = time.time() + 8.0
        n = len(racers)
        results = list(ex.map(add_developer_worker, [pg_url] * n, [schema] * n, racers, [start_at] * n))
    assert sum(r.startswith("ok:") for r in results) == 10, results
    assert results.count("full") == 1, results
    assert store.team_size() == 20
    assert _raw_count(pg_url, schema, "SELECT count(*) FROM {s}.developers") == 20


def test_raw_sql_concurrent_inserts_obey_trigger(pg_url, schema, store):
    for dev in dummy_data.TEAM[:16]:
        store.add_developer(*dev)
    ids = [f"raw-{i}" for i in range(6)]
    barrier = threading.Barrier(len(ids))
    out: dict[str, str] = {}

    def ins(dev_id):
        with psycopg.connect(pg_url, autocommit=True) as conn:
            barrier.wait()
            try:
                conn.execute(_q(schema, "INSERT INTO {s}.developers (id, name, role, joined_at) "
                                        "VALUES (%s, %s, '', now())"), [dev_id, dev_id])
                out[dev_id] = "ok"
            except psycopg.errors.CheckViolation:
                out[dev_id] = "full"
            except Exception as exc:  # noqa: BLE001
                out[dev_id] = repr(exc)

    threads = [threading.Thread(target=ins, args=(i,)) for i in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sorted(out.values()) == ["full", "full", "ok", "ok", "ok", "ok"], out
    assert store.team_size() == 20


def test_cap_lock_timeout_is_store_unavailable_not_success(pg_url, schema, store):
    from team_memory.store_pg import team_cap_lock_key

    # the cap lock is per schema (one team per schema), so hold *this* store's key
    TEAM_CAP_LOCK_KEY = team_cap_lock_key(schema)
    with psycopg.connect(pg_url, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", [TEAM_CAP_LOCK_KEY])
        try:
            started = time.time()
            with pytest.raises(StoreUnavailable, match="team lock"):
                store.add_developer("rohit")
            assert time.time() - started < 15
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", [TEAM_CAP_LOCK_KEY])
    assert store.team_size() == 0
    assert store.add_developer("rohit").id == "rohit"  # the handle is still usable


def test_non_member_requester_sees_nothing(store):
    """The 21st developer (never admitted) gets nothing from any read, including vectors."""
    _seed_vectors(store)
    outsider = dummy_data.EXTRA_DEVELOPER[0]
    with pytest.raises(TeamFullError):
        store.add_developer(*dummy_data.EXTRA_DEVELOPER)
    q = dummy_data.synthetic_embedding("database connection pool timeout under load")
    assert store.list_sessions(outsider) == []
    assert store.list_decisions(outsider) == []
    assert store.query_events(outsider) == []
    assert store.search_decisions(outsider, ["timeout", "secret"]) == []
    assert store.nearest_decisions(outsider, q, k=50) == []
    assert store.nearest_decisions(outsider, q, k=50, exact=True) == []
    assert not any(store.can_view(outsider, sid) for sid in store.all_session_ids())


# ------------------------------------------------------------------ seq allocation
def test_seq_allocation_across_processes(pg_url, schema, store):
    store.add_developer("rohit")
    _session(store, "proc-race", "rohit")
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    n_proc, per = 4, 30
    with ProcessPoolExecutor(max_workers=n_proc, mp_context=ctx) as ex:
        start_at = time.time() + 8.0
        errs = list(ex.map(_seq_worker, [pg_url] * n_proc, [schema] * n_proc, ["proc-race"] * n_proc,
                           [per] * n_proc, [start_at] * n_proc))
    assert errs == [[]] * n_proc
    assert [e.seq for e in store.get_events("proc-race")] == list(range(1, n_proc * per + 1))


def test_seq_allocation_through_pool(pg_url, schema, store):
    from team_memory.models import Event, EventType

    store.add_developer("rohit")
    _session(store, "pool-race", "rohit")
    pooled = PgStore(pg_url, schema=schema, pool=True, max_size=4)
    errs: list = []
    barrier = threading.Barrier(8)

    def w(n):
        barrier.wait()
        for i in range(25):
            try:
                pooled.add_event(Event("pool-race", "rohit", "PaymentAPI", EventType.PROMPT, f"x{n}-{i}"))
            except Exception as exc:  # noqa: BLE001
                errs.append(repr(exc))

    threads = [threading.Thread(target=w, args=(n,)) for n in range(8)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
    finally:
        pooled.close()
    assert errs == []
    assert [e.seq for e in store.get_events("pool-race")] == list(range(1, 201))


def test_explicit_seq_then_auto_continues_after_max(team_store):
    from team_memory.models import Event, EventType

    _session(team_store, "gap", "rohit")
    team_store.add_event(Event("gap", "rohit", "PaymentAPI", EventType.PROMPT, "a", seq=10))
    e = team_store.add_event(Event("gap", "rohit", "PaymentAPI", EventType.PROMPT, "b"))
    assert e.seq == 11
    assert team_store.last_event("gap").seq == 11
    with pytest.raises(ValueError, match="duplicate seq 10"):
        team_store.add_event(Event("gap", "rohit", "PaymentAPI", EventType.PROMPT, "c", seq=10))
    assert [x.seq for x in team_store.get_events("gap")] == [10, 11]


def test_errors_never_leave_connection_idle_in_transaction(pg_url, schema):
    from team_memory.models import Event, EventType
    from team_memory.store import NotFound, PermissionDenied

    app = f"tm_idle_{uuid.uuid4().hex[:8]}"
    s = PgStore(f"{pg_url}?application_name={app}", schema=schema)
    try:
        for dev in dummy_data.TEAM:
            s.add_developer(*dev)
        _session(s, "own", "rohit", share="private")
        s.add_event(Event("own", "rohit", "PaymentAPI", EventType.PROMPT, "x", seq=1))
        with pytest.raises(TeamFullError):
            s.add_developer(*dummy_data.EXTRA_DEVELOPER)
        with pytest.raises(PermissionDenied):
            s.delete_session("own", "sunil")
        with pytest.raises(NotFound):
            s.add_event(Event("missing", "rohit", "PaymentAPI", EventType.PROMPT, "x"))
        with pytest.raises(ValueError):
            s.add_event(Event("own", "rohit", "PaymentAPI", EventType.PROMPT, "y", seq=1))
        with psycopg.connect(pg_url) as conn:
            states = [r[0] for r in conn.execute(
                "SELECT state FROM pg_stat_activity WHERE application_name = %s", [app])]
        assert states and all(st == "idle" for st in states), states
        assert s.can_view("rohit", "own")  # still usable
    finally:
        s.close()


# ------------------------------------------------------------------ deletion, sharing, audit (raw catalog view)
def test_delete_cascade_leaves_no_rows_tsv_or_embedding(pg_url, schema, store):
    from team_memory.models import Event, EventType

    recs = _seed_vectors(store)
    for i in range(5):
        store.add_event(Event("v-sunil", "sunil", "PaymentAPI", EventType.PROMPT, f"jwt rotation step {i}"))
    rec = recs["v-sunil"]
    store.delete_session("v-sunil", "sunil")
    for table in ("events", "decisions"):
        assert _raw_count(pg_url, schema, f"SELECT count(*) FROM {{s}}.{table} WHERE session_id = 'v-sunil'") == 0
    assert _raw_count(pg_url, schema, "SELECT count(*) FROM {s}.decisions WHERE id = %s", [rec.id]) == 0
    assert _raw_count(pg_url, schema,
                      "SELECT count(*) FROM {s}.events WHERE tsv @@ to_tsquery('english', 'rotation')") == 0
    assert store.search_decisions("sunil", ["jwt", "rotation"]) == []
    q = dummy_data.synthetic_embedding(rec.search_text())
    for exact in (False, True):
        assert "v-sunil" not in {r.session_id for r, _ in store.nearest_decisions("sunil", q, k=50, exact=exact)}
    entry = store.audit_entries()[0]
    assert (entry["actor"], entry["action"], entry["target"]) == ("sunil", "delete_session", "v-sunil")


def test_denied_or_missing_mutations_write_no_audit_and_change_nothing(store):
    from team_memory.store import NotFound, PermissionDenied

    recs = _seed_vectors(store)
    before = len(store.audit_entries(10_000))
    with pytest.raises(PermissionDenied):
        store.delete_session("v-meera", "rohit")
    with pytest.raises(PermissionDenied):
        store.set_share("v-meera", "team", "rohit")
    with pytest.raises(NotFound):
        store.delete_session("no-such-session", "rohit")
    with pytest.raises(NotFound):
        store.set_share("no-such-session", "team", "rohit")
    assert len(store.audit_entries(10_000)) == before
    assert store.get_session("v-meera").share == "private"
    assert store.get_decision_embedding(recs["v-meera"].id) is not None


def test_share_toggle_changes_vector_visibility_immediately(store):
    recs = _seed_vectors(store)
    q = dummy_data.synthetic_embedding(recs["v-meera"].search_text())
    assert "v-meera" not in {r.session_id for r, _ in store.nearest_decisions("priya", q, k=10)}
    store.set_share("v-meera", "team", "meera")
    assert store.nearest_decisions("priya", q, k=1)[0][0].session_id == "v-meera"
    store.set_share("v-meera", "private", "meera")
    for exact in (False, True):
        assert "v-meera" not in {r.session_id for r, _ in store.nearest_decisions("priya", q, k=10, exact=exact)}
    assert [a["detail"] for a in store.audit_entries() if a["action"] == "set_share"][:2] == \
        ['{"share": "private"}', '{"share": "team"}']


def test_remove_developer_deletes_embeddings_and_frees_seat(pg_url, schema, store):
    recs = _seed_vectors(store)
    store.remove_developer("rohit", actor="admin")
    assert store.get_decision_embedding(recs["v-rohit"].id) is None
    assert store.get_decision_embedding(recs["v-rohit2"].id) is None
    assert _raw_count(pg_url, schema, "SELECT count(*) FROM {s}.sessions WHERE developer_id = 'rohit'") == 0
    assert _raw_count(pg_url, schema, "SELECT count(*) FROM {s}.project_members WHERE developer_id = 'rohit'") == 0
    actions = [(a["action"], a["target"]) for a in store.audit_entries(1000)]
    assert ("delete_session", "v-rohit") in actions and ("delete_session", "v-rohit2") in actions
    assert ("remove_developer", "rohit") in actions
    store.add_developer(*dummy_data.EXTRA_DEVELOPER)
    assert store.team_size() == 20


# ------------------------------------------------------------------ vectors: visibility under HNSW
def test_selective_filter_cross_project_and_k_larger_than_visible(store):
    """600 hidden decisions (others' private + team sessions of a project the requester is not in),
    3 visible ones far from the query. HNSW must not drop them; nothing hidden may leak."""
    for dev in dummy_data.TEAM:
        store.add_developer(*dev)
    for p, members in dummy_data.PROJECTS.items():
        for m in members:
            store.add_member(p, m)
    requester = "manoj"  # DataPipeline only
    assert "PaymentAPI" not in store.projects_of(requester)
    base = dummy_data.synthetic_embedding("needle query vector for the hidden haystack")
    for i in range(600):
        owner = ["rohit", "sunil", "meera"][i % 3]
        share = "team" if i % 2 else "private"  # team sessions of PaymentAPI: still hidden from manoj
        sid = f"hay-{i}"
        _session(store, sid, owner, project="PaymentAPI", share=share)
        rec = store.upsert_decision(DecisionRecord(sid, owner, "PaymentAPI", problem=f"hay {i}"))
        store.set_decision_embedding(rec.id, [v + 0.002 * ((i * 11 + j) % 17) for j, v in enumerate(base)])
    visible = []
    for i, (owner, share) in enumerate([("manoj", "private"), ("kavya", "team"), ("vikram", "team")]):
        sid = f"vis-{i}"
        _session(store, sid, owner, project="DataPipeline", share=share)
        rec = store.upsert_decision(DecisionRecord(sid, owner, "DataPipeline", problem=f"vis {i}"))
        store.set_decision_embedding(rec.id, dummy_data.synthetic_embedding(f"unrelated words number {i} zebra"))
        visible.append(sid)
    expected = {sid for sid in visible if store.can_view(requester, sid)}
    assert "vis-0" in expected and "vis-1" in expected  # own private + DataPipeline team session
    assert not any(store.can_view(requester, f"hay-{i}") for i in range(0, 600, 37))
    for k in (1, 5, 10, 50):
        hits = store.nearest_decisions(requester, base, k=k, exact=False)
        got = [r.session_id for r, _ in hits]
        assert set(got) <= expected, got
        assert len(got) == min(k, len(expected)), (k, got)
        sims = [s for _, s in hits]
        assert sims == sorted(sims, reverse=True)
    exact = [r.session_id for r, _ in store.nearest_decisions(requester, base, k=10, exact=True)]
    approx = [r.session_id for r, _ in store.nearest_decisions(requester, base, k=10, exact=False)]
    assert exact == approx


def test_vector_visibility_matches_ground_truth_on_dummy_set(store):
    from team_memory.collector import load_dummy_sessions
    from team_memory.extractor import extract_all

    load_dummy_sessions(store)
    recs = extract_all(store)
    assert recs
    for rec in recs:
        store.set_decision_embedding(rec.id, dummy_data.synthetic_embedding(rec.search_text()))
    by_sid = {r.session_id: r for r in recs}
    devs = [d[0] for d in dummy_data.TEAM]
    for dev in devs:
        visible = {sid for sid in by_sid if store.can_view(dev, sid)}
        for rec in recs[:: max(1, len(recs) // 25)]:
            q = dummy_data.synthetic_embedding(rec.search_text())
            hits = store.nearest_decisions(dev, q, k=5)
            got = [r.session_id for r, _ in hits]
            assert set(got) <= visible, (dev, got)
            assert len(got) == min(5, len(visible)), (dev, rec.session_id)
            if rec.session_id in visible:
                assert got[0] == rec.session_id, (dev, rec.session_id, got)


def test_nearest_similarity_bounds_and_large_k(team_store):
    _session(team_store, "pos", "rohit")
    _session(team_store, "neg", "rohit")
    v = dummy_data.synthetic_embedding("antipodal check")
    a = team_store.upsert_decision(DecisionRecord("pos", "rohit", "PaymentAPI", problem="pos"))
    b = team_store.upsert_decision(DecisionRecord("neg", "rohit", "PaymentAPI", problem="neg"))
    team_store.set_decision_embedding(a.id, v)
    team_store.set_decision_embedding(b.id, [-x for x in v])
    hits = team_store.nearest_decisions("rohit", v, k=1000)
    assert [r.session_id for r, _ in hits] == ["pos", "neg"]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5) and hits[1][1] == pytest.approx(-1.0, abs=1e-5)
    assert all(-1.0 <= s <= 1.0 for _, s in hits)


def test_embedding_model_and_tiny_values_roundtrip(pg_url, schema, team_store):
    _session(team_store, "tiny", "rohit")
    rec = team_store.upsert_decision(DecisionRecord("tiny", "rohit", "PaymentAPI", problem="tiny"))
    dim = config.EMBEDDING_DIM
    vec = [1e-30] * (dim - 1) + [1.0]
    team_store.set_decision_embedding(rec.id, vec, model="m\x00odel-ü")
    got = team_store.get_decision_embedding(rec.id)
    assert len(got) == dim and got[-1] == pytest.approx(1.0)
    with psycopg.connect(pg_url) as conn:
        model, at = conn.execute(_q(schema, "SELECT embedding_model, embedded_at FROM {s}.decisions WHERE id = %s"),
                                 [rec.id]).fetchone()
    assert model == "m\ufffdodel-ü" and at is not None


def test_dim_mismatch_query_after_reopen(pg_url, schema, team_store, monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_DIM", 8)
    with PgStore(pg_url, schema=schema) as s8:
        with pytest.raises(EmbeddingDimError, match="expected 8 dimensions, got 1024"):
            s8.nearest_decisions("rohit", [0.5] * 1024)
        assert s8.init()["embedding_dim"] == 8


# ------------------------------------------------------------------ NUL, unicode, Windows paths, long text
def test_nul_and_surrogates_everywhere(pg_url, schema, team_store):
    from team_memory.models import Event, EventType

    _session(team_store, "nul", "rohit")
    ev = team_store.add_event(Event(
        "nul", "rohit", "PaymentAPI", EventType.COMMAND,
        content="zebra\x00giraffe \ud800lone", tool="Ba\x00sh", command="echo \x00", file_path="src/\x00x.py",
        status="o\x00k", meta={"k\x00ey": ["v\x00al", {"n\x00": "\udfff"}]}))
    got = team_store.get_events("nul")[0]
    assert got.content == "zebra\ufffdgiraffe \ufffdlone"
    assert got.tool == "Ba\ufffdsh" and got.command == "echo \ufffd" and got.status == "o\ufffdk"
    assert got.file_path == "src/\ufffdx.py"
    assert got.meta == {"k\ufffdey": ["v\ufffdal", {"n\ufffd": "\ufffd"}]}
    assert ev.id == got.id
    # NUL in query arguments must not crash (Postgres rejects NUL in text parameters)
    assert {e.session_id for e, _ in team_store.search_events("rohit", ["giraffe\x00"])} == {"nul"}
    assert [e.session_id for e in team_store.query_events("rohit", file_path="\x00x.py")] == ["nul"]
    assert team_store.query_events("ro\x00hit") == []
    assert team_store.list_sessions("ro\x00hit") == []
    assert not team_store.can_view("ro\x00hit", "nul")
    assert team_store.get_session("n\x00ul") is None
    assert team_store.search_decisions("rohit", ["\x00"]) == []


def test_unicode_roundtrip_and_emoji_as_separator(team_store):
    from team_memory.models import Event, EventType

    text = "数据库 café naïve — deploy🚀rollback✅done Ελληνικά"
    _session(team_store, "uni", "rohit")
    team_store.add_event(Event("uni", "rohit", "PaymentAPI", EventType.PROMPT, text, meta={"ключ": "値"}))
    got = team_store.get_events("uni")[0]
    assert got.content == text and got.meta == {"ключ": "値"}
    assert {e.session_id for e, _ in team_store.search_events("priya", ["rollback"])} == {"uni"}
    assert {e.session_id for e, _ in team_store.search_events("priya", ["deploy", "done"])} == {"uni"}


def test_json_key_order_preserved(team_store):
    from team_memory.models import Event, EventType

    _session(team_store, "order", "rohit")
    meta = {"zeta": 1, "alpha": {"y": 2, "b": [3, {"q": 1, "a": 2}]}, "mid": None}
    team_store.add_event(Event("order", "rohit", "PaymentAPI", EventType.PROMPT, "x", meta=meta))
    got = team_store.get_events("order")[0].meta
    assert list(got) == ["zeta", "alpha", "mid"]
    assert list(got["alpha"]) == ["y", "b"] and list(got["alpha"]["b"][1]) == ["q", "a"]


def test_windows_paths_query_and_search(team_store):
    from team_memory.models import Event, EventType

    _session(team_store, "win", "rohit")
    team_store.add_event(Event("win", "rohit", "PaymentAPI", EventType.FILE_EDIT,
                               file_path=r"C:\Users\dev\repo\src\App\DB_pool.py"))
    for needle in ("src/app/db_pool.py", r"src\App\DB_pool.py", "SRC/APP/DB_POOL.PY", "db_pool.py"):
        assert [e.session_id for e in team_store.query_events("rohit", file_path=needle)] == ["win"], needle
    assert team_store.query_events("rohit", file_path="src/app/other.py") == []
    assert {e.session_id for e, _ in team_store.search_events("rohit", ["db_pool"])} == {"win"}
    assert {e.session_id for e, _ in team_store.search_events("rohit", ["App"])} == {"win"}


def test_sql_injection_shaped_inputs_are_inert(pg_url, schema, team_store):
    from team_memory.models import Event, EventType

    evil = "x'); DROP TABLE events; --"
    _session(team_store, "inj", "rohit")
    team_store.add_event(Event("inj", "rohit", "PaymentAPI", EventType.PROMPT, evil, command=evil))
    assert team_store.search_events("rohit", [evil, "%", "_", "\\"]) is not None
    assert team_store.query_events("rohit", project=evil) == []
    assert team_store.list_sessions(evil) == []
    assert team_store.search_decisions(evil, ["drop"]) == []
    assert team_store.get_events("inj")[0].content == evil
    assert _raw_count(pg_url, schema, "SELECT count(*) FROM {s}.events") == 1


def test_very_long_outputs(team_store):
    """A huge tool output must be stored like on SQLite (the store never truncates). Postgres caps a
    tsvector at 1 MB; a generated tsv column must not make the insert fail and lose the event."""
    from team_memory.models import Event, EventType

    _session(team_store, "long", "rohit")
    long_word = "a" * 5000  # > 2047 chars: PG drops it from the tsvector with a NOTICE only
    team_store.add_event(Event("long", "rohit", "PaymentAPI", EventType.PROMPT, f"{long_word} needle"))
    big = " ".join(f"tok{i}x" for i in range(300_000)) + " finalneedle"  # ~2.4 MB, ~300k distinct lexemes
    ev = team_store.add_event(Event("long", "rohit", "PaymentAPI", EventType.PROMPT, big))
    assert ev.seq == 2
    assert team_store.get_events("long")[1].content == big
    assert {e.session_id for e, _ in team_store.search_events("rohit", ["needle"])} == {"long"}


def test_long_decision_text_roundtrip(team_store):
    _session(team_store, "longdec", "rohit")
    problem = "timeout " * 50_000
    rec = team_store.upsert_decision(DecisionRecord("longdec", "rohit", "PaymentAPI", problem=problem))
    assert team_store.get_decision("longdec").problem == problem
    assert team_store.search_decisions("rohit", ["timeout"])[0][0].id == rec.id


def test_timestamps_microseconds_and_datetime_inputs(team_store):
    from datetime import datetime, timedelta, timezone

    from team_memory.models import Event, EventType

    ist = timezone(timedelta(hours=5, minutes=30))
    _session(team_store, "ts", "rohit", started_at="2026-12-20T10:00:00.123456Z")
    assert team_store.get_session("ts").started_at == "2026-12-20T10:00:00.123456+00:00"
    team_store.add_event(Event("ts", "rohit", "PaymentAPI", EventType.PROMPT, "x",
                               ts=datetime(2026, 12, 20, 15, 30, 0, 500, tzinfo=ist)))
    team_store.add_event(Event("ts", "rohit", "PaymentAPI", EventType.PROMPT, "y", ts="2026-12-20T10:00:00"))
    got = [e.ts for e in team_store.get_events("ts")]
    assert got == ["2026-12-20T10:00:00.000500+00:00", "2026-12-20T10:00:00+00:00"]
    assert len(team_store.query_events("rohit", since="2026-12-20T15:30:00.0005+05:30")) == 1


# ------------------------------------------------------------------ parity with SQLite on the dummy set
def test_dummy_set_round_trips_identically_to_sqlite(tmp_path, store):
    from team_memory.collector import load_dummy_sessions
    from team_memory.extractor import extract_all
    from team_memory.store import Store

    lite = Store(tmp_path / "parity.db")
    try:
        for s in (lite, store):
            load_dummy_sessions(s)
            extract_all(s)
        assert lite.all_session_ids() == store.all_session_ids()
        assert lite.stats() == store.stats()
        for sid in lite.all_session_ids():
            a, b = lite.get_session(sid), store.get_session(sid)
            assert a == b, sid
            ea = [{**e.__dict__, "id": None} for e in lite.get_events(sid)]
            eb = [{**e.__dict__, "id": None} for e in store.get_events(sid)]
            assert ea == eb, sid
            da, db = lite.get_decision(sid), store.get_decision(sid)
            assert (da is None) == (db is None), sid
            if da:
                assert {**da.to_dict(), "id": None} == {**db.to_dict(), "id": None}, sid
        for dev, _, _ in dummy_data.TEAM:
            assert {s.id for s in lite.list_sessions(dev)} == {s.id for s in store.list_sessions(dev)}, dev
            assert [d.session_id for d in lite.list_decisions(dev)] == [d.session_id for d in store.list_decisions(dev)]
    finally:
        lite.close()


# ------------------------------------------------------------------ unreachable / bad credentials / secrets
def test_unreachable_secret_not_in_traceback_or_context():
    import traceback

    for url in ("postgresql://u:secretpw@127.0.0.1:1/x",
                "postgresql://u@127.0.0.1:1/x?password=secretpw",
                "host=127.0.0.1 port=1 dbname=x user=u password=secretpw"):
        with pytest.raises(StoreUnavailable) as info:
            PgStore(url, connect_timeout=2)
        text = "".join(traceback.format_exception(info.value))
        assert "secretpw" not in text, url
        assert "secretpw" not in repr(info.value.__context__), url


def test_pooled_unreachable_raises_store_unavailable():
    started = time.time()
    with pytest.raises(StoreUnavailable):
        PgStore("postgresql://u:secretpw@127.0.0.1:1/x", pool=True, connect_timeout=2)
    assert time.time() - started < 10


def test_wrong_password_is_store_unavailable_without_password(pg_url):
    info = psycopg.conninfo.conninfo_to_dict(pg_url)
    bad = psycopg.conninfo.make_conninfo(pg_url, password="wrong-secret-xyz")
    with pytest.raises(StoreUnavailable) as exc:
        PgStore(bad, schema=_new_schema(), connect_timeout=3)
    assert "wrong-secret-xyz" not in str(exc.value)
    assert info["password"] not in str(exc.value)
    assert "team-memory db-up" in str(exc.value)


def test_closed_store_refuses_work(store):
    store.add_developer("rohit")
    store.close()
    with pytest.raises(StoreUnavailable):
        store.team_size()
    with pytest.raises(StoreUnavailable):
        store.add_developer("sunil")
    store.close()  # idempotent


def test_open_store_routes_pg_url_to_pgstore(pg_url, schema, monkeypatch):
    from team_memory.store import open_store

    monkeypatch.setattr(config, "PG_SCHEMA", schema)
    with open_store(pg_url) as s:
        assert isinstance(s, PgStore) and s.schema == schema
    with open_store(pg_url.replace("postgresql://", "POSTGRES://", 1)) as s:
        assert isinstance(s, PgStore)
