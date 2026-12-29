"""Postgres backend parity eval (PLAN.md §9.12).

Setup: a SQLite temp store and a PgStore on ``TEAM_MEMORY_TEST_PG_URL`` in a fresh schema
``tm_eval_<uuid8>`` (helper schemas ``tm_eval_<uuid8>_<suffix>`` for the concurrency, migration and
insert-rate workloads). Both stores get ``load_dummy_sessions`` + ``extract_all``; every decision
gets ``set_decision_embedding(id, dummy_data.synthetic_embedding(rec.search_text()))``.

Ground truth comes from ``dummy_data`` only, never from either store:
    visible(dev, s)  <=>  s.developer == dev  or  (s.share == "team" and dev in members(s.project))
    members(p)        =   PROJECTS[p]  U  {owners of dummy sessions in p}   (collector auto-adds owners)

Golden questions come only from ``evals/golden.py`` (via ``eval_search.evaluate``).

Fail, never skip: Postgres unreachable -> ``StoreUnavailable`` propagates out of ``run()`` and
``run_evals`` counts the crash as a failing eval. psycopg missing -> ImportError, same result.
Every schema this eval creates is dropped in ``finally``.
"""

from __future__ import annotations

import os
import random
import statistics
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

from team_memory import config, dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.models import Event, EventType, Session
from team_memory.store import Store, StoreUnavailable, TeamFullError

from evals import eval_search
from evals.eval_store import WORDS

DEFAULT_PG_URL = "postgresql://team_memory:team_memory_dev@localhost:5433/team_memory_test"

_SEARCH_KEYS = ("recall@3", "mrr", "intent_acc", "fact_recall", "verification_honesty")

THRESHOLDS = {
    "visibility_parity": ("==", 1.0),
    "decision_parity": ("==", 1.0),
    "event_parity": ("==", 1.0),
    "privacy_leaks": ("==", 0),
    "fts_overlap": (">=", 0.9),
    # same thresholds as eval_search (§7), read from it so they can never drift apart
    **{f"search_{k}": eval_search.THRESHOLDS[k] for k in _SEARCH_KEYS},
    # eval_search's own leak check (forbidden sessions, must_not_contain, planted secrets) on PG
    "search_privacy_leaks": eval_search.THRESHOLDS["privacy_leaks"],
    "answer_agreement": (">=", 0.9),
    "pg_ask_p95_ms": ("<=", 200.0),          # tightened from the contract's 300 (orchestrator-approved)
    "pg_search_p95_ms": ("<=", 50.0),         # 31-session dummy store (contract definition)
    # same query mix on eval_store's 3000-event workload, same 50 ms bar as eval_store's SQLite gate
    "pg_search_p95_ms_3k_events": ("<=", 50.0),
    "pg_insert_events_per_s": (">=", 150.0),  # median of 3 batches of 1000 events
    "team_cap_enforced_concurrent": ("==", 1.0),
    "seq_unique_concurrent": ("==", 1.0),
    "vector_visibility_leaks": ("==", 0),
    "vector_self_recall": ("==", 1.0),
    "vector_count_ok": ("==", 1.0),
    "vector_parity": (">=", 0.95),
    "delete_cascade_ok": ("==", 1.0),
    "migration_idempotent": ("==", 1.0),
}

CAP_TRIALS = 25
SEQ_THREADS, SEQ_PER_THREAD = 8, 50
VECTOR_K = 5
N_EXTRA_DECISIONS = 300   # private decisions owned by others: a selective visibility filter for HNSW
INSERT_BATCHES = 3
SIM_TOL = 1e-4
N_DELETE = 5
MAX_FAILURES_PER_METRIC = 15


def pg_url() -> str:
    return os.environ.get("TEAM_MEMORY_TEST_PG_URL") or DEFAULT_PG_URL


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=20)[18]


class _Failures:
    """Failure list with a per-metric cap so one broken metric cannot drown the others."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self._count: dict[str, int] = defaultdict(int)

    def add(self, metric: str, msg: str) -> None:
        self._count[metric] += 1
        if self._count[metric] <= MAX_FAILURES_PER_METRIC:
            self.items.append(f"{metric}: {msg}")
        elif self._count[metric] == MAX_FAILURES_PER_METRIC + 1:
            self.items.append(f"{metric}: ... more failures suppressed")


# ---------------------------------------------------------------------------------- ground truth
def ground_truth() -> tuple[dict[str, dict], dict[str, set[str]]]:
    """(session info by id, visible session ids by developer), from dummy_data only."""
    sessions = {s.session_id: {"developer": s.developer, "project": s.project, "share": s.share}
                for s in dummy_data.build_sessions()}
    members: dict[str, set[str]] = {p: set(devs) for p, devs in dummy_data.PROJECTS.items()}
    for info in sessions.values():
        members.setdefault(info["project"], set()).add(info["developer"])
    visible: dict[str, set[str]] = {}
    for dev, _, _ in dummy_data.TEAM:
        visible[dev] = {sid for sid, s in sessions.items()
                        if s["developer"] == dev or (s["share"] == "team" and dev in members[s["project"]])}
    return sessions, visible


def _seed(store) -> None:
    load_dummy_sessions(store)
    extract_all(store)


def _embed_all(store, session_ids: list[str]) -> dict[str, list[float]]:
    """Embed every decision; returns the query vector per session id."""
    vectors: dict[str, list[float]] = {}
    for sid in session_ids:
        rec = store.get_decision(sid)
        if rec is None:
            continue
        vec = dummy_data.synthetic_embedding(rec.search_text())
        store.set_decision_embedding(rec.id, vec, model="synthetic")
        vectors[sid] = vec
    return vectors


def _add_private_decisions(stores, base_texts: dict[str, str], visible: dict[str, set[str]],
                           n: int = N_EXTRA_DECISIONS) -> dict[str, list[float]]:
    """Add `n` private, embedded decisions to every store (identical on all backends).

    Each one is a near-duplicate of a real decision (its search text + 3 eval_store WORDS + a unique
    token), owned round-robin by the team, share="private". For any requester ~95% of them are
    invisible yet sit right next to the real vectors, so a post-filtered HNSW scan would drop visible
    rows (vector_count_ok / self_recall) and a missing filter would leak (vector_visibility_leaks).
    Ground truth `visible` is extended in place: only the owner sees each one.
    """
    from team_memory.models import DecisionRecord

    rng = random.Random(11)
    devs = [d for d, _, _ in dummy_data.TEAM]
    dev_project = {}
    for p, members in dummy_data.PROJECTS.items():
        for d in members:
            dev_project.setdefault(d, p)
    bases = sorted(base_texts)
    to_iso = dummy_data.REF_NOW.isoformat()
    created = to_iso
    vectors: dict[str, list[float]] = {}
    for i in range(n):
        owner = devs[i % len(devs)]
        project = dev_project[owner]
        base = base_texts[bases[i % len(bases)]]
        extra = " ".join(rng.choice(WORDS) for _ in range(3))
        sid = f"eval-private-{i:03d}"
        problem = f"{base.splitlines()[0] if base else 'problem'} ({extra}) variant{i:03d}"
        rec_text = None
        for store in stores:
            store.upsert_session(Session(sid, owner, project, started_at=to_iso, share="private",
                                         title=f"private variant {i}"))
            rec = store.upsert_decision(DecisionRecord(
                session_id=sid, developer_id=owner, project=project, problem=problem,
                solution=f"{base}\n{extra}", tags=extra.split(), created_at=created))
            rec_text = rec.search_text()
            store.set_decision_embedding(rec.id, dummy_data.synthetic_embedding(rec_text), model="synthetic")
        vectors[sid] = dummy_data.synthetic_embedding(rec_text)
        visible[owner].add(sid)
    return vectors


def _drop_schemas(url: str, schemas: list[str]) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
        for schema in schemas:
            conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


# ---------------------------------------------------------------------------------- parity metrics
def _visibility_parity(pg, sq, sessions, visible, fails: _Failures, info: dict) -> float:
    total = ok = 0
    devs = [d for d, _, _ in dummy_data.TEAM]
    pairs_visible = sum(len(visible[d] & set(sessions)) for d in devs)
    info["visibility_checks_can_view"] = len(devs) * len(sessions)
    info["visibility_truth_visible_pairs"] = pairs_visible
    info["visibility_truth_hidden_pairs"] = len(devs) * len(sessions) - pairs_visible
    for dev in devs:
        gt = visible[dev]
        for sid in sessions:
            total += 1
            p, s, t = pg.can_view(dev, sid), sq.can_view(dev, sid), sid in gt
            if p == s == t:
                ok += 1
            else:
                fails.add("visibility_parity", f"can_view({dev}, {sid}): pg={p} sqlite={s} truth={t}")

        # list_sessions: equal on both backends and equal to ground truth
        total += 1
        lp = {x.id for x in pg.list_sessions(dev)}
        ls = {x.id for x in sq.list_sessions(dev)}
        if lp == ls == gt:
            ok += 1
        else:
            fails.add("visibility_parity", f"list_sessions({dev}): pg-truth={sorted(lp - gt)} "
                      f"truth-pg={sorted(gt - lp)} pg^sqlite={sorted(lp ^ ls)}")

        # list_decisions: equal on both and exactly the truth-visible sessions that have a decision
        total += 1
        dp = {r.session_id for r in pg.list_decisions(dev)}
        ds = {r.session_id for r in sq.list_decisions(dev)}
        dgt = {sid for sid in gt if sq.get_decision(sid) is not None}
        if dp == ds == dgt:
            ok += 1
        else:
            fails.add("visibility_parity", f"list_decisions({dev}): pg-truth={sorted(dp - dgt)} "
                      f"truth-pg={sorted(dgt - dp)} pg^sqlite={sorted(dp ^ ds)}")

        # query_events: (session_id, seq) sets equal on both and equal to the truth-visible events
        total += 1
        ep = {(e.session_id, e.seq) for e in pg.query_events(dev, limit=100000)}
        es = {(e.session_id, e.seq) for e in sq.query_events(dev, limit=100000)}
        egt = {(sid, e.seq) for sid in gt for e in sq.get_events(sid)}
        if ep == es == egt:
            ok += 1
        else:
            fails.add("visibility_parity", f"query_events({dev}): pg-truth={len(ep - egt)} "
                      f"truth-pg={len(egt - ep)} pg^sqlite={len(ep ^ es)}")
    return ok / total if total else 0.0


def _decision_event_parity(pg, sq, sessions, fails: _Failures, info: dict) -> tuple[float, float]:
    dec_ok = ev_ok = 0
    with_decision = 0
    n_events = 0
    for sid in sessions:
        a, b = pg.get_decision(sid), sq.get_decision(sid)
        with_decision += b is not None
        n_events += len(sq.get_events(sid))
        da = None if a is None else {k: v for k, v in a.to_dict().items() if k != "id"}
        db = None if b is None else {k: v for k, v in b.to_dict().items() if k != "id"}
        if da == db:
            dec_ok += 1
        else:
            diff = ([k for k in da if da.get(k) != db.get(k)] if da and db else f"pg={a is not None} sqlite={b is not None}")
            fails.add("decision_parity", f"{sid}: differs in {diff}")

        ea = [{k: v for k, v in e.to_dict().items() if k != "id"} for e in pg.get_events(sid)]
        eb = [{k: v for k, v in e.to_dict().items() if k != "id"} for e in sq.get_events(sid)]
        if ea == eb and ea:
            ev_ok += 1
        else:
            if not ea and not eb:
                fails.add("event_parity", f"{sid}: no events on either backend")
            elif len(ea) != len(eb):
                fails.add("event_parity", f"{sid}: pg has {len(ea)} events, sqlite {len(eb)}")
            else:
                i = next(i for i, (x, y) in enumerate(zip(ea, eb)) if x != y)
                keys = [k for k in ea[i] if ea[i][k] != eb[i].get(k)]
                fails.add("event_parity", f"{sid} seq {ea[i].get('seq')}: differs in {keys}")
    n = len(sessions)
    info["decision_parity_sessions"] = n
    info["decision_parity_with_decision"] = with_decision
    info["event_parity_sessions"] = n
    info["event_parity_events"] = n_events
    if not n or not with_decision:  # "None == None" everywhere would be a vacuous pass
        fails.add("decision_parity", "no decisions extracted on SQLite: parity would be vacuous")
        return 0.0, ev_ok / n if n else 0.0
    return dec_ok / n, ev_ok / n


def _fts(pg, sq, sessions, visible, fails: _Failures, info: dict) -> tuple[float, int, float]:
    """(fts_overlap, privacy leaks in PG search_*, pg_search_p95_ms)."""
    jaccards: list[float] = []
    nonempty: list[float] = []
    hidden_matches = 0  # (dev, matching session) pairs the dev must not see: leak opportunities
    leaks = 0
    latencies: list[float] = []
    for dev, _, _ in dummy_data.TEAM:
        gt = visible[dev]
        for word in WORDS:
            for kind in ("search_decisions", "search_events"):
                hp = getattr(pg, kind)(dev, [word], limit=1000)
                hs = getattr(sq, kind)(dev, [word], limit=1000)
                sp = {(x.session_id) for x, _ in hp}
                ss = {(x.session_id) for x, _ in hs}
                j = 1.0 if not sp and not ss else len(sp & ss) / len(sp | ss)
                jaccards.append(j)
                if sp or ss:
                    nonempty.append(j)
                if sp != ss:
                    fails.add("fts_overlap", f"{kind}({dev}, {word!r}): pg-only={sorted(sp - ss)[:4]} "
                              f"sqlite-only={sorted(ss - sp)[:4]}")
                for x, _ in hp:
                    if x.session_id not in gt:
                        leaks += 1
                        fails.add("privacy_leaks", f"PG {kind}({dev}, {word!r}) returned {x.session_id}")
            started = time.perf_counter()
            pg.search_events(dev, [word], limit=50)
            latencies.append((time.perf_counter() - started) * 1000)
    # leak opportunity: does each word match sessions the requester must NOT see? (corpus-wide,
    # via the owner as requester, who always sees their own sessions)
    owners = {sid: s["developer"] for sid, s in sessions.items()}
    for word in WORDS:
        matched = {x.session_id for owner in set(owners.values())
                   for x, _ in sq.search_events(owner, [word], limit=1000) if owners.get(x.session_id) == owner}
        for dev, _, _ in dummy_data.TEAM:
            hidden_matches += len(matched - visible[dev])
    info["fts_queries"] = len(jaccards)
    info["fts_nonempty_queries"] = len(nonempty)
    info["fts_overlap_nonempty_only"] = round(sum(nonempty) / len(nonempty), 4) if nonempty else 0.0
    info["fts_hidden_match_opportunities"] = hidden_matches
    if not nonempty:  # every query empty on both backends: overlap 1.0 would be vacuous
        fails.add("fts_overlap", "every query returned nothing on both backends")
        return 0.0, leaks, _p95(latencies)
    return sum(jaccards) / len(jaccards), leaks, _p95(latencies)


def _vectors(pg, sq, vectors, visible, fails: _Failures) -> dict:
    """vector_visibility_leaks / self_recall / count_ok / parity over 20 devs x every decision."""
    leaks = 0
    self_total = self_ok = 0
    count_total = count_ok = 0
    parity_total = parity_ok = 0
    hidden_targets = 0     # queries whose own target is invisible to the requester (leak bait)
    count_below_k = 0      # queries where fewer than k decisions are visible
    embedded = set(vectors)
    selectivity: list[float] = []
    for dev, _, _ in dummy_data.TEAM:
        gt = visible[dev]
        n_visible = len(embedded & gt)
        selectivity.append(n_visible / len(embedded) if embedded else 0.0)
        count_below_k += len(vectors) if n_visible < VECTOR_K else 0
        hidden_targets += len(embedded - gt)
        for target, vec in vectors.items():
            rp = pg.nearest_decisions(dev, vec, k=VECTOR_K, exact=False)
            rs = sq.nearest_decisions(dev, vec, k=VECTOR_K)
            ids_p = [r.session_id for r, _ in rp]
            ids_s = [r.session_id for r, _ in rs]
            for sid in ids_p:
                if sid not in gt:
                    leaks += 1
                    fails.add("vector_visibility_leaks", f"nearest({dev}, vec[{target}]) returned {sid}")
            if target in gt:
                self_total += 1
                if ids_p and ids_p[0] == target:
                    self_ok += 1
                else:
                    fails.add("vector_self_recall", f"nearest({dev}, vec[{target}]) top={ids_p[:2]}")
            count_total += 1
            if len(rp) == min(VECTOR_K, n_visible):
                count_ok += 1
            else:
                fails.add("vector_count_ok", f"nearest({dev}, vec[{target}]) len={len(rp)} "
                          f"expected={min(VECTOR_K, n_visible)}")
            parity_total += 1
            sims_close = len(rp) == len(rs) and all(abs(a - b) <= SIM_TOL for (_, a), (_, b) in zip(rp, rs))
            if ids_p == ids_s and sims_close:
                parity_ok += 1
            else:
                fails.add("vector_parity", f"nearest({dev}, vec[{target}]) pg={ids_p} sqlite={ids_s} "
                          f"sims_close={sims_close}")
    return {
        "vector_visibility_leaks": leaks,
        "vector_self_recall": self_ok / self_total if self_total else 0.0,
        "vector_count_ok": count_ok / count_total if count_total else 0.0,
        "vector_parity": parity_ok / parity_total if parity_total else 0.0,
        "vector_queries": count_total,
        "vector_self_recall_pairs": self_total,
        "vector_hidden_target_queries": hidden_targets,
        "vector_queries_fewer_than_k_visible": count_below_k,
        "vector_parity_queries": parity_total,
        "vector_corpus_embedded": len(embedded),
        "vector_mean_visible_fraction": round(statistics.fmean(selectivity), 4) if selectivity else 0.0,
    }


def _search(pg, sq, visible, fails: _Failures) -> dict:
    # PG first so pg_ask_p95_ms includes cold caches (module-level caches would be warm otherwise)
    pg_answers: dict[str, list[str]] = {}
    sq_answers: dict[str, list[str]] = {}
    pg_res = eval_search.evaluate(pg, answers=pg_answers)
    sq_res = eval_search.evaluate(sq, answers=sq_answers)
    for f in pg_res.pop("failures", []):
        fails.add("search(pg)", f)
    sq_res.pop("failures", None)

    gold = {g["id"]: g for g in eval_search.GOLDEN}
    agree = agree_nonempty = 0
    leaks = 0
    for gid, g in gold.items():
        a, b = pg_answers.get(gid, []), sq_answers.get(gid, [])
        if a[:3] == b[:3]:
            agree += 1
            agree_nonempty += bool(a)
        else:
            fails.add("answer_agreement", f"{gid}: pg={a[:3]} sqlite={b[:3]}")
        for sid in a:
            if sid not in visible.get(g["requester"], set()):
                leaks += 1
                fails.add("privacy_leaks", f"PG ask({g['requester']}, {gid}) cited invisible {sid}")
    out = {f"search_{k}": pg_res[k] for k in _SEARCH_KEYS}
    out["search_privacy_leaks"] = pg_res["privacy_leaks"]
    out["answer_agreement"] = agree / len(gold) if gold else 0.0
    out["answer_agreement_entries"] = len(gold)
    out["answer_agreement_nonempty_agreements"] = agree_nonempty
    out["pg_ask_p95_ms"] = pg_res["p95_latency_ms"]
    out["sqlite_ask_p95_ms"] = sq_res["p95_latency_ms"]
    out["_ask_leaks"] = leaks
    return out


# ---------------------------------------------------------------------------------- PG-only metrics
def _delete_cascade(pg, url: str, schema: str, vectors, fails: _Failures) -> float:
    import psycopg
    from psycopg import sql

    candidates = sorted(sid for sid in vectors if pg.get_events(sid))
    if len(candidates) < N_DELETE:
        fails.add("delete_cascade_ok", f"only {len(candidates)} sessions with decision+events to delete")
        return 0.0
    step = len(candidates) // N_DELETE
    targets = [candidates[i * step] for i in range(N_DELETE)]
    ok = 0
    for sid in targets:
        sess = pg.get_session(sid)
        rec = pg.get_decision(sid)
        owner = sess.developer_id
        before = pg.index_counts()
        n_events = len(pg.get_events(sid))
        terms = [w for w in rec.problem.split() if len(w) > 3][:6] or [rec.problem]
        pg.delete_session(sid, owner)
        problems: list[str] = []
        if pg.get_session(sid) is not None:
            problems.append("session row remains")
        if pg.get_events(sid):
            problems.append("events remain")
        if pg.get_decision(sid) is not None:
            problems.append("decision remains")
        if pg.get_decision_embedding(rec.id) is not None:
            problems.append("embedding remains")
        if pg.last_event(sid) is not None:
            problems.append("last_event still returns an event")
        with psycopg.connect(url, autocommit=True, connect_timeout=5) as raw:
            for table in ("events", "decisions"):
                n = raw.execute(sql.SQL("SELECT count(*) FROM {}.{} WHERE session_id = %s AND tsv IS NOT NULL")
                                .format(sql.Identifier(schema), sql.Identifier(table)), (sid,)).fetchone()[0]
                if n:
                    problems.append(f"{n} {table} tsv rows remain")
        if any(r.session_id == sid for r, _ in pg.nearest_decisions(owner, vectors[sid], k=50, exact=True)):
            problems.append("nearest_decisions(exact) still returns it")
        if any(r.session_id == sid for r, _ in pg.nearest_decisions(owner, vectors[sid], k=50)):
            problems.append("nearest_decisions(hnsw) still returns it")
        if any(r.session_id == sid for r, _ in pg.search_decisions(owner, terms, limit=1000)):
            problems.append("search_decisions still returns it")
        if any(e.session_id == sid for e, _ in pg.search_events(owner, terms, limit=1000)):
            problems.append("search_events still returns it")
        after = pg.index_counts()
        if after["events"] != before["events"] - n_events or after["decisions"] != before["decisions"] - 1:
            problems.append(f"index_counts {before} -> {after} (expected -{n_events} events, -1 decision)")
        if problems:
            fails.add("delete_cascade_ok", f"{sid}: {'; '.join(problems)}")
        else:
            ok += 1
    return ok / N_DELETE


def _team_cap_concurrent(PgStore, url: str, schema: str, fails: _Failures) -> float:
    seated, racers = dummy_data.TEAM[:16], dummy_data.TEAM[16:] + [dummy_data.EXTRA_DEVELOPER]
    admin = PgStore(url, schema=schema)
    handles = [PgStore(url, schema=schema) for _ in racers]
    ok_trials = 0
    try:
        for dev, name, role in seated:
            admin.add_developer(dev, name, role)
        for trial in range(CAP_TRIALS):
            barrier = threading.Barrier(len(racers))
            results: list[tuple[str, str]] = [("", "")] * len(racers)

            def race(i: int) -> None:
                dev, name, role = racers[i]
                try:
                    barrier.wait(timeout=10)
                    handles[i].add_developer(dev, name, role)
                    results[i] = (dev, "ok")
                except TeamFullError:
                    results[i] = (dev, "full")
                except Exception as exc:  # noqa: BLE001 - any other error fails the trial
                    results[i] = (dev, f"error {type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=race, args=(i,)) for i in range(len(racers))]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            winners = [d for d, r in results if r == "ok"]
            fulls = [d for d, r in results if r == "full"]
            size = admin.team_size()
            if len(winners) == 4 and len(fulls) == 1 and size == config.MAX_TEAM_SIZE:
                ok_trials += 1
            else:
                fails.add("team_cap_enforced_concurrent",
                          f"trial {trial}: size={size} results={results}")
            for dev in winners:
                admin.remove_developer(dev)
            if admin.team_size() != len(seated):
                fails.add("team_cap_enforced_concurrent", f"trial {trial}: cleanup left {admin.team_size()} members")
                break
    finally:
        for h in handles:
            h.close()
        admin.close()
    return ok_trials / CAP_TRIALS


def _seq_concurrent(PgStore, url: str, schema: str, fails: _Failures) -> float:
    admin = PgStore(url, schema=schema)
    handles = [PgStore(url, schema=schema) for _ in range(SEQ_THREADS)]
    try:
        admin.add_developer("rohit", "Rohit", "backend")
        sid = "eval-seq-race"
        admin.upsert_session(Session(sid, "rohit", "PaymentAPI", share="private"))
        barrier = threading.Barrier(SEQ_THREADS)
        errors: list[str] = []
        lock = threading.Lock()

        def writer(i: int) -> None:
            try:
                barrier.wait(timeout=10)
            except threading.BrokenBarrierError as exc:
                with lock:
                    errors.append(f"barrier: {exc}")
                return
            for j in range(SEQ_PER_THREAD):
                try:
                    handles[i].add_event(Event(sid, "rohit", "PaymentAPI", EventType.ALL[0], f"t{i} e{j}"))
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        errors.append(f"thread {i} event {j}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(SEQ_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        seqs = sorted(e.seq for e in admin.get_events(sid))
        expected = list(range(1, SEQ_THREADS * SEQ_PER_THREAD + 1))
        if errors:
            for e in errors[:5]:
                fails.add("seq_unique_concurrent", e)
        if seqs != expected:
            fails.add("seq_unique_concurrent", f"{len(seqs)} events, seqs != 1..{len(expected)} "
                      f"(dupes={len(seqs) - len(set(seqs))})")
        return 1.0 if not errors and seqs == expected else 0.0
    finally:
        for h in handles:
            h.close()
        admin.close()


def _migration_idempotent(PgStore, url: str, schema_a: str, schema_b: str, fails: _Failures) -> float:
    ok = True
    # init() x2 on an existing schema
    try:
        with PgStore(url, schema=schema_a) as st:
            first = st.info
            again = [st.init(), st.init()]
            versions = {first["schema_version"]} | {r["schema_version"] for r in again}
            if len(versions) != 1 or any(r != first for r in again):
                ok = False
                fails.add("migration_idempotent", f"init() results differ: {first} vs {again}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        fails.add("migration_idempotent", f"init() x2: {type(exc).__name__}: {exc}")

    # 4 concurrent first-time init() on a brand-new schema
    barrier = threading.Barrier(4)
    infos: list[dict | None] = [None] * 4
    errors: list[str] = []

    def opener(i: int) -> None:
        try:
            barrier.wait(timeout=10)
            st = PgStore(url, schema=schema_b)
            infos[i] = st.info
            st.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"opener {i}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=opener, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    if errors:
        ok = False
        for e in errors:
            fails.add("migration_idempotent", e)
    versions = {i["schema_version"] for i in infos if i}
    if len(versions) != 1 or None in infos:
        ok = False
        fails.add("migration_idempotent", f"concurrent init infos: {infos}")
    else:
        with PgStore(url, schema=schema_b) as st:
            if st.info["schema_version"] not in versions or st.team_size() != 0:
                ok = False
                fails.add("migration_idempotent", f"reopen after concurrent init: {st.info}")
    return 1.0 if ok else 0.0


def _insert_rate(PgStore, url: str, schema: str, batch_rates: list[float]) -> tuple[float, float]:
    """eval_store's workload (150 sessions x 20 events) on PG: (events/s, search p95 on 3000 events)."""
    rng = random.Random(7)
    with PgStore(url, schema=schema) as store:
        for dev, name, role in dummy_data.TEAM:
            store.add_developer(dev, name, role)
        dev_project = {d: p for p, members in dummy_data.PROJECTS.items() for d in members}
        sessions = []
        for i in range(150):
            dev = rng.choice(list(dev_project))
            share = rng.choice(["team", "team", "private"])
            store.upsert_session(Session(f"s{i}", dev, dev_project[dev], share=share))
            sessions.append((f"s{i}", dev, dev_project[dev]))
        # 3 batches of 50 sessions x 20 events; the median batch rate absorbs one transient stall
        per_batch = len(sessions) // INSERT_BATCHES
        rates: list[float] = []
        for b in range(INSERT_BATCHES):
            t0 = time.perf_counter()
            n = 0
            for sid, dev, proj in sessions[b * per_batch:(b + 1) * per_batch]:
                for _ in range(20):
                    text = " ".join(rng.choice(WORDS) for _ in range(8))
                    store.add_event(Event(sid, dev, proj, rng.choice(EventType.ALL[:6]), text))
                    n += 1
            rates.append(n / (time.perf_counter() - t0))
        rate = statistics.median(rates)
        batch_rates[:] = [round(r, 1) for r in rates]
        lat = []
        for dev, _, _ in dummy_data.TEAM:
            for word in rng.sample(WORDS, 6):
                t = time.perf_counter()
                store.search_events(dev, [word], limit=50)
                lat.append((time.perf_counter() - t) * 1000)
    return rate, _p95(lat)


# ---------------------------------------------------------------------------------- run
def run() -> dict:
    try:
        from team_memory.store_pg import PgStore
    except ImportError as exc:  # psycopg missing: fail loudly, never skip
        raise StoreUnavailable("PostgreSQL backend requires: pip install -e .[pg]") from exc

    url = pg_url()
    base = f"tm_eval_{uuid.uuid4().hex[:8]}"
    schemas = {k: f"{base}{suffix}" for k, suffix in
               (("main", ""), ("cap", "_cap"), ("seq", "_seq"), ("mig_a", "_mig_a"),
                ("mig_b", "_mig_b"), ("ins", "_ins"))}
    fails = _Failures()
    metrics: dict = {}
    sessions, visible = ground_truth()

    # Unreachable Postgres raises StoreUnavailable here (password scrubbed by PgStore): eval fails.
    pg = PgStore(url, schema=schemas["main"])
    created = list(schemas.values())
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sq = Store(Path(tmp) / "parity.db")
            try:
                t0 = time.perf_counter()
                _seed(pg)
                metrics["pg_seed_s"] = round(time.perf_counter() - t0, 2)
                _seed(sq)

                stored_pg, stored_sq = set(pg.all_session_ids()), set(sq.all_session_ids())
                if stored_pg != set(sessions) or stored_sq != set(sessions):
                    fails.add("visibility_parity", f"stored sessions != dummy sessions: "
                              f"pg missing {sorted(set(sessions) - stored_pg)}, "
                              f"sqlite missing {sorted(set(sessions) - stored_sq)}")

                order = sorted(sessions)
                vectors = _embed_all(pg, order)
                vectors_sq = _embed_all(sq, order)
                if set(vectors) != set(vectors_sq):
                    fails.add("vector_parity", "backends embedded different decision sets")

                info: dict = {}  # denominators, so a 1.000 can be checked for vacuity in the report
                metrics["visibility_parity"] = _visibility_parity(pg, sq, sessions, visible, fails, info)
                metrics["decision_parity"], metrics["event_parity"] = _decision_event_parity(
                    pg, sq, order, fails, info)
                fts_overlap, fts_leaks, search_p95 = _fts(pg, sq, sessions, visible, fails, info)
                metrics.update(info)
                metrics["fts_overlap"] = fts_overlap
                metrics["pg_search_p95_ms"] = round(search_p95, 2)
                search = _search(pg, sq, visible, fails)
                metrics["privacy_leaks"] = fts_leaks + search.pop("_ask_leaks")
                metrics.update(search)
                # after FTS/search/visibility parity (which use the pure dummy corpus): add the
                # private near-duplicate decisions, then run the vector metrics over everything
                base_texts = {sid: sq.get_decision(sid).search_text() for sid in vectors}
                extra = _add_private_decisions([pg, sq], base_texts, visible)
                metrics["vector_extra_private_decisions"] = len(extra)
                metrics.update(_vectors(pg, sq, {**vectors, **extra}, visible, fails))
                metrics["delete_cascade_ok"] = _delete_cascade(pg, url, schemas["main"], vectors, fails)
                metrics["sessions"] = len(sessions)
                metrics["decisions_embedded"] = len(vectors)
            finally:
                sq.close()

        metrics["team_cap_enforced_concurrent"] = _team_cap_concurrent(PgStore, url, schemas["cap"], fails)
        metrics["seq_unique_concurrent"] = _seq_concurrent(PgStore, url, schemas["seq"], fails)
        metrics["migration_idempotent"] = _migration_idempotent(PgStore, url, schemas["mig_a"],
                                                                schemas["mig_b"], fails)
        batch_rates: list[float] = []
        rate, p95_3k = _insert_rate(PgStore, url, schemas["ins"], batch_rates)
        metrics["pg_insert_events_per_s"] = round(rate, 1)
        metrics["pg_insert_batch_rates"] = batch_rates
        metrics["pg_search_p95_ms_3k_events"] = round(p95_3k, 2)
        metrics["pg_ask_p95_ms"] = round(metrics["pg_ask_p95_ms"], 2)
    finally:
        pg.close()
        _drop_schemas(url, created)

    metrics["failures"] = fails.items
    return metrics
