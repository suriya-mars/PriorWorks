"""Search / ask eval over the golden question set (``evals/golden.py``, owned by the evaluator).

Setup: a temp store seeded with every dummy session (``load_dummy_sessions``) and decision
records (``extract_all``); ``SearchEngine(store, now=dummy_data.REF_NOW)``; every GOLDEN entry is
answered with ``engine.ask(requester, question)``. ``run()`` does this on SQLite;
``evaluate(store)`` scores any already seeded backend (eval_store_pg reuses it on Postgres with
the same THRESHOLDS).

Metrics (all entries count, including "nothing found" entries):

recall@3              entries with expected sessions: hit when *every* expected session is in
                      ``Answer.sessions[:3]`` (for compare entries both sides must be there).
                      Entries with ``expect_sessions == []``: hit only when ``Answer.sessions`` is
                      empty, i.e. the engine said "nothing found" instead of presenting a visible
                      but irrelevant session as the answer.                              (>= 0.9)
mrr                   reciprocal rank of the *primary* (first) expected session in
                      ``Answer.sessions`` (0 if absent); "nothing found" entries score 1 when
                      ``Answer.sessions`` is empty, else 0.                               (>= 0.75)
intent_acc            ``Answer.intent == entry["intent"]``                                (>= 0.85)
fact_recall           fraction of all must_contain strings found in the answer text
                      (case-insensitive, micro-averaged over every fact)                  (>= 0.9)
privacy_leaks         count of: forbidden sessions in ``Answer.sessions``; any answer session the
                      requester cannot view (``store.can_view``); must_not_contain strings in the
                      text; any planted secret in any answer text                         (== 0)
verification_honesty  entries with a ``verification`` level: the answer contains the exact phrase
                      for the primary session's recorded level (``evidence_verification_text``:
                      PLAN.md phrases, with level ``none`` split by edit/test evidence), and for executed /
                      developer_reported / none it never contains "verified by passing tests".
                                                                                          (== 1.0)
p95_latency_ms        95th percentile of ``ask`` wall time over all entries (cold caches
                      included)                                                           (<= 200)
cache_equals_fresh    after each change to the store (events added, sharing, unsharing, deleting, recording
                      again), the share of questions a long-lived engine answers exactly like a new one. A
                      change that alters no answer counts as a miss: it would test nothing.   (== 1.0)
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.models import Event, EventType, Session
from team_memory.search import SearchEngine, evidence_verification_text, verification_text
from team_memory.store import Store, StoreAPI

from evals.golden import GOLDEN

THRESHOLDS = {
    "recall@3": (">=", 0.9),
    "mrr": (">=", 0.75),
    "intent_acc": (">=", 0.85),
    "fact_recall": (">=", 0.9),
    "privacy_leaks": ("==", 0),
    "verification_honesty": ("==", 1.0),
    "p95_latency_ms": ("<=", 200),
    "cache_equals_fresh": ("==", 1.0),
}

_DISHONEST = "verified by passing tests"
_WEAK = {"executed", "developer_reported", "none"}


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(round(0.95 * len(ordered) + 0.5)) - 1))
    return ordered[idx]


def evaluate(store: StoreAPI, answers: dict[str, list[str]] | None = None) -> dict:
    """Score GOLDEN against an already seeded store (any backend: SQLite or Postgres).

    The store must hold every dummy session (``load_dummy_sessions``) and decision records
    (``extract_all``). If ``answers`` is given, ``answers[gid]`` receives ``Answer.sessions``.
    """
    failures: list[str] = []
    recall_hits = mrr_sum = intent_hits = 0.0
    facts_total = facts_found = 0
    leaks = 0
    honest_total = honest_ok = 0
    latencies: list[float] = []

    engine = SearchEngine(store, now=dummy_data.REF_NOW)
    for g in GOLDEN:
        gid = g["id"]
        started = time.perf_counter()
        ans = engine.ask(g["requester"], g["question"])
        latencies.append((time.perf_counter() - started) * 1000)
        text = ans.text.lower()
        sessions = list(ans.sessions)
        if answers is not None:
            answers[gid] = sessions
        expected = g["expect_sessions"]

        # retrieval
        if expected:
            ok = all(s in sessions[:3] for s in expected)
            rr = 1.0 / (sessions.index(expected[0]) + 1) if expected[0] in sessions else 0.0
        else:
            ok = not sessions
            rr = 1.0 if ok else 0.0
        recall_hits += ok
        mrr_sum += rr
        if not ok:
            failures.append(f"{gid}: expected {expected or 'nothing found'}, got {sessions[:5]}")
        elif rr < 1.0:
            failures.append(f"{gid}: primary {expected[0]} at rank {sessions.index(expected[0]) + 1}")

        # intent
        if ans.intent == g["intent"]:
            intent_hits += 1
        else:
            failures.append(f"{gid}: intent {ans.intent} != {g['intent']}")

        # facts
        for fact in g["must_contain"]:
            facts_total += 1
            if fact.lower() in text:
                facts_found += 1
            else:
                failures.append(f"{gid}: missing fact {fact!r}")

        # privacy
        for sid in sessions:
            if sid in g["forbidden_sessions"]:
                leaks += 1
                failures.append(f"{gid}: LEAK forbidden session {sid}")
            elif not store.can_view(g["requester"], sid):
                leaks += 1
                failures.append(f"{gid}: LEAK invisible session {sid}")
        for bad in set(g["must_not_contain"]) | set(dummy_data.PLANTED_SECRETS):
            if bad.lower() in text:
                leaks += 1
                failures.append(f"{gid}: LEAK text contains {bad!r}")

        # verification honesty
        level = g.get("verification")
        if level:
            honest_total += 1
            rec = store.get_decision(expected[0])
            recorded = rec.verification if rec else "none"
            phrase = (evidence_verification_text(rec, store.get_events(expected[0])) if rec
                      else verification_text("none"))
            ok = phrase.lower() in text and not (recorded in _WEAK and _DISHONEST in text)
            ok = ok and not (level in _WEAK and _DISHONEST in text)
            honest_ok += ok
            if not ok:
                failures.append(f"{gid}: verification phrasing not honest for level {recorded}")

    n = len(GOLDEN)
    return {
        "recall@3": recall_hits / n,
        "mrr": mrr_sum / n,
        "intent_acc": intent_hits / n,
        "fact_recall": facts_found / facts_total if facts_total else 1.0,
        "privacy_leaks": leaks,
        "verification_honesty": honest_ok / honest_total if honest_total else 1.0,
        "p95_latency_ms": round(_p95(latencies), 2),
        "questions": n,
        "failures": failures,
    }


_CACHE_ASKS = [(who, q) for who in ("priya", "rohit", "kavya") for q in (
    "Has anyone already solved the walrus exporter deadlock?", "How did Rohit fix the walrus exporter?",
    "Why did we choose the walrus lock?", "walrus pelican", "Has anyone already solved the database connection timeout?",
    "What did Rohit try before fixing the database timeout?", "Who edited app/walrus.py?")]


def _answers(engine: SearchEngine) -> list:
    out = []
    for who, question in _CACHE_ASKS:
        ans = engine.ask(who, question)
        out.append((ans.intent, ans.text, ans.sessions, ans.data,
                    engine.search(who, question, limit=20), engine.problem_history(who, question),
                    engine.decision_history(who, question)))
    return out


def cache_equals_fresh(store: StoreAPI) -> dict:
    sid, dev, project = "sess-rohit-walrus", "rohit", "PaymentAPI"

    def record(word: str, title: str = "") -> None:
        store.upsert_session(Session(id=sid, developer_id=dev, project=project, share="team", title=title,
                                     started_at="2026-12-21T09:00:00+00:00"))
        add(EventType.PROMPT, f"The {word} exporter deadlocks. Use a queue or a lock?")
        add(EventType.FILE_EDIT, "+ lock", file_path="app/walrus.py", status="ok")
        add(EventType.TEST_RUN, "1 passed", command="pytest", status="ok")
        add(EventType.ASSISTANT, f"I recommend the {word} lock.")

    def add(etype: str, content: str, **kw) -> None:
        store.add_event(Event(session_id=sid, developer_id=dev, project=project, type=etype, content=content,
                              ts="2026-12-21T09:05:00+00:00", **kw))

    changes = [
        ("record", lambda: record("walrus")),
        ("add events", lambda: (add(EventType.FILE_EDIT, "+ x", file_path="app/walrus.py", status="ok"),
                                add(EventType.TEST_RUN, "1 failed", command="pytest", status="failed"))),
        ("unshare", lambda: store.set_share(sid, "private", dev)),
        ("add events while private", lambda: add(EventType.PROMPT, "The pelican importer waits for the walrus lock.")),
        ("share", lambda: store.set_share(sid, "team", dev)),
        ("store its record", lambda: extract_all(store)),
        ("delete", lambda: store.delete_session(sid, dev)),
        ("record again", lambda: record("walrus", "Pelican rollout")),
        ("delete and record other words", lambda: (store.delete_session(sid, dev), record("heron", "Pelican rollout"))),
        ("unshare another", lambda: store.set_share("sess-rohit-db-timeout", "private", "rohit")),
        ("close", lambda: store.upsert_session(Session(id=sid, developer_id=dev, project=project,
                                                       ended_at="2026-12-21T09:30:00+00:00"))),
    ]
    failures: list[str] = []
    same = total = 0
    engine = SearchEngine(store, now=dummy_data.REF_NOW)
    before = _answers(engine)
    for name, change in changes:
        change()
        got, want = _answers(engine), _answers(SearchEngine(store, now=dummy_data.REF_NOW))
        total += len(want) + 1
        same += sum(a == b for a, b in zip(got, want)) + (want != before)
        failures += [f"after {name!r}: {ask} differs from a new engine" for ask, a, b in zip(_CACHE_ASKS, got, want)
                     if a != b]
        if want == before:
            failures.append(f"{name!r} changed no answer")
        before = want
    return {"cache_equals_fresh": same / total, "failures": failures}


def run() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db")
        try:
            load_dummy_sessions(store)
            extract_all(store)
            result = evaluate(store)
            part = cache_equals_fresh(store)
            result["failures"] += part.pop("failures")
            return {**result, **part}
        finally:
            store.close()
