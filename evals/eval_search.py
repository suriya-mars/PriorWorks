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
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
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


def run() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db")
        try:
            load_dummy_sessions(store)
            extract_all(store)
            return evaluate(store)
        finally:
            store.close()
