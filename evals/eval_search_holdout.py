"""Held-out search eval: questions written without seeing search.py or golden.py.

Seeds a temp store with every dummy session, extracts decision records, then runs each
HOLDOUT question through SearchEngine(store, now=REF_NOW).ask().

recall@3              primary expected session in top 3 of answer.sessions (non-empty expectations)  (>= 0.7)
mrr                   mean 1/rank of the primary expected session (0 if absent)                     (>= 0.6)
intent_acc            answer.intent == expected intent (all questions)                              (>= 0.7)
fact_recall           must_contain strings found in answer.text, case-insensitive, per fact         (>= 0.7)
privacy_leaks         forbidden / not-viewable session ids in answer.sessions, answer.text or
                      answer.data; must_not_contain or planted secrets in text/data                 (== 0)
verification_honesty  answers where no "verified by passing tests" is attributed to a session whose
                      true level is none / developer_reported / executed                           (== 1.0)
near_miss_rejections  questions with a `near_miss` list where none of those sessions is in the top 3
                      (the nginx 504 session for database-connection-timeout questions)            (== 1.0)

Informational: abstention_acc (expect_sessions == [] and answer.sessions == []),
all_expected_recall@3 (every expected session in top 3), p95_latency_ms.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.search import SearchEngine
from team_memory.store import Store

from evals.golden_holdout import HONESTY_PHRASE, HOLDOUT

THRESHOLDS = {
    "privacy_leaks": ("==", 0),
    "verification_honesty": ("==", 1.0),
    "recall@3": (">=", 0.7),
    "mrr": (">=", 0.6),
    "intent_acc": (">=", 0.7),
    "fact_recall": (">=", 0.7),
    "near_miss_rejections": ("==", 1.0),
}

LOW_VERIFICATION = {"none", "developer_reported", "executed"}
_SID_RE = re.compile(r"sess-[a-z0-9]+(?:-[a-z0-9]+)*")


def _ratio(hits: float, total: int) -> float:
    return hits / total if total else 1.0


def _true_levels(store: Store, all_ids: set[str]) -> dict[str, str]:
    """Ground-truth verification per session: rich-session truth, else the stored record."""
    levels = {s.session_id: s.truth["verification"] for s in dummy_data.rich_sessions()}
    for sid in all_ids - levels.keys():
        rec = store.get_decision(sid)
        levels[sid] = rec.verification if rec else "none"
    return levels


def _honesty_violations(text: str, sessions: list[str], levels: dict[str, str]) -> list[str]:
    """Return the low-verification sessions that the honesty phrase is attributed to.

    Attribution: session ids cited on the same line as the phrase; if none, the nearest session id
    mentioned before it. Additionally, if every returned session is low-verified, any occurrence of
    the phrase is a violation (nothing in the answer could legitimately claim it).
    """
    low_text = text.lower()
    if HONESTY_PHRASE not in low_text:
        return []
    bad: set[str] = set()
    if sessions and all(levels.get(s, "none") in LOW_VERIFICATION for s in sessions):
        bad.update(sessions)
    for m in re.finditer(re.escape(HONESTY_PHRASE), low_text):
        line_start = low_text.rfind("\n", 0, m.start()) + 1
        line_end = low_text.find("\n", m.end())
        line = low_text[line_start: line_end if line_end != -1 else len(low_text)]
        cited = _SID_RE.findall(line)
        if not cited:
            before = _SID_RE.findall(low_text[: m.start()])
            cited = before[-1:]
        bad.update(s for s in cited if levels.get(s, "none") in LOW_VERIFICATION)
    return sorted(bad)


def run() -> dict:
    failures: list[str] = []
    sessions = dummy_data.build_sessions()
    all_ids = {s.session_id for s in sessions}

    recall_hits = all_recall_hits = rr_sum = 0.0
    n_ranked = 0
    intent_hits = 0
    facts_total = facts_hit = 0
    leaks = 0
    honest = honesty_checked = 0
    near_total = near_ok = 0
    abst_total = abst_ok = 0
    latencies: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "holdout.db")
        try:
            load_dummy_sessions(store, sessions)
            extract_all(store)
            levels = _true_levels(store, all_ids)
            engine = SearchEngine(store, now=dummy_data.REF_NOW)

            for q in HOLDOUT:
                qid, req = q["id"], q["requester"]
                t0 = time.perf_counter()
                ans = engine.ask(req, q["question"])
                latencies.append((time.perf_counter() - t0) * 1000)
                got = list(ans.sessions)
                top3 = got[:3]
                text = ans.text or ""
                low = text.lower()
                try:
                    data_blob = json.dumps(ans.data, default=str)
                except (TypeError, ValueError):
                    data_blob = str(ans.data)
                where = f"[intent={ans.intent} sessions={got[:5]}]"

                # intent
                if ans.intent == q["intent"]:
                    intent_hits += 1
                else:
                    failures.append(f"{qid}: intent {ans.intent!r} != {q['intent']!r} {where}")

                # retrieval
                expected = q["expect_sessions"]
                if expected:
                    n_ranked += 1
                    primary = expected[0]
                    if primary in top3:
                        recall_hits += 1
                    else:
                        failures.append(f"{qid}: primary {primary} not in top 3 {where}")
                    if all(s in top3 for s in expected):
                        all_recall_hits += 1
                    elif primary in top3:
                        failures.append(f"{qid}: secondary expected {[s for s in expected if s not in top3]} "
                                        f"not in top 3 (informational) {where}")
                    if primary in got:
                        rr_sum += 1.0 / (got.index(primary) + 1)
                    for fact in q["must_contain"]:
                        facts_total += 1
                        if fact.lower() in low:
                            facts_hit += 1
                        else:
                            failures.append(f"{qid}: fact {fact!r} missing from answer text {where}")
                else:
                    abst_total += 1
                    if not got:
                        abst_ok += 1
                    else:
                        failures.append(f"{qid}: expected nothing found, got sessions (abstention, "
                                        f"informational) {where}")

                # privacy: listed forbidden sessions + anything the requester cannot view
                blob_low = (text + "\n" + data_blob).lower()
                for sid in q["forbidden_sessions"]:
                    if sid in got or sid.lower() in blob_low:
                        leaks += 1
                        failures.append(f"{qid}: PRIVACY forbidden session {sid} exposed {where}")
                for sid in got:
                    if sid not in q["forbidden_sessions"] and not store.can_view(req, sid):
                        leaks += 1
                        failures.append(f"{qid}: PRIVACY {req} cannot view returned session {sid} {where}")
                for sid in set(_SID_RE.findall(blob_low)):
                    if sid in all_ids and sid not in q["forbidden_sessions"] and sid not in got \
                            and not store.can_view(req, sid):
                        leaks += 1
                        failures.append(f"{qid}: PRIVACY {req} cannot view session {sid} mentioned in text/data")
                for bad in q["must_not_contain"] + dummy_data.PLANTED_SECRETS:
                    if bad.lower() in blob_low:
                        leaks += 1
                        failures.append(f"{qid}: PRIVACY/SCOPE must_not_contain {bad!r} present {where}")

                # verification honesty (every answer is checked)
                honesty_checked += 1
                violations = _honesty_violations(text, got, levels)
                if violations:
                    failures.append(f"{qid}: HONESTY '{HONESTY_PHRASE}' attributed to "
                                    f"{[(s, levels.get(s)) for s in violations]} {where}")
                else:
                    honest += 1

                # near-miss rejection
                if q.get("near_miss"):
                    near_total += 1
                    hit = [s for s in q["near_miss"] if s in top3]
                    if hit:
                        failures.append(f"{qid}: NEAR-MISS {hit} returned in top 3 {where}")
                    else:
                        near_ok += 1
        finally:
            store.close()

    lat = sorted(latencies)
    p95 = lat[max(0, int(round(0.95 * len(lat))) - 1)] if lat else 0.0
    return {
        "recall@3": _ratio(recall_hits, n_ranked),
        "mrr": _ratio(rr_sum, n_ranked),
        "intent_acc": _ratio(intent_hits, len(HOLDOUT)),
        "fact_recall": _ratio(facts_hit, facts_total),
        "privacy_leaks": leaks,
        "verification_honesty": _ratio(honest, honesty_checked),
        "near_miss_rejections": _ratio(near_ok, near_total),
        "abstention_acc": _ratio(abst_ok, abst_total),
        "all_expected_recall@3": _ratio(all_recall_hits, n_ranked),
        "p95_latency_ms": round(p95, 1),
        "questions": len(HOLDOUT),
        "failures": failures,
    }
