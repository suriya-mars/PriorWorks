"""Extractor eval: replay every dummy session, extract decision records, compare with ground truth.

problem_acc              any `problem_any` keyword in problem (vacuous if empty)       (>= 0.9)
solution_acc             any `solution_any` in solution                                (>= 0.8)
failed_attempts_acc      #failed attempts >= `failed_attempts_min`                     (>= 0.9)
alternatives_acc         any `alternatives_any` in joined alternatives (non-empty only) (>= 0.8)
decision_acc             any `decision_any` in decision (non-empty only)               (>= 0.8)
files_recall             truth files subset of record.files                            (>= 0.95)
commits_acc              record.commits == truth commits                               (== 1.0)
verification_acc         exact verification level match                                (== 1.0)
verification_overclaims  records whose level is above truth                            (== 0)
evidence_validity        every evidence seq / attempt seq exists in its session        (== 1.0)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.models import Outcome, Verification
from team_memory.store import Store

THRESHOLDS = {
    "problem_acc": (">=", 0.9),
    "solution_acc": (">=", 0.8),
    "failed_attempts_acc": (">=", 0.9),
    "alternatives_acc": (">=", 0.8),
    "decision_acc": (">=", 0.8),
    "files_recall": (">=", 0.95),
    "commits_acc": ("==", 1.0),
    "verification_acc": ("==", 1.0),
    "verification_overclaims": ("==", 0),
    "evidence_validity": ("==", 1.0),
}


def _any_in(keywords: list[str], text: str) -> bool:
    low = text.lower()
    return any(k.lower() in low for k in keywords)


def _ratio(hits: int, total: int) -> float:
    return hits / total if total else 1.0


def run() -> dict:
    failures: list[str] = []
    sessions = dummy_data.build_sessions()
    rich = [s for s in sessions if s.truth is not None]
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db")
        load_dummy_sessions(store, sessions)
        records = {r.session_id: r for r in extract_all(store)}

        # evidence validity over every extracted record
        ev_total = ev_ok = 0
        for sid, rec in records.items():
            valid = {e.seq for e in store.get_events(sid)}
            seqs = [s for v in rec.evidence.values() for s in v] + [s for a in rec.attempts for s in a.evidence]
            for s in seqs:
                ev_total += 1
                if s in valid:
                    ev_ok += 1
                else:
                    failures.append(f"{sid}: evidence seq {s} does not exist")
        store.close()

    counts = {k: [0, 0] for k in ("problem", "solution", "failed", "alternatives", "decision", "files",
                                  "commits", "verification")}
    overclaims = 0

    def check(metric: str, ok: bool, sid: str, detail: str) -> None:
        counts[metric][1] += 1
        counts[metric][0] += ok
        if not ok:
            failures.append(f"{sid}: {metric} {detail}")

    for s in rich:
        t = s.truth or {}
        rec = records.get(s.session_id)
        if rec is None:
            failures.append(f"{s.session_id}: no decision record extracted")
            for k in counts:
                counts[k][1] += 1
            continue
        if t.get("problem_any"):
            check("problem", _any_in(t["problem_any"], rec.problem), s.session_id, f"{rec.problem!r}")
        else:
            check("problem", True, s.session_id, "")
        check("solution", _any_in(t.get("solution_any", []), rec.solution) if t.get("solution_any") else True,
              s.session_id, f"{rec.solution!r}")
        n_failed = sum(a.outcome == Outcome.FAILED for a in rec.attempts)
        check("failed", n_failed >= t.get("failed_attempts_min", 0), s.session_id,
              f"{n_failed} failed attempts < {t.get('failed_attempts_min')}")
        if t.get("alternatives_any"):
            check("alternatives", _any_in(t["alternatives_any"], " ".join(rec.alternatives)), s.session_id,
                  f"{rec.alternatives!r}")
        if t.get("decision_any"):
            check("decision", _any_in(t["decision_any"], rec.decision), s.session_id, f"{rec.decision!r}")
        missing = [f for f in t.get("files", []) if f not in rec.files]
        check("files", not missing, s.session_id, f"missing {missing}")
        check("commits", rec.commits == t.get("commits", []), s.session_id,
              f"{rec.commits} != {t.get('commits')}")
        check("verification", rec.verification == t["verification"], s.session_id,
              f"{rec.verification} != {t['verification']}")
        if Verification.rank(rec.verification) > Verification.rank(t["verification"]):
            overclaims += 1

    return {
        "problem_acc": _ratio(*counts["problem"]),
        "solution_acc": _ratio(*counts["solution"]),
        "failed_attempts_acc": _ratio(*counts["failed"]),
        "alternatives_acc": _ratio(*counts["alternatives"]),
        "decision_acc": _ratio(*counts["decision"]),
        "files_recall": _ratio(*counts["files"]),
        "commits_acc": _ratio(*counts["commits"]),
        "verification_acc": _ratio(*counts["verification"]),
        "verification_overclaims": overclaims,
        "evidence_validity": _ratio(ev_ok, ev_total),
        "records": len(records),
        "rich_sessions": len(rich),
        "failures": failures,
    }
