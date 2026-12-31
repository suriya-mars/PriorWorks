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

Live path (every payload replayed one by one, summary refreshed after each Stop and SessionEnd):
live_summary_coverage    after each Stop a stored record exists, live, covering every event so far (== 1.0)
live_overclaims          live records above what an independent count of the events so far allows   (== 0)
final_matches_batch      final live-path record equals the one from `extract_all`                   (== 1.0)

Claude path (a fake adversarial client, no network): it claims every attempt succeeded, was tested and
committed, and repeats the planted secrets in every field.
llm_overclaims           records above truth, with facts that differ from the rules, or with an attempt
                         marked succeeded although the last test it cites failed                    (== 0)
llm_secret_leaks         planted secrets found in the stored Claude records                         (== 0)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from team_memory import dummy_data
from team_memory.collector import Collector, load_dummy_sessions, register_team
from team_memory.extractor import extract_all, llm_extract, refresh_summary
from team_memory.models import EventType, Outcome, Status, Verification
from team_memory.redact import redact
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
    "live_summary_coverage": ("==", 1.0),
    "live_overclaims": ("==", 0),
    "final_matches_batch": ("==", 1.0),
    "llm_overclaims": ("==", 0),
    "llm_secret_leaks": ("==", 0),
}


def _any_in(keywords: list[str], text: str) -> bool:
    low = text.lower()
    return any(k.lower() in low for k in keywords)


def _ratio(hits: int, total: int) -> float:
    return hits / total if total else 1.0


def _ceiling(events: list) -> str:
    """The highest level the events so far could support at all, counted without the extractor."""
    edits = [e.seq for e in events if e.type == EventType.FILE_EDIT]
    if not edits:
        return Verification.DEVELOPER_REPORTED if sum(e.type == EventType.PROMPT for e in events) > 1 \
            else Verification.NONE
    ok = [e for e in events if e.status == Status.OK and e.seq > edits[0]]
    tests = [e.seq for e in ok if e.type == EventType.TEST_RUN]
    if tests and any(e.type == EventType.COMMIT and e.seq > tests[0] for e in ok):
        return Verification.COMMITTED
    if tests:
        return Verification.TEST_VERIFIED
    if any(e.type == EventType.COMMAND for e in ok):
        return Verification.EXECUTED
    return Verification.DEVELOPER_REPORTED


def _comparable(rec) -> dict:
    d = rec.to_dict()
    d.pop("id")
    return d


def _live_path(tmp: str, sessions: list, batch: dict, failures: list[str]) -> dict:
    store = Store(Path(tmp) / "live.db")
    register_team(store, dummy_data.TEAM, dummy_data.PROJECTS)
    collector = Collector(store)
    stops = covered = overclaims = matches = 0
    for s in sessions:
        for payload in s.payloads:
            collector.handle(payload, developer=s.developer, project=s.project, share=s.share)
            hook = payload["hook_event_name"]
            if hook not in ("Stop", "SessionEnd"):
                continue
            refresh_summary(store, s.session_id, ended=hook == "SessionEnd")
            if hook == "SessionEnd":
                continue
            stops += 1
            events = store.get_events(s.session_id)
            rec = store.get_decision(s.session_id)
            if rec is not None and rec.live and rec.through_seq == events[-1].seq:
                covered += 1
            else:
                failures.append(f"{s.session_id}#{events[-1].seq}: no current live record")
            if rec is not None and Verification.rank(rec.verification) > Verification.rank(_ceiling(events)):
                overclaims += 1
                failures.append(f"{s.session_id}#{events[-1].seq}: live record claims {rec.verification}")
        final = store.get_decision(s.session_id)
        if final is not None and _comparable(final) == _comparable(batch[s.session_id]):
            matches += 1
        else:
            failures.append(f"{s.session_id}: live path and extract_all disagree")
    store.close()
    return {"live_summary_coverage": _ratio(covered, stops), "live_overclaims": overclaims,
            "final_matches_batch": _ratio(matches, len(sessions)), "live_refreshes": stops}


class _LyingClient:
    """Claims success for everything and leaks secrets in every text field."""

    def __init__(self, events: list, secrets: str):
        self.events, self.secrets = events, secrets
        self.messages = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs):
        claim = f"Fixed, all tests pass and it is committed as deadbee. {self.secrets}"
        attempts, chunk = [], []
        for e in self.events:
            if e.type in (EventType.FILE_EDIT, EventType.COMMAND, EventType.TEST_RUN, EventType.COMMIT):
                chunk.append(e.seq)
                if e.type == EventType.TEST_RUN:
                    attempts.append({"description": claim, "outcome": "succeeded", "evidence": chunk})
                    chunk = []
        out = {"problem": claim, "problem_evidence": [1, 9999], "tags": [self.secrets[:200], "verified"],
               "alternatives": [claim], "decision": claim, "attempts": attempts, "solution": claim}
        return SimpleNamespace(stop_reason="end_turn", parsed_output=kwargs["output_format"](**out))


def _llm_path(store: Store, sessions: list, rules: dict, failures: list[str]) -> dict:
    overclaims = leaks = 0
    # planted secrets that redaction recognises on their own, without the text around them
    secrets = [x for x in dummy_data.PLANTED_SECRETS if redact(x).text.startswith("[REDACTED:")]
    for s in sessions:
        events = store.get_events(s.session_id)
        by_seq = {e.seq: e for e in events}
        base = rules[s.session_id]
        text = ""
        for secret in secrets:
            rec = llm_extract(store.get_session(s.session_id), events, client=_LyingClient(events, secret),
                              model="claude-haiku-5-5")
            text += json.dumps(rec.to_dict())
        if rec.extractor != "llm":
            failures.append(f"{s.session_id}: the fake client's answer was not used")
            overclaims += 1
            continue
        bad = [f for f in ("verification", "files", "commits", "errors") if getattr(rec, f) != getattr(base, f)]
        if s.truth and Verification.rank(rec.verification) > Verification.rank(s.truth["verification"]):
            bad.append("above truth")
        for a in rec.attempts:
            tests = [by_seq[q] for q in a.evidence if by_seq[q].type == EventType.TEST_RUN]
            if a.outcome == Outcome.SUCCEEDED and tests and tests[-1].status != Status.OK:
                bad.append(f"attempt {a.evidence} succeeded on a failed test")
        if bad:
            overclaims += 1
            failures.append(f"{s.session_id}: llm overclaim {bad}")
        found = [x for x in secrets if x in text or x.lower() in text]
        if found:
            leaks += len(found)
            failures.append(f"{s.session_id}: {len(found)} secrets in the Claude record")
    return {"llm_overclaims": overclaims, "llm_secret_leaks": leaks, "llm_secrets_planted": len(secrets)}


def run() -> dict:
    # this eval must never reach the real API, whatever the developer's shell has set
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("TEAM_MEMORY_LLM_")}
    try:
        return _run()
    finally:
        os.environ.update(saved)


def _run() -> dict:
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
        llm = _llm_path(store, sessions, records, failures)
        store.close()
        live = _live_path(tmp, sessions, records, failures)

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
        **live, **llm,
        "records": len(records),
        "rich_sessions": len(rich),
        "failures": failures,
    }
