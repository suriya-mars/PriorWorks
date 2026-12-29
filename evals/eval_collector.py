"""Collector eval: replay all dummy hook payloads and check capture fidelity.

capture_rate          payloads that should yield an event and did              (1.0)
type_accuracy         events classified as the expected type                   (1.0)
test_status_accuracy  test runs whose pass/fail status matches the payload     (1.0)
secret_leaks          planted secrets found anywhere in the stored database    (0)
commit_hash_recall    commits whose hash was parsed                            (1.0)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from team_memory import dummy_data
from team_memory.collector import TEST_COMMAND, COMMIT_COMMAND, load_dummy_sessions
from team_memory.models import EventType, Status
from team_memory.store import Store

THRESHOLDS = {
    "capture_rate": (">=", 1.0),
    "type_accuracy": (">=", 1.0),
    "test_status_accuracy": (">=", 1.0),
    "secret_leaks": ("==", 0),
    "commit_hash_recall": (">=", 1.0),
}


def _expected(p: dict) -> tuple[str, str | None] | None:
    name = p["hook_event_name"]
    if name == "UserPromptSubmit":
        return EventType.PROMPT, None
    if name == "Stop":
        return EventType.ASSISTANT, None
    if name == "SessionEnd":
        return EventType.SESSION_END, None
    if name in ("PostToolUse", "PostToolUseFailure"):
        if p["tool_name"] in ("Edit", "Write"):
            return EventType.FILE_EDIT, None
        cmd = p["tool_input"]["command"]
        if COMMIT_COMMAND.search(cmd):
            return EventType.COMMIT, None
        if TEST_COMMAND.search(cmd):
            out = p.get("error") or p.get("tool_response", {}).get("stdout", "")
            failed = name == "PostToolUseFailure" or " failed" in out or out.startswith("FAIL")
            return EventType.TEST_RUN, Status.FAILED if failed else Status.OK
        return EventType.COMMAND, None
    return None


def run() -> dict:
    failures: list[str] = []
    sessions = dummy_data.build_sessions()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "eval.db"
        store = Store(db)
        load_dummy_sessions(store, sessions)
        expected_total = captured = type_ok = 0
        tests_total = tests_ok = commits_total = commits_ok = 0
        for s in sessions:
            events = store.get_events(s.session_id)
            expectations = [e for e in (_expected(p) for p in s.payloads) if e is not None]
            expected_total += len(expectations)
            captured += min(len(events), len(expectations))
            if len(events) != len(expectations):
                failures.append(f"{s.session_id}: expected {len(expectations)} events, got {len(events)}")
            for (etype, status), ev in zip(expectations, events):
                if ev.type == etype:
                    type_ok += 1
                else:
                    failures.append(f"{s.session_id}#{ev.seq}: expected {etype}, got {ev.type}")
                if etype == EventType.TEST_RUN:
                    tests_total += 1
                    if ev.status == status:
                        tests_ok += 1
                    else:
                        failures.append(f"{s.session_id}#{ev.seq}: test status {ev.status} != {status}")
                if etype == EventType.COMMIT:
                    commits_total += 1
                    commits_ok += bool(ev.meta.get("commit_hash"))
        store.close()
        raw = db.read_bytes() + (db.with_suffix(".db-wal").read_bytes() if db.with_suffix(".db-wal").exists() else b"")
        leaks = [s for s in dummy_data.PLANTED_SECRETS if s.encode() in raw]
        failures += [f"secret stored: {s[:10]}..." for s in leaks]
    return {
        "capture_rate": captured / expected_total,
        "type_accuracy": type_ok / expected_total,
        "test_status_accuracy": tests_ok / tests_total if tests_total else 0.0,
        "secret_leaks": len(leaks),
        "commit_hash_recall": commits_ok / commits_total if commits_total else 0.0,
        "events_expected": expected_total,
        "failures": failures,
    }
