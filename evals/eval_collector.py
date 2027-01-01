"""Collector eval: replay all dummy hook payloads and check capture fidelity.

capture_rate          payloads that should yield an event and did              (1.0)
type_accuracy         events classified as the expected type                   (1.0)
test_status_accuracy  test runs whose pass/fail status matches the payload     (1.0)
secret_leaks          planted secrets found anywhere in the stored database    (0)
commit_hash_recall    commits whose hash was parsed                            (1.0)
clip_boundary_leaks   probes where a secret placed across the point where long text
                      is shortened left a readable piece in the stored event   (0)
path_secret_leaks     secrets in an edited file's path that were stored        (0)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from team_memory import dummy_data
from team_memory.collector import (COMMIT_COMMAND, MAX_CONTENT, MAX_EDIT_CONTENT, TEST_COMMAND, handle_hook,
                                   load_dummy_sessions)
from team_memory.models import EventType, Status
from team_memory.redact import redact
from team_memory.store import Store

THRESHOLDS = {
    "capture_rate": (">=", 1.0),
    "type_accuracy": (">=", 1.0),
    "test_status_accuracy": (">=", 1.0),
    "secret_leaks": ("==", 0),
    "commit_hash_recall": (">=", 1.0),
    "clip_boundary_leaks": ("==", 0),
    "path_secret_leaks": ("==", 0),
}

PIECE = 10  # a stored run of this many characters of a secret counts as a leak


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


def _probe_secrets() -> list[str]:
    """Planted secrets recognisable without context, plus a multi-line private key."""
    key = "\n".join(["-----BEGIN RSA PRIVATE KEY-----", *(f"FAKEKEYLINE{i:03d}" for i in range(20)),
                     "-----END RSA PRIVATE KEY-----"])
    return [s for s in dummy_data.PLANTED_SECRETS if redact(s).text.startswith("[REDACTED:")] + [key]


def _leaks(secret: str, stored: str) -> bool:
    return any(secret[i:i + PIECE] in stored for i in range(len(secret) - PIECE + 1))


def _boundary_probes(store: Store) -> tuple[int, int, int]:
    """(probes, clip leaks, path leaks): slide each secret across both cut points of long output and edits."""
    probes = clip_leaks = path_leaks = 0
    base = {"hook_event_name": "PostToolUse", "session_id": "probe", "cwd": "/w/PaymentAPI"}

    def stored(tool: str, tool_input: dict, response: dict):
        payload = {**base, "tool_name": tool, "tool_input": tool_input, "tool_response": response}
        return handle_hook(store, payload, developer="rohit", project="PaymentAPI", share="private")[0]

    for secret in _probe_secrets():
        for tool, limit in (("Bash", MAX_CONTENT), ("Write", MAX_EDIT_CONTENT)):
            for inside in range(1, len(secret), max(1, len(secret) // 12)):
                near, far = "." * (limit // 2 - inside - 1) + " ", " " + "." * (limit * 2)
                for text in (near + secret + far, far[::-1] + secret + near[::-1]):
                    probes += 1
                    ev = (stored(tool, {"command": "cat log"}, {"stdout": text}) if tool == "Bash"
                          else stored(tool, {"file_path": "a.txt", "content": text}, {}))
                    clip_leaks += _leaks(secret, ev.content)
        if "\n" not in secret:
            ev = stored("Write", {"file_path": f"/w/PaymentAPI/conf/{secret}.txt", "content": ""}, {})
            path_leaks += _leaks(secret, ev.file_path or "")
    return probes, clip_leaks, path_leaks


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
        probes, clip_leaks, path_leaks = _boundary_probes(store)
        if clip_leaks:
            failures.append(f"{clip_leaks} of {probes} clip-boundary probes left part of a secret")
        if path_leaks:
            failures.append(f"{path_leaks} secrets stored in a file path")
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
        "clip_boundary_leaks": clip_leaks,
        "path_secret_leaks": path_leaks,
        "clip_boundary_probes": probes,
        "events_expected": expected_total,
        "failures": failures,
    }
