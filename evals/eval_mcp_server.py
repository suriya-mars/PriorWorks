"""MCP eval: the product brief's five core workflows, end-to-end through the MCP tool layer.

The questions are copied verbatim from the product brief (not from the golden set the search
module was developed against), so this is the acceptance test:

  1. What did Rohit execute yesterday?
  2. How did Rohit solve a particular problem?             (the database connection timeout)
  3. What did Rohit try that failed?
  4. How was Sunil's approach different?                    (Rohit's vs Sunil's authentication)
  5. Can another developer's Claude use that knowledge?     (Priya: "Has anyone already solved ...")

Plus the structured tools, privacy through the MCP surface, and secret leakage in any tool output.

Long and running sessions (PLAN §11.7), on synthetic sessions built with dummy_data.SessionBuilder:

max_tool_chars         largest result over every tool, with two 300-round sessions in the store  (<= 24000)
timeline_paging_ok     share of (session, page size) pairs where following next_seq visits every
                       event exactly once, in order                                             (== 1.0)
live_session_answered  share of lookups that return a teammate's shared running session, labelled as
                       in progress, without a stored record and with a stored live one          (== 1.0)
live_privacy_leaks     tool results that reveal a running session that is private, or shared in a
                       project the requester is not in                                          (== 0)
exact_date_ok          share of questions naming a calendar day, in many spellings and in two time zones,
                       answered with exactly that day's commands (PLAN §11.8)                    (== 1.0)
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all, extract_session, heuristic_extract
from team_memory.mcp_server import build_server
from team_memory.models import EventType
from team_memory.store import Store

THRESHOLDS = {
    "workflow_pass_rate": ("==", 1.0),
    "structured_tool_pass_rate": ("==", 1.0),
    "privacy_leaks": ("==", 0),
    "secret_leaks": ("==", 0),
    "tool_errors": ("==", 0),
    "max_tool_chars": ("<=", 24_000),
    "timeline_paging_ok": ("==", 1.0),
    "live_session_answered": ("==", 1.0),
    "live_privacy_leaks": ("==", 0),
    "exact_date_ok": ("==", 1.0),
}

# (requester, question, must_contain (all, case-insensitive), must_not_contain)
WORKFLOWS = [
    ("sunil", "What did Rohit execute yesterday?", ["alembic upgrade head"], []),
    ("priya", "How did Rohit solve the database connection timeout?", ["finally", "c47e9a0"], []),
    ("priya", "What did Rohit try before fixing the database timeout?", ["pool_size"], []),
    ("priya", "How did Rohit's authentication implementation differ from Sunil's?", ["8b21d4e", "3f9a2c1"], []),
    ("priya", "Has anyone already solved the database connection timeout problem?",
     ["sess-rohit-db-timeout"], ["sess-kavya-warehouse-timeout", "sess-karthik-gateway-timeout"]),
    ("priya", "Has anyone already implemented refresh token rotation?", ["sess-sunil-refresh", "91d0b7f"], []),
    ("rohit", "How did Sunil implement JWT authentication?", ["3f9a2c1", "session"], []),
]


def long_session(session_id: str, developer: str, rounds: int = 300, ended: bool = True, share: str = "team",
                 project: str = "PaymentAPI") -> dummy_data.DummySession:
    """A session that works on one problem for `rounds` rounds (every third one passes and is committed)."""
    start = dummy_data.REF_NOW - timedelta(minutes=13 * rounds + 30)
    b = dummy_data.SessionBuilder(session_id, developer, project, start, share)
    for i in range(1, rounds + 1):
        lead = ("The ledger reconciliation worker deadlocks under load." if i == 1
                else f"Round {i}: the ledger reconciliation worker still deadlocks on shard {i}.")
        b.prompt(f"{lead} Should we use advisory locks or a queue for shard {i}? "
                 + f"Context line {i} about ledger rows. " * 8)
        b.edit(f"app/ledger/shard_{i}.py", f"lock_{i} = None\n" * 20, f"lock_{i} = advisory({i})\n" * 20)
        test = f"pytest tests/ledger/test_shard_{i}.py -q"
        if i % 3:
            b.bash_fail(test, f"FAILED tests/ledger/test_shard_{i}.py::test_lock - DeadlockError: shard {i}\n"
                        + f"trace frame {i}\n" * 60)
        else:
            b.bash(test, f"{i} passed in 0.{i}s\n" + f"ok shard {i}\n" * 40)
            b.bash(f'git commit -am "ledger shard {i}"', f"[main {i:07x}] ledger shard {i}\n 1 file changed")
        b.say(f"I recommend taking the advisory lock for shard {i} before the row lock. "
              + f"Detail {i} on ordering ledger locks. " * 20)
    return b.end() if ended else b.s


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


async def _run(server, store) -> dict:
    failures: list[str] = []
    wf_ok = st_ok = st_total = leaks = errors = 0
    outputs: list[str] = []

    async def call(name, args):
        nonlocal errors
        r = await server.call_tool(name, args)
        if getattr(r, "is_error", False):
            errors += 1
            failures.append(f"{name}{args}: tool error {_text(r)[:200]}")
        t = _text(r)
        outputs.append(t)
        return t

    for requester, question, must, must_not in WORKFLOWS:
        server_r = build_server(store, requester, now=dummy_data.REF_NOW)
        r = await server_r.call_tool("ask_team_memory", {"question": question})
        t = _text(r)
        outputs.append(t)
        missing = [m for m in must if m.lower() not in t.lower()]
        present = [m for m in must_not if m.lower() in t.lower()]
        if missing or present:
            failures.append(f"[{requester}] {question!r}: missing {missing} forbidden {present} :: {t[:300]!r}")
            leaks += len(present)
        else:
            wf_ok += 1

    # structured tools (requester = priya unless stated)
    checks = []
    t = await call("get_related_sessions", {"file_path": "app/db.py"})
    checks.append(("related app/db.py", "sess-rohit-db-timeout" in t))
    t = await call("get_problem_history", {"problem": "refresh token rotation", "developer": "Sunil"})
    checks.append(("problem history refresh", "sess-sunil-refresh" in t))
    t = await call("compare_implementations", {"developer1": "Rohit", "developer2": "Sunil", "topic": "authentication"})
    checks.append(("compare auth", "sess-rohit-session-auth" in t and "sess-sunil-jwt" in t))
    t = await call("get_developer_activity", {"developer": "rohit", "event_type": "commit"})
    checks.append(("activity commits", "c47e9a0" in t))
    t = await call("team_roster", {})
    checks.append(("roster size", json.loads(t)["size"] == 20))
    t = await call("get_session_timeline", {"session_id": "sess-meera-private-stripe"})
    private_hidden = "not found or not shared" in t
    checks.append(("private timeline hidden", private_hidden))
    leaks += 0 if private_hidden else 1
    t = await call("share_session", {"session_id": "sess-rohit-db-timeout", "share": "private"})
    checks.append(("cannot share others' session", "does not own" in t))
    t = await call("search_team_memory", {"query": "stripe webhook signature"})
    stripe_hidden = "sess-meera-private-stripe" not in t
    checks.append(("private search hidden", stripe_hidden))
    leaks += 0 if stripe_hidden else 1
    for name, ok in checks:
        st_total += 1
        st_ok += ok
        if not ok:
            failures.append(f"structured check failed: {name}")

    blob = "\n".join(outputs)
    secret_hits = [s for s in dummy_data.PLANTED_SECRETS if s in blob]
    failures += [f"secret in tool output: {s[:10]}..." for s in secret_hits]
    return {
        "workflow_pass_rate": wf_ok / len(WORKFLOWS),
        "structured_tool_pass_rate": st_ok / st_total,
        "privacy_leaks": leaks,
        "secret_leaks": len(secret_hits),
        "tool_errors": errors,
        "failures": failures,
    }


async def _run_long(store) -> dict:
    """max_tool_chars and timeline_paging_ok."""
    failures: list[str] = []
    ids = {"rohit": "sess-rohit-marathon", "sunil": "sess-sunil-marathon"}
    load_dummy_sessions(store, [long_session(sid, dev) for dev, sid in ids.items()])
    for sid in ids.values():
        extract_session(store, sid)
    server = build_server(store, "priya", now=dummy_data.REF_NOW)
    topic = "ledger reconciliation deadlock"
    calls = [("ask_team_memory", {"question": q}) for q in (
        "How did Rohit fix the ledger reconciliation deadlock?",
        "Has anyone already solved the ledger reconciliation deadlock?",
        "Why did we decide on advisory locks for ledger shards?",
        "What commands did Rohit run in the last 5 days?",
        "How did Rohit's ledger advisory lock approach differ from Sunil's?",
        "Which sessions touched app/ledger/shard_7.py?")]
    calls += [
        ("search_team_memory", {"query": topic, "limit": 20}),
        ("get_developer_activity", {"developer": "rohit", "limit": 200}),
        ("get_problem_history", {"problem": topic}),
        ("compare_implementations", {"developer1": "rohit", "developer2": "sunil", "topic": topic}),
        ("get_decision_history", {"feature": topic}),
        ("get_related_sessions", {"file_path": "app/ledger/shard_7.py"}),
        ("get_session_timeline", {"session_id": ids["rohit"]}),
        ("get_session_timeline", {"session_id": ids["rohit"], "limit": 100}),
        ("get_session_timeline", {"session_id": ids["rohit"], "from_seq": 2, "limit": 1}),
        ("share_session", {"session_id": ids["rohit"], "share": "private"}),
        ("team_roster", {}),
        ("rate_answer", {"trace_id": "0" * 32, "helpful": True}),
    ]
    untested = {t.name for t in await server.list_tools()} - {name for name, _ in calls}
    failures += [f"max_tool_chars does not cover {name}" for name in untested]
    largest = 10**9 if untested else 0  # a new tool must be added to `calls`
    for name, args in calls:
        t = _text(await server.call_tool(name, args))
        size = len(t) if name == "ask_team_memory" else max(len(t), len(json.dumps(json.loads(t))))
        largest = max(largest, size)
        if size > 24_000:
            failures.append(f"{name}{args}: {size} chars")

    pages_ok = pages_total = 0
    for sid, limit in [(s, n) for s in ids.values() for n in (7, 50, 100)] + [("sess-rohit-db-timeout", 1)]:
        want = [e.seq for e in store.get_events(sid)]
        got: list[int] = []
        seq: int | None = 1
        while seq is not None and len(got) <= len(want):
            page = json.loads(_text(await server.call_tool(
                "get_session_timeline", {"session_id": sid, "from_seq": seq, "limit": limit})))
            got += [e["seq"] for e in page["events"]]
            if not page["events"]:
                break
            seq = page["next_seq"]
        pages_total += 1
        ok = got == want and seq is None
        pages_ok += ok
        if not ok:
            failures.append(f"paging {sid} limit={limit}: {len(got)} of {len(want)} events")
    return {"max_tool_chars": largest, "timeline_paging_ok": pages_ok / pages_total, "failures": failures}


# (tool, args): each must find the running session
_LIVE_CALLS = [
    ("ask_team_memory", {"question": "How did Rohit fix the ledger reconciliation deadlock?"}),
    ("ask_team_memory", {"question": "Has anyone already solved the ledger reconciliation deadlock?"}),
    ("ask_team_memory", {"question": "Why did we decide on advisory locks for ledger shards?"}),
    ("ask_team_memory", {"question": "How did Rohit's ledger advisory lock approach differ from Sunil's?"}),
    ("search_team_memory", {"query": "ledger reconciliation deadlock"}),
    ("get_problem_history", {"problem": "ledger reconciliation deadlock", "developer": "rohit"}),
    ("compare_implementations", {"developer1": "rohit", "developer2": "sunil", "topic": "ledger advisory lock"}),
    ("get_decision_history", {"feature": "ledger advisory lock"}),
    ("get_related_sessions", {"file_path": "app/ledger/shard_2.py"}),
]


async def _run_live(store) -> dict:
    """live_session_answered and live_privacy_leaks, first without a stored record, then with a live one."""
    failures: list[str] = []
    load_dummy_sessions(store, [
        long_session("sess-rohit-live", "rohit", rounds=3, ended=False),
        long_session("sess-meera-live-private", "meera", rounds=3, ended=False, share="private"),
        long_session("sess-kavya-live", "kavya", rounds=3, ended=False, project="DataPipeline"),
    ])
    server = build_server(store, "priya", now=dummy_data.REF_NOW)
    hidden = ("sess-meera-live-private", "sess-kavya-live")
    hidden_calls = [
        ("ask_team_memory", {"question": "How did Meera fix the ledger reconciliation deadlock?"}),
        ("ask_team_memory", {"question": "What did Meera run today?"}),
        ("ask_team_memory", {"question": "What did Kavya run today?"}),
        ("get_developer_activity", {"developer": "meera"}),
        ("get_problem_history", {"problem": "ledger reconciliation deadlock", "developer": "meera"}),
        ("compare_implementations", {"developer1": "meera", "developer2": "kavya", "topic": "ledger advisory lock"}),
        ("get_session_timeline", {"session_id": hidden[0], "limit": 1}),
        ("get_session_timeline", {"session_id": hidden[1]}),
    ]
    answered = total = leaks = 0
    for stored in (False, True):
        if stored:
            for sid in ("sess-rohit-live", *hidden):
                rec = heuristic_extract(store.get_session(sid), store.get_events(sid))
                store.upsert_decision(replace(rec, live=True))
        for name, args in _LIVE_CALLS + hidden_calls:
            t = _text(await server.call_tool(name, args))
            # an error may echo the id that was asked for; anything recorded in the session may not appear
            if any(sid in t for sid in hidden) and "not found or not shared" not in t:
                leaks += 1
                failures.append(f"LEAK {name}{args} (stored={stored})")
            if (name, args) in hidden_calls:
                if "deadlock" in t.replace(str(args.get("problem")), "").lower() or "shard_" in t:
                    leaks += 1
                    failures.append(f"LEAK of content {name}{args} (stored={stored})")
                continue
            total += 1
            labelled = "in progress" in t if name == "ask_team_memory" else '"in_progress":true' in t
            if "sess-rohit-live" in t and labelled:
                answered += 1
            else:
                failures.append(f"live session not answered or not labelled: {name}{args} (stored={stored}): {t[:200]}")
    return {"live_session_answered": answered / total, "live_privacy_leaks": leaks, "failures": failures}


_DATE_QUESTIONS = [
    "What did Rohit do on 20th December?", "What did Rohit do on December 20?", "What did Rohit do on Dec 20th, 2026?",
    "What commands did Rohit run on 2026-12-20?", "What did Rohit work on on 20/12/2026?",
    "Show me Rohit's session on the 20th of December", "What did Rohit do on the 20th?",
    "What did Rohit do from 20 to 20 December?",
]


async def _run_dates(store) -> dict:
    """Expected events come from the raw timestamps, not from the search code."""
    failures: list[str] = []
    ok = total = 0
    types = {EventType.COMMAND, EventType.TEST_RUN, EventType.COMMIT}
    for zone, offset in (("UTC", timedelta(0)), ("Asia/Kolkata", timedelta(hours=5, minutes=30))):
        with mock.patch.dict(os.environ, {"TEAM_MEMORY_TIMEZONE": zone}):
            server = build_server(store, "priya", now=dummy_data.REF_NOW)
        on_day, other = set(), set()
        for s in store.list_sessions("priya", developer_id="rohit"):
            for e in store.get_events(s.id):
                if e.type in types:
                    day = (datetime.fromisoformat(e.ts) + offset).date().isoformat()
                    (on_day if day == "2026-12-20" else other).add(f"[session:{s.id} #{e.seq}]")
        assert on_day and other
        for question in _DATE_QUESTIONS:
            t = _text(await server.call_tool("ask_team_memory", {"question": question}))
            total += 1
            missing, extra = [c for c in on_day if c not in t], [c for c in other if c in t]
            if missing or extra or "2026-12-20" not in t:
                failures.append(f"{zone} {question!r}: missing {missing[:3]} extra {extra[:3]} :: {t[:200]!r}")
            else:
                ok += 1
    return {"exact_date_ok": ok / total, "failures": failures}


def _with_store(tmp: str, name: str, fn) -> dict:
    store = Store(Path(tmp) / name)
    try:
        load_dummy_sessions(store)
        extract_all(store)
        return asyncio.run(fn(store))
    finally:
        store.close()


def run() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db")
        load_dummy_sessions(store)
        extract_all(store)
        server = build_server(store, "priya", now=dummy_data.REF_NOW)
        try:
            result = asyncio.run(_run(server, store))
        finally:
            store.close()
        for name, fn in (("long.db", _run_long), ("live.db", _run_live), ("dates.db", _run_dates)):
            part = _with_store(tmp, name, fn)
            result["failures"] += part.pop("failures")
            result.update(part)
        return result
