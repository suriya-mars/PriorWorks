"""MCP eval: the product brief's five core workflows, end-to-end through the MCP tool layer.

The questions are copied verbatim from the product brief (not from the golden set the search
module was developed against), so this is the acceptance test:

  1. What did Rohit execute yesterday?
  2. How did Rohit solve a particular problem?             (the database connection timeout)
  3. What did Rohit try that failed?
  4. How was Sunil's approach different?                    (Rohit's vs Sunil's authentication)
  5. Can another developer's Claude use that knowledge?     (Priya: "Has anyone already solved ...")

Plus the structured tools, privacy through the MCP surface, and secret leakage in any tool output.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.mcp_server import build_server
from team_memory.store import Store

THRESHOLDS = {
    "workflow_pass_rate": ("==", 1.0),
    "structured_tool_pass_rate": ("==", 1.0),
    "privacy_leaks": ("==", 0),
    "secret_leaks": ("==", 0),
    "tool_errors": ("==", 0),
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


def run() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db")
        load_dummy_sessions(store)
        extract_all(store)
        server = build_server(store, "priya", now=dummy_data.REF_NOW)
        try:
            return asyncio.run(_run(server, store))
        finally:
            store.close()
