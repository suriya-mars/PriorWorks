import asyncio
import json

import pytest

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.mcp_server import build_server
from team_memory.store import Store

EXPECTED_TOOLS = {
    "ask_team_memory", "search_team_memory", "get_developer_activity", "get_problem_history",
    "compare_implementations", "get_decision_history", "get_related_sessions", "get_session_timeline",
    "share_session", "team_roster", "rate_answer",
}


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("mcp") / "t.db")
    load_dummy_sessions(store)
    extract_all(store)
    yield store
    store.close()


def call(server, name, args=None):
    r = asyncio.run(server.call_tool(name, args or {}))
    assert not getattr(r, "is_error", False), r
    return "\n".join(getattr(c, "text", "") for c in r.content)


def srv(store, who="priya"):
    return build_server(store, who, now=dummy_data.REF_NOW)


def test_tools_registered(seeded):
    tools = asyncio.run(srv(seeded).list_tools())
    assert {t.name for t in tools} == EXPECTED_TOOLS
    assert all(t.description for t in tools)


def test_requester_comes_from_env(seeded, monkeypatch):
    monkeypatch.setenv("TEAM_MEMORY_DEVELOPER", "Sunil")
    out = json.loads(call(build_server(seeded), "team_roster"))
    assert out["you"] == "sunil" and out["size"] == 20 and out["max_size"] == 20


def test_ask_returns_cited_answer(seeded):
    out = call(srv(seeded, "rohit"), "ask_team_memory", {"question": "How did Sunil implement JWT authentication?"})
    assert "sess-sunil-jwt" in out and "3f9a2c1" in out


def test_private_session_not_reachable_by_others(seeded):
    s = srv(seeded, "rohit")
    assert "not found or not shared" in call(s, "get_session_timeline", {"session_id": "sess-meera-private-stripe"})
    assert "sess-meera-private-stripe" not in call(s, "search_team_memory", {"query": "stripe webhook signature raw body"})


def test_owner_sees_private_session(seeded):
    out = json.loads(call(srv(seeded, "meera"), "get_session_timeline", {"session_id": "sess-meera-private-stripe"}))
    assert out["session"]["share"] == "private"
    blob = json.dumps(out)
    assert "sk_live_51" not in blob and "whsec_testvalue" not in blob


def test_cross_project_isolation(seeded):
    out = call(srv(seeded, "kavya"), "get_related_sessions", {"file_path": "app/db.py"})
    assert "sess-rohit-db-timeout" not in out


def test_share_session_ownership(tmp_path):
    store = Store(tmp_path / "s.db")
    load_dummy_sessions(store, [s for s in dummy_data.build_sessions() if s.session_id == "sess-meera-private-stripe"])
    assert "does not own" in call(srv(store, "rohit"), "share_session",
                                  {"session_id": "sess-meera-private-stripe", "share": "team"})
    out = json.loads(call(srv(store, "meera"), "share_session",
                          {"session_id": "sess-meera-private-stripe", "share": "team"}))
    assert out == {"session_id": "sess-meera-private-stripe", "share": "team"}
    assert "share must be one of" in call(srv(store, "meera"), "share_session",
                                          {"session_id": "sess-meera-private-stripe", "share": "everyone"})
    store.close()


def test_activity_validates_event_type(seeded):
    assert "error" in json.loads(call(srv(seeded), "get_developer_activity", {"developer": "rohit", "event_type": "x"}))


def test_activity_commits(seeded):
    out = json.loads(call(srv(seeded), "get_developer_activity", {"developer": "rohit", "event_type": "commit"}))
    hashes = {e["meta"].get("commit_hash") for e in out["events"]}
    assert {"c47e9a0", "8b21d4e"} <= hashes


# ---------------------------------------------------------------- tracing coverage (PLAN §10.8)
TRACED_CALLS = [
    ("ask_team_memory", {"question": "How did Sunil implement JWT authentication?"}),
    ("search_team_memory", {"query": "database connection timeout"}),
    ("get_developer_activity", {"developer": "rohit", "event_type": "commit"}),
    ("get_problem_history", {"problem": "refresh token rotation", "developer": "Sunil"}),
    ("compare_implementations", {"developer1": "Rohit", "developer2": "Sunil", "topic": "authentication"}),
    ("get_decision_history", {"feature": "authentication"}),
    ("get_related_sessions", {"file_path": "app/db.py"}),
    ("get_session_timeline", {"session_id": "sess-rohit-db-timeout"}),
    ("share_session", {"session_id": "sess-rohit-db-timeout", "share": "private"}),
    ("team_roster", {}),
    ("rate_answer", {"trace_id": "0" * 32, "helpful": True}),
]


def _strip_trace(text):
    import re

    try:
        obj = json.loads(text)
    except ValueError:
        return re.sub(r"; trace: [0-9a-f]{32}_", "_", text)
    if isinstance(obj, dict):
        obj.pop("trace_id", None)
    return json.dumps(obj, sort_keys=True)


def test_every_tool_call_is_one_mcp_root_and_noop_output_unchanged(seeded):
    from team_memory import observability

    noop_out = {name: call(srv(seeded), name, args) for name, args in TRACED_CALLS}
    assert "trace:" not in noop_out["ask_team_memory"]
    assert noop_out["ask_team_memory"].rstrip().endswith("_")
    assert all("trace_id" not in json.loads(v) for k, v in noop_out.items() if k != "ask_team_memory")
    assert json.loads(noop_out["rate_answer"]) == {"ok": False, "error": "feedback not recorded: tracing is disabled"}

    rec = observability.RecordingTracer()
    observability.set_tracer(rec)
    server = srv(seeded)
    traced_out = {}
    for name, args in TRACED_CALLS:
        before = len(rec.roots())
        traced_out[name] = call(server, name, args)
        new_roots = rec.roots()[before:]
        assert [r.name for r in new_roots] == [f"mcp.{name}"], name
        assert new_roots[0].user_id == "priya" and new_roots[0].session_id.startswith("mcp:priya:")
    assert "; trace: " in traced_out["ask_team_memory"]
    for name, _ in TRACED_CALLS:
        if name != "rate_answer":
            assert _strip_trace(traced_out[name]) == _strip_trace(noop_out[name]), name
    ask_root = rec.roots("mcp.ask_team_memory")[0]
    assert any(s.name == "search.ask" for s in rec.descendants(ask_root))
