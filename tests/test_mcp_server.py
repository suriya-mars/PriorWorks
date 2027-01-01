import asyncio
import json

import pytest

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.mcp_server import build_server
from team_memory.mcp_server import MAX_TOOL_CHARS
from team_memory.models import Event, EventType, Session, Status
from team_memory.store import Store

from evals.eval_mcp_server import long_session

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


# ------------------------------------------------------------- size cap and paging (PLAN §11.6)
@pytest.fixture(scope="module")
def marathon(tmp_path_factory):
    from team_memory.extractor import extract_session

    store = Store(tmp_path_factory.mktemp("long") / "t.db")
    load_dummy_sessions(store, [long_session("s-long", "rohit", rounds=60)])
    extract_session(store, "s-long")
    yield store
    store.close()


def _one_event(store, content, **kw):
    store.upsert_session(Session(id="s-one", developer_id="rohit", project="PaymentAPI", share="team"))
    store.add_event(Event(session_id="s-one", developer_id="rohit", project="PaymentAPI",
                          type=kw.pop("type", EventType.PROMPT), content=content, **kw))


def test_small_results_are_untouched(seeded):
    out = json.loads(call(srv(seeded), "get_problem_history", {"problem": "database connection timeout"}))
    assert "truncated" not in out and not any(k.endswith("_omitted") for m in out["matches"] for k in m)
    out = json.loads(call(srv(seeded), "get_session_timeline", {"session_id": "sess-rohit-db-timeout"}))
    assert out["next_seq"] is None and out["total_events"] == len(out["events"])


def test_long_lists_are_cut_with_counts(marathon):
    text = call(srv(marathon), "get_problem_history", {"problem": "ledger reconciliation deadlock"})
    m = json.loads(text)["matches"][0]
    assert len(json.dumps(json.loads(text))) <= MAX_TOOL_CHARS
    assert [a["number"] for a in m["attempts"]] == [1, 2, 56, 57, 58, 59, 60] and m["attempts_omitted"] == 53
    assert len(m["files"]) == 10 and m["files_omitted"] == 50
    assert m["commits"][-1] == f"{60:07x}" and m["commits_omitted"] == 10
    assert m["evidence_omitted"]["files"] == 50


def test_activity_drops_trailing_events_and_says_how_to_continue(marathon):
    args = {"developer": "rohit", "limit": 200}
    text = call(srv(marathon), "get_developer_activity", args)
    out = json.loads(text)
    assert len(json.dumps(out)) <= MAX_TOOL_CHARS
    assert out["truncated"] is True and "since" in out["note"] and out["count"] == len(out["events"]) < 200
    again = json.loads(call(srv(marathon), "get_developer_activity", {**args, "since": out["events"][-1]["ts"]}))
    assert again["events"][0]["seq"] == out["events"][-1]["seq"]


@pytest.mark.parametrize("limit", [1, 9, 100, 5000, -3])
def test_paging_visits_every_event_once(marathon, limit):
    want = [e.seq for e in marathon.get_events("s-long")]
    got, seq = [], 1 if limit != 1 else want[-15]
    want = [s for s in want if s >= seq]
    while seq is not None:
        text = call(srv(marathon), "get_session_timeline", {"session_id": "s-long", "from_seq": seq, "limit": limit})
        page = json.loads(text)
        assert page["events"] and len(page["events"]) <= max(1, min(limit, 100))
        assert len(json.dumps(page)) <= MAX_TOOL_CHARS
        got += [e["seq"] for e in page["events"]]
        seq = page["next_seq"]
        if limit < 1 and len(got) >= 5:
            want = want[:len(got)]
            break
    assert got == want


def test_paging_past_the_end(marathon):
    out = json.loads(call(srv(marathon), "get_session_timeline", {"session_id": "s-long", "from_seq": 10**6}))
    assert out["events"] == [] and out["next_seq"] is None and out["total_events"] > 200


def test_event_content_clipped_in_pages_and_full_alone(team_store):
    _one_event(team_store, "x" * 5000)
    s = srv(team_store)
    event = json.loads(call(s, "get_session_timeline", {"session_id": "s-one"}))["events"][0]
    assert len(event["content"]) == 1500 and event["content_truncated"] is True
    event = json.loads(call(s, "get_session_timeline", {"session_id": "s-one", "limit": 1}))["events"][0]
    assert len(event["content"]) == 5000 and "content_truncated" not in event


@pytest.mark.parametrize("content", ["y" * 200_000, "\u0928\u092e \U0001f600" * 20_000, '"\n' * 50_000])
def test_one_huge_event_never_breaks_the_cap(team_store, content):
    _one_event(team_store, content, type=EventType.COMMAND, command=content, status=Status.OK)
    _one_event(team_store, content)
    s = srv(team_store)
    out = json.loads(call(s, "get_session_timeline", {"session_id": "s-one", "limit": 1}))
    assert MAX_TOOL_CHARS * 0.9 < len(json.dumps(out)) <= MAX_TOOL_CHARS
    assert out["events"][0]["content_truncated"] is True and out["next_seq"] == 2
    for name, args in (("get_developer_activity", {"developer": "rohit"}),
                       ("get_session_timeline", {"session_id": "s-one"}),
                       ("get_session_timeline", {"session_id": content}),
                       ("get_related_sessions", {"file_path": content[:12_000]}),
                       ("compare_implementations", {"developer1": "a", "developer2": "b", "topic": content})):
        assert len(json.dumps(json.loads(call(s, name, args)))) <= MAX_TOOL_CHARS, name


def test_ask_is_cut_at_a_line_end_and_keeps_its_footer(seeded, monkeypatch):
    from team_memory.search import Answer, SearchEngine

    long = Answer("search", "\n".join(f"- line {i} of the answer" for i in range(5000)),
                  [f"sess-{i}" for i in range(30)], {})
    monkeypatch.setattr(SearchEngine, "ask", lambda self, requester, question: long)
    text = call(srv(seeded), "ask_team_memory", {"question": "x"})
    assert len(text) <= MAX_TOOL_CHARS and "(Answer cut to fit." in text
    assert text.endswith("sess-19, +10 more_") and "_intent: search; sessions: sess-0" in text
    assert text.split("\n\n(Answer cut")[0].endswith("of the answer")


def test_cap_holds_with_the_trace_id(marathon):
    from team_memory import observability

    observability.set_tracer(observability.RecordingTracer())
    for name, args in (("get_session_timeline", {"session_id": "s-long", "limit": 100}),
                       ("get_developer_activity", {"developer": "rohit", "limit": 200})):
        out = json.loads(call(srv(marathon), name, args))
        assert "trace_id" in out and len(json.dumps(out)) <= MAX_TOOL_CHARS


def test_running_session_is_labelled_and_private_one_hidden(team_store):
    load_dummy_sessions(team_store, [long_session("s-live", "rohit", 2, ended=False),
                                     long_session("s-hidden", "meera", 2, ended=False, share="private")])
    s = srv(team_store)
    ask = call(s, "ask_team_memory", {"question": "Has anyone already solved the ledger reconciliation deadlock?"})
    assert "Rohit is working on this now" in ask and "s-hidden" not in ask
    for name, args, key in (("search_team_memory", {"query": "ledger deadlock"}, "results"),
                            ("get_decision_history", {"feature": "ledger advisory lock"}, "decisions"),
                            ("get_problem_history", {"problem": "ledger deadlock"}, "matches")):
        rows = json.loads(call(s, name, args))[key]
        assert [r["session_id"] for r in rows] == ["s-live"] and rows[0]["in_progress"] is True, name
        assert rows[0]["last_update"]
    assert json.loads(call(s, "get_session_timeline", {"session_id": "s-live"}))["session"]["in_progress"] is True
    assert "error" in json.loads(call(s, "get_session_timeline", {"session_id": "s-hidden"}))
    assert "in progress" in s.instructions and "next_seq" in s.instructions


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


# ---------------------------------------------------------------- reading less, dates (§11.8)
def test_reminder_after_five_pages_of_one_session(marathon, monkeypatch):
    import time as real_time

    from team_memory import mcp_server

    clock = [1000.0]
    monkeypatch.setattr(mcp_server.time, "monotonic", lambda: clock[0])
    assert mcp_server.time is real_time
    server = srv(marathon)
    sid = next(s.id for s in marathon.list_sessions("priya") if len(marathon.get_events(s.id)) > 200)

    def page(from_seq=1):
        text = call(server, "get_session_timeline", {"session_id": sid, "from_seq": from_seq, "limit": 100})
        assert len(text) <= MAX_TOOL_CHARS
        return json.loads(text)

    assert all("notice" not in page() for _ in range(4))
    fifth = page()
    assert "5 pages" in fifth["notice"] and fifth["events"], "a reminder, not a limit"
    assert "6 pages" in page()["notice"]
    last = marathon.get_events(sid)[-1].seq
    assert "notice" not in page(last), "nothing left to read"
    clock[0] += 601
    assert "notice" not in page(), "a new question later starts again"


def test_citation_can_be_opened_directly(marathon):
    sid = next(s.id for s in marathon.list_sessions("priya") if len(marathon.get_events(s.id)) > 200)
    out = json.loads(call(srv(marathon), "get_session_timeline", {"session_id": sid, "from_seq": 120, "limit": 1}))
    assert [e["seq"] for e in out["events"]] == [120]


def test_instructions_ask_to_read_little():
    pass_text = srv(Store(":memory:")).instructions
    assert "from_seq=115" in pass_text and "Start from the summary" in pass_text and "time zone is UTC" in pass_text
    assert "until it is null" not in pass_text


def test_activity_accepts_plain_dates(seeded):
    server = srv(seeded)
    day = json.loads(call(server, "get_developer_activity",
                          {"developer": "rohit", "since": "2026-12-20", "until": "2026-12-20", "limit": 200}))
    assert day["count"] > 0 and {e["ts"][:10] for e in day["events"]} == {"2026-12-20"}
    bad = json.loads(call(server, "get_developer_activity", {"developer": "rohit", "since": "13th December"}))
    assert "2026-12-13" in bad["error"]


def test_bad_time_zone_stops_the_server_with_a_clear_message(tmp_path, monkeypatch, capsys):
    from team_memory import mcp_server

    monkeypatch.setenv("TEAM_MEMORY_DB", str(tmp_path / "z.db"))
    monkeypatch.setenv("TEAM_MEMORY_TIMEZONE", "Asia/Nowhere")
    assert mcp_server.main() == 1
    assert "TEAM_MEMORY_TIMEZONE" in capsys.readouterr().err
