import io
import json

import pytest

from team_memory import collector, dummy_data
from team_memory.collector import classify_command, handle_hook, load_dummy_sessions
from team_memory.models import EventType, Status

BASE = {"session_id": "s1", "cwd": "C:/work/rohit/PaymentAPI", "transcript_path": "x.jsonl"}


def _hook(store, **kw):
    return handle_hook(store, {**BASE, **kw}, developer="rohit", project="PaymentAPI", share="team")


def test_prompt_creates_session_and_title(store):
    evs = _hook(store, hook_event_name="UserPromptSubmit", prompt="Why is the query slow?\nmore")
    assert [e.type for e in evs] == [EventType.PROMPT]
    s = store.get_session("s1")
    assert s.developer_id == "rohit" and s.share == "team" and s.title == "Why is the query slow?"
    assert store.get_developer("rohit") is not None


def test_bash_classification():
    assert classify_command("pytest tests -q", "3 passed", False)[:2] == (EventType.TEST_RUN, Status.OK)
    assert classify_command("pytest", "1 failed, 2 passed", False)[:2] == (EventType.TEST_RUN, Status.FAILED)
    assert classify_command("npm test -- Login", "Tests: 1 failed, 3 passed", False)[1] == Status.FAILED
    assert classify_command("npx jest x", "Tests: 3 passed, 3 total", False)[:2] == (EventType.TEST_RUN, Status.OK)
    t, s, meta = classify_command('git commit -am "x"', "[main 3f9a2c1] x\n 1 file changed", False)
    assert (t, s, meta) == (EventType.COMMIT, Status.OK, {"commit_hash": "3f9a2c1"})
    assert classify_command("ls -la", "total 0", False)[:2] == (EventType.COMMAND, Status.OK)
    assert classify_command("docker compose up", "boom", True)[1] == Status.FAILED


def test_tool_events(store):
    _hook(store, hook_event_name="PostToolUse", tool_name="Edit",
          tool_input={"file_path": "C:\\work\\rohit\\PaymentAPI\\app\\db.py", "old_string": "a", "new_string": "b"},
          tool_response={"success": True})
    _hook(store, hook_event_name="PostToolUseFailure", tool_name="Bash",
          tool_input={"command": "pytest tests/load"}, error="Exit code 1\nE   sqlalchemy.exc.TimeoutError: QueuePool")
    _hook(store, hook_event_name="PostToolUse", tool_name="Read", tool_input={"file_path": "x"}, tool_response={})
    _hook(store, hook_event_name="PostToolUseFailure", tool_name="WebFetch", tool_input={}, error="403")
    evs = store.get_events("s1")
    assert [e.type for e in evs] == [EventType.FILE_EDIT, EventType.TEST_RUN, EventType.ERROR]
    assert evs[0].file_path == "app/db.py"
    assert evs[1].status == Status.FAILED and "QueuePool" in evs[1].content


def test_stop_and_session_end(store):
    _hook(store, hook_event_name="Stop", last_assistant_message="Done.")
    _hook(store, hook_event_name="Stop", last_assistant_message="Done.")  # duplicate turn end ignored
    _hook(store, hook_event_name="SessionEnd", reason="exit", _ts="2026-12-20T10:00:00+00:00")
    evs = store.get_events("s1")
    assert [e.type for e in evs] == [EventType.ASSISTANT, EventType.SESSION_END]
    assert store.get_session("s1").ended_at == "2026-12-20T10:00:00+00:00"


def test_stop_falls_back_to_transcript(store, tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text("\n".join(json.dumps(x) for x in [
        {"type": "user", "message": {"content": "hi"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "From transcript"}]}},
    ]), encoding="utf-8")
    evs = _hook(store, hook_event_name="Stop", transcript_path=str(t))
    assert evs[0].content == "From transcript"


def test_redaction_before_storage(store):
    _hook(store, hook_event_name="UserPromptSubmit", prompt="my key is sk_live_51HxYzAbCdEfGhIjKlMnOp")
    _hook(store, hook_event_name="PostToolUse", tool_name="Bash",
          tool_input={"command": "export TOKEN=ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"},
          tool_response={"stdout": "", "stderr": ""})
    blob = repr([e.to_dict() for e in store.get_events("s1")])
    assert "sk_live_51" not in blob and "ghp_aB3" not in blob
    assert store.get_events("s1")[0].meta["redactions"]


_TOKEN = "ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"
_KEY = "-----BEGIN RSA PRIVATE KEY-----\n" + "\n".join(f"KEYBODY{i:04d}" for i in range(40)) + \
       "\n-----END RSA PRIVATE KEY-----"


def _payload(kind, text):
    if kind == "bash":
        return {"hook_event_name": "PostToolUse", "tool_name": "Bash", "tool_input": {"command": "cat log"},
                "tool_response": {"stdout": text, "stderr": ""}}
    if kind == "bash_failed":
        return {"hook_event_name": "PostToolUseFailure", "tool_name": "Bash", "tool_input": {"command": "cat log"},
                "error": text}
    if kind == "error":
        return {"hook_event_name": "PostToolUseFailure", "tool_name": "WebFetch", "tool_input": {}, "error": text}
    if kind == "stop":
        return {"hook_event_name": "Stop", "last_assistant_message": text}
    tool_input = {
        "Write": {"content": text},
        "Edit": {"old_string": "", "new_string": text},
        "MultiEdit": {"edits": [{"old_string": "", "new_string": text}]},
        "NotebookEdit": {"new_source": text},
    }[kind]
    return {"hook_event_name": "PostToolUse", "tool_name": kind, "tool_input": {"file_path": "a.txt", **tool_input}}


@pytest.mark.parametrize("kind,limit", [
    ("bash", 4000), ("bash_failed", 4000), ("error", 4000), ("stop", 4000),
    ("Write", 1500), ("Edit", 1500), ("MultiEdit", 1500), ("NotebookEdit", 1500)])
@pytest.mark.parametrize("secret,pieces", [(_TOKEN, ["aB3dE5gH", "A9cE1gI3"]), (_KEY, ["KEYBODY"])])
@pytest.mark.parametrize("side", ["head", "tail"])
def test_secret_on_the_clip_boundary_is_redacted(store, kind, limit, secret, pieces, side):
    near, far = "x " * (limit // 4 - len(secret) // 4), "y " * limit  # the cut falls inside the secret
    text = f"{near} {secret} {far}" if side == "head" else f"{far} {secret} {near}"
    [ev] = _hook(store, **_payload(kind, text))
    assert "[truncated]" in ev.content and len(ev.content) < limit + 50
    assert not [p for p in pieces if p in ev.content]
    assert ev.meta["redactions"]


def test_file_and_transcript_paths_are_redacted(store):
    _hook(store, hook_event_name="PostToolUse", tool_name="Write", transcript_path=f"C:/t/{_TOKEN}.jsonl",
          tool_input={"file_path": f"C:\\work\\rohit\\PaymentAPI\\conf\\{_TOKEN}.txt", "content": "x"})
    [ev] = store.get_events("s1")
    assert ev.file_path == "conf/[REDACTED:github_token].txt" and ev.meta["redactions"] == ["github_token"]
    assert _TOKEN not in store.get_session("s1").transcript_path


def test_team_full_records_nothing(team_store):
    evs = handle_hook(team_store, {**BASE, "session_id": "x", "hook_event_name": "UserPromptSubmit",
                                   "prompt": "hi"}, developer="extra-dev", project="PaymentAPI")
    assert evs == [] and team_store.get_session("x") is None


def test_defaults_from_env(store, monkeypatch):
    monkeypatch.setenv("TEAM_MEMORY_DEVELOPER", "Sunil")
    monkeypatch.delenv("TEAM_MEMORY_SHARE", raising=False)
    monkeypatch.delenv("TEAM_MEMORY_PROJECT", raising=False)
    handle_hook(store, {**BASE, "hook_event_name": "UserPromptSubmit", "prompt": "hi"})
    s = store.get_session("s1")
    assert (s.developer_id, s.project, s.share) == ("sunil", "PaymentAPI", "private")


def test_load_dummy_sessions(store):
    n = load_dummy_sessions(store)
    assert n > 100
    assert store.team_size() == 20
    assert store.get_session("sess-meera-private-stripe").share == "private"
    commits = [e for e in store.get_events("sess-sunil-jwt") if e.type == EventType.COMMIT]
    assert commits[0].meta["commit_hash"] == "3f9a2c1"


def test_main_never_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("TEAM_MEMORY_DB", str(tmp_path / "m.db"))
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert collector.main() == 0
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**BASE, "hook_event_name": "UserPromptSubmit",
                                                               "prompt": "hello"})))
    assert collector.main() == 0


# ---------------------------------------------------------------- tracing coverage (PLAN §10.8)
def test_each_handle_call_is_one_collector_hook_root(store):
    from team_memory import observability

    rec = observability.RecordingTracer()
    observability.set_tracer(rec)
    payloads = [
        {**BASE, "hook_event_name": "UserPromptSubmit", "prompt": "Why is the query slow?"},
        {**BASE, "hook_event_name": "PostToolUse", "tool_name": "Bash", "tool_input": {"command": "pytest -q"},
         "tool_response": {"stdout": "3 passed"}},
        {**BASE, "hook_event_name": "PostToolUse", "tool_name": "Read", "tool_input": {"file_path": "a.py"}},
        {**BASE, "hook_event_name": "Stop", "last_assistant_message": "Done."},
        {**BASE, "hook_event_name": "Stop", "last_assistant_message": "Done."},  # duplicate: skipped
    ]
    for i, p in enumerate(payloads, start=1):
        handle_hook(store, p, developer="rohit", project="PaymentAPI", share="team")
        roots = rec.roots("collector.hook")
        assert len(roots) == i and len(rec.roots()) == i
    last = rec.roots("collector.hook")[-1]
    assert last.user_id == "rohit" and last.session_id == "s1" and last.tags == ["collector", "Stop"]
    assert last.metadata["duplicates_skipped"] == 1 and last.metadata["events_written"] == 0
    assert rec.roots("collector.hook")[1].metadata["events_written"] == 1
    assert collector.draft_count(payloads[1]) == 1 and collector.draft_count(payloads[2]) == 0


# ---------------------------------------------------------------- live summaries (PLAN 11.4)
def _main(monkeypatch, **payload):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**BASE, **payload})))
    return collector.main()


@pytest.fixture
def main_db(monkeypatch, tmp_path):
    from team_memory.store import Store

    monkeypatch.setenv("TEAM_MEMORY_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TEAM_MEMORY_DEVELOPER", "rohit")
    monkeypatch.delenv("TEAM_MEMORY_LLM_API_KEY", raising=False)
    with Store(tmp_path / "m.db") as s:
        yield s


def test_main_refreshes_the_summary_on_stop_and_session_end(monkeypatch, main_db):
    _main(monkeypatch, hook_event_name="UserPromptSubmit", prompt="Why is the query slow?")
    assert main_db.get_decision("s1") is None
    _main(monkeypatch, hook_event_name="Stop", last_assistant_message="I'll add an index.")
    rec = main_db.get_decision("s1")
    assert (rec.live, rec.through_seq, rec.problem) == (True, 2, "Why is the query slow?")
    _main(monkeypatch, hook_event_name="PostToolUse", tool_name="Edit",
          tool_input={"file_path": "a.py", "old_string": "a", "new_string": "b"})
    assert main_db.get_decision("s1").through_seq == 2  # only replies refresh it
    _main(monkeypatch, hook_event_name="SessionEnd", reason="exit")
    rec = main_db.get_decision("s1")
    assert (rec.live, rec.through_seq, rec.files) == (False, 4, ["a.py"])


@pytest.mark.parametrize("hook", ["Stop", "SessionEnd"])
def test_summary_failure_keeps_events_and_exit_code(monkeypatch, main_db, capsys, hook):
    from team_memory import extractor

    def boom(*a, **k):
        raise RuntimeError("summary broke")

    monkeypatch.setattr(extractor, "refresh_summary", boom)
    assert _main(monkeypatch, hook_event_name=hook, last_assistant_message="Done.", reason="exit") == 0
    assert len(main_db.get_events("s1")) == 1
    out = capsys.readouterr()
    assert out.out == "" and "summary broke" in out.err


def test_stop_never_calls_the_llm(monkeypatch, main_db):
    from team_memory import extractor

    calls = []
    monkeypatch.setenv("TEAM_MEMORY_LLM_API_KEY", "fake-key")
    monkeypatch.setattr(extractor, "llm_extract", lambda s, e, **k: calls.append(1) or extractor.heuristic_extract(s, e))
    _main(monkeypatch, hook_event_name="UserPromptSubmit", prompt="Fix it")
    _main(monkeypatch, hook_event_name="Stop", last_assistant_message="Done.")
    assert calls == []
    _main(monkeypatch, hook_event_name="SessionEnd", reason="exit")
    assert calls == [1]
