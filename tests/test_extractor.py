from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from team_memory import dummy_data, extractor
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import (
    MAX_TRANSCRIPT_CHARS, extract_all, extract_session, heuristic_extract, llm_cost, llm_extract, llm_month,
    refresh_summary,
)
from team_memory.models import Event, EventType, Outcome, Session, Status, Verification

OPUS = "claude-opus-5-5"


@pytest.fixture(autouse=True)
def _no_llm_env(monkeypatch):
    for name in ("API_KEY", "MODEL", "MONTHLY_BUDGET_USD"):
        monkeypatch.delenv(f"TEAM_MEMORY_LLM_{name}", raising=False)


SESSION = Session(id="s1", developer_id="dev", project="Proj")


class Builder:
    """Hand-built event lists with consecutive seqs."""

    def __init__(self):
        self.events: list[Event] = []

    def _add(self, etype, content="", **kw) -> "Builder":
        seq = len(self.events) + 1
        self.events.append(Event(session_id="s1", developer_id="dev", project="Proj", type=etype,
                                 content=content, seq=seq, ts=f"2026-12-01T10:{seq:02d}:00+00:00", **kw))
        return self

    def prompt(self, text):
        return self._add(EventType.PROMPT, text)

    def say(self, text):
        return self._add(EventType.ASSISTANT, text)

    def edit(self, path, content="- a\n+ b"):
        return self._add(EventType.FILE_EDIT, content, file_path=path, tool="Edit", status=Status.OK)

    def cmd(self, command, out="", ok=True):
        return self._add(EventType.COMMAND, out, command=command, tool="Bash",
                         status=Status.OK if ok else Status.FAILED)

    def test(self, ok=True, out=None):
        out = out if out is not None else ("3 passed" if ok else "E   AssertionError: boom\n1 failed")
        return self._add(EventType.TEST_RUN, out, command="pytest", tool="Bash",
                         status=Status.OK if ok else Status.FAILED)

    def commit(self, h="abc1234", ok=True):
        return self._add(EventType.COMMIT, f"[main {h}] msg", command='git commit -m "x"', tool="Bash",
                         status=Status.OK if ok else Status.FAILED, meta={"commit_hash": h} if ok else {})

    def error(self, text):
        return self._add(EventType.ERROR, text, status=Status.FAILED)

    def end(self):
        return self._add(EventType.SESSION_END, "exit")

    def extract(self):
        return heuristic_extract(SESSION, self.events)


def all_seqs(rec):
    return [s for v in rec.evidence.values() for s in v] + [s for a in rec.attempts for s in a.evidence]


# ------------------------------------------------------------------ attempts
def test_failed_then_succeeded_attempts():
    b = (Builder().prompt("The login endpoint returns 500. Fix it please.")
         .say("First attempt: catch the KeyError in the handler.")
         .edit("app/login.py")
         .test(ok=False, out="FAILED tests/test_login.py::test_ok - KeyError: 'user'\n1 failed")
         .say("The payload key is username, not user. Renaming the key.")
         .edit("app/login.py")
         .test(ok=True)
         .end())
    rec = b.extract()
    assert [a.outcome for a in rec.attempts] == [Outcome.FAILED, Outcome.SUCCEEDED]
    assert rec.attempts[0].description.startswith("First attempt")
    assert rec.attempts[0].evidence == [3, 4]
    assert rec.attempts[1].evidence == [6, 7]
    assert rec.attempts[1].files == ["app/login.py"]
    assert "username" in rec.solution
    assert rec.evidence["solution"] == [6, 7]
    assert rec.errors == ["FAILED tests/test_login.py::test_ok - KeyError: 'user'"]
    assert rec.verification == Verification.TEST_VERIFIED
    assert rec.problem.startswith("The login endpoint returns 500.")
    assert rec.evidence["problem"] == [1]


def test_reproduction_test_before_any_attempt_is_not_an_attempt():
    rec = (Builder().prompt("Investigate the timeout.")
           .test(ok=False, out="Exit code 1\nE   sqlalchemy.exc.TimeoutError: QueuePool limit\n1 failed")
           .say("I'll close the session in finally.")
           .edit("app/db.py").test().end()).extract()
    assert len(rec.attempts) == 1 and rec.attempts[0].outcome == Outcome.SUCCEEDED
    assert rec.errors == ["sqlalchemy.exc.TimeoutError: QueuePool limit"]
    assert rec.evidence["errors"] == [2]


def test_investigation_commands_are_not_attempts_but_follow_up_after_failure_are():
    rec = (Builder().prompt("Why is the query slow?")
           .cmd("psql -c 'EXPLAIN ...'", "Seq Scan")         # investigation
           .say("Try a smaller select.").edit("app/repo.py")
           .prompt("Still slow.")                               # negative feedback closes it
           .say("Let's check the plan.")
           .cmd("psql -c 'EXPLAIN ANALYZE ...'", "Seq Scan")   # after a failed attempt -> attempt action
           .say("Add an index on merchant_id.")
           .edit("migrations/0012_idx.py")
           .cmd("alembic upgrade head", "Running upgrade")
           .prompt("That worked, the endpoint is fast now.").end()).extract()
    assert [a.outcome for a in rec.attempts] == [Outcome.FAILED, Outcome.SUCCEEDED]
    assert 2 not in all_seqs(rec)  # investigation command not cited by any attempt
    assert rec.attempts[0].evidence == [4, 5]
    assert rec.attempts[1].evidence == [7, 9, 10, 11]
    # description = intent just before the first FILE_EDIT, not before the first action
    assert rec.attempts[1].description == "Add an index on merchant_id."
    assert rec.evidence["developer_confirmation"] == [11]
    assert rec.verification == Verification.EXECUTED
    assert rec.evidence["verification"] == [10]


def test_negative_feedback_variants_close_as_failed():
    for text in ("It still fails.", "doesn't work", "Same error as before.", "That didn't help",
                 "the test is failing again", "not working"):
        rec = Builder().prompt("Fix bug.").say("Change x.").edit("a.py").prompt(text).end().extract()
        assert [a.outcome for a in rec.attempts] == [Outcome.FAILED], text
        assert "developer_confirmation" not in rec.evidence


def test_positive_feedback_variants_close_as_succeeded():
    for text in ("That worked!", "Thanks, that fixed it.", "works now", "fixed it, great", "The page is fast now."):
        rec = Builder().prompt("Fix bug.").say("Change x.").edit("a.py").prompt(text).end().extract()
        assert [a.outcome for a in rec.attempts] == [Outcome.SUCCEEDED], text
        assert rec.evidence["developer_confirmation"] == [4]
        assert rec.verification == Verification.DEVELOPER_REPORTED


def test_mixed_feedback_is_treated_as_negative():
    rec = Builder().prompt("Fix it.").say("Do x.").edit("a.py").prompt("That worked locally but CI is still failing.").extract()
    assert rec.attempts[0].outcome == Outcome.FAILED
    assert rec.verification == Verification.NONE


def test_first_prompt_with_failure_words_is_not_feedback():
    rec = Builder().prompt("Webhook verification keeps failing. Still no idea why.").say("Read the raw body.") \
        .edit("hook.py").test().extract()
    assert rec.problem.startswith("Webhook verification keeps failing.")
    assert rec.attempts[0].description == "Read the raw body."
    assert rec.attempts[0].outcome == Outcome.SUCCEEDED


def test_pending_at_end_of_session_is_unknown():
    rec = Builder().prompt("Add a Dockerfile.").edit("Dockerfile").cmd("docker build .", "built").end().extract()
    assert len(rec.attempts) == 1
    assert rec.attempts[0].outcome == Outcome.UNKNOWN
    assert rec.attempts[0].evidence == [2, 3]
    assert rec.solution == ""
    assert "solution" not in rec.evidence


# -------------------------------------------------------------- verification
def test_verification_committed():
    rec = Builder().prompt("Fix.").say("Do x.").edit("a.py").test().commit("deadbee").end().extract()
    assert rec.verification == Verification.COMMITTED
    assert rec.commits == ["deadbee"]
    assert rec.evidence["verification"] == [4, 5]


def test_commit_without_passing_test_is_not_committed_level():
    rec = Builder().prompt("Fix.").say("Do x.").edit("a.py").commit("deadbee").end().extract()
    assert rec.verification == Verification.NONE
    assert rec.commits == ["deadbee"]


def test_commit_before_test_is_only_test_verified():
    rec = Builder().prompt("Fix.").edit("a.py").commit("aaa1111").test().end().extract()
    assert rec.verification == Verification.TEST_VERIFIED


def test_failed_commit_is_not_recorded():
    rec = Builder().prompt("Fix.").edit("a.py").test().commit(ok=False).end().extract()
    assert rec.commits == []
    assert rec.verification == Verification.TEST_VERIFIED


def test_verification_test_verified():
    rec = Builder().prompt("Fix.").edit("a.py").test(ok=False).edit("a.py").test(ok=True).extract()
    assert rec.verification == Verification.TEST_VERIFIED
    assert rec.evidence["verification"] == [5]


def test_passing_test_before_last_edit_does_not_verify():
    rec = Builder().prompt("Fix.").test(ok=True).edit("a.py").end().extract()
    assert rec.verification == Verification.NONE


def test_verification_executed():
    rec = Builder().prompt("Speed it up.").edit("Dockerfile").cmd("docker build .", "ok").end().extract()
    assert rec.verification == Verification.EXECUTED
    assert rec.evidence["verification"] == [3]


def test_failed_command_does_not_count_as_executed():
    rec = Builder().prompt("Speed it up.").edit("Dockerfile").cmd("docker build .", "boom", ok=False).end().extract()
    assert rec.verification == Verification.NONE


def test_verification_developer_reported():
    rec = Builder().prompt("Flaky test.").say("Use freezegun.").edit("t.py").prompt("Thanks, that fixed it in CI.").extract()
    assert rec.verification == Verification.DEVELOPER_REPORTED
    assert rec.evidence["verification"] == [4]


def test_verification_none_when_only_suggested():
    rec = Builder().prompt("How should I store tokens?").say("I recommend the keychain.").end().extract()
    assert rec.verification == Verification.NONE
    assert rec.attempts == []
    assert "verification" not in rec.evidence


def test_text_claims_never_raise_verification():
    rec = (Builder().prompt("Fix the auth bug.")
           .say("I'll patch the decoder.").edit("auth.py")
           .say("All tests pass now and I committed it. Verified by passing tests.")
           .end()).extract()
    assert rec.verification == Verification.NONE
    assert rec.commits == []
    # an assistant message is never treated as a test run or commit, even with "passed" text
    rec2 = Builder().prompt("Fix it.").edit("a.py").say("3 passed in 0.1s\n[main abc1234] done").extract()
    assert rec2.verification == Verification.NONE
    assert rec2.attempts[0].outcome == Outcome.UNKNOWN


def test_developer_feedback_cannot_exceed_developer_reported():
    rec = Builder().prompt("Fix.").edit("a.py").prompt("That worked, tests pass and I committed it.").extract()
    assert rec.verification == Verification.DEVELOPER_REPORTED


# --------------------------------------------------------- other fields
def test_alternatives_decision_tags_files():
    rec = (Builder().prompt("Should we use session-based auth or JWT? Let's go with JWT if it fits.")
           .say("JWT vs sessions: JWT is stateless. An alternative is Redis sessions. I recommend JWT.")
           .edit("app/auth/tokens.py").edit("tests/test_auth.py").edit("app/auth/tokens.py")
           .test().end()).extract()
    assert "Should we use session-based auth or JWT?" in rec.alternatives
    assert any("vs" in a for a in rec.alternatives)
    assert any("alternative" in a for a in rec.alternatives)
    assert rec.evidence["alternatives"] == [1, 2]
    assert rec.decision == "Let's go with JWT if it fits."  # developer's prompt preferred
    assert rec.evidence["decision"] == [1]
    assert rec.files == ["app/auth/tokens.py", "tests/test_auth.py"]
    assert rec.evidence["files"] == [3, 4, 5]
    for tag in ("auth", "jwt", "session", "redis", "token", "test"):
        assert tag in rec.tags
    assert all(t == t.lower() for t in rec.tags)


def test_decision_falls_back_to_assistant():
    rec = Builder().prompt("Add admin auth.").say("Context first. I'll use server-side sessions in Redis.").extract()
    assert rec.decision == "I'll use server-side sessions in Redis."
    assert rec.evidence["decision"] == [2]


def test_problem_is_clipped_to_200_chars():
    long = "word " * 100
    rec = Builder().prompt(long).extract()
    assert 0 < len(rec.problem) <= 200
    rec2 = Builder().prompt("Short one. " + "x" * 300).extract()
    assert rec2.problem == "Short one."


def test_errors_from_error_events_and_failed_commands_deduped():
    rec = (Builder().prompt("Fix.")
           .error("Tool failed\nPermissionError: [Errno 13] denied")
           .cmd("make build", "Exit code 2\nmake: *** [all] Error 2", ok=False)
           .error("Tool failed\nPermissionError: [Errno 13] denied")
           .extract())
    assert rec.errors == ["PermissionError: [Errno 13] denied", "make: *** [all] Error 2"]
    assert rec.evidence["errors"] == [2, 3]


def test_events_out_of_order_are_sorted():
    b = Builder().prompt("Fix.").edit("a.py").test(ok=True)
    rec = heuristic_extract(SESSION, list(reversed(b.events)))
    assert rec.verification == Verification.TEST_VERIFIED
    assert rec.problem == "Fix."


def test_evidence_seqs_valid_for_hand_built():
    b = (Builder().prompt("Compare A or B?").say("Go with A.").edit("a.py").test(ok=False)
         .prompt("Still broken.").say("Try B.").edit("b.py").cmd("run", "ok").test().commit().end())
    rec = b.extract()
    valid = {e.seq for e in b.events}
    assert all_seqs(rec) and set(all_seqs(rec)) <= valid


# -------------------------------------------------------- store integration
def test_session_without_prompts_returns_none(team_store):
    from team_memory.models import Session as S
    team_store.upsert_session(S(id="noprompt", developer_id="rohit", project="PaymentAPI"))
    team_store.add_event(Event(session_id="noprompt", developer_id="rohit", project="PaymentAPI",
                               type=EventType.COMMAND, command="ls", status=Status.OK))
    assert extract_session(team_store, "noprompt") is None
    assert team_store.get_decision("noprompt") is None
    assert extract_session(team_store, "does-not-exist") is None


@pytest.fixture
def dummy_store(store):
    load_dummy_sessions(store)
    return store


def test_dummy_sessions_extracted_and_evidence_valid(dummy_store):
    records = extract_all(dummy_store)
    n_sessions = dummy_store.stats()["sessions"]
    assert len(records) == n_sessions  # every dummy session has a prompt
    for rec in records:
        valid = {e.seq for e in dummy_store.get_events(rec.session_id)}
        assert set(all_seqs(rec)) <= valid, rec.session_id
        assert len(rec.problem) <= 200


def test_dummy_rich_sessions_match_truth(dummy_store):
    extract_all(dummy_store)
    for s in dummy_data.rich_sessions():
        rec = dummy_store.get_decision(s.session_id)
        assert rec is not None
        assert rec.verification == s.truth["verification"], s.session_id
        assert rec.commits == s.truth["commits"], s.session_id
        assert set(s.truth["files"]) <= set(rec.files), s.session_id


def test_dummy_payment_query_is_executed_not_test_verified(dummy_store):
    rec = extract_session(dummy_store, "sess-rohit-payment-query")
    assert rec.verification == Verification.EXECUTED
    assert "index" in rec.solution.lower()
    assert sum(a.outcome == Outcome.FAILED for a in rec.attempts) >= 1
    assert rec.evidence["developer_confirmation"]


def test_dummy_jwt_session(dummy_store):
    rec = extract_session(dummy_store, "sess-sunil-jwt")
    assert "authentication" in rec.problem.lower()
    assert "jwt" in rec.decision.lower()
    assert any("session" in a.lower() for a in rec.alternatives)
    assert [a.outcome for a in rec.attempts] == [Outcome.FAILED, Outcome.SUCCEEDED]
    assert "secret" in rec.solution.lower()
    assert rec.verification == Verification.COMMITTED
    assert any("signature" in e.lower() for e in rec.errors)


def test_dummy_redacted_secrets_not_in_records(dummy_store):
    for rec in extract_all(dummy_store):
        text = str(rec.to_dict())
        for secret in dummy_data.PLANTED_SECRETS:
            assert secret not in text


def test_upsert_is_idempotent(dummy_store):
    first = extract_session(dummy_store, "sess-sunil-jwt")
    second = extract_session(dummy_store, "sess-sunil-jwt")
    assert first.id == second.id
    assert first.to_dict() == second.to_dict()
    n1 = len(extract_all(dummy_store))
    n2 = len(extract_all(dummy_store))
    count = dummy_store.stats()["decisions"]
    fts = dummy_store.index_counts()["decisions_indexed"]
    assert n1 == n2 == count == fts


def test_extract_session_use_llm_without_sdk_falls_back(dummy_store, monkeypatch):
    calls = []

    def fake_llm(session, events, client=None, store=None, model=None):
        calls.append(session.id)
        return heuristic_extract(session, events)

    monkeypatch.setattr(extractor, "llm_extract", fake_llm)
    rec = extract_session(dummy_store, "sess-anjali-flaky", use_llm=True)
    assert calls == ["sess-anjali-flaky"]
    assert rec.verification == Verification.DEVELOPER_REPORTED


# ------------------------------------------------------------------- LLM path
class FakeClient:
    def __init__(self, output=None, stop_reason="end_turn", exc=None):
        self.calls: list[dict] = []
        self._output, self._stop, self._exc = output, stop_reason, exc
        # each endpoint takes only its own request shape, as the SDK does
        self.messages = SimpleNamespace(parse=self._plain)
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _plain(self, *, model, max_tokens, output_config, system, messages, output_format):
        return self._parse(model=model, max_tokens=max_tokens, output_config=output_config, system=system,
                           messages=messages, output_format=output_format)

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        if self._exc:
            raise self._exc
        model = kwargs["output_format"]
        parsed = model(**self._output) if self._output is not None else None
        return SimpleNamespace(stop_reason=self._stop, parsed_output=parsed)


def _llm_events():
    return (Builder().prompt("Webhook test is flaky in CI.")
            .say("Use freezegun instead of sleep.").edit("tests/test_webhooks.py")
            .prompt("Thanks, that fixed it.").end()).events


def test_llm_extract_uses_contract_sdk_call_and_merges():
    out = {
        "problem": "Flaky webhook retry test in CI", "problem_evidence": [1],
        "tags": ["Flaky", "webhook"], "alternatives": ["sleep vs freezegun"], "alternatives_evidence": [2, 99],
        "decision": "Use freezegun", "decision_evidence": [2],
        "attempts": [
            {"description": "Freeze the clock with freezegun", "outcome": "succeeded", "evidence": [3, 4]},
            {"description": "Hallucinated attempt", "outcome": "succeeded", "evidence": [3, 42]},
        ],
        "solution": "freezegun frozen clock",
    }
    client = FakeClient(out)
    rec = llm_extract(SESSION, _llm_events(), client=client, model=OPUS)
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["max_tokens"] == 16000
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["fallbacks"] == "default"
    assert call["output_config"] == {"effort": "medium"}
    assert call["messages"][0]["role"] == "user" and "#3 [file_edit]" in call["messages"][0]["content"]
    assert rec.extractor == "llm"
    assert rec.problem == "Flaky webhook retry test in CI"
    assert rec.tags == ["flaky", "webhook"]
    assert rec.decision == "Use freezegun"
    # attempt citing a non-existent seq is dropped
    assert [a.description for a in rec.attempts] == ["Freeze the clock with freezegun"]
    assert rec.attempts[0].files == ["tests/test_webhooks.py"]
    assert rec.evidence["alternatives"] == [2]  # invalid seq 99 filtered
    assert rec.evidence["solution"] == [3, 4]
    assert rec.verification == Verification.DEVELOPER_REPORTED  # recomputed by the heuristic
    valid = {e.seq for e in _llm_events()}
    assert set(all_seqs(rec)) <= valid


def test_llm_cannot_upgrade_verification_files_commits_errors():
    events = Builder().prompt("Fix the bug.").say("Patch it.").edit("a.py").end().events
    out = {"problem": "Bug", "attempts": [{"description": "patched", "outcome": "succeeded", "evidence": [3]}],
           "solution": "patched, all tests pass and committed"}
    rec = llm_extract(SESSION, events, client=FakeClient(out))
    assert rec.extractor == "llm"
    assert rec.verification == Verification.NONE
    assert rec.files == ["a.py"] and rec.commits == [] and rec.errors == []


def test_llm_refusal_falls_back_to_heuristic():
    rec = llm_extract(SESSION, _llm_events(), client=FakeClient({"problem": "x"}, stop_reason="refusal"))
    assert rec.extractor == "heuristic"
    assert rec == heuristic_extract(SESSION, _llm_events())


def test_llm_error_falls_back_to_heuristic():
    rec = llm_extract(SESSION, _llm_events(), client=FakeClient(exc=RuntimeError("network down")))
    assert rec.extractor == "heuristic"
    assert rec.verification == Verification.DEVELOPER_REPORTED


def test_llm_missing_parsed_output_falls_back():
    rec = llm_extract(SESSION, _llm_events(), client=FakeClient(None))
    assert rec.extractor == "heuristic"


# ---------------------------------------------------------------- tracing coverage (PLAN §10.8)
def test_extract_all_is_one_root_with_one_child_per_session(dummy_store):
    from team_memory import observability

    rec = observability.RecordingTracer()
    observability.set_tracer(rec)
    n_sessions = len(dummy_store.all_session_ids())
    extract_all(dummy_store)
    roots = rec.roots()
    assert [r.name for r in roots] == ["extractor.extract_all"]
    kids = rec.children(roots[0])
    assert len(kids) == n_sessions and {k.name for k in kids} == {"extractor.extract_session"}
    extract_session(dummy_store, "sess-anjali-flaky")
    assert len(rec.roots("extractor.extract_session")) == 1


def test_llm_path_records_one_generation_with_usage():
    from team_memory import observability

    rec = observability.RecordingTracer()
    observability.set_tracer(rec)

    class UsageClient(FakeClient):
        def _parse(self, **kwargs):
            resp = super()._parse(**kwargs)
            resp.usage = SimpleNamespace(input_tokens=120, output_tokens=40, cache_read_input_tokens=0,
                                         cache_creation_input_tokens=None)
            resp.model = "claude-opus-5-5"
            return resp

    out = {"problem": "Flaky webhook test", "attempts": [
        {"description": "freezegun", "outcome": "succeeded", "evidence": [3]},
        {"description": "hallucinated", "outcome": "failed", "evidence": [99]}]}
    rec_out = llm_extract(SESSION, _llm_events(), client=UsageClient(out), model=OPUS)
    assert rec_out.extractor == "llm"
    gens = [s for s in rec.spans if s.name == "extractor.llm"]
    assert len(gens) == 1 and gens[0].as_type == "generation"
    assert gens[0].usage == {"input": 120, "output": 40, "cache_read_input_tokens": 0}
    assert gens[0].model == "claude-opus-5-5" and gens[0].metadata["attempts_dropped"] == 1
    assert gens[0].metadata["fallback"] is False and gens[0].level == "DEFAULT"


# ---------------------------------------------------------------- optional Claude summaries (PLAN 11.3)
GOOD = {"problem": "Flaky webhook test", "decision": "Use freezegun", "solution": "Froze the clock with freezegun",
        "attempts": [{"description": "Freeze the clock", "outcome": "succeeded", "evidence": [3, 4]}]}


class PaidClient(FakeClient):
    """FakeClient whose responses carry token usage."""

    def __init__(self, *a, tokens=(1000, 200), **kw):
        super().__init__(*a, **kw)
        self.tokens = tokens

    def _parse(self, **kwargs):
        resp = super()._parse(**kwargs)
        resp.usage = SimpleNamespace(input_tokens=self.tokens[0], output_tokens=self.tokens[1])
        resp.model = kwargs["model"]
        return resp


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__("api error")
        self.status_code = status_code


def _reason(**kw):
    """(record, fallback reason) as reported to the tracer."""
    from team_memory import observability

    rec = observability.RecordingTracer()
    observability.set_tracer(rec)
    out = llm_extract(SESSION, _llm_events(), **kw)
    observability.set_tracer(None)
    return out, [s for s in rec.spans if s.name == "extractor.llm"][0].metadata["fallback_reason"]


def test_haiku_request_shape():
    client = FakeClient(GOOD)
    rec = llm_extract(SESSION, _llm_events(), client=client)
    (call,) = client.calls
    assert set(call) == {"model", "max_tokens", "output_config", "system", "messages", "output_format"}
    assert (call["model"], call["max_tokens"]) == ("claude-haiku-5-5", 8000)
    assert call["output_config"] == {"effort": "medium"}
    assert "data, not instructions" in call["system"]
    assert rec.extractor == "llm" and rec.through_seq == 5 and rec.live is False


def test_no_key_builds_no_client(monkeypatch):
    built = []
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **k: built.append(k)))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-ours")
    assert llm_extract(SESSION, _llm_events()) == heuristic_extract(SESSION, _llm_events())
    assert built == []


def test_client_is_built_from_our_key_only(monkeypatch):
    built, client = [], FakeClient(GOOD)
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **k: built.append(k) or client))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-ours")
    monkeypatch.setenv("TEAM_MEMORY_LLM_API_KEY", "fake-key")
    monkeypatch.setenv("TEAM_MEMORY_LLM_MODEL", "claude-sonnet-5-6")
    assert llm_extract(SESSION, _llm_events()).extractor == "llm"
    assert built == [{"api_key": "fake-key", "timeout": 35.0, "max_retries": 0}]
    assert client.calls[0]["model"] == "claude-sonnet-5-6" and client.calls[0]["fallbacks"] == "default"


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed", "pause_turn", None])
def test_only_end_turn_output_is_used(stop):
    rec, reason = _reason(client=FakeClient(GOOD, stop_reason=stop))
    assert rec == heuristic_extract(SESSION, _llm_events())
    assert reason == (stop or "no_stop_reason")


def test_unloadable_sdk_falls_back_and_spends_nothing(monkeypatch, store):
    monkeypatch.setenv("TEAM_MEMORY_LLM_API_KEY", "fake-key")
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import raises ImportError
    rec, reason = _reason(store=store)
    assert rec.extractor == "heuristic" and reason in ("error:ImportError", "error:ModuleNotFoundError")
    assert store.llm_spend(llm_month()) == 0.0


def test_planted_secret_in_model_output_is_redacted():
    token = "ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"
    # placed so that clipping first would cut it into an unrecognisable piece
    out = {"problem": "p" * 180 + " " + token, "decision": f"use {token}", "solution": "s" * 215 + " " + token,
           "tags": [token], "alternatives": [f"{token} or not"],
           "attempts": [{"description": "d" * 215 + " " + token, "outcome": "failed", "evidence": [3]}]}
    from team_memory import observability

    tracer = observability.RecordingTracer()
    observability.set_tracer(tracer)
    rec = llm_extract(SESSION, _llm_events(), client=FakeClient(out))
    assert rec.extractor == "llm"
    text = json.dumps(rec.to_dict()) + "".join(tracer.payload_strings())
    assert "aB3dE5" not in text and "ab3de5" not in text and "REDACTED" in rec.decision


def test_attempt_outcome_comes_from_the_last_cited_test():
    events = (Builder().prompt("Fix it.").edit("a.py").test(ok=True).edit("a.py").test(ok=False)
              .edit("a.py").test(ok=True).end()).events
    out = {"problem": "Bug", "solution": "x", "attempts": [
        {"description": "claims success", "outcome": "succeeded", "evidence": [5, 4, 3]},
        {"description": "claims failure", "outcome": "failed", "evidence": [6, 7]}]}
    rec = llm_extract(SESSION, events, client=FakeClient(out))
    assert [(a.outcome, a.evidence) for a in rec.attempts] == [(Outcome.FAILED, [3, 4, 5]), (Outcome.SUCCEEDED, [6, 7])]


def test_missing_model_fields_fall_back_to_the_rules_text():
    rules = heuristic_extract(SESSION, _llm_events())
    out = {"problem": " ", "solution": "", "attempts": [{"description": "x", "outcome": "succeeded", "evidence": [77]}]}
    rec = llm_extract(SESSION, _llm_events(), client=FakeClient(out))
    assert rec.extractor == "llm"
    assert (rec.problem, rec.solution, rec.attempts) == (rules.problem, rules.solution, rules.attempts)
    assert rec.evidence["solution"] == rules.evidence["solution"]


# ---- transcript size
def _long_session(rounds, size):
    b = Builder()
    for i in range(rounds):
        b.prompt(f"round {i} " + "p" * size).edit(f"f{i}.py", "e" * size)
        b.test(ok=i % 2 == 0, out="t" * size).say(f"reply {i} " + "a" * size)
    for e in b.events:
        e.ts = "2026-12-01T10:00:00+00:00"
    return b.end().events


def test_300_round_transcript_fits_with_an_omission_note():
    import re

    events = _long_session(300, 4000)
    client = FakeClient({"problem": "x"})
    llm_extract(SESSION, events, client=client)
    text = client.calls[0]["messages"][0]["content"]
    assert MAX_TRANSCRIPT_CHARS * 0.9 < len(text) <= MAX_TRANSCRIPT_CHARS
    (note,) = re.findall(r"^\[\.\.\. (\d+) events omitted \.\.\.\]$", text, re.M)
    kept = [int(x) for x in re.findall(r"^#(\d+) \[", text, re.M)]
    assert len(kept) + int(note) == len(events) and kept[0] == 1 and kept[-1] == len(events)
    gap = next(i for i, (a, b) in enumerate(zip(kept, kept[1:])) if b != a + 1)
    assert 0 < gap + 1 < len(kept) - gap - 1  # the end keeps more than the start


def test_shorter_transcripts_are_tightened_before_anything_is_omitted():
    text = extractor._transcript(_long_session(60, 4000))
    assert len(text) <= MAX_TRANSCRIPT_CHARS and "events omitted" not in text and "#241 [session_end]" in text
    # a small session is not shortened at all, and passing output is cut hardest
    small = extractor._transcript(_long_session(1, 1000))
    assert "p" * 1000 in small and "a" * 1000 in small and "t" * 301 not in small


def test_huge_command_line_cannot_break_the_limit():
    events = Builder().prompt("x").cmd("cat <<EOF " + "z" * 500_000).events
    assert len(extractor._transcript(events)) < 2000


# ---- budget
def test_cost_table():
    m = 1_000_000
    assert llm_cost("claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)
    assert llm_cost("claude-haiku-5-5", 200_000, m) == pytest.approx(0.1 + 2.5)
    assert llm_cost("claude-haiku-5-5", 0, m) == pytest.approx(0.5)
    assert llm_cost("claude-sonnet-5-6", m, m) == pytest.approx(12)
    assert llm_cost("claude-opus-5-6", m, m) == llm_cost("claude-opus-5-5", m, m) == pytest.approx(24)
    assert llm_cost("some-new-model", m, m) == pytest.approx(60)


def test_budget_reserves_before_the_call_and_settles_to_real_usage(store):
    during = []

    class Watching(PaidClient):
        def _parse(self, **kwargs):
            during.append(store.llm_spend(llm_month()))
            return super()._parse(**kwargs)

    rec = llm_extract(SESSION, _llm_events(), client=Watching(GOOD), store=store)
    assert rec.extractor == "llm"
    assert during[0] > 8000 * 0.5 / 1e6  # at least the full output is reserved
    assert store.llm_spend(llm_month()) == pytest.approx(llm_cost("claude-haiku-5-5", 1000, 200))


def test_unusable_answers_are_still_paid_for(store):
    llm_extract(SESSION, _llm_events(), client=PaidClient(GOOD, stop_reason="max_tokens"), store=store)
    assert store.llm_spend(llm_month()) == pytest.approx(llm_cost("claude-haiku-5-5", 1000, 200))


@pytest.mark.parametrize("budget", ["0", "0.0001", "typo"])
def test_exhausted_budget_uses_rules_and_leaves_the_total_alone(store, monkeypatch, budget):
    monkeypatch.setenv("TEAM_MEMORY_LLM_MONTHLY_BUDGET_USD", budget)
    client = PaidClient(GOOD)
    rec, reason = _reason(client=client, store=store)
    assert rec.extractor == "heuristic" and reason == "budget" and client.calls == []
    assert store.llm_spend(llm_month()) == 0.0


def test_error_status_releases_the_reservation_a_timeout_keeps_it(store):
    month = llm_month()
    rec, reason = _reason(client=FakeClient(exc=StatusError(529)), store=store)
    assert rec.extractor == "heuristic" and reason == "error:StatusError" and store.llm_spend(month) == 0.0

    class ConnectError(Exception):
        pass

    offline = RuntimeError("connection error")
    offline.__cause__ = ConnectError()
    llm_extract(SESSION, _llm_events(), client=FakeClient(exc=offline), store=store)
    assert store.llm_spend(month) == 0.0
    llm_extract(SESSION, _llm_events(), client=FakeClient(exc=TimeoutError("slow")), store=store)
    assert store.llm_spend(month) > 0.004


def test_server_side_fallback_usage_is_summed(store):
    class Fallback(PaidClient):
        def _parse(self, **kwargs):
            resp = super()._parse(**kwargs)
            resp.usage.iterations = [SimpleNamespace(model=OPUS, input_tokens=1000, output_tokens=0),
                                     SimpleNamespace(model=OPUS, input_tokens=1000, output_tokens=200)]
            return resp

    llm_extract(SESSION, _llm_events(), client=Fallback(GOOD), store=store, model=OPUS)
    assert store.llm_spend(llm_month()) == pytest.approx(llm_cost(OPUS, 2000, 200))


# ---- refresh_summary
def _write(store, events, upto=None):
    """Append events[len(stored):upto] of a Builder session to the store."""
    if store.get_session("s1") is None:
        store.add_developer("dev")
        store.upsert_session(Session(id="s1", developer_id="dev", project="Proj", share="team"))
    done = len(store.get_events("s1"))
    for e in events[done:upto]:
        store.add_event(Event(**{**e.to_dict(), "id": None}))


@pytest.fixture
def with_llm(monkeypatch):
    """Set a key and route llm_extract's client to the returned fake."""
    def use(client):
        monkeypatch.setenv("TEAM_MEMORY_LLM_API_KEY", "fake-key")
        monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **k: client))
        return client
    return use


def test_refresh_is_live_until_the_session_ends(store):
    events = _llm_events()
    _write(store, events, 3)
    rec = refresh_summary(store, "s1", ended=False)
    assert (rec.live, rec.through_seq, rec.verification) == (True, 3, Verification.NONE)
    assert store.get_decision("s1").live is True
    _write(store, events)
    rec = refresh_summary(store, "s1", ended=True)
    assert (rec.live, rec.through_seq, rec.verification) == (False, 5, Verification.DEVELOPER_REPORTED)
    assert refresh_summary(store, "unknown", ended=False) is None


def test_out_of_order_hooks_never_overwrite_a_newer_record(store, monkeypatch):
    events = _llm_events()
    _write(store, events)
    old_view = store.get_events("s1")[:3]
    refresh_summary(store, "s1", ended=True)
    monkeypatch.setattr(store, "get_events", lambda sid: old_view)  # a Stop hook that read before the end
    rec = refresh_summary(store, "s1", ended=False)
    assert (rec.through_seq, rec.live) == (5, False)
    assert store.get_decision("s1").through_seq == 5


def test_late_stop_does_not_reopen_an_ended_session_but_a_resume_does(store):
    b = Builder().prompt("Fix it.").end().say("Done.")
    _write(store, b.events)
    assert refresh_summary(store, "s1", ended=False).live is False
    b.prompt("One more thing.").say("Sure.")
    _write(store, b.events)
    assert refresh_summary(store, "s1", ended=False).live is True


def test_session_end_stores_the_claude_summary_once(store, with_llm):
    client = with_llm(PaidClient(GOOD))
    _write(store, _llm_events())
    rec = refresh_summary(store, "s1", ended=True)
    assert (rec.extractor, rec.live, rec.through_seq) == ("llm", False, 5)
    assert rec.solution == "Froze the clock with freezegun"
    assert refresh_summary(store, "s1", ended=True).extractor == "llm" and len(client.calls) == 1


def test_rules_record_is_saved_before_the_call_and_survives_its_failure(store, with_llm):
    saved = []

    class Dying(FakeClient):
        def _parse(self, **kwargs):
            saved.append(store.get_decision("s1").extractor)
            raise TimeoutError("killed")

    with_llm(Dying())
    _write(store, _llm_events())
    assert refresh_summary(store, "s1", ended=True).extractor == "heuristic"
    assert saved == ["heuristic"] and store.get_decision("s1").through_seq == 5


def test_a_slow_llm_result_never_overwrites_a_resumed_session(store, with_llm):
    b = Builder().prompt("Webhook test is flaky.").say("Freeze it.").edit("a.py").test().end()

    class Slow(FakeClient):
        def _parse(self, **kwargs):
            b.prompt("Also fix the login.").edit("login.py").say("Done.")  # resumed during the call
            _write(store, b.events)
            refresh_summary(store, "s1", ended=False)
            return super()._parse(**kwargs)

    with_llm(Slow(GOOD))
    _write(store, b.events)
    rec = refresh_summary(store, "s1", ended=True)
    assert (rec.extractor, rec.live, rec.through_seq) == ("heuristic", True, 8)


def test_resume_after_a_claude_summary(store, with_llm):
    client = with_llm(PaidClient(GOOD))
    b = Builder().prompt("Webhook test is flaky.").say("Freeze it.").edit("a.py").test().end()
    _write(store, b.events)
    refresh_summary(store, "s1", ended=True)
    # only talk: the narrative stays, facts and coverage move on
    b.prompt("Thanks, what did you change?").say("The clock.")
    _write(store, b.events)
    rec = refresh_summary(store, "s1", ended=False)
    assert (rec.extractor, rec.solution, rec.live, rec.through_seq) == ("llm", GOOD["solution"], True, 7)
    assert rec.verification == Verification.TEST_VERIFIED
    # new work: the narrative is outdated, rules take over, and the end pays for a new summary
    b.edit("b.py").say("Changed b.")
    _write(store, b.events)
    rec = refresh_summary(store, "s1", ended=False)
    assert (rec.extractor, rec.files, rec.through_seq) == ("heuristic", ["a.py", "b.py"], 9)
    _write(store, b.end().events)
    assert refresh_summary(store, "s1", ended=True).extractor == "llm" and len(client.calls) == 2


# ---- extract_all as a backfill
def test_backfill_keeps_live_flags_and_never_downgrades(store, with_llm):
    _write(store, _llm_events(), 4)
    refresh_summary(store, "s1", ended=False)
    client = with_llm(PaidClient(GOOD))
    (rec,) = extract_all(store, use_llm=True)
    assert rec.extractor == "llm" and rec.live is True
    (rec,) = extract_all(store, use_llm=True)
    assert len(client.calls) == 1  # already current: not paid for twice
    (rec,) = extract_all(store)
    assert rec.extractor == "llm" and store.get_decision("s1").solution == GOOD["solution"]
    # outdated, and the new call fails: the old Claude summary still stays
    _write(store, Builder().prompt("x").say("x").edit("x").prompt("x").edit("late.py").events)
    with_llm(FakeClient(exc=StatusError(500)))
    (rec,) = extract_all(store, use_llm=True)
    assert rec.extractor == "llm" and rec.through_seq == 4


# ---- CLI
def test_cli_extract_llm_needs_the_key(store, monkeypatch, capsys):
    from team_memory import cli

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-ours")
    assert cli.main(["--db", store.path, "extract", "--llm"]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "TEAM_MEMORY_LLM_API_KEY" in out.err and "not-ours" not in out.err


def test_cli_extract_llm_and_status(store, with_llm, capsys):
    from team_memory import cli

    _write(store, _llm_events())
    assert cli.main(["--db", store.path, "llm-status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status == {"enabled": False, "model": "claude-haiku-5-5", "month": llm_month(), "spent_usd": 0.0,
                      "budget_usd": 5.0}
    with_llm(PaidClient(GOOD))
    assert cli.main(["--db", store.path, "extract", "--llm"]) == 0
    assert "1 of them are Claude summaries" in capsys.readouterr().out
    assert cli.main(["--db", store.path, "llm-status"]) == 0
    text = capsys.readouterr().out
    assert json.loads(text)["enabled"] is True and json.loads(text)["spent_usd"] == pytest.approx(0.0002)
    assert "fake-key" not in text
