from __future__ import annotations

from types import SimpleNamespace

import pytest

from team_memory import dummy_data, extractor
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all, extract_session, heuristic_extract, llm_extract
from team_memory.models import Event, EventType, Outcome, Session, Status, Verification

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

    def fake_llm(session, events, client=None):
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
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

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
    rec = llm_extract(SESSION, _llm_events(), client=client)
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
    rec_out = llm_extract(SESSION, _llm_events(), client=UsageClient(out))
    assert rec_out.extractor == "llm"
    gens = [s for s in rec.spans if s.name == "extractor.llm"]
    assert len(gens) == 1 and gens[0].as_type == "generation"
    assert gens[0].usage == {"input": 120, "output": 40, "cache_read_input_tokens": 0}
    assert gens[0].model == "claude-opus-5-5" and gens[0].metadata["attempts_dropped"] == 1
    assert gens[0].metadata["fallback"] is False and gens[0].level == "DEFAULT"
