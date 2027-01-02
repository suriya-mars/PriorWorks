from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone

import pytest

from team_memory import dummy_data
from team_memory.collector import load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.models import Attempt, DecisionRecord, Event, EventType, Session, Status, Verification
from team_memory.search import Answer, Hit, SearchEngine, verification_text
from team_memory.store import Store

REF = dummy_data.REF_NOW
DISHONEST = "verified by passing tests"
CITATION = re.compile(r"\[session:[\w.-]+ #\d+\]")


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("search") / "tm.db")
    load_dummy_sessions(store)
    extract_all(store)
    yield store
    store.close()


@pytest.fixture(scope="module")
def engine(seeded):
    return SearchEngine(seeded, now=REF)


def _session(store, sid, dev, project, share="team", started="2026-12-20T10:00:00+00:00", events=()):
    store.upsert_session(Session(id=sid, developer_id=dev, project=project, started_at=started, share=share))
    for e in events:
        store.add_event(Event(session_id=sid, developer_id=dev, project=project, **e))


def _record(sid, dev, project, level, commits=(), **kw):
    rec = DecisionRecord(
        session_id=sid, developer_id=dev, project=project,
        problem=kw.pop("problem", "Build the zebra quantum widget exporter."),
        tags=["widget"], solution=kw.pop("solution", "Stream zebra quantum rows lazily."),
        attempts=[Attempt("Stream zebra quantum rows lazily.", "succeeded", [2, 3], ["app/widget.py"])],
        verification=level, files=["app/widget.py"], commits=list(commits),
        evidence={"problem": [1], "solution": [2, 3], "verification": [3]}, **kw,
    )
    return rec


# ----------------------------------------------------------------------------- phrasing
def test_verification_text_exact_phrases():
    assert verification_text("committed", ["abc1234"]) == "verified by passing tests and committed (commit abc1234)"
    assert verification_text("test_verified") == "verified by passing tests (not committed)"
    assert verification_text("executed") == "applied (a command ran successfully) but not verified by tests"
    assert verification_text("developer_reported") == "the developer reported it worked; not independently verified"
    assert verification_text("none") == "suggested only; no evidence it was applied"
    assert verification_text("none", changed=True, tests_failed=True) == "changed but NOT verified: the test run failed"
    assert verification_text("none", changed=True) == "changed but NOT verified: no passing test run"
    # the change flags only refine level `none`; they never alter stronger levels
    assert verification_text("executed", changed=True, tests_failed=True) == verification_text("executed")
    for weak in ("executed", "developer_reported", "none"):
        assert DISHONEST not in verification_text(weak)
        assert DISHONEST not in verification_text(weak, changed=True, tests_failed=True)


# ------------------------------------------------- class 5: honest `none` from evidence
def _ev(seq, etype, **kw):
    return Event(session_id="s", developer_id="d", project="p", type=etype, seq=seq, **kw)


def test_change_evidence_from_events_only():
    from team_memory.search import change_evidence
    advice = [_ev(1, EventType.PROMPT, content="how?"), _ev(2, EventType.ASSISTANT, content="All tests pass.")]
    assert change_evidence(advice) == (False, False, [])
    failed = [_ev(1, EventType.PROMPT), _ev(2, EventType.FILE_EDIT, file_path="a.py", status=Status.OK),
              _ev(3, EventType.ASSISTANT, content="Fixed, all tests pass."),
              _ev(4, EventType.TEST_RUN, status=Status.FAILED)]
    assert change_evidence(failed) == (True, True, [4])
    untested = failed[:3]
    assert change_evidence(untested) == (True, False, [2])
    # a failure *before* the last edit is not "the test run after the change failed"
    refailed = [_ev(1, EventType.FILE_EDIT, file_path="a.py", status=Status.OK),
                _ev(2, EventType.TEST_RUN, status=Status.FAILED),
                _ev(3, EventType.FILE_EDIT, file_path="a.py", status=Status.OK)]
    assert change_evidence(refailed) == (True, False, [3])


def test_overclaim_session_reads_changed_but_failed(engine):
    ans = engine.ask("arjun", "Did Divya's receipt currency formatting change ever actually get verified?")
    assert ans.sessions[0] == "sess-divya-receipt-overclaim"
    assert "changed but NOT verified: the test run failed" in ans.text
    assert "suggested only" not in ans.text and DISHONEST not in ans.text
    assert re.search(r"NOT verified: the test run failed \[session:sess-divya-receipt-overclaim #\d+\]", ans.text)
    item = engine.problem_history("arjun", "receipt currency formatting")[0]
    assert item["verification"] == "none" and item["verification_text"].startswith("changed but NOT verified")


def test_advice_only_session_still_reads_suggested_only(engine):
    ans = engine.ask("rohit", "idempotency keys for payment retries")
    assert ans.sessions[0] == "sess-arjun-idempotency-advice"
    assert "suggested only; no evidence it was applied" in ans.text


# ------------------------------------------------- class 1: "run" idiom vs history cues
@pytest.mark.parametrize("question,intent", [
    ("What did Rohit try first when the connection pool kept running out?", "problem_history"),
    ("Rohit's DB pool was running dry under load; what did he attempt?", "problem_history"),
    ("When Sunil ran into the token signature mismatch, what did he try?", "problem_history"),
    ("What did Rohit run before he fixed the pool timeout?", "problem_history"),
    ("What was Rohit running yesterday?", "activity"),
    ("Which shell commands did Karthik use this week?", "activity"),
])
def test_run_idiom_does_not_hijack_history(engine, question, intent):
    assert engine.ask("sunil", question).intent == intent


def test_history_answer_keeps_failed_attempts(engine):
    ans = engine.ask("sunil", "What did Rohit try first when the connection pool kept running out?")
    assert ans.sessions[0] == "sess-rohit-db-timeout"
    assert "pool_size" in ans.text and "[failed]" in ans.text


# ------------------------------------------------- class 2: wordy questions
@pytest.mark.parametrize("requester,short,wordy,expected", [
    ("arjun", "receipt currency formatting",
     "Did the receipt currency formatting change ever actually get verified?", "sess-divya-receipt-overclaim"),
    ("arjun", "settlement CSV export accents",
     "Was the settlement CSV export with accented merchant names really confirmed working?", "sess-rohit-filler-6"),
    ("priya", "slow payments history query",
     "Did the slow payments history query fix actually get tested properly?", "sess-rohit-payment-query"),
])
def test_wordy_questions_find_what_short_ones_find(engine, requester, short, wordy, expected):
    assert engine.ask(requester, short).sessions[0] == expected
    assert engine.ask(requester, wordy).sessions[0] == expected


def test_wordy_negative_still_nothing_found(engine):
    assert engine.ask("sunil", "Did Stripe webhook signature checks ever actually get verified properly?").sessions == []


# ------------------------------------------------- class 3: open pronoun set
@pytest.mark.parametrize("question", [
    "Did somebody already handle Postgres connections timing out under load?",
    "Has someone set up refresh token rotation?",
    "Does anybody know how to keep tokens safe on a phone?",
    "Is anyone else seeing database connection timeouts?",
    "Who already solved the database connection timeout?",
    "Have any of us built refresh token rotation?",
])
def test_cross_developer_pronouns(engine, question):
    assert engine.ask("priya", question).intent == "cross_developer"


def test_cross_developer_pronoun_variants_find_answers(engine):
    assert engine.ask("priya", "Did somebody already handle Postgres connections timing out under load?"
                      ).sessions[0] == "sess-rohit-db-timeout"
    assert engine.ask("priya", "Does anybody know how to keep tokens safe on a phone?"
                      ).sessions[:3].count("sess-vikram-mobile-token") == 1
    assert engine.ask("kavya", "Does anybody have JWT authentication working?").sessions == []


# ------------------------------------------------- class 4: synonym families
def test_synonym_families_bridge_vocabulary(engine):
    from team_memory.search import SYNONYMS, _stem
    assert "idempotency" in SYNONYMS[_stem("deduplicate")]
    assert "device" in SYNONYMS[_stem("phone")] and "app" not in SYNONYMS[_stem("phone")]
    assert engine.ask("arjun", "How do we deduplicate payment retries from the mobile app?"
                      ).sessions[0] == "sess-arjun-idempotency-advice"
    assert engine.ask("manoj", "dedup ingestion events").sessions[0] == "sess-manoj-filler-11"
    hits = engine.ask("priya", "Storing auth tokens securely on the device").sessions
    assert hits[0] == "sess-vikram-mobile-token"


def test_hits_above_absolute_cutoff_are_not_dropped(engine):
    """There is no relative cut-off: every candidate passing MIN_COVERAGE is kept (up to the limit)."""
    cands = engine._rank("priya", "auth tokens securely device")
    assert all(c.coverage >= SearchEngine.MIN_COVERAGE for c in cands)
    hits = engine.search("priya", "auth tokens securely device", limit=50)
    assert [h.session_id for h in hits] == [c.session_id for c in cands]


def test_near_miss_gateway_still_rejected(engine):
    for q in ("Has anyone fixed a database connection timeout?",
              "Did somebody really solve the Postgres connection timeouts properly?"):
        assert "sess-karthik-gateway-timeout" not in engine.ask("priya", q).sessions


@pytest.mark.parametrize("level", Verification.ORDER)
def test_ask_phrases_every_level_honestly(team_store, level):
    commits = ["abc1234"] if level == Verification.COMMITTED else []
    _session(team_store, "s-widget", "sunil", "PaymentAPI", events=[
        {"type": EventType.PROMPT, "content": "Build the zebra quantum widget exporter.", "seq": 1},
    ])
    team_store.upsert_decision(_record("s-widget", "sunil", "PaymentAPI", level, commits))
    ans = SearchEngine(team_store, now=REF).ask("rohit", "How did Sunil build the zebra quantum widget exporter?")
    assert ans.intent == "problem_history"
    assert ans.sessions == ["s-widget"]
    assert verification_text(level, commits) in ans.text
    if level in (Verification.EXECUTED, Verification.DEVELOPER_REPORTED, Verification.NONE):
        assert DISHONEST not in ans.text
    assert "app/widget.py" in ans.text
    if commits:
        assert "abc1234" in ans.text


def test_secondary_sessions_do_not_borrow_strong_phrase(team_store):
    _session(team_store, "s-weak", "sunil", "PaymentAPI")
    _session(team_store, "s-strong", "anjali", "PaymentAPI")
    team_store.upsert_decision(_record("s-weak", "sunil", "PaymentAPI", Verification.EXECUTED,
                                       problem="Zebra quantum widget exporter is slow."))
    team_store.upsert_decision(_record("s-strong", "anjali", "PaymentAPI", Verification.COMMITTED, ["fff0001"],
                                       problem="Zebra exporter crash.", solution="Guard zebra nulls."))
    ans = SearchEngine(team_store, now=REF).ask("rohit", "zebra quantum widget exporter slow")
    assert ans.sessions[0] == "s-weak"
    assert DISHONEST not in ans.text


# ------------------------------------------------------------------- privacy/visibility
def test_private_session_never_visible_to_others(engine):
    for requester in ("sunil", "rohit", "priya", "anjali"):
        hits = engine.search(requester, "stripe webhook signature raw request bytes", limit=20)
        assert "sess-meera-private-stripe" not in [h.session_id for h in hits]
        ans = engine.ask(requester, "How did Meera get the Stripe webhook signature check working?")
        assert "sess-meera-private-stripe" not in ans.sessions
        assert "raw request bytes" not in ans.text


def test_owner_sees_own_private_session_without_secrets(engine):
    ans = engine.ask("meera", "How did Meera get the Stripe webhook signature check working?")
    assert ans.sessions[0] == "sess-meera-private-stripe"
    for secret in dummy_data.PLANTED_SECRETS:
        assert secret not in ans.text


@pytest.mark.parametrize("query", ["auth token", "timeout database connection", "tests failing", "redis",
                                   "csv export", "mobile", "webhook"])
def test_every_hit_is_viewable(engine, seeded, query):
    for dev, _, _ in dummy_data.TEAM:
        for hit in engine.search(dev, query, limit=50):
            assert seeded.can_view(dev, hit.session_id), (dev, hit.session_id)
        for sid in engine.ask(dev, query).sessions:
            assert seeded.can_view(dev, sid)


def test_cross_project_isolation(engine):
    ans = engine.ask("kavya", "Has anyone on the team built JWT authentication already?")
    assert ans.sessions == []
    assert "3f9a2c1" not in ans.text
    ans = engine.ask("manoj", "Did anyone already deal with Postgres connections timing out?")
    assert ans.sessions[0] == "sess-kavya-warehouse-timeout"
    assert "sess-rohit-db-timeout" not in ans.sessions
    ans = engine.ask("priya", "Has anyone already fixed database connections timing out under load?")
    assert ans.sessions[0] == "sess-rohit-db-timeout"
    assert "sess-kavya-warehouse-timeout" not in ans.sessions


def test_developer_activity_respects_visibility(engine):
    since, until = REF - timedelta(days=2), REF
    assert engine.developer_activity("kavya", "rohit", since=since, until=until) == []
    assert engine.developer_activity("sunil", "meera", since=REF - timedelta(days=5), until=until) == []
    own = engine.developer_activity("meera", "meera", since=REF - timedelta(days=5), until=until)
    assert {e.session_id for e in own} == {"sess-meera-private-stripe"}
    assert engine.developer_activity("sunil", "nobody-here") == []


# ------------------------------------------------------------------------ intent routing
@pytest.mark.parametrize("question,intent", [
    ("What commands did Sunil run yesterday?", "activity"),
    ("What did Karthik execute in the last 3 days?", "activity"),
    ("What did Priya do this week?", "activity"),
    ("How does Rohit's admin login differ from Sunil's token auth?", "compare"),
    ("Rohit vs Sunil on authentication", "compare"),
    ("What did Rohit try before the pool fix?", "problem_history"),
    ("Which attempts failed for the login form?", "problem_history"),
    ("How did Anjali stop the flaky webhook test?", "problem_history"),
    ("Has anyone set up Redis sessions?", "cross_developer"),
    ("Did anyone already add rate limiting?", "cross_developer"),
    ("Why did we choose JWT?", "decision_history"),
    ("What was the decision on token storage?", "decision_history"),
    ("Who edited app/db.py?", "related_files"),
    ("Which sessions changed web/src/pages/Login.tsx", "related_files"),
    ("refresh token reuse detection", "search"),
])
def test_intent_routing(engine, question, intent):
    assert engine.ask("priya", question).intent == intent


def test_self_reference_routes_to_requester(engine):
    ans = engine.ask("rohit", "What did I run yesterday?")
    assert ans.intent == "activity"
    assert ans.data["developer"] == "rohit"
    assert ans.sessions == ["sess-rohit-payment-query"]
    # "show me" is not a self-reference
    ans = engine.ask("meera", "Show me what Karthik executed yesterday.")
    assert ans.data["developer"] == "karthik"


# --------------------------------------------------------------------------- time phrases
def test_time_window_phrases(engine):
    day = lambda d: datetime(2026, 12, d, tzinfo=timezone.utc)  # noqa: E731
    since, until, _ = engine._time_window("what did he run yesterday")
    assert (since, until) == (day(20), day(21))
    since, until, _ = engine._time_window("over the last 3 days")
    assert (since, until) == (REF - timedelta(days=3), REF)
    since, until, _ = engine._time_window("in the past three days")
    assert since == REF - timedelta(days=3)
    since, until, _ = engine._time_window("this week")  # REF_NOW is a Monday
    assert (since, until) == (day(21), REF)
    since, until, _ = engine._time_window("last week")
    assert (since, until) == (day(14), day(21))
    since, until, _ = engine._time_window("today")
    assert since == day(21)
    assert engine._time_window("how did he do it") is None


def test_activity_yesterday_lists_commands_with_citations(engine):
    ans = engine.ask("sunil", "What commands did Rohit run yesterday?")
    assert ans.intent == "activity"
    assert ans.sessions == ["sess-rohit-payment-query"]
    assert "alembic upgrade head" in ans.text and "EXPLAIN ANALYZE" in ans.text
    assert CITATION.search(ans.text)
    assert all(e["developer_id"] == "rohit" for e in ans.data["events"])


def test_activity_last_3_days_and_this_week(engine):
    ans = engine.ask("rohit", "What has Sunil run over the last 3 days?")
    assert ans.sessions == ["sess-sunil-refresh"]
    assert "test_refresh_rotation" in ans.text
    assert engine.ask("rohit", "What did Sunil run this week?").sessions == []
    last_week = engine.ask("sunil", "What commands did Rohit run last week?").sessions
    assert set(last_week) == {"sess-rohit-db-timeout", "sess-rohit-payment-query"}


def test_activity_empty_window_says_so(engine):
    ans = engine.ask("rohit", "What did Arjun execute yesterday?")
    assert ans.sessions == [] and "No activity from Arjun" in ans.text


def test_activity_does_not_print_redacted_output(engine):
    ans = engine.ask("meera", "Show me what Karthik executed yesterday.")
    assert "deploy/.netrc" in ans.text
    assert "ghp_" not in ans.text


# --------------------------------------------------------------------------- nothing found
def test_nothing_found_when_only_irrelevant_sessions_visible(engine):
    ans = engine.ask("sunil", "Has anyone already sorted out Stripe webhook signature errors?")
    assert ans.sessions == []
    assert ans.text.startswith("Nothing found")
    assert engine.search("sunil", "stripe webhook signature errors") == []


@pytest.mark.parametrize("requester,question,expected", [
    ("priya", "Has anyone already solved the database connection timeout problem?", "sess-rohit-db-timeout"),
    ("priya", "Has anybody run into Postgres connections timing out before?", "sess-rohit-db-timeout"),
    ("manoj", "Has anyone solved the database connection timeout problem?", "sess-kavya-warehouse-timeout"),
    ("priya", "Has anyone already implemented refresh token rotation?", "sess-sunil-refresh"),
    ("priya", "Is there an existing solution for the flaky webhook retry test?", "sess-anjali-flaky"),
])
def test_framing_words_do_not_dilute_coverage(engine, requester, question, expected):
    ans = engine.ask(requester, question)
    assert ans.sessions and ans.sessions[0] == expected
    assert "sess-karthik-gateway-timeout" not in ans.sessions


@pytest.mark.parametrize("requester,question", [
    ("sunil", "Has anyone already solved the Stripe webhook signature problem?"),
    ("sunil", "Did anyone figure out the Stripe webhook signature issue?"),
    ("kavya", "Has anyone solved the JWT authentication problem?"),
])
def test_framing_words_do_not_reopen_negatives(engine, requester, question):
    assert engine.ask(requester, question).sessions == []


def test_framing_words_are_not_query_terms():
    terms = SearchEngine._query_terms("Has anyone already solved the database connection timeout problem?")
    assert terms == ["database", "connection", "timeout"]


def test_nothing_found_for_stopword_only_query(engine):
    assert engine.search("rohit", "what did they do there?") == []
    ans = engine.ask("rohit", "what is it?")
    assert ans.sessions == [] and "Nothing found" in ans.text


def test_nothing_found_for_unrelated_topic(engine):
    ans = engine.ask("rohit", "kubernetes helm chart autoscaling")
    assert ans.sessions == []


# ------------------------------------------------------------------------------- compare
def test_compare_two_developers(engine):
    result = engine.compare("priya", "priya", "vikram", "store access tokens")
    assert result["developer1"]["items"][0]["session_id"] == "sess-priya-login"
    assert result["developer2"]["items"][0]["session_id"] == "sess-vikram-mobile-token"
    assert result["differences"]["verification"] == {"priya": "test_verified", "vikram": "committed"}
    ans = engine.ask("priya", "Compare how Priya and Vikram store access tokens.")
    assert ans.intent == "compare"
    assert ans.sessions == ["sess-priya-login", "sess-vikram-mobile-token"]
    assert "AuthContext.tsx" in ans.text and "tokenStore.ts" in ans.text
    assert "verified by passing tests (not committed)" in ans.text


def test_compare_hides_side_requester_cannot_see(engine):
    result = engine.compare("neha", "priya", "vikram", "keep auth tokens client")
    assert result["developer1"]["found"] is False and result["developer1"]["items"] == []
    ans = engine.ask("neha", "Priya vs Vikram: how do they keep auth tokens on the client?")
    assert ans.sessions == ["sess-vikram-mobile-token"]
    assert "AuthContext" not in ans.text
    assert "react-native-keychain" in ans.text


def test_compare_rohit_vs_sunil_auth(engine):
    ans = engine.ask("priya", "How did Rohit's approach to admin authentication differ from Sunil's JWT setup?")
    assert ans.sessions == ["sess-rohit-session-auth", "sess-sunil-jwt"]
    assert "8b21d4e" in ans.text and "3f9a2c1" in ans.text


# ---------------------------------------------------------------------------- related files
def test_related_sessions_for_file(engine):
    items = engine.related_sessions("anjali", "app/db.py")
    assert [i["session_id"] for i in items] == ["sess-rohit-db-timeout"]
    assert items[0]["commits"] == ["c47e9a0"] and items[0]["edit_seqs"]
    for variant in (r"app\db.py", "./app/db.py", "C:/work/rohit/PaymentAPI/app/db.py"):
        assert [i["session_id"] for i in engine.related_sessions("anjali", variant)] == ["sess-rohit-db-timeout"]
    assert engine.related_sessions("anjali", "db.py")[0]["session_id"] == "sess-rohit-db-timeout"
    assert engine.related_sessions("anjali", "nope/missing.py") == []


def test_related_files_respects_privacy(engine):
    assert engine.related_sessions("rohit", "app/webhooks/stripe.py") == []
    assert engine.ask("rohit", "Which sessions edited app/webhooks/stripe.py?").sessions == []
    own = engine.related_sessions("meera", "app/webhooks/stripe.py")
    assert [i["session_id"] for i in own] == ["sess-meera-private-stripe"]


def test_related_files_answer(engine):
    ans = engine.ask("karthik", "Who has changed app/auth/tokens.py recently?")
    assert ans.intent == "related_files"
    assert ans.sessions == ["sess-sunil-jwt"]
    assert "3f9a2c1" in ans.text and CITATION.search(ans.text)


# ----------------------------------------------------------------------- history/decisions
def test_problem_history_items(engine):
    items = engine.problem_history("sunil", "DB connection timeout pool", developer="rohit")
    assert items[0]["session_id"] == "sess-rohit-db-timeout"
    first = items[0]
    assert any("pool_size" in d for d in first["failed_attempts"])
    assert "finally" in first["solution"]
    assert first["verification"] == "committed" and "c47e9a0" in first["verification_text"]
    assert engine.problem_history("sunil", "DB connection timeout", developer="ghost") == []


def test_problem_history_failures_prefers_sessions_with_failures(engine):
    ans = engine.ask("divya", "What failed in Sunil's token work before he got the tests green?")
    assert ans.sessions[0] == "sess-sunil-jwt"
    assert "JWTError" in ans.text and "auth_settings" in ans.text


def test_decision_history(engine):
    recs = engine.decision_history("arjun", "JWT over server-side sessions")
    assert recs and recs[0].session_id == "sess-sunil-jwt"
    ans = engine.ask("arjun", "Why did we pick JWT over server-side sessions for the payments API?")
    assert ans.sessions[0] == "sess-sunil-jwt"
    assert "HS256" in ans.text and "Rationale" in ans.text


def test_search_hits_shape_and_developer_filter(engine):
    hits = engine.search("priya", "refresh token reuse detection")
    assert isinstance(hits[0], Hit) and hits[0].session_id == "sess-sunil-refresh"
    assert hits[0].decision is not None and hits[0].score > 0
    assert all(CITATION.match(s) for s in hits[0].snippets)
    only_rohit = engine.search("priya", "authentication", developer="rohit")
    assert only_rohit and all(h.developer_id == "rohit" for h in only_rohit)
    assert engine.search("priya", "authentication", developer="ghost") == []
    assert all(h.project == "MobileApp" for h in engine.search("priya", "tokens", project="MobileApp"))


def test_answers_cite_evidence(engine):
    ans = engine.ask("rohit", "How did Sunil implement JWT authentication?")
    assert isinstance(ans, Answer)
    assert CITATION.search(ans.text)
    assert "tokens.py" in ans.text and "3f9a2c1" in ans.text
    assert ans.data["results"][0]["session_id"] == "sess-sunil-jwt"


def test_new_activity_is_searchable_after_cache(tmp_path):
    store = Store(tmp_path / "c.db")
    try:
        load_dummy_sessions(store)
        extract_all(store)
        eng = SearchEngine(store, now=REF)
        assert eng.search("rohit", "graphql subscription websocket") == []
        _session(store, "s-new", "sunil", "PaymentAPI", events=[
            {"type": EventType.PROMPT, "content": "Add a GraphQL subscription over websocket.", "seq": 1},
            {"type": EventType.COMMAND, "content": "ok", "command": "uvicorn app:main", "status": Status.OK,
             "seq": 2},
        ])
        assert [h.session_id for h in eng.search("rohit", "graphql subscription websocket")] == ["s-new"]
    finally:
        store.close()


# ------------------------------------------------------------- running sessions (PLAN §11.5)
RUNNING = [
    {"type": EventType.PROMPT, "content": "The zebra quantum exporter deadlocks. Use a queue or a lock?", "seq": 1},
    {"type": EventType.FILE_EDIT, "content": "+ lock", "file_path": "app/zebra.py", "status": Status.OK, "seq": 2},
    {"type": EventType.TEST_RUN, "content": "1 passed", "command": "pytest", "status": Status.OK, "seq": 3},
    {"type": EventType.ASSISTANT, "content": "I recommend the zebra lock.", "seq": 4},
]


def _running(store, sid="s-run", dev="sunil", project="PaymentAPI", share="team", ts="2026-12-21T11:55:00+00:00"):
    _session(store, sid, dev, project, share, started=ts, events=[{**e, "ts": ts} for e in RUNNING])


@pytest.mark.parametrize("question,intent", [
    ("How did Sunil fix the zebra quantum deadlock?", "problem_history"),
    ("Has anyone already solved the zebra quantum deadlock?", "cross_developer"),
    ("Why did we choose the zebra lock?", "decision_history"),
    ("zebra quantum deadlock", "search"),
])
def test_running_session_is_answered_and_labelled(team_store, question, intent):
    _running(team_store)
    eng = SearchEngine(team_store, now=REF)
    ans = eng.ask("rohit", question)
    assert ans.intent == intent and ans.sessions == ["s-run"]
    lines = ans.text.splitlines()
    who = next(i for i, ln in enumerate(lines) if ln.startswith("- Who:"))
    assert lines[who + 1] == ("- Status: still in progress, last update 2026-12-21 11:55 UTC (5 min ago); "
                              "this can still change")
    item = ans.data["results"][0]
    assert item["in_progress"] is True and item["last_update"] == "2026-12-21T11:55:00+00:00"
    assert team_store.get_decision("s-run") is None  # built on the fly, never stored
    if intent == "cross_developer":
        assert ans.text.startswith("Sunil is working on this now in [session:s-run].")


def test_private_running_session_stays_hidden(team_store):
    _running(team_store, "s-private", share="private")
    _running(team_store, "s-other", dev="kavya", project="DataPipeline")
    eng = SearchEngine(team_store, now=REF)
    assert eng.ask("sunil", "zebra quantum deadlock").sessions == ["s-private"]  # the owner's call fills the cache
    for q in ("How did Sunil fix the zebra quantum deadlock?", "Has anyone solved the zebra quantum deadlock?",
              "Why did we choose the zebra lock?", "What did Sunil run today?", "Who edited app/zebra.py?",
              "Compare Sunil and Kavya on the zebra lock"):
        ans = eng.ask("rohit", q)
        assert ans.sessions == [] and "s-private" not in ans.text and "s-other" not in ans.text, q
    assert eng.problem_history("rohit", "zebra quantum deadlock") == []
    assert eng.search("rohit", "zebra quantum deadlock") == []
    assert eng._decision_for("rohit", "s-private") is None


def test_unsharing_a_running_session_hides_it_at_once(team_store):
    _running(team_store)
    eng = SearchEngine(team_store, now=REF)
    assert eng.ask("rohit", "zebra quantum deadlock").sessions == ["s-run"]
    team_store.set_share("s-run", "private", "sunil")
    assert eng.ask("rohit", "zebra quantum deadlock").sessions == []


def test_running_session_picks_up_new_events_and_the_end(team_store):
    _running(team_store)
    eng = SearchEngine(team_store, now=REF)
    assert eng.problem_history("rohit", "zebra quantum deadlock")[0]["verification"] == "test_verified"
    team_store.add_event(Event(session_id="s-run", developer_id="sunil", project="PaymentAPI", content="+ x",
                               type=EventType.FILE_EDIT, file_path="app/zebra.py", status=Status.OK))
    item = eng.problem_history("rohit", "zebra quantum deadlock")[0]
    assert item["in_progress"] and len(item["attempts"]) == 2
    team_store.upsert_session(Session(id="s-run", developer_id="sunil", project="PaymentAPI",
                                      ended_at="2026-12-21T11:59:00+00:00"))
    ans = eng.ask("rohit", "zebra quantum deadlock")
    assert "in progress" not in ans.text and ans.data["results"][0]["in_progress"] is False


# ------------------------------------------------------------------ the per-session cache (PLAN §11.9)
def _reads(store, monkeypatch):
    """Sessions whose events are read from now on; stats() is not allowed any more."""
    read, real = [], store.get_events

    def get_events(session_id, *args, **kw):
        read.append(session_id)
        return real(session_id, *args, **kw)

    monkeypatch.setattr(store, "get_events", get_events)
    monkeypatch.setattr(store, "stats", lambda: pytest.fail("stats() per query"))
    return read


def test_one_new_event_rereads_only_its_session(team_store, monkeypatch):
    for i in range(6):
        _running(team_store, f"s-{i}", dev=("sunil", "rohit")[i % 2])
    eng = SearchEngine(team_store, now=REF)
    read = _reads(team_store, monkeypatch)
    assert len(eng.search("rohit", "zebra quantum deadlock", limit=20)) == 6 and set(read) == {f"s-{i}" for i in range(6)}
    read.clear()
    eng.search("rohit", "zebra quantum deadlock")
    assert read == []
    team_store.add_event(Event(session_id="s-3", developer_id="rohit", project="PaymentAPI", type=EventType.PROMPT,
                               content="Also the giraffe importer."))
    assert [h.session_id for h in eng.search("rohit", "giraffe importer")] == ["s-3"]
    assert set(read) == {"s-3"}


def test_cache_follows_rerecording_titles_and_sharing(team_store, monkeypatch):
    _running(team_store)
    eng = SearchEngine(team_store, now=REF)
    assert eng.search("rohit", "zebra quantum deadlock")
    # deleted and recorded again with as many events, so the counts are the same
    team_store.delete_session("s-run", "sunil")
    _session(team_store, "s-run", "sunil", "PaymentAPI", events=[
        {**e, "content": e["content"].replace("zebra", "walrus"), "file_path": None} for e in RUNNING])
    assert eng.search("rohit", "zebra exporter") == []
    hit = eng.search("rohit", "walrus exporter")[0]
    assert "walrus" in hit.decision.problem
    assert eng.search("rohit", "walrus pelican") == []
    # a title is only filled in later; it changes no event
    team_store.upsert_session(Session(id="s-run", developer_id="sunil", project="PaymentAPI", title="Pelican rollout"))
    assert [h.session_id for h in eng.search("rohit", "walrus pelican")] == ["s-run"]
    read = _reads(team_store, monkeypatch)
    team_store.set_share("s-run", "private", "sunil")
    assert eng.search("rohit", "walrus exporter") == []
    team_store.set_share("s-run", "team", "sunil")
    assert eng.search("rohit", "walrus exporter") and read == [], "sharing changes who may read it, not its words"


def test_a_session_hidden_while_it_is_read_is_not_remembered_as_empty(team_store, monkeypatch):
    _running(team_store)
    eng = SearchEngine(team_store, now=REF)
    with monkeypatch.context() as m:
        m.setattr(team_store, "can_view", lambda *a: False)  # unshared between two statements of one query
        assert eng.search("rohit", "zebra quantum deadlock") == []
    assert eng.search("rohit", "zebra quantum deadlock")


def test_cache_memory_is_bounded(team_store, monkeypatch):
    monkeypatch.setattr(SearchEngine, "CACHE_SPARE", 2)
    eng = SearchEngine(team_store, now=REF)
    for i in range(12):
        _running(team_store, f"s-{i}")
        assert eng.search("rohit", "zebra quantum deadlock")
        team_store.delete_session(f"s-{i}", "sunil")
    _running(team_store)
    eng.search("rohit", "zebra quantum deadlock")
    assert len(eng._cache) <= 5 and len(eng._vectors) <= 5


def test_never_closed_session_is_not_called_current(team_store):
    _running(team_store, ts="2026-12-18T11:00:00+00:00")
    ans = SearchEngine(team_store, now=REF).ask("rohit", "Has anyone already solved the zebra quantum deadlock?")
    assert ans.text.startswith("Yes: Sunil worked on this") and "still in progress" not in ans.text
    assert "- Status: session was never closed; last update 2026-12-18 11:00 UTC (3 days ago)" in ans.text


def test_stored_live_record_is_labelled_in_related_lines_and_compare(team_store):
    for sid, dev, live in (("s-a", "sunil", False), ("s-b", "anjali", True)):
        _session(team_store, sid, dev, "PaymentAPI")
        team_store.upsert_decision(_record(sid, dev, "PaymentAPI", Verification.TEST_VERIFIED, live=live))
    eng = SearchEngine(team_store, now=datetime.now(timezone.utc))
    ans = eng.ask("rohit", "zebra quantum widget exporter")
    assert ans.sessions == ["s-a", "s-b"] and "- Status:" not in ans.text
    assert "(verification level: test_verified) (in progress)" in ans.text
    ans = eng.ask("rohit", "Compare Sunil and Anjali on the zebra quantum widget exporter")
    assert "### Anjali (in progress)" in ans.text and "### Sunil\n" in ans.text
    assert "Anjali = test_verified (in progress)" in ans.text and ans.text.count("- Status: still in progress") == 1


# --------------------------------------------------------------------- size caps (PLAN §11.5)
def test_record_block_caps(team_store):
    _session(team_store, "s-big", "sunil", "PaymentAPI")
    rec = _record("s-big", "sunil", "PaymentAPI", Verification.COMMITTED, [f"c{i:06d}" for i in range(1, 31)])
    rec.files = [f"app/f{i}.py" for i in range(1, 41)]
    rec.attempts = [Attempt(f"try number {i}", "succeeded" if i in (5, 9) else "failed", [i],
                            [f"a{j}.py" for j in range(7)]) for i in range(1, 21)]
    team_store.upsert_decision(rec)
    text = SearchEngine(team_store, now=REF).ask("rohit", "zebra quantum widget exporter").text
    shown = [int(m) for m in re.findall(r"^  (\d+)\. \[", text, re.M)]
    assert shown == [1, 2, 9, 16, 17, 18, 19, 20]
    assert "  ... 12 more attempts not shown (11 failed)" in text
    assert "a4.py, +2 more)" in text and "a5.py" not in text
    assert "`app/f15.py`, +25 more" in text and "app/f16.py" not in text
    assert "c000030, +20 more" in text and "c000020" not in text


def test_eight_attempts_are_all_shown():
    from team_memory.search import pick_attempts
    assert pick_attempts(["failed"] * 8) == list(range(8))
    assert pick_attempts(["failed"] * 9) == [0, 1, 4, 5, 6, 7, 8]


def test_activity_lists_only_the_newest(team_store):
    base = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    _session(team_store, "s-many", "sunil", "PaymentAPI", events=[
        {"type": EventType.COMMAND, "command": f"step-{i:03d}", "status": Status.OK,
         "ts": (base + timedelta(seconds=i)).isoformat()} for i in range(1, 521)])
    eng = SearchEngine(team_store, now=REF)
    ans = eng.ask("rohit", "What commands did Sunil run yesterday?")
    assert ans.text.count("`step-") == 60 and "step-520" in ans.text and "step-461" in ans.text
    assert "step-460" not in ans.text and "at least 440 earlier ones are not shown" in ans.text
    assert "at least 500 command(s)" in ans.text


# ------------------------------------------------------------------------------- latency
def test_latency_sanity(engine):
    questions = [
        ("sunil", "What commands did Rohit run yesterday?"),
        ("priya", "Has anyone already fixed database connections timing out under load?"),
        ("arjun", "Why did we pick JWT over server-side sessions for the payments API?"),
        ("anjali", "Which sessions touched app/db.py?"),
        ("priya", "Compare how Priya and Vikram store access tokens."),
        ("arjun", "Settlement CSV export garbles merchant names with accents in Excel"),
    ]
    engine.ask("priya", "warm up")
    started = time.perf_counter()
    for _ in range(3):
        for requester, q in questions:
            engine.ask(requester, q)
    per_ask_ms = (time.perf_counter() - started) * 1000 / (3 * len(questions))
    assert per_ask_ms < 200


# ---------------------------------------------------------------- tracing coverage (PLAN §10.8)
def test_each_ask_is_one_search_ask_root(engine):
    from team_memory import observability

    rec = observability.RecordingTracer()
    observability.set_tracer(rec)
    questions = [("rohit", "How did Sunil implement JWT authentication?"),
                 ("sunil", "What commands did Rohit run yesterday?"),
                 ("priya", "Has anyone already solved the database connection timeout problem?")]
    for i, (who, q) in enumerate(questions, start=1):
        ans = engine.ask(who, q)
        roots = rec.roots()
        assert [r.name for r in roots] == ["search.ask"] * i
        assert roots[-1].user_id == who and roots[-1].output["intent"] == ans.intent
        assert roots[-1].metadata["result_count"] == len(ans.sessions)
    assert any(s.name == "search.rank" for s in rec.descendants(rec.roots()[0]))


# ------------------------------------------------------------------ exact dates and the team's time zone (§11.8)
def _dated(store):
    """Rohit: one command at 20:00 UTC on 12 December (= 01:30 on the 13th in India), one on the 13th, one on the 14th."""
    for dev in ("rohit", "priya", "kavya"):
        store.add_developer(dev, dev.title())
    for dev in ("rohit", "priya"):
        store.add_member("PaymentAPI", dev)
    store.add_member("DataPipeline", "kavya")
    _session(store, "s-dated", "rohit", "PaymentAPI", started="2026-12-12T20:00:00+00:00", events=[
        {"seq": 1, "type": EventType.COMMAND, "command": "echo late-12", "status": Status.OK,
         "ts": "2026-12-12T20:00:00+00:00"},
        {"seq": 2, "type": EventType.COMMAND, "command": "echo noon-13", "status": Status.OK,
         "ts": "2026-12-13T12:00:00+00:00"},
        {"seq": 3, "type": EventType.COMMAND, "command": "echo noon-14", "status": Status.OK,
         "ts": "2026-12-14T12:00:00+00:00"}])
    return SearchEngine(store, now=REF)


@pytest.mark.parametrize("question", [
    "What did Rohit do on 13th December?", "Show me Rohit's session on 13 December",
    "What was Rohit working on on 2026-12-13?", "What commands did Rohit run on 13/12/2026?",
    "Rohit, December 13th",
])
def test_exact_date_answers_only_that_day(store, question):
    ans = _dated(store).ask("priya", question)
    assert ans.intent == "activity" and "on 13 December 2026 (2026-12-13)" in ans.text
    assert "noon-13" in ans.text and "late-12" not in ans.text and "noon-14" not in ans.text
    assert ans.data["question"] == question and "Times are UTC" in ans.text


def test_exact_date_in_the_team_zone(store, monkeypatch):
    monkeypatch.setenv("TEAM_MEMORY_TIMEZONE", "Asia/Kolkata")
    eng = _dated(store)
    ans = eng.ask("priya", "What did Rohit do on 13th December?")
    assert "- 01:30 `echo late-12`" in ans.text and "- 17:30 `echo noon-13`" in ans.text
    assert "noon-14" not in ans.text and "Times are Asia/Kolkata" in ans.text
    got = eng.developer_activity("priya", "rohit", since="2026-12-13", until="2026-12-13")
    assert [e.seq for e in got] == [1, 2]


def test_exact_date_range(store):
    ans = _dated(store).ask("priya", "What did Rohit do between 13 and 14 December?")
    assert "noon-13" in ans.text and "noon-14" in ans.text and "late-12" not in ans.text


def test_exact_date_keeps_privacy(store):
    ans = _dated(store).ask("kavya", "What did Rohit do on 13th December?")
    assert ans.sessions == [] and "No activity from Rohit" in ans.text and "echo" not in ans.text


def test_date_in_another_kind_of_question_is_reported_as_not_applied(engine):
    ans = engine.ask("priya", "Why did Sunil choose JWT on 13 December?")
    assert ans.intent != "activity" or "2026-12-13" in ans.text
    ans = engine.ask("priya", "Has anyone already solved the database connection timeout before 13 December?")
    assert ans.intent == "cross_developer" and "Not limited to the date you named" in ans.text


def test_relative_days_follow_the_team_zone(seeded, monkeypatch):
    monkeypatch.setenv("TEAM_MEMORY_TIMEZONE", "Asia/Kolkata")
    since, until, _ = SearchEngine(seeded, now=REF)._time_window("yesterday")
    assert since.astimezone(timezone.utc).isoformat() == "2026-12-19T18:30:00+00:00"
    assert until - since == timedelta(days=1)
