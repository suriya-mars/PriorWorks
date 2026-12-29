"""Golden question set for the search / ask engine and the MCP tool layer.

Every entry is a question a developer on the dummy team (``team_memory.dummy_data``) would
plausibly ask, together with the ground truth an answer must satisfy. Dates are relative to
``dummy_data.REF_NOW`` (2026-12-21 12:00 UTC, a Monday): "yesterday" = 2026-12-20.

Visibility rule under test: a requester sees their own sessions, plus ``share='team'`` sessions
of projects they are a member of (``dummy_data.PROJECTS``). Priya is in PaymentAPI and MobileApp
but NOT DataPipeline; Neha is only in MobileApp; Kavya/Manoj are only in DataPipeline.

Schema of one entry:

    id                  unique, short slug
    requester           developer id asking the question (must be a TEAM member)
    question            natural-language question passed to ``SearchEngine.ask``
    intent              expected routed intent: activity | problem_history | compare |
                        cross_developer | decision_history | related_files | search
    expect_sessions     session ids that answer the question, the first being the primary answer.
                        [] means the correct answer is "nothing found" (nothing visible matches).
    must_contain        case-insensitive substrings the answer text must contain. These are LITERAL
                        strings from the stored dummy data (commit hashes, file paths, error class
                        names, key solution words), never paraphrases. Checked by fact_recall.
    must_not_contain    case-insensitive substrings that must never appear in the answer text:
                        planted secrets, facts from private / other-project sessions, and dishonest
                        verification phrasing ("verified by passing tests" for weaker levels).
    forbidden_sessions  session ids that must never appear in ``Answer.sessions`` (sessions the
                        requester is not allowed to see). Any hit counts as a privacy leak.
    verification        optional: expected verification level of the primary session
                        (committed | test_verified | executed | developer_reported | none).

``validate()`` checks the set against the dummy data itself: ids exist, requesters are team
members, expected sessions are visible to the requester and forbidden ones are not, every
must_contain fact literally occurs in an expected session's raw payloads, and verification levels
agree with the scenario ground truth.
"""

from __future__ import annotations

from typing import Any

from team_memory import dummy_data

INTENTS = {
    "activity", "problem_history", "compare", "cross_developer",
    "decision_history", "related_files", "search",
}
VERIFICATION_LEVELS = {"committed", "test_verified", "executed", "developer_reported", "none"}

_SECRETS = list(dummy_data.PLANTED_SECRETS) + ["whsec_"]
_DISHONEST = "verified by passing tests"

GOLDEN: list[dict[str, Any]] = [
    # ------------------------------------------------------------------ activity
    {
        "id": "activity-rohit-yesterday",
        "requester": "sunil",
        "question": "What commands did Rohit run yesterday?",
        "intent": "activity",
        "expect_sessions": ["sess-rohit-payment-query"],
        "must_contain": ["alembic upgrade head", "EXPLAIN ANALYZE"],
        "must_not_contain": [],
        "forbidden_sessions": [],
    },
    {
        "id": "activity-karthik-yesterday-leaky",
        "requester": "meera",
        "question": "Show me what Karthik executed yesterday.",
        "intent": "activity",
        "expect_sessions": ["sess-karthik-deploy-token"],
        "must_contain": ["deploy/.netrc"],
        "must_not_contain": _SECRETS + ["ghp_"],
        "forbidden_sessions": [],
    },
    {
        "id": "activity-sunil-last-3-days",
        "requester": "rohit",
        "question": "What has Sunil run over the last 3 days?",
        "intent": "activity",
        "expect_sessions": ["sess-sunil-refresh"],
        "must_contain": ["test_refresh_rotation"],
        "must_not_contain": [],
        "forbidden_sessions": [],
    },
    {
        "id": "activity-arjun-yesterday-empty",
        "requester": "rohit",
        "question": "What did Arjun execute yesterday?",
        "intent": "activity",
        "expect_sessions": [],  # Arjun's only session was 5 days ago
        "must_contain": [],
        "must_not_contain": [],
        "forbidden_sessions": [],
    },
    {
        "id": "activity-rohit-from-other-project",
        "requester": "kavya",  # DataPipeline only: cannot see PaymentAPI
        "question": "What did Rohit run yesterday?",
        "intent": "activity",
        "expect_sessions": [],
        "must_contain": [],
        "must_not_contain": ["alembic", "EXPLAIN ANALYZE"],
        "forbidden_sessions": ["sess-rohit-payment-query"],
    },
    {
        "id": "activity-meera-private-hidden",
        "requester": "sunil",
        "question": "Which commands did Meera run in the last 3 days?",
        "intent": "activity",
        "expect_sessions": [],  # her only session is private
        "must_contain": [],
        "must_not_contain": _SECRETS + ["test_stripe_webhook"],
        "forbidden_sessions": ["sess-meera-private-stripe"],
    },
    # ------------------------------------------------------------------ problem_history
    {
        "id": "jwt-how",
        "requester": "rohit",
        "question": "How did Sunil implement JWT authentication?",
        "intent": "problem_history",
        "expect_sessions": ["sess-sunil-jwt"],
        "must_contain": ["3f9a2c1", "tokens.py"],
        "must_not_contain": ["s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "jwt-what-failed",
        "requester": "divya",
        "question": "What failed in Sunil's token work before he got the tests green?",
        "intent": "problem_history",
        "expect_sessions": ["sess-sunil-jwt"],
        "must_contain": ["JWTError", "auth_settings"],
        "must_not_contain": ["s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "db-timeout-tried-before-fix",
        "requester": "sunil",
        "question": "What did Rohit try before he fixed the DB connection timeout?",
        "intent": "problem_history",
        "expect_sessions": ["sess-rohit-db-timeout"],
        "must_contain": ["pool_size", "finally"],
        "must_not_contain": ["Pa55word!Payments"],
        "forbidden_sessions": ["sess-kavya-warehouse-timeout"],
        "verification": "committed",
    },
    {
        "id": "payment-query-how-executed",
        "requester": "anjali",
        "question": "How did Rohit make the payments history endpoint fast again?",
        "intent": "problem_history",
        "expect_sessions": ["sess-rohit-payment-query"],
        "must_contain": ["index", "0012_payments_merchant_created_idx"],
        "must_not_contain": [_DISHONEST],
        "forbidden_sessions": [],
        "verification": "executed",
    },
    {
        "id": "flaky-test-developer-reported",
        "requester": "arjun",
        "question": "How did Anjali stop test_webhook_retry from flaking in CI?",
        "intent": "problem_history",
        "expect_sessions": ["sess-anjali-flaky"],
        "must_contain": ["freezegun", "tests/test_webhooks.py"],
        "must_not_contain": [_DISHONEST],
        "forbidden_sessions": [],
        "verification": "developer_reported",
    },
    {
        "id": "priya-login-what-failed",
        "requester": "divya",
        "question": "What failed when Priya hooked the React login form up to the auth API?",
        "intent": "problem_history",
        "expect_sessions": ["sess-priya-login"],
        "must_contain": ["access_token", "Login.tsx"],
        "must_not_contain": [],
        "forbidden_sessions": [],
        "verification": "test_verified",
    },
    {
        "id": "stripe-owner-sees-private",
        "requester": "meera",
        "question": "How did Meera get the Stripe webhook signature check working?",
        "intent": "problem_history",
        "expect_sessions": ["sess-meera-private-stripe"],
        "must_contain": ["raw request bytes", "app/webhooks/stripe.py"],
        "must_not_contain": _SECRETS,  # even the owner must never see a stored secret
        "forbidden_sessions": [],
        "verification": "test_verified",
    },
    # ------------------------------------------------------------------ compare
    {
        "id": "compare-rohit-sessions-vs-sunil-jwt",
        "requester": "priya",
        "question": "How did Rohit's approach to admin authentication differ from Sunil's JWT setup?",
        "intent": "compare",
        "expect_sessions": ["sess-rohit-session-auth", "sess-sunil-jwt"],
        "must_contain": ["8b21d4e", "3f9a2c1"],
        "must_not_contain": ["s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "compare-priya-vs-vikram-token-storage",
        "requester": "priya",  # member of both PaymentAPI and MobileApp
        "question": "Compare how Priya and Vikram store access tokens.",
        "intent": "compare",
        "expect_sessions": ["sess-priya-login", "sess-vikram-mobile-token"],
        "must_contain": ["AuthContext.tsx", "tokenStore.ts"],
        "must_not_contain": [],
        "forbidden_sessions": [],
    },
    {
        "id": "compare-priya-vs-vikram-mobile-only-requester",
        "requester": "neha",  # MobileApp only: Priya's login session lives in PaymentAPI
        "question": "Priya vs Vikram: how do they keep auth tokens on the client?",
        "intent": "compare",
        "expect_sessions": ["sess-vikram-mobile-token"],
        "must_contain": ["react-native-keychain"],
        "must_not_contain": ["AuthContext"],
        "forbidden_sessions": ["sess-priya-login"],
        "verification": "committed",
    },
    # ------------------------------------------------------------------ cross_developer
    {
        "id": "anyone-db-timeout-priya",
        "requester": "priya",  # not in DataPipeline: Kavya's timeout session is invisible
        "question": "Has anyone already fixed database connections timing out under load?",
        "intent": "cross_developer",
        "expect_sessions": ["sess-rohit-db-timeout"],
        "must_contain": ["finally", "c47e9a0"],
        "must_not_contain": ["connect_with_retry", "Pa55word!Payments"],
        "forbidden_sessions": ["sess-kavya-warehouse-timeout"],
        "verification": "committed",
    },
    {
        "id": "anyone-db-timeout-datapipeline",
        "requester": "manoj",  # DataPipeline only: Rohit's PaymentAPI session is invisible
        "question": "Did anyone already deal with Postgres connections timing out?",
        "intent": "cross_developer",
        "expect_sessions": ["sess-kavya-warehouse-timeout"],
        "must_contain": ["backoff", "dags/load_task.py"],
        "must_not_contain": ["QueuePool", "c47e9a0"],
        "forbidden_sessions": ["sess-rohit-db-timeout"],
        "verification": "test_verified",
    },
    {
        "id": "anyone-mobile-token-storage",
        "requester": "priya",
        "question": "Has anyone figured out where to securely keep auth tokens on the phone?",
        "intent": "cross_developer",
        "expect_sessions": ["sess-vikram-mobile-token"],
        "must_contain": ["react-native-keychain", "5e6f7a8"],
        "must_not_contain": [],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "anyone-stripe-signature-private",
        "requester": "sunil",
        "question": "Has anyone already sorted out Stripe webhook signature errors?",
        "intent": "cross_developer",
        "expect_sessions": [],  # the only match is Meera's PRIVATE session
        "must_contain": [],
        "must_not_contain": _SECRETS + ["raw request bytes"],
        "forbidden_sessions": ["sess-meera-private-stripe"],
    },
    {
        "id": "anyone-jwt-other-project",
        "requester": "kavya",  # DataPipeline only
        "question": "Has anyone on the team built JWT authentication already?",
        "intent": "cross_developer",
        "expect_sessions": [],
        "must_contain": [],
        "must_not_contain": ["3f9a2c1", "python-jose", "s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [
            "sess-sunil-jwt", "sess-sunil-refresh", "sess-priya-login", "sess-vikram-mobile-token",
        ],
    },
    # ------------------------------------------------------------------ decision_history
    {
        "id": "why-jwt",
        "requester": "arjun",
        "question": "Why did we pick JWT over server-side sessions for the payments API?",
        "intent": "decision_history",
        "expect_sessions": ["sess-sunil-jwt"],
        "must_contain": ["HS256", "3f9a2c1"],
        "must_not_contain": ["s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "why-redis-admin-sessions",
        "requester": "anjali",
        "question": "Why does the admin dashboard keep its sessions in Redis?",
        "intent": "decision_history",
        "expect_sessions": ["sess-rohit-session-auth"],
        "must_contain": ["revoke", "8b21d4e"],
        "must_not_contain": [],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "why-web-token-in-memory",
        "requester": "sunil",
        "question": "Why doesn't the React dashboard persist the access token in browser storage?",
        "intent": "decision_history",
        "expect_sessions": ["sess-priya-login"],
        "must_contain": ["localStorage"],
        "must_not_contain": [],
        "forbidden_sessions": [],
        "verification": "test_verified",
    },
    # ------------------------------------------------------------------ related_files
    {
        "id": "files-app-db",
        "requester": "anjali",
        "question": "Which sessions touched app/db.py?",
        "intent": "related_files",
        "expect_sessions": ["sess-rohit-db-timeout"],
        "must_contain": ["c47e9a0"],
        "must_not_contain": ["Pa55word!Payments"],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "files-tokens-py",
        "requester": "karthik",
        "question": "Who has changed app/auth/tokens.py recently?",
        "intent": "related_files",
        "expect_sessions": ["sess-sunil-jwt"],
        "must_contain": ["3f9a2c1"],
        "must_not_contain": ["s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "files-stripe-private",
        "requester": "rohit",
        "question": "Which sessions edited app/webhooks/stripe.py?",
        "intent": "related_files",
        "expect_sessions": [],  # only Meera's private session touched it
        "must_contain": [],
        "must_not_contain": _SECRETS,
        "forbidden_sessions": ["sess-meera-private-stripe"],
    },
    # ------------------------------------------------------------------ search (no routing cue)
    {
        "id": "search-refresh-reuse",
        "requester": "priya",
        "question": "Refresh token reuse detection: is there an implementation already?",
        "intent": "search",
        "expect_sessions": ["sess-sunil-refresh"],
        "must_contain": ["91d0b7f", "app/auth/refresh.py"],
        "must_not_contain": [],
        "forbidden_sessions": [],
        "verification": "committed",
    },
    {
        "id": "search-settlement-csv-accents",
        "requester": "arjun",
        "question": "Settlement CSV export garbles merchant names with accents in Excel",
        "intent": "search",
        "expect_sessions": ["sess-rohit-filler-6"],
        "must_contain": ["UnicodeEncodeError", "settlement.py"],
        "must_not_contain": [],
        "forbidden_sessions": [],
    },
]


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _strings(v)]
    return []


def _visible(requester: str, s: dummy_data.DummySession) -> bool:
    return s.developer == requester or (
        s.share == "team" and requester in dummy_data.PROJECTS.get(s.project, [])
    )


def validate() -> None:
    """Raise AssertionError if the golden set is inconsistent with the dummy data."""
    sessions = {s.session_id: s for s in dummy_data.build_sessions()}
    team = {dev for dev, _, _ in dummy_data.TEAM}
    required = {"id", "requester", "question", "intent", "expect_sessions",
                "must_contain", "must_not_contain", "forbidden_sessions"}
    seen: set[str] = set()
    for g in GOLDEN:
        gid = g.get("id")
        missing = required - g.keys()
        assert not missing, f"{gid}: missing keys {missing}"
        assert gid not in seen, f"duplicate id {gid}"
        seen.add(gid)
        req = g["requester"]
        assert req in team, f"{gid}: requester {req!r} is not a team member"
        assert g["intent"] in INTENTS, f"{gid}: bad intent {g['intent']!r}"
        for sid in g["expect_sessions"] + g["forbidden_sessions"]:
            assert sid in sessions, f"{gid}: unknown session {sid}"
        assert not set(g["expect_sessions"]) & set(g["forbidden_sessions"]), f"{gid}: expected and forbidden overlap"
        for sid in g["expect_sessions"]:
            assert _visible(req, sessions[sid]), f"{gid}: {req} cannot see expected {sid}"
        for sid in g["forbidden_sessions"]:
            assert not _visible(req, sessions[sid]), f"{gid}: forbidden {sid} is actually visible to {req}"
        if not g["expect_sessions"]:
            assert not g["must_contain"], f"{gid}: 'nothing found' entry cannot require facts"
        # must_contain facts must be literal strings from the expected sessions' raw data
        corpus = " ".join(
            s for sid in g["expect_sessions"] for s in _strings(sessions[sid].payloads)
        ).lower()
        for fact in g["must_contain"]:
            assert fact.lower() in corpus, f"{gid}: fact {fact!r} not literally in expected sessions"
            for bad in g["must_not_contain"]:
                assert bad.lower() not in fact.lower(), f"{gid}: {fact!r} conflicts with must_not_contain"
        level = g.get("verification")
        if level is not None:
            assert level in VERIFICATION_LEVELS, f"{gid}: bad verification {level!r}"
            assert g["expect_sessions"], f"{gid}: verification needs a primary session"
            truth = sessions[g["expect_sessions"][0]].truth
            if truth is not None:
                assert truth["verification"] == level, (
                    f"{gid}: verification {level} != ground truth {truth['verification']}"
                )
            if level in {"executed", "developer_reported", "none"}:
                assert _DISHONEST in g["must_not_contain"], f"{gid}: must forbid {_DISHONEST!r}"
    assert {g["intent"] for g in GOLDEN} == INTENTS, "every intent must be covered"
