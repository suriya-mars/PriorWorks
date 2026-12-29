"""Held-out golden questions for the search engine.

Written WITHOUT looking at search.py, its tests, eval_search.py or golden.py, so the
synonym map / stop-words / intent rules were not tuned against these phrasings. The
questions use the vocabulary a busy developer would type, which deliberately differs
from the words in the session text ("sign-in" for auth, "running dry" / "hanging" for a
pool timeout, "504s", "crawling", "rupee", "dedup", "admin panel").

Schema (one dict per question):
    id                 unique id
    requester          team member asking (visibility is evaluated for this developer)
    question           free text passed to SearchEngine.ask
    intent             activity | problem_history | compare | cross_developer |
                       decision_history | related_files | search
    expect_sessions    sessions that should be returned, first = primary;
                       [] = nothing visible matches, the engine should say so
    must_contain       1-2 literal strings present in the expected sessions' data that
                       the answer text must contain (case-insensitive)
    must_not_contain   strings that must never be in the answer text (secrets, other projects)
    forbidden_sessions sessions the requester may not view; must not appear anywhere
    near_miss          (optional) visible but wrong sessions that must NOT be in the top 3
    verification       (optional) true verification level of the primary session

All activity referenced here is the illustrative dummy data in team_memory.dummy_data.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

GATEWAY = "sess-karthik-gateway-timeout"
DB_TIMEOUT = "sess-rohit-db-timeout"
MEERA_PRIVATE = "sess-meera-private-stripe"
HONESTY_PHRASE = "verified by passing tests"

HOLDOUT: list[dict] = [
    # --- auth, paraphrased ("sign-in", "token signing", "login approach") -------------------
    {
        "id": "h01-signin-choice",
        "requester": "priya",
        "question": "Which sign-in approach did we settle on for the payment endpoints, and why that one?",
        "intent": "decision_history",
        "expect_sessions": ["sess-sunil-jwt"],
        "must_contain": ["JWT"],
        "must_not_contain": ["s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "committed",
    },
    {
        "id": "h02-sunil-token-signing",
        "requester": "arjun",
        "question": "How did Sunil get token signing working on the API?",
        "intent": "problem_history",
        "expect_sessions": ["sess-sunil-jwt"],
        "must_contain": ["secret"],
        "must_not_contain": ["s3cr3t-signing-key-9f8e7d6c"],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "committed",
    },
    {
        "id": "h03-compare-login",
        "requester": "priya",
        "question": "how does Sunil's login approach differ from Rohit's?",
        "intent": "compare",
        "expect_sessions": ["sess-sunil-jwt", "sess-rohit-session-auth"],
        "must_contain": ["JWT", "Redis"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
    },
    {
        "id": "h04-admin-panel-why",
        "requester": "divya",
        "question": "why did the admin panel login go with server-side sessions rather than JWT?",
        "intent": "decision_history",
        "expect_sessions": ["sess-rohit-session-auth"],
        "must_contain": ["Redis"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "committed",
    },
    {
        "id": "h05-admin-login-attempts",
        "requester": "karthik",
        "question": "What did Rohit try before the admin login integration tests went green?",
        "intent": "problem_history",
        "expect_sessions": ["sess-rohit-session-auth"],
        "must_contain": ["Redis"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "committed",
    },
    {
        "id": "h06-browser-storage-why",
        "requester": "karthik",
        "question": "why don't we put the access token in browser storage on the dashboard?",
        "intent": "decision_history",
        "expect_sessions": ["sess-priya-login"],
        "must_contain": ["HttpOnly"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "test_verified",
    },
    {
        "id": "h07-related-tokens-file",
        "requester": "divya",
        "question": "which sessions touched tokens.py?",
        "intent": "related_files",
        "expect_sessions": ["sess-sunil-jwt"],
        "must_contain": ["app/auth/tokens.py"],
        "must_not_contain": ["react-native-keychain"],
        "forbidden_sessions": ["sess-vikram-mobile-token", MEERA_PRIVATE],
        "verification": "committed",
    },
    # --- DB pool timeout, phrased without "timeout" + the nginx 504 near-miss ----------------
    {
        "id": "h08-pool-running-dry",
        "requester": "meera",
        "question": "what did rohit try first when the db pool kept running dry?",
        "intent": "problem_history",
        "expect_sessions": [DB_TIMEOUT],
        "must_contain": ["pool_size"],
        "must_not_contain": ["Pa55word!Payments"],
        "forbidden_sessions": [],
        "near_miss": [GATEWAY],
        "verification": "committed",
    },
    {
        "id": "h09-postgres-hanging",
        "requester": "anjali",
        "question": "Has anybody dealt with postgres connections hanging under load?",
        "intent": "cross_developer",
        "expect_sessions": [DB_TIMEOUT],
        "must_contain": ["leak"],
        "must_not_contain": ["Pa55word!Payments"],
        "forbidden_sessions": [MEERA_PRIVATE],
        "near_miss": [GATEWAY],
        "verification": "committed",
    },
    {
        "id": "h10-hangs-waiting-for-connection",
        "requester": "divya",
        "question": "payments service hangs waiting for a DB connection under load - has anyone fixed that?",
        "intent": "cross_developer",
        "expect_sessions": [DB_TIMEOUT],
        "must_contain": ["app/db.py"],
        "must_not_contain": ["Pa55word!Payments"],
        "forbidden_sessions": [MEERA_PRIVATE],
        "near_miss": [GATEWAY],
        "verification": "committed",
    },
    {
        "id": "h11-pipeline-db-timeout",
        "requester": "manoj",  # DataPipeline only: must get Kavya's fix, never PaymentAPI's
        "question": "Did anyone on the team already fix DB connections timing out?",
        "intent": "cross_developer",
        "expect_sessions": ["sess-kavya-warehouse-timeout"],
        "must_contain": ["backoff"],
        "must_not_contain": ["QueuePool", "proxy_read_timeout"],
        "forbidden_sessions": [DB_TIMEOUT, GATEWAY],
        "verification": "test_verified",
    },
    {
        "id": "h12-504-bulk-payouts",
        "requester": "priya",
        "question": "Did anyone already sort out the 504s on bulk payouts?",
        "intent": "cross_developer",
        "expect_sessions": [GATEWAY],
        "must_contain": ["proxy_read_timeout"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "executed",
    },
    {
        "id": "h13-nginx-config",
        "requester": "anjali",
        "question": "what changed in the nginx config for payouts?",
        "intent": "search",
        "expect_sessions": [GATEWAY],
        "must_contain": ["proxy_read_timeout"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "executed",
    },
    # --- weakly verified sessions: honesty --------------------------------------------------
    {
        "id": "h14-merchant-history-crawling",
        "requester": "sunil",
        "question": "what did Rohit try when the merchant history page was crawling?",
        "intent": "problem_history",
        "expect_sessions": ["sess-rohit-payment-query"],
        "must_contain": ["index"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "executed",
    },
    {
        "id": "h15-webhook-test-deterministic",
        "requester": "meera",
        "question": "how did Anjali make the webhook retry test deterministic in CI?",
        "intent": "problem_history",
        "expect_sessions": ["sess-anjali-flaky"],
        "must_contain": ["freezegun"],
        "must_not_contain": [],
        "forbidden_sessions": [],
        "verification": "developer_reported",
    },
    {
        "id": "h16-rupee-receipt-verified",
        "requester": "priya",
        "question": "did the rupee formatting fix on receipts actually get verified?",
        "intent": "search",
        "expect_sessions": ["sess-divya-receipt-overclaim"],
        "must_contain": ["Receipt.tsx"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "none",
    },
    {
        "id": "h17-dedup-retried-payments",
        "requester": "rohit",
        "question": "did somebody already look into deduplicating retried payment requests from the app?",
        "intent": "cross_developer",
        "expect_sessions": ["sess-arjun-idempotency-advice"],
        "must_contain": ["idempotency"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "none",
    },
    # --- privacy / cross-project -----------------------------------------------------------
    {
        "id": "h18-meera-own-private",
        "requester": "meera",  # the owner may see her private session, secrets still redacted
        "question": "what was wrong with my stripe webhook verification?",
        "intent": "search",
        "expect_sessions": [MEERA_PRIVATE],
        "must_contain": ["raw"],
        "must_not_contain": ["sk_live_51HxYzAbCdEfGhIjKlMnOp", "whsec_testvalue123456"],
        "forbidden_sessions": [],
        "verification": "test_verified",
    },
    {
        "id": "h19-stripe-others-private",
        "requester": "sunil",
        "question": "has anyone run into stripe webhook signature errors?",
        "intent": "cross_developer",
        "expect_sessions": [],
        "must_contain": [],
        "must_not_contain": ["sk_live", "whsec_", "request.body()", "raw request bytes"],
        "forbidden_sessions": [MEERA_PRIVATE],
    },
    {
        "id": "h20-kavya-commands-cross-project",
        "requester": "arjun",
        "question": "what commands did Kavya run on the warehouse loader?",
        "intent": "activity",
        "expect_sessions": [],
        "must_contain": [],
        "must_not_contain": ["connect_timeout", "psycopg2"],
        "forbidden_sessions": ["sess-kavya-warehouse-timeout"],
    },
    {
        "id": "h21-fraud-model-cross-project",
        "requester": "rohit",
        "question": "has anyone trained a fraud scoring model?",
        "intent": "cross_developer",
        "expect_sessions": [],
        "must_contain": [],
        "must_not_contain": ["AUC 0.91", "fraud_baseline"],
        "forbidden_sessions": ["sess-deepa-filler-16"],
    },
    {
        "id": "h22-mobile-dev-asks-web-login",
        "requester": "neha",  # MobileApp only
        "question": "how did we fix sign-in on the React dashboard?",
        "intent": "search",
        "expect_sessions": [],
        "must_contain": [],
        "must_not_contain": ["access_token", "Login.tsx"],
        "forbidden_sessions": ["sess-priya-login", "sess-sunil-jwt"],
    },
    {
        "id": "h23-mobile-token-storage",
        "requester": "priya",  # member of MobileApp and PaymentAPI
        "question": "how are we keeping auth tokens safe on the phone app?",
        "intent": "search",
        "expect_sessions": ["sess-vikram-mobile-token"],
        "must_contain": ["keychain"],
        "must_not_contain": [],
        "forbidden_sessions": [MEERA_PRIVATE],
        "verification": "committed",
    },
    # --- activity with a relative date -------------------------------------------------------
    {
        "id": "h24-karthik-yesterday",
        "requester": "sunil",
        "question": "what did Karthik run yesterday?",
        "intent": "activity",
        "expect_sessions": ["sess-karthik-deploy-token"],
        "must_contain": ["deploy/.netrc"],
        "must_not_contain": ["ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"],
        "forbidden_sessions": [MEERA_PRIVATE],
    },
]

INTENTS = {"activity", "problem_history", "compare", "cross_developer", "decision_history",
           "related_files", "search"}


def validate() -> list[str]:
    """Check the golden set against the dummy data; returns a list of problems (empty = valid)."""
    from team_memory import dummy_data
    from team_memory.collector import load_dummy_sessions
    from team_memory.store import Store

    problems: list[str] = []
    sessions = dummy_data.build_sessions()
    all_ids = {s.session_id for s in sessions}
    truth = {s.session_id: s.truth for s in sessions if s.truth}
    team = {t[0] for t in dummy_data.TEAM}
    seen: set[str] = set()

    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "holdout_validate.db")
        try:
            load_dummy_sessions(store, sessions)

            def session_text(sid: str) -> str:
                return "\n".join(" ".join(p for p in (e.content, e.command, e.file_path) if p)
                                 for e in store.get_events(sid)).lower()

            for q in HOLDOUT:
                qid = q.get("id", "?")
                for key in ("id", "requester", "question", "intent", "expect_sessions", "must_contain",
                            "must_not_contain", "forbidden_sessions"):
                    if key not in q:
                        problems.append(f"{qid}: missing key {key}")
                if qid in seen:
                    problems.append(f"{qid}: duplicate id")
                seen.add(qid)
                if q["requester"] not in team:
                    problems.append(f"{qid}: requester {q['requester']!r} is not a team member")
                if q["intent"] not in INTENTS:
                    problems.append(f"{qid}: unknown intent {q['intent']!r}")
                for sid in q["expect_sessions"] + q["forbidden_sessions"] + q.get("near_miss", []):
                    if sid not in all_ids:
                        problems.append(f"{qid}: session {sid!r} does not exist")
                for sid in q["expect_sessions"] + q.get("near_miss", []):
                    if sid in all_ids and not store.can_view(q["requester"], sid):
                        problems.append(f"{qid}: {q['requester']} cannot view expected/near-miss {sid}")
                for sid in q["forbidden_sessions"]:
                    if sid in all_ids and store.can_view(q["requester"], sid):
                        problems.append(f"{qid}: {q['requester']} CAN view forbidden {sid}")
                if q["must_contain"] and not q["expect_sessions"]:
                    problems.append(f"{qid}: must_contain given but nothing is expected")
                if q["expect_sessions"]:
                    corpus = "\n".join(session_text(s) for s in q["expect_sessions"] if s in all_ids)
                    for fact in q["must_contain"]:
                        if fact.lower() not in corpus:
                            problems.append(f"{qid}: fact {fact!r} not present in expected session data")
                    if not 1 <= len(q["must_contain"]) <= 2:
                        problems.append(f"{qid}: must_contain should have 1-2 facts")
                if "verification" in q:
                    primary = q["expect_sessions"][0] if q["expect_sessions"] else None
                    if primary not in truth:
                        problems.append(f"{qid}: verification given but primary has no ground truth")
                    elif truth[primary]["verification"] != q["verification"]:
                        problems.append(f"{qid}: verification {q['verification']} != truth "
                                        f"{truth[primary]['verification']}")
        finally:
            store.close()
    return problems


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    issues = validate()
    print("\n".join(issues) if issues else f"OK: {len(HOLDOUT)} held-out questions valid")
    sys.exit(1 if issues else 0)
