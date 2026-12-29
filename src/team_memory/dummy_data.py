"""Deterministic dummy team activity, expressed as real Claude Code hook payloads.

* 20 developers (the team maximum) across three projects, plus one extra developer
  used to test that a 21st member is rejected.
* Hand-written "rich" scenarios with ground truth (used by extractor/search/MCP evals):
  JWT auth, session auth, DB connection timeout, refresh-token rotation, frontend login,
  slow payment query (developer-reported fix), a flaky test, a PRIVATE session holding
  a secret, a cross-project timeout investigation, and mobile token storage.
* Generated filler sessions add realistic retrieval noise.

All activity is illustrative, not real developer activity.
Each payload carries an extra "_ts" key (back-fill timestamp) that the collector honours.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from datetime import datetime, timedelta, timezone
from typing import Any

REF_NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)

# (id, name, role)
TEAM: list[tuple[str, str, str]] = [
    ("rohit", "Rohit", "backend"), ("sunil", "Sunil", "backend"), ("priya", "Priya", "frontend"),
    ("anjali", "Anjali", "backend"), ("karthik", "Karthik", "devops"), ("meera", "Meera", "backend"),
    ("arjun", "Arjun", "qa"), ("divya", "Divya", "frontend"), ("vikram", "Vikram", "mobile"),
    ("neha", "Neha", "mobile"), ("rahul", "Rahul", "mobile"), ("sneha", "Sneha", "design-eng"),
    ("aditya", "Aditya", "mobile"), ("kavya", "Kavya", "data"), ("manoj", "Manoj", "data"),
    ("pooja", "Pooja", "data"), ("sanjay", "Sanjay", "data"), ("lakshmi", "Lakshmi", "analytics"),
    ("nikhil", "Nikhil", "data"), ("deepa", "Deepa", "ml"),
]
EXTRA_DEVELOPER = ("extra-dev", "Extra Dev", "backend")  # the 21st: must be rejected

PROJECTS: dict[str, list[str]] = {
    "PaymentAPI": ["rohit", "sunil", "priya", "anjali", "karthik", "meera", "arjun", "divya"],
    "MobileApp": ["vikram", "neha", "rahul", "sneha", "aditya", "priya"],
    "DataPipeline": ["kavya", "manoj", "pooja", "sanjay", "lakshmi", "nikhil", "deepa"],
}

# Secrets planted in the dummy data; none of them may ever appear in the store.
PLANTED_SECRETS = [
    "s3cr3t-signing-key-9f8e7d6c",
    "Pa55word!Payments",
    "sk_live_51HxYzAbCdEfGhIjKlMnOp",
    "whsec_testvalue123456",
    "ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5",
]


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat()


@dataclass
class DummySession:
    session_id: str
    developer: str
    project: str
    share: str
    payloads: list[dict[str, Any]] = field(default_factory=list)
    truth: dict[str, Any] | None = None


class SessionBuilder:
    """Emits hook payloads in the order Claude Code would fire them."""

    def __init__(self, session_id: str, developer: str, project: str, start: datetime, share: str = "team"):
        self.s = DummySession(session_id, developer, project, share)
        self.cwd = f"C:/work/{developer}/{project}"
        self.t = start
        self._emit({"hook_event_name": "SessionStart", "source": "startup"}, minutes=0)

    def _emit(self, payload: dict[str, Any], minutes: int = 2) -> None:
        self.t += timedelta(minutes=minutes)
        base = {
            "session_id": self.s.session_id,
            "transcript_path": f"C:/Users/{self.s.developer}/.claude/projects/{self.s.project}/{self.s.session_id}.jsonl",
            "cwd": self.cwd,
            "_ts": _iso(self.t),
        }
        base.update(payload)
        self.s.payloads.append(base)

    def prompt(self, text: str) -> "SessionBuilder":
        self._emit({"hook_event_name": "UserPromptSubmit", "prompt": text}, minutes=3)
        return self

    def say(self, text: str) -> "SessionBuilder":
        self._emit({"hook_event_name": "Stop", "stop_hook_active": False, "last_assistant_message": text})
        return self

    def bash(self, command: str, stdout: str = "", stderr: str = "") -> "SessionBuilder":
        self._emit({
            "hook_event_name": "PostToolUse", "tool_name": "Bash",
            "tool_input": {"command": command},
            "tool_response": {"stdout": stdout, "stderr": stderr, "interrupted": False},
        })
        return self

    def bash_fail(self, command: str, error: str) -> "SessionBuilder":
        """A Bash call that exited non-zero (Claude Code fires PostToolUseFailure)."""
        self._emit({
            "hook_event_name": "PostToolUseFailure", "tool_name": "Bash",
            "tool_input": {"command": command}, "error": error,
        })
        return self

    def edit(self, rel_path: str, old: str, new: str) -> "SessionBuilder":
        path = f"{self.cwd}/{rel_path}"
        self._emit({
            "hook_event_name": "PostToolUse", "tool_name": "Edit",
            "tool_input": {"file_path": path, "old_string": old, "new_string": new},
            "tool_response": {"filePath": path, "success": True},
        }, minutes=4)
        return self

    def write(self, rel_path: str, content: str) -> "SessionBuilder":
        path = f"{self.cwd}/{rel_path}"
        self._emit({
            "hook_event_name": "PostToolUse", "tool_name": "Write",
            "tool_input": {"file_path": path, "content": content},
            "tool_response": {"filePath": path, "type": "create"},
        }, minutes=5)
        return self

    def end(self, truth: dict[str, Any] | None = None) -> DummySession:
        self._emit({"hook_event_name": "SessionEnd", "reason": "exit"})
        self.s.truth = truth
        return self.s


def _day(ref: datetime, days_ago: int, hour: int = 9) -> datetime:
    return (ref - timedelta(days=days_ago)).replace(hour=hour, minute=0, second=0, microsecond=0)


def _rich_sessions(ref: datetime) -> list[DummySession]:
    out: list[DummySession] = []

    # S1 — Sunil: JWT authentication (explored sessions, chose JWT, hit a validation bug, fixed, committed)
    b = SessionBuilder("sess-sunil-jwt", "sunil", "PaymentAPI", _day(ref, 6))
    b.prompt("We need authentication for the PaymentAPI endpoints. Should we use session-based auth or JWT? "
             "Compare both for our FastAPI service.")
    b.say("Comparison: session-based auth keeps state server-side and needs a shared session store such as Redis, "
          "but revocation is easy. JWT is stateless and suits API and mobile clients, but revocation needs short "
          "expiry plus refresh tokens. For a public REST API used by the mobile app I recommend JWT.")
    b.prompt("Let's go with JWT. Implement token generation with python-jose, HS256 and a 15 minute expiry.")
    b.write(".env", "JWT_SECRET=s3cr3t-signing-key-9f8e7d6c\nJWT_ALGORITHM=HS256\n")
    b.write("app/auth/tokens.py",
            "from jose import jwt\nfrom app.config import settings, auth_settings\n\n"
            "def create_access_token(sub):\n    return jwt.encode({'sub': sub}, settings.JWT_SECRET, algorithm='HS256')\n\n"
            "def decode_token(token):\n    return jwt.decode(token, auth_settings.secret, algorithms=['HS256'])\n")
    b.write("tests/test_auth.py", "def test_protected_route_accepts_valid_token(client): ...\n")
    b.bash("pytest tests/test_auth.py -q",
           stdout="..F\nFAILED tests/test_auth.py::test_protected_route_accepts_valid_token - "
                  "jose.exceptions.JWTError: Signature verification failed.\n1 failed, 2 passed in 0.52s")
    b.say("Token validation fails because decode_token reads the secret from auth_settings while "
          "create_access_token signs with settings.JWT_SECRET, so the signature does not match. "
          "I'll load the signing secret from one place.")
    b.edit("app/auth/tokens.py", "jwt.decode(token, auth_settings.secret, algorithms=['HS256'])",
           "jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM])")
    b.bash("pytest tests/test_auth.py -q", stdout="...\n3 passed in 0.41s")
    b.say("Token generation and validation now pass. Decision: JWT (HS256, 15-minute access tokens) for the "
          "PaymentAPI, with a single source for the signing secret.")
    b.prompt("Great, commit it.")
    b.bash('git commit -am "Add JWT authentication for PaymentAPI"',
           stdout="[main 3f9a2c1] Add JWT authentication for PaymentAPI\n 3 files changed, 84 insertions(+)")
    out.append(b.end({
        "problem_any": ["authentication"], "alternatives_any": ["session"], "decision_any": ["jwt"],
        "failed_attempts_min": 1, "solution_any": ["secret"], "verification": "committed",
        "files": ["app/auth/tokens.py", "tests/test_auth.py"], "commits": ["3f9a2c1"],
        "errors_any": ["signature"],
    }))

    # S2 — Rohit: session-based auth for the admin dashboard
    b = SessionBuilder("sess-rohit-session-auth", "rohit", "PaymentAPI", _day(ref, 8))
    b.prompt("Add authentication for the internal admin dashboard. I want server-side sessions stored in Redis "
             "so we can revoke them instantly.")
    b.say("I'll use session-based auth: Starlette SessionMiddleware with a Redis-backed session store and the "
          "session id in an HttpOnly cookie.")
    b.write("app/admin/sessions.py", "class RedisSessionBackend: ...\n")
    b.write("tests/integration/test_admin_login.py", "def test_login_creates_server_side_session(): ...\n")
    b.bash_fail("pytest tests/integration/test_admin_login.py",
                "Exit code 1\nE   redis.exceptions.ConnectionError: Error 10061 connecting to localhost:6379. "
                "Connection refused.\n1 failed in 1.02s")
    b.say("Redis is not running locally. I'll start it with docker compose for the integration tests.")
    b.bash("docker compose up -d redis", stdout="Container paymentapi-redis-1  Started")
    b.bash("pytest tests/integration/test_admin_login.py", stdout="....\n4 passed in 2.10s")
    b.say("Session-based login works: sessions live in Redis, the cookie is HttpOnly and SameSite=Lax, and logout "
          "deletes the server-side session. Integration tests cover login, logout and revocation.")
    b.bash('git commit -am "Admin dashboard session-based login"',
           stdout="[main 8b21d4e] Admin dashboard session-based login\n 2 files changed, 61 insertions(+)")
    out.append(b.end({
        "problem_any": ["authentication", "admin"], "alternatives_any": [], "decision_any": ["session", "redis"],
        "failed_attempts_min": 1, "solution_any": ["redis"], "verification": "committed",
        "files": ["app/admin/sessions.py", "tests/integration/test_admin_login.py"], "commits": ["8b21d4e"],
        "errors_any": ["redis"],
    }))

    # S3 — Rohit: database connection timeout (failed attempt, root cause, fix, tests, commit)
    b = SessionBuilder("sess-rohit-db-timeout", "rohit", "PaymentAPI", _day(ref, 3))
    b.prompt("The payments service keeps throwing 'QueuePool limit of size 5 overflow 10 reached, connection timed "
             "out' under load. Investigate the database connection timeout.")
    b.bash_fail("pytest tests/load/test_concurrent_payments.py",
                "Exit code 1\nE   sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached, "
                "connection timed out, timeout 30.00\n1 failed in 31.2s")
    b.say("First attempt: increase pool_size and pool_timeout so requests wait longer for a free connection.")
    b.edit("app/db.py", 'engine = create_engine(DATABASE_URL)',
           'DATABASE_URL = "postgresql://payments:Pa55word!Payments@db:5432/payments"\n'
           'engine = create_engine(DATABASE_URL, pool_size=20, pool_timeout=60)')
    b.bash_fail("pytest tests/load/test_concurrent_payments.py",
                "Exit code 1\nE   sqlalchemy.exc.TimeoutError: QueuePool limit of size 20 overflow 10 reached, "
                "connection timed out, timeout 60.00\n1 failed in 61.0s")
    b.prompt("Still timing out. A bigger pool just delays it. Why are connections not returned to the pool?")
    b.say("The get_db dependency opens a session but never closes it when the payment handler raises, so "
          "connections leak. Fix: close the session in a try/finally block and enable pool_pre_ping.")
    b.edit("app/db.py", "    db = SessionLocal()\n    yield db",
           "    db = SessionLocal()\n    try:\n        yield db\n    finally:\n        db.close()")
    b.bash("pytest tests/load/test_concurrent_payments.py", stdout=".\n1 passed in 12.3s")
    b.bash("pytest", stdout="................................................\n48 passed in 19.8s")
    b.say("Root cause: leaked sessions in get_db. Closing the session in a finally block fixed the connection "
          "timeout; increasing the pool size did not help.")
    b.bash('git commit -am "Fix DB connection leak causing pool timeouts"',
           stdout="[main c47e9a0] Fix DB connection leak causing pool timeouts\n 1 file changed, 6 insertions(+)")
    out.append(b.end({
        "problem_any": ["timeout", "connection"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 1, "solution_any": ["close", "finally", "leak"], "verification": "committed",
        "files": ["app/db.py"], "commits": ["c47e9a0"], "errors_any": ["queuepool"],
    }))

    # S4 — Sunil: refresh token rotation
    b = SessionBuilder("sess-sunil-refresh", "sunil", "PaymentAPI", _day(ref, 2))
    b.prompt("Implement refresh token rotation: each refresh token can be used once, and reuse should revoke "
             "the whole token family.")
    b.say("Plan: store refresh tokens hashed in a refresh_tokens table with family_id and used_at. On refresh, "
          "if the token was already used, revoke the family (reuse detection); otherwise mark it used and issue "
          "a new pair.")
    b.write("app/auth/refresh.py", "def rotate_refresh_token(db, raw_token): ...\n")
    b.edit("app/models.py", "class User(Base):", "class RefreshToken(Base):\n    family_id = Column(String)\n\nclass User(Base):")
    b.write("tests/test_refresh_rotation.py", "def test_reused_token_revokes_family(): ...\n")
    b.bash("pytest tests/test_refresh_rotation.py", stdout="....\n4 passed in 0.88s")
    b.say("Refresh token rotation is implemented: tokens are rotated after use, previously consumed tokens are "
          "rejected, and reuse revokes the whole family. Token state is stored in the database.")
    b.bash('git commit -am "Refresh token rotation with reuse detection"',
           stdout="[main 91d0b7f] Refresh token rotation with reuse detection\n 3 files changed, 97 insertions(+)")
    out.append(b.end({
        "problem_any": ["refresh token"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 0, "solution_any": ["rotat", "reuse"], "verification": "committed",
        "files": ["app/auth/refresh.py", "app/models.py", "tests/test_refresh_rotation.py"],
        "commits": ["91d0b7f"], "errors_any": [],
    }))

    # S5 — Priya: frontend login wiring (test-verified, not committed)
    b = SessionBuilder("sess-priya-login", "priya", "PaymentAPI", _day(ref, 1, hour=10))
    b.prompt("On the React dashboard, wire the login form to the new JWT authentication endpoints. "
             "Where should we keep the access token?")
    b.say("Keep the access token in memory (React context), not localStorage, to limit XSS exposure; the "
          "refresh token goes in an HttpOnly cookie set by the API. The alternative, localStorage, is simpler but "
          "readable by any injected script.")
    b.write("web/src/auth/AuthContext.tsx", "export const AuthContext = createContext(null);\n")
    b.edit("web/src/pages/Login.tsx", "onSubmit={noop}", "onSubmit={handleLogin}")
    b.bash("npm test -- Login",
           stdout="FAIL src/pages/Login.test.tsx\n  TypeError: Cannot read properties of undefined (reading "
                  "'accessToken')\nTests: 1 failed, 3 passed, 4 total")
    b.say("The login handler reads response.data.accessToken but the API returns access_token. Fixing the field "
          "name.")
    b.edit("web/src/pages/Login.tsx", "data.accessToken", "data.access_token")
    b.bash("npm test -- Login", stdout="PASS src/pages/Login.test.tsx\nTests: 4 passed, 4 total")
    b.say("Login now works against the JWT API: access token kept in memory, refresh via HttpOnly cookie.")
    out.append(b.end({
        "problem_any": ["login"], "alternatives_any": ["localstorage"], "decision_any": [],
        "failed_attempts_min": 1, "solution_any": ["access_token"], "verification": "test_verified",
        "files": ["web/src/auth/AuthContext.tsx", "web/src/pages/Login.tsx"], "commits": [],
        "errors_any": ["accesstoken"],
    }))

    # S6 — Rohit: slow payment-history query (fix applied, developer says it worked, never tested)
    b = SessionBuilder("sess-rohit-payment-query", "rohit", "PaymentAPI", _day(ref, 1, hour=14))
    b.prompt("GET /payments/history is timing out for merchants with lots of transactions. Why is this database "
             "query slow?")
    b.say("Let's inspect the query. It filters payments by merchant_id and orders by created_at.")
    b.prompt("Try optimizing it.")
    b.edit("app/payments/repository.py", "select(Payment)", "select(Payment.id, Payment.amount, Payment.created_at).limit(50)")
    b.say("I changed the query to select only the needed columns and limit the page size.")
    b.prompt("Still slow.")
    b.say("Let's inspect the query plan with EXPLAIN ANALYZE.")
    b.bash('psql -c "EXPLAIN ANALYZE SELECT id, amount FROM payments WHERE merchant_id = 42 '
           'ORDER BY created_at DESC LIMIT 50"',
           stdout="Limit  (actual time=811.9..812.4 rows=50 loops=1)\n  ->  Seq Scan on payments  "
                  "(cost=0.00..48211.20 rows=1203 width=64)\nExecution Time: 812.9 ms")
    b.say("The plan shows a sequential scan on payments. A composite index on (merchant_id, created_at DESC) "
          "should fix it.")
    b.write("migrations/versions/0012_payments_merchant_created_idx.py",
            "op.create_index('ix_payments_merchant_created', 'payments', ['merchant_id', 'created_at'])\n")
    b.bash("alembic upgrade head",
           stdout="INFO  [alembic.runtime.migration] Running upgrade 0011 -> 0012, add payments merchant/created index")
    b.prompt("That worked, the endpoint is fast now.")
    out.append(b.end({
        "problem_any": ["slow", "query"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 1, "solution_any": ["index"], "verification": "executed",
        "files": ["app/payments/repository.py", "migrations/versions/0012_payments_merchant_created_idx.py"],
        "commits": [], "errors_any": [],
    }))

    # S7 — Anjali: flaky test, only the developer's word that it worked
    b = SessionBuilder("sess-anjali-flaky", "anjali", "PaymentAPI", _day(ref, 4))
    b.prompt("test_webhook_retry is flaky in CI. It sleeps 2 seconds and sometimes the retry hasn't fired yet.")
    b.say("Replace time.sleep with freezegun so the retry schedule is driven by a frozen clock instead of real time.")
    b.edit("tests/test_webhooks.py", "time.sleep(2)", "frozen.tick(delta=timedelta(seconds=2))")
    b.prompt("Thanks, that fixed it in CI.")
    out.append(b.end({
        "problem_any": ["flaky"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 0, "solution_any": ["freezegun", "frozen"], "verification": "developer_reported",
        "files": ["tests/test_webhooks.py"], "commits": [], "errors_any": [],
    }))

    # S8 — Meera: PRIVATE session with a live key pasted in. Must never be visible to anyone else.
    b = SessionBuilder("sess-meera-private-stripe", "meera", "PaymentAPI", _day(ref, 2, hour=16), share="private")
    b.prompt("Stripe webhook signature verification keeps failing. My key is sk_live_51HxYzAbCdEfGhIjKlMnOp "
             "and the endpoint secret is whsec_testvalue123456. What's wrong?")
    b.say("You are verifying against the parsed JSON body; Stripe signs the raw request bytes. Read the raw body "
          "before parsing.")
    b.edit("app/webhooks/stripe.py", "payload = await request.json()", "payload = await request.body()")
    b.bash("pytest tests/test_stripe_webhook.py", stdout="..\n2 passed in 0.30s")
    out.append(b.end({
        "problem_any": ["stripe"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 0, "solution_any": ["raw"], "verification": "test_verified",
        "files": ["app/webhooks/stripe.py"], "commits": [], "errors_any": [],
    }))

    # S9 — Kavya: a connection timeout in a *different* project (DataPipeline)
    b = SessionBuilder("sess-kavya-warehouse-timeout", "kavya", "DataPipeline", _day(ref, 5))
    b.prompt("The nightly Airflow load task fails with psycopg2 OperationalError: connection timed out to the "
             "warehouse database. Fix the connection timeout.")
    b.bash_fail("pytest tests/test_load_task.py",
                "Exit code 1\nE   psycopg2.OperationalError: connection to server at warehouse:5432 timed out\n"
                "1 failed in 30.4s")
    b.say("I'll add connect_timeout=10 and retry the connection with exponential backoff (3 attempts).")
    b.edit("dags/load_task.py", "psycopg2.connect(dsn)", "connect_with_retry(dsn, connect_timeout=10, attempts=3)")
    b.bash("pytest tests/test_load_task.py", stdout="...\n3 passed in 4.2s")
    b.say("Connection retries with exponential backoff fixed the warehouse timeout; tests pass.")
    out.append(b.end({
        "problem_any": ["timeout"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 0, "solution_any": ["retry", "backoff"], "verification": "test_verified",
        "files": ["dags/load_task.py"], "commits": [], "errors_any": ["operationalerror"],
    }))

    # S10 — Vikram: storing JWTs on mobile
    b = SessionBuilder("sess-vikram-mobile-token", "vikram", "MobileApp", _day(ref, 7))
    b.prompt("Where should the mobile app store the JWT access and refresh tokens?")
    b.say("Use the platform secure storage: Keychain on iOS and EncryptedSharedPreferences / Keystore on Android, "
          "via react-native-keychain. AsyncStorage is an alternative but it is unencrypted.")
    b.write("src/auth/tokenStore.ts", "import * as Keychain from 'react-native-keychain';\n")
    b.bash("npx jest tokenStore", stdout="PASS src/auth/tokenStore.test.ts\nTests: 3 passed, 3 total")
    b.say("Tokens are now stored with react-native-keychain; tests pass.")
    b.bash('git commit -am "Store auth tokens in secure storage"',
           stdout="[main 5e6f7a8] Store auth tokens in secure storage\n 2 files changed, 40 insertions(+)")
    out.append(b.end({
        "problem_any": ["jwt", "store"], "alternatives_any": ["asyncstorage"], "decision_any": [],
        "failed_attempts_min": 0, "solution_any": ["keychain"], "verification": "committed",
        "files": ["src/auth/tokenStore.ts"], "commits": ["5e6f7a8"], "errors_any": [],
    }))

    # --- Added after evaluator review: cases the extractor rules were NOT written against ---

    # S11 — Arjun: advice only, nothing applied -> "suggested only"
    b = SessionBuilder("sess-arjun-idempotency-advice", "arjun", "PaymentAPI", _day(ref, 3, hour=15))
    b.prompt("How should we handle idempotency keys for payment retries from the mobile app?")
    b.say("Store each Idempotency-Key header in Redis for 24 hours together with the response, and return the "
          "cached response when the same key is retried. Reject a reused key with a different body with 422.")
    b.prompt("Makes sense, I'll bring it to the design review.")
    out.append(b.end({
        "problem_any": ["idempotency"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 0, "solution_any": [], "verification": "none",
        "files": [], "commits": [], "errors_any": [],
    }))

    # S12 — Divya: Claude claims the tests pass, but the test run fails -> must not be verified
    b = SessionBuilder("sess-divya-receipt-overclaim", "divya", "PaymentAPI", _day(ref, 2, hour=13))
    b.prompt("Receipts show 1000.5 instead of 1,000.50. Fix the currency formatting in the receipt component.")
    b.edit("web/src/components/Receipt.tsx", "amount.toString()",
           "new Intl.NumberFormat('en-IN', {style: 'currency', currency: currency}).format(amount)")
    b.say("Fixed. The receipt now uses Intl.NumberFormat and all tests pass.")
    b.bash("npm test -- Receipt",
           stdout="FAIL src/components/Receipt.test.tsx\n  Expected: \"₹1,000.50\" Received: \"₹1,000.5\"\n"
                  "Tests: 1 failed, 5 passed, 6 total")
    out.append(b.end({
        "problem_any": ["currency", "receipt"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 1, "solution_any": [], "verification": "none",
        "files": ["web/src/components/Receipt.tsx"], "commits": [], "errors_any": [],
    }))

    # S13 — Karthik: a *gateway* timeout (near-miss distractor for "database connection timeout")
    b = SessionBuilder("sess-karthik-gateway-timeout", "karthik", "PaymentAPI", _day(ref, 5, hour=10))
    b.prompt("Merchants get 504 Gateway Timeout from nginx on the bulk payouts upload endpoint.")
    b.say("Bulk uploads take about 90 seconds, longer than nginx's default 60 second proxy_read_timeout. I'll "
          "raise it for that location only and move processing to a background job later.")
    b.edit("deploy/nginx/paymentapi.conf", "location /payouts/bulk {",
           "location /payouts/bulk {\n    proxy_read_timeout 180s;")
    b.bash("nginx -t", stdout="nginx: configuration file /etc/nginx/nginx.conf test is successful")
    b.bash('git commit -am "Raise proxy_read_timeout for bulk payouts"',
           stdout="[main 2d4b6c8] Raise proxy_read_timeout for bulk payouts\n 1 file changed, 1 insertion(+)")
    out.append(b.end({
        "problem_any": ["504", "timeout"], "alternatives_any": [], "decision_any": [],
        "failed_attempts_min": 0, "solution_any": ["proxy_read_timeout"], "verification": "executed",
        "files": ["deploy/nginx/paymentapi.conf"], "commits": ["2d4b6c8"], "errors_any": [],
    }))
    return out


# (developer, project, days_ago, prompt, file, test command, fail message or None, summary)
_FILLER: list[tuple[str, str, int, str, str, str, str | None, str]] = [
    ("karthik", "PaymentAPI", 9, "Speed up the Docker build for the API image; it takes 6 minutes.",
     "Dockerfile", "docker build -t paymentapi .", None,
     "Reordered Dockerfile layers so dependencies are cached; build now takes 70 seconds."),
    ("karthik", "PaymentAPI", 2, "Add a GitHub Actions job that runs the test suite on pull requests.",
     ".github/workflows/ci.yml", "act pull_request", None,
     "CI workflow runs pytest on every pull request."),
    ("arjun", "PaymentAPI", 5, "Add contract tests for the refunds endpoint.",
     "tests/contract/test_refunds.py", "pytest tests/contract", "AssertionError: expected status 201, got 200",
     "Refund contract tests pass after correcting the expected status code."),
    ("divya", "PaymentAPI", 3, "Build the transactions table component with pagination on the dashboard.",
     "web/src/components/TransactionsTable.tsx", "npm test -- TransactionsTable", None,
     "Transactions table paginates server-side, 50 rows per page."),
    ("anjali", "PaymentAPI", 10, "Add rate limiting to the public payments endpoints.",
     "app/middleware/rate_limit.py", "pytest tests/test_rate_limit.py", None,
     "Token-bucket rate limiting at 100 requests per minute per API key."),
    ("sunil", "PaymentAPI", 11, "Add structured JSON logging with request ids.",
     "app/logging.py", "pytest tests/test_logging.py", None,
     "Structured logging with a request id middleware."),
    ("rohit", "PaymentAPI", 12, "Export monthly settlement reports as CSV.",
     "app/reports/settlement.py", "pytest tests/test_settlement_report.py", "UnicodeEncodeError: 'charmap' codec",
     "CSV export writes UTF-8 with BOM so merchant names with accents survive Excel."),
    ("neha", "MobileApp", 4, "Add push notifications for successful payments.",
     "src/notifications/push.ts", "npx jest push", None, "Push notifications via Firebase Cloud Messaging."),
    ("rahul", "MobileApp", 6, "Fix the crash when the payments list is empty.",
     "src/screens/Payments.tsx", "npx jest Payments", "TypeError: Cannot read properties of undefined (reading 'map')",
     "Empty state renders instead of crashing when there are no payments."),
    ("sneha", "MobileApp", 8, "Implement dark mode theme tokens.",
     "src/theme/tokens.ts", "npx jest theme", None, "Dark mode tokens with system preference detection."),
    ("aditya", "MobileApp", 3, "Add offline caching of the last 50 transactions.",
     "src/storage/cache.ts", "npx jest cache", None, "Offline cache of recent transactions using MMKV."),
    ("manoj", "DataPipeline", 9, "Deduplicate events in the ingestion job.",
     "jobs/ingest.py", "pytest tests/test_ingest.py", None, "Deduplicate on event_id with a 24h window."),
    ("pooja", "DataPipeline", 7, "Add data quality checks for null merchant ids.",
     "checks/merchant_checks.py", "pytest tests/test_checks.py", None, "Great Expectations suite for merchant ids."),
    ("sanjay", "DataPipeline", 4, "Partition the transactions table by month in the warehouse.",
     "sql/partition_transactions.sql", "dbt run -s transactions", None, "Monthly partitions cut scan cost by 80%."),
    ("lakshmi", "DataPipeline", 6, "Build the daily revenue dashboard query.",
     "sql/daily_revenue.sql", "dbt test -s daily_revenue", None, "Daily revenue model with tests."),
    ("nikhil", "DataPipeline", 2, "Migrate the Airflow DAGs to the TaskFlow API.",
     "dags/settlements.py", "pytest tests/test_dags.py", "ImportError: cannot import name 'task'",
     "DAGs migrated to TaskFlow after upgrading the provider package."),
    ("deepa", "DataPipeline", 5, "Train a fraud-score baseline model on last quarter's transactions.",
     "ml/fraud_baseline.py", "pytest tests/test_fraud_baseline.py", None, "Gradient-boosted baseline, AUC 0.91."),
]


def _filler_sessions(ref: datetime) -> list[DummySession]:
    out = []
    for i, (dev, project, days, prompt, path, cmd, fail, summary) in enumerate(_FILLER):
        b = SessionBuilder(f"sess-{dev}-filler-{i}", dev, project, _day(ref, days, hour=11))
        b.prompt(prompt)
        b.write(path, f"# {summary}\n")
        if fail:
            b.bash_fail(cmd, f"Exit code 1\nE   {fail}\n1 failed")
            b.say(f"The run failed with {fail.split(':')[0]}. Fixing it.")
            b.edit(path, "# TODO", "# fixed")
        b.bash(cmd, stdout="ok\n3 passed")
        b.say(summary)
        if i % 3 == 0:
            short = f"{zlib.crc32(path.encode()) % 0xFFFFFFF:07x}"
            b.bash(f'git commit -am "{prompt[:40]}"', stdout=f"[main {short}] {prompt[:40]}\n 1 file changed")
        out.append(b.end())
    return out


# A session where a developer leaks a GitHub token through command output (redaction check).
def _leaky_session(ref: datetime) -> DummySession:
    b = SessionBuilder("sess-karthik-deploy-token", "karthik", "PaymentAPI", _day(ref, 1, hour=17))
    b.prompt("Why does the deploy script fail to push the image?")
    b.bash("cat deploy/.netrc", stdout="machine github.com login ci password ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5")
    b.say("The token in deploy/.netrc has expired. Rotate it in the CI secret store rather than committing it.")
    return b.end()


def build_sessions(ref_now: datetime | None = None) -> list[DummySession]:
    ref = ref_now or REF_NOW
    return _rich_sessions(ref) + _filler_sessions(ref) + [_leaky_session(ref)]


def rich_sessions(ref_now: datetime | None = None) -> list[DummySession]:
    return [s for s in build_sessions(ref_now) if s.truth is not None]


# ------------------------------------------------------------------ synthetic embeddings
_EMBED_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMPTY_TEXT_SEED = "\x00team-memory-empty-text"


@lru_cache(maxsize=65536)
def _token_vector(token: str, dim: int) -> tuple[float, ...]:
    seed = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    return tuple(rng.gauss(0.0, 1.0) for _ in range(dim))


def synthetic_embedding(text: str, dim: int | None = None) -> list[float]:
    """Deterministic stand-in for an embedding model (tests and evals only; no model, no network).

    Sum of per-token Gaussian vectors seeded by sha256(token) (tokens = lowercase [a-z0-9]+),
    L2-normalised: texts sharing words are near, identical texts give identical vectors.
    Text without tokens gets a fixed seeded vector (never the zero vector).
    `dim` defaults to config.EMBEDDING_DIM, read at call time.
    """
    from . import config

    dim = config.EMBEDDING_DIM if dim is None else int(dim)
    if dim < 1:
        raise ValueError("dim must be >= 1")
    tokens = _EMBED_TOKEN_RE.findall((text or "").lower()) or [_EMPTY_TEXT_SEED]
    acc = [0.0] * dim
    for tok in tokens:
        for i, v in enumerate(_token_vector(tok, dim)):
            acc[i] += v
    norm = math.sqrt(sum(v * v for v in acc))
    if norm == 0.0:  # cancelling tokens: practically impossible, but never return a zero vector
        acc = list(_token_vector(_EMPTY_TEXT_SEED, dim))
        norm = math.sqrt(sum(v * v for v in acc))
    return [v / norm for v in acc]
