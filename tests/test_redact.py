import time

import pytest

from team_memory.redact import redact, redact_text

SECRETS = [
    ("anthropic", "key sk-ant-api03-AbCdEfGhIjKlMnOpQrStUv"),
    ("stripe", "use sk_live_51HxYzAbCdEfGhIjKlMnOp"),
    ("aws", "AKIAIOSFODNN7EXAMPLE"),
    ("github", "ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"),
    ("jwt", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36P"),
    ("url", "postgresql://payments:Pa55word!@db:5432/payments"),
    ("assign", "JWT_SECRET=s3cr3t-signing-key-9f8e7d6c"),
    ("assign_quoted", 'password = "hunter22"'),
    ("bearer", "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456"),
    ("private_key", "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----"),
    ("email", "contact jane.doe@customer.com"),
]


@pytest.mark.parametrize("name,text", SECRETS)
def test_secrets_are_redacted(name, text):
    result = redact(text)
    assert result.redacted, name
    assert "[REDACTED" in result.text


def test_secret_value_removed():
    out = redact_text("JWT_SECRET=s3cr3t-signing-key-9f8e7d6c and postgresql://u:Pa55word!@h/db")
    assert "s3cr3t-signing-key" not in out
    assert "Pa55word!" not in out


BENIGN = [
    "Token validation fails because the signature does not match.",
    "return jwt.encode(payload, settings.JWT_SECRET, algorithm='HS256')",
    "secret = os.environ['JWT_SECRET']",
    "token = create_access_token(user.id)",
    "def decode_token(token: str) -> dict:",
    "password reset flow sends an email link",
    "pytest tests/test_auth.py -q",
    "api_key: Optional[str] = None",
]


@pytest.mark.parametrize("text", BENIGN)
def test_benign_text_untouched(text):
    assert redact_text(text) == text


_GHP = "ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"

# (expected kind, glued text, the secret that must disappear)
GLUED = [
    ("github_token", "k_" + _GHP, _GHP),
    ("github_token", "token_" + _GHP, _GHP),
    ("github_token", "GH_TOKEN_" + _GHP + " done", _GHP),
    ("github_token", "x_github_pat_" + "A1b2C3d4E5" * 5, "A1b2C3d4E5" * 5),
    ("aws_access_key", "x_AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
    ("aws_access_key", "AKIAIOSFODNN7EXAMPLE_old", "AKIAIOSFODNN7EXAMPLE"),
    ("anthropic_key", "prefix_sk-ant-api03-AbCdEfGhIjKlMnOpQrStUv", "AbCdEfGhIjKlMnOpQrStUv"),
    ("openai_style_key", "cfg_sk-proj-AbCdEfGhIjKlMnOpQrStUvWx", "AbCdEfGhIjKlMnOpQrStUvWx"),
    ("stripe_key", "env_sk_live_51HxYzAbCdEfGhIjKlMnOp", "51HxYzAbCdEfGhIjKlMnOp"),
    ("stripe_webhook_secret", "hook_whsec_testvalue123456", "testvalue123456"),
    ("slack_token", "bot_xoxb-1234567890-abcdefghijkl", "1234567890-abcdefghijkl"),
    ("google_api_key", "maps_AIzaSyA1234567890abcdefghijklmnopqrstuv", "SyA1234567890abcdefghijklmnopqrstuv"),
    ("jwt", "auth_eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36P",
     "SflKxwRJSMeKKF2QT4fwpMeJf36P"),
]


@pytest.mark.parametrize("kind,text,secret", GLUED)
def test_glued_tokens_are_redacted(kind, text, secret):
    result = redact(text)
    assert kind in result.kinds, result.text
    assert secret not in result.text


@pytest.mark.parametrize("text", ["DB_PASSWORD=hunter22x", "MY_API_KEY=abcd1234xyz",
                                  "export PROD_DB_PASSWORD='hunter22x'", "APP_CLIENT_SECRET: zz9yy8xx7"])
def test_prefixed_assignment_names_are_redacted(text):
    out = redact_text(text)
    assert "[REDACTED:secret]" in out
    assert "hunter22x" not in out and "abcd1234xyz" not in out and "zz9yy8xx7" not in out


def test_long_assignment_names_are_redacted():
    name = "token_" + "very_long_name_" * 10
    assert redact_text(f"{name}=hunter22x") == f"{name}=[REDACTED:secret]"


@pytest.mark.parametrize("text", ["DB_https://u:Pa55word!@db/x", "-jane.doe@customer.com"])
def test_glued_urls_and_emails_are_redacted(text):
    out = redact_text(text)
    assert "Pa55word!" not in out and "jane.doe" not in out


GLUED_BENIGN = [
    "my_ghost_value = compute()",
    "task_skeleton and task-skeleton-generator-module-v2",
    "desk_test_validation_suite passed",
    "risk-assessment-for-the-quarterly-plan",
    "the_quick_brown_fox_jumps_over_lazy_dogs",
    "commit 9f8e7d6c5b4a39281706f5e4d3c2b1a098765432",
    "sha256:3a7bd3e2360a3d29eea436fcfb7e44c735d117c42d1c1835420b6b9942dd4f1b",
    "XAKIAIOSFODNN7EXAMPLE",
    "taskeyJhbGciOiJIUzI1NiJ9 is not a token",
    "use the ghp_ prefix for classic tokens",
    "ask-anthropic-team-about-rate-limits-today",
]


@pytest.mark.parametrize("text", GLUED_BENIGN)
def test_glued_benign_untouched(text):
    assert redact_text(text) == text


LONG = {
    "hyphens": "alpha-beta-" * 20_000,
    "dots": "a.b_c-" * 33_000,
    "base64": "QWxhZGRpbjpvcGVu+/" * 11_000,
    "keywords": "token-" * 33_000,
    "spaces": "token" + " " * 200_000 + "x",
    "urls": "a://b" * 40_000,
    "ats": "a.b@" * 50_000,
    "unfinished_jwts": "-eyJabcdefghij" * 14_000,
    "unclosed_keys": "-----BEGIN PRIVATE KEY-----\nabc\n" * 6_000,
}


@pytest.mark.parametrize("name", LONG)
def test_long_text_is_fast(name):
    """Whole command outputs are redacted. Quadratic patterns took minutes on these (now milliseconds)."""
    start = time.perf_counter()
    redact(LONG[name])
    assert time.perf_counter() - start < 5


def test_empty():
    assert redact_text(None) == ""
    assert not redact("").redacted
