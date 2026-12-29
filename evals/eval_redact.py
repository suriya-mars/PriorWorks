"""Redaction eval over the whole dummy corpus.

secret_recall      every planted secret disappears from every payload string     (must be 1.0)
benign_unchanged   share of secret-free strings that redaction leaves untouched  (>= 0.97)
"""

from __future__ import annotations

from team_memory import dummy_data
from team_memory.redact import redact_text

THRESHOLDS = {
    "secret_recall": (">=", 1.0),
    "benign_unchanged": (">=", 0.97),
}

# Extra secret formats that are not in the dummy sessions.
EXTRA_SECRETS = [
    "sk-ant-api03-ZyXwVuTsRqPoNmLkJiHgFe",
    "AKIAJ7Q2EXAMPLEKEY12",
    "xoxb-1234567890-abcdefghijkl",
    "AIzaSyA1234567890abcdefghijklmnopqrstuv",
    "mysql://admin:hunter2pass@10.0.0.5/app",
]

# Secrets glued to an identifier via `_` (word-boundary bypass). Kept separate from
# EXTRA_SECRETS because eval_observability pins that list to its probe set.
# (secret, text it is embedded in)
GLUED_SECRETS = [
    ("ghp_Gl7uEdT0kEnAbCdEfGhIjKlMnOpQrStUvWx", "k_ghp_Gl7uEdT0kEnAbCdEfGhIjKlMnOpQrStUvWx"),
    ("AKIAGLUEDEXAMPLE1234", "x_AKIAGLUEDEXAMPLE1234"),
    ("sk-ant-api03-GlUeDpReFiXaBcDeFgHiJk", "prefix_sk-ant-api03-GlUeDpReFiXaBcDeFgHiJk"),
    ("xoxb-9876543210-gluedtokenab", "slack_xoxb-9876543210-gluedtokenab"),
    ("hunter22glued", "DB_PASSWORD=hunter22glued"),
]


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def run() -> dict:
    failures: list[str] = []
    texts = [t for s in dummy_data.build_sessions() for t in _strings(s.payloads)]
    secrets = dummy_data.PLANTED_SECRETS + EXTRA_SECRETS
    found = removed = 0
    for secret in dummy_data.PLANTED_SECRETS:
        for t in texts:
            if secret in t:
                found += 1
                if secret in redact_text(t):
                    failures.append(f"secret survived redaction: {secret[:12]}...")
                else:
                    removed += 1
    for secret in EXTRA_SECRETS:
        found += 1
        if secret in redact_text(f"value: {secret}"):
            failures.append(f"secret survived redaction: {secret[:12]}...")
        else:
            removed += 1
    for secret, text in GLUED_SECRETS:
        found += 1
        if secret in redact_text(f"value: {text}"):
            failures.append(f"glued secret survived redaction: {secret[:12]}...")
        else:
            removed += 1

    benign =[t for t in texts if not any(s in t for s in secrets) and "@" not in t and "whsec_" not in t]
    unchanged = sum(1 for t in benign if redact_text(t) == t)
    for t in benign:
        if redact_text(t) != t:
            failures.append(f"benign text changed: {t[:80]!r}")
    return {
        "secret_recall": removed / found if found else 0.0,
        "benign_unchanged": unchanged / len(benign) if benign else 0.0,
        "secrets_checked": found,
        "benign_checked": len(benign),
        "failures": failures,
    }
