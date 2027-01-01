"""Secret and PII redaction. Everything is redacted *before* it reaches the store.

Session text routinely contains credentials pasted into prompts, tokens echoed by
commands, and connection strings in config edits. Redaction is deliberately
aggressive on known secret formats and conservative on generic assignments
(code references such as `settings.SECRET_KEY` or `get_token(user)` are left alone).

The collector redacts whole command outputs, so every pattern must stay fast on long text: no
unbounded prefix that is rescanned from each word (`\b[a-z-]*password` is quadratic on `a-a-a-...`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Left boundary for prefixed tokens. `\b` treats `_` as a word char, so a token glued
# to an identifier (`k_ghp_...`, `x_AKIA...`, `prefix_sk-ant-...`) slipped through.
# This allows `_` (and any non-alphanumeric) before the prefix, but still refuses a
# letter/digit so substrings of words (`task-...`, `desk_test_...`) stay untouched.
_TB = r"(?<![A-Za-z0-9])"

# (kind, pattern, group-to-replace or 0 for whole match). A match without its group is left as it is:
# private_key and jwt use that to step over an unfinished candidate once, not once per inner prefix.
_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("private_key", re.compile(r"(-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)"
                               r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*+"), 1),
    ("anthropic_key", re.compile(_TB + r"sk-ant-[A-Za-z0-9_\-]{16,}"), 0),
    ("stripe_key", re.compile(_TB + r"(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{10,}"), 0),
    ("stripe_webhook_secret", re.compile(_TB + r"whsec_[A-Za-z0-9]{10,}"), 0),
    ("openai_style_key", re.compile(_TB + r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}"), 0),
    ("aws_access_key", re.compile(_TB + r"(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])"), 0),
    ("github_token", re.compile(_TB + r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"), 0),
    ("slack_token", re.compile(_TB + r"xox[abprs]-[A-Za-z0-9\-]{10,}"), 0),
    ("google_api_key", re.compile(_TB + r"AIza[0-9A-Za-z_\-]{35}\b"), 0),
    ("jwt", re.compile(_TB + r"(?:(eyJ[A-Za-z0-9_\-]{8,}+\.eyJ[A-Za-z0-9_\-]{8,}+\.[A-Za-z0-9_\-]{8,})"
                             r"|eyJ[A-Za-z0-9_\-]*+)"), 1),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+([A-Za-z0-9_\-\.=]{20,})"), 1),
    ("url_credentials", re.compile(r"(://[^\s:/@]+):([^\s@/]+)@"), 2),
    ("email", re.compile(r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]++@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), 0),
]

# key = value assignments with a secret-sounding key. Matching starts at the secret word itself, so any
# prefix (`PROD_DB_password=`) is allowed and stays in the text. A name with no value after it is stepped
# over whole (groups 2-4 unset), so `token-token-token-...` is scanned once.
_ASSIGNMENT = re.compile(
    r"""(?ix)
    ((?:password|passwd|pwd|secret|token|api[_\-]?key|access[_\-]?key|client[_\-]?secret)[a-z0-9_\-]*+)
    (?:(\s*(?:["']\s*)?[:=]\s*)
    (["']?)([^\s"',;]{6,})\3)?
    """
)
# values that are code references, not literal secrets
_CODE_REFERENCE = re.compile(
    r"""(?x)^(?:
        os\.|settings\.|config\.|env\.|process\.env|getenv|self\.|cls\.|request\.|
        \$\{|\$[A-Z_]|<|\{\{|%\(|None$|null$|true$|false$|True$|False$|str$|int$|bytes$|Optional
    )"""
)


@dataclass
class RedactionResult:
    text: str
    kinds: list[str] = field(default_factory=list)

    @property
    def redacted(self) -> bool:
        return bool(self.kinds)


def _looks_like_code(value: str) -> bool:
    if _CODE_REFERENCE.match(value):
        return True
    # function calls, attribute chains, placeholders
    if "(" in value or value.startswith("[REDACTED"):
        return True
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*", value):
        return True
    return False


def redact(text: str | None) -> RedactionResult:
    if not text:
        return RedactionResult(text or "")
    kinds: list[str] = []
    out = text
    for kind, pattern, group in _PATTERNS:
        def _sub(m: re.Match[str], kind: str = kind, group: int = group) -> str:
            if m.group(group) is None:
                return m.group(0)
            kinds.append(kind)
            if group == 0:
                return f"[REDACTED:{kind}]"
            start, end = m.span(group)
            s0 = m.start()
            whole = m.group(0)
            return whole[: start - s0] + f"[REDACTED:{kind}]" + whole[end - s0:]
        out = pattern.sub(_sub, out)

    def _sub_assign(m: re.Match[str]) -> str:
        value = m.group(4)
        if value is None or _looks_like_code(value):
            return m.group(0)
        kinds.append("assignment")
        return f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED:secret]{m.group(3)}"

    out = _ASSIGNMENT.sub(_sub_assign, out)
    return RedactionResult(out, kinds)


def redact_text(text: str | None) -> str:
    return redact(text).text
