"""Search & question answering over the shared team memory.

Works on any `StoreAPI` backend (SQLite `Store` or Postgres `PgStore`). Every read goes through a
store method that applies the backend's `visible_sql()` for the requester (`list_sessions`,
`list_decisions`, `search_decisions`, `search_events`, `query_events`), or is preceded by
`can_view()` for the unfiltered single-row getters (`get_session`, `get_decision`, `get_events`).
A session the requester may not view is never read, ranked, counted in statistics or cited.

Retrieval (``SearchEngine.search``) is hybrid and stdlib-only:
  1. the store's BM25-style full-text ranking over decision records and over events (grouped by
     session); the store receives the plain expansion terms (only the order of its results is
     used), with the query expanded through a small synonym map (auth <-> authentication/login/
     jwt/token, timeout <-> timed/timing/slow/latency, db <-> database/sql/postgres/query/pool, ...);
  2. cosine similarity of hashed bag-of-words + char-trigram vectors of
     ``DecisionRecord.search_text()``;
  3. reciprocal-rank fusion (k = 60) of the three rankings, grouped by session.

Relevance cut-off ("nothing found"): a fused rank only orders candidates, it does not say
whether anything relevant exists. Each candidate therefore also gets a *query-term coverage*:
every content term of the question (stop words, developer names and routing cue words removed)
forms a group {term + synonyms}; a group counts 1.0 when the term itself occurs in the session
(decision record + event text), 0.6 when only a synonym occurs. Groups are weighted by BM25 idf
over the sessions visible to the requester, and coverage = matched weight / total weight.
Candidates below ``MIN_COVERAGE`` (0.5) are dropped, or below ``MIN_COVERAGE_FILTERED`` (0.34)
when the question names the developer (a much smaller, explicitly chosen candidate set).
Final score = rrf * (0.2 + coverage) * intent boost.

Answers cite evidence as ``[session:<id> #<seq>]``, list files and commits, and phrase the
verification level exactly as recorded (never stronger). Level ``none`` is split by event
evidence: no edits -> "suggested only; no evidence it was applied"; edits but the test run after
them failed -> "changed but NOT verified: the test run failed"; edits and no test afterwards ->
"changed but NOT verified: no passing test run".

Coverage weights: idf x (COMMON_WORD_WEIGHT = 0.35 for general-English words such as "really",
"properly", "finish"), so a minority of unmatched everyday words in a wordy question cannot sink a
session that matches the technical terms, while unmatched domain words keep full weight. Only the primary session of an answer
(and both sides of a comparison) get the full verification sentence; secondary sessions are
listed with their bare level, so a weakly-verified primary is never accompanied by the words
"verified by passing tests".

Running sessions (PLAN §11.5): a visible session without a stored record gets a rules-only record built on
the fly from its events (never stored), so "nothing found" means that nothing matches. A record with
``live=True`` is labelled as in progress wherever it is shown. Long records and activity lists are capped
in the answer text, always saying how much is not shown.

Words and on-the-fly records are cached per session under the version they were built from (id of the newest
event, title), so a new event costs re-reading that session only (PLAN §11.9).

Days and displayed times are in the team's time zone (TEAM_MEMORY_TIMEZONE, PLAN §11.8); JSON data stays in UTC.
"""

from __future__ import annotations

import functools
import inspect
import math
import re
import zlib
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from . import config, dates, observability
from .extractor import heuristic_extract
from .models import DecisionRecord, Developer, Event, EventType, Outcome, Session, Status, Verification
from .redact import redact
from .store import StoreAPI, to_utc_iso

# ----------------------------------------------------------------------------- text utils
_WORD_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")

# Plain English function words.
_ENGLISH_STOPWORDS = frozenset("""
a about above after again against all also am an and any anything are around as at
be been before being below between both but by can could did didn do does doesn doing don done down during
each else ever every few for from further had has hasn have haven having he
her here hers him his how i if in into is isn it its itself just let lets like me might mine more most must
my myself no nor not now of off on once only onto or other our ours out over own please really same she
should so some something still such than that the their theirs them then there
these they this those through to too under until up upon us very was wasn we were weren what when where
which while who whom whose why will with would yet you your yours
""".split())

# Question-framing / meta vocabulary: words that describe the *request* ("has anyone already
# solved the ... problem", "how did X implement ...", "what did X try before fixing ..."), not
# its subject. They are not evidence of topical relevance, and because they rarely occur in
# session text their idf is maximal, so counting them as content terms would drown the real
# domain terms in the coverage cut-off. Intent routing reads the raw question, so dropping them
# here loses no routing signal. Grouped by role so the list stays principled, not per-question.
_FRAMING_WORDS = frozenset("""
anyone anybody someone somebody everyone everybody team teammate teammates colleague colleagues guys people folks
already previously earlier ever before yet again recently recent existing exist exists
problem problems issue issues question questions thing things stuff matter situation scenario case cases
task tasks topic topics
solve solved solves solving resolve resolved resolves resolving fix fixed fixes fixing sort sorted sorting
figure figured deal dealt dealing handle handled handling tackle tackled address addressed overcome
crack cracked troubleshoot troubleshooted troubleshooting work worked works working workaround
solution solutions answer answers approach approaches way ways method methods strategy setup set
implement implemented implements implementing implementation implementations built
make made makes making get gets getting got use used uses using need needs needed want wants wanted
look looking looked find found finding help helped know knows known seen see show tell explain give
happen happened happens face faced encounter encountered experience experienced stop stopped
pick picked chose choose chosen decide decided decision decisions
try tried trying attempt attempts attempted
compare compared comparison differ differs differed difference differences different versus vs
run ran runs running execute executed executes executing command commands
today yesterday week weeks last past previous days day ago hours
touched touch edited changed change
actually basically exactly eventually ultimately definitely truly indeed kept keeps ended
verify verified verifies verifying confirm confirmed confirms confirming validate validated tested proven proved
""".split())

STOPWORDS = _ENGLISH_STOPWORDS | _FRAMING_WORDS

# General-English vocabulary (common verbs, adverbs, adjectives and nouns with no technical
# meaning). Structural robustness for wordy questions: in the coverage cut-off these words carry
# COMMON_WORD_WEIGHT of their idf weight, so a minority of unmatched everyday words cannot sink a
# session that matches the technical terms, while unmatched *domain* words (e.g. a product name
# nobody visible mentions) keep full weight and still produce "nothing found". This is a fixed
# property of English, not derived from any question set.
COMMON_ENGLISH = frozenset("""
probably maybe perhaps likely certainly simply suddenly somehow anyway though although however quite rather
pretty almost always never often sometimes usually generally mostly mainly really even away back
good bad better best worse worst great nice fine okay ok right wrong sure true real whole able possible
important clear certain similar general specific particular various another kind sort type lot lots bit
little much many less least enough new old big small large long short high low early late quick quickly
slowly easy easily hard simple main time times year years month months moment point place part start
beginning middle man woman person everything nothing anything something idea reason fact
go goes going went gone come comes coming came take takes taking took taken give gives gave given put puts
say says said ask asks asked think thinks thought believe feel felt seem seems seemed become became leave
hear heard bring brought hold held stand meet include continue learn lead understand watch follow speak
allow spend grow walk win offer remember consider appear wait serve expect stay fall reach remain suggest
raise sell require pull mean means meant guess hope manage managed managing finish finished turn turned
turns end ending happen whatever eventually somewhere anywhere everywhere instead regarding whether
""".split())
COMMON_WORD_WEIGHT = 0.35

_SYNONYMS_RAW: dict[str, list[str]] = {
    "auth": ["authentication", "login", "jwt", "token"],
    "authentication": ["auth", "login", "jwt"],
    "authenticate": ["auth", "authentication", "login"],
    "login": ["auth", "authentication", "signin"],
    "signin": ["login", "auth"],
    "jwt": ["token", "jose", "auth"],
    "token": ["jwt"],
    "timeout": ["timed", "timing", "slow", "latency"],
    "timing": ["timeout", "timed"],
    "timed": ["timeout", "timing"],
    "slow": ["timeout", "latency", "performance", "fast"],
    "fast": ["slow", "performance", "latency"],
    "latency": ["slow", "timeout"],
    "db": ["database", "sql", "postgres", "query", "pool"],
    "database": ["db", "sql", "postgres", "psycopg2", "pool", "sqlalchemy"],
    "postgres": ["postgresql", "database", "db", "psql", "psycopg2", "sql"],
    "postgresql": ["postgres", "database", "psql", "psycopg2"],
    "sql": ["database", "query", "postgres"],
    "query": ["sql", "database"],
    "connection": ["connect", "pool"],
    "phone": ["mobile", "ios", "android", "device"],
    "mobile": ["ios", "android", "phone", "native"],
    "secure": ["keychain", "keystore", "encrypted", "security"],
    "securely": ["keychain", "keystore", "encrypted", "secure"],
    "keep": ["store", "storage", "persist", "save"],
    "store": ["keep", "storage", "persist", "save"],
    "storage": ["store", "keep", "persist", "localstorage"],
    "persist": ["store", "storage", "keep", "save"],
    "save": ["store", "persist"],
    "browser": ["localstorage", "web", "xss"],
    "flaky": ["flake", "flaking", "intermittent"],
    "flaking": ["flaky", "flake"],
    "flake": ["flaky", "flaking"],
    "fail": ["error", "exception"],
    "error": ["exception", "fail"],
    "exception": ["error"],
    "green": ["pass", "passed", "passing"],
    "pass": ["passed", "green"],
    "cache": ["redis", "caching"],
    "ci": ["github", "actions", "workflow", "pipeline"],
    "csv": ["export", "excel"],
    "excel": ["csv"],
    "accent": ["unicode", "utf", "encoding"],
    "garble": ["unicodeencodeerror", "encoding", "utf"],
    "encoding": ["unicode", "utf"],
    "revoke": ["revocation"],
    "rate": ["limit", "throttle"],
    "docker": ["container", "compose"],
    "deploy": ["deployment"],
    "migration": ["alembic", "migrate"],
    "index": ["idx"],
    "test": ["pytest", "jest"],
    "redis": ["cache"],
}

# Near-synonym families for the concept areas above (symmetric: every member expands to the
# others). Kept to words with a single engineering sense; generic tokens that occur in file paths
# everywhere (e.g. "app") are deliberately excluded because they would match every session.
_SYNONYM_FAMILIES: list[list[str]] = [
    ["dedup", "dedupe", "deduplicate", "deduplication", "duplicate", "duplicated", "idempotency",
     "idempotent"],
    ["phone", "mobile", "device", "ios", "android", "handset"],
    ["secure", "securely", "safe", "safely", "keychain", "keystore", "encrypted", "encrypt", "security"],
    ["slow", "latency", "performance", "speed", "sluggish", "optimize", "optimise"],
    ["crash", "exception", "error"],
    ["notification", "push", "notify", "fcm", "firebase"],
    ["cache", "caching", "cached", "offline", "memoize"],
    ["log", "logging", "logger"],
    ["ci", "pipeline", "workflow", "actions"],
    ["deploy", "deployment", "release", "rollout"],
    ["secret", "credential", "credentials", "password"],
    ["currency", "money", "amount", "intl", "locale"],
    ["format", "formatting", "formatter"],
    ["receipt", "invoice"],
    ["export", "download", "report"],
    ["rate", "throttle", "throttling", "quota"],
    ["retry", "retries", "backoff", "reconnect"],
    ["migration", "migrate", "alembic", "schema"],
    ["index", "indexes", "indices", "idx"],
    ["test", "spec", "pytest", "jest"],
    ["flaky", "flake", "flaking", "intermittent", "intermittently", "nondeterministic", "sporadic"],
    ["dark", "theme"],
    ["webhook", "callback"],
    ["empty", "null", "undefined", "blank"],
    ["encoding", "unicode", "utf", "charset"],
    ["docker", "container", "compose"],
    ["airflow", "dag"],
    ["refund", "chargeback"],
    ["partition", "partitioning", "sharding"],
    ["revoke", "revocation", "invalidate"],
]
for _family in _SYNONYM_FAMILIES:
    for _word in _family:
        _merged = _SYNONYMS_RAW.setdefault(_word, [])
        _merged.extend(w for w in _family if w != _word and w not in _merged)


def _stem(word: str) -> str:
    """Tiny suffix stripper applied identically to query and document tokens."""
    if len(word) <= 3 or not word.isalpha():
        return word
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("ly", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + repl
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


SYNONYMS: dict[str, list[str]] = {}
for _key, _values in _SYNONYMS_RAW.items():  # merge keys that share a stem ("flake"/"flaking")
    _bucket = SYNONYMS.setdefault(_stem(_key), [])
    _bucket.extend(v for v in _values if v not in _bucket)


def _words(text: str | None) -> list[str]:
    return [w for w in _WORD_RE.findall((text or "").lower().replace("\u2019", "'")) if len(w) > 1]


def _token_set(text: str | None) -> set[str]:
    out: set[str] = set()
    for w in _words(text):
        out.add(_stem(w))
        if "_" in w:
            out.update(_stem(p) for p in w.split("_") if len(p) > 1)
    return out


_DIM = 1 << 15


def _vectorize(text: str) -> dict[int, float]:
    """Hashed bag-of-words + character-trigram vector (L2-normalised, sparse)."""
    vec: dict[int, float] = {}

    def add(key: str, weight: float) -> None:
        idx = zlib.crc32(key.encode()) % _DIM
        vec[idx] = vec.get(idx, 0.0) + weight

    for w in _words(text):
        if w in STOPWORDS:
            continue
        s = _stem(w)
        add("w:" + s, 1.0)
        padded = f"#{s}#"
        for i in range(len(padded) - 2):
            add("t:" + padded[i:i + 3], 0.3)
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / norm for k, v in vec.items()}


def _cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def _clip(text: str | None, limit: int = 220) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def cite(session_id: str, seqs: Iterable[int] | None = None, limit: int = 4) -> str:
    seqs = [s for s in (seqs or []) if s is not None][:limit]
    if not seqs:
        return f"[session:{session_id}]"
    return " ".join(f"[session:{session_id} #{s}]" for s in seqs)


# Caps of one answer (PLAN §11.5). A record over MAX_ATTEMPTS shows the first 2, the last succeeded and the last 5.
MAX_ATTEMPTS = 8
MAX_ATTEMPT_FILES = 5
MAX_FILES = 15
MAX_COMMITS = 10
ACTIVITY_LISTED = 60     # newest events listed in an activity answer
ACTIVITY_FETCHED = 500   # newest events read for it
STALE_AFTER = timedelta(hours=24)


def pick_attempts(outcomes: list[str]) -> list[int]:
    """Indexes of the attempts to show, in order (all of them up to MAX_ATTEMPTS)."""
    n = len(outcomes)
    if n <= MAX_ATTEMPTS:
        return list(range(n))
    keep = {0, 1, *range(n - 5, n)}
    keep.update([i for i, o in enumerate(outcomes) if o == Outcome.SUCCEEDED][-1:])
    return sorted(keep)


def _more(total: int, limit: int) -> str:
    return f", +{total - limit} more" if total > limit else ""


def _commit_list(commits: list[str]) -> str:
    """The newest MAX_COMMITS commits (the last ones carry the current state of the work)."""
    return ", ".join(commits[-MAX_COMMITS:]) + _more(len(commits), MAX_COMMITS)


def _age(delta: timedelta) -> str:
    minutes = max(int(delta.total_seconds() // 60), 0)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h" if minutes < 48 * 60 else f"{minutes // (24 * 60)} days"


_VERIFICATION_TEXT = {
    Verification.TEST_VERIFIED: "verified by passing tests (not committed)",
    Verification.EXECUTED: "applied (a command ran successfully) but not verified by tests",
    Verification.DEVELOPER_REPORTED: "the developer reported it worked; not independently verified",
    Verification.NONE: "suggested only; no evidence it was applied",
}


NONE_CHANGED_TESTS_FAILED = "changed but NOT verified: the test run failed"
NONE_CHANGED_NO_TEST = "changed but NOT verified: no passing test run"


def verification_text(level: str, commits: list[str] | None = None, changed: bool = False,
                      tests_failed: bool = False) -> str:
    """The honest sentence for a verification level (phrases from docs/PLAN.md).

    Level ``none`` covers two different situations, so it takes evidence flags:
      * nothing was changed (no edits)                      -> "suggested only; no evidence it was applied"
      * files were edited, but no test passed afterwards:
          a test run after the last edit failed              -> NONE_CHANGED_TESTS_FAILED
          no test ran after the last edit                    -> NONE_CHANGED_NO_TEST
    The flags must come from events (see `evidence_verification_text`), never from text claims.
    """
    if level == Verification.COMMITTED:
        hashes = _commit_list(commits or []) or "unknown"
        return f"verified by passing tests and committed (commit {hashes})"
    if level == Verification.NONE and changed:
        return NONE_CHANGED_TESTS_FAILED if tests_failed else NONE_CHANGED_NO_TEST
    return _VERIFICATION_TEXT.get(level, _VERIFICATION_TEXT[Verification.NONE])


def change_evidence(events: list[Event]) -> tuple[bool, bool, list[int]]:
    """(changed, tests_failed, seqs) from events only: was any file edited, did the test runs after
    the last edit fail without any passing run, and which event seqs show it (the failing test
    runs, else the last edit)."""
    edits = [e.seq for e in events if e.type == EventType.FILE_EDIT and e.status != Status.FAILED
             and e.seq is not None]
    if not edits:
        return False, False, []
    last = max(edits)
    runs = [e for e in events if e.type == EventType.TEST_RUN and e.seq is not None and e.seq > last]
    failed = any(e.status == Status.FAILED for e in runs) and not any(e.status == Status.OK for e in runs)
    seqs = [e.seq for e in runs if e.status == Status.FAILED] if failed else [last]
    return True, failed, seqs  # type: ignore[return-value]


def evidence_verification_text(rec: DecisionRecord, events: list[Event]) -> str:
    """`verification_text` for a decision record, with the `none` case resolved from its events."""
    changed, failed, _ = change_evidence(events) if rec.verification == Verification.NONE else (False, False, [])
    return verification_text(rec.verification, rec.commits, changed=changed, tests_failed=failed)


def _iso(value: datetime | str | None) -> str | None:
    if value is None or isinstance(value, str):
        return value
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- intent cues
_COMPARE_RE = re.compile(r"\b(compare\w*|comparison|differ\w*|difference\w*|vs\.?|versus)(?=\W|$)")
# Activity cues. "execute" / "command" / "shell" always mean commands. "run" is weak: it is also an
# idiom ("kept running out", "ran into", "run dry") and loses to history cues (try / attempt / first).
_ACTIVITY_STRONG_RE = re.compile(r"\b(execut\w*|commands?|shell|terminal|cli invocations?)\b")
_RUN_RE = re.compile(r"\b(run|runs|ran|running)\b")
_RUN_IDIOM_RE = re.compile(
    r"\b(?:kept|keeps|keep|still)\s+(?:on\s+)?running\b|"
    r"\b(?:run|runs|ran|running)\s+(?:out|dry|low|late|into|across|away|wild|short)\b|"
    r"\bin the long run\b"
)
_ACTIVITY_SOFT_RE = re.compile(r"\b(do|did|done|doing|work(?:ed|ing)? on|activity|edit\w*|chang\w*)\b")


def _command_run(low: str) -> bool:
    """True when "run" is used as a command verb, not as an idiom."""
    return bool(_RUN_RE.search(_RUN_IDIOM_RE.sub(" ", low)))


# Cross-developer: any auxiliary + indefinite pronoun ("has someone", "does anybody", "did somebody"),
# a pronoun + already/else/ever, "any of us", "the team" as subject, or "who" + perfect/past verb.
_PRONOUN = r"(?:any|some|every)(?:one|body)"
_CROSS_RE = re.compile(
    rf"\b(?:has|have|had|did|does|do|is|was|were|can|could|would|will)\s+{_PRONOUN}\b|"
    rf"\b{_PRONOUN}\s+(?:already|else|ever|before|previously|on the team|here)\b|"
    rf"\b(?:has|did|does|have) (?:the|our|my) team\b|\bany of us\b|\b(?:other|any) (?:teammates?|devs|developers)\b|"
    r"\bwho(?:'s|\s+has|\s+have|\s+had|\s+did|\s+already|\s+else|\s+ever|\s+(?:fixed|solved|built|implemented|"
    r"worked|handled|dealt|tackled|figured|sorted))\b"
)
_HISTORY_RE = re.compile(
    r"\b(try|tried|trying|tries|attempt\w*|before (?:\w+ )?(?:fix\w*|got|solv\w*|resolv\w*)|fail\w*|"
    r"(?:at|tried|try|did|do) first|first (?:attempt|try|approach|fix|idea|thing)|gave up|didn't work|"
    r"did not work|dead ends?)\b"
)
_FAILURE_RE = re.compile(r"\b(fail\w*|tried|try|attempt\w*|before|broke\w*|error\w*)\b")
_DECISION_RE = re.compile(r"\b(why|decided|decision|decide|chose|choose|picked?|rationale|reason)\b")
_HOW_RE = re.compile(r"\bhow\b")
_SELF_RE = re.compile(r"\b(i|my|mine|myself)\b")
_EDIT_TYPES_RE = re.compile(r"\b(edit\w*|chang\w*|files?|wrote|write)\b")
_RATIONALE_RE = re.compile(
    r"\b(because|so that|so we|recommend\w*|suits?|instead|rather than|to limit|trade-?offs?|simpler|"
    r"easy|stateless|revocation|revoke|readable by|exposure|unencrypted)\b"
)
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10, "fourteen": 14, "thirty": 30}
_EXT = (r"py|pyi|ts|tsx|js|jsx|mjs|cjs|json|ya?ml|toml|ini|cfg|conf|sql|md|txt|sh|ps1|go|rs|java|kt|swift|"
        r"rb|php|cs|cpp|hpp|h|c|html|css|scss|env|lock|tf|gradle|xml|csv|ipynb")
_EXT_RE = re.compile(rf"\.(?:{_EXT})$", re.IGNORECASE)
_PATHCHARS_RE = re.compile(r"[\w./\\-]+")


# ------------------------------------------------------------------------------ results
def _in_progress(rec: DecisionRecord | None) -> str:
    return " (in progress)" if rec is not None and rec.live else ""


@dataclass
class Hit:
    session_id: str
    developer_id: str
    project: str
    score: float
    decision: DecisionRecord | None
    snippets: list[str] = field(default_factory=list)


@dataclass
class Answer:
    intent: str            # activity | problem_history | compare | cross_developer | decision_history | related_files | search
    text: str              # markdown, evidence-cited
    sessions: list[str]    # session ids used, best first
    data: dict = field(default_factory=dict)


@dataclass
class _Candidate:
    session_id: str
    developer_id: str
    project: str
    decision: DecisionRecord | None
    rrf: float = 0.0
    coverage: float = 0.0
    score: float = 0.0
    events: list[tuple[Event, float]] = field(default_factory=list)


@dataclass
class _Cached:
    """What was computed from one session's events."""
    version: tuple[int, str]               # (StoreAPI.event_versions value, session title)
    tokens: set[str] | None = None
    record: DecisionRecord | None = None   # built on the fly


# ------------------------------------------------------------------------------ tracing
def _session_ids(items: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for it in items:
        sid = it.get("session_id") if isinstance(it, dict) else getattr(it, "session_id", None)
        if isinstance(sid, str) and sid not in out:
            out.append(sid)
    return out


def _list_summary(result: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    sids = _session_ids(result)
    return {"session_ids": sids, "result_count": len(result)}, {"result_count": len(result)}


def _activity_summary(result: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    sids = _session_ids(result)
    return {"session_ids": sids, "result_count": len(result)}, {"events": len(result), "sessions": len(sids)}


def _compare_summary(result: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    sides = [result.get("developer1") or {}, result.get("developer2") or {}]
    sids = _session_ids(it for side in sides for it in side.get("items", []))
    found = [bool(side.get("found")) for side in sides]
    return ({"found": found, "session_ids": sids, "result_count": sum(found)},
            {"items": [len(side.get("items", [])) for side in sides], "result_count": sum(found)})


def _traced(span_name: str, summarize: Callable[[Any], tuple[Any, dict[str, Any]]]):
    """Wrap a public SearchEngine method in one retriever span (PLAN §10.3). No-op when tracing is off."""

    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(self, requester, *args, **kwargs):
            tracer = observability.get_tracer()
            if not tracer.enabled:
                return fn(self, requester, *args, **kwargs)
            try:
                bound = sig.bind(self, requester, *args, **kwargs)
                bound.apply_defaults()
                inp = {k: v for k, v in bound.arguments.items() if k != "self"}
            except TypeError:
                inp = {"requester": requester}
            with tracer.span(span_name, input=inp, as_type="retriever", user_id=requester, tags=["search"]) as span:
                result = fn(self, requester, *args, **kwargs)
                try:
                    output, meta = summarize(result)
                except Exception:  # noqa: BLE001 - a summary bug must not change the result
                    output, meta = None, {"summary_error": True}
                span.update(output=output, metadata=meta)
                return result

        return wrapper

    return deco


# ------------------------------------------------------------------------------- engine
class SearchEngine:
    MIN_COVERAGE = 0.5
    MIN_COVERAGE_FILTERED = 0.34
    SYNONYM_CREDIT = 0.6
    RRF_K = 60
    CACHE_SPARE = 1000  # cached entries kept beyond twice the visible sessions

    def __init__(self, store: StoreAPI, now: datetime | None = None):
        self.store = store
        self._now = now
        self.tz = config.team_timezone()
        self._cache: dict[str, _Cached] = {}  # by session id; read only after a visibility check
        self._text_tokens: dict[str, set[str]] = {}
        self._vectors: dict[str, dict[int, float]] = {}

    # ---------------------------------------------------------------- basics
    @property
    def now(self) -> datetime:
        return self._now or datetime.now(timezone.utc)

    def _cached(self, session: Session, version: int) -> _Cached:
        """The cache entry of a *visible* session. `version` must have been read before its events."""
        key = (version, session.title)
        entry = self._cache.get(session.id)
        if entry is None or entry.version != key:
            entry = self._cache[session.id] = _Cached(key)
        return entry

    def _trim_cache(self, visible: list[Session]) -> None:
        limit = 2 * len(visible) + self.CACHE_SPARE
        if len(self._cache) > limit:
            ids = {s.id for s in visible}
            self._cache = {sid: entry for sid, entry in self._cache.items() if sid in ids}
        if max(len(self._text_tokens), len(self._vectors)) > limit:
            self._text_tokens.clear()
            self._vectors.clear()

    def _resolve(self, developer: str | Developer | None) -> Developer | None:
        if developer is None:
            return None
        if isinstance(developer, Developer):
            return developer
        return self.store.get_developer(developer) or self.store.resolve_developer(developer)

    def _dev_name(self, dev_id: str) -> str:
        dev = self.store.get_developer(dev_id)
        return dev.name if dev else dev_id

    def _decision_for(self, requester: str, session_id: str) -> DecisionRecord | None:
        """The stored record, or one built on the fly, of a session the requester may view."""
        if not self.store.can_view(requester, session_id):
            return None
        rec = self.store.get_decision(session_id)
        if rec is not None:
            return rec
        session = self.store.get_session(session_id)
        if session is None:
            return None
        last = self.store.last_event(session_id)  # its id is this session's entry in event_versions()
        return self._build_record(requester, session, last.id if last else 0)  # type: ignore[arg-type]

    def _build_record(self, requester: str, session: Session, version: int) -> DecisionRecord | None:
        """Rules-only record of a *visible* session that has no stored one yet. Never stored."""
        entry = self._cached(session, version)
        if entry.record is None:
            events = self._events_for(requester, session.id)  # visibility-checked
            if not events:
                return None
            entry.record = heuristic_extract(session, events)
        return replace(entry.record, live=session.ended_at is None)

    def last_update(self, requester: str, rec: DecisionRecord) -> str:
        """When the session last recorded anything (UTC ISO); the record's own time if it has no events."""
        last = self.store.last_event(rec.session_id) if self.store.can_view(requester, rec.session_id) else None
        return to_utc_iso(last.ts if last else rec.created_at) or ""

    def _update_age(self, requester: str, rec: DecisionRecord) -> tuple[datetime, timedelta]:
        when = datetime.fromisoformat(self.last_update(requester, rec))
        now = self.now if self.now.tzinfo else self.now.replace(tzinfo=timezone.utc)
        return when, now - when

    def _working_now(self, requester: str, rec: DecisionRecord) -> bool:
        return rec.live and self._update_age(requester, rec)[1] <= STALE_AFTER

    def _status_line(self, requester: str, rec: DecisionRecord) -> str:
        when, age = self._update_age(requester, rec)
        state = "still in progress," if age <= STALE_AFTER else "session was never closed;"
        return (f"- Status: {state} last update {when.astimezone(self.tz):%Y-%m-%d %H:%M} {self.tz} ({_age(age)} ago); "
                "this can still change")

    def _events_for(self, requester: str, session_id: str) -> list[Event]:
        if not self.store.can_view(requester, session_id):
            return []
        return self.store.get_events(session_id)

    def _verif_text(self, requester: str, rec: DecisionRecord) -> str:
        """Honest verification sentence; level `none` is resolved from the session's events."""
        if rec.verification != Verification.NONE:
            return verification_text(rec.verification, rec.commits)
        return evidence_verification_text(rec, self._events_for(requester, rec.session_id))

    def _session_date(self, requester: str, session_id: str) -> str:
        if not self.store.can_view(requester, session_id):
            return ""
        s = self.store.get_session(session_id)
        return self._local(s.started_at, "%Y-%m-%d") if s else ""

    def _local(self, ts: str | None, fmt: str) -> str:
        when = dates.in_zone(ts, self.tz)
        return when.strftime(fmt) if when else ""

    def _tokens_of_text(self, text: str) -> set[str]:
        toks = self._text_tokens.get(text)
        if toks is None:
            toks = _token_set(text)
            self._text_tokens[text] = toks
        return toks

    def _vector_of_text(self, text: str) -> dict[int, float]:
        vec = self._vectors.get(text)
        if vec is None:
            vec = _vectorize(text)
            self._vectors[text] = vec
        return vec

    def _session_tokens(self, requester: str, session: Session, version: int,
                        decision: DecisionRecord | None) -> set[str]:
        """Token set of a *visible* session: event text + title + decision record text."""
        entry = self._cached(session, version)
        toks = entry.tokens
        if toks is None:
            events = self._events_for(requester, session.id) if version else []
            toks = _token_set(session.title)
            for e in events:
                toks |= _token_set(" ".join(p for p in (e.content, e.command, e.file_path) if p))
            if events or not version:  # else it was unshared or deleted just now: nothing to remember
                entry.tokens = toks
        if decision is not None:
            return toks | self._tokens_of_text(decision.search_text())
        return toks

    # --------------------------------------------------------------- query parsing
    @staticmethod
    def _query_terms(text: str, exclude: Iterable[str] = ()) -> list[str]:
        exclude = set(exclude)
        out: list[str] = []
        for w in _words(text):
            if w in STOPWORDS or w in exclude or w in out:
                continue
            out.append(w)
        return out

    @staticmethod
    def _group(term: str) -> tuple[str, set[str], list[str]]:
        stem = _stem(term)
        raw_syn = SYNONYMS.get(stem, [])
        return stem, {_stem(s) for s in raw_syn} | {stem}, raw_syn

    # ------------------------------------------------------------------- ranking
    def _rank(self, requester: str, query: str, developer_id: str | None = None, project: str | None = None,
              exclude: Iterable[str] = (), min_coverage: float | None = None,
              mode: str | None = None) -> list[_Candidate]:
        tracer = observability.get_tracer()
        if not tracer.enabled:
            return self._rank_impl(requester, query, developer_id, project, exclude, min_coverage, mode, None)
        info: dict[str, Any] = {}
        with tracer.span("search.rank", input={"query": query, "developer_id": developer_id, "project": project,
                                               "mode": mode},
                         as_type="retriever", user_id=requester, tags=["search"]) as span:
            out = self._rank_impl(requester, query, developer_id, project, exclude, min_coverage, mode, info)
            info["result_count"] = len(out)
            span.update(output={"candidates": [{"session_id": c.session_id, "rrf": round(c.rrf, 6),
                                                "coverage": round(c.coverage, 4), "score": round(c.score, 6)}
                                               for c in out[:20]]},
                        metadata=info)
            return out

    def _rank_impl(self, requester: str, query: str, developer_id: str | None, project: str | None,
                   exclude: Iterable[str], min_coverage: float | None, mode: str | None,
                   info: dict[str, Any] | None) -> list[_Candidate]:
        terms = self._query_terms(query, exclude)
        if info is not None:
            # a secret in the query splits into harmless-looking words ("hunter2pass", "pa55word") that no
            # redaction pattern can recognise on their own, so only terms that survive redacting the whole
            # query are traced. Ranking still uses every term.
            safe = set(self._query_terms(redact(query).text, exclude))
            info["terms"] = [t for t in terms if t in safe]
        if not terms:
            return []
        if min_coverage is None:
            min_coverage = self.MIN_COVERAGE_FILTERED if developer_id else self.MIN_COVERAGE
        if info is not None:
            info["min_coverage"] = min_coverage

        visible = self.store.list_sessions(requester)
        if info is not None:
            info["visible_sessions"] = len(visible)
        if not visible:
            return []
        self._trim_cache(visible)
        versions = self.store.event_versions(requester)  # before any event is read
        decisions = {d.session_id: d for d in self.store.list_decisions(requester)}
        tokens = {s.id: self._session_tokens(requester, s, versions.get(s.id, 0), decisions.get(s.id))
                  for s in visible}
        in_scope = {
            s.id: s for s in visible
            if (developer_id is None or s.developer_id == developer_id) and (project is None or s.project == project)
        }
        if info is not None:
            info["in_scope"] = len(in_scope)
        if not in_scope:
            return []

        # query-term groups, weighted by idf over the visible corpus
        n = len(visible)
        groups = []
        expansions: list[str] = []
        for t in terms:
            stem, group, raw_syn = self._group(t)
            df = sum(1 for toks in tokens.values() if group & toks)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            if t in COMMON_ENGLISH or stem in COMMON_ENGLISH:
                idf *= COMMON_WORD_WEIGHT
            groups.append((stem, group, idf))
            expansions.append(t)
            expansions.extend(raw_syn)
        total_weight = sum(g[2] for g in groups) or 1.0

        def coverage(sid: str) -> float:
            toks = tokens.get(sid, set())
            got = 0.0
            for stem, group, idf in groups:
                if stem in toks:
                    got += idf
                elif group & toks:
                    got += self.SYNONYM_CREDIT * idf
            return got / total_weight

        # sessions nobody summarised yet (typically still running): build the record from their events
        built = 0
        for sid, s in in_scope.items():
            if sid not in decisions and coverage(sid) >= min_coverage:
                rec = self._build_record(requester, s, versions.get(sid, 0))
                if rec is not None:
                    decisions[sid] = rec
                    built += 1
        if info is not None:
            info["built_records"] = built

        # 1+2. BM25 rankings (decisions, events grouped by session); only the order is used
        rankings: list[list[str]] = []
        cands: dict[str, _Candidate] = {}

        def cand(sid: str) -> _Candidate:
            c = cands.get(sid)
            if c is None:
                s = in_scope[sid]
                c = _Candidate(sid, s.developer_id, s.project, decisions.get(sid))
                cands[sid] = c
            return c

        dec_rank: list[str] = []
        for rec, _score in self.store.search_decisions(requester, expansions, developer_id=developer_id, limit=100):
            if rec.session_id in in_scope and rec.session_id not in dec_rank:
                dec_rank.append(rec.session_id)
        rankings.append(dec_rank)

        ev_rank: list[str] = []
        for ev, score in self.store.search_events(requester, expansions, developer_id=developer_id, limit=400):
            if ev.session_id not in in_scope:
                continue
            if ev.session_id not in ev_rank:
                ev_rank.append(ev.session_id)
            c = cand(ev.session_id)
            if len(c.events) < 3:
                c.events.append((ev, score))
        rankings.append(ev_rank)

        # 3. hashed-vector cosine over decision records
        qvec = _vectorize(" ".join(expansions))
        sims = []
        for sid in in_scope:
            rec = decisions.get(sid)
            if rec is None:
                continue
            sim = _cosine(qvec, self._vector_of_text(rec.search_text()))
            if sim > 0:
                sims.append((sim, sid))
        sims.sort(key=lambda x: (-x[0], x[1]))
        rankings.append([sid for _, sid in sims])

        for ranking in rankings:
            for rank, sid in enumerate(ranking, start=1):
                cand(sid).rrf += 1.0 / (self.RRF_K + rank)
        if info is not None:
            info["expansions"] = len(expansions)
            info["bm25_decision_rank"] = {sid: i for i, sid in enumerate(dec_rank[:10], start=1)}
            info["bm25_event_rank"] = {sid: i for i, sid in enumerate(ev_rank[:10], start=1)}
            info["vector_rank"] = {sid: i for i, (_, sid) in enumerate(sims[:10], start=1)}
            info["candidates_before_cutoff"] = len(cands)
            info["dropped_by_coverage"] = 0

        out = []
        for c in cands.values():
            c.coverage = coverage(c.session_id)
            if c.coverage < min_coverage:
                if info is not None:
                    info["dropped_by_coverage"] += 1
                continue
            boost = 1.0
            rec = c.decision
            if mode == "failures" and rec is not None and (
                rec.errors or any(a.outcome == "failed" for a in rec.attempts)
            ):
                boost = 1.5
            elif mode == "decisions" and rec is not None and (rec.decision or rec.alternatives):
                boost = 1.3
            c.score = c.rrf * (0.2 + c.coverage) * boost
            out.append(c)
        out.sort(key=lambda c: (-c.score, c.session_id))
        return out

    @staticmethod
    def _snippet(ev: Event) -> str:
        if ev.type == EventType.FILE_EDIT:
            body = f"edited {ev.file_path}"
        elif ev.command:
            first = next((ln for ln in (ev.content or "").splitlines() if ln.strip()), "")
            body = f"$ {ev.command}" + (f" -> {first}" if ev.status == Status.FAILED and first else "")
        else:
            body = ev.content or ""
        return f"{cite(ev.session_id, [ev.seq])} {_clip(body, 180)}"

    def _to_hit(self, c: _Candidate) -> Hit:
        return Hit(session_id=c.session_id, developer_id=c.developer_id, project=c.project,
                   score=round(c.score, 6), decision=c.decision,
                   snippets=[self._snippet(ev) for ev, _ in c.events])

    # ---------------------------------------------------------------- public API
    @_traced("search.search", _list_summary)
    def search(self, requester: str, query: str, developer: str | None = None, project: str | None = None,
               limit: int = 5) -> list[Hit]:
        dev = self._resolve(developer)
        if developer is not None and dev is None:
            return []
        cands = self._rank(requester, query, developer_id=dev.id if dev else None, project=project)
        return [self._to_hit(c) for c in cands[:limit]]

    @_traced("search.developer_activity", _activity_summary)
    def developer_activity(self, requester: str, developer: str, project: str | None = None,
                           since: datetime | str | None = None, until: datetime | str | None = None,
                           event_types: Iterable[str] | None = None, limit: int = 50,
                           latest: bool = False) -> list[Event]:
        """Oldest first. With `latest`, `limit` keeps the newest events instead of the oldest.

        since/until without an offset are in the team's time zone; a date alone as `until` includes that day."""
        since, until = dates.bound(since, self.tz), dates.bound(until, self.tz, until=True)
        dev = self._resolve(developer)
        if dev is None:
            return []
        return self.store.query_events(
            requester, developer_id=dev.id, project=project, types=list(event_types) if event_types else None,
            since=_iso(since), until=_iso(until), limit=limit, latest=latest,
        )

    def _history_item(self, requester: str, rec: DecisionRecord, score: float | None = None,
                      coverage: float | None = None) -> dict[str, Any]:
        return {
            "session_id": rec.session_id,
            "developer_id": rec.developer_id,
            "developer": self._dev_name(rec.developer_id),
            "project": rec.project,
            "date": self._session_date(requester, rec.session_id),
            "score": round(score, 6) if score is not None else None,
            "coverage": round(coverage, 3) if coverage is not None else None,
            "problem": rec.problem,
            "decision": rec.decision,
            "alternatives": list(rec.alternatives),
            "attempts": [asdict(a) for a in rec.attempts],
            "failed_attempts": [a.description for a in rec.attempts if a.outcome == "failed"],
            "solution": rec.solution,
            "errors": list(rec.errors),
            "files": list(rec.files),
            "commits": list(rec.commits),
            "verification": rec.verification,
            "verification_text": self._verif_text(requester, rec),
            "evidence": {k: list(v) for k, v in rec.evidence.items()},
            "in_progress": rec.live,
            "last_update": self.last_update(requester, rec),
        }

    def _problem_history(self, requester: str, problem: str, developer: str | None = None, limit: int = 3,
                         exclude: Iterable[str] = (), mode: str | None = None) -> list[_Candidate]:
        dev = self._resolve(developer)
        if developer is not None and dev is None:
            return []
        cands = self._rank(requester, problem, developer_id=dev.id if dev else None, exclude=exclude, mode=mode)
        return [c for c in cands if c.decision is not None][:limit]

    @_traced("search.problem_history", _list_summary)
    def problem_history(self, requester: str, problem: str, developer: str | None = None,
                        limit: int = 3) -> list[dict]:
        mode = "failures" if _FAILURE_RE.search(problem.lower()) else None
        return [self._history_item(requester, c.decision, c.score, c.coverage)  # type: ignore[arg-type]
                for c in self._problem_history(requester, problem, developer, limit, mode=mode)]

    @_traced("search.compare", _compare_summary)
    def compare(self, requester: str, developer1: str, developer2: str, topic: str) -> dict:
        sides = []
        names: set[str] = set()
        devs = [self._resolve(developer1), self._resolve(developer2)]
        for d in devs:
            if d:
                names |= {d.id, d.name.lower(), *d.name.lower().split()}
        for raw, dev in zip((developer1, developer2), devs):
            side: dict[str, Any] = {"query": raw, "id": dev.id if dev else None,
                                    "name": dev.name if dev else str(raw), "found": False, "items": []}
            if dev is not None:
                cands = self._problem_history(requester, topic, dev.id, limit=2, exclude=names)
                side["items"] = [self._history_item(requester, c.decision, c.score, c.coverage)  # type: ignore[arg-type]
                                 for c in cands]
                side["found"] = bool(side["items"])
            sides.append(side)
        a = sides[0]["items"][0] if sides[0]["items"] else None
        b = sides[1]["items"][0] if sides[1]["items"] else None
        differences: dict[str, Any] = {}
        if a and b:
            differences = {
                "shared_files": sorted(set(a["files"]) & set(b["files"])),
                "only_" + str(sides[0]["id"]): sorted(set(a["files"]) - set(b["files"])),
                "only_" + str(sides[1]["id"]): sorted(set(b["files"]) - set(a["files"])),
                "verification": {sides[0]["id"]: a["verification"], sides[1]["id"]: b["verification"]},
                "same_project": a["project"] == b["project"],
            }
        return {"topic": topic, "developer1": sides[0], "developer2": sides[1], "differences": differences}

    @_traced("search.decision_history", _list_summary)
    def decision_history(self, requester: str, feature: str, limit: int = 5) -> list[DecisionRecord]:
        cands = self._rank(requester, feature, mode="decisions")
        return [c.decision for c in cands if c.decision is not None][:limit]

    @staticmethod
    def _normalise_path(path: str) -> str:
        p = path.strip().strip("`'\"").replace("\\", "/")
        while p.startswith("./"):
            p = p[2:]
        return p

    @_traced("search.related_sessions", _list_summary)
    def related_sessions(self, requester: str, file_path: str) -> list[dict]:
        target = self._normalise_path(file_path)
        if not target:
            return []
        parts = target.split("/")
        candidates = ["/".join(parts[i:]) for i in range(len(parts))] if len(parts) > 1 else [target]
        if len(parts) > 2:  # do not fall back to a bare file name for an absolute/long path
            candidates = candidates[:-1]
        for suffix in candidates:
            events = self.store.query_events(requester, file_path=suffix, limit=5000)
            events = [e for e in events if e.file_path and (
                e.file_path.replace("\\", "/") == suffix or e.file_path.replace("\\", "/").endswith("/" + suffix))]
            if events:
                break
        else:
            return []
        by_session: dict[str, list[Event]] = {}
        for e in events:
            by_session.setdefault(e.session_id, []).append(e)
        out = []
        for sid, evs in by_session.items():
            rec = self._decision_for(requester, sid)
            out.append({
                "session_id": sid,
                "developer_id": evs[0].developer_id,
                "developer": self._dev_name(evs[0].developer_id),
                "project": evs[0].project,
                "file_path": evs[0].file_path,
                "last_ts": max(e.ts for e in evs),
                "edit_seqs": [e.seq for e in evs if e.type == EventType.FILE_EDIT],
                "event_seqs": [e.seq for e in evs],
                "problem": rec.problem if rec else "",
                "solution": rec.solution if rec else "",
                "commits": list(rec.commits) if rec else [],
                "verification": rec.verification if rec else Verification.NONE,
                "verification_text": self._verif_text(requester, rec) if rec
                else evidence_verification_text(
                    DecisionRecord(session_id=sid, developer_id=evs[0].developer_id, project=evs[0].project,
                                   problem=""), self._events_for(requester, sid)),
                "evidence": {k: list(v) for k, v in rec.evidence.items()} if rec else {},
                "in_progress": bool(rec and rec.live),
                "last_update": self.last_update(requester, rec) if rec else max(e.ts for e in evs),
            })
        out.sort(key=lambda d: d["last_ts"], reverse=True)
        return out

    # ------------------------------------------------------------------- ask()
    def _developers_in(self, question: str, requester: str) -> list[Developer]:
        found: list[Developer] = []
        for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*(?:['\u2019]s)?", question):
            base = re.sub(r"['\u2019]s$", "", w).lower()
            if base in STOPWORDS or len(base) < 2:
                continue
            dev = self.store.resolve_developer(w)
            if dev and all(d.id != dev.id for d in found):
                found.append(dev)
        low = question.lower()
        if _SELF_RE.search(low):
            me = self.store.get_developer(requester)
            if me and all(d.id != me.id for d in found):
                if not found:
                    found = [me]
                elif len(found) == 1 and _COMPARE_RE.search(low):
                    found = [me] + found
        return found

    def _exact_window(self, question: str) -> tuple[tuple[datetime | None, datetime | None, str], str] | None:
        """(window, question without the date words) if the question names a calendar date."""
        found = dates.find_dates(question, self.now.astimezone(self.tz).date())
        if found is None:
            return None
        since = dates.day_start(found.first, self.tz) if found.first else None
        until = dates.day_start(found.last + timedelta(days=1), self.tz) if found.last else None
        return (since, until, found.label), found.rest

    def _time_window(self, low: str) -> tuple[datetime, datetime, str] | None:
        now = self.now.astimezone(self.tz)
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if re.search(r"\byesterday\b", low):
            start = today - timedelta(days=1)
            return start, today, f"yesterday ({start.date().isoformat()})"
        if re.search(r"\btoday\b|\bthis morning\b", low):
            return today, now, f"today ({today.date().isoformat()})"
        m = re.search(r"\b(?:last|past|previous)\s+(\d+|[a-z]+)\s+days?\b", low)
        if m:
            raw = m.group(1)
            days = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw)
            if days:
                return now - timedelta(days=days), now, f"the last {days} days"
        m = re.search(r"\b(\d+|[a-z]+)\s+days?\s+ago\b", low)
        if m:
            raw = m.group(1)
            days = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw)
            if days:
                start = today - timedelta(days=days)
                return start, start + timedelta(days=1), f"{days} days ago ({start.date().isoformat()})"
        monday = today - timedelta(days=today.weekday())
        if re.search(r"\bthis week\b", low):
            return monday, now, f"this week (since {monday.date().isoformat()})"
        if re.search(r"\blast week\b", low):
            return monday - timedelta(days=7), monday, (
                f"last week ({(monday - timedelta(days=7)).date().isoformat()} to "
                f"{(monday - timedelta(days=1)).date().isoformat()})")
        return None

    @staticmethod
    def _find_path(question: str) -> str | None:
        for raw in question.split():
            tok = raw.strip("`'\"()[]{}<>,;:!?")
            tok = tok.rstrip(".")
            if not tok or not _PATHCHARS_RE.fullmatch(tok):
                continue
            norm = tok.replace("\\", "/")
            if _EXT_RE.search(norm) and re.search(r"[A-Za-z]", norm.rsplit(".", 1)[0]):
                return norm
            if "/" in norm and not norm.startswith("/") and norm.lower() not in {"and/or", "either/or"}:
                segs = [s for s in norm.split("/") if s]
                if len(segs) >= 2 and all(len(s) >= 2 for s in segs):
                    return norm
        return None

    @staticmethod
    def _route(low: str, devs: list[Developer], window, path: str | None, exact: bool = False) -> str:
        if len(devs) >= 2 and _COMPARE_RE.search(low):
            return "compare"
        if path:
            return "related_files"
        if devs and _ACTIVITY_STRONG_RE.search(low):
            return "activity"
        if _CROSS_RE.search(low):
            return "cross_developer"
        if _HISTORY_RE.search(low):
            # history cues beat a bare "run": "what did X try first when Y kept running out?"
            return "problem_history"
        if devs and (_command_run(low) or (window and _ACTIVITY_SOFT_RE.search(low))):
            return "activity"
        if _DECISION_RE.search(low):
            return "decision_history"
        if devs and _HOW_RE.search(low):
            return "problem_history"
        # "show me Rohit's session on 13 December": a person and a day are enough
        return "activity" if devs and exact else "search"

    def ask(self, requester: str, question: str) -> Answer:
        tracer = observability.get_tracer()
        if not tracer.enabled:
            return self._ask(requester, question)[0]
        with tracer.span("search.ask", input={"question": question, "requester": requester}, as_type="retriever",
                         user_id=requester, tags=["search"]) as span:
            answer, window, path = self._ask(requester, question)
            span.update(output={"intent": answer.intent, "sessions": list(answer.sessions), "text": answer.text},
                        metadata={"developers": list(answer.data.get("developers", [])),
                                  "window": window[2] if window else None, "path": path,
                                  "result_count": len(answer.sessions), "nothing_found": not answer.sessions})
            return answer

    def _ask(self, requester: str, question: str) -> tuple[Answer, Any, str | None]:
        exact = self._exact_window(question)
        if exact is None:
            return self._answer(requester, question, question, self._time_window(question.lower()), False)
        window, rest = exact  # without the date: "may" is no name, "13/12/2026" no path, "december" no topic
        answer, _, path = self._answer(requester, question, rest, window, True)
        if answer.intent != "activity":
            answer.text += (f"\n\n(Not limited to the date you named, {window[2]}. For one person's work in that "
                            "period ask \"What did <name> do on <date>?\".)")
        return answer, window, path

    def _answer(self, requester: str, asked: str, question: str, window, exact: bool) -> tuple[Answer, Any, str | None]:
        low = question.lower()
        devs = self._developers_in(question, requester)
        path = self._find_path(question)
        intent = self._route(low, devs, window, path, exact)
        names: set[str] = set()
        for d in devs:
            names |= {d.id, d.name.lower(), *d.name.lower().split()}
        base = {"intent": intent, "requester": requester, "question": asked,
                "developers": [d.id for d in devs]}
        if intent == "compare":
            return self._ask_compare(requester, question, devs, names, base), window, path
        if intent == "related_files":
            return self._ask_files(requester, path or "", base), window, path
        if intent == "activity":
            return self._ask_activity(requester, devs[0], window, low, base), window, path
        if intent == "decision_history":
            return self._ask_decision(requester, question, names, base), window, path
        developer = devs[0].id if devs and intent == "problem_history" else None
        mode = "failures" if intent in ("problem_history", "cross_developer") and _FAILURE_RE.search(low) else None
        return self._ask_history(requester, question, intent, developer, names, mode, base), window, path

    # ------------------------------------------------------------ answer text
    def _record_block(self, requester: str, rec: DecisionRecord, full_verification: bool = True,
                      rationale: bool = False) -> list[str]:
        sid, ev = rec.session_id, rec.evidence
        date = self._session_date(requester, sid)
        lines = [f"**{_clip(rec.problem, 240) or sid}**",
                 f"- Who: {self._dev_name(rec.developer_id)} ({rec.project}, {date}) {cite(sid, ev.get('problem'))}"]
        if rec.live:
            lines.append(self._status_line(requester, rec))
        if rec.decision:
            lines.append(f"- Decision: {rec.decision} {cite(sid, ev.get('decision'))}")
        if rec.alternatives:
            lines.append(f"- Alternatives considered: {'; '.join(_clip(a, 200) for a in rec.alternatives[:3])} "
                         f"{cite(sid, ev.get('alternatives'))}")
        events = None
        if rationale:
            events = self._events_for(requester, sid)
            reasons: list[tuple[str, int]] = []
            for e in events:
                if e.type not in (EventType.PROMPT, EventType.ASSISTANT):
                    continue
                for s in re.split(r"(?<=[.!?])\s+", e.content or ""):
                    if _RATIONALE_RE.search(s.lower()) and all(s != r for r, _ in reasons):
                        reasons.append((s.strip(), e.seq))  # type: ignore[arg-type]
            for s, seq in reasons[:3]:
                lines.append(f"- Rationale: {_clip(s, 240)} {cite(sid, [seq])}")
        if rec.attempts:
            lines.append("- Attempts:")
            shown = pick_attempts([a.outcome for a in rec.attempts])
            for i in shown:
                a = rec.attempts[i]
                files = (f" (files: {', '.join(a.files[:MAX_ATTEMPT_FILES])}{_more(len(a.files), MAX_ATTEMPT_FILES)})"
                         if a.files else "")
                lines.append(f"  {i + 1}. [{a.outcome}] {_clip(a.description, 260)}{files} {cite(sid, a.evidence)}")
            hidden = [a for i, a in enumerate(rec.attempts) if i not in shown]
            if hidden:
                failed = sum(1 for a in hidden if a.outcome == Outcome.FAILED)
                lines.append(f"  ... {len(hidden)} more attempts not shown ({failed} failed)")
        else:
            events = events if events is not None else self._events_for(requester, sid)
            first = next((e for e in events if e.type == EventType.ASSISTANT and (e.content or "").strip()), None)
            if first is not None:
                lines.append(f"- Claude suggested: {_clip(first.content, 260)} {cite(sid, [first.seq])}")
        if rec.errors:
            lines.append(f"- Errors seen: {'; '.join(_clip(e, 200) for e in rec.errors[:3])} "
                         f"{cite(sid, ev.get('errors'))}")
        if rec.solution:
            lines.append(f"- What worked: {_clip(rec.solution, 300)} {cite(sid, ev.get('solution'))}")
        lines.append("- Files: " + (", ".join(f"`{f}`" for f in rec.files[:MAX_FILES]) + _more(len(rec.files), MAX_FILES)
                                    if rec.files else "none recorded"))
        lines.append("- Commits: " + (_commit_list(rec.commits) or "none"))
        if full_verification:
            seqs = ev.get("verification")
            if rec.verification == Verification.NONE and not seqs:
                seqs = change_evidence(self._events_for(requester, sid))[2]
            lines.append(f"- Verification: {self._verif_text(requester, rec)} {cite(sid, seqs)}")
            if ev.get("developer_confirmation") and rec.verification != Verification.DEVELOPER_REPORTED:
                lines.append(f"- The developer also said it worked {cite(sid, ev['developer_confirmation'])}")
        else:
            lines.append(f"- Verification level: {rec.verification}")
        return lines

    def _related_lines(self, cands: list[_Candidate]) -> list[str]:
        if not cands:
            return []
        lines = ["", "Other related sessions:"]
        for c in cands:
            rec = c.decision
            problem = _clip(rec.problem, 140) if rec else ""
            level = rec.verification if rec else Verification.NONE
            lines.append(f"- {cite(c.session_id, (rec.evidence.get('problem') if rec else None))} "
                         f"{self._dev_name(c.developer_id)} ({c.project}): {problem} (verification level: {level}){_in_progress(rec)}")
        return lines

    @staticmethod
    def _nothing(scope: str) -> str:
        return (f"Nothing found: no session visible to you in team memory matches {scope}. "
                "(Only your own sessions and team-shared sessions of your projects are searched.)")

    def _ask_history(self, requester: str, question: str, intent: str, developer: str | None,
                     names: set[str], mode: str | None, base: dict) -> Answer:
        cands = self._problem_history(requester, question, developer, limit=3, exclude=names, mode=mode)
        if not cands:
            who = f"from {self._dev_name(developer)} " if developer else ""
            return Answer(intent, self._nothing(f"this question {who}".strip()), [], {**base, "results": []})
        primary = cands[0]
        rec = primary.decision
        assert rec is not None
        name = self._dev_name(rec.developer_id)
        if intent == "cross_developer":
            head = (f"{name} is working on this now in {cite(rec.session_id)}." if self._working_now(requester, rec)
                    else f"Yes: {name} worked on this in {cite(rec.session_id)}.")
        elif intent == "problem_history":
            head = (f"Here is what {name} has done so far {cite(rec.session_id)}:" if rec.live
                    else f"Here is how {name} handled it {cite(rec.session_id)}:")
        else:
            head = f"Best match {cite(rec.session_id)}:"
        lines = [head, ""] + self._record_block(requester, rec) + self._related_lines(cands[1:])
        data = {**base, "results": [self._history_item(requester, c.decision, c.score, c.coverage)  # type: ignore[arg-type]
                                    for c in cands]}
        return Answer(intent, "\n".join(lines), [c.session_id for c in cands], data)

    def _ask_decision(self, requester: str, question: str, names: set[str], base: dict) -> Answer:
        cands = [c for c in self._rank(requester, question, exclude=names, mode="decisions")
                 if c.decision is not None][:3]
        if not cands:
            return Answer("decision_history", self._nothing("this decision question"), [], {**base, "results": []})
        rec = cands[0].decision
        assert rec is not None
        lines = [f"The decision was recorded in {cite(rec.session_id)}:", ""]
        lines += self._record_block(requester, rec, rationale=True) + self._related_lines(cands[1:])
        data = {**base, "results": [self._history_item(requester, c.decision, c.score, c.coverage)  # type: ignore[arg-type]
                                    for c in cands]}
        return Answer("decision_history", "\n".join(lines), [c.session_id for c in cands], data)

    def _ask_compare(self, requester: str, question: str, devs: list[Developer], names: set[str],
                     base: dict) -> Answer:
        topic = " ".join(self._query_terms(question, names))
        result = self.compare(requester, devs[0].id, devs[1].id, topic)
        lines = [f"Comparison of {devs[0].name} and {devs[1].name} on \"{topic}\":"]
        sessions: list[str] = []
        records: list[DecisionRecord] = []
        for side in (result["developer1"], result["developer2"]):
            live = bool(side["items"]) and side["items"][0]["in_progress"]
            lines += ["", f"### {side['name']}{' (in progress)' if live else ''}"]
            if not side["items"]:
                lines.append(f"No session from {side['name']} on this topic is visible to you.")
                continue
            sid = side["items"][0]["session_id"]
            rec = self._decision_for(requester, sid)
            if rec is None:
                continue
            records.append(rec)
            sessions.append(sid)
            lines += self._record_block(requester, rec)
        if len(records) == 2:
            a, b = records
            lines += ["", "### Differences"]
            for rec in (a, b):
                lines.append(f"- {self._dev_name(rec.developer_id)}{_in_progress(rec)}: "
                             f"{_clip(rec.decision or rec.solution or rec.problem, 200)}")
            shared = sorted(set(a.files) & set(b.files))
            lines.append("- Shared files: " + (", ".join(f"`{f}`" for f in shared[:MAX_FILES])
                                               + _more(len(shared), MAX_FILES) if shared else "none"))
            lines.append(f"- Verification levels: {self._dev_name(a.developer_id)} = {a.verification}{_in_progress(a)}, "
                         f"{self._dev_name(b.developer_id)} = {b.verification}{_in_progress(b)}")
        if not sessions:
            lines = [self._nothing("this comparison")]
        return Answer("compare", "\n".join(lines), sessions, {**base, "compare": result})

    def _ask_activity(self, requester: str, dev: Developer, window, low: str, base: dict) -> Answer:
        since, until, label = window if window else (None, None, "(all recorded time)")
        if _ACTIVITY_STRONG_RE.search(low) or _command_run(low):
            types = [EventType.COMMAND, EventType.TEST_RUN, EventType.COMMIT]
            if _EDIT_TYPES_RE.search(low):
                types.append(EventType.FILE_EDIT)
        else:
            types = [EventType.COMMAND, EventType.TEST_RUN, EventType.COMMIT, EventType.FILE_EDIT]
        events = self.developer_activity(requester, dev.id, since=since, until=until, event_types=types,
                                         limit=ACTIVITY_FETCHED + 1, latest=True)
        at_least = "at least " if len(events) > ACTIVITY_FETCHED else ""
        events = events[-ACTIVITY_FETCHED:]
        data = {**base, "developer": dev.id, "since": _iso(since), "until": _iso(until), "window": label,
                "events": [e.to_dict() for e in events]}
        if not events:
            text = (f"No activity from {dev.name} {label} is visible to you. "
                    "(Only your own sessions and team-shared sessions of your projects are searched.)")
            return Answer("activity", text, [], data)
        by_session: dict[str, list[Event]] = {}
        for e in events:
            by_session.setdefault(e.session_id, []).append(e)
        n_cmd = sum(1 for e in events if e.type != EventType.FILE_EDIT)
        lines = [f"{dev.name}'s activity {label}: {at_least}{n_cmd} command(s) in {len(by_session)} session(s). "
                 f"Times are {self.tz}."]
        shown: dict[str, list[Event]] = {}
        for e in events[-ACTIVITY_LISTED:]:
            shown.setdefault(e.session_id, []).append(e)
        if len(events) > ACTIVITY_LISTED:
            lines.append(f"Only the newest {ACTIVITY_LISTED} are listed; {at_least}{len(events) - ACTIVITY_LISTED} "
                         "earlier ones are not shown (ask about a shorter period to see them).")
        for sid, evs in shown.items():
            rec = self._decision_for(requester, sid)
            topic = _clip(rec.problem, 160) + _in_progress(rec) if rec else ""
            lines += ["", f"**{cite(sid)}** ({evs[0].project}) {topic}"]
            for e in evs:
                hhmm = self._local(e.ts, "%H:%M")
                if e.type == EventType.FILE_EDIT:
                    lines.append(f"- {hhmm} edited `{e.file_path}` {cite(sid, [e.seq])}")
                    continue
                kind = {EventType.TEST_RUN: "test run", EventType.COMMIT: "commit"}.get(e.type, "command")
                status = e.status or "unknown"
                extra = ""
                if e.type == EventType.COMMIT and e.meta.get("commit_hash"):
                    extra = f", commit {e.meta['commit_hash']}"
                elif status == Status.FAILED:
                    first = next((ln.strip() for ln in (e.content or "").splitlines()
                                  if ln.strip() and not ln.lower().startswith("exit code")), "")
                    extra = f": {_clip(first, 160)}" if first else ""
                lines.append(f"- {hhmm} `{_clip(e.command, 200)}` ({kind}, {status}{extra}) {cite(sid, [e.seq])}")
        sessions = sorted(by_session, key=lambda s: max(e.ts for e in by_session[s]), reverse=True)
        return Answer("activity", "\n".join(lines), sessions, data)

    def _ask_files(self, requester: str, path: str, base: dict) -> Answer:
        items = self.related_sessions(requester, path)
        data = {**base, "file_path": path, "results": items}
        if not items:
            return Answer("related_files", self._nothing(f"`{path}`"), [], data)
        lines = [f"Sessions that touched `{path}` (most recent first):"]
        for i, it in enumerate(items):
            sid = it["session_id"]
            lines += ["", f"**{it['developer']}** ({it['project']}, {self._local(it['last_ts'], '%Y-%m-%d')}): "
                          f"{_clip(it['problem'], 200)} {cite(sid, it['edit_seqs'] or it['event_seqs'])}"
                          f"{' (in progress)' if it['in_progress'] else ''}"]
            lines.append(f"- File: `{it['file_path']}`")
            if it["solution"]:
                lines.append(f"- What worked: {_clip(it['solution'], 240)} {cite(sid, it['evidence'].get('solution'))}")
            lines.append("- Commits: " + (_commit_list(it["commits"]) or "none"))
            if i == 0:
                lines.append(f"- Verification: {it['verification_text']} {cite(sid, it['evidence'].get('verification'))}")
            else:
                lines.append(f"- Verification level: {it['verification']}")
        return Answer("related_files", "\n".join(lines), [it["session_id"] for it in items], data)
