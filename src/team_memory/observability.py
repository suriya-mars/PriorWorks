"""Observability: traces of collector hooks, extraction, search and MCP tool calls (docs/PLAN.md §10).

Traces go to a self-hosted, **admin-only** Langfuse v4 server. They carry the full *redacted* content of
every session, private ones included: "private" means hidden from teammates, not from the Team Memory
admins who debug the system (traces are kept 10 days, see `purge_traces`).

Backends (chosen by `select_tracer` from the environment, §10.4):
  * NoopTracer       nothing configured (the default); imports no HTTP or SDK module
  * RecordingTracer  in-memory, for tests and evals; stores exactly what a backend would receive
  * LangfuseTracer   langfuse SDK v5 (OpenTelemetry), long-lived processes (MCP server, CLI)
  * LightTracer      stdlib-only buffered OTLP/JSON exporter, short-lived processes (collector hook)

Invariants:
  * every string that reaches a backend goes through `scrub()` here (redaction, NUL/surrogate
    sanitising, size caps), whatever the caller already did;
  * this module never reads the store (it imports only `sanitize_text` from `store`), so it cannot
    bypass `visible_sql()` or change the team size;
  * no exception from a tracer or backend ever reaches a caller; a caller's own exception inside a
    span is recorded and re-raised unchanged;
  * nothing is ever written to stdout (the MCP stdio channel); warnings go to stderr once per reason.
"""

from __future__ import annotations

import contextvars
import dataclasses
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Protocol, Sequence

from . import __version__
from .redact import redact
from .store import sanitize_text

SpanType = Literal["span", "generation", "tool", "retriever", "event"]
Level = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]

SPAN_TYPES: tuple[str, ...] = ("span", "generation", "tool", "retriever", "event")
LEVELS: tuple[str, ...] = ("DEBUG", "DEFAULT", "WARNING", "ERROR")

MCP_TOOLS: tuple[str, ...] = (
    "ask_team_memory", "search_team_memory", "get_developer_activity", "get_problem_history",
    "compare_implementations", "get_decision_history", "get_related_sessions", "get_session_timeline",
    "share_session", "team_roster", "rate_answer",
)
SPAN_NAMES: frozenset[str] = frozenset({
    "collector.hook",
    "extractor.extract_all", "extractor.extract_session", "extractor.llm",
    "search.ask", "search.search", "search.developer_activity", "search.problem_history",
    "search.compare", "search.decision_history", "search.related_sessions", "search.rank",
    *(f"mcp.{t}" for t in MCP_TOOLS),
})

DEFAULT_BASE_URL = "http://127.0.0.1:3000"
DEFAULT_ENVIRONMENT = "default"
DEFAULT_RETENTION_DAYS = 10
DEFAULT_MAX_FIELD_BYTES = 32768
DEFAULT_FLUSH_TIMEOUT_MS = 250
MAX_OBSERVATION_BYTES = 256 * 1024
PREVIEW_BYTES = 32 * 1024
MAX_DEPTH = 8
MAX_LIST_ITEMS = 100
MAX_DICT_KEYS = 200
LIGHT_MAX_OBSERVATIONS = 500
LIGHT_MAX_BUFFER_BYTES = 2 * 1024 * 1024
FAILURE_LOG_MAX_BYTES = 1024 * 1024
# OTel attribute names, as used by the installed langfuse SDK (langfuse/_client/attributes.py, v5.3.0)
OTEL_SCOPE_NAME = "langfuse-sdk"
OTEL_SCOPE_VERSION = "5.3.0"
INGESTION_VERSION_HEADER = ("x-langfuse-ingestion-version", "4")

_ENV_RE = re.compile(r"^(?!langfuse)[a-z0-9_-]{1,40}$")
_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_INT_VARS: dict[str, tuple[int, int, int]] = {   # var -> (default, min, max)
    "TEAM_MEMORY_TRACE_RETENTION_DAYS": (DEFAULT_RETENTION_DAYS, 1, 3650),
    "TEAM_MEMORY_TRACE_MAX_FIELD_BYTES": (DEFAULT_MAX_FIELD_BYTES, 1024, 1048576),
    "TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS": (DEFAULT_FLUSH_TIMEOUT_MS, 50, 5000),
}


class _Unset:
    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


class ObsConfigError(ValueError):
    """Purge/status without keys, days out of range, an invalid environment name."""


# --------------------------------------------------------------------------- stderr warnings
_WARNED: set[str] = set()
_WARN_LOCK = threading.Lock()


def _warn_once(key: str, message: str) -> None:
    """One stderr line per process per reason. Never stdout (the MCP stdio channel)."""
    with _WARN_LOCK:
        if key in _WARNED:
            return
        _WARNED.add(key)
    try:
        sys.stderr.write(message.rstrip("\n") + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 - a closed stderr must not break the caller
        pass


def _reset_warnings() -> None:
    """Tests only: forget which warnings were already printed."""
    with _WARN_LOCK:
        _WARNED.clear()


# --------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class ObsSettings:
    public_key: str
    secret_key: str
    base_url: str
    environment: str = DEFAULT_ENVIRONMENT
    retention_days: int = DEFAULT_RETENTION_DAYS
    max_field_bytes: int = DEFAULT_MAX_FIELD_BYTES
    flush_timeout_ms: int = DEFAULT_FLUSH_TIMEOUT_MS


def normalize_base_url(url: str) -> str:
    """Strip whitespace and trailing slashes; rewrite a `localhost` host to 127.0.0.1.

    On the Windows dev host `localhost` resolves to ::1 first and costs ~2.1 s per request while the
    Langfuse port is bound to 127.0.0.1 only (§10.0 item 6).
    """
    url = (url or "").strip().rstrip("/")
    scheme, sep, rest = url.partition("://")
    if not sep:
        return url
    netloc, slash, path = rest.partition("/")
    userinfo, at, hostport = netloc.rpartition("@")
    host, colon, port = hostport.partition(":")
    if host.lower() == "localhost":
        hostport = "127.0.0.1" + colon + port
    netloc = userinfo + at + hostport
    return f"{scheme}://{netloc}{slash}{path}"


def _env_get(env: Mapping[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


def _read_settings(env: Mapping[str, str]) -> tuple[ObsSettings | None, str, bool]:
    """(settings or None, reason, configured). `configured` is True when any LANGFUSE_* key is set."""
    tracing = _env_get(env, "TEAM_MEMORY_TRACING").lower() or "auto"
    pk = _env_get(env, "LANGFUSE_PUBLIC_KEY")
    sk = _env_get(env, "LANGFUSE_SECRET_KEY")
    base = _env_get(env, "LANGFUSE_BASE_URL") or _env_get(env, "LANGFUSE_HOST")
    configured = bool(pk or sk or base)
    if tracing == "off":
        return None, "disabled", configured
    if tracing not in ("auto", "on"):
        return None, "invalid TEAM_MEMORY_TRACING", configured
    if not configured:
        return None, "not configured", False
    missing = [n for n, v in (("LANGFUSE_PUBLIC_KEY", pk), ("LANGFUSE_SECRET_KEY", sk),
                              ("LANGFUSE_BASE_URL", base)) if not v]
    if missing:
        return None, f"incomplete config: missing {', '.join(missing)}", True
    ints: dict[str, int] = {}
    for var, (default, lo, hi) in _INT_VARS.items():
        raw = _env_get(env, var)
        if not raw:
            ints[var] = default
            continue
        try:
            value = int(raw)
        except ValueError:
            return None, f"invalid {var}", True
        if not lo <= value <= hi:
            return None, f"invalid {var}", True
        ints[var] = value
    environment = _env_get(env, "TEAM_MEMORY_TRACE_ENVIRONMENT") or DEFAULT_ENVIRONMENT
    if not _ENV_RE.match(environment):
        return None, "invalid TEAM_MEMORY_TRACE_ENVIRONMENT", True
    return ObsSettings(
        public_key=pk, secret_key=sk, base_url=normalize_base_url(base), environment=environment,
        retention_days=ints["TEAM_MEMORY_TRACE_RETENTION_DAYS"],
        max_field_bytes=ints["TEAM_MEMORY_TRACE_MAX_FIELD_BYTES"],
        flush_timeout_ms=ints["TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS"],
    ), "configured", True


def _int_env(env: Mapping[str, str], var: str) -> int:
    default, lo, hi = _INT_VARS[var]
    try:
        value = int(_env_get(env, var) or default)
    except ValueError:
        return default
    return value if lo <= value <= hi else default


# --------------------------------------------------------------------------- scrubbing (§10.2)
class _ScrubState:
    __slots__ = ("max_bytes", "kinds", "truncations", "errors")

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.kinds: Counter[str] = Counter()
        self.truncations = 0
        self.errors = 0


def _truncate_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    if len(text) * 4 <= max_bytes:  # fast path: cannot exceed the cap
        return text, False
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, False
    cut = raw[:max_bytes].decode("utf-8", errors="ignore")  # drops a split multi-byte character
    dropped = len(raw) - len(cut.encode("utf-8"))
    return f"{cut}…[truncated {dropped} bytes]", True


# Short strings that redaction left unchanged -> their sanitised form. Span payloads repeat the same keys,
# session ids and snippets on every call; this skips ~13 regex passes per repeat. Only strings that contain
# nothing redactable are cached, so no secret is kept in memory by the cache.
_CLEAN_CACHE: dict[str, str] = {}
_CLEAN_CACHE_MAX_ITEMS = 8192
_CLEAN_CACHE_MAX_LEN = 256


def _clean_str(s: str, st: _ScrubState) -> str:
    """redact -> sanitize -> truncate (redaction first, so a secret across the cut is already gone)."""
    if not isinstance(s, str):
        s = str(s)
    if s:
        short = len(s) <= _CLEAN_CACHE_MAX_LEN
        if short:
            hit = _CLEAN_CACHE.get(s)
            if hit is not None:
                return hit  # <= 256 chars * 4 bytes: below every allowed max_field_bytes, never truncated
        r = redact(s)
        if short and r.text == s:
            clean = sanitize_text(s)
            if len(_CLEAN_CACHE) >= _CLEAN_CACHE_MAX_ITEMS:
                _CLEAN_CACHE.clear()
            _CLEAN_CACHE[s] = clean
            return clean
        # count only real redactions: redact() re-matches its own url_credentials placeholder without
        # changing the text, which must not look like a new secret
        if r.kinds and r.text != s:
            st.kinds.update(r.kinds)
        s = sanitize_text(r.text)
        s, cut = _truncate_utf8(s, st.max_bytes)
        if cut:
            st.truncations += 1
    return s


def _safe_repr(obj: Any, st: _ScrubState) -> str:
    try:
        return _clean_str(repr(obj)[:256], st)
    except Exception:  # noqa: BLE001 - an object whose __repr__ raises
        st.errors += 1
        return "<unserialisable>"


def _to_safe(obj: Any, st: _ScrubState, depth: int, stack: set[int]) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return _clean_str(obj, st)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if depth > MAX_DEPTH:
        return "<max depth>"
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(obj)}>"
    if isinstance(obj, datetime):
        dt = obj if obj.tzinfo is not None else obj.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Enum):
        return _to_safe(obj.value, st, depth + 1, stack)
    oid = id(obj)
    if oid in stack:
        return "<cycle>"
    if isinstance(obj, Mapping):
        stack.add(oid)
        try:
            out: dict[str, Any] = {}
            items = list(obj.items())
            for k, v in items[:MAX_DICT_KEYS]:
                key = _clean_str(k if isinstance(k, str) else str(k), st)
                out[key] = _to_safe(v, st, depth + 1, stack)
            if len(items) > MAX_DICT_KEYS:
                out["…"] = f"[+{len(items) - MAX_DICT_KEYS} keys]"
            return out
        finally:
            stack.discard(oid)
    if isinstance(obj, (list, tuple, set, frozenset)):
        stack.add(oid)
        try:
            seq = list(obj)
            if isinstance(obj, (set, frozenset)):
                seq.sort(key=repr)
            out_list = [_to_safe(v, st, depth + 1, stack) for v in seq[:MAX_LIST_ITEMS]]
            if len(seq) > MAX_LIST_ITEMS:
                out_list.append(f"…[+{len(seq) - MAX_LIST_ITEMS} items]")
            return out_list
        finally:
            stack.discard(oid)
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict) and not isinstance(obj, type):
        stack.add(oid)
        try:
            return _to_safe(to_dict(), st, depth + 1, stack)
        except Exception:  # noqa: BLE001
            st.errors += 1
            return "<unserialisable>"
        finally:
            stack.discard(oid)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        stack.add(oid)
        try:
            return _to_safe({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)},
                            st, depth + 1, stack)
        except Exception:  # noqa: BLE001
            st.errors += 1
            return "<unserialisable>"
        finally:
            stack.discard(oid)
    return _safe_repr(obj, st)


def _scrub_with(value: Any, st: _ScrubState) -> Any:
    try:
        return _to_safe(value, st, 0, set())
    except Exception:  # noqa: BLE001 - never send a raw value as a fallback
        st.errors += 1
        return "<unserialisable>"


def scrub(value: Any, *, max_field_bytes: int | None = None) -> tuple[Any, Counter[str]]:
    """JSON-safe, redacted, sanitised, size-capped copy of `value`, plus the redaction kinds found."""
    st = _ScrubState(max_field_bytes or DEFAULT_MAX_FIELD_BYTES)
    return _scrub_with(value, st), st.kinds


def _iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str):
                yield k
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            yield from _iter_strings(v)


def _new_trace_id() -> str:
    return os.urandom(16).hex()


def _new_span_id() -> str:
    return os.urandom(8).hex()


# --------------------------------------------------------------------------- protocols
class SpanHandle(Protocol):
    @property
    def trace_id(self) -> str | None: ...

    @property
    def span_id(self) -> str | None: ...

    def update(self, *, output: Any = UNSET, metadata: Mapping[str, Any] | None = None,
               level: Level | None = None, status_message: str | None = None,
               model: str | None = None, usage: Mapping[str, int] | None = None) -> None: ...

    def score(self, name: str, value: float | bool | str, comment: str | None = None) -> None: ...


class Tracer(Protocol):
    backend: str
    enabled: bool

    def span(self, name: str, *, input: Any = None, metadata: Mapping[str, Any] | None = None,
             as_type: SpanType = "span", user_id: str | None = None, session_id: str | None = None,
             tags: Sequence[str] | None = None) -> Any: ...

    def score_trace(self, trace_id: str, name: str, value: float | bool | str, *,
                    comment: str | None = None, score_id: str | None = None,
                    metadata: Mapping[str, Any] | None = None) -> bool: ...

    def flush(self, timeout_s: float = 2.0) -> bool: ...

    def shutdown(self, timeout_s: float = 2.0) -> bool: ...

    def stats(self) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- no-op
class _NoopHandle:
    __slots__ = ()
    trace_id = None
    span_id = None

    def update(self, *, output: Any = UNSET, metadata: Mapping[str, Any] | None = None,
               level: str | None = None, status_message: str | None = None,
               model: str | None = None, usage: Mapping[str, int] | None = None) -> None:
        return None

    def score(self, name: str, value: Any, comment: str | None = None) -> None:
        return None


class _NoopCM:
    __slots__ = ()

    def __enter__(self) -> _NoopHandle:
        return _NOOP_HANDLE

    def __exit__(self, et: Any, ev: Any, tb: Any) -> bool:
        return False


_NOOP_HANDLE = _NoopHandle()
_NOOP_CM = _NoopCM()


def _empty_stats() -> dict[str, Any]:
    return {"spans_started": 0, "spans_ended": 0, "dropped": 0, "export_errors": 0, "backend_errors": 0,
            "scrub_errors": 0, "redactions": {}, "truncations": 0, "scores": 0, "last_error": None}


class NoopTracer:
    """Tracing off. One shared handle object; imports nothing."""

    backend = "noop"
    enabled = False

    def span(self, name: str, *, input: Any = None, metadata: Mapping[str, Any] | None = None,
             as_type: str = "span", user_id: str | None = None, session_id: str | None = None,
             tags: Sequence[str] | None = None) -> _NoopCM:
        return _NOOP_CM

    def score_trace(self, trace_id: str, name: str, value: Any, *, comment: str | None = None,
                    score_id: str | None = None, metadata: Mapping[str, Any] | None = None) -> bool:
        return False

    def flush(self, timeout_s: float = 2.0) -> bool:
        return True

    def shutdown(self, timeout_s: float = 2.0) -> bool:
        return True

    def stats(self) -> dict[str, Any]:
        return _empty_stats()


# --------------------------------------------------------------------------- live spans
_CURRENT: contextvars.ContextVar["_Span | None"] = contextvars.ContextVar("team_memory_obs_span", default=None)
_FLUSH_STATE = {"timed_out": False}


def current_trace_id() -> str | None:
    span = _CURRENT.get()
    return span.trace_id if span is not None and not span.ended else None


def flush_timed_out() -> bool:
    """True if the last flush/shutdown of any tracer hit its timeout (collector.entry() then os._exit)."""
    return bool(_FLUSH_STATE["timed_out"])


def _error_text(exc: BaseException) -> str:
    try:
        msg = str(exc)
    except Exception:  # noqa: BLE001
        msg = "<unprintable>"
    st = _ScrubState(DEFAULT_MAX_FIELD_BYTES)
    return f"{type(exc).__name__}: {_clean_str(msg, st)[:300]}"


@dataclass
class _Score:
    trace_id: str
    name: str
    value: Any
    data_type: str
    comment: str | None
    score_id: str
    metadata: dict[str, Any] | None


class _Span:
    """The handle a live span hands to its caller (implements SpanHandle)."""

    __slots__ = ("tracer", "trace_id", "span_id", "parent_id", "name", "as_type", "input", "output",
                 "metadata", "level", "status_message", "user_id", "session_id", "tags", "model", "usage",
                 "start_ns", "end_ns", "self_ns", "kinds", "truncations", "ended", "root", "token",
                 "backend_obj")

    def __init__(self, tracer: "_BaseTracer", name: str, as_type: str) -> None:
        self.tracer = tracer
        self.name = name
        self.as_type = as_type
        self.trace_id: str | None = None
        self.span_id: str | None = None
        self.parent_id: str | None = None
        self.input: Any = None
        self.output: Any = None
        self.metadata: dict[str, Any] = {}
        self.level = "DEFAULT"
        self.status_message: str | None = None
        self.user_id: str | None = None
        self.session_id: str | None = None
        self.tags: list[str] = []
        self.model: str | None = None
        self.usage: dict[str, int] | None = None
        self.start_ns = 0
        self.end_ns: int | None = None
        self.self_ns = 0
        self.kinds: Counter[str] = Counter()
        self.truncations = 0
        self.ended = False
        self.root: _Span = self
        self.token: Any = None
        self.backend_obj: Any = None

    def update(self, *, output: Any = UNSET, metadata: Mapping[str, Any] | None = None,
               level: str | None = None, status_message: str | None = None,
               model: str | None = None, usage: Mapping[str, int] | None = None) -> None:
        self.tracer._update(self, output, metadata, level, status_message, model, usage)

    def score(self, name: str, value: Any, comment: str | None = None) -> None:
        try:
            if self.trace_id:
                self.tracer.score_trace(self.trace_id, name, value, comment=comment)
        except Exception as exc:  # noqa: BLE001
            self.tracer._count("backend_errors", error=exc)


class _SpanCM:
    """The shared safety wrapper: backend failures never reach the caller; caller exceptions propagate."""

    __slots__ = ("_tracer", "_args", "_span")

    def __init__(self, tracer: "_BaseTracer", args: tuple) -> None:
        self._tracer = tracer
        self._args = args
        self._span: _Span | None = None

    def __enter__(self) -> Any:
        t0 = time.perf_counter_ns()
        try:
            span = self._tracer._open(*self._args)
        except Exception as exc:  # noqa: BLE001 - backend failed: caller gets a no-op handle
            self._tracer._count("backend_errors", error=exc)
            return _NOOP_HANDLE
        self._span = span
        span.self_ns += time.perf_counter_ns() - t0
        return span

    def __exit__(self, et: Any, ev: Any, tb: Any) -> bool:
        span = self._span
        if span is not None:
            t0 = time.perf_counter_ns()
            try:
                self._tracer._close(span, et, ev, t0)
            except Exception as exc:  # noqa: BLE001
                self._tracer._count("backend_errors", error=exc)
        return False  # never swallow the caller's exception


def _as_metadata(metadata: Any) -> dict[str, Any]:
    if metadata is None:
        return {}
    if isinstance(metadata, Mapping):
        return dict(metadata)
    return {"metadata": metadata}


class _BaseTracer:
    """Span bookkeeping shared by every enabled backend. Backends implement the `_b_*` hooks."""

    backend = "base"
    enabled = True
    _strict = False

    def __init__(self, *, max_field_bytes: int = DEFAULT_MAX_FIELD_BYTES) -> None:
        self.max_field_bytes = max_field_bytes
        self._lock = threading.Lock()
        self._stats = _empty_stats()
        self._redactions: Counter[str] = Counter()
        self._closed = False
        self._shutdown_result: bool | None = None

    # ---- backend hooks (overridden)
    def _b_start(self, span: _Span, parent: _Span | None) -> None:
        return None

    def _b_update(self, span: _Span, fields: dict[str, Any]) -> None:
        return None

    def _b_end(self, span: _Span, errored: bool) -> None:
        return None

    def _b_score(self, score: _Score) -> None:
        return None

    def _b_flush(self, timeout_s: float) -> bool:
        return True

    def _b_shutdown(self, timeout_s: float) -> bool:
        return self._b_flush(timeout_s)

    # ---- bookkeeping
    def _count(self, key: str, n: int = 1, error: BaseException | str | None = None) -> None:
        with self._lock:
            self._stats[key] = self._stats.get(key, 0) + n
            if error is not None:
                self._stats["last_error"] = error if isinstance(error, str) else _error_text(error)

    def _absorb(self, span: _Span | None, st: _ScrubState) -> None:
        if span is not None:
            if st.kinds:
                span.kinds.update(st.kinds)
            span.truncations += st.truncations
        if st.kinds or st.truncations or st.errors:
            with self._lock:
                self._redactions.update(st.kinds)
                self._stats["truncations"] += st.truncations
                self._stats["scrub_errors"] += st.errors

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
            out["redactions"] = dict(self._redactions)
        return out

    # ---- span lifecycle
    def span(self, name: str, *, input: Any = None, metadata: Mapping[str, Any] | None = None,
             as_type: str = "span", user_id: str | None = None, session_id: str | None = None,
             tags: Sequence[str] | None = None) -> Any:
        if self._strict:
            if name not in SPAN_NAMES:
                raise ValueError(f"unknown span name {name!r} (add it to observability.SPAN_NAMES)")
            if as_type not in SPAN_TYPES:
                raise ValueError(f"unknown span type {as_type!r}")
        if self._closed:
            return _NOOP_CM
        return _SpanCM(self, (name, input, metadata, as_type, user_id, session_id, tags))

    def _open(self, name: str, input: Any, metadata: Any, as_type: str, user_id: Any, session_id: Any,
              tags: Any) -> _Span:
        if as_type not in SPAN_TYPES:
            self._count("backend_errors", error=f"unknown span type {str(as_type)[:40]!r}; using 'span'")
            as_type = "span"
        if name not in SPAN_NAMES:
            self._count("backend_errors", error=f"unknown span name {str(name)[:80]!r}")
        parent = _CURRENT.get()
        if parent is not None and (parent.tracer is not self or parent.ended):
            parent = None
        st = _ScrubState(self.max_field_bytes)
        span = _Span(self, _clean_str(str(name), st), as_type)
        if input is not None:
            span.input = _scrub_with(input, st)
        if metadata:
            span.metadata = _scrub_with(_as_metadata(metadata), st)
        if parent is None:
            span.trace_id = _new_trace_id()
            if user_id is not None:
                span.user_id = _clean_str(str(user_id), st)
            if session_id is not None:
                span.session_id = _clean_str(str(session_id), st)
            if tags:
                span.tags = [_clean_str(str(t), st) for t in (tags if not isinstance(tags, str) else [tags])]
        else:
            span.trace_id = parent.trace_id
            span.parent_id = parent.span_id
            span.root = parent.root
        span.span_id = _new_span_id()
        span.start_ns = time.time_ns()
        self._absorb(span, st)
        self._b_start(span, parent)
        span.token = _CURRENT.set(span)
        self._count("spans_started")
        return span

    def _update(self, span: _Span, output: Any, metadata: Any, level: Any, status_message: Any,
                model: Any, usage: Any) -> None:
        t0 = time.perf_counter_ns()
        try:
            if span.ended:
                return
            st = _ScrubState(self.max_field_bytes)
            fields: dict[str, Any] = {}
            if output is not UNSET:
                span.output = fields["output"] = _scrub_with(output, st)
            if metadata:
                m = _scrub_with(_as_metadata(metadata), st)
                if isinstance(m, dict):
                    span.metadata.update(m)
                    fields["metadata"] = m
            if level is not None:
                span.level = fields["level"] = level if level in LEVELS else "DEFAULT"
            if status_message is not None:
                span.status_message = fields["status_message"] = _clean_str(str(status_message), st)[:1000]
            if span.as_type == "generation":
                if model is not None:
                    span.model = fields["model"] = _clean_str(str(model), st)[:200]
                if usage:
                    span.usage = fields["usage"] = {
                        _clean_str(str(k), st): int(v) for k, v in dict(usage).items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    }
            self._absorb(span, st)
            self._b_update(span, fields)
        except Exception as exc:  # noqa: BLE001
            self._count("backend_errors", error=exc)
        finally:
            span.self_ns += time.perf_counter_ns() - t0

    def _cap_observation(self, span: _Span) -> None:
        try:
            size = len(json.dumps({"input": span.input, "output": span.output, "metadata": span.metadata},
                                  ensure_ascii=False))
        except (TypeError, ValueError):
            size = MAX_OBSERVATION_BYTES + 1
        if size <= MAX_OBSERVATION_BYTES:
            return
        for attr in ("input", "output"):
            value = getattr(span, attr)
            if value is None:
                continue
            try:
                text = json.dumps(value, ensure_ascii=False)
            except (TypeError, ValueError):
                text = "<unserialisable>"
            preview, _ = _truncate_utf8(text, PREVIEW_BYTES)
            if preview.endswith("bytes]") and "…[truncated" in preview:
                preview = preview[: preview.rfind("…[truncated")]
            setattr(span, attr, {"_truncated": True, "preview": preview})
        span.truncations += 1
        self._count("truncations")

    def _close(self, span: _Span, et: Any, ev: Any, t0: int) -> None:
        try:
            if et is not None:
                st = _ScrubState(self.max_field_bytes)
                try:
                    msg = str(ev)
                except Exception:  # noqa: BLE001
                    msg = "<unprintable>"
                span.level = "ERROR"
                span.status_message = f"{getattr(et, '__name__', 'Exception')}: {_clean_str(msg, st)[:1000]}"
                self._absorb(span, st)
            span.end_ns = time.time_ns()
            if span.kinds:
                span.metadata["obs.redactions"] = dict(span.kinds)
            self._cap_observation(span)
        finally:
            span.ended = True
            try:
                _CURRENT.reset(span.token)
            except (ValueError, RuntimeError):  # closed in another context: restore the parent
                parent = span.root if span.root is not span else None
                _CURRENT.set(parent if parent is not None and not parent.ended else None)
        self._count("spans_ended")
        span.self_ns += time.perf_counter_ns() - t0
        self._b_end(span, et is not None)

    # ---- scores / flush / shutdown
    def score_trace(self, trace_id: str, name: str, value: Any, *, comment: str | None = None,
                    score_id: str | None = None, metadata: Mapping[str, Any] | None = None) -> bool:
        if self._closed:
            return False
        try:
            if not isinstance(trace_id, str) or not _TRACE_ID_RE.match(trace_id):
                return False
            st = _ScrubState(self.max_field_bytes)
            if isinstance(value, bool):
                data_type = "BOOLEAN"
            elif isinstance(value, (int, float)):
                if not math.isfinite(value):
                    return False
                data_type, value = "NUMERIC", float(value)
            elif isinstance(value, str):
                data_type, value = "CATEGORICAL", _clean_str(value, st)[:500]
            else:
                return False
            score = _Score(
                trace_id=trace_id, name=_clean_str(str(name), st)[:200], value=value, data_type=data_type,
                comment=_clean_str(str(comment), st) if comment is not None else None,
                score_id=_clean_str(str(score_id), st)[:200] if score_id else os.urandom(16).hex(),
                metadata=_scrub_with(_as_metadata(metadata), st) if metadata else None,
            )
            self._absorb(None, st)
            self._b_score(score)
            self._count("scores")
            return True
        except Exception as exc:  # noqa: BLE001
            self._count("backend_errors", error=exc)
            return False

    def flush(self, timeout_s: float = 2.0) -> bool:
        if self._closed:
            return self._shutdown_result is not False
        try:
            return bool(self._b_flush(timeout_s))
        except Exception as exc:  # noqa: BLE001
            self._count("backend_errors", error=exc)
            return False

    def shutdown(self, timeout_s: float = 2.0) -> bool:
        if self._closed:
            return bool(self._shutdown_result)
        self._closed = True
        try:
            ok = bool(self._b_shutdown(timeout_s))
        except Exception as exc:  # noqa: BLE001
            self._count("backend_errors", error=exc)
            ok = False
        self._shutdown_result = ok
        return ok


# --------------------------------------------------------------------------- recording
@dataclass
class RecordedSpan:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    as_type: str
    input: Any = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    level: str = "DEFAULT"
    status_message: str | None = None
    user_id: str | None = None
    session_id: str | None = None
    tags: list[str] = field(default_factory=list)
    model: str | None = None
    usage: dict[str, int] | None = None
    start_ns: int = 0
    end_ns: int | None = None
    duration_ms: float | None = None
    self_time_ns: int = 0


@dataclass
class RecordedScore:
    trace_id: str
    name: str
    value: Any
    data_type: str
    comment: str | None
    score_id: str
    metadata: dict[str, Any] | None


class _InjectedFault(RuntimeError):
    pass


class RecordingTracer(_BaseTracer):
    """In-memory tracer for tests and evals. Thread-safe. Stores the *scrubbed* values.

    `fail` injects a fault into one backend hook so the shared safety wrapper is what gets tested.
    Unknown span names / types raise ValueError (catches instrumentation mistakes in tests).
    """

    backend = "recording"
    _strict = True

    def __init__(self, fail: Literal[None, "enter", "update", "exit", "score", "flush"] = None,
                 flush_delay_s: float = 0.0, *, max_field_bytes: int = DEFAULT_MAX_FIELD_BYTES) -> None:
        super().__init__(max_field_bytes=max_field_bytes)
        if fail not in (None, "enter", "update", "exit", "score", "flush"):
            raise ValueError(f"unknown fault {fail!r}")
        self.fail = fail
        self.flush_delay_s = flush_delay_s
        self.faults_injected = 0
        self.spans: list[RecordedSpan] = []
        self.scores: list[RecordedScore] = []
        self._by_id: dict[str, RecordedSpan] = {}

    def _fault(self, point: str) -> None:
        if self.fail == point:
            with self._lock:
                self.faults_injected += 1
            raise _InjectedFault(f"injected {point} fault")

    def _b_start(self, span: _Span, parent: _Span | None) -> None:
        self._fault("enter")
        rec = RecordedSpan(trace_id=span.trace_id or "", span_id=span.span_id or "", parent_id=span.parent_id,
                           name=span.name, as_type=span.as_type, input=span.input, metadata=dict(span.metadata),
                           user_id=span.user_id, session_id=span.session_id, tags=list(span.tags),
                           start_ns=span.start_ns)
        with self._lock:
            self.spans.append(rec)
            self._by_id[rec.span_id] = rec

    def _b_update(self, span: _Span, fields: dict[str, Any]) -> None:
        self._fault("update")

    def _b_end(self, span: _Span, errored: bool) -> None:
        self._fault("exit")
        with self._lock:
            rec = self._by_id.get(span.span_id or "")
        if rec is None:
            return
        rec.input = span.input
        rec.output = span.output
        rec.metadata = dict(span.metadata)
        rec.level = span.level
        rec.status_message = span.status_message
        rec.model = span.model
        rec.usage = dict(span.usage) if span.usage is not None else None
        rec.self_time_ns = span.self_ns
        rec.duration_ms = ((span.end_ns or span.start_ns) - span.start_ns) / 1e6
        rec.end_ns = span.end_ns

    def _b_score(self, score: _Score) -> None:
        self._fault("score")
        with self._lock:
            self.scores.append(RecordedScore(score.trace_id, score.name, score.value, score.data_type,
                                             score.comment, score.score_id, score.metadata))

    def _b_flush(self, timeout_s: float) -> bool:
        self._fault("flush")
        if self.flush_delay_s > 0:
            time.sleep(min(self.flush_delay_s, max(timeout_s, 0.0)))
            if self.flush_delay_s > timeout_s:
                _FLUSH_STATE["timed_out"] = True
                return False
        _FLUSH_STATE["timed_out"] = False
        return True

    # ---- helpers for tests and evals
    def roots(self, name: str | None = None) -> list[RecordedSpan]:
        with self._lock:
            return [s for s in self.spans if s.parent_id is None and (name is None or s.name == name)]

    def children(self, span: RecordedSpan) -> list[RecordedSpan]:
        with self._lock:
            return [s for s in self.spans if s.parent_id == span.span_id and s.trace_id == span.trace_id]

    def descendants(self, span: RecordedSpan) -> list[RecordedSpan]:
        out, todo = [], [span]
        while todo:
            kids = self.children(todo.pop())
            out.extend(kids)
            todo.extend(kids)
        return out

    def trace(self, trace_id: str) -> list[RecordedSpan]:
        with self._lock:
            return [s for s in self.spans if s.trace_id == trace_id]

    def payload_strings(self) -> list[str]:
        """Every string in every recorded field (dict keys included), spans and scores."""
        out: list[str] = []
        with self._lock:
            spans, scores = list(self.spans), list(self.scores)
        for s in spans:
            for value in (s.name, s.as_type, s.input, s.output, s.metadata, s.level, s.status_message,
                          s.user_id, s.session_id, s.tags, s.model, s.usage):
                out.extend(_iter_strings(value))
        for sc in scores:
            for value in (sc.name, sc.value, sc.comment, sc.score_id, sc.metadata, sc.trace_id):
                out.extend(_iter_strings(value))
        return out

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()
            self.scores.clear()
            self._by_id.clear()


# --------------------------------------------------------------------------- tiny HTTP client (LightTracer)
_WS2: dict[str, Any] = {}


_WS2_LOCK = threading.Lock()


def _ws2_setup() -> bool:
    """Load ctypes + WSAIoctl once (Windows only). Returns False if unavailable."""
    with _WS2_LOCK:
        if "ioctl" not in _WS2:
            try:
                import ctypes

                class _RtoParams(ctypes.Structure):
                    _fields_ = [("Rtt", ctypes.c_ushort), ("MaxSynRetransmissions", ctypes.c_ubyte)]

                _WS2["ctypes"] = ctypes
                _WS2["params"] = _RtoParams
                _WS2["ioctl"] = ctypes.WinDLL("ws2_32").WSAIoctl
            except Exception:  # noqa: BLE001
                _WS2["ioctl"] = None
        return _WS2["ioctl"] is not None


def _prewarm_network() -> None:
    """Import what a LightTracer flush needs (socket; ctypes on Windows) on a daemon thread, while the hook
    does its store work (SQLite I/O releases the GIL), so the flush does not pay ~7 ms of imports."""
    try:
        import socket  # noqa: F401

        if sys.platform == "win32":
            _ws2_setup()
    except Exception:  # noqa: BLE001 - best effort
        pass


def _no_syn_retries(sock: Any) -> None:
    """Windows retries a refused SYN for ~2 s; inside a 250 ms hook budget a retry is useless.

    SIO_TCP_INITIAL_RTO with MaxSynRetransmissions = TCP_INITIAL_RTO_NO_SYN_RETRANSMISSIONS makes a refused
    connection fail at once. Best effort: any failure leaves the socket unchanged.
    """
    if sys.platform != "win32":
        return
    try:
        if not _ws2_setup():
            return
        ctypes = _WS2["ctypes"]
        params = _WS2["params"](0xFFFF, 0xFE)
        returned = ctypes.c_ulong(0)
        _WS2["ioctl"](ctypes.c_size_t(sock.fileno()), ctypes.c_ulong(0x98000011), ctypes.byref(params),
                      ctypes.sizeof(params), None, 0, ctypes.byref(returned), None, None)
    except Exception:  # noqa: BLE001
        _WS2.setdefault("ioctl", None)


def _split_url(url: str) -> tuple[str, str, int, str]:
    scheme, sep, rest = url.partition("://")
    if not sep:
        raise ValueError("base URL needs a scheme (http:// or https://)")
    scheme = scheme.lower()
    netloc, slash, path = rest.partition("/")
    netloc = netloc.rpartition("@")[2]
    if netloc.startswith("["):
        host, _, port_s = netloc[1:].partition("]")
        port_s = port_s.lstrip(":")
    else:
        host, _, port_s = netloc.partition(":")
    port = int(port_s) if port_s else (443 if scheme == "https" else 80)
    return scheme, host, port, "/" + path if path else ""


def _http_send(method: str, url: str, body: bytes, headers: Mapping[str, str], deadline: float) -> int:
    """One HTTP/1.1 request over a plain socket; returns the status code. Raises on network errors.

    Used by LightTracer only: `http.client`/`urllib.request` cost ~27-40 ms to import (they pull in
    `email` and `ssl`), most of the collector hook's tracing budget. `ssl` is imported only for https.
    """
    import socket

    scheme, host, port, path = _split_url(url)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("flush deadline passed")
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host):
        # an IPv4 literal (the usual 127.0.0.1): skip getaddrinfo, whose str host pulls in the idna codec
        infos = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (host, port))]
    else:
        infos = socket.getaddrinfo(host.encode("idna"), port, type=socket.SOCK_STREAM)
    last: Exception | None = None
    sock = None
    for family, socktype, proto, _canon, addr in infos:
        s = socket.socket(family, socktype, proto)
        _no_syn_retries(s)
        s.settimeout(max(deadline - time.monotonic(), 0.001))
        try:
            s.connect(addr)
            sock = s
            break
        except OSError as exc:
            last = exc
            s.close()
    if sock is None:
        raise last or ConnectionError("no address")
    try:
        if scheme == "https":
            import ssl

            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        lines = [f"{method} {path} HTTP/1.1", f"Host: {host}:{port}", f"Content-Length: {len(body)}",
                 "Connection: close", "User-Agent: team-memory-light-tracer"]
        lines += [f"{k}: {v}" for k, v in headers.items()]
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
        buf = b""
        while b"\r\n" not in buf:
            sock.settimeout(max(deadline - time.monotonic(), 0.001))
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
            if len(buf) > 65536:
                break
        status_line = buf.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        parts = status_line.split()
        if len(parts) < 2 or not parts[1].isdigit():
            raise ConnectionError(f"no HTTP status line from server ({status_line[:60]!r})")
        return int(parts[1])
    finally:
        try:
            sock.close()
        except OSError:
            pass


# --------------------------------------------------------------------------- failure log
def default_failure_log() -> Path:
    return Path.home() / ".team_memory" / "obs_failures.jsonl"


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    s = value.strip()
    if s[-1:] in ("Z", "z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        m = re.match(r"^(.*T\d{2}:\d{2}:\d{2})\.(\d+)(.*)$", s)  # >6 fractional digits
        if not m:
            return None
        try:
            dt = datetime.fromisoformat(f"{m.group(1)}.{m.group(2)[:6]}{m.group(3)}")
        except ValueError:
            return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _append_failure_line(path: Path, entry: dict[str, Any], retention_days: int) -> None:
    """Append one line; prune lines older than the retention; cap the file at 1 MB. Never raises."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        kept: list[str] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ts = _parse_iso(json.loads(line).get("ts"))
                except (ValueError, AttributeError):
                    continue
                if ts is not None and ts >= cutoff:
                    kept.append(line)
        kept.append(json.dumps(entry, ensure_ascii=False))
        total = sum(len(x.encode("utf-8")) + 1 for x in kept)
        while len(kept) > 1 and total > FAILURE_LOG_MAX_BYTES:
            total -= len(kept.pop(0).encode("utf-8")) + 1
        path.write_bytes(("\n".join(kept) + "\n").encode("utf-8"))  # no CRLF translation: the cap is exact
    except Exception:  # noqa: BLE001 - the failure log is best effort
        pass


def _count_recent_failures(path: Path, hours: int = 24) -> int:
    try:
        if not path.exists():
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        n = 0
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ts = _parse_iso(json.loads(line).get("ts"))
            except (ValueError, AttributeError):
                continue
            if ts is not None and ts >= cutoff:
                n += 1
        return n
    except Exception:  # noqa: BLE001
        return 0


# --------------------------------------------------------------------------- LightTracer
def _attr(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, (list, tuple)):
        return {"key": key, "value": {"arrayValue": {"values": [{"stringValue": str(v)} for v in value]}}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _otel_value(value: Any) -> str:
    """langfuse SDK `_serialize`: strings as-is, everything else JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _otel_metadata_value(value: Any) -> str:
    """langfuse SDK v5 `_serialize_metadata_value`: every value JSON-encoded, strings included."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class LightTracer(_BaseTracer):
    """Stdlib-only tracer for short-lived processes (the collector hook).

    Buffers scrubbed spans (max 500 observations / 2 MB, beyond that `dropped`). `flush()` sends ONE
    OTLP/HTTP JSON POST to `{base}/api/public/otel/v1/traces` (header x-langfuse-ingestion-version: 4,
    Basic auth) plus one `POST /api/public/scores` per buffered score, on a daemon thread joined with
    the flush timeout. No retries. Attribute names are those of the langfuse v5.3.0 SDK.
    """

    backend = "light"

    def __init__(self, *, public_key: str, secret_key: str, base_url: str = DEFAULT_BASE_URL,
                 environment: str = DEFAULT_ENVIRONMENT, flush_timeout_ms: int = DEFAULT_FLUSH_TIMEOUT_MS,
                 max_field_bytes: int = DEFAULT_MAX_FIELD_BYTES, retention_days: int = DEFAULT_RETENTION_DAYS,
                 failure_log: Path | str | None = None, mode: str = "short",
                 max_observations: int = LIGHT_MAX_OBSERVATIONS,
                 max_buffer_bytes: int = LIGHT_MAX_BUFFER_BYTES) -> None:
        super().__init__(max_field_bytes=max_field_bytes)
        self.base_url = normalize_base_url(base_url)
        self.environment = environment
        self.flush_timeout_s = flush_timeout_ms / 1000.0
        self.retention_days = retention_days
        self.failure_log = Path(failure_log) if failure_log is not None else default_failure_log()
        self.mode = mode
        self._max_obs = max_observations
        self._max_bytes = max_buffer_bytes
        self._public_key = public_key
        self._auth = _basic_auth(public_key, secret_key)
        self._buffer: list[dict[str, Any]] = []
        self._buffer_bytes = 0
        self._scores: list[dict[str, Any]] = []
        if "socket" not in sys.modules or (sys.platform == "win32" and "ioctl" not in _WS2):
            try:
                threading.Thread(target=_prewarm_network, name="team-memory-obs-prewarm", daemon=True).start()
            except RuntimeError:  # interpreter shutting down
                pass

    def _otlp_span(self, span: _Span) -> dict[str, Any]:
        root = span.root
        attrs = [_attr("langfuse.observation.type", span.as_type), _attr("langfuse.environment", self.environment)]
        attrs.append(_attr("langfuse.release", __version__))
        if span.input is not None:
            attrs.append(_attr("langfuse.observation.input", _otel_value(span.input)))
        if span.output is not None:
            attrs.append(_attr("langfuse.observation.output", _otel_value(span.output)))
        for k, v in span.metadata.items():
            if v is not None:
                attrs.append(_attr(f"langfuse.observation.metadata.{k}", _otel_metadata_value(v)))
        if span.level != "DEFAULT":
            attrs.append(_attr("langfuse.observation.level", span.level))
        if span.status_message:
            attrs.append(_attr("langfuse.observation.status_message", span.status_message))
        if span.as_type == "generation":
            if span.model:
                attrs.append(_attr("langfuse.observation.model.name", span.model))
            if span.usage:
                attrs.append(_attr("langfuse.observation.usage_details", json.dumps(span.usage)))
        if root.user_id:
            attrs.append(_attr("user.id", root.user_id))
        if root.session_id:
            attrs.append(_attr("session.id", root.session_id))
        if root.tags:
            attrs.append(_attr("langfuse.trace.tags", list(root.tags)))
        if span is root:
            attrs.append(_attr("langfuse.trace.name", span.name))
        out: dict[str, Any] = {
            "traceId": span.trace_id, "spanId": span.span_id, "name": span.name, "kind": 1,
            "startTimeUnixNano": str(span.start_ns), "endTimeUnixNano": str(span.end_ns or span.start_ns),
            "attributes": attrs,
        }
        if span.parent_id:
            out["parentSpanId"] = span.parent_id
        if span.level == "ERROR":
            out["status"] = {"code": 2, "message": span.status_message or ""}
        return out

    def _b_end(self, span: _Span, errored: bool) -> None:
        item = self._otlp_span(span)
        size = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        with self._lock:
            if len(self._buffer) >= self._max_obs or self._buffer_bytes + size > self._max_bytes:
                self._stats["dropped"] += 1
                return
            self._buffer.append(item)
            self._buffer_bytes += size

    def _b_score(self, score: _Score) -> None:
        body = {"id": score.score_id, "traceId": score.trace_id, "name": score.name,
                "value": (1.0 if score.value else 0.0) if score.data_type == "BOOLEAN" else score.value,
                "dataType": score.data_type, "environment": self.environment}
        if score.comment is not None:
            body["comment"] = score.comment
        if score.metadata:
            body["metadata"] = score.metadata
        with self._lock:
            if len(self._scores) >= self._max_obs:
                self._stats["dropped"] += 1
                return
            self._scores.append(body)

    def _otlp_body(self, spans: list[dict[str, Any]]) -> bytes:
        resource = {"attributes": [_attr("service.name", "team-memory"),
                                   _attr("langfuse.environment", self.environment),
                                   _attr("langfuse.release", __version__)]}
        scope = {"name": OTEL_SCOPE_NAME, "version": OTEL_SCOPE_VERSION,
                 "attributes": [_attr("public_key", self._public_key)]}
        return json.dumps({"resourceSpans": [{"resource": resource, "scopeSpans": [{"scope": scope, "spans": spans}]}]},
                          ensure_ascii=False).encode("utf-8")

    def _log_failure(self, dropped: int, reason: str) -> None:
        st = _ScrubState(1024)
        _append_failure_line(self.failure_log, {
            "ts": datetime.now(timezone.utc).replace(microsecond=0).isoformat(), "pid": os.getpid(),
            "mode": self.mode, "dropped": dropped, "reason": _clean_str(reason, st)[:300],
        }, self.retention_days)

    def _b_flush(self, timeout_s: float) -> bool:
        with self._lock:
            spans, self._buffer, self._buffer_bytes = self._buffer, [], 0
            scores, self._scores = self._scores, []
        if not spans and not scores:
            _FLUSH_STATE["timed_out"] = False
            return True
        timeout_s = max(float(timeout_s), 0.0)
        deadline = time.monotonic() + timeout_s
        headers = {"Authorization": self._auth, "Content-Type": "application/json",
                   INGESTION_VERSION_HEADER[0]: INGESTION_VERSION_HEADER[1]}
        result: dict[str, Any] = {"errors": [], "lost": 0, "timeout": False}
        body = self._otlp_body(spans) if spans else b""

        def work() -> None:
            if spans:
                try:
                    status = _http_send("POST", self.base_url + "/api/public/otel/v1/traces", body, headers, deadline)
                    if not 200 <= status < 300:
                        result["errors"].append(f"OTLP export: HTTP {status}")
                        result["lost"] += len(spans)
                except TimeoutError:
                    # the socket deadline equals the join timeout: whichever fires first, it is a timeout
                    result["timeout"] = True
                    return
                except Exception as exc:  # noqa: BLE001
                    result["errors"].append(f"OTLP export: {_error_text(exc)}")
                    result["lost"] += len(spans)
            for sc in scores:
                try:
                    status = _http_send("POST", self.base_url + "/api/public/scores",
                                        json.dumps(sc, ensure_ascii=False).encode("utf-8"),
                                        {k: v for k, v in headers.items() if not k.startswith("x-langfuse")},
                                        deadline)
                    if not 200 <= status < 300:
                        result["errors"].append(f"score export: HTTP {status}")
                        result["lost"] += 1
                except TimeoutError:
                    result["timeout"] = True
                    return
                except Exception as exc:  # noqa: BLE001
                    result["errors"].append(f"score export: {_error_text(exc)}")
                    result["lost"] += 1

        worker = threading.Thread(target=work, name="team-memory-obs-flush", daemon=True)
        worker.start()
        worker.join(timeout_s)
        if worker.is_alive() or result["timeout"]:
            _FLUSH_STATE["timed_out"] = True
            n = len(spans) + len(scores)
            self._count("dropped", n)
            self._count("export_errors", error=f"flush timed out after {int(timeout_s * 1000)} ms")
            self._log_failure(n, f"timeout after {int(timeout_s * 1000)} ms")
            return False
        _FLUSH_STATE["timed_out"] = False
        if result["errors"]:
            self._count("export_errors", len(result["errors"]), error=result["errors"][0])
            self._count("dropped", result["lost"])
            self._log_failure(result["lost"], "; ".join(result["errors"])[:300])
            return False
        return True

    def _b_shutdown(self, timeout_s: float) -> bool:
        return self._b_flush(timeout_s)


# --------------------------------------------------------------------------- LangfuseTracer
_LOG_TRACERS: list[Any] = []
_LOG_HANDLER: Any = None


def _install_log_handlers(tracer: "LangfuseTracer") -> None:
    """Count SDK / OTel warnings as export errors; stderr only, once per reason; never stdout."""
    import logging
    import weakref

    global _LOG_HANDLER
    _LOG_TRACERS.append(weakref.ref(tracer))
    if _LOG_HANDLER is not None:
        return

    class _CountingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                msg = _error_text(RuntimeError(record.getMessage()))
            except Exception:  # noqa: BLE001
                msg = "unformattable log record"
            for ref in list(_LOG_TRACERS):
                t = ref()
                if t is not None and not t._closed:
                    t._count("export_errors", error=f"{record.name}: {msg}")
            _warn_once(f"log:{record.name}", f"team-memory: tracing problem reported by {record.name} "
                                             f"(see `team-memory obs-status`): {msg}")

    handler = _CountingHandler(level=logging.WARNING)
    for name in ("langfuse", "opentelemetry"):
        lg = logging.getLogger(name)
        lg.addHandler(handler)
        lg.propagate = False
        if lg.level == logging.NOTSET or lg.level < logging.WARNING:
            lg.setLevel(logging.WARNING)
    _LOG_HANDLER = handler


def _run_bounded(fn: Callable[[], Any], timeout_s: float, name: str) -> bool:
    """Run fn on a daemon thread; True if it finished (without raising) within timeout_s."""
    outcome: dict[str, Any] = {"ok": False}

    def work() -> None:
        try:
            fn()
            outcome["ok"] = True
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = threading.Thread(target=work, name=name, daemon=True)
    worker.start()
    worker.join(max(float(timeout_s), 0.0))
    if worker.is_alive():
        _FLUSH_STATE["timed_out"] = True
        return False
    _FLUSH_STATE["timed_out"] = False
    if "error" in outcome:
        raise outcome["error"]
    return bool(outcome["ok"])


class LangfuseTracer(_BaseTracer):
    """Langfuse SDK v5 tracer for long-lived processes (MCP server, CLI).

    SDK surface used (confirmed against the installed langfuse 5.3.0 source):
      * ``Langfuse(public_key=, secret_key=, base_url=, timeout=, environment=, release=, tracer_provider=)``
        -- a *private* OpenTelemetry TracerProvider, so the SDK never becomes the global provider and the
        MCP SDK's own OTel spans are never exported (they carry unscrubbed strings);
      * ``client.start_as_current_observation(name=, as_type=)`` -> context manager yielding an observation
        with ``.trace_id``, ``.id`` and ``.update(input=, output=, metadata=, level=, status_message=,
        model=, usage_details=)``;
      * ``langfuse.propagate_attributes(user_id=, session_id=, tags=)`` -> context manager (root spans only);
      * ``client.create_score(name=, value=, trace_id=, score_id=, data_type=, comment=, metadata=)``;
      * ``client.flush()``, ``client.shutdown()`` (run on a daemon thread, bounded by a timeout).
    Root spans start under an empty OTel context, so a trace never joins a foreign (e.g. client-propagated)
    trace. All payload is sent with one ``update`` right before the span ends (after size capping); the SDK
    context manager is exited without the exception, so OTel never records an unscrubbed exception text.
    ``as_type="event"`` is sent as a span (the context-manager API has no event type).
    """

    backend = "langfuse"

    def __init__(self, client: Any = None, *, public_key: str = "", secret_key: str = "",
                 base_url: str = DEFAULT_BASE_URL, environment: str = DEFAULT_ENVIRONMENT, timeout_s: int = 5,
                 max_field_bytes: int = DEFAULT_MAX_FIELD_BYTES, propagate: Callable[..., Any] | None = None) -> None:
        super().__init__(max_field_bytes=max_field_bytes)
        self.base_url = normalize_base_url(base_url)
        self.environment = environment
        if client is None:
            from langfuse import Langfuse, propagate_attributes
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider

            provider = TracerProvider(resource=Resource.create(
                {"langfuse.environment": environment, "langfuse.release": __version__}))
            client = Langfuse(public_key=public_key, secret_key=secret_key, base_url=self.base_url,
                              timeout=int(timeout_s), environment=environment, release=__version__,
                              tracer_provider=provider)
            propagate = propagate or propagate_attributes
        if propagate is None:
            propagate = getattr(client, "propagate_attributes", None)
        if propagate is None:
            from langfuse import propagate_attributes as propagate  # type: ignore[no-redef]
        self._client = client
        self._propagate = propagate
        try:
            from opentelemetry import context as otel_context

            self._otel_context: Any = otel_context
        except ImportError:  # pragma: no cover - opentelemetry ships with the SDK
            self._otel_context = None
        _install_log_handlers(self)

    def _b_start(self, span: _Span, parent: _Span | None) -> None:
        token = None
        if parent is None and self._otel_context is not None:
            token = self._otel_context.attach(self._otel_context.Context())
        cm = prop = None
        entered = False
        try:
            sdk_type = "span" if span.as_type == "event" else span.as_type
            cm = self._client.start_as_current_observation(name=span.name, as_type=sdk_type)
            obs = cm.__enter__()
            entered = True
            if parent is None and (span.user_id or span.session_id or span.tags):
                p = self._propagate(user_id=span.user_id, session_id=span.session_id,
                                    tags=list(span.tags) or None)
                p.__enter__()
                prop = p
        except BaseException:
            if entered:
                try:
                    cm.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass
            if token is not None:
                self._otel_context.detach(token)
            raise
        span.backend_obj = (cm, obs, prop, token)
        tid, sid = getattr(obs, "trace_id", None), getattr(obs, "id", None)
        if isinstance(tid, str) and _TRACE_ID_RE.match(tid):
            span.trace_id = tid
        if isinstance(sid, str) and re.fullmatch(r"[0-9a-f]{16}", sid):
            span.span_id = sid

    def _b_end(self, span: _Span, errored: bool) -> None:
        cm, obs, prop, token = span.backend_obj
        try:
            kwargs: dict[str, Any] = {"input": span.input, "output": span.output,
                                      "metadata": span.metadata or None}
            if span.level != "DEFAULT":
                kwargs["level"] = span.level
            if span.status_message:
                kwargs["status_message"] = span.status_message
            if span.as_type == "generation":
                kwargs["model"] = span.model
                kwargs["usage_details"] = span.usage
            obs.update(**{k: v for k, v in kwargs.items() if v is not None})
        finally:
            try:
                if prop is not None:
                    prop.__exit__(None, None, None)
            finally:
                try:
                    cm.__exit__(None, None, None)
                finally:
                    if token is not None:
                        try:
                            self._otel_context.detach(token)
                        except Exception:  # noqa: BLE001
                            pass

    def _b_score(self, score: _Score) -> None:
        kwargs: dict[str, Any] = {"name": score.name, "value": score.value, "trace_id": score.trace_id,
                                  "score_id": score.score_id, "data_type": score.data_type}
        if score.comment is not None:
            kwargs["comment"] = score.comment
        if score.metadata:
            kwargs["metadata"] = score.metadata
        self._client.create_score(**kwargs)

    def _b_flush(self, timeout_s: float) -> bool:
        return _run_bounded(self._client.flush, timeout_s, "team-memory-obs-flush")

    def _b_shutdown(self, timeout_s: float) -> bool:
        return _run_bounded(self._client.shutdown, timeout_s, "team-memory-obs-shutdown")


# --------------------------------------------------------------------------- selection + singleton (§10.4)
def select_tracer(env: Mapping[str, str], mode: Literal["long", "short"] = "long") -> tuple[Any, str]:
    """(tracer, reason) for this environment. Never raises; a bad config falls back to NoopTracer.

    Nothing is imported unless tracing is fully configured: `mode="short"` (collector hook) gives the
    stdlib LightTracer, `mode="long"` the langfuse SDK tracer.
    """
    try:
        settings, reason, _configured = _read_settings(env)
    except Exception as exc:  # noqa: BLE001
        return NoopTracer(), f"invalid config: {_error_text(exc)}"
    if settings is None:
        if reason.startswith(("incomplete", "invalid")):
            _warn_once(reason, f"team-memory: tracing disabled ({reason})")
        return NoopTracer(), reason
    if mode == "short":
        try:
            return LightTracer(public_key=settings.public_key, secret_key=settings.secret_key,
                               base_url=settings.base_url, environment=settings.environment,
                               flush_timeout_ms=settings.flush_timeout_ms, max_field_bytes=settings.max_field_bytes,
                               retention_days=settings.retention_days), "configured"
        except Exception as exc:  # noqa: BLE001
            _warn_once("light-init", f"team-memory: tracer failed to start; tracing disabled ({_error_text(exc)})")
            return NoopTracer(), "light tracer init failed"
    try:
        import langfuse  # noqa: F401
    except ImportError:
        _warn_once("langfuse-missing", "team-memory: LANGFUSE_* is set but the 'langfuse' package is missing; "
                                       "tracing disabled (pip install -e .[obs])")
        return NoopTracer(), "langfuse package not installed"
    try:
        return LangfuseTracer(public_key=settings.public_key, secret_key=settings.secret_key,
                              base_url=settings.base_url, environment=settings.environment,
                              max_field_bytes=settings.max_field_bytes), "configured"
    except Exception as exc:  # noqa: BLE001
        _warn_once("langfuse-init", f"team-memory: Langfuse client failed to start; tracing disabled "
                                    f"({_error_text(exc)})")
        return NoopTracer(), "langfuse init failed"


_SINGLETON: dict[str, Any] = {"tracer": None, "reason": None}
_SINGLETON_LOCK = threading.Lock()


def get_tracer(mode: Literal["long", "short"] = "long") -> Any:
    """The process tracer, selected from the environment on the first call (later calls ignore `mode`)."""
    tracer = _SINGLETON["tracer"]
    if tracer is not None:
        return tracer
    with _SINGLETON_LOCK:
        if _SINGLETON["tracer"] is None:
            tracer, reason = select_tracer(os.environ, mode)
            _SINGLETON["tracer"], _SINGLETON["reason"] = tracer, reason
        return _SINGLETON["tracer"]


def set_tracer(tracer: Any) -> Any:
    """Install `tracer` as the process tracer (tests, evals). None = reselect from env on the next call."""
    with _SINGLETON_LOCK:
        previous = _SINGLETON["tracer"]
        _SINGLETON["tracer"] = tracer
        _SINGLETON["reason"] = "override" if tracer is not None else None
    return previous


def tracer_reason() -> str | None:
    return _SINGLETON["reason"]


def shutdown(timeout_s: float | None = None) -> bool:
    """Flush and shut the process tracer down, if one exists. Never creates one. Never raises."""
    tracer = _SINGLETON["tracer"]
    if tracer is None:
        return True
    if timeout_s is None:
        timeout_s = getattr(tracer, "flush_timeout_s", 2.0)
    try:
        return bool(tracer.shutdown(timeout_s))
    except Exception:  # noqa: BLE001
        return False


def flush(timeout_s: float = 2.0) -> bool:
    tracer = _SINGLETON["tracer"]
    if tracer is None:
        return True
    try:
        return bool(tracer.flush(timeout_s))
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- admin HTTP (status, purge)
def _is_loopback(url: str) -> bool:
    try:
        host = _split_url(url)[1].lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "::1", "localhost") or host.startswith("127.")


def _urlopen(method: str, url: str, headers: Mapping[str, str], body: bytes | None,
             timeout_s: float) -> tuple[int, dict[str, str], bytes]:
    """stdlib urllib request; returns (status, lower-cased headers, body). Network errors raise."""
    import urllib.error
    import urllib.request

    handlers: list[Any] = [urllib.request.ProxyHandler({})] if _is_loopback(url) else []
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            data = exc.read()
        except Exception:  # noqa: BLE001
            data = b""
        hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return exc.code, hdrs, data


def _basic_auth(public_key: str, secret_key: str) -> str:
    import binascii  # not `base64` (which also imports struct): this runs in every configured hook process

    raw = binascii.b2a_base64(f"{public_key}:{secret_key}".encode("utf-8"), newline=False)
    return "Basic " + raw.decode("ascii")


def status(ping: bool = False) -> dict[str, Any]:
    """Backs `team-memory obs-status`. Never constructs a tracer (no SDK import, no threads)."""
    import importlib.metadata
    import importlib.util

    env = os.environ
    settings, reason, configured = _read_settings(env)
    try:
        installed = importlib.util.find_spec("langfuse") is not None
    except (ImportError, ValueError):
        installed = False
    version = None
    if installed:
        try:
            version = importlib.metadata.version("langfuse")
        except Exception:  # noqa: BLE001
            version = None
    if settings is None:
        backend = "noop"
    elif not installed:
        backend, reason = "noop", "langfuse package not installed"
    else:
        backend, reason = "langfuse", "configured"
    raw_base = _env_get(env, "LANGFUSE_BASE_URL") or _env_get(env, "LANGFUSE_HOST")
    out: dict[str, Any] = {
        "backend": backend, "reason": reason, "configured": configured, "package_installed": installed,
        "package_version": version, "base_url": normalize_base_url(raw_base) if raw_base else None,
        "environment": _env_get(env, "TEAM_MEMORY_TRACE_ENVIRONMENT") or DEFAULT_ENVIRONMENT,
        "retention_days": _int_env(env, "TEAM_MEMORY_TRACE_RETENTION_DAYS"),
        "flush_timeout_ms": _int_env(env, "TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS"),
        "max_field_bytes": _int_env(env, "TEAM_MEMORY_TRACE_MAX_FIELD_BYTES"),
        "export_failures_24h": _count_recent_failures(default_failure_log()),
    }
    if ping:
        if settings is None:
            out["health"] = out["auth"] = "skipped"
        else:
            try:
                code, _, _ = _urlopen("GET", settings.base_url + "/api/public/health", {}, None, 3.0)
                out["health"] = "ok" if 200 <= code < 300 else "error"
            except Exception:  # noqa: BLE001
                out["health"] = "error"
            try:
                code, _, _ = _urlopen("GET", settings.base_url + "/api/public/projects",
                                      {"Authorization": _basic_auth(settings.public_key, settings.secret_key)},
                                      None, 3.0)
                out["auth"] = "ok" if 200 <= code < 300 else "failed"
            except Exception:  # noqa: BLE001
                out["auth"] = "failed"
    return out


def status_exit_code(st: Mapping[str, Any]) -> int:
    """0 if healthy or intentionally unconfigured; 1 if configured but degraded."""
    if st.get("reason") in ("not configured", "disabled"):
        return 0
    if st.get("backend") == "noop":
        return 1
    if st.get("health", "ok") != "ok" or st.get("auth", "ok") != "ok":
        return 1
    return 0


# --------------------------------------------------------------------------- retention: purge (§10.5)
@dataclass
class PurgeResult:
    base_url: str
    cutoff: str
    days: int
    dry_run: bool
    pages: int = 0
    listed: int = 0
    eligible: int = 0
    skipped_young: int = 0
    skipped_no_timestamp: int = 0
    delete_requested: int = 0
    batches_ok: int = 0
    batches_failed: int = 0
    oldest: str | None = None
    newest_eligible: str | None = None
    errors: list[str] = field(default_factory=list)
    exit_code: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class _PurgeError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind   # auth | unreachable | http


_BACKOFF = (0.5, 1.0, 2.0)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, min(float(value), 10.0))
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, min((when - datetime.now(timezone.utc)).total_seconds(), 10.0))
    except Exception:  # noqa: BLE001
        return None


def _retryable_network(exc: BaseException) -> bool:
    import http.client
    import urllib.error

    reason = exc.reason if isinstance(exc, urllib.error.URLError) and not isinstance(exc.reason, str) else exc
    return isinstance(reason, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError,
                               http.client.RemoteDisconnected, http.client.IncompleteRead))


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def purge_traces(days: int | None = None, *, dry_run: bool = False, batch_size: int = 100, page_size: int = 100,
                 now: datetime | None = None, base_url: str | None = None, public_key: str | None = None,
                 secret_key: str | None = None, timeout_s: float = 10.0, max_traces: int = 1_000_000,
                 max_retries: int = 3, sleep: Callable[[float], None] = time.sleep) -> PurgeResult:
    """Delete traces whose root observation started strictly before now - days (default 10).

    Lists everything first (cursor pagination over GET /api/public/v2/observations), re-checks each root's
    startTime client-side, then DELETE /api/public/traces in batches (Langfuse deletes asynchronously and
    cascades to observations and scores, so the result says `delete_requested`, never "deleted").
    Exit codes: 0 ok, 2 config/auth, 3 unreachable, 4 partial. Raises ObsConfigError for bad arguments.
    """
    env = os.environ
    pk = (public_key or _env_get(env, "LANGFUSE_PUBLIC_KEY")).strip()
    sk = (secret_key or _env_get(env, "LANGFUSE_SECRET_KEY")).strip()
    base = (base_url or _env_get(env, "LANGFUSE_BASE_URL") or _env_get(env, "LANGFUSE_HOST")).strip()
    if not (pk and sk and base):
        raise ObsConfigError("obs-purge needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL")
    if days is None:
        raw = _env_get(env, "TEAM_MEMORY_TRACE_RETENTION_DAYS")
        try:
            days = int(raw) if raw else DEFAULT_RETENTION_DAYS
        except ValueError:
            raise ObsConfigError("invalid TEAM_MEMORY_TRACE_RETENTION_DAYS") from None
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 3650:
        raise ObsConfigError(f"days must be an integer in 1..3650, got {days!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 1000:
        raise ObsConfigError(f"batch_size must be in 1..1000, got {batch_size!r}")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= 1000:
        raise ObsConfigError(f"page_size must be in 1..1000, got {page_size!r}")
    base = normalize_base_url(base)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    cutoff_dt = (now - timedelta(days=days)).astimezone(timezone.utc)
    cutoff_dt = cutoff_dt.replace(microsecond=(cutoff_dt.microsecond // 1000) * 1000)
    res = PurgeResult(base_url=base, cutoff=_iso_z(cutoff_dt), days=days, dry_run=dry_run)
    auth = _basic_auth(pk, sk)

    def safe(msg: str) -> str:
        st = _ScrubState(2048)
        text = _clean_str(msg, st)
        for secret in (sk, auth, auth.split(" ", 1)[1]):
            if secret:
                text = text.replace(secret, "***")
        return text[:500]

    def call(method: str, url: str, payload: Any = None) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Authorization": auth, "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        path = url[len(base):].split("?", 1)[0]
        attempt = 0
        while True:
            try:
                code, hdrs, raw = _urlopen(method, url, headers, body, timeout_s)
            except Exception as exc:  # noqa: BLE001
                if _retryable_network(exc) and attempt < max_retries:
                    sleep(_BACKOFF[min(attempt, len(_BACKOFF) - 1)])
                    attempt += 1
                    continue
                raise _PurgeError("unreachable", safe(f"{method} {path}: {_error_text(exc)}")) from None
            if code in (401, 403):
                raise _PurgeError("auth", "authentication failed (check LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY)")
            if code == 429 or 500 <= code <= 599:
                if attempt < max_retries:
                    wait = _retry_after(hdrs.get("retry-after"))
                    sleep(wait if wait is not None else _BACKOFF[min(attempt, len(_BACKOFF) - 1)])
                    attempt += 1
                    continue
                raise _PurgeError("http", safe(f"{method} {path}: HTTP {code} after {attempt} retries"))
            if not 200 <= code < 300:
                raise _PurgeError("http", safe(f"{method} {path}: HTTP {code}"))
            if not raw:
                return {}
            try:
                return json.loads(raw)
            except ValueError:
                if method == "GET":
                    raise _PurgeError("http", safe(f"{method} {path}: invalid JSON response")) from None
                return {}

    # 1. list everything first (deleting while paging would shift pages)
    from urllib.parse import urlencode

    starts: dict[str, datetime | None] = {}
    order: list[str] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    try:
        while True:
            params = {"isRootObservation": "true", "toStartTime": res.cutoff, "fields": "core",
                      "limit": str(page_size)}
            if cursor:
                params["cursor"] = cursor
            data = call("GET", f"{base}/api/public/v2/observations?{urlencode(params)}")
            res.pages += 1
            items = data.get("data") if isinstance(data, dict) else None
            items = items if isinstance(items, list) else []
            for item in items:
                if not isinstance(item, dict):
                    continue
                tid = item.get("traceId")
                if not isinstance(tid, str) or not tid:
                    continue
                ts = _parse_iso(item.get("startTime"))
                if tid not in starts:
                    starts[tid] = ts
                    order.append(tid)
                elif ts is not None and (starts[tid] is None or ts < starts[tid]):  # type: ignore[operator]
                    starts[tid] = ts
            if len(starts) > max_traces:
                res.errors.append(f"stopped listing at max_traces={max_traces}")
                res.exit_code = 4
                break
            meta = data.get("meta") if isinstance(data, dict) else None
            cursor = meta.get("cursor") if isinstance(meta, dict) else None
            if not cursor or not items:
                break
            if cursor in seen_cursors:
                res.errors.append("server repeated a pagination cursor; stopped listing")
                res.exit_code = 4
                break
            seen_cursors.add(cursor)
    except _PurgeError as exc:
        res.errors.append(str(exc))
        res.exit_code = {"auth": 2, "unreachable": 3}.get(exc.kind, 4)
        res.listed = len(starts)
        return res

    # 2. client-side re-check: strictly older than the cutoff
    eligible: list[str] = []
    for tid in order:
        ts = starts[tid]
        if ts is None:
            res.skipped_no_timestamp += 1
        elif ts < cutoff_dt:
            eligible.append(tid)
        else:
            res.skipped_young += 1
    res.listed = len(order)
    res.eligible = len(eligible)
    known = [ts for ts in starts.values() if ts is not None]
    if known:
        res.oldest = _iso_z(min(known))
    if eligible:
        res.newest_eligible = _iso_z(max(starts[t] for t in eligible))  # type: ignore[type-var]

    # 3. delete in batches, in listing order
    if not dry_run:
        for i in range(0, len(eligible), batch_size):
            batch = eligible[i:i + batch_size]
            try:
                call("DELETE", f"{base}/api/public/traces", {"traceIds": batch})
            except _PurgeError as exc:
                if exc.kind == "auth":
                    res.errors.append(str(exc))
                    res.exit_code = 2
                    return res
                res.batches_failed += 1
                res.errors.append(f"batch {i // batch_size + 1}: {exc}")
                continue
            res.batches_ok += 1
            res.delete_requested += len(batch)
    if res.batches_failed and res.exit_code == 0:
        res.exit_code = 4
    return res
