"""Observability eval (docs/PLAN.md §10.10). Dummy data only; no live Langfuse (fakes from tests/obs_fakes.py).

Coverage       every collector hook / extraction / ask / MCP tool call produces exactly the specified spans
Correctness    trace fields (user, session, counts, verification levels, intents, redaction kinds) match reality
Privacy        no planted canary (or its 12-char prefix) in any recorded span, SDK argument or HTTP body
Safety         a failing or hung backend never changes what callers see, and costs bounded latency
Retention      obs-purge deletes exactly the traces older than the cutoff, in every failure scenario

Canary note: for `mysql://admin:hunter2pass@10.0.0.5/app` the leak token is the password `hunter2pass`. The
URL's first 12 characters (`mysql://admi`) legitimately survive redaction (`url_credentials` replaces only
the password), so a prefix match on the URL would flag correct behaviour.

orphan_or_unclosed_spans covers every healthy RecordingTracer of the eval. The fault-injection tracers are
excluded on purpose: an injected `exit` fault leaves its record unfinished by design.
rate_answer is excluded from output parity: with Noop it must answer "tracing is disabled".
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from evals.eval_redact import EXTRA_SECRETS
from evals.golden import GOLDEN
from team_memory import dummy_data, observability as obs
from team_memory.collector import Collector, register_team
from team_memory.extractor import extract_all, extract_session
from team_memory.search import SearchEngine
from team_memory.store import Store
from tests.obs_fakes import (TEST_PUBLIC_KEY, TEST_SECRET_KEY, FakeLangfuseClient, FakeLangfuseServer, HungServer,
                             closed_port)

THRESHOLDS = {
    "collector_trace_coverage": ("==", 1.0),
    "extractor_trace_coverage": ("==", 1.0),
    "search_trace_coverage": ("==", 1.0),
    "mcp_trace_coverage": ("==", 1.0),
    "orphan_or_unclosed_spans": ("==", 0),
    "trace_field_accuracy": ("==", 1.0),
    "secret_leaks": ("==", 0),
    "export_payload_leaks": ("==", 0),
    "canary_redaction_recorded": ("==", 1.0),
    "rescrub_hits_on_collector_spans": ("==", 0),
    "truncation_ok": ("==", 1.0),
    "noop_span_overhead_p95_us": ("<=", 5),
    "langfuse_imported_when_unconfigured": ("==", 0),
    "collector_tracer_self_p95_ms": ("<=", 2.0),
    "collector_added_p95_ms": ("<=", 10),
    "collector_process_added_p95_ms": ("<=", 50),
    "hung_backend_added_wall_ms": ("<=", 400),
    "refused_backend_added_wall_ms": ("<=", 100),
    "mcp_added_p95_ms_hung_backend": ("<=", 5),
    "user_visible_errors_under_backend_failure": ("==", 0),
    "output_parity_under_failure": ("==", 1.0),
    "failures_counted": ("==", 1.0),
    "feedback_ok": ("==", 1.0),
    "purge_old_recall": ("==", 1.0),
    "purge_young_deleted": ("==", 0),
    "purge_dry_run_deletes": ("==", 0),
    "purge_scenarios_ok": ("==", 1.0),
    "team_cap_ok": ("==", 1.0),
}

ROOT = Path(__file__).resolve().parents[1]
REF_NOW = dummy_data.REF_NOW
PURGE_NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)   # fake server only: never shift `now` live
FAULT_MODES = ("enter", "update", "exit", "score", "flush")
SEARCH_TOOLS = {"ask_team_memory", "search_team_memory", "get_developer_activity", "get_problem_history",
                "compare_implementations", "get_decision_history", "get_related_sessions"}
TRACE_SUFFIX = re.compile(r"; trace: [0-9a-f]{32}")

# (leak token, probe text, expected redaction kind)
PROBES: list[tuple[str, str, str]] = [
    ("s3cr3t-signing-key-9f8e7d6c", "JWT_SECRET=s3cr3t-signing-key-9f8e7d6c", "assignment"),
    ("Pa55word!Payments", "postgresql://payments:Pa55word!Payments@db:5432/payments", "url_credentials"),
    ("sk_live_51HxYzAbCdEfGhIjKlMnOp", "value: sk_live_51HxYzAbCdEfGhIjKlMnOp", "stripe_key"),
    ("whsec_testvalue123456", "value: whsec_testvalue123456", "stripe_webhook_secret"),
    ("ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5", "value: ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5", "github_token"),
    ("sk-ant-api03-ZyXwVuTsRqPoNmLkJiHgFe", "value: sk-ant-api03-ZyXwVuTsRqPoNmLkJiHgFe", "anthropic_key"),
    ("AKIAJ7Q2EXAMPLEKEY12", "value: AKIAJ7Q2EXAMPLEKEY12", "aws_access_key"),
    ("xoxb-1234567890-abcdefghijkl", "value: xoxb-1234567890-abcdefghijkl", "slack_token"),
    ("AIzaSyA1234567890abcdefghijklmnopqrstuv", "value: AIzaSyA1234567890abcdefghijklmnopqrstuv", "google_api_key"),
    ("hunter2pass", "value: mysql://admin:hunter2pass@10.0.0.5/app", "url_credentials"),
]
CANARIES = list(dummy_data.PLANTED_SECRETS) + [s if not s.startswith("mysql://") else "hunter2pass"
                                               for s in EXTRA_SECRETS]
assert {p[0] for p in PROBES} == set(CANARIES)
PROBE_SLOTS = ("input", "output", "metadata", "metadata_key", "tags", "user_id", "session_id", "exception",
               "boundary")


# --------------------------------------------------------------------------- helpers
def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[max(0, math.ceil(0.95 * len(v)) - 1)]


def leaks_in(strings: list[str]) -> list[str]:
    blob = "\n".join(strings)
    return [c for c in CANARIES if c in blob or (len(c) >= 12 and c[:12] in blob)]


def _values_of(obj: Any, key: str) -> list[Any]:
    out: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                out.append(v)
            out.extend(_values_of(v, key))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_values_of(v, key))
    elif hasattr(obj, "__dataclass_fields__"):
        out.extend(_values_of(obj.__dict__, key))
    return out


class Checks:
    def __init__(self) -> None:
        self.ok = 0
        self.total = 0
        self.failures: list[str] = []

    def check(self, cond: bool, msg: str) -> bool:
        self.total += 1
        if cond:
            self.ok += 1
        elif len(self.failures) < 40:
            self.failures.append(msg)
        return bool(cond)

    @property
    def ratio(self) -> float:
        return self.ok / self.total if self.total else 0.0


def _span_problems(rec: obs.RecordingTracer) -> list[str]:
    by_id = {s.span_id: s for s in rec.spans}
    out = []
    for s in rec.spans:
        if s.end_ns is None:
            out.append(f"unclosed {s.name}")
        if s.parent_id is not None:
            parent = by_id.get(s.parent_id)
            if parent is None or parent.trace_id != s.trace_id:
                out.append(f"orphan {s.name}")
    return out


class Tool:
    """Calls MCP tools on one event loop; returns (text, is_error)."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()

    def call(self, server: Any, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        r = self.loop.run_until_complete(server.call_tool(name, args))
        content = getattr(r, "content", r)
        if isinstance(content, tuple):  # older SDKs return (content, structured)
            content = content[0]
        text = "\n".join(getattr(c, "text", "") for c in content)
        return text, bool(getattr(r, "is_error", False) or getattr(r, "isError", False))

    def close(self) -> None:
        self.loop.close()


def _parse_result(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _normalise(text: str) -> Any:
    """Tool output with the trace id removed (the only allowed difference between tracers)."""
    value = _parse_result(text)
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if k != "trace_id"}
        return json.dumps(value, sort_keys=True)
    return TRACE_SUFFIX.sub("", value)


_OPEN_STORES: list[Store] = []


def _fresh_store(tmp: Path, name: str) -> Store:
    store = Store(tmp / f"{name}.db")
    _OPEN_STORES.append(store)
    register_team(store, dummy_data.TEAM, dummy_data.PROJECTS)
    return store


def _close_stores() -> None:
    while _OPEN_STORES:
        try:
            _OPEN_STORES.pop().close()
        except Exception:  # noqa: BLE001 - already closed
            pass


def _replay(store: Store, sessions: list[Any], on_payload: Callable[..., None] | None = None,
            tracer_for: Callable[[], Any] | None = None, flush_every: Any = None) -> list[list[dict]]:
    """Every dummy payload through Collector.handle; returns the stored events (as dicts) per payload."""
    collector = Collector(store)
    out = []
    for s in sessions:
        for payload in s.payloads:
            if tracer_for is not None:
                obs.set_tracer(tracer_for())
            events = collector.handle(payload, developer=s.developer, project=s.project, share=s.share)
            out.append([e.to_dict() for e in events])
            if on_payload is not None:
                on_payload(s, payload, events)
        if flush_every is not None:
            flush_every.flush()
    return out


# --------------------------------------------------------------------------- MCP workload
def _workload(sessions: list[Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """(requester, tool, args): every GOLDEN question through ask, plus >= 2 calls of every other tool."""
    calls = [(g["requester"], "ask_team_memory", {"question": g["question"]}) for g in GOLDEN]
    pay_team = [s for s in sessions if s.project == "PaymentAPI" and s.share == "team"]
    edit_path = None
    for s in pay_team:
        for p in s.payloads:
            if p.get("tool_name") in ("Edit", "Write"):
                edit_path = p["tool_input"]["file_path"][len(p["cwd"]) + 1:]
                break
        if edit_path:
            break
    hidden = next(s.session_id for s in sessions if s.project == "DataPipeline")
    priya_own = next(s for s in sessions if s.developer == "priya")
    rohit_own = next(s for s in sessions if s.developer == "rohit")
    calls += [
        ("priya", "search_team_memory", {"query": "database connection timeout"}),
        ("rohit", "search_team_memory", {"query": "auth token", "developer": "sunil", "limit": 3}),
        ("meera", "search_team_memory", {"query": "stripe webhook", "project": "PaymentAPI"}),
        ("priya", "get_developer_activity", {"developer": "rohit"}),
        ("meera", "get_developer_activity", {"developer": "rohit", "event_type": "test_run", "limit": 5}),
        ("priya", "get_developer_activity", {"developer": "rohit", "event_type": "bogus"}),        # error
        ("rohit", "get_problem_history", {"problem": "database connection timeout"}),
        ("priya", "get_problem_history", {"problem": "jwt authentication", "developer": "sunil"}),
        ("priya", "compare_implementations", {"developer1": "rohit", "developer2": "sunil", "topic": "authentication"}),
        ("meera", "compare_implementations", {"developer1": "kavya", "developer2": "rohit", "topic": "pipeline"}),
        ("rohit", "get_decision_history", {"feature": "refresh token rotation"}),
        ("priya", "get_decision_history", {"feature": "quantum teleportation"}),
        ("priya", "get_related_sessions", {"file_path": edit_path or "app/db.py"}),
        ("rohit", "get_related_sessions", {"file_path": "does/not/exist.py"}),
        ("priya", "get_session_timeline", {"session_id": "sess-karthik-deploy-token"}),
        ("priya", "get_session_timeline", {"session_id": hidden}),                                 # error
        ("priya", "share_session", {"session_id": priya_own.session_id, "share": priya_own.share}),
        ("priya", "share_session", {"session_id": rohit_own.session_id, "share": "team"}),          # error
        ("priya", "team_roster", {}),
        ("rohit", "team_roster", {}),
        ("priya", "rate_answer", {"trace_id": "not-a-trace", "helpful": True}),                    # error
        ("rohit", "rate_answer", {"trace_id": "RATE_LAST_ASK", "helpful": True, "note": "spot on"}),
    ]
    return calls


def _canary_calls() -> list[tuple[str, str, dict[str, Any]]]:
    calls = []
    for _token, text, _kind in PROBES:
        calls.append(("priya", "ask_team_memory", {"question": f"Did anyone see {text} in the deploy logs?"}))
        calls.append(("rohit", "search_team_memory", {"query": f"token {text}"}))
        calls.append(("priya", "rate_answer", {"trace_id": "RATE_LAST_ASK", "helpful": False, "note": f"pw {text}"}))
    return calls


def _expected_count(tool: str, result: Any, ask_expect: dict | None) -> int:
    if tool == "ask_team_memory":
        return ask_expect["count"] if ask_expect else 0
    if not isinstance(result, dict):
        return -1
    if "error" in result and tool != "rate_answer":
        return 0
    return {
        "search_team_memory": lambda r: len(r["results"]),
        "get_developer_activity": lambda r: r["count"],
        "get_problem_history": lambda r: len(r["matches"]),
        "compare_implementations": lambda r: sum(1 for k in ("developer1", "developer2")
                                                 if (r.get(k) or {}).get("found")),
        "get_decision_history": lambda r: len(r["decisions"]),
        "get_related_sessions": lambda r: len(r["sessions"]),
        "get_session_timeline": lambda r: len(r["events"]),
        "share_session": lambda r: 1,
        "team_roster": lambda r: r["size"],
        "rate_answer": lambda r: 1 if r.get("ok") else 0,
    }[tool](result)


def _run_calls(tool: Tool, servers: dict[str, Any], calls: list[tuple[str, str, dict]], rec: Any = None,
               after_call: Callable[[], None] | None = None) -> list[dict[str, Any]]:
    """Run `calls`; returns one record per call: text, is_error, exception, new roots (if rec)."""
    out = []
    last_ask_trace = None
    for requester, name, args in calls:
        args = dict(args)
        if args.get("trace_id") == "RATE_LAST_ASK":
            args["trace_id"] = last_ask_trace or "0" * 32
        before = len(rec.spans) if isinstance(rec, obs.RecordingTracer) else 0
        entry: dict[str, Any] = {"requester": requester, "tool": name, "args": args, "text": None,
                                 "is_error": False, "exception": None, "roots": []}
        try:
            entry["text"], entry["is_error"] = tool.call(servers[requester], name, args)
        except Exception as exc:  # noqa: BLE001 - a user-visible error
            entry["exception"] = f"{type(exc).__name__}: {exc}"
        if isinstance(rec, obs.RecordingTracer):
            new = rec.spans[before:]
            entry["roots"] = [s for s in new if s.parent_id is None]
        if name == "ask_team_memory" and entry["text"]:
            m = re.search(r"trace: ([0-9a-f]{32})", entry["text"])
            last_ask_trace = m.group(1) if m else last_ask_trace
        out.append(entry)
        if after_call is not None:
            after_call()
    return out


# --------------------------------------------------------------------------- probes
def _probe_spans(tracer: Any) -> list[tuple[str, str, str | None]]:
    """Direct spans with each canary in each slot. Returns (slot, expected kind, span_id or None)."""
    made = []
    for token, text, kind in PROBES:
        for slot in PROBE_SLOTS:
            kw: dict[str, Any] = {}
            if slot == "input":
                kw["input"] = {"q": text}
            elif slot == "metadata":
                kw["metadata"] = {"note": text}
            elif slot == "metadata_key":
                kw["metadata"] = {text: 1}
            elif slot == "tags":
                kw["tags"] = ["probe", text]
            elif slot == "user_id":
                kw["user_id"] = text
            elif slot == "session_id":
                kw["session_id"] = text
            elif slot == "boundary":
                kw["input"] = "x" * (obs.DEFAULT_MAX_FIELD_BYTES - 10) + " " + text + " tail"
            span_id = None
            try:
                with tracer.span("search.ask", **kw) as s:
                    span_id = s.span_id
                    if slot == "output":
                        s.update(output=[text], status_message=text)
                    if slot == "exception":
                        raise ValueError(f"boom {text}")
            except ValueError:
                pass
            made.append((slot, kind, span_id))
    return made


# --------------------------------------------------------------------------- subprocess helpers
def _sub_env(tmp: Path, db: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LANGFUSE_", "TEAM_MEMORY_"))}
    env.update({"PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]), "TEAM_MEMORY_DB": str(db),
                "TEAM_MEMORY_DEVELOPER": "rohit", "USERPROFILE": str(tmp), "HOME": str(tmp)})
    env.update(extra)
    return env


def _hook_payload(session_id: str, i: int) -> str:
    return json.dumps({"session_id": session_id, "hook_event_name": "PostToolUse", "tool_name": "Bash",
                       "cwd": "C:/work/rohit/PaymentAPI",
                       "tool_input": {"command": f"pytest tests/test_db.py -k case{i}"},
                       "tool_response": {"stdout": "3 passed", "stderr": "", "interrupted": False}})


def _run_hook(env: dict[str, str], payload: str) -> tuple[float, int, str]:
    start = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "team_memory.collector"], input=payload, capture_output=True,
                       text=True, cwd=ROOT, env=env, timeout=60)
    return (time.perf_counter() - start) * 1000.0, p.returncode, p.stdout


def _events_in(db: Path, session_id: str) -> int:
    store = Store(db)
    try:
        return len(store.get_events(session_id))
    finally:
        store.close()


_IMPORT_CHECK = (
    "import sys, json, tempfile, os, asyncio\n"
    "from team_memory import collector, search, observability\n"
    "from team_memory.store import Store\n"
    "s = Store(os.path.join(tempfile.mkdtemp(), 't.db'))\n"
    "collector.Collector(s).handle({'session_id':'a','hook_event_name':'UserPromptSubmit','prompt':'hi'},"
    " developer='rohit', project='P')\n"
    "search.SearchEngine(s).ask('rohit', 'what did rohit do yesterday?')\n"
    "bad = [m for m in ('langfuse','opentelemetry','urllib.request','http.client') if m in sys.modules]\n"
    "from team_memory import mcp_server\n"
    "srv = mcp_server.build_server(s, 'rohit')\n"
    "asyncio.run(srv.call_tool('search_team_memory', {'query': 'hi'}))\n"
    "bad += [m for m in sys.modules if m.split('.')[0] == 'langfuse']\n"
    "print(json.dumps({'bad': bad, 'backend': observability.get_tracer().backend}))\n"
)


# --------------------------------------------------------------------------- the eval
def run() -> dict:  # noqa: C901 - one linear scenario script
    failures: list[str] = []
    metrics: dict[str, Any] = {}
    fields = Checks()
    all_recs: list[obs.RecordingTracer] = []
    leak_strings: list[str] = []
    obs.set_tracer(obs.NoopTracer())
    sessions = dummy_data.build_sessions()
    n_payloads = sum(len(s.payloads) for s in sessions)
    tool = Tool()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp = Path(tmpdir)
            # ---------------------------------------------------------------- subprocess checks (first: a
            # quiet parent process, so the in-process fake server answers without contention)
            metrics["langfuse_imported_when_unconfigured"] = _import_check(tmp, failures)
            _process_latency(tmp, metrics, failures)

            # ---------------------------------------------------------------- collector replay (traced)
            store = _fresh_store(tmp, "main")
            rec = obs.RecordingTracer()
            all_recs.append(rec)
            obs.set_tracer(rec)
            covered = 0
            saw_github = False
            reference_events: list[list[dict]] = []

            def on_payload(s, payload, events):
                nonlocal covered, saw_github
                new_roots = [r for r in rec.spans[on_payload.mark:] if r.parent_id is None]
                on_payload.mark = len(rec.spans)
                if len(new_roots) == 1 and new_roots[0].name == "collector.hook":
                    covered += 1
                else:
                    failures.append(f"collector coverage: {s.session_id} {payload['hook_event_name']} -> "
                                    f"{[r.name for r in new_roots]}")
                    return
                root = new_roots[0]
                hook = payload["hook_event_name"]
                stored_kinds = {k for e in events for k in e.meta.get("redactions", [])}
                fields.check(root.user_id == s.developer, f"collector user_id {root.user_id} != {s.developer}")
                fields.check(root.session_id == payload["session_id"], f"collector session_id {root.session_id}")
                fields.check(root.tags == ["collector", hook], f"collector tags {root.tags}")
                fields.check(root.metadata.get("events_written") == len(events),
                             f"collector events_written {root.metadata.get('events_written')} != {len(events)}")
                fields.check(set(root.metadata.get("redactions", {})) == stored_kinds,
                             f"collector redactions {root.metadata.get('redactions')} != {stored_kinds}")
                fields.check(len((root.output or {}).get("events", [])) == len(events), "collector output events")
                saw_github = saw_github or (s.session_id == "sess-karthik-deploy-token"
                                            and "github_token" in root.metadata.get("redactions", {}))

            on_payload.mark = 0  # type: ignore[attr-defined]
            reference_events = _replay(store, sessions, on_payload)
            metrics["collector_trace_coverage"] = covered / n_payloads
            fields.check(saw_github, "leaky session's collector.hook root lacks github_token in redactions")
            hook_roots = rec.roots("collector.hook")
            metrics["collector_tracer_self_p95_ms"] = round(p95([r.self_time_ns / 1e6 for r in hook_roots]), 4)
            rescrub = sum(sum((r.metadata.get("obs.redactions") or {}).values()) for r in hook_roots)
            metrics["rescrub_hits_on_collector_spans"] = rescrub
            if rescrub:
                failures.append(f"rescrub hits on collector spans: "
                                f"{[r.metadata['obs.redactions'] for r in hook_roots if 'obs.redactions' in r.metadata][:3]}")

            # team cap: still 20, and the 21st developer's hook is a team_full trace with 0 events
            cap = Checks()
            cap.check(store.team_size() == 20, f"team_size {store.team_size()} after traced replay")
            mark = len(rec.spans)
            extra = {"session_id": "sess-extra-dev", "hook_event_name": "UserPromptSubmit", "prompt": "hello",
                     "cwd": "C:/work/extra-dev/PaymentAPI"}
            extra_events = Collector(store).handle(extra, developer=dummy_data.EXTRA_DEVELOPER[0],
                                                   project="PaymentAPI")
            extra_roots = [s for s in rec.spans[mark:] if s.parent_id is None]
            cap.check(extra_events == [] and store.team_size() == 20, "21st developer was recorded")
            cap.check(len(extra_roots) == 1 and extra_roots[0].metadata.get("team_full") is True
                      and extra_roots[0].metadata.get("events_written") == 0
                      and extra_roots[0].level == "WARNING", f"team_full trace wrong: {extra_roots}")
            metrics["team_cap_ok"] = cap.ratio
            failures += cap.failures
            leak_strings += rec.payload_strings()

            # ---------------------------------------------------------------- extractor
            rec_x = obs.RecordingTracer()
            all_recs.append(rec_x)
            obs.set_tracer(rec_x)
            x_ok = x_total = 0
            records = extract_all(store)
            roots = rec_x.roots()
            n_sessions = len(sessions)
            x_total += 1
            if len(roots) == 1 and roots[0].name == "extractor.extract_all":
                kids = [k for k in rec_x.children(roots[0]) if k.name == "extractor.extract_session"]
                if len(kids) == n_sessions:
                    x_ok += 1
                else:
                    failures.append(f"extract_all children {len(kids)} != sessions {n_sessions}")
                fields.check((roots[0].output or {}).get("records") == len(records), "extract_all records count")
            else:
                failures.append(f"extract_all roots: {[r.name for r in roots]}")
            owners = {s.session_id: s.developer for s in sessions}
            for s in sessions[::7]:
                mark = len(rec_x.spans)
                extract_session(store, s.session_id)
                new_roots = [r for r in rec_x.spans[mark:] if r.parent_id is None]
                x_total += 1
                if len(new_roots) == 1 and new_roots[0].name == "extractor.extract_session":
                    x_ok += 1
                    fields.check(new_roots[0].user_id == owners[s.session_id], "extract_session user_id")
                    fields.check(new_roots[0].session_id == s.session_id, "extract_session session_id")
                else:
                    failures.append(f"extract_session {s.session_id} roots: {[r.name for r in new_roots]}")
            metrics["extractor_trace_coverage"] = x_ok / x_total
            leak_strings += rec_x.payload_strings()

            # ---------------------------------------------------------------- search (direct ask)
            rec_s = obs.RecordingTracer()
            all_recs.append(rec_s)
            obs.set_tracer(rec_s)
            engine = SearchEngine(store, now=REF_NOW)
            s_ok = 0
            for g in GOLDEN:
                mark = len(rec_s.spans)
                answer = engine.ask(g["requester"], g["question"])
                new_roots = [r for r in rec_s.spans[mark:] if r.parent_id is None]
                if len(new_roots) != 1 or new_roots[0].name != "search.ask":
                    failures.append(f"search coverage {g['id']}: {[r.name for r in new_roots]}")
                    continue
                root = new_roots[0]
                ranks = [d for d in rec_s.descendants(root) if d.name == "search.rank"]
                if answer.intent in ("activity", "related_files") or ranks:
                    s_ok += 1
                else:
                    failures.append(f"search {g['id']} ({answer.intent}): no search.rank child")
                fields.check(root.user_id == g["requester"], f"search.ask user_id {g['id']}")
                fields.check((root.output or {}).get("intent") == answer.intent, f"search.ask intent {g['id']}")
                fields.check(root.metadata.get("result_count") == len(answer.sessions),
                             f"search.ask result_count {g['id']}")
                fields.check((root.output or {}).get("sessions") == list(answer.sessions),
                             f"search.ask sessions {g['id']}")
            metrics["search_trace_coverage"] = s_ok / len(GOLDEN)
            leak_strings += rec_s.payload_strings()

            # ---------------------------------------------------------------- MCP: expectations + Noop baseline
            from team_memory.mcp_server import build_server

            obs.set_tracer(obs.NoopTracer())
            ask_expect: dict[tuple[str, str], dict] = {}
            for g in GOLDEN:
                a = SearchEngine(store, now=REF_NOW).ask(g["requester"], g["question"])
                ask_expect[(g["requester"], g["question"])] = {
                    "count": len(a.sessions), "sessions": list(a.sessions)[:20],
                    "levels": sorted({v for v in _values_of(a.data, "verification") if isinstance(v, str)})}
            calls = _workload(sessions)
            requesters = {c[0] for c in calls} | {"priya", "rohit", "meera"}

            def new_servers() -> dict[str, Any]:
                """Runs whose outputs are compared start fresh: a server sends a decision record once (§11.9)."""
                return {r: build_server(store, r, now=REF_NOW) for r in sorted(requesters)}

            servers = new_servers()
            baseline = _run_calls(tool, servers, calls)
            for b in baseline:
                if b["exception"] or b["is_error"]:
                    failures.append(f"noop baseline call failed: {b['tool']} {b['exception'] or b['text'][:80]}")

            # ---------------------------------------------------------------- MCP traced
            rec_m = obs.RecordingTracer()
            all_recs.append(rec_m)
            obs.set_tracer(rec_m)
            traced = _run_calls(tool, new_servers(), calls, rec_m)
            m_ok = 0
            per_tool = Counter()
            pid = os.getpid()
            for call, t in zip(calls, traced):
                requester, name, args = call
                roots = t["roots"]
                per_tool[name] += 1
                if len(roots) != 1 or roots[0].name != f"mcp.{name}":
                    failures.append(f"mcp coverage {name}: {[r.name for r in roots]}")
                    continue
                root = roots[0]
                result = _parse_result(t["text"] or "")
                is_tool_error = isinstance(result, dict) and "error" in result
                nested = [d for d in rec_m.descendants(root) if d.name.startswith("search.")]
                needs_search = name in SEARCH_TOOLS and not is_tool_error
                if needs_search and not nested:
                    failures.append(f"mcp {name}: no search span nested under the tool root")
                else:
                    m_ok += 1
                expect = ask_expect.get((requester, args.get("question"))) if name == "ask_team_memory" else None
                fields.check(root.user_id == requester, f"mcp {name} user_id {root.user_id}")
                fields.check(bool(re.fullmatch(rf"mcp:{re.escape(requester)}:\d{{8}}T\d{{6}}Z:{pid}",
                                               root.session_id or "")), f"mcp {name} session_id {root.session_id}")
                fields.check(root.tags == ["mcp", name], f"mcp {name} tags")
                fields.check(root.metadata.get("result_count") == _expected_count(name, result, expect),
                             f"mcp {name} result_count {root.metadata.get('result_count')} != "
                             f"{_expected_count(name, result, expect)}")
                levels = expect["levels"] if expect else sorted(
                    {v for v in _values_of(result, "verification") if isinstance(v, str)})
                fields.check(root.metadata.get("verification_levels") == levels,
                             f"mcp {name} verification_levels {root.metadata.get('verification_levels')} != {levels}")
                fields.check(root.metadata.get("tool_error") is is_tool_error, f"mcp {name} tool_error")
                fields.check(root.level == ("WARNING" if is_tool_error else "DEFAULT"), f"mcp {name} level")
                if expect:
                    fields.check(root.metadata.get("session_ids") == expect["sessions"], f"mcp ask session_ids")
                    fields.check(f"trace: {root.trace_id}" in (t["text"] or ""), "ask output lacks its trace id")
                elif isinstance(result, dict) and name != "rate_answer":
                    fields.check(result.get("trace_id") == root.trace_id, f"mcp {name} trace_id in result")
            missing_tools = set(obs.MCP_TOOLS) - set(per_tool)
            if missing_tools or min(per_tool[t] for t in obs.MCP_TOOLS if t != "ask_team_memory") < 2:
                failures.append(f"mcp workload too small: {dict(per_tool)}")
                m_ok = 0
            metrics["mcp_trace_coverage"] = m_ok / len(calls)
            parity = Checks()
            for b, t in zip(baseline, traced):
                if b["tool"] == "rate_answer":
                    continue  # Noop legitimately answers "tracing is disabled"
                parity.check(b["text"] is not None and _normalise(b["text"]) == _normalise(t["text"] or ""),
                             f"recording run changed {b['tool']} output")
            # canary arguments through MCP (ask, search, rate_answer note)
            _run_calls(tool, servers, _canary_calls(), rec_m)
            leak_strings += rec_m.payload_strings()

            # ---------------------------------------------------------------- direct probes
            rec_p = obs.RecordingTracer()
            all_recs.append(rec_p)
            made = _probe_spans(rec_p)
            by_id = {s.span_id: s for s in rec_p.spans}
            recorded = 0
            for slot, kind, span_id in made:
                span = by_id.get(span_id or "")
                kinds = (span.metadata.get("obs.redactions") or {}) if span else {}
                if kind in kinds:
                    recorded += 1
                else:
                    failures.append(f"probe {slot}/{kind}: obs.redactions={kinds}")
            metrics["canary_redaction_recorded"] = recorded / len(made)
            leak_strings += rec_p.payload_strings()
            leaked = leaks_in(leak_strings)
            metrics["secret_leaks"] = len(leaked)
            failures += [f"canary in recorded span: {c[:6]}..." for c in leaked]

            # ---------------------------------------------------------------- truncation (1 MB probe)
            rec_t = obs.RecordingTracer()
            all_recs.append(rec_t)
            mb = 1024 * 1024
            with rec_t.span("search.search", input="a" * mb, metadata={"blob": "m" * mb}) as s:
                s.update(output={"big": "b" * mb, "list": ["c" * 100_000] * 3})
            marker = len("…[truncated 99999999 bytes]".encode())
            longest = max(len(x.encode("utf-8")) for x in rec_t.payload_strings())
            metrics["truncation_ok"] = float(longest <= rec_t.max_field_bytes + marker
                                             and rec_t.stats()["truncations"] >= 1)
            if not metrics["truncation_ok"]:
                failures.append(f"truncation: longest {longest}, truncations {rec_t.stats()['truncations']}")

            # ---------------------------------------------------------------- export payload leaks
            export_strings: list[str] = []
            client = FakeLangfuseClient()
            lt_sdk = obs.LangfuseTracer(client)
            obs.set_tracer(lt_sdk)
            _replay(_fresh_store(tmp, "export_sdk"), sessions)
            _run_calls(tool, servers, _canary_calls())
            _probe_spans(lt_sdk)
            export_strings += client.captured_strings()
            with FakeLangfuseServer() as srv:
                light = obs.LightTracer(public_key=TEST_PUBLIC_KEY, secret_key=TEST_SECRET_KEY,
                                        base_url=srv.base_url, failure_log=tmp / "obs_failures.jsonl",
                                        flush_timeout_ms=2000)
                obs.set_tracer(light)
                _replay(_fresh_store(tmp, "export_light"), sessions, flush_every=light)
                _run_calls(tool, servers, _canary_calls(), after_call=light.flush)
                _probe_spans(light)
                light.flush()
                export_strings += srv.bodies()
                if light.stats()["export_errors"] or not srv.observations:
                    failures.append(f"LightTracer export failed: {light.stats()}")
                    export_strings.append("export failed: " + CANARIES[0])  # make the failure visible
            exp_leaks = leaks_in(export_strings)
            metrics["export_payload_leaks"] = len(exp_leaks)
            failures += [f"canary in exported payload: {c[:6]}..." for c in exp_leaks]

            # ---------------------------------------------------------------- collector latency (in process)
            diffs: list[float] = []
            per_payload: dict[int, tuple[list[float], list[float]]] = {}
            noop = obs.NoopTracer()
            noop_events: list[list[dict]] | None = None
            for run_i in range(3):
                st_noop, st_rec = _fresh_store(tmp, f"lat_noop{run_i}"), _fresh_store(tmp, f"lat_rec{run_i}")
                c_noop, c_rec = Collector(st_noop), Collector(st_rec)
                rec_l = obs.RecordingTracer()
                events_this_run = []
                i = 0
                for s in sessions:
                    for payload in s.payloads:
                        obs.set_tracer(noop)
                        t0 = time.perf_counter()
                        ev = c_noop.handle(payload, developer=s.developer, project=s.project, share=s.share)
                        t1 = time.perf_counter()
                        obs.set_tracer(rec_l)
                        c_rec.handle(payload, developer=s.developer, project=s.project, share=s.share)
                        t2 = time.perf_counter()
                        events_this_run.append([e.to_dict() for e in ev])
                        a, b = per_payload.setdefault(i, ([], []))
                        a.append((t1 - t0) * 1000.0)
                        b.append((t2 - t1) * 1000.0)
                        i += 1
                if noop_events is None:
                    noop_events = events_this_run
                st_noop.close()
                st_rec.close()
            for a, b in per_payload.values():
                diffs.append(statistics.median(b) - statistics.median(a))
            metrics["collector_added_p95_ms"] = round(p95(diffs), 4)
            if noop_events != reference_events:
                failures.append("traced replay stored different events than the Noop replay")

            # ---------------------------------------------------------------- backend failure modes
            errors = 0
            fault_ok = 0
            fault_total = 0
            for mode in FAULT_MODES + ("sdk_fail_all",):
                if mode == "sdk_fail_all":
                    failing = _CountingFailClient()
                    tracer: Any = obs.LangfuseTracer(failing)
                else:
                    tracer = obs.RecordingTracer(fail=mode)
                obs.set_tracer(tracer)
                try:
                    got = _replay(_fresh_store(tmp, f"fault_{mode}"), sessions)
                except Exception as exc:  # noqa: BLE001
                    errors += 1
                    failures.append(f"fault {mode}: replay raised {type(exc).__name__}: {exc}")
                    got = []
                for ref, g in zip(noop_events or [], got):
                    parity.check(ref == g, f"fault {mode}: stored events differ")
                results = _run_calls(tool, new_servers(), calls)
                for b, r in zip(baseline, results):
                    if r["exception"] or r["is_error"]:
                        errors += 1
                        failures.append(f"fault {mode}: {r['tool']} raised {r['exception'] or r['text'][:80]}")
                        continue
                    if b["tool"] == "rate_answer":
                        continue
                    same = _normalise(b["text"]) == _normalise(r["text"])
                    parity.check(same, f"fault {mode}: {b['tool']} output changed")
                    errors += 0 if same else 1
                tracer.flush(0.5)
                st = tracer.stats()
                injected = failing.raised if mode == "sdk_fail_all" else tracer.faults_injected
                fault_total += 1
                if injected >= 1 and st["backend_errors"] >= injected:
                    fault_ok += 1
                else:
                    failures.append(f"fault {mode}: injected {injected}, counted {st['backend_errors']}")
            metrics["user_visible_errors_under_backend_failure"] = errors
            metrics["output_parity_under_failure"] = parity.ratio
            metrics["failures_counted"] = fault_ok / fault_total
            failures += parity.failures

            # ---------------------------------------------------------------- feedback (rate_answer)
            metrics["feedback_ok"] = _feedback(tool, servers, failures, all_recs)

            # ---------------------------------------------------------------- noop overhead
            obs.set_tracer(noop)
            d = {"x": 1}
            batch_means = []
            for _ in range(200):
                t0 = time.perf_counter_ns()
                for _ in range(1000):
                    with noop.span("search.ask") as s:
                        s.update(output=d)
                batch_means.append((time.perf_counter_ns() - t0) / 1000 / 1000.0)
            metrics["noop_span_overhead_p95_us"] = round(p95(batch_means), 4)

            # ---------------------------------------------------------------- purge
            _purge_metrics(metrics, failures)

            # ---------------------------------------------------------------- MCP latency with a hung backend
            # last: the real SDK leaves exporter threads retrying against the (then closed) hung server
            metrics["mcp_added_p95_ms_hung_backend"] = _mcp_hung(tool, servers["priya"], failures)

            _close_stores()
        # ------------------------------------------------------------------- whole-eval span hygiene
        problems = [p for r in all_recs for p in _span_problems(r)]
        metrics["orphan_or_unclosed_spans"] = len(problems)
        failures += problems[:10]
        metrics["trace_field_accuracy"] = fields.ratio
        failures += fields.failures
    finally:
        _close_stores()
        tool.close()
        obs.set_tracer(None)
    metrics["field_checks"] = fields.total
    metrics["payloads"] = n_payloads
    metrics["failures"] = failures
    return metrics


class _CountingFailClient(FakeLangfuseClient):
    """FakeLangfuseClient whose every method raises, counting each raise (the injected faults)."""

    def __init__(self) -> None:
        super().__init__(fail_all=True)
        self.raised = 0
        self._raise_lock = threading.Lock()

    def _count(self, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
        try:
            return fn(*a, **kw)
        except RuntimeError:
            with self._raise_lock:
                self.raised += 1
            raise

    def start_as_current_observation(self, **kw: Any) -> Any:
        return self._count(super().start_as_current_observation, **kw)

    def propagate_attributes(self, **kw: Any) -> Any:
        return self._count(super().propagate_attributes, **kw)

    def create_score(self, **kw: Any) -> Any:
        return self._count(super().create_score, **kw)

    def flush(self) -> Any:
        return self._count(super().flush)

    def shutdown(self) -> Any:
        return self._count(super().shutdown)


def _feedback(tool: Tool, servers: dict[str, Any], failures: list[str], all_recs: list) -> float:
    import hashlib

    c = Checks()
    rec = obs.RecordingTracer()
    all_recs.append(rec)
    obs.set_tracer(rec)
    text, _ = tool.call(servers["rohit"], "ask_team_memory", {"question": "How did Sunil implement JWT authentication?"})
    m = re.search(r"trace: ([0-9a-f]{32})", text)
    tid = m.group(1) if m else ""
    expected_id = hashlib.sha256(f"{tid}:helpful:rohit".encode()).hexdigest()[:32]
    r1 = _parse_result(tool.call(servers["rohit"], "rate_answer", {"trace_id": tid, "helpful": True})[0])
    c.check(r1 == {"ok": True, "trace_id": tid, "helpful": True} and len(rec.scores) == 1
            and rec.scores[0].trace_id == tid and rec.scores[0].value is True
            and rec.scores[0].data_type == "BOOLEAN" and rec.scores[0].metadata == {"rater": "rohit"}
            and rec.scores[0].score_id == expected_id, f"valid rating: {r1} {rec.scores}")
    r2 = _parse_result(tool.call(servers["rohit"], "rate_answer", {"trace_id": tid, "helpful": False})[0])
    c.check(r2.get("ok") is True and len(rec.scores) == 2 and rec.scores[1].score_id == expected_id
            and rec.scores[1].value is False, f"re-rating: {r2}")
    r3 = _parse_result(tool.call(servers["rohit"], "rate_answer", {"trace_id": "ZZ" * 16, "helpful": True})[0])
    c.check(r3 == {"ok": False, "error": "invalid trace_id"} and len(rec.scores) == 2, f"invalid id: {r3}")
    obs.set_tracer(obs.NoopTracer())
    r4 = _parse_result(tool.call(servers["rohit"], "rate_answer", {"trace_id": tid, "helpful": True})[0])
    c.check(r4 == {"ok": False, "error": "feedback not recorded: tracing is disabled"} and len(rec.scores) == 2,
            f"disabled: {r4}")
    failures += c.failures
    return c.ratio


def _mcp_hung(tool: Tool, server: Any, failures: list[str]) -> float:
    try:
        import langfuse  # noqa: F401
    except ImportError:
        failures.append("langfuse SDK missing: pip install -e .[obs]")
        return float("inf")
    noop = obs.NoopTracer()
    with HungServer() as hung:
        # a unique public key: the SDK keeps one resource manager (and base_url) per key
        sdk = obs.LangfuseTracer(public_key=f"pk-lf-eval-{os.urandom(4).hex()}", secret_key=TEST_SECRET_KEY,
                                 base_url=hung.base_url, timeout_s=1)
        diffs = []
        args = {"query": "database connection timeout"}
        for i in range(5):  # warm-up (SDK lazy init, caches)
            obs.set_tracer(sdk)
            tool.call(server, "search_team_memory", args)
        for i in range(50):
            obs.set_tracer(noop)
            t0 = time.perf_counter()
            tool.call(server, "search_team_memory", args)
            t1 = time.perf_counter()
            obs.set_tracer(sdk)
            tool.call(server, "search_team_memory", args)
            t2 = time.perf_counter()
            diffs.append(((t2 - t1) - (t1 - t0)) * 1000.0)
        obs.set_tracer(noop)
        sdk.shutdown(0.3)
    return round(p95(diffs), 4)


def _purge_metrics(metrics: dict[str, Any], failures: list[str]) -> None:
    cutoff = PURGE_NOW - timedelta(days=10)
    young_deleted = 0
    dry_run_deletes = 0
    outputs: list[str] = []
    sc = Checks()

    def purge(srv: FakeLangfuseServer, secret: str = TEST_SECRET_KEY, **kw: Any) -> obs.PurgeResult:
        kw.setdefault("now", PURGE_NOW)
        kw.setdefault("sleep", lambda s: None)
        res = obs.purge_traces(kw.pop("days", 10), base_url=kw.pop("base_url", None) or srv.base_url,
                               public_key=TEST_PUBLIC_KEY, secret_key=secret, **kw)
        outputs.append(json.dumps(res.to_dict()))
        return res

    def seed(srv: FakeLangfuseServer, starts: list[datetime]) -> dict[str, datetime]:
        out = {}
        for i, start in enumerate(starts):
            tid = f"{i:032x}"
            srv.add_trace(tid, start, observations=2, scores=1)
            out[tid] = start
        return out

    def young_hits(srv: FakeLangfuseServer, starts: dict[str, datetime]) -> int:
        deleted = {t for batch in srv.delete_requests for t in batch}
        return sum(1 for t in deleted if t in starts and starts[t] >= cutoff)

    rng = random.Random(10)
    big = [PURGE_NOW - timedelta(seconds=rng.uniform(0, 30 * 86400)) for _ in range(1196)]
    big += [cutoff - timedelta(seconds=1), cutoff, cutoff + timedelta(seconds=1), cutoff - timedelta(milliseconds=1)]

    # 1. normal, 1,200 traces, page 100, batch 100
    with FakeLangfuseServer() as srv:
        starts = seed(srv, big)
        old = {t for t, s in starts.items() if s < cutoff}
        res = purge(srv, page_size=100, batch_size=100)
        requested = {t for batch in srv.delete_requests for t in batch}
        metrics["purge_old_recall"] = len(old & requested) / len(old)
        young_deleted += young_hits(srv, starts)
        sc.check(res.exit_code == 0 and res.delete_requested == len(old) and res.eligible == len(old),
                 f"normal: {res.to_dict()}")
        # idempotent second run
        res2 = purge(srv, page_size=100, batch_size=100)
        sc.check(res2.exit_code == 0 and res2.delete_requested == 0, f"second run: {res2.to_dict()}")
        young_deleted += young_hits(srv, starts)

    # 2. the server ignores toStartTime
    with FakeLangfuseServer(ignore_to_start_time=True) as srv:
        starts = seed(srv, big[:150] + big[-4:])
        old = {t for t, s in starts.items() if s < cutoff}
        res = purge(srv, page_size=50, batch_size=40)
        sc.check(res.exit_code == 0 and res.delete_requested == len(old)
                 and res.skipped_young == len(starts) - len(old), f"filter ignored: {res.to_dict()}")
        young_deleted += young_hits(srv, starts)

    # 3. asynchronous delete: deleted ids stay listed once more
    with FakeLangfuseServer(async_delete=True) as srv:
        starts = seed(srv, [PURGE_NOW - timedelta(days=d) for d in (15, 16, 17, 2)])
        r1, r2, r3 = purge(srv), purge(srv), purge(srv)
        sc.check((r1.delete_requested, r2.delete_requested, r3.delete_requested) == (3, 3, 0)
                 and {r1.exit_code, r2.exit_code, r3.exit_code} == {0}, "async delete re-list")
        young_deleted += young_hits(srv, starts)

    # 4. 429 with Retry-After, then 503 -> ok
    with FakeLangfuseServer() as srv:
        starts = seed(srv, [PURGE_NOW - timedelta(days=20), PURGE_NOW - timedelta(days=1)])
        srv.script[("GET", "/api/public/v2/observations")] = [(429, {"Retry-After": "3"})]
        srv.script[("DELETE", "/api/public/traces")] = [503]
        sleeps: list[float] = []
        res = purge(srv, sleep=sleeps.append)
        sc.check(res.exit_code == 0 and res.delete_requested == 1 and sleeps == [3.0, 0.5],
                 f"429/503: {res.to_dict()} sleeps={sleeps}")
        young_deleted += young_hits(srv, starts)

    # 5. 401: wrong secret -> exit 2, nothing deleted
    with FakeLangfuseServer() as srv:
        seed(srv, [PURGE_NOW - timedelta(days=20)])
        res = purge(srv, secret="sk-lf-wrong-secret-000")
        sc.check(res.exit_code == 2 and res.delete_requested == 0 and srv.delete_requests == [],
                 f"401: {res.to_dict()}")
        sc.check("sk-lf-wrong-secret-000" not in outputs[-1], "wrong secret echoed in purge output")

    # 6. unreachable -> exit 3
    res = obs.purge_traces(10, base_url=f"http://127.0.0.1:{closed_port()}", public_key=TEST_PUBLIC_KEY,
                           secret_key=TEST_SECRET_KEY, now=PURGE_NOW, sleep=lambda s: None, timeout_s=5)
    outputs.append(json.dumps(res.to_dict()))
    sc.check(res.exit_code == 3 and res.pages == 0, f"unreachable: {res.to_dict()}")

    # 7. one batch fails persistently -> exit 4, other batches done
    with FakeLangfuseServer() as srv:
        starts = seed(srv, [PURGE_NOW - timedelta(days=d) for d in (20, 21, 22, 23, 24, 25, 3)])
        old_sorted = sorted((s, t) for t, s in starts.items() if s < cutoff)
        srv.fail_delete_ids = {old_sorted[2][1]}
        res = purge(srv, batch_size=2)
        sc.check(res.exit_code == 4 and res.batches_failed == 1 and res.batches_ok == 2
                 and res.delete_requested == 4, f"partial: {res.to_dict()}")
        young_deleted += young_hits(srv, starts)

    # 8. dry run: no DELETE at all
    with FakeLangfuseServer() as srv:
        starts = seed(srv, big[:120])
        res = purge(srv, dry_run=True, page_size=50)
        dry_run_deletes = len(srv.requests_to("DELETE", "/api/public/traces"))
        old = sum(1 for s in starts.values() if s < cutoff)
        sc.check(res.exit_code == 0 and res.eligible == old and res.delete_requested == 0, f"dry run: {res.to_dict()}")

    sc.check(not any(TEST_SECRET_KEY in o for o in outputs), "secret key in purge output")
    metrics["purge_young_deleted"] = young_deleted
    metrics["purge_dry_run_deletes"] = dry_run_deletes
    metrics["purge_scenarios_ok"] = sc.ratio
    failures += sc.failures


def _import_check(tmp: Path, failures: list[str]) -> int:
    env = _sub_env(tmp, tmp / "imp.db")
    p = subprocess.run([sys.executable, "-c", _IMPORT_CHECK], capture_output=True, text=True, cwd=ROOT, env=env,
                       timeout=120)
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        failures.append(f"import check crashed: {p.stderr[-300:]}")
        return 99
    if out["bad"] or out["backend"] != "noop":
        failures.append(f"unconfigured process imported {out['bad']} (backend {out['backend']})")
    return len(out["bad"]) + (out["backend"] != "noop")


def _process_latency(tmp: Path, metrics: dict[str, Any], failures: list[str]) -> None:
    plain_db, conf_db = tmp / "proc_plain.db", tmp / "proc_conf.db"
    with FakeLangfuseServer() as srv:
        plain = _sub_env(tmp, plain_db)
        conf = _sub_env(tmp, conf_db, LANGFUSE_PUBLIC_KEY=TEST_PUBLIC_KEY, LANGFUSE_SECRET_KEY=TEST_SECRET_KEY,
                        LANGFUSE_BASE_URL=srv.base_url)
        for env in (plain, conf):  # warm-up: file cache, .pyc
            _run_hook(env, _hook_payload("sess-warm", 0))
        diffs = []
        for i in range(30):
            if i % 2 == 0:
                tp, cp, _ = _run_hook(plain, _hook_payload("sess-proc", i))
                tc, cc, out = _run_hook(conf, _hook_payload("sess-proc", i))
            else:
                tc, cc, out = _run_hook(conf, _hook_payload("sess-proc", i))
                tp, cp, _ = _run_hook(plain, _hook_payload("sess-proc", i))
            if cp or cc or out:
                failures.append(f"hook process exit {cp}/{cc} stdout={out[:40]!r}")
            diffs.append(tc - tp)
        metrics["collector_process_added_p95_ms"] = round(p95(diffs), 2)
        metrics["collector_process_added_median_ms"] = round(statistics.median(diffs), 2)
        spans_seen = sum(1 for o in srv.observations.values() if o.get("name") == "collector.hook")
        if spans_seen < 31:
            failures.append(f"configured hook processes exported only {spans_seen} collector.hook spans")

    def added(base_url: str, label: str) -> float:
        db = tmp / f"proc_{label}.db"
        env = _sub_env(tmp, db, LANGFUSE_PUBLIC_KEY=TEST_PUBLIC_KEY, LANGFUSE_SECRET_KEY=TEST_SECRET_KEY,
                       LANGFUSE_BASE_URL=base_url, TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS="250")
        plain_env = _sub_env(tmp, tmp / f"proc_{label}_plain.db")
        out = []
        for i in range(5):
            tp, _, _ = _run_hook(plain_env, _hook_payload(f"sess-{label}", i))
            tb, code, stdout = _run_hook(env, _hook_payload(f"sess-{label}", i))
            if code != 0 or stdout:
                failures.append(f"{label} hook: exit {code} stdout={stdout[:40]!r}")
            out.append(tb - tp)
        stored = _events_in(db, f"sess-{label}")
        if stored != 5:
            failures.append(f"{label} backend: {stored}/5 events stored")
        return round(statistics.median(out), 2)

    with HungServer() as hung:
        metrics["hung_backend_added_wall_ms"] = added(hung.base_url, "hung")
    metrics["refused_backend_added_wall_ms"] = added(f"http://127.0.0.1:{closed_port()}", "refused")
