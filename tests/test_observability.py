"""Unit tests for team_memory.observability (docs/PLAN.md §10.1-10.8). No live Langfuse: fakes only."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import enum
import inspect
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from team_memory import cli, collector, dummy_data, observability as obs
from team_memory.collector import Collector, load_dummy_sessions
from team_memory.extractor import extract_all
from team_memory.models import Event
from team_memory.store import Store
from tests.obs_fakes import (TEST_PUBLIC_KEY, TEST_SECRET_KEY, FakeLangfuseClient, FakeLangfuseServer, HungServer,
                             closed_port, strings_in)

ROOT = Path(__file__).resolve().parents[1]
GH = "ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"          # planted dummy-data canary (github_token)
STRIPE = "sk_live_51HxYzAbCdEfGhIjKlMnOp"               # planted dummy-data canary (stripe_key)
CANARIES = dummy_data.PLANTED_SECRETS


def leaked(strings, secrets=(GH, STRIPE)) -> list[str]:
    blob = "\n".join(strings)
    return [s for s in secrets if s in blob or s[:12] in blob]


@pytest.fixture
def rec():
    t = obs.RecordingTracer()
    obs.set_tracer(t)
    return t


@pytest.fixture
def fake_server():
    with FakeLangfuseServer() as srv:
        yield srv


def light(base_url: str, tmp_path: Path, **kw) -> obs.LightTracer:
    return obs.LightTracer(public_key=TEST_PUBLIC_KEY, secret_key=TEST_SECRET_KEY, base_url=base_url,
                           failure_log=tmp_path / "obs_failures.jsonl", **kw)


def configured_env(base_url: str = "http://127.0.0.1:3000", **extra: str) -> dict[str, str]:
    env = {"LANGFUSE_PUBLIC_KEY": TEST_PUBLIC_KEY, "LANGFUSE_SECRET_KEY": TEST_SECRET_KEY,
           "LANGFUSE_BASE_URL": base_url}
    env.update(extra)
    return env


def _subprocess_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGFUSE_") and k != "TEAM_MEMORY_TRACING"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env.update(extra)
    return env


# --------------------------------------------------------------------------- defaults / selection
def test_default_is_noop_and_noop_is_inert():
    t = obs.get_tracer()
    assert isinstance(t, obs.NoopTracer) and t.enabled is False and t.backend == "noop"
    with t.span("search.ask", input={"q": GH}) as s:
        s.update(output="x", metadata={"a": 1})
        s.score("helpful", True)
        assert s.trace_id is None and s.span_id is None
    assert t.score_trace("0" * 32, "helpful", True) is False
    assert t.flush() is True and t.shutdown() is True
    assert t.stats()["spans_started"] == 0
    assert obs.current_trace_id() is None


def test_set_tracer_returns_previous_and_none_reselects(rec):
    other = obs.RecordingTracer()
    assert obs.set_tracer(other) is rec
    assert obs.get_tracer() is other
    obs.set_tracer(None)
    assert isinstance(obs.get_tracer(), obs.NoopTracer)  # conftest: TEAM_MEMORY_TRACING=off


@pytest.mark.parametrize("env,reason", [
    ({}, "not configured"),
    ({"TEAM_MEMORY_TRACING": "off", **configured_env()}, "disabled"),
    ({"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}, "incomplete config: missing LANGFUSE_BASE_URL"),
    ({"LANGFUSE_BASE_URL": "http://x"}, "incomplete config: missing LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY"),
    (configured_env(TEAM_MEMORY_TRACE_RETENTION_DAYS="0"), "invalid TEAM_MEMORY_TRACE_RETENTION_DAYS"),
    (configured_env(TEAM_MEMORY_TRACE_RETENTION_DAYS="3651"), "invalid TEAM_MEMORY_TRACE_RETENTION_DAYS"),
    (configured_env(TEAM_MEMORY_TRACE_MAX_FIELD_BYTES="100"), "invalid TEAM_MEMORY_TRACE_MAX_FIELD_BYTES"),
    (configured_env(TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS="abc"), "invalid TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS"),
    (configured_env(TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS="9000"), "invalid TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS"),
    (configured_env(TEAM_MEMORY_TRACE_ENVIRONMENT="langfuse-prod"), "invalid TEAM_MEMORY_TRACE_ENVIRONMENT"),
    (configured_env(TEAM_MEMORY_TRACE_ENVIRONMENT="Prod"), "invalid TEAM_MEMORY_TRACE_ENVIRONMENT"),
    (configured_env(TEAM_MEMORY_TRACING="maybe"), "invalid TEAM_MEMORY_TRACING"),
])
def test_select_tracer_noop_reasons(env, reason, capsys):
    obs._reset_warnings()
    tracer, why = obs.select_tracer(env, "short")
    assert isinstance(tracer, obs.NoopTracer) and why == reason
    out = capsys.readouterr()
    assert out.out == ""
    if reason.startswith(("incomplete", "invalid")):
        assert out.err.count("tracing disabled") == 1


def test_select_tracer_short_is_light_and_host_alias(tmp_path):
    env = {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk", "LANGFUSE_HOST": "http://localhost:3000/",
           "TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS": "300", "TEAM_MEMORY_TRACE_ENVIRONMENT": "ci_env-1"}
    tracer, why = obs.select_tracer(env, "short")
    assert isinstance(tracer, obs.LightTracer) and why == "configured"
    assert tracer.base_url == "http://127.0.0.1:3000" and tracer.flush_timeout_s == 0.3
    assert tracer.environment == "ci_env-1"


def test_package_missing_noop_one_warning_status_and_cli_exit_1(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "langfuse", None)
    for k, v in configured_env(f"http://127.0.0.1:{closed_port()}").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TEAM_MEMORY_TRACING", "auto")
    obs._reset_warnings()
    obs.set_tracer(None)
    tracers = {id(obs.get_tracer()) for _ in range(100)}
    for _ in range(100):
        t, why = obs.select_tracer(os.environ, "long")
        assert isinstance(t, obs.NoopTracer) and why == "langfuse package not installed"
    assert len(tracers) == 1 and isinstance(obs.get_tracer(), obs.NoopTracer)
    err = capsys.readouterr()
    assert err.out == "" and err.err.count("'langfuse' package is missing") == 1
    assert obs.status()["reason"] == "langfuse package not installed"
    assert cli.main(["obs-status"]) == 1
    assert json.loads(capsys.readouterr().out)["backend"] == "noop"


def test_normalize_base_url():
    assert obs.normalize_base_url(" http://localhost:3000/ ") == "http://127.0.0.1:3000"
    assert obs.normalize_base_url("https://LOCALHOST/lf/") == "https://127.0.0.1/lf"
    assert obs.normalize_base_url("https://langfuse.example.com") == "https://langfuse.example.com"


# --------------------------------------------------------------------------- scrub (§10.2)
class Color(enum.Enum):
    RED = "red"


@dataclasses.dataclass
class Point:
    x: int
    label: str


class BadRepr:
    def __repr__(self):
        raise RuntimeError("no repr")


def test_scrub_json_safe_conversions():
    cyc: dict = {"a": 1}
    cyc["self"] = cyc
    ev = Event(session_id="s", developer_id="d", project="p", type="prompt", content=f"token {GH}")
    value = {
        "set": {3, 1, 2}, "bytes": b"secret-bytes", "dt": datetime(2026, 1, 2, 3, 4, 5),
        "date": date(2026, 1, 2), "enum": Color.RED, "dc": Point(1, "p"), "event": ev, "cyc": cyc,
        "nan": float("nan"), "inf": float("-inf"), "tuple": (1, 2), "bad": BadRepr(), 7: "int key",
        "deep": [[[[[[[[[[["x"]]]]]]]]]]],
    }
    out, kinds = obs.scrub(value)
    json.dumps(out)  # JSON-safe
    assert out["set"] == [1, 2, 3] and out["bytes"] == "<bytes len=12>"
    assert out["dt"] == "2026-01-02T03:04:05+00:00" and out["date"] == "2026-01-02"
    assert out["enum"] == "red" and out["dc"] == {"x": 1, "label": "p"}
    assert out["event"]["content"] == "token [REDACTED:github_token]"
    assert out["cyc"]["self"] == "<cycle>" and out["nan"] == "nan" and out["inf"] == "-inf"
    assert out["tuple"] == [1, 2] and out["bad"] == "<unserialisable>" and out["7"] == "int key"
    assert "<max depth>" in json.dumps(out["deep"])
    assert kinds == Counter({"github_token": 1})


def test_scrub_size_limits_items_keys_and_strings():
    out, _ = obs.scrub({"l": list(range(150)), "d": {f"k{i}": i for i in range(250)}})
    assert len(out["l"]) == 101 and out["l"][-1] == "…[+50 items]"
    assert len(out["d"]) == 201 and out["d"]["…"] == "[+50 keys]"
    big = "a" * (1024 * 1024)
    s, _ = obs.scrub(big)
    assert len(s.encode()) <= 32768 + len("…[truncated 9999999 bytes]".encode()) and s.endswith("bytes]")


def test_secret_straddling_the_cut_leaves_no_fragment():
    text = "x" * (32768 - 10) + " " + GH + " tail"
    out, kinds = obs.scrub(text)
    assert kinds["github_token"] == 1
    for i in range(len(GH) - 11):
        assert GH[i:i + 12] not in out


def test_scrub_sanitises_nul_and_surrogates_and_keys():
    out, kinds = obs.scrub({f"api_key={STRIPE}": "a\x00b\ud800c"})
    (key, value), = out.items()
    assert STRIPE not in key and "stripe_key" in kinds
    assert value == "a\ufffdb\ufffdc"


def test_scrub_multibyte_truncation_on_char_boundary():
    out, _ = obs.scrub("é" * 40000, max_field_bytes=1024)
    head = out.split("…[truncated")[0]
    assert len(head.encode()) <= 1024 and set(head) == {"é"}


# --------------------------------------------------------------------------- spans
def test_secrets_redacted_everywhere(rec):
    with pytest.raises(ValueError):
        # note: redact.py's patterns need a word boundary, so "k_ghp_..." would NOT be caught (redact limitation)
        with rec.span("search.ask", input={f"k:{GH}": GH}, metadata={"m": STRIPE}, user_id=f"u {GH}",
                      session_id=f"token={STRIPE}", tags=[f"t {GH}"]) as s:
            s.update(output=[GH], metadata={GH: 1}, status_message=GH)
            assert rec.score_trace(s.trace_id, "helpful", True, comment=f"note {GH}", metadata={"x": STRIPE})
            raise ValueError(f"boom {GH}")
    assert leaked(rec.payload_strings()) == []
    root = rec.roots()[0]
    assert root.metadata["obs.redactions"]["github_token"] >= 5 and root.level == "ERROR"
    assert root.status_message.startswith("ValueError: boom [REDACTED:github_token]")
    assert rec.stats()["redactions"]["github_token"] >= 6


def test_exception_recorded_and_same_object_reraised(rec):
    err = KeyError("missing")
    with pytest.raises(KeyError) as caught:
        with rec.span("search.search") as s:
            inner = s
            raise err
    assert caught.value is err
    span = rec.roots()[0]
    assert span.level == "ERROR" and span.status_message == "KeyError: 'missing'" and span.end_ns is not None
    assert obs.current_trace_id() is None
    assert inner.update(output=1) is None  # updating an ended span is a silent no-op
    for exc_type in (KeyboardInterrupt, SystemExit):
        with pytest.raises(exc_type):
            with rec.span("search.rank"):
                raise exc_type()
    assert [s.level for s in rec.roots()] == ["ERROR"] * 3


def test_nesting_parentage_and_trace_attributes(rec):
    with rec.span("mcp.ask_team_memory", user_id="priya", session_id="mcp:priya", tags=["mcp"]) as root:
        assert obs.current_trace_id() == root.trace_id
        with rec.span("search.ask", user_id="rohit", session_id="other", tags=["x"]) as child:
            with rec.span("search.rank") as grandchild:
                pass
    spans = {s.name: s for s in rec.spans}
    assert spans["search.ask"].parent_id == spans["mcp.ask_team_memory"].span_id
    assert spans["search.rank"].parent_id == spans["search.ask"].span_id
    assert len({s.trace_id for s in rec.spans}) == 1
    assert spans["search.ask"].user_id is None and spans["search.ask"].session_id is None
    assert spans["mcp.ask_team_memory"].user_id == "priya" and spans["mcp.ask_team_memory"].tags == ["mcp"]
    assert len(root.trace_id) == 32 and len(child.span_id) == 16 and grandchild.trace_id == root.trace_id
    with rec.span("search.ask") as direct:
        pass
    assert rec.roots()[-1].span_id == direct.span_id and direct.trace_id != root.trace_id


def test_threads_start_new_roots_and_asyncio_inherits(rec):
    def worker():
        with rec.span("search.rank"):
            pass

    with rec.span("search.ask"):
        t = threading.Thread(target=worker)
        t.start()
        t.join()

        async def child():
            with rec.span("search.search"):
                pass

        asyncio.run(child())  # asyncio.run copies the current context
    names = {s.name: s for s in rec.spans}
    assert names["search.rank"].parent_id is None
    assert names["search.search"].parent_id == names["search.ask"].span_id


def test_update_merges_metadata_and_model_only_for_generation(rec):
    with rec.span("extractor.llm", as_type="generation", metadata={"a": 1}) as g:
        g.update(metadata={"b": 2}, model="m1", usage={"input": 3, "bad": "x", "flag": True})
        g.update(metadata={"a": 9}, level="WARNING")
    with rec.span("search.rank", as_type="retriever") as s:
        s.update(model="m2", usage={"input": 1}, level="NOPE")
    gen, ret = rec.spans
    assert gen.metadata == {"a": 9, "b": 2} and gen.model == "m1" and gen.usage == {"input": 3}
    assert gen.level == "WARNING"
    assert ret.model is None and ret.usage is None and ret.level == "DEFAULT"


def test_recording_rejects_unknown_names_other_tracers_coerce(tmp_path):
    rec = obs.RecordingTracer()
    with pytest.raises(ValueError):
        rec.span("nope.unknown")
    with pytest.raises(ValueError):
        rec.span("search.ask", as_type="weird")
    lt = light("http://127.0.0.1:9", tmp_path)
    with lt.span("nope.unknown", as_type="weird") as s:
        assert s.span_id is not None
    assert lt.stats()["backend_errors"] == 2 and lt._buffer[0]["name"] == "nope.unknown"


def test_huge_observation_is_replaced_by_preview(rec):
    payload = {f"k{i}": "v" * 30000 for i in range(12)}  # ~360 KB after per-field caps
    with rec.span("search.search", input=payload) as s:
        s.update(output=payload)
    span = rec.spans[0]
    assert span.input["_truncated"] is True and len(span.input["preview"].encode()) <= 32 * 1024
    assert span.output["_truncated"] is True and rec.stats()["truncations"] >= 1


def test_spans_after_shutdown_are_noops_and_shutdown_idempotent(rec):
    assert rec.shutdown() is True and rec.shutdown() is True
    with rec.span("search.ask") as s:
        assert s.trace_id is None
    assert rec.spans == [] and rec.score_trace("0" * 32, "x", 1) is False


def test_score_trace_validation_and_types(rec):
    tid = "a" * 32
    assert rec.score_trace("not-a-trace", "helpful", True) is False
    assert rec.score_trace(tid, "helpful", True, score_id="abc") is True
    assert rec.score_trace(tid, "rating", 3) is True
    assert rec.score_trace(tid, "label", "good") is True
    assert rec.score_trace(tid, "rating", float("nan")) is False
    assert rec.score_trace(tid, "obj", object()) is False
    assert [(s.data_type, s.value) for s in rec.scores] == [("BOOLEAN", True), ("NUMERIC", 3.0),
                                                            ("CATEGORICAL", "good")]
    assert rec.scores[0].score_id == "abc" and len(rec.scores[1].score_id) == 32


@pytest.mark.parametrize("fault", ["enter", "update", "exit", "score", "flush"])
def test_backend_faults_never_reach_the_caller(fault, capsys):
    t = obs.RecordingTracer(fail=fault)
    with t.span("search.ask", input={"q": 1}) as s:
        s.update(output=2)
        s.score("helpful", True)
        result = "normal"
    assert result == "normal"
    assert t.flush() is (fault != "flush")
    st = t.stats()
    assert st["backend_errors"] >= 1 and st["backend_errors"] >= t.faults_injected >= 1
    assert capsys.readouterr().out == ""
    with pytest.raises(ZeroDivisionError):  # the caller's own exception still propagates
        with t.span("search.ask"):
            1 / 0


def test_flush_delay_sets_flush_timed_out():
    t = obs.RecordingTracer(flush_delay_s=0.2)
    assert t.flush(0.05) is False and obs.flush_timed_out() is True
    assert obs.RecordingTracer().flush(0.05) is True and obs.flush_timed_out() is False


def test_module_shutdown_never_creates_a_tracer():
    obs.set_tracer(None)
    assert obs.shutdown() is True and obs._SINGLETON["tracer"] is None


def test_no_store_access_ast():
    tree = ast.parse((ROOT / "src" / "team_memory" / "observability.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("store"):
            assert {a.name for a in node.names} <= {"sanitize_text", "sanitize_obj"}
        if isinstance(node, ast.Import):
            assert not any(a.name.endswith(".store") or a.name == "store" for a in node.names)
        if isinstance(node, ast.Name):
            assert node.id not in {"StoreAPI", "Store", "open_store", "PgStore"}
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"StoreAPI", "open_store", "visible_sql", "add_developer"}


# --------------------------------------------------------------------------- LightTracer (OTLP/JSON)
def test_light_one_otlp_post_per_flush_with_auth_header_and_valid_otlp(fake_server, tmp_path):
    t = light(fake_server.base_url.replace("127.0.0.1", "localhost"), tmp_path)
    assert t.base_url == fake_server.base_url  # localhost rewritten to 127.0.0.1
    with t.span("collector.hook", input={"x": f"token {GH}"}, user_id="rohit", session_id="s1",
                tags=["collector", "Stop"]) as root:
        with t.span("search.rank", as_type="retriever") as child:
            child.update(output={"ok": True})
        root.score("helpful", True, comment=f"pw {STRIPE}")
    assert t.flush() is True
    posts = fake_server.requests_to("POST", "/api/public/otel/v1/traces")
    scores = fake_server.requests_to("POST", "/api/public/scores")
    assert len(posts) == 1 and len(scores) == 1
    hdr = posts[0]["headers"]
    assert hdr["x-langfuse-ingestion-version"] == "4" and hdr["authorization"].startswith("Basic ")
    body = json.loads(posts[0]["body"])
    spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"]
    by_name = {s["name"]: s for s in spans}
    assert len(by_name["collector.hook"]["traceId"]) == 32 and len(by_name["collector.hook"]["spanId"]) == 16
    assert by_name["search.rank"]["parentSpanId"] == by_name["collector.hook"]["spanId"]
    assert int(by_name["collector.hook"]["endTimeUnixNano"]) >= int(by_name["collector.hook"]["startTimeUnixNano"])
    assert int(by_name["collector.hook"]["startTimeUnixNano"]) > 1.7e18
    assert leaked(fake_server.bodies()) == []
    stored = {o["name"]: o for o in fake_server.observations.values()}
    assert stored["collector.hook"]["userId"] == "rohit" and stored["collector.hook"]["sessionId"] == "s1"
    assert stored["collector.hook"]["isRootObservation"] and stored["search.rank"]["type"] == "RETRIEVER"
    assert stored["collector.hook"]["tags"] == ["collector", "Stop"]
    assert stored["collector.hook"]["metadata"]["obs.redactions"] == {"github_token": 1, "stripe_key": 1} or \
        stored["collector.hook"]["metadata"]["obs.redactions"]["github_token"] == 1
    assert t.flush() is True and len(fake_server.requests_to("POST", "/api/public/otel/v1/traces")) == 1


def test_light_http_500_counts_export_error(fake_server, tmp_path):
    fake_server.script[("POST", "/api/public/otel/v1/traces")] = [500]
    t = light(fake_server.base_url, tmp_path)
    with t.span("collector.hook"):
        pass
    assert t.flush() is False
    st = t.stats()
    assert st["export_errors"] == 1 and st["dropped"] == 1 and "HTTP 500" in st["last_error"]
    lines = (tmp_path / "obs_failures.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["dropped"] == 1


def test_light_hung_server_times_out_and_logs_one_failure(tmp_path):
    with HungServer() as hung:
        t = light(hung.base_url, tmp_path, flush_timeout_ms=250)
        with t.span("collector.hook", input={"q": GH}):
            pass
        start = time.perf_counter()
        ok = t.flush(t.flush_timeout_s)
        elapsed = time.perf_counter() - start
    assert ok is False and elapsed < 0.25 + 0.1 and obs.flush_timed_out() is True
    lines = (tmp_path / "obs_failures.jsonl").read_text().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert set(entry) == {"ts", "pid", "mode", "dropped", "reason"} and GH not in lines[0]


def test_light_refused_port_fails_fast(tmp_path):
    t = light(f"http://127.0.0.1:{closed_port()}", tmp_path)
    with t.span("collector.hook"):
        pass
    start = time.perf_counter()
    assert t.flush(0.25) is False
    assert time.perf_counter() - start < 0.3
    assert t.stats()["export_errors"] == 1


def test_light_buffer_limit_counts_dropped(tmp_path):
    t = light("http://127.0.0.1:9", tmp_path)
    for _ in range(510):
        with t.span("search.rank"):
            pass
    assert len(t._buffer) == 500 and t.stats()["dropped"] == 10


def test_failure_log_prunes_old_lines_and_caps_size(tmp_path):
    path = tmp_path / "f.jsonl"
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    path.write_text(json.dumps({"ts": old, "pid": 1, "mode": "short", "dropped": 1, "reason": "x"}) + "\n")
    obs._append_failure_line(path, {"ts": datetime.now(timezone.utc).isoformat(), "pid": 2, "mode": "short",
                                    "dropped": 3, "reason": "y"}, 10)
    lines = path.read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["pid"] == 2
    big = "\n".join(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "reason": "r" * 500})
                    for _ in range(3000))
    path.write_text(big + "\n")
    obs._append_failure_line(path, {"ts": datetime.now(timezone.utc).isoformat(), "pid": 9, "mode": "short",
                                    "dropped": 1, "reason": "z"}, 10)
    assert path.stat().st_size <= 1024 * 1024 + 1024
    assert obs._count_recent_failures(path) > 0


# --------------------------------------------------------------------------- LangfuseTracer (SDK fake)
def test_fake_matches_sdk():
    try:
        import langfuse
        from langfuse import Langfuse
        from langfuse._client.span import LangfuseObservationWrapper
    except ImportError:
        pytest.fail("the langfuse SDK must be installed in the gate venv: pip install -e .[obs]")
    from tests.obs_fakes import FakeObservation

    def params(fn):
        return {n for n, p in inspect.signature(fn).parameters.items() if n != "self"}

    for name in ("start_as_current_observation", "create_score", "flush", "shutdown"):
        assert hasattr(Langfuse, name), name
        assert params(getattr(FakeLangfuseClient, name)) <= params(getattr(Langfuse, name)), name
    assert params(FakeLangfuseClient.propagate_attributes) <= params(langfuse.propagate_attributes)
    assert params(FakeObservation.update) <= params(LangfuseObservationWrapper.update)
    real_init = params(Langfuse.__init__)
    assert {"public_key", "secret_key", "base_url", "timeout", "environment", "release",
            "tracer_provider"} <= real_init


def test_langfuse_tracer_maps_spans_scores_and_scrubs():
    client = FakeLangfuseClient()
    t = obs.LangfuseTracer(client)
    with t.span("mcp.ask_team_memory", input={"question": GH}, as_type="tool", user_id="priya",
                session_id="mcp:priya:x", tags=["mcp", "ask_team_memory"]) as root:
        with t.span("search.ask", as_type="retriever", user_id="ignored") as child:
            child.update(output={"text": f"pw {STRIPE}"})
        with t.span("extractor.llm", as_type="generation") as gen:
            gen.update(model="claude-opus-5-5", usage={"input": 5})
        assert t.score_trace(root.trace_id, "helpful", False, comment=f"c {GH}", score_id="s1",
                             metadata={"rater": "priya"})
    starts = client.calls_named("start_as_current_observation")
    assert [(c["name"], c["as_type"]) for c in starts] == [
        ("mcp.ask_team_memory", "tool"), ("search.ask", "retriever"), ("extractor.llm", "generation")]
    props = client.calls_named("propagate_attributes")
    assert props == [{"user_id": "priya", "session_id": "mcp:priya:x", "tags": ["mcp", "ask_team_memory"]}]
    assert root.trace_id == client.observations[0].trace_id == child.trace_id
    assert client.observations[1].parent is client.observations[0]
    gen_update = client.observations[2].updates[-1]
    assert gen_update["model"] == "claude-opus-5-5" and gen_update["usage_details"] == {"input": 5}
    score = client.scores[0]
    assert score["data_type"] == "BOOLEAN" and score["value"] is False and score["score_id"] == "s1"
    assert leaked(client.captured_strings()) == []
    assert t.flush() is True and t.shutdown() is True and client.shut_down


def test_langfuse_tracer_with_failing_client_never_breaks_callers(capsys):
    t = obs.LangfuseTracer(FakeLangfuseClient(fail_all=True))
    with t.span("search.ask", user_id="priya") as s:
        s.update(output=1)
        value = 42
    assert value == 42 and s.trace_id is None
    assert t.score_trace("a" * 32, "helpful", True) is False
    assert t.flush() is False and t.shutdown() is False
    assert t.stats()["backend_errors"] >= 4 and capsys.readouterr().out == ""


def test_langfuse_tracer_flush_is_bounded():
    client = FakeLangfuseClient()
    client.flush = lambda: time.sleep(1.0)  # type: ignore[method-assign]
    t = obs.LangfuseTracer(client)
    start = time.perf_counter()
    assert t.flush(0.1) is False and time.perf_counter() - start < 0.5 and obs.flush_timed_out()


# --------------------------------------------------------------------------- MCP / search / collector wiring
@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("obs") / "t.db")
    load_dummy_sessions(store)
    extract_all(store)
    yield store
    store.close()


def _call(server, name, args):
    r = asyncio.run(server.call_tool(name, args))
    assert not getattr(r, "is_error", False), r
    return "\n".join(getattr(c, "text", "") for c in r.content)


def _assert_well_formed(rec):
    by_id = {s.span_id: s for s in rec.spans}
    for s in rec.spans:
        assert s.end_ns is not None, s.name
        if s.parent_id is not None:
            parent = by_id.get(s.parent_id)
            assert parent is not None and parent.trace_id == s.trace_id, s.name


def test_mcp_tool_search_ask_rank_form_one_trace(seeded, rec):
    from team_memory.mcp_server import build_server

    server = build_server(seeded, "priya", now=dummy_data.REF_NOW)
    out = _call(server, "ask_team_memory", {"question": "How did Rohit solve the database connection timeout?"})
    root = rec.roots()[0]
    assert root.name == "mcp.ask_team_memory" and f"trace: {root.trace_id}" in out
    names = [s.name for s in rec.trace(root.trace_id)]
    assert "search.ask" in names and "search.rank" in names and len(rec.roots()) == 1
    assert root.metadata["result_count"] == len(root.metadata["session_ids"]) > 0
    assert root.metadata["verification_levels"] and root.metadata["tool_error"] is False
    _assert_well_formed(rec)


def test_rank_terms_never_carry_pieces_of_a_secret(seeded, rec):
    from team_memory.search import SearchEngine

    SearchEngine(seeded, now=dummy_data.REF_NOW).search(
        "priya", "deploy fails with mysql://admin:hunter2pass@10.0.0.5/app and JWT_SECRET=s3cr3t-signing-key-9f8e7d6c")
    (rank,) = [s for s in rec.spans if s.name == "search.rank"]
    terms = rank.metadata["terms"]
    assert "deploy" in terms and "mysql" in terms
    assert not {"hunter2pass", "s3cr3t", "signing", "9f8e7d6c"} & set(terms)
    assert not any("hunter2pass" in x or "s3cr3t" in x for x in rec.payload_strings())


def test_concurrent_threads_and_asyncio_calls_keep_traces_separate(seeded, rec):
    from team_memory.mcp_server import build_server

    server = build_server(seeded, "priya", now=dummy_data.REF_NOW)
    errors: list[BaseException] = []

    def worker(i):
        try:
            for j in range(25):
                _call(server, "search_team_memory", {"query": ["auth token", "database timeout", "stripe"][j % 3]})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    roots = rec.roots()
    assert len(roots) == 200 and {r.name for r in roots} == {"mcp.search_team_memory"}
    for r in roots:
        kids = rec.children(r)
        assert [k.name for k in kids] == ["search.search"]
        assert all(d.trace_id == r.trace_id for d in rec.descendants(r))
    _assert_well_formed(rec)
    rec.clear()

    async def many():
        return await asyncio.gather(*[server.call_tool("search_team_memory", {"query": "auth"}) for _ in range(20)])

    asyncio.run(many())
    assert len(rec.roots()) == 20 and len({r.trace_id for r in rec.roots()}) == 20
    for r in rec.roots():
        assert [k.name for k in rec.children(r)] == ["search.search"]
    _assert_well_formed(rec)


def test_rate_answer_cases(seeded, rec):
    from team_memory.mcp_server import build_server

    server = build_server(seeded, "priya", now=dummy_data.REF_NOW)
    assert json.loads(_call(server, "rate_answer", {"trace_id": "xyz", "helpful": True})) == \
        {"ok": False, "error": "invalid trace_id"}
    out = _call(server, "ask_team_memory", {"question": "How did Sunil implement JWT authentication?"})
    tid = out.rsplit("trace: ", 1)[1][:32]
    first = json.loads(_call(server, "rate_answer", {"trace_id": tid, "helpful": True, "note": f"pw {STRIPE}"}))
    again = json.loads(_call(server, "rate_answer", {"trace_id": tid, "helpful": False}))
    assert first == {"ok": True, "trace_id": tid, "helpful": True} and again["helpful"] is False
    s1, s2 = rec.scores
    assert s1.score_id == s2.score_id and len(s1.score_id) == 32 and s1.data_type == "BOOLEAN"
    assert s1.trace_id == tid and s1.metadata == {"rater": "priya"} and STRIPE not in (s1.comment or "")
    assert "[REDACTED:stripe_key]" in s1.comment
    assert len(rec.roots("mcp.rate_answer")) == 3
    obs.set_tracer(obs.NoopTracer())
    assert json.loads(_call(server, "rate_answer", {"trace_id": tid, "helpful": True}))["error"] == \
        "feedback not recorded: tracing is disabled"


def test_instructions_sentence_only_when_enabled(seeded, rec):
    from team_memory.mcp_server import FEEDBACK_SENTENCE, build_server

    assert FEEDBACK_SENTENCE in build_server(seeded, "priya").instructions
    obs.set_tracer(obs.NoopTracer())
    assert FEEDBACK_SENTENCE not in build_server(seeded, "priya").instructions


def test_team_cap_holds_under_tracing(tmp_path, rec):
    store = Store(tmp_path / "cap.db")
    load_dummy_sessions(store)
    assert store.team_size() == 20
    hook_roots = rec.roots("collector.hook")
    assert len(hook_roots) == sum(len(s.payloads) for s in dummy_data.build_sessions())
    rec.clear()
    payload = {"session_id": "sess-extra", "hook_event_name": "UserPromptSubmit", "prompt": "hello",
               "cwd": "C:/work/extra/PaymentAPI"}
    events = Collector(store).handle(payload, developer=dummy_data.EXTRA_DEVELOPER[0], project="PaymentAPI")
    assert events == [] and store.team_size() == 20
    (root,) = rec.roots()
    assert root.name == "collector.hook" and root.level == "WARNING"
    assert root.metadata["team_full"] is True and root.metadata["events_written"] == 0
    assert root.metadata["dropped_events"] == 1 and root.output == {"events": []}
    store.close()


def test_collector_store_failure_records_error_and_dropped(tmp_path, rec):
    store = Store(tmp_path / "f.db")
    payload = {"session_id": "s1", "hook_event_name": "UserPromptSubmit", "prompt": "hi", "cwd": "C:/w/x"}
    Collector(store).handle(payload, developer="rohit", project="P")

    def boom(ev):
        raise RuntimeError("store went away")

    store.add_event = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        Collector(store).handle({**payload, "prompt": "again"}, developer="rohit", project="P")
    root = rec.roots()[-1]
    assert root.level == "ERROR" and root.metadata["dropped_events"] == 1
    assert root.status_message == "RuntimeError: store went away"
    store.close()


def test_collector_main_failure_spans(monkeypatch, rec, capsys):
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO("{not json"))
    assert collector.main() == 0
    (root,) = rec.roots()
    assert root.metadata == {"invalid_json": True, "raw_bytes": 9} and root.level == "ERROR"
    rec2 = obs.RecordingTracer()
    obs.set_tracer(rec2)

    def unavailable(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(collector, "open_store", unavailable)
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO(json.dumps(
        {"session_id": "s", "hook_event_name": "UserPromptSubmit", "prompt": "x"})))
    assert collector.main() == 0
    (root,) = rec2.roots()
    assert root.metadata == {"store_unavailable": True, "dropped_events": 1}
    assert root.input == {"hook_event_name": "UserPromptSubmit", "session_id": "s"}
    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------------- subprocess checks
def test_unconfigured_imports_no_sdk_or_http_modules():
    code = (
        "import sys, json, tempfile, os\n"
        "from team_memory import collector, search, observability\n"
        "from team_memory.store import Store\n"
        "s = Store(os.path.join(tempfile.mkdtemp(), 't.db'))\n"
        "collector.Collector(s).handle({'session_id':'a','hook_event_name':'UserPromptSubmit','prompt':'hi'},"
        " developer='rohit', project='P')\n"
        "search.SearchEngine(s).ask('rohit', 'hi there')\n"
        "bad = [m for m in ('langfuse','opentelemetry','urllib.request','http.client') if m in sys.modules]\n"
        "before = {m for m in ('langfuse','opentelemetry','urllib.request') if m in sys.modules}\n"
        "import asyncio\n"
        "from team_memory import mcp_server\n"
        "pre = {m for m in sys.modules if m.split('.')[0] in ('langfuse',)}\n"
        "srv = mcp_server.build_server(s, 'rohit')\n"
        "asyncio.run(srv.call_tool('team_roster', {}))\n"
        "post = {m for m in sys.modules if m.split('.')[0] == 'langfuse'}\n"
        "print(json.dumps({'bad': bad, 'tracer': observability.get_tracer().backend, 'lf': sorted(post)}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                          env=_subprocess_env(), timeout=120)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {"bad": [], "tracer": "noop", "lf": []}


def test_collector_entry_with_hung_backend_exits_within_budget(tmp_path):
    db = tmp_path / "hook.db"
    payload = json.dumps({"session_id": "sess-hung", "hook_event_name": "UserPromptSubmit",
                          "prompt": "why is it slow?", "cwd": "C:/work/rohit/PaymentAPI"})
    base_env = _subprocess_env(TEAM_MEMORY_DB=str(db), TEAM_MEMORY_DEVELOPER="rohit", USERPROFILE=str(tmp_path),
                               HOME=str(tmp_path))

    def run(env):
        start = time.perf_counter()
        p = subprocess.run([sys.executable, "-m", "team_memory.collector"], input=payload, capture_output=True,
                           text=True, cwd=ROOT, env=env, timeout=60)
        return p, time.perf_counter() - start

    plain, t_plain = run(base_env)
    with HungServer() as hung:
        hung_env = dict(base_env, LANGFUSE_PUBLIC_KEY=TEST_PUBLIC_KEY, LANGFUSE_SECRET_KEY=TEST_SECRET_KEY,
                        LANGFUSE_BASE_URL=hung.base_url, TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS="250")
        p, t_hung = run(hung_env)
    assert plain.returncode == 0 and p.returncode == 0, p.stderr
    assert p.stdout == ""
    assert t_hung - t_plain < 0.8, (t_hung, t_plain)
    store = Store(db)
    assert len(store.get_events("sess-hung")) == 2  # one per run
    store.close()
    log = tmp_path / ".team_memory" / "obs_failures.jsonl"
    assert log.exists() and "timeout" in log.read_text()


# --------------------------------------------------------------------------- purge (§10.5)
NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


def _purge(srv, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("sleep", lambda s: None)
    return obs.purge_traces(kw.pop("days", 10), base_url=srv.base_url, public_key=TEST_PUBLIC_KEY,
                            secret_key=TEST_SECRET_KEY, **kw)


def _seed(srv, ages_days, **kw):
    ids = []
    for i, age in enumerate(ages_days):
        tid = f"{i:032x}"
        srv.add_trace(tid, NOW - timedelta(days=age), **kw)
        ids.append(tid)
    return ids


def test_purge_paginates_dedupes_and_deletes_only_old(fake_server):
    ids = _seed(fake_server, [1, 5, 11, 12, 20, 30, 40], observations=3, roots=2, scores=1)
    res = _purge(fake_server, page_size=3, batch_size=2)
    assert res.exit_code == 0 and res.listed == 5 and res.eligible == 5 and res.pages >= 4
    assert res.delete_requested == 5 and res.batches_ok == 3
    assert fake_server.trace_ids() == set(ids[:2])
    assert not any(s["traceId"] in ids[2:] for s in fake_server.scores.values())
    deleted = [t for batch in fake_server.delete_requests for t in batch]
    assert sorted(deleted) == sorted(ids[2:]) and len(deleted) == len(set(deleted))
    assert res.cutoff == "2026-12-12T12:00:00.000Z" and res.oldest.startswith("2026-11-12")


def test_purge_boundary_and_filter_ignored(fake_server):
    fake_server.ignore_to_start_time = True
    cutoff = NOW - timedelta(days=10)
    for tid, start in (("a" * 32, cutoff), ("b" * 32, cutoff - timedelta(seconds=1)),
                       ("c" * 32, cutoff + timedelta(seconds=1)), ("d" * 32, NOW)):
        fake_server.add_trace(tid, start)
    res = _purge(fake_server)
    assert res.eligible == 1 and res.skipped_young == 3 and res.delete_requested == 1
    assert fake_server.trace_ids() == {"a" * 32, "c" * 32, "d" * 32}


def test_purge_dry_run_and_missing_timestamps(fake_server):
    _seed(fake_server, [20, 25])
    fake_server.add_trace("e" * 32, NOW - timedelta(days=30), start_time_raw=None)
    fake_server.add_trace("f" * 32, NOW - timedelta(days=30), start_time_raw="garbage")
    fake_server.ignore_to_start_time = True
    res = _purge(fake_server, dry_run=True)
    assert res.eligible == 2 and res.skipped_no_timestamp == 2 and res.delete_requested == 0
    assert fake_server.delete_requests == []


def test_purge_async_delete_relist_and_idempotent(fake_server):
    fake_server.async_delete = True
    _seed(fake_server, [15, 16, 17])
    first, second, third = _purge(fake_server), _purge(fake_server), _purge(fake_server)
    assert first.delete_requested == 3 and second.delete_requested == 3 and third.delete_requested == 0
    assert all(r.exit_code == 0 for r in (first, second, third)) and fake_server.trace_ids() == set()


def test_purge_retries_429_with_retry_after_and_503(fake_server):
    _seed(fake_server, [20])
    fake_server.script[("GET", "/api/public/v2/observations")] = [(429, {"Retry-After": "3"})]
    fake_server.script[("DELETE", "/api/public/traces")] = [503]
    sleeps: list[float] = []
    res = _purge(fake_server, sleep=sleeps.append)
    assert res.exit_code == 0 and res.delete_requested == 1 and sleeps == [3.0, 0.5]


def test_purge_401_stops_with_exit_2(fake_server):
    _seed(fake_server, [20])
    res = obs.purge_traces(10, base_url=fake_server.base_url, public_key=TEST_PUBLIC_KEY, secret_key="sk-wrong",
                           now=NOW, sleep=lambda s: None)
    assert res.exit_code == 2 and res.delete_requested == 0 and "authentication failed" in res.errors[0]
    assert "sk-wrong" not in json.dumps(res.to_dict())


def test_purge_unreachable_exit_3():
    res = obs.purge_traces(10, base_url=f"http://127.0.0.1:{closed_port()}", public_key="pk", secret_key="sk-x",
                           now=NOW, sleep=lambda s: None, timeout_s=5)
    assert res.exit_code == 3 and res.pages == 0


def test_purge_partial_batch_failure_exit_4(fake_server):
    ids = _seed(fake_server, [20, 21, 22, 23, 24, 25])
    fake_server.fail_delete_ids = {ids[2]}
    res = _purge(fake_server, batch_size=2)
    assert res.exit_code == 4 and res.batches_failed == 1 and res.batches_ok == 2
    assert res.delete_requested == 4 and len(res.errors) == 1


def test_purge_validation_and_secret_never_in_output(fake_server, monkeypatch, capsys):
    for bad in (0, 3651, -1, True, "10"):
        with pytest.raises(obs.ObsConfigError):
            _purge(fake_server, days=bad)
    with pytest.raises(obs.ObsConfigError):
        _purge(fake_server, batch_size=0)
    with pytest.raises(obs.ObsConfigError):
        obs.purge_traces(10, base_url=fake_server.base_url)  # no keys in env (conftest)
    for k, v in configured_env(fake_server.base_url).items():
        monkeypatch.setenv(k, v)
    assert cli.main(["obs-purge", "--days", "0"]) == 2
    _seed(fake_server, [20])
    assert cli.main(["obs-purge", "--dry-run"]) == 0
    out = capsys.readouterr()
    assert TEST_SECRET_KEY not in out.out + out.err
    data = json.loads(out.out[out.out.index("{", out.out.index("}") + 1):])
    assert data["dry_run"] is True and data["eligible"] == 1 and data["days"] == 10


# --------------------------------------------------------------------------- status
def test_status_and_ping(fake_server, monkeypatch, capsys):
    st = obs.status()
    assert st["backend"] == "noop" and obs.status_exit_code(st) == 0  # tracing off (conftest)
    for k, v in configured_env(fake_server.base_url).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TEAM_MEMORY_TRACING", "auto")
    st = obs.status(ping=True)
    assert st["backend"] == "langfuse" and st["health"] == "ok" and st["auth"] == "ok"
    assert set(st) >= {"backend", "reason", "configured", "package_installed", "package_version", "base_url",
                       "environment", "retention_days", "flush_timeout_ms", "max_field_bytes",
                       "export_failures_24h", "health", "auth"}
    assert st["retention_days"] == 10 and obs.status_exit_code(st) == 0
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-wrong")
    assert cli.main(["obs-status", "--ping"]) == 1
    out = capsys.readouterr().out
    assert json.loads(out)["auth"] == "failed" and "sk-wrong" not in out
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    assert obs.status_exit_code(obs.status()) == 1  # incomplete config is degraded
