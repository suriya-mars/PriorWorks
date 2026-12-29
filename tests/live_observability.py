"""Manual live test against a running Langfuse (docs/PLAN.md §10.8). NOT collected by plain `pytest`.

Run explicitly, with the admin's keys in the environment of this shell only:

    .venv\\Scripts\\python.exe -m pytest tests/live_observability.py -v

Requires LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL (e.g. http://127.0.0.1:3000). Missing
configuration or an unreachable server FAILS (never skips). The last test runs the real 10-day purge against
that Langfuse, which is the intended retention policy. Secrets are read from the environment only.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from team_memory import cli, observability as obs
from team_memory.store import Store

# captured at import time: tests/conftest.py's autouse fixture clears LANGFUSE_* before every test
LIVE = {k: (os.environ.get(k) or "").strip() for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                                                         "LANGFUSE_BASE_URL")}
GH = "ghp_aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5"   # planted dummy-data canary
RUN = os.urandom(4).hex()


def _require() -> tuple[str, str, str]:
    missing = [k for k, v in LIVE.items() if not v]
    if missing:
        pytest.fail(f"live Langfuse test needs {', '.join(missing)} in the environment")
    base = obs.normalize_base_url(LIVE["LANGFUSE_BASE_URL"])
    try:
        status, _ = _get(base, "/api/public/health", auth=False)
    except OSError as exc:
        pytest.fail(f"Langfuse at {base} is unreachable: {type(exc).__name__}")
    if status != 200:
        pytest.fail(f"Langfuse health check at {base} returned HTTP {status}")
    return LIVE["LANGFUSE_PUBLIC_KEY"], LIVE["LANGFUSE_SECRET_KEY"], base


def _get(base: str, path: str, auth: bool = True) -> tuple[int, dict]:
    req = urllib.request.Request(base + path, method="GET")
    if auth:
        token = base64.b64encode(f"{LIVE['LANGFUSE_PUBLIC_KEY']}:{LIVE['LANGFUSE_SECRET_KEY']}".encode()).decode()
        req.add_header("Authorization", f"Basic {token}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {}


def _observations(base: str, trace_id: str) -> list[dict]:
    q = urllib.parse.urlencode({"traceId": trace_id, "fields": "core,basic,io,metadata", "limit": 100})
    status, body = _get(base, f"/api/public/v2/observations?{q}")
    assert status == 200, f"v2 observations: HTTP {status}"
    return body.get("data", [])


def _poll(fn, timeout_s: float, interval_s: float = 1.0):
    deadline = time.monotonic() + timeout_s
    while True:
        value = fn()
        if value or time.monotonic() > deadline:
            return value
        time.sleep(interval_s)


@pytest.fixture
def live_env(monkeypatch):
    pk, sk, base = _require()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", pk)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", sk)
    monkeypatch.setenv("LANGFUSE_BASE_URL", base)
    monkeypatch.setenv("TEAM_MEMORY_TRACING", "auto")
    monkeypatch.setenv("TEAM_MEMORY_TRACE_ENVIRONMENT", "live-test")
    return pk, sk, base


def _check_trace(base: str, trace_id: str, user: str, session: str, names: tuple[str, str]) -> list[dict]:
    def complete():
        obs_list = _observations(base, trace_id)
        return obs_list if len(obs_list) >= 2 else []

    got = _poll(complete, 30)
    assert len(got) >= 2, f"trace {trace_id} not visible within 30 s"
    by_name = {o["name"]: o for o in got}
    assert set(names) <= set(by_name), by_name.keys()
    root, child = by_name[names[0]], by_name[names[1]]
    assert root.get("userId") == user and root.get("sessionId") == session
    assert child.get("parentObservationId") == root["id"]
    blob = json.dumps(got)
    assert GH not in blob and GH[:12] not in blob
    assert "[REDACTED:github_token]" in blob
    return got


def test_obs_status_ping(live_env, capsys):
    assert cli.main(["obs-status", "--ping"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["health"] == "ok" and st["auth"] == "ok" and st["retention_days"] == 10
    assert LIVE["LANGFUSE_SECRET_KEY"] not in json.dumps(st)


def test_sdk_trace_arrives_redacted_with_rating(live_env, tmp_path):
    pk, sk, base = live_env
    tracer = obs.LangfuseTracer(public_key=pk, secret_key=sk, base_url=base, environment="live-test")
    obs.set_tracer(tracer)
    session = f"live-sdk-{RUN}"
    with tracer.span("mcp.ask_team_memory", input={"question": f"token {GH}?"}, as_type="tool",
                     user_id="live-priya", session_id=session, tags=["mcp", "live"]) as root:
        with tracer.span("search.ask", as_type="retriever") as child:
            child.update(output={"text": f"found value: {GH}"})
    trace_id = root.trace_id
    assert trace_id and tracer.flush(10.0)
    _check_trace(base, trace_id, "live-priya", session, ("mcp.ask_team_memory", "search.ask"))

    # rate_answer through the real MCP tool -> score visible via v3
    from team_memory.mcp_server import build_server

    store = Store(tmp_path / "live.db")
    try:
        server = build_server(store, "priya")
        r = asyncio.run(server.call_tool("rate_answer", {"trace_id": trace_id, "helpful": True,
                                                          "note": f"great, pw {GH}"}))
        text = "\n".join(getattr(c, "text", "") for c in r.content)
        assert json.loads(text)["ok"] is True
    finally:
        store.close()
    assert tracer.flush(10.0)
    score_id = hashlib.sha256(f"{trace_id}:helpful:priya".encode()).hexdigest()[:32]

    def score():
        status, body = _get(base, f"/api/public/v3/scores?id={score_id}&fields=core,details,subject")
        return body.get("data") if status == 200 else None

    data = _poll(score, 30)
    assert data, f"score {score_id} not visible within 30 s"
    s = data[0]
    assert s["id"] == score_id and s["name"] == "helpful" and s.get("dataType") == "BOOLEAN", s
    # v3 scores carry the trace in the "subject" field group; accept a flat or nested shape
    assert s.get("traceId") == trace_id or trace_id in json.dumps(s), sorted(s)
    assert (s.get("metadata") or {}).get("rater") == "priya", s.get("metadata")
    assert "[REDACTED:github_token]" in (s.get("comment") or ""), "note was not scrubbed"
    assert GH not in json.dumps(data) and GH[:12] not in json.dumps(data)
    tracer.shutdown(5.0)


def test_light_trace_arrives(live_env, tmp_path):
    pk, sk, base = live_env
    light = obs.LightTracer(public_key=pk, secret_key=sk, base_url=base, environment="live-test",
                            failure_log=tmp_path / "f.jsonl", flush_timeout_ms=5000)
    session = f"live-light-{RUN}"
    with light.span("collector.hook", input={"x": f"value: {GH}"}, user_id="live-rohit", session_id=session,
                    tags=["collector", "PostToolUse"]) as root:
        with light.span("search.rank", as_type="retriever") as child:
            child.update(output={"ok": True})
    assert light.flush(5.0), light.stats()
    _check_trace(base, root.trace_id, "live-rohit", session, ("collector.hook", "search.rank"))


def test_obs_purge_rejects_days_zero(live_env):
    assert cli.main(["obs-purge", "--days", "0"]) == 2


def test_purge_deletes_backdated_trace_only(live_env, tmp_path):
    pk, sk, base = live_env
    light = obs.LightTracer(public_key=pk, secret_key=sk, base_url=base, environment="live-test",
                            failure_log=tmp_path / "f.jsonl", flush_timeout_ms=5000)
    with light.span("collector.hook", user_id="live-old", session_id=f"live-old-{RUN}") as old:
        pass
    shift = 12 * 86400 * 10**9
    for span in light._buffer:  # backdate the buffered OTLP span by 12 days
        span["startTimeUnixNano"] = str(int(span["startTimeUnixNano"]) - shift)
        span["endTimeUnixNano"] = str(int(span["endTimeUnixNano"]) - shift)
    with light.span("collector.hook", user_id="live-new", session_id=f"live-new-{RUN}") as new:
        pass
    assert light.flush(5.0), light.stats()
    assert _poll(lambda: _observations(base, old.trace_id), 30), "backdated trace not visible"
    assert _poll(lambda: _observations(base, new.trace_id), 30), "fresh trace not visible"

    res = obs.purge_traces(10)   # the real 10-day policy, real `now`
    out = json.dumps(res.to_dict())
    assert sk not in out
    assert res.exit_code == 0, out
    assert res.delete_requested >= 1 and res.eligible >= 1, out

    gone = _poll(lambda: not _observations(base, old.trace_id), 180, interval_s=3.0)
    assert gone, "backdated trace still listed 180 s after the purge"
    assert _observations(base, new.trace_id), "the fresh trace was deleted"
