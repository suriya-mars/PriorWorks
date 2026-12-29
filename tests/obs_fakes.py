"""Fakes for the observability tests and eval (docs/PLAN.md §10.8). Loopback only; no live Langfuse.

* FakeLangfuseClient  records every langfuse-SDK call the LangfuseTracer makes (the subset verified against
                      langfuse 5.3.0; `test_fake_matches_sdk` checks the parameter names against the real SDK).
* FakeLangfuseServer  ThreadingHTTPServer on 127.0.0.1:0 mirroring the verified Langfuse v4 events_only surface
                      (§10.0): OTLP/JSON ingest, scores, v2 observations listing with cursor pagination,
                      DELETE /api/public/traces (cascading), projects, health, 404 for legacy trace reads,
                      Basic auth, and configurable faults.
* HungServer          accepts TCP connections and never answers.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import json
import os
import socket
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

TEST_PUBLIC_KEY = "pk-lf-test-0000"
TEST_SECRET_KEY = "sk-lf-test-secret-9d8c7b6a5f4e3d2c"


def strings_in(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(strings_in(k))
            out.extend(strings_in(v))
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            out.extend(strings_in(v))
    return out


def closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# --------------------------------------------------------------------------- SDK fake
class FakeObservation:
    def __init__(self, client: "FakeLangfuseClient", name: str, as_type: str, parent: "FakeObservation | None"):
        self._client = client
        self.name = name
        self.as_type = as_type
        self.parent = parent
        self.trace_id = parent.trace_id if parent else os.urandom(16).hex()
        self.id = os.urandom(8).hex()
        self.updates: list[dict[str, Any]] = []
        self.ended = False

    def update(self, *, name=None, input=None, output=None, metadata=None, version=None, level=None,
               status_message=None, completion_start_time=None, model=None, model_parameters=None,
               usage_details=None, cost_details=None, prompt=None):
        kwargs = {k: v for k, v in dict(name=name, input=input, output=output, metadata=metadata, level=level,
                                        status_message=status_message, model=model,
                                        usage_details=usage_details).items() if v is not None}
        self._client._record("observation.update", kwargs)
        if self._client.fail_all:
            raise RuntimeError("fake SDK failure: update")
        self.updates.append(kwargs)
        return self


class FakeLangfuseClient:
    """Records every call. `fail_all=True` makes every method raise."""

    def __init__(self, fail_all: bool = False):
        self.fail_all = fail_all
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.observations: list[FakeObservation] = []
        self.scores: list[dict[str, Any]] = []
        self.flushed = 0
        self.shut_down = False
        self._current: contextvars.ContextVar[FakeObservation | None] = contextvars.ContextVar(
            f"fake_obs_{id(self)}", default=None)
        self._lock = threading.Lock()

    def _record(self, name: str, kwargs: dict[str, Any]) -> None:
        with self._lock:
            self.calls.append((name, dict(kwargs)))

    def start_as_current_observation(self, *, trace_context=None, name, as_type="span", input=None, output=None,
                                     metadata=None, version=None, level=None, status_message=None,
                                     completion_start_time=None, model=None, model_parameters=None,
                                     usage_details=None, cost_details=None, prompt=None, end_on_exit=None):
        self._record("start_as_current_observation", {k: v for k, v in dict(
            name=name, as_type=as_type, input=input, output=output, metadata=metadata).items() if v is not None})
        if self.fail_all:
            raise RuntimeError("fake SDK failure: start_as_current_observation")
        return self._observation_cm(name, as_type)

    @contextlib.contextmanager
    def _observation_cm(self, name: str, as_type: str):
        obs = FakeObservation(self, name, as_type, self._current.get())
        with self._lock:
            self.observations.append(obs)
        token = self._current.set(obs)
        try:
            yield obs
        finally:
            obs.ended = True
            self._current.reset(token)

    def propagate_attributes(self, *, user_id=None, session_id=None, metadata=None, version=None, tags=None,
                             trace_name=None, environment=None, prompt=None, skills_available=None,
                             attach_skills=None, as_baggage=False):
        self._record("propagate_attributes", {k: v for k, v in dict(
            user_id=user_id, session_id=session_id, tags=tags).items() if v is not None})
        if self.fail_all:
            raise RuntimeError("fake SDK failure: propagate_attributes")
        return contextlib.nullcontext()

    def create_score(self, *, name, value, session_id=None, dataset_run_id=None, trace_id=None, observation_id=None,
                     score_id=None, data_type=None, comment=None, config_id=None, metadata=None, timestamp=None,
                     environment=None):
        kwargs = {k: v for k, v in dict(name=name, value=value, trace_id=trace_id, score_id=score_id,
                                        data_type=data_type, comment=comment, metadata=metadata).items()
                  if v is not None}
        self._record("create_score", kwargs)
        if self.fail_all:
            raise RuntimeError("fake SDK failure: create_score")
        with self._lock:
            self.scores.append(kwargs)

    def flush(self):
        self._record("flush", {})
        if self.fail_all:
            raise RuntimeError("fake SDK failure: flush")
        self.flushed += 1

    def shutdown(self):
        self._record("shutdown", {})
        if self.fail_all:
            raise RuntimeError("fake SDK failure: shutdown")
        self.shut_down = True

    # helpers
    def captured_strings(self) -> list[str]:
        with self._lock:
            calls = list(self.calls)
        return [s for _, kwargs in calls for s in strings_in(kwargs)]

    def calls_named(self, name: str) -> list[dict[str, Any]]:
        with self._lock:
            return [kw for n, kw in self.calls if n == name]


# --------------------------------------------------------------------------- HTTP fakes
def _iso_from_ns(ns: Any) -> str:
    dt = datetime.fromtimestamp(int(ns) / 1e9, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _attr_value(v: dict[str, Any]) -> Any:
    if "stringValue" in v:
        return v["stringValue"]
    if "arrayValue" in v:
        return [_attr_value(x) for x in v["arrayValue"].get("values", [])]
    for key in ("intValue", "doubleValue", "boolValue"):
        if key in v:
            return v[key]
    return None


class FakeLangfuseServer:
    """In-process fake of the Langfuse v4 public API surface Team Memory uses."""

    def __init__(self, public_key: str = TEST_PUBLIC_KEY, secret_key: str = TEST_SECRET_KEY, *,
                 ignore_to_start_time: bool = False, async_delete: bool = False, delay_s: float = 0.0):
        self.public_key = public_key
        self.secret_key = secret_key
        self.ignore_to_start_time = ignore_to_start_time
        self.async_delete = async_delete
        self.delay_s = delay_s
        self.observations: dict[str, dict[str, Any]] = {}
        self.scores: dict[str, dict[str, Any]] = {}
        self.requests: list[dict[str, Any]] = []
        self.delete_requests: list[list[str]] = []
        self.script: dict[tuple[str, str], list[Any]] = {}   # (METHOD, path) -> [status | (status, headers)]
        self.fail_delete_ids: set[str] = set()                # DELETE batches containing one -> 500 (always)
        self._pending: list[list[Any]] = []                   # [ids, remaining fresh listings]
        self.lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ---- lifecycle
    @property
    def port(self) -> int:
        assert self._httpd is not None
        return self._httpd.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "FakeLangfuseServer":
        handler = _make_handler(self)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        httpd.daemon_threads = True
        httpd.block_on_close = False
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def __enter__(self) -> "FakeLangfuseServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # ---- seeding / inspection
    def add_trace(self, trace_id: str, start: datetime, *, observations: int = 1, user_id: str | None = None,
                  session_id: str | None = None, scores: int = 0, roots: int = 1,
                  start_time_raw: Any = "auto") -> None:
        with self.lock:
            root_id = None
            for i in range(max(observations, roots)):
                oid = os.urandom(8).hex()
                is_root = i < roots
                if is_root and root_id is None:
                    root_id = oid
                raw = _iso(start) if start_time_raw == "auto" else start_time_raw
                self.observations[oid] = {
                    "id": oid, "traceId": trace_id, "parentObservationId": None if is_root else root_id,
                    "startTime": raw, "name": "seeded", "type": "SPAN", "isRootObservation": is_root,
                    "userId": user_id, "sessionId": session_id, "_start": start,
                }
            for _ in range(scores):
                sid = os.urandom(8).hex()
                self.scores[sid] = {"id": sid, "traceId": trace_id, "name": "helpful", "value": 1.0}

    def trace_ids(self) -> set[str]:
        with self.lock:
            return {o["traceId"] for o in self.observations.values()}

    def bodies(self) -> list[str]:
        with self.lock:
            return [r["body"] for r in self.requests]

    def requests_to(self, method: str, path: str) -> list[dict[str, Any]]:
        with self.lock:
            return [r for r in self.requests if r["method"] == method and r["path"] == path]

    def reset_requests(self) -> None:
        with self.lock:
            self.requests.clear()
            self.delete_requests.clear()

    def observations_of(self, trace_id: str) -> list[dict[str, Any]]:
        with self.lock:
            return [o for o in self.observations.values() if o["traceId"] == trace_id]

    # ---- internals used by the handler
    def _auth_ok(self, header: str | None) -> bool:
        expected = "Basic " + base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
        return header == expected

    def _apply_pending_for_fresh_listing(self) -> None:
        keep = []
        for entry in self._pending:
            if entry[1] <= 0:
                self._delete_now(entry[0])
            else:
                entry[1] -= 1
                keep.append(entry)
        self._pending = keep

    def _delete_now(self, ids: set[str]) -> None:
        for oid in [k for k, o in self.observations.items() if o["traceId"] in ids]:
            del self.observations[oid]
        for sid in [k for k, s in self.scores.items() if s.get("traceId") in ids]:
            del self.scores[sid]

    def _ingest_otlp(self, body: dict[str, Any]) -> int:
        n = 0
        for rs in body.get("resourceSpans", []):
            for ss in rs.get("scopeSpans", []):
                for sp in ss.get("spans", []):
                    attrs = {a["key"]: _attr_value(a.get("value", {})) for a in sp.get("attributes", [])}
                    meta = {}
                    for k, v in attrs.items():
                        if k.startswith("langfuse.observation.metadata."):
                            try:
                                meta[k[len("langfuse.observation.metadata."):]] = json.loads(v)
                            except (TypeError, ValueError):
                                meta[k[len("langfuse.observation.metadata."):]] = v
                    start = _iso_from_ns(sp["startTimeUnixNano"])
                    obs = {
                        "id": sp["spanId"], "traceId": sp["traceId"], "parentObservationId": sp.get("parentSpanId"),
                        "startTime": start, "endTime": _iso_from_ns(sp.get("endTimeUnixNano", sp["startTimeUnixNano"])),
                        "name": sp.get("name"), "type": str(attrs.get("langfuse.observation.type", "span")).upper(),
                        "isRootObservation": not sp.get("parentSpanId"), "userId": attrs.get("user.id"),
                        "sessionId": attrs.get("session.id"), "input": attrs.get("langfuse.observation.input"),
                        "output": attrs.get("langfuse.observation.output"), "metadata": meta,
                        "level": attrs.get("langfuse.observation.level", "DEFAULT"),
                        "statusMessage": attrs.get("langfuse.observation.status_message"),
                        "environment": attrs.get("langfuse.environment"), "tags": attrs.get("langfuse.trace.tags"),
                        "_start": _parse(start),
                    }
                    self.observations[obs["id"]] = obs
                    n += 1
        return n

    def _list(self, q: dict[str, str]) -> tuple[int, dict[str, Any]]:
        try:
            limit = int(q.get("limit", "50"))
        except ValueError:
            return 400, {"message": "invalid limit"}
        if not 1 <= limit <= 1000:
            return 400, {"message": "limit must be 1..1000"}
        cursor = q.get("cursor")
        if not cursor:
            self._apply_pending_for_fresh_listing()
        items = list(self.observations.values())
        if q.get("isRootObservation") == "true":
            items = [o for o in items if o["isRootObservation"]]
        for key in ("traceId", "userId", "sessionId", "name"):
            if q.get(key):
                items = [o for o in items if o.get(key) == q[key]]
        if q.get("type"):
            items = [o for o in items if o["type"] == q["type"].upper()]
        if q.get("toStartTime") and not self.ignore_to_start_time:
            to = _parse(q["toStartTime"])
            items = [o for o in items if o["_start"] < to]
        if q.get("fromStartTime"):
            frm = _parse(q["fromStartTime"])
            items = [o for o in items if o["_start"] >= frm]
        items.sort(key=lambda o: (o["_start"], o["id"]), reverse=True)
        offset = int(cursor[1:]) if cursor and cursor.startswith("c") and cursor[1:].isdigit() else 0
        page = items[offset:offset + limit]
        meta: dict[str, Any] = {}
        if offset + limit < len(items):
            meta["cursor"] = f"c{offset + limit}"
        return 200, {"data": [{k: v for k, v in o.items() if not k.startswith("_")} for o in page], "meta": meta}


def _make_handler(server: FakeLangfuseServer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep test output clean
            pass

        def _send(self, status: int, payload: Any = None, headers: dict[str, str] | None = None) -> None:
            body = json.dumps(payload if payload is not None else {}).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

        def _handle(self, method: str) -> None:
            parts = urlsplit(self.path)
            path = parts.path
            q = {k: v[-1] for k, v in parse_qs(parts.query).items()}
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            with server.lock:
                server.requests.append({"method": method, "path": path, "query": q,
                                        "headers": {k.lower(): v for k, v in self.headers.items()},
                                        "body": raw.decode("utf-8", errors="replace")})
                scripted = server.script.get((method, path))
                step = scripted.pop(0) if scripted else None
            if server.delay_s:
                time.sleep(server.delay_s)
            if step is not None:
                status, hdrs = step if isinstance(step, tuple) else (step, {})
                self._send(status, {"message": "scripted response"}, hdrs)
                return
            if path == "/api/public/health" and method == "GET":
                self._send(200, {"status": "OK", "version": "4.101.0-fake"})
                return
            if not server._auth_ok(self.headers.get("Authorization")):
                self._send(401, {"message": "Invalid credentials"})
                return
            if path.startswith("/api/public/traces") and method == "GET":
                self._send(404, {"message": "This endpoint is not available in events_only mode"})
                return
            if path == "/api/public/projects" and method == "GET":
                self._send(200, {"data": [{"id": "fake-project", "name": "team-memory"}]})
                return
            if path == "/api/public/otel/v1/traces" and method == "POST":
                if self.headers.get("x-langfuse-ingestion-version") != "4":
                    self._send(400, {"message": "x-langfuse-ingestion-version: 4 required"})
                    return
                try:
                    body = json.loads(raw)
                except ValueError:
                    self._send(400, {"message": "invalid JSON"})
                    return
                with server.lock:
                    server._ingest_otlp(body)
                self._send(200, {})
                return
            if path == "/api/public/scores" and method == "POST":
                try:
                    body = json.loads(raw)
                except ValueError:
                    self._send(400, {"message": "invalid JSON"})
                    return
                if not all(k in body for k in ("id", "traceId", "name", "value")):
                    self._send(400, {"message": "missing fields"})
                    return
                with server.lock:
                    server.scores[body["id"]] = body
                self._send(200, {"id": body["id"]})
                return
            if path == "/api/public/v2/observations" and method == "GET":
                with server.lock:
                    status, payload = server._list(q)
                self._send(status, payload)
                return
            if path == "/api/public/traces" and method == "DELETE":
                try:
                    ids = list(json.loads(raw).get("traceIds") or [])
                except (ValueError, AttributeError):
                    self._send(400, {"message": "invalid body"})
                    return
                with server.lock:
                    server.delete_requests.append(ids)
                    if server.fail_delete_ids & set(ids):
                        failing = True
                    else:
                        failing = False
                        if server.async_delete:
                            server._pending.append([set(ids), 1])
                        else:
                            server._delete_now(set(ids))
                if failing:
                    self._send(500, {"message": "internal error"})
                else:
                    self._send(200, {"message": "Traces deleted successfully"})
                return
            self._send(404, {"message": "not found"})

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_DELETE(self) -> None:
            self._handle("DELETE")

    return Handler


class HungServer:
    """Accepts TCP connections and never answers (a hung Langfuse)."""

    def __init__(self) -> None:
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self._conns: list[socket.socket] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._sock.getsockname()[1]}"

    def _loop(self) -> None:
        self._sock.settimeout(0.05)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
                self._conns.append(conn)
            except OSError:
                continue

    def start(self) -> "HungServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(1)
        for c in self._conns:
            try:
                c.close()
            except OSError:
                pass
        self._sock.close()

    def __enter__(self) -> "HungServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()
