"""Claude Activity Collector: turns Claude Code hook payloads into redacted Events.

Install on each developer machine as async hooks (see install/collector-hooks.json):
UserPromptSubmit, PostToolUse, PostToolUseFailure, Stop, SessionEnd -> `python -m team_memory.collector`

Rules:
* Everything is redacted before it is stored, and redacted before it is shortened: clipping first could
  cut a secret in half and leave a piece that no pattern recognises.
* The hook never disrupts the developer: `main()` always exits 0 and logs errors to stderr.
* Sharing is explicit: sessions default to TEAM_MEMORY_SHARE (private unless the developer opts in).
* Commands are classified: test runs and git commits become their own event types, and
  pass/fail status is read from the output, so the extractor can tell what was *verified*
  apart from what Claude merely *suggested*.
* The session's summary is refreshed after every reply (Stop) and at SessionEnd, so teammates can ask about
  work that is still going on. A summary failure never affects the recorded events or the exit code.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from . import config, observability
from .models import Event, EventType, Session, Status, utcnow
from .redact import redact, redact_text
from .store import StoreAPI, TeamFullError, open_store

MAX_CONTENT = 4000
MAX_EDIT_CONTENT = 1500

TEST_COMMAND = re.compile(
    r"(?:^|[\s;&|(])(?:python\s+-m\s+)?(?:pytest|py\.test|jest|vitest|mocha|go\s+test|cargo\s+test|"
    r"mvn\s+test|gradle\w*\s+test|dbt\s+test|(?:npm|yarn|pnpm)\s+(?:run\s+)?test|npx\s+(?:jest|vitest|mocha)|"
    r"unittest|tox|nox)\b",
    re.IGNORECASE,
)
COMMIT_COMMAND = re.compile(r"\bgit\s+commit\b")
COMMIT_HASH = re.compile(r"\[[^\]\s]+(?:\s+\(root-commit\))?\s+([0-9a-f]{7,40})\]")
FAILED_OUTPUT = re.compile(
    r"(\b\d+\s+failed\b|^FAILED\b|^FAIL\b|\bTests?:\s+\d+\s+failed|Traceback \(most recent call last\)|"
    r"\bExit code [1-9]|^E\s+\w+(?:\.\w+)*(?:Error|Exception)\b|\bERROR\b:)",
    re.MULTILINE,
)
PASSED_OUTPUT = re.compile(r"(\b\d+\s+passed\b|^PASS\b|\bTests?:\s+\d+\s+passed|\bOK\b)", re.MULTILINE)
EDIT_TOOLS = {"Edit", "MultiEdit", "Write", "NotebookEdit"}


def _clip(text: str, limit: int = MAX_CONTENT) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


def _relpath(path: str | None, cwd: str | None) -> str | None:
    """Store paths relative to the project root, POSIX style, so they match across developers."""
    if not path:
        return None
    p = path.replace("\\", "/")
    if cwd:
        root = cwd.replace("\\", "/").rstrip("/") + "/"
        if p.lower().startswith(root.lower()):
            return p[len(root):]
    return str(PurePosixPath(p))


def classify_command(command: str, output: str, failed: bool) -> tuple[str, str, dict[str, Any]]:
    """Return (event_type, status, meta) for a shell command and its output."""
    meta: dict[str, Any] = {}
    if COMMIT_COMMAND.search(command):
        m = COMMIT_HASH.search(output)
        if m:
            meta["commit_hash"] = m.group(1)
        status = Status.FAILED if failed or not m else Status.OK
        return EventType.COMMIT, status, meta
    if TEST_COMMAND.search(command):
        if failed or FAILED_OUTPUT.search(output):
            status = Status.FAILED
        else:
            status = Status.OK
        return EventType.TEST_RUN, status, meta
    status = Status.FAILED if failed or FAILED_OUTPUT.search(output) else Status.OK
    return EventType.COMMAND, status, meta


def _edit_summary(tool: str, tool_input: dict[str, Any]) -> str:
    """The full edit text; the caller redacts it and then clips it."""
    if tool == "Write":
        return tool_input.get("content", "")
    if tool == "MultiEdit":
        parts = [f"- {e.get('old_string', '')}\n+ {e.get('new_string', '')}" for e in tool_input.get("edits", [])]
        return "\n".join(parts)
    if tool == "NotebookEdit":
        return tool_input.get("new_source", "")
    return f"- {tool_input.get('old_string', '')}\n+ {tool_input.get('new_string', '')}"


def _last_assistant_from_transcript(path: str | None) -> str:
    """Fallback for Stop payloads without last_assistant_message: read the transcript tail."""
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]
    except OSError:
        return ""
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("type") != "assistant":
            continue
        content = (entry.get("message") or {}).get("content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            text = "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            if text.strip():
                return text
    return ""


def _timed(obs: dict[str, Any] | None, fn, *args):
    """Call a store write; when traced, add its wall time to obs["store_write_ms"]."""
    if obs is None:
        return fn(*args)
    t0 = time.perf_counter()
    try:
        return fn(*args)
    finally:
        obs["store_write_ms"] += (time.perf_counter() - t0) * 1000.0


def _event_out(e: Event) -> dict[str, Any]:
    d = e.to_dict()
    d.pop("id", None)
    return d


class Collector:
    def __init__(self, store: StoreAPI):
        self.store = store

    def _ensure_session(self, payload: dict[str, Any], developer: str, project: str, share: str, ts: str,
                        obs: dict[str, Any] | None = None) -> bool:
        sid = payload.get("session_id")
        if not sid:
            return False
        if self.store.get_developer(developer) is None:
            try:
                _timed(obs, self.store.add_developer, developer)
            except TeamFullError as exc:
                print(f"team-memory: {exc}; not recording", file=sys.stderr)
                if obs is not None:
                    obs["team_full"] = True
                return False
        if self.store.get_session(sid) is None:
            _timed(obs, self.store.upsert_session, Session(
                id=sid, developer_id=developer, project=project, started_at=ts, share=share,
                transcript_path=redact_text(payload.get("transcript_path")) or None,
            ))
        return True

    def handle(self, payload: dict[str, Any], developer: str | None = None, project: str | None = None,
               share: str | None = None) -> list[Event]:
        tracer = observability.get_tracer()
        if not tracer.enabled:
            return self._handle(payload, developer, project, share, None)
        return self._traced_handle(tracer, payload, developer, project, share)

    def _traced_handle(self, tracer: Any, payload: dict[str, Any], developer: str | None, project: str | None,
                       share: str | None) -> list[Event]:
        """One `collector.hook` span per call (PLAN §10.3). Only already-stored (redacted) data is traced."""
        p = payload if isinstance(payload, dict) else {}
        try:
            user = config.slugify(developer) if developer else config.current_developer()
        except ValueError:
            user = None
        hook = p.get("hook_event_name")
        obs: dict[str, Any] = {"drafts": None, "written": 0, "duplicates": 0, "redactions": Counter(),
                               "store_write_ms": 0.0, "team_full": False, "not_recorded": False}
        inp = {"hook_event_name": hook, "tool_name": p.get("tool_name"), "session_id": p.get("session_id"),
               "project": project or config.current_project(p.get("cwd")),
               "share": share if share in config.SHARE_MODES else config.share_default()}
        with tracer.span("collector.hook", input=inp, user_id=user, session_id=p.get("session_id"),
                         tags=["collector", str(hook)]) as span:
            try:
                events = self._handle(payload, developer, project, share, obs)
            except BaseException:
                span.update(metadata=self._hook_metadata(obs, payload, failed=True))
                raise
            span.update(output={"events": [_event_out(e) for e in events]},
                        metadata=self._hook_metadata(obs, payload),
                        level="WARNING" if obs["team_full"] else None)
            return events

    def _hook_metadata(self, obs: dict[str, Any], payload: Any, failed: bool = False) -> dict[str, Any]:
        if obs["not_recorded"]:
            dropped = draft_count(payload)
        elif failed:
            drafts = obs["drafts"] if obs["drafts"] is not None else draft_count(payload)
            dropped = drafts - obs["written"] - obs["duplicates"]
        else:
            dropped = 0
        return {
            "events_written": obs["written"], "duplicates_skipped": obs["duplicates"],
            "redactions": dict(obs["redactions"]), "store_write_ms": round(obs["store_write_ms"], 3),
            "team_full": obs["team_full"], "dropped_events": max(dropped, 0),
            "store_backend": "postgresql" if hasattr(self.store, "init") else "sqlite",
        }

    def _handle(self, payload: dict[str, Any], developer: str | None, project: str | None, share: str | None,
                obs: dict[str, Any] | None) -> list[Event]:
        developer = config.slugify(developer) if developer else config.current_developer()
        project = project or config.current_project(payload.get("cwd"))
        share = share if share in config.SHARE_MODES else config.share_default()
        ts = payload.get("_ts") or utcnow()
        if not self._ensure_session(payload, developer, project, share, ts, obs):
            if obs is not None:
                obs["not_recorded"] = True
            return []
        session = self.store.get_session(payload["session_id"])
        assert session is not None
        # an existing session keeps its owner/project; the hook only appends evidence
        developer, project = session.developer_id, session.project

        drafts = self._to_events(payload)
        if obs is not None:
            obs["drafts"] = len(drafts)
        events = []
        for etype, fields in drafts:
            content = redact(fields.pop("content", "") or "")
            raw_command = fields.pop("command", None)
            command = redact(raw_command) if raw_command else None
            raw_path = fields.pop("file_path", None)
            path = redact(raw_path) if raw_path else None
            clip = fields.pop("clip", None)
            meta = fields.pop("meta", {})
            kinds = content.kinds + (command.kinds if command else []) + (path.kinds if path else [])
            if kinds:
                meta["redactions"] = sorted(set(kinds))
            ev = Event(
                session_id=session.id, developer_id=developer, project=project, type=etype, ts=ts,
                content=_clip(content.text, clip) if clip else content.text,
                command=command.text if command else None, file_path=path.text if path else None,
                meta=meta, **fields,
            )
            if etype == EventType.ASSISTANT and self._duplicate_assistant(session.id, ev.content):
                if obs is not None:
                    obs["duplicates"] += 1
                continue
            events.append(_timed(obs, self.store.add_event, ev))
            if obs is not None:
                obs["written"] += 1
                obs["redactions"].update(kinds)
            if etype == EventType.PROMPT and not session.title:
                session.title = content.text.strip().splitlines()[0][:100] if content.text.strip() else ""
                _timed(obs, self.store.upsert_session, session)
        if payload.get("hook_event_name") == "SessionEnd":
            session.ended_at = ts
            _timed(obs, self.store.upsert_session, session)
        return events

    def _duplicate_assistant(self, session_id: str, content: str) -> bool:
        ev = self.store.last_event(session_id)
        return bool(ev and ev.type == EventType.ASSISTANT and ev.content == content)

    @staticmethod
    def _to_events(p: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        """Raw drafts: NOT redacted and NOT clipped. `clip` is the length to cut to after redaction."""
        name = p.get("hook_event_name")
        cwd = p.get("cwd")
        if name == "UserPromptSubmit":
            return [(EventType.PROMPT, {"content": p.get("prompt", "")})]
        if name in ("Stop", "SubagentStop"):
            text = p.get("last_assistant_message") or _last_assistant_from_transcript(p.get("transcript_path"))
            return [(EventType.ASSISTANT, {"content": text, "clip": MAX_CONTENT})] if text.strip() else []
        if name == "SessionEnd":
            return [(EventType.SESSION_END, {"content": p.get("reason", ""), "meta": {"reason": p.get("reason")}})]
        if name not in ("PostToolUse", "PostToolUseFailure"):
            return []

        tool = p.get("tool_name", "")
        tool_input = p.get("tool_input") or {}
        failed = name == "PostToolUseFailure"
        if tool == "Bash" or tool == "PowerShell":
            command = tool_input.get("command", "")
            if failed:
                output = str(p.get("error", ""))
            else:
                resp = p.get("tool_response") or {}
                if isinstance(resp, dict):
                    output = "\n".join(x for x in (resp.get("stdout", ""), resp.get("stderr", "")) if x)
                else:
                    output = str(resp)
            etype, status, meta = classify_command(command, output, failed)
            return [(etype, {"content": output, "clip": MAX_CONTENT, "command": command, "tool": tool,
                             "status": status, "meta": meta})]
        if tool in EDIT_TOOLS:
            path = tool_input.get("file_path") or tool_input.get("notebook_path")
            return [(EventType.FILE_EDIT, {
                "content": _edit_summary(tool, tool_input), "clip": MAX_EDIT_CONTENT, "tool": tool,
                "file_path": _relpath(path, cwd),
                "status": Status.FAILED if failed else Status.OK,
            })]
        if failed:
            return [(EventType.ERROR, {"content": str(p.get("error", "")), "clip": MAX_CONTENT, "tool": tool,
                                       "status": Status.FAILED})]
        return []  # reads, searches, etc. are noise for team memory


def handle_hook(store: StoreAPI, payload: dict[str, Any], developer: str | None = None, project: str | None = None,
                share: str | None = None) -> list[Event]:
    return Collector(store).handle(payload, developer=developer, project=project, share=share)


def register_team(store: StoreAPI, team: Iterable[tuple[str, str, str]], projects: dict[str, list[str]]) -> None:
    for dev_id, name, role in team:
        store.add_developer(dev_id, name, role)
    for project, members in projects.items():
        for dev in members:
            store.add_member(project, dev)


def load_dummy_sessions(store: StoreAPI, sessions: Iterable[Any] | None = None) -> int:
    """Register the dummy team and replay every dummy session through the collector."""
    from . import dummy_data

    register_team(store, dummy_data.TEAM, dummy_data.PROJECTS)
    collector = Collector(store)
    count = 0
    for s in sessions if sessions is not None else dummy_data.build_sessions():
        for payload in s.payloads:
            count += len(collector.handle(payload, developer=s.developer, project=s.project, share=s.share))
    return count


def draft_count(payload: Any) -> int:
    """How many events `payload` would produce (pure: `len(Collector._to_events(payload))`, no store)."""
    try:
        return len(Collector._to_events(payload)) if isinstance(payload, dict) else 0
    except Exception:  # noqa: BLE001
        return 0


def _failure_span(tracer: Any, payload: Any, metadata: dict[str, Any]) -> None:
    """`collector.hook` ERROR span for a hook that could not even reach Collector.handle (§10.3)."""
    if not tracer.enabled:
        return
    p = payload if isinstance(payload, dict) else {}
    try:
        user = config.current_developer()
    except ValueError:
        user = None
    hook = p.get("hook_event_name")
    inp = {"hook_event_name": hook, "session_id": p.get("session_id")} if p else None
    with tracer.span("collector.hook", input=inp, user_id=user, session_id=p.get("session_id"),
                     tags=["collector", str(hook or "unknown")]) as span:
        span.update(metadata=metadata, level="ERROR")


def _refresh_summary(store: StoreAPI, payload: dict[str, Any]) -> None:
    """After Stop / SessionEnd. Runs once the events are stored; any failure is only logged."""
    hook = payload.get("hook_event_name")
    if hook not in ("Stop", "SessionEnd") or not payload.get("session_id"):
        return
    try:
        from .extractor import refresh_summary
        refresh_summary(store, payload["session_id"], ended=hook == "SessionEnd")
    except Exception as exc:  # noqa: BLE001
        print(f"team-memory summary error: {exc}", file=sys.stderr)


def main() -> int:
    """Hook entry point. Never fails the developer's session; never calls os._exit (see entry())."""
    tracer = observability.get_tracer("short")  # stdlib LightTracer: no SDK import in the hook
    try:
        raw = sys.stdin.read()
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            _failure_span(tracer, None, {"invalid_json": True, "raw_bytes": len(raw.encode("utf-8", "replace"))})
            raise
        try:
            store = open_store()  # short-lived: one connection; PG down -> StoreUnavailable (logged below)
        except Exception:
            _failure_span(tracer, payload, {"store_unavailable": True, "dropped_events": draft_count(payload)})
            raise
        try:
            handle_hook(store, payload)
            _refresh_summary(store, payload)
        finally:
            store.close()
    except Exception as exc:  # noqa: BLE001 - hooks must never break Claude Code
        print(f"team-memory collector error: {exc}", file=sys.stderr)
    finally:
        observability.shutdown()  # bounded by TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS
    return 0


def entry() -> None:
    """Console script / `python -m` entry. A hung trace export can never extend the hook past its budget."""
    code = main()
    if observability.flush_timed_out():
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
        os._exit(code)
    sys.exit(code)


if __name__ == "__main__":
    entry()
