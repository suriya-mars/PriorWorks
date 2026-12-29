"""Team Memory MCP server: gives every developer's Claude Code access to the team's shared memory.

Register with Claude Code (per developer):
    claude mcp add team-memory --env TEAM_MEMORY_DB=<shared db> --env TEAM_MEMORY_DEVELOPER=<you> \
        -- <python> -m team_memory.mcp_server

TEAM_MEMORY_DB is a SQLite path or a postgresql://user:pass@host:port/db URL (see store.open_store).

The requesting developer is fixed by TEAM_MEMORY_DEVELOPER (never a tool argument), and every tool
reads through the store's visibility filter: own sessions + team-shared sessions of the requester's
projects. Private sessions of others and other projects are never returned.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer

from . import config, observability
from .models import EventType
from .search import SearchEngine
from .store import NotFound, PermissionDenied, StoreAPI, open_store

FEEDBACK_SENTENCE = "If the user says an answer helped or did not help, call rate_answer with its trace id."
_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")

INSTRUCTIONS = """\
Team Memory holds your team's Claude Code development history: problems, what was tried, what failed,
decisions, fixes, files, commits and test evidence, for every teammate who shares their sessions.

Use it BEFORE investigating a bug or designing a feature ("has anyone already solved X?"), when the user
asks how a teammate did something, what they tried, how two approaches differ, or why a decision was made.
Start with ask_team_memory for natural-language questions; use the specific tools for filtered lookups.

When you relay results: cite the session references (e.g. [session:sess-x #12]), name the developer, and
keep the verification level exactly as reported (committed / test_verified / executed /
developer_reported / none). Never present an unverified fix as tested.
"""


def _event_dict(e) -> dict[str, Any]:
    d = e.to_dict()
    d.pop("id", None)
    if d.get("type") in (EventType.COMMAND, EventType.TEST_RUN, EventType.COMMIT):
        d["content"] = (d.get("content") or "")[:600]
    return d


def _values_of(obj: Any, key: str) -> list[Any]:
    """Every value stored under `key` anywhere in a nested dict/list structure, in order."""
    out: list[Any] = []
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k == key:
                    out.append(v)
            stack.extend(reversed(list(cur.values())))
        elif isinstance(cur, (list, tuple)):
            stack.extend(reversed(cur))
    return out


def _cited_sessions(obj: Any, limit: int = 20) -> list[str]:
    out: list[str] = []
    for sid in _values_of(obj, "session_id"):
        if isinstance(sid, str) and sid not in out:
            out.append(sid)
    return out[:limit]


# body(trace_id) -> (result, result_count, object holding "verification" values, cited session ids or None)
ToolBody = Callable[[str | None], tuple[Any, int, Any, list[str] | None]]


def build_server(store: StoreAPI | None = None, requester: str | None = None,
                 now: datetime | None = None) -> MCPServer:
    # long-lived process: pooled connections on Postgres; no fallback to SQLite if PG is down
    store = store or open_store(long_lived=True)
    requester = config.slugify(requester) if requester else config.current_developer()
    engine = SearchEngine(store, now=now)
    tracing = observability.get_tracer().enabled
    instructions = INSTRUCTIONS + (FEEDBACK_SENTENCE + "\n" if tracing else "")
    mcp = MCPServer(name="team-memory", instructions=instructions, version="0.1.0")
    # one stdio server = one Claude Code session (PLAN §10.3)
    mcp_session = f"mcp:{requester}:{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}:{os.getpid()}"

    def run(name: str, arguments: dict[str, Any], body: ToolBody, add_trace_id: bool = True) -> Any:
        """One `mcp.<tool>` root span per call. With tracing off, the body runs untouched."""
        tracer = observability.get_tracer()
        if not tracer.enabled:
            return body(None)[0]
        with tracer.span(f"mcp.{name}", input=arguments, as_type="tool", user_id=requester,
                         session_id=mcp_session, tags=["mcp", name]) as span:
            trace_id = span.trace_id
            result, count, source, sessions = body(trace_id)
            tool_error = isinstance(result, dict) and "error" in result
            src = result if source is None else source
            span.update(output=result, metadata={
                "requester": requester, "result_count": count,
                "verification_levels": sorted({v for v in _values_of(src, "verification") if isinstance(v, str)}),
                "session_ids": (sessions if sessions is not None else _cited_sessions(src))[:20],
                "tool_error": tool_error,
            }, level="WARNING" if tool_error else None)
            if add_trace_id and trace_id and isinstance(result, dict):
                result = {**result, "trace_id": trace_id}
            return result

    @mcp.tool()
    def ask_team_memory(question: str) -> str:
        """Ask a natural-language question about the team's development history, e.g. "How did Sunil
        implement JWT authentication?", "What did Rohit try before fixing the database timeout?",
        "Has anyone already solved refresh token rotation?", "How did Rohit's auth differ from Sunil's?".
        Returns an evidence-cited markdown answer."""
        def body(trace_id: str | None):
            answer = engine.ask(requester, question)
            refs = ", ".join(answer.sessions) if answer.sessions else "none"
            trace = f"; trace: {trace_id}" if trace_id else ""
            text = f"{answer.text}\n\n_intent: {answer.intent}; sessions: {refs}{trace}_"
            return text, len(answer.sessions), answer.data, list(answer.sessions)
        return run("ask_team_memory", {"question": question}, body)

    @mcp.tool()
    def search_team_memory(query: str, developer: str | None = None, project: str | None = None,
                           limit: int = 5) -> dict[str, Any]:
        """Hybrid keyword + semantic search over shared decision records and session events.
        Optionally filter by developer (name or id) and project."""
        def body(trace_id: str | None):
            hits = engine.search(requester, query, developer=developer, project=project, limit=min(limit, 20))
            result = {"results": [{
                "session_id": h.session_id, "developer_id": h.developer_id, "project": h.project,
                "score": round(h.score, 4), "snippets": h.snippets[:3],
                "decision": h.decision.to_dict() if h.decision else None,
            } for h in hits]}
            return result, len(result["results"]), None, None
        return run("search_team_memory", {"query": query, "developer": developer, "project": project,
                                          "limit": limit}, body)

    @mcp.tool()
    def get_developer_activity(developer: str, project: str | None = None, since: str | None = None,
                               until: str | None = None, event_type: str | None = None,
                               limit: int = 50) -> dict[str, Any]:
        """Raw activity of one developer (prompts, commands, test runs, file edits, commits).
        since/until are ISO-8601 timestamps (UTC). event_type: prompt, assistant, command, file_edit,
        test_run, error, commit."""
        def body(trace_id: str | None):
            if event_type and event_type not in EventType.ALL:
                return {"error": f"event_type must be one of {list(EventType.ALL)}"}, 0, None, None
            events = engine.developer_activity(requester, developer, project=project, since=since, until=until,
                                               event_types=[event_type] if event_type else None,
                                               limit=min(limit, 200))
            result = {"developer": developer, "count": len(events), "events": [_event_dict(e) for e in events]}
            return result, result["count"], None, None
        return run("get_developer_activity", {"developer": developer, "project": project, "since": since,
                                              "until": until, "event_type": event_type, "limit": limit}, body)

    @mcp.tool()
    def get_problem_history(problem: str, developer: str | None = None) -> dict[str, Any]:
        """How a problem was investigated: attempts (with outcomes), errors, solution, files, commits and
        verification level, for the best matching sessions (optionally one developer's)."""
        def body(trace_id: str | None):
            result = {"matches": engine.problem_history(requester, problem, developer=developer)}
            return result, len(result["matches"]), None, None
        return run("get_problem_history", {"problem": problem, "developer": developer}, body)

    @mcp.tool()
    def compare_implementations(developer1: str, developer2: str, topic: str) -> dict[str, Any]:
        """Compare how two developers approached the same topic (approach, files, verification)."""
        def body(trace_id: str | None):
            result = engine.compare(requester, developer1, developer2, topic)
            found = sum(1 for side in ("developer1", "developer2") if (result.get(side) or {}).get("found"))
            return result, found, None, None
        return run("compare_implementations", {"developer1": developer1, "developer2": developer2,
                                               "topic": topic}, body)

    @mcp.tool()
    def get_decision_history(feature: str) -> dict[str, Any]:
        """Decisions recorded about a feature: problem, alternatives considered, decision, outcome."""
        def body(trace_id: str | None):
            records = engine.decision_history(requester, feature)
            result = {"decisions": [{
                "session_id": r.session_id, "developer_id": r.developer_id, "project": r.project,
                "problem": r.problem, "alternatives": r.alternatives, "decision": r.decision,
                "solution": r.solution, "verification": r.verification, "commits": r.commits,
                "evidence": r.evidence,
            } for r in records]}
            return result, len(result["decisions"]), None, None
        return run("get_decision_history", {"feature": feature}, body)

    @mcp.tool()
    def get_related_sessions(file_path: str) -> dict[str, Any]:
        """Sessions in which teammates changed a file (path relative to the project root)."""
        def body(trace_id: str | None):
            result = {"file_path": file_path, "sessions": engine.related_sessions(requester, file_path)}
            return result, len(result["sessions"]), None, None
        return run("get_related_sessions", {"file_path": file_path}, body)

    @mcp.tool()
    def get_session_timeline(session_id: str) -> dict[str, Any]:
        """The full recorded evidence (redacted events in order) of one session you are allowed to see."""
        def body(trace_id: str | None):
            if not store.can_view(requester, session_id):
                return {"error": f"session {session_id!r} not found or not shared with you"}, 0, None, None
            session = store.get_session(session_id)
            decision = store.get_decision(session_id)
            result = {
                "session": {"id": session.id, "developer_id": session.developer_id, "project": session.project,
                            "started_at": session.started_at, "ended_at": session.ended_at,
                            "share": session.share, "title": session.title},
                "decision": decision.to_dict() if decision else None,
                "events": [_event_dict(e) for e in store.get_events(session_id)],
            }
            return result, len(result["events"]), None, [session.id]
        return run("get_session_timeline", {"session_id": session_id}, body)

    @mcp.tool()
    def share_session(session_id: str, share: str) -> dict[str, Any]:
        """Share one of YOUR sessions with your project team ("team") or make it private ("private")."""
        def body(trace_id: str | None):
            try:
                s = store.set_share(session_id, share, requester)
            except (NotFound, PermissionDenied, ValueError) as exc:
                return {"error": str(exc)}, 0, None, None
            return {"session_id": s.id, "share": s.share}, 1, None, None
        return run("share_session", {"session_id": session_id, "share": share}, body)

    @mcp.tool()
    def team_roster() -> dict[str, Any]:
        """Team members (max 20), their roles and projects, and who you are."""
        def body(trace_id: str | None):
            devs = store.list_developers()
            result = {
                "you": requester, "size": len(devs), "max_size": config.MAX_TEAM_SIZE,
                "members": [{"id": d.id, "name": d.name, "role": d.role, "projects": store.projects_of(d.id)}
                            for d in devs],
            }
            return result, result["size"], None, []
        return run("team_roster", {}, body)

    @mcp.tool()
    def rate_answer(trace_id: str, helpful: bool, note: str | None = None) -> dict[str, Any]:
        """Tell the Team Memory admins whether an answer helped. trace_id is the id after "trace:" in an
        ask_team_memory answer (or the "trace_id" key of another tool's result); note is optional."""
        def body(_own_trace: str | None):
            result = _rate(trace_id, helpful, note)
            return result, 1 if result.get("ok") else 0, None, []
        return run("rate_answer", {"trace_id": trace_id, "helpful": helpful, "note": note}, body,
                   add_trace_id=False)

    def _rate(trace_id: Any, helpful: Any, note: Any) -> dict[str, Any]:
        """Write one BOOLEAN `helpful` score (PLAN §10.3). No Langfuse read: reveals nothing about traces."""
        if not isinstance(trace_id, str) or not _TRACE_ID_RE.match(trace_id):
            return {"ok": False, "error": "invalid trace_id"}
        tracer = observability.get_tracer()
        if not tracer.enabled:
            return {"ok": False, "error": "feedback not recorded: tracing is disabled"}
        comment = None
        if note:
            comment = str(observability.scrub(str(note))[0])[:500]
        try:
            ok = tracer.score_trace(
                trace_id, "helpful", bool(helpful), comment=comment,
                score_id=hashlib.sha256(f"{trace_id}:helpful:{requester}".encode()).hexdigest()[:32],
                metadata={"rater": requester},
            )
        except Exception:  # noqa: BLE001 - never raises
            ok = False
        if not ok:
            return {"ok": False, "error": "feedback not recorded"}
        return {"ok": True, "trace_id": trace_id, "helpful": bool(helpful)}

    return mcp


def main() -> int:
    from .store import StoreUnavailable

    try:
        server = build_server()
    except StoreUnavailable as exc:
        print(f"team-memory: {exc}", file=sys.stderr)
        return 1
    atexit.register(observability.shutdown, 2.0)
    server.run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
