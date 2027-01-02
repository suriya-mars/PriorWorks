"""Team Memory MCP server: gives every developer's Claude Code access to the team's shared memory.

Register with Claude Code (per developer):
    claude mcp add team-memory --env TEAM_MEMORY_DB=<shared db> --env TEAM_MEMORY_DEVELOPER=<you> \
        -- <python> -m team_memory.mcp_server

TEAM_MEMORY_DB is a SQLite path or a postgresql://user:pass@host:port/db URL (see store.open_store).

The requesting developer is fixed by TEAM_MEMORY_DEVELOPER (never a tool argument), and every tool
reads through the store's visibility filter: own sessions + team-shared sessions of the requester's
projects. Private sessions of others and other projects are never returned.

Every tool result is at most MAX_TOOL_CHARS long (PLAN §11.6). A result that is too large first loses the
middle of long lists inside records (`<name>_omitted` says how many), then the end of long strings, then
trailing items; it always stays valid JSON and says how to get the rest.

get_session_timeline sends a session's decision record once and gives out a limited number of pages; the end
of a session and the events its record cites always open (PLAN §11.9).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer

from . import config, observability
from .models import EventType
from .search import MAX_ATTEMPT_FILES, SearchEngine, pick_attempts
from .store import NotFound, PermissionDenied, StoreAPI, open_store

FEEDBACK_SENTENCE = "If the user says an answer helped or did not help, call rate_answer with its trace id."
_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")

MAX_TOOL_CHARS = 24_000       # hard cap on every tool result, about 6K tokens
_TRACE_ROOM = 60              # kept free for the "trace_id" key that run() adds
MAX_LIST = 10                 # items kept of a long list inside a record
MAX_EVENT_CONTENT = 1_500     # per event in a timeline page of more than one event
MAX_ACTIVITY_OUTPUT = 600     # per command output in get_developer_activity
MAX_PAGE = 100
PAGES_BEFORE_NOTICE = 5       # timeline pages of one session
PAGES_FORGOTTEN_AFTER = 600   # seconds without reading that session: a new question
MAX_SESSION_PAGES = 10        # pages of one session ...
MAX_TOTAL_PAGES = 20          # ... and of all sessions read lately, per server process
END_EVENTS = 50               # the last events of a session always open
JUMP_EVENTS = 15              # so does a page this small that holds an event cited in the record
_MAIN_LISTS = ("results", "events", "matches", "decisions", "sessions", "members")
_ID_KEYS = frozenset({"session_id", "developer_id", "trace_id", "id"})

INSTRUCTIONS = f"""\
Team Memory holds your team's Claude Code development history: problems, what was tried, what failed,
decisions, fixes, files, commits and test evidence, for every teammate who shares their sessions.

Use it BEFORE investigating a bug or designing a feature ("has anyone already solved X?"), when the user
asks how a teammate did something, what they tried, how two approaches differ, or why a decision was made.
Start with ask_team_memory for natural-language questions; use the specific tools for filtered lookups.

When you relay results: cite the session references (e.g. [session:sess-x #12]), name the developer, and
keep the verification level exactly as reported (committed / test_verified / executed /
developer_reported / none). Never present an unverified fix as tested.
Results marked "in progress" (in_progress / live = true) come from a session that is still running: they are
not final, so say so when you relay them.

Long results are shortened: "*_omitted" counts, "content_truncated" and "truncated" with a "note" tell you
what is missing.

Reading a session costs tokens, so read as little as answers the question:
1. Start from the summary (ask_team_memory or get_problem_history). It is often enough.
2. Need the evidence? Open the events cited for the solution and the verification first; they are usually near
   the end. Do not start at event 1. [session:S #120] means event 120 of session S: call
   get_session_timeline(S, from_seq=115, limit=15) around it, or from_seq=120, limit=1 for that event in full.
3. Continue with from_seq = next_seq only while the answer is still missing. You get at most {MAX_SESSION_PAGES} pages of
   one session and {MAX_TOTAL_PAGES} over all sessions. After that only the end of a session and the events its record
   cites still open: answer with what you have and say what is missing.
4. The decision record comes with the first page of a session only. Later pages say so in "decision_note".
"""


def _event_dict(e, max_content: int | None = None) -> dict[str, Any]:
    """One event as JSON. Without `max_content` only command outputs are clipped."""
    d = e.to_dict()
    d.pop("id", None)
    if max_content is None and d.get("type") in (EventType.COMMAND, EventType.TEST_RUN, EventType.COMMIT):
        max_content = MAX_ACTIVITY_OUTPUT
    if max_content is not None:
        for key in ("content", "command"):
            if len(d.get(key) or "") > max_content:
                d[key] = d[key][:max_content]
                d[f"{key}_truncated"] = True
    return d


# ------------------------------------------------------------------------------- size limits
def _size(obj: Any) -> int:
    return len(json.dumps(obj))


def _shorten_lists(obj: Any, files_limit: int = MAX_LIST) -> Any:
    """Copy of `obj` with long lists inside records cut, each with an `<name>_omitted` count."""
    if isinstance(obj, list):
        return [_shorten_lists(v, files_limit) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[str, Any] = {}
    for key, value in obj.items():
        if key == "attempts" and isinstance(value, list) and all(isinstance(a, dict) for a in value):
            shown = pick_attempts([a.get("outcome", "") for a in value])
            numbered = len(shown) < len(value)
            out[key] = [_shorten_lists({"number": i + 1, **value[i]} if numbered else value[i], MAX_ATTEMPT_FILES)
                        for i in shown]
            if numbered:
                out["attempts_omitted"] = len(value) - len(shown)
        elif key == "evidence" and isinstance(value, dict):
            out[key] = {k: v[:MAX_LIST] if isinstance(v, list) else v for k, v in value.items()}
            omitted = {k: len(v) - MAX_LIST for k, v in value.items() if isinstance(v, list) and len(v) > MAX_LIST}
            if omitted:
                out["evidence_omitted"] = omitted
        elif isinstance(value, list) and key not in _MAIN_LISTS:
            limit = files_limit if key == "files" else MAX_LIST
            # the last commits carry the current state of the work, as in the ask answers
            kept = value[-limit:] if key == "commits" else value[:limit]
            out[key] = _shorten_lists(kept, files_limit)
            if len(value) > limit:
                out[f"{key}_omitted"] = len(value) - limit
        else:
            out[key] = _shorten_lists(value, files_limit)
    return out


def _clip_strings(obj: Any, limit: int) -> Any:
    if isinstance(obj, str):
        return obj if len(obj) <= limit else obj[:max(limit - 3, 0)] + "..."
    if isinstance(obj, list):
        return [_clip_strings(v, limit) for v in obj]
    if isinstance(obj, dict):
        return {k: v if k in _ID_KEYS and _size(v) <= 300 else _clip_strings(v, limit) for k, v in obj.items()}
    return obj


def _fit(result: dict[str, Any], how: str) -> dict[str, Any]:
    """`result` within the cap (see the module docstring). A result that already fits is returned as is."""
    cap = MAX_TOOL_CHARS - _TRACE_ROOM
    if _size(result) <= cap:
        return result
    short = _shorten_lists(result)
    if _size(short) <= cap:
        return short
    flags = {"truncated": True, "note": f"Long text was shortened to fit. {how}"}
    out = short
    for limit in (2_000, 1_000, 500):
        out = {**_clip_strings(short, limit), **flags}
        if _size(out) <= cap:
            return out
    # drop trailing items, always from the longest list (compare_implementations has one list per side)
    lists = [out[k] for k in _MAIN_LISTS if isinstance(out.get(k), list)]
    lists += [v["items"] for v in out.values() if isinstance(v, dict) and isinstance(v.get("items"), list)]
    dropped = 0
    while _size(out) > cap and any(len(x) > 1 for x in lists):
        max(lists, key=len).pop()
        dropped += 1
        out["note"] = f"{dropped} more item(s) not shown and long text shortened to fit. {how}"
        if "count" in out:
            out["count"] = len(out["events"])
    for limit in (250, 120, 60):
        if _size(out) <= cap:
            return out
        out = {**_clip_strings(out, limit), "note": out["note"]}
    return out if _size(out) <= cap else {**flags, "note": f"The result was too large to show. {how}"}


def _fit_text(text: str, footer: str) -> str:
    """`text` + `footer` within the cap: cut at a line end, with a note; the footer always survives."""
    if len(text) + len(footer) <= MAX_TOOL_CHARS:
        return text + footer
    note = ("\n\n(Answer cut to fit. Ask a narrower question, or read the cited sessions with "
            "get_session_timeline.)")
    head = text[:MAX_TOOL_CHARS - len(footer) - len(note)]
    end = head.rfind("\n")
    return (head[:end] if end > 0 else head).rstrip() + note + footer


def _timeline_page(head: dict[str, Any], rest: list[Any], total: int, limit: int,
                   notice: str | None = None) -> dict[str, Any]:
    """One page: `head` (session and decision, or its note) and up to `limit` events of `rest`, which are the
    next `limit + 1` events by seq. `next_seq` is the first event not returned, so no event is skipped when a
    page holds fewer events than asked for."""
    cap = MAX_TOOL_CHARS - _TRACE_ROOM
    page = [_event_dict(e, MAX_TOOL_CHARS if limit == 1 else MAX_EVENT_CONTENT) for e in rest[:limit]]

    def build() -> dict[str, Any]:
        out = {**head, "total_events": total,
               "next_seq": rest[len(page)].seq if len(page) < len(rest) else None, "events": page}
        if len(page) < min(limit, len(rest)):
            out |= {"truncated": True, "note": "Fewer events than asked for, to fit. Continue with from_seq=next_seq."}
        if notice and out["next_seq"] is not None:
            out["notice"] = notice
        return out

    if _size(build()) <= cap:
        return build()
    head = {**head, "session": _clip_strings(head["session"], 300)}
    if head.get("decision"):
        head["decision"] = _shorten_lists(head["decision"])
        for clip in (500, 250, 100):
            if _size(head["decision"]) <= cap // 3:
                break
            head["decision"] = _clip_strings(head["decision"], clip)
    while len(page) > 1 and _size(build()) > cap:
        page.pop()
    if _size(build()) > cap:  # a single event: keep as much of its text as fits
        full, low, high = page[0], 0, MAX_TOOL_CHARS
        while low < high:
            mid = (low + high + 1) // 2
            page[0] = {**_clip_strings(full, mid), "content_truncated": True}
            low, high = (mid, high) if _size(build()) <= cap else (low, mid - 1)
        page[0] = {**_clip_strings(full, low), "content_truncated": True}
    return build()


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


def _cited(record: dict[str, Any] | None) -> tuple[set[int], list[int]]:
    """(every event, the solution and verification events) cited in the record as Claude sees it: the full
    lists of a long session cite nearly all of its events."""
    shown = _shorten_lists(record or {})
    lists = shown.get("evidence") or {}
    proof = {seq for key in ("solution", "verification") for seq in lists.get(key) or []}
    every = {seq for seqs in lists.values() for seq in seqs}
    every.update(seq for a in shown.get("attempts") or [] for seq in a.get("evidence") or [])
    return every, sorted(proof)


@dataclass
class _Reading:
    """What this server process has sent of one session."""
    last: float = 0.0          # when its last page was served
    pages: int = 0             # for the reminder
    counted: int = 0           # for the page cap: jumps to cited events are free
    record: str | None = None  # SHA-256 of the decision record that was sent


# body(trace_id) -> (result, result_count, object holding "verification" values, cited session ids or None)
ToolBody = Callable[[str | None], tuple[Any, int, Any, list[str] | None]]


def build_server(store: StoreAPI | None = None, requester: str | None = None,
                 now: datetime | None = None) -> MCPServer:
    # long-lived process: pooled connections on Postgres; no fallback to SQLite if PG is down
    store = store or open_store(long_lived=True)
    requester = config.slugify(requester) if requester else config.current_developer()
    engine = SearchEngine(store, now=now)
    tracing = observability.get_tracer().enabled
    instructions = (INSTRUCTIONS + f"\nThe team's time zone is {engine.tz}. Dates and times you pass without an offset "
                    "are read in it; timestamps in JSON results are UTC.\n"
                    + (FEEDBACK_SENTENCE + "\n" if tracing else ""))
    mcp = MCPServer(name="team-memory", instructions=instructions, version="0.1.0")
    # one stdio server = one Claude Code session (PLAN §10.3)
    mcp_session = f"mcp:{requester}:{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}:{os.getpid()}"

    readings: dict[str, _Reading] = {}  # by session id
    readings_lock = threading.Lock()    # tools run in worker threads

    def take_page(session_id: str, always_open: bool, free: bool) -> _Reading | None:
        """Count one page of a session, or None if the page cap is reached (which counts nothing)."""
        now_s = time.monotonic()
        for sid in [s for s, r in readings.items() if now_s - r.last > PAGES_FORGOTTEN_AFTER]:
            del readings[sid]
        reading = readings.get(session_id) or _Reading()
        if not always_open and (reading.counted >= MAX_SESSION_PAGES
                                or sum(r.counted for r in readings.values()) >= MAX_TOTAL_PAGES):
            return None
        reading.last, reading.pages = now_s, reading.pages + 1
        reading.counted += not free
        readings[session_id] = reading
        return reading

    def page_notice(count: int) -> str | None:
        """From the 5th page of one session on, a reminder. Never a limit."""
        if count < PAGES_BEFORE_NOTICE:
            return None
        return (f"You have read {count} pages of this session. Is this enough to answer? If so, stop here; if not, "
                "go straight to the event you need with from_seq.")

    def run(name: str, arguments: dict[str, Any], body: ToolBody, add_trace_id: bool = True,
            how: str = "Ask for something narrower.") -> Any:
        """One `mcp.<tool>` root span per call. Dict results are cut to the size cap (`how` = how to get the rest)."""
        tracer = observability.get_tracer()
        if not tracer.enabled:
            result = body(None)[0]
            return _fit(result, how) if isinstance(result, dict) else result
        with tracer.span(f"mcp.{name}", input=arguments, as_type="tool", user_id=requester,
                         session_id=mcp_session, tags=["mcp", name]) as span:
            trace_id = span.trace_id
            result, count, source, sessions = body(trace_id)
            if isinstance(result, dict):
                result = _fit(result, how)
                count = next((len(result[k]) for k in _MAIN_LISTS if isinstance(result.get(k), list)), count)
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
            refs = ", ".join(answer.sessions[:20]) if answer.sessions else "none"
            if len(answer.sessions) > 20:
                refs += f", +{len(answer.sessions) - 20} more"
            trace = f"; trace: {trace_id}" if trace_id else ""
            text = _fit_text(answer.text, f"\n\n_intent: {answer.intent}; sessions: {refs}{trace}_")
            return text, len(answer.sessions), answer.data, list(answer.sessions)
        return run("ask_team_memory", {"question": question}, body)

    @mcp.tool()
    def search_team_memory(query: str, developer: str | None = None, project: str | None = None,
                           limit: int = 5) -> dict[str, Any]:
        """Hybrid keyword + semantic search over shared decision records and session events.
        Optionally filter by developer (name or id) and project."""
        def body(trace_id: str | None):
            hits = engine.search(requester, query, developer=developer, project=project, limit=max(1, min(limit, 20)))
            result = {"results": [{
                "session_id": h.session_id, "developer_id": h.developer_id, "project": h.project,
                "score": round(h.score, 4), "snippets": h.snippets[:3],
                "decision": h.decision.to_dict() if h.decision else None,
                "in_progress": bool(h.decision and h.decision.live),
                "last_update": engine.last_update(requester, h.decision) if h.decision else None,
            } for h in hits]}
            return result, len(result["results"]), None, None
        return run("search_team_memory", {"query": query, "developer": developer, "project": project,
                                          "limit": limit}, body,
                   how="Use a smaller limit or a developer/project filter, or get_session_timeline for one session.")

    @mcp.tool()
    def get_developer_activity(developer: str, project: str | None = None, since: str | None = None,
                               until: str | None = None, event_type: str | None = None,
                               limit: int = 50) -> dict[str, Any]:
        """Raw activity of one developer (prompts, commands, test runs, file edits, commits).
        since/until: a date (2026-12-13) or a time (2026-12-13T09:30:00), in the team's time zone unless an
        offset is given. A date as until includes that whole day, so for "13th December" pass the same date as
        since and until. event_type: prompt, assistant, command, file_edit, test_run, error, commit."""
        def body(trace_id: str | None):
            if event_type and event_type not in EventType.ALL:
                return {"error": f"event_type must be one of {list(EventType.ALL)}"}, 0, None, None
            try:
                events = engine.developer_activity(requester, developer, project=project, since=since, until=until,
                                                   event_types=[event_type] if event_type else None,
                                                   limit=max(1, min(limit, 200)))
            except ValueError as exc:
                return {"error": str(exc)}, 0, None, None
            result = {"developer": developer, "count": len(events), "events": [_event_dict(e) for e in events]}
            return result, result["count"], None, None
        return run("get_developer_activity", {"developer": developer, "project": project, "since": since,
                                              "until": until, "event_type": event_type, "limit": limit}, body,
                   how="Events are oldest first: call again with since = ts of the last event shown, or filter by "
                       "event_type; get_session_timeline shows an event in full.")

    @mcp.tool()
    def get_problem_history(problem: str, developer: str | None = None) -> dict[str, Any]:
        """How a problem was investigated: attempts (with outcomes), errors, solution, files, commits and
        verification level, for the best matching sessions (optionally one developer's)."""
        def body(trace_id: str | None):
            result = {"matches": engine.problem_history(requester, problem, developer=developer)}
            return result, len(result["matches"]), None, None
        return run("get_problem_history", {"problem": problem, "developer": developer}, body,
                   how="Filter by developer, or use get_session_timeline for the full evidence of one session.")

    @mcp.tool()
    def compare_implementations(developer1: str, developer2: str, topic: str) -> dict[str, Any]:
        """Compare how two developers approached the same topic (approach, files, verification)."""
        def body(trace_id: str | None):
            result = engine.compare(requester, developer1, developer2, topic)
            found = sum(1 for side in ("developer1", "developer2") if (result.get(side) or {}).get("found"))
            return result, found, None, None
        return run("compare_implementations", {"developer1": developer1, "developer2": developer2,
                                               "topic": topic}, body,
                   how="Use a narrower topic, or get_problem_history for one developer.")

    @mcp.tool()
    def get_decision_history(feature: str) -> dict[str, Any]:
        """Decisions recorded about a feature: problem, alternatives considered, decision, outcome."""
        def body(trace_id: str | None):
            records = engine.decision_history(requester, feature)
            result = {"decisions": [{
                "session_id": r.session_id, "developer_id": r.developer_id, "project": r.project,
                "problem": r.problem, "alternatives": r.alternatives, "decision": r.decision,
                "solution": r.solution, "verification": r.verification, "commits": r.commits,
                "evidence": r.evidence, "in_progress": r.live, "last_update": engine.last_update(requester, r),
            } for r in records]}
            return result, len(result["decisions"]), None, None
        return run("get_decision_history", {"feature": feature}, body,
                   how="Name the feature more precisely, or use get_session_timeline for one session.")

    @mcp.tool()
    def get_related_sessions(file_path: str) -> dict[str, Any]:
        """Sessions in which teammates changed a file (path relative to the project root)."""
        def body(trace_id: str | None):
            result = {"file_path": file_path, "sessions": engine.related_sessions(requester, file_path)}
            return result, len(result["sessions"]), None, None
        return run("get_related_sessions", {"file_path": file_path}, body,
                   how="Sessions are most recent first; use a longer path, or get_session_timeline for one session.")

    @mcp.tool()
    def get_session_timeline(session_id: str, from_seq: int = 1, limit: int = 50,
                             include_decision: bool = False) -> dict[str, Any]:
        """The recorded evidence (redacted events in order) of one session you are allowed to see, one page
        at a time (limit 1..100 events from from_seq). To check a citation [session:S #120], start near it
        (from_seq=115, limit=15) instead of at 1. Continue with from_seq = next_seq only while you still need
        more; null means the end. Long event content is clipped (content_truncated); limit=1 returns that one
        event in full. The decision record comes with the first page only, and again when it changed;
        include_decision=true sends it once more. The number of pages is limited (page_limit_reached)."""
        def body(trace_id: str | None):
            if not store.can_view(requester, session_id):
                return {"error": f"session {session_id!r} not found or not shared with you"}, 0, None, None
            first, size = max(1, min(from_seq, 2**31)), max(1, min(limit, MAX_PAGE))
            session = store.get_session(session_id)
            decision = store.get_decision(session_id)
            record = decision.to_dict() if decision else None
            brief = {"id": session.id, "title": session.title,
                     "in_progress": decision.live if decision else session.ended_at is None}
            total = store.count_events(session_id)
            end = max(1, total - END_EVENTS + 1)  # seqs count up from 1
            cited, proof = _cited(record)
            jump = size <= JUMP_EVENTS and any(first <= seq < first + size for seq in cited)
            digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
            with readings_lock:
                reading = take_page(session_id, always_open=jump or first >= end, free=jump)
                if reading is not None:
                    pages, sent = reading.pages, reading.record == digest
                    reading.record = digest
            if reading is None:
                seqs = ", ".join(f"#{s}" for s in proof)
                open_events = (f"the events cited for the solution and the verification ({seqs}), "
                               f"with limit={JUMP_EVENTS} or less, and " if proof else "")
                return {"session": brief, "total_events": total, "events": [], "page_limit_reached": True, "note": (
                    "Page limit reached. Answer with what you have and say what is missing, or ask the user for a "
                    f"narrower question. You can still open {open_events}the end of the session (from_seq={end} or "
                    "later).")}, 0, None, [session.id]
            if sent and not include_decision:
                head = {"session": brief}
                head |= {"decision": None} if record is None else {"decision_note": (
                    "The decision record is unchanged since it was sent to you. If you do not have it, call again "
                    "with include_decision=true.")}
            else:
                head = {"session": {"id": session.id, "developer_id": session.developer_id, "project": session.project,
                                    "started_at": session.started_at, "ended_at": session.ended_at,
                                    "share": session.share, "title": session.title,
                                    "in_progress": brief["in_progress"]}, "decision": record}
            result = _timeline_page(head, store.get_events(session_id, first, size + 1), total, size, page_notice(pages))
            return result, len(result["events"]), None, [session.id]
        return run("get_session_timeline", {"session_id": session_id, "from_seq": from_seq, "limit": limit,
                                            "include_decision": include_decision}, body, how="Use a smaller limit.")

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
    except (StoreUnavailable, ValueError) as exc:  # ValueError: a bad setting, e.g. TEAM_MEMORY_TIMEZONE
        print(f"team-memory: {exc}", file=sys.stderr)
        return 1
    atexit.register(observability.shutdown, 2.0)
    server.run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
