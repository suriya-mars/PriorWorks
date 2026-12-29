"""Knowledge extraction: turn a session's raw Events into a DecisionRecord.

Core principle: keep apart what Claude *suggested* (assistant text), what was *executed*
(commands / edits), what *tests verified* (passing test runs) and what was *committed*.
Text never raises the verification level; only events do. The developer saying
"that worked" reaches at most DEVELOPER_REPORTED.

`heuristic_extract` is deterministic and dependency-free. `llm_extract` optionally asks
Claude for the narrative fields (problem, tags, alternatives, decision, attempts, solution)
while verification, files, commits and errors are always recomputed by the heuristic.
"""

from __future__ import annotations

import contextvars
import json
import re
from typing import Any

from . import observability
from .models import Attempt, DecisionRecord, Event, EventType, Outcome, Session, Status, Verification, utcnow
from .store import StoreAPI

LLM_MODEL = "claude-opus-5-5"
# llm_extract reports why it fell back here (read by extract_session's span); unset outside extract_session
_LLM_INFO: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("extractor_llm_info", default=None)

PROBLEM_LIMIT = 200
ATTEMPT_LIMIT = 240
SENTENCE_LIMIT = 200
ERROR_LIMIT = 200

# ----------------------------------------------------------------- vocabularies
_TAG_PATTERNS: dict[str, str] = {
    "auth": r"\bauth\w*|\bauthenticat\w*",
    "jwt": r"\bjwts?\b|\bjose\b",
    "session": r"\bsessions?\b",
    "token": r"\btokens?\b",
    "refresh": r"\brefresh\b",
    "timeout": r"\btime\s?outs?\b|\btimed out\b|\btiming out\b",
    "database": r"\bdatabases?\b|\bdb\b|\bpostgres\w*|\bpsql\b|\bsql\b|\bsqlalchemy\b|\bpsycopg2?\b|\bwarehouse\b",
    "query": r"\bquery\b|\bqueries\b",
    "index": r"\bindex(es)?\b",
    "pool": r"\bpool\w*",
    "redis": r"\bredis\b",
    "cache": r"\bcach\w*",
    "test": r"\btests?\b|\btesting\b|\bpytest\b|\bjest\b",
    "flaky": r"\bflaky\b",
    "webhook": r"\bwebhooks?\b",
    "stripe": r"\bstripe\b",
    "docker": r"\bdocker\w*",
    "ci": r"\bci\b|\bgithub actions\b|\bworkflows?\b",
    "login": r"\blog ?in\b|\blogout\b",
    "react": r"\breact\b|\btsx\b",
    "mobile": r"\bmobile\b|\bios\b|\bandroid\b|\breact-native\b",
    "csv": r"\bcsv\b",
    "migration": r"\bmigrat\w*|\balembic\b",
    "rate-limit": r"\brate[\s-]?limit\w*",
    "logging": r"\blogging\b|\blogs?\b",
    "payment": r"\bpayments?\b",
    "refund": r"\brefunds?\b",
    "notification": r"\bnotifications?\b|\bfirebase cloud messaging\b",
    "airflow": r"\bairflow\b|\bdags?\b",
    "dbt": r"\bdbt\b",
    "keychain": r"\bkeychain\b|\bkeystore\b",
    "security": r"\bxss\b|\bsecrets?\b|\bencrypt\w*",
    "performance": r"\bslow\b|\bfast\b|\bperformance\b|\bspeed up\b",
    "frontend": r"\bdashboard\b|\bfrontend\b",
    "ml": r"\bmodel training\b|\bfraud\b|\bml\b",
}
_TAG_RES = {tag: re.compile(p) for tag, p in _TAG_PATTERNS.items()}

_ALT_RE = re.compile(r"\bvs\.?(?=\s|$)|\bversus\b|\bcompare\b|\balternatives?\b|\binstead of\b|\boptions?\b")
_DECISION_RE = re.compile(
    r"let's go with|\bgo with\b|\bdecision:|\bwe'll use\b|\bi'll use\b|\bchose\b|\bdecided\b|\brecommend"
)
_NEGATIVE_RE = re.compile(
    r"\bstill\b|\bdoesn't work\b|\bdoes not work\b|\bnot working\b|\bsame error\b|\bdidn't help\b|\bfailing\b"
)
_POSITIVE_RE = re.compile(r"\bthat worked\b|\bfixed it\b|\bworks now\b|\bthanks, that\b|\bis fast now\b")
_ERROR_LINE_RE = re.compile(r"\w+(\.\w+)*(Error|Exception)\b.*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_EXIT_CODE_RE = re.compile(r"^exit code \d+$", re.IGNORECASE)


# ---------------------------------------------------------------- text helpers
def _norm(text: str | None) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'")


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _sentences(text: str | None) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(_norm(text)) if s and s.strip()]


def _first_sentences(text: str | None, limit: int) -> str:
    """Leading sentences of `text` that fit in `limit` chars (the first one is clipped if too long)."""
    sents = _sentences(text)
    if not sents:
        return ""
    out = _clip(sents[0], limit)
    for s in sents[1:]:
        if len(out) + 1 + len(s) > limit:
            break
        out += " " + s
    return out


def _is_alternative(sentence: str) -> bool:
    low = sentence.lower()
    if sentence.rstrip().endswith("?") and " or " in low:
        return True
    return bool(_ALT_RE.search(low))


def _feedback_kind(text: str) -> str | None:
    """'negative', 'positive' or None. Negative wins (never overclaim success)."""
    low = _norm(text).lower()
    if _NEGATIVE_RE.search(low):
        return "negative"
    if _POSITIVE_RE.search(low):
        return "positive"
    return None


def _error_line(content: str | None) -> str:
    """The most informative line of a failure output."""
    lines = [ln.strip() for ln in (content or "").splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("FAILED") or re.match(r"^E\s", ln):
            return _clip(re.sub(r"^E\s+", "", ln), ERROR_LIMIT)
        if _ERROR_LINE_RE.search(ln):
            return _clip(ln, ERROR_LIMIT)
    for ln in lines:
        if not _EXIT_CODE_RE.match(ln):
            return _clip(ln, ERROR_LIMIT)
    return ""


def _tags(events: list[Event]) -> list[str]:
    parts: list[str] = []
    for e in events:
        if e.type in (EventType.PROMPT, EventType.ASSISTANT, EventType.ERROR):
            parts.append(e.content or "")
        if e.command:
            parts.append(e.command)
        if e.file_path:
            parts.append(re.sub(r"[/\\._]", " ", e.file_path))
    text = _norm(" \n ".join(parts)).lower().replace("_", " ")
    return [tag for tag, rx in _TAG_RES.items() if rx.search(text)]


def _unique(items: list[Any]) -> list[Any]:
    out: list[Any] = []
    for x in items:
        if x not in out:
            out.append(x)
    return out


# ------------------------------------------------------------- heuristic core
def _segment_attempts(events: list[Event]) -> tuple[list[Attempt], list[int], list[int]]:
    """Walk events in seq order and split the session into attempts.

    Returns (attempts, developer_confirmation seqs, anchors) where anchors[i] is the seq of
    the last FILE_EDIT of attempt i (or of its last action if it has no edits).
    """
    attempts: list[Attempt] = []
    anchors: list[int] = []
    confirmations: list[int] = []
    pending: list[Event] = []
    intent = ""
    pending_desc: str | None = None    # intent captured at the first action
    pending_edit_desc: str | None = None  # intent captured at the first FILE_EDIT

    def close(outcome: str, closing: Event | None) -> None:
        nonlocal pending, pending_desc, pending_edit_desc
        edits = [e for e in pending if e.type == EventType.FILE_EDIT]
        desc = pending_edit_desc if pending_edit_desc is not None else (pending_desc or "")
        evidence = [e.seq for e in pending]
        if closing is not None and closing.seq not in evidence:
            evidence.append(closing.seq)
        attempts.append(Attempt(
            description=_first_sentences(desc, ATTEMPT_LIMIT),
            outcome=outcome,
            evidence=[s for s in evidence if s is not None],
            files=_unique([e.file_path for e in edits if e.file_path]),
        ))
        anchors.append((edits[-1] if edits else pending[-1]).seq)
        pending, pending_desc, pending_edit_desc = [], None, None

    def add(e: Event) -> None:
        nonlocal pending_desc, pending_edit_desc
        if not pending:
            pending_desc = intent
        if e.type == EventType.FILE_EDIT and pending_edit_desc is None:
            pending_edit_desc = intent
        pending.append(e)

    for e in events:
        if e.type == EventType.PROMPT:
            kind = _feedback_kind(e.content) if (pending or attempts) else None
            if kind is None:
                intent = e.content or ""
                continue
            outcome = Outcome.FAILED if kind == "negative" else Outcome.SUCCEEDED
            if pending:
                close(outcome, e)
            elif attempts and attempts[-1].outcome == Outcome.UNKNOWN:
                attempts[-1].outcome = outcome
                if e.seq not in attempts[-1].evidence:
                    attempts[-1].evidence.append(e.seq)
            else:
                continue
            if outcome == Outcome.SUCCEEDED:
                confirmations.append(e.seq)
        elif e.type == EventType.ASSISTANT:
            if (e.content or "").strip():
                intent = e.content
        elif e.type == EventType.FILE_EDIT:
            add(e)
        elif e.type == EventType.COMMAND:
            if pending or (attempts and attempts[-1].outcome == Outcome.FAILED):
                add(e)
            # otherwise: investigation, not part of an attempt
        elif e.type == EventType.TEST_RUN:
            if pending:
                close(Outcome.SUCCEEDED if e.status == Status.OK else Outcome.FAILED, e)
            # no pending: a reproduction / re-run; failures only feed `errors`
    if pending:
        close(Outcome.UNKNOWN, None)
    return attempts, confirmations, anchors


def _verification(events: list[Event], attempts: list[Attempt], anchors: list[int]) -> tuple[str, list[int]]:
    """Verification level from events only (never from text claims)."""
    anchor: int | None = None
    for att, anc in zip(reversed(attempts), reversed(anchors)):
        if att.outcome == Outcome.SUCCEEDED:
            anchor = anc
            break
    if anchor is None:
        edits = [e.seq for e in events if e.type == EventType.FILE_EDIT]
        anchor = edits[-1] if edits else None

    first_prompt = next((e.seq for e in events if e.type == EventType.PROMPT), None)
    positive = [
        e.seq for e in events
        if e.type == EventType.PROMPT and e.seq != first_prompt and _feedback_kind(e.content) == "positive"
        and (anchor is None or e.seq > anchor)
    ]
    if anchor is not None:
        after = [e for e in events if e.seq > anchor]
        test = next((e for e in after if e.type == EventType.TEST_RUN and e.status == Status.OK), None)
        if test is not None:
            commit = next((e for e in after if e.type == EventType.COMMIT and e.status == Status.OK
                           and e.seq > test.seq), None)
            if commit is not None:
                return Verification.COMMITTED, [test.seq, commit.seq]
            return Verification.TEST_VERIFIED, [test.seq]
        cmd = next((e for e in after if e.type == EventType.COMMAND and e.status == Status.OK), None)
        if cmd is not None:
            return Verification.EXECUTED, [cmd.seq]
    if positive:
        return Verification.DEVELOPER_REPORTED, positive[:1]
    return Verification.NONE, []


def heuristic_extract(session: Session, events: list[Event]) -> DecisionRecord:
    events = sorted((e for e in events if e.seq is not None), key=lambda e: e.seq)
    prompts = [e for e in events if e.type == EventType.PROMPT]
    evidence: dict[str, list[int]] = {}

    # problem
    problem = ""
    if prompts:
        problem = _first_sentences(prompts[0].content, PROBLEM_LIMIT)
        evidence["problem"] = [prompts[0].seq]
    elif session.title:
        problem = _clip(session.title, PROBLEM_LIMIT)

    # alternatives
    alternatives: list[str] = []
    alt_seqs: list[int] = []
    for e in events:
        if e.type not in (EventType.PROMPT, EventType.ASSISTANT):
            continue
        for s in _sentences(e.content):
            if _is_alternative(s):
                s = _clip(s, SENTENCE_LIMIT)
                if s not in alternatives:
                    alternatives.append(s)
                if e.seq not in alt_seqs:
                    alt_seqs.append(e.seq)
    if alt_seqs:
        evidence["alternatives"] = alt_seqs

    # decision: the developer's own words win over Claude's suggestion
    decision = ""
    for etype in (EventType.PROMPT, EventType.ASSISTANT):
        for e in events:
            if e.type != etype:
                continue
            hit = next((s for s in _sentences(e.content) if _DECISION_RE.search(s.lower())), None)
            if hit:
                decision = _clip(hit, SENTENCE_LIMIT)
                evidence["decision"] = [e.seq]
                break
        if decision:
            break

    # attempts / solution
    attempts, confirmations, anchors = _segment_attempts(events)
    solution = ""
    succeeded = [a for a in attempts if a.outcome == Outcome.SUCCEEDED]
    if succeeded:
        solution = succeeded[-1].description
        evidence["solution"] = list(succeeded[-1].evidence)
    if confirmations:
        evidence["developer_confirmation"] = confirmations

    # errors
    errors: list[str] = []
    err_seqs: list[int] = []
    for e in events:
        failed_run = e.type in (EventType.TEST_RUN, EventType.COMMAND) and e.status == Status.FAILED
        if failed_run or e.type == EventType.ERROR:
            line = _error_line(e.content)
            if line and line not in errors:
                errors.append(line)
                err_seqs.append(e.seq)
    if err_seqs:
        evidence["errors"] = err_seqs

    # files / commits
    edits = [e for e in events if e.type == EventType.FILE_EDIT and e.file_path]
    files = _unique([e.file_path for e in edits])
    if edits:
        evidence["files"] = [e.seq for e in edits]
    commit_events = [e for e in events if e.type == EventType.COMMIT and e.status == Status.OK
                     and e.meta.get("commit_hash")]
    commits = _unique([e.meta["commit_hash"] for e in commit_events])
    if commit_events:
        evidence["commits"] = [e.seq for e in commit_events]

    verification, ver_seqs = _verification(events, attempts, anchors)
    if ver_seqs:
        evidence["verification"] = ver_seqs

    return DecisionRecord(
        session_id=session.id, developer_id=session.developer_id, project=session.project,
        problem=problem, tags=_tags(events), alternatives=alternatives, decision=decision,
        attempts=attempts, solution=solution, verification=verification, files=files,
        commits=commits, errors=errors, evidence=evidence, extractor="heuristic",
        created_at=events[-1].ts if events else utcnow(),
    )


# ------------------------------------------------------------------- LLM path
_SYSTEM_PROMPT = """You extract a Development Decision Record from a Claude Code session transcript.
Each transcript line starts with #<seq> and the event type. Report only what the transcript shows.
- problem: the developer's problem in one or two sentences.
- tags: short lowercase keywords.
- alternatives: options that were compared or considered.
- decision: what was decided, if anything.
- attempts: each attempt to solve the problem, in order, with outcome succeeded / failed / unknown
  and the #seq numbers of the events that make it up (edits, commands, the closing test run or feedback).
- solution: the approach that finally worked ("" if none).
Cite only seq numbers that appear in the transcript."""


def _transcript(events: list[Event], per_event: int = 1200) -> str:
    lines = []
    for e in events:
        head = f"#{e.seq} [{e.type}]"
        if e.status:
            head += f" status={e.status}"
        if e.command:
            head += f" $ {e.command}"
        if e.file_path:
            head += f" file={e.file_path}"
        body = _clip(e.content or "", per_event)
        lines.append(f"{head}\n{body}" if body else head)
    return "\n".join(lines)


def _extraction_model():
    from pydantic import BaseModel, Field

    class AttemptModel(BaseModel):
        description: str
        outcome: str = Outcome.UNKNOWN
        evidence: list[int] = Field(default_factory=list)

    class ExtractionModel(BaseModel):
        problem: str
        problem_evidence: list[int] = Field(default_factory=list)
        tags: list[str] = Field(default_factory=list)
        alternatives: list[str] = Field(default_factory=list)
        alternatives_evidence: list[int] = Field(default_factory=list)
        decision: str = ""
        decision_evidence: list[int] = Field(default_factory=list)
        attempts: list[AttemptModel] = Field(default_factory=list)
        solution: str = ""

    return ExtractionModel


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        raise ValueError("no parsed output")
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, str):
        return json.loads(obj)
    raise TypeError(f"unexpected parsed output {type(obj)!r}")


def _usage_of(resp: Any) -> dict[str, int] | None:
    """Token usage of a Messages API response, in the names Langfuse expects (PLAN §10.3)."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None
    out: dict[str, int] = {}
    for key, attr in (("input", "input_tokens"), ("output", "output_tokens"),
                      ("cache_read_input_tokens", "cache_read_input_tokens"),
                      ("cache_creation_input_tokens", "cache_creation_input_tokens")):
        value = usage.get(attr) if isinstance(usage, dict) else getattr(usage, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            out[key] = value
    return out or None


def llm_extract(session: Session, events: list[Event], client=None) -> DecisionRecord:
    """Claude-assisted extraction. Falls back to the heuristic on any error or refusal."""
    events = sorted((e for e in events if e.seq is not None), key=lambda e: e.seq)
    base = heuristic_extract(session, events)
    tracer = observability.get_tracer()
    transcript = _transcript(events)
    meta: dict[str, Any] = {"requested_model": LLM_MODEL, "stop_reason": None, "fallback": True,
                            "fallback_reason": None, "attempts_dropped": 0}
    with tracer.span("extractor.llm", input=transcript if tracer.enabled else None, as_type="generation",
                     user_id=session.developer_id, session_id=session.id, tags=["extractor"]) as gen:
        resp = None
        reason: str | None = None
        try:
            ExtractionModel = _extraction_model()
            if client is None:
                import anthropic
                client = anthropic.Anthropic()
            resp = client.beta.messages.parse(
                model=LLM_MODEL, max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "medium"},
                system=_SYSTEM_PROMPT, messages=[{"role": "user", "content": transcript}],
                output_format=ExtractionModel,
            )
            meta["stop_reason"] = getattr(resp, "stop_reason", None)
            if meta["stop_reason"] == "refusal":
                reason, record = "refusal", base
            else:
                data = _as_dict(resp.parsed_output)
                record = _merge_llm(base, data, events)
                meta["fallback"] = False
                meta["attempts_dropped"] = max(len(data.get("attempts") or []) - len(record.attempts), 0)
                gen.update(output=data)
        except Exception as exc:  # noqa: BLE001 - extraction must never fail; the heuristic is the floor
            base.extractor = "heuristic"
            reason, record = f"error:{type(exc).__name__}", base
        meta["fallback_reason"] = reason
        info = _LLM_INFO.get()
        if info is not None:
            info["fallback_reason"] = reason
        gen.update(metadata=meta, model=getattr(resp, "model", None) or LLM_MODEL, usage=_usage_of(resp),
                   level="WARNING" if reason else None)
        return record


def _merge_llm(base: DecisionRecord, data: dict[str, Any], events: list[Event]) -> DecisionRecord:
    valid = {e.seq for e in events}
    by_seq = {e.seq: e for e in events}

    def seqs(value: Any) -> list[int]:
        out = []
        for s in value or []:
            if isinstance(s, int) and not isinstance(s, bool) and s in valid and s not in out:
                out.append(s)
        return out

    attempts: list[Attempt] = []
    for a in data.get("attempts") or []:
        a = _as_dict(a)
        raw = a.get("evidence") or []
        ev = seqs(raw)
        if not raw or len(ev) != len(_unique(list(raw))):
            continue  # cites events that do not exist: drop it
        outcome = a.get("outcome") if a.get("outcome") in (Outcome.SUCCEEDED, Outcome.FAILED) else Outcome.UNKNOWN
        files = _unique([by_seq[s].file_path for s in ev
                         if by_seq[s].type == EventType.FILE_EDIT and by_seq[s].file_path])
        attempts.append(Attempt(description=_clip(str(a.get("description") or ""), ATTEMPT_LIMIT),
                                outcome=outcome, evidence=ev, files=files))

    evidence: dict[str, list[int]] = {
        k: list(v) for k, v in base.evidence.items()
        if k in ("verification", "developer_confirmation", "files", "commits", "errors")
    }
    for field_name in ("problem", "alternatives", "decision"):
        ev = seqs(data.get(f"{field_name}_evidence"))
        if ev:
            evidence[field_name] = ev
        elif field_name in base.evidence:
            evidence[field_name] = list(base.evidence[field_name])
    solution = _clip(str(data.get("solution") or ""), ATTEMPT_LIMIT)
    succeeded = [a for a in attempts if a.outcome == Outcome.SUCCEEDED]
    if succeeded:
        evidence["solution"] = list(succeeded[-1].evidence)

    tags = _unique([str(t).strip().lower() for t in data.get("tags") or [] if str(t).strip()]) or base.tags
    alternatives = _unique([_clip(str(s), SENTENCE_LIMIT) for s in data.get("alternatives") or [] if str(s).strip()])
    return DecisionRecord(
        session_id=base.session_id, developer_id=base.developer_id, project=base.project,
        problem=_clip(str(data.get("problem") or ""), PROBLEM_LIMIT) or base.problem,
        tags=tags, alternatives=alternatives,
        decision=_clip(str(data.get("decision") or ""), SENTENCE_LIMIT),
        attempts=attempts, solution=solution,
        # always recomputed from events: an LLM may not upgrade verification
        verification=base.verification, files=base.files, commits=base.commits, errors=base.errors,
        evidence=evidence, extractor="llm", created_at=base.created_at,
    )


# ------------------------------------------------------------------ store API
def _extract_from(store: StoreAPI, session: Session | None, events: list[Event], use_llm: bool,
                  info: dict[str, Any] | None) -> DecisionRecord | None:
    if session is None:
        if info is not None:
            info["skipped"] = "no_session"
        return None
    if not any(e.type == EventType.PROMPT for e in events):
        if info is not None:
            info["skipped"] = "no_prompt"
        return None
    if use_llm:
        token = _LLM_INFO.set(info) if info is not None else None
        try:
            record = llm_extract(session, events)
        finally:
            if token is not None:
                _LLM_INFO.reset(token)
    else:
        record = heuristic_extract(session, events)
    return store.upsert_decision(record)


def extract_session(store: StoreAPI, session_id: str, use_llm: bool = False) -> DecisionRecord | None:
    tracer = observability.get_tracer()
    if not tracer.enabled:
        session = store.get_session(session_id)
        events = store.get_events(session_id) if session is not None else []
        return _extract_from(store, session, events, use_llm, None)
    session = store.get_session(session_id)
    events = store.get_events(session_id) if session is not None else []
    info: dict[str, Any] = {"path": "llm" if use_llm else "heuristic", "skipped": None, "fallback_reason": None}
    with tracer.span("extractor.extract_session",
                     input={"session_id": session_id, "use_llm": use_llm, "event_count": len(events)},
                     user_id=session.developer_id if session else None, session_id=session_id,
                     tags=["extractor"]) as span:
        rec = _extract_from(store, session, events, use_llm, info)
        out = None if rec is None else {
            "extractor": rec.extractor, "verification": rec.verification, "problem": rec.problem,
            "solution": rec.solution, "attempts": len(rec.attempts),
            "failed_attempts": sum(1 for a in rec.attempts if a.outcome == Outcome.FAILED),
            "files": len(rec.files), "commits": len(rec.commits),
        }
        span.update(output=out, metadata=info)
        return rec


def _extract_all(store: StoreAPI, use_llm: bool, stats: dict[str, Any] | None) -> list[DecisionRecord]:
    # backend job, not a user query: every session, unfiltered (ORDER BY started_at, id)
    ids = store.all_session_ids()
    out = []
    for sid in ids:
        rec = extract_session(store, sid, use_llm=use_llm)
        if rec is not None:
            out.append(rec)
    if stats is not None:
        stats["sessions"] = len(ids)
        stats["skipped"] = len(ids) - len(out)
        stats["llm_fallbacks"] = sum(1 for r in out if r.extractor != "llm") if use_llm else 0
    return out


def extract_all(store: StoreAPI, use_llm: bool = False) -> list[DecisionRecord]:
    tracer = observability.get_tracer()
    if not tracer.enabled:
        return _extract_all(store, use_llm, None)
    stats: dict[str, Any] = {"sessions": 0, "skipped": 0, "llm_fallbacks": 0}
    with tracer.span("extractor.extract_all", input={"use_llm": use_llm}, tags=["extractor"]) as span:
        out = _extract_all(store, use_llm, stats)
        span.update(output={"records": len(out)}, metadata=stats)
        return out
