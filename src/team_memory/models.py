"""Core data contracts shared by every module.

Two layers of memory:
  * Event          raw, append-only evidence of what happened in a Claude Code session
  * DecisionRecord semantic knowledge extracted from a session
                   (Problem -> Investigation -> Alternatives -> Decision -> Implementation
                    -> Verification -> Outcome), every claim pointing back at event seqs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class EventType:
    PROMPT = "prompt"            # developer's message to Claude
    ASSISTANT = "assistant"      # Claude's reply (end of a turn)
    COMMAND = "command"          # shell command Claude ran
    FILE_EDIT = "file_edit"      # Write / Edit / MultiEdit
    TEST_RUN = "test_run"        # a command recognised as a test run
    ERROR = "error"              # failed tool call or error output
    COMMIT = "commit"            # git commit
    SESSION_END = "session_end"

    ALL = (PROMPT, ASSISTANT, COMMAND, FILE_EDIT, TEST_RUN, ERROR, COMMIT, SESSION_END)


class Status:
    OK = "ok"
    FAILED = "failed"


class Verification:
    """How strongly the recorded evidence supports that a solution worked.

    Ordered weakest -> strongest. Only evidence from events may raise the level;
    text claims by Claude never do, and the developer saying "that worked" only
    reaches DEVELOPER_REPORTED.
    """

    NONE = "none"                              # only suggested, nothing executed
    DEVELOPER_REPORTED = "developer_reported"  # developer said it worked
    EXECUTED = "executed"                      # a related command ran successfully
    TEST_VERIFIED = "test_verified"            # a test run passed after the change
    COMMITTED = "committed"                    # verified by tests and then committed

    ORDER = (NONE, DEVELOPER_REPORTED, EXECUTED, TEST_VERIFIED, COMMITTED)

    @classmethod
    def rank(cls, level: str) -> int:
        return cls.ORDER.index(level)

    @classmethod
    def max(cls, *levels: str) -> str:
        return max(levels, key=cls.rank) if levels else cls.NONE


class Outcome:
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass
class Developer:
    id: str
    name: str
    role: str = ""
    joined_at: str = field(default_factory=utcnow)


@dataclass
class Session:
    id: str
    developer_id: str
    project: str
    started_at: str = field(default_factory=utcnow)
    ended_at: str | None = None
    share: str = "private"
    title: str = ""
    transcript_path: str | None = None


@dataclass
class Event:
    session_id: str
    developer_id: str
    project: str
    type: str
    content: str = ""
    ts: str = field(default_factory=utcnow)
    seq: int | None = None
    tool: str | None = None
    command: str | None = None
    file_path: str | None = None
    status: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Attempt:
    description: str
    outcome: str = Outcome.UNKNOWN
    evidence: list[int] = field(default_factory=list)   # event seqs
    files: list[str] = field(default_factory=list)


@dataclass
class DecisionRecord:
    session_id: str
    developer_id: str
    project: str
    problem: str
    tags: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    decision: str = ""
    attempts: list[Attempt] = field(default_factory=list)
    solution: str = ""
    verification: str = Verification.NONE
    files: list[str] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    evidence: dict[str, list[int]] = field(default_factory=dict)  # field name -> event seqs
    extractor: str = "heuristic"
    live: bool = False            # the session was still running when this was written
    through_seq: int | None = None  # last event seq this record covers
    created_at: str = field(default_factory=utcnow)
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecisionRecord":
        data = dict(data)
        data["attempts"] = [a if isinstance(a, Attempt) else Attempt(**a) for a in data.get("attempts", [])]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def search_text(self) -> str:
        """Flattened text used for full-text and vector indexing."""
        parts = [self.problem, self.decision, self.solution, " ".join(self.tags)]
        parts += self.alternatives
        parts += [a.description for a in self.attempts]
        parts += self.errors
        parts += self.files
        return "\n".join(p for p in parts if p)
