"""Live view of the build harness: which agent is editing what, gate results, eval results, DB.

    python scripts/agent_status.py            # one snapshot
    python scripts/agent_status.py --watch 5  # refresh every 5 s (Ctrl+C to stop)

Data comes from what the hooks already record (no agent cooperation needed):
  .claude/state/hook-trace.jsonl   every Write/Edit by any agent (mark_dirty.py PostToolUse hook)
  .claude/state/dirty.jsonl        modules waiting for the gate
  reports/gate_history.jsonl       every module-gate run (SubagentStop / Stop / manual)
  reports/eval_history.jsonl       every eval run with its metrics
Limits: only file edits are visible (an agent that is thinking or running tests shows as quiet),
and running/finished state lives in Claude Code, not on disk.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".claude" / "state"
REPORTS = ROOT / "reports"


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def _ago(ts: float) -> str:
    s = max(0, int(time.time() - ts))
    if s < 60:
        return f"{s}s ago"
    if s < 3600:
        return f"{s // 60}m ago"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m ago"


def _rel(path: str | None) -> str:
    if not path:
        return "?"
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return Path(path).name


def _ts(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        from datetime import datetime
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            return None
    return None


def agents_section(window_h: float) -> list[str]:
    since = time.time() - window_h * 3600
    edits: dict[str, list[dict]] = defaultdict(list)
    kinds: dict[str, str] = {}
    # trace rows carry ts+path since the activity-trace change; dirty rows cover older history
    for row in _jsonl(STATE / "hook-trace.jsonl") + _jsonl(STATE / "dirty.jsonl"):
        ts = _ts(row.get("ts"))
        if ts is None or ts < since or not row.get("path"):
            continue
        aid = row.get("agent_id") or "main"
        edits[aid].append({"ts": ts, "path": row["path"]})
        if row.get("agent_type"):
            kinds[aid] = row["agent_type"]
    out = [f"AGENTS (file edits in the last {window_h:g} h)"]
    if not edits:
        return out + ["  no edits recorded"]
    order = sorted(edits, key=lambda a: -max(e["ts"] for e in edits[a]))
    for aid in order:
        rows = sorted({(e["ts"], e["path"]) for e in edits[aid]})
        last_ts = rows[-1][0]
        idle = time.time() - last_ts
        state = "editing" if idle < 120 else ("quiet" if idle < 900 else "idle/finished?")
        kind = "orchestrator" if aid == "main" else kinds.get(aid, "agent")
        recent = []
        for _, p in reversed(rows):
            r = _rel(p)
            if r not in recent:
                recent.append(r)
            if len(recent) == 3:
                break
        out.append(f"  {kind:<13} {aid[:10]:<10}  {len(rows):>4} edits  last {_ago(last_ts):<10} [{state}]")
        out.append(f"  {'':<13} {'':<10}  recent: {', '.join(recent)}")
    return out


def gate_section() -> list[str]:
    out = ["MODULE GATE"]
    pending = sorted({r.get("module") for r in _jsonl(STATE / "dirty.jsonl") if r.get("module")})
    out.append(f"  waiting for gate: {', '.join(pending) if pending else 'nothing'}")
    runs = _jsonl(REPORTS / "gate_history.jsonl")[-5:]
    for r in reversed(runs):
        ts = _ts(r.get("ts")) or 0
        mark = "PASS" if r.get("passed") else "FAIL"
        out.append(f"  {mark}  {_ago(ts):<10} {', '.join(r.get('modules', []))}")
    if not runs:
        out.append("  no gate runs yet")
    return out


def evals_section() -> list[str]:
    latest: dict[str, dict] = {}
    for r in _jsonl(REPORTS / "eval_history.jsonl"):
        if r.get("module"):
            latest[r["module"]] = r
    out = ["LATEST EVAL PER MODULE"]
    for mod, r in sorted(latest.items(), key=lambda kv: -(_ts(kv[1].get("ts")) or 0)):
        bad = [c["metric"] for c in r.get("checks", []) if not c.get("ok")]
        mark = "PASS" if r.get("passed") else "FAIL"
        detail = f"  failing: {', '.join(bad)}" if bad else ""
        out.append(f"  {mark}  {mod:<16} {_ago(_ts(r.get('ts')) or 0):<10}{detail}")
    return out if latest else out + ["  no eval runs yet"]


def db_section() -> list[str]:
    try:
        res = subprocess.run(["docker", "ps", "-a", "--filter", "name=team-memory-db",
                              "--format", "{{.Names}}  {{.Status}}  {{.Ports}}"],
                             capture_output=True, text=True, timeout=10)
        line = res.stdout.strip() or "container not found"
    except (OSError, subprocess.TimeoutExpired):
        line = "docker not available"
    return ["POSTGRES", f"  {line}"]


def snapshot(window_h: float) -> str:
    blocks = [agents_section(window_h), gate_section(), evals_section(), db_section()]
    head = f"Team Memory build status  {time.strftime('%H:%M:%S')}"
    return "\n\n".join([head + "\n" + "=" * len(head)] + ["\n".join(b) for b in blocks])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", type=float, metavar="SECONDS", help="refresh continuously")
    ap.add_argument("--hours", type=float, default=6, help="activity window (default 6)")
    args = ap.parse_args()
    if not args.watch:
        print(snapshot(args.hours))
        return 0
    try:
        while True:
            text = snapshot(args.hours)
            os.system("cls" if os.name == "nt" else "clear")
            print(text + f"\n\n(refreshing every {args.watch:g}s, Ctrl+C to stop)")
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
