"""Test + eval gate, triggered by Claude Code hooks after each module is developed.

    SubagentStop -> gate the modules that *this* subagent edited (a coder finishing a module)
    Stop         -> gate the modules the main thread (orchestrator) edited

On failure the hook exits 2: Claude Code feeds stderr back to the agent and keeps it
working, so a module cannot be declared done while its tests or evals fail. After
MAX_ATTEMPTS consecutive blocked stops the gate lets the agent stop and tells the user,
so a stuck agent cannot loop forever.

Manual use:
    python scripts/hooks/module_gate.py run --all
    python scripts/hooks/module_gate.py run --module store --module search
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from gatelib import REGISTRY, STATE, clear_dirty, module_for_path, read_dirty, run_gate, with_dependents

MAX_ATTEMPTS = 3
ATTEMPTS = STATE / "gate_attempts.json"


EDIT_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}


def _modules_from_transcript(path: str | None) -> set[str]:
    """Fallback when hook inputs carry no agent_id: files the subagent *edited* (never merely read)."""
    found: set[str] = set()
    if not path or not Path(path).exists():
        return found
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        content = (entry.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") in EDIT_TOOLS:
                module = module_for_path((block.get("input") or {}).get("file_path", ""))
                if module:
                    found.add(module)
    return found


def _attempts(key: str, reset: bool = False) -> int:
    data = json.loads(ATTEMPTS.read_text(encoding="utf-8")) if ATTEMPTS.exists() else {}
    if reset:
        data.pop(key, None)
        count = 0
    else:
        count = data.get(key, 0) + 1
        data[key] = count
    STATE.mkdir(parents=True, exist_ok=True)
    ATTEMPTS.write_text(json.dumps(data), encoding="utf-8")
    return count


def hook_mode() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        payload = {}
    event = payload.get("hook_event_name", "Stop")
    agent_id = payload.get("agent_id") if event == "SubagentStop" else None
    entries = read_dirty()

    if event == "SubagentStop":
        if agent_id:
            # the harness tags each subagent's tool calls with agent_id: gate exactly what it edited
            modules = {e["module"] for e in entries if e.get("agent_id") == agent_id}
        else:
            modules = _modules_from_transcript(payload.get("agent_transcript_path"))
    else:
        modules = {e["module"] for e in entries if not e.get("agent_id")}
    if not modules:
        return 0  # nothing developed since the last green gate

    started = time.time()
    gated = with_dependents(modules)
    passed, report = run_gate(gated)
    key = f"{payload.get('session_id')}:{agent_id}"
    if passed:
        _attempts(key, reset=True)
        clear_dirty(modules, agent_id, started)
        print(json.dumps({"systemMessage": f"Module gate passed: {', '.join(gated)} (tests + evals green)"}))
        return 0

    attempt = _attempts(key)
    if attempt >= MAX_ATTEMPTS:
        _attempts(key, reset=True)
        print(json.dumps({"systemMessage": f"Module gate still failing for {', '.join(gated)} after "
                                           f"{attempt} attempts; letting the agent stop. See reports/gate-latest.md"}))
        return 0
    sys.stderr.write(
        f"MODULE GATE FAILED (attempt {attempt}/{MAX_ATTEMPTS}) for: {', '.join(gated)}.\n"
        "The module is not done until its unit tests and evals pass. Fix the failures below, then finish again.\n\n"
        + report[-6000:]
    )
    return 2


def manual_mode(args: argparse.Namespace) -> int:
    modules = list(REGISTRY) if args.all else with_dependents(set(args.module))
    unknown = set(args.module) - set(REGISTRY)
    if unknown:
        print(f"unknown modules: {sorted(unknown)}", file=sys.stderr)
        return 2
    passed, report = run_gate(modules)
    print(report)
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hook")
    run = sub.add_parser("run")
    run.add_argument("--module", action="append", default=[])
    run.add_argument("--all", action="store_true")
    args = ap.parse_args()
    return hook_mode() if args.cmd == "hook" else manual_mode(args)


if __name__ == "__main__":
    sys.exit(main())
