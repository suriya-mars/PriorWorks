"""PostToolUse hook (Write|Edit|MultiEdit): record which module was touched, and by which agent.

Cheap and silent: it never blocks. The expensive test+eval run happens at
SubagentStop / Stop in module_gate.py, i.e. when an agent says a module is done.
"""

from __future__ import annotations

import json
import sys
import time

from gatelib import STATE, append_dirty, module_for_path


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    tool_input = payload.get("tool_input") or {}
    path = tool_input.get("file_path") or (payload.get("tool_response") or {}).get("filePath")
    if not path:
        return 0
    module = module_for_path(path)
    # activity trace: which agent edited which file, when (read by scripts/agent_status.py)
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "hook-trace.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": payload.get("hook_event_name"), "ts": time.time(),
                             "agent_id": payload.get("agent_id"), "agent_type": payload.get("agent_type"),
                             "tool": payload.get("tool_name"), "path": path, "module": module}) + "\n")
    if module:
        append_dirty({"module": module, "path": path, "ts": time.time(),
                      "agent_id": payload.get("agent_id"), "agent_type": payload.get("agent_type"),
                      "session_id": payload.get("session_id")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
