"""Shared helpers for the module gate hooks (stdlib only: hooks run with the system python)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".claude" / "state"
DIRTY = STATE / "dirty.jsonl"
REGISTRY = json.loads((ROOT / "scripts" / "hooks" / "modules.json").read_text(encoding="utf-8"))["modules"]


def venv_python() -> str:
    for candidate in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def module_for_path(path: str) -> str | None:
    """Map an edited file to the module it belongs to (None if it is not gated)."""
    try:
        rel = Path(path).resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        rel = path.replace("\\", "/")
    for pattern in (r"^src/team_memory/(\w+)\.py$", r"^tests/test_(\w+)\.py$", r"^evals/eval_(\w+)\.py$"):
        m = re.match(pattern, rel)
        if m and m.group(1) in REGISTRY:
            return m.group(1)
    return None


def with_dependents(modules: set[str]) -> list[str]:
    """Modules plus everything that (transitively) depends on them, in registry order.

    Dependents that have not been written yet (no source file) are skipped.
    """
    result = set(modules)
    changed = True
    while changed:
        changed = False
        for name, spec in REGISTRY.items():
            exists = (ROOT / "src" / "team_memory" / f"{name}.py").exists()
            if name not in result and exists and result.intersection(spec["deps"]):
                result.add(name)
                changed = True
    return [m for m in REGISTRY if m in result]


def read_dirty() -> list[dict]:
    if not DIRTY.exists():
        return []
    entries = []
    for line in DIRTY.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def append_dirty(entry: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    with DIRTY.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def clear_dirty(modules: set[str], agent_id: str | None, before: float) -> None:
    """Drop entries for gated modules recorded before the gate started (keeps newer edits)."""
    keep = [
        e for e in read_dirty()
        if not (e["module"] in modules and e.get("ts", 0) <= before and e.get("agent_id") == agent_id)
    ]
    STATE.mkdir(parents=True, exist_ok=True)
    DIRTY.write_text("".join(json.dumps(e) + "\n" for e in keep), encoding="utf-8")


def run_gate(modules: list[str]) -> tuple[bool, str]:
    """Run unit tests and evals for the given modules. Returns (passed, report_markdown)."""
    py = venv_python()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]), PYTHONIOENCODING="utf-8")
    lines = [f"# Module gate: {', '.join(modules)}", ""]
    passed = True

    missing = [REGISTRY[m]["tests"][0] for m in modules if not (ROOT / REGISTRY[m]["tests"][0]).exists()]
    if missing:
        passed = False
        lines += ["## Missing tests (every module must ship tests)", *[f"- {t}" for t in missing], ""]
    tests = [t for m in modules for t in REGISTRY[m]["tests"] if (ROOT / t).exists()]
    if tests:
        proc = subprocess.run([py, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", *tests],
                              cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=900)
        ok = proc.returncode == 0
        passed &= ok
        out = (proc.stdout + proc.stderr).strip().splitlines()
        lines += [f"## Unit tests: {'PASS' if ok else 'FAIL'}", "```", *out[-40:], "```", ""]

    evals = [REGISTRY[m]["eval"] for m in modules if REGISTRY[m]["eval"]]
    if evals:
        args = [a for e in evals for a in ("--module", e)]
        proc = subprocess.run([py, "-m", "evals.run_evals", *args], cwd=ROOT, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=900)
        ok = proc.returncode == 0
        passed &= ok
        out = (proc.stdout + proc.stderr).strip().splitlines()
        lines += [f"## Evals: {'PASS' if ok else 'FAIL'}", "```", *out[-60:], "```", ""]

    report = "\n".join(lines)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "gate-latest.md").write_text(report, encoding="utf-8")
    with (reports / "gate_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), "modules": modules, "passed": passed}) + "\n")
    return passed, report
