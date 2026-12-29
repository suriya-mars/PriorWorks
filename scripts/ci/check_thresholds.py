"""Fail if a change loosens or removes an eval threshold (CLAUDE.md: never lower one to pass a gate).

    python scripts/ci/check_thresholds.py --base <checkout of the base branch> --head .

New evals, new metrics and stricter limits are fine. THRESHOLDS are imported, not parsed, because
some evals build them from other evals' thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

Thresholds = dict[str, dict[str, list]]  # eval -> metric -> [op, target]

_DUMP = """
import importlib, json, pathlib
out = {}
for p in sorted(pathlib.Path("evals").glob("eval_*.py")):
    out[p.stem] = {k: list(v) for k, v in importlib.import_module("evals." + p.stem).THRESHOLDS.items()}
print("THRESHOLDS=" + json.dumps(out))
"""


def load(tree: Path) -> Thresholds:
    tree = tree.resolve()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree / "src"), str(tree)]), TEAM_MEMORY_TRACING="off")
    proc = subprocess.run([sys.executable, "-c", _DUMP], cwd=tree, env=env, capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("THRESHOLDS=")]
    if proc.returncode or not lines:
        raise SystemExit(f"could not read eval thresholds in {tree}:\n{proc.stderr}")
    return json.loads(lines[-1].removeprefix("THRESHOLDS="))


def loosened(old: list, new: list) -> bool:
    (old_op, old_target), (new_op, new_target) = old, new
    if old_op != new_op:
        return True  # a changed operator needs a human decision
    if old_op in (">=", ">"):
        return new_target < old_target
    if old_op in ("<=", "<"):
        return new_target > old_target
    return new_target != old_target


def compare(base: Thresholds, head: Thresholds) -> list[str]:
    problems = []
    for name, metrics in base.items():
        if name not in head:
            problems.append(f"{name}: eval removed")
            continue
        for metric, old in metrics.items():
            new = head[name].get(metric)
            if new is None:
                problems.append(f"{name}.{metric}: threshold removed (was {old[0]} {old[1]})")
            elif loosened(old, new):
                problems.append(f"{name}.{metric}: loosened from {old[0]} {old[1]} to {new[0]} {new[1]}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--head", type=Path, default=Path("."))
    args = ap.parse_args()
    base = load(args.base)
    problems = compare(base, load(args.head))
    for p in problems:
        print(f"::error::{p}")
    if not problems:
        print(f"ok: {sum(map(len, base.values()))} thresholds in {len(base)} evals, none loosened or removed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
