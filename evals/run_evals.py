"""Per-module eval runner.

Each module with an eval has `evals/eval_<module>.py` defining:
    THRESHOLDS: dict[str, tuple[str, float]]   e.g. {"recall@5": (">=", 0.8)}
    def run() -> dict[str, float | list]       metrics (+ optional "failures": [...])

Unit tests answer "does the code do what it says"; evals answer "is the module good
enough on realistic dummy team data" (retrieval quality, extraction accuracy,
privacy leaks, redaction recall, latency). A module passes only if every threshold holds.

Usage:
    python -m evals.run_evals --module search
    python -m evals.run_evals --all [--json]
"""

from __future__ import annotations

import argparse
import importlib
import json
import operator
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# Evals never send dummy data to a live Langfuse (PLAN §10.8); eval_observability installs its own tracers.
os.environ["TEAM_MEMORY_TRACING"] = "off"
# ... never spend money, and do not depend on the machine's own settings
for _name in [k for k in os.environ if k.startswith("TEAM_MEMORY_LLM_") or k == "TEAM_MEMORY_TIMEZONE"]:
    del os.environ[_name]

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq, ">": operator.gt, "<": operator.lt}


def available_evals() -> list[str]:
    return sorted(p.stem.removeprefix("eval_") for p in (ROOT / "evals").glob("eval_*.py"))


def run_eval(module: str) -> dict:
    started = time.perf_counter()
    result: dict = {"module": module, "passed": False, "metrics": {}, "checks": [], "failures": []}
    try:
        mod = importlib.import_module(f"evals.eval_{module}")
    except ModuleNotFoundError as exc:
        result["error"] = f"no eval for module {module!r}: {exc}"
        return result
    try:
        metrics = mod.run()
    except Exception:  # an eval that crashes is a failing eval
        result["error"] = traceback.format_exc(limit=8)
        return result
    result["failures"] = metrics.pop("failures", [])
    result["metrics"] = metrics
    passed = True
    for name, (op, target) in mod.THRESHOLDS.items():
        value = metrics.get(name)
        ok = value is not None and OPS[op](value, target)
        passed &= ok
        result["checks"].append({"metric": name, "value": value, "op": op, "target": target, "ok": ok})
    result["passed"] = passed
    result["seconds"] = round(time.perf_counter() - started, 2)
    return result


def write_report(results: list[dict]) -> None:
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (REPORTS / "eval_history.jsonl").open("a", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps({"ts": stamp, **r}) + "\n")
    for r in results:
        (REPORTS / f"eval_{r['module']}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


def format_result(r: dict) -> str:
    lines = [f"[{'PASS' if r['passed'] else 'FAIL'}] eval:{r['module']}"]
    if "error" in r:
        lines.append("  error: " + r["error"].strip().replace("\n", "\n  "))
    for c in r["checks"]:
        mark = "ok " if c["ok"] else "BAD"
        value = f"{c['value']:.3f}" if isinstance(c["value"], float) else c["value"]
        lines.append(f"  {mark} {c['metric']} = {value} (need {c['op']} {c['target']})")
    for f in r["failures"][:10]:
        lines.append(f"  - {f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    modules = available_evals() if args.all else args.module
    if not modules:
        ap.error("give --module NAME or --all")
    results = [run_eval(m) for m in modules]
    write_report(results)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("\n".join(format_result(r) for r in results))
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    sys.exit(main())
