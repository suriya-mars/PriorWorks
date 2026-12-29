# Team Memory — working agreement for Claude

Shared, evidence-backed development memory for teams (max 20 developers) using Claude Code.
Contracts and module status: `docs/PLAN.md`. Python: `.venv\Scripts\python.exe` (package installed editable).

## How work is done here
- The main thread is the **orchestrator**; modules are built by subagents defined in `.claude/agents/`
  (planner, coder, tester, evaluator). One coder owns one module at a time.
- Each module ships three files: `src/team_memory/<m>.py`, `tests/test_<m>.py`, `evals/eval_<m>.py`.
- **Module gate** (hooks in `.claude/settings.json`): edits mark modules dirty; when an agent finishes
  (`SubagentStop`) or the main thread stops (`Stop`), unit tests + evals run for the changed modules and
  all their dependents (`scripts/hooks/modules.json`). A red gate blocks finishing (exit 2).
  Manual: `python scripts/hooks/module_gate.py run --all`.

## Invariants (never break)
- Every read of developer activity goes through `Store.visible_sql()` for the requesting developer.
- Everything is redacted (`redact.py`) before it is stored.
- Verification levels come only from events (tests, commits, commands), never from text claims.
- Team size is capped at `config.MAX_TEAM_SIZE` (20).
- Tests and evals use `team_memory.dummy_data` only. Never lower an eval threshold to pass a gate.
