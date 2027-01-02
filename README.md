# PriorWorks

Shared, evidence-backed development memory for teams using Claude Code (max 20 developers).

The Python package, commands and MCP server are named `team-memory`, and the docs below call the tool Team Memory. Released under the [MIT License](LICENSE).

Each developer's Claude Code activity is captured by hooks: prompts, commands, file edits, test runs, commits and errors. It is redacted, stored, and turned into *Development Decision Records* (DDRs). The team then queries it from inside Claude Code through an MCP server, for example: "How did Sunil implement JWT auth?", "Has anyone already solved the DB connection timeout?" or "Compare Rohit's and Sunil's auth approaches".

## What makes it trustworthy

| Property | How it is enforced |
|---|---|
| **Privacy** | Sessions are `private` by default. A developer sees their own sessions plus `team`-shared sessions of projects they belong to, and nothing else. Every read goes through `Store.visible_sql()`. Sharing, unsharing and deletion are owner-only and audited. If the optional tracing is enabled: private = hidden from teammates; visible to Team Memory admins for debugging (Langfuse traces, kept 10 days). See [Observability](#observability-optional-admin-only). |
| **No secrets stored** | Every prompt, command and output is redacted before it is written (`redact.py`). Covers API keys for Anthropic, OpenAI-style, Stripe incl. `whsec_`, AWS, GitHub, Slack and Google, plus JWTs, bearer tokens, URL credentials, emails, private keys and `password=` assignments. |
| **Honest verification** | A solution's level comes only from events: `none` < `developer_reported` < `executed` < `test_verified` < `committed`. "Claude said tests pass" counts as nothing. A failing test run in the same session wins. |
| **Team cap** | `config.MAX_TEAM_SIZE = 20`. The 21st developer is rejected, and the collector records nothing for them. |

## Architecture

```
Claude Code (each developer)
  └─ hooks (async) ─► collector.py ─► redact.py ─► store.py (SQLite + FTS5, WAL)
                                                     │  events, sessions, decisions, audit_log
                       extractor.py  ◄───────────────┤  (after every reply: rule-based DDR; at the end: optional Claude DDR)
                       search.py     ◄───────────────┘  (BM25 + hashed vectors, RRF, intent routing,
                                                         relevance cut-off, visibility-filtered)
Claude Code (any developer) ─► MCP server (mcp_server.py, stdio) ─► search.py
```

| Module | Role |
|---|---|
| `config.py` | Team cap, env-based identity (`TEAM_MEMORY_DEVELOPER`, `TEAM_MEMORY_PROJECT`, `TEAM_MEMORY_SHARE`, `TEAM_MEMORY_DB`) |
| `dates.py` | Reads "13th December", ranges and time zones in questions and tool arguments |
| `models.py` | Event types, verification levels, `DecisionRecord` |
| `redact.py` | Secret and PII redaction |
| `store.py` | Schema, visibility SQL, cap enforcement, FTS, audit |
| `collector.py` | Claude Code hook payload → redacted events (never raises, so it can't break a session) |
| `extractor.py` | Session events → Decision Record: problem, alternatives, attempts, solution, verification, files, commits |
| `search.py` | Hybrid retrieval plus `ask()` with intents: cross-developer, activity, problem history, compare, decisions, related |
| `mcp_server.py` | 11 MCP tools: `ask_team_memory`, `search_team_memory`, `get_developer_activity`, `get_problem_history`, `compare_implementations`, `get_decision_history`, `get_related_sessions`, `get_session_timeline`, `share_session`, `team_roster`, `rate_answer` (feedback, only meaningful when tracing is on) |
| `observability.py` | Optional tracing to an admin-only Langfuse: redacted spans for hooks, extraction, search and MCP tools; `obs-status`, `obs-purge` (no-op when not configured) |
| `dummy_data.py` | A 20-developer, 3-project synthetic team with planted secrets and ground truth (tests/evals only) |

## Quick start (demo)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev,llm]"
$env:TEAM_MEMORY_DB = "demo\team_memory_demo.db"
team-memory seed-demo --force --today      # 20 devs, 31 sessions, 31 decision records
team-memory ask --as priya "Has anyone already solved the database connection timeout problem?"
team-memory roster                          # 20/20
team-memory add-dev extra-dev               # rejected: team already has 20 members
```

### Use it from Claude Code

`.mcp.json` in this repo registers the server against the demo DB as `priya`. Open the project in Claude Code and approve the `team-memory` server. Its paths are relative to the project folder, so it works in any clone that has a Windows `.venv` and the seeded demo DB from the quick start; on macOS or Linux the interpreter is `.venv/bin/python`. Equivalent command:

```powershell
claude mcp add team-memory --scope project `
  -e TEAM_MEMORY_DB="<abs path>\demo\team_memory_demo.db" -e TEAM_MEMORY_DEVELOPER=priya `
  -- "<abs path>\.venv\Scripts\python.exe" -m team_memory.mcp_server
```

### Production storage: Postgres + pgvector

SQLite stays the default for tests, the demo and single-machine use. For a shared server, run PostgreSQL 17 + pgvector with Docker Compose (dev credentials, bound to 127.0.0.1):

```powershell
.\.venv\Scripts\pip install -e ".[pg]"
team-memory db-up                     # docker compose up -d --wait db (docker-compose.yml in this repo)
$env:TEAM_MEMORY_DB = "postgresql://team_memory:team_memory_dev@localhost:5433/team_memory"
team-memory db-init                   # creates/migrates schema "team_memory"; prints versions + embedding dim
team-memory seed-demo --today         # optional: dummy team into Postgres (--force drops the schema first)
team-memory db-status
```

Point the MCP server at it by using the same URL as `TEAM_MEMORY_DB` in `claude mcp add ... -e TEAM_MEMORY_DB=postgresql://...`. If Postgres is unreachable, the server refuses to start; it never falls back to SQLite. Decision records have a nullable `vector(1024)` column with an HNSW cosine index (`TEAM_MEMORY_EMBEDDING_DIM`). No embedding model is wired in yet: a later worker fills it via `decisions_missing_embedding` / `set_decision_embedding`. Tests use `TEAM_MEMORY_TEST_PG_URL` (default `.../team_memory_test`) and fail if Postgres is down.

### Capture real activity

Merge `install/collector-hooks.json` into each developer's `~/.claude/settings.json`, and set `TEAM_MEMORY_DEVELOPER` and `TEAM_MEMORY_DB`. Hooks run `async`, so they never slow Claude Code down. Leave `TEAM_MEMORY_SHARE=private` unless you want a project's sessions shared with its team. Use `team-memory share` or the `share_session` tool to share individual sessions.

### Summaries while a session is running

After every reply the session's summary is refreshed by fixed rules, which is free and local. Teammates can therefore ask about a shared session that is still going on; such answers are marked "in progress". Private sessions stay private.

### Better summaries with Claude (optional, your own API key)

Without a key, all summaries are rule-based and nothing is sent anywhere. To let Claude Haiku write the final summary when a session ends, install the `llm` extra (`pip install -e ".[llm]"`) and set, in each developer's private environment:

| Variable | Meaning |
|---|---|
| `TEAM_MEMORY_LLM_API_KEY` | Your team's own Anthropic key. `ANTHROPIC_API_KEY` is never used for this. Never commit it. |
| `TEAM_MEMORY_LLM_MODEL` | Default `claude-haiku-5-5` |
| `TEAM_MEMORY_LLM_MONTHLY_BUDGET_USD` | Limit per month for the whole team, default 5. When it is used up, summaries go back to rules. |

- With a key set, the redacted transcript of **every** finished session, private ones included, is sent once to the Anthropic API.
- At Haiku 5.5 prices ($0.10 / $0.50 per million input / output tokens) a very long session costs about 1.5 cents, a normal one much less. Text with unusually many tokens (some non-English scripts) can pass Haiku's long-prompt price step and cost up to about 10 cents.
- The verification level, files, commits and errors always come from recorded events, never from Claude's text.
- `team-memory llm-status` shows the model, the spend and the budget. `team-memory extract --llm` summarizes older sessions.

### Asking about dates

"What did Rohit do on 13th December?" works, as do `2026-12-13`, `13/12/2026` (day first), "from 10 to 13 December", "since 13 December", "yesterday" and "last 3 days". Without a year, the most recent such day is meant. The answer always states the day it used. Weekday names ("on Monday") and whole months ("in December") are not understood yet. Dates limit questions about one person's activity; other answers say when a date was not applied.

Set `TEAM_MEMORY_TIMEZONE` (for example `Asia/Kolkata`) to the same value for the whole team, in the MCP server's environment. It decides when a day starts and which times answers show. The default is UTC.

### Long sessions and token use

Every tool result is limited to 24,000 characters (about 6,000 tokens). Questions are answered from the summary, not the whole transcript. `get_session_timeline` returns one page at a time, and Claude is told to open the events cited for the solution and its tests first, usually near the end, and to stop once it has the answer.

- **Page limit:** 10 pages of one session, and 20 over all sessions. From the 5th page of a session the result carries a reminder. A session's count is forgotten 10 minutes after its last page.
- **Always open, even past the limit:** the last 50 events of a session, and the events cited in its summary (up to 15 events at a time). When the limit is reached, Claude is told the numbers of the solution and test events and where the end starts, and to say what is missing from its answer.
- **The summary is sent once**, with the first page of a session, and again only if it changed, if Claude asks for it, or after 10 minutes.
- **Speed:** a new event makes the next question re-read only that session. On a synthetic team with 100 sessions of 300 events, a question right after a new event went from 1.5-1.8 s to 0.07-0.12 s on a laptop. The first question after Claude Code starts still reads everything (about 2.5 s there).

The limit covers only `get_session_timeline`. So a very long session can't be read from start to end in one go, and other tools such as `get_developer_activity` have no limit on the number of calls.

### Observability (optional, admin-only)

Tracing is **off unless configured**. With no `LANGFUSE_*` variables set, every span call is a no-op and neither the Langfuse SDK nor any HTTP client is imported.

**Who can see what.** private = hidden from teammates; visible to Team Memory admins for debugging (Langfuse traces, kept 10 days). Traces carry the *redacted* content of hook events, questions, answers and tool results, including those of private sessions. That is why the Langfuse instance is admin-only: public sign-up is disabled, and only the accounts created from `LANGFUSE_INIT_*` can log in. Every trace payload is redacted again inside `observability.py` before it leaves the process. Developers never read Langfuse; their access rules are unchanged.

What is traced: one `collector.hook` span per hook call, `extractor.extract_all` / `extract_session` / `llm` (model and token usage), `search.ask` with its `search.rank` children, and one `mcp.<tool>` trace per MCP tool call. With tracing on, tool results include a `trace_id`, and `rate_answer(trace_id, helpful, note)` records a `helpful` score on that trace.

Start the stack (Docker Desktop must be running; all ports bound to 127.0.0.1):

```powershell
.\.venv\Scripts\pip install -e ".[obs]"                 # langfuse SDK, for the MCP server and CLI
python scripts/langfuse_env.py                          # once: writes docker/langfuse/.env with random secrets (git-ignored)
docker compose -f docker/langfuse/docker-compose.yml --env-file docker/langfuse/.env up -d --wait
# UI: http://127.0.0.1:3000, log in with LANGFUSE_INIT_USER_EMAIL / LANGFUSE_INIT_USER_PASSWORD from that .env
```

Point the collector, MCP server and CLI at it by setting, in their environment (for example via `claude mcp add ... -e`), `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` from `docker/langfuse/.env`, plus `LANGFUSE_BASE_URL=http://127.0.0.1:3000`. Use `127.0.0.1`, not `localhost`: on Windows `localhost` costs about 2 s per request. Optional knobs are in `.env.example` (`TEAM_MEMORY_TRACING=off` disables tracing even when keys are set). The collector hook exports with a stdlib exporter and waits at most `TEAM_MEMORY_TRACE_FLUSH_TIMEOUT_MS` (250 ms) for it, so a slow or dead Langfuse never holds up a hook. Failed exports go to `~/.team_memory/obs_failures.jsonl`.

```powershell
team-memory obs-status --ping       # backend, config, export failures in the last 24 h, health + auth; exit 1 = degraded
team-memory obs-purge --dry-run     # what would be deleted: traces whose root started more than 10 days ago
team-memory obs-purge               # request deletion (Langfuse deletes asynchronously; cascades to observations and scores)
```

**Retention is 10 days** (`TEAM_MEMORY_TRACE_RETENTION_DAYS`). Self-hosted Langfuse has no retention setting outside its Enterprise edition, so `obs-purge` must run daily. On Windows, register the scheduled task (daily 03:00, catches up after the PC was off):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_obs_purge_task.ps1
```

The task runs `scripts\obs_purge_task.ps1`, which reads the keys from `docker\langfuse\.env` at run time (they never appear in the task definition) and logs each run to `%LOCALAPPDATA%\team-memory\logs\obs-purge.log`. Remove it with `Unregister-ScheduledTask -TaskName TeamMemoryObsPurge -Confirm:$false`. In Azure this becomes a scheduled Container Apps job with the keys in Key Vault.

`obs-purge` exits 0 when done, 2 on bad config or auth, 3 if Langfuse is unreachable, and 4 if some deletion batches failed (the next run retries them). Watch for non-zero exits. Raw event blobs in the stack's MinIO expire through a lifecycle rule set when the stack starts.

## CI/CD (GitHub Actions)

Every pull request and every push to `main` runs [`ci.yml`](.github/workflows/ci.yml):

| Job | What it checks |
|---|---|
| Lint | ruff, real errors only |
| Secret scan | gitleaks over the full history (`tests/`, `evals/` and `dummy_data.py` are exempt: they plant fake tokens) |
| Tests | full suite on Linux with Python 3.11 and 3.14 and Postgres + pgvector; Windows without Postgres |
| Evals | every eval against its thresholds; results on the run page and as an artifact |
| Eval thresholds not loosened | compares `THRESHOLDS` with the base branch; fails if one is loosened or removed |
| Build package and image | wheel, Docker image, image smoke test |
| **CI passed** | fails if any job above failed; the only check to mark as required |

**Make it block merges:** GitHub does not enforce this by default. In Settings → Rules → Rulesets, target `main`, require a pull request, and require the status check `CI passed`.

**Release:** set `version` in `pyproject.toml`, merge to `main`, then push a matching tag (`git tag v0.2.0; git push origin v0.2.0`). [`release.yml`](.github/workflows/release.yml) reruns CI, publishes the image to GitHub Container Registry and creates a GitHub release with the wheel. It does not deploy anywhere yet.

[`dependency-audit.yml`](.github/workflows/dependency-audit.yml) checks dependencies for known vulnerabilities weekly, and Dependabot opens weekly update PRs.

## How it was built: agents plus a module gate

- The main thread orchestrates. The subagents in `.claude/agents/` (planner, coder, tester, evaluator) build and check the modules.
- Each module ships `src/…/<m>.py`, `tests/test_<m>.py` and `evals/eval_<m>.py`.
- Hooks in `.claude/settings.json` enforce the gate:
  - `PostToolUse` marks the edited module dirty, tagged with the editing agent.
  - `SubagentStop` and `Stop` run unit tests plus evals for the dirty modules **and all their dependents** (`scripts/hooks/modules.json`).
  - A red gate exits 2, and the agent cannot finish. After 3 failed attempts it lets the agent stop and warns the user.
  - Reports go to `reports/gate-latest.md`, plus `gate_history.jsonl` and `eval_history.jsonl`.
- Manual run: `python scripts/hooks/module_gate.py run --all`.

## Results

Full gate (`module_gate.py run --all`), 2027-01-01, against a live PostgreSQL 17.12 + pgvector 1.0.0 container: **644 unit tests pass; every eval passes across all 12 modules.** The timing figures in the table are from 2026-12-22.

| Eval | Key metrics |
|---|---|
| redact | secret recall 1.0, benign text unchanged 1.0 |
| store | 21st member rejected, 0 privacy leaks, FTS p95 1.2 ms, ~2,350 inserts/s |
| collector | capture 1.0, event-type accuracy 1.0, test pass/fail 1.0, 0 secret leaks |
| extractor | problem 1.0, failed attempts 1.0, verification 1.0 with **0 overclaims**, solution 0.923 (1 miss, see below) |
| search (tuned set, 29 q) | recall@3 1.0, MRR 1.0, intent 1.0, facts 1.0, 0 leaks, honesty 1.0, p95 3.2 ms |
| search (held-out, 24 q) | recall@3 **0.85 → 1.0**, MRR 0.825 → 0.975, facts 0.81 → 0.95; abstention and near-miss rejection 1.0 both times |
| mcp_server | all 7 workflow questions from the product brief pass; structured tools 1.0; 0 privacy/secret leaks; 0 tool errors; largest result 23,818 characters on 300-round sessions; page limit and send-once checks 1.0; running sessions answered 1.0 with 0 leaks; exact dates 1.0 in two time zones |
| store_pg (Postgres + pgvector) | visible sessions identical to dummy-data ground truth for all 20 devs (620 checks); 0 privacy leaks; search on PG matches SQLite (recall@3 1.0, answer agreement 1.0); team cap and event seq hold under concurrent threads and processes; vector search 0 leaks over 6,620 queries with 300 private decoys; search p95 2.8 ms at 3k events; ask p95 33 ms; ~860 inserts/s through Docker |
| observability (fake Langfuse, no network beyond loopback) | span coverage 1.0 for every hook, extraction, golden question and all 11 MCP tools; 2,045 trace-field checks 1.0; 0 canary leaks in recorded spans and in exported SDK calls / OTLP bodies (10 secret formats × 9 span slots); tool outputs identical under 6 backend-failure modes; collector tracing adds p95 0.2 ms in-process and ~9 ms median per hook process (p95 of 30 process pairs 30-48 ms, mostly Windows process-start jitter; budget 50); a hung Langfuse adds 251 ms (bounded by the 250 ms flush timeout), a refused port 21 ms; MCP added p95 1.7 ms with the real SDK against a hung server; purge recall 1.0 on 1,200 traces with 0 young traces deleted across 9 failure scenarios |

How to read these numbers:
- The tuned search set was visible to the coder, so 1.0 there is an upper bound.
- The held-out set was written by a separate evaluator agent that never saw `search.py`. Its first score (0.85) is the honest measure of generalization.
- After that run, the coder was given the *failure classes* (not the questions) and fixed them generally. So the 1.0 is partly informed by the held-out set and is no longer a clean measurement. A fresh held-out set would be needed to re-measure.
- Known extractor miss: `sess-karthik-gateway-timeout` gets no solution text. No attempt in that session ends in a confirmed success, so the extractor leaves it blank rather than guess.

## Limitations (read before relying on it)

- **Pick the backend for the deployment.**
  - SQLite is fine for one machine or a few writers. Don't put a SQLite DB on an SMB/NFS share used by many machines: its locking over network filesystems is unreliable. Use Postgres for a team.
  - The Postgres setup here is a dev setup: compose credentials, loopback only, no TLS. Expose it to a team via a managed Postgres or an ingest service, with real secrets and TLS.
  - Postgres full-text indexes only the first 100,000 characters of an event or decision (its tsvector limit is 1 MB). The text is still stored, and the collector clips content to 4,000 characters, so normal sessions never reach this.
  - If Postgres is down, the collector hook drops that event rather than block Claude Code. A local retry spool is a possible follow-up.
- **Embeddings are hashed bag-of-words vectors**, not a trained model. Paraphrases with no shared words rely on a small hand-written synonym table. The held-out results above show where that breaks.
- **Evaluated on synthetic data only** (by design, per the project rules). Real sessions are messier: long transcripts, partial tool output, multiple problems per session.
- **Claude summaries have not been run against the live API yet.** They are tested with fake clients only, so try them on a few sessions before relying on them. The rule-based extractor produces every record measured above.
- Activity text is truncated when stored. Timestamps are stored in UTC. Identity comes from an environment variable, not authentication. Anyone with write access to the DB file can bypass the visibility rules, so protect the file.
