"""Admin / demo CLI.

    team-memory seed-demo --db demo/team_memory_demo.db      # 20-dev dummy team, extracted decisions
    team-memory --db postgresql://... seed-demo [--force]     # same, into Postgres (--force drops the schema)
    team-memory roster | stats
    team-memory add-dev ID --name NAME [--role ROLE]           # refuses a 21st member
    team-memory remove-dev ID                                 # deletes the developer and all their data
    team-memory extract [--llm]                               # --llm needs TEAM_MEMORY_LLM_API_KEY (costs money)
    team-memory llm-status                                    # optional Claude summaries: model, spend, budget
    team-memory ask "How did Sunil implement JWT?" --as rohit
    team-memory share SESSION_ID team|private --as OWNER
    team-memory delete-session SESSION_ID --as OWNER
    team-memory audit
    team-memory db-up [--compose-file PATH] | db-down          # Postgres + pgvector via Docker Compose
    team-memory db-init [--db URL] | db-status [--db URL]
    team-memory obs-status [--ping]                            # tracing backend / Langfuse health (JSON)
    team-memory obs-purge [--days N] [--dry-run]               # delete Langfuse traces older than N days (10)

--db (or TEAM_MEMORY_DB) is a SQLite path or a postgresql:// URL.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config, observability
from .store import StoreAPI, StoreUnavailable, is_pg_url, open_store

COMPOSE_NAMES = ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")


def _store(args: argparse.Namespace) -> StoreAPI:
    return open_store(args.db)


def _pg_url_from_env() -> str:
    user = os.environ.get("TEAM_MEMORY_PG_USER", "team_memory")
    password = os.environ.get("TEAM_MEMORY_PG_PASSWORD", "team_memory_dev")
    db = os.environ.get("TEAM_MEMORY_PG_DB", "team_memory")
    port = os.environ.get("TEAM_MEMORY_PG_PORT", "5433")
    return f"postgresql://{user}:{password}@localhost:{port}/{db}"


def cmd_seed_demo(args: argparse.Namespace) -> int:
    from . import dummy_data
    from .collector import load_dummy_sessions
    from .extractor import extract_all

    ref = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) if args.today else None
    if is_pg_url(args.db):
        store = open_store(args.db)
        if store.stats()["developers"] > 0:
            if not args.force:
                store.close()
                print("the Postgres schema already holds a team; pass --force to drop and rebuild it",
                      file=sys.stderr)
                return 1
            store.drop_schema()  # type: ignore[attr-defined]
            store.close()
            store = open_store(args.db)
        target = "postgresql"
    else:
        path = Path(args.db or "demo/team_memory_demo.db")
        if path.exists():
            if not args.force:
                print(f"{path} exists; pass --force to rebuild it", file=sys.stderr)
                return 1
            for suffix in ("", "-wal", "-shm"):
                Path(str(path) + suffix).unlink(missing_ok=True)
        store = open_store(path)
        target = str(path)
    try:
        n = load_dummy_sessions(store, dummy_data.build_sessions(ref))
        records = extract_all(store)
        if hasattr(store, "analyze"):  # Postgres: fresh planner statistics after the bulk load
            store.analyze()  # type: ignore[attr-defined]
        print(json.dumps({"db": target, "events": n, "decisions": len(records), **store.stats()}, indent=2))
    finally:
        store.close()
    return 0


def cmd_roster(args: argparse.Namespace) -> int:
    store = _store(args)
    devs = store.list_developers()
    print(f"{len(devs)}/{config.MAX_TEAM_SIZE} members")
    for d in devs:
        print(f"  {d.id:<12} {d.name:<12} {d.role:<12} projects: {', '.join(store.projects_of(d.id))}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    print(json.dumps(_store(args).stats(), indent=2))
    return 0


def cmd_add_dev(args: argparse.Namespace) -> int:
    from .store import TeamFullError

    try:
        dev = _store(args).add_developer(args.id, args.name, args.role, actor="cli")
    except TeamFullError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"added {dev.id}")
    return 0


def cmd_remove_dev(args: argparse.Namespace) -> int:
    _store(args).remove_developer(args.id, actor="cli")
    print(f"removed {args.id} and all of their data")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .extractor import extract_all

    if args.llm and config.llm_api_key() is None:
        print("team-memory extract --llm: TEAM_MEMORY_LLM_API_KEY is not set, so Claude summaries are off "
              "(ANTHROPIC_API_KEY is never used). Run without --llm for rules only.", file=sys.stderr)
        return 2
    records = extract_all(_store(args), use_llm=args.llm)
    print(f"extracted {len(records)} decision records")
    if args.llm:
        print(f"{sum(r.extractor == 'llm' for r in records)} of them are Claude summaries")
    return 0


def cmd_llm_status(args: argparse.Namespace) -> int:
    from .extractor import llm_month

    month = llm_month()
    store = _store(args)
    try:
        spent = store.llm_spend(month)
    finally:
        store.close()
    print(json.dumps({"enabled": config.llm_api_key() is not None, "model": config.llm_model(), "month": month,
                      "spent_usd": round(spent, 6), "budget_usd": config.llm_monthly_budget()}, indent=2))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from .search import SearchEngine

    try:
        config.team_timezone()
    except ValueError as exc:
        print(f"team-memory ask: {exc}", file=sys.stderr)
        return 2
    answer = SearchEngine(_store(args)).ask(args.as_dev or config.current_developer(), args.question)
    print(answer.text)
    return 0


def cmd_share(args: argparse.Namespace) -> int:
    s = _store(args).set_share(args.session_id, args.share, args.as_dev or config.current_developer())
    print(f"{s.id} is now {s.share}")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    _store(args).delete_session(args.session_id, args.as_dev or config.current_developer())
    print(f"deleted {args.session_id}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    for e in reversed(_store(args).audit_entries(args.limit)):
        print(f"{e['ts']}  {e['actor']:<10} {e['action']:<16} {e['target'] or ''}")
    return 0


# ------------------------------------------------------------------ Postgres helpers
def find_compose_file(start: Path | None = None) -> Path | None:
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        for name in COMPOSE_NAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _compose(args: argparse.Namespace, *compose_args: str) -> int:
    docker = shutil.which("docker")
    if not docker:
        print("Docker not found: install Docker Desktop", file=sys.stderr)
        return 1
    compose_file = Path(args.compose_file) if args.compose_file else find_compose_file()
    if compose_file is None or not compose_file.is_file():
        print("docker-compose.yml not found (walked up from the current directory); pass --compose-file",
              file=sys.stderr)
        return 1
    return subprocess.run([docker, "compose", "-f", str(compose_file), *compose_args]).returncode


def cmd_db_up(args: argparse.Namespace) -> int:
    code = _compose(args, "up", "-d", "--wait", "db")
    if code == 0:
        print("Postgres is up. Point Team Memory at it with:")
        print(f"  TEAM_MEMORY_DB={_pg_url_from_env()}")
    return code


def cmd_db_down(args: argparse.Namespace) -> int:
    return _compose(args, "stop", "db")


def _db_arg(args: argparse.Namespace) -> str | None:
    return getattr(args, "sub_db", None) or args.db


def cmd_db_init(args: argparse.Namespace) -> int:
    try:
        store = open_store(_db_arg(args))
    except StoreUnavailable as exc:
        print(exc, file=sys.stderr)
        return 1
    try:
        if hasattr(store, "init"):
            print(json.dumps(store.init(), indent=2))  # type: ignore[attr-defined]
        else:
            print(json.dumps({"backend": "sqlite", "note": "the SQLite schema is created on open",
                              "embedding_dim": config.EMBEDDING_DIM}, indent=2))
    finally:
        store.close()
    return 0


def cmd_db_status(args: argparse.Namespace) -> int:
    target = _db_arg(args)
    try:
        store = open_store(target)
    except StoreUnavailable as exc:
        print(json.dumps({"reachable": False, "error": str(exc)}, indent=2))
        return 1
    try:
        info: dict = {"reachable": True, "backend": "postgresql" if hasattr(store, "init") else "sqlite"}
        if hasattr(store, "init"):
            info.update(store.init())  # type: ignore[attr-defined]
        else:
            info["embedding_dim"] = config.EMBEDDING_DIM
        info["stats"] = store.stats()
        print(json.dumps(info, indent=2))
    finally:
        store.close()
    return 0


def cmd_obs_status(args: argparse.Namespace) -> int:
    st = observability.status(ping=args.ping)
    print(json.dumps(st, indent=2))
    return observability.status_exit_code(st)


def cmd_obs_purge(args: argparse.Namespace) -> int:
    try:
        result = observability.purge_traces(args.days, dry_run=args.dry_run, batch_size=args.batch_size,
                                            page_size=args.page_size, max_traces=args.max_traces)
    except observability.ObsConfigError as exc:
        print(json.dumps({"error": str(exc), "exit_code": 2}, indent=2))
        print(f"team-memory obs-purge: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), indent=2))
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    finally:
        observability.shutdown(2.0)


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="team-memory")
    ap.add_argument("--db", default=os.environ.get("TEAM_MEMORY_DB"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seed-demo")
    p.add_argument("--force", action="store_true")
    p.add_argument("--today", action="store_true", help="date the dummy activity relative to today")
    p.set_defaults(func=cmd_seed_demo)
    sub.add_parser("roster").set_defaults(func=cmd_roster)
    sub.add_parser("stats").set_defaults(func=cmd_stats)
    p = sub.add_parser("add-dev")
    p.add_argument("id")
    p.add_argument("--name")
    p.add_argument("--role", default="")
    p.set_defaults(func=cmd_add_dev)
    p = sub.add_parser("remove-dev")
    p.add_argument("id")
    p.set_defaults(func=cmd_remove_dev)
    p = sub.add_parser("extract")
    p.add_argument("--llm", action="store_true")
    p.set_defaults(func=cmd_extract)
    sub.add_parser("llm-status", help="optional Claude summaries: model, spend and budget (JSON, never the key)"
                   ).set_defaults(func=cmd_llm_status)
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--as", dest="as_dev")
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser("share")
    p.add_argument("session_id")
    p.add_argument("share", choices=config.SHARE_MODES)
    p.add_argument("--as", dest="as_dev")
    p.set_defaults(func=cmd_share)
    p = sub.add_parser("delete-session")
    p.add_argument("session_id")
    p.add_argument("--as", dest="as_dev")
    p.set_defaults(func=cmd_delete)
    p = sub.add_parser("audit")
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_audit)
    p = sub.add_parser("db-up", help="start Postgres + pgvector with Docker Compose")
    p.add_argument("--compose-file")
    p.set_defaults(func=cmd_db_up)
    p = sub.add_parser("db-down", help="stop the Postgres container (keeps the volume)")
    p.add_argument("--compose-file")
    p.set_defaults(func=cmd_db_down)
    p = sub.add_parser("db-init", help="create / migrate the schema")
    p.add_argument("--db", dest="sub_db")
    p.set_defaults(func=cmd_db_init)
    p = sub.add_parser("db-status", help="reachability, schema and vector versions, row counts")
    p.add_argument("--db", dest="sub_db")
    p.set_defaults(func=cmd_db_status)
    p = sub.add_parser("obs-status", help="tracing backend and Langfuse health (JSON); exit 1 if degraded")
    p.add_argument("--ping", action="store_true", help="also check Langfuse health and the API keys")
    p.set_defaults(func=cmd_obs_status)
    p = sub.add_parser("obs-purge", help="delete Langfuse traces older than --days (default 10); schedule daily")
    p.add_argument("--days", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--page-size", type=int, default=500)
    p.add_argument("--max-traces", type=int, default=1_000_000)
    p.set_defaults(func=cmd_obs_purge)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
