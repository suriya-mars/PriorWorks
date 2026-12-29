"""Process-pool workers for tests/test_store_pg.py (spawned processes import this module)."""

from __future__ import annotations


def add_developer_worker(url: str, schema: str, dev: tuple[str, str, str], start_at: float) -> str:
    """Open a fresh PgStore in this process, wait until start_at, then try to join the team."""
    import time

    from team_memory.store import TeamFullError
    from team_memory.store_pg import PgStore

    store = PgStore(url, schema=schema)
    try:
        delay = start_at - time.time()
        if delay > 0:
            time.sleep(delay)
        try:
            return "ok:" + store.add_developer(*dev).id
        except TeamFullError:
            return "full"
    finally:
        store.close()
