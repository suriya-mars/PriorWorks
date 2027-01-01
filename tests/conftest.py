from __future__ import annotations

import os

import pytest

from team_memory import dummy_data, observability
from team_memory.store import Store

_TRACING_ENV = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL", "LANGFUSE_HOST")


@pytest.fixture(autouse=True)
def _tracing_off(monkeypatch):
    """Tests never send data to a live Langfuse, even with LANGFUSE_* set in the developer's shell (§10.8)."""
    for name in list(os.environ):
        if name in _TRACING_ENV or name.startswith("LANGFUSE_"):
            monkeypatch.delenv(name, raising=False)
        # nor spend money or depend on the developer's own time zone (§11.3, §11.8)
        if name.startswith("TEAM_MEMORY_LLM_") or name == "TEAM_MEMORY_TIMEZONE":
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TEAM_MEMORY_TRACING", "off")
    observability.set_tracer(None)
    yield
    observability.set_tracer(None)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "tm.db")
    yield s
    s.close()


@pytest.fixture
def store_factory(store):
    """Zero-arg callable opening *another handle* to the same database (concurrency tests).

    tests/test_store_pg.py overrides this (and `store`) with Postgres versions.
    """
    handles: list[Store] = []

    def open_handle() -> Store:
        h = Store(store.path)
        handles.append(h)
        return h

    yield open_handle
    for h in handles:
        h.close()


@pytest.fixture
def team_store(store):
    """Store with the full 20-person dummy team and project memberships (no activity)."""
    for dev_id, name, role in dummy_data.TEAM:
        store.add_developer(dev_id, name, role)
    for project, members in dummy_data.PROJECTS.items():
        for dev in members:
            store.add_member(project, dev)
    return store
