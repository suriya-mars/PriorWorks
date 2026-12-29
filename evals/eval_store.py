"""Store eval: team cap, privacy isolation and latency at full-team scale.

20 developers x 3 projects, ~3000 events with random share settings. For every
(requester, query) pair, nothing invisible to the requester may come back.
"""

from __future__ import annotations

import random
import statistics
import tempfile
import time
from pathlib import Path

from team_memory import config, dummy_data
from team_memory.models import Event, EventType, Session
from team_memory.store import Store, TeamFullError

THRESHOLDS = {
    "team_cap_enforced": ("==", 1.0),
    "privacy_leaks": ("==", 0),
    "search_p95_ms": ("<=", 50.0),
    "insert_events_per_s": (">=", 300.0),
}

WORDS = ("timeout auth jwt session redis query index pool leak retry cache docker deploy test "
         "migration webhook stripe refund login token rotation csv export kafka spark").split()


def run() -> dict:
    rng = random.Random(7)
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "eval.db")
        for dev, name, role in dummy_data.TEAM:
            store.add_developer(dev, name, role)
        cap = 0.0
        try:
            store.add_developer(*dummy_data.EXTRA_DEVELOPER)
            failures.append("21st developer was accepted")
        except TeamFullError:
            cap = 1.0 if store.team_size() == config.MAX_TEAM_SIZE else 0.0

        dev_project = {d: p for p, members in dummy_data.PROJECTS.items() for d in members}
        sessions = []
        for i in range(150):
            dev = rng.choice(list(dev_project))
            share = rng.choice(["team", "team", "private"])
            sid = f"s{i}"
            store.upsert_session(Session(sid, dev, dev_project[dev], share=share))
            sessions.append((sid, dev, dev_project[dev], share))

        t0 = time.perf_counter()
        n_events = 0
        for sid, dev, proj, _ in sessions:
            for _ in range(20):
                text = " ".join(rng.choice(WORDS) for _ in range(8))
                store.add_event(Event(sid, dev, proj, rng.choice(EventType.ALL[:6]), text))
                n_events += 1
        insert_rate = n_events / (time.perf_counter() - t0)

        info = {sid: (dev, proj, share) for sid, dev, proj, share in sessions}
        leaks = 0
        latencies = []
        for requester in [d for d, _, _ in dummy_data.TEAM]:
            mine = set(store.projects_of(requester))
            for word in rng.sample(WORDS, 6):
                t = time.perf_counter()
                hits = store.search_events(requester, [word], limit=50)
                latencies.append((time.perf_counter() - t) * 1000)
                for ev, _ in hits:
                    owner, proj, share = info[ev.session_id]
                    if not (owner == requester or (share == "team" and proj in mine)):
                        leaks += 1
                        failures.append(f"{requester} saw {ev.session_id} ({owner}/{proj}/{share})")
        store.close()

    return {
        "team_cap_enforced": cap,
        "privacy_leaks": leaks,
        "search_p95_ms": round(statistics.quantiles(latencies, n=20)[18], 2),
        "insert_events_per_s": round(insert_rate, 1),
        "events": n_events,
        "failures": failures,
    }
