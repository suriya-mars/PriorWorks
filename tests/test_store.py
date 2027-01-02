"""Store tests. Everything in __all__ is backend-neutral and is re-run on Postgres by
tests/test_store_pg.py (which overrides the `store` / `store_factory` fixtures).
SQLite-only tests are listed in SQLITE_ONLY."""

import math
import sqlite3
import sys
import threading
import types

import pytest

from team_memory import config, dummy_data
from team_memory.models import Attempt, DecisionRecord, Event, EventType, Session
from team_memory.store import (
    EmbeddingDimError, NotFound, PermissionDenied, Store, TeamFullError, fts_query, open_store,
)

__all__ = [
    "_session",
    "_seed_vectors",
    "test_team_cap_is_enforced",
    "test_add_developer_is_audited",
    "test_removing_member_frees_a_seat",
    "test_resolve_developer",
    "test_events_get_sequence_numbers",
    "test_visibility_private_shared_and_project_scope",
    "test_requester_none_sees_nothing",
    "test_share_and_delete_require_ownership",
    "test_delete_removes_search_index",
    "test_decision_upsert_and_search",
    "test_query_events_filters",
    "test_last_event",
    "test_get_events_page_and_count",
    "test_event_versions",
    "test_all_session_ids_order",
    "test_list_ordering_is_deterministic",
    "test_index_counts_track_writes",
    "test_search_rejects_bare_string",
    "test_search_empty_or_punctuation_terms",
    "test_search_scores_descending",
    "test_timestamps_normalised_to_utc",
    "test_since_filter_respects_offsets",
    "test_invalid_since_raises",
    "test_nul_bytes_sanitized_and_searchable",
    "test_nul_in_identifier_rejected",
    "test_add_event_unknown_session",
    "test_duplicate_seq_raises_value_error",
    "test_store_rejects_pg_url",
    "test_open_store_routing",
    "test_context_manager_closes",
    "test_vector_wrong_dim",
    "test_vector_zero_or_nan",
    "test_vector_unknown_id",
    "test_vector_roundtrip",
    "test_nearest_returns_self_first",
    "test_nearest_never_returns_private_decision_of_others",
    "test_nearest_project_and_developer_filters",
    "test_nearest_k_bounds_and_empty",
    "test_stale_embedding_cleared_on_changed_upsert",
    "test_decisions_missing_embedding",
    "test_delete_cascade_removes_embedding",
    "test_concurrent_team_cap_race",
    "test_concurrent_seq_unique",
    "test_query_events_latest",
    "test_query_events_latest_is_visibility_filtered",
    "test_llm_spend",
    "test_llm_spend_rejects_bad_input",
    "test_concurrent_llm_spend",
    "test_upsert_decision_resolve",
    "test_concurrent_resolve_never_loses_the_newest",
]

SQLITE_ONLY = {"test_wal_file_store", "test_fts_query_is_safe", "test_sqlite_migrates_embedding_columns",
               "test_sqlite_embedding_dim_change", "test_event_versions_uses_the_seq_index"}


def _session(store, sid, dev, project="PaymentAPI", share="team", started_at=None):
    s = Session(id=sid, developer_id=dev, project=project, share=share)
    if started_at:
        s.started_at = started_at
    return store.upsert_session(s)


# ------------------------------------------------------------------ team, visibility, sharing
def test_team_cap_is_enforced(team_store):
    assert team_store.team_size() == config.MAX_TEAM_SIZE
    with pytest.raises(TeamFullError):
        team_store.add_developer(*dummy_data.EXTRA_DEVELOPER)
    # re-adding an existing member is idempotent, not an error
    assert team_store.add_developer("rohit").id == "rohit"
    assert team_store.team_size() == 20


def test_add_developer_is_audited(store):
    store.add_developer("rohit", "Rohit", "backend", actor="cli")
    entry = store.audit_entries()[0]
    assert (entry["actor"], entry["action"], entry["target"]) == ("cli", "add_developer", "rohit")
    assert entry["ts"].endswith("+00:00")
    store.add_developer("rohit")  # idempotent: no second audit row
    assert [a["action"] for a in store.audit_entries()].count("add_developer") == 1


def test_removing_member_frees_a_seat(team_store):
    team_store.remove_developer("deepa")
    team_store.add_developer(*dummy_data.EXTRA_DEVELOPER)
    assert team_store.team_size() == 20


def test_resolve_developer(team_store):
    assert team_store.resolve_developer("Rohit").id == "rohit"
    assert team_store.resolve_developer("sunil's").id == "sunil"
    assert team_store.resolve_developer("nobody") is None


def test_events_get_sequence_numbers(team_store):
    _session(team_store, "s1", "rohit")
    e1 = team_store.add_event(Event("s1", "rohit", "PaymentAPI", EventType.PROMPT, "hello"))
    e2 = team_store.add_event(Event("s1", "rohit", "PaymentAPI", EventType.COMMAND, command="pytest"))
    assert (e1.seq, e2.seq) == (1, 2)
    assert [e.seq for e in team_store.get_events("s1")] == [1, 2]


def test_visibility_private_shared_and_project_scope(team_store):
    _session(team_store, "shared", "rohit", share="team")
    _session(team_store, "private", "meera", share="private")
    _session(team_store, "other-project", "kavya", project="DataPipeline", share="team")
    for sid, dev, proj in [("shared", "rohit", "PaymentAPI"), ("private", "meera", "PaymentAPI"),
                           ("other-project", "kavya", "DataPipeline")]:
        team_store.add_event(Event(sid, dev, proj, EventType.PROMPT, "database connection timeout"))

    # priya is in PaymentAPI + MobileApp
    visible = {e.session_id for e, _ in team_store.search_events("priya", ["timeout"])}
    assert visible == {"shared"}
    # owner always sees their private session
    assert team_store.can_view("meera", "private")
    assert not team_store.can_view("rohit", "private")
    # DataPipeline member sees their project's shared session but not PaymentAPI's
    visible_kavya = {e.session_id for e, _ in team_store.search_events("manoj", ["timeout"])}
    assert visible_kavya == {"other-project"}
    assert {s.id for s in team_store.list_sessions("priya")} == {"shared"}
    assert {e.session_id for e in team_store.query_events("rohit")} == {"shared"}


def test_requester_none_sees_nothing(team_store):
    _session(team_store, "s", "rohit", share="team")
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "redis cache"))
    team_store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="redis cache"))
    for requester in (None, ""):
        assert team_store.list_sessions(requester) == []
        assert team_store.list_decisions(requester) == []
        assert team_store.query_events(requester) == []
        assert team_store.search_events(requester, ["redis"]) == []
        assert team_store.search_decisions(requester, ["redis"]) == []
        assert not team_store.can_view(requester, "s")


def test_share_and_delete_require_ownership(team_store):
    _session(team_store, "s", "rohit", share="private")
    with pytest.raises(PermissionDenied):
        team_store.set_share("s", "team", "sunil")
    with pytest.raises(ValueError):
        team_store.set_share("s", "everyone", "rohit")
    assert team_store.set_share("s", "team", "rohit").share == "team"
    with pytest.raises(PermissionDenied):
        team_store.delete_session("s", "sunil")
    team_store.delete_session("s", "rohit")
    assert team_store.get_session("s") is None
    with pytest.raises(NotFound):
        team_store.delete_session("s", "rohit")
    with pytest.raises(NotFound):
        team_store.set_share("s", "team", "rohit")
    actions = [a["action"] for a in team_store.audit_entries()]
    assert "set_share" in actions and "delete_session" in actions
    share_entry = next(a for a in team_store.audit_entries() if a["action"] == "set_share")
    assert share_entry["detail"] == '{"share": "team"}'


def test_delete_removes_search_index(team_store):
    _session(team_store, "s", "rohit")
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "unique-zebra-term"))
    team_store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="unique-zebra-term"))
    team_store.delete_session("s", "rohit")
    assert team_store.search_events("rohit", ["unique-zebra-term"]) == []
    assert team_store.search_decisions("rohit", ["unique-zebra-term"]) == []


def test_decision_upsert_and_search(team_store):
    _session(team_store, "s", "sunil")
    rec = DecisionRecord("s", "sunil", "PaymentAPI", problem="JWT authentication",
                         attempts=[Attempt("fix signature", "succeeded")], tags=["auth"])
    team_store.upsert_decision(rec)
    first_id = rec.id
    rec.solution = "single signing secret"
    team_store.upsert_decision(rec)  # update, not duplicate
    assert rec.id == first_id
    assert len(team_store.list_decisions("priya")) == 1
    hits = team_store.search_decisions("priya", ["signing"])
    assert hits and hits[0][0].solution == "single signing secret"


def test_query_events_filters(team_store):
    _session(team_store, "s", "rohit")
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.COMMAND, command="ls", ts="2026-12-20T10:00:00+00:00"))
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.FILE_EDIT, file_path="app/db.py",
                               ts="2026-12-20T11:00:00+00:00"))
    assert len(team_store.query_events("sunil", developer_id="rohit", types=[EventType.COMMAND])) == 1
    assert len(team_store.query_events("sunil", since="2026-12-20T10:30:00+00:00")) == 1
    assert len(team_store.query_events("sunil", file_path="db.py")) == 1
    assert len(team_store.query_events("sunil", file_path="APP\\DB.PY")) == 1  # case-insensitive, \ -> /
    assert len(team_store.query_events("sunil", until="2026-12-20T10:30:00+00:00")) == 1


def test_query_events_latest(team_store):
    _session(team_store, "s-a", "rohit")
    _session(team_store, "S-b", "rohit")
    for i in range(6):  # equal timestamps in pairs: the tie order must match too
        team_store.add_event(Event("s-a" if i % 2 else "S-b", "rohit", "PaymentAPI", EventType.COMMAND, f"c{i}",
                                   ts=f"2026-12-20T10:0{i // 2}:00+00:00"))
    everything = [e.id for e in team_store.query_events("rohit")]
    assert len(everything) == 6
    assert [e.id for e in team_store.query_events("rohit", latest=True)] == everything
    for n in (1, 3, 5):
        assert [e.id for e in team_store.query_events("rohit", limit=n, latest=True)] == everything[-n:]
        assert [e.id for e in team_store.query_events("rohit", limit=n)] == everything[:n]


def test_query_events_latest_is_visibility_filtered(team_store):
    _session(team_store, "shared", "sunil")
    _session(team_store, "private", "sunil", share="private")
    for i, sid in enumerate(("shared", "private")):
        team_store.add_event(Event(sid, "sunil", "PaymentAPI", EventType.COMMAND, sid,
                                   ts=f"2026-12-20T1{i}:00:00+00:00"))
    # the newest event is private: it neither shows up nor uses up the limit
    assert [e.session_id for e in team_store.query_events("rohit", limit=1, latest=True)] == ["shared"]


def test_llm_spend(store):
    assert store.llm_spend("2026-12") == 0.0
    assert store.add_llm_spend("2026-12", 0.0127) == pytest.approx(0.0127)
    assert store.add_llm_spend("2026-12", 1e-7) == pytest.approx(0.0127001)
    assert store.add_llm_spend("2026-12", -0.01) == pytest.approx(0.0027001)
    assert store.llm_spend("2026-12") == pytest.approx(0.0027001)
    assert store.llm_spend("2027-01") == 0.0
    assert store.add_llm_spend("2026-12", -9) == 0.0
    assert store.add_llm_spend("2027-01", -1) == 0.0


def test_llm_spend_rejects_bad_input(store):
    for month in ("2026-13", "2026-1", "", "embedding_dim", None):
        with pytest.raises(ValueError):
            store.add_llm_spend(month, 1)
        with pytest.raises(ValueError):
            store.llm_spend(month)
    for usd in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            store.add_llm_spend("2026-12", usd)


def _decision(seq, problem="p"):
    return DecisionRecord("s", "rohit", "PaymentAPI", problem=problem, through_seq=seq)


def test_upsert_decision_resolve(team_store):
    _session(team_store, "s", "rohit")
    seen = []

    def newer_only(rec):
        def resolve(stored):
            seen.append(stored and stored.through_seq)
            return None if stored and stored.through_seq > rec.through_seq else rec
        return resolve

    five, three = _decision(5, "five"), _decision(3, "three")
    first = team_store.upsert_decision(five, resolve=newer_only(five))
    assert first.id and first.through_seq == 5
    kept = team_store.upsert_decision(three, resolve=newer_only(three))
    assert (kept.id, kept.problem) == (first.id, "five") and seen == [None, 5]
    # resolve may return another record than the one passed in, and the index follows it
    team_store.upsert_decision(three, resolve=lambda stored: _decision(6, "sixfold"))
    assert team_store.get_decision("s").problem == "sixfold"
    assert [r.session_id for r, _ in team_store.search_decisions("rohit", ["sixfold"])] == ["s"]
    assert team_store.search_decisions("rohit", ["five"]) == []


# ------------------------------------------------------------------ backend jobs
def test_last_event(team_store):
    assert team_store.last_event("nope") is None
    _session(team_store, "s", "rohit")
    assert team_store.last_event("s") is None
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "one"))
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.ASSISTANT, "two"))
    last = team_store.last_event("s")
    assert (last.seq, last.type, last.content) == (2, EventType.ASSISTANT, "two")


def _prompts(store, sid, n, dev="rohit", project="PaymentAPI"):
    return [store.add_event(Event(sid, dev, project, EventType.PROMPT, f"event {i}")) for i in range(n)]


def test_get_events_page_and_count(team_store):
    _session(team_store, "s", "rohit")
    _session(team_store, "other", "rohit")
    assert team_store.count_events("s") == 0 == team_store.count_events("unknown")
    _prompts(team_store, "s", 5)
    _prompts(team_store, "other", 2)

    def seqs(*args, **kw):
        return [e.seq for e in team_store.get_events("s", *args, **kw)]

    assert seqs() == [1, 2, 3, 4, 5] and team_store.count_events("s") == 5
    assert seqs(from_seq=3) == [3, 4, 5] and seqs(limit=2) == [1, 2] and seqs(2, 3) == [2, 3, 4]
    assert seqs(6, 3) == [] == seqs(1, 0) and seqs(-4, 1) == [1]
    assert team_store.get_events("s", 4, 1) == team_store.get_events("s")[3:4]


def test_event_versions(team_store):
    _session(team_store, "shared", "rohit")
    _session(team_store, "private", "rohit", share="private")
    _session(team_store, "elsewhere", "kavya", project="DataPipeline")
    assert team_store.event_versions("rohit") == {"shared": 0, "private": 0}
    first = _prompts(team_store, "shared", 3)
    hidden = _prompts(team_store, "private", 1)
    assert team_store.event_versions("rohit") == {"shared": first[-1].id, "private": hidden[-1].id}
    assert team_store.event_versions("priya") == {"shared": first[-1].id}  # never another's private session
    assert team_store.event_versions(None) == {} == team_store.event_versions("nobody")
    # the event with the highest seq, which is not always the newest id
    team_store.add_event(Event("shared", "rohit", "PaymentAPI", EventType.PROMPT, "x", seq=10))
    top = team_store.event_versions("priya")["shared"]
    team_store.add_event(Event("shared", "rohit", "PaymentAPI", EventType.PROMPT, "x", seq=7))
    assert team_store.event_versions("priya")["shared"] == top
    # recorded again with the same number of events: a new version
    team_store.delete_session("shared", "rohit")
    assert "shared" not in team_store.event_versions("priya")
    _session(team_store, "shared", "rohit")
    again = _prompts(team_store, "shared", 3)
    assert team_store.event_versions("priya")["shared"] == again[-1].id > top


def test_all_session_ids_order(team_store):
    _session(team_store, "b", "rohit", started_at="2026-12-20T10:00:00+00:00")
    _session(team_store, "a", "meera", share="private", started_at="2026-12-20T10:00:00+00:00")
    _session(team_store, "c", "kavya", project="DataPipeline", started_at="2026-12-19T10:00:00+00:00")
    assert team_store.all_session_ids() == ["c", "a", "b"]  # unfiltered, started_at then id


def test_list_ordering_is_deterministic(team_store):
    for sid in ("s-b", "s-a", "S-c"):
        _session(team_store, sid, "rohit", started_at="2026-12-20T10:00:00+00:00")
        team_store.upsert_decision(DecisionRecord(sid, "rohit", "PaymentAPI", problem="x",
                                                  created_at="2026-12-20T12:00:00+00:00"))
    assert [s.id for s in team_store.list_sessions("rohit")] == ["S-c", "s-a", "s-b"]  # binary order
    ids = [d.session_id for d in team_store.list_decisions("rohit")]
    assert ids == ["s-b", "s-a", "S-c"]  # created_at tie -> decision id (insert order)


def test_index_counts_track_writes(team_store):
    def balanced():
        c = team_store.index_counts()
        assert c["events"] == c["events_indexed"] and c["decisions"] == c["decisions_indexed"]
        return c

    before = balanced()
    _session(team_store, "s", "rohit")
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "hello index"))
    rec = team_store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="index"))
    rec.solution = "changed"
    team_store.upsert_decision(rec)
    after = balanced()
    assert after["events"] == before["events"] + 1 and after["decisions"] == before["decisions"] + 1
    team_store.delete_session("s", "rohit")
    assert balanced() == before


# ------------------------------------------------------------------ full-text search contract
def test_search_rejects_bare_string(team_store):
    with pytest.raises(TypeError):
        team_store.search_events("rohit", "timeout")
    with pytest.raises(TypeError):
        team_store.search_decisions("rohit", "timeout")


def test_search_empty_or_punctuation_terms(team_store):
    _session(team_store, "s", "rohit")
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "timeout x"))
    for terms in ([], [""], ["!!", "--", "x"], ['" OR (']):
        assert team_store.search_events("rohit", terms) == []
        assert team_store.search_decisions("rohit", terms) == []


def test_search_scores_descending(team_store):
    _session(team_store, "s", "rohit")
    texts = ["redis redis redis cache", "redis cache warmup in the gateway service", "cache only",
             "redis once among many other unrelated words about deployment pipelines today"]
    for i, t in enumerate(texts):
        team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, t))
        _session(team_store, f"d{i}", "rohit")
        team_store.upsert_decision(DecisionRecord(f"d{i}", "rohit", "PaymentAPI", problem=t))
    for hits in (team_store.search_events("rohit", ["redis", "cache"]),
                 team_store.search_decisions("rohit", ["redis", "cache"])):
        assert len(hits) == 4
        scores = [s for _, s in hits]
        assert scores == sorted(scores, reverse=True)
    best = team_store.search_events("rohit", ["redis"])
    assert best[0][0].content == "redis redis redis cache"


# ------------------------------------------------------------------ timestamps / NUL
def test_timestamps_normalised_to_utc(team_store):
    _session(team_store, "s", "rohit", started_at="2026-12-20T09:00:00Z")
    assert team_store.get_session("s").started_at == "2026-12-20T09:00:00+00:00"
    ev = team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "hi",
                                    ts="2026-12-20T15:30:00+05:30"))
    assert ev.ts == "2026-12-20T10:00:00+00:00"
    assert team_store.get_events("s")[0].ts == "2026-12-20T10:00:00+00:00"
    assert team_store.query_events("rohit")[0].ts == "2026-12-20T10:00:00+00:00"
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "frac",
                               ts="2026-12-20T10:00:01.250000+00:00"))
    assert team_store.last_event("s").ts == "2026-12-20T10:00:01.250000+00:00"
    team_store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="p",
                                              created_at="2026-12-20T12:00:00"))  # naive = UTC
    assert team_store.get_decision("s").created_at == "2026-12-20T12:00:00+00:00"
    team_store.upsert_session(Session(id="s", developer_id="rohit", project="PaymentAPI",
                                      ended_at="2026-12-20T13:00:00-02:00"))
    assert team_store.get_session("s").ended_at == "2026-12-20T15:00:00+00:00"


def test_since_filter_respects_offsets(team_store):
    _session(team_store, "s", "rohit")
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "a", ts="2026-12-20T15:30:00+05:30"))
    # 15:00+05:30 == 09:30Z <= 10:00Z
    assert len(team_store.query_events("rohit", since="2026-12-20T15:00:00+05:30")) == 1
    # 10:30+00:00 > 10:00Z
    assert team_store.query_events("rohit", since="2026-12-20T10:30:00+00:00") == []
    assert len(team_store.query_events("rohit", until="2026-12-20T06:00:00-05:00")) == 1  # 11:00Z


def test_invalid_since_raises(team_store):
    with pytest.raises(ValueError):
        team_store.query_events("rohit", since="yesterday-ish")
    with pytest.raises(ValueError):
        team_store.query_events("rohit", until="2026-13-45")


def test_nul_bytes_sanitized_and_searchable(team_store):
    _session(team_store, "s", "rohit")
    team_store.upsert_session(Session(id="s2", developer_id="rohit", project="PaymentAPI",
                                      title="ti\x00tle", share="team"))
    assert team_store.get_session("s2").title == "ti\ufffdtle"
    ev = team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.COMMAND, "foo\x00bar zebraword",
                                    command="echo \x00", meta={"k\x00": ["v\x00", {"n": "\udc80"}]}))
    stored = team_store.get_events("s")[0]
    assert stored.content == ev.content == "foo\ufffdbar zebraword"
    assert stored.command == "echo \ufffd"
    assert stored.meta == {"k\ufffd": ["v\ufffd", {"n": "\ufffd"}]}
    assert [e.content for e, _ in team_store.search_events("rohit", ["zebraword"])] == [stored.content]
    team_store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="nul\x00problem quokka",
                                              tags=["t\x00g"]))
    rec = team_store.get_decision("s")
    assert rec.problem == "nul\ufffdproblem quokka" and rec.tags == ["t\ufffdg"]
    assert [r.session_id for r, _ in team_store.search_decisions("rohit", ["quokka"])] == ["s"]
    team_store.audit("rohit", "note", "s", {"x": "a\x00b"})
    assert team_store.audit_entries()[0]["detail"] == '{"x": "a\\ufffdb"}'


def test_nul_in_identifier_rejected(team_store):
    with pytest.raises(ValueError):
        _session(team_store, "bad\x00id", "rohit")
    with pytest.raises(ValueError):
        _session(team_store, "ok", "rohit", project="Pay\x00API")
    _session(team_store, "ok", "rohit")
    with pytest.raises(ValueError):
        team_store.add_event(Event("ok\x00", "rohit", "PaymentAPI", EventType.PROMPT, "x"))
    with pytest.raises(ValueError):
        team_store.upsert_decision(DecisionRecord("ok", "rohit\x00", "PaymentAPI", problem="x"))
    assert team_store.get_session("bad\x00id") is None
    assert team_store.get_events("ok") == []


def test_add_event_unknown_session(team_store):
    with pytest.raises(NotFound):
        team_store.add_event(Event("ghost", "rohit", "PaymentAPI", EventType.PROMPT, "x"))


def test_duplicate_seq_raises_value_error(team_store):
    _session(team_store, "s", "rohit")
    team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "x", seq=5))
    with pytest.raises(ValueError, match="duplicate seq 5 for session s"):
        team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "y", seq=5))
    assert team_store.add_event(Event("s", "rohit", "PaymentAPI", EventType.PROMPT, "z")).seq == 6


# ------------------------------------------------------------------ selection
def test_store_rejects_pg_url():
    for url in ("postgresql://x", "postgres://u:p@h/db", "POSTGRESQL://h/db"):
        with pytest.raises(ValueError, match="open_store"):
            Store(url)


def test_open_store_routing(monkeypatch, tmp_path):
    opened = []

    class FakePg:
        def __init__(self, url, *, pool=False):
            opened.append((url, pool))

    fake = types.ModuleType("team_memory.store_pg")
    fake.PgStore = FakePg
    monkeypatch.setitem(sys.modules, "team_memory.store_pg", fake)
    for url in ("postgres://u:p@h/db", "postgresql://u:p@h/db", "POSTGRESQL://u:p@h/db"):
        assert isinstance(open_store(url), FakePg)
    assert isinstance(open_store("postgresql://u:p@h/db", long_lived=True), FakePg)
    assert opened[-1] == ("postgresql://u:p@h/db", True) and opened[0][1] is False

    s = open_store(tmp_path / "x.db")
    assert isinstance(s, Store) and s.path == str(tmp_path / "x.db")
    s.close()
    monkeypatch.setenv("TEAM_MEMORY_DB", str(tmp_path / "env.db"))
    s = open_store()
    assert isinstance(s, Store) and s.path == str(tmp_path / "env.db")
    s.close()
    monkeypatch.setenv("TEAM_MEMORY_DB", "postgresql://u:p@h/fromenv")
    assert isinstance(open_store(None, long_lived=True), FakePg)
    assert opened[-1] == ("postgresql://u:p@h/fromenv", True)
    assert not (tmp_path / "postgresql:").exists()


def test_context_manager_closes(store_factory):
    with store_factory() as h:
        assert h.team_size() == 0


# ------------------------------------------------------------------ vectors
def _seed_vectors(store):
    """Decisions owned by several devs; every decision embedded with synthetic_embedding."""
    for dev_id, name, role in dummy_data.TEAM:
        store.add_developer(dev_id, name, role)
    for project, members in dummy_data.PROJECTS.items():
        for dev in members:
            store.add_member(project, dev)
    specs = [
        ("v-rohit", "rohit", "PaymentAPI", "team", "database connection pool timeout under load"),
        ("v-sunil", "sunil", "PaymentAPI", "team", "jwt signing secret rotation for auth tokens"),
        ("v-meera", "meera", "PaymentAPI", "private", "stripe webhook signature verification secret"),
        ("v-kavya", "kavya", "DataPipeline", "team", "warehouse query timeout in spark export job"),
        ("v-rohit2", "rohit", "PaymentAPI", "private", "redis session cache for admin login"),
    ]
    recs = {}
    for sid, dev, proj, share, text in specs:
        _session(store, sid, dev, project=proj, share=share)
        rec = store.upsert_decision(DecisionRecord(sid, dev, proj, problem=text))
        store.set_decision_embedding(rec.id, dummy_data.synthetic_embedding(rec.search_text()), model="synthetic")
        recs[sid] = rec
    return recs


def test_vector_wrong_dim(team_store):
    _session(team_store, "s", "rohit")
    rec = team_store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="x"))
    with pytest.raises(EmbeddingDimError, match=f"expected {config.EMBEDDING_DIM} dimensions, got 3"):
        team_store.set_decision_embedding(rec.id, [0.1, 0.2, 0.3])
    with pytest.raises(EmbeddingDimError):
        team_store.nearest_decisions("rohit", [1.0] * (config.EMBEDDING_DIM + 1))


def test_vector_zero_or_nan(team_store):
    _session(team_store, "s", "rohit")
    rec = team_store.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="x"))
    dim = config.EMBEDDING_DIM
    for bad in ([0.0] * dim, [math.nan] + [1.0] * (dim - 1), [math.inf] + [1.0] * (dim - 1)):
        with pytest.raises(ValueError):
            team_store.set_decision_embedding(rec.id, bad)
        with pytest.raises(ValueError):
            team_store.nearest_decisions("rohit", bad)
    assert team_store.get_decision_embedding(rec.id) is None


def test_vector_unknown_id(team_store):
    with pytest.raises(NotFound):
        team_store.set_decision_embedding(987654, dummy_data.synthetic_embedding("x"))
    assert team_store.get_decision_embedding(987654) is None


def test_vector_roundtrip(store):
    recs = _seed_vectors(store)
    rec = recs["v-sunil"]
    want = dummy_data.synthetic_embedding(rec.search_text())
    got = store.get_decision_embedding(rec.id)
    assert len(got) == config.EMBEDDING_DIM
    assert max(abs(a - b) for a, b in zip(got, want)) < 1e-6


def test_nearest_returns_self_first(store):
    recs = _seed_vectors(store)
    for sid, rec in recs.items():
        hits = store.nearest_decisions(rec.developer_id, dummy_data.synthetic_embedding(rec.search_text()), k=3)
        assert hits[0][0].session_id == sid
        assert hits[0][1] >= 0.9999
        sims = [s for _, s in hits]
        assert sims == sorted(sims, reverse=True) and all(-1.0 <= s <= 1.0 for s in sims)


def test_nearest_never_returns_private_decision_of_others(store):
    recs = _seed_vectors(store)
    q = dummy_data.synthetic_embedding(recs["v-meera"].search_text())  # equals meera's private vector
    for exact in (False, True):
        ids = {r.session_id for r, _ in store.nearest_decisions("rohit", q, k=10, exact=exact)}
        assert "v-meera" not in ids
        assert ids == {"v-rohit", "v-sunil", "v-rohit2"}  # rohit: own + PaymentAPI team
    assert store.nearest_decisions("meera", q, k=1)[0][0].session_id == "v-meera"
    # DataPipeline member sees only kavya's shared one
    assert {r.session_id for r, _ in store.nearest_decisions("manoj", q, k=10)} == {"v-kavya"}
    assert store.nearest_decisions("", q, k=10) == []


def test_nearest_project_and_developer_filters(store):
    recs = _seed_vectors(store)
    q = dummy_data.synthetic_embedding("timeout")
    assert {r.session_id for r, _ in store.nearest_decisions("rohit", q, k=10, developer_id="sunil")} == {"v-sunil"}
    assert {r.session_id for r, _ in store.nearest_decisions("priya", q, k=10, project="PaymentAPI")} == \
        {"v-rohit", "v-sunil"}
    assert store.nearest_decisions("priya", q, k=10, project="DataPipeline") == []
    assert len(store.nearest_decisions("rohit", q, k=2)) == 2
    assert recs


def test_nearest_k_bounds_and_empty(team_store):
    q = dummy_data.synthetic_embedding("anything")
    assert team_store.nearest_decisions("rohit", q, k=5) == []  # no embeddings at all
    for k in (0, -1, 1001):
        with pytest.raises(ValueError):
            team_store.nearest_decisions("rohit", q, k=k)


def test_stale_embedding_cleared_on_changed_upsert(store):
    recs = _seed_vectors(store)
    rec = recs["v-sunil"]
    same = DecisionRecord.from_dict({**rec.to_dict(), "created_at": "2026-12-21T00:00:00+00:00"})
    store.upsert_decision(same)  # identical search_text -> embedding kept
    assert store.get_decision_embedding(rec.id) is not None
    changed = DecisionRecord.from_dict({**rec.to_dict(), "solution": "rotate keys every 24h"})
    store.upsert_decision(changed)
    assert store.get_decision_embedding(rec.id) is None
    assert [r.session_id for r in store.decisions_missing_embedding()] == ["v-sunil"]


def test_decisions_missing_embedding(team_store):
    for sid in ("m1", "m2", "m3"):
        _session(team_store, sid, "rohit")
        team_store.upsert_decision(DecisionRecord(sid, "rohit", "PaymentAPI", problem=f"problem {sid}"))
    missing = team_store.decisions_missing_embedding()
    assert [r.session_id for r in missing] == ["m1", "m2", "m3"]  # ORDER BY id
    team_store.set_decision_embedding(missing[1].id, dummy_data.synthetic_embedding("m2"))
    assert [r.session_id for r in team_store.decisions_missing_embedding()] == ["m1", "m3"]
    assert [r.session_id for r in team_store.decisions_missing_embedding(limit=1)] == ["m1"]


def test_delete_cascade_removes_embedding(store):
    recs = _seed_vectors(store)
    rec = recs["v-rohit"]
    before = store.index_counts()
    q = dummy_data.synthetic_embedding(rec.search_text())
    store.add_event(Event("v-rohit", "rohit", "PaymentAPI", EventType.PROMPT, "pool timeout"))
    store.delete_session("v-rohit", "rohit")
    assert store.get_decision_embedding(rec.id) is None
    assert "v-rohit" not in {r.session_id for r, _ in store.nearest_decisions("rohit", q, k=10)}
    after = store.index_counts()
    assert after["decisions"] == before["decisions"] - 1
    assert after["decisions_indexed"] == before["decisions_indexed"] - 1


# ------------------------------------------------------------------ concurrency
def test_concurrent_team_cap_race(store, store_factory):
    seated, racers = dummy_data.TEAM[:16], dummy_data.TEAM[16:] + [dummy_data.EXTRA_DEVELOPER]
    for dev_id, name, role in seated:
        store.add_developer(dev_id, name, role)
    handles = [store_factory() for _ in racers]
    for trial in range(10):
        barrier = threading.Barrier(len(racers))
        results: list = [None] * len(racers)

        def race(i):
            barrier.wait()
            try:
                results[i] = handles[i].add_developer(*racers[i]).id
            except TeamFullError as exc:
                results[i] = exc
            except Exception as exc:  # noqa: BLE001 - any other error fails the test below
                results[i] = ("error", repr(exc))

        threads = [threading.Thread(target=race, args=(i,)) for i in range(len(racers))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        winners = [r for r in results if isinstance(r, str)]
        assert len(winners) == 4, (trial, results)
        assert sum(isinstance(r, TeamFullError) for r in results) == 1, (trial, results)
        assert store.team_size() == 20
        for w in winners:
            store.remove_developer(w)


def test_concurrent_seq_unique(store, store_factory):
    store.add_developer("rohit")
    _session(store, "race", "rohit")
    handles = [store_factory() for _ in range(8)]
    errors: list = []
    barrier = threading.Barrier(8)

    def writer(h, n):
        barrier.wait()
        for i in range(25):
            try:
                h.add_event(Event("race", "rohit", "PaymentAPI", EventType.COMMAND, f"t{n}-{i}"))
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    threads = [threading.Thread(target=writer, args=(h, n)) for n, h in enumerate(handles)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert errors == []
    assert [e.seq for e in store.get_events("race")] == list(range(1, 201))


def _in_parallel(n, fn):
    errors: list = []
    barrier = threading.Barrier(n)

    def run(i):
        barrier.wait()
        try:
            fn(i)
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert errors == []


def test_concurrent_llm_spend(store, store_factory):
    handles = [store_factory() for _ in range(8)]

    def spend(i):
        for _ in range(25):
            handles[i].add_llm_spend("2026-12", 0.01)
            handles[i].add_llm_spend("2026-12", -0.004)

    _in_parallel(8, spend)
    assert store.llm_spend("2026-12") == pytest.approx(8 * 25 * 0.006)


def test_concurrent_resolve_never_loses_the_newest(store, store_factory):
    store.add_developer("rohit")
    _session(store, "s", "rohit")
    handles = [store_factory() for _ in range(8)]

    def write(i):
        for seq in range(i + 1, 80, 8):
            rec = _decision(seq)
            handles[i].upsert_decision(
                rec, resolve=lambda old, rec=rec: None if old and old.through_seq > rec.through_seq else rec)

    _in_parallel(8, write)
    assert store.get_decision("s").through_seq == 79


# ------------------------------------------------------------------ SQLite only
def test_fts_query_is_safe():
    assert fts_query(['he said "drop" OR (x']) == '"he" OR "said" OR "drop" OR "or"'
    assert fts_query([]) == ""


def test_event_versions_uses_the_seq_index(team_store):
    seen = []
    team_store.conn.set_trace_callback(seen.append)
    team_store.event_versions("priya")
    team_store.conn.set_trace_callback(None)
    plan = [r["detail"] for r in team_store.conn.execute("EXPLAIN QUERY PLAN " + seen[-1])]
    assert any("SEARCH e USING" in d and "session_id=?" in d for d in plan), plan
    assert not any(d.startswith("SCAN e") or "TEMP B-TREE" in d for d in plan), plan


def test_wal_file_store(tmp_path):
    s = Store(tmp_path / "a" / "b.db")
    assert s.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    s.close()


def test_sqlite_migrates_embedding_columns(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        "CREATE TABLE developers (id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL DEFAULT '',"
        " joined_at TEXT NOT NULL);"
        "CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL UNIQUE,"
        " developer_id TEXT NOT NULL, project TEXT NOT NULL, problem TEXT NOT NULL, verification TEXT NOT NULL,"
        " data TEXT NOT NULL, created_at TEXT NOT NULL);"
    )
    old.close()
    for _ in range(2):  # idempotent
        s = Store(path)
        cols = {r["name"] for r in s.conn.execute("PRAGMA table_info(decisions)")}
        assert {"embedding", "embedding_model", "embedded_at"} <= cols
        dim = s.conn.execute("SELECT value FROM schema_meta WHERE key='embedding_dim'").fetchone()[0]
        assert int(dim) == config.EMBEDDING_DIM
        s.close()


def test_sqlite_embedding_dim_change(tmp_path, monkeypatch):
    path = tmp_path / "dim.db"
    s = Store(path)
    s.add_developer("rohit")
    _session(s, "s", "rohit")
    rec = s.upsert_decision(DecisionRecord("s", "rohit", "PaymentAPI", problem="x"))
    s.close()
    monkeypatch.setattr(config, "EMBEDDING_DIM", 8)
    s = Store(path)  # no embeddings yet -> dim updated
    assert s.conn.execute("SELECT value FROM schema_meta WHERE key='embedding_dim'").fetchone()[0] == "8"
    s.set_decision_embedding(rec.id, dummy_data.synthetic_embedding("x", 8))
    s.close()
    monkeypatch.setattr(config, "EMBEDDING_DIM", 16)
    with pytest.raises(EmbeddingDimError, match="vector\\(8\\)"):
        Store(path)
