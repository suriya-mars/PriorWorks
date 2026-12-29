from team_memory import dummy_data


def test_team_is_exactly_20_unique():
    ids = [d[0] for d in dummy_data.TEAM]
    assert len(ids) == 20 == len(set(ids))
    assert dummy_data.EXTRA_DEVELOPER[0] not in ids


def test_project_members_are_team_members():
    ids = {d[0] for d in dummy_data.TEAM}
    for members in dummy_data.PROJECTS.values():
        assert set(members) <= ids


def test_sessions_are_deterministic():
    a = dummy_data.build_sessions()
    b = dummy_data.build_sessions()
    assert [s.payloads for s in a] == [s.payloads for s in b]


def test_payloads_look_like_claude_code_hooks():
    for s in dummy_data.build_sessions():
        assert s.payloads[0]["hook_event_name"] == "SessionStart"
        assert s.payloads[-1]["hook_event_name"] == "SessionEnd"
        ts = [p["_ts"] for p in s.payloads]
        assert ts == sorted(ts)
        for p in s.payloads:
            assert p["session_id"] == s.session_id and "cwd" in p
            if p["hook_event_name"] in ("PostToolUse", "PostToolUseFailure"):
                assert "tool_name" in p and "tool_input" in p


def test_rich_sessions_have_truth_and_cover_scenarios():
    rich = dummy_data.rich_sessions()
    assert len(rich) >= 10
    assert any(s.share == "private" for s in rich)
    verifications = {s.truth["verification"] for s in rich}
    assert {"committed", "test_verified", "executed", "developer_reported"} <= verifications


def test_synthetic_embedding_is_deterministic_and_normalised():
    import math

    from team_memory import config

    a = dummy_data.synthetic_embedding("database pool timeout")
    assert len(a) == config.EMBEDDING_DIM
    assert a == dummy_data.synthetic_embedding("Database POOL timeout!")  # same tokens
    assert abs(math.sqrt(sum(v * v for v in a)) - 1.0) < 1e-9
    near = dummy_data.synthetic_embedding("database pool timeout under load")
    far = dummy_data.synthetic_embedding("react login form styling")
    dot = lambda x, y: sum(p * q for p, q in zip(x, y))  # noqa: E731
    assert dot(a, near) > dot(a, far)
    empty = dummy_data.synthetic_embedding("")
    assert empty == dummy_data.synthetic_embedding("!!!") and any(empty)
    assert len(dummy_data.synthetic_embedding("x", 8)) == 8


def test_planted_secrets_present_in_raw_payloads():
    blob = repr([s.payloads for s in dummy_data.build_sessions()])
    for secret in dummy_data.PLANTED_SECRETS:
        assert secret in blob
