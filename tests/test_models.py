from team_memory.models import Attempt, DecisionRecord, Verification


def test_verification_order_and_max():
    assert Verification.rank(Verification.NONE) < Verification.rank(Verification.COMMITTED)
    assert Verification.max(Verification.EXECUTED, Verification.DEVELOPER_REPORTED) == Verification.EXECUTED
    assert Verification.max() == Verification.NONE


def test_decision_roundtrip():
    rec = DecisionRecord(
        session_id="s1", developer_id="rohit", project="P", problem="slow query",
        attempts=[Attempt("add index", "succeeded", [3, 4], ["a.py"])], tags=["db"],
    )
    back = DecisionRecord.from_dict(rec.to_dict())
    assert back == rec
    assert isinstance(back.attempts[0], Attempt)


def test_search_text_contains_key_fields():
    rec = DecisionRecord(session_id="s", developer_id="d", project="p", problem="timeout",
                         solution="close session", attempts=[Attempt("bigger pool", "failed")])
    text = rec.search_text()
    assert "timeout" in text and "close session" in text and "bigger pool" in text
