"""The CI guard that stops a PR from loosening an eval threshold (scripts/ci/check_thresholds.py)."""

import pytest

from scripts.ci.check_thresholds import compare, load, loosened


@pytest.mark.parametrize("old,new,bad", [
    ([">=", 0.9], [">=", 0.8], True),
    ([">=", 0.9], [">=", 0.95], False),
    (["<=", 50], ["<=", 60], True),
    (["<=", 50], ["<=", 40], False),
    (["==", 0], ["==", 0], False),
    (["==", 0], ["==", 1], True),
    (["==", 1.0], [">=", 0.9], True),
])
def test_loosened(old, new, bad):
    assert loosened(old, new) is bad


def test_removed_metric_and_eval_are_reported_but_additions_are_not():
    base = {"eval_a": {"m": [">=", 0.9]}, "eval_b": {"m": ["==", 0]}}
    assert len(compare(base, {"eval_a": {}})) == 2
    assert compare(base, {**base, "eval_a": {"m": [">=", 0.9], "new": ["<=", 1]}, "eval_c": {"m": ["==", 0]}}) == []


def test_reads_every_eval_in_this_repo(request):
    root = request.config.rootpath
    found = load(root)
    assert set(found) == {p.stem for p in (root / "evals").glob("eval_*.py")}
    assert all(found.values())
