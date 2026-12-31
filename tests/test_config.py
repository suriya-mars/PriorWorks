import pytest

from team_memory import config


def test_max_team_size_is_20():
    assert config.MAX_TEAM_SIZE == 20


def test_slugify():
    assert config.slugify("Rohit Kumar") == "rohit-kumar"
    assert config.slugify("  priya ") == "priya"
    with pytest.raises(ValueError):
        config.slugify("!!!")


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("TEAM_MEMORY_DB", str(tmp_path / "x.db"))
    monkeypatch.setenv("TEAM_MEMORY_DEVELOPER", "Sunil")
    monkeypatch.setenv("TEAM_MEMORY_SHARE", "team")
    assert config.db_path() == tmp_path / "x.db"
    assert config.current_developer() == "sunil"
    assert config.share_default() == "team"


def test_share_defaults_to_private(monkeypatch):
    monkeypatch.delenv("TEAM_MEMORY_SHARE", raising=False)
    assert config.share_default() == "private"
    monkeypatch.setenv("TEAM_MEMORY_SHARE", "everyone")
    assert config.share_default() == "private"


def test_storage_settings(monkeypatch, tmp_path):
    assert 1 <= config.EMBEDDING_DIM <= 2000
    assert config.PG_SCHEMA and config.PG_CONNECT_TIMEOUT > 0
    monkeypatch.setenv("TEAM_MEMORY_DB", "postgresql://u:p@h:5433/db")
    assert config.db_target() == "postgresql://u:p@h:5433/db"  # raw, no Path mangling
    monkeypatch.setenv("TEAM_MEMORY_DB", str(tmp_path / "x.db"))
    assert config.db_target() == str(tmp_path / "x.db")
    monkeypatch.delenv("TEAM_MEMORY_DB")
    assert config.db_target() == str(config.db_path())


def test_embedding_dim_bounds_checked_at_import(monkeypatch):
    import importlib

    for bad in ("0", "2001"):
        monkeypatch.setenv("TEAM_MEMORY_EMBEDDING_DIM", bad)
        with pytest.raises(ValueError):
            importlib.reload(config)
    monkeypatch.delenv("TEAM_MEMORY_EMBEDDING_DIM")
    importlib.reload(config)
    assert config.EMBEDDING_DIM == 1024


def test_project_from_cwd(monkeypatch):
    monkeypatch.delenv("TEAM_MEMORY_PROJECT", raising=False)
    assert config.current_project("C:/work/rohit/PaymentAPI") == "PaymentAPI"
    monkeypatch.setenv("TEAM_MEMORY_PROJECT", "Override")
    assert config.current_project("C:/work/x") == "Override"


def test_llm_settings(monkeypatch):
    for name in ("API_KEY", "MODEL", "MONTHLY_BUDGET_USD"):
        monkeypatch.delenv(f"TEAM_MEMORY_LLM_{name}", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-ours")  # Claude Code bills to it: never used
    assert config.llm_api_key() is None
    assert config.llm_model() == "claude-haiku-5-5" and config.llm_monthly_budget() == 5.0
    monkeypatch.setenv("TEAM_MEMORY_LLM_API_KEY", "   ")
    assert config.llm_api_key() is None
    monkeypatch.setenv("TEAM_MEMORY_LLM_API_KEY", " fake-key\n")
    monkeypatch.setenv("TEAM_MEMORY_LLM_MODEL", " claude-opus-5-6 ")
    assert config.llm_api_key() == "fake-key" and config.llm_model() == "claude-opus-5-6"


@pytest.mark.parametrize("raw,budget", [("12.5", 12.5), (" 3 ", 3.0), ("0", 0.0), ("-1", 0.0), ("nan", 0.0),
                                        ("inf", 0.0), ("5 USD", 0.0), ("5,0", 0.0), ("", 0.0)])
def test_llm_budget_never_spends_on_a_typo(monkeypatch, raw, budget):
    monkeypatch.setenv("TEAM_MEMORY_LLM_MONTHLY_BUDGET_USD", raw)
    assert config.llm_monthly_budget() == budget


def test_team_timezone(monkeypatch):
    from datetime import datetime, timedelta, timezone

    assert config.team_timezone() is timezone.utc
    monkeypatch.setenv("TEAM_MEMORY_TIMEZONE", " Asia/Kolkata ")
    assert datetime(2026, 12, 13, tzinfo=config.team_timezone()).utcoffset() == timedelta(hours=5, minutes=30)
    for bad in ("Asia/Nowhere", "IST+5", "../etc"):
        monkeypatch.setenv("TEAM_MEMORY_TIMEZONE", bad)
        with pytest.raises(ValueError, match="TEAM_MEMORY_TIMEZONE"):
            config.team_timezone()
