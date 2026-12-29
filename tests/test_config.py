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
