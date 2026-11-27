from research_agent.config import Settings
from research_agent.core.state import MissionStatus
from research_agent.persistence.models import Base


def test_database_url_uses_asyncpg_driver():
    settings = Settings(postgres_host="db", postgres_port=1234, _env_file=None)
    assert settings.database_url.startswith("postgresql+asyncpg://")
    assert "@db:1234/" in settings.database_url


def test_api_keys_are_hidden_when_printed():
    settings = Settings(deepseek_api_key="sk-secret-value", _env_file=None)
    assert "sk-secret-value" not in repr(settings)
    assert "sk-secret-value" not in str(settings.deepseek_api_key)
    assert settings.deepseek_api_key.get_secret_value() == "sk-secret-value"


def test_all_required_tables_are_declared():
    expected = {"tasks", "plans", "steps", "events", "sources", "evidence", "artifacts"}
    assert expected == set(Base.metadata.tables)


def test_task_status_constraint_lists_every_mission_status():
    table = Base.metadata.tables["tasks"]
    status_check = next(c for c in table.constraints if c.name == "ck_tasks_status")
    for status in MissionStatus:
        assert f"'{status.value}'" in str(status_check.sqltext)
