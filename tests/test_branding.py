"""项目命名与配置约定，不访问外部服务。"""

import os
from unittest.mock import Mock

import pytest

from recallforge.config import Config
from recallforge.llm import LLM
from recallforge.memory.config import MemoryConfig
from recallforge.retention import RetentionPolicy
from recallforge.storage import data_dir, project_id


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    monkeypatch.setattr("recallforge.config._load_dotenv", lambda: None)
    monkeypatch.setattr("recallforge.storage._load_dotenv", lambda: None)
    for name in list(os.environ):
        if name.startswith(("CORECODER_", "RECALLFORGE_")) or name in {
            "OPENAI_API_KEY", "OPENAI_BASE_URL", "DEEPSEEK_API_KEY", "QDRANT_COLLECTION",
        }:
            monkeypatch.delenv(name)


def test_chat_config_only_reads_current_project_names(monkeypatch):
    values = {
        "MODEL": "project-model", "API_KEY": "project-key", "BASE_URL": "https://project.example/v1",
        "MAX_TOKENS": "1024", "TEMPERATURE": "0.2", "MAX_CONTEXT": "16000", "PROVIDER": "litellm",
    }
    # 旧名称即使存在，也不能改变当前项目的配置。
    for name, value in values.items():
        monkeypatch.setenv("CORECODER_" + name, value)
    assert Config.from_env() == Config()
    for name, value in values.items():
        monkeypatch.setenv("RECALLFORGE_" + name, value)
    assert Config.from_env() == Config(
        model="project-model", api_key="project-key", base_url="https://project.example/v1",
        max_tokens=1024, temperature=0.2, max_context_tokens=16000, provider="litellm",
    )


def test_provider_settings_remain_available_below_project_settings(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "provider-key")
    assert Config.from_env().api_key == "provider-key"
    monkeypatch.setenv("OPENAI_API_KEY", "compatible-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://compatible.example/v1")
    assert Config.from_env().api_key == "compatible-key"
    assert Config.from_env().base_url == "https://compatible.example/v1"
    monkeypatch.setenv("RECALLFORGE_API_KEY", "project-key")
    monkeypatch.setenv("RECALLFORGE_BASE_URL", "https://project.example/v1")
    assert Config.from_env().api_key == "project-key"
    assert Config.from_env().base_url == "https://project.example/v1"
    monkeypatch.setenv("RECALLFORGE_API_KEY", "")
    monkeypatch.setenv("RECALLFORGE_BASE_URL", "")
    assert Config.from_env().api_key == "compatible-key"
    assert Config.from_env().base_url == "https://compatible.example/v1"


def test_data_directory_does_not_discover_old_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    original_id = project_id()
    expected = tmp_path / ".recallforge-data"
    assert data_dir() == expected
    assert not expected.exists()

    legacy = tmp_path / ".corecoder-data"
    legacy.mkdir()
    state = legacy / "state.sqlite3"
    state.write_bytes(b"existing-state")
    monkeypatch.setenv("CORECODER_DATA_DIR", "legacy-config")
    assert data_dir() == expected
    assert not expected.exists()
    monkeypatch.setenv("RECALLFORGE_DATA_DIR", "custom-data")
    assert data_dir() == tmp_path / "custom-data"
    assert project_id() == original_id
    assert state.read_bytes() == b"existing-state"


@pytest.mark.parametrize("field,value", [
    ("message_bytes", 2048), ("snapshot_bytes", 16384), ("session_bytes", 2097152),
    ("total_bytes", 157286400), ("history_days", 30),
])
def test_retention_uses_only_project_limits(monkeypatch, field, value):
    monkeypatch.setenv("CORECODER_" + field.upper(), str(value))
    assert getattr(RetentionPolicy.from_env(), field) == getattr(RetentionPolicy(), field)
    monkeypatch.setenv("RECALLFORGE_" + field.upper(), str(value))
    assert getattr(RetentionPolicy.from_env(), field) == value


def test_extraction_timeout_uses_only_project_setting(monkeypatch):
    llm = LLM("fixture-model", "fixture-key")
    llm.client = Mock()
    response = llm.client.with_options.return_value.chat.completions.create.return_value
    response.usage = None
    response.choices = [Mock()]
    response.choices[0].message.content = "[]"

    monkeypatch.setenv("CORECODER_MEMORY_TIMEOUT", "30")
    llm.extract_memory([])
    assert llm.client.with_options.return_value.chat.completions.create.call_args.kwargs["timeout"] == 15
    monkeypatch.setenv("RECALLFORGE_MEMORY_TIMEOUT", "45")
    llm.extract_memory([])
    assert llm.client.with_options.return_value.chat.completions.create.call_args.kwargs["timeout"] == 45
    monkeypatch.setenv("RECALLFORGE_MEMORY_TIMEOUT", "0")
    with pytest.raises(ValueError, match="RECALLFORGE_MEMORY_TIMEOUT"):
        llm.extract_memory([])


def test_collection_prefix_defaults_to_project_name(monkeypatch):
    assert MemoryConfig().collection == "recallforge_memory"
    assert MemoryConfig.from_env().collection == "recallforge_memory"
    monkeypatch.setenv("QDRANT_COLLECTION", "custom_memory")
    assert MemoryConfig.from_env().collection == "custom_memory"
