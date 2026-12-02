"""Shared pytest fixtures and helpers."""

import pytest

from recallforge import Config, checkpoints, cli
from recallforge import llm as llm_module
from recallforge.tools import ALL_TOOLS
from recallforge import session


@pytest.fixture(autouse=True)
def _state_isolated(tmp_path, monkeypatch):
    """自动保存不得污染真实会话，测试的容量策略也不读取用户设置。"""
    # 自动索引测试不得读取用户的远程服务凭据。
    monkeypatch.setattr("recallforge.memory.config._load_dotenv", lambda: None)
    for name in ("EMBED_MODEL_NAME", "EMBED_API_KEY", "EMBED_BASE_URL", "QDRANT_URL", "QDRANT_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(session, "STATE_FILE", tmp_path / "state.sqlite3")
    monkeypatch.setattr(session, "SESSIONS_DIR", tmp_path / "legacy")
    for name in ("MESSAGE_BYTES", "SNAPSHOT_BYTES", "SESSION_BYTES", "TOTAL_BYTES", "HISTORY_DAYS"):
        monkeypatch.delenv("RECALLFORGE_" + name, raising=False)
    # 测试只使用显式设置的配置，不引入真实服务凭据。
    for name in ("API_KEY", "BASE_URL", "MODEL", "MAX_TOKENS", "TEMPERATURE", "MAX_CONTEXT", "PROVIDER", "DATA_DIR"):
        monkeypatch.delenv("RECALLFORGE_" + name, raising=False)
    monkeypatch.delenv("RECALLFORGE_MEMORY_TIMEOUT", raising=False)


@pytest.fixture(autouse=True)
def _checkpoints_isolated(tmp_path, monkeypatch):
    """Checkpoint persistence must never touch the real ~/.recallforge."""
    monkeypatch.setattr(checkpoints, "CHECKPOINTS_FILE", tmp_path / "checkpoints.json")
    checkpoints.clear()
    yield
    checkpoints.clear()


@pytest.fixture(autouse=True)
def _pricing_isolated(tmp_path, monkeypatch):
    """Cost estimates must never read the real ~/.recallforge/pricing.json."""
    monkeypatch.setattr(llm_module, "PRICING_FILE", tmp_path / "pricing.json")


def get_tool(name: str):
    """Look up a tool by name."""
    for t in ALL_TOOLS:
        if t.name == name:
            return t
    return None


def repl_with(monkeypatch, agent, inputs, config=None):
    """Drive the real REPL with a scripted list of inputs. Returns the config in use."""
    it = iter(inputs)
    monkeypatch.setattr(cli, "pt_prompt", lambda *a, **k: next(it))
    config = config or Config.from_env()
    cli._repl(agent, config)
    return config
