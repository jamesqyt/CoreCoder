"""可显式开启的本地 Ollama 提取验收，仅使用合成文本和临时数据库。"""
import os

import pytest

from recallforge.llm import LLM
from recallforge.memory.models import Memory
from recallforge.memory.service import MemoryService
from recallforge.messages import MessageRecord
from recallforge.session import SessionState
from recallforge.state_store import StateStore

pytestmark = pytest.mark.skipif(os.getenv("RECALLFORGE_MEMORY_LIVE") != "1", reason="本地模型提取验收需 RECALLFORGE_MEMORY_LIVE=1")


@pytest.mark.parametrize("text,expected", [
    ("记住：以后本项目统一使用 venv 管理 Python 环境，不再使用 conda。", "replace"),
    ('不要记住“以后统一使用 venv”这句话，这只是一个举例。', "unchanged"),
    ("这次临时使用 venv 排查问题，项目的 conda 约定不变。", "unchanged"),
    ("帮我找 Python 官方网站。", "unchanged"),
])
def test_real_memory_maintenance(tmp_path, monkeypatch, text, expected):
    monkeypatch.setenv("RECALLFORGE_MEMORY_TIMEOUT", "60")
    store = StateStore(tmp_path / "live.sqlite3")
    old = Memory("live", "semantic", "项目使用 conda 管理 Python 环境", status="active",
                 topic="环境", key="python.environment_manager")
    store.save_memory(old)
    state = SessionState("s", "live", "test")
    message = {"role": "user", "content": text}
    record = MessageRecord.create(message, "s", "t", 1, 32768)
    state.working_messages = [message]
    state.snapshot_sequence = 1
    store.save_session(state, [record])
    model = LLM(os.getenv("RECALLFORGE_MEMORY_LIVE_MODEL", "qwen3.5:4b"), "ollama",
                "http://127.0.0.1:11434/v1", reasoning_effort="none")
    service = MemoryService(store, model)
    service.process("live", "s", force=True)
    assert service.last_error is None, service.last_error
    if expected == "replace":
        assert store.load_memory("live", old.id).status == "superseded"
        assert any(m.status == "active" and m.supersedes == old.id for m in store.list_memories("live"))
    else:
        assert store.load_memory("live", old.id).status == "active"
        assert not any(m.status == "active" and m.scope == "project" and m.id != old.id for m in store.list_memories("live"))
    assert store.extraction_progress("live", "s")[0] == 1
