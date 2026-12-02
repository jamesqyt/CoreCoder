"""覆盖有界历史、事务、记忆来源、恢复和故障降级。"""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from recallforge.agent import Agent
from recallforge.demo import ScriptedLLM
from recallforge.llm import LLMResponse, ToolCall
from recallforge.memory.models import Memory, MemorySource
from recallforge.messages import MessageRecord, repair_pending
from recallforge.retention import RetentionPolicy
from recallforge.session import SessionState, load_state, save_session
from recallforge.state_store import StateStore, StorageFullError
from recallforge.tools.todo import TodoWriteTool


def store_at(tmp_path, **kwargs):
    return StateStore(tmp_path / "state.sqlite3", RetentionPolicy(**kwargs))


def record_for(state, content="证据", role="user", limit=32768):
    message = {"role": role, "content": content}
    if role == "tool":
        message["tool_call_id"] = "call"
    record = MessageRecord.create(message, state.session_id, "turn", state.snapshot_sequence + 1, limit)
    state.snapshot_sequence = record.sequence
    state.working_messages.append(copy.deepcopy(message))
    return record


def test_memory_validation_and_roundtrip():
    memory = Memory("p", "semantic", "使用 pytest", sources=[MemorySource("s", "m", "测试结果")])
    assert Memory.from_dict(memory.to_dict()) == memory
    for change in ({"kind": "unknown"}, {"content": ""}, {"revision": 0}, {"created_at": "2026-01-01"},
                   {"related_files": ["../outside"]}, {"status": "whatever"}):
        with pytest.raises(ValueError):
            Memory.from_dict({**memory.to_dict(), **change})


def test_record_is_independent_and_bounded():
    original = {"role": "assistant", "content": "中" * 1000,
                "tool_calls": [{"id": "call", "function": {"name": "read_file", "arguments": "{}"}}]}
    record = MessageRecord.create(original, "s", "t", 1, 128)
    original["tool_calls"][0]["function"]["name"] = "changed"
    assert record.message["tool_calls"][0]["function"]["name"] == "read_file"
    assert len(record.message["content"].encode()) <= 128
    assert record.content_state == "truncated"
    assert record.original_bytes > record.stored_bytes


def test_huge_protocol_is_not_silently_cut():
    message = {"role": "assistant", "tool_calls": [
        {"id": "call", "function": {"name": "write_file", "arguments": json.dumps({"content": "x" * 3000})}}]}
    with pytest.raises(ValueError, match="协议字段"):
        MessageRecord.create(message, "s", "t", 1, 128)


def test_snapshot_drops_whole_old_turn_and_has_limit():
    policy = RetentionPolicy(message_bytes=128, snapshot_bytes=300, session_bytes=2000, total_bytes=100000)
    messages = [{"role": "user", "content": "a" * 128}, {"role": "assistant", "content": "b" * 128},
                {"role": "user", "content": "new"}]
    result, truncated = policy.snapshot(messages)
    assert result == messages[-1:]
    assert truncated
    with pytest.raises(ValueError, match="当前轮次"):
        policy.snapshot(messages[:-1])


def test_transaction_and_project_scope(tmp_path):
    store = store_at(tmp_path)
    state = SessionState("s", "a", "model")
    record = record_for(state)
    store.save_session(state, [record])
    store.save_session(state, [record])
    assert len(store.messages("a", "s")) == 1
    assert store.load_session("b", "s") is None
    assert store.messages("b", "s") == []
    assert store.load_session("a", "s") == state
    memory = Memory("a", "semantic", "项目事实", sources=[MemorySource("s", record.id, "证据")])
    store.save_memory(memory)
    assert store.load_memory("a", memory.id) == memory
    assert store.load_memory("b", memory.id) is None
    with pytest.raises(ValueError, match="修订号"):
        store.save_memory(memory)
    foreign = Memory("b", "semantic", "错误来源", sources=memory.sources)
    with pytest.raises(ValueError, match="来源"):
        store.save_memory(foreign)
    assert store.load_memory("b", foreign.id) is None
    assert len(store.list_memories("a")) == 1


def test_cleanup_expires_sources_but_keeps_pinned_and_running(tmp_path):
    store = store_at(tmp_path)
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    state = SessionState("old", "p", "m", updated_at=old)
    record = record_for(state)
    store.save_session(state, [record])
    memory = Memory("p", "episodic", "历史经验", sources=[MemorySource("old", record.id, "短证据", "expired")])
    # 创建记忆前不让自动清理淘汰来源。
    store.policy.history_days = 60
    memory.sources[0].availability = "available"
    store.save_memory(memory)
    for sid, pinned, status in (("pinned", True, "finished"), ("running", False, "running")):
        store.save_session(SessionState(sid, "p", "m", updated_at=old, pinned=pinned, turn_status=status))
    store.policy.history_days = 14
    assert store.cleanup()["sessions_removed"] == 1
    assert store.load_session("p", "old") is None
    assert store.messages("p", "old") == []
    assert store.load_session("p", "pinned") is not None
    assert store.load_session("p", "running") is not None
    remembered = store.load_memory("p", memory.id)
    assert remembered.sources[0].availability == "expired"
    assert remembered.sources[0].excerpt == "短证据"


def test_session_budget_rolls_back_and_agent_warns(tmp_path, caplog):
    store = store_at(tmp_path, message_bytes=128, snapshot_bytes=600, session_bytes=1200, total_bytes=1000000)
    state = SessionState("s", "p", "m")
    store.save_session(state)
    record = record_for(state, "x" * 120)
    state.todo_tasks = [{"content": "a" * 1000, "status": "pending"}]
    with pytest.raises(StorageFullError):
        store.save_session(state, [record])
    assert store.load_session("p", "s").snapshot_sequence == 0
    assert store.messages("p", "s") == []
    agent = Agent(ScriptedLLM([LLMResponse(content="答复")]), tools=[], state_store=store)
    agent.chat("a" * 3000)
    assert agent.messages[-1]["content"] == "答复"
    assert agent.history_incomplete
    assert "保存失败" in caplog.text


def test_restore_state_without_replaying_tools(tmp_path, caplog):
    store = store_at(tmp_path)
    agent = Agent(ScriptedLLM([]), tools=[TodoWriteTool()], state_store=store)
    state = SessionState("s", agent.project_id, "model", plan_mode=True, turn_status="running",
                         todo_tasks=[{"content": "待办", "status": "pending"}], working_messages=[
                             {"role": "user", "content": "修改"},
                             {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "write_file", "arguments": "{}"}}]},
                         ])
    agent.restore(state)
    assert agent.plan_mode and agent._todo._tasks == state.todo_tasks
    assert agent.turn_status == "interrupted"
    assert agent.messages[-1]["tool_call_id"] == "c"
    assert "执行结果未知" in agent.messages[-1]["content"]
    assert "执行结果未知" in caplog.text
    assert agent.permission is None


def test_agent_compression_does_not_modify_evidence(tmp_path):
    agent = Agent(ScriptedLLM([LLMResponse(content="完成")]), tools=[], state_store=store_at(tmp_path))
    agent.chat("问题")
    original = agent.state_store.messages(agent.project_id, agent.session_id)
    agent.messages[0]["content"] = "压缩后的摘要"
    agent.save()
    assert agent.state_store.messages(agent.project_id, agent.session_id) == original
    old_sid = agent.session_id
    agent.reset()
    assert agent.state_store.load_session(agent.project_id, old_sid) is not None
    assert agent.messages == [] and agent.session_id != old_sid


@pytest.mark.parametrize("error,status", [(RuntimeError("网络失败"), "failed"), (KeyboardInterrupt(), "interrupted")])
def test_agent_failure_status(tmp_path, error, status):
    class BrokenLLM:
        model = "m"
        def chat(self, **kwargs):
            raise error
    agent = Agent(BrokenLLM(), tools=[], state_store=store_at(tmp_path))
    with pytest.raises(type(error)):
        agent.chat("问题")
    assert agent.state_store.load_session(agent.project_id, agent.session_id).turn_status == status


def test_round_limit_is_not_success(tmp_path):
    llm = ScriptedLLM([LLMResponse(tool_calls=[ToolCall("c", "unknown", {})])])
    agent = Agent(llm, tools=[], max_rounds=1, state_store=store_at(tmp_path))
    agent.chat("任务")
    assert agent.state_store.load_session(agent.project_id, agent.session_id).turn_status == "round_limit"


def test_legacy_import_is_explicit_and_idempotent(tmp_path, monkeypatch):
    from recallforge import session
    monkeypatch.setattr(session, "SESSIONS_DIR", tmp_path / "old")
    sid = save_session([{"role": "user", "content": "旧记录"}], "m", project="p")
    path = session.SESSIONS_DIR / f"{sid}.json"
    before = path.read_bytes()
    first = load_state(sid, "p")
    second = load_state(sid, "p")
    assert first == second and first.history_incomplete
    records = session.get_state_store().messages("p", sid)
    assert len(records) == 1 and records[0].origin == "legacy_import"
    assert path.read_bytes() == before


def test_parallel_sessions_have_independent_connections(tmp_path):
    store = store_at(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: store.save_session(SessionState(str(i), "p", "m")), range(8)))
    assert len(store.list_sessions("p")) == 8


def test_protocol_repair_rejects_orphan_result():
    with pytest.raises(ValueError, match="对应调用"):
        repair_pending([{"role": "tool", "tool_call_id": "missing", "content": "x"}])


def test_capacity_pressure_reclaims_finished_sessions(tmp_path):
    store = store_at(tmp_path, message_bytes=4096, snapshot_bytes=20000,
                     session_bytes=40000, total_bytes=200000)
    for i in range(30):
        state = SessionState(str(i), "p", "m")
        record = record_for(state, "x" * 4000)
        store.save_session(state, [record])
    assert store.load_session("p", "0") is None
    assert store.load_session("p", "29") is not None
    assert store.disk_bytes() <= store.policy.total_bytes


def test_default_agents_do_not_share_session_tools(tmp_path):
    first = Agent(ScriptedLLM([]), state_store=store_at(tmp_path))
    second = Agent(ScriptedLLM([]), state_store=first.state_store)
    first._todo.execute([{"content": "独立任务", "status": "pending"}])
    assert second._todo._tasks == []
    first.restore(SessionState("restored", first.project_id, "m"))
    assert second._todo._tasks == []
    for agent in (first, second):
        assert agent._tool_by_name["agent"]._parent_agent is agent


def test_legacy_import_preserves_turn_boundaries():
    from recallforge import session
    sid = save_session([
        {"role": "user", "content": "第一轮"},
        {"role": "assistant", "content": "答复"},
        {"role": "user", "content": "第二轮"},
    ], "m", project="p")
    load_state(sid, "p")
    records = session.get_state_store().messages("p", sid)
    assert records[0].turn_id == records[1].turn_id
    assert records[1].turn_id != records[2].turn_id


def test_mutated_source_cannot_bypass_size_limit(tmp_path):
    source = MemorySource("s", "m", "摘录", "expired")
    memory = Memory("p", "semantic", "事实", sources=[source])
    source.excerpt = "x" * 2049
    with pytest.raises(ValueError, match="证据摘录"):
        store_at(tmp_path).save_memory(memory)


def test_superseded_memory_returns_updated_metadata(tmp_path):
    store = store_at(tmp_path)
    old = Memory("p", "semantic", "旧事实", key="fact", status="active", updated_at="2026-01-01T00:00:00+00:00")
    store.save_memory(old)
    replacement = Memory("p", "semantic", "新事实", key="fact", supersedes=old.id, status="active")
    store.save_memory(replacement)
    loaded = store.load_memory("p", old.id)
    assert loaded.status == "superseded"
    assert loaded.updated_at == replacement.updated_at


def test_session_compatibility_reader_uses_unified_import():
    from recallforge import session
    sid = session.save_session([{"role": "user", "content": "旧消息"}], "m", project="p")
    assert session.load_session(sid, "p") == ([{"role": "user", "content": "旧消息"}], "m")
    state = session.load_state(sid, "p")
    state.plan_mode = True
    session.save_state(state)
    assert session.load_state(sid, "p").plan_mode
    assert len(session.get_state_store().messages("p", sid)) == 1
    session.save_session([{"role": "user", "content": "更新"}], "new-model", sid, "p")
    assert session.load_session(sid, "p") == ([{"role": "user", "content": "更新"}], "new-model")


def test_memory_list_reuses_connection_and_keeps_pagination(tmp_path):
    from unittest.mock import patch
    store = store_at(tmp_path)
    for i in range(3):
        store.save_memory(Memory("p", "semantic", str(i)))
    with patch.object(store, "_connection", wraps=store._connection) as connect:
        page = store.list_memories("p", limit=2)
        assert len(page) == 2
        assert connect.call_count == 1
    assert len(store.list_memories("p", limit=2, offset=2)) == 1
    assert store.list_memories("other") == []
