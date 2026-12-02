"""提取触发、作用域、证据、事务与幂等测试，不调用外部服务。"""
import json

import pytest

from recallforge.llm import LLMResponse
from recallforge.memory.models import Memory
from recallforge.memory.service import MemoryService
from recallforge.messages import MessageRecord
from recallforge.session import SessionState
from recallforge.state_store import StateStore


class Extractor:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = 0

    def extract_memory(self, messages):
        self.calls += 1
        return LLMResponse(content=json.dumps(next(self.answers), ensure_ascii=False))


def setup(tmp_path, text="以后统一使用 venv", turns=1):
    store = StateStore(tmp_path / "state.sqlite3")
    state = SessionState("s", "p", "m")
    records = []
    for i in range(turns):
        message = {"role": "user", "content": text}
        record = MessageRecord.create(message, "s", str(i), i + 1, 32768)
        records.append(record)
        state.working_messages.append(message)
    state.snapshot_sequence = turns
    store.save_session(state, records)
    return store, records


def proposal(record, **changes):
    return {"kind": "semantic", "content": record.message["content"], "scope": "project",
            "scope_value": None, "key": "python.environment_manager", "topic": "环境",
            "sources": [{"message_id": record.id, "excerpt": record.message["content"]}], **changes}


def test_immediate_then_batch_is_idempotent(tmp_path):
    store, records = setup(tmp_path)
    llm = Extractor([[proposal(records[0])], [{"index": 0, "action": "ADD"}]])
    service = MemoryService(store, llm)
    service.process("p", "s", immediate=1)
    service.process("p", "s", immediate=1)
    assert llm.calls == 2
    assert store.list_memories("p")[0].status == "active"
    service.process("p", "s", force=True)
    assert llm.calls == 2
    assert store.extraction_progress("p", "s")[0] == 1


def test_four_rounds_and_empty_result_advance(tmp_path):
    store, _ = setup(tmp_path, text="找文档", turns=4)
    service = MemoryService(store, Extractor([[]]))
    service.process("p", "s")
    assert store.extraction_progress("p", "s")[0] == 4
    assert store.list_memories("p") == []


def test_not_every_round_extracts(tmp_path):
    store, _ = setup(tmp_path, text="找文档", turns=3)
    llm = Extractor([])
    MemoryService(store, llm).process("p", "s")
    assert llm.calls == 0


@pytest.mark.parametrize("action", ["REPLACE", "INVALIDATE"])
def test_explicit_change_and_evidence(tmp_path, action):
    store, records = setup(tmp_path)
    old = Memory("p", "semantic", "使用 conda", key="python.environment_manager", status="active", updated_at="2020-01-01T00:00:00+00:00")
    store.save_memory(old)
    llm = Extractor([[proposal(records[0])], [{"index": 0, "action": action, "target_id": old.id, "target_revision": old.revision}]])
    service = MemoryService(store, llm)
    service.process("p", "s", force=True)
    assert service.last_error is None
    assert store.load_memory("p", old.id).status == ("superseded" if action == "REPLACE" else "invalid")


@pytest.mark.parametrize("change", [
    {"status": "active"}, {"scope": "session", "scope_value": "other"},
    {"sources": [{"message_id": "fake", "excerpt": "假的"}]},
])
def test_bad_candidate_does_not_advance(tmp_path, change):
    store, records = setup(tmp_path)
    service = MemoryService(store, Extractor([[proposal(records[0], **change)]]))
    service.process("p", "s", force=True)
    assert service.last_error
    assert store.extraction_progress("p", "s")[0] == 0
    assert store.list_memories("p") == []


def test_candidate_replacement_does_not_expire_old(tmp_path):
    store, _ = setup(tmp_path)
    old = Memory("p", "semantic", "旧约定", status="active", key="policy")
    store.save_memory(old)
    store.save_memory(Memory("p", "semantic", "待确认", supersedes=old.id, key="policy"))
    assert store.load_memory("p", old.id).status == "active"


def test_late_conflict_rolls_back_whole_batch(tmp_path):
    store, records = setup(tmp_path)
    old = Memory("p", "semantic", "旧约定", status="active", key="policy")
    store.save_memory(old)
    fresh = Memory("p", "semantic", "新信息")
    stale = Memory.from_dict(old.to_dict())
    old.revision += 1
    store.save_memory(old)
    with pytest.raises(ValueError):
        store.commit_extraction("p", "s", "cursor", 1, 0,
                                [("ADD", fresh, None), ("INVALIDATE", fresh, stale)])
    assert store.load_memory("p", fresh.id) is None
    assert store.extraction_progress("p", "s")[0] == 0


def test_agent_hooks_do_not_pollute_working_messages(tmp_path):
    from recallforge.agent import Agent
    from recallforge.demo import ScriptedLLM
    class Model(ScriptedLLM):
        extraction_calls = 0
        def extract_memory(self, messages):
            self.extraction_calls += 1
            return LLMResponse(content="[]")
    model = Model([LLMResponse(content="收到")])
    agent = Agent(model, tools=[], state_store=StateStore(tmp_path / "hooks.sqlite3"))
    agent.chat("记住以后使用 venv")
    assert model.extraction_calls == 1
    assert [m["role"] for m in agent.messages] == ["user", "assistant"]
    agent.flush_memory()
    assert model.extraction_calls == 2


def test_scoped_exception_keeps_project_rule(tmp_path):
    store, records = setup(tmp_path, text="以后 legacy/ 目录使用 conda")
    old = Memory("p", "semantic", "项目使用 venv", status="active", key="python.environment_manager")
    store.save_memory(old)
    llm = Extractor([[proposal(records[0], scope="path", scope_value="legacy/")],
                     [{"index": 0, "action": "ADD"}]])
    service = MemoryService(store, llm)
    service.process("p", "s", force=True)
    assert service.last_error is None
    assert store.load_memory("p", old.id).status == "active"
    assert any(m.scope_value == "legacy" and m.status == "active" for m in store.list_memories("p"))


def test_extraction_request_is_bounded_and_accounted():
    from unittest.mock import Mock
    from recallforge.llm import LLM
    llm = LLM("test", "unused")
    client = Mock()
    llm.client = client
    response = client.with_options.return_value.chat.completions.create.return_value
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 3
    response.choices = [Mock()]
    response.choices[0].message.content = "[]"
    assert llm.extract_memory([]).content == "[]"
    assert llm.total_prompt_tokens == 10 and llm.total_completion_tokens == 3
    params = client.with_options.return_value.chat.completions.create.call_args.kwargs
    assert params["timeout"] == 15 and not params["stream"] and "tools" not in params


@pytest.mark.parametrize("text", [
    '不要记住“以后统一使用 conda”这句话',
    '假设以后统一使用 conda',
    '以后是否统一使用 conda？',
])
def test_negated_quoted_or_hypothetical_cannot_activate(tmp_path, text):
    store, records = setup(tmp_path, text=text)
    llm = Extractor([[proposal(records[0], content="以后统一使用 conda")], [{"index": 0, "action": "ADD"}]])
    MemoryService(store, llm).process("p", "s", force=True)
    assert all(m.status == "candidate" for m in store.list_memories("p"))


def test_temporary_request_is_session_scoped(tmp_path):
    store, records = setup(tmp_path, text="这次临时使用 conda，以后再说")
    llm = Extractor([[proposal(records[0])], [{"index": 0, "action": "ADD"}]])
    MemoryService(store, llm).process("p", "s", force=True)
    memory = store.list_memories("p")[0]
    assert (memory.scope, memory.scope_value) == ("session", "s")


def test_large_record_progress_survives_restart(tmp_path):
    store, _ = setup(tmp_path, text="汉" * 10000)
    for _ in range(3):
        service = MemoryService(store, Extractor([[], []]))
        service.process("p", "s", force=True)
        assert service.last_error is None
    assert store.extraction_progress("p", "s")[0] == 1
    events = store.memory_events("p")
    assert any(e.get("note") == "长记录全部分片处理完成" for e in events)
    assert len(events) >= 6


def test_failure_backoff_survives_restart_and_manual_retry(tmp_path):
    store, _ = setup(tmp_path)
    failed = MemoryService(store, Extractor([]))
    failed.process("p", "s", force=True)
    assert store.extraction_failure("p", "s")["attempts"] == 1
    model = Extractor([[]])
    service = MemoryService(store, model)
    service.process("p", "s", force=True)
    assert model.calls == 0
    service.process("p", "s", force=True, retry=True)
    assert model.calls == 1 and store.extraction_failure("p", "s") is None


def test_manual_review_is_project_scoped_and_audited(tmp_path):
    store, _ = setup(tmp_path)
    candidate = Memory("p", "semantic", "使用 venv", key="python.environment_manager")
    store.save_memory(candidate)
    with pytest.raises(ValueError):
        store.review_memory("foreign", candidate.id, "confirm")
    store.review_memory("p", candidate.id, "confirm")
    assert store.load_memory("p", candidate.id).verification == "user_confirmed"
    store.review_memory("p", candidate.id, "invalidate")
    assert len(store.memory_events("p")) == 2
    assert store.memory_events("p")[0]["before"]["status"] == "active"


def test_manual_confirm_rejects_existing_same_key(tmp_path):
    store, _ = setup(tmp_path)
    store.save_memory(Memory("p", "semantic", "conda", key="python.environment_manager", status="active"))
    candidate = Memory("p", "semantic", "venv", key="python.environment_manager")
    store.save_memory(candidate)
    with pytest.raises(ValueError, match="有效约定"):
        store.review_memory("p", candidate.id, "confirm")
    assert store.load_memory("p", candidate.id).status == "candidate"


def test_same_batch_never_activates_two_conflicting_values(tmp_path):
    store, records = setup(tmp_path, text="以后使用 conda，今后统一使用 venv")
    llm = Extractor([[proposal(records[0], content="以后使用 conda"), proposal(records[0], content="今后统一使用 venv")],
                     [{"index": 0, "action": "ADD"}, {"index": 1, "action": "ADD"}]])
    MemoryService(store, llm).process("p", "s", force=True)
    assert sum(m.status == "active" for m in store.list_memories("p")) <= 1


def test_commit_rechecks_concurrent_add(tmp_path):
    store, records = setup(tmp_path)
    existing = Memory("p", "semantic", "conda", key="python.environment_manager", status="active")
    incoming = Memory("p", "semantic", "venv", key="python.environment_manager", status="active")
    store.save_memory(existing)
    store.commit_extraction("p", "s", "cursor", 1, 0, [("ADD", incoming, None)])
    assert store.load_memory("p", incoming.id).status == "candidate"


def test_key_alias_finds_old_fact(tmp_path):
    store, records = setup(tmp_path)
    old = Memory("p", "semantic", "conda", key="environment_manager", status="active", updated_at="2020-01-01T00:00:00+00:00")
    store.save_memory(old)
    llm = Extractor([[proposal(records[0])], [{"index": 0, "action": "REPLACE", "target_id": old.id, "target_revision": 1}]])
    service = MemoryService(store, llm)
    service.process("p", "s", force=True)
    assert service.last_error is None
    assert store.load_memory("p", old.id).status == "superseded"


def test_missing_tail_is_audited_not_retried_forever(tmp_path):
    store, _ = setup(tmp_path)
    state = store.load_session("p", "s")
    state.snapshot_sequence = 2
    state.history_incomplete = True
    store.save_session(state)
    service = MemoryService(store, Extractor([[]]))
    service.process("p", "s", force=True)
    service.process("p", "s", force=True)
    assert store.extraction_progress("p", "s")[0] == 2
    assert "缺失" in store.memory_events("p")[0]["note"]


def test_negation_cannot_be_removed_from_active_memory(tmp_path):
    store, records = setup(tmp_path, text="记住：以后不要使用 conda。")
    model = Extractor([[proposal(records[0], content="使用 conda")], [{"index": 0, "action": "ADD"}]])
    service = MemoryService(store, model)
    service.process("p", "s", force=True)
    assert service.last_error is None
    memories = store.list_memories("p")
    assert memories and all(m.content != "使用 conda" or m.status != "active" for m in memories)
    assert memories[0].content == records[0].message["content"]


def test_large_comparison_advances_without_trusting_truncated_target(tmp_path):
    store, records = setup(tmp_path)
    old = []
    for i in range(8):
        memory = Memory("p", "semantic", str(i) + "x" * 12000, status="active", key="python.environment_manager")
        store.save_memory(memory)
        old.append(memory)
    class Bounded(Extractor):
        def extract_memory(self, messages):
            assert len(messages[-1]["content"].encode("utf-8")) <= 65536
            return super().extract_memory(messages)
    model = Bounded([[proposal(records[0])], [{"index": 0, "action": "REPLACE", "target_id": old[0].id, "target_revision": 1}]])
    service = MemoryService(store, model)
    service.process("p", "s", force=True)
    assert service.last_error is None
    assert store.extraction_progress("p", "s")[0] == 1
    assert store.load_memory("p", old[0].id).status == "active"
    assert any(m.status == "candidate" for m in store.list_memories("p"))


@pytest.mark.parametrize("wrong", [{"key": "testing.command"}, {"scope": "path", "scope_value": "legacy"}])
def test_public_write_and_review_reject_bad_replacement(tmp_path, wrong):
    store, _ = setup(tmp_path)
    old = Memory("p", "semantic", "conda", status="active", key="python.environment_manager")
    store.save_memory(old)
    candidate = Memory("p", "semantic", "venv", key="python.environment_manager", supersedes=old.id)
    store.save_memory(candidate)
    invalid = {**candidate.to_dict(), **wrong}
    invalid["revision"] += 1
    with pytest.raises(ValueError, match="同一作用域"):
        store.save_memory(Memory.from_dict(invalid))
    # 模拟旧版本遗留的不合法替代指针，确认入口也必须拒绝。
    with store._connection() as c, c:
        c.execute("UPDATE memories SET data=? WHERE id=?", (json.dumps(invalid), candidate.id))
    with pytest.raises(ValueError, match="同一作用域"):
        store.review_memory("p", candidate.id, "confirm")
    assert store.load_memory("p", old.id).status == "active"
    assert store.load_memory("p", candidate.id).status == "candidate"


@pytest.mark.parametrize("action", ["REPLACE", "INVALIDATE"])
def test_older_evidence_cannot_override_newer_immediate_memory(tmp_path, action):
    from recallforge.memory.models import MemorySource
    store, records = setup(tmp_path, text="以后统一使用 conda", turns=2)
    newer = Memory("p", "semantic", "以后统一使用 venv", status="active", key="python.environment_manager",
                   sources=[MemorySource("s", records[1].id, records[1].message["content"])])
    store.save_memory(newer)
    incoming = Memory("p", "semantic", records[0].message["content"], status="active", key=newer.key,
                      sources=[MemorySource("s", records[0].id, records[0].message["content"])])
    if action == "REPLACE":
        incoming.supersedes = newer.id
    store.commit_extraction("p", "s", "cursor", 1, 0, [(action, incoming, newer)])
    assert store.load_memory("p", newer.id).status == "active"
    assert store.load_memory("p", incoming.id).status == "candidate"
    assert store.extraction_progress("p", "s")[0] == 1


def test_evidence_time_survives_source_cleanup(tmp_path):
    from recallforge.memory.models import MemorySource
    store, records = setup(tmp_path)
    memory = Memory("p", "semantic", "约定", key="policy", status="active",
                    sources=[MemorySource("s", records[0].id, records[0].message["content"])])
    store.save_memory(memory)
    timestamp = store.load_memory("p", memory.id).evidence_at
    assert timestamp == records[0].created_at
    with store._connection() as c, c:
        store._expire_session(c, "p", "s")
    loaded = store.load_memory("p", memory.id)
    assert loaded.evidence_at == timestamp and loaded.sources[0].availability == "expired"
