"""用户更正、失败补处理与真实注入回归；不访问远程服务。"""
import json
from recallforge.agent import Agent
from recallforge.llm import LLMResponse
from recallforge.messages import MessageRecord
from recallforge.session import SessionState
from recallforge.state_store import StateStore
from recallforge.memory.service import MemoryService

class Model:
    model = "fake"
    extra = {"max_tokens": 128}
    def __init__(self):
        self.requests = []
    def extract_memory(self, messages):
        data = json.loads(messages[1]["content"])
        if "records" in data:
            items = []
            for r in data["records"]:
                if "项目" in r["content"] and ("qin" in r["content"] or "zlh" in r["content"]):
                    items.append({"kind":"semantic", "content":r["content"], "scope":"project", "scope_value":None,
                        "key":"project.user", "sources":[{"message_id":r["id"], "excerpt":r["content"]}]})
        else:
            items = [{"index":i, "action":"REPLACE" if data["existing"] else "ADD",
                "target_id":data["existing"][0]["id"] if data["existing"] else None,
                "target_revision":data["existing"][0]["revision"] if data["existing"] else None}
                for i,_ in enumerate(data["candidates"])]
        return LLMResponse(content=json.dumps(items))
    def chat(self, messages, **kwargs):
        self.requests.append(messages)
        return LLMResponse(content="测试回答")

def test_qin_correction_then_new_agent_injects_zlh(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    first = Agent(Model(), tools=[], state_store=store)
    first.chat("记住项目的用户是qin")
    first.chat("更正一下，项目用户变为zlh")
    memories = store.list_memories(first.project_id)
    assert [(m.content,m.status) for m in memories if m.status == "active"] == [("更正一下，项目用户变为zlh","active")]
    assert any(m.status == "superseded" for m in memories)
    assert "生效" in first._memory_feedback
    second = Agent(Model(), tools=[], state_store=store)
    second.chat("项目的用户是谁")
    injected = second.memory.recall_status.get("injected", [])
    assert injected
    assert any("zlh" in m.get("content", "") for m in second.llm.requests[-1] if m["role"] == "user")
    assert all("qin" not in (m.get("content") or "") for m in second.messages)

def test_restart_replays_pending_corrections_in_order(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    agent = Agent(Model(), tools=[], state_store=store)
    state = SessionState("old", agent.project_id, "fake", snapshot_sequence=2)
    records = [MessageRecord.create({"role":"user","content":text},"old",str(i),i,32768)
        for i,text in enumerate(["记住项目的用户是qin","更正一下，项目用户变为zlh"],1)]
    records[1].created_at = records[0].created_at
    store.save_session(state,records)
    agent.chat("项目的用户是谁")
    assert store.extraction_progress(agent.project_id,"old")[0] == 2
    active = [m for m in store.list_memories(agent.project_id) if m.status == "active"]
    assert len(active)==1 and "zlh" in active[0].content
    assert agent.memory.recall_status["injected"] == [active[0].id]

def test_failure_feedback_and_retry_backoff(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    class Broken(Model):
        def extract_memory(self,messages):
            raise TimeoutError("offline")
    agent=Agent(Broken(),tools=[],state_store=store)
    agent.chat("记住项目的用户是qin")
    assert not store.list_memories(agent.project_id)
    assert "未完成" in agent._memory_feedback
    assert not agent.llm.requests  # 失败后不再让主模型用工具冒充保存成功
    fresh=MemoryService(store,Model())
    fresh.recover_pending(agent.project_id,"new")
    assert not store.list_memories(agent.project_id)  # 冷却期间不密集重试


def test_production_extraction_disables_dashscope_thinking(monkeypatch):
    from unittest.mock import Mock
    from recallforge.llm import LLM
    llm = LLM("qwen", "unused")
    client = Mock()
    client.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1/"
    response = client.with_options.return_value.chat.completions.create.return_value
    response.usage.prompt_tokens = 1
    response.usage.completion_tokens = 1
    response.choices = [Mock()]
    response.choices[0].message.content = "[]"
    llm.client = client
    llm.extract_memory([])
    params = client.with_options.return_value.chat.completions.create.call_args.kwargs
    assert params["timeout"] == 60
    assert params["extra_body"] == {"enable_thinking": False}
    assert not llm.extra  # 不修改普通聊天的请求设置


def test_model_session_id_cannot_redirect_project_fact(tmp_path):
    class WrongScope(Model):
        def extract_memory(self, messages):
            response = super().extract_memory(messages)
            data = json.loads(messages[1]["content"])
            if "records" in data:
                items = json.loads(response.content)
                for item in items:
                    item.update(scope="session", scope_value="invented-other-session")
                response.content = json.dumps(items)
            return response
        def chat(self, *args, **kwargs):
            raise AssertionError("纯记忆声明不得进入通用模型和工具循环")
    store = StateStore(tmp_path / "state.sqlite3")
    agent = Agent(WrongScope(), tools=[], state_store=store)
    agent.chat("记住项目的用户是qin")
    agent.chat("更正一下，项目用户变为zlh")
    active = [m for m in store.list_memories(agent.project_id) if m.status == "active"]
    assert len(active) == 1
    assert active[0].scope == "project" and active[0].scope_value is None
    assert active[0].content == "更正一下，项目用户变为zlh"
    assert active[0].sources[0].excerpt == active[0].content
    restarted = Agent(Model(), tools=[], state_store=store)
    restarted.chat("项目的用户是谁")
    assert restarted.memory.recall_status["injected"] == [active[0].id]


def test_memory_route_preserves_mixed_tasks():
    from recallforge.memory.extraction import memory_only
    assert memory_only("记住项目用户是qin")
    assert not memory_only("记住项目用户是qin，同时修改配置文件")
    assert not memory_only("请记住这个示例，例如用户是qin")
    assert not memory_only("更正一下，这个函数需要修复")


def test_temporary_scope_is_bound_by_program(tmp_path):
    class SessionModel(Model):
        def extract_memory(self, messages):
            response = super().extract_memory(messages)
            if "records" in json.loads(messages[1]["content"]):
                items = json.loads(response.content)
                for item in items:
                    item.update(scope="session", scope_value=None)
                response.content = json.dumps(items)
            return response
    store = StateStore(tmp_path / "state.sqlite3")
    agent = Agent(SessionModel(), tools=[], state_store=store)
    tokens = []
    reply = agent.chat("记住本次项目用户是qin", on_token=tokens.append)
    memory = store.list_memories(agent.project_id)[0]
    assert memory.scope == "session" and memory.scope_value == agent.session_id
    assert "生效" in reply and "".join(tokens) == reply
    restarted = Agent(Model(), tools=[], state_store=store)
    restarted.chat("项目的用户是谁")
    assert not restarted.memory.recall_status["injected"]
