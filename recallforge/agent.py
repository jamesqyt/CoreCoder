"""Core agent loop.

This is the heart of RecallForge.  The pattern is simple:

    user message -> LLM (with tools) -> tool calls? -> execute -> loop
                                      -> text reply? -> return to user
负责控制流程：决定什么时候问模型、什么时候执行工具、什么时候结束
It keeps looping until the LLM responds with plain text (no tool calls),
which means it's done working and ready to report back.
"""

import concurrent.futures
import inspect
import copy
import logging
import sqlite3
from uuid import uuid4

from .context import ContextManager, estimate_tokens
from .llm import LLM
from .session import SessionState, _new_session_id, get_state_store, save_state
from .memory.models import now
from .memory.service import MemoryService
from .memory.diagnostics import span, measured
from .memory.access import deny_tool
from .messages import MessageRecord, repair_pending
from .state_store import StorageFullError
from .storage import project_id, project_root, data_dir
from .permissions import Permission
from .prompt import MEMORY_RULES, PLAN_MODE_PROMPT, system_prompt
from .tools import ALL_TOOLS
from .tools.agent import AgentTool
from .tools.base import Tool
from .tools.todo import TodoWriteTool
from .tools.memory import MemorySearchTool, MemoryUpdateTool


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        max_context_tokens: int = 128_000,
        max_rounds: int = 50,
        permission=None,
        hooks=None,
        state_store=None,
        parent_session_id: str | None = None,
    ):
        self.llm = llm
        self.project_root = project_root()
        self.project_id = project_id(self.project_root)
        self.session_id = _new_session_id()
        self.state_store = state_store if state_store is not None else get_state_store()
        self.memory = MemoryService(self.state_store, llm)
        self.parent_session_id = parent_session_id
        self._sequence = 0
        self._turn_id = "turn_" + uuid4().hex
        self._created_at = now()
        self.turn_status = "finished"
        self.pinned = False
        self.history_incomplete = False
        self.snapshot_truncated = False
        self.storage_error: str | None = None
        # 默认工具模板不能共享会话状态，否则恢复待办会污染其他 Agent。
        self.tools = list(tools) if tools is not None else [copy.copy(tool) for tool in ALL_TOOLS]
        if tools is None:
            for tool in self.tools:
                if isinstance(tool, TodoWriteTool):
                    tool._tasks = []
        self.permission = permission    # 用于权限控制
        self.hooks = hooks      # 生命周期的钩子
        self.messages: list[dict] = []      # 可以看作是实际的上下文，是整个对话历史
        self.context = ContextManager(max_tokens=max_context_tokens)    # 一个 ContextManager 实例，专门负责上下文压缩
        self.max_rounds = max_rounds
        self.plan_mode = False  # toggled by /plan; while on, mutating tools are refused

        # wire up sub-agent capability
        for t in self.tools:
            """ 遍历所有工具，若是一个agent，那就把它的父亲设置为该实例"""
            if isinstance(t, AgentTool):
                t._parent_agent = self

        self._todo = next((t for t in self.tools if isinstance(t, TodoWriteTool)), None)    # 待办事项工具提取
        self._bind_memory_tools()

    def _full_messages(self) -> list[dict]:
        """ 把工具模式、代办工具等信息都加入到提示词（message）中"""
        system = self._system + "\n\n" + MEMORY_RULES
        system += "\n当前项目长期记忆可用性：" + self.memory.availability(self.project_id, self.session_id)
        # re-injected every round, like the task list below, so a toggle made
        # between turns takes effect on the very next request
        if self.plan_mode:
            system += "\n\n" + PLAN_MODE_PROMPT
        # the task list is re-injected every round, so the model always sees the
        # current state rather than a stale copy buried in old tool results
        if self._todo is not None:
            rendered = self._todo.render()
            if rendered:
                system += "\n\n# Current task list\n" + rendered
        system_message = {"role": "system", "content": system}
        budget = self.context.history_budget(system_message, self._tool_schemas(), self.llm)
        if budget < 0:
            raise ValueError("系统提示、工具定义和输出预留已超出上下文预算，请调整模型配置")
        if self.context.maybe_compress(self.messages, self.llm,
                                       reserved_tokens=self.context.max_tokens - budget, protect_current=True):
            self.save()
        remaining = budget - estimate_tokens(self.messages)
        if remaining < 0:
            raise ValueError("当前任务和工具结果仍超出上下文预算，请缩小任务或增加上下文窗口")
        # 记忆由工具结果进入对话，不再自动插入重复参考块。
        pending = self.memory.pending_message(self.project_id, self.session_id, remaining)
        return [system_message] + ([pending] if pending else []) + copy.deepcopy(self.messages)

    def _bind_memory_tools(self, sequence=0):
        """每轮绑定真实用户来源；恢复、重置和子代理均不复用旧实例。"""
        self.tools = [t for t in self.tools if t.name not in {"memory_search", "memory_update"}]
        self.tools.append(MemorySearchTool(self.memory, self.project_id, self.session_id))
        if self.parent_session_id is None:
            self.tools.append(MemoryUpdateTool(self.memory, self.project_id, self.session_id, sequence))
        self._tool_by_name = {t.name: t for t in self.tools}
        self._system = system_prompt(self.tools)

    def _tool_schemas(self) -> list[dict]:
        """ 转化为openai的工具格式"""
        return [t.schema() for t in self.tools]

    def _state(self) -> SessionState:
        """ 把当前 Agent 状态打包为 SessionState"""
        return SessionState(
            session_id=self.session_id,
            project_id=self.project_id,
            model=getattr(self.llm, "model", "unknown"),
            working_messages=copy.deepcopy(self.messages),
            todo_tasks=copy.deepcopy(self._todo._tasks) if self._todo else [],
            plan_mode=self.plan_mode,
            snapshot_sequence=self._sequence,
            turn_status=self.turn_status,
            parent_session_id=self.parent_session_id,
            created_at=self._created_at, updated_at=now(),
            pinned=self.pinned,
            snapshot_truncated=self.snapshot_truncated,
            history_incomplete=self.history_incomplete,
        )

    def _storage_failed(self, exc):
        """ 明确报告保存失败，标记历史不完整"""
        self.history_incomplete = True
        error = f"会话保存失败：{exc}。当前对话继续，但部分历史可能无法恢复。"
        if error != self.storage_error:
            logging.getLogger(__name__).warning(error)
        self.storage_error = error

    def save(self) -> bool:
        """保存最新快照；失败必须可见，不能误报成功。"""
        try:
            saved = save_state(self._state(), store=self.state_store)
            self.snapshot_truncated = saved.snapshot_truncated
            self.storage_error = None
            return True
        except (OSError, sqlite3.Error, ValueError, StorageFullError) as exc:
            self._storage_failed(exc)
            return False

    def _record_message(self, message: dict, origin: str = "interaction"):
        """ 记录新交互并保存快照"""
        self.messages.append(copy.deepcopy(message))
        self._sequence += 1
        try:
            record = MessageRecord.create(message, self.session_id, self._turn_id, self._sequence,
                                          self.state_store.policy.message_bytes, origin)
            saved = save_state(self._state(), [record], store=self.state_store)
            self.snapshot_truncated = saved.snapshot_truncated
            self.storage_error = None
        except (OSError, sqlite3.Error, ValueError, StorageFullError) as exc:
            self._storage_failed(exc)

    def restore(self, state: SessionState):
        """恢复本地状态，不恢复权限，也不重放执行结果未知的工具。"""
        if state.project_id != self.project_id:
            raise ValueError("不能恢复其他项目的会话")
        state = SessionState(**state.to_dict())
        self.memory.clear_recall()
        self.session_id = state.session_id
        self.messages = copy.deepcopy(state.working_messages)
        self._sequence = state.snapshot_sequence
        self._created_at = state.created_at
        self.parent_session_id = state.parent_session_id
        self.plan_mode = state.plan_mode
        self.pinned = state.pinned
        self.history_incomplete = state.history_incomplete
        self.snapshot_truncated = state.snapshot_truncated
        self.turn_status = "interrupted" if state.turn_status == "running" else state.turn_status
        if self._todo:
            self._todo.execute(copy.deepcopy(state.todo_tasks))
        self._repair_history()
        if self.snapshot_truncated or self.history_incomplete:
            logging.getLogger(__name__).warning("恢复的会话包含截断或不完整历史。")
        self.save()
        self._bind_memory_tools()
        if not self.plan_mode and self.parent_session_id is None:
            self.memory.process(self.project_id, self.session_id, force=True)

    def _repair_history(self):
        """ 修补未知工具结果并记录恢复来源"""
        original = {id(message) for message in self.messages}
        if not repair_pending(self.messages):
            return
        self.history_incomplete = True
        logging.getLogger(__name__).warning("会话中有执行结果未知的工具，已补占位；请检查实际状态。")
        records = []
        try:
            for message in self.messages:
                if id(message) not in original:
                    self._sequence += 1
                    records.append(MessageRecord.create(message, self.session_id, self._turn_id, self._sequence,
                                                        self.state_store.policy.message_bytes, "recovery"))
            save_state(self._state(), records, store=self.state_store)
        except (OSError, sqlite3.Error, ValueError, StorageFullError) as exc:
            self._storage_failed(exc)

    def chat(self, user_input: str, on_token=None, on_tool=None, on_reasoning=None) -> str:
        with self.memory.diagnostics.trace(self.project_id, self.session_id, "chat"):
            with span("chat"):
                self.memory.clear_recall()
                self._turn_id = "turn_" + uuid4().hex
                self.turn_status = "running"
                try:
                    result = self._chat(user_input, on_token, on_tool, on_reasoning)
                    if self.turn_status == "running":
                        self.turn_status = "finished"
                    return result
                except KeyboardInterrupt:
                    self.turn_status = "interrupted"
                    raise
                except Exception:
                    self.turn_status = "failed"
                    self._repair_history()
                    raise
                finally:
                    if self.save() and not self.plan_mode and self.parent_session_id is None:
                        self.memory.process(self.project_id, self.session_id)

    def _chat(self, user_input: str, on_token=None, on_tool=None, on_reasoning=None) -> str:
        """Process one user message. May involve multiple LLM/tool rounds."""
        try:
            if not self.plan_mode and self.parent_session_id is None:
                self.memory.recover_pending(self.project_id, self.session_id)
        except Exception as exc:
            logging.getLogger(__name__).warning("旧会话补处理失败：%s", type(exc).__name__)
        self._record_message({"role": "user", "content": user_input})
        # 不再先做意图分类；模型结合完整对话选择普通工具、记忆工具或直接回答。
        self._bind_memory_tools(self._sequence)

        for _ in range(self.max_rounds):
            with span("answer"):
                resp = self.llm.chat(
                    messages=self._full_messages(),
                    tools=self._tool_schemas(),
                    on_token=on_token,
                    on_reasoning=on_reasoning,
                )

            # no tool calls -> LLM is done, return text
            if not resp.tool_calls:
                self._record_message(resp.message)  # 完整的 assistant 消息
                return resp.content     # 模型最终生成的文本回复

            # tool calls -> execute (parallel when multiple, like Claude Code's
            # StreamingToolExecutor which runs independent tools concurrently)
            self._record_message(resp.message)

            try:
                if len(resp.tool_calls) == 1 or any(
                        tc.name in {"memory_search", "memory_update"} for tc in resp.tool_calls):
                    # 含记忆操作的批次按返回顺序执行，避免共享召回状态或更新目标竞争。
                    for tc in resp.tool_calls:
                        if on_tool:
                            on_tool(tc.name, tc.arguments)
                        result = self._pre_hooks(tc) or self._permit(tc)
                        if result is not None and tc.name == "memory_update":
                            # 拒绝结果也要阻止之后的自动提取，但不能冒充保存成功。
                            try:
                                self.memory.skip_update(self.project_id, self.session_id,
                                                        self._tool_by_name[tc.name].sequence)
                            except Exception as exc:
                                logging.getLogger(__name__).warning("记忆拒绝记录未保存：%s", type(exc).__name__)
                        if result is None:
                            result = self._exec_tool(tc)
                            self._post_hooks(tc, result)
                        self._record_message({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        })
                else:
                    # parallel execution for multiple tool calls
                    results = self._exec_tools_parallel(resp.tool_calls, on_tool)
                    for tc, result in zip(resp.tool_calls, results):
                        self._record_message({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        })
            except KeyboardInterrupt:   #用户中断
                # Ctrl+C mid-execution would leave the assistant tool_calls
                # message without replies, poisoning the next request; backfill
                self._answer_pending_tool_calls(resp.tool_calls)
                raise

            # 下一次组装请求时统一计算预算、压缩历史并重新校验记忆。
            self.save()

        self.turn_status = "round_limit"
        return "(reached maximum tool-call rounds)"

    def _tool_denial(self, tc):
        return deny_tool(self.tools, tc.name, tc.arguments,
                         self.state_store.path, data_dir())

    def _pre_hooks(self, tc) -> str | None:
        """PreToolUse hooks, fired before consent. A string return blocks the
        call and becomes the tool result the model sees; None lets it through."""
        denial = self._tool_denial(tc)
        if denial:
            return denial
        if self.hooks is None:
            return None
        return self.hooks.run_pre(tc.name, tc.arguments)

    def _post_hooks(self, tc, result: str):
        """PostToolUse hooks observe a finished call; they can never block."""
        if self.hooks is not None:
            self.hooks.run_post(tc.name, tc.arguments, result)

    def _permit(self, tc) -> str | None:
        """ 检查计划模式，同时判断工具是不是只读的。 Consent check for one call. None means go ahead; a string is the
        refusal, returned as the tool result instead of executing."""
        # plan mode outranks consent, even --yes: while it's on nothing mutates
        if self.plan_mode and tc.name not in Permission.READ_ONLY:
            return (
                "Plan mode is on, so this call was refused: plan mode is "
                "read-only. Do not retry it. Keep investigating with the "
                "read-only tools, then present the plan and stop. The user can "
                'approve it by typing "approve", or exit plan mode with /plan.'
            )
        if self.permission is None:
            return None
        return self.permission.check(tc.name, tc.arguments)

    @measured("tools")
    def _exec_tool(self, tc) -> str:
        """Execute a single tool call, returning the result string."""
        denial = self._tool_denial(tc)
        if denial:
            return denial
        tool = self._tool_by_name.get(tc.name)
        if tool is None:
            return f"Error: unknown tool '{tc.name}'"
        # validate arguments first so a TypeError raised *inside* the tool isn't
        # mislabelled as a bad-arguments error from the caller
        try:
            inspect.signature(tool.execute).bind(**tc.arguments)    # 是传递参数有问题
        except TypeError as e:
            return f"Error: bad arguments for {tc.name}: {e}"
        # a tool that blows up gets reported back as text, never kills the loop
        try:
            return tool.execute(**tc.arguments)     # 还是工具内部有问题
        except Exception as e:  # noqa: BLE001
            return f"Error executing {tc.name}: {e}"

    @measured("tools")
    def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
        """Run multiple tool calls concurrently using threads.

        This is inspired by Claude Code's StreamingToolExecutor which starts
        executing tools while the model is still generating.  We simplify to:
        when the model returns N tool calls at once, run them in parallel.
        """
        from .tools.bash import get_tracked_cwd, set_tracked_cwd

        for tc in tool_calls:
            if on_tool:
                on_tool(tc.name, tc.arguments)

        # hooks and consent are settled up front on this thread: prompting
        # from pool workers would interleave several prompts on one terminal
        results = [self._pre_hooks(tc) or self._permit(tc) for tc in tool_calls]
        # the tracked cwd is thread-local, so pool workers would otherwise
        # start from the launch directory: hand the session cwd in, and merge
        # any cd back in call order so the batch behaves like a sequence
        session_cwd = get_tracked_cwd()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            def run(i, tc, base_cwd):
                is_bash = tc.name == "bash"
                if is_bash and base_cwd is not None:
                    set_tracked_cwd(base_cwd)
                out = self._exec_tool(tc)
                if not is_bash:
                    return i, out, None
                cwd_after = get_tracked_cwd()
                # only a worker that actually moved the dir reports back; a
                # sibling that merely inherited the base must not revert a cd
                return i, out, cwd_after if cwd_after != base_cwd else None

            futures = {
                i: pool.submit(run, i, tc, session_cwd)
                for i, tc in enumerate(tool_calls)
                if results[i] is None
            }
            for i, future in futures.items():
                i, results[i], worker_cwd = future.result()
                if worker_cwd is not None:
                    session_cwd = worker_cwd
                    set_tracked_cwd(worker_cwd)
        for i in futures:
            self._post_hooks(tool_calls[i], results[i])
        return results

    def _answer_pending_tool_calls(self, tool_calls):
        """Backfill a tool reply for every call that didn't get one.
        给没拿到回复的工具调用补一条 [interrupted] 占位回复，让消息历史重新合法
        OpenAI-compatible APIs reject a request where an assistant message has
        tool_calls without a matching tool reply for each id, so this keeps the
        history valid when execution is interrupted partway through.
        """
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
        for tc in tool_calls:
            if tc.id not in answered:
                self._record_message({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": "[interrupted]",
                }, origin="recovery")

    def flush_memory(self):
        """正常退出或重置时只补处理一个有界批次，不阻塞无限积压。"""
        if self.messages and not self.plan_mode and self.parent_session_id is None and self.save():
            self.memory.process(self.project_id, self.session_id, force=True)

    def reset(self):
        """Clear conversation history."""
        if self.messages:
            self.save()
            self.flush_memory()
        self.messages.clear()
        self.memory.clear_recall()
        self.session_id = _new_session_id()  # 重置对话后开始新的会话身份。
        self._sequence = 0
        self._created_at = now()
        self.turn_status = "finished"
        self.history_incomplete = self.snapshot_truncated = self.pinned = False
        self.storage_error = None
        self._bind_memory_tools()
        # a user-visible reset must not leak the dead conversation's checklist
        # into the next system prompt
        todo = self._tool_by_name.get("todo_write")
        if isinstance(todo, TodoWriteTool):
            todo._tasks = []
