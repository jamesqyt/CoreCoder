"""会话快照与恢复入口；使用 SQLite 保存状态，兼容旧 JSON 会话。"""

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .storage import data_dir, project_id
from .memory.models import check_time, now, require_text
from .messages import validate_message

STATE_FILE = data_dir() / "state.sqlite3"


@dataclass
class SessionState:
    """ 当前会话快照；权限授予不属于可恢复状态; （退出后怎么继续这个对话）"""
    session_id: str
    project_id: str     # 确认恢复的是哪个项目、哪个会话
    model: str      # 保存使用的模型名称
    working_messages: list[dict] = field(default_factory=list)      # 恢复模型工作上下文
    todo_tasks: list[dict] = field(default_factory=list)    # 恢复待办列表
    plan_mode: bool = False
    snapshot_sequence: int = 0      #标记快照进度
    turn_status: str = "finished"   #  区分运行、完成、中断、失败、达到轮数限制
    parent_session_id: str | None = None    # 关联子 Agent 与父会话
    created_at: str = field(default_factory=now)
    updated_at: str = field(default_factory=now)
    pinned: bool = False    # 是否禁止自动清理
    snapshot_truncated: bool = False    # 快照是否被裁剪
    history_incomplete: bool = False    # 是否出现未完整保存的历史
    schema_version: int = 1         # 数据结构版本

    def __post_init__(self):
        require_text(self.session_id, "会话 ID")
        require_text(self.project_id, "项目 ID")
        require_text(self.model, "模型名称")
        if self.schema_version != 1:
            raise ValueError("不支持的会话版本")

        if type(self.snapshot_sequence) is not int or self.snapshot_sequence < 0:
            raise ValueError("快照序号无效")

        if self.turn_status not in {"running", "finished", "interrupted", "failed", "round_limit"}:
            raise ValueError("轮次状态无效")

        for value in (self.plan_mode, self.pinned, self.snapshot_truncated, self.history_incomplete):
            if type(value) is not bool:
                raise ValueError("会话标记必须是布尔值")

        if not isinstance(self.working_messages, list) or not isinstance(self.todo_tasks, list):
            raise ValueError("会话消息与待办必须是列表")

        for message in self.working_messages:
            validate_message(message)

        for task in self.todo_tasks:
            if not isinstance(task, dict):
                raise ValueError("待办记录必须是对象")
            require_text(task.get("content"), "待办内容", 4096)
            if task.get("status") not in {"pending", "in_progress", "done"}:
                raise ValueError("待办状态无效")

        for value in (self.created_at, self.updated_at):
            check_time(value)

        if self.parent_session_id is not None:
            require_text(self.parent_session_id, "父会话 ID")

    def to_dict(self):
        self.__post_init__()
        return asdict(self)


def get_state_store():
    """	获取 SQLite 存储对象"""
    from .state_store import StateStore
    return StateStore(STATE_FILE)


def save_state(state: SessionState, records=(), *, store=None) -> SessionState:
    """统一保存完整快照和新增记录；允许 Agent 注入自己的存储对象。"""
    return (store if store is not None else get_state_store()).save_session(state, records)


def load_state(session_id: str, project: str | None = None) -> SessionState | None:
    """	新的完整会话恢复入口;优先读取 SQLite；旧文件只在明确恢复时导入，不删除原文件。"""
    store = get_state_store()
    project = project or project_id()
    sid = _normalize_session_id(session_id)
    state = store.load_session(project, sid)
    if state is not None:
        return state
    legacy = _load_legacy_session(sid, project)
    if legacy is None:
        return None
    from .messages import MessageRecord, repair_pending
    messages, model = legacy
    state = SessionState(sid, project, model, history_incomplete=True)
    # 导入采用一次事务，重复恢复读取已有会话，不重复生成记录。
    records = []
    turn = 0
    for i, message in enumerate(messages, 1):
        if message.get("role") == "user":
            turn += 1
        records.append(MessageRecord.create(message, sid, f"legacy_{sid}_{turn}", i,
                                            store.policy.message_bytes, "legacy_import"))
    state.working_messages = [record.message for record in records]
    repair_pending(state.working_messages)
    state.snapshot_sequence = len(records)
    save_state(state, records, store=store)
    return store.load_session(project, sid)

SESSIONS_DIR = data_dir() / "sessions"
_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9._-]+")   # 防止不合规的文件名导致路径穿透
_MAX_SESSION_ID_LEN = 100  # keep filenames comfortably under the OS limit


def _normalize_session_id(session_id: str | None) -> str:
    """ 正则文件名"""
    if not session_id:
        return _new_session_id()

    name = session_id.strip().replace("\\", "/").split("/")[-1]
    name = _SAFE_SESSION_RE.sub("-", name).strip(".-_")
    if len(name) > _MAX_SESSION_ID_LEN:
        name = name[:_MAX_SESSION_ID_LEN].strip(".-_")
    return name or _new_session_id()


def _new_session_id() -> str:
    """ session文件名"""
    return f"session_{time.strftime('%m%d_%H%M')}_{uuid.uuid4().hex}"


def _session_path(session_id: str) -> Path:
    """ 限定严格的文件路径"""
    path = (SESSIONS_DIR / f"{_normalize_session_id(session_id)}.json").resolve()
    root = SESSIONS_DIR.resolve()
    if root != path.parent:
        raise ValueError("Invalid session id")
    return path


def save_session(messages: list[dict], model: str, session_id: str | None = None, project: str | None = None) -> str:
    """旧 JSON 导出兼容接口；新业务统一使用 save_state。"""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    session_id = _normalize_session_id(session_id)
    path = _session_path(session_id)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("project_id") not in (None, project or project_id()):
            raise ValueError("不能覆盖其他项目的会话")

    data = {
        "id": session_id,
        "project_id": project or project_id(),
        "model": model,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "messages": messages,
    }

    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    # 旧调用方可能在导入后继续覆盖保存，不能让读取优先返回过时的 SQLite 快照。
    state = get_state_store().load_session(data["project_id"], session_id)
    if state is not None:
        state.working_messages = messages
        state.model = model
        state.updated_at = now()
        state.history_incomplete = True  # 旧接口仅提供快照，不能还原新增交互过程。
        save_state(state)
    return session_id


def load_session(session_id: str, project: str | None = None) -> tuple[list[dict], str] | None:
    """旧返回格式的适配器，读取和旧数据导入统一经过 load_state。"""
    state = load_state(session_id, project)
    return (state.working_messages, state.model) if state is not None else None


def _load_legacy_session(session_id: str, project: str):
    """只读取旧 JSON；新业务不需要识别底层文件格式。"""
    path = _session_path(session_id)
    if not path.exists():
        return None

    try:
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("旧会话超过 8 MiB，请先拆分后导入")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        # 兼容旧会话；有项目身份的新会话不能跨项目恢复。
        if data.get("project_id") not in (None, project or project_id()):
            return None
        return data["messages"], data["model"]
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, OSError):
        # a corrupt or truncated session file shouldn't crash resume
        return None


def list_sessions() -> list[dict]:
    """List available sessions, newest first."""
    current = get_state_store().list_sessions(project_id())
    modern = [{
        "id": state["session_id"],
        "model": state["model"],
        "saved_at": state["updated_at"],
        "preview": next((m.get("content", "")[:80] for m in state["working_messages"]
                                if m["role"] == "user" and m.get("content")), "")} for state in current]

    if not SESSIONS_DIR.exists():
        return modern

    sessions = []
    for f in sorted(SESSIONS_DIR.glob("*.json"), reverse=True):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if data.get("project_id") not in (None, project_id()):
                continue
            # grab first user message as preview
            preview = ""
            for m in data.get("messages", []):
                if m.get("role") == "user" and m.get("content"):
                    preview = m["content"][:80]
                    break
            sessions.append({
                "id": data.get("id", f.stem),
                "model": data.get("model", "?"),
                "saved_at": data.get("saved_at", "?"),
                "preview": preview,
            })
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
            continue

    seen = {item["id"] for item in modern}
    combined = modern + [item for item in sessions if item["id"] not in seen]
    return sorted(combined, key=lambda item: item["saved_at"], reverse=True)[:20]
