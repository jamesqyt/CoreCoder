"""可跨会话复用的记忆及其证据的统一数据模型，不包含向量索引。"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import PurePosixPath
from uuid import uuid4


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def require_text(value, name: str, limit: int = 256):
    """ 统一检查非空字符串,并限制上限"""
    if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > limit:
        raise ValueError(f"{name} 必须是非空文本，且不超过 {limit} 字节")


def check_time(value: str):
    if not isinstance(value, str):
        raise ValueError("时间必须是 ISO 格式字符串")
    if datetime.fromisoformat(value).tzinfo is None:
        raise ValueError("时间必须包含时区")


@dataclass
class MemorySource:
    """ 记忆的证据来源"""
    session_id: str
    message_id: str
    excerpt: str    # 原文摘录
    availability: str = "available"     # 来源可用性状态

    def __post_init__(self):
        require_text(self.session_id, "会话 ID")
        require_text(self.message_id, "消息 ID")
        require_text(self.excerpt, "证据摘录", 2048)
        if self.availability not in {"available", "truncated", "expired"}:
            raise ValueError("来源状态无效")


@dataclass
class Memory:
    """ 
        可跨会话复用的信息。
        和SessionState的区别：memory是关系项目的，只要在这个项目中不同的对话都可以使用；
        SessionState是用来恢复上一轮的对话，可以继续交互下去
    """
    project_id: str     # 唯一身份和项目归属
    kind: str   # 所属记忆类型
    content: str
    id: str = field(default_factory=lambda: "memory_" + uuid4().hex)
    status: str = "candidate"
    verification: str = "unverified"
    sources: list[MemorySource] = field(default_factory=list)
    related_files: list[str] = field(default_factory=list)      # 关联的项目相对路径
    created_at: str = field(default_factory=now)
    updated_at: str = field(default_factory=now)    # 时间
    revision: int = 1       # 记忆的版本
    supersedes: str | None = None       # 被当前记忆替代的旧记忆 ID（被新记忆覆盖）
    expires_at: str | None = None       # 过期时间
    evidence_at: str | None = None  # 原始证据时间，清理原消息后仍可检查新旧顺序。
    scope: str = "project"
    scope_value: str | None = None
    topic: str | None = None
    key: str | None = None
    subject: str | None = None  # 旧记录保持未知，不自动推断主体。
    attribute: str | None = None
    cardinality: str = "single"

    def __post_init__(self):
        if self.cardinality not in {"single", "multiple"}:
            raise ValueError("事实取值类型无效")
        for value in (self.subject, self.attribute):
            if value is not None:
                require_text(value, "主体或属性", 96)
        require_text(self.id, "记忆 ID")
        if self.scope not in {"project", "path", "session"}:
            raise ValueError("记忆作用域无效")
        if self.scope == "project" and self.scope_value is not None:
            raise ValueError("项目作用域不需要额外目标")
        if self.scope != "project":
            require_text(self.scope_value, "作用域目标", 1024)
        if self.scope == "path":
            path = PurePosixPath(self.scope_value)
            if path.is_absolute() or ".." in path.parts or ":" in self.scope_value or "\\" in self.scope_value:
                raise ValueError("作用域必须使用项目相对路径")
            self.scope_value = path.as_posix()
        for value in (self.topic, self.key):
            if value is not None:
                require_text(value, "记忆主题或事实键")
        require_text(self.project_id, "项目 ID")
        require_text(self.content, "记忆正文", 16384)
        if self.kind not in {"semantic", "episodic", "procedural"}:
            raise ValueError("记忆类型无效")
        
        if self.status not in {"candidate", "active", "superseded", "invalid"}:
            raise ValueError("记忆状态无效")
        
        if self.verification not in {"unverified", "user_confirmed", "tool_supported"}:
            raise ValueError("验证状态无效")
        
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("修订号必须是正整数")
        
        if not isinstance(self.sources, list) or len(self.sources) > 20 or any(
            not isinstance(source, MemorySource) for source in self.sources
        ):
            raise ValueError("来源必须是至多 20 条证据记录")
        # 数据类可被修改，写入前重新校验嵌套证据，防止绕过大小限制。
        for source in self.sources:
            source.__post_init__()
        
        if not isinstance(self.related_files, list) or len(self.related_files) > 100:
            raise ValueError("关联文件列表无效")
        
        for path in self.related_files:
            require_text(path, "关联路径", 1024)
            if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts or "\\" in path or ":" in path:
                raise ValueError("关联文件必须使用项目相对路径")
            
        for value in (self.created_at, self.updated_at, self.expires_at, self.evidence_at):
            if value is not None:
                check_time(value)

        if self.supersedes is not None:
            require_text(self.supersedes, "旧记忆 ID")
            if self.supersedes == self.id:
                raise ValueError("记忆不能替代自身")

    def to_dict(self) -> dict:      
        """ 转化为字典"""
        self.__post_init__()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Memory":
        """ 字典转化为对象"""
        if not isinstance(data, dict):
            raise ValueError("记忆数据必须是字典")
        data = dict(data)
        data["sources"] = [MemorySource(**source) for source in data.get("sources", [])]
        return cls(**data)
