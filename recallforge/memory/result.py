"""记忆处理的结构化结果；只依据提交结果描述成功。"""
from dataclasses import dataclass, field, asdict


@dataclass
class MemoryResult:
    status: str = "skipped"
    intent: str = "unknown"
    operations: list[dict] = field(default_factory=list)
    reason: str | None = None
    error: dict | None = None
    retry_after_seconds: int | None = None
    pending: dict | None = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def committed(cls, intent, operations):
        states = {op["after"]["status"] for op in operations if op.get("after")}
        status = "unchanged"
        if states:
            status = "candidate" if states == {"candidate"} else "partial" if "candidate" in states else "committed"
        return cls(status, intent, operations)
