"""持久化容量策略；没有记忆开关，预算耗尽时明确报告保存失败。"""

from dataclasses import dataclass

from .config import project_env
from .messages import bounded_message, encoded


@dataclass
class RetentionPolicy:
    """  控制保存到磁盘的数据，主要考虑字节"""
    message_bytes: int = 32 * 1024
    snapshot_bytes: int = 512 * 1024    # 单次快照的总字节上限。
    session_bytes: int = 8 * 1024 * 1024    # 单个会话累计占用的字节上限。
    total_bytes: int = 200 * 1024 * 1024    # 整个项目持久化数据的总字节预算。
    history_days: int = 14

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if self.message_bytes < 128 or self.snapshot_bytes > self.session_bytes or self.session_bytes > self.total_bytes:
            raise ValueError("容量配置应满足：消息至少 128 字节，快照 ≤ 会话 ≤ 总预算")

    @classmethod
    def from_env(cls):
        return cls(**{name: int(project_env(name.upper(), default))
                      for name, default in cls().__dict__.items()})

    def snapshot(self, messages: list[dict]) -> tuple[list[dict], bool]:
        """ 限制各条消息正文。
            检查整个快照大小。
            超限时，从最旧轮次开始整轮移除。
            如果仅当前轮次就超限，则拒绝保存该快照。"""
        bounded = [bounded_message(message, self.message_bytes) for message in messages]
        truncated = bounded != messages
        # 只移除完整旧轮次；当前轮次过大时拒绝保存，不破坏工具调用配对。
        while len(encoded(bounded)) > self.snapshot_bytes:
            boundary = next((i for i, message in enumerate(bounded) if i and message["role"] == "user"), None)
            if boundary is None:
                raise ValueError("当前轮次超过快照容量，无法保存可恢复状态")
            bounded = bounded[boundary:]
            truncated = True
        return bounded, truncated
