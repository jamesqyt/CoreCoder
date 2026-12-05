"""绑定当前会话的记忆工具；不注册共享的全局实例。"""
import json
from typing import ClassVar

from .base import Tool
from ..memory.errors import MemoryValidationError
from ..memory.result import MemoryResult


class MemorySearchTool(Tool):
    name = "memory_search"
    description = "从数据库中检索当前项目的有效记忆；没有结果时不能编造。"
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "要查询的事实或问题"},
            "paths": {"type": "array", "items": {"type": "string"}, "description": "可选的项目相对路径"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        "required": ["query"], "additionalProperties": False,
    }

    def __init__(self, service, project, session):
        self.service, self.project, self.session = service, project, session

    def execute(self, query: str, paths: list[str] | None = None, top_k: int = 5) -> str:
        return json.dumps(self.service.search(self.project, 
                                              self.session, 
                                              query,
                                              paths=() if paths is None else paths, top_k=top_k), 
                                              ensure_ascii=False)


class MemoryUpdateTool(Tool):
    name = "memory_update"
    description = ("根据本轮用户原文完整提取并维护记忆，包括新增、更正和撤销。"
                   "不接收模型编造的事实。只有提交结果能证明保存成功；historical 回执不代表当前状态。")
    parameters: ClassVar[dict] = {"type": "object", 
                                  "properties": {"pending_id": {"type": "string", "description": "继续或取消待澄清请求时，使用程序返回的请求编号"}}, 
                                  "additionalProperties": False}

    def __init__(self, service, project, session, sequence):
        # 每轮由 Agent 绑定来源序号，不允许模型指定其他消息或会话。
        self.service, self.project, self.session = service, project, session
        self.sequence = sequence

    def execute(self, pending_id: str | None = None) -> str:
        try:
            result = self.service.update(self.project, self.session, self.sequence, pending_id)
        except MemoryValidationError as exc:
            result = MemoryResult("failed", reason=str(exc),
                                  error={"stage": "validation", "code": exc.code, "attempted": False}).to_dict()
        return json.dumps(result, ensure_ascii=False)
