""" 消息证据与模型上下文分离；截断正文时保留工具协议结构。"""

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from uuid import uuid4

from .memory.models import check_time, now, require_text


def encoded(data) -> bytes:
    """ 严格 JSON 字节序列化"""
    return json.dumps(
        data, 
        ensure_ascii=False, 
        separators=(",", ":"), 
        allow_nan=False
    ).encode("utf-8")


def clip(text: str, limit: int) -> str:
    """ 做“头尾保留式”截断"""
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    marker = "\n[内容已截断]\n".encode("utf-8")
    budget = max(0, limit - len(marker))
    head = budget * 3 // 4
    tail = budget - head
    return raw[:head].decode("utf-8", errors="ignore") + marker.decode() + (
        raw[-tail:].decode("utf-8", errors="ignore") if tail else ""
    )


def validate_message(message: dict):
    """ 消息角色与 Tool Calling 协议校验"""
    if not isinstance(message, dict) or message.get("role") not in {"user", "assistant", "tool", "system"}:
        raise ValueError("消息角色无效")
    
    if message.get("content") is not None and not isinstance(message["content"], str):
        raise ValueError("当前仅支持文本消息")
    
    if message["role"] == "tool":
        require_text(message.get("tool_call_id"), "工具调用 ID")

    if message.get("tool_calls"):
        if message["role"] != "assistant" or not isinstance(message["tool_calls"], list):
            raise ValueError("工具调用只能属于助手消息")
        
        for call in message["tool_calls"]:
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                raise ValueError("工具调用缺少函数定义")
             # 必须是合法的id、工具名和参数
            require_text(call.get("id"), "工具调用 ID")
            require_text(call["function"].get("name"), "工具名")   
            if not isinstance(call["function"].get("arguments"), str):
                raise ValueError("工具参数必须是 JSON 字符串")
            
    encoded(message)


def bounded_message(message: dict, limit: int) -> dict:
    """ 截断正文，保护工具协议不被破坏"""
    validate_message(message)
    result = copy.deepcopy(message)
    for key in ("content", "reasoning_content"):
        if isinstance(result.get(key), str):
            result[key] = clip(result[key], limit)
    # 不截断工具参数，无法保留协议结构时明确拒绝持久化。
    if len(encoded(result)) > limit * 4:
        raise ValueError("消息协议字段过大，无法完整保存；当前对话仅保留在内存")
    return result


@dataclass
class MessageRecord:
    """ 保存有大小限制的交互记录"""
    id: str
    session_id: str
    turn_id: str    # 所属用户轮次
    sequence: int   # 会话内递增序号
    created_at: str 
    origin: str     # 真实交互、恢复占位或旧数据导入
    message: dict   # 实际消息字典
    content_state: str  # 完整或截断
    original_bytes: int     # 截断前大小
    stored_bytes: int    # 保存后大小
    content_hash: str  # 截断前消息的哈希

    def __post_init__(self):
        for name in ("id", "session_id", "turn_id"):
            require_text(getattr(self, name), name)
        if type(self.sequence) is not int or self.sequence < 1:
            raise ValueError("消息序号必须是正整数")
        if self.origin not in {"interaction", "recovery", "legacy_import"}:
            raise ValueError("消息来源无效")
        if self.content_state not in {"full", "truncated"}:
            raise ValueError("消息保留状态无效")
        check_time(self.created_at)
        validate_message(self.message)
        if self.stored_bytes != len(encoded(self.message)) or self.original_bytes < 0:
            raise ValueError("消息大小记录无效")

    @classmethod    # 类工厂方法，这个cls是由类自动传入
    def create(cls, message, session_id, turn_id, sequence, limit, origin="interaction"):
        original = encoded(message)
        stored = bounded_message(message, limit)
        raw = encoded(stored)
        return cls("message_" + uuid4().hex, 
                   session_id,
                    turn_id, 
                    sequence, 
                    now(), 
                    origin, 
                    stored,
                   "full" if raw == original else "truncated", 
                   len(original), 
                   len(raw), 
                   hashlib.sha256(original).hexdigest()
            )

    def to_dict(self):
        return asdict(self)


def repair_pending(messages: list[dict]) -> int:
    """为没有结果的调用补占位，绝不重放副作用；同时拒绝孤立工具结果。"""
    repaired = []
    pending = {}
    count = 0
    for message in messages:
        validate_message(message)
        if message["role"] != "tool":
            for call_id in pending:
                repaired.append({"role": "tool", "tool_call_id": call_id,
                                 "content": "[执行结果未知，请检查实际状态；不要自动重放此操作]"})
                count += 1
            pending.clear()
        else:
            if message["tool_call_id"] not in pending:
                raise ValueError("会话包含没有对应调用的工具结果")
            pending.pop(message["tool_call_id"])
        repaired.append(message)
        for call in message.get("tool_calls", []):
            if call["id"] in pending:
                raise ValueError("工具调用 ID 重复")
            pending[call["id"]] = True
    for call_id in pending:
        repaired.append({"role": "tool", "tool_call_id": call_id,
                         "content": "[执行结果未知，请检查实际状态；不要自动重放此操作]"})
        count += 1
    messages[:] = repaired
    return count
