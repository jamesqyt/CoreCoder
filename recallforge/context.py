"""Multi-layer context compression.

Claude Code uses a 4-layer strategy:
  1. HISTORY_SNIP   - trim old tool outputs to a one-line summary
  2. Microcompact   - LLM-powered summary of old turns (cached)
  3. CONTEXT_COLLAPSE - aggressive compression when nearing hard limit
  4. Autocompact    - periodic background compaction

RecallForge implements the same idea in 3 layers:
  Layer 1 (tool_snip)   - replace verbose tool results with truncated versions
  Layer 2 (summarize)   - LLM-powered summary of old conversation
  Layer 3 (hard_collapse) - last resort: drop everything except summary + recent
"""

from __future__ import annotations

import math
import re
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLM

_CJK_RE = re.compile(r"[一-鿿㐀-䶿豈-﫿　-〿＀-･]")
_SYMBOL_RE = re.compile(r"[^\w\s]")


def _approx_tokens(text: str) -> int:   # 使用字符来估算token，后续应该使用tokenizer
    """Rough token count: CJK ~1.5 chars/token, symbol-dense code ~2.8,
    other prose ~3.4. Flat 3-chars counting reads a Chinese-heavy session at
    half its real size, so compression would trigger too late; round up."""
    cjk = len(_CJK_RE.findall(text))
    rest = len(text) - cjk
    dense = rest > 0 and len(_SYMBOL_RE.findall(text)) / len(text) > 0.25
    return math.ceil(cjk / 1.5) + int(rest / (2.8 if dense else 3.4))


def estimate_tokens(messages: list[dict]) -> int:   # 估算整个消息列表
    total = 4 * len(messages)  # 为消息角色和分隔符留出估算开销。
    for m in messages:
        if m.get("content"):
            total += _approx_tokens(m["content"])
        if m.get("tool_calls"):
            total += _approx_tokens(str(m["tool_calls"]))
    return total


class ContextManager:
    def __init__(self, max_tokens: int = 128_000):
        self.max_tokens = max_tokens

    def history_budget(self, system: dict, tools: list[dict], llm=None) -> int:
        """计算历史与记忆可共用的输入空间，包含工具定义、输出及估算误差预留。"""
        extra = getattr(llm, "extra", {}) or {}
        output = extra.get("max_completion_tokens", extra.get("max_tokens", 4096))
        if type(output) is not int or output < 0:
            raise ValueError("模型输出 token 上限必须是非负整数")
        overhead = estimate_tokens([system]) + _approx_tokens(json.dumps(tools, ensure_ascii=False))
        margin = max(32, min(1024, math.ceil(self.max_tokens * 0.05)))
        return self.max_tokens - overhead - output - margin

    def maybe_compress(self, messages: list[dict], llm: LLM | None = None, *,
                       reserved_tokens=0, protect_current=False) -> bool:
        """Apply compression layers as needed. Returns True if any compression happened."""
        current = estimate_tokens(messages)
        compressed = False
        available = max(1, self.max_tokens - reserved_tokens)
        snip_at, summarize_at, collapse_at = (int(available * ratio) for ratio in (0.5, 0.7, 0.9))

        # Layer 1: snip verbose tool outputs
        if current > snip_at and self._snip_tool_outputs(messages):
            compressed = True
            current = estimate_tokens(messages)

        # Layer 2: LLM-powered summarization of old turns
        if current > summarize_at and len(messages) > 10 and self._summarize_old(
                messages, llm, keep_recent=8, protect_current=protect_current):
            compressed = True
            current = estimate_tokens(messages)

        # Layer 3: hard collapse - last resort
        if current > collapse_at and len(messages) > 4:
            compressed = self._hard_collapse(messages, llm, protect_current=protect_current) or compressed

        return compressed

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        """Layer 1: Truncate tool results over 1500 chars to their first/last lines.
        TODO:最新工具结果也可能被截,可能要修复；单行字多的也可能不会被截
        This mirrors Claude Code's HISTORY_SNIP which replaces old tool outputs
        with a one-line summary to reclaim context space.
        """
        changed = False
        for m in messages:
            if m.get("role") != "tool":
                continue
            content = m.get("content", "")
            if len(content) <= 1500:
                continue
            lines = content.splitlines()
            if len(lines) <= 6:
                continue
            # keep first 3 + last 3 lines
            snipped = (
                "\n".join(lines[:3])
                + f"\n... ({len(lines)} lines, snipped to save context) ...\n"
                + "\n".join(lines[-3:])
            )
            m["content"] = snipped
            changed = True
        return changed

    @staticmethod
    def _safe_split(messages: list[dict], keep_recent: int, protect_current=False) -> int:
        """Index where the kept tail should start.
        寻找安全的切分位置，防止工具调用和返回的结果被分开，要保持同在
        Walk the boundary back so a 'tool' result is never separated from the
        assistant message whose tool_calls produced it - an orphaned tool
        message has no preceding tool_calls and OpenAI-compatible APIs reject it.
        """
        split = max(0, len(messages) - keep_recent)
        if protect_current:
            latest_user = next((i for i in range(len(messages) - 1, -1, -1)
                                if messages[i].get("role") == "user"), 0)
            split = min(split, latest_user)
        while split > 0 and messages[split].get("role") == "tool":
            split -= 1
        return split

    _SUMMARY_MARKER = "[Context compressed - conversation summary]"
    _COLLAPSE_MARKER = "[Hard context reset]"

    @classmethod
    def _split_prior_summary(cls, messages: list[dict]) -> tuple[str, list[dict]]:
        """Separate a summary this manager wrote from the turns after it.
        识别并保留已有摘要，TODO: 旧摘要累计会变长
        Re-summarizing a summary loses detail a little at a time: after a few
        compressions an early fact is gone even though every step looked
        reasonable. Carry the earlier summary forward verbatim and summarize
        only the turns that arrived since.
        """
        if len(messages) >= 2 and messages[0].get("role") == "user":
            head = messages[0].get("content") or ""
            for marker in (cls._SUMMARY_MARKER, cls._COLLAPSE_MARKER):
                if head.startswith(marker):
                    prior = head[len(marker):].lstrip("\n")
                    rest = messages[1:]
                    if rest and rest[0].get("role") == "assistant":
                        rest = rest[1:]
                    return prior, rest  # 摘要| 剩余真实内容
        return "", messages

    def _summarize_old(self, messages: list[dict], llm: LLM | None,
                       keep_recent: int = 8, protect_current=False) -> bool:
        """Layer 2: Summarize old conversation, keep recent messages intact."""
        if len(messages) <= keep_recent:
            return False

        split = self._safe_split(messages, keep_recent, protect_current)
        if not split:
            return False
        old = messages[:split]
        tail = messages[split:]     # 保留原文的近期消息

        prior, fresh = self._split_prior_summary(old)
        if prior and not fresh:
            return False
        summary = self._get_summary(fresh, llm)
        if prior:
            summary = f"{prior}\n{summary}"

        messages.clear()    # 重建消息列表
        messages.append({
            "role": "user",
            "content": f"{self._SUMMARY_MARKER}\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": "Got it, I have the context from our earlier conversation.",
        })
        messages.extend(tail)   # 尾部消息添加
        return True

    def _hard_collapse(self, messages: list[dict], llm: LLM | None, *, protect_current=False):
        """Layer 3: Emergency compression. Keep only last 4 messages + summary."""
        split = self._safe_split(messages, 4 if len(messages) > 4 else 2, protect_current)
        if not split:
            return False
        tail = messages[split:]
        prior, fresh = self._split_prior_summary(messages[:split])
        summary = self._get_summary(fresh, llm) if fresh else ""
        if prior:
            summary = f"{prior}\n{summary}" if summary else prior

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"{self._COLLAPSE_MARKER}\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": "Context restored. Continuing from where we left off.",
        })
        messages.extend(tail)
        return True

    def _get_summary(self, messages: list[dict], llm: LLM | None) -> str:
        """Generate summary via LLM or fallback to extraction."""
        flat = self._flatten(messages)

        if llm:
            try:
                resp = llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Compress this conversation into a brief summary. "
                                "Preserve: file paths edited, key decisions made, "
                                "errors encountered, current task state. "
                                "Drop: verbose command output, code listings, "
                                "redundant back-and-forth."
                            ),
                        },
                        {"role": "user", "content": flat[:15000]},
                    ],
                )
                return resp.content
            except Exception:  # noqa: BLE001, S110
                # summarization is best-effort; fall back to extraction below
                pass

        # fallback: extract key lines
        return self._extract_key_info(messages)     # 做本地的摘要提取

    @staticmethod
    def _flatten(messages: list[dict]) -> str:
        """ 把消息转换成摘要输入"""
        parts = []
        for m in messages:
            role = m.get("role", "?")
            text = m.get("content", "") or ""
            if text:
                parts.append(f"[{role}] {text[:400]}")
        return "\n".join(parts)

    @staticmethod
    def _extract_key_info(messages: list[dict]) -> str:
        """ 不调用模型的备用摘要。Fallback: extract file paths, errors, and decisions without LLM."""
        import re
        files_seen = set()
        errors = []

        for m in messages:
            text = m.get("content", "") or ""
            # extract file paths
            for match in re.finditer(r'[\w./\-]+\.\w{1,5}', text):
                files_seen.add(match.group())
            # extract error lines
            for line in text.splitlines():
                if "error" in line.lower():
                    errors.append(line.strip()[:150])

        parts = []
        if files_seen:
            parts.append(f"Files touched: {', '.join(sorted(files_seen)[:20])}")
        if errors:
            parts.append(f"Errors seen: {'; '.join(errors[:5])}")
        return "\n".join(parts) or "(no extractable context)"
