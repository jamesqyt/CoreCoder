"""
基于游标（cursor）和字节/轮次预算做有界增量记忆提取，
自动跳过正在进行的轮次、处理历史缺口与超大消息分片、
记录失败退避时间避免反复报错阻塞主流程，并提供 /memory 系列的查询、重试与人工审核命令。
    什么时候触发提取、每次挑哪几段消息、遇到大消息怎么拆片、失败了怎么退避重试不打扰主对话，
    以及用户通过 /memory ... 命令如何查看与人工审核记忆。
"""

import copy
import json
import logging
import time

from .extraction import EXPLICIT, extract
from .indexing import IndexSynchronizer
from .retrieval import MemoryRetriever, RecallResult, applicable, normalize_paths
from ..context import estimate_tokens
from ..prompt import MEMORY_CONTEXT_PREFIX
from ..messages import encoded


class MemoryService:
    """ 记忆提取与维护调度服务"""
    def __init__(self, store, llm):
        self.store, self.llm = store, llm
        self.last_error = None
        self.index = IndexSynchronizer(store)
        self.retriever = MemoryRetriever(store)
        self.clear_recall()

    def clear_recall(self):
        """仅清空运行时参考资料；新轮次、恢复和重置均不沿用旧缓存。"""
        self.last_recall = None
        self._recall_scope = None
        self.recall_status = {"state": "not_requested"}

    def recall(self, project, session_id, query, *, paths=(), top_k=5):
        """统一召回入口；不写入对话记录，也不触发索引或记忆提取。"""
        self.clear_recall()
        self._recall_scope = (project, session_id, normalize_paths(paths))
        started = time.monotonic()
        try:
            self.last_recall = self.retriever.recall(project, session_id, query, paths=paths, top_k=top_k)
        except Exception as exc:
            # 本地损坏、满盘等故障同样不能中断主对话；不显示可能含敏感信息的异常正文。
            self.last_recall = RecallResult(degraded=True, reason="记忆召回失败：" + type(exc).__name__)
        self.recall_status = {"state": "recalled", 
                              "matched": len(self.last_recall.hits),
                              "degraded": self.last_recall.degraded, 
                              "reason": self.last_recall.reason,
                              "partial": self.last_recall.partial,
                              "elapsed_ms": round((time.monotonic() - started) * 1000)}
        return self.last_recall

    def context_message(self, project, session_id, budget):
        """发送前回查事实并按排名装入整条记忆；不重复 Embedding，也不依赖索引重建进度。"""
        if self._recall_scope is None or self._recall_scope[:2] != (project, session_id) or self.last_recall is None:
            return None
        hits = self.last_recall.hits
        paths = self._recall_scope[2]
        entries, selected, removed, skipped = [], [], [], []
        message = None
        self.recall_status.update(state="prepared", injected=[], 
                                  invalidated=[], budget_skipped=[],
                                  tokens=0, validation_error=None, 
                                  degraded=self.last_recall.degraded)
        try:
            snapshot = self.store.recall_snapshot(project, [hit.memory.id for hit in hits])
            for hit in hits:
                current = snapshot.get(hit.memory.id)
                if (not current or not applicable(current[0], project, session_id, paths)
                        or current[0].revision != hit.memory.revision):
                    removed.append(hit.memory.id)
                    continue
                memory = current[0]
                entry = {"id": memory.id, 
                         "revision": memory.revision, 
                         "kind": memory.kind,
                         "scope": memory.scope, 
                         "scope_value": memory.scope_value, 
                         "content": memory.content}
                text = json.dumps([*entries, entry], ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
                candidate = {"role": "user", 
                             "content": MEMORY_CONTEXT_PREFIX + text}
                if estimate_tokens([candidate]) > max(0, min(budget, 1500)):
                    skipped.append(memory.id)
                    continue
                entries.append(entry)
                selected.append(memory.id)
                message = candidate
        except Exception as exc:
            self.recall_status["degraded"] = True
            self.recall_status["validation_error"] = "记忆复核失败：" + type(exc).__name__
            return None
        self.recall_status.update(injected=selected, 
                                  invalidated=removed,
                                  budget_skipped=skipped,
                                  tokens=estimate_tokens([message]) if message else 0)
        return message

    def process(self, project, sid, *, immediate=None, force=False, retry=False):
        try:
            failure = self.store.extraction_failure(project, sid)   # 上次提取是否失败了
            if failure and not retry and failure["retry_at"] > time.time():
                self.last_error = failure["data"]   # 失败，同时没有到冷却时间
                return
            self._process(project, sid, immediate, force)   
            self.last_error = None  # 没有抛出问题
        except Exception as exc:
            self.last_error = str(exc)
            try:
                self.store.extraction_failure(project, sid, exc)
            except Exception:
                pass  # 满盘时保留原始错误，不能让记录错误再次中断主对话。
            logging.getLogger(__name__).warning("记忆处理未完成：%s", exc)
        finally:
            if immediate is None:
                self.index.sync(project)

    def _process(self, project, sid, immediate, force):
        """ 从会话中挑出一小撮“可以放心拿去提取记忆”的消息。"""
        state = self.store.load_session(project, sid)
        if state is None or not hasattr(self.llm, "extract_memory"):
            return
        # 上次处理到第几次消息（切片）、已处理完的集合消息（片段）
        cursor, done = self.store.extraction_progress(project, sid)

        # 获取消息/记录
        records = self.store.messages(project, sid, 
                                      after=immediate - 1 if immediate else cursor, 
                                      limit=1 if immediate else 1000)
        if not records and not immediate and force and state.turn_status != "running" and cursor < state.snapshot_sequence:
            self.store.commit_extraction(project, sid, 
                                         "cursor", state.snapshot_sequence, 
                                         cursor, [],
                                         note="尾部历史缺失，未提取；依据快照明确跳过")
            return
        
        if immediate:   # 指定提取第几条消息
            records = [r for r in records if r.sequence == immediate and r.message["role"] == "user"
                       and EXPLICIT.search(r.message.get("content") or "") and r.id not in done]
        else:   # 常规自动提取
            if state.turn_status == "running":  # 这一轮的消息先剔除，防止没说完（跑完）的半截消息
                tail = self.store.messages(project, sid, after=max(0, state.snapshot_sequence - 1), limit=1)
                if tail:
                    records = [r for r in records if r.turn_id != tail[0].turn_id]
            turns = list(dict.fromkeys(r.turn_id for r in records))
            
            # 四轮、积压大页（1000条）或人工补处理均可触发记忆提取时机，不让超长轮次堵住游标。
            if not turns or (len(turns) < 4 and len(records) < 1000 and not force):
                return
            records = [r for r in records if r.turn_id in turns[:4]]    # 通常只是用前四个轮次
        
        if not records:
            return
        
        if not immediate and records[0].sequence != cursor + 1:
            # 检查消息序号有没有“断档”。
            self.store.commit_extraction(project, sid, 
                                         "cursor", records[0].sequence - 1, 
                                         cursor, [],
                                         note="历史缺口未提取")
            return
        
        chosen, size = [], 0
        for record in records:
            if chosen and record.sequence != chosen[-1].sequence + 1:
                break
            amount = len(encoded(record.message))
            if amount > 24000:  # 文本太长了
                if not chosen:  # 列表中没有东西
                    self._fragment(project, sid, record, cursor, done, immediate)    # 分片处理
                    return
                break   # 有的话，就把前面的东西先去提取
            if size + amount > 32000:   # 列表过长
                break
            chosen.append(record)   # 添加到列表中
            size += amount  # 记录字节长度

        if not chosen:  # 没有适合现在处理的消息
            return
        
        inputs = [r for r in chosen if r.id not in done]
        changes = extract(self.llm, inputs, 
                          lambda candidates: self.store.related_memories(project, candidates), 
                          project, sid) if inputs else []   # 做提取操作
        self.store.commit_extraction(project, sid, 
                                     chosen[0].id if immediate else "cursor", 
                                     chosen[-1].sequence, 
                                     cursor, changes)   # 记忆变更存下来

    def _fragment(self, project, sid, record, cursor, done, immediate):
        """长正文按字符边界分片，每次最多两片；片段证据只产生候选。"""
        content = record.message.get("content") or ""
        # 一片2k个字符
        parts = [content[i:i + 2000] for i in range(0, len(content), 2000)] or [""]
        
        processed = 0   # 记录处理的次数
        for index, part in enumerate(parts):
            marker = f"part:{record.id}:{index}"
            if marker in done:  # 看这个分片有没有被处理过
                continue
            if processed == 2:  # 只处理两片
                return
            # 更换片段文本和标记
            fragment = copy.deepcopy(record)
            fragment.message = {"role": record.message["role"], 
                                "content": part}
            fragment.content_state = "truncated"
            # 片段做提取
            changes = extract(self.llm, [fragment], 
                              lambda candidates: self.store.related_memories(project, candidates), 
                              project, sid)
            # 保存更改
            self.store.commit_extraction(project, sid, 
                                         marker, record.sequence, 
                                         cursor, changes,
                                         note="长记录分片，候选需审核")
            processed += 1

        # 保存更改
        self.store.commit_extraction(project, sid, 
                                     record.id if immediate else "cursor", 
                                     record.sequence, cursor, [],
                                     note="长记录全部分片处理完成")

    def command(self, project, sid, command):
        """CLI 与其他界面共用的管理入口，命令行里敲 /memory ... 时走这里；不接触其他项目。"""
        parts = command.split()
        action = parts[0] if parts else "status"
        if action == "recall-status":
            status = self.recall_status if self._recall_scope and self._recall_scope[:2] == (project, sid) else {
                "state": "not_requested"}
            return json.dumps(status, ensure_ascii=False, indent=2)
        if action == "index-status":
            return json.dumps({**self.store.index_status(project), "last_error": self.index.last_error}, ensure_ascii=False)
        if action == "reindex":
            self.store.reindex(project)
            self.index.sync(project)
            return json.dumps(self.store.index_status(project), ensure_ascii=False)
        if action == "index-sync":
            self.index.sync(project)
            return json.dumps({**self.store.index_status(project), "last_error": self.index.last_error}, ensure_ascii=False)
        if action == "status":
            cursor, _ = self.store.extraction_progress(project, sid)
            return json.dumps({"through_sequence": cursor, "failure": self.store.extraction_failure(project, sid)}, ensure_ascii=False)
        if action == "retry":
            self.process(project, sid, force=True, retry=True)
            return self.last_error or "本批处理完成；可查看 status 确认进度"
        if action == "history":
            return json.dumps(self.store.memory_events(project), ensure_ascii=False, indent=2)
        if action == "list":
            return json.dumps([m.to_dict() for m in self.store.list_memories(project, limit=20)], ensure_ascii=False, indent=2)
        if action == "show" and len(parts) == 2:
            memory = self.store.load_memory(project, parts[1])
            return json.dumps(memory.to_dict() if memory else None, ensure_ascii=False, indent=2)
        if action in {"confirm", "reject", "invalidate"} and len(parts) == 2:
            memory = self.store.review_memory(project, parts[1], action)
            self.index.sync(project)
            return json.dumps(memory.to_dict(), ensure_ascii=False, indent=2)
        raise ValueError("用法：/memory recall-status|index-status|index-sync|reindex|status|retry|history|list|show ID|confirm ID|reject ID|invalidate ID")
