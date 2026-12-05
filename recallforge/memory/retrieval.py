"""有界混合召回：SQLite 校验事实，RRF 融合相关性排名，返回有效记忆 Top-K。"""

import heapq
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from .config import MemoryConfig
from .embeddings import EmbeddingClient
from .http import MemoryServiceError
from .index_store import index_identity
from .models import Memory
from .diagnostics import span, failure
from .vector_store import VectorStore


_WORDS = re.compile(r"[a-z0-9_]+(?:[./-][a-z0-9_]+)*|[\u4e00-\u9fff]+", re.I)
_STOP = set("the a an is are to for of in on and how what this project please "
            "项目 这个 什么 如何 怎么 使用 应该 一下 我们 请问 可以 是否 需要".split())


def query_terms(query):
    """ 中英混合查询词提取：英文保留标识符，中文补充双字片段，避免依赖空格分词或额外模型。"""
    terms = []
    for word in _WORDS.findall(query.casefold()):
        pieces = [word]
        if re.fullmatch(r"[\u4e00-\u9fff]+", word):
            pieces += [word[i:i + 2] for i in range(len(word) - 1)]
        terms.extend(p for p in pieces if len(p) > 1 and p not in _STOP)
    return tuple(dict.fromkeys(terms))[:64]


def keyword_score(memory, terms):
    """ 本地词法相关性计分"""
    text = "\n".join([memory.content, memory.key or "", memory.topic or "", *memory.related_files]).casefold()
    words = set(_WORDS.findall(text))
    # 查询文件名时也能匹配关联的相对路径；标识符仍按边界匹配，避免子串误命中。
    for word in tuple(words):
        words.add(word.rsplit("/", 1)[-1])
        words.update(re.split(r"[./-]", word))  # 把拆出来的路径放到词集合中
    return sum(len(term) for term in terms if (
        term in text if re.fullmatch(r"[\u4e00-\u9fff]+", term) else term in words))


def normalize_paths(paths):
    """ 路径检验"""
    if isinstance(paths, (str, bytes)):
        raise ValueError("召回路径需要使用列表或元组")
    result = []
    for value in paths:
        if not isinstance(value, str) or not value.strip() or len(value) > 1024 or len(result) >= 100:
            raise ValueError("召回路径必须是项目相对路径")
        path = PurePosixPath(value.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or ":" in value:
            raise ValueError("召回路径必须是项目相对路径")
        result.append(path)
    return tuple(result)


def applicable(memory, project, session_id, paths):
    """ 记忆在当前是否适用"""
    if memory.project_id != project or memory.status != "active":
        return False
    if memory.scope == "session":
        return memory.scope_value == session_id
    if memory.scope == "path":
        scope = PurePosixPath(memory.scope_value)
        return any(path == scope or scope in path.parents for path in paths)
    return True


@dataclass
class RecallHit:
    """ 单条命中结果"""
    memory: Memory
    score: float    # 融合得分
    channels: tuple[str, ...]   # 命中通道


@dataclass
class RecallResult:
    """ 召回结果类"""
    hits: list[RecallHit] = field(default_factory=list)
    degraded: bool = False
    reason: str | None = None
    partial: bool = False  # 本地扫描或查询长度触及预算，表示被截断。


class MemoryRetriever:
    """ 混合召回执行器"""
    def __init__(self, store, 
                 config=None, embedding=None, 
                 vector_factory=VectorStore,
                 *, min_score=0.5, timeout=5):
        # 字段有效性验证
        if type(min_score) not in (int, float) or not math.isfinite(min_score) or not -1 <= min_score <= 1:
            raise ValueError("向量相关性门槛必须在 -1 到 1 之间")   # Qdrant 搜出来的向量结果要满足该条件
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("召回超时必须为有限正数")
        self.store, self.config = store, config
        self.embedding, self.vector_factory = embedding, vector_factory
        
        self.min_score, self.timeout = min_score, timeout
        self._cached_embedding = None
        self._last_config = None
        self._retry_at = 0
        self._failure = None

    def recall(self, project, session_id, query, *, paths=(), top_k=5):
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k 必须是 1 到 20 的整数")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("召回查询不能为空")
        paths = normalize_paths(paths)
        result = RecallResult(partial=len(query) > 2000)
        deadline = time.monotonic() + self.timeout
        query = query.strip()[:2000]
        """ 第一路：有界本地关键词扫描与小顶堆 Top-N"""
        with span("keyword_search"):
            terms = query_terms(query)
            limit = min(max(top_k * 4, 20), 60)
            local = []
            scanned = 0
            for memory in self.store.scan_active_memories(project):
                scanned += 1
                if scanned > 2000:
                    result.partial = True
                    break
                if applicable(memory, project, session_id, paths):
                    score = keyword_score(memory, terms)
                    if score:
                        # 小顶堆只保留有限候选；不随记忆总量增长。
                        heapq.heappush(local, (score, memory.id))
                        if len(local) > limit:
                            heapq.heappop(local)
            local_ids = list(dict.fromkeys(mid for _, mid in sorted(local, reverse=True)))
        if not scanned:
            return result
        """ 第二路：向量检索、退避冷却与降级容错"""
        points, identity, vector = [], None, None
        try:
            config = self.config or MemoryConfig.from_env()
            if config != self._last_config:     # 配置发生变化，清空退避计时器和缓存的client 
                self._retry_at, self._failure = 0, None
                self._cached_embedding = None
                self._last_config = config
            if time.monotonic() < self._retry_at:   # 退避冷却期
                raise MemoryServiceError(self._failure)
            if not config.qdrant_url:
                raise MemoryServiceError("未配置 Qdrant，使用本地关键词召回")
            if self.embedding is None and self._cached_embedding is None:
                self._cached_embedding = EmbeddingClient(config)

            embedding = self.embedding or self._cached_embedding
            with span("query_embedding"):
                values = embedding.embed([query], timeout=self._remaining(deadline))[0]
            identity = index_identity(config, embedding.version, embedding.dimension)
            vector = self.vector_factory(config, project, 
                                         embedding.dimension, 
                                         embedding.version)
            with span("vector_search"):
                points = vector.search(values, limit=limit, timeout=self._remaining(deadline))
            if len(points) == limit and limit < 60:
                with span("vector_search"):
                    points = vector.search(values, limit=60, timeout=self._remaining(deadline))
            self._remaining(deadline)
            self._retry_at, self._failure = 0, None
        except Exception as exc:
            failure(exc)
            # SDK 或测试替身的异常也不得透传地址、密钥；本地结果仍可使用。
            reason = str(exc) if isinstance(exc, MemoryServiceError) else "向量召回失败：" + type(exc).__name__
            result.degraded, result.reason = True, reason
            points = []
            if time.monotonic() >= self._retry_at:
                self._retry_at = time.monotonic() + 15
            self._failure = reason
        result.hits = self._select(project, session_id, paths, terms, local_ids, points, identity, vector, top_k)
        return result

    @staticmethod
    def _remaining(deadline):
        """ 计算剩余召回时间"""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MemoryServiceError("召回网络预算已耗尽，使用本地关键词召回")
        return remaining

    def _select(self, project, session_id, paths, terms, local_ids, points, identity, vector, top_k):
        # 远程文本不参与最终注入；必须同时验证本地事实与索引身份。
        remote = []
        if not isinstance(points, list):
            raise MemoryServiceError("Qdrant 召回结果格式无效")
        for point in points[:60]:
            if not isinstance(point, dict) or not isinstance(point.get("payload"), dict):
                continue
            payload = point.get("payload", {})
            mid, score = payload.get("memory_id"), point.get("score")
            if (isinstance(mid, str) 
                and type(score) in (int, float) 
                and math.isfinite(score)
                and score >= self.min_score 
                and payload.get("project_id") == project):
                remote.append(point)
        # 回查SQLite权威快照        
        snapshot = self.store.recall_snapshot(project, [*local_ids, *(p["payload"]["memory_id"] for p in remote)])
        valid = {mid: pair for mid, 
                 pair in snapshot.items() if applicable(pair[0], project, session_id, paths)}
        vector_ids = []
        # 严格核对索引身份与代次
        for point in sorted(remote, key=lambda item: (-item["score"], item["payload"]["memory_id"])):
            mid = point["payload"]["memory_id"]
            if mid in vector_ids:
                continue
            if mid not in valid or identity is None:
                continue
            memory, entry = valid[mid]
            payload = point["payload"]
            target, location = identity
            if not entry or entry["target"] != target or json.loads(entry["location"]) != location:
                continue
            record = f"{mid}:{entry['generation']}:{target}"
            if (type(payload.get("revision")) is int and payload["revision"] == memory.revision
                    and payload.get("generation") == entry["generation"]
                    and payload.get("embedding_version") == location["version"]
                    and payload.get("record_id") == record and point.get("id") == vector._point_id(record)):
                vector_ids.append(mid)
        # 回查后重新计算关键词排名，避免沿用扫描期间已被修改的正文分数。
        keyword_ids = sorted((mid for mid in local_ids if mid in valid and keyword_score(valid[mid][0], terms)),
                             key=lambda mid: (-keyword_score(valid[mid][0], terms), mid))
        scores, channels = {}, {}
        for channel, ids in (("vector", vector_ids), ("keyword", keyword_ids)):
            for rank, mid in enumerate(ids, 1):
                # 计算RRF融合分数
                scores[mid] = scores.get(mid, 0) + 1 / (60 + rank)
                channels.setdefault(mid, []).append(channel)
        # 取top-k排序
        selected = sorted(scores, key=lambda mid: (-scores[mid], mid))[:top_k]

        return [RecallHit(valid[mid][0], 
                          scores[mid], 
                          tuple(channels[mid])) for mid in selected]
