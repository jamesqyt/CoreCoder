"""持久化索引任务消费者；网络请求在 SQLite 事务之外执行。"""

import json
import logging
import time
from dataclasses import replace

from .config import MemoryConfig
from .embeddings import EmbeddingClient
from .diagnostics import measured, count, failure
from .http import MemoryServiceError
from .index_store import index_identity
from .vector_store import VectorStore


class IndexSynchronizer:
    """ 持久化索引任务处理"""
    def __init__(self, store, config=None, embedding=None, vector_factory=VectorStore):
        self.store = store
        self.config = config
        self.embedding = embedding      # embedding客户端 
        self.vector_factory = vector_factory    # 向量库工厂
        self._cached_embedding = None   # 缓存自动创建的 EmbeddingClient
        self.last_error = None

    @measured("index_sync")
    def sync(self, project, limit=4):
        """ 每轮只消费少量任务；配置和网络失败可见，但不影响主对话。"""
        if not self.store.path.exists():    # SQLite数据库文件是不是存在
            return
        try:
            with self.store.index_lock() as acquired:   # 获取锁
                if acquired:
                    self._sync(project, limit)
                else:
                    count("index_lock_skips")
        except OSError as exc:
            failure(exc)
            self.last_error = "索引同步锁不可用：" + type(exc).__name__
            logging.getLogger(__name__).warning(self.last_error)

    def _sync(self, project, limit):
        """ 先处理删除、再准备 Embedding 与索引元数据、最后跑写入任务"""
        try:
            config = self.config or MemoryConfig.from_env()
            if not config.qdrant_url:
                raise ValueError("请配置 QDRANT_URL；记忆和索引变更已保存在本地")
            self.last_error = None  # 先清空
            active = self.store.index_seed(project)     # 取一条活跃的记忆信息
            
            # 删除不依赖 Embedding，向量模型故障时也能撤销旧索引。
            jobs = self.store.index_jobs(project, limit)    # 查出待处理的索引任务
            deletes = [job for job in jobs if job["action"] == "delete"]    # 优先处理要删除的
            for job in deletes:
                self._consume(job, config, None, {})
            remaining = limit - len(deletes)    # 计算剩余的配额
            if not remaining or active is None:
                return
            
            pending_failure = self.store.extraction_failure(project, "__index__")   # 查询索引同步的失败退避记录
            if pending_failure and pending_failure["retry_at"] > time.time():   # 冷却期
                count("index_backoff")
                self.last_error = pending_failure["data"]   # 添加到错误信息中
                return
            if self.embedding is not None:
                embedding = self.embedding
            else:   # 没有的话，先新建一个embeddingclient然后放到缓存中
                if self._cached_embedding is None or self._cached_embedding.config != config:
                    self._cached_embedding = EmbeddingClient(config)
                embedding = self._cached_embedding

            cache = {}      # 本轮内存向量缓存
            if active:
                if embedding.dimension is None:
                    cache[active.id] = (active.content, embedding.embed([active.content])[0])

                target, location = index_identity(config, embedding.version, embedding.dimension)   # 目标索引标识、连接位置信息
                self.store.prepare_index(project, target, location)     # 在存储层准备好目标索引

            self.store.clear_index_failure(project)     # 清除之前的索引失败状态
            for job in self.store.index_jobs(project, remaining):   # 最多在找remaining条任务
                if job not in deletes:      # 处理非删除的任务
                    self._consume(job, config, embedding, cache)

        except Exception as exc:
            failure(exc)
            self.last_error = str(exc)
            try:
                self.store.extraction_failure(project, "__index__", exc)    # 失败写入退避记录
            except Exception:
                pass
        if self.last_error:     # 有这个就打印日志
            logging.getLogger(__name__).warning("记忆索引尚未同步：%s", self.last_error)

    def _consume(self, job, config, embedding, cache):
        count("index_jobs")
        try:
            self._run(job, config, embedding, cache)
            self.store.finish_index(job)    # _run成功就调这个标记任务完成
        except Exception as exc:
            failure(exc)
            self.last_error = str(exc)
            self.store.finish_index(job, exc)   # 记录任务失败/重试状态。

    def _run(self, job, config, embedding, cache):
        location = json.loads(job["location"])
        if location["url"] != config.qdrant_url.rstrip("/"):
            raise ValueError("旧索引属于其他 Qdrant 地址，请使用原地址配置清理；不会转发当前密钥")
        
        vector = self.vector_factory(replace(config, 
                                             collection=location["collection"]), 
                                             job["project"],
                                            location["dimension"], 
                                            location["version"])
        # 拼出向量点id
        record_id = f"{job['memory']}:{job['generation']}:{job['target']}"
        memory = self.store.load_memory(job["project"], job["memory"])
        # 任务是不是还有效
        current = self.store.index_current(job) and memory is not None and memory.status == "active"
        if job["action"] == "delete" or not current:
            self._delete(vector, record_id)
            return
        # 核对写向量前的embedding版本
        if location["version"] != embedding.version:
            raise ValueError("待写入任务的 Embedding 版本已变化，需要重建")
        # 缓存中有，且内容不变，直接复用
        cached = cache.get(memory.id)
        values = cached[1] if cached and cached[0] == memory.content else embedding.embed([memory.content])[0]
        vector.ensure_collection()
        vector.upsert(record_id, values, 
                      revision=memory.revision,
                      memory_id=memory.id, 
                      generation=job["generation"])
        # 上传期间发生更新或删除时，清除自己的旧点，绝不覆盖新代次的点。
        latest = self.store.load_memory(job["project"], job["memory"])
        if not self.store.index_current(job) or latest is None or latest.status != "active":
            self._delete(vector, record_id)

    @staticmethod
    def _delete(vector, record_id):
        """ 删除 Qdrant 里的点时，如果返回 404（说明点本来就不存在或已被删过），
        视为幂等成功；其他状态码则继续抛异常。
        """
        try:
            vector.delete(record_id)
        except MemoryServiceError as exc:
            if exc.status != 404:
                raise
