"""Qdrant 向量索引；项目过滤由接口强制附加。
在 Qdrant 的 REST API 中，查询参数 ?wait=true 的意思是：
    让 Qdrant 在处理完当前写入/索引/删除请求、把变更提交到存储层之后再返回 HTTP 响应
"""

import math
import uuid
from urllib.parse import quote

from .config import MemoryConfig
from .http import MemoryServiceError, request_json


class VectorStore:
    """ 文本向量写入向量数据库、按相似度检索，以及按记录删除条目 """
    def __init__(self, config: MemoryConfig, project_id: str, dimension: int, embedding_version: str):
        if not config.qdrant_url or not config.collection or not project_id or not embedding_version:
            raise ValueError("Qdrant 地址、集合名称、项目身份和嵌入版本不能为空")
       
        if type(dimension) is not int or dimension < 1:
            raise ValueError("向量维度必须是正整数")
        
        self.project_id = project_id
        self.dimension = dimension
        self.embedding_version = embedding_version

        # 模型版本和维度共同决定集合，防止不同向量空间混用。
        self.collection = f"{config.collection}_{embedding_version}_{dimension}"
        self.url = config.qdrant_url.rstrip("/") + "/collections/" + quote(self.collection, safe="")    # 设置链接
        self.headers = {"api-key": config.qdrant_key} if config.qdrant_key else {}  # 请求头加上api-key


    def _request(self, method: str, suffix: str = "", body=None, *, timeout=None):
        """ 统一校验 Qdrant 响应"""
        options = {"timeout": timeout} if timeout is not None else {}
        response = request_json(self.url + suffix, method, body, self.headers, **options)
        if response.get("status") != "ok" or "result" not in response:
            raise MemoryServiceError("Qdrant 返回了无效结果")
        return response["result"]


    def ensure_collection(self):
        """仅显式调用时创建集合，已有集合必须匹配维度和距离算法。"""
        try:
            info = self._request("GET")
        except MemoryServiceError as exc:
            if exc.status != 404:
                raise
            self._request(  # 集合不存在，那就使用put请求创建一个
                "PUT", 
                body={
                    "vectors": {
                        "size": self.dimension, 
                        "distance": "Cosine"
                    }
                }
            )
            info = self._request("GET")

        vectors = info.get("config", {}).get("params", {}).get("vectors", {})
        if vectors.get("size") != self.dimension or vectors.get("distance") != "Cosine":
            raise MemoryServiceError("Qdrant 集合配置不匹配，请使用新的索引版本")
        
        self._request("PUT", "/index?wait=true", {"field_name": "project_id", "field_schema": "keyword"})   # 为 project_id 建立 keyword 索引

    def _point_id(self, record_id: str) -> str:
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError("记录 ID 不能为空")
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL, 
                f"{self.project_id}:{record_id}"
            )
        )

    def _validate_vector(self, vector: list[float]):
        """ 写入与检索前双重检查"""
        if not isinstance(vector, list) or len(vector) != self.dimension or any(
            not isinstance(v, (int, float))
            or isinstance(v, bool)
            or not math.isfinite(v)
            for v in vector
        ):
            raise ValueError("向量维度或数值无效")

    def _filter(self) -> dict:
        """ 强制附加 project_id 过滤条件"""
        return {
            "must": [
                {
                "key": "project_id", 
                "match": {"value": self.project_id}
                }
            ]
        }

    def upsert(self, record_id: str, vector: list[float], *, revision: int | None = None,
               memory_id: str | None = None, generation: str | None = None):
        """只写入向量和定位元数据；记忆正文由 SQLite 保存并在召回时回查。"""
        self._validate_vector(vector)
        if revision is not None and (type(revision) is not int or revision < 1):
            raise ValueError("记忆修订号必须是正整数")
        payload = {
            "project_id": self.project_id,
            "record_id": record_id,
            "embedding_version": self.embedding_version,
        }
        # 缺失版本表示旧接口数据，不伪造 revision=1；召回时需回查或重建。
        if revision is not None:
            payload["revision"] = revision
        if memory_id is not None or generation is not None:
            if revision is None or not isinstance(memory_id, str) or not memory_id or not isinstance(generation, str) or not generation:
                raise ValueError("记忆索引必须同时提供记忆 ID、修订号与索引代次")
            payload.update(memory_id=memory_id, generation=generation)
        self._request(
            "PUT",
            "/points?wait=true",
            {"points": [{
                "id": self._point_id(record_id), 
                "vector": vector,
                "payload": payload,
                }]
            }
        )

    def search(self, vector: list[float], limit: int = 5, *, timeout=None) -> list[dict]:
        """纯向量相似度查询；混合排序与本地事实校验由 retrieval 层负责。"""
        self._validate_vector(vector)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("查询数量必须在 1 到 100 之间")
        result = self._request(
            "POST", 
            "/points/query", 
            {
            "query": vector, 
            "filter": self._filter(), 
            "limit": limit, 
            "with_payload": True,
            },
            **({"timeout": timeout} if timeout is not None else {}),
        )
        return result["points"]

    def delete(self, record_id: str):
        criteria = self._filter()
        criteria["must"].append({"has_id": [self._point_id(record_id)]})
        self._request(
            "POST", 
            "/points/delete?wait=true", 
            {"filter": criteria}
        )
