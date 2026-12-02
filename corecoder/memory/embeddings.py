"""文本向量化，统一使用 OpenAI 兼容协议。"""

import hashlib
import math
import time

from .config import MemoryConfig
from .http import MemoryServiceError, request_json


class EmbeddingClient:
    def __init__(self, config: MemoryConfig):
        self.config = config
        self.dimension: int | None = None   # 向量维度
        
        if not config.embed_model or not config.embed_key or not config.embed_url:
            raise ValueError("请配置 EMBED_MODEL_NAME、EMBED_API_KEY 和 EMBED_BASE_URL")
        
        self.url = config.embed_url.rstrip("/")
        if not self.url.endswith("/embeddings"):
            self.url += "/embeddings"

    @property
    def version(self) -> str:
        """ 表示向量所在的语义空间"""
        # 组合协议标识、接口地址、模型名称。
        value = f"openai-compatible:{self.url}:{self.config.embed_model}"
        return hashlib.sha256(value.encode()).hexdigest()[:16]  # 计算哈希值，标识是哪个模型生成的向量

    def embed(self, texts: list[str], *, timeout=None) -> list[list[float]]:
        """ 将被切分好的文本，按单次请求最多10条发送，经过严格校验后返回对应的浮点向量列表"""
        if not isinstance(texts, list) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("待嵌入文本必须是非空字符串列表")
        
        deadline = time.monotonic() + timeout if timeout is not None else None
        config = self.config
        vectors: list[list[float]] = []
        expected_dim = self.dimension  # 先用局部期望维度校验，全部成功后再提交到 self.dimension

        # DashScope v4 每批最多十条；统一小批量也限制单次响应大小。
        for start in range(0, len(texts), 10):
            batch = texts[start:start + 10]
            
            body = {
                "model": config.embed_model, 
                "input": batch, 
                "encoding_format": "float"
            }

            # 构建http请求
            options = {}
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MemoryServiceError("Embedding 查询超时")
                options["timeout"] = remaining
            result = request_json(
                self.url, "POST", body, 
                {"Authorization": f"Bearer {config.embed_key}"}, **options
            )

            try:
                items = sorted(result["data"], key=lambda item: item["index"])  # 防止输出的顺序不一致
                if [item["index"] for item in items] != list(range(len(batch))):
                    raise ValueError

                batch_vectors: list[list[float]] = []

                for item in items:
                    vector = item["embedding"]
                    if (
                        not isinstance(vector, list) or not vector
                        or any(
                            not isinstance(v, (int, float))
                            or isinstance(v, bool)
                            or not math.isfinite(v)
                            for v in vector)
                    ):
                        raise ValueError
                    
                    if expected_dim is not None and len(vector) != expected_dim:
                        raise ValueError
                    
                    expected_dim = len(vector)    # 后续的维度要和第一条合法输出向量维度相同
                    batch_vectors.append([float(v) for v in vector])
                    
                vectors.extend(batch_vectors)

            except (KeyError, TypeError, ValueError):
                raise MemoryServiceError("Embedding 返回的数量、顺序或向量维度无效") from None

        self.dimension = expected_dim
        return vectors
