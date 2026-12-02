"""读取独立的向量模型配置，不复用聊天模型的密钥。"""

import os
from dataclasses import dataclass, field

from ..config import _load_dotenv


@dataclass
class MemoryConfig:
    """ 相关配置"""
    embed_model: str = ""
    embed_key: str = field(default="", repr=False)
    embed_url: str = ""
    qdrant_url: str = ""
    qdrant_key: str = field(default="", repr=False)
    collection: str = "recallforge_memory"

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        """ 导入环境 """
        _load_dotenv()
        return cls(
            embed_model=os.getenv("EMBED_MODEL_NAME", "").strip(),
            embed_key=os.getenv("EMBED_API_KEY", "").strip(),
            embed_url=os.getenv("EMBED_BASE_URL", "").strip(),
            qdrant_url=os.getenv("QDRANT_URL", "").strip(),
            qdrant_key=os.getenv("QDRANT_API_KEY", "").strip(),
            collection=os.getenv("QDRANT_COLLECTION", "recallforge_memory").strip(),
        )
