"""用人工文本验证向量检索，不读取或上传会话及项目代码。"""

import uuid

from recallforge.memory.config import MemoryConfig
from recallforge.memory.embeddings import EmbeddingClient
from recallforge.memory.vector_store import VectorStore


def main():
    config = MemoryConfig.from_env()
    embeddings = EmbeddingClient(config)
    texts = ["本项目使用 pytest 执行测试。", "项目文档使用中文编写。"]
    vectors = embeddings.embed(texts)
    # 每次使用独立项目空间，结束时只删除本次演示记录。
    store = VectorStore(config, "demo-" + uuid.uuid4().hex, len(vectors[0]), embeddings.version)
    store.ensure_collection()
    try:
        for i, vector in enumerate(vectors):
            store.upsert(str(i), vector)
        results = store.search(embeddings.embed(["如何运行测试？"])[0], limit=2)
        if not results or results[0]["payload"]["record_id"] != "0":
            raise RuntimeError("检索结果未命中测试约定")
        print("Embedding 与 Qdrant 读写检索验证通过")
        for result in results:
            # 示例正文保存在本地；正式记忆通过 memory_id 回查 SQLite。
            print(texts[int(result["payload"]["record_id"])])
    finally:
        for i in range(len(texts)):
            store.delete(str(i))


if __name__ == "__main__":
    main()
