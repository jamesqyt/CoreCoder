"""记忆基础设施测试，不访问真实服务。"""

import json

import pytest

from recallforge import session
from recallforge.memory.config import MemoryConfig
from recallforge.memory.embeddings import EmbeddingClient
from recallforge.memory.http import MemoryServiceError
from recallforge.memory.vector_store import VectorStore
from recallforge.storage import data_dir, project_id, project_root


def test_project_identity_and_data_directory(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").write_text("gitdir: elsewhere")
    child = root / "src"
    child.mkdir()
    monkeypatch.chdir(child)
    monkeypatch.setattr("recallforge.storage._load_dotenv", lambda: None)
    monkeypatch.delenv("RECALLFORGE_DATA_DIR", raising=False)
    assert project_root() == root
    assert project_id(child) == project_id(root)
    assert project_id(tmp_path) != project_id(root)
    assert data_dir() == root / ".recallforge-data"
    assert not data_dir().exists()
    monkeypatch.setenv("RECALLFORGE_DATA_DIR", "data")
    assert data_dir() == root / "data"


def test_session_identity_and_project_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "SESSIONS_DIR", tmp_path)
    sid = session.save_session([], "model", project="project-a")
    session.save_session([{"role": "user", "content": "new"}], "model", sid, "project-a")
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert session.load_session(sid, "project-b") is None
    with pytest.raises(ValueError, match="不能覆盖"):
        session.save_session([], "model", sid, "project-b")
    assert session.load_session(sid, "project-a")[0][0]["content"] == "new"
    assert json.loads((tmp_path / f"{sid}.json").read_text())["project_id"] == "project-a"


def test_memory_config_reads_independent_credentials(monkeypatch):
    monkeypatch.setattr("recallforge.memory.config._load_dotenv", lambda: None)
    monkeypatch.setenv("EMBED_MODEL_TYPE", "dashscope")
    monkeypatch.setenv("EMBED_MODEL_NAME", "text-embedding-v4")
    monkeypatch.setenv("EMBED_API_KEY", "embedding-key")
    monkeypatch.setenv("QDRANT_API_KEY", "vector-key")
    config = MemoryConfig.from_env()
    assert not hasattr(config, "embed_type")  # 旧环境变量不再影响协议选择。
    assert config.embed_model == "text-embedding-v4"
    assert config.embed_key == "embedding-key"
    assert config.qdrant_key == "vector-key"


def test_agent_reset_starts_new_session():
    from recallforge.agent import Agent
    agent = Agent(llm=None, tools=[])
    original = agent.session_id
    project = agent.project_id
    agent.reset()
    assert agent.session_id != original
    assert agent.project_id == project


@pytest.mark.parametrize("url", [
    "https://example.com/v1", "https://example.com/v1/embeddings",
    "https://example.com/compatible-mode/v1/",
])
def test_embedding_batch_order_and_protocol(monkeypatch, url):
    calls = []
    config = MemoryConfig(embed_model="text-embedding-v4", embed_key="secret", embed_url=url)
    def request(url, method, body, headers):
        calls.append((url, body))
        assert method == "POST"
        assert headers == {"Authorization": "Bearer secret"}
        assert set(body) == {"model", "input", "encoding_format"}
        batch = body["input"]
        items = [{"index": i, "embedding": [float(i), 1.0]} for i in reversed(range(len(batch)))]
        return {"data": items}
    monkeypatch.setattr("recallforge.memory.embeddings.request_json", request)
    client = EmbeddingClient(config)
    vectors = client.embed(["文本"] * 11)
    assert len(calls) == 2
    assert len(vectors) == 11 and vectors[0] == [0.0, 1.0]
    assert client.dimension == 2
    assert "secret" not in repr(config)
    assert calls[0][0] == url.rstrip("/") + ("" if url.rstrip("/").endswith("/embeddings") else "/embeddings")


def test_embedding_version_uses_normalized_endpoint():
    def client(url, model="m"):
        return EmbeddingClient(MemoryConfig(embed_model=model, embed_key="k", embed_url=url))
    assert client("https://example.com/v1/").version == client("https://example.com/v1/embeddings").version
    assert client("https://example.com/v1").version != client("https://example.com/v1", "other").version


@pytest.mark.parametrize("vector", [[1.0], [float("nan"), 1.0], [True, 1.0]])
def test_embedding_rejects_invalid_vector(monkeypatch, vector):
    client = EmbeddingClient(MemoryConfig(embed_model="m", embed_key="k", embed_url="https://example.com/v1"))
    client.dimension = 2
    monkeypatch.setattr("recallforge.memory.embeddings.request_json",
                        lambda *args: {"data": [{"index": 0, "embedding": vector}]})
    with pytest.raises(MemoryServiceError):
        client.embed(["text"])


def test_vector_store_isolates_projects_and_checks_dimensions(monkeypatch):
    calls = []
    def request(url, method, body, headers):
        calls.append((url, method, body))
        return {"status": "ok", "result": {"points": []}}
    monkeypatch.setattr("recallforge.memory.vector_store.request_json", request)
    config = MemoryConfig(qdrant_url="https://example.com")
    a = VectorStore(config, "a", 2, "v1")
    b = VectorStore(config, "b", 2, "v1")
    a.upsert("same", [1., 2.])
    a.search([1., 2.])
    a.delete("same")
    assert a._point_id("same") != b._point_id("same")
    for _, _, body in calls[1:]:
        assert body["filter"]["must"][0]["match"]["value"] == "a"
    with pytest.raises(ValueError):
        a.search([1.])
    assert a.collection != VectorStore(config, "a", 2, "v2").collection


def test_existing_collection_must_match(monkeypatch):
    store = VectorStore(MemoryConfig(qdrant_url="https://example.com"), "p", 2, "v")
    monkeypatch.setattr(store, "_request", lambda *a: {"config": {"params": {"vectors": {"size": 3}}}})
    with pytest.raises(MemoryServiceError, match="不匹配"):
        store.ensure_collection()


def test_service_errors_do_not_leak_credentials(monkeypatch):
    from recallforge.memory.http import request_json
    class BrokenOpener:
        def open(self, *args, **kwargs):
            raise OSError("secret-key")
    monkeypatch.setattr("recallforge.memory.http.build_opener", lambda *a: BrokenOpener())
    with pytest.raises(MemoryServiceError) as error:
        request_json("https://example.com", "GET")
    assert "secret-key" not in str(error.value)


@pytest.mark.parametrize("count", [2, 11])
@pytest.mark.parametrize("known_dimension", [None, 2])
def test_embedding_checks_dimensions_within_entire_call(monkeypatch, count, known_dimension):
    """首次请求的同批及跨批维度错误都必须拒绝，失败不能提交维度状态。"""
    client = EmbeddingClient(MemoryConfig(embed_model="m", embed_key="k", embed_url="https://example.com/v1"))
    client.dimension = known_dimension
    seen = 0

    def request(url, method, body, headers):
        nonlocal seen
        data = []
        for index in range(len(body["input"])):
            seen += 1
            data.append({"index": index, "embedding": [1.0] * (3 if seen == count else 2)})
        return {"data": data}

    monkeypatch.setattr("recallforge.memory.embeddings.request_json", request)
    with pytest.raises(MemoryServiceError):
        client.embed(["文本"] * count)
    assert client.dimension == known_dimension
    monkeypatch.setattr("recallforge.memory.embeddings.request_json",
                        lambda *args: {"data": [{"index": 0, "embedding": [1.0, 2.0]}]})
    assert client.embed(["重试"]) == [[1.0, 2.0]]
    assert client.dimension == 2


def test_vector_payload_tracks_versions_without_text(monkeypatch):
    store = VectorStore(MemoryConfig(qdrant_url="https://example.com"), "project", 2, "embedding-v2")
    calls = []
    monkeypatch.setattr(store, "_request", lambda method, suffix, body: calls.append(body))
    store.upsert("memory-id", [1.0, 2.0])
    store.upsert("memory-id", [2.0, 1.0], revision=3)
    old, new = [body["points"][0] for body in calls]
    assert old["id"] == new["id"]
    assert "revision" not in old["payload"]
    assert "text" not in old["payload"]
    assert new["payload"] == {"project_id": "project", "record_id": "memory-id",
                              "embedding_version": "embedding-v2", "revision": 3}


@pytest.mark.parametrize("revision", [0, -1, True, 1.5, "2"])
def test_vector_rejects_invalid_revision_before_request(monkeypatch, revision):
    store = VectorStore(MemoryConfig(qdrant_url="https://example.com"), "p", 2, "v")
    monkeypatch.setattr(store, "_request", lambda *args: pytest.fail("无效修订号不应发出请求"))
    with pytest.raises(ValueError, match="修订号"):
        store.upsert("m", [1.0, 2.0], revision=revision)
