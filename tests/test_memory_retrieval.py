"""混合召回的排序、隔离、陈旧索引、故障降级与调用预算。"""

import copy
import pytest

from recallforge.memory.config import MemoryConfig
from recallforge.memory.http import MemoryServiceError
from recallforge.memory.indexing import IndexSynchronizer
from recallforge.memory.models import Memory
from recallforge.memory.retrieval import MemoryRetriever, query_terms
from recallforge.memory.service import MemoryService
from recallforge.memory.vector_store import VectorStore
from recallforge.state_store import StateStore


class Embedding:
    version = "v1"
    dimension = 2

    def __init__(self):
        self.calls = []
        self.fail = False

    def embed(self, texts, *, timeout=None):
        self.calls.append((texts, timeout))
        if self.fail:
            raise RuntimeError("secret URL and credentials must not escape")
        return [[1., 0.] for _ in texts]


@pytest.fixture
def setup_recall(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    config = MemoryConfig(embed_model="m", embed_key="k", embed_url="http://embed/v1", qdrant_url="http://qdrant")
    embedding = Embedding()
    points, searches = {}, []

    class Vector(VectorStore):
        fail = False

        def ensure_collection(self):
            pass

        def upsert(self, record_id, values, **metadata):
            pid = self._point_id(record_id)
            points[pid] = {"id": pid, "score": 0.8, "payload": {
                "record_id": record_id, "project_id": self.project_id, "embedding_version": self.embedding_version,
                **metadata}}

        def delete(self, record_id):
            points.pop(self._point_id(record_id), None)

        def search(self, values, limit=5, *, timeout=None):
            searches.append((limit, timeout))
            if self.fail:
                raise MemoryServiceError("测试服务离线")
            return copy.deepcopy(sorted(points.values(), key=lambda p: -p["score"])[:limit])

    sync = IndexSynchronizer(store, config, embedding, Vector)
    retriever = MemoryRetriever(store, config, embedding, Vector)

    def add(content, **kwargs):
        memory = Memory(kwargs.pop("project_id", "p"), "semantic", content, **kwargs)
        store.save_memory(memory)
        for _ in range(3):
            sync.sync(memory.project_id, limit=20)
        return memory

    return store, retriever, embedding, Vector, points, searches, add


def test_service_rrf_top_k_and_authoritative_text(setup_recall):
    store, retriever, embedding, _, points, searches, add = setup_recall
    both = add("环境采用 venv", status="active")
    semantic = add("解释器隔离工具", status="active")
    for point in points.values():
        point["score"] = 0.8 if point["payload"]["memory_id"] == both.id else 0.95
        point["payload"]["text"] = "远程正文被污染，不可使用"
    service = MemoryService(store, None)
    service.retriever = retriever
    before = len(embedding.calls)
    result = service.recall("p", "s", "venv", top_k=1)
    assert service.last_recall is result and not result.degraded
    assert [h.memory.id for h in result.hits] == [both.id]
    assert result.hits[0].memory.content == both.content
    assert result.hits[0].channels == ("vector", "keyword")
    assert result.hits[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert len(embedding.calls) == before + 1 and len(searches) == 1
    assert 0 < searches[0][1] <= 5
    assert semantic.id != both.id


def test_empty_and_unrelated_results(setup_recall):
    _, retriever, embedding, _, points, _, add = setup_recall
    assert retriever.recall("p", "s", "anything").hits == []
    assert not embedding.calls
    add("项目采用 venv", status="active")
    for point in points.values():
        point["score"] = 0.1
    result = retriever.recall("p", "s", "海洋里的珊瑚礁")
    assert not result.hits and not result.degraded


def test_keyword_chinese_filename_and_code(setup_recall):
    _, retriever, embedding, _, _, _, add = setup_recall
    chinese = add("创建虚拟环境后再安装依赖", status="active")
    filename = add("连接失败时重试 E10053", status="active", related_files=["recallforge/tools/searchTool.py"])
    embedding.fail = True
    assert retriever.recall("p", "s", "如何创建虚拟环境").hits[0].memory.id == chinese.id
    assert retriever.recall("p", "s", "调整 searchTool.py").hits[0].memory.id == filename.id
    assert retriever.recall("p", "s", "E10053").hits[0].memory.id == filename.id
    assert "虚拟" in query_terms("怎么创建虚拟环境")
    assert "这个" not in query_terms("这个")


def test_scope_status_and_project_are_hard_filters(setup_recall):
    _, retriever, _, _, _, _, add = setup_recall
    project = add("venv project", status="active")
    path = add("venv api", status="active", scope="path", scope_value="src/api")
    own_session = add("venv session", status="active", scope="session", scope_value="s")
    add("venv other session", status="active", scope="session", scope_value="other")
    add("venv candidate")
    add("venv invalid", status="invalid")
    add("venv superseded", status="superseded")
    add("venv expired", status="active", expires_at="2000-01-01T00:00:00+00:00")
    add("venv other project", status="active", project_id="other")
    def ids(result):
        return {hit.memory.id for hit in result.hits}
    assert ids(retriever.recall("p", "s", "venv", top_k=20)) == {project.id, own_session.id}
    assert ids(retriever.recall("p", "s", "venv", paths=["src\\api\\client.py"], top_k=20)) == {
        project.id, path.id, own_session.id}
    assert path.id not in ids(retriever.recall("p", "s", "venv", paths=["src/api_backup/client.py"], top_k=20))


@pytest.mark.parametrize("field,value", [("revision", 999), ("revision", True), ("generation", "old"),
                                        ("embedding_version", "old"), ("record_id", "old"), ("project_id", "other")])
def test_stale_payload_is_not_semantic_evidence(setup_recall, field, value):
    _, retriever, _, _, points, _, add = setup_recall
    memory = add("venv", status="active")
    next(iter(points.values()))["payload"][field] = value
    assert retriever.recall("p", "s", "解释器隔离方案").hits == []
    result = retriever.recall("p", "s", "venv")
    assert result.hits[0].memory.id == memory.id
    assert result.hits[0].channels == ("keyword",)


def test_update_delete_and_reindex_before_remote_cleanup(setup_recall):
    store, retriever, _, _, _, _, add = setup_recall
    memory = add("conda", status="active")
    memory.content, memory.revision = "venv", 2
    store.save_memory(memory)
    assert retriever.recall("p", "s", "conda").hits == []
    assert retriever.recall("p", "s", "venv").hits[0].channels == ("keyword",)
    store.reindex("p")
    assert retriever.recall("p", "s", "解释器隔离方案").hits == []
    store.delete_memory("p", memory.id)
    assert retriever.recall("p", "s", "venv").hits == []


def test_config_target_change_never_uses_old_index(setup_recall):
    _, retriever, _, _, _, _, add = setup_recall
    add("venv", status="active")
    from dataclasses import replace
    retriever.config = replace(retriever.config, collection="new_collection")
    assert retriever.recall("p", "s", "解释器隔离方案").hits == []


def test_failure_backoff_and_config_change(setup_recall):
    _, retriever, embedding, _, _, _, add = setup_recall
    add("venv", status="active")
    embedding.fail = True
    result = retriever.recall("p", "s", "venv")
    assert result.degraded and result.hits and "secret" not in result.reason
    count = len(embedding.calls)
    assert retriever.recall("p", "s", "venv").degraded
    assert len(embedding.calls) == count
    embedding.fail = False
    from dataclasses import replace
    retriever.config = replace(retriever.config, embed_key="new-key")
    assert not retriever.recall("p", "s", "venv").degraded


def test_qdrant_failure_falls_back(setup_recall):
    _, retriever, _, vector, _, _, add = setup_recall
    add("venv", status="active")
    vector.fail = True
    result = retriever.recall("p", "s", "venv")
    assert result.degraded and result.hits[0].channels == ("keyword",)


def test_deadline_not_reset_between_embedding_and_search(setup_recall, monkeypatch):
    _, retriever, embedding, _, _, searches, add = setup_recall
    add("venv", status="active")
    clock = [0.]
    monkeypatch.setattr("recallforge.memory.retrieval.time.monotonic", lambda: clock[0])
    original = embedding.embed
    def slow(texts, *, timeout=None):
        clock[0] += 6
        return original(texts, timeout=timeout)
    embedding.embed = slow
    result = retriever.recall("p", "s", "venv")
    assert result.degraded and result.hits and not searches


def test_bounded_expansion_uses_one_embedding(setup_recall):
    _, retriever, embedding, _, points, searches, add = setup_recall
    memory = add("语义目标", status="active")
    good = next(iter(points.values()))
    good["score"] = 0.7
    for i in range(20):
        bad = copy.deepcopy(good)
        bad["score"] = 0.9
        bad["payload"]["memory_id"] = "missing_" + str(i)
        points[str(i)] = bad
    before = len(embedding.calls)
    result = retriever.recall("p", "s", "unrelated wording", top_k=1)
    assert [h.memory.id for h in result.hits] == [memory.id]
    assert [limit for limit, _ in searches] == [20, 60]
    assert len(embedding.calls) == before + 1


def test_scan_and_query_budget_are_visible(setup_recall, monkeypatch):
    store, retriever, embedding, _, _, _, add = setup_recall
    memory = add("venv", status="active")
    monkeypatch.setattr(store, "scan_active_memories", lambda project: iter([memory] * 2001))
    embedding.fail = True
    result = retriever.recall("p", "s", "venv " + "x" * 2100)
    assert result.partial
    assert len(embedding.calls[-1][0][0]) <= 2000


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": True}, {"top_k": 21},
                                    {"paths": ["../outside"]}, {"paths": ["E:/secret"]}, {"paths": "src/api"}])
def test_invalid_arguments_fail_before_network(setup_recall, kwargs):
    _, retriever, embedding, _, _, _, _ = setup_recall
    with pytest.raises(ValueError):
        retriever.recall("p", "s", "venv", **kwargs)
    assert not embedding.calls


def test_recall_does_not_persist_messages_or_tasks(setup_recall):
    store, retriever, _, _, _, _, add = setup_recall
    add("venv", status="active")
    def counts():
        with store._connection() as c:
            return {table: c.execute("SELECT count(*) FROM " + table).fetchone()[0]
                    for table in ("memories", "messages", "sessions", "index_entries", "extraction", "memory_audit")}
    before = counts()
    retriever.recall("p", "s", "venv")
    assert counts() == before


def test_real_clients_forward_query_timeout(monkeypatch):
    from recallforge.memory.embeddings import EmbeddingClient
    calls = []
    def request(url, method, body, headers, *, timeout):
        calls.append(timeout)
        return {"data": [{"index": 0, "embedding": [1., 0.]}]} if url.endswith("embeddings") else {
            "status": "ok", "result": {"points": []}}
    monkeypatch.setattr("recallforge.memory.embeddings.request_json", request)
    monkeypatch.setattr("recallforge.memory.vector_store.request_json", request)
    config = MemoryConfig(embed_model="m", embed_key="k", embed_url="http://embed/v1", qdrant_url="http://qdrant")
    client = EmbeddingClient(config)
    values = client.embed(["test"], timeout=2)[0]
    VectorStore(config, "p", 2, client.version).search(values, timeout=1)
    assert 0 < calls[0] <= 2 and calls[1] == 1


def test_valid_duplicate_survives_stale_higher_score(setup_recall):
    _, retriever, _, _, points, _, add = setup_recall
    memory = add("venv", status="active")
    duplicate = copy.deepcopy(next(iter(points.values())))
    duplicate["score"] = 0.99
    duplicate["payload"]["revision"] = 999
    points["stale"] = duplicate
    result = retriever.recall("p", "s", "解释器隔离")
    assert [hit.memory.id for hit in result.hits] == [memory.id]


def test_keyword_candidate_is_revalidated_after_concurrent_update(setup_recall, monkeypatch):
    store, retriever, embedding, _, _, _, add = setup_recall
    memory = add("conda", status="active")
    original = embedding.embed
    def changed(texts, *, timeout=None):
        memory.content, memory.revision = "venv", 2
        store.save_memory(memory)
        return original(texts, timeout=timeout)
    monkeypatch.setattr(embedding, "embed", changed)
    assert retriever.recall("p", "s", "conda").hits == []


def test_missing_collection_is_read_only_fallback(setup_recall, monkeypatch):
    _, retriever, _, vector, _, _, add = setup_recall
    add("venv", status="active")
    def missing(*args, **kwargs):
        raise MemoryServiceError("集合尚未建立", 404)
    def forbidden(*args):
        pytest.fail("召回不应该创建集合")
    monkeypatch.setattr(vector, "search", missing)
    monkeypatch.setattr(vector, "ensure_collection", forbidden)
    result = retriever.recall("p", "s", "venv")
    assert result.degraded and result.hits[0].channels == ("keyword",)
