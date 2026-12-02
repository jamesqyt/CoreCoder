"""索引同步的故障、迁移、代次隔离与生命周期测试，不访问用户服务。"""

import pytest

from recallforge.memory.config import MemoryConfig
from recallforge.memory.indexing import IndexSynchronizer
from recallforge.memory.models import Memory
from recallforge.state_store import StateStore


class Embedding:
    version = "v1"
    dimension = None
    fail = False

    def embed(self, texts):
        if self.fail:
            raise RuntimeError("embedding unavailable")
        self.dimension = 2
        return [[1., 2.] for _ in texts]


class Remote:
    def __init__(self):
        self.points = {}
        self.fail = False
        self.after_upload = None
        self.deletes = 0

    def factory(self, config, project, dimension, version):
        remote = self
        class Vector:
            def ensure_collection(self):
                if remote.fail:
                    raise RuntimeError("offline")
            def upsert(self, record, values, **metadata):
                remote.points[(project, version, record)] = (values, metadata)
                if remote.after_upload:
                    callback, remote.after_upload = remote.after_upload, None
                    callback()
            def delete(self, record):
                if remote.fail:
                    raise RuntimeError("offline")
                remote.deletes += 1
                remote.points.pop((project, version, record), None)
        return Vector()


@pytest.fixture
def setup_index(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    config = MemoryConfig(embed_model="m", embed_key="test", embed_url="http://embedding/v1", qdrant_url="http://qdrant")
    remote, embedding = Remote(), Embedding()
    sync = IndexSynchronizer(store, config, embedding, remote.factory)
    return store, remote, embedding, sync


def drain(sync, project="p"):
    for _ in range(4):
        sync.sync(project, limit=20)
    assert sync.last_error is None


def test_active_update_delete_and_restart(setup_index):
    store, remote, embedding, sync = setup_index
    memory = Memory("p", "semantic", "first", status="active")
    store.save_memory(memory)
    assert store.index_status("p")["unregistered"] == 1
    drain(sync)
    old_id = next(iter(remote.points))
    memory.content, memory.revision = "second", 2
    store.save_memory(memory)
    restarted = IndexSynchronizer(StateStore(store.path), sync.config, Embedding(), remote.factory)
    drain(restarted)
    assert len(remote.points) == 1 and old_id not in remote.points
    assert next(iter(remote.points.values()))[1]["revision"] == 2
    store.delete_memory("p", memory.id)
    embedding.fail = True
    drain(sync)
    assert remote.points == {}


def test_transaction_rollback_does_not_enqueue(setup_index):
    store, _, _, _ = setup_index
    memory = Memory("p", "semantic", "test", status="active")
    with pytest.raises(RuntimeError):
        with store._connection() as c, c:
            store._write_memory(c, memory)
            raise RuntimeError("rollback")
    with store._connection() as c:
        assert c.execute("SELECT count(*) FROM index_changes").fetchone()[0] == 0


def test_review_replacement_expiration_and_isolation(setup_index):
    store, remote, _, sync = setup_index
    old = Memory("p", "semantic", "old", key="fact")
    store.save_memory(old)
    drain(sync)
    assert remote.points == {}
    store.review_memory("p", old.id, "confirm")
    drain(sync)
    replacement = Memory("p", "semantic", "new", key="fact", status="active", supersedes=old.id)
    store.save_memory(replacement)
    store.save_memory(Memory("other", "semantic", "private", status="active"))
    drain(sync)
    assert len(remote.points) == 1 and next(iter(remote.points.values()))[1]["memory_id"] == replacement.id
    replacement.revision += 1
    replacement.expires_at = "2000-01-01T00:00:00+00:00"
    store.save_memory(replacement)
    drain(sync)
    assert remote.points == {} and store.index_status("other")["unregistered"] == 1


def test_remote_failure_is_persistent_and_retry_idempotent(setup_index):
    store, remote, _, sync = setup_index
    store.save_memory(Memory("p", "semantic", "text", status="active"))
    remote.fail = True
    sync.sync("p")
    assert store.index_status("p")["errors"][0]["attempts"] == 1
    remote.fail = False
    with store._connection() as c, c:
        c.execute("UPDATE index_entries SET retry_at=0")
    drain(IndexSynchronizer(StateStore(store.path), sync.config, Embedding(), remote.factory))
    assert len(remote.points) == 1


def test_late_upload_cannot_overwrite_new_generation(setup_index):
    store, remote, _, sync = setup_index
    memory = Memory("p", "semantic", "old", status="active")
    store.save_memory(memory)
    def concurrent_update():
        memory.content, memory.revision = "new", 2
        store.save_memory(memory)
        other = IndexSynchronizer(StateStore(store.path), sync.config, Embedding(), remote.factory)
        drain(other)
    remote.after_upload = concurrent_update
    drain(sync)
    assert len(remote.points) == 1
    assert next(iter(remote.points.values()))[1]["revision"] == 2


def test_rebuild_and_model_switch_back_use_new_points(setup_index):
    store, remote, embedding, sync = setup_index
    store.save_memory(Memory("p", "semantic", "text", status="active"))
    drain(sync)
    original = set(remote.points)
    store.reindex("p")
    drain(sync)
    assert original.isdisjoint(remote.points)
    embedding.version = "v2"
    drain(sync)
    assert all(key[1] == "v2" for key in remote.points)
    embedding.version = "v1"
    drain(sync)
    assert len(remote.points) == 1 and all(key[1] == "v1" for key in remote.points)


def test_expired_session_invalidates_remote_memory(setup_index):
    from recallforge.session import SessionState
    store, remote, _, sync = setup_index
    store.save_session(SessionState("s", "p", "m"))
    store.save_memory(Memory("p", "semantic", "temporary", status="active", scope="session", scope_value="s"))
    drain(sync)
    with store._connection() as c, c:
        store._expire_session(c, "p", "s")
    drain(sync)
    assert remote.points == {}


def test_old_schema_backfills_memories(setup_index):
    store, remote, _, sync = setup_index
    store.save_memory(Memory("p", "semantic", "legacy", status="active"))
    with store._connection() as c, c:
        for trigger in ("memory_index_insert", "memory_index_update", "memory_index_delete"):
            c.execute("DROP TRIGGER " + trigger)
        for table in ("index_changes", "index_entries", "index_targets"):
            c.execute("DROP TABLE " + table)
        c.execute("PRAGMA user_version=3")
    drain(sync)
    assert len(remote.points) == 1


def test_embedding_failure_keeps_backlog_without_losing_deletes(setup_index):
    store, remote, embedding, sync = setup_index
    old = Memory("p", "semantic", "old", status="active")
    store.save_memory(old)
    drain(sync)
    store.delete_memory("p", old.id)
    store.save_memory(Memory("p", "semantic", "new", status="active"))
    embedding.fail = True
    sync.sync("p")
    assert remote.points == {}
    assert store.index_status("p")["pending"] >= 1


def test_real_clients_share_versioned_payload_and_delete(tmp_path, monkeypatch):
    calls = []
    def request(url, method, body=None, headers=None):
        calls.append((url, method, body))
        if url.endswith("/embeddings"):
            return {"data": [{"index": i, "embedding": [1., 2.]} for i in range(len(body["input"]))]}
        if method == "GET":
            return {"status": "ok", "result": {"config": {"params": {"vectors": {"size": 2, "distance": "Cosine"}}}}}
        return {"status": "ok", "result": {}}
    monkeypatch.setattr("recallforge.memory.embeddings.request_json", request)
    monkeypatch.setattr("recallforge.memory.vector_store.request_json", request)
    store = StateStore(tmp_path / "transport.sqlite3")
    config = MemoryConfig(embed_model="m", embed_key="k", embed_url="http://embedding/v1", qdrant_url="http://qdrant")
    sync = IndexSynchronizer(store, config)
    memory = Memory("p", "semantic", "text", status="active")
    store.save_memory(memory)
    drain(sync)
    uploads = [body["points"][0] for url, method, body in calls if url.endswith("/points?wait=true")]
    assert len(uploads) == 1
    payload = uploads[0]["payload"]
    assert "text" not in payload
    assert payload["memory_id"] == memory.id and payload["revision"] == 1
    assert payload["generation"] and payload["embedding_version"] and payload["project_id"] == "p"
    store.delete_memory("p", memory.id)
    drain(sync)
    deleted = [body for url, method, body in calls if "/points/delete" in url]
    assert deleted[0]["filter"]["must"][1]["has_id"] == [uploads[0]["id"]]


def test_process_hook_and_management_commands(setup_index):
    from recallforge.memory.service import MemoryService
    store, remote, _, sync = setup_index
    store.save_memory(Memory("p", "semantic", "text", status="active"))
    service = MemoryService(store, None)
    service.index = sync
    service.process("p", "missing-session")
    assert len(remote.points) == 1
    assert '"pending": 0' in service.command("p", "s", "index-status")
    service.command("p", "s", "reindex")
    drain(sync)
    assert len(remote.points) == 1


def test_revision_churn_reclaims_old_tasks(setup_index):
    store, remote, _, sync = setup_index
    memory = Memory("p", "semantic", "initial", status="active")
    for revision in range(1, 31):
        memory.revision, memory.content = revision, str(revision)
        store.save_memory(memory)
        sync.sync("p")
        assert not sync.last_error
        with store._connection() as c:
            assert c.execute("SELECT count(*) FROM index_entries").fetchone()[0] == 1
    assert remote.deletes == 29 and len(remote.points) == 1
    store.delete_memory("p", memory.id)
    sync.sync("p")
    store.cleanup()
    assert remote.deletes == 30 and not remote.points
    with store._connection() as c:
        for table in ("index_entries", "index_changes", "index_targets"):
            assert c.execute("SELECT count(*) FROM " + table).fetchone()[0] == 0


def test_failed_delete_survives_updates_cleanup_and_restart(setup_index):
    store, remote, _, sync = setup_index
    memory = Memory("p", "semantic", "one", status="active")
    store.save_memory(memory)
    sync.sync("p")
    memory.content, memory.revision = "two", 2
    store.save_memory(memory)
    remote.fail = True
    sync.sync("p")
    with store._connection() as c:
        failed = dict(c.execute("SELECT * FROM index_entries WHERE action='delete'").fetchone())
    memory.content, memory.revision = "three", 3
    store.save_memory(memory)
    store.cleanup()
    with store._connection() as c:
        row = c.execute("SELECT * FROM index_entries WHERE generation=?", (failed["generation"],)).fetchone()
        assert row["retry_at"] == failed["retry_at"] and row["attempts"] == failed["attempts"]
    remote.fail = False
    with store._connection() as c, c:
        c.execute("UPDATE index_entries SET retry_at=0")
    drain(IndexSynchronizer(StateStore(store.path), sync.config, Embedding(), remote.factory))
    assert len(remote.points) == 1 and next(iter(remote.points.values()))[1]["revision"] == 3


def test_consumer_lock_blocks_nested_sync_without_blocking_memory_update(setup_index):
    store, remote, _, sync = setup_index
    memory = Memory("p", "semantic", "old", status="active")
    store.save_memory(memory)
    competing = IndexSynchronizer(StateStore(store.path), sync.config, Embedding(), remote.factory)
    def update_during_upload():
        store.delete_memory("p", memory.id)
        store.cleanup()
        competing.sync("p")
        # 上传未返回时，竞争消费者不能抢先删除并回收任务。
        assert remote.deletes == 0
    remote.after_upload = update_during_upload
    sync.sync("p")
    drain(competing)
    assert not remote.points
    with store._connection() as c:
        assert c.execute("SELECT count(*) FROM index_entries").fetchone()[0] == 0


def test_lock_is_cross_process_and_released_on_process_exit(setup_index):
    import subprocess
    import sys
    store, _, _, _ = setup_index
    store.save_memory(Memory("p", "semantic", "test"))
    script = (
        "import sys,os; from recallforge.state_store import StateStore; "
        "s=StateStore(sys.argv[1]); lock=s.index_lock(); "
        "acquired=lock.__enter__(); print(int(acquired),flush=True); os._exit(0)"
    )
    def child():
        return subprocess.run([sys.executable, "-B", "-c", script, str(store.path)],
                              capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    with store.index_lock() as acquired:
        assert acquired and child() == "0"
    assert child() == "1"
    with store.index_lock() as acquired:
        assert acquired


def test_v4_migration_replaces_trigger_and_prunes_completed_deletes(setup_index):
    store, remote, _, sync = setup_index
    memory = Memory("p", "semantic", "old", status="active")
    store.save_memory(memory)
    sync.sync("p")
    with store._connection() as c, c:
        # 构造旧版已完成删除记录，以及会把它重新唤醒的旧触发器。
        c.execute("UPDATE index_entries SET action='delete',state='done'")
        c.execute("DROP TRIGGER memory_index_insert")
        c.executescript("""CREATE TRIGGER memory_index_insert AFTER INSERT ON memories BEGIN
            INSERT OR REPLACE INTO index_changes(project,memory,generation)
            VALUES(NEW.project,NEW.id,lower(hex(randomblob(16))));
            UPDATE index_entries SET action='delete',state='pending',retry_at=0
            WHERE project=NEW.project AND memory=NEW.id;
            END; PRAGMA user_version=4;""")
    remote.points.clear()
    migrated = StateStore(store.path)
    with migrated._connection() as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == 5
        trigger = c.execute("SELECT sql FROM sqlite_master WHERE name='memory_index_insert'").fetchone()[0]
        assert "action='upsert'" in trigger
    migrated.cleanup()
    memory.content, memory.revision = "new", 2
    migrated.save_memory(memory)
    drain(IndexSynchronizer(migrated, sync.config, Embedding(), remote.factory))
    assert remote.deletes == 0 and len(remote.points) == 1


def test_interrupted_upload_retains_cleanup_for_restart(setup_index):
    store, remote, _, sync = setup_index
    memory = Memory("p", "semantic", "old", status="active")
    store.save_memory(memory)
    def interrupted():
        store.delete_memory("p", memory.id)
        raise KeyboardInterrupt
    remote.after_upload = interrupted
    with pytest.raises(KeyboardInterrupt):
        sync.sync("p")
    assert remote.points
    store.cleanup()
    drain(IndexSynchronizer(StateStore(store.path), sync.config, Embedding(), remote.factory))
    assert not remote.points
    with store._connection() as c:
        assert c.execute("SELECT count(*) FROM index_entries").fetchone()[0] == 0
