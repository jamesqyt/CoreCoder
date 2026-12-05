"""有容量边界的本地状态存储；SQLite 是事实来源，向量索引独立维护。"""

import copy
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from .memory.models import Memory, now
from .memory.diagnostics import measured
from .messages import MessageRecord, encoded
from .retention import RetentionPolicy
from .session import SessionState
from .memory.index_store import IndexStore, INDEX_SCHEMA
from .memory.pending_store import PendingStore, PENDING_SCHEMA
from .memory.errors import MemoryValidationError


class StorageFullError(RuntimeError):
    """预算耗尽，不能把未写入的数据报告为已保存。"""


class StateStore(IndexStore, PendingStore):
    """ 负责真正写入 SQLite"""
    def __init__(self, path: Path, policy: RetentionPolicy | None = None):
        self.path = Path(path)
        self.policy = policy or RetentionPolicy.from_env()

    @contextmanager
    def _connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2, 3, 4, 5, 6):
                raise ValueError("不支持的本地数据库版本，请使用对应版本程序")
            # 使用回滚日志与短事务，不产生持续增长的 WAL 文件。
            connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
            # 创建四张表：会话快照、交互记录、长期记忆、记忆和证据的关联
            # 增加提取进度、失败退避和独立审计表
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    project TEXT NOT NULL, id TEXT NOT NULL, updated TEXT NOT NULL,
                    status TEXT NOT NULL, pinned INTEGER NOT NULL, data TEXT NOT NULL,
                    bytes INTEGER NOT NULL, PRIMARY KEY(project, id));
                CREATE TABLE IF NOT EXISTS messages (
                    project TEXT NOT NULL, session TEXT NOT NULL, id TEXT NOT NULL,
                    sequence INTEGER NOT NULL, data TEXT NOT NULL, bytes INTEGER NOT NULL,
                    PRIMARY KEY(project, id), UNIQUE(project, session, sequence));
                CREATE TABLE IF NOT EXISTS memories (
                    project TEXT NOT NULL, id TEXT NOT NULL, status TEXT NOT NULL,
                    updated TEXT NOT NULL, expires TEXT, data TEXT NOT NULL, bytes INTEGER NOT NULL,
                    PRIMARY KEY(project, id));
                CREATE TABLE IF NOT EXISTS memory_sources (
                    project TEXT NOT NULL, memory TEXT NOT NULL, session TEXT NOT NULL,
                    message TEXT NOT NULL, excerpt TEXT NOT NULL, availability TEXT NOT NULL,
                    PRIMARY KEY(project, memory, session, message));
                CREATE TABLE IF NOT EXISTS extraction (
                    project TEXT NOT NULL, session TEXT NOT NULL, batch TEXT NOT NULL,
                    sequence INTEGER NOT NULL, data TEXT NOT NULL, bytes INTEGER NOT NULL,
                    PRIMARY KEY(project,session,batch));
                CREATE TABLE IF NOT EXISTS memory_audit (
                    id TEXT PRIMARY KEY, project TEXT NOT NULL, session TEXT NOT NULL,
                    created TEXT NOT NULL, data TEXT NOT NULL, bytes INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS extraction_failures (
                    project TEXT NOT NULL, session TEXT NOT NULL, attempts INTEGER NOT NULL,
                    retry_at REAL NOT NULL, data TEXT NOT NULL, bytes INTEGER NOT NULL,
                    PRIMARY KEY(project,session));

            """)
            if version < 5:
                connection.executescript(INDEX_SCHEMA)
            connection.executescript(PENDING_SCHEMA)
            if version < 6:
                connection.execute("PRAGMA user_version=6")
            yield connection
        finally:
            connection.close()

    def disk_bytes(self) -> int:
        return sum(path.stat().st_size for path in (self.path, Path(str(self.path) + "-journal"),
                   Path(str(self.path) + "-wal"), 
                   Path(str(self.path) + "-shm")) if path.exists())

    # SQLite相关操作
    @staticmethod
    def _used(connection) -> int:
        return sum(connection.execute(f"SELECT COALESCE(SUM(bytes), 0) FROM {table}").fetchone()[0]
                   for table in ("sessions", "messages", "memories", "extraction", "memory_audit", "extraction_failures", "index_changes", "index_entries", "index_targets", "memory_pending"))

    @staticmethod
    def _expire_session(connection, project, sid):
        connection.execute("UPDATE memory_sources SET availability='expired' WHERE project=? AND session=?", (project, sid))
        connection.execute("DELETE FROM extraction WHERE project=? AND session=?", (project, sid))
        connection.execute("DELETE FROM extraction_failures WHERE project=? AND session=?", (project, sid))
        connection.execute("DELETE FROM memory_pending WHERE project=? AND session=?", (project, sid))
        connection.execute("DELETE FROM messages WHERE project=? AND session=?", (project, sid))
        connection.execute("UPDATE memories SET status='invalid',updated=? WHERE project=? "
                           "AND json_extract(data,'$.scope')='session' AND json_extract(data,'$.scope_value')=?",
                           (now(), project, sid))
        connection.execute("DELETE FROM sessions WHERE project=? AND id=?", (project, sid))

    def cleanup(self, protected: tuple[str, str] | None = None) -> dict:
        """只回收已结束且未固定的会话；活动与固定数据超预算时拒绝新写入。"""
        if not self.path.exists():
            return {"sessions_removed": 0, "bytes": 0}
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.policy.history_days)).isoformat()
        removed = 0
        with self._connection() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("DELETE FROM memory_audit WHERE created<?", (cutoff,))
                self.prune_pending(connection)
                stale = connection.execute(
                    "SELECT project,id FROM memories WHERE status IN ('invalid','superseded','candidate') AND updated<?", (cutoff,)
                ).fetchall()
                for row in stale:
                    connection.execute("DELETE FROM memory_sources WHERE project=? AND memory=?", tuple(row))
                    connection.execute("DELETE FROM memories WHERE project=? AND id=?", tuple(row))
                connection.execute("UPDATE memories SET status='invalid' WHERE expires IS NOT NULL AND expires<?", (now(),))
                self.prune_index(connection)
                rows = connection.execute("SELECT project,id,updated FROM sessions WHERE status!='running' AND pinned=0 "
                                          "ORDER BY updated").fetchall()
                # 在写入拒绝阈值之前回收，避免永远无法到达清理阈值。
                used = self._used(connection)
                disk_pressure = self.disk_bytes() >= self.policy.total_bytes * .7
                pressure = used >= self.policy.total_bytes * .7 or disk_pressure
                target = min(self.policy.total_bytes * .6, used * .5) if disk_pressure else self.policy.total_bytes * .6
                for row in rows:
                    if (row["project"], row["id"]) == protected:
                        continue
                    if row["updated"] < cutoff or (pressure and self._used(connection) > target):
                        self._expire_session(connection, row["project"], row["id"])
                        removed += 1
            # 增量回收空闲页，不复制整个数据库，避免满盘时 VACUUM 的额外空间需求。
            connection.execute("PRAGMA incremental_vacuum(256)").fetchall()
        return {"sessions_removed": removed, "bytes": self.disk_bytes()}

    def _check_capacity(self, connection, project: str | None = None, sid: str | None = None):
        if project is not None:
            amount = connection.execute("SELECT COALESCE(SUM(bytes),0) FROM messages WHERE project=? AND session=?",
                                        (project, sid)).fetchone()[0]
            amount += connection.execute("SELECT bytes FROM sessions WHERE project=? AND id=?", (project, sid)).fetchone()[0]
            if amount > self.policy.session_bytes:
                raise StorageFullError("当前会话超过保存预算，请开始新会话；本次内容尚未持久化")
        # 预留事务日志与页结构空间；这是应用预算，不是操作系统磁盘配额。
        if self._used(connection) > self.policy.total_bytes * .8 or self.disk_bytes() > self.policy.total_bytes:
            raise StorageFullError("本地状态存储预算不足，受保护数据未删除；本次内容尚未持久化")

    @measured("session_save")
    def save_session(self, state: SessionState, records: list[MessageRecord] = ()):
        state = copy.deepcopy(state)
        state.working_messages, limited = self.policy.snapshot(state.working_messages)
        state.snapshot_truncated |= limited
        data = encoded(state.to_dict())
        if len(data) > self.policy.snapshot_bytes + 32768:
            raise StorageFullError("会话元数据过大，无法保存")
        self.cleanup((state.project_id, state.session_id))
        with self._connection() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                previous = connection.execute("SELECT data FROM sessions WHERE project=? AND id=?",
                                              (state.project_id, state.session_id)).fetchone()
                if previous and json.loads(previous[0])["snapshot_sequence"] > state.snapshot_sequence:
                    raise ValueError("不能用旧快照覆盖较新的会话")
                connection.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?,?) ON CONFLICT(project,id) DO UPDATE SET "
                                   "updated=excluded.updated,status=excluded.status,pinned=excluded.pinned,"
                                   "data=excluded.data,bytes=excluded.bytes",
                                   (state.project_id, state.session_id, state.updated_at, state.turn_status, state.pinned,
                                    data.decode(), len(data)))
                for record in records:
                    record.__post_init__()
                    if record.session_id != state.session_id or record.sequence > state.snapshot_sequence:
                        raise ValueError("消息与快照不属于同一进度")
                    raw = encoded(record.to_dict())
                    if len(raw) > self.policy.message_bytes * 4 + 2048:
                        raise ValueError("消息记录超过大小限制")
                    existing = connection.execute("SELECT data FROM messages WHERE project=? AND id=?",
                                                  (state.project_id, record.id)).fetchone()
                    if existing:
                        if existing[0] != raw.decode():
                            raise ValueError("原始消息不能被覆盖")
                        continue
                    connection.execute("INSERT INTO messages VALUES (?,?,?,?,?,?)",
                                       (state.project_id, state.session_id, record.id, record.sequence, raw.decode(), len(raw)))
                self._check_capacity(connection, state.project_id, state.session_id)
        return state

    def load_session(self, project: str, sid: str) -> SessionState | None:
        if not self.path.exists():
            return None
        with self._connection() as connection:
            row = connection.execute("SELECT data FROM sessions WHERE project=? AND id=?", (project, sid)).fetchone()
            return SessionState(**json.loads(row[0])) if row else None

    def list_sessions(self, project: str) -> list[dict]:
        if not self.path.exists():
            return []
        with self._connection() as connection:
            rows = connection.execute("SELECT data FROM sessions WHERE project=? ORDER BY updated DESC LIMIT 20", (project,))
            return [json.loads(row[0]) for row in rows]

    def messages(self, project: str, sid: str, after: int = 0, limit: int = 100) -> list[MessageRecord]:
        if not 1 <= limit <= 1000:
            raise ValueError("每次最多读取 1000 条消息")
        if not self.path.exists():
            return []
        with self._connection() as connection:
            rows = connection.execute("SELECT data FROM messages WHERE project=? AND session=? AND sequence>? "
                                      "ORDER BY sequence LIMIT ?", (project, sid, after, limit))
            return [MessageRecord(**json.loads(row[0])) for row in rows]

    def save_memory(self, memory: Memory):
        self.cleanup()
        with self._connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            self._write_memory(connection, memory)
            self._check_capacity(connection)

    def _replacement_target(self, connection, memory, target_id):
        """所有入口统一校验替代关系，候选和人工审核不能绕过作用域与事实键。"""
        row = connection.execute("SELECT data,status,updated FROM memories WHERE project=? AND id=?",
                                 (memory.project_id, target_id)).fetchone()
        if not row:
            raise MemoryValidationError("invalid_target", "被替代记忆不属于当前项目或不存在")
        target = self._read_memory(connection, row)
        if not memory.key or (memory.scope, memory.scope_value, memory.key) != (
                target.scope, target.scope_value, target.key):
            raise MemoryValidationError("inconsistent_decision", "替代关系必须属于同一作用域和事实键")
        return target

    @staticmethod
    def _evidence_time(connection, memory):
        times = [memory.evidence_at] if memory.evidence_at else []
        for source in memory.sources:
            row = connection.execute("SELECT data FROM messages WHERE project=? AND session=? AND id=?",
                                     (memory.project_id, source.session_id, source.message_id)).fetchone()
            if row:
                times.append(json.loads(row[0])["created_at"])
        return max((datetime.fromisoformat(t) for t in times), default=None)

    @staticmethod
    def _later_in_session(connection, newer, older):
        """时钟精度相同时，用同一会话的消息序号证明更正发生在后。"""
        positions = []
        for memory in (newer, older):
            rows = []
            for source in memory.sources:
                row = connection.execute("SELECT session,sequence FROM messages WHERE project=? AND id=?",
                                         (memory.project_id, source.message_id)).fetchone()
                if row is None:
                    return False
                rows.append(tuple(row))
            if not rows:
                return False
            positions.append(rows)
        return (len({sid for rows in positions for sid, _ in rows}) == 1
                and min(seq for _, seq in positions[0]) > max(seq for _, seq in positions[1]))

    def _write_memory(self, connection, memory):
        """共用事务内写入，避免提取批次逐条提交。"""
        evidence_time = self._evidence_time(connection, memory)
        if evidence_time:
            memory.evidence_at = evidence_time.isoformat()
        raw = memory.to_dict()
        size = len(encoded(raw))
        sources = raw.pop("sources")
        existing = connection.execute("SELECT data FROM memories WHERE project=? AND id=?", (memory.project_id, memory.id)).fetchone()
        if existing and json.loads(existing[0])["revision"] >= memory.revision:
            raise ValueError("更新记忆需要递增修订号")
        if memory.supersedes:
            self._replacement_target(connection, memory, memory.supersedes)
        if memory.supersedes and memory.status == "active":
            connection.execute("UPDATE memories SET status='superseded',updated=? WHERE project=? AND id=?",
                               (memory.updated_at, memory.project_id, memory.supersedes))
        connection.execute("INSERT OR REPLACE INTO memories VALUES (?,?,?,?,?,?,?)",
                           (memory.project_id, memory.id, memory.status, memory.updated_at, memory.expires_at,
                            encoded(raw).decode(), size))
        connection.execute("DELETE FROM memory_sources WHERE project=? AND memory=?", (memory.project_id, memory.id))
        for source in sources:
            row = connection.execute("SELECT data FROM messages WHERE project=? AND session=? AND id=?",
                                     (memory.project_id, source["session_id"], source["message_id"])).fetchone()
            availability = source["availability"]
            if availability != "expired":
                if not row:
                    raise ValueError("来源消息不属于当前项目或不存在")
                availability = "truncated" if json.loads(row[0])["content_state"] == "truncated" else "available"
            connection.execute("INSERT INTO memory_sources VALUES (?,?,?,?,?,?)",
                               (memory.project_id, memory.id, source["session_id"], source["message_id"],
                                source["excerpt"], availability))


    def load_memory(self, project: str, memory_id: str) -> Memory | None:
        if not self.path.exists():
            return None
        with self._connection() as connection:
            row = connection.execute("SELECT data,status,updated FROM memories WHERE project=? AND id=?", (project, memory_id)).fetchone()
            return self._read_memory(connection, row) if row else None

    @staticmethod
    def _read_memory(connection, row) -> Memory:
        """统一还原记忆正文和来源，分页读取复用同一个连接。"""
        data = json.loads(row[0])
        data["status"] = row[1]
        data["updated_at"] = row[2]
        data["sources"] = [dict(source) for source in connection.execute(
            "SELECT session AS session_id,message AS message_id,excerpt,availability FROM memory_sources WHERE project=? AND memory=?",
            (data["project_id"], data["id"]))]
        if data.get("expires_at") and datetime.fromisoformat(data["expires_at"]) <= datetime.now(timezone.utc):
            data["status"] = "invalid"
        return Memory.from_dict(data)

    def list_memories(self, project: str, limit: int = 100, offset: int = 0) -> list[Memory]:
        """按项目分页，不一次性把所有长期记忆读入内存。"""
        if not 1 <= limit <= 1000 or offset < 0:
            raise ValueError("记忆分页参数无效")
        if not self.path.exists():
            return []
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT data,status,updated FROM memories WHERE project=? ORDER BY updated DESC,id LIMIT ? OFFSET ?",
                (project, limit, offset)).fetchall()
            return [self._read_memory(connection, row) for row in rows]

    def has_active_memories(self, project, sid):
        """只检查可用记忆是否存在，不读取正文，也不触发远程检索。"""
        if not self.path.exists():
            return False
        with self._connection() as connection:
            return connection.execute(
                "SELECT 1 FROM memories WHERE project=? AND status='active' "
                "AND (expires IS NULL OR julianday(expires)>julianday('now')) "
                "AND (json_extract(data,'$.scope')!='session' OR json_extract(data,'$.scope_value')=?) LIMIT 1",
                (project, sid)).fetchone() is not None

    def scan_active_memories(self, project, limit=2001):
        """召回的有界扫描；候选阶段不逐条读取证据，最终命中再统一回查。"""
        if not self.path.exists():
            return
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT data,status,updated FROM memories WHERE project=? AND status='active' "
                "AND (expires IS NULL OR julianday(expires)>julianday('now')) ORDER BY id LIMIT ?",
                (project, limit))
            for row in rows:
                data = json.loads(row[0])
                data.update(status=row[1], updated_at=row[2])
                yield Memory.from_dict(data)

    def recall_snapshot(self, project, memory_ids):
        """在同一读事务中取得当前正文与已完成的有效索引，拒绝混用新旧状态。"""
        ids = list(dict.fromkeys(memory_ids))
        if not ids or not self.path.exists():
            return {}
        if len(ids) > 120:
            raise ValueError("召回回查最多支持 120 条候选")
        with self._connection() as connection, connection:
            connection.execute("BEGIN")
            rows = connection.execute(
                "SELECT data,status,updated FROM memories WHERE project=? AND id IN ("
                + ",".join("?" for _ in ids) + ")", (project, *ids))
            memories = {m.id: m for m in (self._read_memory(connection, r) for r in rows)}
            indexes = self.current_indexes(connection, project, ids)
            return {mid: (memory, indexes.get(mid)) for mid, memory in memories.items()}

    def delete_memory(self, project: str, memory_id: str):
        if not self.path.exists():
            return
        with self._connection() as connection:
            with connection:
                connection.execute("DELETE FROM memory_sources WHERE project=? AND memory=?", (project, memory_id))
                connection.execute("DELETE FROM memories WHERE project=? AND id=?", (project, memory_id))

    def extraction_progress(self, project, sid):
        """返回连续游标及已提交的即时消息标记。"""
        if not self.path.exists():
            return 0, set()
        with self._connection() as connection:
            rows = connection.execute("SELECT batch,sequence FROM extraction WHERE project=? AND session=?",
                                      (project, sid)).fetchall()
        return max((r[1] for r in rows if r[0] == "cursor"), default=0), {r[0] for r in rows}

    @measured("commit")
    def commit_extraction(self, project, sid, batch, sequence, expected_cursor, changes, note=None, pending=None):
        """记忆变更、操作记录与进度一起提交；过时批次整体回滚。"""
        with self._connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if batch != "cursor" and connection.execute(
                "SELECT 1 FROM extraction WHERE project=? AND session=? AND batch=?", (project, sid, batch)).fetchone():
                return
            cursor = connection.execute(
                "SELECT sequence FROM extraction WHERE project=? AND session=? AND batch='cursor'", (project, sid)).fetchone()
            if (cursor[0] if cursor else 0) != expected_cursor:
                raise ValueError("提取进度已变化，请重新处理")
            if not connection.execute("SELECT 1 FROM sessions WHERE project=? AND id=?", (project, sid)).fetchone():
                raise ValueError("来源会话已清理")
            touched = set()
            audit = []
            for action, memory, target in changes:
                if memory.project_id != project:
                    raise ValueError("记忆项目不匹配")
                # 提交前再次检查证据，防止模型处理期间来源被清理。
                for source in memory.sources:
                    row = connection.execute("SELECT data FROM messages WHERE project=? AND session=? AND id=?",
                                             (project, sid, source.message_id)).fetchone()
                    if source.session_id != sid or not row:
                        raise MemoryValidationError("invalid_evidence", "提取来源无效")
                    record = json.loads(row[0])
                    if record["origin"] != "interaction" or source.excerpt not in (record["message"].get("content") or ""):
                        raise MemoryValidationError("invalid_evidence", "证据不支持提取结果")
                if target:
                    row = connection.execute("SELECT data,status,updated FROM memories WHERE project=? AND id=?",
                                             (project, target.id)).fetchone()
                    current = self._read_memory(connection, row) if row else None
                    if target.id in touched:
                        raise MemoryValidationError("duplicate_target_operation", "同一批次重复修改目标")
                    if current is None or current.to_dict() != target.to_dict():
                        raise MemoryValidationError("stale_revision", "目标记忆已变化，请重新比较")
                    touched.add(target.id)
                if action == "NOOP":
                    if not target:
                        raise MemoryValidationError("invalid_target", "去重操作缺少目标")
                    audit.append({"action": "NOOP", "target": target.id, "after": None})
                    continue
                evidence_time = self._evidence_time(connection, memory)
                if evidence_time:
                    memory.evidence_at = evidence_time.isoformat()
                if target:
                    self._replacement_target(connection, memory, target.id)
                    target_time = self._evidence_time(connection, target) or datetime.fromisoformat(target.updated_at)
                    if evidence_time is None or evidence_time < target_time or (
                            evidence_time == target_time and not self._later_in_session(connection, memory, target)):
                        # 旧批次不能推翻较新约定；保留候选并推进批次，避免永久重试。
                        audit.append({"action": "DEFER", "target": target.id, "reason": "证据早于或无法证明晚于当前约定"})
                        action, target = "ADD", None
                        memory.status, memory.verification, memory.supersedes = "candidate", "unverified", None
                # 在同一写事务中重新去重，覆盖提取期间其他会话新增的记忆。
                peers = connection.execute("SELECT data,status,updated FROM memories WHERE project=? "
                                           "AND status IN ('active','candidate')", (project,)).fetchall()
                duplicate = False
                for peer in (self._read_memory(connection, row) for row in peers):
                    if (peer.scope, peer.scope_value) != (memory.scope, memory.scope_value):
                        continue
                    if action == "ADD" and peer.key == memory.key and peer.content.strip() == memory.content.strip():
                        duplicate = True
                        break
                    if (peer.status == "active" and memory.status == "active" and memory.key
                            and peer.key == memory.key
                            and not (peer.cardinality == memory.cardinality == "multiple")):
                        if action == "ADD":
                            memory.status, memory.verification = "candidate", "unverified"
                        elif target and peer.id != target.id:
                            raise MemoryValidationError("stale_revision", "同范围出现了新的有效约定，请重新比较")
                if duplicate:
                    audit.append({"action": "NOOP", "reason": "已有相同记忆"})
                    continue
                if action == "INVALIDATE":
                    evidence = memory.sources
                    memory = copy.deepcopy(target)
                    memory.sources = (memory.sources + evidence)[-20:]
                    memory.status = "invalid"
                    memory.revision += 1
                    memory.updated_at = now()
                    memory.evidence_at = evidence_time.isoformat() if evidence_time else memory.evidence_at
                self._write_memory(connection, memory)
                audit.append({"action": action, "memory": memory.id, "target": target.id if target else None,
                              "before": target.to_dict() if target else None, "after": memory.to_dict()})
            pending_result = self._apply_pending(connection, project, sid, pending) if pending else None
            self._audit(connection, project, sid, {"batch": batch, "through": sequence, "note": note,
                                                 "operations": audit, "pending": pending_result})
            connection.execute("DELETE FROM extraction_failures WHERE project=? AND session=?", (project, sid))
            raw = encoded([])
            connection.execute("INSERT OR REPLACE INTO extraction VALUES (?,?,?,?,?,?)",
                               (project, sid, batch, sequence, raw.decode(), len(raw) + 256))
            if batch == "cursor":
                connection.execute("DELETE FROM extraction WHERE project=? AND session=? AND batch!='cursor' AND sequence<=?",
                                   (project, sid, sequence))
            self._check_capacity(connection)
        return audit

    def _audit(self, connection, project, sid, event):
        """进度与审计分离；每项目最多保留 1000 条，清理时同时应用时间期限。"""
        raw = encoded(event)
        connection.execute("INSERT INTO memory_audit VALUES (?,?,?,?,?,?)",
                           (uuid4().hex, project, sid, now(), raw.decode(), len(raw) + 256))
        connection.execute("DELETE FROM memory_audit WHERE project=? AND id NOT IN "
                           "(SELECT id FROM memory_audit WHERE project=? ORDER BY created DESC,id DESC LIMIT 1000)",
                           (project, project))

    def extraction_result(self, project, sid, message_id):
        """读取指定来源的历史提交回执，不把其他会话的审计作为本次结果。"""
        if not self.path.exists():
            return None
        with self._connection() as connection:
            row = connection.execute(
                "SELECT data FROM memory_audit WHERE project=? AND session=? "
                "AND json_extract(data,'$.batch')=? ORDER BY created DESC LIMIT 1",
                (project, sid, message_id)).fetchone()
        return json.loads(row[0]) if row else None

    def memory_events(self, project, limit=20):
        if not self.path.exists():
            return []
        with self._connection() as connection:
            return [json.loads(r[0]) for r in connection.execute(
                "SELECT data FROM memory_audit WHERE project=? ORDER BY created DESC LIMIT ?", (project, min(limit, 100)))]

    def extraction_failure(self, project, sid, error=None):
        """持久化重试退避，重启也不会对同一失败批次反复请求模型。"""
        import time
        if not self.path.exists():
            return None
        with self._connection() as connection, connection:
            row = connection.execute("SELECT attempts,retry_at,data FROM extraction_failures WHERE project=? AND session=?",
                                     (project, sid)).fetchone()
            if error is None:
                return dict(row) if row else None
            attempts = (row[0] if row else 0) + 1
            detail = str(error).encode("utf-8")[:2048].decode("utf-8", errors="ignore")
            connection.execute("INSERT OR REPLACE INTO extraction_failures VALUES (?,?,?,?,?,?)",
                               (project, sid, attempts, time.time() + min(300, 2 ** min(attempts, 8)), detail, len(detail.encode()) + 256))
            self._check_capacity(connection)

    def review_memory(self, project, memory_id, action):
        """显式人工审核仍检查同范围冲突；所有修改与审计共同提交。"""
        if action not in {"confirm", "reject", "invalidate"}:
            raise ValueError("未知审核操作")
        with self._connection() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT data,status,updated FROM memories WHERE project=? AND id=?",
                                     (project, memory_id)).fetchone()
            if not row:
                raise ValueError("当前项目中没有该记忆")
            memory = self._read_memory(connection, row)
            before = memory.to_dict()
            if action == "confirm":
                if memory.status != "candidate":
                    raise ValueError("只能确认候选记忆")
                rows = connection.execute("SELECT data,status,updated FROM memories WHERE project=? AND status='active'", (project,)).fetchall()
                for other in (self._read_memory(connection, r) for r in rows):
                    if (memory.key and (other.scope, other.scope_value, other.key) == (memory.scope, memory.scope_value, memory.key)
                            and not (other.cardinality == memory.cardinality == "multiple")):
                        if other.id != memory.supersedes:
                            raise ValueError("存在同范围有效约定，请先明确撤销旧约定")
                memory.status, memory.verification = "active", "user_confirmed"
            else:
                memory.status = "invalid"
            memory.revision += 1
            memory.updated_at = now()
            memory.evidence_at = memory.updated_at  # 人工审核是此刻明确给出的新决定。
            self._write_memory(connection, memory)
            self._audit(connection, project, "manual", {"action": action, "before": before, "after": memory.to_dict()})
            self._check_capacity(connection)
            return memory

    def related_memories(self, project, candidates):
        """逐页比较，不把全库读入内存；按事实键、主题及正文相似度选择候选。"""
        from difflib import SequenceMatcher
        best = []
        offset = 0
        while True:
            page = self.list_memories(project, limit=100, offset=offset)
            for memory in page:
                if memory.status not in {"active", "candidate"}:
                    continue
                score = max((
                    4 * bool(c.key and c.key == memory.key)
                    + 2 * bool(c.topic and c.topic == memory.topic)
                    + bool(c.subject and c.subject != "unknown" and c.subject == memory.subject)
                    + SequenceMatcher(None, c.content, memory.content).ratio()
                    for c in candidates if memory.scope != "session"
                    or any(source.session_id == memory.scope_value for source in c.sources)
                ), default=0)
                if score:
                    best.append((score, memory.id, memory))
            best.sort(key=lambda item: (item[0], item[1]), reverse=True)
            best = best[:20]
            if len(page) < 100:
                return [item[2] for item in best]
            offset += len(page)
