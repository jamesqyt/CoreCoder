"""有容量边界的本地状态存储；SQLite 是事实来源，向量索引独立维护。"""

import copy
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .memory.models import Memory, now
from .messages import MessageRecord, encoded
from .retention import RetentionPolicy
from .session import SessionState


class StorageFullError(RuntimeError):
    """预算耗尽，不能把未写入的数据报告为已保存。"""


class StateStore:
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
            if version not in (0, 1):
                raise ValueError("不支持的本地数据库版本，请使用对应版本程序")
            # 使用回滚日志与短事务，不产生持续增长的 WAL 文件。
            connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
            # 创建四张表：会话快照、交互记录、长期记忆、记忆和证据的关联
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
                PRAGMA user_version=1;
            """)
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
                   for table in ("sessions", "messages", "memories"))

    @staticmethod
    def _expire_session(connection, project, sid):
        connection.execute("UPDATE memory_sources SET availability='expired' WHERE project=? AND session=?", (project, sid))
        connection.execute("DELETE FROM messages WHERE project=? AND session=?", (project, sid))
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
                stale = connection.execute(
                    "SELECT project,id FROM memories WHERE status IN ('invalid','superseded') AND updated<?", (cutoff,)
                ).fetchall()
                for row in stale:
                    connection.execute("DELETE FROM memory_sources WHERE project=? AND memory=?", tuple(row))
                    connection.execute("DELETE FROM memories WHERE project=? AND id=?", tuple(row))
                connection.execute("UPDATE memories SET status='invalid' WHERE expires IS NOT NULL AND expires<?", (now(),))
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
        raw = memory.to_dict()
        sources = raw.pop("sources")
        size = len(encoded(memory.to_dict()))
        self.cleanup()
        with self._connection() as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute("SELECT data FROM memories WHERE project=? AND id=?", (memory.project_id, memory.id)).fetchone()
                if existing and json.loads(existing[0])["revision"] >= memory.revision:
                    raise ValueError("更新记忆需要递增修订号")
                if memory.supersedes and not connection.execute("SELECT 1 FROM memories WHERE project=? AND id=?",
                                                                (memory.project_id, memory.supersedes)).fetchone():
                    raise ValueError("被替代记忆不属于当前项目或不存在")
                if memory.supersedes:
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
                self._check_capacity(connection)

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

    def delete_memory(self, project: str, memory_id: str):
        if not self.path.exists():
            return
        with self._connection() as connection:
            with connection:
                connection.execute("DELETE FROM memory_sources WHERE project=? AND memory=?", (project, memory_id))
                connection.execute("DELETE FROM memories WHERE project=? AND id=?", (project, memory_id))
