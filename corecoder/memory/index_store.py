"""索引任务的 SQLite 部分；触发器覆盖所有记忆变更并与原事务共同提交。"""

import json
import hashlib
import time
import os
from contextlib import contextmanager


def index_identity(config, version, dimension):
    """写入与召回复用同一索引身份；地址、集合或向量空间变化都会导致索引变化。"""
    # 得到Qdant的相关数据
    location = {"url": config.qdrant_url.rstrip("/"), 
                "collection": config.collection,
                "version": version, 
                "dimension": dimension
            }
    # 创建index_targets表需要的target
    target = hashlib.sha256(json.dumps(location, sort_keys=True).encode()).hexdigest()[:24]
    return target, location

# 这三张表都是 SQLite 中管理“记忆与 Qdrant 同步关系”的表
# index_targets：项目当前使用哪套索引
#   项目使用的Qdant节点、集合、enmbedding模型计算成target，然后和项目绑定

# index_changes：每条记忆当前是哪一代
#   记忆A会生成一个代次generation标记，改变时标记也会变

# index_entries：具体上传、删除记录和待办事项
#   保存具体的同步工作，以及当前有效索引的完成记录：用来表示本地上传到Qdant的记忆状态（成功与否）

#-----------------一次记忆更新，但是数据库和嵌入模型不变----------------
# index_targets相关内容不变、index_changes的代次generation更新、index_entries出现需要删除和更新的代次
INDEX_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS index_targets (project TEXT PRIMARY KEY, target TEXT NOT NULL, bytes INTEGER NOT NULL DEFAULT 256);
CREATE TABLE IF NOT EXISTS index_changes (
    project TEXT NOT NULL, memory TEXT NOT NULL, generation TEXT NOT NULL,
    bytes INTEGER NOT NULL DEFAULT 256, PRIMARY KEY(project,memory));
CREATE TABLE IF NOT EXISTS index_entries (
    project TEXT NOT NULL, memory TEXT NOT NULL, generation TEXT NOT NULL,
    target TEXT NOT NULL, location TEXT NOT NULL, action TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
    retry_at REAL NOT NULL DEFAULT 0, error TEXT, bytes INTEGER NOT NULL,
    PRIMARY KEY(project,memory,generation,target));
DROP TRIGGER IF EXISTS memory_index_insert;
DROP TRIGGER IF EXISTS memory_index_update;
DROP TRIGGER IF EXISTS memory_index_delete;
CREATE TRIGGER memory_index_insert AFTER INSERT ON memories BEGIN
    INSERT OR REPLACE INTO index_changes(project,memory,generation)
    VALUES(NEW.project,NEW.id,lower(hex(randomblob(16))));
    UPDATE index_entries SET action='delete',state='pending',retry_at=0
    WHERE project=NEW.project AND memory=NEW.id AND action='upsert';
END;
CREATE TRIGGER IF NOT EXISTS memory_index_update AFTER UPDATE ON memories
WHEN OLD.data != NEW.data OR OLD.status != NEW.status OR OLD.expires IS NOT NEW.expires BEGIN
    INSERT OR REPLACE INTO index_changes(project,memory,generation)
    VALUES(NEW.project,NEW.id,lower(hex(randomblob(16))));
    UPDATE index_entries SET action='delete',state='pending',retry_at=0
    WHERE project=NEW.project AND memory=NEW.id AND action='upsert';
END;
CREATE TRIGGER IF NOT EXISTS memory_index_delete AFTER DELETE ON memories BEGIN
    INSERT OR REPLACE INTO index_changes(project,memory,generation)
    VALUES(OLD.project,OLD.id,lower(hex(randomblob(16))));
    UPDATE index_entries SET action='delete',state='pending',retry_at=0
    WHERE project=OLD.project AND memory=OLD.id AND action='upsert';
END;
INSERT OR IGNORE INTO index_changes(project,memory,generation)
    SELECT project,id,lower(hex(randomblob(16))) FROM memories;
PRAGMA user_version=5;
COMMIT;
"""


class IndexStore:
    @contextmanager
    def index_lock(self):
        """同一数据库只允许一个进程访问；锁忙立即跳过，进程退出由系统释放。

        使用固定的小文件，不能删除锁文件，否则并发进程可能锁住不同文件。
        记忆写入仍可并发，原有代次检查负责撤销上传期间发生的修改。
        """
        with self.path.with_suffix(self.path.suffix + ".index.lock").open("a+b") as stream:
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            acquired = False
            try:
                try:
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except (BlockingIOError, PermissionError):
                    pass
                yield acquired
            finally:
                if acquired:
                    stream.seek(0)
                    if os.name == "nt":
                        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def prune_index(connection):
        """ 删除标记中显示‘删除的’的任务；失败、待办和有效索引必须保留。"""
        connection.execute("DELETE FROM index_entries WHERE action='delete' AND state='done'")
        connection.execute("DELETE FROM index_changes WHERE NOT EXISTS(SELECT 1 FROM memories m "
                           "WHERE m.project=index_changes.project AND m.id=index_changes.memory) "
                           "AND NOT EXISTS(SELECT 1 FROM index_entries e WHERE e.project=index_changes.project "
                           "AND e.memory=index_changes.memory)")
        connection.execute("DELETE FROM index_targets WHERE NOT EXISTS(SELECT 1 FROM index_changes x "
                           "WHERE x.project=index_targets.project) AND NOT EXISTS(SELECT 1 FROM index_entries e "
                           "WHERE e.project=index_targets.project)")

    @staticmethod
    def current_indexes(connection, project, memory_ids):
        """ 仅接受当前目标、当前代次且已成功上传的索引。由调用者控制读事务。"""
        rows = connection.execute(
            "SELECT e.memory,e.generation,e.target,e.location FROM index_entries e "
            "JOIN index_changes x ON x.project=e.project AND x.memory=e.memory AND x.generation=e.generation "
            "JOIN index_targets t ON t.project=e.project AND t.target=e.target "
            "WHERE e.project=? AND e.action='upsert' AND e.state='done' AND e.memory IN ("
            + ",".join("?" for _ in memory_ids) + ")", (project, *memory_ids))
        return {row["memory"]: dict(row) for row in rows}

    def index_seed(self, project):
        with self._connection() as c, c:
            self.prune_index(c)
            c.execute("UPDATE memories SET status='invalid' WHERE project=? AND status='active' "
                      "AND expires IS NOT NULL AND julianday(expires)<=julianday('now')", (project,))
            row = c.execute("SELECT data,status,updated FROM memories WHERE project=? AND status='active' LIMIT 1", (project,)).fetchone()
            return self._read_memory(c, row) if row else None

    def prepare_index(self, project, target, location, limit=20):
        """ 为当前向量空间分批登记任务，旧空间清理任务保留原地址与维度。"""
        raw = json.dumps(location, ensure_ascii=False)
        with self._connection() as c, c:
            c.execute("BEGIN IMMEDIATE")
            previous = c.execute("SELECT target FROM index_targets WHERE project=?", (project,)).fetchone()
            if previous and previous[0] != target:
                c.execute("UPDATE index_changes SET generation=lower(hex(randomblob(16))) WHERE project=?", (project,))
                c.execute("UPDATE index_entries SET action='delete',state='pending',retry_at=0 WHERE project=? AND action='upsert'", (project,))
            c.execute("INSERT OR REPLACE INTO index_targets(project,target) VALUES(?,?)", (project, target))
            rows = c.execute("SELECT x.memory,x.generation FROM index_changes x JOIN memories m "
                             "ON m.project=x.project AND m.id=x.memory WHERE x.project=? AND m.status='active' "
                             "AND (m.expires IS NULL OR julianday(m.expires)>julianday('now')) "
                             "AND NOT EXISTS(SELECT 1 FROM index_entries e WHERE e.project=x.project "
                             "AND e.memory=x.memory AND e.generation=x.generation AND e.target=?) LIMIT ?",
                             (project, target, limit)).fetchall()
            for row in rows:
                c.execute("INSERT INTO index_entries(project,memory,generation,target,location,action,bytes) "
                          "VALUES(?,?,?,?,?,'upsert',?)", (project, *row, target, raw, len(raw.encode()) + 3072))
            self._check_capacity(c)

    def index_jobs(self, project, limit=4):
        if not self.path.exists():
            return []
        with self._connection() as c:
            return [dict(r) for r in c.execute("SELECT * FROM index_entries WHERE project=? AND state='pending' "
                    "AND retry_at<=? ORDER BY CASE action WHEN 'delete' THEN 0 ELSE 1 END, rowid LIMIT ?",
                    (project, time.time(), limit))]

    def index_current(self, job):
        with self._connection() as c:
            row = c.execute("SELECT x.generation,e.action FROM index_changes x JOIN index_entries e "
                            "ON e.project=x.project AND e.memory=x.memory WHERE e.project=? AND e.memory=? "
                            "AND e.generation=? AND e.target=?", self._index_key(job)).fetchone()
            return bool(row and row[0] == job["generation"] and row[1] == "upsert")

    @staticmethod
    def _index_key(job):
        return tuple(job[k] for k in ("project", "memory", "generation", "target"))

    def finish_index(self, job, error=None):
        """ 只确认自己处理的动作；旧上传不得确认后来产生的删除任务。"""
        with self._connection() as c, c:
            if error is None:
                c.execute("UPDATE index_entries SET state='done',error=NULL,attempts=0,retry_at=0 "
                          "WHERE project=? AND memory=? AND generation=? AND target=? AND action=?",
                          (*self._index_key(job), job["action"]))
                self.prune_index(c)
            else:
                delay = min(300, 2 ** min(job["attempts"] + 1, 8))
                c.execute("UPDATE index_entries SET attempts=attempts+1,retry_at=?,error=? "
                          "WHERE project=? AND memory=? AND generation=? AND target=? AND action=?",
                          (time.time() + delay, str(error)[:512], *self._index_key(job), job["action"]))

    def clear_index_failure(self, project):
        with self._connection() as c, c:
            c.execute("DELETE FROM extraction_failures WHERE project=? AND session='__index__'", (project,))

    def index_status(self, project):
        if not self.path.exists():
            return {"pending": 0, "done": 0, "errors": []}
        with self._connection() as c:
            counts = dict(c.execute("SELECT state,count(*) FROM index_entries WHERE project=? GROUP BY state", (project,)))
            waiting = c.execute("SELECT count(*) FROM index_changes x JOIN memories m ON m.project=x.project AND m.id=x.memory "
                                "WHERE x.project=? AND m.status='active' AND NOT EXISTS(SELECT 1 FROM index_entries e "
                                "WHERE e.project=x.project AND e.memory=x.memory AND e.generation=x.generation AND e.action='upsert')",
                                (project,)).fetchone()[0]
            errors = [dict(r) for r in c.execute("SELECT memory,action,error,attempts,retry_at FROM index_entries "
                      "WHERE project=? AND error IS NOT NULL LIMIT 20", (project,))]
            bootstrap = c.execute("SELECT attempts,retry_at,data FROM extraction_failures WHERE project=? AND session='__index__'", (project,)).fetchone()
            return {"pending": counts.get("pending", 0), "done": counts.get("done", 0),
                    "unregistered": waiting, "errors": errors, "initialization_error": dict(bootstrap) if bootstrap else None}

    def reindex(self, project):
        """ 新代次隔离迟到的旧任务；不删除其他项目或直接清空远程集合。"""
        with self._connection() as c, c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("DELETE FROM extraction_failures WHERE project=? AND session='__index__'", (project,))
            c.execute("UPDATE index_changes SET generation=lower(hex(randomblob(16))) WHERE project=?", (project,))
            c.execute("UPDATE index_entries SET action='delete',state='pending',retry_at=0 WHERE project=? AND action='upsert'", (project,))
            self._check_capacity(c)
