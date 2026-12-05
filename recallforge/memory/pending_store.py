"""有界的待澄清请求；只保存消息引用，不复制完整对话或直接执行旧计划。"""
import json
from datetime import datetime, timedelta, timezone

from .errors import MemoryValidationError
from .models import now
from ..messages import encoded


PENDING_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_pending (
    project TEXT NOT NULL, session TEXT NOT NULL, id TEXT NOT NULL,
    status TEXT NOT NULL, expires TEXT NOT NULL, updated TEXT NOT NULL,
    revision INTEGER NOT NULL, data TEXT NOT NULL, bytes INTEGER NOT NULL,
    PRIMARY KEY(project,session,id));
"""


class PendingStore:
    def pending_requests(self, project, sid):
        if not self.path.exists():
            return []
        with self._connection() as c:
            rows = c.execute("SELECT data FROM memory_pending WHERE project=? AND session=? "
                             "AND status='pending' AND expires>? ORDER BY updated LIMIT 8",
                             (project, sid, now())).fetchall()
        return [json.loads(row[0]) for row in rows]

    def load_pending(self, project, sid, pending_id):
        if not isinstance(pending_id, str) or not pending_id or len(pending_id) > 96:
            raise MemoryValidationError("invalid_pending", "待澄清请求编号无效")
        if not self.path.exists():
            raise MemoryValidationError("invalid_pending", "待澄清请求不存在")
        with self._connection() as c:
            row = c.execute("SELECT data,status,expires FROM memory_pending WHERE project=? AND session=? AND id=?",
                            (project, sid, pending_id)).fetchone()
        if not row:
            raise MemoryValidationError("invalid_pending", "待澄清请求不属于当前项目和会话")
        if row[1] != "pending":
            raise MemoryValidationError("pending_closed", "待澄清请求已经结束，不能重新执行")
        if row[2] <= now():
            raise MemoryValidationError("pending_expired", "待澄清请求已过期，请重新说明完整需求")
        return json.loads(row[0])

    def pending_records(self, project, sid, pending):
        """恢复真实来源；记录被清理时拒绝凭摘要重建证据。"""
        result = []
        from ..messages import MessageRecord
        with self._connection() as c:
            for source_id in pending["source_ids"]:
                row = c.execute("SELECT data FROM messages WHERE project=? AND session=? AND id=?",
                                (project, sid, source_id)).fetchone()
                if not row:
                    raise MemoryValidationError("invalid_evidence", "澄清所需的原始消息已清理，请重新说明需求")
                record = MessageRecord(**json.loads(row[0]))
                if record.origin != "interaction" or record.message["role"] != "user":
                    raise MemoryValidationError("invalid_evidence", "澄清来源不是用户原文")
                result.append(record)
        return result

    @staticmethod
    def prune_pending(c):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        c.execute("DELETE FROM memory_pending WHERE expires<=? OR (status!='pending' AND updated<?)", (now(), cutoff))

    def _apply_pending(self, c, project, sid, change):
        """与记忆操作、提取标记在同一事务中提交，防止确认重复或半份计划生效。"""
        data = dict(change["data"])
        identity, expected = data["id"], change["expected_revision"]
        row = c.execute("SELECT revision,status,expires FROM memory_pending WHERE project=? AND session=? AND id=?",
                        (project, sid, identity)).fetchone()
        if expected is None:
            if row:
                raise MemoryValidationError("stale_pending", "待澄清请求已存在")
            self.prune_pending(c)
            count = c.execute("SELECT COUNT(*) FROM memory_pending WHERE project=? AND session=? AND status='pending'",
                              (project, sid)).fetchone()[0]
            if count >= 8:
                raise MemoryValidationError("pending_limit", "当前会话待澄清请求过多，请先处理已有请求")
        elif not row or row[0] != expected or row[1] != "pending":
            raise MemoryValidationError("stale_pending", "待澄清请求已被其他操作处理，请重新读取")
        elif row[2] <= now():
            raise MemoryValidationError("pending_expired", "待澄清请求已过期")
        if data["status"] not in {"pending", "completed", "cancelled"}:
            raise MemoryValidationError("invalid_pending", "待澄清状态无效")
        if not 1 <= len(data["source_ids"]) <= 8 or len(set(data["source_ids"])) != len(data["source_ids"]):
            raise MemoryValidationError("pending_limit", "一次维护最多关联八条用户消息，请重新说明完整需求")
        if len(data["questions"]) > 8 or any(not isinstance(q, str) or not q.strip() or len(q.encode("utf-8")) > 512 for q in data["questions"]):
            raise MemoryValidationError("invalid_pending", "澄清问题超过预算")
        if len(data["targets"]) > 20:
            raise MemoryValidationError("pending_limit", "待澄清目标超过预算")
        for source_id in data["source_ids"]:
            record = c.execute("SELECT sequence,data FROM messages WHERE project=? AND session=? AND id=?",
                               (project, sid, source_id)).fetchone()
            if not record:
                raise MemoryValidationError("invalid_evidence", "待澄清来源已清理")
            message = json.loads(record[1])
            if message["origin"] != "interaction" or message["message"]["role"] != "user":
                raise MemoryValidationError("invalid_evidence", "待澄清来源不是用户原文")
            c.execute("INSERT OR IGNORE INTO extraction VALUES (?,?,?,?,?,?)",
                      (project, sid, source_id, record[0], "[]", 258))
        data["revision"] = 1 if expected is None else expected + 1
        data["updated_at"] = now()
        raw = encoded(data)
        if len(raw) > 16384:
            raise MemoryValidationError("pending_limit", "待澄清请求超过保存预算")
        c.execute("INSERT OR REPLACE INTO memory_pending VALUES (?,?,?,?,?,?,?,?,?)",
                  (project, sid, identity, data["status"], data["expires_at"], data["updated_at"],
                   data["revision"], raw.decode(), len(raw) + 256))
        return data
