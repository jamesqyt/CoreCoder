"""有界运行诊断：只记录固定类别、计数和耗时，不接收正文、路径或异常消息。"""
import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager, closing
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from uuid import uuid4

from .result import MemoryResult
from .errors import MemoryModelError

_ACTIVE = ContextVar("memory_diagnostic", default=None)
_METRIC = ContextVar("memory_diagnostic_metric", default=None)
_STAGES = {"chat", "process", "command", "recall", "extract", "decide", "memory_api", "commit",
           "keyword_search", "query_embedding", "vector_search", "inject", "index_sync", "answer", "tools", "session_save", "recovery"}
_STATUSES = {"ok", "failed", "deferred", "skipped", "committed", "candidate", "partial", "unchanged", "degraded", "needs_clarification", "cancelled"}
_COUNTERS = {"format_retries", "validation_retries", "matched", "injected", "invalidated", "budget_skipped", "index_jobs", "index_backoff", "index_lock_skips", "memory_requests", "parameter_retries"}
_ACTIONS = {"ADD", "REPLACE", "INVALIDATE", "NOOP", "DEFER"}
_MAX_ROWS, _MAX_RECORD_BYTES, _MAX_PAGES = 32, 6144, 96


def error_category(exc):
    # 模型边界只保留异常类型，诊断仍沿用原来的超时和连接分类。
    name = exc.code if isinstance(exc, MemoryModelError) else type(exc).__name__
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return "interrupted"
    if isinstance(exc, TimeoutError) or name in {"TimeoutError", "APITimeoutError", "ReadTimeout", "ConnectTimeout"}:
        return "timeout"
    if isinstance(exc, json.JSONDecodeError):
        return "format"
    if isinstance(exc, ConnectionError):
        return "remote"
    if isinstance(exc, (sqlite3.Error, OSError)) or name == "StorageFullError":
        return "storage"
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return "validation"
    if name in {"APIConnectionError", "APIError", "BadRequestError", "RateLimitError", "MemoryServiceError"}:
        return "remote"
    return "unknown"


def failure(exc):
    metric = _METRIC.get()
    if metric is not None:
        metric["status"] = "failed"
        category = error_category(exc)
        metric["errors"][category] = metric["errors"].get(category, 0) + 1



def recovered():
    """标明阶段经过重试后完成，而不是把已恢复的格式错误显示为最终失败。"""
    metric = _METRIC.get()
    if metric is not None and metric["errors"]:
        metric["status"] = "degraded"

def count(name, value=1):
    trace = _ACTIVE.get()
    if trace is not None and name in _COUNTERS and type(value) is int and value >= 0:
        trace["counters"][name] = min(1000000, trace["counters"].get(name, 0) + value)


@contextmanager
def span(stage):
    trace = _ACTIVE.get()
    metric = {"status": "ok", "errors": {}}
    if trace is None or stage not in _STAGES:
        yield metric
        return
    started = time.perf_counter()
    token = _METRIC.set(metric)
    try:
        yield metric
    except BaseException as exc:
        if not metric["errors"]:
            failure(exc)
        raise
    finally:
        _METRIC.reset(token)
        row = trace["stages"].setdefault(stage, {"calls": 0, "elapsed_ms": 0, "outcomes": {}, "errors": {}})
        row["calls"] += 1
        row["elapsed_ms"] = round(row["elapsed_ms"] + (time.perf_counter() - started) * 1000, 3)
        status = metric["status"] if metric["status"] in _STATUSES else "failed"
        row["outcomes"][status] = row["outcomes"].get(status, 0) + 1
        for key, value in metric["errors"].items():
            row["errors"][key] = row["errors"].get(key, 0) + value


def measured(stage):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with span(stage):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


def recorded(stage):
    """MemoryService 入口复用当前交互追踪；独立调用时自动建立追踪。"""
    def decorate(fn):
        @wraps(fn)
        def wrapped(self, project, *args, **kwargs):
            sid = args[0] if args else kwargs.get("sid", kwargs.get("session_id"))
            command = args[1] if len(args) > 1 else kwargs.get("command", "")
            # 查看和清空诊断本身不生成记录，避免清空后又出现一条新记录。
            if stage == "command" and command.split()[:1] == ["diagnostics"]:
                return fn(self, project, *args, **kwargs)
            with self.diagnostics.trace(project, sid, stage):
                with span(stage) as metric:
                    result = fn(self, project, *args, **kwargs)
                    if isinstance(result, MemoryResult):
                        metric["status"] = result.status
                        trace = _ACTIVE.get()
                        for operation in result.operations:
                            action = operation.get("action")
                            if action in _ACTIONS:
                                trace["actions"][action] = trace["actions"].get(action, 0) + 1
                    elif getattr(result, "degraded", False) is True:
                        metric["status"] = "degraded"
                    return result
        return wrapped
    return decorate


class Diagnostics:
    """独立小型 SQLite 环形记录，不挤占事实库预算，也不写入用户目录。"""
    def __init__(self, state_path):
        self.path = state_path.with_name(state_path.stem + ".diagnostics.sqlite3")
        self.last = None
        self.storage_error = None

    @staticmethod
    def _key(value):
        return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]

    @contextmanager
    def trace(self, project, sid, operation):
        if _ACTIVE.get() is not None:
            yield
            return
        record = {"id": uuid4().hex, "created": datetime.now(timezone.utc).isoformat(),
                  "session": self._key(sid), "operation": operation if operation in _STAGES else "process",
                  "elapsed_ms": 0, "stages": {}, "counters": {}, "actions": {}}
        started = time.perf_counter()
        token = _ACTIVE.set(record)
        try:
            yield
        finally:
            _ACTIVE.reset(token)
            record["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
            project_key = self._key(project)
            self.last = (project_key, record)
            try:
                self._save(project_key, record)
            except Exception as exc:
                self.storage_error = error_category(exc)

    def _save(self, project, record):
        self.storage_error = None
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        if len(raw.encode("utf-8")) > _MAX_RECORD_BYTES:
            self.storage_error = "record_limit"
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=.1)) as c, c:
                c.execute("PRAGMA page_size=4096")
                c.execute(f"PRAGMA max_page_count={_MAX_PAGES}")
                c.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, project TEXT NOT NULL, created TEXT NOT NULL, data TEXT NOT NULL)")
                c.execute("BEGIN IMMEDIATE")
                c.execute("DELETE FROM traces WHERE id NOT IN (SELECT id FROM traces ORDER BY created DESC,id DESC LIMIT ?)", (_MAX_ROWS - 1,))
                c.execute("INSERT INTO traces VALUES (?,?,?,?)", (record["id"], project, record["created"], raw))
        except Exception as exc:
            # 诊断不得拖垮主流程；只保留固定分类，不保存可能带密钥的异常正文。
            self.storage_error = error_category(exc)

    def read(self, project, limit=5):
        if type(limit) is not int or not 1 <= limit <= _MAX_ROWS:
            raise ValueError("诊断条数必须在 1 到 32 之间")
        records, error = [], None
        if self.path.exists():
            try:
                with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=.1)) as c:
                    records = [json.loads(row[0]) for row in c.execute("SELECT data FROM traces WHERE project=? ORDER BY created DESC,id DESC LIMIT ?", (self._key(project), limit))]
            except Exception as exc:
                error = error_category(exc)
        last = self.last
        return {"records": records, "storage_error": error or self.storage_error,
                "latest_unsaved": last[1] if self.storage_error and last and last[0] == self._key(project) else None,
                "retention": {"max_records": _MAX_ROWS, "max_database_bytes": _MAX_PAGES * 4096},
                "timing": "阶段耗时包含嵌套阶段，请勿相加；总耗时不包含诊断落盘。"}

    def clear(self, project):
        if self.path.exists():
            with closing(sqlite3.connect(self.path, timeout=.1)) as c, c:
                c.execute("DELETE FROM traces WHERE project=?", (self._key(project),))
        if self.last and self.last[0] == self._key(project):
            self.last = self.storage_error = None
        return {"cleared": True}
