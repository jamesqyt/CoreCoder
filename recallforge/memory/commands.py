"""记忆管理命令的分发；业务操作仍委托服务和存储接口。"""
import json


def execute_command(service, project, sid, command):
    parts = command.split()
    action = parts[0] if parts else "status"
    if action == "diagnostics":
        if parts == ["diagnostics", "clear"]:
            result = service.diagnostics.clear(project)
        elif len(parts) <= 2:
            result = service.diagnostics.read(project, int(parts[1]) if len(parts) == 2 else 5)
        else:
            raise ValueError("用法：/memory diagnostics [1-32|clear]")
        return json.dumps(result, ensure_ascii=False, indent=2)
    if action == "pending":
        return json.dumps([service._pending_view(p) for p in service.store.pending_requests(project, sid)],
                          ensure_ascii=False, indent=2)
    if action == "recall-status":
        status = service.recall_status if service._recall_scope and service._recall_scope[:2] == (project, sid) else {
            "state": "not_requested"}
        return json.dumps(status, ensure_ascii=False, indent=2)
    if action == "index-status":
        return json.dumps({**service.store.index_status(project), "last_error": service.index.last_error}, ensure_ascii=False)
    if action == "reindex":
        service.store.reindex(project)
        service.index.sync(project)
        return json.dumps(service.store.index_status(project), ensure_ascii=False)
    if action == "index-sync":
        service.index.sync(project)
        return json.dumps({**service.store.index_status(project), "last_error": service.index.last_error}, ensure_ascii=False)
    if action == "status":
        cursor, _ = service.store.extraction_progress(project, sid)
        return json.dumps({"through_sequence": cursor, "failure": service.store.extraction_failure(project, sid)}, ensure_ascii=False)
    if action == "retry":
        service.process(project, sid, force=True, retry=True)
        return service.last_error or "本批处理完成；可查看 status 确认进度"
    if action == "history":
        return json.dumps(service.store.memory_events(project), ensure_ascii=False, indent=2)
    if action == "list":
        return json.dumps([m.to_dict() for m in service.store.list_memories(project, limit=20)], ensure_ascii=False, indent=2)
    if action == "show" and len(parts) == 2:
        memory = service.store.load_memory(project, parts[1])
        return json.dumps(memory.to_dict() if memory else None, ensure_ascii=False, indent=2)
    if action in {"confirm", "reject", "invalidate"} and len(parts) == 2:
        memory = service.store.review_memory(project, parts[1], action)
        service.index.sync(project)
        return json.dumps(memory.to_dict(), ensure_ascii=False, indent=2)
    raise ValueError("用法：/memory diagnostics [1-32|clear]|pending|recall-status|index-status|index-sync|reindex|status|retry|history|list|show ID|confirm ID|reject ID|invalidate ID")
