"""Agent 工具调用边界；不把字符串检查宣称为操作系统级 shell 沙箱。"""
import json
from pathlib import Path


def deny_tool(tools, name, arguments, store_path, private_dir):
    # 语义分类不授予或撤销工具权限；计划模式、用户授权仍由执行入口检查。
    if name not in {t.name for t in tools}:
        return "未注册的工具不能执行。"
    if name in {"memory_search", "memory_update"}:
        return None  # 绑定的记忆服务自行校验来源和作用域，不走通用文件访问。
    from ..tools.bash import get_tracked_cwd
    cwd = Path(get_tracked_cwd() or Path.cwd()).resolve()
    roots = {Path(private_dir).resolve()}
    state = Path(store_path).resolve()
    databases = {state, state.with_name(state.stem + ".diagnostics.sqlite3")}
    files = {Path(str(db) + suffix) for db in databases for suffix in ("", "-wal", "-shm", "-journal")}
    def protected(path):
        # 自定义数据库可以与源码同目录，不能把父目录的普通文件全部封禁。
        return path in files or any(path == root or root in path.parents for root in roots)
    for key in ("file_path", "path", "directory", "cwd"):
        value = arguments.get(key)
        if isinstance(value, str):
            path = Path(value).expanduser()
            if protected((cwd / path).resolve()):
                return "拒绝通用工具直接访问内部数据目录，请使用程序提供的记忆管理接口。"
    # 文件内容和检索问题不是访问路径，不能因为其中提及数据库名称就阻止普通开发。
    if name in {"read_file", "write_file", "edit_file", "todo_write", "web_search"}:
        return None
    # 拦截直接写出的内部路径；任意脚本的间接文件访问需要独立进程沙箱才能全面限制。
    raw = json.dumps(arguments, ensure_ascii=False).replace("\\", "/").casefold()
    markers = {str(root).replace("\\", "/").casefold() for root in roots}
    markers.update({Path(private_dir).name.casefold(), *(path.name.casefold() for path in files)})
    if any(marker and marker in raw for marker in markers) or (name == "bash" and protected(cwd)):
        return "拒绝通用工具访问内部记忆存储。失败重试和维护必须经过记忆服务。"
    return None
