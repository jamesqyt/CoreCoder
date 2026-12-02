r"""
启动位置                  | 识别的项目根目录  | 项目 ID |
`E:\RecallForge`            | `E:\RecallForge`   | A |
`E:\RecallForge\*\tools`    | `E:\RecallForge`   | A |
`E:\RecallForge\tests`      | `E:\RecallForge`   | A |
`E:\OtherProj`，          | `E:\OtherProjt`  | B |
项目身份与本地数据目录，不在导入时创建文件。
"""

import hashlib
import os
from pathlib import Path

from .config import _load_dotenv, project_env


def project_root(path: str | Path | None = None) -> Path:
    """从启动目录向上寻找项目所在的根目录。"""
    root = Path(path or Path.cwd()).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("项目目录不存在")
    return next((p for p in (root, *root.parents) if (p / ".git").exists()), root)


def project_id(path: str | Path | None = None) -> str:
    """本地副本各自隔离；移动项目目录后身份会改变。"""
    normalized = os.path.normcase(str(project_root(path)))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]  # 利用哈希生成本地项目副本的唯一ID。


def data_dir() -> Path:
    """ 确定项目的私有数据目录路径。"""
    _load_dotenv()
    root = project_root()
    configured = project_env("DATA_DIR", "").strip()
    path = Path(configured).expanduser() if configured else root / ".recallforge-data"
    return (root / path).resolve()
