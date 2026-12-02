"""Run after installing the built wheel, not an editable checkout."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from importlib import metadata
from pathlib import Path, PurePosixPath


def main():
    wheel = Path(sys.argv[1]).resolve()
    checkout = Path(__file__).resolve().parent.parent
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="recallforge-wheel-") as work:
        try:
            # 在导入包前隔离配置，避免 .env 与本地会话影响安装验收。
            os.chdir(work)
            Path(".env").write_text("", encoding="utf-8")
            for key in list(os.environ):
                if key.startswith(("RECALLFORGE_", "EMBED_", "QDRANT_")) or key in {
                    "OPENAI_API_KEY", "OPENAI_BASE_URL", "DEEPSEEK_API_KEY", "PYTHONPATH",
                }:
                    os.environ.pop(key, None)
            os.environ["RECALLFORGE_DATA_DIR"] = str(Path(work) / ".recallforge-data")
            return verify(wheel, checkout, Path(work))
        finally:
            os.chdir(original_cwd)


def verify(wheel, checkout, work):
    import recallforge
    from recallforge.storage import data_dir

    package = Path(recallforge.__file__).resolve().parent
    assert not package.is_relative_to(checkout / "recallforge"), "checkout shadows the installed wheel"
    assert recallforge.__version__ == metadata.version("recallforge")
    with zipfile.ZipFile(wheel) as archive:
        sources = [name for name in archive.namelist() if name.startswith("recallforge/") and name.endswith(".py")]
        expected = {path.relative_to(checkout).as_posix() for path in (checkout / "recallforge").rglob("*.py")}
        assert set(sources) == expected and len(sources) == len(expected), "wheel source inventory differs"
        for name in sources:
            relative = PurePosixPath(name)
            assert ".." not in relative.parts
            assert (checkout / relative).read_bytes() == archive.read(name), name
            assert (package.parent / relative).read_bytes() == archive.read(name), name
    cli = shutil.which("recallforge")
    assert cli, "installed console entry point is missing"
    env = os.environ.copy()
    help_result = subprocess.run([cli, "--help"], cwd=work, env=env, capture_output=True, text=True, check=True)
    assert "recallforge" in help_result.stdout.lower()
    module_result = subprocess.run([sys.executable, "-I", "-m", "recallforge", "--version"],
                                   cwd=work, env=env, capture_output=True, text=True, check=True)
    assert module_result.stdout.strip() == f"recallforge {recallforge.__version__}"
    sessions = data_dir() / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "wheel-session.json").write_text(json.dumps({
        "id": "wheel-session",
        "model": "fixture-model",
        "saved_at": "2026-01-01 12:00:00",
        "messages": [{"role": "user", "content": "saved before the restart"}],
    }), encoding="utf-8")
    catalog = subprocess.run([cli, "--list-sessions"], cwd=work, env=env,
                             capture_output=True, text=True, check=True)
    assert "wheel-session" in catalog.stdout and "saved before the restart" in " ".join(catalog.stdout.split())
    # 包已从 site-packages 导入；此路径仅供测试夹具使用。
    sys.path.insert(0, str(checkout))
    import pytest

    result = int(pytest.main([
        "-q", "--import-mode=importlib", str(checkout / "tests/test_mcp_resources.py"),
        "--basetemp=" + str(work / "pytest"), "-o", "cache_dir=" + str(work / "cache"),
    ]))
    loaded = {name: Path(module.__file__).resolve() for name, module in list(sys.modules.items())
              if (name == "recallforge" or name.startswith("recallforge.")) and getattr(module, "__file__", None)}
    assert all(path.is_relative_to(package) for path in loaded.values()), loaded
    print(json.dumps({"version": recallforge.__version__, "wheelSha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                      "packageRoot": str(package), "matchingPythonFiles": len(sources),
                      "consoleExit": help_result.returncode, "moduleExit": module_result.returncode,
                      "sessionCatalogExit": catalog.returncode,
                      "resourceTestsExit": result}, indent=2))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
