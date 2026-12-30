"""Create an isolated environment on first use. Serve the compiled UI locally."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"


def prepare_environment():
    if sys.version_info < (3, 11):
        raise SystemExit("请安装 64 位 Python 3.11 或 3.12 后再试。")
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("正在建立项目独立环境…", flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    command = [str(python), "-X", "utf8", "-m", "pip", "install",
               "--disable-pip-version-check", "-r", "requirements-demo.txt"]
    # With all requirements installed, pip checks locally without a network request.
    local = subprocess.run(command + ["--no-index"], cwd=ROOT, capture_output=True)
    if local.returncode:
        print("正在安装演示依赖，首次运行需要联网…", flush=True)
        result = subprocess.run(command + ["--retries", "1"], cwd=ROOT)
        if result.returncode:
            print("当前软件源不可用，正在重试官方 PyPI…", flush=True)
            subprocess.run(command + ["--index-url", "https://pypi.org/simple"], cwd=ROOT, check=True)
    return str(python)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="运行测试，完成后退出")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not (ROOT / "frontend/dist/index.html").is_file():
        raise SystemExit("缺少前端构建文件。请完整解压项目，或在 frontend 中运行 npm ci 和 npm run build。")
    python = prepare_environment()
    if args.check:
        cmd = ["-m", "unittest", "discover", "-s", "tests", "-v"]
    else:
        cmd = ["src/web_server.py", "--host", "127.0.0.1", "--port", str(args.port)]
        if not args.no_browser:
            cmd += ["--open-browser"]
    return subprocess.call([python, "-X", "utf8", "-u", *cmd], cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
