"""检查 PyCharm/终端实际使用的 Python 和项目依赖。"""

import importlib.util
import sys

print("当前 Python：", sys.executable)
print("Python 版本：", sys.version.split()[0])

for name in ("numpy", "pandas", "matplotlib"):
    spec = importlib.util.find_spec(name)
    if spec is None:
        print(f"[缺少] {name}")
    else:
        module = __import__(name)
        print(f"[正常] {name} {getattr(module, '__version__', '')}")
