# 汽车鸣笛检测课程设计（第一版）

这一版先用自动生成的演示录音检查完整流程，不需要先下载 UrbanSound8K。

演示录音包含 1 次长鸣、2 次间隔明显的短鸣和发动机怠速一样的背景声。

## 在 PyCharm 中运行

请先确认 PyCharm 使用的是项目自己的虚拟环境：

```text
D:\计算机软件综合课设\venv\Scripts\python.exe
```

在 PyCharm 中打开：

```text
File -> Settings -> Project -> Python Interpreter
```

选择上面的解释器。然后在 PyCharm 的 Terminal 中执行：

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果仍然提示缺少 `matplotlib`，先运行：

```powershell
python check_environment.py
```

第一行必须显示 `venv\Scripts\python.exe`。如果不是，说明当前运行配置实际使用了另一个 Python。除了项目解释器，还要检查 `Run -> Edit Configurations` 中 `generate_demo.py` 的 Python interpreter，确保它也指向 `venv\Scripts\python.exe`。

打开项目后，右键运行根目录下的 `generate_demo.py`。

运行成功后会生成：

- `data/demo/demo_30s.wav`：30 秒演示录音；
- `outputs/demo_waveform.png`：带红色检测区间的波形图；
- `outputs/demo_detection.csv`：检测结果表；
- `data/demo/demo_ground_truth.csv`：人工设定的正确答案。

要打开简单桌面界面，可以直接运行：

```powershell
python src/app.py
```

窗口中可以查看波形、查看每次鸣笛的时间，并选择一条鸣笛进行播放。

第一版跑通以后，再加入 UrbanSound8K 真实数据、10 组交叉验证和人工标注对比。
