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

## 下载和校验 UrbanSound8K 子集

课程需要做“鸣笛 / 非鸣笛”二分类，因此保留四类：

- 正样本：`car_horn` 汽车鸣笛
- 负样本：`engine_idling` 发动机怠速、`siren` 警笛、`air_conditioner` 空调

四类合计 3358 个 WAV（约 2.5 GiB），并保留官方 fold1–fold10 划分。

先安装依赖：

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

下载并校验四类：

```powershell
.\venv\Scripts\python.exe .\download_urbansound8k.py --classes car_horn,engine_idling,siren,air_conditioner --tag selected --data-home .\data\urbansound8k_selected --expected-bytes 2686411078
```

`--expected-bytes` 只用于进度页估算剩余时间，不参与校验。数据保存在 `data/urbansound8k_selected`，校验报告为 `outputs/urbansound8k_selected_validation.json`。脚本会按官方元数据筛选类别，逐个核对 soundata 官方索引中的 MD5，最后用筛选后的索引交给 soundata validator 校验。

只重新校验已有子集：

```powershell
.\venv\Scripts\python.exe .\download_urbansound8k.py --validate-only --classes car_horn,engine_idling,siren,air_conditioner --tag selected --data-home .\data\urbansound8k_selected
```

只下载 `car_horn` 时使用 `--classes car_horn --data-home .\data\urbansound8k_car_horn`；确实需要完整数据集时去掉 `--classes`、`--tag` 和 `--data-home` 即可。若还要加入其他负样本，可以在 `--classes` 中用逗号继续追加。

说明：soundata 的官方下载入口在当前网络下速度很慢，且旧的 `zenodo.org/record/...` 链接会返回 403；脚本因此从 Hugging Face 镜像读取文件，但仍使用 soundata 的官方索引做完整性校验。

## 提取特征并进行 10 折验证

数据下载完成后，先生成带类别标签和官方 fold 的清单：

```powershell
.\venv\Scripts\python.exe .\src\prepare_urbansound8k.py
```

再把音频统一转成单声道 16 kHz，按 1 秒分析窗、0.5 秒步长提取 13 维 MFCC 的均值和标准差：

```powershell
.\venv\Scripts\python.exe .\src\extract_urbansound8k_features.py
```

最后使用逻辑回归和类别权重进行 fold1–fold10 交叉验证：

```powershell
.\venv\Scripts\python.exe .\src\train_urbansound8k.py
```

特征缓存、窗口索引和每折鸣笛精确率/召回率分别保存在 `outputs/urbansound8k_features.npz`、`outputs/urbansound8k_feature_windows.csv` 和 `outputs/urbansound8k_cv_metrics.csv`。标准化只在每折训练数据上拟合。

## 下载进度可视化

下载运行时，另开终端执行：

```powershell
.\venv\Scripts\python.exe .\visualize_urbansound8k_progress.py --watch --data-home .\data\urbansound8k_selected --classes car_horn,engine_idling,siren,air_conditioner --tag selected --expected-bytes 2686411078 --title "UrbanSound8K 四类子集下载进度"
```

然后用浏览器打开 `outputs/urbansound8k_selected_progress.html`。页面每 60 秒自动刷新一次，显示总体完成度、平均速度、预计剩余时间、按声音类别和按 fold 的进度；下载结束并完成最终校验后会自动停止刷新。只看一次当前快照时去掉 `--watch` 即可。
