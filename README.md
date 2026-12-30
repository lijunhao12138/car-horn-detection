# 汽车鸣笛检测与计数系统

当前版本沿用 MFCC 和 Log-Mel 两个逻辑回归模型。网页默认选择 60 维 MFCC，另一项为 80 维 Log-Mel。两者默认置信分数阈值均为 **0.80**，合并间隔 **0.50 秒**。分数经过规则调整，不能当作校准后的真实概率。

## 下载后运行

1. [下载 main 分支 ZIP](https://github.com/lijunhao12138/car-horn-detection/archive/refs/heads/main.zip) 并完整解压，也可以用 Git 克隆。建议解压到简短、可写的目录。
2. 安装 64 位 [Python 3.11](https://www.python.org/downloads/) 或 3.12。Windows 安装时勾选 **Add Python to PATH**。
3. **Windows 双击根目录的 `start.bat`**。首次启动会在 `.venv` 中安装演示依赖，需要联网。完成后浏览器自动打开。后续启动复用本地环境。运行期间请保留终端窗口，按 Ctrl+C 可关闭服务。

macOS 和 Linux 在项目目录运行 `python3 run_demo.py`。部分 Linux 系统还需要安装 `python3-venv` 和 `libsndfile1`。Windows 也可直接运行 `python run_demo.py`。

默认网址是 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。若端口已有服务，自动打开模式会改用空闲端口，实际网址以终端显示为准。服务器只监听本机。上传的文件保存在本机 `outputs/uploaded_audio/`，不提交到仓库；如果该目录因本机权限问题不可写，会自动改用项目根目录下的 `uploads/`。

项目已包含前端成品、两份训练好的权重、验收录音、对照报告及新增数据。**演示无需 Node.js、重新训练或下载整套 UrbanSound8K**。只从可信来源加载 joblib 权重。

## 演示与检查

1. 点「开始检测」。30 秒验收录音应检出一次长鸣、两次短鸣。点击事件可回放，点击「导出 CSV」保存清单。
2. 点击「更换录音」，类别选择「干扰声测试集」，可搜索「雨声」「警笛」「钻孔机」等。选中录音会直接检测。模型切换会重测，手动调整阈值或合并间隔后要点「重新检测」。
3. 在「实验结果」中查看背景触发、鸣笛命中、13 类干扰声明细和两种模型的逐折指标。

在项目根目录运行 `python run_demo.py --check` 可校验音频清单、网页资源、模型、上传接口和验收结果。仅启动服务可用 `python run_demo.py --no-browser --port 8766`。

### 随仓库分发的数据

| 目录 | 文件与用途 |
|---|---|
| [data/noise_train](data/noise_train) | 164 条 ESC-50 环境声，18 类，仅用于训练 |
| [data/noise_review](data/noise_review) | 88 条 ESC-50 和 18 条施工声，用于干扰测试 |
| [data/urbansound8k_selected](data/urbansound8k_selected) | 47 条原库复核录音及官方元数据。复核清单的 153 条记录包含这 47 条和上面的 106 条 |

共随此次更新分发 317 条 WAV。请阅读 [数据来源与许可](data/DATASETS.md)。完整四类训练库共 3358 条，只有重新训练或浏览全部原库时需要补齐。

## 十折结果

原版按历史代码及阈值重新拟合。每一折的测试录音只计一次，出现至少一个事件即记为触发。各组使用 UrbanSound8K 的官方分组。下表按 3358 条留出预测汇总，未把额外背景声计入测试分母。

| 指标 | MFCC 原版 | MFCC 优化后 | Log-Mel 原版 | Log-Mel 优化后 |
|---|---:|---:|---:|---:|
| 背景触发 / 2929 | 1113 | 178 | 366 | 139 |
| 鸣笛命中 / 429 | 336 | 352 | 312 | 352 |
| 短于 0.5 秒的鸣笛命中 / 79 | 0 | 51 | 0 | 58 |
| 至少 0.5 秒的鸣笛命中 / 350 | 336 | 301 | 312 | 294 |
| 精确率 | 23.2% | 66.4% | 46.0% | 71.7% |
| 召回率 | 78.3% | 82.1% | 72.7% | 82.1% |
| F1 | 35.8% | 73.4% | 56.4% | 76.5% |

短录音现在会镜像补齐，原版整段跳过。总体检出增加，同时较长录音中较弱的鸣笛更容易漏检。训练时按来源分组排除跨折切片，原版重算则保留原训练方式。参数开发中已查看过各折，表中数字用于项目对照。

## 同录音复测

| 项目 | MFCC 原权重 → 更新后 | Log-Mel 原权重 → 更新后 |
|---|---:|---:|
| 第 10 折背景触发 / 276 | 109 → 20 | 41 → 15 |
| 第 10 折鸣笛命中 / 33 | 26 → 28 | 26 → 27 |
| 独立于训练来源的干扰录音触发 / 106 | 77 → 16 | 45 → 21 |
| 第 10 折受控混合事件 F1 | 94.7% → 100% | 100% → 100% |

第 10 折中剩余的背景触发均为警笛标签。原权重在第 10 折上逐条实测，重拟合的原版 MFCC 在该折少触发 1 条。外部挑战集有 88 条 ESC-50 和 18 条施工声，包含经筛选的难例，未逐段人工复核。原库也只有整段类别标签，背景触发不等同于真实道路上的误报率。

网页使用第 1 至 9 折训练的权重。第 10 折已在开发时查看，仅用于验收。三种受控背景重复使用相同的三个鸣笛源，参考区间来自合成时的插入时间。按时间交并比至少 0.30 做一对一匹配，两种模型均命中 9/9，额外事件 0。合成结果不能直接外推到真实道路。

## 抗干扰处理

- 使用单声道 16 kHz、0.5 秒窗、0.25 秒步长。只在特征提取时做 160 Hz 高通和电平归一化，保留原始录音用于播放和能量判定。MFCC 包含 13 个系数的均值及标准差，差分沿时间轴计算。
- 将 164 条独立来源的 ESC-50 环境声作为低权重负样本，覆盖 18 类，基础权重为 0.25。训练用环境声、原库与干扰测试样本按 Freesound ID 隔离。ESC-50 采用 CC BY-NC 3.0，出处和逐条授权见 `data/noise_train/CITATION.txt`、`manifest.csv` 和 `esc50-license.txt`。
- 每折只在折内将较响的鸣笛窗与背景窗按 0、6、12 dB 混合。排除来源 106905 与 176638 的全部 12 条跨折切片参与训练和增强，保留其原测试位置。部署时共使用 1182 个增强窗。
- 降低鸣笛录音中低能量窗的权重。仅在训练分区内找出初次打分高于 0.55 的背景窗，将权重乘以 2.5，重新拟合同一个逻辑回归。原库候选在人工确认无鸣笛后可增加权重。额外的 106 条干扰测试样本始终不参与训练。
- 按相对底噪的能量上升、谐波与邻窗支持调整置信分数。通过能量门控且达到阈值的窗口才能触发事件，分数达到阈值 55% 的连续邻窗可以延伸已有区间。较长录音末尾不额外补窗。
- 在第 1 至 9 折上轮流留一折验证，比较背景权重 0.25、0.70，能量上升系数 1.2、1.4 和阈值 0.75、0.80、0.85。以录音级召回率至少 80% 为目标，在候选中按 F1 选择。MFCC 和 Log-Mel 的能量上升系数分别为 1.2 和 1.4。十折对照使用固定参数。

## 可选的完整训练

先运行一次 `python run_demo.py --check`。下面的 Windows PowerShell 命令会安装训练依赖，补齐约 2.7 GB 的原库，校验数据并重新训练。需联网访问原始数据源。训练成功后将更新两个权重和报告。macOS / Linux 可将 `.\.venv\Scripts\python.exe` 换成 `./.venv/bin/python` 并使用正斜线。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 .\download_urbansound8k.py --classes car_horn,engine_idling,siren,air_conditioner --tag selected --data-home .\data\urbansound8k_selected --expected-bytes 2686411078
.\.venv\Scripts\python.exe -X utf8 .\src\prepare_urbansound8k.py
.\.venv\Scripts\python.exe -X utf8 .\src\download_training_noise.py --verify
.\.venv\Scripts\python.exe -X utf8 .\src\train_noise.py
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

- 若需恢复复核音频包，用 `src/import_noise.py 路径\Horn-noise.zip`。可另传 `--reviews 路径\horn-review.csv` 导入人工复核。缺少训练用环境声时，使用 `src/download_training_noise.py` 不带 `--verify` 下载并校验。
- `src/train_noise.py` 自动刷新特征缓存。`outputs/noise_report.json` 记录当前实验，`outputs/noise_cv_mfcc.csv` 和 `outputs/noise_cv_logmel.csv` 保存逐条预测。
- 如需复核参数选择，可在训练后运行 `src/validate_noise_settings.py`。开发折的 24 组对照写入 `outputs/noise_settings_dev.csv`，不会改动网页权重。
- `src/noise_baseline.py --model-dir 原版权重目录` 用两个原版文件重算第 10 折和干扰集，拒绝新版文件。`src/compare_noise_cv.py` 可在缓存准备后复现原版十折统计，输出 `outputs/noise_cv_baseline.json`。更新原版统计后重跑训练以同步报告。
- 修改网页源码后在 `frontend` 目录运行 `npm.cmd run build`。更新权重后重启服务，刷新浏览器。
- 原版 `src/finalize_logmel.py` 会覆盖当前权重，仅用于历史复现。原始说明保留在下方。

<details>
<summary>原版项目说明与历史实验记录</summary>

## 汽车鸣笛检测课程设计（原版）

默认演示模型（对齐课设要求）：**Fold1–9 训练的 MFCC 特征族逻辑回归**（13 维 MFCC 均值/标准差 + 一阶差分 + 4 个频谱统计量，共 60 维），门槛 **0.25**、合并间隔 **0.50 秒**，并启用 **静音尾音能量过滤**。
改进对比模型：**Fold1–9 训练的 Log-Mel 逻辑回归**（40 维均值/标准差，共 80 维），门槛 **0.70**、合并间隔 **0.50 秒**，同样启用静音能量过滤。
两个模型都可在网页演示的「演示模型」区域切换；切换后门槛与合并间隔自动更新，并对当前录音重新检测。
最终验收录音：`outputs/final_demo_fold10.wav`（30 秒，2.5 秒长鸣 + 0.9 秒和 0.7 秒短鸣）。

> **测试历史声明**：Fold10 在开发过程中被多次查看，并用于模型/特征对照。因此本 README 中的 Fold10 和 30 秒验收数字都只是课程验收结果，不是无偏泛化估计。两个模型权重都只用 Fold1–9 训练。

## 当前结果

| 测试 | MFCC 主模型（门槛 0.25，60 维） | Log-Mel 对比模型（门槛 0.70，80 维） |
|---|---|---|
| 30 秒验收录音（Fold10 clean） | 3/3 命中，0 误报 | 3/3 命中，0 误报 |
| Fold10 三种受控混合（9 事件） | 9/9 命中，1 误报，F1 0.947（clean 3/3、警笛 3/3 + 1 误报、发动机/空调 3/3） | 9/9 命中，0 误报，F1 1.000 |
| Fold10 窗口级弱标签 | precision 21.7%，recall 80.4%（门槛低，仅作诊断） | precision 57.8%，recall 77.9%，F1 66.3% |
| 旧 30 秒录音（历史产物） | 2/3 命中 | 2/3 命中 |

MFCC 主模型门槛 0.25 / 合并间隔 0.50 由开发折 Fold1–9 按事件级规则选出（最小事件召回 ≥ 0.9、事件 F1 最大、误报/分钟最少；开发折事件 F1 0.951、误报 0.30 次/分钟），Fold10 未参与门槛选择。
Log-Mel 对比模型沿用开发折固定工作点 0.70 / 0.50（开发折事件 F1 0.670）。
加静音能量过滤前，MFCC 主模型 Fold10 事件为 6/9、5 误报、F1 0.600；Log-Mel 为 9/9、1 误报、F1 0.947。
窗口级指标仍使用整段弱标签，只能作诊断；事件级结果来自受控混合录音，不能代表真实道路。
静音门槛是开发选择完成后加入的后处理修复；下方开发阶段表保留门槛前原值，最终指标和网页检测使用门槛后的结果。

## 快速运行

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 如果还没有四类数据，先运行（已下载可跳过）：
.\venv\Scripts\python.exe .\download_urbansound8k.py `
  --classes car_horn,engine_idling,siren,air_conditioner `
  --tag selected --data-home .\data\urbansound8k_selected --expected-bytes 2686411078

# 生成当前版本数据清单
.\venv\Scripts\python.exe .\src\prepare_urbansound8k.py
```

特征缓存（以 0.5 秒窗口、0.25 秒步长为例）：

```powershell
foreach ($mode in 'mfcc','mfcc_delta_spectral','logmel') {
  .\venv\Scripts\python.exe .\src\extract_urbansound8k_features.py `
    --mode $mode --window-seconds 0.5 --hop-seconds 0.25 `
    --features "outputs/urbansound8k_features_${mode}_0p5s.npz" `
    --windows "outputs/urbansound8k_feature_windows_${mode}_0p5s.csv"
}
```

当前缓存和最终结果已经生成。重新生成最终模型、报告和验收录音：

```powershell
.\venv\Scripts\python.exe .\src\finalize_logmel.py
```

该命令会写入 `outputs/final_model.joblib`（MFCC 主模型）、`outputs/final_model_logmel.joblib`（Log-Mel 改进对比模型）、
`outputs/fair_experiment_report.json`（含 `models` 列表，记录两个模型的指标）、
`outputs/final_demo_fold10.wav` 和 `outputs/final_demo_fold10_truth.csv`。

启动演示：

```powershell
cd frontend
npm install
npm run build
cd ..
.\venv\Scripts\python.exe .\src\web_server.py
```

浏览器打开 `http://127.0.0.1:8765`。如果 8765 已被旧服务占用，先停止旧服务，或临时用
`--port 8766` 启动。页面默认加载 MFCC 主模型（门槛 0.25 / 合并间隔 0.50 秒），可在「演示模型」区域切换到 Log-Mel 改进对比模型（门槛 0.70 / 合并间隔 0.50 秒）；切换后当前录音会自动按新模型重新检测。上传录音和录音库的流式检测都会先应用同一套静音能量过滤。

运行测试：

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 这一版改了什么

- 课设特征对齐：默认演示模型改为 MFCC 特征族（13 维 MFCC 均值/标准差 + 一阶差分 + 4 个频谱统计量，60 维）；Log-Mel（80 维）保留为改进对比模型，两个模型都可在网页演示中切换对照。
- 特征从 26 维 MFCC 扩展到可对照的 80 维 log-mel，并保留 MFCC、MFCC+差分+频谱统计量两种对照。
- 修正受控混合录音的短鸣素材：取能量最强的连续片段，避免截到鸣笛前的静音后把静音当短鸣。
- 事件级评估改为时间 IoU ≥ 0.3 的一对一匹配；同时报告漏检、误报、重复/碎片、合并、计数误差和误报/分钟。
- 演示录音由 30 秒 Fold10 clean 条件生成；旧录音因为最终模型只命中 2/3 而保留作历史对照。
- Web 后端同时加载 MFCC 主模型与 Log-Mel 对比模型，`/api/config` 返回模型列表，`/api/analyze` 支持 `model_id` 选择模型；前端检测页新增模型切换，结果页读取最终实验报告并展示两模型对照。
- 加入误差分析、标注工作清单、Audacity 标签导入、强标签训练脚本和标注预填工具。
- 加入静音尾窗能量过滤：先按整段录音窗口 RMS 的 20% 分位估计底噪，只有窗口 RMS 达到底噪 2.5 倍（约 8 dB）的窗口才参与鸣笛事件合并；同时以峰值窗口 RMS 的一半作为门槛上限，避免很短的纯鸣笛录音被全部过滤。该修复不重训模型，只改变事件后处理。
- 该门槛修复了“波形已经接近平直、但模型对残留尾音仍给高概率”的情况；它不改变 0.5 秒窗口的边界粒度，也不替代人工时间标注。

### 开发阶段的特征/模型对照

在 Fold1–9 上比较了：

- 嵌套逐折门槛：逻辑回归 + MFCC / MFCC+差分+频谱 / log-mel；
- 固定门槛 0.70：三个特征与逻辑回归、ExtraTrees、直方图梯度提升树、线性 SVM 的事件级对照；
- 固定 0.70/0.50 下，log-mel 的平均事件 F1 为 0.678、最差折为 0.455；对比的 MFCC+差分+频谱为 0.688、0.421。两者平均差约 0.01，前期曾按最差折稳健性选择 log-mel。

**本版最终配置**：按课设要求将 MFCC 特征族（MFCC+差分+频谱统计量，60 维）作为默认演示模型，门槛 0.25 / 合并间隔 0.50 在开发折 Fold1–9 上按事件级规则重新选出（含静音能量门槛；最小事件召回 ≥ 0.9、事件 F1 最大、误报/分钟最少），开发折事件 F1 0.951；Log-Mel（80 维）保留为改进对比模型，沿用开发折固定工作点 0.70/0.50。两个模型都可以在网页演示中切换。

**这不是严格的“嵌套平均最优”选择**：嵌套逐折门槛下 MFCC+差分+频谱的平均值更高，但每折门槛在 0.35–0.95 间波动。最终采用开发折固定工作点，并明确记录这个取舍；Fold10 在开发阶段也已被查看，所以它不能作为无偏测试。

### 模型对照

在开发折固定 0.70/0.50、log-mel 特征下，事件 F1：

| 模型 | 事件 F1 | 精确率 | 召回率 |
|---|---:|---:|---:|
| 逻辑回归 | 0.670 | 0.612 | 0.741 |
| 线性 SVM | 0.658 | 0.689 | 0.630 |
| 直方图梯度提升树 | 0.507 | 0.590 | 0.444 |
| ExtraTrees | 0.204 | 0.588 | 0.123 |

逻辑回归仍是当前规模下最合适的基线。Platt 概率校准已经实现并做过对照，但门槛从内层验证折向其他折迁移时不稳定，最终没有使用；最终门槛是原始模型分数的固定工作点。

## 人工时间标注

当前没有实际的“鸣笛起止时间”人工标签，只有工作清单和模型预填草稿：

- `outputs/annotation_worklist.csv`：45 条 car_horn + 18 条高误报负样本；
- `outputs/annotation_prefill/`：当前最终模型的预标注草稿，**不是人工真值**。

完整流程见 [data/annotations/README.md](data/annotations/README.md)。主要命令：

```powershell
.\venv\Scripts\python.exe .\src\error_analysis.py
.\venv\Scripts\python.exe .\src\prepare_annotation.py
# 人工核对 Audacity 标签后：
.\venv\Scripts\python.exe .\src\strong_labels.py `
  --labels-dir .\data\annotations\audacity_labels `
  --events .\data\annotations\strong_events.csv `
  --clips .\data\annotations\strong_clips.csv
.\venv\Scripts\python.exe .\src\train_strong_labels.py --mode logmel
```

强标签、困难负样本加权和真实道路测试仍需要人工参与；本轮没有伪造这些结果。

## 真实道路录音

当前仓库没有已标注的真实道路连续录音。可用 `src/evaluate_labeled_audio.py` 单独评估，
格式和命令见 [data/real_road/README.md](data/real_road/README.md)。真实道路结果不能和
受控混合结果混合成一个平均分。

## 主要文件

- `src/audio_features.py`：三种特征模式；
- `src/event_postprocess.py`：窗口打分、静音能量过滤、事件合并和边界估计；
- `src/run_fair_experiments.py`：开发折嵌套评估、事件验证混合录音、固定门槛对照；
- `src/finalize_logmel.py`：同时训练 MFCC 主模型与 Log-Mel 对比模型，生成最终报告和验收录音；
- `src/error_analysis.py`：开发折误报/漏检分析；
- `src/prepare_annotation.py`：标注预填；
- `src/strong_labels.py`：标签导入和窗口强标签转换；
- `src/evaluate_demo.py`：30 秒验收录音的最终评估；
- `src/evaluate_labeled_audio.py`：真实道路事件级评估；
- `src/web_server.py`、`frontend/src/App.vue`：演示界面（支持 MFCC / Log-Mel 双模型切换）；
- `tests/test_core.py`：核心单元测试。

## 限制与旧版说明

- 窗口标签仍来自整段类别；强标签工作流已准备好，但还没有人工标注结果。
- Fold10 历史被反复查看，最终 Fold10 数字不具有无偏性。
- 静音能量门槛是开发选择之后加入的后处理修复；开发阶段的模型/特征对照表未重算，保留门槛前原值。最终 Fold10 表、验收录音和网页检测使用门槛后结果，因此不要拿两类数字做严格同口径比较。
- 能量门槛只过滤明显低于本段底噪的完整窗口；事件仍按 0.5 秒窗口中心定位，起止精度约 ±0.25 秒，不能替代人工时间标注。
- 受控混合录音为合成材料，不是真实道路实录。
- 旧版 26 维 MFCC、门槛 0.50 的脚本和输出仍留在仓库中作为历史基线；它们不再代表当前最终方案。
- 为绕开本机 librosa/numba 在中文路径下的缓存问题，重采样改为 scipy。旧特征缓存没有删除，但新代码与新缓存才是当前可复现链路。
- 没有用完整 UrbanSound8K 重新训练，也没有为了本轮改动用 CNN。

</details>
