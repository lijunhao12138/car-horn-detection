# 汽车鸣笛检测课程设计（v2 公平评估版）

最终演示模型：**Fold1–9 训练的 Log-Mel 逻辑回归**，固定门槛 **0.70**、合并间隔 **0.50 秒**，并启用 **静音尾音能量过滤**。
最终验收录音：`outputs/final_demo_fold10.wav`（30 秒，2.5 秒长鸣 + 0.9 秒和 0.7 秒短鸣）。

> **测试历史声明**：Fold10 在开发过程中被多次查看，并用于模型/特征对照。因此本 README 中的 Fold10 和 30 秒验收数字都只是课程验收结果，不是无偏泛化估计。模型权重仍只用 Fold1–9 训练。

## 当前结果

| 测试 | 结果 |
|---|---|
| 新 30 秒验收录音（Fold10 clean） | 3/3 命中，0 误报，0 重复/碎片 |
| Fold10 三种受控混合（干净/警笛/发动机空调，共 9 事件） | 9/9 命中，0 误报，事件 F1 = 1.000 |
| 旧 30 秒录音（历史产物） | 2/3 命中；因此验收改用按有效鸣笛段生成的新录音 |
| Fold10 窗口级弱标签（门槛 0.70） | precision 57.8%，recall 77.9%，F1 66.3% |

Fold10 条件明细：clean 3/3、警笛 3/3、发动机/空调 3/3，均无误报。
加上静音能量过滤前的 Fold10 事件结果为 9/9、1 误报、F1 = 0.947；门槛前的事件平均起点误差/终点误差为 0.722/0.356 秒，门槛后为 0.028/0.217 秒。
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

该命令会写入 `outputs/final_model.joblib`、`outputs/fair_experiment_report.json`、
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
`--port 8766` 启动。页面默认门槛和合并间隔从最终模型读取（0.70 / 0.50 秒）；上传录音和录音库的流式检测都会先应用同一套静音能量过滤。

运行测试：

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 这一版改了什么

- 特征从 26 维 MFCC 扩展到可对照的 80 维 log-mel，并保留 MFCC、MFCC+差分+频谱统计量两种对照。
- 修正受控混合录音的短鸣素材：取能量最强的连续片段，避免截到鸣笛前的静音后把静音当短鸣。
- 事件级评估改为时间 IoU ≥ 0.3 的一对一匹配；同时报告漏检、误报、重复/碎片、合并、计数误差和误报/分钟。
- 演示录音由 30 秒 Fold10 clean 条件生成；旧录音因为最终模型只命中 2/3 而保留作历史对照。
- Web 后端使用最终模型的特征模式；新增 `/api/config` 和 `/api/experiment-report`，结果页读取最终实验报告。
- 加入误差分析、标注工作清单、Audacity 标签导入、强标签训练脚本和标注预填工具。
- 加入静音尾窗能量过滤：先按整段录音窗口 RMS 的 20% 分位估计底噪，只有窗口 RMS 达到底噪 2.5 倍（约 8 dB）的窗口才参与鸣笛事件合并；同时以峰值窗口 RMS 的一半作为门槛上限，避免很短的纯鸣笛录音被全部过滤。该修复不重训模型，只改变事件后处理。
- 该门槛修复了“波形已经接近平直、但模型对残留尾音仍给高概率”的情况；它不改变 0.5 秒窗口的边界粒度，也不替代人工时间标注。

### 开发阶段的特征/模型对照

在 Fold1–9 上比较了：

- 嵌套逐折门槛：逻辑回归 + MFCC / MFCC+差分+频谱 / log-mel；
- 固定门槛 0.70：三个特征与逻辑回归、ExtraTrees、直方图梯度提升树、线性 SVM 的事件级对照；
- 固定 0.70/0.50 下，log-mel 的平均事件 F1 为 0.678、最差折为 0.455；对比的 MFCC+差分+频谱为 0.688、0.421。两者平均差约 0.01，最终按最差折稳健性选择 log-mel。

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
- `src/finalize_logmel.py`：最终模型、最终报告和验收录音；
- `src/error_analysis.py`：开发折误报/漏检分析；
- `src/prepare_annotation.py`：标注预填；
- `src/strong_labels.py`：标签导入和窗口强标签转换；
- `src/evaluate_demo.py`：30 秒验收录音的最终评估；
- `src/evaluate_labeled_audio.py`：真实道路事件级评估；
- `src/web_server.py`、`frontend/src/App.vue`：演示界面；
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
