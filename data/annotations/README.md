# 时间级人工标注

这份工作清单用于把“整段录音有鸣笛”的弱标签，修正成“从几秒到几秒有鸣笛”的强标签。

## 第一步：准备工作清单和预标注草稿

先运行误差分析（它会生成 `outputs/annotation_worklist.csv`）：

```powershell
.\venv\Scripts\python.exe .\src\error_analysis.py
```

再生成 Audacity 预标注草稿（需要已经训练出最终模型；否则会临时使用旧模型）：

```powershell
.\venv\Scripts\python.exe .\src\prepare_annotation.py
```

草稿在 `outputs/annotation_prefill/`。**这些是模型猜测，不是人工真值。**
`car_horn` 录音里可能有漏标的短鸣或估偏的边界；负类录音的草稿是空的，但仍需要确认确实没有鸣笛。

## 第二步：人工核对

1. 用 Audacity 打开 `outputs/annotation_worklist.csv` 中 `audio_path` 对应的 WAV。
2. 对照 `outputs/annotation_prefill/<clip_id>.txt`，选择“文件 → 导入 → 标签”。
3. 逐段试听，修正鸣笛起止时间，删掉模型误报，补上模型漏掉的鸣笛。
4. 标签文字只使用 `horn`（鸣笛）或 `ignore`（听不清/不确定，训练时跳过）。
5. 没有鸣笛的录音也要保留一个空的 `.txt` 文件，表示已经人工确认。
6. 将核对好的 `.txt` 放进 `data/annotations/audacity_labels/`，文件名使用 `<clip_id>.txt`。
7. 建议至少抽查 10% 的录音做二次复核，并记录不一致。

## 第三步：导入为训练/评估用 CSV

```powershell
.\venv\Scripts\python.exe .\src\strong_labels.py `
  --labels-dir .\data\annotations\audacity_labels `
  --events .\data\annotations\strong_events.csv `
  --clips .\data\annotations\strong_clips.csv `
  --annotator 你的名字
```

导入后会生成：

- `strong_events.csv`：每个鸣笛事件一行，含 `start_sec/end_sec`；
- `strong_clips.csv`：哪些录音已经完整核对。

## 第四步：看强标签是否有帮助

```powershell
.\venv\Scripts\python.exe .\src\train_strong_labels.py --mode logmel
```

该脚本只在已经完成的标注折上评估，并同时比较：

- `weak_baseline`：整段弱标签；
- `strong_mixed`：已标注录音使用时间级强标签，其余录音保留弱标签。

它仍然只是窗口级试点；强标签能否带来事件级收益，还要在有连续事件真值的录音上验证。
不要把 Fold10 的标注用于训练；如果 Fold10 是最终测试，它的标注只能用于评估。
