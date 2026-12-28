# 预标注草稿（不是人工真值）

这些 `.txt` 文件是模型自动生成的 **Audacity 标签草稿**：

- `car_horn` 录音中的 `horn` 区间来自当前模型，可能漏掉短鸣或把边界估偏；
- 负类录音目前给空标签，仍需要人工确认没有漏掉的鸣笛；
- 文件名是 `clip_id.txt`，与 `outputs/annotation_worklist.csv` 对应。

请先用 Audacity 打开工作清单里的音频，核对并修正这些标签，再把修正后的文件放进
`data/annotations/audacity_labels/`，然后运行：

```powershell
.\venv\Scripts\python.exe .\src\strong_labels.py `
  --labels-dir .\data\annotations\audacity_labels `
  --events .\data\annotations\strong_events.csv `
  --clips .\data\annotations\strong_clips.csv
```

没有鸣笛的录音请保留一个空的 `.txt` 文件，这样导入程序才知道它已经被确认过。
