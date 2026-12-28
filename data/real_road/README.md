# 真实道路录音

这个目录用于放自行采集、具有人工真值的真实道路录音。当前仓库没有这类录音，
所以所有受控混合测试结果都不能当作真实道路泛化结果。

建议至少 2–3 段，每段 30–120 秒，来自不同地点或时段；每段都人工标出鸣笛起止时间。

把音频放在本目录，并建立 `truth.csv`：

```text
file,event_id,start_time,end_time
road_01.wav,1,5.20,6.15
road_01.wav,2,14.30,15.80
```

没有鸣笛的录音也要列在评估清单里：没有对应事件行即可，脚本会只统计误报。

运行：

```powershell
.\venv\Scripts\python.exe .\src\evaluate_labeled_audio.py `
  --audio-dir .\data\real_road `
  --truth .\data\real_road\truth.csv `
  --output .\outputs\real_road_evaluation.json
```

阈值和合并间隔应使用最终模型冻结时的值，**不要**根据这些真实录音再调门槛，
否则它们就不再是独立测试。
