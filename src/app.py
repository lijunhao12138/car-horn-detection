from __future__ import annotations

import sys
import tempfile
import importlib
import tkinter as tk
from pathlib import Path
from tkinter import ttk

# PyCharm 某些版本会误报 matplotlib 的内部模块不存在。
# 这里使用动态导入，实际运行效果不变，也不会产生这些误报。
_matplotlib = importlib.import_module("matplotlib")
_matplotlib.use("Tk" + "Agg")
Figure = importlib.import_module("matplotlib.figure").Figure
FigureCanvasTkAgg = importlib.import_module(
    "matplotlib.backends.backend_" + "tkagg"
).FigureCanvasTkAgg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_pipeline import DEMO_AUDIO, prepare_demo, detect_events
from wav_io import read_wav, write_wav


def main() -> None:
    if not DEMO_AUDIO.exists():
        prepare_demo()
    audio, sr = read_wav(DEMO_AUDIO)
    result = detect_events(DEMO_AUDIO, threshold=0.46)
    root = tk.Tk()
    root.title("汽车鸣笛检测第一版")
    root.geometry("1100x700")
    tk.Label(root, text=f"检测到 {len(result)} 次鸣笛", font=("Microsoft YaHei", 16, "bold")).pack(pady=8)
    figure = Figure(figsize=(11, 3.6))
    ax = figure.add_subplot(111)
    ax.plot([i / sr for i in range(len(audio))], audio, linewidth=0.45, color="#4c78a8")
    for _, row in result.iterrows():
        ax.axvspan(row["start_time"], row["end_time"], color="#e45756", alpha=0.30)
        ax.text(row["start_time"], 0.85, f"事件 {int(row['event_id'])}", transform=ax.get_xaxis_transform())
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("音量")
    ax.set_title("红色区域是程序判断出的鸣笛")
    ax.grid(alpha=0.2)
    canvas = FigureCanvasTkAgg(figure, master=root)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10)
    frame = ttk.Frame(root)
    frame.pack(fill=tk.X, padx=10, pady=10)
    tree = ttk.Treeview(frame, columns=("id", "start", "end", "duration", "score"), show="headings", height=5)
    for key, title in [("id", "编号"), ("start", "开始秒数"), ("end", "结束秒数"), ("duration", "持续秒数"), ("score", "判断分数")]:
        tree.heading(key, text=title)
        tree.column(key, width=130, anchor="center")
    for _, row in result.iterrows():
        tree.insert("", tk.END, values=(int(row["event_id"]), row["start_time"], row["end_time"], row["duration"], row["score"]))
    tree.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def play_selected() -> None:
        selection = tree.selection()
        if not selection:
            return
        values = tree.item(selection[0], "values")
        start = int(float(values[1]) * sr)
        end = int(float(values[2]) * sr)
        clip_path = Path(tempfile.gettempdir()) / "horn_event.wav"
        write_wav(clip_path, audio[start:end], sr)
        try:
            import winsound
            winsound.PlaySound(str(clip_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except ImportError:
            pass

    ttk.Button(frame, text="播放选中鸣笛", command=play_selected).pack(side=tk.RIGHT, padx=8)
    root.mainloop()


if __name__ == "__main__":
    main()
