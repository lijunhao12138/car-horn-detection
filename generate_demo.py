import sys
import importlib
from pathlib import Path

_matplotlib = importlib.import_module("matplotlib")
_matplotlib.use("Agg")
Figure = importlib.import_module("matplotlib.figure").Figure

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from demo_pipeline import prepare_demo
from wav_io import read_wav

if __name__ == "__main__":
    print(f"当前 Python 解释器：{sys.executable}")
    audio_path, result = prepare_demo()
    audio, sr = read_wav(audio_path)
    output = Path("outputs/demo_waveform.png")
    output.parent.mkdir(exist_ok=True)
    figure = Figure(figsize=(14, 4))
    ax = figure.add_subplot(111)
    ax.plot([i / sr for i in range(len(audio))], audio, linewidth=0.35, color="#4c78a8")
    for _, row in result.iterrows():
        ax.axvspan(row["start_time"], row["end_time"], color="#e45756", alpha=0.30)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Horn detection result: {len(result)} events")
    ax.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    print(f"已生成演示录音：{audio_path}")
    print(f"已生成波形图：{output}")
    print("已生成结果表：outputs/demo_detection.csv")
    print(result.to_string(index=False))
