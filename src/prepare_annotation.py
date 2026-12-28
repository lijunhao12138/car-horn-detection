from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from audio_features import SAMPLE_RATE
from event_postprocess import detect_events
from model_artifacts import load_artifact
from wav_io import read_wav_for_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKLIST = ROOT / "outputs" / "annotation_worklist.csv"
DEFAULT_DATA_HOME = ROOT / "data" / "urbansound8k_selected"
DEFAULT_MODEL = ROOT / "outputs" / "final_model.joblib"
FALLBACK_MODEL = ROOT / "outputs" / "urbansound8k_fold10_model_0p5s.joblib"
DEFAULT_OUTPUT = ROOT / "outputs" / "annotation_prefill"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="用当前检测模型生成 Audacity 预标注草稿（必须人工复核）"
    )
    parser.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    parser.add_argument("--data-home", type=Path, default=DEFAULT_DATA_HOME)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.worklist.is_file():
        raise FileNotFoundError(
            f"找不到标注工作清单：{args.worklist}。先运行 src/error_analysis.py。"
        )
    model_path = args.model
    if not model_path.is_file():
        if not FALLBACK_MODEL.is_file():
            raise FileNotFoundError("没有可用于预标注的模型")
        model_path = FALLBACK_MODEL
        print(f"未找到最终模型，临时使用旧模型：{model_path}")
    artifact = load_artifact(model_path)
    worklist = pd.read_csv(args.worklist, encoding="utf-8-sig")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for _, row in worklist.iterrows():
        clip_id = int(row["clip_id"])
        label_path = args.output_dir / f"{clip_id}.txt"
        lines: list[str] = []
        if row["class"] == "car_horn":
            audio, sample_rate = read_wav_for_model(
                args.data_home / row["audio_path"], SAMPLE_RATE
            )
            _, events = detect_events(
                audio,
                sample_rate,
                artifact,
                window_seconds=artifact.window_seconds,
                hop_seconds=artifact.hop_seconds,
            )
            for _, event in events.iterrows():
                lines.append(
                    f"{float(event['start_time']):.3f}\t"
                    f"{float(event['end_time']):.3f}\thorn"
                )
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    readme = """# 预标注草稿（不是人工真值）

这些 `.txt` 文件是模型自动生成的 **Audacity 标签草稿**：

- `car_horn` 录音中的 `horn` 区间来自当前模型，可能漏掉短鸣或把边界估偏；
- 负类录音目前给空标签，仍需要人工确认没有漏掉的鸣笛；
- 文件名是 `clip_id.txt`，与 `outputs/annotation_worklist.csv` 对应。

请先用 Audacity 打开工作清单里的音频，核对并修正这些标签，再把修正后的文件放进
`data/annotations/audacity_labels/`，然后运行：

```powershell
.\\venv\\Scripts\\python.exe .\\src\\strong_labels.py `
  --labels-dir .\\data\\annotations\\audacity_labels `
  --events .\\data\\annotations\\strong_events.csv `
  --clips .\\data\\annotations\\strong_clips.csv
```

没有鸣笛的录音请保留一个空的 `.txt` 文件，这样导入程序才知道它已经被确认过。
"""
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"预标注草稿：{args.output_dir}")
    print(f"共 {len(worklist)} 条；只生成草稿，不会自动当作强标签。")


if __name__ == "__main__":
    main()
