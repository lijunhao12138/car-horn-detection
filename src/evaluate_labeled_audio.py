from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from audio_features import SAMPLE_RATE
from event_metrics import aggregate_event_evaluations, evaluate_events
from event_postprocess import detect_events
from model_artifacts import load_artifact
from wav_io import read_wav_for_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "outputs" / "final_model.joblib"


def _detect(audio_path: Path, artifact, threshold, merge_gap):
    audio, sample_rate = read_wav_for_model(audio_path, SAMPLE_RATE)
    _, events = detect_events(
        audio,
        sample_rate,
        artifact,
        threshold=threshold,
        merge_gap=merge_gap,
        window_seconds=artifact.window_seconds,
        hop_seconds=artifact.hop_seconds,
    )
    return events, len(audio) / sample_rate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="在真实道路录音上评估事件级漏检、误检和重复计数"
    )
    parser.add_argument("--audio", type=Path, help="单个音频文件")
    parser.add_argument("--truth", type=Path, required=True, help="人工真值事件 CSV")
    parser.add_argument("--audio-dir", type=Path, help="批量音频目录；真值表需有 file 列")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--merge-gap", type=float, default=None)
    args = parser.parse_args()

    if bool(args.audio) == bool(args.audio_dir):
        parser.error("--audio 与 --audio-dir 必须二选一")
    if not args.model.is_file():
        raise FileNotFoundError(f"模型不存在：{args.model}")
    artifact = load_artifact(args.model)
    truth = pd.read_csv(args.truth, encoding="utf-8-sig")
    evaluations: list[dict] = []
    per_file: list[dict] = []

    if args.audio:
        if "file" in truth.columns:
            truth_frame = truth
        else:
            truth_frame = truth.copy()
            truth_frame.insert(0, "file", args.audio.name)
        audio_paths = [args.audio]
    else:
        if "file" not in truth.columns:
            parser.error("批量模式要求真值表包含 file 列")
        audio_paths = sorted(args.audio_dir.glob("*.wav"))

    for audio_path in audio_paths:
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        file_truth = truth[truth["file"].astype(str) == audio_path.name]
        events, duration = _detect(
            audio_path,
            artifact,
            args.threshold,
            args.merge_gap,
        )
        evaluation = evaluate_events(
            file_truth,
            events,
            duration_seconds=duration,
        )
        evaluation["file"] = audio_path.name
        evaluations.append(evaluation)
        per_file.append(evaluation)

    aggregate = aggregate_event_evaluations(evaluations)
    result = {
        "model": str(args.model),
        "threshold_used": artifact.threshold if args.threshold is None else args.threshold,
        "merge_gap_used": artifact.merge_gap if args.merge_gap is None else args.merge_gap,
        "aggregate": aggregate,
        "files": per_file,
        "note": "真实道路录音的事件级评估；阈值和合并间隔应固定，不在这些测试录音上调整。",
    }
    output_path = args.output
    if output_path is None:
        output_path = ROOT / "outputs" / "real_road_evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"评估报告：{output_path}")
    print(
        "事件级："
        f"命中 {aggregate['matched_event_count']}/{aggregate['truth_event_count']}，"
        f"精确率 {aggregate['event_precision']:.3f}，"
        f"召回率 {aggregate['event_recall']:.3f}，"
        f"误报/分钟 {aggregate['false_alarms_per_minute']:.2f}"
    )


if __name__ == "__main__":
    main()
