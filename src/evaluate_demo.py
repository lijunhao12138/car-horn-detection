from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from audio_features import SAMPLE_RATE
from event_metrics import evaluate_events
from event_postprocess import detect_events
from model_artifacts import load_artifact
from wav_io import read_wav_for_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO = ROOT / "outputs" / "final_demo_fold10.wav"
DEFAULT_TRUTH = ROOT / "outputs" / "final_demo_fold10_truth.csv"
DEFAULT_MODEL = ROOT / "outputs" / "final_model.joblib"
DEFAULT_DETECTIONS = ROOT / "outputs" / "final_demo_fold10_detections.csv"
DEFAULT_EVALUATION = ROOT / "outputs" / "final_demo_evaluation.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="用最终模型评估 30 秒 Fold10 验收录音")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--detections", type=Path, default=DEFAULT_DETECTIONS)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    args = parser.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f"最终模型不存在：{args.model}")

    artifact = load_artifact(args.model)
    audio, sample_rate = read_wav_for_model(args.audio, SAMPLE_RATE)
    _, events = detect_events(
        audio,
        sample_rate,
        artifact,
        threshold=artifact.threshold,
        merge_gap=artifact.merge_gap,
        window_seconds=artifact.window_seconds,
        hop_seconds=artifact.hop_seconds,
    )
    args.detections.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(args.detections, index=False, encoding="utf-8-sig")
    truth = pd.read_csv(args.truth, encoding="utf-8-sig")
    evaluation = evaluate_events(
        truth,
        events,
        iou_threshold=0.3,
        duration_seconds=len(audio) / sample_rate,
    )
    evaluation["audio"] = str(args.audio)
    evaluation["model"] = str(args.model)
    evaluation["threshold"] = artifact.threshold
    evaluation["merge_gap"] = artifact.merge_gap
    evaluation["note"] = (
        "这是最终 log-mel 模型使用的 Fold10 30 秒受控混合验收录音。"
        "旧 30 秒录音在该模型下只有 2/3，因此换用按有效鸣笛段生成的新录音；"
        "Fold10 在开发过程中已被查看，所以 3/3 只代表这段录音，不是无偏的真实道路统计。"
    )
    args.evaluation.parent.mkdir(parents=True, exist_ok=True)
    args.evaluation.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"检测结果：{args.detections}")
    print(f"事件评估：{args.evaluation}")
    print(
        f"命中 {evaluation['matched_event_count']}/{evaluation['truth_event_count']}，"
        f"误报 {evaluation['false_alarm_count']}，"
        f"重复/碎片 {evaluation['duplicate_or_fragment_event_count']}"
    )


if __name__ == "__main__":
    main()
