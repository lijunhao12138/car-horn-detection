from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audio_features import SAMPLE_RATE, extract_features, sliding_windows
from wav_io import read_wav_for_model, write_wav


ROOT = Path(__file__).resolve().parents[1]
DATA_HOME = ROOT / "data" / "urbansound8k_selected"
MANIFEST = ROOT / "outputs" / "urbansound8k_selected_manifest.csv"
FEATURES = ROOT / "outputs" / "urbansound8k_features.npz"
WINDOWS = ROOT / "outputs" / "urbansound8k_feature_windows.csv"
OUTPUT_AUDIO = ROOT / "outputs" / "continuous_test_fold10.wav"
OUTPUT_TRUTH = ROOT / "outputs" / "continuous_test_fold10_truth.csv"
OUTPUT_DETECTIONS = ROOT / "outputs" / "continuous_test_fold10_detections.csv"
OUTPUT_MODEL = ROOT / "outputs" / "urbansound8k_fold10_model.joblib"


def normalized_clip(path: Path, length: int, gain: float) -> np.ndarray:
    audio, _ = read_wav_for_model(path, SAMPLE_RATE)
    audio = audio[:length].copy()
    if len(audio) < length:
        audio = np.pad(audio, (0, length - len(audio)))
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1e-8:
        audio *= gain / peak
    return audio


def choose_horn_sources(fold_rows: pd.DataFrame, data_home: Path) -> list[tuple[pd.Series, float]]:
    horns = fold_rows[fold_rows["class"] == "car_horn"].copy()
    durations = []
    for _, row in horns.iterrows():
        path = data_home / row["audio_path"]
        audio, _ = read_wav_for_model(path, SAMPLE_RATE)
        durations.append((row, len(audio) / SAMPLE_RATE))

    # 长鸣用最长片段；两次短鸣尽量来自不同原始录音，并保留至少 1.25 秒。
    longest = max(durations, key=lambda item: item[1])
    remaining = [
        item
        for item in durations
        if item[0]["slice_file_name"] != longest[0]["slice_file_name"]
        and item[0]["slice_file_name"].split("-")[0]
        != longest[0]["slice_file_name"].split("-")[0]
        and item[1] >= 1.25
    ]
    remaining.sort(key=lambda item: (-item[1], item[0]["slice_file_name"]))
    selected = [longest]
    seen_sources = {longest[0]["slice_file_name"].split("-")[0]}
    for item in remaining:
        source_id = item[0]["slice_file_name"].split("-")[0]
        if source_id not in seen_sources:
            selected.append(item)
            seen_sources.add(source_id)
        if len(selected) == 3:
            break
    if len(selected) != 3:
        raise RuntimeError("留出 fold 中找不到三段来自不同录音的合适鸣笛素材")
    return selected


def build_continuous_audio(
    data_home: Path, manifest: pd.DataFrame, test_fold: int, output: Path, truth_path: Path
) -> pd.DataFrame:
    fold_rows = manifest[manifest["fold"] == test_fold]
    if fold_rows.empty:
        raise ValueError(f"manifest 中没有 fold{test_fold}")

    total_samples = 30 * SAMPLE_RATE
    audio = np.zeros(total_samples, dtype=np.float32)

    # 低音量铺入同一 fold 的负样本，构成连续背景。
    backgrounds = fold_rows[fold_rows["label"] == 0].sort_values("slice_file_name")
    cursor = 0
    background_index = 0
    while cursor < total_samples:
        row = backgrounds.iloc[background_index % len(backgrounds)]
        clip, _ = read_wav_for_model(data_home / row["audio_path"], SAMPLE_RATE)
        take = min(len(clip), total_samples - cursor)
        if take:
            peak = float(np.max(np.abs(clip[:take])))
            if peak > 1e-8:
                audio[cursor : cursor + take] = clip[:take] * (0.10 / peak)
            cursor += take
        background_index += 1

    selected = choose_horn_sources(fold_rows, data_home)
    placements = [5.0, 14.0, 23.0]
    requested_lengths = [3.0, 1.25, 1.25]
    truth_rows = []
    for event_id, ((row, source_duration), start, requested) in enumerate(
        zip(selected, placements, requested_lengths), start=1
    ):
        duration = min(source_duration, requested)
        start_sample = int(start * SAMPLE_RATE)
        event_samples = int(duration * SAMPLE_RATE)
        segment = normalized_clip(
            data_home / row["audio_path"], event_samples, gain=0.90
        )
        audio[start_sample : start_sample + event_samples] = np.clip(
            audio[start_sample : start_sample + event_samples] + segment, -1.0, 1.0
        )
        truth_rows.append(
            {
                "event_id": event_id,
                "start_time": start,
                "end_time": round(start + duration, 4),
                "duration": round(duration, 4),
                "source_file": row["slice_file_name"],
                "source_fold": test_fold,
                "truth_type": "synthetic_insertion_interval",
            }
        )

    truth = pd.DataFrame(truth_rows)
    write_wav(output, audio, SAMPLE_RATE)
    truth.to_csv(truth_path, index=False, encoding="utf-8-sig")
    return truth


def train_excluding_fold(
    features_path: Path, windows_path: Path, test_fold: int, model_path: Path
):
    with np.load(features_path) as cache:
        features = cache["features"]
    windows = pd.read_csv(windows_path)
    if len(features) != len(windows):
        raise ValueError("特征数量与窗口索引行数不一致")
    train_mask = windows["fold"].to_numpy() != test_fold
    labels = windows["label"].to_numpy(dtype=np.int64)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    model.fit(features[train_mask], labels[train_mask])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model


def detect(
    audio_path: Path,
    model,
    threshold: float = 0.5,
    window_seconds: float = 1.0,
    hop_seconds: float = 0.25,
) -> pd.DataFrame:
    audio, sample_rate = read_wav_for_model(audio_path, SAMPLE_RATE)
    predictions = []
    for start, end, window in sliding_windows(
        audio,
        sample_rate,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
    ):
        probability = float(model.predict_proba(extract_features(window, sample_rate)[None, :])[0, 1])
        if probability >= threshold:
            predictions.append(
                {"start_time": start, "end_time": end, "probability": probability}
            )

    # 合并相邻阳性窗；短负样本间隔不会拆成多次鸣笛。
    merge_gap = 0.65
    events = []
    for item in predictions:
        if (
            not events
            or item["start_time"] - events[-1]["last_positive_start"]
            > window_seconds + merge_gap
        ):
            events.append(
                {
                    "start_time": item["start_time"],
                    "end_time": item["end_time"],
                    "last_positive_start": item["start_time"],
                    "score": item["probability"],
                }
            )
        else:
            events[-1]["end_time"] = item["end_time"]
            events[-1]["last_positive_start"] = item["start_time"]
            events[-1]["score"] = max(events[-1]["score"], item["probability"])
    return pd.DataFrame(
        [
            {
                "event_id": index,
                # 用分析窗中心代表该窗的时间点，减少整窗宽度带来的边界扩张。
                "start_time": round(
                    max(0.0, event["start_time"] + window_seconds / 2), 3
                ),
                "end_time": round(
                    max(
                        event["start_time"] + window_seconds / 2,
                        event["end_time"] - window_seconds / 2,
                    ),
                    3,
                ),
                "duration": round(
                    max(0.0, event["end_time"] - event["start_time"] - window_seconds),
                    3,
                ),
                "score": round(event["score"], 4),
            }
            for index, event in enumerate(events, start=1)
        ],
        columns=["event_id", "start_time", "end_time", "duration", "score"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从指定留出 fold 制作 30 秒测试录音，并训练排除此 fold 的模型。"
    )
    parser.add_argument("--fold", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--data-home", type=Path, default=DATA_HOME)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--windows", type=Path, default=WINDOWS)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument("--detections", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--hop-seconds", type=float, default=0.25)
    args = parser.parse_args()

    audio_path = args.audio or OUTPUT_AUDIO.with_name(
        f"continuous_test_fold{args.fold}.wav"
    )
    truth_path = args.truth or OUTPUT_TRUTH.with_name(
        f"continuous_test_fold{args.fold}_truth.csv"
    )
    detection_path = args.detections or OUTPUT_DETECTIONS.with_name(
        f"continuous_test_fold{args.fold}_detections.csv"
    )
    model_path = args.model or OUTPUT_MODEL.with_name(
        f"urbansound8k_fold{args.fold}_model.joblib"
    )

    manifest = pd.read_csv(args.manifest)
    truth = build_continuous_audio(
        args.data_home, manifest, args.fold, audio_path, truth_path
    )
    model = train_excluding_fold(
        args.features, args.windows, args.fold, model_path
    )
    detections = detect(
        audio_path,
        model,
        args.threshold,
        args.window_seconds,
        args.hop_seconds,
    )
    detection_path.parent.mkdir(parents=True, exist_ok=True)
    detections.to_csv(detection_path, index=False, encoding="utf-8-sig")

    print(f"测试音频：{audio_path}")
    print(f"合成真值：\n{truth.to_string(index=False)}")
    print(f"检测结果：\n{detections.to_string(index=False)}")
    print(f"模型仅使用 fold1-fold9 训练并保存为：{model_path}")
    print(f"检测清单：{detection_path}")


if __name__ == "__main__":
    main()
