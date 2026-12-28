from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audio_features import (
    FEATURE_MODES,
    SAMPLE_RATE,
    extract_features,
    feature_dimensions,
    sliding_windows,
)
from prepare_urbansound8k import DEFAULT_DATA_HOME, DEFAULT_OUTPUT, build_manifest
from wav_io import read_wav_for_model


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "outputs" / "urbansound8k_features.npz"
DEFAULT_WINDOWS = ROOT / "outputs" / "urbansound8k_feature_windows.csv"


def extract_dataset(
    data_home: Path,
    manifest_path: Path,
    window_seconds: float,
    hop_seconds: float,
    mode: str = "mfcc",
) -> tuple[np.ndarray, pd.DataFrame]:
    manifest = pd.read_csv(manifest_path)
    feature_rows: list[np.ndarray] = []
    window_rows: list[dict] = []

    for index, clip in manifest.iterrows():
        audio_path = data_home / Path(clip["audio_path"])
        audio, sample_rate = read_wav_for_model(audio_path, SAMPLE_RATE)

        for start, end, window in sliding_windows(
            audio,
            sample_rate,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        ):
            feature_rows.append(extract_features(window, sample_rate, mode))
            window_rows.append(
                {
                    "clip_id": int(clip["clip_id"]),
                    "slice_file_name": clip["slice_file_name"],
                    "class": clip["class"],
                    "label": int(clip["label"]),
                    "fold": int(clip["fold"]),
                    "start_time": round(start, 4),
                    "end_time": round(end, 4),
                }
            )

        if (index + 1) % 250 == 0 or index + 1 == len(manifest):
            print(f"已处理音频：{index + 1}/{len(manifest)}", flush=True)

    return np.vstack(feature_rows).astype(np.float32), pd.DataFrame(window_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="按 1 秒分析窗提取 UrbanSound8K 子集的 MFCC 均值和标准差。"
    )
    parser.add_argument("--data-home", type=Path, default=DEFAULT_DATA_HOME)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--windows", type=Path, default=None)
    parser.add_argument("--window-seconds", type=float, default=1.0)
    parser.add_argument("--hop-seconds", type=float, default=0.5)
    parser.add_argument(
        "--mode",
        default="mfcc",
        choices=sorted(FEATURE_MODES),
        help="特征模式；mfcc 为原 26 维基线",
    )
    args = parser.parse_args()
    if args.features is None:
        if args.mode == "mfcc":
            args.features = DEFAULT_FEATURES
        else:
            args.features = (
                ROOT / "outputs" / f"urbansound8k_features_{args.mode}.npz"
            )
    if args.windows is None:
        if args.mode == "mfcc":
            args.windows = DEFAULT_WINDOWS
        else:
            args.windows = (
                ROOT / "outputs" / f"urbansound8k_feature_windows_{args.mode}.csv"
            )

    if args.window_seconds <= 0 or args.hop_seconds <= 0:
        parser.error("分析窗长度和步长必须大于 0")
    if not args.manifest.exists():
        manifest = build_manifest(args.data_home)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(args.manifest, index=False, encoding="utf-8-sig")

    features, windows = extract_dataset(
        args.data_home,
        args.manifest,
        args.window_seconds,
        args.hop_seconds,
        args.mode,
    )
    args.features.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.features, features=features)
    windows.to_csv(args.windows, index=False, encoding="utf-8-sig")

    print(f"特征缓存：{args.features}")
    print(f"窗口索引：{args.windows}")
    print(
        f"特征矩阵形状：{features.shape}"
        f"（模式={args.mode}，每行 {feature_dimensions(args.mode)} 维："
        f"{FEATURE_MODES[args.mode]['name']}）"
    )
    print(f"窗口标签数量：\n{windows.groupby(['class', 'label']).size().to_string()}")
    print(f"Fold 覆盖：{sorted(windows['fold'].unique().tolist())}")


if __name__ == "__main__":
    main()
