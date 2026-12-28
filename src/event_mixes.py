from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from audio_features import SAMPLE_RATE
from prepare_urbansound8k import DEFAULT_DATA_HOME, DEFAULT_OUTPUT
from wav_io import read_wav_for_model, write_wav

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE_DIR = ROOT / "outputs" / "event_suite"
CONDITIONS = ("clean", "siren", "engine")
CONDITION_NAMES = {
    "clean": "混合负类背景（干净受控）",
    "siren": "警笛背景",
    "engine": "发动机/空调背景",
}
PLACEMENTS_SECONDS = (5.0, 14.0, 23.0)
EVENT_DURATIONS_SECONDS = (2.5, 0.9, 0.7)
TOTAL_SECONDS = 30


def source_id(slice_file_name: str) -> str:
    return str(slice_file_name).split("-")[0]


def _normalized_clip(path: Path, length: int, gain: float) -> np.ndarray:
    """取能量最强的连续片段，避免把鸣笛起音之前/之后的静音当成短鸣事件。

    UrbanSound8K 的 car_horn 切片不一定从鸣笛起音开始；原来的实现直接取
    前 N 秒，对 0.7 秒短事件可能只截到背景声，导致“合成真值有鸣笛”但音频
    里其实没有鸣笛。这里只在源录音内部取能量最大的连续区间。
    """
    audio, _ = read_wav_for_model(path, SAMPLE_RATE)
    if len(audio) <= length:
        segment = audio.copy()
        if len(segment) < length:
            segment = np.pad(segment, (0, length - len(segment)))
    else:
        squared = np.asarray(audio, dtype=np.float64) ** 2
        cumulative = np.concatenate(([0.0], np.cumsum(squared)))
        window_energies = cumulative[length:] - cumulative[:-length]
        start = int(np.argmax(window_energies))
        segment = audio[start : start + length].copy()
    peak = float(np.max(np.abs(segment))) if len(segment) else 0.0
    if peak > 1e-8:
        segment *= gain / peak
    return segment


def _background_classes(condition: str) -> tuple[str, ...]:
    if condition == "siren":
        return ("siren",)
    if condition == "engine":
        return ("engine_idling", "air_conditioner")
    if condition == "clean":
        return ("air_conditioner", "engine_idling", "siren")
    raise ValueError(f"未知受控混合条件：{condition}")


def _background_gain(condition: str) -> float:
    return {"clean": 0.10, "siren": 0.20, "engine": 0.20}[condition]


def choose_horn_sources(
    fold_rows: pd.DataFrame,
    data_home: Path,
    *,
    rng: random.Random,
    count: int = 3,
) -> list[tuple[pd.Series, float]]:
    horn_rows = [row for _, row in fold_rows[fold_rows["class"] == "car_horn"].iterrows()]
    if len(horn_rows) < count:
        raise RuntimeError("留出 fold 中鸣笛素材不足")
    candidates: list[tuple[pd.Series, float]] = []
    for row in horn_rows:
        audio, _ = read_wav_for_model(data_home / row["audio_path"], SAMPLE_RATE)
        candidates.append((row, len(audio) / SAMPLE_RATE))
    candidates.sort(key=lambda item: item[0]["slice_file_name"])
    rng.shuffle(candidates)

    selected: list[tuple[pd.Series, float]] = []
    used_sources: set[str] = set()
    for requested_duration in EVENT_DURATIONS_SECONDS[:count]:
        eligible = [
            item
            for item in candidates
            if item[1] >= requested_duration - 1e-6
            and source_id(item[0]["slice_file_name"]) not in used_sources
        ]
        if not eligible:
            eligible = [
                item
                for item in candidates
                if source_id(item[0]["slice_file_name"]) not in used_sources
            ]
        if not eligible:
            break
        eligible.sort(key=lambda item: -item[1])
        chosen = eligible[0]
        selected.append(chosen)
        used_sources.add(source_id(chosen[0]["slice_file_name"]))
    if len(selected) != count:
        raise RuntimeError("找不到足够多不同原始录音的鸣笛素材")
    return selected


def _mix_background(
    fold_rows: pd.DataFrame,
    data_home: Path,
    *,
    condition: str,
    rng: random.Random,
    total_samples: int,
) -> np.ndarray:
    classes = _background_classes(condition)
    rows = [
        row
        for _, row in fold_rows[fold_rows["class"].isin(classes)].iterrows()
    ]
    if not rows:
        raise RuntimeError(f"fold 中没有可用于 {condition} 条件的负样本")
    rows.sort(key=lambda row: row["slice_file_name"])
    rng.shuffle(rows)
    gain = _background_gain(condition)
    audio = np.zeros(total_samples, dtype=np.float32)
    cursor = 0
    index = 0
    while cursor < total_samples:
        row = rows[index % len(rows)]
        clip, _ = read_wav_for_model(data_home / row["audio_path"], SAMPLE_RATE)
        take = min(len(clip), total_samples - cursor)
        if take:
            peak = float(np.max(np.abs(clip[:take])))
            if peak > 1e-8:
                audio[cursor : cursor + take] = clip[:take] * (gain / peak)
            cursor += take
        index += 1
    return audio


def build_controlled_mix(
    manifest: pd.DataFrame,
    data_home: Path,
    fold: int,
    condition: str,
    output_audio: Path,
    output_truth: Path,
    *,
    seed: int = 42,
    force: bool = False,
) -> pd.DataFrame:
    if output_audio.is_file() and output_truth.is_file() and not force:
        return pd.read_csv(output_truth)

    fold_rows = manifest[manifest["fold"] == fold]
    if fold_rows.empty:
        raise ValueError(f"manifest 中没有 fold{fold}")
    if condition not in CONDITIONS:
        raise ValueError(f"condition 必须是 {CONDITIONS} 之一")

    rng = random.Random(f"{seed}:{fold}:{condition}")
    total_samples = TOTAL_SECONDS * SAMPLE_RATE
    audio = _mix_background(
        fold_rows,
        data_home,
        condition=condition,
        rng=rng,
        total_samples=total_samples,
    )
    sources = choose_horn_sources(fold_rows, data_home, rng=rng, count=3)
    truth_rows: list[dict] = []
    for event_id, ((row, source_duration), start, requested) in enumerate(
        zip(sources, PLACEMENTS_SECONDS, EVENT_DURATIONS_SECONDS), start=1
    ):
        duration = min(source_duration, requested)
        start_sample = int(start * SAMPLE_RATE)
        event_samples = int(duration * SAMPLE_RATE)
        segment = _normalized_clip(
            data_home / row["audio_path"],
            event_samples,
            gain=0.90,
        )
        audio[start_sample : start_sample + event_samples] = np.clip(
            audio[start_sample : start_sample + event_samples] + segment,
            -1.0,
            1.0,
        )
        truth_rows.append(
            {
                "event_id": event_id,
                "start_time": start,
                "end_time": round(start + duration, 4),
                "duration": round(duration, 4),
                "source_file": row["slice_file_name"],
                "source_fold": fold,
                "truth_type": "synthetic_insertion_interval",
                "condition": condition,
                "seed": seed,
            }
        )

    truth = pd.DataFrame(truth_rows)
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    write_wav(output_audio, audio, SAMPLE_RATE)
    truth.to_csv(output_truth, index=False, encoding="utf-8-sig")
    return truth


def build_event_suite_for_fold(
    manifest: pd.DataFrame,
    data_home: Path,
    fold: int,
    output_dir: Path = DEFAULT_SUITE_DIR,
    *,
    seed: int = 42,
    force: bool = False,
) -> list[tuple[Path, Path]]:
    results: list[tuple[Path, Path]] = []
    for condition in CONDITIONS:
        folder = output_dir / f"fold{fold}"
        audio_path = folder / f"{condition}.wav"
        truth_path = folder / f"{condition}_truth.csv"
        build_controlled_mix(
            manifest,
            data_home,
            fold,
            condition,
            audio_path,
            truth_path,
            seed=seed,
            force=force,
        )
        results.append((audio_path, truth_path))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="生成留出 fold 的多种受控事件测试录音")
    parser.add_argument("--fold", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--data-home", type=Path, default=DEFAULT_DATA_HOME)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SUITE_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    for audio_path, truth_path in build_event_suite_for_fold(
        manifest,
        args.data_home,
        args.fold,
        args.output_dir,
        seed=args.seed,
        force=args.force,
    ):
        truth = pd.read_csv(truth_path)
        print(
            f"Fold{args.fold} {truth['condition'].iloc[0]}: "
            f"{audio_path}，{len(truth)} 个事件"
        )


if __name__ == "__main__":
    main()
