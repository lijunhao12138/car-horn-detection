"""Build fold-local training features. Keep the review challenge out of training."""
from __future__ import annotations

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from audio_features import SAMPLE_RATE, analysis_windows, noise_features
from event_postprocess import energy_gate_mask, window_rms
from prepare_urbansound8k import DEFAULT_DATA_HOME, DEFAULT_OUTPUT
from wav_io import read_wav_for_model

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "venv" / "noise_features"
REVIEW = ROOT / "data/noise_review/manifest.csv"
TRAIN_NOISE = ROOT / "data/noise_train/manifest.csv"
WINDOW = 0.5


def signal_windows(y):
    chunks = list(analysis_windows(y, SAMPLE_RATE))
    rms = np.array([window_rms(x) for _, _, x in chunks])
    mask, _ = energy_gate_mask(rms)
    return chunks, rms, mask


def build_fold(fold):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return extract_fold(fold)


def extract_fold(fold):
    manifest = pd.read_csv(DEFAULT_OUTPUT)
    review = pd.read_csv(REVIEW)
    sources = manifest.slice_file_name.str.split("-").str[0]
    folds_per_source = manifest.groupby(sources).fold.nunique()
    # Two multi-class recordings have slices in different official folds.
    # Keep them in the test sets; never use them in training or augmentation.
    excluded = set(folds_per_source[folds_per_source > 1].index)
    excluded.update(review.loc[review.review.isin(["unsure", "positive"]), "source_id"].astype(str))
    confirmed = set(review.loc[review.review == "negative", "path"].map(lambda p: Path(p).name))
    rows, vectors = [], []
    horns, background = [], []
    rng = np.random.default_rng(3021 + fold)

    def add(samples, name, label, kind, begin, end, strength, active, source, review_label):
        v, tone = noise_features(samples, SAMPLE_RATE)
        vectors.append(np.concatenate([v["mfcc_delta_spectral"], v["logmel"]]))
        rows.append((name, label, kind, begin, end, strength, active, tone, source, review_label))

    def read_clip(path, label, kind, source, review_label="pending"):
        y, _ = read_wav_for_model(path)
        chunks, rms, mask = signal_windows(y)
        ratio = rms / max(float(rms.max()), 1e-6)
        for (begin, end, samples), strength, active in zip(chunks, ratio, mask):
            add(samples, path.name, label, kind, begin, end, strength, active, source, review_label)
        if kind == "original" and source not in excluded:
            if label == "car_horn":
                horns.append((path.name, source, chunks[np.argmax(rms)][2]))
            elif rms.max() > 1e-4:
                background.append((source, chunks[rng.choice(np.flatnonzero(ratio > .5))][2]))

    for _, row in manifest[manifest.fold == fold].iterrows():
        source = row.slice_file_name.split("-")[0]
        state = "excluded" if source in excluded else "negative" if row.slice_file_name in confirmed else "pending"
        read_clip(DEFAULT_DATA_HOME / row.audio_path, row["class"], "original", source, state)
    if fold == 0:
        training_noise = pd.read_csv(TRAIN_NOISE, dtype={"source_id": str})
        reserved = set(sources) | set(review.source_id.astype(str))
        if reserved.intersection(training_noise.source_id) or training_noise.source_id.duplicated().any():
            raise ValueError("训练用环境声来源重复，或与原库、干扰测试集重叠")
        for _, row in training_noise.iterrows():
            read_clip(ROOT / row.path, row["class"], "background", row.source_id, "weak")

    # Both sides of a mixture come from this same official fold. Hold them out together.
    for name, source, horn in horns:
        for snr in (0, 6, 12):
            noise_id, noise = background[rng.integers(len(background))]
            scale = window_rms(horn) / max(window_rms(noise), 1e-6) * 10 ** (-snr / 20)
            mix = horn + noise * scale
            add(mix, name, "car_horn", "mix", 0., WINDOW, 1., True, source + "+" + noise_id, "weak")

    table = pd.DataFrame(rows, columns=[
        "name", "class", "kind", "start", "end", "strength", "active", "tone", "source", "review"
    ])
    table["fold"] = fold
    table.to_csv(CACHE / f"{fold}.csv", index=False)
    np.save(CACHE / f"{fold}.npy", np.vstack(vectors))
    return fold, len(rows), len(horns) * 3


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    if not REVIEW.is_file():
        raise FileNotFoundError("请先使用 import_noise.py 导入干扰录音清单")
    if not TRAIN_NOISE.is_file():
        raise FileNotFoundError("请先使用 download_training_noise.py 准备训练用背景声")
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        for fold, n, mixes in pool.map(build_fold, range(11)):
            print(f"Fold {fold}: {n} windows, {mixes} training mixtures", flush=True)


if __name__ == "__main__":
    main()
