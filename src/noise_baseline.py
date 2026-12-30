"""Evaluate the two original artifacts before updating them in place."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from event_metrics import aggregate_event_evaluations, evaluate_events
from event_postprocess import detect_events
from model_artifacts import load_artifact
from prepare_urbansound8k import DEFAULT_DATA_HOME, DEFAULT_OUTPUT, ROOT
from wav_io import read_wav_for_model


OUTPUTS = ROOT / "outputs"


def clip_counts(artifact, clips):
    """Count each clip at most once, regardless of the number of detected events."""
    counts = {}
    for label, path in clips:
        audio, rate = read_wav_for_model(path)
        _, events = detect_events(audio, rate, artifact)
        row = counts.setdefault(label, {"count": 0, "triggered": 0})
        row["count"] += 1
        row["triggered"] += int(not events.empty)
    return counts


def totals(counts):
    return {key: sum(row[key] for row in counts.values()) for key in ("count", "triggered")}


def evaluate(artifact, fold10, extra):
    by_class = clip_counts(artifact, fold10)
    positive = by_class.pop("car_horn")
    negative = totals(by_class)
    extra_by_class = clip_counts(artifact, extra)

    suite = OUTPUTS / "event_suite" / "fold10"
    results = {}
    for condition in ("clean", "siren", "engine"):
        audio, rate = read_wav_for_model(suite / f"{condition}.wav")
        _, events = detect_events(audio, rate, artifact)
        truth = pd.read_csv(suite / f"{condition}_truth.csv")
        results[condition] = evaluate_events(truth, events, duration_seconds=len(audio) / rate)
    details = {
        name: {key: result[f"{key}_event_count"] for key in ("matched", "truth", "detected")}
        for name, result in results.items()
    }
    return {
        "negative_count": negative["count"],
        "triggered": negative["triggered"],
        "positive_count": positive["count"],
        "hits": positive["triggered"],
        "by_class": by_class,
        "extra": totals(extra_by_class),
        "extra_by_class": extra_by_class,
        "demo": details["clean"],
        "details": details,
        "event_f1": aggregate_event_evaluations(results.values())["event_f1"],
    }


def benchmark_clips():
    manifest = pd.read_csv(DEFAULT_OUTPUT)
    review = pd.read_csv(ROOT / "data/noise_review/manifest.csv")
    fold10 = [(row["class"], DEFAULT_DATA_HOME / row.audio_path)
              for _, row in manifest[manifest.fold == 10].iterrows()]
    # Local review candidates are already represented in the original data.
    extra = [(row["class"], ROOT / row.path)
             for _, row in review[review.source != "local"].iterrows()]
    if len(extra) != 106 or len(fold10) != 309:
        raise ValueError("The original benchmark requires 309 Fold10 and 106 external clips.")
    return fold10, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    models = {
        "mfcc": load_artifact(args.model_dir / "final_model.joblib"),
        "logmel": load_artifact(args.model_dir / "final_model_logmel.joblib"),
    }
    if any(model.metadata.get("noise_revision") for model in models.values()):
        raise SystemExit("Refusing to overwrite the baseline with revised models.")
    fold10, extra = benchmark_clips()
    report = {}
    with threadpool_limits(limits=1):
        for model_id, artifact in models.items():
            print(f"Evaluating original {model_id}...", flush=True)
            report[model_id] = evaluate(artifact, fold10, extra)
            print(model_id, report[model_id], flush=True)
    (OUTPUTS / "noise_baseline.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
