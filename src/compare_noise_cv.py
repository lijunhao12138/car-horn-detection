"""Reproduce the original clip-level ten-fold baseline without writing model files."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from finalize_logmel import MODEL_SPECS
from model_artifacts import make_estimator
from noise_baseline import OUTPUTS
from prepare_noise import CACHE
from run_fair_experiments import load_feature_bundle
from train_noise import FOLDS, metrics


def original_windows():
    # These cache rows supply only the original waveforms' energy masks.
    # Revised classifier features and augmented examples are never used here.
    data = pd.concat(
        [pd.read_csv(CACHE / f"{fold}.csv", dtype={"source": str}) for fold in FOLDS],
        ignore_index=True,
    )
    return data.loc[data.kind == "original"].copy()


def evaluate_spec(spec, originals, baseline):
    bundle = load_feature_bundle(spec["feature_mode"])
    windows = bundle.windows.rename(columns={
        "slice_file_name": "name", "start_time": "start", "end_time": "end",
    })
    # Keep all cached windows (including zero-padded tails) in training, just as
    # finalize_logmel._build_model_artifact did. At inference only full windows
    # are scored. A clip shorter than 0.5 s still contributes one decision.
    keys = ["name", "start", "end", "class", "fold"]
    full = windows.loc[windows.end - windows.start == .5, keys].copy()
    full["feature_row"] = full.index
    gates = originals.loc[originals.end - originals.start == .5, keys + ["active"]]
    aligned = full.merge(gates, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not aligned["_merge"].eq("both").all():
        raise ValueError("Legacy features and noise cache disagree on full windows.")

    clips = windows.groupby(["name", "class", "fold"], as_index=False).end.max()
    clips["short"] = clips.end < .5
    clips["triggered"] = False
    labels = bundle.labels
    folds = []
    for fold in FOLDS:
        train = np.concatenate([bundle.indices_by_fold[f] for f in FOLDS if f != fold])
        estimator = make_estimator("logistic_regression")
        estimator.fit(bundle.features[train], labels[train])
        test = aligned.loc[(aligned.fold == fold) & aligned.active]
        scores = estimator.predict_proba(bundle.features[test.feature_row.to_numpy()])[:, 1]
        # Multiple positive windows in one clip count as a single trigger.
        triggered = test.loc[scores >= spec["threshold"], "name"]
        held_out = clips.fold == fold
        clips.loc[held_out, "triggered"] = clips.loc[held_out, "name"].isin(triggered)
        folds.append({"fold": fold, **metrics(clips.loc[held_out])})

    counts = ("hits", "positive_count", "triggered", "negative_count")
    differences = {key: folds[-1][key] - baseline[key] for key in counts}
    # Compare the independently refitted fold to the direct WAV benchmark.
    # Never substitute the stored model's predictions into cross-validation.
    if any(differences.values()):
        print(spec["id"], "Fold10 refit minus original WAV benchmark", differences, flush=True)
    return {
        "threshold": spec["threshold"],
        "overall": metrics(clips),
        "short": metrics(clips[clips.short]),
        "complete": metrics(clips[~clips.short]),
        "folds": folds,
        "fold10_original_wav": {key: baseline[key] for key in counts},
        "fold10_refit_minus_original": differences,
    }


def main():
    baseline = json.loads((OUTPUTS / "noise_baseline.json").read_text(encoding="utf-8"))
    originals = original_windows()
    source_folds = originals.groupby("source").fold.nunique()
    report = {
        "note": (
            "复现原版十折训练，保留官方折分配及跨折同源切片，原版训练和测试可能包含同源录音。"
            "原版阈值来自既往开发，结果仅用于前后对照。每段计一次，短于 0.5 秒视作未触发。"
            "各折均重新拟合，临近阈值的预测可能与原权重不同。Fold10 原版实测以 noise_baseline.json 为准。"
        ),
        "cross_fold_sources": source_folds[source_folds > 1].index.tolist(),
    }
    with threadpool_limits(limits=1):
        for spec in MODEL_SPECS:
            key = spec["id"]
            report[key] = evaluate_spec(spec, originals, baseline[key])
            print(key, report[key]["overall"], "Fold10", report[key]["folds"][-1], flush=True)
    (OUTPUTS / "noise_cv_baseline.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
