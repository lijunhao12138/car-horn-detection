"""Refit the existing MFCC and Log-Mel logistic regressions, with grouped evaluation."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import prepare_noise
from event_metrics import evaluate_events
from event_postprocess import adjust_confidence, detect_events
from model_artifacts import ModelArtifact, make_estimator
from noise_baseline import OUTPUTS, benchmark_clips, evaluate
from prepare_noise import CACHE, TRAIN_NOISE
from wav_io import read_wav_for_model

SPECS = {
    "mfcc": ("mfcc_delta_spectral", "MFCC 特征（课设要求）", slice(0, 60), ""),
    "logmel": ("logmel", "Log-Mel 改进对比（80 维）", slice(60, 140), "_logmel"),
}
FOLDS = tuple(range(1, 11))
RISE_WEIGHTS = {"mfcc": 1.2, "logmel": 1.4}
THRESHOLD = .8
BACKGROUND_WEIGHT = .25


def training_mask(data, held_out):
    in_scope = (data.fold.isin(FOLDS) & data.kind.isin(["original", "mix"])) | (
        (data.fold == 0) & (data.kind == "background")
    )
    return (in_scope & ~data.fold.isin(held_out) & (data.review != "excluded")).to_numpy()


def fit(features, labels, weights):
    """Mine hard negatives strictly within the training partition, then refit in place."""
    estimator = make_estimator("logistic_regression")
    estimator.fit(features, labels, logisticregression__sample_weight=weights)
    difficult = ~labels & (estimator.predict_proba(features)[:, 1] > .55)
    estimator.fit(features, labels, logisticregression__sample_weight=weights * (1 + 1.5 * difficult))
    return estimator, int(difficult.sum())


def clip_scores(test, probabilities, rise_weight):
    # One decision per original recording. Hysteresis only extends intervals
    # after a threshold crossing, so max(active scores) is sufficient.
    rows = []
    for name, indices in test.groupby("name", sort=False).indices.items():
        clip = test.iloc[indices]
        active = clip.active.to_numpy()
        adjusted = adjust_confidence(probabilities[indices], clip.tone.to_numpy(),
                                     clip.strength.to_numpy(), active, rise_weight=rise_weight)
        rows.append((name, clip["class"].iat[0], clip.fold.iat[0], float((adjusted * active).max()),
                     bool(clip.end.iat[-1] < .5)))
    return pd.DataFrame(rows, columns=["clip", "class", "fold", "score", "short"])


def metrics(segments):
    positive = segments["class"] == "car_horn"
    predicted = segments.triggered
    hits = int((positive & predicted).sum())
    triggered = int((~positive & predicted).sum())
    positives = int(positive.sum())
    negatives = len(positive) - positives
    return {
        "hits": hits, "positive_count": positives, "triggered": triggered, "negative_count": negatives,
        "precision": hits / max(1, hits + triggered), "recall": hits / max(1, positives),
        "accuracy": (hits + negatives - triggered) / len(positive),
        "f1": 2 * hits / max(1, positives + hits + triggered),
    }


def load_features(section):
    rows, vectors = [], []
    for fold in (0, *FOLDS):
        table = pd.read_csv(CACHE / f"{fold}.csv", dtype={"source": str})
        x = np.load(CACHE / f"{fold}.npy")
        if len(table) != len(x) or x.shape[1] != 140 or not (table.fold == fold).all():
            raise ValueError(f"Fold {fold} 特征文件不一致")
        rows.append(table)
        vectors.append(x[:, section])
    data = pd.concat(rows, ignore_index=True)
    return data, np.vstack(vectors).astype(np.float64)


def cross_validate(model_id):
    mode, name, section, _ = SPECS[model_id]
    data, x = load_features(section)
    labels = (data["class"] == "car_horn").to_numpy()
    # A quiet window in a horn-tagged recording may contain only background.
    weights = np.where(labels, .04 + .96 * data.strength**2, 1.)
    weights[data.kind == "background"] = BACKGROUND_WEIGHT
    weights[data.review == "negative"] = 2.
    parts, folds = [], []
    # One fixed operating point for both pipelines and all outer folds.
    threshold = THRESHOLD
    rise_weight = RISE_WEIGHTS[model_id]
    for fold in FOLDS:
        train = training_mask(data, [fold])
        test = (data.kind == "original") & (data.fold == fold)
        held_sources = set(data.loc[test, "source"])
        training_sources = set(data.loc[train, "source"].str.split("+", regex=False).explode())
        if held_sources.intersection(training_sources):
            raise ValueError(f"Fold {fold} 训练/测试存在同源音频")
        estimator, hard = fit(x[train], labels[train], weights[train])
        predictions = clip_scores(data[test], estimator.predict_proba(x[test])[:, 1], rise_weight)
        predictions["triggered"] = predictions.score >= threshold
        parts.append(predictions)
        folds.append(dict(fold=fold, difficult_windows=hard, **metrics(predictions)))
        print(model_id, "fold", fold, folds[-1], flush=True)
    # Last iteration held out Fold10. Only that fitted estimator is deployed.
    feature_text = ("13 维 MFCC 均值与标准差、一阶差分和 4 个频谱统计量"
                    if model_id == "mfcc" else "40 个对数梅尔频带的均值与标准差")
    metadata = {
        "noise_revision": 1, "id": model_id, "model": "logistic_regression",
        "display_name": name, "role": "primary" if model_id == "mfcc" else "comparison",
        "description": f"{feature_text}。先抑制低频轰鸣，再结合谐波、音量变化和相邻窗口调整分数。",
        "trained_on_folds": list(FOLDS[:-1]), "feature_mode": mode, "feature_dimensions": x.shape[1],
        "threshold": threshold, "merge_gap": .5,
        "rise_weight": rise_weight, "background_weight": BACKGROUND_WEIGHT,
        "background_clips": int(data.loc[data.kind == "background", "name"].nunique()),
        "mixtures": int((train & (data.kind == "mix")).sum()),
        "difficult_windows": hard,
    }
    artifact = ModelArtifact(estimator, mode, threshold, .5, metadata=metadata)
    return artifact, pd.concat(parts, ignore_index=True), folds


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate_model(model_id, staging):
    with threadpool_limits(limits=1):
        artifact, predictions, folds = cross_validate(model_id)
        after = evaluate(artifact, *benchmark_clips())
        for key in ("hits", "positive_count", "negative_count", "triggered"):
            if folds[-1][key] != after[key]:
                raise RuntimeError(f"缓存与离线检测结果不一致 {model_id} {key}")
        audio, rate = read_wav_for_model(OUTPUTS / "final_demo_fold10.wav")
        _, detected = detect_events(audio, rate, artifact)
        truth = pd.read_csv(OUTPUTS / "final_demo_fold10_truth.csv")
        demo = evaluate_events(truth, detected, duration_seconds=len(audio) / rate)

    before = json.loads((OUTPUTS / "noise_baseline.json").read_text(encoding="utf-8"))[model_id]
    suffix = SPECS[model_id][-1]
    model_file = f"final_model{suffix}.joblib"
    demo.update(model=model_file, threshold=artifact.threshold, merge_gap=artifact.merge_gap,
                audio="final_demo_fold10.wav", note="Fold10 为受控验收，开发期间已查看。")
    write_json(staging / f"final_demo_evaluation{suffix}.json", demo)
    detected.to_csv(staging / f"final_demo_fold10{suffix}_detections.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(staging / f"noise_cv_{model_id}.csv", index=False, encoding="utf-8-sig")
    artifact.save(staging / model_file)
    result = {
        "id": model_id, "name": artifact.metadata["display_name"], "training": artifact.metadata,
        "before": before, "after": after, "folds": folds, "overall": metrics(predictions),
        "fold10_short": metrics(predictions[(predictions.fold == 10) & predictions.short]),
        "fold10_complete": metrics(predictions[(predictions.fold == 10) & ~predictions.short]),
        "short": metrics(predictions[predictions.short]),
        "complete": metrics(predictions[~predictions.short]),
    }
    old_cv = OUTPUTS / "noise_cv_baseline.json"
    if old_cv.is_file():
        original = json.loads(old_cv.read_text(encoding="utf-8"))[model_id]
        result["original_cv"] = {k: original[k] for k in ("overall", "short", "complete")}
    print(model_id, "overall", result["overall"], "Fold10", after, flush=True)
    return result


def main():
    # Re-extract every time, including any newly reviewed labels. Never read
    # the legacy feature files or reuse the pre-update scaler.
    from download_training_noise import prepare
    prepare(verify=True)
    prepare_noise.main()
    with TemporaryDirectory(dir=CACHE) as temp:
        staging = Path(temp)
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(evaluate_model, key, staging) for key in SPECS]
            results = [job.result() for job in jobs]
        report = {
            "unit": "clip", "threshold_policy": "fixed across 10 official folds",
            "noise_train_counts": pd.read_csv(TRAIN_NOISE)["class"].value_counts().to_dict(),
            "note": "原库仅有整段弱标签。Fold10 已在开发期间查看，外部测试集未经人工复核。"
                    "受控录音按插入区间与检测区间 IoU >= 0.30 一对一匹配。",
            "models": results,
        }
        write_json(staging / "noise_report.json", report)
        if any(m["after"]["demo"] != {"matched": 3, "truth": 3, "detected": 3} for m in results):
            raise RuntimeError("30 秒验收未通过，保留原有权重和报告")
        for path in staging.iterdir():
            path.replace(OUTPUTS / path.name)
        print("Updated the two existing artifacts and outputs/noise_report.json")


if __name__ == "__main__":
    main()
