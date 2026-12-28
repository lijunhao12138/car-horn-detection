from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from audio_features import SAMPLE_RATE, extract_features, sliding_windows
from make_continuous_test import evaluate_events
from wav_io import read_wav_for_model


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "outputs" / "urbansound8k_features_0p5s.npz"
DEFAULT_WINDOWS = ROOT / "outputs" / "urbansound8k_feature_windows_0p5s.csv"
DEFAULT_REPORT = ROOT / "outputs" / "urbansound8k_classifier_comparison_cv.json"


def make_models() -> dict[str, object]:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=120,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        ),
    }


def run_comparison(features_path: Path, windows_path: Path) -> dict:
    with np.load(features_path) as cached:
        features = cached["features"]
    windows = pd.read_csv(windows_path)
    if len(features) != len(windows):
        raise ValueError("特征数量与窗口索引行数不一致")

    labels = windows["label"].to_numpy(dtype=np.int64)
    folds = windows["fold"].to_numpy(dtype=np.int64)
    overall: dict[str, dict[str, int]] = {}
    fold_rows: list[dict] = []
    elapsed: dict[str, float] = {}
    event_rows: list[dict] = []
    folds_to_test = sorted(int(fold) for fold in np.unique(folds))

    for model_name, prototype in make_models().items():
        overall_truth: list[np.ndarray] = []
        overall_prediction: list[np.ndarray] = []
        started = perf_counter()
        for test_fold in folds_to_test:
            train_mask = folds != test_fold
            test_mask = folds == test_fold
            model = clone(prototype)
            model.fit(features[train_mask], labels[train_mask])
            prediction = model.predict(features[test_mask]).astype(np.int8)
            truth = labels[test_mask]
            tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
            fold_rows.append(
                {
                    "model": model_name,
                    "fold": test_fold,
                    "precision": round(
                        precision_score(truth, prediction, zero_division=0), 4
                    ),
                    "recall": round(recall_score(truth, prediction, zero_division=0), 4),
                    "f1": round(f1_score(truth, prediction, zero_division=0), 4),
                    "false_positive": int(fp),
                    "false_negative": int(fn),
                }
            )
            overall_truth.append(truth)
            overall_prediction.append(prediction)
            print(
                f"{model_name} fold{test_fold}: "
                f"P={fold_rows[-1]['precision']:.3f} "
                f"R={fold_rows[-1]['recall']:.3f} "
                f"F1={fold_rows[-1]['f1']:.3f}",
                flush=True,
            )

        truth = np.concatenate(overall_truth)
        prediction = np.concatenate(overall_prediction)
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
        overall[model_name] = {
            "precision": round(precision_score(truth, prediction, zero_division=0), 4),
            "recall": round(recall_score(truth, prediction, zero_division=0), 4),
            "f1": round(f1_score(truth, prediction, zero_division=0), 4),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        }
        elapsed[model_name] = round(perf_counter() - started, 2)

        if 10 in folds_to_test:
            train_mask = folds != 10
            event_model = clone(prototype)
            event_model.fit(features[train_mask], labels[train_mask])
            audio_path = ROOT / "outputs" / "continuous_test_fold10.wav"
            truth_path = ROOT / "outputs" / "continuous_test_fold10_truth.csv"
            audio, sample_rate = read_wav_for_model(audio_path, SAMPLE_RATE)
            predicted_windows = []
            for start, end, window in sliding_windows(
                audio,
                sample_rate,
                window_seconds=0.5,
                hop_seconds=0.25,
            ):
                if end - start < 0.5 - 1 / sample_rate:
                    continue
                probability = float(
                    event_model.predict_proba(
                        extract_features(window, sample_rate)[None, :]
                    )[0, 1]
                )
                if probability >= 0.5:
                    predicted_windows.append(
                        {
                            "start_time": start,
                            "end_time": end,
                            "probability": probability,
                        }
                    )
            event_list: list[dict] = []
            for item in predicted_windows:
                if (
                    not event_list
                    or item["start_time"] - event_list[-1]["last_positive_start"]
                    > 0.5 + 0.4
                ):
                    event_list.append(
                        {
                            "start_time": item["start_time"],
                            "end_time": item["end_time"],
                            "last_positive_start": item["start_time"],
                            "score": item["probability"],
                        }
                    )
                else:
                    event_list[-1]["end_time"] = item["end_time"]
                    event_list[-1]["last_positive_start"] = item["start_time"]
                    event_list[-1]["score"] = max(
                        event_list[-1]["score"], item["probability"]
                    )
            detections = pd.DataFrame(
                [
                    {
                        "event_id": index,
                        "start_time": round(max(0.0, event["start_time"] + 0.25), 3),
                        "end_time": round(
                            max(
                                0.0,
                                event["end_time"] - 0.25,
                            ),
                            3,
                        ),
                        "duration": round(
                            max(0.0, event["end_time"] - event["start_time"] - 0.5),
                            3,
                        ),
                        "score": round(event["score"], 4),
                    }
                    for index, event in enumerate(event_list, start=1)
                ]
            )
            event_truth = pd.read_csv(truth_path)
            event_report = evaluate_events(event_truth, detections)
            event_rows.append({"model": model_name, **event_report})

    return {
        "method": (
            "三个分类器使用相同的 0.5 秒窗口和现有 26 维 MFCC 统计特征；"
            "严格按 UrbanSound8K fold 留一测试；分类门槛均为各模型默认 0.50。"
            "此报告只比较窗口级结果，尚未替换演示模型。"
        ),
        "window_seconds": 0.5,
        "feature_dimensions": 26,
        "folds": fold_rows,
        "overall": overall,
        "fit_seconds": elapsed,
        "fold10_controlled_event_test": event_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="在相同特征与官方 fold 划分上比较现有分类器。"
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--windows", type=Path, default=DEFAULT_WINDOWS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    result = run_comparison(args.features, args.windows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"分类器比较报告：{args.report}")
    for name, metrics in result["overall"].items():
        print(
            f"{name}: P={metrics['precision']:.3f}, "
            f"R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}"
        )


if __name__ == "__main__":
    main()
