from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "outputs" / "urbansound8k_features_0p5s.npz"
DEFAULT_WINDOWS = ROOT / "outputs" / "urbansound8k_feature_windows_0p5s.csv"
DEFAULT_REPORT = ROOT / "outputs" / "urbansound8k_threshold_tuning_nested_cv.json"
CANDIDATE_THRESHOLDS = (0.5, 0.6, 0.65, 0.7, 0.75, 0.8)


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
    )


def run_evaluation(features_path: Path, windows_path: Path) -> dict:
    with np.load(features_path) as cached:
        features = cached["features"]
    windows = pd.read_csv(windows_path)
    if len(features) != len(windows):
        raise ValueError("特征数量与窗口索引行数不一致")

    labels = windows["label"].to_numpy(dtype=np.int64)
    folds = windows["fold"].to_numpy(dtype=np.int64)
    fold_rows: list[dict] = []
    predictions: dict[str, dict[str, list[np.ndarray]]] = {
        str(threshold): {"truth": [], "probability": []}
        for threshold in CANDIDATE_THRESHOLDS
    }
    predictions["nested"] = {"truth": [], "probability": []}

    for test_fold in sorted(np.unique(folds)):
        train_mask = folds != test_fold
        test_mask = folds == test_fold
        available_folds = sorted(int(fold) for fold in np.unique(folds[train_mask]))
        calibration_fold = available_folds[-1]
        calibration_mask = folds == calibration_fold
        calibration_train_mask = train_mask & ~calibration_mask

        calibration_model = make_model()
        calibration_model.fit(features[calibration_train_mask], labels[calibration_train_mask])
        calibration_scores = calibration_model.predict_proba(
            features[calibration_mask]
        )[:, 1]
        candidates = np.arange(0.30, 0.901, 0.01)
        calibration_f1 = [
            f1_score(
                labels[calibration_mask],
                calibration_scores >= threshold,
                zero_division=0,
            )
            for threshold in candidates
        ]
        best_index = int(np.argmax(calibration_f1))
        selected_threshold = float(round(float(candidates[best_index]), 2))

        model = make_model()
        model.fit(features[train_mask], labels[train_mask])
        test_scores = model.predict_proba(features[test_mask])[:, 1]
        test_truth = labels[test_mask]
        for threshold in CANDIDATE_THRESHOLDS:
            key = str(threshold)
            predictions[key]["truth"].append(test_truth)
            predictions[key]["probability"].append(test_scores)
        predictions["nested"]["truth"].append(test_truth)
        predictions["nested"]["probability"].append(
            (test_scores >= selected_threshold).astype(np.int8)
        )

        fold_rows.append(
            {
                "fold": int(test_fold),
                "calibration_fold": int(calibration_fold),
                "selected_threshold": selected_threshold,
                "calibration_f1": round(float(calibration_f1[best_index]), 4),
                "test_precision": round(
                    precision_score(
                        test_truth, test_scores >= selected_threshold, zero_division=0
                    ),
                    4,
                ),
                "test_recall": round(
                    recall_score(
                        test_truth, test_scores >= selected_threshold, zero_division=0
                    ),
                    4,
                ),
                "test_f1": round(
                    f1_score(
                        test_truth, test_scores >= selected_threshold, zero_division=0
                    ),
                    4,
                ),
            }
        )
        print(
            f"Fold{test_fold}: 使用 Fold{calibration_fold} 校准，"
            f"选择门槛 {selected_threshold:.2f}"
        )

    overall: list[dict] = []
    for key, parts in predictions.items():
        truth = np.concatenate(parts["truth"])
        scores = np.concatenate(parts["probability"])
        predicted = scores.astype(bool) if key == "nested" else scores >= float(key)
        true_negative, false_positive, false_negative, true_positive = confusion_matrix(
            truth, predicted, labels=[0, 1]
        ).ravel()
        overall.append(
            {
                "threshold": "nested per-fold" if key == "nested" else float(key),
                "precision": round(
                    precision_score(truth, predicted, zero_division=0), 4
                ),
                "recall": round(recall_score(truth, predicted, zero_division=0), 4),
                "f1": round(f1_score(truth, predicted, zero_division=0), 4),
                "false_positive": int(false_positive),
                "false_negative": int(false_negative),
            }
        )

    return {
        "method": (
            "每个外层测试 fold 都完全留出；门槛只从另一个训练 fold 校准，"
            "再用其余训练 folds 训练模型；特征为现有 0.5 秒窗口 MFCC 均值和标准差。"
        ),
        "folds": fold_rows,
        "overall_thresholds": overall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="用不接触外层测试 fold 的方式，对照鸣笛判断门槛。"
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--windows", type=Path, default=DEFAULT_WINDOWS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    report = run_evaluation(args.features, args.windows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"门槛对照结果：{args.report}")
    for row in report["overall_thresholds"]:
        print(
            f"门槛 {row['threshold']}: 精确率={row['precision']:.3f}, "
            f"召回率={row['recall']:.3f}, F1={row['f1']:.3f}"
        )


if __name__ == "__main__":
    main()
