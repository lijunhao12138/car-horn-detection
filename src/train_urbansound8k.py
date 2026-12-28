from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "outputs" / "urbansound8k_features.npz"
DEFAULT_WINDOWS = ROOT / "outputs" / "urbansound8k_feature_windows.csv"
DEFAULT_REPORT = ROOT / "outputs" / "urbansound8k_cv_metrics.csv"


def run_cross_validation(
    features_path: Path, windows_path: Path
) -> pd.DataFrame:
    with np.load(features_path) as cached:
        features = cached["features"]
    windows = pd.read_csv(windows_path)
    if len(features) != len(windows):
        raise ValueError("特征数量与窗口索引行数不一致")

    labels = windows["label"].to_numpy(dtype=np.int64)
    folds = windows["fold"].to_numpy(dtype=np.int64)
    reports: list[dict] = []
    all_truth: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []

    for test_fold in sorted(np.unique(folds)):
        train_mask = folds != test_fold
        test_mask = folds == test_fold
        if len(np.unique(labels[train_mask])) < 2 or len(np.unique(labels[test_mask])) < 2:
            raise ValueError(f"fold{test_fold} 的训练或测试数据缺少一个类别")

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        )
        model.fit(features[train_mask], labels[train_mask])
        prediction = model.predict(features[test_mask])
        truth = labels[test_mask]
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
        reports.append(
            {
                "fold": int(test_fold),
                "train_windows": int(train_mask.sum()),
                "test_windows": int(test_mask.sum()),
                "horn_precision": precision_score(truth, prediction, zero_division=0),
                "horn_recall": recall_score(truth, prediction, zero_division=0),
                "horn_f1": f1_score(truth, prediction, zero_division=0),
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            }
        )
        all_truth.append(truth)
        all_predictions.append(prediction)
        print(
            f"fold{test_fold}: 鸣笛精确率={reports[-1]['horn_precision']:.3f}, "
            f"召回率={reports[-1]['horn_recall']:.3f}, "
            f"F1={reports[-1]['horn_f1']:.3f}"
        )

    truth_all = np.concatenate(all_truth)
    prediction_all = np.concatenate(all_predictions)
    tn, fp, fn, tp = confusion_matrix(truth_all, prediction_all, labels=[0, 1]).ravel()
    reports.append(
        {
            "fold": "overall",
            "train_windows": "",
            "test_windows": int(len(truth_all)),
            "horn_precision": precision_score(
                truth_all, prediction_all, zero_division=0
            ),
            "horn_recall": recall_score(truth_all, prediction_all, zero_division=0),
            "horn_f1": f1_score(truth_all, prediction_all, zero_division=0),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        }
    )
    return pd.DataFrame(reports)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="使用官方 fold1-fold10 进行鸣笛二分类交叉验证。"
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--windows", type=Path, default=DEFAULT_WINDOWS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    report = run_cross_validation(args.features, args.windows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, index=False, encoding="utf-8-sig")
    print(f"\n交叉验证报告：{args.report}")
    print(report.tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
