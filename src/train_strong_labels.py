from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from model_artifacts import make_estimator
from run_fair_experiments import load_feature_bundle
from strong_labels import DEFAULT_CLIPS, DEFAULT_EVENTS, read_clips, read_events, window_labels


def _fit_variant(
    bundle,
    targets: pd.DataFrame,
    train_folds: list[int],
    test_fold: int,
    *,
    use_strong: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = targets["fold"].isin(train_folds).to_numpy()
    train_target = targets.loc[positions, "strong_target"].to_numpy()
    train_ignore = targets.loc[positions, "strong_ignore"].to_numpy(dtype=bool)
    if use_strong:
        usable = ~train_ignore & np.isfinite(train_target)
    else:
        weak_target = targets.loc[positions, "label"].to_numpy(dtype=float)
        usable = np.isfinite(weak_target)
    train_positions = np.flatnonzero(positions)[usable]
    if len(train_positions) == 0:
        raise ValueError("训练集为空")
    if use_strong:
        y_train = targets.loc[train_positions, "strong_target"].to_numpy(dtype=np.int64)
    else:
        y_train = targets.loc[train_positions, "label"].to_numpy(dtype=np.int64)
    estimator = make_estimator("logistic_regression")
    estimator.fit(bundle.features[train_positions], y_train)

    test_positions_mask = (targets["fold"] == test_fold).to_numpy()
    test_frame = targets.loc[test_positions_mask].copy()
    test_ignore = test_frame["strong_ignore"].to_numpy(dtype=bool)
    test_target = test_frame["strong_target"].to_numpy(dtype=float)
    usable_test = (~test_ignore) & np.isfinite(test_target)
    test_positions = np.flatnonzero(test_positions_mask)[usable_test]
    y_test = test_target[usable_test].astype(np.int64)
    probabilities = estimator.predict_proba(bundle.features[test_positions])[:, 1]
    return y_test, probabilities, test_positions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="比较弱标签与人工强标签（需先完成时间级标注）"
    )
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--mode", default="mfcc")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--output", type=Path, default=Path("outputs/strong_label_comparison.json"))
    args = parser.parse_args()

    events = read_events(args.events)
    clips = read_clips(args.clips)
    if clips.empty:
        raise FileNotFoundError(
            f"没有人工标注：{args.clips}。先完成标注并运行 src/strong_labels.py import。"
        )
    complete = clips[clips["status"] == "complete"].copy()
    if complete.empty:
        raise ValueError("标注表中没有 status=complete 的录音")
    annotated_ids = {int(value) for value in complete["clip_id"]}
    bundle = load_feature_bundle(args.mode)
    targets = window_labels(
        bundle.windows,
        events,
        annotated_ids,
        boundary_threshold=0.5,
    )
    targets["fold"] = bundle.windows["fold"]

    available_folds = sorted(targets.loc[targets["strong_source"] == "strong", "fold"].unique())
    rows: list[dict] = []
    for test_fold in available_folds:
        if not any(targets.loc[targets["fold"] == test_fold, "strong_source"] == "strong"):
            continue
        train_folds = [fold for fold in sorted(bundle.windows["fold"].unique()) if fold != test_fold]
        result = {"fold": int(test_fold)}
        for variant, use_strong in (("weak_baseline", False), ("strong_mixed", True)):
            y_test, probabilities, _ = _fit_variant(
                bundle,
                targets,
                train_folds,
                int(test_fold),
                use_strong=use_strong,
            )
            prediction = (probabilities >= 0.5).astype(np.int64)
            result[variant] = {
                "test_windows": int(len(y_test)),
                "precision": round(precision_score(y_test, prediction, zero_division=0), 4),
                "recall": round(recall_score(y_test, prediction, zero_division=0), 4),
            }
        rows.append(result)

    if not rows:
        raise ValueError("没有可用于留一 fold 测试的人工标注")
    report = {
        "feature_mode": args.mode,
        "events_path": str(args.events),
        "clips_path": str(args.clips),
        "annotated_clips": len(annotated_ids),
        "boundary_rule": "窗内鸣笛占比≥0.5为正，0为负，中间ignore",
        "threshold": 0.5,
        "note": (
            "weak_baseline 用整段弱标签训练；strong_mixed 对已标注录音使用强标签和ignore，"
            "对未标注录音保留弱标签。两者都在已标注测试 fold 的非ignore窗口上评估。"
            "这仍然只是窗口级试点，不能代替事件级验证。"
        ),
        "folds": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"强标签试点对比：{args.output}")
    for row in rows:
        print(
            f"Fold{row['fold']}: weak P/R={row['weak_baseline']['precision']:.3f}/"
            f"{row['weak_baseline']['recall']:.3f}; strong P/R="
            f"{row['strong_mixed']['precision']:.3f}/{row['strong_mixed']['recall']:.3f}"
        )


if __name__ == "__main__":
    main()
