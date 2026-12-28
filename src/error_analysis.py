from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import precision_score, recall_score

from model_artifacts import make_estimator
from run_fair_experiments import load_feature_bundle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "outputs" / "urbansound8k_selected_manifest.csv"
DEFAULT_DATA_HOME = ROOT / "data" / "urbansound8k_selected"
DEFAULT_WORKLIST = ROOT / "outputs" / "annotation_worklist.csv"
DEFAULT_ERROR_WINDOWS = ROOT / "outputs" / "error_analysis_windows.csv"
DEFAULT_SUMMARY = ROOT / "outputs" / "error_analysis_summary.json"
DEFAULT_TOP_FP = ROOT / "outputs" / "error_analysis_top_false_positives.csv"
DEV_FOLDS = list(range(1, 10))


def infer_source_id(slice_file_name: str) -> str:
    return str(slice_file_name).split("-")[0]


def analyze_errors(
    *,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    bundle = load_feature_bundle("mfcc")
    labels = bundle.labels
    windows = bundle.windows.copy()
    error_frames: list[pd.DataFrame] = []
    fold_rows: list[dict] = []

    for test_fold in DEV_FOLDS:
        train_indices = np.concatenate(
            [bundle.indices_by_fold[fold] for fold in DEV_FOLDS if fold != test_fold]
        )
        test_indices = bundle.indices_by_fold[test_fold]
        estimator = make_estimator("logistic_regression")
        estimator.fit(bundle.features[train_indices], labels[train_indices])
        probabilities = estimator.predict_proba(bundle.features[test_indices])[:, 1]
        truth = labels[test_indices]
        prediction = (probabilities >= threshold).astype(np.int64)
        frame = windows.iloc[test_indices].copy()
        frame["probability"] = probabilities
        frame["prediction"] = prediction
        frame["error_type"] = np.where(
            (prediction == 1) & (truth == 0),
            "false_positive",
            np.where((prediction == 0) & (truth == 1), "false_negative", "correct"),
        )
        error_frames.append(frame[frame["error_type"] != "correct"])
        fold_rows.append(
            {
                "fold": int(test_fold),
                "training_folds": [fold for fold in DEV_FOLDS if fold != test_fold],
                "precision": round(
                    precision_score(truth, prediction, zero_division=0), 4
                ),
                "recall": round(recall_score(truth, prediction, zero_division=0), 4),
                "false_positive_windows": int(
                    np.sum((prediction == 1) & (truth == 0))
                ),
                "false_negative_windows": int(
                    np.sum((prediction == 0) & (truth == 1))
                ),
            }
        )

    errors = pd.concat(error_frames, ignore_index=True)
    errors["source_id"] = errors["slice_file_name"].map(infer_source_id)

    false_positives = errors[errors["error_type"] == "false_positive"].copy()
    clip_fp = (
        false_positives.groupby(
            ["clip_id", "slice_file_name", "class", "fold", "source_id"], as_index=False
        )
        .agg(
            false_positive_windows=("probability", "size"),
            max_probability=("probability", "max"),
            mean_probability=("probability", "mean"),
            first_fp_time=("start_time", "min"),
            last_fp_time=("end_time", "max"),
        )
        .sort_values(
            ["false_positive_windows", "max_probability"],
            ascending=[False, False],
        )
    )

    summary = {
        "model": "logistic_regression",
        "feature_mode": "mfcc",
        "window_seconds": 0.5,
        "hop_seconds": 0.25,
        "threshold": threshold,
        "fold10_used": False,
        "development_folds": DEV_FOLDS,
        "note": "训练每个测试 fold 时只使用 Fold1–9 中的其余 fold；Fold10 完全不参与。窗口标签仍是整段弱标签，这里的误报/漏检只是诊断线索。",
        "by_fold": fold_rows,
        "by_class": {
            class_name: {
                "false_positive_windows": int(
                    len(group[group["error_type"] == "false_positive"])
                ),
                "false_negative_windows": int(
                    len(group[group["error_type"] == "false_negative"])
                ),
            }
            for class_name, group in errors.groupby("class")
        },
        "total_false_positive_windows": int(
            (errors["error_type"] == "false_positive").sum()
        ),
        "total_false_negative_windows": int(
            (errors["error_type"] == "false_negative").sum()
        ),
    }
    return errors, clip_fp, summary, windows


def build_annotation_worklist(
    manifest: pd.DataFrame,
    clip_fp: pd.DataFrame,
    *,
    data_home: Path = DEFAULT_DATA_HOME,
    positive_per_fold: int = 5,
    negative_per_fold: int = 2,
    seed: int = 20241228,
) -> pd.DataFrame:
    rows: list[dict] = []
    manifest = manifest.copy()
    manifest["source_id"] = manifest["slice_file_name"].map(infer_source_id)

    for fold in DEV_FOLDS:
        fold_rows = manifest[
            (manifest["fold"] == fold) & (manifest["class"] == "car_horn")
        ].copy()
        durations = []
        for _, row in fold_rows.iterrows():
            info = sf.info(data_home / row["audio_path"])
            durations.append((float(info.duration), row))
        positive_pool = sorted(
            [item for item in durations if item[0] >= 0.5],
            key=lambda item: (-item[0], item[1]["slice_file_name"]),
        )
        if not positive_pool:
            positive_pool = sorted(
                durations,
                key=lambda item: (-item[0], item[1]["slice_file_name"]),
            )
        selected: list[tuple[float, pd.Series]] = []
        used_sources: set[str] = set()
        # 先覆盖较长录音，再补短录音，兼顾多事件和边界标注场景。
        longest = positive_pool[: max(1, positive_per_fold // 2)]
        for duration, row in longest:
            if row["source_id"] not in used_sources:
                selected.append((duration, row))
                used_sources.add(row["source_id"])
        remaining = [item for item in positive_pool if item[1]["source_id"] not in used_sources]
        rng = random.Random(seed + fold)
        rng.shuffle(remaining)
        for duration, row in remaining:
            if len(selected) >= positive_per_fold:
                break
            selected.append((duration, row))
            used_sources.add(row["source_id"])
        for duration, row in selected:
            rows.append(
                {
                    "clip_id": int(row["clip_id"]),
                    "slice_file_name": row["slice_file_name"],
                    "source_id": row["source_id"],
                    "fold": int(row["fold"]),
                    "class": row["class"],
                    "duration_sec": round(duration, 3),
                    "audio_path": row["audio_path"],
                    "selection_reason": "car_horn 时间级标注试点（按 fold 与来源分散）",
                }
            )

        negative_pool = clip_fp[clip_fp["fold"] == fold].copy()
        chosen: list[pd.Series] = []
        if not negative_pool.empty:
            sorted_pool = negative_pool.sort_values(
                ["false_positive_windows", "max_probability"],
                ascending=[False, False],
            )
            chosen.append(sorted_pool.iloc[0])
            first_class = sorted_pool.iloc[0]["class"]
            other = sorted_pool[sorted_pool["class"] != first_class]
            if not other.empty:
                chosen.append(other.iloc[0])
            if len(chosen) < negative_per_fold:
                for _, row in sorted_pool.iloc[1:].iterrows():
                    if len(chosen) >= negative_per_fold:
                        break
                    if int(row["clip_id"]) not in {int(item["clip_id"]) for item in chosen}:
                        chosen.append(row)
        for row in chosen:
            source = manifest[manifest["clip_id"] == int(row["clip_id"])].iloc[0]
            info = sf.info(data_home / source["audio_path"])
            rows.append(
                {
                    "clip_id": int(row["clip_id"]),
                    "slice_file_name": row["slice_file_name"],
                    "source_id": row["source_id"],
                    "fold": int(row["fold"]),
                    "class": row["class"],
                    "duration_sec": round(float(info.duration), 3),
                    "audio_path": source["audio_path"],
                    "selection_reason": "高误报负样本（按误报窗数和最大概率排序）",
                }
            )

    worklist = pd.DataFrame(rows).drop_duplicates(subset=["clip_id"])
    return worklist.sort_values(["fold", "class", "clip_id"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="开发折上的误差分析与标注工作清单")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--error-windows", type=Path, default=DEFAULT_ERROR_WINDOWS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--top-fp", type=Path, default=DEFAULT_TOP_FP)
    parser.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    parser.add_argument("--data-home", type=Path, default=DEFAULT_DATA_HOME)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    errors, clip_fp, summary, _ = analyze_errors(threshold=args.threshold)
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")
    worklist = build_annotation_worklist(
        manifest,
        clip_fp,
        data_home=args.data_home,
    )

    args.error_windows.parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(args.error_windows, index=False, encoding="utf-8-sig")
    clip_fp.to_csv(args.top_fp, index=False, encoding="utf-8-sig")
    args.worklist.parent.mkdir(parents=True, exist_ok=True)
    worklist.to_csv(args.worklist, index=False, encoding="utf-8-sig")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"误差窗口：{args.error_windows}（{len(errors)} 行）")
    print(f"误报 clip 排序：{args.top_fp}（{len(clip_fp)} 个）")
    print(f"标注工作清单：{args.worklist}（{len(worklist)} 条）")
    print(
        f"开发折窗口误报 {summary['total_false_positive_windows']}，"
        f"漏检 {summary['total_false_negative_windows']}"
    )


if __name__ == "__main__":
    main()
