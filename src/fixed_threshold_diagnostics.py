from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from event_metrics import aggregate_event_evaluations, evaluate_events
from event_mixes import CONDITIONS, build_event_suite_for_fold
from event_postprocess import events_from_window_scores
from model_artifacts import make_estimator, raw_probabilities
from prepare_urbansound8k import DEFAULT_DATA_HOME, DEFAULT_OUTPUT
from run_fair_experiments import (
    DEFAULT_EVENT_SUITE_DIR,
    EventFeatureCache,
    load_feature_bundle,
    parse_configs,
)

ROOT = Path(__file__).resolve().parents[1]
DEV_FOLDS = list(range(1, 10))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="诊断固定门槛在开发折事件混合录音上的表现（不用于调 Fold10）"
    )
    parser.add_argument("--configs", default="logistic_regression:mfcc")
    parser.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--merge-gaps", default="0.3,0.4,0.5")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "fixed_threshold_diagnostics.json")
    args = parser.parse_args()

    manifest = pd.read_csv(DEFAULT_OUTPUT, encoding="utf-8-sig")
    for fold in range(1, 11):
        build_event_suite_for_fold(manifest, DEFAULT_DATA_HOME, fold, DEFAULT_EVENT_SUITE_DIR)
    thresholds = [float(value) for value in args.thresholds.split(",")]
    merge_gaps = [float(value) for value in args.merge_gaps.split(",")]
    reports = []
    for config in parse_configs(args.configs):
        bundle = load_feature_bundle(config.feature_mode)
        labels = bundle.labels
        event_cache = EventFeatureCache(config.feature_mode, manifest, DEFAULT_EVENT_SUITE_DIR)
        evals_by_combo: dict[tuple[float, float], list[dict]] = {
            (threshold, gap): [] for threshold in thresholds for gap in merge_gaps
        }
        folds_by_combo: dict[tuple[float, float], list[list[dict]]] = {
            (threshold, gap): []
            for threshold in thresholds
            for gap in merge_gaps
        }
        for test_fold in DEV_FOLDS:
            train_indices = np.concatenate(
                [bundle.indices_by_fold[fold] for fold in DEV_FOLDS if fold != test_fold]
            )
            estimator = make_estimator(config.model)
            estimator.fit(bundle.features[train_indices], labels[train_indices])
            cases = [event_cache.get(test_fold, condition) for condition in CONDITIONS]
            probabilities = [raw_probabilities(estimator, case.features) for case in cases]
            for threshold in thresholds:
                for gap in merge_gaps:
                    fold_evaluations: list[dict] = []
                    for case, values in zip(cases, probabilities):
                        events = events_from_window_scores(
                            case.frame.assign(probability=values),
                            threshold,
                            0.5,
                            0.25,
                            merge_gap=gap,
                        )
                        evaluation = evaluate_events(
                            case.truth,
                            events,
                            duration_seconds=case.duration_seconds,
                        )
                        evals_by_combo[(threshold, gap)].append(evaluation)
                        fold_evaluations.append(evaluation)
                    folds_by_combo[(threshold, gap)].append(fold_evaluations)
        rows = []
        for (threshold, gap), evaluations in evals_by_combo.items():
            summary = aggregate_event_evaluations(evaluations)
            fold_metrics = [
                {
                    "fold": int(test_fold),
                    **aggregate_event_evaluations(fold_evaluations),
                }
                for test_fold, fold_evaluations in zip(
                    DEV_FOLDS, folds_by_combo[(threshold, gap)]
                )
            ]
            fold_f1 = [item["event_f1"] for item in fold_metrics]
            rows.append(
                {
                    "threshold": threshold,
                    "merge_gap": gap,
                    **summary,
                    "mean_fold_event_f1": round(float(np.mean(fold_f1)), 4),
                    "worst_fold_event_f1": round(float(np.min(fold_f1)), 4),
                    "fold_event_f1": {
                        str(item["fold"]): item["event_f1"] for item in fold_metrics
                    },
                }
            )
        rows.sort(key=lambda item: (-item["event_f1"], item["false_alarms_per_minute"]))
        reports.append(
            {
                "config_id": config.id,
                "model": config.model,
                "feature_mode": config.feature_mode,
                "development_folds": DEV_FOLDS,
                "note": "固定门槛诊断，使用开发折测试；Fold10 未参与。",
                "rows": rows,
            }
        )
        print(f"{config.id}")
        for row in rows[:3]:
            print(
                f"  threshold={row['threshold']:.2f} gap={row['merge_gap']:.2f} "
                f"event P/R/F1={row['event_precision']:.3f}/{row['event_recall']:.3f}/"
                f"{row['event_f1']:.3f} FP/min={row['false_alarms_per_minute']:.2f}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"诊断报告：{args.output}")


if __name__ == "__main__":
    main()
