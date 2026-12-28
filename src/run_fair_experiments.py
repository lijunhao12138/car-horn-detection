from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from audio_features import FEATURE_MODES, SAMPLE_RATE, extract_features, sliding_windows
from event_metrics import aggregate_event_evaluations, evaluate_events
from event_mixes import (
    CONDITIONS,
    CONDITION_NAMES,
    build_controlled_mix,
    build_event_suite_for_fold,
)
from event_postprocess import (
    events_from_window_scores,
    filter_quiet_windows,
    window_rms,
)
from model_artifacts import (
    ModelArtifact,
    MODEL_NAMES,
    ScoreCalibrator,
    decision_scores,
    make_estimator,
    raw_probabilities,
)
from prepare_urbansound8k import DEFAULT_DATA_HOME, DEFAULT_OUTPUT
from wav_io import read_wav_for_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_OUTPUT = ROOT / "outputs" / "fair_experiments_development.json"
DEFAULT_FINAL_REPORT = ROOT / "outputs" / "fair_experiment_report.json"
DEFAULT_FINAL_MODEL = ROOT / "outputs" / "final_model.joblib"
DEFAULT_EVENT_SUITE_DIR = ROOT / "outputs" / "event_suite"
FEATURE_PATHS = {
    "mfcc": (
        ROOT / "outputs" / "urbansound8k_features_mfcc_0p5s.npz",
        ROOT / "outputs" / "urbansound8k_feature_windows_mfcc_0p5s.csv",
    ),
    "mfcc_delta_spectral": (
        ROOT / "outputs" / "urbansound8k_features_mfcc_delta_spectral_0p5s.npz",
        ROOT / "outputs" / "urbansound8k_feature_windows_mfcc_delta_spectral_0p5s.csv",
    ),
    "logmel": (
        ROOT / "outputs" / "urbansound8k_features_logmel_0p5s.npz",
        ROOT / "outputs" / "urbansound8k_feature_windows_logmel_0p5s.csv",
    ),
}
WINDOW_SECONDS = 0.5
HOP_SECONDS = 0.25
EVENT_IOU_THRESHOLD = 0.3
THRESHOLD_GRID = tuple(round(value, 2) for value in np.arange(0.05, 0.96, 0.05))
MERGE_GAP_GRID = (0.2, 0.3, 0.4, 0.5, 0.6)
MIN_EVENT_RECALL = 0.9


@dataclass(frozen=True)
class Config:
    model: str
    feature_mode: str

    @property
    def id(self) -> str:
        return f"{self.model}:{self.feature_mode}"

    @property
    def display_name(self) -> str:
        return f"{MODEL_NAMES.get(self.model, self.model)} + {FEATURE_MODES[self.feature_mode]['name']}"


@dataclass
class EventCase:
    fold: int
    condition: str
    features: np.ndarray
    frame: pd.DataFrame
    truth: pd.DataFrame
    duration_seconds: float


@dataclass
class FeatureBundle:
    features: np.ndarray
    windows: pd.DataFrame
    indices_by_fold: dict[int, np.ndarray]

    @property
    def labels(self) -> np.ndarray:
        return self.windows["label"].to_numpy(dtype=np.int64)


class EventFeatureCache:
    def __init__(self, mode: str, manifest: pd.DataFrame, suite_dir: Path):
        self.mode = mode
        self.manifest = manifest
        self.suite_dir = suite_dir
        self.cache: dict[tuple[int, str], EventCase] = {}

    def get(self, fold: int, condition: str) -> EventCase:
        key = (int(fold), condition)
        if key in self.cache:
            return self.cache[key]
        folder = self.suite_dir / f"fold{fold}"
        audio_path = folder / f"{condition}.wav"
        truth_path = folder / f"{condition}_truth.csv"
        if not audio_path.is_file() or not truth_path.is_file():
            build_controlled_mix(
                self.manifest,
                DEFAULT_DATA_HOME,
                fold,
                condition,
                audio_path,
                truth_path,
            )
        audio, sample_rate = read_wav_for_model(audio_path, SAMPLE_RATE)
        truth = pd.read_csv(truth_path)
        rows: list[dict] = []
        feature_rows: list[np.ndarray] = []
        for start, end, window in sliding_windows(
            audio,
            sample_rate,
            window_seconds=WINDOW_SECONDS,
            hop_seconds=HOP_SECONDS,
        ):
            if end - start < WINDOW_SECONDS - 1.0 / sample_rate:
                continue
            rows.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "rms": window_rms(window),
                }
            )
            feature_rows.append(extract_features(window, sample_rate, self.mode))
        frame = pd.DataFrame(rows)
        case = EventCase(
            fold=int(fold),
            condition=condition,
            features=np.vstack(feature_rows) if feature_rows else np.zeros((0, 0), dtype=np.float32),
            frame=frame,
            truth=truth,
            duration_seconds=len(audio) / sample_rate,
        )
        self.cache[key] = case
        return case


def parse_configs(value: str) -> list[Config]:
    configs: list[Config] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"配置格式应为 model:feature_mode，收到 {item!r}")
        model, feature_mode = item.split(":", 1)
        if model not in MODEL_NAMES:
            raise ValueError(f"未知模型：{model}")
        if feature_mode not in FEATURE_MODES:
            raise ValueError(f"未知特征模式：{feature_mode}")
        configs.append(Config(model=model, feature_mode=feature_mode))
    if not configs:
        raise ValueError("至少需要一个模型配置")
    return configs


def parse_folds(value: str) -> list[int]:
    folds: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start > end:
                raise ValueError("fold 范围起止颠倒")
            folds.update(range(start, end + 1))
        else:
            folds.add(int(part))
    if not folds or any(fold < 1 or fold > 10 for fold in folds):
        raise ValueError("fold 必须在 1 到 10 之间")
    return sorted(folds)


def load_feature_bundle(mode: str) -> FeatureBundle:
    feature_path, windows_path = FEATURE_PATHS[mode]
    if not feature_path.is_file() or not windows_path.is_file():
        raise FileNotFoundError(
            f"缺少 {mode} 的 0.5 秒特征缓存：{feature_path} 或 {windows_path}。"
            "请先运行 src/extract_urbansound8k_features.py。"
        )
    with np.load(feature_path) as cache:
        features = cache["features"]
    windows = pd.read_csv(windows_path, encoding="utf-8-sig")
    if len(features) != len(windows):
        raise ValueError("特征数量与窗口行数不一致")
    indices_by_fold = {
        int(fold): np.flatnonzero(windows["fold"].to_numpy(dtype=np.int64) == int(fold))
        for fold in windows["fold"].unique()
    }
    return FeatureBundle(features=features, windows=windows, indices_by_fold=indices_by_fold)


def choose_inner_validation_folds(
    train_pool: list[int], outer_fold: int, count: int = 0
) -> list[int]:
    """返回内层验证 fold；count=0 表示每个外层训练 fold 都轮流做一次验证。"""
    candidates = sorted(train_pool)
    if len(candidates) < 2:
        raise ValueError("外层训练折不足，无法做内层验证")
    if count <= 0 or count >= len(candidates):
        return candidates
    rng = random.Random(20241228 + int(outer_fold))
    rng.shuffle(candidates)
    return sorted(candidates[:count])


def _window_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict:
    truth = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    prediction = (probabilities >= float(threshold)).astype(np.int64)
    true_positive = int(np.sum((truth == 1) & (prediction == 1)))
    false_positive = int(np.sum((truth == 0) & (prediction == 1)))
    false_negative = int(np.sum((truth == 1) & (prediction == 0)))
    true_negative = int(np.sum((truth == 0) & (prediction == 0)))
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    average_precision = (
        float(average_precision_score(truth, probabilities))
        if len(np.unique(truth)) > 1
        else 0.0
    )
    return {
        "threshold": float(threshold),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "average_precision": round(average_precision, 4),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "predicted_positive_rate": round(float(prediction.mean()), 4),
        "truth_positive_rate": round(float(truth.mean()), 4),
    }


def _event_evals_for_cases(
    cases: list[EventCase],
    probabilities_by_case: list[np.ndarray],
    threshold: float,
    merge_gap: float,
    *,
    energy_gate: bool = False,
) -> list[dict]:
    evaluations: list[dict] = []
    for case, probabilities in zip(cases, probabilities_by_case):
        frame = case.frame.assign(probability=np.asarray(probabilities))
        if energy_gate:
            frame, _ = filter_quiet_windows(frame)
        events = events_from_window_scores(
            frame,
            threshold=threshold,
            window_seconds=WINDOW_SECONDS,
            hop_seconds=HOP_SECONDS,
            merge_gap=merge_gap,
        )
        evaluations.append(
            evaluate_events(
                case.truth,
                events,
                iou_threshold=EVENT_IOU_THRESHOLD,
                duration_seconds=case.duration_seconds,
            )
        )
    return evaluations


def select_threshold_and_merge_gap(
    cases: list[EventCase],
    probabilities_by_case: list[np.ndarray],
    *,
    min_event_recall: float,
    threshold_grid: Iterable[float] = THRESHOLD_GRID,
    merge_gap_grid: Iterable[float] = MERGE_GAP_GRID,
) -> tuple[float, float, dict]:
    best_key: tuple | None = None
    best_threshold = 0.5
    best_gap = 0.4
    best_metrics: dict = {}
    for threshold in threshold_grid:
        for merge_gap in merge_gap_grid:
            evaluations = _event_evals_for_cases(
                cases,
                probabilities_by_case,
                float(threshold),
                float(merge_gap),
            )
            summary = aggregate_event_evaluations(evaluations)
            key = (
                summary["event_recall"] >= min_event_recall,
                summary["event_f1"],
                -summary["false_alarms_per_minute"],
                summary["event_recall"],
                -abs(float(threshold) - 0.5),
                -float(merge_gap),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_threshold = float(threshold)
                best_gap = float(merge_gap)
                best_metrics = summary
    return best_threshold, best_gap, best_metrics


def run_outer_fold(
    config: Config,
    outer_fold: int,
    outer_folds: list[int],
    feature_bundle: FeatureBundle,
    event_cache: EventFeatureCache,
    *,
    min_event_recall: float,
    calibration_mode: str = "none",
    inner_validation_count: int = 0,
    save_model_path: Path | None = None,
) -> dict:
    train_pool = sorted(set(outer_folds) - {int(outer_fold)})
    validation_folds = choose_inner_validation_folds(
        train_pool, outer_fold, count=inner_validation_count
    )
    labels = feature_bundle.labels
    windows = feature_bundle.windows

    validation_cases: list[EventCase] = []
    validation_probabilities: list[np.ndarray] = []
    calibration_scores: list[np.ndarray] = []
    calibration_labels: list[np.ndarray] = []
    inner_infos: list[dict] = []

    for validation_fold in validation_folds:
        inner_train_folds = sorted(set(train_pool) - {validation_fold})
        train_indices = np.concatenate(
            [feature_bundle.indices_by_fold[fold] for fold in inner_train_folds]
        )
        validation_indices = feature_bundle.indices_by_fold[validation_fold]
        estimator = make_estimator(config.model)
        estimator.fit(
            feature_bundle.features[train_indices],
            labels[train_indices],
        )
        if calibration_mode == "platt":
            raw_scores = decision_scores(
                estimator, feature_bundle.features[validation_indices]
            )
            calibrator = ScoreCalibrator().fit(
                raw_scores, labels[validation_indices]
            )
            calibration_scores.append(raw_scores)
            calibration_labels.append(labels[validation_indices])

            def validation_probabilities_for(features: np.ndarray) -> np.ndarray:
                return calibrator.predict_proba(
                    decision_scores(estimator, features)
                )

        else:
            def validation_probabilities_for(features: np.ndarray) -> np.ndarray:
                return raw_probabilities(estimator, features)

        inner_infos.append(
            {
                "validation_fold": int(validation_fold),
                "train_folds": inner_train_folds,
            }
        )
        for condition in CONDITIONS:
            case = event_cache.get(validation_fold, condition)
            validation_cases.append(case)
            validation_probabilities.append(
                validation_probabilities_for(case.features)
            )

    threshold, merge_gap, validation_event = select_threshold_and_merge_gap(
        validation_cases,
        validation_probabilities,
        min_event_recall=min_event_recall,
    )

    final_estimator = make_estimator(config.model)
    final_indices = np.concatenate(
        [feature_bundle.indices_by_fold[fold] for fold in train_pool]
    )
    final_estimator.fit(
        feature_bundle.features[final_indices],
        labels[final_indices],
    )
    if calibration_mode == "platt":
        final_calibrator = ScoreCalibrator().fit(
            np.concatenate(calibration_scores),
            np.concatenate(calibration_labels),
        )
        calibration_description = "Platt scaling on inner validation windows"
    else:
        final_calibrator = None
        calibration_description = "none (raw model scores; no extra calibration)"
    artifact = ModelArtifact(
        estimator=final_estimator,
        feature_mode=config.feature_mode,
        threshold=threshold,
        merge_gap=merge_gap,
        window_seconds=WINDOW_SECONDS,
        hop_seconds=HOP_SECONDS,
        calibrator=final_calibrator,
        metadata={
            "config_id": config.id,
            "model": config.model,
            "trained_on_folds": train_pool,
            "inner_validation_folds": validation_folds,
            "threshold_selected_on": "inner validation event mixes only",
            "calibration": calibration_description,
            "min_event_recall": min_event_recall,
        },
    )

    test_indices = feature_bundle.indices_by_fold[int(outer_fold)]
    test_probabilities = artifact.predict_proba(feature_bundle.features[test_indices])
    window_metrics = _window_metrics(
        labels[test_indices], test_probabilities, threshold
    )

    test_cases = [event_cache.get(outer_fold, condition) for condition in CONDITIONS]
    test_evaluations = _event_evals_for_cases(
        test_cases,
        [artifact.predict_proba(case.features) for case in test_cases],
        threshold,
        merge_gap,
    )
    test_event = aggregate_event_evaluations(test_evaluations)
    by_condition: dict[str, dict] = {}
    for condition in CONDITIONS:
        condition_evaluations = [
            evaluation
            for case, evaluation in zip(test_cases, test_evaluations)
            if case.condition == condition
        ]
        by_condition[condition] = aggregate_event_evaluations(condition_evaluations)

    if save_model_path is not None:
        artifact.save(save_model_path)

    return {
        "fold": int(outer_fold),
        "model": config.model,
        "feature_mode": config.feature_mode,
        "threshold": float(threshold),
        "merge_gap": float(merge_gap),
        "inner_validation": inner_infos,
        "validation_event": validation_event,
        "window": window_metrics,
        "event": test_event,
        "event_by_condition": by_condition,
        "test_event_evaluations": test_evaluations,
        "test_event_evaluations_by_condition": {
            condition: [
                evaluation
                for case, evaluation in zip(test_cases, test_evaluations)
                if case.condition == condition
            ]
            for condition in CONDITIONS
        },
        "artifact": artifact,
    }


def _combine_window_metrics(per_fold: list[dict]) -> dict:
    sums = {
        key: sum(int(record["window"][key]) for record in per_fold)
        for key in ("true_positive", "true_negative", "false_positive", "false_negative")
    }
    precision_denominator = sums["true_positive"] + sums["false_positive"]
    recall_denominator = sums["true_positive"] + sums["false_negative"]
    precision = (
        sums["true_positive"] / precision_denominator if precision_denominator else 0.0
    )
    recall = sums["true_positive"] / recall_denominator if recall_denominator else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    average_precision = float(
        np.mean([record["window"]["average_precision"] for record in per_fold])
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_average_precision": round(average_precision, 4),
        **sums,
        "threshold_mean": round(
            float(np.mean([record["threshold"] for record in per_fold])), 4
        ),
        "threshold_std": round(
            float(np.std([record["threshold"] for record in per_fold])), 4
        ),
        "per_fold": [
            {
                "fold": record["fold"],
                "threshold": record["threshold"],
                "merge_gap": record["merge_gap"],
                **record["window"],
            }
            for record in per_fold
        ],
    }


def summarize_configuration(config: Config, per_fold: list[dict]) -> dict:
    all_test_evaluations = [
        evaluation
        for record in per_fold
        for evaluation in record["test_event_evaluations"]
    ]
    event_summary = aggregate_event_evaluations(all_test_evaluations)
    by_condition = {
        condition: aggregate_event_evaluations(
            [
                evaluation
                for record in per_fold
                for evaluation in record["test_event_evaluations_by_condition"][
                    condition
                ]
            ]
        )
        for condition in CONDITIONS
    }
    return {
        "id": config.id,
        "model": config.model,
        "model_name": MODEL_NAMES.get(config.model, config.model),
        "feature_mode": config.feature_mode,
        "feature_name": FEATURE_MODES[config.feature_mode]["name"],
        "feature_dimensions": FEATURE_MODES[config.feature_mode]["dimensions"],
        "window": _combine_window_metrics(per_fold),
        "event": event_summary,
        "event_by_condition": {
            condition: {
                "name": CONDITION_NAMES[condition],
                **summary,
            }
            for condition, summary in by_condition.items()
        },
        "threshold": {
            "mean": round(float(np.mean([record["threshold"] for record in per_fold])), 4),
            "std": round(float(np.std([record["threshold"] for record in per_fold])), 4),
            "by_fold": {str(record["fold"]): record["threshold"] for record in per_fold},
        },
        "merge_gap": {
            "mean": round(float(np.mean([record["merge_gap"] for record in per_fold])), 4),
            "std": round(float(np.std([record["merge_gap"] for record in per_fold])), 4),
            "by_fold": {str(record["fold"]): record["merge_gap"] for record in per_fold},
        },
        "per_fold": [
            {
                "fold": record["fold"],
                "threshold": record["threshold"],
                "merge_gap": record["merge_gap"],
                "window": record["window"],
                "event": record["event"],
                "event_by_condition": record["event_by_condition"],
                "validation_event": record["validation_event"],
            }
            for record in per_fold
        ],
    }


def make_protocol_description(
    *,
    outer_folds: list[int],
    min_event_recall: float,
    calibration_mode: str,
) -> dict:
    return {
        "outer_folds": outer_folds,
        "inner_validation_rule": "每个外层测试折都把其余每个训练 fold 轮流当一次内层验证 fold；门槛和合并间隔只用这些内层 fold 生成的验证混合录音选择。",
        "threshold_grid": list(THRESHOLD_GRID),
        "merge_gap_grid": list(MERGE_GAP_GRID),
        "min_event_recall_for_selection": min_event_recall,
        "event_iou_threshold": EVENT_IOU_THRESHOLD,
        "window_seconds": WINDOW_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "calibration": (
            "Platt scaling fitted on inner validation windows only"
            if calibration_mode == "platt"
            else "none: model raw outputs are used; threshold is still selected on inner validation"
        ),
        "event_test": "每个 fold 三段 30 秒受控混合录音（干净、警笛、发动机/空调背景），每段 1 个长鸣 + 2 个短鸣，真值来自插入时间。",
        "window_label_caveat": "窗口级 precision/recall/F1 仍使用 UrbanSound8K 整段弱标签，不能当作事件级真值。",
        "fold10_role": "Fold10 不参与开发阶段（外层 fold 1–9）；冻结配置后只用 Fold10 做最终测试。",
        "synthetic_event_caveat": "受控混合测试是合成录音，不是真实道路录音；真实道路录音需另行采集和标注。",
    }


def run_development(
    configs: list[Config],
    outer_folds: list[int],
    *,
    min_event_recall: float,
    calibration_mode: str,
) -> dict:
    manifest = pd.read_csv(DEFAULT_OUTPUT, encoding="utf-8-sig")
    for fold in range(1, 11):
        build_event_suite_for_fold(
            manifest,
            DEFAULT_DATA_HOME,
            fold,
            DEFAULT_EVENT_SUITE_DIR,
        )
    event_caches: dict[str, EventFeatureCache] = {}
    feature_bundles: dict[str, FeatureBundle] = {}
    reports: list[dict] = []

    for config in configs:
        print(f"\n=== 开发评估 {config.id} ===", flush=True)
        if config.feature_mode not in feature_bundles:
            feature_bundles[config.feature_mode] = load_feature_bundle(
                config.feature_mode
            )
        if config.feature_mode not in event_caches:
            event_caches[config.feature_mode] = EventFeatureCache(
                config.feature_mode,
                manifest,
                DEFAULT_EVENT_SUITE_DIR,
            )
        per_fold = []
        for outer_fold in outer_folds:
            result = run_outer_fold(
                config,
                outer_fold,
                outer_folds,
                feature_bundles[config.feature_mode],
                event_caches[config.feature_mode],
                min_event_recall=min_event_recall,
                calibration_mode=calibration_mode,
            )
            per_fold.append(result)
            print(
                f"  Fold{outer_fold}: threshold={result['threshold']:.2f}, "
                f"merge_gap={result['merge_gap']:.2f}, "
                f"window P/R={result['window']['precision']:.3f}/{result['window']['recall']:.3f}, "
                f"event P/R/F1={result['event']['event_precision']:.3f}/"
                f"{result['event']['event_recall']:.3f}/"
                f"{result['event']['event_f1']:.3f}",
                flush=True,
            )
        summary = summarize_configuration(config, per_fold)
        reports.append(summary)

    reports.sort(key=lambda item: (-item["event"]["event_f1"], item["event"]["false_alarms_per_minute"]))
    return {
        "protocol": make_protocol_description(
            outer_folds=outer_folds,
            min_event_recall=min_event_recall,
            calibration_mode=calibration_mode,
        ),
        "calibration_mode": calibration_mode,
        "configs": reports,
        "ranking_rule": "先按开发阶段事件级 F1 从高到低，再按每段误报事件/分钟从低到高；最终模型仍需冻结后在 Fold10 上测一次。",
        "window_label_caveat": "窗口级指标仍来自整段弱标签；事件级指标来自受控混合录音的插入时间真值。",
    }


def finalize(
    config: Config,
    *,
    min_event_recall: float,
    calibration_mode: str,
    model_output: Path,
    development_report_path: Path | None,
) -> dict:
    manifest = pd.read_csv(DEFAULT_OUTPUT, encoding="utf-8-sig")
    for fold in range(1, 11):
        build_event_suite_for_fold(
            manifest,
            DEFAULT_DATA_HOME,
            fold,
            DEFAULT_EVENT_SUITE_DIR,
        )
    feature_bundle = load_feature_bundle(config.feature_mode)
    event_cache = EventFeatureCache(
        config.feature_mode, manifest, DEFAULT_EVENT_SUITE_DIR
    )
    print(f"\n=== 冻结后最终测试 {config.id}（只用 Fold10）===", flush=True)
    result = run_outer_fold(
        config,
        outer_fold=10,
        outer_folds=list(range(1, 11)),
        feature_bundle=feature_bundle,
        event_cache=event_cache,
        min_event_recall=min_event_recall,
        calibration_mode=calibration_mode,
        save_model_path=model_output,
    )
    print(
        f"Final Fold10: threshold={result['threshold']:.2f}, "
        f"merge_gap={result['merge_gap']:.2f}, "
        f"window P/R={result['window']['precision']:.3f}/{result['window']['recall']:.3f}, "
        f"event P/R/F1={result['event']['event_precision']:.3f}/"
        f"{result['event']['event_recall']:.3f}/"
        f"{result['event']['event_f1']:.3f}",
        flush=True,
    )
    development = None
    if development_report_path is not None and development_report_path.is_file():
        development = json.loads(development_report_path.read_text(encoding="utf-8"))
    report = {
        "protocol": make_protocol_description(
            outer_folds=list(range(1, 10)),
            min_event_recall=min_event_recall,
            calibration_mode=calibration_mode,
        ),
        "calibration_mode": calibration_mode,
        "development": development,
        "final": {
            "config_id": config.id,
            "model": config.model,
            "model_name": MODEL_NAMES.get(config.model, config.model),
            "feature_mode": config.feature_mode,
            "feature_name": FEATURE_MODES[config.feature_mode]["name"],
            "test_fold": 10,
            "training_folds": list(range(1, 10)),
            "threshold": result["threshold"],
            "merge_gap": result["merge_gap"],
            "calibration_mode": calibration_mode,
            "window": result["window"],
            "event": result["event"],
            "event_by_condition": {
                condition: {
                    "name": CONDITION_NAMES[condition],
                    **summary,
                }
                for condition, summary in result["event_by_condition"].items()
            },
            "model_path": str(model_output),
            "selection_note": "模型与特征配置在开发阶段（Fold1–9）确定；Fold10 只在配置冻结后测试一次。",
        },
        "real_road": {
            "status": "not_available",
            "reason": "仓库中没有已标注的真实道路连续录音；没有用伪造结果填充。可用后续提供的音频和真值表单独评估。",
        },
        "limitations": [
            "窗口级结果仍基于整段弱标签，只能作为诊断，不是事件级真值。",
            "事件级结果来自受控混合录音（合成），不能等同于真实道路泛化能力。",
            "人工时间标注尚未完成；强标签管线和标注工作清单已提供，但当前没有人工强标签结果。",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="公平的 nested 事件级实验与最终测试")
    parser.add_argument(
        "--configs",
        default="logistic_regression:mfcc,logistic_regression:mfcc_delta_spectral,logistic_regression:logmel",
        help="开发阶段的 model:feature_mode 列表",
    )
    parser.add_argument("--outer-folds", default="1-9", help="开发阶段外层测试 fold，例如 1-9")
    parser.add_argument("--output", type=Path, default=DEFAULT_DEV_OUTPUT)
    parser.add_argument("--min-event-recall", type=float, default=MIN_EVENT_RECALL)
    parser.add_argument(
        "--calibration",
        choices=("none", "platt"),
        default="none",
        help="none 使用模型原始输出；platt 额外做 Platt 概率校准（仅在验证折拟合）",
    )
    parser.add_argument(
        "--final-config",
        default=None,
        help="冻结配置并测试 Fold10，例如 logistic_regression:mfcc_delta_spectral",
    )
    parser.add_argument("--model-output", type=Path, default=DEFAULT_FINAL_MODEL)
    parser.add_argument(
        "--development-report",
        type=Path,
        default=DEFAULT_DEV_OUTPUT,
    )
    parser.add_argument("--final-output", type=Path, default=DEFAULT_FINAL_REPORT)
    args = parser.parse_args()

    if args.final_config:
        config = parse_configs(args.final_config)[0]
        report = finalize(
            config,
            min_event_recall=args.min_event_recall,
            calibration_mode=args.calibration,
            model_output=args.model_output,
            development_report_path=args.development_report,
        )
        args.final_output.parent.mkdir(parents=True, exist_ok=True)
        args.final_output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"最终报告：{args.final_output}")
        print(f"最终模型：{args.model_output}")
        return

    configs = parse_configs(args.configs)
    outer_folds = parse_folds(args.outer_folds)
    report = run_development(
        configs,
        outer_folds,
        min_event_recall=args.min_event_recall,
        calibration_mode=args.calibration,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n开发阶段报告：{args.output}")
    for config_report in report["configs"]:
        event = config_report["event"]
        print(
            f"{config_report['id']}: event P/R/F1="
            f"{event['event_precision']:.3f}/{event['event_recall']:.3f}/"
            f"{event['event_f1']:.3f}, "
            f"FP/min={event['false_alarms_per_minute']:.2f}"
        )


if __name__ == "__main__":
    main()
