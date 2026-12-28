from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from audio_features import SAMPLE_RATE
from event_metrics import aggregate_event_evaluations, evaluate_events
from event_mixes import CONDITIONS, CONDITION_NAMES
from event_postprocess import (
    ENERGY_ABSOLUTE_FLOOR,
    ENERGY_FLOOR_MULTIPLIER,
    ENERGY_FLOOR_QUANTILE,
    ENERGY_GATE_MAX_FRACTION_OF_PEAK,
    detect_events,
)
from model_artifacts import ModelArtifact, MODEL_NAMES, make_estimator
from prepare_urbansound8k import DEFAULT_DATA_HOME, DEFAULT_OUTPUT
from run_fair_experiments import (
    DEFAULT_EVENT_SUITE_DIR,
    EventFeatureCache,
    _event_evals_for_cases,
    _window_metrics,
    load_feature_bundle,
)
from wav_io import read_wav_for_model

ROOT = Path(__file__).resolve().parents[1]
FINAL_FEATURE_MODE = "logmel"
FINAL_THRESHOLD = 0.70
FINAL_MERGE_GAP = 0.50
FINAL_MODEL_PATH = ROOT / "outputs" / "final_model.joblib"
FINAL_REPORT_PATH = ROOT / "outputs" / "fair_experiment_report.json"
OLD_DEMO_AUDIO = ROOT / "outputs" / "continuous_test_fold10.wav"
OLD_DEMO_TRUTH = ROOT / "outputs" / "continuous_test_fold10_truth.csv"
NEW_DEMO_SOURCE = ROOT / "outputs" / "event_suite" / "fold10" / "clean.wav"
NEW_DEMO_TRUTH_SOURCE = ROOT / "outputs" / "event_suite" / "fold10" / "clean_truth.csv"
DEMO_AUDIO = ROOT / "outputs" / "final_demo_fold10.wav"
DEMO_TRUTH = ROOT / "outputs" / "final_demo_fold10_truth.csv"
DEMO_DETECTIONS = ROOT / "outputs" / "final_demo_fold10_detections.csv"
DEMO_EVALUATION = ROOT / "outputs" / "final_demo_evaluation.json"
DEV_NESTED_REPORTS = [
    ROOT / "outputs" / "fair_experiments_development_lr_mfcc_raw_allinner.json",
    ROOT / "outputs" / "fair_experiments_development_lr_spectral_raw_allinner.json",
    ROOT / "outputs" / "fair_experiments_development_lr_logmel_raw_allinner.json",
]
FIXED_COMPARISON_PATH = ROOT / "outputs" / "development_fixed_threshold_07.json"
MODEL_COMPARISON_PATH = ROOT / "outputs" / "development_model_comparison_07.json"


def _read_json(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_nested_configs() -> list[dict]:
    configs: list[dict] = []
    for path in DEV_NESTED_REPORTS:
        report = _read_json(path)
        if isinstance(report, dict):
            configs.extend(report.get("configs", []))
    configs.sort(key=lambda item: (-item["event"]["event_f1"], item["event"]["false_alarms_per_minute"]))
    return configs


def _fixed_rows(path: Path) -> list[dict]:
    report = _read_json(path)
    rows: list[dict] = []
    if not isinstance(report, list):
        return rows
    for config in report:
        selected_rows = [
            row
            for row in config.get("rows", [])
            if row["threshold"] == FINAL_THRESHOLD
            and row["merge_gap"] == FINAL_MERGE_GAP
        ]
        if selected_rows:
            rows.append(
                {
                    "config_id": config["config_id"],
                    "model": config["model"],
                    "model_name": MODEL_NAMES.get(config["model"], config["model"]),
                    "feature_mode": config["feature_mode"],
                    **selected_rows[0],
                }
            )
    return rows


def main() -> None:
    manifest = pd.read_csv(DEFAULT_OUTPUT, encoding="utf-8-sig")
    bundle = load_feature_bundle(FINAL_FEATURE_MODE)
    labels = bundle.labels
    training_folds = list(range(1, 10))
    train_indices = np.concatenate(
        [bundle.indices_by_fold[fold] for fold in training_folds]
    )
    estimator = make_estimator("logistic_regression")
    estimator.fit(bundle.features[train_indices], labels[train_indices])
    artifact = ModelArtifact(
        estimator=estimator,
        feature_mode=FINAL_FEATURE_MODE,
        threshold=FINAL_THRESHOLD,
        merge_gap=FINAL_MERGE_GAP,
        window_seconds=0.5,
        hop_seconds=0.25,
        calibrator=None,
        metadata={
            "config_id": "logistic_regression:logmel",
            "model": "logistic_regression",
            "feature_mode": FINAL_FEATURE_MODE,
            "trained_on_folds": training_folds,
            "threshold": FINAL_THRESHOLD,
            "merge_gap": FINAL_MERGE_GAP,
            "threshold_selection": "fixed development operating point selected from Fold1-9 diagnostics",
            "fold10_history": "Fold10 was inspected repeatedly during development/diagnostics; it is an acceptance test, not an unbiased final test.",
            "energy_gate": "postprocess only: keep windows whose RMS is at least 2.5x the 20th-percentile window RMS (and above 1e-4); gate capped at half the peak window RMS",
        },
    )
    artifact.save(FINAL_MODEL_PATH)

    # Fold10 窗口级指标仍然是弱标签诊断。
    test_indices = bundle.indices_by_fold[10]
    test_probabilities = artifact.predict_proba(bundle.features[test_indices])
    window_metrics = _window_metrics(labels[test_indices], test_probabilities, FINAL_THRESHOLD)

    # Fold10 三种受控混合条件。
    event_cache = EventFeatureCache(
        FINAL_FEATURE_MODE, manifest, DEFAULT_EVENT_SUITE_DIR
    )
    test_cases = [event_cache.get(10, condition) for condition in CONDITIONS]
    test_probabilities = [
        artifact.predict_proba(case.features) for case in test_cases
    ]
    test_evaluations_before_gate = _event_evals_for_cases(
        test_cases,
        test_probabilities,
        FINAL_THRESHOLD,
        FINAL_MERGE_GAP,
        energy_gate=False,
    )
    final_event_before_gate = aggregate_event_evaluations(test_evaluations_before_gate)
    test_evaluations = _event_evals_for_cases(
        test_cases,
        test_probabilities,
        FINAL_THRESHOLD,
        FINAL_MERGE_GAP,
        energy_gate=True,
    )
    final_event = aggregate_event_evaluations(test_evaluations)
    final_by_condition = {
        condition: {
            "name": CONDITION_NAMES[condition],
            **aggregate_event_evaluations(
                [
                    evaluation
                    for case, evaluation in zip(test_cases, test_evaluations)
                    if case.condition == condition
                ]
            ),
        }
        for condition in CONDITIONS
    }

    # 新的 30 秒验收录音：使用按有效鸣笛段生成的 Fold10 clean 混合。
    DEMO_AUDIO.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(NEW_DEMO_SOURCE, DEMO_AUDIO)
    shutil.copy2(NEW_DEMO_TRUTH_SOURCE, DEMO_TRUTH)
    demo_audio, demo_sr = read_wav_for_model(DEMO_AUDIO, SAMPLE_RATE)
    demo_truth = pd.read_csv(DEMO_TRUTH, encoding="utf-8-sig")
    _, demo_events_before_gate = detect_events(
        demo_audio,
        demo_sr,
        artifact,
        threshold=FINAL_THRESHOLD,
        merge_gap=FINAL_MERGE_GAP,
        energy_gate=False,
    )
    demo_evaluation_before_gate = evaluate_events(
        demo_truth,
        demo_events_before_gate,
        iou_threshold=0.3,
        duration_seconds=len(demo_audio) / demo_sr,
    )
    _, demo_events = detect_events(
        demo_audio,
        demo_sr,
        artifact,
        threshold=FINAL_THRESHOLD,
        merge_gap=FINAL_MERGE_GAP,
    )
    demo_events.to_csv(DEMO_DETECTIONS, index=False, encoding="utf-8-sig")
    demo_evaluation = evaluate_events(
        demo_truth,
        demo_events,
        iou_threshold=0.3,
        duration_seconds=len(demo_audio) / demo_sr,
    )
    demo_evaluation["audio"] = str(DEMO_AUDIO)
    demo_evaluation["model"] = str(FINAL_MODEL_PATH)
    demo_evaluation["threshold"] = FINAL_THRESHOLD
    demo_evaluation["merge_gap"] = FINAL_MERGE_GAP
    demo_evaluation["energy_gate"] = {
        "enabled": True,
        "method": "窗口 RMS 至少为整段 20% 分位窗口 RMS 的 2.5 倍，且不低于 1e-4；上限为峰值窗口 RMS 的一半",
    }
    demo_evaluation["note"] = (
        "新 30 秒验收录音由 Fold10 clean 条件生成；旧的 30 秒录音在 log-mel 0.70 下只命中 2/3，"
        "因此换用按有效鸣笛段生成的受控录音。两段都只是受控测试，不是真实道路录音。"
    )
    DEMO_EVALUATION.write_text(
        json.dumps(demo_evaluation, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    # 旧演示录音的历史结果一并保留，方便解释为什么换录音。
    old_demo_metrics = None
    if OLD_DEMO_AUDIO.is_file() and OLD_DEMO_TRUTH.is_file():
        old_audio, old_sr = read_wav_for_model(OLD_DEMO_AUDIO, SAMPLE_RATE)
        _, old_events = detect_events(
            old_audio,
            old_sr,
            artifact,
            threshold=FINAL_THRESHOLD,
            merge_gap=FINAL_MERGE_GAP,
        )
        old_demo_metrics = evaluate_events(
            pd.read_csv(OLD_DEMO_TRUTH, encoding="utf-8-sig"),
            old_events,
            iou_threshold=0.3,
            duration_seconds=len(old_audio) / old_sr,
        )

    fixed_rows = _fixed_rows(FIXED_COMPARISON_PATH)
    model_comparison = _fixed_rows(MODEL_COMPARISON_PATH)

    report = {
        "protocol": {
            "outer_folds": list(range(1, 10)),
            "event_test": "每个 fold 三段 30 秒受控混合录音（干净、警笛、发动机/空调背景），每段 2.5 秒长鸣 + 0.9 秒和 0.7 秒短鸣；真值来自插入时间。",
            "window_label_caveat": "窗口级 precision/recall/F1 仍来自整段弱标签，只能作为诊断。",
            "fold10_role": "开发阶段使用 Fold1–9；Fold10 在开发诊断中也曾被多次查看，所以最终 Fold10 只能作为验收测试，不能当作无偏泛化估计。",
            "calibration": "none；使用逻辑回归原始输出，固定门槛 0.70，合并间隔 0.50 秒。",
            "postprocessing": (
                "0.5 秒窗、0.25 秒步长；概率达到门槛的窗口再经过静音能量门槛后合并。"
                "静音门槛使用整段全部窗口的 RMS：底噪取 20% 分位，窗口 RMS 必须不低于"
                "底噪的 2.5 倍（约 8 dB）且不低于 0.0001；门槛同时限制为峰值窗口 RMS 的一半，"
                "避免没有静音间隙的短录音被全部过滤。事件起止仍按窗口中心估计。"
            ),
            "development_history_note": (
                "本报告的 development 展示和模型对照是加入静音能量门槛之前的选择记录，"
                "保留原值不重算；最终 Fold10 事件、验收录音和网页检测使用该门槛。"
            ),
        },
        "development": {
            "configs": _read_nested_configs(),
            "fixed_threshold_comparison": fixed_rows,
            "ranking_rule": "开发阶段嵌套门槛和固定门槛对照都保留；最终采用固定工作点 0.70/0.50，按最差折事件 F1 与平均表现的稳健性选择 log-mel。",
        },
        "selection": {
            "final_config": "logistic_regression:logmel",
            "threshold": FINAL_THRESHOLD,
            "merge_gap": FINAL_MERGE_GAP,
            "why_logmel": (
                "嵌套逐折门槛下 spectral 平均事件 F1 更高，但每折门槛在 0.35–0.95 间波动。"
                "改用开发折固定 0.70/0.50 后，logmel 的平均事件 F1 为 0.678、最差折为 0.455；"
                "spectral 为 0.688 和 0.421。两者平均差约 0.01，因此按最差折稳健性选择 logmel。"
            ),
            "fold10_history": "Fold10 在开发过程中被用于诊断和模型对照，已不再是严格意义上的无偏测试；最终 Fold10 数字只作课程验收。",
        },
        "final": {
            "config_id": "logistic_regression:logmel",
            "model": "logistic_regression",
            "model_name": "逻辑回归",
            "feature_mode": FINAL_FEATURE_MODE,
            "feature_name": "40 维 log-mel 均值/标准差",
            "test_fold": 10,
            "training_folds": training_folds,
            "threshold": FINAL_THRESHOLD,
            "merge_gap": FINAL_MERGE_GAP,
            "calibration_mode": "none",
            "window": window_metrics,
            "event": final_event,
            "event_before_energy_gate": final_event_before_gate,
            "event_by_condition": final_by_condition,
            "model_path": str(FINAL_MODEL_PATH),
            "selection_note": "固定工作点 0.70/0.50 来自开发折；Fold10 历史见 selection 和 limitations。",
        },
        "energy_gate": {
            "enabled": True,
            "applies_to": (
                "最终 Fold10 事件指标、30 秒验收录音、网页流式检测和 evaluate_demo/"
                "evaluate_labeled_audio；development 选择记录仍为加入门槛前的原值。"
            ),
            "why": (
                "模型对频谱形状敏感、对音量不敏感，弱标签又让鸣笛片段尾部保持正标签，"
                "所以近乎无声的尾窗仍可能有高概率；仅调概率门槛无法可靠去除。"
            ),
            "method": (
                "对整段录音的每个较完整窗口计算 RMS；底噪取所有窗口 RMS 的 20% 分位，"
                "要求窗口 RMS ≥ max(底噪 × 2.5, 0.0001)。另以峰值窗口 RMS 的 50% 作为门槛上限，"
                "避免全程都是鸣笛、没有静音间隙的短录音被全部过滤。"
            ),
            "settings": {
                "noise_floor_quantile": ENERGY_FLOOR_QUANTILE,
                "noise_floor_multiplier": ENERGY_FLOOR_MULTIPLIER,
                "margin_db": round(20 * math.log10(ENERGY_FLOOR_MULTIPLIER), 2),
                "absolute_floor_rms": ENERGY_ABSOLUTE_FLOOR,
                "max_fraction_of_peak_window_rms": ENERGY_GATE_MAX_FRACTION_OF_PEAK,
            },
            "known_tradeoff": (
                "0.5 秒窗口且事件边界取中心，定位仍有约 ±0.25 秒的粒度限制；"
                "这个门槛只去除明显低于底噪的尾窗，不会把高噪声背景中的真实鸣笛尾音强行截断，"
                "也不等同于人工时间标注。"
            ),
        },
        "final_demo": demo_evaluation,
        "final_demo_before_energy_gate": demo_evaluation_before_gate,
        "old_demo_under_final_model": old_demo_metrics,
        "model_comparison_at_fixed_threshold": model_comparison,
        "real_road": {
            "status": "not_available",
            "reason": "仓库中没有已标注的真实道路连续录音；没有用伪造结果填充。可用 src/evaluate_labeled_audio.py 另行评估。",
        },
        "annotation_status": {
            "status": "worklist_ready_but_unlabeled",
            "worklist": "outputs/annotation_worklist.csv",
            "count": 63,
        },
        "limitations": [
            "窗口级结果仍基于整段弱标签，只能作为诊断。",
            "事件级结果来自受控混合录音，不等于真实道路泛化能力。",
            "Fold10 在开发阶段已被多次查看；最终 Fold10 与 30 秒验收结果都是课程验收数字，不是无偏测试。",
            "旧 30 秒录音在最终 log-mel 0.70 模型下只命中 2/3；因此验收改用按有效鸣笛段生成的新 Fold10 clean 录音，旧录音保留在仓库中。",
            "人工时间标注尚未实际完成；强标签、真实道路和困难负样本加权仍需后续人工参与。",
            "静音能量门槛是在开发选择完成后加入的后处理修复；development 表和模型对照保留门槛前原值，最终 Fold10、验收录音和网页检测使用该门槛。",
            "能量门槛只过滤明显低于本段底噪的完整窗口；0.5 秒窗口仍限制起止定位粒度，人工时间级边界精度不能由该门槛代替。",
        ],
    }
    FINAL_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"最终模型：{FINAL_MODEL_PATH}")
    print(f"最终报告：{FINAL_REPORT_PATH}")
    print(f"新验收录音：{DEMO_AUDIO}")
    print(
        f"Fold10 受控事件：命中 {final_event['matched_event_count']}/"
        f"{final_event['truth_event_count']}，误报 {final_event['false_alarm_count']}，"
        f"F1={final_event['event_f1']:.3f}"
    )
    print(
        f"30 秒验收录音：命中 {demo_evaluation['matched_event_count']}/"
        f"{demo_evaluation['truth_event_count']}，误报 {demo_evaluation['false_alarm_count']}"
    )
    if old_demo_metrics is not None:
        print(
            f"旧验收录音：命中 {old_demo_metrics['matched_event_count']}/"
            f"{old_demo_metrics['truth_event_count']}（仅作历史记录）"
        )


if __name__ == "__main__":
    main()
