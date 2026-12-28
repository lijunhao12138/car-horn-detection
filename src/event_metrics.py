from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventPair:
    truth_id: int
    detection_id: int
    iou: float
    onset_error: float
    offset_error: float


def _event_id(row: pd.Series, fallback: int) -> int:
    if "event_id" in row.index and not pd.isna(row["event_id"]):
        return int(row["event_id"])
    return int(fallback)


def _positive_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return min(a_end, b_end) > max(a_start, b_start)


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if intersection <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    return intersection / union if union > 0 else 0.0


def evaluate_events(
    truth: pd.DataFrame,
    detections: pd.DataFrame,
    *,
    iou_threshold: float = 0.3,
    duration_seconds: float | None = None,
) -> dict:
    """按时间 IoU 做一对一贪心匹配并统计事件级错误。

    与旧版“任意一点重叠就算命中”的规则不同，这里必须达到
    ``iou_threshold`` 才算匹配。未匹配的检测都计入精确率分母；其中与
    已匹配真实事件重叠的检测额外标成重复/碎片，便于定位计数错误。
    """
    required_truth = {"start_time", "end_time"}
    required_detection = {"start_time", "end_time"}
    if not required_truth.issubset(truth.columns) or not required_detection.issubset(
        detections.columns
    ):
        raise ValueError("事件表至少需要 start_time 和 end_time 两列")

    truth_rows = list(truth.iterrows())
    detection_rows = list(detections.iterrows())
    candidates: list[tuple[float, int, int, float, float]] = []
    for truth_index, truth_event in truth_rows:
        truth_start = float(truth_event["start_time"])
        truth_end = float(truth_event["end_time"])
        for detection_index, detection in detection_rows:
            detection_start = float(detection["start_time"])
            detection_end = float(detection["end_time"])
            iou = _iou(truth_start, truth_end, detection_start, detection_end)
            if iou >= iou_threshold:
                candidates.append(
                    (
                        iou,
                        int(truth_index),
                        int(detection_index),
                        detection_start - truth_start,
                        detection_end - truth_end,
                    )
                )

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched_truth: set[int] = set()
    matched_detections: set[int] = set()
    pairs: list[EventPair] = []
    for iou, truth_index, detection_index, onset_error, offset_error in candidates:
        if truth_index in matched_truth or detection_index in matched_detections:
            continue
        matched_truth.add(truth_index)
        matched_detections.add(detection_index)
        pairs.append(
            EventPair(
                truth_id=_event_id(truth.loc[truth_index], truth_index),
                detection_id=_event_id(detections.loc[detection_index], detection_index),
                iou=iou,
                onset_error=onset_error,
                offset_error=offset_error,
            )
        )

    duplicate_ids: list[int] = []
    false_positive_ids: list[int] = []
    for detection_index, detection in detection_rows:
        if detection_index in matched_detections:
            continue
        detection_start = float(detection["start_time"])
        detection_end = float(detection["end_time"])
        duplicate = any(
            _positive_overlap(
                detection_start,
                detection_end,
                float(truth.loc[truth_index, "start_time"]),
                float(truth.loc[truth_index, "end_time"]),
            )
            for truth_index in matched_truth
        )
        event_id = _event_id(detection, detection_index)
        if duplicate:
            duplicate_ids.append(event_id)
        else:
            false_positive_ids.append(event_id)

    merged_ids: list[int] = []
    missed_ids: list[int] = []
    for truth_index, truth_event in truth_rows:
        if truth_index in matched_truth:
            continue
        truth_start = float(truth_event["start_time"])
        truth_end = float(truth_event["end_time"])
        merged = any(
            _positive_overlap(
                truth_start,
                truth_end,
                float(detections.loc[detection_index, "start_time"]),
                float(detections.loc[detection_index, "end_time"]),
            )
            for detection_index in matched_detections
        )
        event_id = _event_id(truth_event, truth_index)
        missed_ids.append(event_id)
        if merged:
            merged_ids.append(event_id)

    true_positives = len(pairs)
    false_positive_count = len(false_positive_ids)
    duplicate_count = len(duplicate_ids)
    false_alarm_count = false_positive_count + duplicate_count
    missed_count = len(missed_ids)
    predicted_count = len(detection_rows)
    truth_count = len(truth_rows)
    precision_denominator = true_positives + false_alarm_count
    event_precision = (
        true_positives / precision_denominator if precision_denominator else 0.0
    )
    event_recall = true_positives / truth_count if truth_count else 0.0
    event_f1 = (
        2 * event_precision * event_recall / (event_precision + event_recall)
        if event_precision + event_recall
        else 0.0
    )

    if duration_seconds is None:
        max_truth = float(truth["end_time"].max()) if len(truth) else 0.0
        max_detection = (
            float(detections["end_time"].max()) if len(detections) else 0.0
        )
        duration_seconds = max(max_truth, max_detection)
    duration_seconds = float(duration_seconds or 0.0)
    false_alarms_per_minute = (
        false_alarm_count / (duration_seconds / 60.0)
        if duration_seconds > 0
        else 0.0
    )

    return {
        "matching_rule": f"时间交并比 IoU ≥ {iou_threshold:.2f} 的一对一贪心匹配；"
        "未匹配检测均计入精确率分母；与已匹配真实事件重叠的未匹配检测计为重复/碎片",
        "iou_threshold": float(iou_threshold),
        "duration_seconds": round(duration_seconds, 4),
        "truth_event_count": truth_count,
        "detected_event_count": predicted_count,
        "matched_event_count": true_positives,
        "missed_event_ids": missed_ids,
        "missed_event_count": missed_count,
        "merged_event_ids": merged_ids,
        "merged_event_count": len(merged_ids),
        "false_positive_event_ids": false_positive_ids,
        "false_positive_event_count": false_positive_count,
        "duplicate_or_fragment_event_ids": duplicate_ids,
        "duplicate_or_fragment_event_count": duplicate_count,
        "false_alarm_count": false_alarm_count,
        "false_alarms_per_minute": round(false_alarms_per_minute, 4),
        "event_precision": round(event_precision, 4),
        "event_recall": round(event_recall, 4),
        "event_f1": round(event_f1, 4),
        "count_error": int(predicted_count - truth_count),
        "count_exact": bool(predicted_count == truth_count),
        "mean_matched_iou": round(
            float(np.mean([pair.iou for pair in pairs])) if pairs else 0.0, 4
        ),
        "onset_mae_seconds": round(
            float(np.mean([abs(pair.onset_error) for pair in pairs])) if pairs else 0.0,
            4,
        ),
        "offset_mae_seconds": round(
            float(np.mean([abs(pair.offset_error) for pair in pairs])) if pairs else 0.0,
            4,
        ),
        "matches": [
            {
                "truth_event_id": pair.truth_id,
                "detected_event_id": pair.detection_id,
                "iou": round(pair.iou, 4),
            }
            for pair in sorted(pairs, key=lambda item: item.truth_id)
        ],
    }


def aggregate_event_evaluations(
    evaluations: Iterable[dict],
    *,
    duration_seconds: float | None = None,
) -> dict:
    """合并多段录音的事件统计，而不是对每段 F1 做算术平均。"""
    records = list(evaluations)
    totals = Counter(
        truth_events=0,
        detected_events=0,
        matched_events=0,
        false_positive_events=0,
        duplicate_events=0,
        missed_events=0,
        merged_events=0,
        false_alarms=0,
    )
    count_errors: list[int] = []
    durations: list[float] = []
    ious: list[float] = []
    onset_errors: list[float] = []
    offset_errors: list[float] = []
    for record in records:
        totals["truth_events"] += int(record.get("truth_event_count", 0))
        totals["detected_events"] += int(record.get("detected_event_count", 0))
        totals["matched_events"] += int(record.get("matched_event_count", 0))
        totals["false_positive_events"] += int(
            record.get("false_positive_event_count", 0)
        )
        totals["duplicate_events"] += int(
            record.get("duplicate_or_fragment_event_count", 0)
        )
        totals["missed_events"] += int(record.get("missed_event_count", 0))
        totals["merged_events"] += int(record.get("merged_event_count", 0))
        totals["false_alarms"] += int(record.get("false_alarm_count", 0))
        count_errors.append(int(record.get("count_error", 0)))
        durations.append(float(record.get("duration_seconds", 0.0)))
        if record.get("matched_event_count", 0):
            ious.append(float(record.get("mean_matched_iou", 0.0)))
            onset_errors.append(float(record.get("onset_mae_seconds", 0.0)))
            offset_errors.append(float(record.get("offset_mae_seconds", 0.0)))

    true_positives = totals["matched_events"]
    false_alarms = totals["false_alarms"]
    precision_denominator = true_positives + false_alarms
    precision = (
        true_positives / precision_denominator if precision_denominator else 0.0
    )
    recall = true_positives / totals["truth_events"] if totals["truth_events"] else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    total_duration = float(duration_seconds) if duration_seconds is not None else sum(durations)
    return {
        "recording_count": len(records),
        "duration_seconds": round(total_duration, 4),
        "truth_event_count": totals["truth_events"],
        "detected_event_count": totals["detected_events"],
        "matched_event_count": true_positives,
        "missed_event_count": totals["missed_events"],
        "merged_event_count": totals["merged_events"],
        "false_positive_event_count": totals["false_positive_events"],
        "duplicate_or_fragment_event_count": totals["duplicate_events"],
        "false_alarm_count": false_alarms,
        "event_precision": round(precision, 4),
        "event_recall": round(recall, 4),
        "event_f1": round(f1, 4),
        "false_alarms_per_minute": round(
            false_alarms / (total_duration / 60.0) if total_duration > 0 else 0.0,
            4,
        ),
        "count_exact_rate": round(
            float(np.mean([error == 0 for error in count_errors]))
            if count_errors
            else 0.0,
            4,
        ),
        "mean_absolute_count_error": round(
            float(np.mean([abs(error) for error in count_errors]))
            if count_errors
            else 0.0,
            4,
        ),
        "mean_matched_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "mean_onset_mae_seconds": round(
            float(np.mean(onset_errors)) if onset_errors else 0.0, 4
        ),
        "mean_offset_mae_seconds": round(
            float(np.mean(offset_errors)) if offset_errors else 0.0, 4
        ),
    }
