from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from audio_features import analysis_windows, extract_features, noise_features, sliding_windows
from model_artifacts import ModelArtifact


# 用整段录音的窗口能量估计底噪。概率模型对音量不敏感，仅靠概率门槛会
# 把衰减到近乎听不见的尾音继续算作鸣笛；这组默认值在窗口层再加一道静音过滤。
ENERGY_FLOOR_QUANTILE = 0.20
ENERGY_FLOOR_MULTIPLIER = 2.5
ENERGY_ABSOLUTE_FLOOR = 1e-4
ENERGY_GATE_MAX_FRACTION_OF_PEAK = 0.5


@dataclass(frozen=True)
class WindowScores:
    frame: pd.DataFrame


def window_rms(window: np.ndarray) -> float:
    """计算单个窗口的 RMS；空窗口返回 0。"""
    values = np.asarray(window, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(values * values)))


def energy_gate_mask(
    window_rms_values: np.ndarray | list[float],
    *,
    quantile: float = ENERGY_FLOOR_QUANTILE,
    multiplier: float = ENERGY_FLOOR_MULTIPLIER,
    absolute_floor: float = ENERGY_ABSOLUTE_FLOOR,
    max_fraction_of_peak: float = ENERGY_GATE_MAX_FRACTION_OF_PEAK,
) -> tuple[np.ndarray, dict]:
    """按当前录音的底噪估计过滤安静窗口。

    底噪取所有窗口 RMS 的低分位数。门槛是底噪的 ``multiplier`` 倍，
    但不会超过最大窗口 RMS 的一半，避免一段全程都是鸣笛、没有静音间隙的
    短录音因为“底噪”被高估而把所有窗口都过滤掉。

    返回的布尔数组与输入等长，True 表示该窗口通过能量门槛。
    """
    values = np.asarray(window_rms_values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.zeros(0, dtype=bool), {
            "window_count": 0,
            "noise_floor_rms": 0.0,
            "gate_rms": 0.0,
            "quantile": float(quantile),
            "multiplier": float(multiplier),
            "margin_db": round(20.0 * math.log10(max(float(multiplier), 1e-12)), 2),
            "capped": False,
        }

    peak_rms = float(np.max(values))
    floor = max(float(np.quantile(values, quantile)), float(absolute_floor))
    requested_gate = floor * float(multiplier)
    safety_cap = max(peak_rms * float(max_fraction_of_peak), float(absolute_floor))
    gate = min(requested_gate, safety_cap)
    mask = values >= gate
    return mask, {
        "window_count": int(values.size),
        "noise_floor_rms": round(floor, 6),
        "gate_rms": round(gate, 6),
        "quantile": float(quantile),
        "multiplier": float(multiplier),
        "margin_db": round(20.0 * math.log10(max(float(multiplier), 1e-12)), 2),
        "capped": bool(gate < requested_gate - 1e-12),
        "peak_rms": round(peak_rms, 6),
    }


def filter_quiet_windows(
    scores: pd.DataFrame,
) -> tuple[pd.DataFrame, dict | None]:
    """从窗口分数表中移除低于当前录音底噪门槛的窗口。

    分数表中没有 ``rms`` 列时保持原样，供只检查分组逻辑的旧调用继续使用。
    真实推理路径（``score_audio`` 和网页流式检测）都会提供 ``rms``。
    """
    if scores.empty or "rms" not in scores.columns:
        return scores, None
    mask, info = energy_gate_mask(scores["rms"].to_numpy())
    return scores.loc[mask].reset_index(drop=True), info


def adjust_confidence(probabilities, tones, rms, active, *, rise_weight=1.2):
    """Soft evidence within one clip, never look at neighboring recordings."""
    if len(probabilities) == 0:
        return np.empty(0)
    # Measure the rise above the recording's ambient level, in doublings of RMS.
    floor = max(float(np.quantile(rms, ENERGY_FLOOR_QUANTILE)), 1e-10)
    rise = np.clip(np.log2(np.maximum(rms, 1e-10) / floor) - .5, 0, 2)
    harmonic = np.clip((np.asarray(tones) - .07) * 15, -.75, .5)
    logits = logit(np.clip(probabilities, 1e-7, 1 - 1e-7)) + rise_weight * rise + harmonic
    if len(logits) > 1:
        support = np.pad(expit(logits) * active, 1)
        isolated = np.maximum(support[:-2], support[2:]) < .4
        logits -= 1.25 * isolated
    return expit(logits)


def score_audio(
    audio: np.ndarray,
    sample_rate: int,
    artifact: ModelArtifact,
    window_seconds: float | None = None,
    hop_seconds: float | None = None,
    include_partial_tail: bool = False,
    progress=None,
) -> pd.DataFrame:
    """逐窗打分；默认丢弃末尾零填充的不完整窗，和网页端行为一致。"""
    window_seconds = window_seconds or artifact.window_seconds
    hop_seconds = hop_seconds or artifact.hop_seconds
    rows: list[dict] = []
    features: list[np.ndarray] = []
    tones = []
    revised = artifact.metadata.get("noise_revision") == 1
    iterator = analysis_windows if revised and not include_partial_tail else sliding_windows
    for start, end, window in iterator(audio, sample_rate, window_seconds, hop_seconds):
        if not revised and not include_partial_tail and end - start < window_seconds - 1.0 / sample_rate:
            continue
        if revised:
            vectors, tone = noise_features(window, sample_rate)
            features.append(vectors[artifact.feature_mode])
            tones.append(tone)
        else:
            features.append(extract_features(window, sample_rate, artifact.feature_mode))
        if progress is not None:
            progress(len(features), end)
        rows.append(
            {
                "start_time": start,
                "end_time": end,
                "rms": window_rms(window),
            }
        )
    if not features:
        return pd.DataFrame(columns=["start_time", "end_time", "probability", "rms"])
    probabilities = artifact.predict_proba(np.vstack(features))
    frame = pd.DataFrame(rows)
    if revised:
        rms = frame["rms"].to_numpy()
        active, _ = energy_gate_mask(rms)
        probabilities = adjust_confidence(
            probabilities, tones, rms, active, rise_weight=artifact.metadata["rise_weight"]
        )
    frame["probability"] = probabilities.astype(np.float64)
    return frame


def event_boundaries(
    first_window_start: float,
    last_window_end: float,
    window_seconds: float,
    hop_seconds: float,
) -> tuple[float, float]:
    """用首个/末个阳性窗的中心近似起止，并给单窗事件一个最小持续时间。"""
    if first_window_start == 0 and last_window_end < window_seconds:
        return 0., round(last_window_end, 3)
    start = max(0.0, float(first_window_start) + window_seconds / 2.0)
    end = max(start, float(last_window_end) - window_seconds / 2.0)
    if end <= start:
        end = start + max(hop_seconds, 1e-3)
    return round(start, 3), round(end, 3)


def events_from_window_scores(
    scores: pd.DataFrame,
    threshold: float,
    window_seconds: float,
    hop_seconds: float,
    merge_gap: float = 0.4,
    *,
    smooth: bool = False,
    min_duration: float = 0.0,
    extend_edges: bool = False,
) -> pd.DataFrame:
    columns = ["event_id", "start_time", "end_time", "duration", "score"]
    if scores.empty:
        return pd.DataFrame(columns=columns)

    frame = scores.sort_values("start_time").reset_index(drop=True).copy()
    probabilities = frame["probability"].to_numpy(dtype=np.float64)
    if smooth:
        probabilities = (
            pd.Series(probabilities)
            .rolling(window=3, center=True, min_periods=1)
            .median()
            .to_numpy()
        )
    keep = probabilities >= float(threshold)
    if extend_edges:
        # Hysteresis: extend a detected event through adjacent supported windows.
        # A weak run cannot initiate an event or cross a window removed by the gate.
        weak = probabilities >= .55 * float(threshold)
        times = frame["start_time"].to_numpy()
        split = np.r_[True, (np.diff(times) > hop_seconds + 1e-6) | ~weak[:-1] | ~weak[1:]]
        runs = np.cumsum(split)
        keep = weak & np.isin(runs, runs[keep])
    positive = frame.loc[keep].copy()
    if positive.empty:
        return pd.DataFrame(columns=columns)

    groups: list[list[pd.Series]] = []
    current: list[pd.Series] = []
    current_last_end = -1.0
    for _, row in positive.iterrows():
        if not current:
            current = [row]
            current_last_end = float(row["end_time"])
            continue
        gap = float(row["start_time"]) - current_last_end
        if gap > float(merge_gap):
            groups.append(current)
            current = [row]
        else:
            current.append(row)
        current_last_end = float(row["end_time"])
    if current:
        groups.append(current)

    events: list[dict] = []
    next_id = 1
    for group in groups:
        start, end = event_boundaries(
            float(group[0]["start_time"]),
            float(group[-1]["end_time"]),
            window_seconds,
            hop_seconds,
        )
        if min_duration > 0 and end - start < min_duration:
            end = round(start + float(min_duration), 3)
        if end <= start:
            continue
        events.append(
            {
                "event_id": next_id,
                "start_time": start,
                "end_time": end,
                "duration": round(end - start, 3),
                "score": round(max(float(row["probability"]) for row in group), 4),
            }
        )
        next_id += 1
    return pd.DataFrame(events, columns=columns)


def detect_events(
    audio: np.ndarray,
    sample_rate: int,
    artifact: ModelArtifact,
    *,
    threshold: float | None = None,
    merge_gap: float | None = None,
    window_seconds: float | None = None,
    hop_seconds: float | None = None,
    smooth: bool = False,
    min_duration: float = 0.0,
    energy_gate: bool = True,
    progress=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    window_seconds = window_seconds or artifact.window_seconds
    hop_seconds = hop_seconds or artifact.hop_seconds
    scores = score_audio(
        audio,
        sample_rate,
        artifact,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
        progress=progress,
    )
    gated_scores = scores
    if energy_gate:
        gated_scores, _ = filter_quiet_windows(scores)
    events = events_from_window_scores(
        gated_scores,
        threshold=artifact.threshold if threshold is None else threshold,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
        merge_gap=artifact.merge_gap if merge_gap is None else merge_gap,
        smooth=smooth,
        min_duration=min_duration,
        extend_edges=artifact.metadata.get("noise_revision") == 1,
    )
    return scores, events


def detect_probabilities(
    scores: pd.DataFrame,
    threshold: float,
    window_seconds: float,
    hop_seconds: float,
    merge_gap: float = 0.4,
    *,
    smooth: bool = False,
    min_duration: float = 0.0,
) -> pd.DataFrame:
    """给实验代码使用的短别名，保持调用处语义清楚。"""
    return events_from_window_scores(
        scores,
        threshold,
        window_seconds,
        hop_seconds,
        merge_gap,
        smooth=smooth,
        min_duration=min_duration,
    )
