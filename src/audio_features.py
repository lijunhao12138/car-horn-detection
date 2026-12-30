from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 16_000
N_MFCC = 13
FRAME_LENGTH = 400
HOP_LENGTH = 160
N_FFT = 512
N_MELS = 26
N_MELS_LOG = 40

FEATURE_MODES = {
    "mfcc": {
        "name": "13 维 MFCC 均值/标准差（原基线）",
        "dimensions": N_MFCC * 2,
    },
    "mfcc_delta_spectral": {
        "name": "MFCC + 一阶差分 + 4 个频谱统计量",
        "dimensions": N_MFCC * 4 + 4 * 2,
    },
    "logmel": {
        "name": "40 维 log-mel 均值/标准差",
        "dimensions": N_MELS_LOG * 2,
    },
}


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def _mel_filter_bank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    points = np.linspace(float(_hz_to_mel(0)), float(_hz_to_mel(sample_rate / 2)), n_mels + 2)
    hz_points = _mel_to_hz(points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    filters = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for k in range(left, min(center, filters.shape[1])):
            filters[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, min(right, filters.shape[1])):
            filters[m - 1, k] = (right - k) / max(1, right - center)
    return filters


@lru_cache(maxsize=8)
def _dct_matrix(n_input: int, n_output: int) -> np.ndarray:
    index = np.arange(n_input, dtype=np.float32)
    return np.cos(np.pi / n_input * (index[None, :] + 0.5) * np.arange(n_output)[:, None])


def _frame_signal(audio: np.ndarray) -> np.ndarray:
    if len(audio) < FRAME_LENGTH:
        audio = np.pad(audio, (0, FRAME_LENGTH - len(audio)))
    count = 1 + max(0, (len(audio) - FRAME_LENGTH) // HOP_LENGTH)
    padded_length = (count - 1) * HOP_LENGTH + FRAME_LENGTH
    audio = np.pad(audio, (0, max(0, padded_length - len(audio))))
    frames = np.stack([audio[i * HOP_LENGTH:i * HOP_LENGTH + FRAME_LENGTH] for i in range(count)])
    return frames * np.hamming(FRAME_LENGTH)[None, :]


def _mfcc_frames(log_mel: np.ndarray) -> np.ndarray:
    return log_mel @ _dct_matrix(N_MELS, N_MFCC).T


def _spectral_statistics(spectrum: np.ndarray, sample_rate: int) -> np.ndarray:
    """按帧计算 4 个基础频谱量，再汇总为窗口内的均值和标准差。"""
    frequencies = np.fft.rfftfreq(N_FFT, d=1.0 / sample_rate).astype(np.float32)
    total = spectrum.sum(axis=1) + 1e-10
    centroid = (spectrum * frequencies[None, :]).sum(axis=1) / total
    bandwidth = np.sqrt(
        (((frequencies[None, :] - centroid[:, None]) ** 2) * spectrum).sum(axis=1)
        / total
    )
    cumulative = np.cumsum(spectrum, axis=1)
    rolloff_boundary = cumulative[:, -1:] * 0.85
    rolloff_index = np.argmax(cumulative >= rolloff_boundary, axis=1)
    rolloff = frequencies[rolloff_index]
    safe = np.maximum(spectrum, 1e-10)
    flatness = np.exp(np.mean(np.log(safe), axis=1)) / np.mean(safe, axis=1)
    values = np.stack([centroid, bandwidth, rolloff, flatness], axis=1)
    return np.concatenate([values.mean(axis=0), values.std(axis=0)]).astype(np.float32)


def extract_features(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    mode: str = "mfcc",
) -> np.ndarray:
    """提取一个分析窗的特征。

    ``mfcc`` 保持原项目的 26 维基线；``mfcc_delta_spectral`` 和 ``logmel``
    只用于后续对照实验，不会改变旧缓存和旧模型的含义。
    """
    if mode not in FEATURE_MODES:
        raise ValueError(f"未知特征模式：{mode}")
    audio = np.asarray(audio, dtype=np.float32)
    frames = _frame_signal(audio)
    spectrum = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel_energy = np.maximum(
        spectrum @ _mel_filter_bank(sample_rate, N_FFT, N_MELS).T,
        1e-10,
    )
    log_mel = np.log(mel_energy)
    mfcc = _mfcc_frames(log_mel)

    if mode == "mfcc":
        return np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)]).astype(np.float32)

    if mode == "mfcc_delta_spectral":
        if mfcc.shape[1] > 1:
            delta = np.gradient(mfcc, axis=1)
        else:
            delta = np.zeros_like(mfcc)
        spectral = _spectral_statistics(spectrum, sample_rate)
        return np.concatenate(
            [
                mfcc.mean(axis=0),
                mfcc.std(axis=0),
                delta.mean(axis=0),
                delta.std(axis=0),
                spectral,
            ]
        ).astype(np.float32)

    log_mel_high_resolution = np.log(
        np.maximum(
            spectrum @ _mel_filter_bank(sample_rate, N_FFT, N_MELS_LOG).T,
            1e-10,
        )
    )
    return np.concatenate(
        [log_mel_high_resolution.mean(axis=0), log_mel_high_resolution.std(axis=0)]
    ).astype(np.float32)


def feature_dimensions(mode: str) -> int:
    if mode not in FEATURE_MODES:
        raise ValueError(f"未知特征模式：{mode}")
    return int(FEATURE_MODES[mode]["dimensions"])


def temporal_delta(mfcc: np.ndarray) -> np.ndarray:
    """Rows are successive 10 ms frames. Columns are cepstral coefficients."""
    if len(mfcc) < 2:
        return np.zeros_like(mfcc)
    return np.gradient(mfcc, axis=0)


@lru_cache(maxsize=8)
def _partial_bands(size, sample_rate):
    # Candidate fundamentals and their first four partials, in Hz.
    k = np.arange(1, 5)
    centers = np.arange(250, 621, 2)[:, None] * k
    width = 4 + 2 * k
    bounds = np.stack((centers - width, centers + width))
    return np.clip(np.rint(bounds * size / sample_rate).astype(int), 0, size // 2)


def harmonic_strength(signal: np.ndarray, sample_rate: int) -> float:
    """Peak energy shared by two or more harmonically related narrow bands."""
    power = np.abs(np.fft.rfft(signal)) ** 2
    energy = np.cumsum(power)
    left, right = _partial_bands(len(signal), sample_rate)
    bands = energy[right] - energy[left]
    # Exclude low-frequency rumble from the normalizer. A lone peak is weak evidence.
    total = energy[-1] - energy[min(len(energy) - 1, round(180 * len(signal) / sample_rate))]
    strongest = bands.max(axis=1)
    others = np.maximum(bands.sum(axis=1) - strongest, 0)
    return float(np.sqrt((strongest * others).max()) / max(total, 1e-10))


@lru_cache(maxsize=4)
def _highpass(sample_rate: int):
    return butter(4, 160, "highpass", fs=sample_rate, output="sos")


def noise_features(audio: np.ndarray, sample_rate: int) -> tuple[dict, float]:
    """Features shared by retraining and inference. Keep legacy cache semantics intact."""
    signal = np.asarray(audio, dtype=np.float32)
    signal = signal - signal.mean()
    # Leave the playback signal and the RMS gate intact. Reduce wind/engine rumble
    # in the classifier's input, using a reflected prefix for filter settling.
    pad = min(len(signal), round(.05 * sample_rate))
    signal = sosfilt(_highpass(sample_rate), np.pad(signal, (pad, 0), mode="reflect"))[pad:]
    signal = signal / max(float(np.sqrt(np.mean(signal**2))), 1e-5)
    frames = _frame_signal(signal)
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2

    def log_filterbank(count):
        bank = _mel_filter_bank(sample_rate, N_FFT, count)
        return np.log(np.maximum(power @ bank.T, 1e-10))

    def stats(matrix):
        return np.concatenate([matrix.mean(axis=0), matrix.std(axis=0)]).astype(np.float32)

    cepstra = _mfcc_frames(log_filterbank(N_MELS))
    base = stats(cepstra)
    features = {
        "mfcc": base,
        "mfcc_delta_spectral": np.concatenate(
            [base, stats(temporal_delta(cepstra)), _spectral_statistics(power, sample_rate)]
        ),
        "logmel": stats(log_filterbank(N_MELS_LOG)),
    }
    return features, harmonic_strength(signal, sample_rate)


def sliding_windows(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    window_seconds: float = 1.0,
    hop_seconds: float = 0.25,
) -> Iterable[tuple[float, float, np.ndarray]]:
    window_size = max(1, int(window_seconds * sample_rate))
    hop_size = max(1, int(hop_seconds * sample_rate))
    start = 0
    while start < len(audio):
        end = min(start + window_size, len(audio))
        window = audio[start:end]
        if len(window) < window_size:
            window = np.pad(window, (0, window_size - len(window)))
        yield start / sample_rate, end / sample_rate, window
        if start + window_size >= len(audio):
            break
        start += hop_size


def analysis_windows(y, sr, window_seconds=0.5, hop_seconds=0.25):
    """Reflect a single short clip. Do not score padded tails of longer clips."""
    for start, end, samples in sliding_windows(y, sr, window_seconds, hop_seconds):
        if len(y) < len(samples) and start == 0:
            yield start, end, np.pad(y, (0, len(samples) - len(y)), mode="reflect")
        elif round((end - start) * sr) == len(samples):
            yield start, end, samples
