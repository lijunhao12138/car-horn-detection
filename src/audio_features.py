from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np

SAMPLE_RATE = 16_000
N_MFCC = 13
FRAME_LENGTH = 400
HOP_LENGTH = 160
N_FFT = 512
N_MELS = 26


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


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


def _dct_type_ii(values: np.ndarray, n_output: int) -> np.ndarray:
    n = values.shape[0]
    index = np.arange(n, dtype=np.float32)
    basis = np.cos(np.pi / n * (index[None, :] + 0.5) * np.arange(n_output)[:, None])
    return basis @ values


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


def extract_features(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    frames = _frame_signal(np.asarray(audio, dtype=np.float32))
    spectrum = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel_energy = np.maximum(spectrum @ _mel_filter_bank(sample_rate, N_FFT, N_MELS).T, 1e-10)
    log_mel = np.log(mel_energy)
    mfcc = log_mel @ _dct_matrix(N_MELS, N_MFCC).T
    return np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)]).astype(np.float32)


def sliding_windows(audio: np.ndarray, sample_rate: int = SAMPLE_RATE, window_seconds: float = 1.0, hop_seconds: float = 0.25) -> Iterable[tuple[float, float, np.ndarray]]:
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
