from __future__ import annotations

import wave
from pathlib import Path

from math import gcd

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    return mono.astype(np.float32, copy=False), int(sample_rate)


def read_wav_for_model(
    path: str | Path, target_sample_rate: int = 16_000
) -> tuple[np.ndarray, int]:
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate 必须大于 0")

    audio, sample_rate = read_wav(path)
    if sample_rate != target_sample_rate:
        divisor = gcd(int(sample_rate), int(target_sample_rate))
        audio = resample_poly(
            audio,
            up=int(target_sample_rate) // divisor,
            down=int(sample_rate) // divisor,
        )
    return np.asarray(audio, dtype=np.float32), target_sample_rate


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (audio * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
