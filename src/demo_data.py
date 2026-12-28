from __future__ import annotations

from pathlib import Path
import numpy as np
from wav_io import write_wav

SAMPLE_RATE = 16_000


def _envelope(length: int, attack: int, release: int) -> np.ndarray:
    envelope = np.ones(length, dtype=np.float32)
    attack = min(attack, length // 2)
    release = min(release, length - attack)
    if attack:
        envelope[:attack] = np.linspace(0.0, 1.0, attack, endpoint=False)
    if release:
        envelope[-release:] = np.linspace(1.0, 0.0, release, endpoint=False)
    return envelope


def make_horn(duration: float, rng: np.random.Generator, amplitude: float = 0.8) -> np.ndarray:
    length = max(1, int(duration * SAMPLE_RATE))
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    f1 = rng.uniform(430, 520)
    f2 = f1 * rng.uniform(1.18, 1.32)
    tone = 0.62 * np.sin(2 * np.pi * f1 * t) + 0.38 * np.sin(2 * np.pi * f2 * t) + 0.12 * np.sin(2 * np.pi * 2 * f1 * t)
    return (amplitude * tone * _envelope(length, int(0.04 * SAMPLE_RATE), int(0.08 * SAMPLE_RATE))).astype(np.float32)


def make_background(duration: float, rng: np.random.Generator) -> np.ndarray:
    length = max(1, int(duration * SAMPLE_RATE))
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    engine = 0.10 * np.sin(2 * np.pi * rng.uniform(70, 115) * t) + 0.04 * np.sin(2 * np.pi * rng.uniform(140, 220) * t)
    noise = rng.normal(0, 0.018, size=length).astype(np.float32)
    return (engine + noise).astype(np.float32)


def make_training_clip(label: int, rng: np.random.Generator) -> np.ndarray:
    duration = rng.uniform(0.8, 1.8)
    return make_horn(duration, rng, rng.uniform(0.55, 0.9)) if label else make_background(duration, rng)


def build_demo_audio(output_path: str | Path, seed: int = 2026) -> list[dict[str, float | str]]:
    rng = np.random.default_rng(seed)
    audio = make_background(30.0, rng)
    annotations = [
        {"event_id": 1, "start_time": 8.0, "end_time": 10.0, "label": "horn"},
        {"event_id": 2, "start_time": 18.0, "end_time": 18.6, "label": "horn"},
        {"event_id": 3, "start_time": 24.0, "end_time": 24.6, "label": "horn"},
    ]
    for event in annotations:
        start = int(float(event["start_time"]) * SAMPLE_RATE)
        end = int(float(event["end_time"]) * SAMPLE_RATE)
        horn = make_horn((end - start) / SAMPLE_RATE, rng)
        audio[start:end] += horn[:end - start]
    write_wav(output_path, audio, SAMPLE_RATE)
    return annotations


def build_training_data(positive_count: int = 80, negative_count: int = 120, seed: int = 2026) -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    clips = [make_training_clip(1, rng) for _ in range(positive_count)]
    labels = [1] * positive_count
    clips.extend(make_training_clip(0, rng) for _ in range(negative_count))
    labels.extend([0] * negative_count)
    return clips, np.asarray(labels, dtype=np.int64)
