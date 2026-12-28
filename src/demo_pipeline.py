from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from audio_features import SAMPLE_RATE, extract_features, sliding_windows
from demo_data import build_demo_audio, build_training_data
from wav_io import read_wav

ROOT = Path(__file__).resolve().parents[1]
DEMO_AUDIO = ROOT / "data" / "demo" / "demo_30s.wav"
DEMO_ANNOTATION = ROOT / "data" / "demo" / "demo_ground_truth.csv"
MODEL_PATH = ROOT / "outputs" / "demo_model.json"
RESULT_PATH = ROOT / "outputs" / "demo_detection.csv"


class SimpleHornClassifier:
    def __init__(self) -> None:
        self.mean = None
        self.scale = None
        self.centers = {}

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SimpleHornClassifier":
        self.mean = features.mean(axis=0)
        self.scale = features.std(axis=0)
        self.scale[self.scale < 1e-6] = 1.0
        scaled = (features - self.mean) / self.scale
        for label in (0, 1):
            self.centers[label] = scaled[labels == label].mean(axis=0)
        return self

    def predict_probability(self, feature: np.ndarray) -> float:
        scaled = (feature - self.mean) / self.scale
        d0 = float(np.linalg.norm(scaled - self.centers[0]))
        d1 = float(np.linalg.norm(scaled - self.centers[1]))
        score = (d0 - d1) / max(d0 + d1, 1e-6)
        return float(1.0 / (1.0 + np.exp(-4.0 * score)))

    def save(self, path: str | Path) -> None:
        payload = {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "center_0": self.centers[0].tolist(), "center_1": self.centers[1].tolist()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SimpleHornClassifier":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls()
        model.mean = np.asarray(payload["mean"], dtype=np.float32)
        model.scale = np.asarray(payload["scale"], dtype=np.float32)
        model.centers = {0: np.asarray(payload["center_0"], dtype=np.float32), 1: np.asarray(payload["center_1"], dtype=np.float32)}
        return model


def train_demo_model(model_path: str | Path = MODEL_PATH) -> SimpleHornClassifier:
    clips, labels = build_training_data()
    model = SimpleHornClassifier().fit(np.vstack([extract_features(clip) for clip in clips]), labels)
    model.save(model_path)
    return model


def detect_events(audio_path: str | Path = DEMO_AUDIO, model_path: str | Path = MODEL_PATH, threshold: float = 0.46, window_seconds: float = 1.0, hop_seconds: float = 0.25, merge_gap: float = 0.65, min_duration: float = 0.20) -> pd.DataFrame:
    model = SimpleHornClassifier.load(model_path) if Path(model_path).exists() else train_demo_model(model_path)
    audio, sr = read_wav(audio_path)
    windows = []
    for start, end, window in sliding_windows(audio, sr, window_seconds, hop_seconds):
        probability = model.predict_probability(extract_features(window, sr))
        windows.append({"start_time": start, "end_time": end, "probability": probability, "is_horn": probability >= threshold})

    segments = []
    current = None
    for item in windows:
        if item["is_horn"]:
            if current is None:
                current = {"start_time": item["start_time"], "end_time": item["end_time"], "score": item["probability"]}
            elif item["start_time"] - current["end_time"] <= merge_gap:
                current["end_time"] = item["end_time"]
                current["score"] = max(current["score"], item["probability"])
            else:
                segments.append(current)
                current = {"start_time": item["start_time"], "end_time": item["end_time"], "score": item["probability"]}
        elif current is not None:
            segments.append(current)
            current = None
    if current is not None:
        segments.append(current)

    events = []
    for index, segment in enumerate(segments, start=1):
        duration = segment["end_time"] - segment["start_time"]
        if duration >= min_duration:
            events.append({"event_id": index, "start_time": round(segment["start_time"], 3), "end_time": round(segment["end_time"], 3), "duration": round(duration, 3), "score": round(segment["score"], 4)})
    result = pd.DataFrame(events, columns=["event_id", "start_time", "end_time", "duration", "score"])
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(RESULT_PATH, index=False, encoding="utf-8-sig")
    return result


def prepare_demo() -> tuple[Path, pd.DataFrame]:
    annotations = build_demo_audio(DEMO_AUDIO)
    pd.DataFrame(annotations).to_csv(DEMO_ANNOTATION, index=False, encoding="utf-8-sig")
    train_demo_model(MODEL_PATH)
    return DEMO_AUDIO, detect_events(DEMO_AUDIO, MODEL_PATH, threshold=0.46)


if __name__ == "__main__":
    path, result = prepare_demo()
    print(f"演示录音：{path}")
    print(f"检测结果：{RESULT_PATH}")
    print(result.to_string(index=False))
