from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audio_features import extract_features, feature_dimensions  # noqa: E402
from event_metrics import evaluate_events  # noqa: E402
from event_postprocess import (  # noqa: E402
    energy_gate_mask,
    events_from_window_scores,
    filter_quiet_windows,
    window_rms,
)
from model_artifacts import ModelArtifact, load_artifact, make_estimator  # noqa: E402
from strong_labels import import_audacity_labels, window_labels  # noqa: E402


class FeatureTests(unittest.TestCase):
    def test_feature_modes_have_declared_dimensions(self) -> None:
        audio = np.random.default_rng(0).normal(0, 0.1, 8000).astype(np.float32)
        for mode in ("mfcc", "mfcc_delta_spectral", "logmel"):
            features = extract_features(audio, 16_000, mode)
            self.assertEqual(features.shape, (feature_dimensions(mode),))


class EventMetricTests(unittest.TestCase):
    def test_one_to_one_matching_and_duplicate(self) -> None:
        truth = pd.DataFrame(
            {"event_id": [1], "start_time": [1.0], "end_time": [3.0]}
        )
        detections = pd.DataFrame(
            {
                "event_id": [1, 2],
                "start_time": [1.0, 1.1],
                "end_time": [2.9, 2.8],
            }
        )
        metrics = evaluate_events(truth, detections, duration_seconds=60)
        self.assertEqual(metrics["matched_event_count"], 1)
        self.assertEqual(metrics["duplicate_or_fragment_event_count"], 1)
        self.assertEqual(metrics["false_alarm_count"], 1)
        self.assertEqual(metrics["event_precision"], 0.5)
        self.assertEqual(metrics["event_recall"], 1.0)

    def test_merged_truth_is_missed(self) -> None:
        truth = pd.DataFrame(
            {
                "event_id": [1, 2],
                "start_time": [1.0, 2.0],
                "end_time": [1.8, 2.8],
            }
        )
        detections = pd.DataFrame(
            {"event_id": [1], "start_time": [1.0], "end_time": [2.8]}
        )
        metrics = evaluate_events(truth, detections, duration_seconds=10)
        self.assertEqual(metrics["matched_event_count"], 1)
        self.assertEqual(metrics["missed_event_count"], 1)
        self.assertEqual(metrics["merged_event_count"], 1)

    def test_no_horn_reports_false_alarms_per_minute(self) -> None:
        truth = pd.DataFrame(columns=["event_id", "start_time", "end_time"])
        detections = pd.DataFrame(
            {"event_id": [1, 2], "start_time": [1.0, 10.0], "end_time": [1.5, 10.5]}
        )
        metrics = evaluate_events(truth, detections, duration_seconds=30)
        self.assertEqual(metrics["false_alarm_count"], 2)
        self.assertEqual(metrics["false_alarms_per_minute"], 4.0)


class PostprocessTests(unittest.TestCase):
    def test_single_window_event_is_not_zero_duration(self) -> None:
        scores = pd.DataFrame(
            {
                "start_time": [0.0, 0.25],
                "end_time": [0.5, 0.75],
                "probability": [0.9, 0.1],
            }
        )
        events = events_from_window_scores(scores, 0.5, 0.5, 0.25, merge_gap=0.4)
        self.assertEqual(len(events), 1)
        self.assertGreater(events.iloc[0]["duration"], 0.0)
        self.assertGreaterEqual(events.iloc[0]["duration"], 0.25)

    def test_merge_gap_splits_or_joins(self) -> None:
        scores = pd.DataFrame(
            {
                "start_time": [0.0, 0.5, 1.5],
                "end_time": [0.5, 1.0, 2.0],
                "probability": [0.9, 0.9, 0.9],
            }
        )
        joined = events_from_window_scores(scores, 0.5, 0.5, 0.25, merge_gap=0.5)
        split = events_from_window_scores(scores, 0.5, 0.5, 0.25, merge_gap=0.0)
        self.assertEqual(len(joined), 1)
        self.assertEqual(len(split), 2)


class EnergyGateTests(unittest.TestCase):
    def test_quiet_tail_windows_are_removed(self) -> None:
        mask, info = energy_gate_mask([0.2, 0.2, 0.005, 0.005, 0.2])
        self.assertEqual(
            mask.tolist(),
            [True, True, False, False, True],
        )
        self.assertAlmostEqual(info["noise_floor_rms"], 0.005, places=6)
        self.assertAlmostEqual(info["gate_rms"], 0.0125, places=6)
        self.assertFalse(info["capped"])

    def test_all_horn_short_recording_is_not_emptied(self) -> None:
        mask, info = energy_gate_mask([0.2, 0.2, 0.2, 0.2])
        self.assertTrue(bool(mask.all()))
        self.assertTrue(info["capped"])

    def test_quiet_recording_without_silence_keeps_windows(self) -> None:
        mask, _ = energy_gate_mask([0.002, 0.002, 0.002])
        self.assertTrue(bool(mask.all()))

    def test_filter_quiet_windows_keeps_table_shape(self) -> None:
        scores = pd.DataFrame(
            {
                "start_time": [0.0, 0.25, 0.50],
                "end_time": [0.5, 0.75, 1.0],
                "probability": [0.9, 0.95, 0.9],
                "rms": [0.2, 0.2, 0.004],
            }
        )
        filtered, info = filter_quiet_windows(scores)
        self.assertEqual(len(filtered), 2)
        self.assertIsNotNone(info)
        self.assertAlmostEqual(window_rms(np.ones(8) * 0.25), 0.25)


class StrongLabelTests(unittest.TestCase):
    def test_window_overlap_and_ignore(self) -> None:
        windows = pd.DataFrame(
            {
                "clip_id": [1, 1, 1, 2],
                "label": [1, 1, 1, 0],
                "fold": [1, 1, 1, 2],
                "start_time": [0.0, 0.25, 0.75, 0.0],
                "end_time": [0.5, 0.75, 1.25, 0.5],
            }
        )
        events = pd.DataFrame(
            {
                "clip_id": [1],
                "start_sec": [0.2],
                "end_sec": [0.9],
                "label": ["horn"],
            }
        )
        targets = window_labels(windows, events, {1})
        self.assertEqual(targets.loc[0, "strong_target"], 1.0)
        self.assertEqual(targets.loc[1, "strong_target"], 1.0)
        self.assertTrue(bool(targets.loc[2, "strong_ignore"]))
        self.assertEqual(targets.loc[3, "strong_source"], "weak")

    def test_import_audacity_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels_dir = root / "labels"
            labels_dir.mkdir()
            worklist = root / "worklist.csv"
            pd.DataFrame(
                [
                    {
                        "clip_id": 1,
                        "slice_file_name": "x-1-0-0.wav",
                        "source_id": "x",
                        "fold": 1,
                        "class": "car_horn",
                    },
                    {
                        "clip_id": 2,
                        "slice_file_name": "y-0-0-0.wav",
                        "source_id": "y",
                        "fold": 1,
                        "class": "siren",
                    },
                ]
            ).to_csv(worklist, index=False)
            (labels_dir / "1.txt").write_text("0.2\t1.0\thorn\n", encoding="utf-8")
            (labels_dir / "2.txt").write_text("", encoding="utf-8")
            events, clips = import_audacity_labels(
                worklist,
                labels_dir,
                root / "events.csv",
                root / "clips.csv",
                annotator="test",
            )
            self.assertEqual(len(events), 1)
            self.assertEqual(events.iloc[0]["label"], "horn")
            self.assertEqual(set(clips["status"]), {"complete"})


class ArtifactTests(unittest.TestCase):
    def test_estimator_fit_and_artifact_roundtrip(self) -> None:
        rng = np.random.default_rng(1)
        features = rng.normal(size=(200, feature_dimensions("mfcc"))).astype(np.float32)
        labels = (features[:, 0] + features[:, 1] > 0).astype(np.int64)
        estimator = make_estimator("logistic_regression")
        estimator.fit(features, labels)
        artifact = ModelArtifact(
            estimator=estimator,
            feature_mode="mfcc",
            threshold=0.6,
            metadata={"test": True},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            artifact.save(path)
            loaded = load_artifact(path)
            self.assertEqual(loaded.feature_mode, "mfcc")
            self.assertEqual(loaded.threshold, 0.6)
            probabilities = loaded.predict_proba(features)
            self.assertEqual(probabilities.shape, (200,))
            self.assertTrue(np.all(probabilities >= 0))
            self.assertTrue(np.all(probabilities <= 1))


if __name__ == "__main__":
    unittest.main()
