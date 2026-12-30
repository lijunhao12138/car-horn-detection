from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audio_features import (  # noqa: E402
    SAMPLE_RATE, analysis_windows, harmonic_strength, noise_features, temporal_delta,
)
from event_postprocess import adjust_confidence, events_from_window_scores  # noqa: E402
from train_noise import training_mask  # noqa: E402


class NoiseFeatureTests(unittest.TestCase):
    def test_delta_follows_time_within_each_coefficient(self):
        frames = np.array([[1., 7., 11.], [3., 7., 10.], [5., 7., 9.]])
        np.testing.assert_allclose(temporal_delta(frames), [[2., 0., -1.]] * 3)
        np.testing.assert_array_equal(temporal_delta(frames[:1]), np.zeros((1, 3)))

    def test_short_clip_reflects_but_preserves_original_end_time(self):
        self.assertEqual(list(analysis_windows(np.array([]), 16)), [])
        [(start, end, samples)] = analysis_windows(np.array([1, 2, 3]), 16)
        self.assertEqual((start, end), (0, 3 / 16))
        np.testing.assert_array_equal(samples, [1, 2, 3, 2, 1, 2, 3, 2])

    def test_incomplete_tail_never_adds_a_window_even_one_sample_short(self):
        for size, count in ((8, 1), (11, 1), (12, 2)):
            with self.subTest(size=size):
                windows = list(analysis_windows(np.arange(size), 16))
                self.assertEqual(len(windows), count)
                self.assertEqual(windows[-1][1], .5 + .25 * (count - 1))

    def test_harmonic_pair_is_stronger_than_one_tone_or_broadband_noise(self):
        t = np.arange(SAMPLE_RATE // 2) / SAMPLE_RATE
        tone = np.sin(2 * np.pi * 400 * t)
        pair = tone + np.sin(2 * np.pi * 800 * t)
        noise = np.random.default_rng(42).normal(size=len(t))
        strength = harmonic_strength(pair, SAMPLE_RATE)
        self.assertGreater(strength, .4)
        self.assertAlmostEqual(strength, harmonic_strength(.01 * pair, SAMPLE_RATE))
        for other in (tone, noise, np.zeros_like(t)):
            self.assertLess(harmonic_strength(other, SAMPLE_RATE), .05)

    def test_silence_produces_finite_features_for_both_models(self):
        features, strength = noise_features(np.zeros(SAMPLE_RATE // 2), SAMPLE_RATE)
        self.assertEqual(strength, 0)
        for name, size in (("mfcc_delta_spectral", 60), ("logmel", 80)):
            self.assertEqual(features[name].shape, (size,))
            self.assertTrue(np.isfinite(features[name]).all())


class NoisePostprocessTests(unittest.TestCase):
    def test_only_active_neighbors_support_a_candidate(self):
        def center(probabilities, active):
            return adjust_confidence(probabilities, [.07] * 3, np.ones(3), active)[1]

        isolated = center([.1, .9, .1], [True] * 3)
        self.assertLess(isolated, center([.9, .9, .1], [True] * 3))
        self.assertAlmostEqual(isolated, center([.9, .9, .1], [False, True, True]))
        # A whole recording containing one window has no neighbors to check.
        self.assertAlmostEqual(adjust_confidence([.9], [.07], [1.], [True])[0], .9)

    def test_harmonics_and_level_rise_increase_confidence(self):
        def score(tone, level):
            return adjust_confidence([.5] * 3, [0., tone, 0.], [1., level, 1.], [True] * 3)[1]

        self.assertLess(score(0., 1.), score(.2, 1.))
        self.assertLess(score(0., 1.), score(0., 4.))
        self.assertEqual(adjust_confidence([], [], [], []).size, 0)
        self.assertTrue(np.isfinite(adjust_confidence([0., 1.], [0.] * 2, [0.] * 2, [False] * 2)).all())

    def test_weak_edges_only_extend_a_contiguous_run_with_a_strong_window(self):
        # A very weak window, or its removal by the energy gate, ends the run.
        starts = np.array([0., .25, .5, .75, 1., 1.25])
        scores = pd.DataFrame({
            "start_time": starts, "end_time": starts + .5,
            "probability": [.6, .9, .6, .1, .6, .6],
        })
        legacy = events_from_window_scores(scores, .8, .5, .25)
        self.assertEqual(legacy.start_time.tolist(), [.5])
        for frame in (scores, scores.drop(index=3)):
            with self.subTest(windows=len(frame)):
                extended = events_from_window_scores(frame, .8, .5, .25, extend_edges=True)
                self.assertEqual(extended.start_time.tolist(), [.25])
                self.assertEqual(extended.end_time.tolist(), [.75])
                self.assertEqual(extended.score.tolist(), [.9])
        scores.loc[1, "probability"] = .6
        self.assertTrue(events_from_window_scores(scores, .8, .5, .25, extend_edges=True).empty)

    def test_short_clip_event_does_not_include_reflection_padding(self):
        scores = pd.DataFrame({"start_time": [0.], "end_time": [.13], "probability": [.9]})
        event = events_from_window_scores(scores, .8, .5, .25, extend_edges=True).iloc[0]
        self.assertEqual((event.start_time, event.end_time, event.duration), (0., .13, .13))


class NoiseSplitTests(unittest.TestCase):
    def test_training_mask_holds_out_originals_and_mixtures_together(self):
        rows = pd.DataFrame([
            (1, "original", "pending"), (1, "mix", "weak"),
            (10, "original", "negative"), (10, "mix", "weak"),
            (1, "original", "excluded"), (1, "event", "pending"),
            (0, "extra", "negative"), (0, "background", "weak"),
            (0, "original", "pending"), (0, "background", "excluded"),
        ], columns=["fold", "kind", "review"])
        for held_out, expected in (([10], [0, 1, 7]), ([1], [2, 3, 7]), ([1, 10], [7])):
            with self.subTest(held_out=held_out):
                selected = np.flatnonzero(training_mask(rows, held_out))
                np.testing.assert_array_equal(selected, expected)


if __name__ == "__main__":
    unittest.main()
