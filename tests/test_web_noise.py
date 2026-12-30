from __future__ import annotations

import json
import sys
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.parse import urlencode

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import web_server as web  # noqa: E402
from event_postprocess import detect_events  # noqa: E402
from wav_io import read_wav_for_model, write_wav  # noqa: E402


class WebDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        for path in (web.AUDIO_PATH, web.FINAL_MODEL_PATH, web.LOGMEL_MODEL_PATH):
            if not path.is_file():
                raise unittest.SkipTest(f"Integration fixture missing: {path.name}")

        cls.temp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.enterClassContext(patch.multiple(
            web, UPLOAD_DIR=cls.temp / "uploads", UPLOADS={}, LIBRARY={}, NOISE_FILES={},
            DATA_HOME=cls.temp, MODEL=None, MODEL_PATH_USED=None, DEFAULT_MODEL_ID=None,
            MODELS={}, MODEL_INFO=[],
        ))
        cls.enterClassContext(patch.object(web.DemoHandler, "log_message"))
        web.load_model()
        web.load_library()
        cls.demo, cls.rate = read_wav_for_model(web.AUDIO_PATH)

        server = cls.enterClassContext(ThreadingHTTPServer(("127.0.0.1", 0), web.DemoHandler))
        cls.address = server.server_address
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def request(self, path, body=None, headers=None):
        conn = HTTPConnection(*self.address, timeout=10)
        try:
            conn.request("POST" if body else "GET", path, body, headers or {})
            with conn.getresponse() as response:
                self.assertEqual(response.status, 200)
                if body:
                    self.assertEqual(response.headers.get_content_type(), "application/x-ndjson")
                    return [json.loads(line) for line in response]
                return json.load(response)
        finally:
            conn.close()

    def assert_matches_offline(self, rows, path, model_id, **options):
        artifact = web.MODELS[model_id]
        audio, rate = read_wav_for_model(path)
        scores, expected = detect_events(audio, rate, artifact, **options)
        start = rows[0]
        self.assertEqual(start["type"], "start")
        self.assertEqual(start["model_id"], model_id)
        self.assertEqual(start["threshold"], options.get("threshold", artifact.threshold))
        self.assertEqual(start["window_count"], len(scores))
        self.assertAlmostEqual(start["duration"], len(audio) / rate)
        if len(scores):
            progress = [row["progress"] for row in rows if row["type"] == "progress"]
            self.assertTrue(progress)
            self.assertEqual(progress, sorted(progress))
            self.assertEqual(progress[-1], 1.0)
        events = [row["event"] for row in rows if row["type"] == "event"]
        self.assertEqual(rows[-1]["type"], "complete")
        self.assertEqual(rows[-1]["event_count"], len(events))
        self.assertEqual(len(events), len(expected))
        for actual, reference in zip(events, expected.to_dict("records")):
            self.assertEqual(actual["event_id"], reference["event_id"])
            self.assertGreaterEqual(actual["start_time"], 0)
            self.assertLess(actual["start_time"], actual["end_time"])
            self.assertLessEqual(actual["end_time"], start["duration"] + 0.0005)
            for key in ("start_time", "end_time", "duration", "score"):
                self.assertAlmostEqual(actual[key], reference[key], delta=0.0001)
        return events

    def test_only_course_models_and_mfcc_default(self):
        health = self.request("/api/health")
        self.assertTrue(health["ok"])
        self.assertCountEqual(health["models"], ["mfcc", "logmel"])
        config = self.request("/api/config")
        self.assertEqual(config["default_model_id"], "mfcc")
        self.assertCountEqual([m["id"] for m in config["models"]], health["models"])

    def test_library_demo_with_default_and_alternate_model(self):
        for model_id in ("mfcc", "logmel"):
            with self.subTest(model=model_id):
                payload = {"recording_id": "demo:fold10"}
                if model_id != "mfcc":
                    payload["model_id"] = model_id
                rows = self.request("/api/analyze", json.dumps(payload).encode(),
                                    {"Content-Type": "application/json"})
                events = self.assert_matches_offline(rows, web.AUDIO_PATH, model_id)
                self.assertEqual(len(events), 3, "The demo contains one long and two short horns")

    def test_challenge_library_and_report(self):
        if not web.NOISE_REPORT_PATH.is_file() or not web.NOISE_FILES:
            self.skipTest("Local noise evaluation assets missing")
        report = self.request("/api/noise-report")
        self.assertEqual([m["id"] for m in report["models"]], ["mfcc", "logmel"])
        library = self.request("/api/library?class=noise")
        self.assertEqual(library["total"], 106)
        self.assertIsNone(web.resolve_recording("noise:missing.wav"))
        for m in report["models"]:
            self.assertEqual(m["after"]["extra"]["count"], library["total"])
            self.assertEqual(len(m["folds"]), 10)
            self.assertEqual(m["overall"]["negative_count"] + m["overall"]["positive_count"], 3358)
            self.assertEqual(m["training"]["threshold"], web.MODELS[m["id"]].threshold)
        rain = self.request("/api/library?" + urlencode({"class": "noise", "q": "雨声"}))
        self.assertEqual(rain["total"], 8)
        rid = rain["items"][0]["id"]
        rows = self.request("/api/analyze", json.dumps({"recording_id": rid}).encode(),
                            {"Content-Type": "application/json"})
        self.assertEqual(self.assert_matches_offline(rows, web.resolve_recording(rid), "mfcc"), [])

    def upload(self, samples, model_id, **options):
        path = self.temp / "clip.wav"
        write_wav(path, samples, self.rate)
        query = urlencode({"model_id": model_id, **options})
        rows = self.request("/api/analyze?" + query, path.read_bytes(),
                            {"Content-Type": "audio/wav", "X-Filename": path.name})
        return self.assert_matches_offline(rows, path, model_id, **options)

    def test_uploaded_horns_with_custom_threshold_and_merge_gap(self):
        # Repeat part of the first demo horn, with a quiet gap between copies.
        horn = self.demo[5 * self.rate:7 * self.rate]
        signal = np.concatenate((horn, np.zeros(self.rate), horn))
        split = self.upload(signal, "logmel", threshold=0.1, merge_gap=0.0)
        joined = self.upload(signal, "logmel", threshold=0.1, merge_gap=2.0)
        self.assertGreater(len(split), len(joined))
        self.assertEqual(len(joined), 1)

    def test_silent_uploads_around_window_boundary(self):
        window = round(web.MODELS["mfcc"].window_seconds * self.rate)
        for length in (window // 3, window, window + 23):
            with self.subTest(samples=length):
                self.assertEqual(self.upload(np.zeros(length), "mfcc"), [])

    def test_uploaded_mp3_is_decoded(self):
        path = web.EXTERNAL_SIREN_PATH
        if not path.is_file():
            self.skipTest(f"Integration fixture missing: {path.name}")
        rows = self.request(
            "/api/analyze?" + urlencode({"model_id": "mfcc"}),
            path.read_bytes(),
            {"Content-Type": "audio/mpeg", "X-Filename": path.name},
        )
        self.assert_matches_offline(rows, path, "mfcc")

    def test_upload_falls_back_when_primary_dir_is_unavailable(self):
        primary = self.temp / "primary_is_a_file"
        primary.write_text("not a directory", encoding="utf-8")
        fallback = self.temp / "fallback_uploads"
        with patch.multiple(web, UPLOAD_DIR=primary, FALLBACK_UPLOAD_DIR=fallback):
            self.assertEqual(self.upload(np.zeros(self.rate), "mfcc"), [])
        self.assertEqual(len(list(fallback.glob("*.wav"))), 1)

    def test_noise_and_quiet_tail_match_offline(self):
        white = np.random.default_rng(13).normal(0, 0.03, self.rate * 6)
        tail = self.demo[:10 * self.rate] * 1e-4
        for model_id in ("mfcc", "logmel"):
            with self.subTest(model=model_id, clip="white noise"):
                events = self.upload(white, model_id)
                if web.MODELS[model_id].metadata.get("noise_revision") == 1:
                    self.assertEqual(events, [])
            with self.subTest(model=model_id, clip="quiet tail"):
                self.assertEqual(self.upload(tail, model_id), [])


if __name__ == "__main__":
    unittest.main()
