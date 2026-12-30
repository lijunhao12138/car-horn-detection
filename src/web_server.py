from __future__ import annotations

import argparse
import csv
import json
import math
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import numpy as np

from audio_features import FEATURE_MODES, SAMPLE_RATE, extract_features, sliding_windows
from event_postprocess import (
    ENERGY_ABSOLUTE_FLOOR,
    ENERGY_FLOOR_MULTIPLIER,
    ENERGY_FLOOR_QUANTILE,
    ENERGY_GATE_MAX_FRACTION_OF_PEAK,
    energy_gate_mask,
    event_boundaries,
    window_rms,
)
from model_artifacts import load_artifact
from wav_io import read_wav_for_model


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = ROOT / "frontend" / "dist"
AUDIO_PATH = ROOT / "outputs" / "final_demo_fold10.wav"
FINAL_EVENTS_PATH = ROOT / "outputs" / "final_demo_fold10_detections.csv"
LEGACY_EVENTS_PATH = ROOT / "outputs" / "continuous_test_fold10_detections_0p5s.csv"
FINAL_MODEL_PATH = ROOT / "outputs" / "final_model.joblib"
LOGMEL_MODEL_PATH = ROOT / "outputs" / "final_model_logmel.joblib"
LEGACY_MODEL_PATH = ROOT / "outputs" / "urbansound8k_fold10_model_0p5s.joblib"
FINAL_REPORT_PATH = ROOT / "outputs" / "fair_experiment_report.json"
FINAL_DEMO_EVALUATION_PATH = ROOT / "outputs" / "final_demo_evaluation.json"
UPLOAD_DIR = ROOT / "outputs" / "uploaded_audio"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
UPLOADS: dict[str, Path] = {}
DATA_HOME = ROOT / "data" / "urbansound8k_selected"
EXTERNAL_HORN_PATH = ROOT / "data" / "external_audio" / "Car_Horn.wav"
EXTERNAL_SIREN_PATH = ROOT / "data" / "external_audio" / "American_police_siren_i.mp3"
CLASS_NAMES = {
    "car_horn": "汽车鸣笛",
    "engine_idling": "发动机怠速",
    "siren": "警笛",
    "air_conditioner": "空调",
}
MODEL = None
MODEL_PATH_USED: Path | None = None
MODELS: dict[str, object] = {}
MODEL_INFO: list[dict] = []
DEFAULT_MODEL_ID: str | None = None
LIBRARY: dict[str, dict] = {}


def current_events_path() -> Path:
    return FINAL_EVENTS_PATH if FINAL_EVENTS_PATH.is_file() else LEGACY_EVENTS_PATH


def model_info(model_id: str, artifact, model_path: Path) -> dict:
    metadata = getattr(artifact, "metadata", {}) or {}
    feature_mode = artifact.feature_mode
    return {
        "id": model_id,
        "name": metadata.get("display_name") or feature_mode,
        "role": metadata.get("role", "primary" if model_id == DEFAULT_MODEL_ID else "comparison"),
        "description": metadata.get("description", ""),
        "feature_mode": feature_mode,
        "feature_name": FEATURE_MODES.get(feature_mode, {}).get("name", feature_mode),
        "dimensions": artifact.dimensions,
        "threshold": artifact.threshold,
        "merge_gap": artifact.merge_gap,
        "window_seconds": artifact.window_seconds,
        "hop_seconds": artifact.hop_seconds,
        "model_path": str(model_path),
    }


def load_model() -> None:
    global MODEL, MODEL_PATH_USED, MODELS, MODEL_INFO, DEFAULT_MODEL_ID
    MODELS = {}
    MODEL_INFO = []
    DEFAULT_MODEL_ID = None
    for model_id, model_path in (
        ("mfcc", FINAL_MODEL_PATH),
        ("logmel", LOGMEL_MODEL_PATH),
    ):
        if not model_path.is_file():
            continue
        artifact = load_artifact(model_path)
        if DEFAULT_MODEL_ID is None:
            DEFAULT_MODEL_ID = model_id
        MODELS[model_id] = artifact
        MODEL_INFO.append(model_info(model_id, artifact, model_path))
    if not MODELS and LEGACY_MODEL_PATH.is_file():
        artifact = load_artifact(LEGACY_MODEL_PATH)
        DEFAULT_MODEL_ID = "legacy"
        MODELS["legacy"] = artifact
        MODEL_INFO.append(model_info("legacy", artifact, LEGACY_MODEL_PATH))
    if not MODELS or DEFAULT_MODEL_ID is None:
        raise FileNotFoundError(
            f"缺少检测模型：{FINAL_MODEL_PATH}。"
            "请先运行 src/finalize_logmel.py 生成最终模型。"
        )
    MODEL = MODELS[DEFAULT_MODEL_ID]
    MODEL_PATH_USED = Path(
        next(item["model_path"] for item in MODEL_INFO if item["id"] == DEFAULT_MODEL_ID)
    )


def resolve_model(model_id: str | None) -> tuple[str, object]:
    selected_id = model_id or DEFAULT_MODEL_ID or ""
    if selected_id not in MODELS:
        raise ValueError(f"未知的演示模型：{selected_id}")
    return selected_id, MODELS[selected_id]


def load_library() -> None:
    LIBRARY["demo:fold10"] = {
        "id": "demo:fold10",
        "name": "最终 Fold10 验收录音",
        "class": "demo",
        "class_name": "合成演示录音",
        "fold": 10,
        "audio_url": "/api/audio",
    }
    if EXTERNAL_HORN_PATH.is_file():
        LIBRARY["external:car_horn"] = {
            "id": "external:car_horn",
            "name": EXTERNAL_HORN_PATH.name,
            "class": "car_horn",
            "class_name": "汽车鸣笛",
            "fold": -1,
            "source_label": "外部 CC0 样本",
            "audio_url": "/api/audio?recording=external%3Acar_horn",
        }
    if EXTERNAL_SIREN_PATH.is_file():
        LIBRARY["external:siren"] = {
            "id": "external:siren",
            "name": EXTERNAL_SIREN_PATH.name,
            "class": "siren",
            "class_name": "警笛",
            "fold": -1,
            "source_label": "外部公有领域样本",
            "audio_url": "/api/audio?recording=external%3Asiren",
        }
    metadata_path = DATA_HOME / "metadata" / "UrbanSound8K.csv"
    if not metadata_path.is_file():
        return
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            class_name = row.get("class", "")
            if class_name not in CLASS_NAMES:
                continue
            fold = int(row["fold"])
            filename = row["slice_file_name"]
            path = DATA_HOME / "audio" / f"fold{fold}" / filename
            if not path.is_file():
                continue
            recording_id = f"fold{fold}/{filename}"
            LIBRARY[recording_id] = {
                "id": recording_id,
                "name": filename,
                "class": class_name,
                "class_name": CLASS_NAMES[class_name],
                "fold": fold,
                "audio_url": f"/api/audio?recording={quote(recording_id, safe='')}",
            }


def resolve_recording(recording_id: str) -> Path | None:
    if recording_id == "demo:fold10":
        return AUDIO_PATH
    if recording_id == "external:car_horn":
        return EXTERNAL_HORN_PATH if EXTERNAL_HORN_PATH.is_file() else None
    if recording_id == "external:siren":
        return EXTERNAL_SIREN_PATH if EXTERNAL_SIREN_PATH.is_file() else None
    item = LIBRARY.get(recording_id)
    if item is None:
        return None
    return DATA_HOME / "audio" / f"fold{item['fold']}" / item["name"]


def event_result(
    event_id: int,
    event: dict,
    window_seconds: float,
    hop_seconds: float,
) -> dict:
    start, end = event_boundaries(
        event["start_time"],
        event["end_time"],
        window_seconds,
        hop_seconds,
    )
    return {
        "event_id": event_id,
        "start_time": start,
        "end_time": end,
        "duration": round(max(0.0, end - start), 3),
        "score": round(event["score"], 4),
    }


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIST), **kwargs)

    def do_GET(self) -> None:
        route = urlsplit(self.path).path
        if route == "/api/health":
            self.send_json(
                {
                    "ok": True,
                    "service": "horn-detection-demo",
                    "upload_enabled": MODEL is not None,
                    "models": list(MODELS.keys()),
                }
            )
        elif route == "/api/events":
            self.send_events()
        elif route == "/api/library":
            self.send_library(urlsplit(self.path).query)
        elif route == "/api/audio":
            self.send_audio(urlsplit(self.path).query)
        elif route == "/api/metrics":
            self.send_metrics()
        elif route == "/api/model-comparison":
            self.send_model_comparison()
        elif route == "/api/config":
            self.send_config()
        elif route == "/api/experiment-report":
            self.send_experiment_report()
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/analyze":
            self.send_json({"error": "不支持的请求地址"}, status=404)
            return
        self.analyze_upload()

    def do_HEAD(self) -> None:
        if urlsplit(self.path).path == "/api/audio":
            self.send_audio(urlsplit(self.path).query, head_only=True)
        else:
            super().do_HEAD()

    def send_json(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_events(self) -> None:
        events_path = current_events_path()
        if not events_path.is_file():
            self.send_json({"error": f"检测结果不存在：{events_path}"}, status=404)
            return
        with events_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = []
            for row in csv.DictReader(handle):
                rows.append(
                    {
                        "event_id": int(row["event_id"]),
                        "start_time": float(row["start_time"]),
                        "end_time": float(row["end_time"]),
                        "duration": float(row["duration"]),
                        "score": float(row["score"]),
                    }
                )
        self.send_json(rows)

    def send_metrics(self) -> None:
        metrics_path = ROOT / "outputs" / "urbansound8k_cv_metrics_0p5s.csv"
        if not metrics_path.is_file():
            self.send_json({"error": "10 折实验结果文件不存在"}, status=404)
            return
        with metrics_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [
                {
                    "fold": row["fold"],
                    "precision": float(row["horn_precision"]),
                    "recall": float(row["horn_recall"]),
                }
                for row in csv.DictReader(handle)
                if row["fold"] != "overall"
            ]
        self.send_json(rows)

    def send_model_comparison(self) -> None:
        report_path = ROOT / "outputs" / "urbansound8k_classifier_comparison_cv.json"
        if not report_path.is_file():
            self.send_json({"error": "分类器对照结果文件不存在"}, status=404)
            return
        report = json.loads(report_path.read_text(encoding="utf-8"))
        display_names = {
            "logistic_regression": "逻辑回归（当前演示）",
            "extra_trees": "ExtraTrees（极端随机树）",
            "hist_gradient_boosting": "直方图梯度提升树",
        }
        events_by_model = {
            row["model"]: row
            for row in report.get("fold10_controlled_event_test", [])
        }
        rows = []
        for model_name, metrics in report.get("overall", {}).items():
            event_report = events_by_model.get(model_name, {})
            rows.append(
                {
                    "model": model_name,
                    "name": display_names.get(model_name, model_name),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "matched_events": event_report.get("matched_event_count", 0),
                    "truth_events": event_report.get("truth_event_count", 0),
                    "detected_events": event_report.get("detected_event_count", 0),
                }
            )
        self.send_json(rows)

    def send_config(self) -> None:
        if MODEL is None:
            self.send_json({"error": "检测模型尚未加载"}, status=503)
            return
        self.send_json(
            {
                "model_id": DEFAULT_MODEL_ID,
                "default_model_id": DEFAULT_MODEL_ID,
                "threshold": MODEL.threshold,
                "merge_gap": MODEL.merge_gap,
                "window_seconds": MODEL.window_seconds,
                "hop_seconds": MODEL.hop_seconds,
                "feature_mode": MODEL.feature_mode,
                "models": MODEL_INFO,
                "energy_gate": {
                    "enabled": True,
                    "noise_floor_quantile": ENERGY_FLOOR_QUANTILE,
                    "noise_floor_multiplier": ENERGY_FLOOR_MULTIPLIER,
                    "margin_db": round(20 * math.log10(ENERGY_FLOOR_MULTIPLIER), 2),
                    "absolute_floor_rms": ENERGY_ABSOLUTE_FLOOR,
                    "max_fraction_of_peak_window_rms": ENERGY_GATE_MAX_FRACTION_OF_PEAK,
                    "summary": (
                        "每个 0.5 秒窗先按当前录音底噪过滤：窗口 RMS 需达到底噪的 2.5 倍"
                        "（约 8 dB）且不低于 0.0001，再按概率门槛判断。"
                    ),
                },
                "model_path": str(MODEL_PATH_USED or ""),
                "metadata": MODEL.metadata,
                "demo_evaluation_available": FINAL_DEMO_EVALUATION_PATH.is_file(),
            }
        )

    def send_experiment_report(self) -> None:
        if not FINAL_REPORT_PATH.is_file():
            self.send_json({"error": "公平实验结果文件不存在，请先运行实验脚本"}, status=404)
            return
        self.send_json(
            json.loads(FINAL_REPORT_PATH.read_text(encoding="utf-8"))
        )

    def send_audio(self, query: str = "", head_only: bool = False) -> None:
        query_values = parse_qs(query)
        session_id = query_values.get("session", [""])[0]
        if session_id:
            audio_path = UPLOADS.get(session_id)
        else:
            recording_id = query_values.get("recording", [""])[0]
            audio_path = resolve_recording(recording_id) if recording_id else AUDIO_PATH
        if audio_path is None or not audio_path.is_file():
            self.send_json({"error": "录音不存在或上传会话已失效"}, status=404)
            return

        file_size = audio_path.stat().st_size
        start, end = 0, file_size - 1
        range_header = self.headers.get("Range")
        status = 200
        if range_header:
            try:
                unit, byte_range = range_header.split("=", 1)
                if unit.strip().lower() != "bytes" or "," in byte_range:
                    raise ValueError("unsupported range")
                first, last = byte_range.split("-", 1)
                if first:
                    start = int(first)
                    end = int(last) if last else file_size - 1
                else:
                    suffix_length = int(last)
                    start = max(0, file_size - suffix_length)
                if start < 0 or end < start or start >= file_size:
                    raise ValueError("range out of bounds")
                end = min(end, file_size - 1)
                status = 206
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                return

        content_length = end - start + 1
        self.send_response(status)
        content_type = {
            ".mp3": "audio/mpeg",
            ".ogg": "audio/ogg",
        }.get(audio_path.suffix.lower(), "audio/wav")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(content_length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        if not head_only:
            with audio_path.open("rb") as handle:
                handle.seek(start)
                remaining = content_length
                while remaining:
                    chunk = handle.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    def analyze_upload(self) -> None:
        if MODEL is None:
            self.send_json(
                {"error": "检测模型尚未加载，请先生成最终模型。"},
                status=503,
            )
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json({"error": "上传文件长度无效"}, status=400)
            return
        if content_length <= 0:
            self.send_json({"error": "请选择 WAV 或 MP3 音频文件"}, status=400)
            return
        if content_length > MAX_UPLOAD_BYTES:
            self.send_json({"error": "文件超过 100 MB，请选择较短的录音"}, status=413)
            return

        try:
            content_type = self.headers.get("Content-Type", "")
            query = parse_qs(urlsplit(self.path).query)
            request_data = None
            if content_type.startswith("application/json"):
                request_data = json.loads(self.rfile.read(content_length))

            model_id = query.get("model_id", [None])[0]
            if request_data is not None and request_data.get("model_id") is not None:
                model_id = request_data.get("model_id")
            if model_id is None:
                model_id = DEFAULT_MODEL_ID
            if model_id not in MODELS:
                self.send_json({"error": f"未知的演示模型：{model_id}"}, status=400)
                return
            artifact = MODELS[model_id]

            raw_merge_gap = query.get("merge_gap", [None])[0]
            raw_threshold = query.get("threshold", [None])[0]
            if request_data is not None:
                raw_merge_gap = request_data.get("merge_gap", raw_merge_gap)
                raw_threshold = request_data.get("threshold", raw_threshold)
            try:
                merge_gap = (
                    float(raw_merge_gap)
                    if raw_merge_gap is not None and raw_merge_gap != ""
                    else float(artifact.merge_gap)
                )
            except (TypeError, ValueError):
                self.send_json({"error": "最小合并间隔必须是数字"}, status=400)
                return
            if not 0 <= merge_gap <= 3:
                self.send_json({"error": "最小合并间隔必须在 0 到 3 秒之间"}, status=400)
                return
            try:
                threshold = (
                    float(raw_threshold)
                    if raw_threshold is not None and raw_threshold != ""
                    else float(artifact.threshold)
                )
            except (TypeError, ValueError):
                self.send_json({"error": "鸣笛判断门槛必须是数字"}, status=400)
                return
            if not 0.01 <= threshold <= 0.99:
                self.send_json(
                    {"error": "鸣笛判断门槛必须在 0.01 到 0.99 之间"}, status=400
                )
                return
            audio_name = "自选 WAV 音频"
            if request_data is not None:
                recording_id = str(request_data.get("recording_id", ""))
                audio_path = resolve_recording(recording_id)
                item = LIBRARY.get(recording_id)
                if audio_path is None or item is None or not audio_path.is_file():
                    self.send_json({"error": "录音库中找不到这段音频"}, status=404)
                    return
                audio_name = item["name"]
                audio_url = item["audio_url"]
            else:
                payload = self.rfile.read(content_length)
                audio_name = unquote(self.headers.get("X-Filename", ""))
                extension = Path(audio_name).suffix.lower()
                if extension not in {".wav", ".mp3"}:
                    self.send_json(
                        {"error": "目前支持 WAV 和 MP3 格式，请选择 .wav 或 .mp3 音频。"},
                        status=415,
                    )
                    return
                session_id = uuid.uuid4().hex
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                audio_path = UPLOAD_DIR / f"{session_id}{extension}"
                audio_path.write_bytes(payload)
                UPLOADS[session_id] = audio_path
                audio_url = f"/api/audio?session={session_id}"
                if not audio_name:
                    audio_name = f"自选音频{extension}"

            self.stream_analysis(
                audio_path,
                audio_name,
                audio_url,
                merge_gap,
                threshold,
                artifact=artifact,
                model_id=model_id,
            )
        except Exception as exc:
            if self.wfile.closed:
                return
            self.send_json({"error": f"无法读取这段音频，请确认文件是有效的 WAV。详细信息：{exc}"}, status=400)

    def send_library(self, query: str) -> None:
        params = parse_qs(query)
        search = params.get("q", [""])[0].strip().casefold()
        class_filter = params.get("class", ["all"])[0]
        fold_filter = params.get("fold", ["all"])[0]
        try:
            limit = min(100, max(1, int(params.get("limit", ["30"])[0])))
            offset = max(0, int(params.get("offset", ["0"])[0]))
        except ValueError:
            self.send_json({"error": "录音库分页参数无效"}, status=400)
            return

        items = list(LIBRARY.values())
        if class_filter != "all":
            items = [item for item in items if item["class"] == class_filter]
        if fold_filter != "all":
            items = [item for item in items if str(item["fold"]) == fold_filter]
        if search:
            items = [
                item
                for item in items
                if search in item["name"].casefold()
                or search in item["class_name"].casefold()
            ]
        class_priority = {
            "demo": 0,
            "car_horn": 1,
            "siren": 2,
            "engine_idling": 3,
            "air_conditioner": 4,
        }
        items.sort(
            key=lambda item: (
                class_priority.get(item["class"], 99),
                item["fold"],
                item["name"],
            )
        )
        total = len(items)
        self.send_json(
            {
                "items": items[offset : offset + limit],
                "total": total,
                "classes": [
                    {"id": key, "name": value}
                    for key, value in CLASS_NAMES.items()
                ],
                "limit": limit,
                "offset": offset,
            }
        )

    def stream_analysis(
        self,
        audio_path: Path,
        audio_name: str,
        audio_url: str,
        merge_gap: float | None = None,
        threshold: float | None = None,
        *,
        artifact=None,
        model_id: str | None = None,
    ) -> None:
        artifact = MODEL if artifact is None else artifact
        model_id = model_id or artifact.metadata.get("id", "")
        audio_data, sample_rate = read_wav_for_model(audio_path, SAMPLE_RATE)
        window_seconds = artifact.window_seconds
        hop_seconds = artifact.hop_seconds
        merge_gap = artifact.merge_gap if merge_gap is None else merge_gap
        threshold = artifact.threshold if threshold is None else threshold
        windows = list(
            sliding_windows(
                audio_data,
                sample_rate,
                window_seconds=window_seconds,
                hop_seconds=hop_seconds,
            )
        )
        # A zero-padded final fragment can look unlike a real recording window
        # and trigger a spurious event, so only classify complete windows.
        windows = [
            item
            for item in windows
            if item[1] - item[0] >= window_seconds - 1 / sample_rate
        ]
        energy_mask, energy_info = energy_gate_mask(
            [window_rms(window) for _, _, window in windows]
        )
        duration = len(audio_data) / sample_rate
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(payload: dict) -> None:
            self.wfile.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        emit(
            {
                "type": "start",
                "name": audio_name,
                "audio_url": audio_url,
                "duration": duration,
                "window_count": len(windows),
                "threshold": threshold,
                "model_id": model_id,
                "model_name": artifact.metadata.get("display_name", artifact.feature_mode),
                "feature_mode": artifact.feature_mode,
                "energy_gate": energy_info,
            }
        )
        active_event = None
        event_id = 0
        visual_pause_budget = min(2.0, max(0.0, duration * 0.06))
        visual_pause_used = 0.0
        for index, ((start, end, window), passes_energy) in enumerate(
            zip(windows, energy_mask), start=1
        ):
            probability = float(
                artifact.predict_proba(
                    extract_features(
                        window, sample_rate, artifact.feature_mode
                    )[None, :]
                )[0]
            )
            if probability >= threshold and bool(passes_energy):
                if (
                    active_event is None
                    or start - active_event["last_positive_start"] > window_seconds + merge_gap
                ):
                    if active_event is not None:
                        event_id += 1
                        emit(
                            {
                                "type": "event",
                                "event": event_result(
                                    event_id,
                                    active_event,
                                    window_seconds,
                                    hop_seconds,
                                ),
                            }
                        )
                    active_event = {
                        "start_time": start,
                        "end_time": end,
                        "last_positive_start": start,
                        "score": probability,
                    }
                else:
                    active_event["end_time"] = end
                    active_event["last_positive_start"] = start
                    active_event["score"] = max(active_event["score"], probability)
            if index % 2 == 0 or index == len(windows):
                emit(
                    {
                        "type": "progress",
                        "current_time": end,
                        "progress": index / max(1, len(windows)),
                    }
                )
                # Give the interface a moment to render streamed progress updates.
                pause = min(0.04, visual_pause_budget - visual_pause_used)
                if pause > 0:
                    time.sleep(pause)
                    visual_pause_used += pause
        if active_event is not None:
            event_id += 1
            emit(
                {
                    "type": "event",
                    "event": event_result(
                        event_id,
                        active_event,
                        window_seconds,
                        hop_seconds,
                    ),
                }
            )
        emit({"type": "complete", "event_count": event_id})

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="汽车鸣笛检测 Vue 演示本地服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    events_path = current_events_path()
    if not events_path.is_file():
        raise FileNotFoundError(f"先生成检测结果：{events_path}")
    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(f"先生成连续测试录音：{AUDIO_PATH}")
    load_model()
    load_library()

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"本地 API 服务已启动：http://{args.host}:{args.port}/api/health")
    print(f"录音：{AUDIO_PATH}")
    print(f"检测清单：{current_events_path()}")
    print(f"模型：{MODEL_PATH_USED}")
    for item in MODEL_INFO:
        print(
            f"  - [{item['id']}] {item['name']}（{item['feature_name']}，"
            f"门槛 {item['threshold']:.2f}，合并间隔 {item['merge_gap']:.2f}s）"
        )
    if FRONTEND_DIST.is_dir():
        print(f"已构建的网页：http://{args.host}:{args.port}")
    else:
        print("未找到 frontend/dist；开发模式请另开终端运行 npm run dev -- --host 127.0.0.1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
