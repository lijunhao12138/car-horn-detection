from __future__ import annotations

import argparse
import csv
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = ROOT / "frontend" / "dist"
AUDIO_PATH = ROOT / "outputs" / "continuous_test_fold10.wav"
EVENTS_PATH = ROOT / "outputs" / "continuous_test_fold10_detections_0p5s.csv"


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIST), **kwargs)

    def do_GET(self) -> None:
        route = urlsplit(self.path).path
        if route == "/api/health":
            self.send_json({"ok": True, "service": "horn-detection-demo"})
        elif route == "/api/events":
            self.send_events()
        elif route == "/api/audio":
            self.send_audio()
        else:
            super().do_GET()

    def do_HEAD(self) -> None:
        if urlsplit(self.path).path == "/api/audio":
            self.send_audio(head_only=True)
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
        if not EVENTS_PATH.is_file():
            self.send_json({"error": f"检测结果不存在：{EVENTS_PATH}"}, status=404)
            return
        with EVENTS_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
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

    def send_audio(self, head_only: bool = False) -> None:
        if not AUDIO_PATH.is_file():
            self.send_json({"error": f"测试录音不存在：{AUDIO_PATH}"}, status=404)
            return

        file_size = AUDIO_PATH.stat().st_size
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
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(content_length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        if not head_only:
            with AUDIO_PATH.open("rb") as handle:
                handle.seek(start)
                remaining = content_length
                while remaining:
                    chunk = handle.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="汽车鸣笛检测 Vue 演示本地服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if not EVENTS_PATH.is_file():
        raise FileNotFoundError(f"先生成检测结果：{EVENTS_PATH}")
    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(f"先生成连续测试录音：{AUDIO_PATH}")

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"本地 API 服务已启动：http://{args.host}:{args.port}/api/health")
    print(f"录音：{AUDIO_PATH}")
    print(f"检测清单：{EVENTS_PATH}")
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
