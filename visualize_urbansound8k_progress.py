"""生成 UrbanSound8K 下载进度的实时可视化页面。

页面默认输出：outputs/urbansound8k_progress.html
数据默认输出：outputs/urbansound8k_progress.js

直接用浏览器打开 HTML 即可。页面每分钟重新加载一次数据文件，
不会修改下载进度，也不会重复下载数据。传入 --classes 和 --tag
可以只可视化某个类别子集，例如 car_horn、engine_idling、siren、
air_conditioner 四类。

用法：
    python visualize_urbansound8k_progress.py          # 生成一次快照
    python visualize_urbansound8k_progress.py --watch  # 持续刷新直到校验完成
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_HOME = ROOT / "data" / "urbansound8k"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"
EXPECTED_TOTAL_FILES = 8733
EXPECTED_AUDIO_FILES = 8732
EXPECTED_TOTAL_BYTES = 7_089_137_662
MIRROR_CSV_URL = (
    "https://hf-mirror.com/datasets/mteb/urbansound8K/resolve/main/UrbanSound8K.csv"
)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

CLASS_META = [
    (0, "air_conditioner", "空调声"),
    (1, "car_horn", "汽车鸣笛"),
    (2, "children_playing", "儿童玩耍"),
    (3, "dog_bark", "狗叫"),
    (4, "drilling", "钻孔"),
    (5, "engine_idling", "引擎怠速"),
    (6, "gun_shot", "枪声"),
    (7, "jackhammer", "电钻/风镐"),
    (8, "siren", "警笛"),
    (9, "street_music", "街头音乐"),
]
CLASS_BY_NAME = {key: (class_id, label) for class_id, key, label in CLASS_META}


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, PermissionError):
        return None


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(0.2)
    raise PermissionError(f"Could not replace {path}")


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_metadata_checksum(index_path: Path) -> str:
    index = read_json(index_path)
    if not index:
        raise RuntimeError(
            f"soundata index not found: {index_path}. Run download_urbansound8k.py first."
        )
    for _, (path, checksum) in index["metadata"].items():
        if Path(path).name == "UrbanSound8K.csv":
            return checksum
    raise RuntimeError("UrbanSound8K.csv is not present in the soundata index")


def ensure_metadata(data_home: Path, index_path: Path) -> Path:
    path = data_home / "metadata" / "UrbanSound8K.csv"
    expected = expected_metadata_checksum(index_path)
    if path.exists():
        try:
            if md5_file(path) == expected:
                return path
        except OSError:
            pass

    response = requests.get(MIRROR_CSV_URL, headers={"User-Agent": USER_AGENT}, timeout=120)
    response.raise_for_status()
    actual = hashlib.md5(response.content).hexdigest()
    if actual != expected:
        raise RuntimeError(
            f"UrbanSound8K.csv checksum mismatch: expected {expected}, got {actual}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.part")
    temporary.write_bytes(response.content)
    os.replace(temporary, path)
    return path


def load_metadata(metadata_path: Path):
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_filename = {row["slice_file_name"]: row for row in rows}
    class_totals = Counter(row["class"] for row in rows)
    fold_totals = Counter(int(row["fold"]) for row in rows)
    return by_filename, class_totals, fold_totals


def scan_audio(
    data_home: Path,
    by_filename: dict,
    allowed_classes: set[str] | None = None,
):
    class_downloaded = Counter()
    fold_downloaded = Counter()
    audio_count = 0
    audio_bytes = 0

    audio_root = data_home / "audio"
    if not audio_root.exists():
        return class_downloaded, fold_downloaded, 0, 0

    for fold_dir in sorted(audio_root.glob("fold*"), key=lambda p: int(p.name[4:])):
        try:
            fold_number = int(fold_dir.name[4:])
        except ValueError:
            continue
        try:
            entries = os.scandir(fold_dir)
        except OSError:
            continue
        with entries:
            for entry in entries:
                if not entry.name.lower().endswith(".wav"):
                    continue
                row = by_filename.get(entry.name)
                if row:
                    class_key = row["class"]
                else:
                    class_key = None
                    parts = entry.name.split("-")
                    if len(parts) >= 2 and parts[1].isdigit():
                        for key, (class_id, _) in CLASS_BY_NAME.items():
                            if class_id == int(parts[1]):
                                class_key = key
                                break
                if allowed_classes is not None and class_key not in allowed_classes:
                    continue
                try:
                    size = entry.stat().st_size
                except OSError:
                    continue
                audio_count += 1
                audio_bytes += size
                fold_downloaded[fold_number] += 1
                if class_key is not None:
                    class_downloaded[class_key] += 1
    return class_downloaded, fold_downloaded, audio_count, audio_bytes


def parse_iso(value: str | None):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def build_snapshot(
    data_home: Path,
    output_dir: Path,
    class_names: list[str] | None = None,
    tag: str = "",
    expected_bytes: int | None = None,
    title: str | None = None,
) -> dict:
    now = datetime.now(timezone.utc)
    index_path = data_home.parent / "urbansound8k_index_1.0.json"
    metadata_path = ensure_metadata(data_home, index_path)
    by_filename, class_totals, fold_totals = load_metadata(metadata_path)

    requested_classes = list(class_names or [])
    available_classes = {key for _, key, _ in CLASS_META}
    unknown_classes = sorted(set(requested_classes) - available_classes)
    if unknown_classes:
        raise ValueError(f"Unknown classes: {', '.join(unknown_classes)}")

    selected_classes = (
        [key for _, key, _ in CLASS_META if key in requested_classes]
        if requested_classes
        else [key for _, key, _ in CLASS_META if class_totals.get(key, 0)]
    )
    allowed_classes = set(selected_classes)
    expected_audio = sum(int(class_totals.get(key, 0)) for key in selected_classes)
    expected_total_files = expected_audio + 1
    expected_total_bytes = (
        int(expected_bytes)
        if expected_bytes is not None
        else (EXPECTED_TOTAL_BYTES if not requested_classes else 0)
    )

    if tag:
        report_suffix = "_" + tag
    elif requested_classes:
        report_suffix = "_" + "_".join(requested_classes)
    else:
        report_suffix = ""
    base_name = "urbansound8k" + report_suffix
    progress_path = output_dir / f"{base_name}_download_progress.json"
    validation_path = output_dir / f"{base_name}_validation.json"

    class_downloaded, fold_downloaded, audio_count, audio_bytes = scan_audio(
        data_home, by_filename, allowed_classes
    )

    metadata_count = 1 if metadata_path.exists() else 0
    completed = min(audio_count + metadata_count, expected_total_files)
    completed_bytes = audio_bytes + (metadata_path.stat().st_size if metadata_count else 0)

    raw_progress = read_json(progress_path) or {}
    rate = float(raw_progress.get("rate_mib_s") or 0)
    failed = int(raw_progress.get("failed") or 0)
    progress_updated = parse_iso(raw_progress.get("updated_at"))
    stale_seconds = (
        (now - progress_updated).total_seconds() if progress_updated else 10_000
    )

    validation = read_json(validation_path)
    if validation is not None and completed < expected_total_files:
        validation = None

    if validation is not None:
        status = "complete" if validation.get("valid") else "invalid"
    elif completed >= expected_total_files:
        status = "validating"
    elif stale_seconds > 180:
        status = "failed" if failed else "stalled"
    else:
        status = "downloading"

    remaining = max(0, expected_total_bytes - completed_bytes)
    eta_minutes = remaining / (rate * 2**20) / 60 if rate > 0 else None

    selected_fold_totals = Counter(
        int(row["fold"])
        for row in by_filename.values()
        if row["class"] in allowed_classes
    )

    classes = []
    for class_id, key, label in CLASS_META:
        if key not in allowed_classes:
            continue
        total = int(class_totals.get(key, 0))
        if total == 0:
            continue
        classes.append(
            {
                "id": class_id,
                "key": key,
                "label": label,
                "english": key,
                "downloaded": int(class_downloaded.get(key, 0)),
                "total": total,
                "highlight": key == "car_horn",
            }
        )

    folds = [
        {
            "fold": fold,
            "downloaded": int(fold_downloaded.get(fold, 0)),
            "total": int(selected_fold_totals.get(fold, 0)),
        }
        for fold in range(1, 11)
    ]

    validation_summary = None
    if validation is not None:
        validation_summary = {
            "valid": bool(validation.get("valid")),
            "missing_count": int(validation.get("missing_count") or 0),
            "invalid_checksum_count": int(validation.get("invalid_checksum_count") or 0),
            "checked_at": validation.get("checked_at"),
            "validation_seconds": validation.get("validation_seconds"),
        }

    if not title:
        title = "UrbanSound8K 下载进度"
    subtitle = f"{expected_audio:,} 个 WAV + 1 个 CSV · 逐文件 MD5 校验 · soundata 最终复核"

    return {
        "generated_at": now.isoformat(),
        "status": status,
        "ui": {
            "title": title,
            "subtitle": subtitle,
            "class_count": len(selected_classes),
            "html_name": f"{base_name}_progress.html",
            "js_name": f"{base_name}_progress.js",
            "validation_report": f"{base_name}_validation.json",
        },
        "progress": {
            "completed": completed,
            "total": expected_total_files,
            "audio_total": expected_audio,
            "completed_bytes": completed_bytes,
            "total_bytes": expected_total_bytes,
            "rate_mib_s": rate,
            "eta_minutes": eta_minutes,
            "failed": failed,
            "updated_at": raw_progress.get("updated_at"),
        },
        "classes": classes,
        "folds": folds,
        "validation": validation_summary,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
__META_REFRESH__
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --bg: #f3f6fb;
  --ink: #10233e;
  --muted: #65758c;
  --line: #e5ecf6;
  --blue: #2f6fed;
  --blue-soft: #eef4ff;
  --teal: #0f9f9a;
  --amber: #e7901e;
  --amber-soft: #fff4de;
  --green: #1f9d6b;
  --green-soft: #e9f8f1;
  --red: #d64c4c;
  --red-soft: #fff0f0;
  --track: #e9eff8;
  --card: #ffffff;
}
* { box-sizing: border-box; }
html { min-width: 320px; }
body {
  margin: 0;
  min-height: 100vh;
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
    "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif;
  background:
    radial-gradient(900px 480px at 96% -12%, rgba(47, 111, 237, 0.13), transparent 62%),
    radial-gradient(760px 420px at -4% 108%, rgba(15, 159, 154, 0.10), transparent 62%),
    var(--bg);
  -webkit-font-smoothing: antialiased;
}
.shell { max-width: 1200px; margin: 0 auto; padding: 36px 28px 28px; }
.top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 28px;
  margin-bottom: 22px;
}
.eyebrow {
  color: var(--blue);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.19em;
  margin-bottom: 8px;
}
h1 {
  margin: 0 0 8px;
  font-size: 36px;
  line-height: 1.18;
  letter-spacing: -0.035em;
  font-weight: 800;
}
.subtitle { margin: 0; color: var(--muted); font-size: 13.5px; }
.top-right { display: flex; flex-direction: column; align-items: flex-end; gap: 9px; flex-shrink: 0; }
.status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 8px 14px;
  border-radius: 999px;
  background: var(--blue-soft);
  color: #1e4fc2;
  border: 1px solid #dbe8ff;
  font-size: 13px;
  font-weight: 750;
  white-space: nowrap;
}
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.status[data-status="downloading"] .status-dot { animation: pulse 1.8s infinite; }
.status[data-status="validating"] { color: #99620a; background: var(--amber-soft); border-color: #f7e3bf; }
.status[data-status="validating"] .status-dot { animation: pulseAmber 1.8s infinite; }
.status[data-status="complete"] { color: #146f4c; background: var(--green-soft); border-color: #ccefdf; }
.status[data-status="invalid"],
.status[data-status="failed"] { color: #a43535; background: var(--red-soft); border-color: #f4d3d3; }
.status[data-status="stalled"] { color: #59697e; background: #eef2f7; border-color: #e0e7f0; }
.updated { color: #8492a6; font-size: 11.5px; }
.updated strong { color: #5f7188; font-weight: 600; }
.card {
  background: rgba(255, 255, 255, 0.95);
  border: 1px solid rgba(226, 234, 246, 0.95);
  border-radius: 22px;
  box-shadow: 0 14px 42px rgba(16, 35, 62, 0.058);
}
.hero {
  display: flex;
  align-items: center;
  gap: 36px;
  padding: 25px 32px;
  margin-bottom: 16px;
}
.ring-wrap { position: relative; width: 208px; height: 208px; flex: 0 0 208px; display: grid; place-items: center; }
.ring { width: 208px; height: 208px; transform: rotate(-90deg); display: block; }
.ring-track { fill: none; stroke: var(--track); stroke-width: 15; }
.ring-progress {
  fill: none;
  stroke: url(#ringGradient);
  stroke-width: 15;
  stroke-linecap: round;
  transition: stroke-dashoffset 1s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.ring-center { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.ring-percent { font-size: 41px; line-height: 1; font-weight: 800; letter-spacing: -0.05em; }
.ring-caption { margin-top: 8px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.14em; color: var(--muted); }
.hero-info { flex: 1; min-width: 0; }
.hero-kicker { font-size: 11px; font-weight: 800; color: #8090a5; letter-spacing: 0.14em; }
.hero-files { margin-top: 4px; font-size: 32px; font-weight: 800; letter-spacing: -0.035em; line-height: 1.2; }
.hero-files .muted { color: var(--muted); font-size: 16px; font-weight: 550; letter-spacing: 0; }
.hero-bytes { margin-top: 3px; color: var(--muted); font-size: 13px; }
.hero-bytes strong { color: #354a63; font-weight: 700; }
.overall-track { height: 10px; border-radius: 999px; background: var(--track); overflow: hidden; margin: 15px 0 13px; }
.overall-fill {
  height: 100%;
  width: 0;
  border-radius: inherit;
  background: linear-gradient(90deg, var(--blue), #72a8ff);
  transition: width 1s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.chips { display: flex; flex-wrap: wrap; gap: 7px; }
.chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid #e6eef9;
  background: #f4f8fe;
  color: #52667f;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}
.chip.good { color: #126f4b; background: var(--green-soft); border-color: #ccefdf; }
.chip.warn { color: #955f09; background: var(--amber-soft); border-color: #f9e3bc; }
.chip.bad { color: #a63838; background: var(--red-soft); border-color: #f3d1d1; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }
.stat { position: relative; padding: 17px 19px 15px; overflow: hidden; }
.stat-icon {
  width: 33px;
  height: 33px;
  border-radius: 11px;
  display: grid;
  place-items: center;
  color: var(--blue);
  background: var(--blue-soft);
  margin-bottom: 9px;
}
.stat-icon svg { width: 17px; height: 17px; }
.stat-label { color: var(--muted); font-size: 11.5px; font-weight: 650; }
.stat-value { margin-top: 1px; font-size: 24px; line-height: 1.25; font-weight: 800; letter-spacing: -0.025em; font-variant-numeric: tabular-nums; }
.stat-value small { margin-left: 3px; color: var(--muted); font-size: 12px; font-weight: 600; letter-spacing: 0; }
.stat-value.bad { color: var(--red); }
.stat-value.good { color: var(--green); }
.stat-sub { min-height: 16px; margin-top: 2px; color: #8b98aa; font-size: 10.5px; line-height: 1.45; }
.grid { display: grid; grid-template-columns: minmax(0, 1.72fr) minmax(300px, 1fr); gap: 16px; align-items: start; }
.panel { padding: 21px 24px 21px; }
.panel-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; margin-bottom: 17px; }
.panel h2 { margin: 0 0 3px; font-size: 16.5px; font-weight: 780; letter-spacing: -0.015em; }
.panel p { margin: 0; color: var(--muted); font-size: 11.5px; }
.panel-note { padding: 5px 10px; border-radius: 999px; background: #f3f7fd; color: #7f8da2; font-size: 10.5px; white-space: nowrap; }
.bars { display: flex; flex-direction: column; gap: 10px; }
.bar-row { display: flex; flex-direction: column; gap: 5px; }
.bar-top { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; font-size: 12px; }
.bar-name { display: flex; align-items: center; gap: 6px; min-width: 0; color: #33475f; font-weight: 650; }
.bar-name .en { color: #97a5b8; font-size: 10.5px; font-weight: 500; }
.bar-name .project-tag {
  padding: 1px 6px;
  border-radius: 999px;
  border: 1px solid #f9e4be;
  background: var(--amber-soft);
  color: #915c09;
  font-size: 9px;
  font-weight: 750;
}
.bar-numbers { display: flex; align-items: baseline; gap: 5px; white-space: nowrap; font-variant-numeric: tabular-nums; }
.bar-numbers .done { color: #1c3350; font-weight: 750; }
.bar-numbers .total { color: #8e9cb0; font-size: 10.5px; }
.bar-numbers .pct { margin-left: 3px; color: #5f738c; font-size: 10.5px; font-weight: 650; }
.bar-track { height: 7px; border-radius: 999px; background: var(--track); overflow: hidden; }
.bar-fill {
  height: 100%;
  width: 0;
  border-radius: inherit;
  background: linear-gradient(90deg, var(--blue), #6ca5ff);
  transition: width 1s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.bar-row.highlight .bar-fill { background: linear-gradient(90deg, #e98c17, #f6bf5f); }
.bar-row.highlight .bar-name { color: #8a5806; }
.fold-panel .bars { gap: 7px; }
.fold-row { display: flex; align-items: center; gap: 9px; font-size: 11.5px; }
.fold-name { width: 43px; flex: none; color: #62758c; font-weight: 650; }
.fold-track { flex: 1; height: 6px; border-radius: 999px; background: var(--track); overflow: hidden; }
.fold-fill {
  height: 100%;
  width: 0;
  border-radius: inherit;
  background: linear-gradient(90deg, var(--teal), #66d4ca);
  transition: width 1s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.fold-count { width: 82px; flex: none; text-align: right; color: #8795a9; font-size: 10.5px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.fold-row.active .fold-name, .fold-row.active .fold-count { color: #0c7c76; }
.fold-row.active .fold-count { font-weight: 650; }
.fold-row.done .fold-count { color: #5c8a84; }
.footer {
  display: flex;
  justify-content: space-between;
  gap: 22px;
  flex-wrap: wrap;
  padding: 17px 4px 0;
  color: #8492a6;
  font-size: 10.5px;
  line-height: 1.7;
}
.footer .right { text-align: right; }
.footer a { color: var(--blue); text-decoration: none; font-weight: 600; }
.footer a:hover { text-decoration: underline; }
@keyframes pulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(47, 111, 237, 0.25); }
  50% { box-shadow: 0 0 0 5px rgba(47, 111, 237, 0); }
}
@keyframes pulseAmber {
  0%, 100% { box-shadow: 0 0 0 0 rgba(231, 144, 30, 0.25); }
  50% { box-shadow: 0 0 0 5px rgba(231, 144, 30, 0); }
}
@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.top, .hero, .stat, .panel { animation: rise 0.65s ease both; }
.hero { animation-delay: 0.05s; }
.stat:nth-child(1) { animation-delay: 0.1s; }
.stat:nth-child(2) { animation-delay: 0.15s; }
.stat:nth-child(3) { animation-delay: 0.2s; }
.stat:nth-child(4) { animation-delay: 0.25s; }
.grid .panel:nth-child(1) { animation-delay: 0.28s; }
.grid .panel:nth-child(2) { animation-delay: 0.33s; }
@media (max-width: 980px) {
  .top { flex-direction: column; }
  .top-right { align-items: flex-start; flex-direction: row; flex-wrap: wrap; align-items: center; }
  .hero { gap: 24px; }
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .grid { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .shell { padding: 24px 14px 22px; }
  h1 { font-size: 28px; }
  .hero { flex-direction: column; padding: 22px 18px 20px; }
  .hero-info { width: 100%; }
  .ring-wrap { width: 184px; height: 184px; flex-basis: 184px; }
  .ring { width: 184px; height: 184px; }
  .stats { gap: 10px; }
  .stat { padding: 14px 14px 12px; }
  .stat-value { font-size: 20px; }
  .panel { padding: 18px 16px; }
  .bar-name .en { display: none; }
  .footer .right { text-align: left; }
}
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
</style>
</head>
<body>
<div class="shell">
  <header class="top">
    <div>
      <div class="eyebrow">DATASET DOWNLOAD MONITOR</div>
      <h1>__TITLE__</h1>
      <p class="subtitle">__SUBTITLE__</p>
    </div>
    <div class="top-right">
      <div class="status" id="statusPill" data-status="downloading">
        <span class="status-dot"></span>
        <span id="statusText">下载中</span>
      </div>
      <div class="updated">最后更新 <strong id="updatedAt">--</strong> · <span id="refreshHint">每 60 秒刷新</span></div>
    </div>
  </header>

  <section class="card hero" aria-label="总体下载进度">
    <div class="ring-wrap">
      <svg class="ring" viewBox="0 0 220 220" aria-hidden="true">
        <defs>
          <linearGradient id="ringGradient" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#2f6fed"></stop>
            <stop offset="100%" stop-color="#12a5a0"></stop>
          </linearGradient>
        </defs>
        <circle class="ring-track" cx="110" cy="110" r="92"></circle>
        <circle class="ring-progress" id="ringProgress" cx="110" cy="110" r="92"></circle>
      </svg>
      <div class="ring-center">
        <div class="ring-percent" id="percentText">0%</div>
        <div class="ring-caption">总体完成度</div>
      </div>
    </div>
    <div class="hero-info">
      <div class="hero-kicker">DOWNLOAD PROGRESS</div>
      <div class="hero-files"><span id="filesDone">0</span><span class="muted"> / <span id="filesTotal">8,733</span> 个文件</span></div>
      <div class="hero-bytes"><strong id="gibDone">0.00</strong> GiB / <span id="gibTotal">6.60</span> GiB</div>
      <div class="overall-track" role="progressbar" aria-label="总体下载进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="overallTrack">
        <div class="overall-fill" id="overallFill"></div>
      </div>
      <div class="chips">
        <span class="chip">✓ 每个文件落盘前校验 MD5</span>
        <span class="chip" id="validationChip">最终校验待执行</span>
      </div>
    </div>
  </section>

  <section class="stats" aria-label="下载统计">
    <article class="card stat">
      <div class="stat-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 16.5a8.3 8.3 0 1 1 15 0"></path><path d="M12 16l3.6-4.7"></path><circle cx="12" cy="16" r="1"></circle></svg>
      </div>
      <div class="stat-label">平均下载速度</div>
      <div class="stat-value" id="rateValue">--<small>MiB/s</small></div>
      <div class="stat-sub">累计平均，速度会随网络波动</div>
    </article>
    <article class="card stat">
      <div class="stat-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8.2"></circle><path d="M12 7.2v5.1l3.3 2"></path></svg>
      </div>
      <div class="stat-label">预计剩余时间</div>
      <div class="stat-value" id="etaValue">计算中</div>
      <div class="stat-sub" id="etaSub">下载完成后自动执行最终校验</div>
    </article>
    <article class="card stat">
      <div class="stat-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3.8 20.5 18.8H3.5L12 3.8z"></path><path d="M12 9.2v4.2"></path><circle cx="12" cy="16.1" r=".7" fill="currentColor" stroke="none"></circle></svg>
      </div>
      <div class="stat-label">失败文件</div>
      <div class="stat-value" id="failedValue">0</div>
      <div class="stat-sub">自动重试 5 次后仍失败的数量</div>
    </article>
    <article class="card stat">
      <div class="stat-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3.2 19 6v5.2c0 4.5-2.8 7.8-7 9.2-4.2-1.4-7-4.7-7-9.2V6l7-2.8z"></path><path d="m8.8 11.9 2.2 2.2 4.2-4.4"></path></svg>
      </div>
      <div class="stat-label">最终校验</div>
      <div class="stat-value" id="validationValue">待执行</div>
      <div class="stat-sub" id="validationSub">soundata.validate()</div>
    </article>
  </section>

  <section class="grid">
    <article class="card panel">
      <div class="panel-head">
        <div>
          <h2>按声音类别</h2>
          <p>已下载文件数 / 该类别总数</p>
        </div>
        <div class="panel-note">__CLASS_COUNT__ 类</div>
      </div>
      <div class="bars" id="classRows"></div>
    </article>

    <article class="card panel fold-panel">
      <div class="panel-head">
        <div>
          <h2>按交叉验证折</h2>
          <p>fold 1 → fold 10</p>
        </div>
        <div class="panel-note">官方划分</div>
      </div>
      <div class="bars" id="foldRows"></div>
    </article>
  </section>

  <footer class="footer">
    <div>数据源：Hugging Face 镜像 · 索引与校验：soundata 1.0.1 官方索引 · 每个文件落盘前核对 MD5</div>
    <div class="right"><span id="footerRefresh">页面每 60 秒自动刷新</span> · <span id="reportLink">校验报告将在完成后生成</span></div>
  </footer>
</div>

<script>window.US8K_PROGRESS = __INITIAL_DATA__;</script>
<script>
(function () {
  "use strict";
  var RING_RADIUS = 92;
  var RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;
  var timer = null;

  function $(id) { return document.getElementById(id); }
  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (ch) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch];
    });
  }
  function fmtInt(value) { return Number(value || 0).toLocaleString("zh-CN"); }
  function fmt1(value) { return Number(value || 0).toFixed(1); }
  function fmt2(value) { return Number(value || 0).toFixed(2); }
  function fmtTime(iso) {
    if (!iso) return "--";
    var date = new Date(iso);
    if (isNaN(date.getTime())) return "--";
    return date.toLocaleTimeString("zh-CN", { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  function fmtClock(iso) {
    if (!iso) return "--";
    var date = new Date(iso);
    if (isNaN(date.getTime())) return "--";
    return date.toLocaleTimeString("zh-CN", { hour12: false, hour: "2-digit", minute: "2-digit" });
  }
  function statusText(status) {
    return ({
      downloading: "下载中",
      validating: "正在执行最终校验",
      complete: "下载与校验通过",
      invalid: "校验未通过",
      failed: "下载出现失败",
      stalled: "进度暂时停滞"
    })[status] || "下载中";
  }
  function setWidth(node, value) {
    var clamped = Math.max(0, Math.min(100, Number(value) || 0));
    node.style.width = clamped.toFixed(2) + "%";
  }

  function render(data) {
    if (!data || !data.progress) return;
    var progress = data.progress;
    var total = Number(progress.total) || 0;
    var completed = Number(progress.completed) || 0;
    var percent = total > 0 ? (completed / total) * 100 : 0;
    var safePercent = Math.max(0, Math.min(100, percent));
    var totalBytes = Number(progress.total_bytes) || 0;
    var completedBytes = Number(progress.completed_bytes) || 0;
    var validation = data.validation;

    $("statusPill").dataset.status = data.status || "downloading";
    $("statusText").textContent = statusText(data.status);
    $("updatedAt").textContent = fmtTime(data.generated_at);

    var ring = $("ringProgress");
    ring.style.strokeDasharray = RING_CIRCUMFERENCE.toFixed(2);
    ring.style.strokeDashoffset = (RING_CIRCUMFERENCE * (1 - safePercent / 100)).toFixed(2);
    $("percentText").textContent = safePercent >= 99.95 ? "100%" : fmt1(safePercent) + "%";
    $("filesDone").textContent = fmtInt(completed);
    $("filesTotal").textContent = fmtInt(total);
    $("gibDone").textContent = fmt2(completedBytes / 1073741824);
    $("gibTotal").textContent = fmt2(totalBytes / 1073741824);
    setWidth($("overallFill"), safePercent);
    $("overallTrack").setAttribute("aria-valuenow", safePercent.toFixed(1));

    var rate = Number(progress.rate_mib_s) || 0;
    $("rateValue").innerHTML = (rate > 0 ? fmt2(rate) : "--") + "<small>MiB/s</small>";

    var eta = progress.eta_minutes;
    var terminal = data.status === "complete" || data.status === "invalid";
    if (terminal) {
      $("etaValue").innerHTML = "0<small>分钟</small>";
      $("etaSub").textContent = validation && validation.valid ? "最终校验已完成" : "最终校验未通过";
    } else if (eta === null || eta === undefined || !isFinite(Number(eta))) {
      $("etaValue").textContent = "估算中";
      $("etaSub").textContent = "等待足够的下载数据";
    } else {
      var etaMinutes = Math.max(0, Math.round(Number(eta)));
      $("etaValue").innerHTML = fmtInt(etaMinutes) + "<small>分钟</small>";
      var end = new Date(Date.now() + Number(eta) * 60000);
      $("etaSub").textContent = "预计 " + end.toLocaleTimeString("zh-CN", { hour12: false, hour: "2-digit", minute: "2-digit" }) + " 完成 · 随后自动校验";
    }

    var failed = Number(progress.failed) || 0;
    $("failedValue").textContent = fmtInt(failed);
    $("failedValue").className = "stat-value" + (failed > 0 ? " bad" : "");

    var chip = $("validationChip");
    var validationValue = $("validationValue");
    var validationSub = $("validationSub");
    if (validation) {
      if (validation.valid) {
        chip.className = "chip good";
        chip.textContent = "soundata 校验通过";
        validationValue.textContent = "通过";
        validationValue.className = "stat-value good";
        validationSub.textContent = "缺失 0 · 校验和错误 0";
      } else {
        chip.className = "chip bad";
        chip.textContent = "soundata 校验未通过";
        validationValue.textContent = "失败";
        validationValue.className = "stat-value bad";
        validationSub.textContent = "缺失 " + fmtInt(validation.missing_count) + " · 校验和错误 " + fmtInt(validation.invalid_checksum_count);
      }
    } else if (data.status === "validating") {
      chip.className = "chip warn";
      chip.textContent = "正在执行 soundata 最终校验";
      validationValue.textContent = "校验中";
      validationValue.className = "stat-value";
      validationSub.textContent = "正在读取全部 " + fmtInt(progress.audio_total) + " 个 WAV";
    } else {
      chip.className = "chip";
      chip.textContent = "最终校验待执行";
      validationValue.textContent = "待执行";
      validationValue.className = "stat-value";
      validationSub.textContent = "soundata.validate()";
    }

    var classRows = (data.classes || []).map(function (item) {
      var pct = item.total > 0 ? (item.downloaded / item.total) * 100 : 0;
      return (
        '<div class="bar-row' + (item.highlight ? " highlight" : "") + '">' +
          '<div class="bar-top">' +
            '<div class="bar-name"><span>' + esc(item.label) + '</span>' +
              '<span class="en">' + esc(item.english) + '</span>' +
              (item.highlight ? '<span class="project-tag">本项目关注</span>' : "") +
            "</div>" +
            '<div class="bar-numbers"><span class="done">' + fmtInt(item.downloaded) + '</span>' +
              '<span class="total">/ ' + fmtInt(item.total) + '</span>' +
              '<span class="pct">' + fmt1(pct) + '%</span></div>' +
          "</div>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + Math.max(0, Math.min(100, pct)).toFixed(2) + '%"></div></div>' +
        "</div>"
      );
    }).join("");
    $("classRows").innerHTML = classRows;

    var foldRows = (data.folds || []).map(function (item) {
      var pct = item.total > 0 ? (item.downloaded / item.total) * 100 : 0;
      var active = item.downloaded > 0 && item.downloaded < item.total;
      var done = item.total > 0 && item.downloaded >= item.total;
      return (
        '<div class="fold-row' + (active ? " active" : "") + (done ? " done" : "") + '">' +
          '<span class="fold-name">fold ' + esc(item.fold) + "</span>" +
          '<div class="fold-track"><div class="fold-fill" style="width:' + Math.max(0, Math.min(100, pct)).toFixed(2) + '%"></div></div>' +
          '<span class="fold-count">' + fmtInt(item.downloaded) + " / " + fmtInt(item.total) + "</span>" +
        "</div>"
      );
    }).join("");
    $("foldRows").innerHTML = foldRows;

    var reportLink = $("reportLink");
    if (validation) {
      reportLink.innerHTML = '<a href="' + esc(data.ui.validation_report) + '" target="_blank" rel="noopener">查看校验报告</a>';
    } else {
      reportLink.textContent = "校验报告将在完成后生成";
    }

    $("refreshHint").textContent = terminal ? "已停止刷新" : "每 60 秒刷新";
    $("footerRefresh").textContent = terminal ? "自动刷新已停止" : "页面每 60 秒自动刷新";

    if (terminal) {
      if (timer) { clearInterval(timer); timer = null; }
    } else if (!timer) {
      timer = setInterval(reload, 60000);
    }
  }

  function reload() {
    var script = document.createElement("script");
    script.src = "__DATA_JS__?t=" + Date.now();
    script.onload = function () {
      script.remove();
      if (window.US8K_PROGRESS) render(window.US8K_PROGRESS);
    };
    script.onerror = function () { script.remove(); };
    document.head.appendChild(script);
  }

  window.__applyProgress = render;
  if (window.US8K_PROGRESS) render(window.US8K_PROGRESS);
})();
</script>
</body>
</html>
"""


def write_outputs(
    snapshot: dict,
    output_dir: Path,
    write_html: bool = True,
    auto_refresh: bool = True,
) -> None:
    payload = json.dumps(snapshot, ensure_ascii=False, indent=2)
    ui = snapshot["ui"]
    if write_html:
        meta_refresh = (
            '<meta http-equiv="refresh" content="60">' if auto_refresh else ""
        )
        html = (
            HTML_TEMPLATE.replace("__META_REFRESH__", meta_refresh)
            .replace("__INITIAL_DATA__", payload)
            .replace("__TITLE__", ui["title"])
            .replace("__SUBTITLE__", ui["subtitle"])
            .replace("__CLASS_COUNT__", str(ui["class_count"]))
            .replace("__DATA_JS__", ui["js_name"])
        )
        atomic_write(output_dir / ui["html_name"], html)
    data_js = "window.US8K_PROGRESS = " + payload + ";\n"
    atomic_write(output_dir / ui["js_name"], data_js)


def print_snapshot(snapshot: dict) -> None:
    progress = snapshot["progress"]
    percentage = (
        100 * progress["completed"] / progress["total"] if progress["total"] else 0
    )
    print(
        f"[{progress['completed']}/{progress['total']} {percentage:.1f}%] "
        f"status={snapshot['status']} "
        f"rate={progress['rate_mib_s']:.2f} MiB/s "
        f"failed={progress['failed']}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-home", type=Path, default=DEFAULT_DATA_HOME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--classes",
        default="",
        help="Comma-separated class names, e.g. car_horn,siren; empty means all classes",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Short name for the progress page, data file and validation report",
    )
    parser.add_argument(
        "--expected-bytes",
        type=int,
        default=None,
        help="Expected total bytes for the selected classes; used for ETA",
    )
    parser.add_argument("--title", default=None, help="Page title")
    parser.add_argument("--watch", action="store_true", help="Keep refreshing until validation finishes")
    parser.add_argument("--interval", type=float, default=60.0, help="Refresh interval in seconds")
    parser.add_argument("--max-hours", type=float, default=4.0)
    args = parser.parse_args()

    class_names = [name.strip() for name in args.classes.split(",") if name.strip()]
    data_home = args.data_home.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + args.max_hours * 3600
    last_marker = None
    if not args.watch:
        snapshot = build_snapshot(
            data_home,
            output_dir,
            class_names=class_names,
            tag=args.tag,
            expected_bytes=args.expected_bytes,
            title=args.title,
        )
        write_outputs(snapshot, output_dir, auto_refresh=False)
        print_snapshot(snapshot)
        print(output_dir / snapshot["ui"]["html_name"])
        return 0

    while True:
        snapshot = build_snapshot(
            data_home,
            output_dir,
            class_names=class_names,
            tag=args.tag,
            expected_bytes=args.expected_bytes,
            title=args.title,
        )
        write_outputs(
            snapshot,
            output_dir,
            write_html=True,
            auto_refresh=snapshot["status"] not in ("complete", "invalid"),
        )
        marker = (
            snapshot["progress"]["completed"],
            snapshot["status"],
            snapshot["progress"]["failed"],
        )
        if marker != last_marker:
            print_snapshot(snapshot)
            last_marker = marker
        if snapshot["status"] in ("complete", "invalid"):
            break
        if time.time() > deadline:
            print("Reached --max-hours, stopping refresh loop.", flush=True)
            break
        time.sleep(max(1.0, args.interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
