"""下载和校验 UrbanSound8K，默认支持完整数据集，也可以只下载指定类别。

数据来源是 Hugging Face 镜像上的两个仓库：
- MahiA/UrbanSound8K：原始 WAV 文件（按 fold1-fold10 存放）
- mteb/urbansound8K：原始的 UrbanSound8K.csv

每个文件下载后都会用 soundata 官方索引里的 MD5 校验；下载完成后再用
soundata 的 validator 检查所选文件是否齐全、正确。

用法：
    python download_urbansound8k.py --classes car_horn --data-home data/urbansound8k_car_horn
    python download_urbansound8k.py
    python download_urbansound8k.py --validate-only --classes car_horn --data-home data/urbansound8k_car_horn
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
import soundata
from soundata.validate import validator as soundata_validator

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_HOME = ROOT / "data" / "urbansound8k"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"

AUDIO_BASE = "https://hf-mirror.com/datasets/MahiA/UrbanSound8K/resolve/main/"
METADATA_BASE = "https://hf-mirror.com/datasets/mteb/urbansound8K/resolve/main/"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
# 8732 个 WAV 加 UrbanSound8K.csv 的字节数，仅用于进度和剩余时间估算。
KNOWN_TOTAL_BYTES = 7_089_137_662


@dataclass(frozen=True)
class Task:
    relative_path: str
    url: str
    checksum: str


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_with_curl(url: str, destination: Path) -> None:
    """用系统 curl 下载；Zenodo 会拒绝 Python requests 的默认指纹。"""
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl is required to download the soundata index")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            curl,
            "-fL",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "600",
            "-A",
            USER_AGENT,
            "-o",
            str(destination),
            url,
        ],
        check=True,
    )


def ensure_index(dataset: soundata.core.Dataset, data_home: Path) -> Path:
    """取得并校验 soundata 的 UrbanSound8K 索引。"""
    index_data = dataset._index_data
    expected_checksum = index_data.remote.checksum
    local_index = data_home.parent / index_data.filename

    if local_index.exists() and md5_file(local_index) == expected_checksum:
        dataset.index_path = str(local_index)
        return local_index

    default_index = Path(dataset.index_path)
    if default_index.exists() and md5_file(default_index) == expected_checksum:
        local_index.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(default_index, local_index)
        dataset.index_path = str(local_index)
        return local_index

    print("Downloading soundata index ...", flush=True)
    temporary = local_index.with_suffix(local_index.suffix + ".part")
    try:
        download_with_curl(index_data.remote.url, temporary)
        actual = md5_file(temporary)
        if actual != expected_checksum:
            raise RuntimeError(
                f"Index checksum mismatch: expected {expected_checksum}, got {actual}"
            )
        os.replace(temporary, local_index)
    finally:
        if temporary.exists():
            temporary.unlink()

    dataset.index_path = str(local_index)
    return local_index


def ensure_metadata_file(
    dataset: soundata.core.Dataset, data_home: Path
) -> tuple[Path, dict]:
    """先准备好官方元数据 CSV；按类别筛选和最终校验都需要它。"""
    metadata = dataset._index.get("metadata") or {}
    if not metadata:
        raise RuntimeError("The soundata index does not contain metadata files")

    source = None
    for _, (relative_path, checksum) in metadata.items():
        filename = Path(relative_path).name
        if filename != "UrbanSound8K.csv":
            raise RuntimeError(f"Unsupported metadata file: {relative_path}")
        task = Task(relative_path, METADATA_BASE + filename, checksum)
        status, _, _, error = download_one(task, data_home, threading.local())
        if status == "failed":
            raise RuntimeError(f"Could not download {filename}: {error}")
        source = data_home / relative_path
    return source, metadata


def load_class_by_filename(metadata_path: Path) -> dict[str, str]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["slice_file_name"]: row["class"] for row in rows}


def build_tasks(
    dataset: soundata.core.Dataset,
    class_names: list[str],
    class_by_filename: dict[str, str],
) -> tuple[list[Task], set[str]]:
    index = dataset._index
    tasks: list[Task] = []
    selected_names: set[str] = set()
    wanted = set(class_names)

    for clip in index["clips"].values():
        relative_path, checksum = clip["audio"]
        filename = Path(relative_path).name
        if wanted:
            class_name = class_by_filename.get(filename)
            if class_name is None:
                raise RuntimeError(f"No metadata entry for {filename}")
            if class_name not in wanted:
                continue
        selected_names.add(filename)
        repo_path = "audios/" + relative_path.removeprefix("audio/")
        tasks.append(
            Task(relative_path, AUDIO_BASE + quote(repo_path, safe="/"), checksum)
        )

    for _, (relative_path, checksum) in index["metadata"].items():
        filename = Path(relative_path).name
        if filename != "UrbanSound8K.csv":
            raise RuntimeError(f"Unsupported metadata file: {relative_path}")
        tasks.append(Task(relative_path, METADATA_BASE + filename, checksum))

    expected = len(selected_names) + (len(index["metadata"]) or 0)
    if len(tasks) != expected:
        raise RuntimeError(
            f"Expected {expected} files for this selection, got {len(tasks)}"
        )
    if wanted and not selected_names:
        raise RuntimeError(f"No clips found for classes: {sorted(wanted)}")
    return tasks, selected_names


def build_filtered_index(
    dataset: soundata.core.Dataset,
    data_home: Path,
    class_names: list[str],
    selected_names: set[str],
    suffix: str,
) -> tuple[dict, Path | None]:
    """生成只包含所选类别的校验索引；完整模式直接使用官方索引。"""
    index = dataset._index
    if not class_names:
        return index, None

    filtered = {
        "version": index.get("version"),
        "clips": {
            clip_id: clip
            for clip_id, clip in index["clips"].items()
            if Path(clip["audio"][0]).name in selected_names
        },
        "metadata": index["metadata"],
    }
    if len(filtered["clips"]) != len(selected_names):
        raise RuntimeError("Filtered index size does not match selected clips")

    output_path = data_home.parent / f"{dataset.name}_index{suffix}.json"
    write_json(output_path, filtered)
    return filtered, output_path


def download_one(
    task: Task,
    data_home: Path,
    thread_state: threading.local,
) -> tuple[str, int, int, str]:
    """下载并校验单个文件，返回 (状态, 文件字节数, 实际下载字节数, 错误信息)。"""
    destination = data_home / task.relative_path
    if destination.exists():
        if md5_file(destination) == task.checksum:
            return "skipped", destination.stat().st_size, 0, ""
        destination.unlink()

    session_attr = "session"
    session = getattr(thread_state, session_attr, None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        setattr(thread_state, session_attr, session)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    last_error = ""

    for attempt in range(5):
        try:
            with session.get(task.url, stream=True, timeout=(15, 180)) as response:
                response.raise_for_status()
                digest = hashlib.md5()
                written = 0
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=512 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
            if digest.hexdigest() != task.checksum:
                raise ValueError(
                    f"MD5 mismatch: expected {task.checksum}, got {digest.hexdigest()}"
                )
            os.replace(temporary, destination)
            return "downloaded", written, written, ""
        except Exception as exc:  # noqa: BLE001 - retry any per-file failure
            last_error = f"{type(exc).__name__}: {exc}"
            if temporary.exists():
                temporary.unlink()
            if attempt < 4:
                time.sleep(2**attempt)
    return "failed", 0, 0, last_error


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def count_validation_items(section: dict) -> int:
    total = 0
    for value in (section or {}).values():
        if isinstance(value, list):
            total += len(value)
    return total


def validate(
    dataset: soundata.core.Dataset,
    output_dir: Path,
    index_data: dict,
    class_names: list[str],
    report_suffix: str,
    expected_clips: int,
) -> bool:
    print("\nRunning soundata validator over the selected files ...", flush=True)
    started = time.time()
    missing, invalid = soundata_validator(
        index_data, str(dataset.data_home), verbose=False
    )
    elapsed = time.time() - started

    missing_count = count_validation_items(missing)
    invalid_count = count_validation_items(invalid)
    valid = missing_count == 0 and invalid_count == 0

    report = {
        "dataset": "urbansound8k",
        "classes": class_names if class_names else "all",
        "dataset_version": dataset.version,
        "soundata_version": soundata.__version__,
        "data_home": str(Path(dataset.data_home).resolve()),
        "valid": valid,
        "clip_count_expected": expected_clips,
        "missing_count": missing_count,
        "invalid_checksum_count": invalid_count,
        "missing_files": missing,
        "invalid_checksums": invalid,
        "validation_seconds": round(elapsed, 2),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    report_path = output_dir / f"urbansound8k{report_suffix}_validation.json"
    write_json(report_path, report)

    print(f"Validation finished in {elapsed:.1f}s")
    print(f"  missing files:      {missing_count}")
    print(f"  invalid checksums:  {invalid_count}")
    print(f"  report:             {report_path}")
    if valid:
        print(
            f"  RESULT: VALID - all {expected_clips} clips and metadata "
            "match the soundata index"
        )
    else:
        print("  RESULT: INVALID - see the report for the affected files")
    return valid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-home",
        type=Path,
        default=DEFAULT_DATA_HOME,
        help=f"Dataset directory (default: {DEFAULT_DATA_HOME})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for reports (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--classes",
        default="",
        help="Comma-separated class names, e.g. car_horn,siren; empty means all classes",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Short name for filtered index, report and progress filenames",
    )
    parser.add_argument(
        "--expected-bytes",
        type=int,
        default=None,
        help="Expected total bytes for a class subset; used only for progress ETA",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process N files")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--skip-validate", action="store_true")
    args = parser.parse_args()

    class_names = [name.strip() for name in args.classes.split(",") if name.strip()]
    data_home = args.data_home.resolve()
    output_dir = args.output_dir.resolve()
    data_home.mkdir(parents=True, exist_ok=True)

    dataset = soundata.initialize("urbansound8k", data_home=str(data_home))
    index_path = ensure_index(dataset, data_home)
    metadata_path, _ = ensure_metadata_file(dataset, data_home)
    class_by_filename = load_class_by_filename(metadata_path)

    available_classes = sorted(set(class_by_filename.values()))
    unknown_classes = sorted(set(class_names) - set(available_classes))
    if unknown_classes:
        parser.error(
            f"Unknown classes: {', '.join(unknown_classes)}. "
            f"Available: {', '.join(available_classes)}"
        )

    tasks, selected_names = build_tasks(dataset, class_names, class_by_filename)
    selected_clips = len(selected_names)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    if args.tag:
        report_suffix = "_" + args.tag
    elif class_names:
        report_suffix = "_" + "_".join(class_names)
    else:
        report_suffix = ""

    validation_index, filtered_index_path = build_filtered_index(
        dataset, data_home, class_names, selected_names, report_suffix
    )

    print(f"soundata {soundata.__version__}")
    print(f"Dataset directory: {data_home}")
    print(f"Index:             {index_path}")
    if filtered_index_path:
        print(f"Filtered index:    {filtered_index_path}")
    print(f"Classes:           {', '.join(class_names) if class_names else 'all'}")
    print(
        f"Files:             {len(tasks)} "
        f"({selected_clips} clips + metadata)"
    )
    print(f"Workers:           {args.workers}")

    if not args.validate_only:
        started = time.time()
        completed = 0
        failed = 0
        completed_bytes = 0
        downloaded_bytes = 0
        thread_state = threading.local()
        errors: list[dict] = []
        progress_path = output_dir / (
            f"urbansound8k{report_suffix}_download_progress.json"
        )
        if args.expected_bytes:
            expected_total_bytes = args.expected_bytes
        elif not class_names:
            expected_total_bytes = KNOWN_TOTAL_BYTES
        else:
            expected_total_bytes = None

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, args.workers)
        ) as executor:
            futures = [
                executor.submit(download_one, task, data_home, thread_state)
                for task in tasks
            ]
            for future in concurrent.futures.as_completed(futures):
                status, size, transferred, error = future.result()
                completed += 1
                completed_bytes += size
                downloaded_bytes += transferred
                if status == "failed":
                    failed += 1
                    errors.append({"error": error})
                if completed % 50 == 0 or completed == len(tasks):
                    elapsed = time.time() - started
                    rate = downloaded_bytes / elapsed if elapsed else 0
                    payload = {
                        "completed": completed,
                        "total": len(tasks),
                        "failed": failed,
                        "completed_bytes": completed_bytes,
                        "downloaded_bytes": downloaded_bytes,
                        "rate_mib_s": round(rate / 2**20, 3),
                        "errors": errors[-20:],
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    if expected_total_bytes:
                        remaining = max(0, expected_total_bytes - completed_bytes)
                        eta = remaining / rate if rate else 0
                        print(
                            f"[{completed}/{len(tasks)}] "
                            f"{completed_bytes / 2**30:.2f} GiB / "
                            f"{expected_total_bytes / 2**30:.2f} GiB, "
                            f"downloaded {downloaded_bytes / 2**30:.2f} GiB, "
                            f"rate {rate / 2**20:.2f} MiB/s, "
                            f"ETA {eta / 60:.0f} min, failed {failed}",
                            flush=True,
                        )
                        payload["total_bytes"] = expected_total_bytes
                        payload["eta_minutes"] = round(eta / 60, 1)
                    else:
                        print(
                            f"[{completed}/{len(tasks)}] "
                            f"{completed_bytes / 2**20:.1f} MiB downloaded, "
                            f"rate {rate / 2**20:.2f} MiB/s, failed {failed}",
                            flush=True,
                        )
                        payload["total_bytes"] = None
                        payload["eta_minutes"] = None
                    write_json(progress_path, payload)

        print(
            f"Download phase finished: {completed} files, {failed} failed, "
            f"{downloaded_bytes / 2**30:.2f} GiB downloaded"
        )
        for error in errors[:10]:
            print(f"  ERROR: {error['error']}")
        if failed:
            return 1

    if args.skip_validate:
        return 0
    return (
        0
        if validate(
            dataset,
            output_dir,
            validation_index,
            class_names,
            report_suffix,
            selected_clips,
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
