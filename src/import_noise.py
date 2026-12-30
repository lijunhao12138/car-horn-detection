"""Import the horn-review audio pack and, optionally, its human review export."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "原录音库": ("local", "UrbanSound8K_local"),
    "新增施工声": ("construction", "UrbanSound8K_new"),
    "ESC-50": ("esc50", "ESC50"),
}
REVIEWS = {"待复核": "pending", "无汽车鸣笛": "negative", "有汽车鸣笛": "positive", "不确定": "unsure"}
ESC_CLASSES = {
    "rain": 10, "wind": 16, "vacuum_cleaner": 36, "clock_alarm": 37, "helicopter": 40,
    "chainsaw": 41, "siren": 42, "engine": 44, "train": 45, "airplane": 47, "hand_saw": 49,
}
LOCAL_CLASSES = {"engine_idling", "siren", "air_conditioner"}
FIELDS = ["path", "source", "source_id", "fold", "class", "review", "sha256", "credit"]


def read_csv(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True))


def review_labels(rows: list[dict], export: Path) -> dict[str, str]:
    """Only take labels from the explicit export, never from a classifier prediction."""
    records = {r["音频相对路径"]: r for r in rows}
    labels = {}
    for line in read_csv(export.read_bytes()):
        key = line["音频相对路径"]
        ref = records.get(key)
        if ref is None or key in labels or line["人工结论"] not in REVIEWS:
            raise ValueError(f"标注含未知、重复记录或无效结论：{key}")
        if line["Fold"] != ref["官方分组"] or any(
            line[c] != ref[c] for c in ("序号", "来源", "文件名", "类别", "Freesound ID")
        ):
            raise ValueError(f"标注与录音不匹配：{key}")
        labels[key] = REVIEWS[line["人工结论"]]
    if labels.keys() != records.keys():
        raise ValueError("标注文件不完整，请使用试听页导出的全部记录")
    return labels


def import_pack(archive: Path, reviews: Path | None = None, *, root: Path = ROOT) -> list[dict]:
    base = root / "data" / "urbansound8k_selected"
    output = root / "data" / "noise_review"
    manifest = output / "manifest.csv"
    official = read_csv((base / "metadata" / "UrbanSound8K.csv").read_bytes())
    by_name = {r["slice_file_name"]: r for r in official}
    all_ids = {r["fsID"] for r in official}
    held_out = {r["fsID"] for r in official if r["fold"] == "10"}
    library_ids = {r["fsID"] for r in official if r["class"] in LOCAL_CLASSES | {"car_horn"}}
    previous = {}
    if manifest.exists():
        previous = {r["sha256"]: r["review"] for r in read_csv(manifest.read_bytes())}
    records = []
    seen_ids = set()
    seen_hashes = set()
    with ZipFile(archive) as pack:
        rows = read_csv(pack.read("review.csv"))
        names = pack.namelist()
        expected = {r["音频相对路径"] for r in rows}
        if (not rows or len(names) != len(set(names)) or len(expected) != len(rows)
                or expected != {n for n in names if n.lower().endswith(".wav")}):
            raise ValueError("音频包内 WAV 文件与清单不一致或含重复项")
        labels = review_labels(rows, reviews) if reviews else {}
        for r in rows:
            source, folder = SOURCES[r["来源"]]
            sid, fold = r["Freesound ID"], r["官方分组"]
            name, category = r["文件名"], r["原类别"]
            key, digest = r["音频相对路径"], r["原始文件 SHA256"]
            if (not re.fullmatch("[1-9][0-9]*", sid) or not re.fullmatch("[1-9]", fold)
                    or sid in held_out or sid in seen_ids or digest in seen_hashes):
                raise ValueError(f"源录音或分组冲突：{name}")
            seen_ids.add(sid)
            seen_hashes.add(digest)
            if source == "esc50":
                if (sid in all_ids or category not in ESC_CLASSES or int(fold) > 5
                        or not re.fullmatch(fr"{fold}-{sid}-[A-Z]-{ESC_CLASSES[category]}\.wav", name)):
                    raise ValueError(f"ESC-50 来源、分组或类别不符：{name}")
            else:
                ref = by_name.get(name)
                allowed = LOCAL_CLASSES if source == "local" else {"drilling", "jackhammer"}
                if (not ref or (sid, fold, category) != (ref["fsID"], ref["fold"], ref["class"])
                        or category not in allowed or (source == "construction" and sid in library_ids)):
                    raise ValueError(f"UrbanSound8K 来源、分组或类别不符：{name}")
            if key != f"wav/{folder}/{category}/{name}":
                raise ValueError(f"原始路径不符：{key}")
            path = (base / "audio" / f"fold{fold}" / name) if source == "local" else (output / key)
            if hashlib.sha256(pack.read(key)).hexdigest() != digest:
                raise ValueError(f"音频包校验失败：{name}")
            if source == "local" or path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"现有文件与音频包冲突：{path}")
            status = labels.get(key, previous.get(digest, "pending"))
            if status not in REVIEWS.values():
                raise ValueError(f"未知标注：{status}")
            records.append(dict(path=path.relative_to(root).as_posix(), source=source, source_id=sid,
                                fold=fold, **{"class": category}, review=status, sha256=digest,
                                credit=r["来源及署名"]))
        docs = {n: pack.read(n) for n in ("ESC-50-LICENSE.txt", "README.txt", "review.csv")}
        if not reviews and any(s != "pending" and h not in seen_hashes for h, s in previous.items()):
            raise ValueError("新包会移除已复核的记录，请先备份原标注")
        output.mkdir(parents=True, exist_ok=True)
        # Validate the whole archive before publishing any new audio or labels.
        for r, entry in zip(rows, records):
            target = root / entry["path"]
            if entry["source"] != "local" and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_suffix(".wav.part")
                part.write_bytes(pack.read(r["音频相对路径"]))
                part.replace(target)
        for filename, data in docs.items():
            (output / filename).write_bytes(data)
    tmp = manifest.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(manifest)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Horn-noise.zip")
    parser.add_argument("--reviews", type=Path, help="试听页完整导出的 horn-review.csv")
    args = parser.parse_args()
    items = import_pack(args.archive, args.reviews)
    print("data/noise_review/manifest.csv", len(items))
    for field in ("source", "review"):
        print(field, dict(Counter(item[field] for item in items)))
