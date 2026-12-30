"""Download or verify a disjoint, training-only set of weak ESC-50 backgrounds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/noise_train"
REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
REPO = "karolpiczak/ESC-50"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1"
# SHA256 of the canonical path -> Git blob ID mapping for this revision.
TREE_HASH = "6f37d949ef92e308462576e7617cbb1984e3d13db8019c6393af8388594aba52"
CATEGORIES = set("""
rain wind chainsaw hand_saw vacuum_cleaner clock_alarm airplane helicopter
engine siren train keyboard_typing mouse_click door_wood_knock footsteps dog
clapping glass_breaking
""".split())
SKIP_TITLE = re.compile(
    "music|horn|radio|synth|melod|song|ringtone|harmon|guitar|piano|singing|drums?|"
    "tune|trumpet|jazz|band|vocal|orchestr|bass|sax|violin|beat|loop|honk|flesh|rampage",
    re.IGNORECASE,
)
CITATION = f"""ESC-50, https://github.com/{REPO}/tree/{REVISION}
Karol J. Piczak, ESC: Dataset for Environmental Sound Classification,
ACM Multimedia 2015. https://doi.org/10.1145/2733373.2806390
Dataset CC BY-NC 3.0. See esc50-license.txt and manifest.csv for individual credits.
Unmodified WAV clips for training only. Classes are weak background labels.
No human verification of the absence of car horns is implied.
"""


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def fetch(path, remote, verify, blobs=None, metadata_dir=None):
    """Keep only files matching the pinned version. Verification is offline."""
    if path.exists() or verify:
        data = path.read_bytes()
    elif metadata_dir and (metadata_dir / path.name).exists():
        data = (metadata_dir / path.name).read_bytes()
    else:
        urls = [
            f"https://raw.githubusercontent.com/{REPO}/{REVISION}/{remote}",
            f"https://cdn.jsdelivr.net/gh/{REPO}@{REVISION}/{remote}",
            f"https://raw.githubusercontent.com/{REPO}/master/{remote}",
        ] if blobs else [TREE_URL] * 3
        for attempt, url in enumerate(urls, 1):
            try:
                response = requests.get(url, timeout=(8, 25))
                response.raise_for_status()
                data = response.content
                break
            except requests.RequestException:
                if attempt == len(urls):
                    raise
    if blobs:
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != blobs[remote]:
            raise ValueError(f"文件与指定版本不一致：{path}")
    else:
        tree = json.loads(data)
        mapping = {x["path"]: x["sha"] for x in tree["tree"] if x["type"] == "blob"}
        if hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest() != TREE_HASH:
            raise ValueError("ESC-50 文件目录不匹配")
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return hashlib.sha256(data).hexdigest() if blobs else mapping


def select_samples():
    official = read_csv(ROOT / "data/urbansound8k_selected/metadata/UrbanSound8K.csv")
    if len(official) != 8732:
        raise ValueError("请使用完整的 UrbanSound8K 官方元数据排除重叠录音")
    blocked = {r["fsID"] for r in official}
    blocked.update(r["source_id"] for r in read_csv(ROOT / "data/noise_review/manifest.csv"))
    license_text = (OUT / "esc50-license.txt").read_text(encoding="utf-8")
    credits = dict(re.findall(r"^- \[([0-9A-Z-]+)\.ogg\]: (.*)$", license_text, re.M))
    counts = Counter()
    # Stable shuffle avoids taking only the first few folds and adjacent recordings.
    for r in sorted(read_csv(OUT / "esc50.csv"), key=lambda s: hashlib.sha256(s["filename"].encode()).digest()):
        name, sid, category = r["filename"], r["src_file"], r["category"]
        if sid in blocked or category not in CATEGORIES or counts[category] >= 10:
            continue
        credit = credits.get(name.rsplit("-", 1)[0], "")
        if not credit.endswith(("[CC0]", "[CC-BY]")) or f"/sounds/{sid}/" not in credit:
            continue
        if SKIP_TITLE.search(credit.split("(http")[0]):
            continue
        blocked.add(sid)
        counts[category] += 1
        yield {"path": f"data/noise_train/wav/{category}/{name}", "source": "esc50",
               "source_id": sid, "fold": r["fold"], "class": category, "review": "weak",
               "sha256": "", "credit": credit}


def prepare(verify=False, metadata_dir=None):
    blobs = fetch(OUT / "esc-tree.json", None, verify, metadata_dir=metadata_dir)
    fetch(OUT / "esc50.csv", "meta/esc50.csv", verify, blobs, metadata_dir)
    fetch(OUT / "esc50-license.txt", "LICENSE", verify, blobs, metadata_dir)
    rows = list(select_samples())
    print(f"ESC-50: {len(rows)} clips, {dict(Counter(r['class'] for r in rows))}", flush=True)
    if not rows:
        raise ValueError("未找到可用的训练背景声")

    def audio(row):
        path = ROOT / row["path"]
        row["sha256"] = fetch(path, f"audio/{path.name}", verify, blobs)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(audio, rows))
    hashes = {r["sha256"] for r in rows}
    review_hashes = {r["sha256"] for r in read_csv(ROOT / "data/noise_review/manifest.csv")}
    if len(hashes) != len(rows) or hashes & review_hashes:
        raise ValueError("训练音频重复或与复核集重叠")
    manifest = OUT / "manifest.csv"
    citation = OUT / "CITATION.txt"
    if verify:
        if read_csv(manifest) != rows or citation.read_text(encoding="utf-8") != CITATION:
            raise ValueError("清单或出处信息不匹配")
    else:
        citation.write_text(CITATION, encoding="utf-8")
        tmp = manifest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(manifest)
    print(f"已校验 {len(rows)} 条训练专用背景声，均为弱标签。{manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="离线核验清单、音频和数据隔离")
    parser.add_argument("--metadata-dir", type=Path, help="可选的本地 ESC-50 元数据缓存")
    args = parser.parse_args()
    prepare(args.verify, args.metadata_dir)
