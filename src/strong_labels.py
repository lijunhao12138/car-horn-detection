from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVENTS = ROOT / "data" / "annotations" / "strong_events.csv"
DEFAULT_CLIPS = ROOT / "data" / "annotations" / "strong_clips.csv"
DEFAULT_WORKLIST = ROOT / "outputs" / "annotation_worklist.csv"

EVENT_COLUMNS = [
    "clip_id",
    "slice_file_name",
    "source_id",
    "fold",
    "event_id",
    "start_sec",
    "end_sec",
    "label",
    "confidence",
    "annotator",
    "notes",
]
CLIP_COLUMNS = [
    "clip_id",
    "slice_file_name",
    "source_id",
    "fold",
    "class",
    "duration_sec",
    "status",
    "annotator",
]


def _ensure_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column not in frame.columns:
            frame[column] = ""
    return frame


def read_events(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    frame = pd.read_csv(path, encoding="utf-8-sig")
    _ensure_columns(frame, EVENT_COLUMNS)
    if frame.empty:
        return frame[EVENT_COLUMNS]
    frame["clip_id"] = frame["clip_id"].astype(int)
    for column in ("start_sec", "end_sec"):
        frame[column] = frame[column].astype(float)
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    return frame


def read_clips(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=CLIP_COLUMNS)
    frame = pd.read_csv(path, encoding="utf-8-sig")
    _ensure_columns(frame, CLIP_COLUMNS)
    if frame.empty:
        return frame[CLIP_COLUMNS]
    frame["clip_id"] = frame["clip_id"].astype(int)
    return frame


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end + 1e-9:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def window_labels(
    windows: pd.DataFrame,
    events: pd.DataFrame,
    annotated_clip_ids: set[int],
    *,
    boundary_threshold: float = 0.5,
) -> pd.DataFrame:
    """把事件起止转换成窗口级强标签。

    对已标注录音：鸣笛覆盖窗口至少 ``boundary_threshold`` 为正，完全
    不覆盖为负，其余作为 ignore；对未标注录音保留原弱标签并标记
    ``strong_source=weak``。
    """
    frame = windows.copy()
    if "clip_id" not in frame.columns or "label" not in frame.columns:
        raise ValueError("窗口表需要 clip_id、label、start_time、end_time")
    if "start_time" not in frame.columns:
        frame = frame.rename(columns={"start_sec": "start_time"})
    if "end_time" not in frame.columns:
        frame = frame.rename(columns={"end_sec": "end_time"})

    annotated = {int(value) for value in annotated_clip_ids}
    horn_events = events[events["label"] == "horn"].copy()
    intervals_by_clip: dict[int, list[tuple[float, float]]] = {}
    for clip_id, group in horn_events.groupby("clip_id"):
        intervals_by_clip[int(clip_id)] = _merge_intervals(
            [
                (float(row["start_sec"]), float(row["end_sec"]))
                for _, row in group.iterrows()
            ]
        )

    target = np.empty(len(frame), dtype=np.float64)
    ignore = np.zeros(len(frame), dtype=bool)
    source = np.full(len(frame), "weak", dtype=object)
    for position, (_, row) in enumerate(frame.iterrows()):
        clip_id = int(row["clip_id"])
        if clip_id not in annotated:
            target[position] = float(row["label"])
            continue
        start = float(row["start_time"])
        end = float(row["end_time"])
        duration = max(end - start, 1e-9)
        covered = 0.0
        for horn_start, horn_end in intervals_by_clip.get(clip_id, []):
            covered += max(0.0, min(end, horn_end) - max(start, horn_start))
        ratio = min(1.0, covered / duration)
        source[position] = "strong"
        if ratio >= boundary_threshold:
            target[position] = 1.0
        elif ratio == 0.0:
            target[position] = 0.0
        else:
            target[position] = np.nan
            ignore[position] = True

    frame["strong_target"] = target
    frame["strong_ignore"] = ignore
    frame["strong_source"] = source
    return frame


def parse_audacity_labels(path: Path) -> list[tuple[float, float, str]]:
    labels: list[tuple[float, float, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split("\t")
        if len(parts) < 3:
            raise ValueError(f"{path} 第 {line_number} 行不是 start\\tend\\tlabel 格式")
        try:
            start = float(parts[0])
            end = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"{path} 第 {line_number} 行时间不是数字") from exc
        label = "\t".join(parts[2:]).strip()
        if end <= start or start < 0:
            raise ValueError(f"{path} 第 {line_number} 行起止时间无效")
        labels.append((start, end, label))
    return labels


def import_audacity_labels(
    worklist_path: Path,
    labels_dir: Path,
    events_path: Path,
    clips_path: Path,
    *,
    annotator: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    worklist = pd.read_csv(worklist_path, encoding="utf-8-sig")
    required = {"clip_id", "slice_file_name", "source_id", "fold", "class"}
    if not required.issubset(worklist.columns):
        raise ValueError("工作清单缺少 clip_id/slice_file_name/source_id/fold/class")
    events_rows: list[dict] = []
    clip_rows: list[dict] = []

    for _, clip in worklist.iterrows():
        clip_id = int(clip["clip_id"])
        stem = Path(str(clip["slice_file_name"])).stem
        candidates = [labels_dir / f"{clip_id}.txt", labels_dir / f"{stem}.txt"]
        label_file = next((candidate for candidate in candidates if candidate.is_file()), None)
        complete = label_file is not None
        if label_file is not None:
            parsed = parse_audacity_labels(label_file)
            previous_end = -1.0
            for event_number, (start, end, label) in enumerate(parsed, start=1):
                normalized = label.strip().lower()
                if "ignore" in normalized or "uncertain" in normalized:
                    normalized_label = "ignore"
                elif "horn" in normalized or "鸣笛" in normalized or "喇叭" in normalized:
                    normalized_label = "horn"
                else:
                    raise ValueError(
                        f"{label_file} 第 {event_number} 个标签为 {label!r}；"
                        "只接受 horn、ignore（或包含这些含义的文字）"
                    )
                if start < previous_end - 1e-6:
                    raise ValueError(f"{label_file} 中存在重叠事件，请先合并或拆分")
                previous_end = end
                events_rows.append(
                    {
                        "clip_id": clip_id,
                        "slice_file_name": clip["slice_file_name"],
                        "source_id": clip["source_id"],
                        "fold": int(clip["fold"]),
                        "event_id": event_number,
                        "start_sec": round(start, 4),
                        "end_sec": round(end, 4),
                        "label": normalized_label,
                        "confidence": "manual",
                        "annotator": annotator,
                        "notes": "",
                    }
                )
        clip_rows.append(
            {
                "clip_id": clip_id,
                "slice_file_name": clip["slice_file_name"],
                "source_id": clip["source_id"],
                "fold": int(clip["fold"]),
                "class": clip["class"],
                "duration_sec": clip.get("duration_sec", ""),
                "status": "complete" if complete else "pending",
                "annotator": annotator if complete else "",
            }
        )

    events = pd.DataFrame(events_rows, columns=EVENT_COLUMNS)
    clips = pd.DataFrame(clip_rows, columns=CLIP_COLUMNS)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(events_path, index=False, encoding="utf-8-sig")
    clips.to_csv(clips_path, index=False, encoding="utf-8-sig")
    return events, clips


def main() -> None:
    parser = argparse.ArgumentParser(description="导入 Audacity 导出的鸣笛时间标签")
    parser.add_argument("--worklist", type=Path, default=DEFAULT_WORKLIST)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--annotator", default="student")
    args = parser.parse_args()
    events, clips = import_audacity_labels(
        args.worklist,
        args.labels_dir,
        args.events,
        args.clips,
        annotator=args.annotator,
    )
    complete = int((clips["status"] == "complete").sum())
    print(f"标注完成 {complete}/{len(clips)} 条；事件 {len(events)} 个")
    print(f"事件表：{args.events}")
    print(f"录音表：{args.clips}")


if __name__ == "__main__":
    main()
