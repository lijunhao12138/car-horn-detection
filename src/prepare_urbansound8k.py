from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_HOME = ROOT / "data" / "urbansound8k_selected"
DEFAULT_OUTPUT = ROOT / "outputs" / "urbansound8k_selected_manifest.csv"
CLASS_LABELS = {
    "car_horn": 1,
    "air_conditioner": 0,
    "engine_idling": 0,
    "siren": 0,
}


def build_manifest(data_home: Path) -> pd.DataFrame:
    metadata_path = data_home / "metadata" / "UrbanSound8K.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"找不到官方元数据文件：{metadata_path}")

    metadata = pd.read_csv(metadata_path)
    required = {"slice_file_name", "fold", "class"}
    missing_columns = required - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"元数据缺少必要列：{', '.join(sorted(missing_columns))}")

    selected = metadata[metadata["class"].isin(CLASS_LABELS)].copy()
    if selected.empty:
        raise ValueError("元数据中没有找到指定的四类声音")

    selected["fold"] = selected["fold"].astype(int)
    selected["label"] = selected["class"].map(CLASS_LABELS).astype(int)
    selected["audio_path"] = selected.apply(
        lambda row: (
            Path("audio")
            / f"fold{int(row['fold'])}"
            / str(row["slice_file_name"])
        ).as_posix(),
        axis=1,
    )
    selected["exists"] = selected["audio_path"].map(
        lambda relative: (data_home / Path(relative)).is_file()
    )

    missing_files = selected.loc[~selected["exists"], "audio_path"].tolist()
    if missing_files:
        examples = "\n".join(missing_files[:10])
        raise FileNotFoundError(
            f"有 {len(missing_files)} 个音频文件缺失，示例：\n{examples}"
        )

    manifest = selected[
        ["slice_file_name", "audio_path", "class", "label", "fold"]
    ].sort_values(["fold", "class", "slice_file_name"])
    manifest.insert(0, "clip_id", range(1, len(manifest) + 1))
    return manifest.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="核对 UrbanSound8K 四类数据，并生成带标签和官方 fold 的清单。"
    )
    parser.add_argument(
        "--data-home", type=Path, default=DEFAULT_DATA_HOME, help="数据集目录"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="输出 CSV 清单路径"
    )
    args = parser.parse_args()

    manifest = build_manifest(args.data_home)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(f"清单已生成：{args.output}")
    print(f"音频总数：{len(manifest)}")
    print(f"缺失音频：0")
    print("\n按类别统计（1=鸣笛，0=非鸣笛）：")
    print(
        manifest.groupby(["class", "label"], sort=True)
        .size()
        .rename("数量")
        .to_string()
    )
    print("\n按 fold 和类别统计：")
    print(
        manifest.pivot_table(
            index="fold", columns="class", values="clip_id", aggfunc="count", fill_value=0
        ).to_string()
    )


if __name__ == "__main__":
    main()
