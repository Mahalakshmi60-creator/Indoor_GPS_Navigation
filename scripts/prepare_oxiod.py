"""Convert real OxIOD 2.0 syn/ IMU+GT pairs directly from the official zip archive.

Produces canonical 50 Hz session tables + separate ground truth + metadata in
``data/processed_oxiod/`` tagged ``is_synthetic_demo: false``.
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from indoor_nav.data.loaders import adapt_oxiod_syn_dataframes
from indoor_nav.data.validation import validate_canonical_dataframe
from indoor_nav.utils.logging import get_logger
from indoor_nav.utils.reproducibility import write_json

logger = get_logger("prepare_oxiod")

# Balanced default subset covering placements (RQ2), users (RQ1/RQ2), devices, and large scale.
DEFAULT_QUOTAS: dict[str, int] = {
    "handheld/data1": 3,
    "pocket/data1": 3,
    "handbag/data1": 3,
    "trolley/data1": 2,
    "multi users/user2": 3,
    "multi users/user3": 3,
    "multi users/user4": 3,
    "multi users/user5": 3,
    "multi devices/iPhone 5": 2,
    "multi devices/iPhone 6": 2,
    "multi devices/nexus 5": 2,
    "large scale/floor1": 2,
    "large scale/floor4": 2,
}


def _infer_meta(subset: str, idx: str) -> dict[str, Any]:
    parts = subset.split("/")
    top, sub = parts[0], parts[1]
    placement = "handheld"
    user_split_id = "oxiod_user1"
    device = "oxiod_iphone7p"
    building = "oxiod_vicon"
    floor_id = 0

    if top in ("handheld", "pocket", "handbag", "trolley", "running", "slow walking"):
        placement = "hand" if top == "handheld" else ("bag" if top == "handbag" else top)
        user_split_id = "oxiod_user1"
    elif top == "multi users":
        placement = "hand"
        user_split_id = f"oxiod_{sub.replace(' ', '')}"
    elif top == "multi devices":
        placement = "hand"
        device = f"oxiod_{sub.lower().replace(' ', '')}"
        user_split_id = f"oxiod_dev_{sub.lower().replace(' ', '')}"
    elif top == "large scale":
        placement = "hand"
        building = "oxiod_largescale"
        floor_id = 1 if "1" in sub else 4
        user_split_id = f"oxiod_ls_{sub.replace(' ', '')}"

    sid = f"oxiod_{top.replace(' ', '')}_{sub.replace(' ', '').lower()}_{idx}"
    return {
        "session_id": sid,
        "user_split_id": user_split_id,
        "placement": placement,
        "device_id_alias": device,
        "building_id": building,
        "floor_id": floor_id,
        "gt_source": "oxiod_tango" if top == "large scale" else "oxiod_vicon",
    }


def prepare_oxiod(
    zip_path: Path,
    out_dir: Path,
    target_rate_hz: float = 50.0,
    convert_all: bool = False,
    max_per_subset: int | None = None,
) -> dict[str, Any]:
    if not zip_path.exists():
        raise FileNotFoundError(f"OxIOD zip not found: {zip_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove old files only if needed? Leave existing untouched unless overwritten by same session_id.
    converted: list[dict[str, Any]] = []
    skipped = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and n.lower().endswith(".csv") and "/syn/" in n]
        name_set = set(names)
        pairs_by_subset: dict[str, list[tuple[str, str, str]]] = {}
        for n in sorted(names):
            m = re.match(r"^[^/]+/([^/]+/[^/]+)/syn/imu(\d+)\.csv$", n)
            if not m:
                continue
            subset, idx = m.group(1), m.group(2)
            prefix = n.rsplit("imu", 1)[0]
            gt_vi = f"{prefix}vi{idx}.csv"
            gt_tg = f"{prefix}tango{idx}.csv"
            gt = gt_vi if gt_vi in name_set else (gt_tg if gt_tg in name_set else None)
            if gt:
                pairs_by_subset.setdefault(subset, []).append((idx, n, gt))

        for subset in sorted(pairs_by_subset.keys()):
            items = sorted(pairs_by_subset[subset], key=lambda x: int(x[0]))
            if not convert_all:
                if max_per_subset is not None:
                    limit = max_per_subset
                else:
                    limit = DEFAULT_QUOTAS.get(subset, 0)
                if limit <= 0:
                    continue
                items = items[:limit]

            for idx, imu_name, gt_name in items:
                meta = _infer_meta(subset, idx)
                sid = meta["session_id"]
                try:
                    with zf.open(imu_name) as f_imu:
                        imu_df = pd.read_csv(f_imu, header=None)
                    with zf.open(gt_name) as f_gt:
                        gt_raw_df = pd.read_csv(f_gt, header=None)

                    canon, gt_df = adapt_oxiod_syn_dataframes(
                        imu_df,
                        gt_raw_df,
                        session_id=sid,
                        user_split_id=meta["user_split_id"],
                        placement=meta["placement"],
                        device_id_alias=meta["device_id_alias"],
                        building_id=meta["building_id"],
                        floor_id=meta["floor_id"],
                        source_hz=100.0,
                        target_rate_hz=target_rate_hz,
                        gt_source=meta["gt_source"],
                    )
                    rep = validate_canonical_dataframe(canon, gt_df=gt_df, session_id=sid)
                    if not rep.passed:
                        logger.warning("Skipping %s due to validation errors: %s", sid, rep.errors)
                        skipped += 1
                        continue

                    canon.to_csv(out_dir / f"{sid}.csv", index=False)
                    gt_df.to_csv(out_dir / f"{sid}_gt.csv", index=False)
                    meta_out = {
                        **meta,
                        "source_zip": zip_path.name,
                        "source_imu": imu_name,
                        "source_gt": gt_name,
                        "subset": subset,
                        "target_rate_hz": target_rate_hz,
                        "num_rows": len(canon),
                        "duration_s": round(float(canon["timestamp_s"].iloc[-1]), 2),
                        "has_barometer": False,
                        "is_synthetic_demo": False,
                        "dataset_name": "oxiod_2.0",
                    }
                    write_json(meta_out, out_dir / f"{sid}_meta.json")
                    converted.append(meta_out)
                    logger.info(
                        "Converted %-36s | rows=%5d | dur=%5.1fs | user=%s | placement=%s",
                        sid,
                        len(canon),
                        meta_out["duration_s"],
                        meta["user_split_id"],
                        meta["placement"],
                    )
                except Exception as exc:
                    logger.warning("Failed on %s (%s): %s", sid, imu_name, exc)
                    skipped += 1

    summary = {
        "dataset_name": "oxiod_2.0",
        "is_synthetic_demo": False,
        "target_rate_hz": target_rate_hz,
        "num_converted": len(converted),
        "num_skipped": skipped,
        "total_duration_s": round(sum(c["duration_s"] for c in converted), 2),
        "sessions": [c["session_id"] for c in converted],
    }
    write_json(summary, out_dir / "_manifest.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare canonical OxIOD 2.0 sessions from zip.")
    parser.add_argument("--zip", default="data/raw/Oxford Inertial Odometry Dataset_2.0.zip")
    parser.add_argument("--out", default="data/processed_oxiod")
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--all", action="store_true", help="Convert all 160 matched syn/ pairs.")
    parser.add_argument("--max-per-subset", type=int, default=None)
    args = parser.parse_args()

    summary = prepare_oxiod(
        zip_path=Path(args.zip),
        out_dir=Path(args.out),
        target_rate_hz=args.rate_hz,
        convert_all=args.all,
        max_per_subset=args.max_per_subset,
    )
    logger.info(
        "Done! Converted %d real OxIOD sessions (%.1f min total), skipped %d -> %s",
        summary["num_converted"],
        summary["total_duration_s"] / 60.0,
        summary["num_skipped"],
        args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
