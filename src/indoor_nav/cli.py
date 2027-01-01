"""Unified command-line interface for the indoor_nav research prototype."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from indoor_nav.data.loaders import (
    DATASET_INSTRUCTIONS,
    discover_sessions,
    format_missing_dataset_message,
    load_canonical_session,
    load_raw_android_session,
)
from indoor_nav.data.preprocessing import preprocess_canonical_session, synchronize_raw_to_canonical
from indoor_nav.data.splits import split_sessions_by_group
from indoor_nav.data.synthetic import write_synthetic_dataset
from indoor_nav.data.validation import (
    check_split_leakage,
    validate_canonical_dataframe,
    validate_raw_dataframe,
)
from indoor_nav.data.windows import build_windows, concat_window_datasets
from indoor_nav.evaluation.metrics import aggregate_metrics, evaluate_trajectory
from indoor_nav.evaluation.plots import plot_pdr_diagnostics, plot_trajectories
from indoor_nav.evaluation.reports import generate_run_report
from indoor_nav.fusion.ekf import NavigationEKF
from indoor_nav.fusion.map_constraints import MapConstraintModel
from indoor_nav.fusion.particles import NavigationParticleFilter
from indoor_nav.fusion.sensor_updates import is_magnetometer_update_valid
from indoor_nav.mapping.alignment import compute_scale_from_reference
from indoor_nav.mapping.export import load_probabilistic_map, save_probabilistic_map
from indoor_nav.mapping.perspective import auto_detect_floorplan_corners, warp_perspective
from indoor_nav.mapping.probabilistic_map import ProbabilisticMap, create_synthetic_corridor_map
from indoor_nav.mapping.segmentation import segment_floorplan
from indoor_nav.mapping.vectorize import extract_door_candidates, extract_topological_nodes
from indoor_nav.pdr.estimator import run_pdr
from indoor_nav.sensors.orientation import tilt_compensated_heading, wrap_angle
from indoor_nav.utils.config import load_config, save_config
from indoor_nav.utils.logging import get_logger
from indoor_nav.utils.reproducibility import (
    create_run_dir,
    get_environment_info,
    get_git_commit,
    set_global_seed,
    write_json,
)

logger = get_logger("indoor_nav.cli")


def _record_run_metadata(
    run_id: str,
    run_dir: Path,
    cfg: dict[str, Any],
    model_name: str,
    dataset_name: str,
    is_synthetic: bool,
    session_splits: dict[str, list[str]] | None = None,
) -> None:
    save_config(cfg, run_dir / "config_resolved.yaml")
    meta = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "random_seed": int(cfg.get("project", {}).get("seed", 42)),
        "model_name": model_name,
        "dataset_name": dataset_name,
        "is_synthetic_demo": is_synthetic,
        "session_splits": session_splits or {},
        "environment": get_environment_info(),
    }
    write_json(meta, run_dir / "run_metadata.json")


def _load_processed_sessions(processed_dir: Path) -> list[tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any]]]:
    if not processed_dir.exists():
        return []
    out: list[tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any]]] = []
    for csv_path in sorted(processed_dir.glob("*.csv")):
        if csv_path.name.endswith("_gt.csv"):
            continue
        df = load_canonical_session(csv_path)
        gt_path = processed_dir / f"{csv_path.stem}_gt.csv"
        gt_df = pd.read_csv(gt_path) if gt_path.exists() else None
        meta_path = processed_dir / f"{csv_path.stem}_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        out.append((df, gt_df, meta))
    return out


def cmd_generate_synthetic(args: argparse.Namespace) -> int:
    dirs = write_synthetic_dataset(args.out, num_users=args.num_users, seed=args.seed)
    logger.info(
        "Generated %d SYNTHETIC software-test sessions under %s (NOT real experimental data).",
        len(dirs),
        args.out,
    )
    return 0


def cmd_validate_data(args: argparse.Namespace) -> int:
    root = Path(args.input)
    sessions = discover_sessions(root)
    if not sessions:
        print(format_missing_dataset_message("android", root))
        return 1

    reports = []
    any_failed = False
    for entry in sessions:
        adapter = entry["adapter"]
        path = Path(entry["path"])
        if adapter == "android":
            raw_df, _, _ = load_raw_android_session(path)
            rep = validate_raw_dataframe(raw_df, session_id=entry["session_id"])
        elif adapter == "canonical":
            df = load_canonical_session(path)
            rep = validate_canonical_dataframe(df, session_id=entry["session_id"])
        else:
            logger.info("Skipping direct raw validation for public adapter '%s': %s", adapter, path)
            continue
        reports.append(rep.to_dict())
        status = "PASS" if rep.passed else "FAIL"
        logger.info("[%s] %s | rows=%d | errors=%d | warnings=%d", status, rep.session_id, rep.num_rows, len(rep.errors), len(rep.warnings))
        for e in rep.errors:
            logger.error("  - %s", e)
        for w in rep.warnings:
            logger.warning("  - %s", w)
        if not rep.passed:
            any_failed = True

    if args.report:
        write_json({"reports": reports}, args.report)
        logger.info("Saved validation report to %s", args.report)
    return 1 if any_failed else 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    raw_dir = Path(args.input or cfg["paths"]["raw_data_dir"])
    proc_dir = Path(args.out or cfg["paths"]["processed_data_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    target_rate = float(cfg["data"]["target_rate_hz"])

    sessions = discover_sessions(raw_dir)
    if not sessions:
        print(format_missing_dataset_message("android", raw_dir))
        return 1

    count = 0
    for entry in sessions:
        if entry["adapter"] != "android":
            continue
        raw_df, meta, gt_df = load_raw_android_session(entry["path"])
        sync_df = synchronize_raw_to_canonical(raw_df, metadata=meta, target_rate_hz=target_rate)
        proc_df = preprocess_canonical_session(sync_df, cfg=cfg)
        rep = validate_canonical_dataframe(proc_df, gt_df=gt_df, session_id=entry["session_id"])
        if not rep.passed:
            logger.warning("Validation reported errors for %s: %s", entry["session_id"], rep.errors)

        sid = entry["session_id"]
        proc_df.to_csv(proc_dir / f"{sid}.csv", index=False)
        if gt_df is not None:
            gt_df.to_csv(proc_dir / f"{sid}_gt.csv", index=False)
        write_json(meta, proc_dir / f"{sid}_meta.json")
        count += 1
        logger.info("Preprocessed %s -> %s (%d rows)", sid, proc_dir / f"{sid}.csv", len(proc_df))

    if count == 0:
        print(format_missing_dataset_message("android", raw_dir))
        return 1
    return 0


def cmd_run_pdr(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    set_global_seed(int(cfg["project"]["seed"]))
    proc_dir = Path(args.processed or cfg["paths"]["processed_data_dir"])
    sessions = _load_processed_sessions(proc_dir)
    if not sessions:
        logger.error("No preprocessed sessions in %s. Run preprocess first.", proc_dir)
        return 1

    run_id, run_dir = create_run_dir(cfg["paths"]["runs_dir"], prefix="pdr")
    is_synth = any(bool(m.get("is_synthetic_demo", False)) for _, _, m in sessions)
    per_session: list[dict[str, Any]] = []

    for df, gt_df, meta in sessions:
        sid = str(df["session_id"].iloc[0])
        init_pose = (
            float(gt_df["x_m"].iloc[0]) if gt_df is not None else 0.0,
            float(gt_df["y_m"].iloc[0]) if gt_df is not None else 0.0,
            0.0,
        )
        steps_df, traj_df, diag = run_pdr(df, cfg=cfg, initial_pose=init_pose)
        metrics = evaluate_trajectory(
            traj_df,
            gt_df,
            align_mode=str(cfg["evaluation"]["align_mode"]),
            rte_windows_s=list(cfg["evaluation"]["rte_windows_s"]),
        )
        metrics["session_id"] = sid
        metrics["diagnostics"] = diag
        per_session.append(metrics)

        steps_df.to_csv(run_dir / f"{sid}_steps.csv", index=False)
        traj_df.to_csv(run_dir / f"{sid}_traj.csv", index=False)

        gt_xy = gt_df[["x_m", "y_m"]].to_numpy(dtype=float) if gt_df is not None else None
        plot_trajectories(
            {"PDR (estimated)": traj_df[["x_m", "y_m"]].to_numpy(dtype=float)},
            run_dir / "plots" / f"{sid}_pdr_traj.png",
            title=f"PDR Trajectory — {sid}" + (" [SYNTHETIC]" if is_synth else ""),
            gt_xy=gt_xy,
        )
        plot_pdr_diagnostics(
            traj_df["timestamp_s"].to_numpy(dtype=float),
            traj_df["accel_mag_dyn"].to_numpy(dtype=float),
            steps_df["timestamp_s"].to_numpy(dtype=float) if len(steps_df) else np.array([]),
            traj_df["heading_rad"].to_numpy(dtype=float),
            run_dir / "plots" / f"{sid}_pdr_diag.png",
            title=f"PDR Diagnostics — {sid}",
        )

    agg = aggregate_metrics(per_session)
    ds_label = "synthetic" if is_synth else str(sessions[0][2].get("dataset_name", "user_data"))
    _record_run_metadata(run_id, run_dir, cfg, "pdr", ds_label, is_synth)
    write_json({"aggregate": agg, "sessions": per_session}, run_dir / "metrics.json")
    generate_run_report(run_dir)
    logger.info("PDR run complete: %s | aggregate=%s", run_id, agg)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    try:
        from indoor_nav.models.inference import train_model
    except ImportError as exc:
        logger.error("PyTorch is required for neural model training: %s", exc)
        return 1

    cfg = load_config(args.config)
    set_global_seed(int(cfg["project"]["seed"]))
    proc_dir = Path(args.processed or cfg["paths"]["processed_data_dir"])
    sessions = _load_processed_sessions(proc_dir)
    if not sessions:
        logger.error("No preprocessed sessions found in %s.", proc_dir)
        return 1

    cfg.setdefault("model", {})["type"] = args.model
    feats = list(cfg["model"].get("input_features", ["lin_ax", "lin_ay", "lin_az", "gx", "gy", "gz"]))
    w_cfg = cfg["data"]["windowing"]
    fs_hz = float(cfg["data"]["target_rate_hz"])

    session_meta = [
        {
            "session_id": str(df["session_id"].iloc[0]),
            "user_split_id": str(df["user_split_id"].iloc[0]) if "user_split_id" in df.columns else str(df["session_id"].iloc[0]),
        }
        for df, _, _ in sessions
    ]
    splits = split_sessions_by_group(
        session_meta,
        group_key=str(cfg["data"]["splits"].get("group_by", "user_split_id")),
        train_ratio=float(cfg["data"]["splits"]["train_ratio"]),
        val_ratio=float(cfg["data"]["splits"]["val_ratio"]),
        test_ratio=float(cfg["data"]["splits"]["test_ratio"]),
        seed=int(cfg["project"]["seed"]),
    )
    leakage = check_split_leakage(splits["train"], splits["val"], splits["test"])
    if leakage:
        raise RuntimeError(f"Split leakage detected: {leakage}")

    train_wins, val_wins = [], []
    for df, gt_df, _ in sessions:
        if gt_df is None:
            continue
        sid = str(df["session_id"].iloc[0])
        wds = build_windows(
            df,
            gt_df,
            feature_names=feats,
            fs_hz=fs_hz,
            window_duration_s=float(w_cfg["window_duration_s"]),
            stride_s=float(w_cfg["stride_s"]),
            horizon_s=float(w_cfg["horizon_s"]),
        )
        if sid in splits["train"]:
            train_wins.append(wds)
        elif sid in splits["val"]:
            val_wins.append(wds)

    if not train_wins:
        logger.error("No labeled training windows found.")
        return 1

    train_ds = concat_window_datasets(train_wins)
    val_ds = concat_window_datasets(val_wins) if val_wins else None

    run_id, run_dir = create_run_dir(cfg["paths"]["runs_dir"], prefix=f"train_{args.model}")
    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / f"{args.model}_best.pt"
    result = train_model(
        train_ds,
        val_ds,
        cfg=cfg,
        checkpoint_path=ckpt_path,
        history_csv_path=run_dir / "training_history.csv",
    )
    is_synth = any(bool(m.get("is_synthetic_demo", False)) for _, _, m in sessions)
    ds_label = "synthetic" if is_synth else str(sessions[0][2].get("dataset_name", "user_data"))
    _record_run_metadata(run_id, run_dir, cfg, args.model, ds_label, is_synth, splits)
    write_json({"training": result, "splits": splits}, run_dir / "metrics.json")
    generate_run_report(run_dir)
    logger.info("Training finished: run_id=%s | best_val_loss=%.4f | ckpt=%s", run_id, result["best_val_loss"], ckpt_path)
    return 0


def cmd_process_floorplan(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else {}
    m_cfg = cfg.get("mapping", {})
    out_dir = Path(args.out or cfg.get("paths", {}).get("floorplans_processed_dir", "data/floorplans/processed"))

    if args.synthetic:
        pmap = create_synthetic_corridor_map(resolution_m_per_px=0.10, uncertain_wall_zone=True)
        topo = extract_topological_nodes(pmap.p_free > 0.6, resolution_m_per_px=pmap.resolution_m_per_px)
        saved = save_probabilistic_map(pmap, out_dir, topo_graph=topo, name=args.name)
        logger.info("Saved SYNTHETIC corridor map preview: %s", saved["preview"])
        return 0

    in_path = Path(args.input)
    if not in_path.exists():
        logger.error("Floor-plan image not found: %s", in_path)
        return 1

    try:
        import cv2  # type: ignore[import-not-found]

        image = cv2.imread(str(in_path))
        if image is None:
            raise ValueError(f"Failed to decode image: {in_path}")
    except ImportError:
        import matplotlib.image as mpimg

        arr = mpimg.imread(str(in_path))
        image = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8) if arr.dtype != np.uint8 else arr

    if args.corners:
        pts = np.asarray(json.loads(args.corners), dtype=np.float32)
        rectified, _ = warp_perspective(image, pts)
    else:
        detected = auto_detect_floorplan_corners(image)
        if detected is not None:
            rectified, _ = warp_perspective(image, detected)
            logger.info("Auto-detected outer floor-plan quadrilateral corners.")
        else:
            rectified = image
            logger.warning("No outer quadrilateral detected; using full image (manual corners recommended).")

    seg = segment_floorplan(rectified, cfg=m_cfg)
    if args.scale_distance_m and args.scale_pixels:
        p1, p2 = json.loads(args.scale_pixels)
        res = compute_scale_from_reference(tuple(p1), tuple(p2), float(args.scale_distance_m))
        scale_calibrated = True
    else:
        res = float(m_cfg.get("resolution_m_per_px", 0.05))
        scale_calibrated = False
        logger.warning(
            "No manual scale reference supplied; using default %.3f m/px. "
            "Do NOT assume metric accuracy until calibrated with --scale-pixels and --scale-distance-m.",
            res,
        )

    doors = extract_door_candidates(
        seg["wall_mask"],
        resolution_m_per_px=res,
        min_gap_m=float(m_cfg.get("door_min_gap_m", 0.65)),
        max_gap_m=float(m_cfg.get("door_max_gap_m", 1.85)),
    )
    topo = extract_topological_nodes(seg["free_mask"], resolution_m_per_px=res)
    pmap = ProbabilisticMap(
        p_free=seg["p_free"],
        p_occ=seg["p_occ"],
        p_unknown=seg["p_unknown"],
        resolution_m_per_px=res,
        origin_x_m=float(m_cfg.get("origin_x_m", 0.0)),
        origin_y_m=float(m_cfg.get("origin_y_m", 0.0)),
        rotation_rad=float(m_cfg.get("rotation_rad", 0.0)),
        metadata={
            "source_image": str(in_path),
            "scale_calibrated": scale_calibrated,
            "is_synthetic_demo": False,
            "review_required": True,
        },
    )
    saved = save_probabilistic_map(pmap, out_dir, topo_graph=topo, doors=doors, name=args.name)
    logger.info("Processed floor plan -> %s (%d door candidates, %d topo nodes)", saved["npz"], len(doors), len(topo["nodes"]))
    return 0


def cmd_run_fusion(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    set_global_seed(int(cfg["project"]["seed"]))
    proc_dir = Path(args.processed or cfg["paths"]["processed_data_dir"])
    sessions = _load_processed_sessions(proc_dir)
    if not sessions:
        logger.error("No preprocessed sessions found in %s.", proc_dir)
        return 1

    f_cfg = cfg.get("fusion", {})
    use_map = bool(f_cfg.get("use_map_constraints", False)) and (not args.no_map)
    prob_map: ProbabilisticMap | None = None
    if use_map:
        if args.map and Path(args.map).exists():
            prob_map = load_probabilistic_map(args.map)
        elif any(bool(m.get("is_synthetic_demo", False)) for _, _, m in sessions):
            prob_map = create_synthetic_corridor_map(resolution_m_per_px=0.10, uncertain_wall_zone=True)
            logger.info("Using synthetic corridor map for software demo.")
        else:
            logger.warning("Map constraints requested but no --map file provided; running without map.")

    mc_cfg = f_cfg.get("map_constraints", {})
    map_model = (
        MapConstraintModel(
            prob_map,
            wall_penalty_strength=float(mc_cfg.get("wall_penalty_strength", 3.5)),
            unknown_penalty_strength=float(mc_cfg.get("unknown_penalty_strength", 0.25)),
            free_bonus_strength=float(mc_cfg.get("free_bonus_strength", 0.15)),
            softening_confidence_floor=float(mc_cfg.get("softening_confidence_floor", 0.15)),
            check_line_of_sight=bool(mc_cfg.get("check_line_of_sight", True)),
            los_samples_per_step=int(mc_cfg.get("los_samples_per_step", 8)),
        )
        if prob_map is not None
        else None
    )

    run_id, run_dir = create_run_dir(cfg["paths"]["runs_dir"], prefix="fusion")
    is_synth = any(bool(m.get("is_synthetic_demo", False)) for _, _, m in sessions)
    per_session: list[dict[str, Any]] = []
    filter_type = str(args.filter or f_cfg.get("primary_filter", "particle")).lower()

    for df, gt_df, _ in sessions:
        sid = str(df["session_id"].iloc[0])
        init_x = float(gt_df["x_m"].iloc[0]) if gt_df is not None else 0.0
        init_y = float(gt_df["y_m"].iloc[0]) if gt_df is not None else 0.0
        steps_df, pdr_traj, _ = run_pdr(df, cfg=cfg, initial_pose=(init_x, init_y, 0.0))

        # Run chosen fusion filter over per-step PDR increments (clean fallback without trained weights)
        pf_cfg = f_cfg.get("particle", {})
        ekf_cfg = f_cfg.get("ekf", {})
        use_mag = bool(f_cfg.get("use_magnetometer", True))
        fixed_std = float(f_cfg.get("fixed_pos_std_m", 0.35))

        rows = [{"timestamp_s": float(df["timestamp_s"].iloc[0]), "x_m": init_x, "y_m": init_y, "yaw_rad": 0.0, "ess_ratio": 1.0}]
        covs = [np.eye(2) * (fixed_std ** 2)]

        if filter_type == "ekf":
            filt = NavigationEKF(
                init_xy=(init_x, init_y),
                init_pos_std_m=float(ekf_cfg.get("init_pos_std_m", 0.25)),
                init_yaw_std_rad=float(ekf_cfg.get("init_yaw_std_rad", 0.10)),
            )
            prev_yaw = 0.0
            for _, row in steps_df.iterrows():
                dxy = np.array([row["delta_x_m"], row["delta_y_m"]], dtype=float)
                dyaw = float(wrap_angle(float(row["heading_rad"]) - prev_yaw))
                prev_yaw = float(row["heading_rad"])
                filt.predict_displacement(
                    dxy,
                    delta_cov_2x2=np.eye(2) * (fixed_std ** 2 * 0.2),
                    delta_yaw_rad=dyaw,
                    yaw_std_rad=float(ekf_cfg.get("process_yaw_std_rad", 0.05)),
                )
                rows.append({"timestamp_s": float(row["timestamp_s"]), "x_m": float(filt.state.mean[0]), "y_m": float(filt.state.mean[1]), "yaw_rad": float(filt.state.mean[2]), "ess_ratio": 1.0})
                covs.append(filt.state.cov[:2, :2].copy())
        else:
            pf = NavigationParticleFilter(
                num_particles=int(pf_cfg.get("num_particles", 400)),
                init_xy=(init_x, init_y),
                init_pos_std_m=float(pf_cfg.get("init_pos_std_m", 0.25)),
                init_yaw_std_rad=float(pf_cfg.get("init_yaw_std_rad", 0.12)),
                resample_ess_ratio=float(pf_cfg.get("resample_ess_ratio", 0.5)),
                roughening_pos_std_m=float(pf_cfg.get("roughening_pos_std_m", 0.02)),
                seed=int(cfg["project"]["seed"]),
            )
            prev_yaw = 0.0
            for _, row in steps_df.iterrows():
                dxy = np.array([row["delta_x_m"], row["delta_y_m"]], dtype=float)
                dyaw = float(wrap_angle(float(row["heading_rad"]) - prev_yaw))
                prev_yaw = float(row["heading_rad"])
                pf.predict_displacement(
                    dxy,
                    delta_cov_2x2=np.eye(2) * (fixed_std ** 2 * 0.18),
                    delta_yaw_rad=dyaw,
                    motion_yaw_std_rad=float(pf_cfg.get("motion_yaw_std_rad", 0.05)),
                )
                if use_mag and {"mx", "my", "mz"}.issubset(df.columns):
                    idx = int(np.searchsorted(df["timestamp_s"].to_numpy(dtype=float), float(row["timestamp_s"])))
                    idx = min(idx, len(df) - 1)
                    mag_v = df[["mx", "my", "mz"]].iloc[idx].to_numpy(dtype=float)
                    mag_a = float(df["mag_accuracy"].iloc[idx]) if "mag_accuracy" in df.columns else None
                    if is_magnetometer_update_valid(mag_v, mag_a):
                        r = float(df["roll_rad"].iloc[idx]) if "roll_rad" in df.columns else 0.0
                        p = float(df["pitch_rad"].iloc[idx]) if "pitch_rad" in df.columns else 0.0
                        pf.update_heading(tilt_compensated_heading(mag_v, r, p), yaw_std_rad=float(pf_cfg.get("mag_yaw_std_rad", 0.25)))
                if map_model is not None:
                    pf.update_map(map_model)
                pf.resample_if_needed()
                est = pf.estimate()
                rows.append({"timestamp_s": float(row["timestamp_s"]), "x_m": est["x_m"], "y_m": est["y_m"], "yaw_rad": est["yaw_rad"], "ess_ratio": est["ess_ratio"]})
                covs.append(est["cov"])

        est_df = pd.DataFrame(rows)
        est_df.to_csv(run_dir / f"{sid}_fusion.csv", index=False)
        metrics = evaluate_trajectory(
            est_df,
            gt_df,
            align_mode=str(cfg["evaluation"]["align_mode"]),
            rte_windows_s=list(cfg["evaluation"]["rte_windows_s"]),
        )
        metrics["session_id"] = sid
        metrics["filter_type"] = filter_type
        metrics["map_constrained"] = map_model is not None
        per_session.append(metrics)

        plot_trajectories(
            {
                "PDR": pdr_traj[["x_m", "y_m"]].to_numpy(dtype=float),
                f"{filter_type.upper()} fusion": est_df[["x_m", "y_m"]].to_numpy(dtype=float),
            },
            run_dir / "plots" / f"{sid}_fusion.png",
            title=f"{filter_type.upper()} Fusion ({'Map' if map_model else 'No Map'}) — {sid}" + (" [SYNTHETIC]" if is_synth else ""),
            gt_xy=gt_df[["x_m", "y_m"]].to_numpy(dtype=float) if gt_df is not None else None,
            uncertainty_cov=np.asarray(covs),
            uncertainty_label=f"{filter_type.upper()} fusion",
            uncertainty_stride=max(1, len(est_df) // 10),
            occupancy_rgb=prob_map.to_rgb() if prob_map is not None else None,
            extent_m=prob_map.extent_m if prob_map is not None else None,
        )

    agg = aggregate_metrics(per_session)
    ds_label = "synthetic" if is_synth else str(sessions[0][2].get("dataset_name", "user_data"))
    _record_run_metadata(run_id, run_dir, cfg, f"fusion_{filter_type}", ds_label, is_synth)
    write_json({"aggregate": agg, "sessions": per_session}, run_dir / "metrics.json")
    generate_run_report(run_dir)
    logger.info("Fusion run complete: %s | map=%s | aggregate=%s", run_id, map_model is not None, agg)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    # Unified Phase 1 + Phase 2/3 baseline evaluation (PDR + optional fusion)
    pdr_args = argparse.Namespace(config=args.config, processed=args.processed)
    return cmd_run_pdr(pdr_args)


def cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else {"paths": {"runs_dir": "experiments/runs"}}
    run_dir = Path(cfg["paths"]["runs_dir"]) / args.run_id
    out = generate_run_report(run_dir)
    logger.info("Generated report: %s", out)
    return 0


def cmd_dataset_info(_: argparse.Namespace) -> int:
    for name, text in DATASET_INSTRUCTIONS.items():
        print(f"\n[{name.upper()}]\n{text}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indoor_nav",
        description="Uncertainty-aware smartphone inertial navigation & map-constrained fusion CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_syn = sub.add_parser("generate-synthetic", help="Generate synthetic software-test sensor sessions.")
    p_syn.add_argument("--out", default="data/raw/synthetic")
    p_syn.add_argument("--num-users", type=int, default=4)
    p_syn.add_argument("--seed", type=int, default=42)
    p_syn.set_defaults(func=cmd_generate_synthetic)

    p_info = sub.add_parser("dataset-info", help="Print instructions for obtaining public datasets.")
    p_info.set_defaults(func=cmd_dataset_info)

    p_val = sub.add_parser("validate-data", help="Validate raw or canonical sensor datasets.")
    p_val.add_argument("--input", default="data/raw")
    p_val.add_argument("--report", default=None)
    p_val.set_defaults(func=cmd_validate_data)

    p_pre = sub.add_parser("preprocess", help="Synchronize and preprocess raw Android sessions.")
    p_pre.add_argument("--config", default="configs/default.yaml")
    p_pre.add_argument("--input", default=None)
    p_pre.add_argument("--out", default=None)
    p_pre.set_defaults(func=cmd_preprocess)

    p_pdr = sub.add_parser("run-pdr", help="Run conventional PDR baseline.")
    p_pdr.add_argument("--config", default="configs/pdr.yaml")
    p_pdr.add_argument("--processed", default=None)
    p_pdr.set_defaults(func=cmd_run_pdr)

    p_tr = sub.add_parser("train", help="Train LSTM, TCN, or uncertainty-aware inertial model.")
    p_tr.add_argument("--model", choices=["lstm", "tcn", "uncertainty", "uncertainty_tcn", "uncertainty_lstm"], required=True)
    p_tr.add_argument("--config", default="configs/tcn.yaml")
    p_tr.add_argument("--processed", default=None)
    p_tr.set_defaults(func=cmd_train)

    p_ev = sub.add_parser("evaluate", help="Evaluate available baselines on processed sessions.")
    p_ev.add_argument("--config", default="configs/pdr.yaml")
    p_ev.add_argument("--processed", default=None)
    p_ev.set_defaults(func=cmd_evaluate)

    p_fp = sub.add_parser("process-floorplan", help="Rectify and convert a floor-plan photo to a probabilistic map.")
    p_fp.add_argument("--input", default="")
    p_fp.add_argument("--config", default="configs/map_fusion.yaml")
    p_fp.add_argument("--out", default=None)
    p_fp.add_argument("--name", default="floor_map")
    p_fp.add_argument("--corners", default=None, help="JSON list of 4 [x,y] corner coordinates.")
    p_fp.add_argument("--scale-pixels", default=None, help="JSON pair [[x1,y1],[x2,y2]] for known distance.")
    p_fp.add_argument("--scale-distance-m", type=float, default=None, help="Known corridor distance in metres.")
    p_fp.add_argument("--synthetic", action="store_true", help="Export synthetic corridor demo map.")
    p_fp.set_defaults(func=cmd_process_floorplan)

    p_fu = sub.add_parser("run-fusion", help="Run EKF or map-constrained particle filter fusion.")
    p_fu.add_argument("--config", default="configs/map_fusion.yaml")
    p_fu.add_argument("--processed", default=None)
    p_fu.add_argument("--map", default=None, help="Path to saved .npz probabilistic map.")
    p_fu.add_argument("--filter", choices=["ekf", "particle"], default=None)
    p_fu.add_argument("--no-map", action="store_true")
    p_fu.set_defaults(func=cmd_run_fusion)

    p_rep = sub.add_parser("report", help="Generate Markdown report for a saved run ID.")
    p_rep.add_argument("--run-id", required=True)
    p_rep.add_argument("--config", default="configs/default.yaml")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
