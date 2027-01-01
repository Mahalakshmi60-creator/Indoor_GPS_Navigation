"""2D trajectory alignment (origin, origin+yaw, and SE(2) Umeyama)."""

from __future__ import annotations

import numpy as np


def align_trajectory(
    est_xy: np.ndarray,
    gt_xy: np.ndarray,
    mode: str = "origin_yaw",
) -> tuple[np.ndarray, dict[str, float]]:
    """Align an estimated 2D trajectory ``(N, 2)`` to ground truth ``(N, 2)``.

    Modes:
        - ``none``: No transformation applied.
        - ``origin``: Translate so initial estimated point matches initial ground truth.
        - ``origin_yaw``: Translate origin and rotate by initial heading difference.
        - ``se2``: Rigid 2D least-squares (Procrustes/Umeyama without scaling).
    """
    est = np.asarray(est_xy, dtype=float)
    gt = np.asarray(gt_xy, dtype=float)
    if est.shape != gt.shape or est.ndim != 2 or est.shape[1] != 2:
        raise ValueError(f"Expected matching (N, 2) arrays, got {est.shape} and {gt.shape}.")
    if len(est) == 0:
        return est.copy(), {"yaw_rad": 0.0, "tx_m": 0.0, "ty_m": 0.0}

    m = mode.lower()
    if m == "none":
        return est.copy(), {"yaw_rad": 0.0, "tx_m": 0.0, "ty_m": 0.0}

    if m == "origin":
        t = gt[0] - est[0]
        return est + t, {"yaw_rad": 0.0, "tx_m": float(t[0]), "ty_m": float(t[1])}

    if m == "origin_yaw":
        est0 = est - est[0]
        gt0 = gt - gt[0]
        # Use first non-trivial displacement vector to estimate yaw offset
        norms = np.linalg.norm(est0, axis=1)
        gt_norms = np.linalg.norm(gt0, axis=1)
        cand = np.flatnonzero((norms > 0.5) & (gt_norms > 0.5))
        if len(cand) == 0:
            yaw = 0.0
        else:
            idx = int(cand[0])
            yaw = float(np.arctan2(gt0[idx, 1], gt0[idx, 0]) - np.arctan2(est0[idx, 1], est0[idx, 0]))
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=float)
        aligned = (rot @ est0.T).T + gt[0]
        return aligned, {"yaw_rad": yaw, "tx_m": float(gt[0, 0]), "ty_m": float(gt[0, 1])}

    if m == "se2":
        mu_e = np.mean(est, axis=0)
        mu_g = np.mean(gt, axis=0)
        e_c = est - mu_e
        g_c = gt - mu_g
        cov = g_c.T @ e_c
        u, _, vt = np.linalg.svd(cov)
        rot = u @ vt
        if np.linalg.det(rot) < 0:
            u[:, -1] *= -1
            rot = u @ vt
        t = mu_g - rot @ mu_e
        aligned = (rot @ est.T).T + t
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return aligned, {"yaw_rad": yaw, "tx_m": float(t[0]), "ty_m": float(t[1])}

    raise ValueError(f"Unknown alignment mode '{mode}'. Choose from: none, origin, origin_yaw, se2.")
