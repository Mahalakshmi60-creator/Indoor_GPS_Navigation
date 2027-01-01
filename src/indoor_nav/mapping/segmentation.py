"""Classical wall, corridor, and ambiguous-region segmentation from rectified floor plans."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label


def segment_floorplan(
    image: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Segment a rectified floor-plan image into wall, free, and uncertain masks.

    Returns dictionary containing:
        - ``gray``: Grayscale image (H, W) uint8
        - ``wall_mask``: Boolean mask of detected walls
        - ``free_mask``: Boolean mask of confidently traversable space
        - ``uncertain_mask``: Boolean mask around ambiguous boundaries/clutter
        - ``p_free``, ``p_occ``, ``p_unknown``: Normalized probabilistic layers summing to 1
    """
    cfg = cfg or {}
    min_wall_area = int(cfg.get("min_wall_area_px", 40))
    wall_dilate = int(cfg.get("wall_thickness_dilation_px", 1))
    clahe_clip = float(cfg.get("clahe_clip_limit", 2.0))
    block_size = int(cfg.get("adaptive_block_size", 31))
    if block_size % 2 == 0:
        block_size += 1
    c_val = int(cfg.get("adaptive_c", 11))

    try:
        import cv2  # type: ignore[import-not-found]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Adaptive threshold marks dark strokes (walls) as 255.
        bin_walls = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            c_val,
        )
        # Combine with absolute dark mask to catch thick solid walls whose centers are uniform dark.
        dark_mask = (gray < 95).astype(np.uint8) * 255
        raw_walls = cv2.bitwise_or(bin_walls, dark_mask) > 0
    except ImportError:
        if image.ndim == 3:
            gray = np.mean(image[..., :3], axis=2).astype(np.uint8)
        else:
            gray = np.clip(image, 0, 255).astype(np.uint8)
        local_mean = gaussian_filter(gray.astype(float), sigma=6.0)
        raw_walls = (gray.astype(float) < (local_mean - 18.0)) | (gray < 100)

    # Remove tiny noise specks
    labeled, num_feat = label(raw_walls)
    if num_feat > 0:
        sizes = np.bincount(labeled.ravel())
        keep = sizes >= min_wall_area
        keep[0] = False
        wall_mask = keep[labeled]
    else:
        wall_mask = raw_walls

    if wall_dilate > 0:
        wall_mask = binary_dilation(wall_mask, iterations=wall_dilate)

    # Mid-tone ambiguous pixels (hatching, faint lines, shadows) stay uncertain
    ambiguous = (~wall_mask) & (gray >= 95) & (gray <= 195)
    # Border halo around walls reflects wall-position uncertainty from photo rectification
    wall_halo = binary_dilation(wall_mask, iterations=2) & (~wall_mask)
    uncertain_mask = ambiguous | wall_halo

    free_mask = (~wall_mask) & (~uncertain_mask)
    # Slightly erode free mask margin to avoid marking single-pixel gaps inside noise as free
    if np.any(free_mask):
        shrunk = binary_erosion(free_mask, iterations=1)
        uncertain_mask = uncertain_mask | (free_mask & (~shrunk))
        free_mask = shrunk

    # Soft probabilistic layers summing to 1 at every pixel
    p_occ = np.where(wall_mask, 0.90, np.where(uncertain_mask, 0.30, 0.03)).astype(np.float32)
    p_unk = np.where(uncertain_mask, 0.50, np.where(wall_mask, 0.07, 0.05)).astype(np.float32)
    p_free = np.clip(1.0 - p_occ - p_unk, 0.0, 1.0).astype(np.float32)

    # Renormalize strictly
    s = p_occ + p_unk + p_free
    p_occ /= s
    p_unk /= s
    p_free /= s

    return {
        "gray": gray,
        "wall_mask": wall_mask,
        "free_mask": free_mask,
        "uncertain_mask": uncertain_mask,
        "p_free": p_free,
        "p_occ": p_occ,
        "p_unknown": p_unk,
    }
