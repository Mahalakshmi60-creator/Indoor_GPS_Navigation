"""Floor-plan photograph validation, perspective correction, and homography."""

from __future__ import annotations

import numpy as np


def order_quad_corners(corners: np.ndarray) -> np.ndarray:
    """Order four 2D points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]     # top-left
    ordered[2] = pts[np.argmax(s)]     # bottom-right
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def _compute_homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform (DLT) homography from 4 point correspondences (NumPy fallback)."""
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        a.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    a_mat = np.asarray(a, dtype=float)
    _, _, vt = np.linalg.svd(a_mat)
    h = vt[-1].reshape(3, 3)
    return h / (h[2, 2] if abs(h[2, 2]) > 1e-12 else 1.0)


def _warp_perspective_numpy(image: np.ndarray, h_src_to_dst: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Nearest/bilinear pure-NumPy perspective warp fallback when OpenCV is unavailable."""
    h_inv = np.linalg.inv(h_src_to_dst)
    ys, xs = np.mgrid[0:out_h, 0:out_w]
    ones = np.ones_like(xs, dtype=float)
    coords = np.stack([xs.ravel(), ys.ravel(), ones.ravel()], axis=0)
    src_coords = h_inv @ coords
    denom = np.where(np.abs(src_coords[2]) > 1e-9, src_coords[2], 1e-9)
    sx = np.rint(src_coords[0] / denom).astype(int).reshape(out_h, out_w)
    sy = np.rint(src_coords[1] / denom).astype(int).reshape(out_h, out_w)

    in_bounds = (sx >= 0) & (sx < image.shape[1]) & (sy >= 0) & (sy < image.shape[0])
    out_shape = (out_h, out_w) if image.ndim == 2 else (out_h, out_w, image.shape[2])
    out = np.full(out_shape, 255, dtype=image.dtype)
    out[in_bounds] = image[sy[in_bounds], sx[in_bounds]]
    return out


def warp_perspective(
    image: np.ndarray,
    corners: np.ndarray,
    output_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rectify a quadrilateral floor-plan region defined by four corner points.

    Uses OpenCV ``getPerspectiveTransform`` + ``warpPerspective`` when installed, and
    falls back to an equivalent NumPy DLT warp for headless test environments.

    Returns:
        rectified_image, homography_3x3
    """
    src = order_quad_corners(corners)
    if output_size is None:
        w_top = float(np.linalg.norm(src[1] - src[0]))
        w_bot = float(np.linalg.norm(src[2] - src[3]))
        h_left = float(np.linalg.norm(src[3] - src[0]))
        h_right = float(np.linalg.norm(src[2] - src[1]))
        out_w = max(32, int(round(max(w_top, w_bot))))
        out_h = max(32, int(round(max(h_left, h_right))))
    else:
        out_w, out_h = int(output_size[0]), int(output_size[1])

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)

    try:
        import cv2  # type: ignore[import-not-found]

        homography = cv2.getPerspectiveTransform(src, dst)
        rectified = cv2.warpPerspective(image, homography, (out_w, out_h), borderValue=255)
        return rectified, homography.astype(float)
    except ImportError:
        homography = _compute_homography_dlt(src, dst)
        rectified = _warp_perspective_numpy(image, homography, out_w, out_h)
        return rectified, homography.astype(float)


def auto_detect_floorplan_corners(image: np.ndarray) -> np.ndarray | None:
    """Attempt automatic detection of the outer quadrilateral boundary of a floor-plan photo.

    Returns None when OpenCV is unavailable or no reliable quadrilateral is found; callers
    should fall back to manual four-corner selection or full-image bounds.
    """
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_area = float(gray.shape[0] * gray.shape[1])
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = float(cv2.contourArea(cnt))
        if area < 0.20 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return order_quad_corners(approx.reshape(4, 2))
    return None
