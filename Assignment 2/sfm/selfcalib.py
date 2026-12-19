"""Focal length self-calibration from fundamental matrices, based on Mendonca & Cipolla (1999).

With the principal point at the image center and square pixels, E = K^T F K must have two
equal singular values. We grid-search the focal length that minimizes the median, over many
image pairs with enough parallax, of the squared normalized gap between those singular values.
"""
import cv2
import numpy as np

from .geometry import homography_ransac

MAX_PAIRS = 60


def _pairs_for_calibration(rec, min_inliers, max_h_ratio):
    out = []
    for (i, j), m in sorted(rec.matches.items(), key=lambda kv: -len(kv[1])):
        if len(m) < min_inliers:
            continue
        uv1, uv2 = rec.views[i].uv[m[:, 0]], rec.views[j].uv[m[:, 1]]
        _, h_mask = homography_ransac(uv1, uv2, 4.0)
        if h_mask is None or h_mask.mean() > max_h_ratio:
            continue  # rotation-only / planar pairs carry no focal information
        F, _ = cv2.findFundamentalMat(uv1, uv2, cv2.FM_LMEDS)
        if F is None or F.shape != (3, 3):
            continue
        out.append(F)
        if len(out) >= MAX_PAIRS:
            break
    return out


def focal_cost(Fs, f, cx, cy):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    costs = []
    for F in Fs:
        s = np.linalg.svd(K.T @ F @ K, compute_uv=False)
        costs.append(((s[0] - s[1]) / (s[0] + s[1])) ** 2)
    return float(np.median(costs))


def estimate_focal(rec, min_inliers=100, max_h_ratio=0.8, log=print):
    """Return (focal, details) or (None, details) if no pair is informative."""
    cam = rec.camera
    Fs = _pairs_for_calibration(rec, min_inliers, max_h_ratio)
    if len(Fs) < 3:
        log(f"  self-calibration skipped: only {len(Fs)} informative pairs")
        return None, {"pairs": len(Fs)}
    side = max(cam.width, cam.height)
    grid = side * np.exp(np.linspace(np.log(0.3), np.log(3.0), 200))
    costs = np.array([focal_cost(Fs, f, cam.cx, cam.cy) for f in grid])
    k = int(np.argmin(costs))
    # Local refinement around the best grid value.
    fine = np.linspace(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)], 50)
    fine_costs = [focal_cost(Fs, f, cam.cx, cam.cy) for f in fine]
    f_best = float(fine[int(np.argmin(fine_costs))])
    at_edge = k in (0, len(grid) - 1)
    contrast = float(np.median(costs) / (costs[k] + 1e-12))
    details = {"pairs": len(Fs), "focal": f_best, "at_grid_edge": at_edge, "contrast": contrast,
               "grid": grid.tolist(), "costs": costs.tolist()}
    if at_edge:
        log(f"  self-calibration unreliable (minimum at grid edge, f={f_best:.1f})")
        return None, details
    log(f"  self-calibrated focal {f_best:.1f} px from {len(Fs)} pairs "
        f"(= {f_best / side:.2f} x max side, cost contrast {contrast:.1f})")
    return f_best, details
