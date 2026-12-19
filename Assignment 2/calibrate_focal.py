"""Focal length of the video mode from checkerboard frames, using the SfM camera model.

    python extract_frames.py checkerboard.mov --out outputs/checkerboard/images --step 60 --ext jpg
    python calibrate_focal.py outputs/checkerboard/images --out outputs/checkerboard/calibration.json

Principal point fixed at the image center, fx = fy, radial k1 only (SIMPLE_RADIAL), so the
result can be passed directly as run_sfm.py --focal. Corners come from OpenCV's checkerboard
detector (as in Assignment 1); the calibration itself is our own: Zhang's closed form restricted
to the unknown focal length, followed by SciPy least squares. The bootstrap gives its spread.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from sfm.geometry import homography_dlt, matrix_to_rvec, rvec_to_matrix

PATTERN = (13, 9)  # inner corners (columns, rows), same board as Assignment 1
DETECT_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)


def board_points():
    """Corner coordinates on the board plane in square units (Z = 0)."""
    return np.mgrid[:PATTERN[0], :PATTERN[1]].T.reshape(-1, 2).astype(np.float64)


def detect(paths):
    """Checkerboard corners refined to sub-pixel accuracy (window from the corner spacing)."""
    imgs, used, size = [], [], None
    for p in paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, PATTERN, DETECT_FLAGS)
        if not ok:
            continue
        grid = corners.reshape(PATTERN[1], PATTERN[0], 2)
        spacing = min(np.linalg.norm(np.diff(grid, axis=1), axis=2).min(),
                      np.linalg.norm(np.diff(grid, axis=0), axis=2).min())
        win = int(np.clip(round(0.3 * spacing), 3, 15))
        corners = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), SUBPIX_CRITERIA)
        imgs.append(corners.reshape(-1, 2).astype(np.float64))
        used.append(p.name)
    return imgs, used, size


def init_from_homographies(Hs, center):
    """Zhang's constraints with zero skew, unit aspect and known principal point.

    With image coordinates centred at the principal point, B = K^-T K^-1 = diag(w, w, 1) with
    w = 1/f^2, and the orthonormality of r1, r2 gives two equations per view that are linear in w.
    """
    T = np.array([[1, 0, -center[0]], [0, 1, -center[1]], [0, 0, 1.0]])
    a, c = [], []
    for H in Hs:
        h = T @ H
        h1, h2 = h[:, 0], h[:, 1]
        a += [h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2]
        c += [h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2]
    a, c = np.array(a), np.array(c)
    w = -np.dot(a, c) / np.dot(a, a)
    if w <= 0:
        raise ValueError("Closed-form focal estimate is not positive")
    f = 1.0 / np.sqrt(w)
    K_inv = np.linalg.inv(np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1.0]]))
    poses = []
    for H in Hs:
        q = K_inv @ H
        lam = 1.0 / np.linalg.norm(q[:, 0])
        if q[2, 2] * lam < 0:
            lam = -lam  # board in front of the camera
        r1, r2, t = lam * q[:, 0], lam * q[:, 1], lam * q[:, 2]
        U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt  # closest rotation
        poses.append(np.concatenate([matrix_to_rvec(R), t]))
    return f, poses


def residuals(p, board, imgs, center):
    f, k1 = p[0], p[1]
    X = np.hstack([board, np.zeros((len(board), 1))])
    out = []
    for v, uv in enumerate(imgs):
        rvec, t = p[2 + 6 * v:5 + 6 * v], p[5 + 6 * v:8 + 6 * v]
        Xc = X @ rvec_to_matrix(rvec).T + t
        xn = Xc[:, :2] / Xc[:, 2:3]
        xd = xn * (1.0 + k1 * np.sum(xn ** 2, axis=1, keepdims=True))
        out.append(f * xd + center - uv)
    return np.concatenate(out).ravel()


def calibrate(imgs, size):
    """(f, k1, RMS over all corners) for the SIMPLE_RADIAL model."""
    board = board_points()
    center = np.array(size, np.float64) / 2.0
    Hs = [homography_dlt(board, uv) for uv in imgs]
    f0, poses = init_from_homographies(Hs, center)
    sol = least_squares(residuals, np.concatenate([[f0, 0.0], *poses]), method="lm",
                        args=(board, imgs, center), x_scale="jac")
    rms = float(np.sqrt(np.mean(np.sum(sol.fun.reshape(-1, 2) ** 2, axis=1))))
    return float(sol.x[0]), float(sol.x[1]), rms, float(f0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap", type=int, default=30)
    a = ap.parse_args()

    paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    imgs, used, size = detect(paths)
    if len(used) < 5:
        raise SystemExit(f"Checkerboard found in only {len(used)} images")
    f, k1, rms, f0 = calibrate(imgs, size)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(a.bootstrap):
        idx = rng.choice(len(imgs), len(imgs), replace=True)
        boot.append(calibrate([imgs[i] for i in idx], size)[0])
    pts = np.concatenate(imgs)
    coverage = np.linalg.norm((pts - np.array(size) / 2) / (size[0] / 2), axis=1)

    res = {"focal_px": f, "k1": k1, "rms_px": rms, "focal_closed_form_px": f0,
           "bootstrap_std_px": float(np.std(boot)), "images_used": len(used), "images_total": len(paths),
           "image_size": list(size), "corner_radius_max_fraction": float(coverage.max()), "used": used}
    print(f"f = {f:.1f} px (closed form {f0:.1f}, bootstrap std {np.std(boot):.1f}), k1 = {k1:+.4f}, "
          f"RMS {rms:.3f} px, {len(used)}/{len(paths)} images, corners reach {coverage.max():.0%} of half-width")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as fp:
            json.dump(res, fp, indent=2)


if __name__ == "__main__":
    main()
