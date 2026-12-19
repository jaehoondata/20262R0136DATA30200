"""Triangulation, PnP and projection helpers implemented with NumPy/SciPy."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rvec_to_matrix(rvec):
    return Rotation.from_rotvec(rvec).as_matrix()


def matrix_to_rvec(R):
    return Rotation.from_matrix(R).as_rotvec()


def camera_center(R, t):
    return -R.T @ t


def project(X, R, t, cam):
    """World points -> pixels and depths for one pose."""
    Xc = X @ R.T + t
    z = Xc[:, 2]
    xn = Xc[:, :2] / z[:, None]
    return cam.to_pixels(xn), z


def reprojection_errors(X, uv, R, t, cam):
    """Pixel errors; points behind the camera get +inf."""
    proj, z = project(X, R, t, cam)
    err = np.linalg.norm(proj - uv, axis=1)
    err[z <= 0] = np.inf
    return err


# ----------------------------------------------------------------- triangulation

def triangulate_two_view(pose1, pose2, xn1, xn2):
    """Batched linear (DLT) triangulation from normalized coordinates (N,2)."""
    P1 = np.hstack([pose1[0], np.reshape(pose1[1], (3, 1))])
    P2 = np.hstack([pose2[0], np.reshape(pose2[1], (3, 1))])
    A = np.stack([
        xn1[:, 0:1] * P1[2] - P1[0],
        xn1[:, 1:2] * P1[2] - P1[1],
        xn2[:, 0:1] * P2[2] - P2[0],
        xn2[:, 1:2] * P2[2] - P2[1],
    ], axis=1)  # (N, 4, 4)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[:, -1]
    return Xh[:, :3] / Xh[:, 3:4]


def triangulate_multiview(poses, xns):
    """Linear (DLT) triangulation of one point seen in several views."""
    rows = []
    for (R, t), x in zip(poses, xns):
        P = np.hstack([R, t[:, None]])
        rows.append(x[0] * P[2] - P[0])
        rows.append(x[1] * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    Xh = Vt[-1]
    return Xh[:3] / Xh[3]


def triangulation_angle(C1, C2, X):
    """Angle (deg) between the two viewing rays of each point; C may be (3,) or (N,3)."""
    r1 = X - C1
    r2 = X - C2
    cos = np.sum(r1 * r2, axis=-1) / (np.linalg.norm(r1, axis=-1) * np.linalg.norm(r2, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def max_triangulation_angle(centers, X):
    """Largest pairwise ray angle (deg) of a point observed from several centers."""
    rays = X - centers
    rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-12
    cos = np.clip(rays @ rays.T, -1.0, 1.0)
    return np.degrees(np.arccos(cos.min()))


# ----------------------------------------------------------------- homography

def _normalize_2d(x):
    """Similarity T moving points to zero mean and mean distance sqrt(2) (normalized DLT)."""
    mu = x.mean(axis=0)
    s = np.sqrt(2.0) / (np.mean(np.linalg.norm(x - mu, axis=1)) + 1e-12)
    T = np.array([[s, 0, -s * mu[0]], [0, s, -s * mu[1]], [0, 0, 1.0]])
    return (x - mu) * s, T


def _has_collinear_triple(x, tol=1e-6):
    """True if any three of the (normalized) points are collinear."""
    n = len(x)
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                d1, d2 = x[b] - x[a], x[c] - x[a]
                if abs(d1[0] * d2[1] - d1[1] * d2[0]) <= tol * (np.abs(d1).sum() + np.abs(d2).sum()):
                    return True
    return False


def homography_dlt(x1, x2):
    """Homography x2 ~ H x1 from >= 4 correspondences (normalized DLT), or None."""
    n1, T1 = _normalize_2d(x1)
    n2, T2 = _normalize_2d(x2)
    n = len(x1)
    if n == 4 and (_has_collinear_triple(n1) or _has_collinear_triple(n2)):
        return None  # degenerate minimal sample
    A = np.zeros((2 * n, 9))
    p = np.hstack([n1, np.ones((n, 1))])
    A[0::2, 0:3] = p
    A[0::2, 6:9] = -n2[:, 0:1] * p
    A[1::2, 3:6] = p
    A[1::2, 6:9] = -n2[:, 1:2] * p
    _, S, Vt = np.linalg.svd(A)
    if n == 4 and S[-1] < 1e-9 * S[0]:
        return None  # rank-deficient 8x9 system: solution not unique
    H = np.linalg.inv(T2) @ Vt[-1].reshape(3, 3) @ T1
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else None


def homography_transfer_errors(H, x1, x2):
    """Pixel distance between x2 and H x1 (one-way transfer error)."""
    p = np.hstack([x1, np.ones((len(x1), 1))]) @ H.T
    w = p[:, 2]
    err = np.full(len(x1), np.inf)
    ok = np.abs(w) > 1e-12
    err[ok] = np.linalg.norm(p[ok, :2] / w[ok, None] - x2[ok], axis=1)
    return err


def homography_ransac(x1, x2, threshold_px=4.0, max_iters=2000, confidence=0.995, rng=None):
    """RANSAC over 4-point DLT homographies; returns (H, inlier mask) or (None, None)."""
    rng = np.random.default_rng(0) if rng is None else rng
    x1 = np.asarray(x1, np.float64)
    x2 = np.asarray(x2, np.float64)
    n = len(x1)
    if n < 4:
        return None, None
    best, best_count, n_iters, it = None, 0, max_iters, 0
    while it < n_iters:
        it += 1
        idx = rng.choice(n, 4, replace=False)
        H = homography_dlt(x1[idx], x2[idx])
        if H is None:
            continue
        inliers = homography_transfer_errors(H, x1, x2) < threshold_px
        count = int(inliers.sum())
        if count > best_count:
            best, best_count = inliers, count
            denom = np.log(max(1e-12, 1.0 - (count / n) ** 4))
            if denom < 0:
                n_iters = min(max_iters, int(np.ceil(np.log(1.0 - confidence) / denom)))
    if best is None or best_count < 4:
        return None, None
    H = homography_dlt(x1[best], x2[best])  # refit on all inliers, then re-score
    if H is None:
        return None, None
    return H, homography_transfer_errors(H, x1, x2) < threshold_px


# ----------------------------------------------------------------- PnP

def pnp_dlt(X, xn):
    """Linear pose from >= 6 2D-3D correspondences (normalized image coordinates)."""
    mu = X.mean(axis=0)
    s = np.sqrt(2.0) / (np.mean(np.linalg.norm(X - mu, axis=1)) + 1e-12)
    Xs = np.hstack([(X - mu) * s, np.ones((len(X), 1))])
    n = len(X)
    A = np.zeros((2 * n, 12))
    A[0::2, 0:4] = Xs
    A[0::2, 8:12] = -xn[:, 0:1] * Xs
    A[1::2, 4:8] = Xs
    A[1::2, 8:12] = -xn[:, 1:2] * Xs
    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)
    T = np.eye(4)
    T[:3, :3] *= s
    T[:3, 3] = -s * mu
    P = P @ T  # undo 3D normalization
    if np.linalg.det(P[:, :3]) < 0:
        P = -P  # positive scale keeps depths meaningful
    U, S, Vt = np.linalg.svd(P[:, :3])
    R = U @ Vt
    t = P[:, 3] / S.mean()
    return R, t


def refine_pose(R, t, X, uv, cam, loss_scale=2.0):
    """Nonlinear refinement of one pose by minimizing pixel reprojection error."""
    def residuals(p):
        proj, _ = project(X, rvec_to_matrix(p[:3]), p[3:], cam)
        return (proj - uv).ravel()

    sol = least_squares(residuals, np.concatenate([matrix_to_rvec(R), t]),
                        loss="huber", f_scale=loss_scale, method="trf", max_nfev=50)
    return rvec_to_matrix(sol.x[:3]), sol.x[3:]


def pnp_ransac(X, uv, cam, threshold_px=4.0, max_iters=2000, confidence=0.999, rng=None):
    """RANSAC over 6-point DLT PnP, then refit and nonlinear refinement on inliers."""
    rng = np.random.default_rng(0) if rng is None else rng
    n = len(X)
    sample_size = 6
    if n < sample_size:
        return None
    xn = cam.to_normalized(uv)
    best_inliers = None
    best_count = 0
    n_iters = max_iters
    it = 0
    while it < n_iters:
        it += 1
        idx = rng.choice(n, sample_size, replace=False)
        try:
            R, t = pnp_dlt(X[idx], xn[idx])
        except np.linalg.LinAlgError:
            continue
        inliers = reprojection_errors(X, uv, R, t, cam) < threshold_px
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers
            # Adaptive stopping from the current inlier ratio.
            w = count / n
            denom = np.log(max(1e-12, 1.0 - w ** sample_size))
            if denom < 0:
                n_iters = min(max_iters, int(np.ceil(np.log(1.0 - confidence) / denom)))
    if best_inliers is None or best_count < sample_size:
        return None

    R, t = pnp_dlt(X[best_inliers], xn[best_inliers])
    for _ in range(2):  # refine, then re-evaluate the inlier set
        R, t = refine_pose(R, t, X[best_inliers], uv[best_inliers], cam)
        inliers = reprojection_errors(X, uv, R, t, cam) < threshold_px
        if inliers.sum() < sample_size:
            return None
        best_inliers = inliers
    return R, t, best_inliers
