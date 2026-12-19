"""Similarity alignment and error metrics between two sparse models."""
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree


def umeyama(src, dst):
    """Similarity (s, R, t) minimizing ||dst - (s R src + t)||^2 (Umeyama, 1991)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / np.mean(np.sum(xs ** 2, axis=1))
    return s, R, mu_d - s * R @ mu_s


def pose_alignment(R_src, R_dst, src, dst):
    """Similarity from camera orientations and centers.

    Rotation: chordal mean of R_dst^T R_src (from R_src = R_dst R). Scale and translation:
    least squares on centers. Unlike center-only Umeyama this stays well-posed when the
    trajectory is nearly a straight line (rotation about that line is otherwise free).
    """
    M = np.sum([Rd.T @ Rs for Rs, Rd in zip(R_src, R_dst)], axis=0)
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    xs = (src - src.mean(axis=0)) @ R.T
    xd = dst - dst.mean(axis=0)
    s = np.sum(xs * xd) / np.sum(xs ** 2)
    return s, R, dst.mean(axis=0) - s * R @ src.mean(axis=0)


def robust_alignment(R_src, R_dst, src, dst, rounds=3):
    """pose_alignment with iterative rejection of cameras with large position/rotation error."""
    def fit(mask):
        idx = np.flatnonzero(mask)
        return pose_alignment([R_src[k] for k in idx], [R_dst[k] for k in idx], src[mask], dst[mask])

    inl = np.ones(len(src), bool)
    s, R, t = fit(inl)
    for _ in range(rounds):
        pos = np.linalg.norm(dst - (s * src @ R.T + t), axis=1)
        rot = np.array([rotation_angle_deg(Rs @ R.T, Rd) for Rs, Rd in zip(R_src, R_dst)])
        new = (pos <= 3 * np.median(pos) + 1e-12) & (rot <= 3 * np.median(rot) + 1e-9)
        if new.sum() < 3 or np.array_equal(new, inl):
            break
        inl = new
        s, R, t = fit(inl)  # the returned transform is always fitted on the returned mask
    return (s, R, t), inl


def transform_model(model, s, R, t):
    """Apply X' = s R X + t to points and camera poses (world-to-camera R_c, t_c)."""
    Rs = {n: model.R[n] @ R.T for n in model.names}
    ts = {n: s * model.t[n] - Rs[n] @ t for n in model.names}
    return replace(model, R=Rs, t=ts, xyz=s * model.xyz @ R.T + t if len(model.xyz) else model.xyz)


def rotation_angle_deg(Ra, Rb):
    cos = (np.trace(Ra @ Rb.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def scene_scale(xyz):
    """Robust scene size: diagonal of the 5-95 percentile bounding box."""
    lo, hi = np.percentile(xyz, [5, 95], axis=0)
    return float(np.linalg.norm(hi - lo))


def _stats(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "median": float(np.median(x)), "rmse": float(np.sqrt(np.mean(x ** 2))),
            "p90": float(np.percentile(x, 90)), "max": float(x.max())}


def compare_models(ours, ref, robust=True):
    """Align ours to ref on common images and compute trajectory and point cloud metrics."""
    common = [n for n in ref.names if n in ours.R]
    if len(common) < 3:
        raise ValueError(f"Only {len(common)} images registered in both models")
    src, dst = ours.centers(common), ref.centers(common)
    R_src, R_dst = [ours.R[n] for n in common], [ref.R[n] for n in common]
    if robust:
        (s, R, t), inliers = robust_alignment(R_src, R_dst, src, dst)
    else:
        (s, R, t), inliers = pose_alignment(R_src, R_dst, src, dst), np.ones(len(common), bool)
    s_u, R_u, t_u = umeyama(src, dst)  # center-only alignment, reported for reference
    ate_umeyama = np.linalg.norm(dst - (s_u * src @ R_u.T + t_u), axis=1)
    aligned = transform_model(ours, s, R, t)

    scale = scene_scale(ref.xyz) if len(ref.xyz) > 10 else np.ptp(dst, axis=0).max()
    pos_err = np.linalg.norm(aligned.centers(common) - dst, axis=1)
    rot_err = np.array([rotation_angle_deg(aligned.R[n], ref.R[n]) for n in common])

    # Relative pose error between consecutive common frames (local drift).
    rpe_t, rpe_r = [], []
    for a, b in zip(common[:-1], common[1:]):
        d_ours = aligned.center(b) - aligned.center(a)
        d_ref = ref.center(b) - ref.center(a)
        rpe_t.append(np.linalg.norm(d_ours - d_ref))
        rpe_r.append(rotation_angle_deg(aligned.R[b] @ aligned.R[a].T, ref.R[b] @ ref.R[a].T))

    metrics = {
        "images": {"ours": len(ours.names), "colmap": len(ref.names), "common": len(common),
                   "alignment_inliers": int(inliers.sum())},
        "points": {"ours": int(len(ours.xyz)), "colmap": int(len(ref.xyz))},
        "mean_track_length": {"ours": float(ours.track_lengths.mean()) if len(ours.xyz) else 0.0,
                              "colmap": float(ref.track_lengths.mean()) if len(ref.xyz) else 0.0},
        "mean_reprojection_error_px": {"ours": float(ours.errors.mean()) if len(ours.xyz) else 0.0,
                                       "colmap": float(ref.errors.mean()) if len(ref.xyz) else 0.0},
        "focal_px": {"ours": float(ours.intrinsics()[0]), "colmap": float(ref.intrinsics()[0])},
        "sim3": {"scale": float(s), "R": R.tolist(), "t": t.tolist()},
        "scene_scale": scale,
        "position_error": _stats(pos_err),
        "position_error_pct_of_scene": {k: 100 * v / scale for k, v in _stats(pos_err).items()},
        "ate_umeyama_pct_of_scene": {k: 100 * v / scale for k, v in _stats(ate_umeyama).items()},
        "rotation_error_deg": _stats(rot_err),
        "rpe_translation_pct_of_scene": {k: 100 * v / scale for k, v in _stats(rpe_t).items()} if rpe_t else {},
        "rpe_rotation_deg": _stats(rpe_r) if rpe_r else {},
    }

    if len(aligned.xyz) and len(ref.xyz):
        d_acc, _ = cKDTree(ref.xyz).query(aligned.xyz)  # ours -> COLMAP (accuracy)
        d_comp, _ = cKDTree(aligned.xyz).query(ref.xyz)  # COLMAP -> ours (completeness)
        tau = 0.01 * scale
        metrics["cloud"] = {
            "tau": tau,
            "accuracy_pct_of_scene": {k: 100 * v / scale for k, v in _stats(d_acc).items()},
            "completeness_pct_of_scene": {k: 100 * v / scale for k, v in _stats(d_comp).items()},
            "precision_at_tau": float(np.mean(d_acc < tau)),
            "recall_at_tau": float(np.mean(d_comp < tau)),
        }
        p, r = metrics["cloud"]["precision_at_tau"], metrics["cloud"]["recall_at_tau"]
        metrics["cloud"]["fscore_at_tau"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    per_frame = {"names": common, "position_error": pos_err.tolist(), "rotation_error_deg": rot_err.tolist(),
                 "alignment_inlier": inliers.tolist()}
    return aligned, metrics, per_frame
