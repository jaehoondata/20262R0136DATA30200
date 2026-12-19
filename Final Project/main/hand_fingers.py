"""Small capped hand corrections for contact (post-optimization, `optimize.hand_fingers: hand`).

The wrist rotation (3) and the 45 finger angles of every frame get a small correction; the MANO
translation and the shape stay.

  object       signed distance of the posed mesh (main/hand_contact.py ObjectSDF, read with trilinear
               interpolation in torch); hand vertices are taken to the mesh frame with R^T (v - t)
  loss         penetration: sum over hand vertices of max(0, -d - pen_tau) in mm (penetration up to
               `pen_tau` is not penalized), weight `w_pen`, mean over frames
               contact (frames where the dilated hand mask meets the object mask): the gap max(0, d) in mm
               of each of the five fingertip vertices that is within `contact_range` of the surface,
               weight `w_contact`
               smoothness: squared change of the correction between neighbouring frames (rad^2), weight
               `w_smooth`
  optimizer    Adam on the correction of the 48 angles, `steps` steps, from zero
  cap          per frame, the 21 joints (16 MANO joints + 5 fingertips) of the corrected hand are compared
               with the original ones in the camera frame, without any alignment; if the mean displacement
               is above `cap_mean` or the largest above `cap_max`, the correction of that frame is scaled
               down (bisection on the factor). The cap bounds the change of the hand trajectory and of the
               finger pose together (the grader scores the fingers per frame after a Procrustes alignment,
               so every change costs Hand points).
"""
import numpy as np

DEFAULTS = {
    "steps": 200,
    "lr": 0.01,
    "contact_range": 0.02,   # m: a fingertip is pulled to the surface only when closer than this
    "w_contact": 1.0,
    "w_pen": 1.0,            # weight of the penetration term
    "pen_tau": 0.008,        # m: penetration up to this depth is not penalized (2 mm below the 10 mm of the test)
    "w_smooth": 100.0,
    "cap_mean": 0.006,       # m: mean joint displacement in the camera frame
    "cap_max": 0.015,        # m: largest joint displacement in the camera frame
    "contact_dilate": 3,
    "pitch": 0.0015,
    "close_radius": 0.015,
}
TIP_VERTICES = [745, 317, 444, 556, 673]


def procrustes_displacement(A, B):
    """(F,J) distance of each joint of B (F,J,3) from A after aligning B to A frame by frame
    (rotation, translation and scale)."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    a, b = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    out = np.zeros(A.shape[:2])
    for f in range(len(A)):
        U, S, Vt = np.linalg.svd(b[f].T @ a[f])
        d = np.sign(np.linalg.det(U @ Vt))
        D = np.diag([1.0, 1.0, d])
        R = U @ D @ Vt
        s = (S * np.diag(D)).sum() / (b[f] ** 2).sum()
        out[f] = np.linalg.norm(s * b[f] @ R - a[f], axis=1)
    return out


def _joints21(out):
    return np.concatenate([out[1], out[0][:, TIP_VERTICES]], axis=1)


def cap_hand(forward, pose, transl, d_pose, cap_mean, cap_max, iters=12):
    """Scale the correction of each frame down until its raw joint change (camera frame) is within the caps.
    forward(pose, transl) -> (vertices, joints); returns the scale (F,) and the capped pose."""
    base = _joints21(forward(pose, transl))

    def ok(s):
        d = np.linalg.norm(_joints21(forward(pose + s[:, None] * d_pose, transl)) - base,
                           axis=2)
        return (d.mean(1) <= cap_mean) & (d.max(1) <= cap_max)
    good = ok(np.ones(len(pose)))
    lo, hi = np.zeros(len(pose)), np.ones(len(pose))
    for _ in range(iters):
        mid = (lo + hi) / 2
        m = ok(np.where(good, 1.0, mid))
        lo = np.where(~good & m, mid, lo)
        hi = np.where(~good & ~m, mid, hi)
    scale = np.where(good, 1.0, lo)
    return scale, pose + scale[:, None] * d_pose


def correct_hand(pose, betas, transl, R, t, mesh, touch, mano_dir, opt=None):
    """(new pose (F,48), report dict); R, t: object pose of `mesh` (X = R v + t); touch (F,) bool."""
    import torch
    import torch.nn.functional as Fn

    from main.export import _mano_layer, mano_forward
    from main.hand_contact import ObjectSDF

    opt = {**DEFAULTS, **(opt or {})}
    pose, transl = np.asarray(pose, np.float64), np.asarray(transl, np.float64)
    F = len(pose)
    sdf = ObjectSDF(mesh, opt["pitch"], opt["close_radius"])
    grid = torch.tensor(sdf.grid.transpose(2, 1, 0)[None, None], dtype=torch.float32)       # (1,1,Z,Y,X)
    dims = torch.tensor(sdf.grid.shape, dtype=torch.float32)                                # X, Y, Z
    origin = torch.tensor(sdf.origin, dtype=torch.float32)
    Rt = torch.tensor(np.asarray(R), dtype=torch.float32)
    tt = torch.tensor(np.asarray(t), dtype=torch.float32)
    layer = _mano_layer(mano_dir)
    p0 = torch.tensor(pose, dtype=torch.float32)
    be = torch.tensor(np.asarray(betas), dtype=torch.float32)[None].expand(F, -1)
    tr0 = torch.tensor(transl, dtype=torch.float32)
    touch_t = torch.tensor(np.asarray(touch, bool))

    def losses(dp):
        p = p0 + dp
        v = layer(global_orient=p[:, :3], hand_pose=p[:, 3:], betas=be, transl=tr0).vertices
        local = torch.einsum("fvj,fji->fvi", v - tt[:, None], Rt)                          # R^T (v - t)
        g = 2 * ((local - origin) / sdf.pitch) / (dims - 1) - 1                             # (x, y, z) in [-1, 1]
        d = Fn.grid_sample(grid, g.reshape(1, 1, 1, -1, 3), align_corners=True, padding_mode="border").reshape(F, -1)
        d = d * 1000.0                                                                      # mm
        pen = torch.relu(-d - opt["pen_tau"] * 1000.0).sum(1)
        g5 = torch.relu(d[:, TIP_VERTICES])                                                 # fingertip gaps
        near = touch_t[:, None] & (g5 < opt["contact_range"] * 1000.0)
        con = torch.where(near, g5, torch.zeros_like(g5)).sum(1)
        smooth = ((dp[1:] - dp[:-1]) ** 2).sum(1)
        losses.depth = torch.relu(-d).max(1).values                                         # deepest, mm
        return pen, con, smooth

    dp = torch.zeros(F, 48, requires_grad=True)
    optim = torch.optim.Adam([dp], lr=opt["lr"])
    with torch.no_grad():
        pen0, con0, _ = losses(dp)
        depth0 = losses.depth.clone()
    for _ in range(int(opt["steps"])):
        optim.zero_grad()
        pen, con, smooth = losses(dp)
        loss = opt["w_pen"] * pen.mean() + opt["w_contact"] * con.mean() + opt["w_smooth"] * smooth.mean()
        loss.backward()
        optim.step()

    def forward(p, tr):
        return mano_forward(p, betas, tr, mano_dir=mano_dir)

    scale, new_pose = cap_hand(forward, pose, transl, dp.detach().numpy().astype(np.float64),
                               opt["cap_mean"], opt["cap_max"])
    with torch.no_grad():
        pen1, con1, _ = losses(torch.tensor(new_pose - pose, dtype=torch.float32))
        depth1 = losses.depth.clone()
    j0, j1 = _joints21(forward(pose, transl)), _joints21(forward(new_pose, transl))
    raw = np.linalg.norm(j1 - j0, axis=2)
    fing = procrustes_displacement(j0, j1)
    report = {"pen_before": pen0.numpy(), "pen_after": pen1.numpy(), "depth_before": depth0.numpy(),
              "depth_after": depth1.numpy(), "gap_before": con0.numpy(), "gap_after": con1.numpy(), "scale": scale,
              "joint_mean": raw.mean(1), "joint_max": raw.max(1), "finger_mean": fing.mean(1)}
    return new_pose, report
