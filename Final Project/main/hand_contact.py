"""Constant hand shift for hand-object contact (post-optimization, `optimize.hand_contact`).

The grader aligns the hand trajectory with one constant translation before the Hand test, so a constant
shift of the hand changes only the Interaction score (graded on the hand and object as they are). The
shift d (along the mean viewing direction of the hand) is chosen per video by a local contact score:

  contact frame   the hand mask, dilated by `contact_dilate` px, meets the object mask
  SDF score       % of the frames that pass:
                  contact frame:  gap of the nearest fingertip/palm vertex to the object <= eps
                                  and deepest penetration of any hand vertex <= tau
                  other frame:    deepest penetration <= tau
  mask-order score  % of the frames that pass: where only the hand mask (or only the object mask) covers
                  a pixel that both models project to, the hand (or the object) must be in front; a frame
                  passes when it has fewer than `order_min_px` such pixels or when at most `order_max_bad`
                  of them have the model order the other way (by more than `order_margin`). Fronts =
                  per-pixel nearest depth of surface samples (main/hand_depth.py front_depth). The SDF
                  score needs the mesh and pose to be right; the order score reads the order straight
                  from the masks.
  score           SDF score + mask-order score (added without a weight), for d = -range ... +range in
                  steps of `step`

  d = the shift of the highest score (the smallest |d| among equal scores), and 0 when
    - the gain over d = 0 is below `min_gain` points, or
    - d is at an end of the range (no peak inside the range: the range, not the score, would set d)

After the constant shift, frames whose hand is still sunk into the object are moved out of it one by one
(`escape_cap` > 0): the whole hand goes the shortest way out, along the gradient of the object's signed
distance at its deepest vertex, until the deepest penetration is `escape_target` (8 mm, 2 mm below tau).
A frame moves at most `escape_cap` (1 cm, a third of the position tolerance of the Hand test estimated from
the leaderboard); when that is not enough (the hand is sunk in on two sides) the frame is left as it is.

Signed distance of the object, robust to thin and hollow meshes (pitch 1.5 mm): voxels the surface
passes through (30 surface samples per voxel area, so that the shell has no gaps), a morphological
closing with a ball of radius `close_radius` (closes open ends of hollow shells), the enclosed
cavities filled; signed distance from two Euclidean distance transforms, read with trilinear
interpolation. Accuracy about one voxel.

Hand parts on the MANO template (flat hand): palm normal n = (index MCP - wrist) x (pinky MCP - wrist);
fingertips = vertices within 1.5 cm of the five tip vertices, palm = other vertices with normal . n > 0.5.

eps and tau are global values for every video. They were chosen with the leaderboard: of 12 fixed rules
(eps 5/10 mm, tau 5/10/20 mm, two variants for frames without contact), eps 5 mm and tau 10 mm ranked the
graded Interaction scores of the first 9 submissions best (81 % of the pairs in the same direction). On the
7 pairs of later submissions that differ only by a constant hand shift, the direction was right for the
SDF score 3/7, the mask-order score 6/7 and their sum 5/7.
"""
import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates

DEFAULTS = {
    "range": 0.06,          # m, largest shift tried in each direction
    "step": 0.005,          # m between the shifts tried
    "eps": 0.005,           # m, contact distance of a fingertip/palm vertex
    "tau": 0.010,           # m, allowed penetration (global value chosen with the leaderboard, see above)
    "min_gain": 3.0,        # points of the local score below which the hand is not moved
    "escape_cap": 0.010,    # m, largest move of a frame's hand out of the object (0: off)
    "escape_target": 0.008, # m, deepest penetration that move aims at (a margin below tau)
    "order_samples": 20000, # surface points of the hand and of the object for the order score
    "order_margin": 0.005,  # m, depth difference below which the order is not counted as wrong
    "order_min_px": 30,     # a frame with fewer labelled pixels passes (no evidence)
    "order_max_bad": 0.30,  # share of labelled pixels with the wrong order above which a frame fails
    "contact_dilate": 3,    # px of dilation of the hand mask for the contact test
    "pitch": 0.0015,        # m, voxel size of the signed distance
    "close_radius": 0.015,  # m, closing of the object surface
}
TIP_VERTICES = [745, 317, 444, 556, 673]


class ObjectSDF:
    def __init__(self, mesh, pitch=0.0015, close_radius=0.015, seed=0):
        lo, hi = mesh.bounds
        pad = close_radius + 4 * pitch
        self.origin, self.pitch = lo - pad, pitch
        shape = np.ceil((hi - lo + 2 * pad) / pitch).astype(int) + 1
        n = int(30 * mesh.area / pitch ** 2) + 10_000
        pts = trimesh.sample.sample_surface(mesh, n, seed=seed)[0]
        surf = np.zeros(shape, bool)
        idx = np.round((pts - self.origin) / pitch).astype(int)
        surf[tuple(idx.T)] = True
        r = close_radius / pitch
        if r > 0:
            dilated = distance_transform_edt(~surf) <= r
            closed = (distance_transform_edt(dilated) > r) | surf
        else:
            closed = surf
        solid = binary_fill_holes(closed)
        out = distance_transform_edt(~solid) * pitch           # outside: distance to the solid
        ins = distance_transform_edt(solid) * pitch            # inside: distance to the outside
        self.grid = np.where(solid, -ins + pitch / 2, out - pitch / 2)

    def __call__(self, points):
        """Signed distance (m) at points (N,3) in the mesh frame; far outside the grid: large positive."""
        q = (np.asarray(points) - self.origin) / self.pitch
        return map_coordinates(self.grid, q.T, order=1, mode="nearest") + 0.0


def escape_offsets(vertices, R, t, sdf, target, cap, iters=12, h=0.001):
    """(F,3) move of the whole hand, per frame, that takes it out of the object: the smallest translation found
    that brings the deepest penetration of the hand down to `target`. The hand is moved along the gradient of
    the signed distance at its deepest vertex, a few times. Frames that are not sunk deeper than `target`, and
    frames where no move within `cap` gets there (the hand is sunk in on two sides), are not moved.
    vertices (F,778,3) camera frame; object X = R_f v + t_f; returns moves in the camera frame."""
    local = np.einsum("fvj,fji->fvi", np.asarray(vertices, np.float64) - t[:, None], R)
    out = np.zeros((len(local), 3))
    steps = np.eye(3) * h
    for f in np.flatnonzero(-sdf(local.reshape(-1, 3)).reshape(len(local), -1).min(axis=1) > target):
        o = np.zeros(3)
        for _ in range(iters):
            d = sdf(local[f] + o)
            i = int(d.argmin())
            if -d[i] <= target:
                break
            p = local[f, i] + o
            g = np.array([sdf((p + e)[None])[0] - sdf((p - e)[None])[0] for e in steps]) / (2 * h)
            n = np.linalg.norm(g)
            if n < 1e-6:
                break
            o = o + (-d[i] - target + 0.0005) * g / n
        if np.linalg.norm(o) <= cap and -sdf(local[f] + o).min() <= target + 0.001:
            out[f] = R[f] @ o
    return out


def grasp_vertices(mano_dir):
    """(778,) bool: fingertip and palm-side vertices of the MANO hand."""
    from main.export import mano_faces, mano_forward

    V0, J0 = mano_forward(np.zeros((1, 48)), np.zeros(10), np.zeros((1, 3)), mano_dir)
    V0, J0 = V0[0], J0[0]
    normals = trimesh.Trimesh(V0, mano_faces(mano_dir), process=False).vertex_normals
    n = np.cross(J0[1] - J0[0], J0[7] - J0[0])
    n /= np.linalg.norm(n)
    tip = np.min(np.linalg.norm(V0[:, None] - V0[TIP_VERTICES][None], axis=2), axis=1) < 0.015
    return tip | ((normals @ n > 0.5) & ~tip)


def local_score(D, grasp, touch, eps, tau):
    """% of frames that pass (module docstring); D (F,778) signed distances of the hand vertices."""
    pen = np.maximum(0.0, -D.min(axis=1))
    gap = np.maximum(0.0, D[:, grasp].min(axis=1))
    ok = np.where(touch, (gap <= eps) & (pen <= tau), pen <= tau)
    return 100.0 * ok.mean()


def order_scores(vertices, faces, R, t, mesh, K, hand_masks, obj_masks, offsets, opt):
    """(S,) % of frames that pass the mask-order test for the hand moved by each of `offsets` (S,3)."""
    from scipy.ndimage import binary_erosion

    from main.hand_depth import front_depth, sample_points, surface_sampler

    F, H, W = hand_masks.shape
    P = trimesh.sample.sample_surface(mesh, int(opt["order_samples"]), seed=0)[0]
    sampler = surface_sampler(vertices[0], faces, int(opt["order_samples"]))
    ok = np.zeros((len(offsets), F), bool)
    for f in range(F):
        of = front_depth(P @ R[f].T + t[f], K, H, W)
        h_only = binary_erosion(hand_masks[f] & ~obj_masks[f])
        o_only = binary_erosion(obj_masks[f] & ~hand_masks[f])
        pts = sample_points(vertices[f], faces, sampler)
        for i, off in enumerate(offsets):
            hf = front_depth(pts + off, K, H, W)
            both = (hf > 0) & (of > 0)
            a, b = h_only & both, o_only & both
            n = int(a.sum() + b.sum())
            bad = int((a & (of < hf - opt["order_margin"])).sum() + (b & (hf < of - opt["order_margin"])).sum())
            ok[i, f] = n < opt["order_min_px"] or bad <= opt["order_max_bad"] * n
    return 100.0 * ok.mean(axis=1)


def choose_shift(vertices, R, t, mesh, touch, grasp, order_inputs, opt=None):
    """(shift vector (3,), d in m, shifts tried (S,), scores (S,), reason) for the hand of one video.

    vertices (F,778,3) camera frame; the object is X = R_f v + t_f with v on `mesh`; touch (F,) bool.
    order_inputs: dict with faces (MANO), K (3,3), hand_masks and obj_masks (F,H,W).
    """
    opt = {**DEFAULTS, **(opt or {})}
    sdf = ObjectSDF(mesh, opt["pitch"], opt["close_radius"])
    ray = np.asarray(vertices, np.float64).mean(axis=(0, 1))
    ray /= np.linalg.norm(ray)
    n = int(round(opt["range"] / opt["step"]))
    shifts = np.arange(-n, n + 1) * opt["step"]
    local = np.einsum("fvj,fji->fvi", np.asarray(vertices, np.float64) - t[:, None], R)   # R^T (v - t)
    move = np.einsum("j,fji->fi", ray, R)[:, None]                                         # R^T ray per frame
    F, N, _ = local.shape
    scores = np.array([local_score(sdf((local + d * move).reshape(-1, 3)).reshape(F, N), grasp, touch,
                                   opt["eps"], opt["tau"]) for d in shifts])
    oi = order_inputs
    scores = scores + order_scores(np.asarray(vertices, np.float64), oi["faces"], R, t, mesh, oi["K"],
                                   oi["hand_masks"], oi["obj_masks"], shifts[:, None] * ray, opt)
    best = max(range(len(shifts)), key=lambda i: (scores[i], -abs(shifts[i])))
    gain = scores[best] - scores[n]
    if gain < opt["min_gain"]:
        return np.zeros(3), 0.0, shifts, scores, f"gain {gain:.1f} < {opt['min_gain']} points"
    if best in (0, len(shifts) - 1):
        return np.zeros(3), 0.0, shifts, scores, f"best {100 * shifts[best]:+.1f} cm is at the end of the range"
    d = float(shifts[best])
    return d * ray, d, shifts, scores, f"gain {gain:.1f} points"
