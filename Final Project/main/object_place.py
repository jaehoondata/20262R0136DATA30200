"""Object placement on the final hand (`optimize.hoi_joint.place_object`, after Phase 3).

The hand is not changed. For every frame the object may be moved (position only; its rotation and its mesh
stay) so that the hand and the object meet the way the hand already says they do:

  parts           the five fingertips (vertices within 1.5 cm of a tip vertex) and the palm
  near            a part whose nearest vertex is within `near` (5 mm) of the object surface, or inside it
  contact frame   the hand mask, grown by `contact_dilate` px, meets the object mask
  target          the deepest penetration of the hand is at most `tau` (10 mm); on a contact frame, also every
                  part that was near before the move is still near after it
  trust           the object-trust gate of Phase 3 (deepest penetration, palm joints), read on the final hand
  cap             a frame's object moves at most `cap_trusted` (10 mm) where the object is trusted
                  (trust >= 0.5) and `cap_untrusted` (40 mm) where it is not
  grasp           (with `grasp_tips` = k) on a contact frame whose palm is near, the hand holds the object:
                  the target also asks for at least k fingertips near, and the frame's cap is `cap_untrusted`
                  (a palm on the object with the fingers 1-4 cm off it says the object is misplaced, not the hand)

Frames that stay where they are: a frame that meets its target already, and a contact frame with no part near
(there is nothing to keep, and the masks alone do not say that the hand touches the object in 3D).
Any other frame may take an offset of a `step` (5 mm) lattice within its cap that meets the target, or, when
none does, one that does not make its worst violation larger. Offsets of neighbouring frames differ by at
most `max_jump` (10 mm). Among all such paths the one is taken with
  1. the most frames that meet their target,
  2. then the shortest total move,
  3. then the smallest share of the object surface that projects outside the hand and object masks.
The number of parts a frame must keep is read from that frame's hand, not set by a rule per video.

Signed distance of the object: voxels (1 mm) the surface passes through, the enclosed space filled, signed
distance from two Euclidean distance transforms, read with trilinear interpolation. No closing: the test is
on the mesh as it is exported.
"""
import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates

DEFAULTS = {
    "near": 0.005,            # m, a part within this distance of the surface is near
    "tau": 0.010,             # m, allowed penetration
    "cap_trusted": 0.010,     # m, largest move of the object on a frame whose object is trusted
    "cap_untrusted": 0.040,   # m, largest move on the other frames
    "step": 0.005,            # m, spacing of the offsets tried
    "max_jump": 0.010,        # m, largest difference between the offsets of neighbouring frames
    "grasp_tips": None,       # k: a contact frame with the palm near also needs k fingertips near (None: off)
    "pitch": 0.001,           # m, voxel size of the signed distance
    "pad": 0.040,             # m, empty space kept around the mesh in the grid
    "contour_samples": 1500,  # points on the object surface for criterion 3
    "gate_pen_lo": 0.0160,    # m, the Phase 3 gate (p3_gate_*): trust falls from 1 to 0 between lo and hi
    "gate_pen_hi": 0.0175,
    "gate_palm_lo": 0.0020,
    "gate_palm_hi": 0.0040,
}
PALM_JOINTS = (0, 1, 4, 7, 10, 13)   # wrist and the five knuckles (PALM_JOINT_INDICES of optimize_hoi)


class MeshSDF:
    """Signed distance (m) to a solid mesh, negative inside, on a voxel grid of `pitch`."""

    def __init__(self, mesh, pitch=0.001, pad=0.040, seed=0):
        lo, hi = mesh.bounds
        self.origin, self.pitch = lo - pad, float(pitch)
        shape = np.ceil((hi - lo + 2 * pad) / pitch).astype(int) + 1
        n = int(30 * mesh.area / pitch ** 2) + 10_000
        pts = trimesh.sample.sample_surface(mesh, n, seed=seed)[0]
        surf = np.zeros(shape, bool)
        surf[tuple(np.round((pts - self.origin) / pitch).astype(int).T)] = True
        solid = binary_fill_holes(surf)
        self.grid = ((distance_transform_edt(~solid) - distance_transform_edt(solid)) * pitch).astype(np.float32)

    def __call__(self, points):
        """Signed distance at points (N,3) in the mesh frame. Outside the grid: the value at its border, which
        is at least `pad` away from the mesh."""
        q = (np.asarray(points, np.float64) - self.origin) / self.pitch
        return map_coordinates(self.grid, q.T, order=1, mode="nearest")


def lattice(cap, step):
    """(M,3) offsets of a cubic lattice within `cap`, shortest first; the first one is zero."""
    n = int(np.floor(cap / step + 1e-9))
    g = np.arange(-n, n + 1) * float(step)
    o = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    length = np.linalg.norm(o, axis=1)
    o = o[length <= cap + 1e-9]
    return o[np.argsort(np.linalg.norm(o, axis=1), kind="stable")]


def object_trust(D0, D0_palm, opt):
    """(F,) trust in [0, 1] from the signed distances of the hand vertices (F,778) and palm joints (F,6)."""
    pen = np.maximum(0.0, -D0.min(axis=1))
    palm = np.maximum(0.0, -D0_palm.min(axis=1))
    w_pen = np.clip((opt["gate_pen_hi"] - pen) / max(opt["gate_pen_hi"] - opt["gate_pen_lo"], 1e-6), 0.0, 1.0)
    w_palm = np.clip((opt["gate_palm_hi"] - palm) / max(opt["gate_palm_hi"] - opt["gate_palm_lo"], 1e-6), 0.0, 1.0)
    return w_pen * w_palm


def violation(D, parts, keep, opt, tips=0):
    """(M,) worst violation (m) of the target: D (M,778) signed distances for M offsets of one frame, `keep`
    (P,) bool the parts that must stay near (all False on a frame without contact); `tips` > 0: also that many
    of the fingertips (the first five parts) near."""
    v = np.maximum(0.0, np.maximum(0.0, -D.min(axis=1)) - opt["tau"])
    for part, k in zip(parts, keep):
        if k:
            v = np.maximum(v, np.maximum(0.0, D[:, part].min(axis=1) - opt["near"]))
    if tips:
        tip_d = np.sort(np.stack([D[:, part].min(axis=1) for part in parts[:5]], axis=1), axis=1)   # (M,5)
        v = np.maximum(v, np.maximum(0.0, tip_d[:, tips - 1] - opt["near"]))
    return v


def off_mask_share(samples, R, p, offsets, K, union):
    """(M,) share of the object surface samples (N,3, mesh frame) that project outside `union` (H,W bool)
    for the object at p + each of `offsets` (M,3)."""
    H, W = union.shape
    pts = (samples @ R.T + p)[None] + offsets[:, None]                 # (M,N,3) camera frame
    z = np.maximum(pts[..., 2], 1e-6)
    u = np.round(K[0, 0] * pts[..., 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pts[..., 1] / z + K[1, 2]).astype(int)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (pts[..., 2] > 0)
    on = np.zeros(inside.shape, bool)
    on[inside] = union[v[inside], u[inside]]
    return 1.0 - on.mean(axis=1)


def best_path(meets, allowed, length, contour, adjacent):
    """(F,) index of the offset of every frame: the path through allowed offsets (neighbouring frames only
    through `adjacent` offsets) with the most frames that meet their target, then the shortest total length,
    then the smallest total `contour`. meets, allowed, contour (F,M); length (M,); adjacent (M,M) bool."""
    F, M = meets.shape
    lam = 0.5 / (F * max(float(length.max()), 1e-9))       # the whole path's length weighs less than one frame
    gain = np.where(allowed, meets.astype(np.float64) - lam * length[None], -np.inf)
    first, second = gain[0].copy(), np.where(allowed[0], contour[0], np.inf)
    back = np.zeros((F, M), np.int32)
    tol = 1e-9
    for f in range(1, F):
        cand = np.where(adjacent, first[:, None], -np.inf)              # (from, to)
        top = cand.max(axis=0)
        tied = np.where(cand >= top[None] - tol, second[:, None], np.inf)
        back[f] = tied.argmin(axis=0)
        first = top + gain[f]
        second = tied.min(axis=0) + np.where(allowed[f], contour[f], np.inf)
    if not np.isfinite(first).any():
        raise RuntimeError("object placement: no path through the allowed offsets")
    end = np.flatnonzero(first >= first.max() - tol)
    path = np.zeros(F, int)
    path[-1] = end[second[end].argmin()]
    for f in range(F - 1, 0, -1):
        path[f - 1] = back[f, path[f]]
    return path


def place_object(V, J, R, p, mesh, parts, touch, K, hand_masks, obj_masks, opt=None):
    """(offsets (F,3) to add to the object position, report dict).

    V (F,778,3), J (F,21,3) the final hand, camera frame; the object is X = R_f v + p_f with v on `mesh`;
    parts (P,778) bool; touch (F,) bool contact frames; K (3,3); hand_masks, obj_masks (F,H,W) bool.
    """
    opt = {**DEFAULTS, **(opt or {})}
    V, J, R, p = (np.asarray(a, np.float64) for a in (V, J, R, p))
    parts = [np.asarray(m, bool) for m in parts]
    touch = np.asarray(touch, bool)
    F = len(V)
    sdf = MeshSDF(mesh, opt["pitch"], opt["pad"])
    offsets = lattice(max(opt["cap_trusted"], opt["cap_untrusted"]), opt["step"])
    length = np.linalg.norm(offsets, axis=1)
    M = len(offsets)
    adjacent = np.linalg.norm(offsets[:, None] - offsets[None], axis=2) <= opt["max_jump"] + 1e-9

    def distances(points, f, offs):
        """(len(offs), N) signed distances of frame f's `points` (N,3) for the object moved by `offs`."""
        local = np.einsum("mni,ij->mnj", points[None] - (p[f] + offs)[:, None], R[f])     # R^T (x - p - o)
        return sdf(local.reshape(-1, 3)).reshape(len(offs), -1)

    zero = offsets[:1]
    D0 = np.stack([distances(V[f], f, zero)[0] for f in range(F)])
    D0_palm = np.stack([distances(J[f, list(PALM_JOINTS)], f, zero)[0] for f in range(F)])
    trusted = object_trust(D0, D0_palm, opt) >= 0.5
    near0 = np.stack([D0[:, m].min(axis=1) <= opt["near"] for m in parts], axis=1)        # (F,P)
    keep = near0 & touch[:, None]
    no_target = touch & ~near0.any(axis=1)
    k = int(opt["grasp_tips"] or 0)
    grasp = touch & near0[:, -1] if k else np.zeros(F, bool)          # the last part is the palm

    samples = trimesh.sample.sample_surface(mesh, int(opt["contour_samples"]), seed=0)[0]
    meets = np.zeros((F, M), bool)
    allowed = np.zeros((F, M), bool)
    contour = np.zeros((F, M))
    worst0 = np.zeros(F)
    for f in range(F):
        tips = k if grasp[f] else 0
        worst0[f] = violation(D0[f][None], parts, keep[f], opt, tips)[0]
        if worst0[f] <= 0.0 or no_target[f]:                 # stays where it is
            meets[f, 0] = worst0[f] <= 0.0
            allowed[f, 0] = True
            continue
        cap = length <= (opt["cap_trusted"] if trusted[f] and not grasp[f] else opt["cap_untrusted"]) + 1e-9
        worst = violation(distances(V[f], f, offsets), parts, keep[f], opt, tips)
        meets[f] = (worst <= 0.0) & cap
        allowed[f] = cap & (meets[f] | (worst <= worst0[f] + 1e-9))
        contour[f] = off_mask_share(samples, R[f], p[f], offsets, K, hand_masks[f] | obj_masks[f])

    path = best_path(meets, allowed, length, contour, adjacent)
    out = offsets[path]
    idx = np.arange(F)
    move = length[path]
    met = meets[idx, path]
    share0 = np.array([off_mask_share(samples, R[f], p[f], zero, K, hand_masks[f] | obj_masks[f])[0] for f in range(F)])
    share1 = np.where(move > 0, contour[idx, path], share0)
    report = {
        "frames": F,
        "trusted": int(trusted.sum()),
        "grasp": int(grasp.sum()),
        "no_target": int(no_target.sum()),
        "met_before": int(((worst0 <= 0.0) & ~no_target).sum()),
        "met_after": int((met & ~no_target).sum()),
        "unmet_after": int((~met & ~no_target).sum()),
        "moved": int((move > 0).sum()),
        "moved_le10": int(((move > 0) & (move <= 0.010 + 1e-9)).sum()),
        "moved_10_20": int(((move > 0.010 + 1e-9) & (move <= 0.020 + 1e-9)).sum()),
        "moved_gt20": int((move > 0.020 + 1e-9).sum()),
        "moved_unmet": int(((move > 0) & ~met).sum()),
        "mean_move_mm": 1000 * float(np.linalg.norm(out.mean(axis=0))),
        "max_residual_mm": 1000 * float(np.linalg.norm(out - out.mean(axis=0), axis=1).max()),
        "max_jump_mm": 1000 * float(np.linalg.norm(np.diff(out, axis=0), axis=1).max()) if F > 1 else 0.0,
        "off_mask_before": 100 * float(share0.mean()),
        "off_mask_after": 100 * float(share1.mean()),
    }
    return out, report


def gather_object(V, R, p, mesh, parts, touch, opt=None, K=None, hand_masks=None, obj_masks=None, prior_offset=None):
    """(offsets (F,3) to add to the object position, report dict): a second pass after `place_object`.

    On a contact frame the object takes the offset (`step` lattice within `gather_cap`) that brings the most
    parts (five fingertips and the palm) within `gather_near` of its surface, without letting the hand go
    deeper into it than `tau` or than it already does. When `K`, `hand_masks`, and `obj_masks` are given and
    `gather_w_off > 0`, increases in the share of the object surface projecting outside the hand+object mask
    union are penalized so lateral moves that break 2D alignment are discouraged while depth moves stay free.
    When `prior_offset` is given, the length penalty applies to the combined offset from `object_init`.
    Other frames stay. Offsets of neighbouring frames differ by at most `max_jump`.
    """
    opt = {
        **DEFAULTS,
        "gather_near": 0.010,
        "gather_cap": 0.030,
        "gather_w_len": 2.0,
        "gather_w_off": 0.0,
        **(opt or {}),
    }
    V, R, p = (np.asarray(a, np.float64) for a in (V, R, p))
    parts = [np.asarray(m, bool) for m in parts]
    touch = np.asarray(touch, bool)
    F = len(V)
    sdf = MeshSDF(mesh, opt["pitch"], opt["pad"])
    offsets = lattice(opt["gather_cap"], opt["step"])
    length = np.linalg.norm(offsets, axis=1)
    M = len(offsets)
    adjacent = np.linalg.norm(offsets[:, None] - offsets[None], axis=2) <= opt["max_jump"] + 1e-9

    use_off = (float(opt["gather_w_off"]) > 0.0) and (K is not None) and (hand_masks is not None) and (obj_masks is not None)
    samples = trimesh.sample.sample_surface(mesh, int(opt["contour_samples"]), seed=0)[0] if use_off else None
    w_len = float(opt["gather_w_len"])
    w_off = float(opt["gather_w_off"])
    prior = np.zeros((F, 3), np.float64) if prior_offset is None else np.asarray(prior_offset, np.float64)

    gain = np.full((F, M), -np.inf)
    gain[:, 0] = 0.0
    count0 = np.zeros(F, int)
    off_before = np.zeros(F, np.float64)
    off_all = np.zeros((F, M), np.float64) if use_off else None
    for f in np.flatnonzero(touch):
        local = np.einsum("mni,ij->mnj", V[f][None] - (p[f] + offsets)[:, None], R[f])
        D = sdf(local.reshape(-1, 3)).reshape(M, -1)
        pen = np.maximum(0.0, -D.min(axis=1))
        count = np.stack([D[:, m].min(axis=1) <= opt["gather_near"] for m in parts], axis=1).sum(axis=1)
        count0[f] = count[0]
        ok = pen <= max(opt["tau"], pen[0]) + 1e-9
        total_len = np.linalg.norm(prior[f][None] + offsets, axis=1) if prior_offset is not None else length
        score = count.astype(np.float64) - w_len * total_len
        if use_off:
            share = off_mask_share(samples, R[f], p[f], offsets, K, hand_masks[f] | obj_masks[f])
            off_before[f] = share[0]
            off_all[f] = share
            score = score - w_off * np.maximum(0.0, share - share[0])
        gain[f] = np.where(ok, score, -np.inf)

    best = gain[0].copy()
    back = np.zeros((F, M), np.int32)
    for f in range(1, F):
        cand = np.where(adjacent, best[:, None], -np.inf)
        back[f] = cand.argmax(axis=0)
        best = cand.max(axis=0) + gain[f]
    path = np.zeros(F, int)
    path[-1] = int(best.argmax())
    for f in range(F - 1, 0, -1):
        path[f - 1] = back[f, path[f]]
    out = offsets[path]
    move = length[path]
    idx = np.flatnonzero(touch)
    count1 = np.zeros(F, int)
    for f in idx:
        local = (V[f] - (p[f] + out[f])) @ R[f]
        D = sdf(local)
        count1[f] = sum(int(D[m].min() <= opt["gather_near"]) for m in parts)
    report = {
        "frames": F,
        "touch": int(touch.sum()),
        "parts_before": float(count0[idx].mean()) if len(idx) else 0.0,
        "parts_after": float(count1[idx].mean()) if len(idx) else 0.0,
        "moved": int((move > 0).sum()),
        "moved_gt20": int((move > 0.020 + 1e-9).sum()),
        "max_jump_mm": 1000 * float(np.linalg.norm(np.diff(out, axis=0), axis=1).max()) if F > 1 else 0.0,
    }
    if use_off and len(idx):
        report["off_mask_before"] = 100 * float(off_before[idx].mean())
        report["off_mask_after"] = 100 * float(off_all[idx, path[idx]].mean())
    return out, report
