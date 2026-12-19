"""Depth scale between the hand of HaPTIC and the scene depth of MoGe-3, and moving the hand by it.

The hand (HaPTIC) gets its distance from the known size of a MANO hand; the object gets its size and
distance from MoGe-3 (object_mesh and object_init stages). On the six videos the two disagree by
up to about 10 %, so the hand floats in front of or behind the object. Interaction is graded
between our hand and our object as they are, so the hand is brought to the depth of the scene.

  k = median over frames of  median over hand pixels of  MoGe depth / depth of the front of our hand

The front of the hand is found without a renderer: points sampled on the MANO surface are
projected and each pixel keeps the nearest one (a 3x3 minimum filter fills the gaps between
points, so that points of the back of the hand do not show through). Only pixels well inside the
hand mask are compared (MoGe blends hand and background at the edge), and pixels next to the
object mask are left out (the object may cover the hand there).

The scale is applied frame by frame and changes slowly (optimize.method hand_scale_window in
main/config.yaml). Three estimates of the scale of frame t are compared, each smoothed with the median
of a window of `window` frames centred on t (fast motion stays as HaPTIC has it):

  MoGe     the ratio above (MoGe-3 depth at the hand / depth of the HaPTIC hand)
  size     the hand has a fixed size, so its size in the image gives its distance: sqrt(area of the
           projected MANO hand / area of the hand mask), both outside the object mask; this follows
           neither MoGe-3 nor the depth that HaPTIC integrates over time. Only its change over the
           video is used (divided by its median), the level is the video median of the MoGe ratio
  HaPTIC   the video median of the MoGe ratio: HaPTIC's own depth, moved as a whole

k_t is the median of the three: one estimate that is off alone (MoGe-3 changes its scale in some
stretches, the size is noisy, HaPTIC drifts) is outvoted by the other two. Frame t moves by
(k_t - 1) * c_t, c_t = mean of the 16 joints of frame t: the hand's centre goes to k_t * c_t, on the same
camera ray (the hand stays where it is in the image, at its own size). Every frame counts, also frames
where the hand touches the object.

The object is placed with MoGe-3 depth as well (object_init), so where MoGe-3 has the scale of the scene
wrong the object is off with it. Its distance gets the same kind of vote: the factor on the distance of
its centroid is the median of 1 (where it is), the size of the projected mesh against the object mask
(outside the hand mask; change over the video only) and the factor the hand just got relative to the MoGe
estimate. The object therefore moves only where its own size and the hand agree on the direction, and by
the smaller of the two. Where object_init holds the pose (a resting object) one factor is used for the
whole stretch.
"""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, minimum_filter

DEFAULTS = {
    "samples": 20000,       # points on the MANO surface
    "erode": 4,             # px taken off the edge of the hand mask
    "object_margin": 4,     # px around the object mask that are left out
    "min_pixels": 200,      # a frame counts only with at least this many compared pixels
    "window": 61,           # frames in the median window of k_t
    "hand_margin": 6,       # px around the hand mask that are left out when the object's size is compared
}


def surface_sampler(vertices, faces, n, seed=0):
    """Fixed (face index, barycentric weights) for n points, area-weighted on one pose of the mesh."""
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    face = rng.choice(len(faces), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], axis=1)
    return face, bary


def sample_points(vertices, faces, sampler):
    face, bary = sampler
    return np.einsum("nk,nkd->nd", bary, vertices[faces[face]])


def front_depth(points, K, H, W):
    """Depth (H,W) of the nearest projected point per pixel, gaps of one pixel filled; 0 where none."""
    z = points[:, 2]
    uv = points[:, :2] / np.maximum(z[:, None], 1e-6) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0)
    d = np.full((H, W), np.inf)
    np.minimum.at(d, (v[ok], u[ok]), z[ok])
    if ok.any():                                         # filter only the box around the hand
        y0, y1 = max(v[ok].min() - 2, 0), min(v[ok].max() + 3, H)
        x0, x1 = max(u[ok].min() - 2, 0), min(u[ok].max() + 3, W)
        d[y0:y1, x0:x1] = minimum_filter(d[y0:y1, x0:x1], size=3, mode="constant", cval=np.inf)
    d[~np.isfinite(d)] = 0.0
    return d


def frame_ratio(scene_depth, hand_front, hand_mask, obj_mask, opt):
    """(median of scene depth / hand front depth over the compared pixels, number of pixels); nan if too few."""
    region = binary_erosion(hand_mask, iterations=opt["erode"]) if opt["erode"] else hand_mask.copy()
    if obj_mask.any():
        region &= ~binary_dilation(obj_mask, iterations=max(opt["object_margin"], 1))
    region &= (hand_front > 0) & (scene_depth > 0)
    n = int(region.sum())
    if n < opt["min_pixels"]:
        return np.nan, n
    return float(np.median(scene_depth[region] / hand_front[region])), n


def hand_depth_scale(vertices, faces, K, depth, hand_masks, obj_masks, opt=None):
    """k (median of the per-frame ratios) and the per-frame ratios (F,), nan where a frame does not count."""
    opt = {**DEFAULTS, **(opt or {})}
    F, H, W = depth.shape
    sampler = surface_sampler(vertices[0], faces, opt["samples"])
    ratios = np.full(F, np.nan)
    for t in range(F):
        if hand_masks[t].any():
            front = front_depth(sample_points(vertices[t], faces, sampler), K, H, W)
            ratios[t] = frame_ratio(depth[t], front, hand_masks[t], obj_masks[t], opt)[0]
    if not np.isfinite(ratios).any():
        raise ValueError("no frame with enough visible hand to compare with the scene depth")
    return float(np.nanmedian(ratios)), ratios


def contact_frames(hand_masks, obj_masks, dilate=3):
    """(F,) bool: the hand mask, dilated by `dilate` px, meets the object mask."""
    return np.array([bool((binary_dilation(h, iterations=dilate) & o).any()) if h.any() and o.any() else False
                     for h, o in zip(hand_masks, obj_masks)])


def hand_size_ratios(vertices, faces, K, hand_masks, obj_masks, opt=None):
    """(F,) sqrt(area of the projected MANO hand / area of the hand mask), both outside the object mask
    dilated by `object_margin`; nan where either has fewer than `min_pixels` pixels. Above 1: the hand must be
    farther than HaPTIC has it for its known size to match its size in the image."""
    opt = {**DEFAULTS, **(opt or {})}
    F, H, W = hand_masks.shape
    sampler = surface_sampler(vertices[0], faces, opt["samples"])
    out = np.full(F, np.nan)
    for t in range(F):
        if not hand_masks[t].any():
            continue
        keep = ~binary_dilation(obj_masks[t], iterations=max(opt["object_margin"], 1)) if obj_masks[t].any() else True
        proj = (front_depth(sample_points(vertices[t], faces, sampler), K, H, W) > 0) & keep
        mask = hand_masks[t] & keep
        if proj.sum() >= opt["min_pixels"] and mask.sum() >= opt["min_pixels"]:
            out[t] = np.sqrt(proj.sum() / mask.sum())
    return out


def object_size_ratios(mesh, R, t, K, obj_masks, hand_masks, opt=None):
    """(F,) sqrt(area of the projected mesh / area of the object mask), both outside the hand mask dilated by
    `hand_margin`; nan where either has fewer than `min_pixels` pixels. Above 1: the object is placed too close
    for its size to match its size in the image."""
    import trimesh

    opt = {**DEFAULTS, **(opt or {})}
    F, H, W = obj_masks.shape
    P = trimesh.sample.sample_surface(mesh, 2 * int(opt["samples"]), seed=0)[0]
    out = np.full(F, np.nan)
    for f in range(F):
        if not obj_masks[f].any():
            continue
        keep = ~binary_dilation(hand_masks[f], iterations=max(opt["hand_margin"], 1)) if hand_masks[f].any() else True
        proj = (front_depth(P @ R[f].T + t[f], K, H, W) > 0) & keep
        mask = obj_masks[f] & keep
        if proj.sum() >= opt["min_pixels"] and mask.sum() >= opt["min_pixels"]:
            out[f] = np.sqrt(proj.sum() / mask.sum())
    return out


def size_curve(ratios, window, level=1.0):
    """(F,) change of a size ratio over the video, at `level`: level * its window median / its median over the
    video; `level` everywhere when no frame has a ratio (then the size has no say in the vote)."""
    if not np.isfinite(ratios).any():
        return np.full(len(ratios), float(level))
    return level * window_scale(ratios, window) / np.nanmedian(ratios)


def vote(a, b, c):
    """(F,) median of three estimates per frame."""
    return np.median(np.stack([a, b, c]), axis=0)


def held_runs(R, t):
    """[(a, b)] stretches a..b-1 of two or more frames with exactly the same pose (object_init holds static stretches)."""
    same = (np.abs(np.diff(t, axis=0)).max(axis=1) == 0) & (np.abs(np.diff(R, axis=0)).reshape(len(t) - 1, -1).max(axis=1) == 0)
    out, i = [], 0
    while i < len(same):
        if same[i]:
            j = i
            while j < len(same) and same[j]:
                j += 1
            out.append((i, j + 1))
            i = j
        else:
            i += 1
    return out


def object_factor(size_change, hand_change, R, t):
    """(F,) factor on the distance of the object: median of 1, the change of its size ratio and the factor the
    hand got relative to the MoGe estimate; one value (the median) over every stretch where the pose is held."""
    c = vote(np.ones(len(hand_change)), size_change, hand_change)
    for a, b in held_runs(R, t):
        c[a:b] = np.median(c[a:b])
    return c


def move_object(R, t, centre, factor):
    """t (F,3) with the point `centre` of the mesh frame moved to `factor` times its distance, on its camera ray."""
    x = t + R @ centre
    return factor[:, None] * x - R @ centre


def window_scale(ratios, window):
    """(F,) slowly changing scale: median of the counted ratios in a centred window, linearly
    interpolated over frames whose window has none."""
    r = np.asarray(ratios, np.float64)
    if not np.isfinite(r).any():
        raise ValueError("no counted frame for the window scale")
    F, h = len(r), int(window) // 2
    k = np.array([np.nanmedian(r[max(0, t - h):t + h + 1]) if np.isfinite(r[max(0, t - h):t + h + 1]).any()
                  else np.nan for t in range(F)])
    ok = np.isfinite(k)
    return np.interp(np.arange(F), np.flatnonzero(ok), k[ok])


def move_hand(transl, joints, k):
    """MANO translation (F,3) after moving the hand by the per-frame depth scale k (F,) of window_scale
    (see the module docstring)."""
    centre = np.asarray(joints, np.float64).mean(axis=1)                 # (F,3)
    return transl + (np.asarray(k, np.float64) - 1.0)[:, None] * centre
