"""Stage `hand_init` (environment: haptic): MANO hand trajectory of every frame with HaPTIC.

Inputs from the cache: the hand masks (stage `masks`) and the intrinsics K (stage `depth`).

  1. hand box per frame = bounding box of the hand mask; frames without a mask are interpolated and
     the boxes are smoothed over time
  2. HaPTIC runs on 8-frame clips cropped around the boxes and predicts, per frame, 16 joint
     rotations, the hand shape, a weak-perspective camera and a depth
  3. the crop camera is converted to a translation in the camera frame of the full image with
     HaPTIC's own formula, using K
  4. the result is written in the course convention: axis-angle pose (F,48), MANO `transl` (F,3)
     and one shape vector (median over the frames)

Differences from HaPTIC's demo, both on purpose:
  * the hand box comes from the SAM 3 mask, not from a whole-body person detector (ViTDet + ViTPose):
    the videos show an arm only, and the mask is already there
  * the intrinsics are the ones of the `depth` stage, not HaPTIC's default guess
    f = sqrt(W^2 + H^2) (800 px for 640x480, about twice the MoGe-3 estimate), so that the hand and
    the object share one camera

Run by main/run.py as:  <haptic python> main/stages/hand_init.py --videos easy_01 ... --mano_dir mano_models
"""
import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from main.cache import Cache, frame_paths, video_shape  # noqa: E402

DEFAULTS = {
    "haptic_dir": "submodules/haptic",
    "checkpoint": "output/release/mix_all/checkpoints/last.ckpt",      # inside haptic_dir
    "box_expand": 1.5,          # HaPTIC's factor on the hand box before its own 2x crop margin
    "box_smooth_sigma": 2.0,    # frames, Gaussian smoothing of the box centre and size
    "clip_overlap": 6,          # overlapping frames between 8-frame clips (stride 2, Bartlett SO(3) blending)
    "depth_weak_weight": 0.0005,  # screened least-squares anchor weight on weak-perspective depth
    "depth_huber_delta": 0.03,  # m, Huber IRLS threshold on |z - z_weak| (0 = pure L2)
    "depth_contact_weight": 0.25,  # relative anchor weight on frames where hand mask touches object mask
}


# ------------------------------------------------------------------ hand boxes
def boxes_from_masks(masks):
    """(F,H,W) bool -> (F,4) boxes [x1, y1, x2, y2] in pixels; NaN where the mask is empty."""
    boxes = np.full((len(masks), 4), np.nan)
    for t, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        if len(xs):
            boxes[t] = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    return boxes


def fill_missing(values):
    """Linear interpolation over time of rows that contain NaN (ends: nearest valid row)."""
    values = np.asarray(values, dtype=np.float64).copy()
    valid = ~np.isnan(values).any(axis=1)
    if not valid.any():
        raise ValueError("no frame has a hand mask")
    t = np.arange(len(values))
    for c in range(values.shape[1]):
        values[:, c] = np.interp(t, t[valid], values[valid, c])
    return values


def smooth(values, sigma):
    """Gaussian smoothing along time of (F,C) values; edges are padded by reflection."""
    values = np.asarray(values, dtype=np.float64)
    if sigma <= 0 or len(values) < 3:
        return values.copy()
    radius = min(int(np.ceil(3 * sigma)), len(values) - 1)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="reflect")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(values.shape[1])], axis=1)


def box_center_scale(boxes, expand):
    """Boxes (F,4) -> HaPTIC's `center` (F,2) and `scale` (F,2) = [w, h] / 100 * expand."""
    boxes = np.asarray(boxes, dtype=np.float64)
    center = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    size = np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1)
    return center, size / 100.0 * expand


# ------------------------------------------------------------ MANO convention
def rotmats_to_pose48(global_orient, hand_pose):
    """Rotation matrices (F,1,3,3) and (F,15,3,3) -> axis-angle pose (F,48), course convention."""
    from scipy.spatial.transform import Rotation

    R = np.concatenate([np.asarray(global_orient), np.asarray(hand_pose)], axis=1)      # (F,16,3,3)
    F = len(R)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(F, 48)


def single_betas(betas):
    """Per-frame shape (F,10) -> one shape vector for the video (median)."""
    return np.median(np.asarray(betas, dtype=np.float64), axis=0)


def project(points, K):
    """Camera-frame points (...,3) -> pixel coordinates (...,2)."""
    return points[..., :2] / points[..., 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def mask_agreement(vertices, K, masks):
    """Self-check: per frame, the share of projected MANO vertices that fall on the hand mask."""
    F, H, W = masks.shape
    uv = np.round(project(vertices, K)).astype(int)
    inside = np.full(F, np.nan)
    for t in range(F):
        if not masks[t].any():
            continue
        u, v = uv[t, :, 0], uv[t, :, 1]
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        hit = np.zeros(len(u), bool)
        hit[ok] = masks[t][v[ok], u[ok]]
        inside[t] = hit.mean()
    return inside


def project_so3(M):
    """Nearest proper rotation matrix (det = +1) to 3x3 matrix M in Frobenius norm."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def solve_screened_depth(dz, z_weak, w_weak, frame_weights=None, huber_delta=0.0, irls_iters=5):
    """Fuse frame-to-frame depth steps dz (F-1,) with per-frame weak-perspective depth z_weak (F,).

    Minimizes sum_t ((z[t+1] - z[t]) - dz[t])^2 + sum_t w_t * rho_huber(z[t] - z_weak[t]).
    Short-term motion follows HaPTIC's temporal delta-depth while long-term drift is anchored to z_weak,
    with Huber IRLS downweighting transient z_weak outliers and optional frame_weights downweighting occluded frames.
    """
    z_weak = np.asarray(z_weak, dtype=np.float64)
    dz = np.asarray(dz, dtype=np.float64)
    F = len(z_weak)
    if F <= 1:
        return z_weak.copy()
    if w_weak <= 0.0:
        return np.concatenate([[z_weak[0]], z_weak[0] + np.cumsum(dz)])
    base_w = np.full(F, float(w_weak), dtype=np.float64)
    if frame_weights is not None:
        base_w = base_w * np.asarray(frame_weights, dtype=np.float64)

    L = np.zeros((F, F), dtype=np.float64)
    rhs_dz = np.zeros(F, dtype=np.float64)
    for t in range(F - 1):
        L[t, t] += 1.0
        L[t + 1, t + 1] += 1.0
        L[t, t + 1] -= 1.0
        L[t + 1, t] -= 1.0
        rhs_dz[t] -= dz[t]
        rhs_dz[t + 1] += dz[t]

    w = base_w.copy()
    n_iter = max(1, int(irls_iters)) if float(huber_delta) > 0.0 else 1
    z = z_weak.copy()
    idx = np.arange(F)
    for _ in range(n_iter):
        A = L.copy()
        A[idx, idx] += np.maximum(w, 1e-12)
        z = np.linalg.solve(A, rhs_dz + w * z_weak)
        if float(huber_delta) > 0.0:
            res = np.abs(z - z_weak)
            psi = np.where(res > float(huber_delta), float(huber_delta) / np.maximum(res, 1e-12), 1.0)
            w = base_w * psi
    return z


# ------------------------------------------------------------------- HaPTIC
def run_video(model, mano, video_id, data_dir, cache_dir, opt, device):
    import torch
    from demo import get_depth_by_weak2full, integrate_depth
    from haptic.datasets.seq2clip import split_to_list_dl
    from haptic.utils.renderer import cam_crop_to_full_w_depth
    from nnutils import model_utils

    F, H, W = video_shape(data_dir, video_id)
    cache = Cache(cache_dir, video_id, (F, H, W))
    mask_data = cache.load("masks", keys=["hand", "object"])
    masks, obj_masks = mask_data["hand"], mask_data["object"]
    K = cache.load("depth", keys=["K"])["K"]

    raw_boxes = boxes_from_masks(masks)
    boxes = smooth(fill_missing(raw_boxes), opt["box_smooth_sigma"])
    center, scale = box_center_scale(boxes, opt["box_expand"])
    seq = {     # the sequence description HaPTIC's own detector step would produce
        "seq": video_id,
        "img_dir": data_dir,
        "imgname": [os.path.relpath(p, data_dir) for p in frame_paths(data_dir, video_id)],
        "center": center, "scale": scale,
        "focal": np.tile(K, (F, 1, 1))[:, None],
        "is_right": np.ones(F, dtype=np.int64),
        "cTw": np.tile(np.eye(4), (F, 1, 1)),
        "hand_pose": np.zeros((F, 45)), "hand_tsl": np.zeros((F, 3)),
    }
    clip_len = model.cfg.MODEL.NUM_FRAMES
    overlap = min(int(opt.get("clip_overlap", 1)), max(clip_len - 1, 0)) if clip_len > 1 else 0
    w_weak = float(opt.get("depth_weak_weight", 0.0))
    loader = split_to_list_dl(model.cfg, seq, clip_len, overlap, box_mode="box_size_same", rescale_factor=2)

    # Bartlett (triangular) weights inside a clip so clip-centre predictions outweigh noisy borders
    clip_w = np.minimum(np.arange(1, clip_len + 1), np.arange(clip_len, 0, -1)).astype(np.float64)

    w_sum = np.zeros(F, dtype=np.float64)
    rot_acc = np.zeros((F, 16, 3, 3), dtype=np.float64)
    betas_acc = np.zeros((F, 10), dtype=np.float64)
    verts_acc = np.zeros((F, 778, 3), dtype=np.float64)
    pred_cam_acc = np.zeros((F, 3), dtype=np.float64)
    z_weak_acc = np.zeros(F, dtype=np.float64)
    box_center_acc = np.zeros((F, 2), dtype=np.float64)
    box_size_acc = np.zeros(F, dtype=np.float64)
    dz_acc = np.zeros(max(F - 1, 0), dtype=np.float64)
    dz_w = np.zeros(max(F - 1, 0), dtype=np.float64)

    legacy_cam = [None] * F
    depth0 = 0
    with torch.no_grad():
        for b, batch in enumerate(loader):
            batch = model_utils.to_cuda(batch, device)
            pred = model(batch)
            intr, size = batch["intr"][0], batch["img_size"][0]
            box_center, box_size = batch["box_center"][0], batch["box_size"][0]
            z_weak_clip = get_depth_by_weak2full(pred["pred_cam"], intr, size, box_center, box_size).float().cpu().numpy()
            pred_depth_raw = pred["pred_depth"].squeeze(1).float().cpu().numpy()
            if b == 0:
                depth0 = get_depth_by_weak2full(pred["pred_cam"][0:1], intr[0:1], size[0:1], box_center[0:1], box_size[0:1])
            depth0, pred["pred_depth"] = integrate_depth(depth0, pred)
            cam = cam_crop_to_full_w_depth(pred["pred_cam"], intr, size[:, 1], size[:, 0], box_center, box_size,
                                           pred["pred_depth"].squeeze(1))

            params = pred["pred_mano_params"]
            R_clip = np.concatenate([
                params["global_orient"].float().cpu().numpy(),
                params["hand_pose"].float().cpu().numpy(),
            ], axis=1)
            betas_clip = params["betas"].float().cpu().numpy()
            verts_clip = pred["pred_vertices"].float().cpu().numpy()
            pcam_clip = pred["pred_cam"].float().cpu().numpy()
            bc_clip = box_center.float().cpu().numpy()
            bs_clip = box_size.float().cpu().numpy()
            idxs = loader.dataset.index_list[b]

            seen_in_clip = set()
            for j, t in enumerate(idxs):
                if t in seen_in_clip:
                    continue
                seen_in_clip.add(t)
                if legacy_cam[t] is None:
                    legacy_cam[t] = cam[j].float().cpu().numpy()
                wj = clip_w[j] if j < len(clip_w) else 1.0
                w_sum[t] += wj
                rot_acc[t] += wj * R_clip[j]
                betas_acc[t] += wj * betas_clip[j]
                verts_acc[t] += wj * verts_clip[j]
                pred_cam_acc[t] += wj * pcam_clip[j]
                z_weak_acc[t] += wj * z_weak_clip[j]
                box_center_acc[t] += wj * bc_clip[j]
                box_size_acc[t] += wj * bs_clip[j]

            for j in range(len(idxs) - 1):
                t0, t1 = idxs[j], idxs[j + 1]
                if t1 == t0 + 1 and t0 < F - 1:
                    we = min(clip_w[j], clip_w[j + 1])
                    dz_acc[t0] += we * (pred_depth_raw[j + 1] - pred_depth_raw[j])
                    dz_w[t0] += we

    missing = np.flatnonzero(w_sum == 0).tolist()
    if missing:
        raise RuntimeError(f"{video_id}: HaPTIC returned no result for frames {missing[:10]}")

    R_avg = np.empty((F, 16, 3, 3), dtype=np.float64)
    for t in range(F):
        for j in range(16):
            R_avg[t, j] = project_so3(rot_acc[t, j] / w_sum[t])
    betas_per_frame = betas_acc / w_sum[:, None]
    verts_per_frame = verts_acc / w_sum[:, None, None]

    if overlap <= 1 and w_weak <= 0.0:
        transl = np.stack(legacy_cam).astype(np.float64)
    else:
        from scipy.ndimage import binary_dilation
        dz = np.where(dz_w > 0, dz_acc / np.maximum(dz_w, 1e-12), 0.0)
        z_weak = z_weak_acc / w_sum
        c_w = float(opt.get("depth_contact_weight", 1.0))
        if c_w < 1.0:
            touch = np.array([bool((binary_dilation(masks[t], iterations=3) & obj_masks[t]).any()) for t in range(F)])
            fw = np.where(touch, c_w, 1.0)
        else:
            fw = None
        z_fused = solve_screened_depth(dz, z_weak, w_weak, frame_weights=fw, huber_delta=float(opt.get("depth_huber_delta", 0.0)))
        pcam_t = torch.tensor(pred_cam_acc / w_sum[:, None], dtype=torch.float32)
        intr_t = torch.tensor(np.tile(K, (F, 1, 1)), dtype=torch.float32)
        H_t = torch.full((F,), float(H), dtype=torch.float32)
        W_t = torch.full((F,), float(W), dtype=torch.float32)
        bc_t = torch.tensor(box_center_acc / w_sum[:, None], dtype=torch.float32)
        bs_t = torch.tensor(box_size_acc / w_sum, dtype=torch.float32)
        zf_t = torch.tensor(z_fused, dtype=torch.float32)
        transl = cam_crop_to_full_w_depth(pcam_t, intr_t, H_t, W_t, bc_t, bs_t, zf_t).numpy().astype(np.float64)

    pose = rotmats_to_pose48(R_avg[:, :1], R_avg[:, 1:])
    betas = single_betas(betas_per_frame)

    # self-checks with the course MANO settings
    def course_mano(betas_arr, transl_):
        o = mano(global_orient=torch.tensor(pose[:, :3], dtype=torch.float32),
                 hand_pose=torch.tensor(pose[:, 3:], dtype=torch.float32),
                 betas=torch.tensor(betas_arr, dtype=torch.float32),
                 transl=torch.tensor(transl_, dtype=torch.float32))
        return o.vertices.detach().numpy()

    same = np.abs(course_mano(betas_per_frame, np.zeros_like(transl)) - verts_per_frame).max()
    vertices = course_mano(np.tile(betas, (F, 1)), transl)
    inside = mask_agreement(vertices, K, masks)

    cache.save("hand_init", pose=pose, transl=transl, betas=betas)
    print(f"[{video_id}] hand_init: {int(np.isnan(raw_boxes).any(axis=1).sum())} frames without mask interpolated, "
          f"overlap {overlap}, w_weak {w_weak}, "
          f"MANO vs HaPTIC vertices max diff {1000 * same:.2f} mm, "
          f"depth {transl[:, 2].min():.3f}..{transl[:, 2].max():.3f} m, "
          f"vertices on mask: median {100 * np.nanmedian(inside):.0f}%, worst frame {100 * np.nanmin(inside):.0f}%",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--mano_dir", required=True)
    ap.add_argument("--options", default="{}", help="JSON: the `hand_init` section of main/config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    opt = {**DEFAULTS, **json.loads(a.options)}
    data_dir, cache_dir, mano_dir = (os.path.abspath(p) for p in (a.data_dir, a.cache_dir, a.mano_dir))

    # HaPTIC resolves its config, MANO files and checkpoints relative to its own folder
    haptic_dir = os.path.abspath(opt["haptic_dir"])
    os.chdir(haptic_dir)
    sys.path.insert(0, haptic_dir)

    import smplx
    import torch
    from demo import load_haptic_model

    device = "cuda:0"
    model = load_haptic_model(opt["checkpoint"], device)
    mano = smplx.MANO(mano_dir, is_rhand=True, use_pca=False, flat_hand_mean=True)
    for video_id in a.videos:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        run_video(model, mano, video_id, data_dir, cache_dir, opt, device)


if __name__ == "__main__":
    main()
