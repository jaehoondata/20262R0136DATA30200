"""Stage `optimize` (`optimize.method: hoi_joint`, environment: `foundationpose`):
three-phase differentiable Hand-Object Interaction post-optimization.

Phase 1 (Global Alignment):
  Aligns the HaPTIC hand and FoundationPose/MoGe object in one camera frame using
  per-frame depth scales along camera rays and a constant hand offset, guided by
  2D silhouette, unoccluded MoGe depth, occlusion depth-order, SDF contact/penetration,
  and temporal smoothness.

Phase 2 (Object Pose Refinement):
  Refines per-frame object rotations and translations (keeping resting stretches of
  `object_init` locked to a single pose) against occlusion-aware object silhouette,
  unoccluded MoGe depth, occlusion order, and rotational/translational smoothness.

Phase 3 (Joint EasyHOI-style HOI Refinement):
  Jointly refines MANO hand translation, wrist orientation, and finger articulation
  (and optionally object pose) with occlusion-aware 2D silhouette, occlusion depth-order,
  3D SDF penetration and fingertip/palm contact, initialization anchors (which hold
  non-contact frames near the initial pose), and temporal/grasp-relative smoothness.

Object placement (main/object_place.py, `place_object`):
  With the hand of Phase 3 fixed, moves the object of single frames (position only, at most 10 mm where the
  object is trusted and 30 mm where it is not) so that the hand is not sunk deeper than 10 mm into it and
  the fingertips and palm that were at its surface stay there.

Run by main/run.py as:
  <foundationpose python> main/stages/optimize_hoi.py --videos easy_01 ... --mano_npz ...
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn
import trimesh
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from main.cache import Cache, video_shape  # noqa: E402
from main.mano_torch import ManoLayer, TIP_VERTICES, rodrigues  # noqa: E402
from main.object_place import gather_object, place_object  # noqa: E402

DEFAULTS = {
    "renderer": "nvdiffrast",
    "chunk_size": 64,
    "z_near": 0.05,
    "z_far": 10.0,
    "sdf_clip_px": 25.0,
    "min_mask_px": 100,
    "min_depth_px": 50,
    "min_occ_px": 10,
    "depth_huber_beta": 0.02,
    "occ_margin": 0.005,
    "contact_dilate": 3,
    "sdf_pitch": 0.0015,
    "sdf_close_radius": 0.015,
    "sdf_pad": 0.05,
    "pen_margin": 0.002,
    "contact_range": 0.025,
    "grasp_range": 0.06,
    # Phase switches
    "run_phase1": True,
    "run_phase2": False,
    "run_phase3": True,
    "phase3_joint_object": False,
    # Phase 1: global depth & alignment
    "p1_steps": 120,
    "p1_lr": 0.01,
    "p1_const_mode": "ray",
    "p1_use_depth_vote": True,
    "p1_freeze_obj": True,
    "p1_w_hand_vote": 2500.0,
    "p1_hand_vote_margin": 0.032,
    "p1_moge_contact_gap": 0.040,
    "p1_moge_contact_share": 0.25,
    "p1_touch_bleed_margin": 0.035,
    "p1_w_table": 0.0,              # hand-table term: palm joints must not lie behind the table (0: off)
    "p1_table_tol": 0.010,          # m, depth behind the table surface that is not penalised
    "p1_table_both": True,          # True: the palm must lie behind the table both in the frame's own depth scale
                                    # and in the video's median scale (the farther of the two planes) to be penalised
    "p1_table_project": True,       # after Phase 1, pull a palm that is still behind the table forward by exactly that much
    "p1_table_slope": 0.003,        # m, largest change of that pull between neighbouring frames
    "p1_table_release": False,      # frames with the hand close to the table: the depth map decides, not the vote
    "p1_table_near_lo": 0.040,      # m, MoGe hand surface this close to the table: vote weight 0
    "p1_table_near_hi": 0.070,      # m, from this height on: vote weight 1
    "p1_w_sil": 1.0,
    "p1_w_depth": 15.0,
    "p1_w_occ": 20.0,
    "p1_w_pen": 0.0,
    "p1_w_contact": 1.5,
    "p1_w_vel_s": 200.0,
    "p1_w_acc_s": 500.0,
    "p1_w_obj_s_reg": 5.0,
    "p1_w_static_obj": 5000.0,
    "p1_w_const_reg": 10.0,
    # Phase 2: object pose refinement
    "p2_steps": 120,
    "p2_lr_rot": 0.005,
    "p2_lr_t": 0.002,
    "p2_w_sil": 1.0,
    "p2_w_depth": 15.0,
    "p2_w_occ": 10.0,
    "p2_w_vel_rot": 5.0,
    "p2_w_acc_rot": 20.0,
    "p2_w_vel_t": 100.0,
    "p2_w_acc_t": 400.0,
    "p2_w_reg_rot": 2.0,
    "p2_w_reg_t": 200.0,
    "p2_w_f0_rot": 50.0,
    # Phase 3: HOI refinement
    "p3_steps": 150,
    "p3_lr_pose": 0.005,
    "p3_lr_t": 0.002,
    "p3_hand_t_max": 0.005,
    "p3_orient_max": 0.08,
    "p3_finger_max": 0.28,
    "p3_contact_range": 0.04,
    "p3_aligned_margin": 0.004,
    "p3_w_aligned": 100000.0,
    "p3_pen_clip": 0.016,
    "p3_w_hand_sil": 1.0,
    "p3_w_obj_sil": 1.0,
    "p3_w_occ": 10.0,
    "p3_w_pen": 3.0,
    "p3_w_contact": 3.0,
    "p3_w_reg_finger": 12.0,
    "p3_w_reg_orient": 20.0,
    "p3_w_reg_hand_t": 4000.0,
    "p3_w_reg_obj_rot": 5.0,
    "p3_w_reg_obj_t": 400.0,
    "p3_w_f0_obj_rot": 50.0,
    "p3_w_vel_pose": 20.0,
    "p3_w_acc_pose": 80.0,
    "p3_w_acc_joints": 200.0,
    "p3_w_hand_t_vel": 800.0,
    "p3_w_hand_t_acc": 2400.0,
    "p3_w_vel_obj_rot": 10.0,
    "p3_w_acc_obj_rot": 40.0,
    "p3_w_vel_obj_t": 200.0,
    "p3_w_acc_obj_t": 800.0,
    "p3_w_grasp_smooth": 50.0,
    "p3_w_kpt2d": 1.0,
    "p3_kpt2d_margin": 2.5,
    "p3_kpt2d_beta": 5.0,
    "p3_prior_anneal": 1.0,
    "p3_gate_pen_lo": 0.0160,
    "p3_gate_pen_hi": 0.0175,
    "p3_gate_palm_lo": 0.0020,
    "p3_gate_palm_hi": 0.0040,
    # Object placement on the final hand (main/object_place.py)
    "place_object": True,
    "place_near": 0.005,
    "place_tau": 0.010,
    "place_cap_trusted": 0.010,
    "place_cap_untrusted": 0.040,
    "place_step": 0.005,
    "place_max_jump": 0.010,
    "place_grasp_tips": 2,
    "place_gather": True,         # second pass on contact frames: most parts within place_gather_near
    "place_gather_near": 0.010,
    "place_gather_cap": 0.030,
    "place_gather_w_len": 2.0,
    "place_gather_w_off": 0.0,
}


# ------------------------------------------------------------------ projection & renderers
def _project_uv(pts_cam, K, z_near=0.05):
    """Project OpenCV camera-frame points (..., 3) to 2D pixel coordinates (..., 2)."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z = pts_cam[..., 2].clamp(min=float(z_near))
    u = fx * pts_cam[..., 0] / z + cx
    v = fy * pts_cam[..., 1] / z + cy
    return torch.stack([u, v], dim=-1)


def project_to_clip(pts_cam, K, H, W, z_near=0.05, z_far=10.0):
    """Project OpenCV camera-frame points (B,V,3) directly to nvdiffrast clip space (B,V,4).

    nvdiffrast maps y_ndc = -1 to row 0 (top) and y_ndc = +1 to row H (bottom), matching
    OpenCV +y down without any image flip. Pixel center (j + 0.5, i + 0.5) maps to
    (2 * u / W - 1, 2 * v / H - 1).
    """
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    X, Y, Z = pts_cam[..., 0], pts_cam[..., 1], pts_cam[..., 2]
    w_clip = Z.clamp(min=float(z_near))
    x_clip = (2.0 * fx / W) * X + (2.0 * cx / W - 1.0) * Z
    y_clip = (2.0 * fy / H) * Y + (2.0 * cy / H - 1.0) * Z
    z_clip = ((z_far + z_near) / (z_far - z_near)) * Z - (2.0 * z_far * z_near / (z_far - z_near))
    return torch.stack([x_clip, y_clip, z_clip, w_clip], dim=-1)


class NvdiffrastRenderer:
    """Differentiable silhouette and depth renderer backed by nvdiffrast CUDA rasterization."""

    def __init__(self, z_near=0.05, z_far=10.0):
        import nvdiffrast.torch as dr

        self.dr = dr
        self.glctx = dr.RasterizeCudaContext()
        self.z_near = float(z_near)
        self.z_far = float(z_far)

    def render(self, pts_cam, faces, K, H, W):
        """Render (B,V,3) camera-frame mesh -> (sil_aa (B,H,W), depth (B,H,W), valid (B,H,W))."""
        if H % 8 != 0 or W % 8 != 0:
            raise ValueError(f"nvdiffrast requires resolution divisible by 8, got {(H, W)}")
        pos_clip = project_to_clip(pts_cam, K, H, W, self.z_near, self.z_far).contiguous()
        rast, _ = self.dr.rasterize(self.glctx, pos_clip, faces, resolution=[int(H), int(W)])
        valid = rast[..., 3] > 0
        ones = torch.ones((pts_cam.shape[0], pts_cam.shape[1], 1), device=pts_cam.device, dtype=torch.float32)
        sil_raw, _ = self.dr.interpolate(ones, rast, faces)
        sil_aa = self.dr.antialias(sil_raw.contiguous(), rast, pos_clip, faces)[..., 0].clamp(0.0, 1.0)
        z_raw, _ = self.dr.interpolate(pts_cam[..., 2:3].contiguous(), rast, faces)
        depth = torch.where(valid, z_raw[..., 0], torch.zeros_like(z_raw[..., 0]))
        return sil_aa, depth, valid

    def verify_alignment(self, pts_cam_1, faces, K, H, W):
        """Assert that > 90% of in-bounds projected vertices land on the dilated rendered silhouette."""
        with torch.no_grad():
            _, _, valid = self.render(pts_cam_1, faces, K, H, W)
            mask = binary_dilation(valid[0].cpu().numpy(), iterations=2)
            pts = pts_cam_1[0].cpu().numpy()
            z = pts[:, 2]
            u = np.floor(pts[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
            v = np.floor(pts[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
            ok = (z > self.z_near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not ok.any():
                return 1.0
            hit = float(mask[v[ok], u[ok]].mean())
            if hit <= 0.90:
                raise RuntimeError(f"renderer projection mismatch: only {100 * hit:.1f}% of vertices hit silhouette")
            return hit


class SoftPointRenderer:
    """Pure-PyTorch local-patch differentiable splat renderer for CPU unit tests and dry-runs."""

    def __init__(self, radius=3, sigma=1.5, tau=0.015, max_samples=1600):
        self.radius = int(radius)
        self.sigma = float(sigma)
        self.tau = float(tau)
        self.max_samples = int(max_samples)
        offs = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        dy, dx = torch.meshgrid(offs, offs, indexing="ij")
        self.dx = dx.reshape(-1)
        self.dy = dy.reshape(-1)

    def _sample_points(self, pts_cam, faces):
        f_idx = faces.long()
        tri = pts_cam[:, f_idx]  # (B, F_mesh, 3, 3)
        F_mesh = f_idx.shape[0]
        if F_mesh <= 200:
            # Dense deterministic barycentric grid for coarse synthetic meshes (e.g. a 12-face box)
            bary = torch.tensor(
                [
                    [0.7, 0.15, 0.15],
                    [0.15, 0.7, 0.15],
                    [0.15, 0.15, 0.7],
                    [0.4, 0.4, 0.2],
                    [0.4, 0.2, 0.4],
                    [0.2, 0.4, 0.4],
                    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                ],
                device=pts_cam.device,
                dtype=pts_cam.dtype,
            )
            samples = torch.einsum("sk,bfkd->bfsd", bary, tri).reshape(pts_cam.shape[0], -1, 3)
            pts = torch.cat([pts_cam, samples], dim=1)
        else:
            centroids = tri.mean(dim=2)
            pts = torch.cat([pts_cam, centroids], dim=1)
        if pts.shape[1] > self.max_samples:
            step = max(1, pts.shape[1] // self.max_samples)
            pts = pts[:, ::step][:, : self.max_samples]
        return pts

    def render(self, pts_cam, faces, K, H, W):
        """Render (B,V,3) -> (sil_aa (B,H,W), depth (B,H,W), valid (B,H,W)) via local splats."""
        pts = self._sample_points(pts_cam, faces)
        B, M, _ = pts.shape
        device = pts.device
        dx = self.dx.to(device)
        dy = self.dy.to(device)
        K_off = dx.shape[0]

        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        Z = pts[..., 2].clamp(min=1e-4)
        u = fx * pts[..., 0] / Z + cx
        v = fy * pts[..., 1] / Z + cy

        ui = torch.floor(u).detach().long()
        vi = torch.floor(v).detach().long()
        ix = ui.unsqueeze(-1) + dx.long().view(1, 1, K_off)
        iy = vi.unsqueeze(-1) + dy.long().view(1, 1, K_off)
        in_bounds = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (pts[..., 2:3] > 0.05)

        ix_c = ix.clamp(0, W - 1)
        iy_c = iy.clamp(0, H - 1)
        d2 = ((ix_c.float() + 0.5) - u.unsqueeze(-1)) ** 2 + ((iy_c.float() + 0.5) - v.unsqueeze(-1)) ** 2
        w_xy = torch.exp(-d2 / (2.0 * self.sigma * self.sigma)) * in_bounds.float()

        b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, M, K_off)
        lin = (b_idx * (H * W) + iy_c * W + ix_c).reshape(-1)

        occ_flat = torch.zeros(B * H * W, device=device, dtype=pts.dtype)
        occ_flat.scatter_add_(0, lin, w_xy.reshape(-1))
        occ = occ_flat.view(B, H, W)
        sil_aa = 1.0 - torch.exp(-occ)

        # Hard min depth per pixel (non-differentiable reference) for numerically stable soft-min
        z_rep = Z.unsqueeze(-1).expand(B, M, K_off)
        z_cand = torch.where(w_xy > 0.1, z_rep.detach(), torch.full_like(z_rep, 100.0))
        z_min_flat = torch.full((B * H * W,), 100.0, device=device, dtype=pts.dtype)
        z_min_flat.scatter_reduce_(0, lin, z_cand.reshape(-1), reduce="amin", include_self=True)
        z_ref = z_min_flat.reshape(-1)[lin].view(B, M, K_off)

        w_z = w_xy * torch.exp(-((z_rep - z_ref).clamp(min=-0.2, max=0.5)) / self.tau)
        wsum_flat = torch.zeros(B * H * W, device=device, dtype=pts.dtype)
        wz_flat = torch.zeros(B * H * W, device=device, dtype=pts.dtype)
        wsum_flat.scatter_add_(0, lin, w_z.reshape(-1))
        wz_flat.scatter_add_(0, lin, (w_z * z_rep).reshape(-1))

        wsum = wsum_flat.view(B, H, W)
        valid = occ > 0.1
        depth = torch.where(valid, wz_flat.view(B, H, W) / wsum.clamp(min=1e-6), torch.zeros_like(wsum))
        return sil_aa.clamp(0.0, 1.0), depth, valid

    def verify_alignment(self, pts_cam_1, faces, K, H, W):
        return 1.0


def build_renderer(opt):
    name = opt.get("renderer", "nvdiffrast")
    if name == "nvdiffrast":
        return NvdiffrastRenderer(opt["z_near"], opt["z_far"])
    if name == "soft":
        return SoftPointRenderer()
    raise ValueError(f"unknown renderer {name!r}, choose 'nvdiffrast' or 'soft'")


# ------------------------------------------------------------------ precomputation helpers
def mask_sdf_2d(masks, clip_px=25.0):
    """(F,H,W) bool -> (F,H,W) float32 in [-1, 1]; <= 0 inside mask, > 0 outside, 0 on empty frames."""
    masks = np.asarray(masks, dtype=bool)
    out = np.zeros(masks.shape, dtype=np.float32)
    clip = float(clip_px)
    for t, m in enumerate(masks):
        if not m.any():
            continue
        out_d = distance_transform_edt(~m)
        in_d = distance_transform_edt(m)
        out[t] = np.clip((out_d - in_d) / clip, -1.0, 1.0).astype(np.float32)
    return out


def build_object_sdf(mesh_centered, pitch=0.0015, close_radius=0.015, pad=0.05, seed=0):
    """Build a solid 3D signed distance grid (Z,Y,X) in the centered object mesh frame."""
    lo, hi = mesh_centered.bounds
    pad_total = max(float(close_radius) + 4.0 * float(pitch), float(pad))
    origin = (lo - pad_total).astype(np.float32)
    shape = np.ceil((hi - lo + 2.0 * pad_total) / pitch).astype(int) + 1
    n = int(30 * mesh_centered.area / (pitch ** 2)) + 10_000
    pts = trimesh.sample.sample_surface(mesh_centered, n, seed=seed)[0]
    surf = np.zeros(shape, bool)
    idx = np.round((pts - origin) / pitch).astype(int)
    idx = np.clip(idx, 0, np.array(shape) - 1)
    surf[tuple(idx.T)] = True
    r = close_radius / pitch
    if r > 0:
        dilated = distance_transform_edt(~surf) <= r
        closed = (distance_transform_edt(dilated) > r) | surf
    else:
        closed = surf
    solid = binary_fill_holes(closed)
    out = distance_transform_edt(~solid) * pitch
    ins = distance_transform_edt(solid) * pitch
    grid_xyz = np.where(solid, -ins + pitch / 2.0, out - pitch / 2.0).astype(np.float32)
    grid_zyx = np.ascontiguousarray(grid_xyz.transpose(2, 1, 0))
    dims_xyz = np.array(shape, dtype=np.float32)
    return grid_zyx, origin, dims_xyz, float(pitch)


def sample_object_sdf(pts_local, grid_5d, origin, dims_xyz, pitch):
    """Sample object SDF at (B,N,3) object-frame points -> (sdf (B,N) m, in_box (B,N) bool)."""
    B = pts_local.shape[0]
    g = 2.0 * ((pts_local - origin) / pitch) / (dims_xyz - 1.0) - 1.0
    in_box = (g.abs() <= 0.99).all(dim=-1)
    d = Fn.grid_sample(
        grid_5d,
        g.reshape(1, 1, 1, -1, 3),
        align_corners=True,
        padding_mode="border",
    ).reshape(B, pts_local.shape[1])
    return d, in_box


def static_group_indices(R_init, t_init):
    """Map frames with identical consecutive poses (`object_init` held stretches) to shared group IDs."""
    R = np.asarray(R_init)
    t = np.asarray(t_init)
    F = len(t)
    same_prev = np.zeros(F, bool)
    if F > 1:
        same_prev[1:] = (np.abs(np.diff(t, axis=0)).max(axis=1) == 0) & (
            np.abs(np.diff(R, axis=0)).reshape(F - 1, -1).max(axis=1) == 0
        )
    same_next = np.zeros(F, bool)
    if F > 1:
        same_next[:-1] = same_prev[1:]
    in_run = same_prev | same_next

    group_idx = np.empty(F, dtype=np.int64)
    gid = -1
    for i in range(F):
        if i == 0 or not (in_run[i] and same_prev[i]):
            gid += 1
        group_idx[i] = gid
    return group_idx, gid + 1


def prepare_video_targets(hand_masks, obj_masks, depth, opt, z_obj_back=None):
    """Precompute 2D mask SDFs, occlusion-aware masks, depth masks, and contact flags."""
    F = len(hand_masks)
    hand_sdf = mask_sdf_2d(hand_masks, opt["sdf_clip_px"])
    obj_sdf = mask_sdf_2d(obj_masks, opt["sdf_clip_px"])
    hand_eval = ~obj_masks
    obj_eval = ~hand_masks

    hand_depth_eval = np.zeros_like(hand_masks, dtype=bool)
    obj_depth_eval = np.zeros_like(obj_masks, dtype=bool)
    h_front = np.zeros_like(hand_masks, dtype=bool)
    o_front = np.zeros_like(obj_masks, dtype=bool)
    touch = np.zeros(F, dtype=bool)
    dil = int(opt["contact_dilate"])
    bleed_m = float(opt.get("p1_touch_bleed_margin", 0.0))

    for t in range(F):
        hm, om, dm = hand_masks[t], obj_masks[t], depth[t] > 0
        if hm.any() and om.any():
            touch[t] = bool((binary_dilation(hm, iterations=dil) & om).any())
        if hm.any():
            h_erode = binary_erosion(hm, iterations=2)
            o_dil = binary_dilation(om, iterations=2) if om.any() else False
            dm_h = dm
            if touch[t] and z_obj_back is not None and bleed_m > 0.0:
                dm_h = dm & (depth[t] <= float(z_obj_back[t]) + bleed_m)
            hand_depth_eval[t] = h_erode & (~o_dil) & dm_h
        if om.any():
            o_erode = binary_erosion(om, iterations=2)
            h_dil = binary_dilation(hm, iterations=2) if hm.any() else False
            obj_depth_eval[t] = o_erode & (~h_dil) & dm
        h_only = hm & ~om
        o_only = om & ~hm
        if h_only.any():
            h_front[t] = binary_erosion(h_only, iterations=1)
        if o_only.any():
            o_front[t] = binary_erosion(o_only, iterations=1)

    return {
        "hand_mask": hand_masks.astype(np.float32),
        "obj_mask": obj_masks.astype(np.float32),
        "hand_sdf": hand_sdf,
        "obj_sdf": obj_sdf,
        "hand_eval": hand_eval.astype(np.float32),
        "obj_eval": obj_eval.astype(np.float32),
        "hand_depth_eval": hand_depth_eval,
        "obj_depth_eval": obj_depth_eval,
        "h_front": h_front,
        "o_front": o_front,
        "touch": touch,
        "depth": depth.astype(np.float32),
    }


# ------------------------------------------------------------------ differentiable losses
def silhouette_loss(sil_aa, target_mask, target_sdf, eval_mask, min_px=100):
    """Occlusion-aware Soft Dice + nonnegative shifted SDF contour loss."""
    t_eval = target_mask * eval_mask
    t_area = t_eval.sum(dim=(1, 2))
    ok = t_area >= float(min_px)
    if not ok.any():
        return sil_aa.sum() * 0.0
    s_eval = sil_aa * eval_mask
    inter = (s_eval * t_eval).sum(dim=(1, 2))
    denom = s_eval.sum(dim=(1, 2)) + t_area + 1e-6
    dice = 1.0 - (2.0 * inter + 1e-6) / denom
    sdf_term = ((sil_aa - target_mask) * target_sdf * eval_mask).sum(dim=(1, 2)) / (t_area + 1.0)
    return (dice[ok] + sdf_term[ok]).mean()


def depth_loss(z_render, z_moge, valid_render, depth_eval, beta=0.02, min_px=50):
    """Per-frame Huber depth loss over valid rendered pixels inside unoccluded MoGe mask."""
    m = valid_render & depth_eval & (z_moge > 0)
    cnt = m.sum(dim=(1, 2))
    ok = cnt >= int(min_px)
    if not ok.any():
        return z_render.sum() * 0.0
    err = Fn.smooth_l1_loss(z_render, z_moge, reduction="none", beta=float(beta))
    per_frame = (err * m.float()).sum(dim=(1, 2)) / cnt.clamp(min=1).float()
    return per_frame[ok].mean()


def occlusion_order_loss(
    z_hand, valid_hand, z_obj, valid_obj, h_front, o_front, margin=0.005, min_px=10, frame_weights=None
):
    """Enforce front/back z-ordering where rendered hand and object overlap."""
    both = valid_hand & valid_obj
    a = both & h_front
    b = both & o_front
    cnt = a.sum(dim=(1, 2)) + b.sum(dim=(1, 2))
    ok = cnt >= int(min_px)
    if not ok.any():
        return (z_hand.sum() + z_obj.sum()) * 0.0
    loss_a = torch.where(a, Fn.relu(z_hand - z_obj + float(margin)), torch.zeros_like(z_hand))
    loss_b = torch.where(b, Fn.relu(z_obj - z_hand + float(margin)), torch.zeros_like(z_obj))
    per_frame = (loss_a.sum(dim=(1, 2)) + loss_b.sum(dim=(1, 2))) / cnt.clamp(min=1).float()
    if frame_weights is not None:
        per_frame = per_frame * frame_weights
    return per_frame[ok].mean()


def penetration_loss(sdf_vals, in_box, pen_margin=0.002, pen_clip=0.0, frame_weights=None):
    """Penalize hand vertices penetrating the object beyond `pen_margin`, with optional quadratic cap."""
    pen = torch.where(in_box, Fn.relu(-sdf_vals - float(pen_margin)), torch.zeros_like(sdf_vals))
    if float(pen_clip) > 0.0:
        p_c = pen.clamp(max=float(pen_clip))
        term = p_c + 20.0 * p_c * p_c + (pen - p_c)
    else:
        term = pen + 20.0 * pen * pen
    per_frame = term.sum(dim=1)
    if frame_weights is not None:
        per_frame = per_frame * frame_weights
    return per_frame.mean()


PALM_JOINT_INDICES = (0, 1, 4, 7, 10, 13)


def compute_p3_object_trust(V_hand, J_hand, R_obj, p_obj, sdf_args, opt):
    """Return per-frame (F,) trust in [0, 1], suppressing HOI forces where collision cannot be resolved."""
    F = V_hand.shape[0]
    pen_lo, pen_hi = float(opt.get("p3_gate_pen_lo", 0.0)), float(opt.get("p3_gate_pen_hi", 0.0))
    palm_lo, palm_hi = float(opt.get("p3_gate_palm_lo", 0.0)), float(opt.get("p3_gate_palm_hi", 0.0))
    if pen_hi <= 0.0 and palm_hi <= 0.0:
        return torch.ones((F,), device=V_hand.device, dtype=V_hand.dtype)

    with torch.no_grad():
        local_v = torch.einsum("fvi,fij->fvj", V_hand - p_obj.unsqueeze(1), R_obj)
        sd_v, in_v = sample_object_sdf(local_v, *sdf_args)
        pen_v = torch.where(in_v, torch.relu(-sd_v), torch.zeros_like(sd_v)).max(dim=1).values
        w_pen = (
            ((pen_hi - pen_v) / max(pen_hi - pen_lo, 1e-6)).clamp(0.0, 1.0)
            if pen_hi > 0.0
            else torch.ones_like(pen_v)
        )

        J_palm = J_hand[:, PALM_JOINT_INDICES]
        local_j = torch.einsum("fji,fik->fjk", J_palm - p_obj.unsqueeze(1), R_obj)
        sd_j, in_j = sample_object_sdf(local_j, *sdf_args)
        pen_palm = torch.where(in_j, torch.relu(-sd_j), torch.zeros_like(sd_j)).max(dim=1).values
        w_palm = (
            ((palm_hi - pen_palm) / max(palm_hi - palm_lo, 1e-6)).clamp(0.0, 1.0)
            if palm_hi > 0.0
            else torch.ones_like(pen_palm)
        )
        return w_pen * w_palm


def _bounded_delta(raw, limit):
    """Smoothly bound an optimization residual within (-limit, limit) via tanh when `limit > 0`."""
    lim = float(limit)
    if lim > 0.0:
        return lim * torch.tanh(raw / lim)
    return raw


def moge_contact_inconsistency(depth, hand_masks, obj_masks, gap=0.040, dilate=3, beside=15):
    """Share of the contact frames on which the MoGe depth puts the hand more than `gap` behind the object
    right beside it, which a hand that touches the object cannot be. Per contact frame (the hand mask, grown by
    `dilate` px, meets the object mask): 20th percentile of the depth on the hand pixels (eroded, away from the
    object) minus the median depth on the object pixels within `beside` px of the hand. Returns (share, count)."""
    n = bad = 0
    for hm, om, z in zip(hand_masks, obj_masks, depth):
        if not (hm.any() and om.any()) or not (binary_dilation(hm, iterations=dilate) & om).any():
            continue
        a = binary_erosion(hm, iterations=dilate) & ~binary_dilation(om, iterations=dilate) & (z > 0)
        b = om & binary_dilation(hm, iterations=beside) & ~binary_dilation(hm, iterations=dilate) & (z > 0)
        if a.sum() < 50 or b.sum() < 30:
            continue
        n += 1
        bad += int(np.percentile(z[a], 20) - np.median(z[b]) > gap)
    return (bad / n if n else 0.0), bad


def compute_depth_vote_priors(V_hand_0_np, f_hand_np, K, depth_np, hand_masks, obj_masks, mesh, R_init_np, t_init_np):
    """Compute multi-cue 3-way median depth-vote scales from main.hand_depth (pure NumPy/SciPy)."""
    from main.hand_depth import (
        DEFAULTS as HD_DEFAULTS,
        hand_depth_scale,
        hand_size_ratios,
        object_factor,
        object_size_ratios,
        size_curve,
        vote,
        window_scale,
    )

    F = len(V_hand_0_np)
    hd = dict(HD_DEFAULTS)
    try:
        k_const, ratios = hand_depth_scale(V_hand_0_np, f_hand_np, K, depth_np, hand_masks, obj_masks, hd)
    except ValueError:
        ones = np.ones(F, dtype=np.float64)
        return ones, ones, ones, False

    k_moge = window_scale(ratios, hd["window"])
    size_h = hand_size_ratios(V_hand_0_np, f_hand_np, K, hand_masks, obj_masks, hd)
    k_size = size_curve(size_h, hd["window"], k_const)
    k_vote = vote(k_moge, k_size, np.full_like(k_moge, k_const))

    size_o = object_size_ratios(mesh, R_init_np, t_init_np, K, obj_masks, hand_masks, hd)
    o_sc = size_curve(size_o, hd["window"])
    ratio_vk = k_vote / np.maximum(k_moge, 1e-6)
    s_scene_raw = vote(np.ones_like(k_moge), o_sc, ratio_vk)
    c_obj = object_factor(o_sc, ratio_vk, R_init_np, t_init_np)
    return (
        k_vote.astype(np.float64),
        s_scene_raw.astype(np.float64),
        c_obj.astype(np.float64),
        True,
    )


def contact_loss(sdf_vals, in_box, touch, tip_idx, grasp_mask, contact_range=0.025, grasp_range=0.06, frame_weights=None):
    """Pull near fingertips and nearest grasp vertex toward the object surface on contact frames."""
    if not touch.any():
        return sdf_vals.sum() * 0.0
    sdf_t = sdf_vals[touch]
    box_t = in_box[touch]
    d_tip = sdf_t[:, tip_idx]
    b_tip = box_t[:, tip_idx]
    ok_tip = b_tip & (d_tip > 0.0) & (d_tip < float(contact_range))
    tip_loss = torch.where(ok_tip, d_tip, torch.zeros_like(d_tip)).sum(dim=1)

    d_grasp = torch.where(
        box_t[:, grasp_mask],
        Fn.relu(sdf_t[:, grasp_mask]),
        torch.full_like(sdf_t[:, grasp_mask], 1.0),
    )
    min_g = d_grasp.min(dim=1).values
    grasp_loss = torch.where(min_g < float(grasp_range), min_g, torch.zeros_like(min_g))
    per_touch = tip_loss + grasp_loss
    if frame_weights is not None:
        per_touch = per_touch * frame_weights[touch]
    return per_touch.mean()


def aligned_joint_change(J, J_ref):
    """(F,21) distance of each joint of J from J_ref after a per-frame similarity (Procrustes) alignment of J onto
    J_ref: the change of the hand's articulation alone, as the Hand score compares it."""
    mj, mr = J.mean(dim=1, keepdim=True), J_ref.mean(dim=1, keepdim=True)
    a, b = J - mj, J_ref - mr
    U, S, Vh = torch.linalg.svd(torch.einsum("fji,fjk->fik", a, b))
    d = torch.sign(torch.linalg.det(torch.einsum("fij,fjk->fik", U, Vh)))
    D = torch.ones_like(S); D[:, -1] = d
    R = torch.einsum("fij,fj,fjk->fik", U, D, Vh)                     # a @ R ~ b
    scale = (S * D).sum(dim=1) / (a ** 2).sum(dim=(1, 2)).clamp(min=1e-12)
    aligned = scale[:, None, None] * torch.einsum("fji,fik->fjk", a, R) + mr
    return torch.linalg.norm(aligned - J_ref, dim=-1)


def _vel_acc_loss(x):
    vel = ((x[1:] - x[:-1]) ** 2).mean() if len(x) > 1 else x.sum() * 0.0
    acc = ((x[2:] - 2.0 * x[1:-1] + x[:-2]) ** 2).mean() if len(x) > 2 else x.sum() * 0.0
    return vel, acc


def _pose_vel_acc_loss(pose):
    """Smoothness on (F, 48) MANO pose using SO(3) wrist differences to avoid axis-angle pi-wrap jumps."""
    R_w = rodrigues(pose[:, :3])
    w_vel = ((R_w[1:] - R_w[:-1]) ** 2).sum(dim=(-2, -1)).mean() / 6.0 if len(pose) > 1 else pose.sum() * 0.0
    w_acc = ((R_w[2:] - 2.0 * R_w[1:-1] + R_w[:-2]) ** 2).sum(dim=(-2, -1)).mean() / 6.0 if len(pose) > 2 else pose.sum() * 0.0
    f_vel, f_acc = _vel_acc_loss(pose[:, 3:])
    return (3.0 * w_vel + 45.0 * f_vel) / 48.0, (3.0 * w_acc + 45.0 * f_acc) / 48.0


def hand_vote_loss(log_s_hand, log_k_vote, margin=0.0, weights=None):
    """Mean-free trust-region penalty anchoring relative hand depth shape to consensus k_vote.
    `weights` (F,) in [0, 1]: frames with weight 0 neither count in the mean nor are penalised."""
    r_vote = log_s_hand - log_k_vote
    m = float(margin)
    if weights is None:
        r_vote_c = r_vote - r_vote.mean()
        excess = torch.relu(r_vote_c.abs() - m) if m > 0.0 else r_vote_c
        return (excess ** 2).mean()
    w_sum = weights.sum()
    if float(w_sum) < 1e-3:
        return r_vote.sum() * 0.0
    r_vote_c = r_vote - (weights * r_vote).sum() / w_sum
    excess = torch.relu(r_vote_c.abs() - m) if m > 0.0 else r_vote_c
    return (weights * excess ** 2).mean()


TABLE_PALM_JOINTS = (0, 1, 4, 7, 10)        # wrist and the four finger MCP joints: the rigid part of the hand


def fit_table_plane(depth, hand_masks, obj_masks, K, near_px=90, grow_px=8, max_px=8000, thr=0.006, iters=600, seed=0):
    """Supporting plane of the scene from the pixels that neither the hand nor the object ever covers (static
    camera). RANSAC on the temporal median depth of up to `max_px` such pixels within `near_px` of where the hand
    passes. Returns None when there is no clear plane, else a dict:
      n (3,), d0: height of a camera-frame point X above the plane is n.X + d0 (camera on the positive side);
      scale (F,): the depth map of frame t on the plane's pixels relative to their temporal median, so the plane
                  as frame t's own depth map sees it is n.X + d0 * scale[t] = 0;
      share: inlier share, pixels: number of pixels used."""
    hm = np.asarray(hand_masks, bool)
    om = np.asarray(obj_masks, bool)
    depth = np.asarray(depth)
    if not hm.any():
        return None
    ever = binary_dilation((hm | om).any(axis=0), iterations=int(grow_px))
    cand = binary_dilation(hm.any(axis=0), iterations=int(near_px)) & ~ever & (depth > 0).all(axis=0)
    ys, xs = np.nonzero(cand)
    if len(ys) < 500:
        return None
    rng = np.random.default_rng(seed)
    if len(ys) > max_px:
        sel = np.sort(rng.choice(len(ys), int(max_px), replace=False))
        ys, xs = ys[sel], xs[sel]
    D = depth[:, ys, xs].astype(np.float64)                 # (F, n)
    dmed = np.median(D, axis=0)
    P = np.stack([(xs - K[0, 2]) / K[0, 0] * dmed, (ys - K[1, 2]) / K[1, 1] * dmed, dmed], axis=1)
    best, best_n = None, 0
    for _ in range(int(iters)):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        inl = np.abs((P - a) @ nrm) < thr
        if inl.sum() > best_n:
            best_n, best = int(inl.sum()), inl
    if best is None or best_n < 500 or best_n < 0.3 * len(P):
        return None
    Q = P[best]
    cen = Q.mean(axis=0)
    nrm = np.linalg.svd(Q - cen, full_matrices=False)[2][2]
    d0 = float(-nrm @ cen)
    if d0 < 0:                                              # the camera (origin) is above the table
        nrm, d0 = -nrm, -d0
    scale = np.median(D[:, best] / dmed[best][None], axis=1)
    return {"n": nrm, "d0": d0, "scale": scale, "share": best_n / len(P), "pixels": int(len(P))}


def hand_relief_above_table(depth, hand_masks, obj_masks, K, table, erode=4, obj_margin=4, min_px=200):
    """(F,) median height (m) of the depth map's hand surface above the table as the same frame's depth map sees
    it; nan where fewer than `min_px` hand pixels (eroded, away from the object) have a depth."""
    n, d0, scale = table["n"], table["d0"], table["scale"]
    out = np.full(len(depth), np.nan)
    for t, (hm, om, z) in enumerate(zip(hand_masks, obj_masks, depth)):
        if not hm.any():
            continue
        reg = binary_erosion(hm, iterations=int(erode)) & (z > 0)
        if om.any():
            reg &= ~binary_dilation(om, iterations=int(obj_margin))
        if reg.sum() < min_px:
            continue
        ys, xs = np.nonzero(reg)
        zz = z[ys, xs].astype(np.float64)
        h = (xs - K[0, 2]) / K[0, 0] * zz * n[0] + (ys - K[1, 2]) / K[1, 1] * zz * n[1] + zz * n[2] + d0 * scale[t]
        out[t] = float(np.median(h))
    return out


def table_vote_weights(relief, lo, hi, smooth=9):
    """(F,) weight of the depth vote: 0 where the hand surface is within `lo` of the table, 1 from `hi` on and
    where the relief is unknown; moving average over `smooth` frames."""
    w = np.clip((np.where(np.isfinite(relief), relief, hi) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    k = int(smooth)
    if k > 1 and len(w) > 1:
        pad = k // 2
        w = np.clip(np.convolve(np.pad(w, pad, mode="edge"), np.ones(k) / k, mode="valid")[: len(relief)], 0.0, 1.0)
    return w


def cone_envelope(need, slope):
    """(F,) smallest curve that is nowhere below `need` and changes by at most `slope` between neighbours."""
    need = np.asarray(need, np.float64)
    out = need.copy()
    for t in range(1, len(out)):
        out[t] = max(out[t], out[t - 1] - slope)
    for t in range(len(out) - 2, -1, -1):
        out[t] = max(out[t], out[t + 1] - slope)
    return out


def table_palm_violation(J_palm, n_t, d0s_t, tol):
    """(F,) how far (m, beyond `tol`) the lowest palm joint lies behind the table plane of its frame."""
    h = torch.einsum("fji,i->fj", J_palm, n_t) + d0s_t.unsqueeze(1)
    return Fn.relu(-h.min(dim=1).values - float(tol))


# ------------------------------------------------------------------ stage diagnostics
def _rotation_angles_deg(Ra, Rb):
    rel = np.einsum("fji,fjk->fik", Ra, Rb)
    cos = np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _evaluate_state(
    renderer,
    V_hand,
    hand_faces_t,
    v_obj_c_t,
    obj_faces_t,
    R_seq,
    p_seq,
    K,
    H,
    W,
    targets_t,
    sdf_args,
    grasp_mask_t,
    tip_idx_t,
    opt,
):
    """Compute concise summary metrics (IoU, depth error, occlusion order, SDF pass/pen)."""
    F = len(V_hand)
    chunk = int(opt["chunk_size"])
    min_dpx = int(opt["min_depth_px"])
    grid_5d, origin, dims_xyz, pitch = sdf_args
    h_ious, o_ious, h_derrs, o_derrs = [], [], [], []
    occ_ok, occ_tot = 0, 0
    sdf_ok, pen10, pen_vals = 0, 0, []

    with torch.no_grad():
        for s in range(0, F, chunk):
            e = min(s + chunk, F)
            vh = V_hand[s:e]
            vo = torch.einsum("fij,vj->fvi", R_seq[s:e], v_obj_c_t) + p_seq[s:e].unsqueeze(1)
            _, zh, val_h = renderer.render(vh, hand_faces_t, K, H, W)
            _, zo, val_o = renderer.render(vo, obj_faces_t, K, H, W)

            hm = targets_t["hand_mask"][s:e] > 0.5
            om = targets_t["obj_mask"][s:e] > 0.5
            he = targets_t["hand_eval"][s:e] > 0.5
            oe = targets_t["obj_eval"][s:e] > 0.5
            zm = targets_t["depth"][s:e]
            hde = targets_t["hand_depth_eval"][s:e]
            ode = targets_t["obj_depth_eval"][s:e]
            hf = targets_t["h_front"][s:e]
            of = targets_t["o_front"][s:e]
            tc = targets_t["touch"][s:e]

            # IoU on unoccluded pixels
            for i in range(e - s):
                if hm[i].any():
                    a, b = val_h[i] & he[i], hm[i] & he[i]
                    u = (a | b).sum().item()
                    if u > 0:
                        h_ious.append(float((a & b).sum().item()) / u)
                if om[i].any():
                    a, b = val_o[i] & oe[i], om[i] & oe[i]
                    u = (a | b).sum().item()
                    if u > 0:
                        o_ious.append(float((a & b).sum().item()) / u)
                m_hd = val_h[i] & hde[i]
                if m_hd.sum().item() >= min_dpx:
                    h_derrs.append(float(torch.median(torch.abs(zh[i][m_hd] - zm[i][m_hd])).item()))
                m_od = val_o[i] & ode[i]
                if m_od.sum().item() >= min_dpx:
                    o_derrs.append(float(torch.median(torch.abs(zo[i][m_od] - zm[i][m_od])).item()))

                both = val_h[i] & val_o[i]
                aa, bb = both & hf[i], both & of[i]
                cnt = int((aa.sum() + bb.sum()).item())
                occ_tot += 1
                if cnt < int(opt["min_occ_px"]):
                    occ_ok += 1
                else:
                    bad = int(((aa & (zo[i] < zh[i] - 0.005)).sum() + (bb & (zh[i] < zo[i] - 0.005)).sum()).item())
                    if bad <= 0.30 * cnt:
                        occ_ok += 1

            local_h = torch.einsum("fvi,fij->fvj", vh - p_seq[s:e].unsqueeze(1), R_seq[s:e])
            d_sdf, in_box = sample_object_sdf(local_h, grid_5d, origin, dims_xyz, pitch)
            d_valid = torch.where(in_box, d_sdf, torch.full_like(d_sdf, 1.0))
            pen_f = torch.relu(-d_valid.min(dim=1).values)
            gap_f = torch.relu(d_valid[:, grasp_mask_t].min(dim=1).values)
            for i in range(e - s):
                p_mm = float(pen_f[i].item()) * 1000.0
                g_mm = float(gap_f[i].item()) * 1000.0
                if tc[i].item():
                    pen_vals.append(p_mm)
                    if p_mm > 10.0:
                        pen10 += 1
                    if p_mm <= 10.0 and g_mm <= 5.0:
                        sdf_ok += 1
                elif p_mm <= 10.0:
                    sdf_ok += 1

    return {
        "h_iou": float(np.median(h_ious)) if h_ious else 0.0,
        "o_iou": float(np.median(o_ious)) if o_ious else 0.0,
        "h_derr_cm": 100.0 * (float(np.median(h_derrs)) if h_derrs else 0.0),
        "o_derr_cm": 100.0 * (float(np.median(o_derrs)) if o_derrs else 0.0),
        "occ_pct": 100.0 * occ_ok / max(occ_tot, 1),
        "sdf_pct": 100.0 * sdf_ok / max(F, 1),
        "pen_med_mm": float(np.median(pen_vals)) if pen_vals else 0.0,
        "pen10_pct": 100.0 * pen10 / max(len(pen_vals), 1),
    }


# ------------------------------------------------------------------ main 3-phase optimizer
def optimize_video(mano, renderer, video_id, data_dir, cache_dir, opt, device):
    t_start = time.time()
    vote_note = ""
    F, H, W = video_shape(data_dir, video_id)
    cache = Cache(cache_dir, video_id, (F, H, W))
    masks = cache.load("masks")
    depth_d = cache.load("depth")
    hand_init = cache.load("hand_init")
    obj_init = cache.load("object_init")
    mesh = cache.load_mesh()

    K = depth_d["K"].astype(np.float32)
    c_obj = np.asarray(mesh.centroid, dtype=np.float64)
    v_obj_c = np.asarray(mesh.vertices, dtype=np.float64) - c_obj
    f_obj = np.asarray(mesh.faces, dtype=np.int32)
    mesh_c = trimesh.Trimesh(v_obj_c, f_obj, process=False)

    pose_0 = torch.as_tensor(hand_init["pose"], device=device, dtype=torch.float32)
    transl_0 = torch.as_tensor(hand_init["transl"], device=device, dtype=torch.float32)
    betas_t = torch.as_tensor(hand_init["betas"], device=device, dtype=torch.float32)

    R_init_np = np.asarray(obj_init["R"], dtype=np.float64)
    t_init_np = np.asarray(obj_init["t"], dtype=np.float64)
    p0_obj_raw_np = t_init_np + np.einsum("fij,j->fi", R_init_np, c_obj)
    group_idx_np, num_groups = static_group_indices(R_init_np, t_init_np)
    group_idx = torch.as_tensor(group_idx_np, device=device, dtype=torch.long)

    with torch.no_grad():
        V_hand_0, J_hand_0 = mano(pose_0, betas_t, transl_0)
        c_hand_0 = J_hand_0.mean(dim=1)  # (F, 3)

    if bool(opt["p1_use_depth_vote"]):
        k_vote_np, s_scene_np, c_obj_fac_np, vote_ok = compute_depth_vote_priors(
            V_hand_0.detach().cpu().numpy().astype(np.float64),
            mano.faces.detach().cpu().numpy().astype(np.int64),
            K.astype(np.float64),
            depth_d["depth"].astype(np.float64),
            masks["hand"],
            masks["object"],
            mesh,
            R_init_np,
            t_init_np,
        )
        depth_eff = (depth_d["depth"].astype(np.float32) * s_scene_np[:, None, None].astype(np.float32))
        p0_obj_np = c_obj_fac_np[:, None] * p0_obj_raw_np
    else:
        k_vote_np, vote_ok = None, False
        depth_eff = depth_d["depth"]
        p0_obj_np = p0_obj_raw_np

    z_obj_back_np = (np.einsum("fj,vj->fv", R_init_np[:, 2, :], v_obj_c) + p0_obj_np[:, 2:3]).max(axis=1)
    targets_np = prepare_video_targets(masks["hand"], masks["object"], depth_eff, opt, z_obj_back=z_obj_back_np)
    targets = {
        k: torch.as_tensor(v, device=device) for k, v in targets_np.items()
    }

    grid_zyx, origin_np, dims_np, pitch = build_object_sdf(
        mesh_c, opt["sdf_pitch"], opt["sdf_close_radius"], opt["sdf_pad"]
    )
    sdf_args = (
        torch.as_tensor(grid_zyx[None, None], device=device, dtype=torch.float32),
        torch.as_tensor(origin_np, device=device, dtype=torch.float32),
        torch.as_tensor(dims_np, device=device, dtype=torch.float32),
        pitch,
    )

    v_obj_c_t = torch.as_tensor(v_obj_c, device=device, dtype=torch.float32)
    f_obj_t = torch.as_tensor(f_obj, device=device, dtype=torch.int32)
    f_hand_t = mano.faces.to(device)
    tip_idx_t = torch.tensor(TIP_VERTICES, device=device, dtype=torch.long)
    grasp_mask_t = torch.as_tensor(mano.grasp_vertex_mask(), device=device, dtype=torch.bool)

    R_init = torch.as_tensor(R_init_np, device=device, dtype=torch.float32)
    p0_obj = torch.as_tensor(p0_obj_np, device=device, dtype=torch.float32)

    table_note = ""
    table_n_t = table_d0s_t = vote_w_t = None
    if float(opt["p1_w_table"]) > 0.0 or bool(opt["p1_table_release"]) or bool(opt["p1_table_project"]):
        table = fit_table_plane(depth_d["depth"], masks["hand"], masks["object"], K.astype(np.float64))
        if table is None:
            table_note = ", table: no plane"
        else:
            table_n_t = torch.as_tensor(table["n"], device=device, dtype=torch.float32)
            plane_scale = np.maximum(table["scale"], 1.0) if bool(opt["p1_table_both"]) else table["scale"]
            table_d0s_t = torch.as_tensor(table["d0"] * plane_scale, device=device, dtype=torch.float32)
            table_note = (
                f", table: plane on {table['pixels']} static pixels ({100 * table['share']:.0f}% inliers), "
                f"frame scale {100 * (table['scale'].min() - 1):+.1f}..{100 * (table['scale'].max() - 1):+.1f}%"
            )
            if bool(opt["p1_table_release"]):
                relief = hand_relief_above_table(
                    depth_d["depth"], np.asarray(masks["hand"], bool), np.asarray(masks["object"], bool),
                    K.astype(np.float64), table,
                )
                w_vote_np = table_vote_weights(relief, float(opt["p1_table_near_lo"]), float(opt["p1_table_near_hi"]))
                vote_w_t = torch.as_tensor(w_vote_np, device=device, dtype=torch.float32)
                table_note += f", vote released on {int((w_vote_np < 0.5).sum())} frames near the table"

    with torch.no_grad():
        vo_0 = torch.einsum("fij,vj->fvi", R_init[:1], v_obj_c_t) + p0_obj[:1].unsqueeze(1)
        renderer.verify_alignment(V_hand_0[:1], f_hand_t, K, H, W)
        renderer.verify_alignment(vo_0, f_obj_t, K, H, W)

    eval_kw = dict(
        renderer=renderer,
        hand_faces_t=f_hand_t,
        v_obj_c_t=v_obj_c_t,
        obj_faces_t=f_obj_t,
        K=K,
        H=H,
        W=W,
        targets_t=targets,
        sdf_args=sdf_args,
        grasp_mask_t=grasp_mask_t,
        tip_idx_t=tip_idx_t,
        opt=opt,
    )
    m0 = _evaluate_state(V_hand=V_hand_0, R_seq=R_init, p_seq=p0_obj, **eval_kw)

    chunk = int(opt["chunk_size"])
    freeze_obj = bool(opt["p1_freeze_obj"])

    # ---------------------------------------------------------------- Phase 1: Global alignment
    if opt["run_phase1"]:
        const_mode = opt["p1_const_mode"]
        if const_mode not in ("3d", "ray"):
            raise ValueError(f"unknown p1_const_mode {const_mode!r}, choose '3d' or 'ray'")

        if vote_ok:
            log_k_vote_t = torch.as_tensor(np.log(np.clip(k_vote_np, 0.5, 2.0)), device=device, dtype=torch.float32)
            log_s_hand = log_k_vote_t.clone().detach().requires_grad_(True)
            vote_margin = float(opt["p1_hand_vote_margin"])
            if float(opt["p1_moge_contact_share"]) > 0.0:
                share, nbad = moge_contact_inconsistency(
                    depth_d["depth"], np.asarray(masks["hand"], bool), np.asarray(masks["object"], bool),
                    float(opt["p1_moge_contact_gap"]), int(opt["contact_dilate"]),
                )
                if share > float(opt["p1_moge_contact_share"]):
                    vote_margin = 0.0
                vote_note = f", MoGe hand behind the object beside it on {nbad} contact frames ({100 * share:.0f}%), vote margin {100 * vote_margin:.1f}%"
        else:
            # Warm-start log_s_hand from median unoccluded MoGe / rendered hand depth
            ratios = []
            with torch.no_grad():
                for s in range(0, F, chunk):
                    e = min(s + chunk, F)
                    _, zh, vh_ok = renderer.render(V_hand_0[s:e], f_hand_t, K, H, W)
                    m = vh_ok & targets["hand_depth_eval"][s:e]
                    for i in range(e - s):
                        if m[i].sum().item() >= int(opt["min_depth_px"]):
                            ratios.append(float(torch.median(targets["depth"][s + i][m[i]] / zh[i][m[i]]).item()))
            init_scale = float(np.clip(np.median(ratios), 0.7, 1.4)) if ratios else 1.0
            log_k_vote_t = None
            log_s_hand = torch.full((F,), float(np.log(init_scale)), device=device, dtype=torch.float32, requires_grad=True)

        if const_mode == "ray":
            mean_c = c_hand_0.mean(dim=0)
            u_ray = mean_c / mean_c.norm().clamp(min=1e-6)
            d_hand_param = torch.zeros((1,), device=device, dtype=torch.float32, requires_grad=True)
        else:
            u_ray = None
            d_hand_param = torch.zeros((3,), device=device, dtype=torch.float32, requires_grad=True)

        if freeze_obj:
            z_obj_p1_all = torch.zeros((F, H, W), device=device, dtype=torch.float32)
            val_obj_p1_all = torch.zeros((F, H, W), device=device, dtype=torch.bool)
            with torch.no_grad():
                for s in range(0, F, chunk):
                    e = min(s + chunk, F)
                    vo_c = torch.einsum("fij,vj->fvi", R_init[s:e], v_obj_c_t) + p0_obj[s:e].unsqueeze(1)
                    _, zo, vo_ok = renderer.render(vo_c, f_obj_t, K, H, W)
                    z_obj_p1_all[s:e] = zo
                    val_obj_p1_all[s:e] = vo_ok
            log_s_obj = None
            optim1 = torch.optim.Adam([log_s_hand, d_hand_param], lr=float(opt["p1_lr"]))
        else:
            log_s_obj = torch.zeros((F,), device=device, dtype=torch.float32, requires_grad=True)
            optim1 = torch.optim.Adam([log_s_hand, log_s_obj, d_hand_param], lr=float(opt["p1_lr"]))

        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim1, T_max=max(1, int(opt["p1_steps"])), eta_min=float(opt["p1_lr"]) * 0.1
        )
        with torch.no_grad():
            init_shift = ((torch.exp(log_s_hand.detach()) - 1.0).unsqueeze(1) * c_hand_0).unsqueeze(1)
            w_obj_p1 = (
                torch.ones((F,), device=device, dtype=torch.float32)
                if not freeze_obj
                else compute_p3_object_trust(V_hand_0 + init_shift, J_hand_0 + init_shift, R_init, p0_obj, sdf_args, opt)
            )
        palm_idx = list(TABLE_PALM_JOINTS)
        w_table = float(opt["p1_w_table"]) if table_n_t is not None else 0.0
        if table_n_t is not None:
            with torch.no_grad():
                viol_0 = table_palm_violation(J_hand_0[:, palm_idx] + init_shift, table_n_t, table_d0s_t, opt["p1_table_tol"])
        for _ in range(int(opt["p1_steps"])):
            optim1.zero_grad()
            for s in range(0, F, chunk):
                e = min(s + chunk, F)
                w_c = (e - s) / float(F)
                sh = torch.exp(log_s_hand[s:e])
                d_hand_const = d_hand_param * u_ray if u_ray is not None else d_hand_param
                tr_c = transl_0[s:e] + (sh - 1.0).unsqueeze(1) * c_hand_0[s:e] + d_hand_const.unsqueeze(0)
                vh_c = V_hand_0[s:e] + (tr_c - transl_0[s:e]).unsqueeze(1)
                sh_aa, zh, vh_ok = renderer.render(vh_c, f_hand_t, K, H, W)

                l_sil = silhouette_loss(
                    sh_aa, targets["hand_mask"][s:e], targets["hand_sdf"][s:e], targets["hand_eval"][s:e], opt["min_mask_px"]
                )
                l_dep = depth_loss(
                    zh, targets["depth"][s:e], vh_ok, targets["hand_depth_eval"][s:e], opt["depth_huber_beta"], opt["min_depth_px"]
                )
                if freeze_obj:
                    po_c = p0_obj[s:e]
                    zo, vo_ok = z_obj_p1_all[s:e], val_obj_p1_all[s:e]
                else:
                    so = torch.exp(log_s_obj[s:e])
                    po_c = so.unsqueeze(1) * p0_obj[s:e]
                    vo_c = torch.einsum("fij,vj->fvi", R_init[s:e], v_obj_c_t) + po_c.unsqueeze(1)
                    so_aa, zo, vo_ok = renderer.render(vo_c, f_obj_t, K, H, W)
                    l_sil = l_sil + silhouette_loss(
                        so_aa, targets["obj_mask"][s:e], targets["obj_sdf"][s:e], targets["obj_eval"][s:e], opt["min_mask_px"]
                    )
                    l_dep = l_dep + depth_loss(
                        zo, targets["depth"][s:e], vo_ok, targets["obj_depth_eval"][s:e], opt["depth_huber_beta"], opt["min_depth_px"]
                    )

                l_occ = occlusion_order_loss(
                    zh, vh_ok, zo, vo_ok, targets["h_front"][s:e], targets["o_front"][s:e], opt["occ_margin"], opt["min_occ_px"]
                )

                local_h = torch.einsum("fvi,fij->fvj", vh_c - po_c.unsqueeze(1), R_init[s:e])
                sdf_v, in_box = sample_object_sdf(local_h, *sdf_args)
                l_pen = penetration_loss(sdf_v, in_box, opt["pen_margin"])
                l_con = contact_loss(
                    sdf_v,
                    in_box,
                    targets["touch"][s:e],
                    tip_idx_t,
                    grasp_mask_t,
                    opt["contact_range"],
                    opt["grasp_range"],
                    frame_weights=w_obj_p1[s:e],
                )
                loss_c = (
                    opt["p1_w_sil"] * l_sil
                    + opt["p1_w_depth"] * l_dep
                    + opt["p1_w_occ"] * l_occ
                    + opt["p1_w_pen"] * l_pen
                    + opt["p1_w_contact"] * l_con
                )
                if w_table > 0.0:
                    # only the per-frame depth of the frames concerned answers the table term: the constant shift
                    # of the whole trajectory is detached, or it would move every frame to free a few
                    sh_tab = ((sh - 1.0).unsqueeze(1) * c_hand_0[s:e] + d_hand_const.detach().unsqueeze(0)).unsqueeze(1)
                    jp_c = J_hand_0[s:e][:, palm_idx] + sh_tab
                    viol_c = table_palm_violation(jp_c, table_n_t, table_d0s_t[s:e], opt["p1_table_tol"])
                    loss_c = loss_c + w_table * (viol_c ** 2).mean()
                (w_c * loss_c).backward()

            vh_s, ah_s = _vel_acc_loss(log_s_hand)
            loss_seq = (
                opt["p1_w_vel_s"] * vh_s
                + opt["p1_w_acc_s"] * ah_s
                + opt["p1_w_const_reg"] * (d_hand_param ** 2).sum()
            )
            if not freeze_obj:
                vo_s, ao_s = _vel_acc_loss(log_s_obj)
                loss_seq = (
                    loss_seq
                    + opt["p1_w_vel_s"] * vo_s
                    + opt["p1_w_acc_s"] * ao_s
                    + opt["p1_w_obj_s_reg"] * (log_s_obj ** 2).mean()
                )
                if num_groups < F:
                    po_all = torch.exp(log_s_obj).unsqueeze(1) * p0_obj
                    g_mean = torch.zeros((num_groups, 3), device=device, dtype=torch.float32)
                    g_cnt = torch.zeros((num_groups, 1), device=device, dtype=torch.float32)
                    g_mean.index_add_(0, group_idx, po_all)
                    g_cnt.index_add_(0, group_idx, torch.ones((F, 1), device=device))
                    g_mean = g_mean / g_cnt.clamp(min=1.0)
                    loss_seq = loss_seq + opt["p1_w_static_obj"] * ((po_all - g_mean[group_idx]) ** 2).mean()

            if log_k_vote_t is not None and float(opt["p1_w_hand_vote"]) > 0.0:
                loss_seq = loss_seq + float(opt["p1_w_hand_vote"]) * hand_vote_loss(
                    log_s_hand, log_k_vote_t, vote_margin, weights=vote_w_t
                )

            loss_seq.backward()
            optim1.step()
            sched1.step()

        with torch.no_grad():
            d_hand_const = d_hand_param * u_ray if u_ray is not None else d_hand_param
            transl_1 = transl_0 + (torch.exp(log_s_hand) - 1.0).unsqueeze(1) * c_hand_0 + d_hand_const.unsqueeze(0)
            if table_n_t is not None and bool(opt["p1_table_project"]):
                # a palm still behind the table is pulled towards the camera along the ray of the hand centre by
                # exactly the depth it lies behind; the pull changes by at most p1_table_slope between frames
                viol_p = table_palm_violation(
                    J_hand_0[:, palm_idx] + (transl_1 - transl_0).unsqueeze(1), table_n_t, table_d0s_t, opt["p1_table_tol"]
                )
                c_now = c_hand_0 + (transl_1 - transl_0)
                dist = c_now.norm(dim=1)
                rise = -(c_now / dist.unsqueeze(1)) @ table_n_t                 # height gained per metre towards the camera
                need = (viol_p / rise.clamp(min=0.2)).cpu().numpy()
                pull = torch.as_tensor(cone_envelope(need, float(opt["p1_table_slope"])), device=device, dtype=torch.float32)
                transl_1 = transl_1 - pull.unsqueeze(1) * (c_now / dist.unsqueeze(1))
                table_note += f", pulled {int((pull > 0.001).sum())} frames towards the camera (largest {1000 * float(pull.max()):.0f} mm)"
            if table_n_t is not None:
                viol_1 = table_palm_violation(
                    J_hand_0[:, palm_idx] + (transl_1 - transl_0).unsqueeze(1), table_n_t, table_d0s_t, opt["p1_table_tol"]
                )
                moved = (transl_1 - transl_0 - init_shift.squeeze(1) - d_hand_const.unsqueeze(0)).norm(dim=1)
                hit = viol_0 > 0
                table_note += (
                    f", palm behind the table by more than {1000 * float(opt['p1_table_tol']):.0f} mm on "
                    f"{int(hit.sum())}->{int((viol_1 > 0.001).sum())} frames (largest {1000 * float(viol_0.max()):.0f}->"
                    f"{1000 * float(viol_1.max()):.0f} mm), those frames moved "
                    f"{1000 * float(moved[hit].median()) if bool(hit.any()) else 0.0:.0f} mm (median) from the vote"
                )
            if freeze_obj:
                p_obj_1 = p0_obj.clone()
            else:
                p_obj_1 = torch.exp(log_s_obj).unsqueeze(1) * p0_obj
                # Ensure held resting stretches share one exact centroid position
                if num_groups < F:
                    g_mean = torch.zeros((num_groups, 3), device=device, dtype=torch.float32)
                    g_cnt = torch.zeros((num_groups, 1), device=device, dtype=torch.float32)
                    g_mean.index_add_(0, group_idx, p_obj_1)
                    g_cnt.index_add_(0, group_idx, torch.ones((F, 1), device=device))
                    p_obj_1 = (g_mean / g_cnt.clamp(min=1.0))[group_idx]
    else:
        transl_1 = transl_0.clone()
        p_obj_1 = p0_obj.clone()

    with torch.no_grad():
        V_hand_1 = V_hand_0 + (transl_1 - transl_0).unsqueeze(1)

    # ---------------------------------------------------------------- Phase 2: Object refinement
    if opt["run_phase2"]:
        # Precompute fixed hand depth buffers from Phase 1 for fast occlusion-order supervision
        z_hand_1_all = torch.zeros((F, H, W), device=device, dtype=torch.float32)
        val_hand_1_all = torch.zeros((F, H, W), device=device, dtype=torch.bool)
        with torch.no_grad():
            for s in range(0, F, chunk):
                e = min(s + chunk, F)
                _, zh, vh_ok = renderer.render(V_hand_1[s:e], f_hand_t, K, H, W)
                z_hand_1_all[s:e] = zh
                val_hand_1_all[s:e] = vh_ok

        d_omega_obj = torch.zeros((num_groups, 3), device=device, dtype=torch.float32, requires_grad=True)
        d_t_obj = torch.zeros((num_groups, 3), device=device, dtype=torch.float32, requires_grad=True)
        optim2 = torch.optim.Adam(
            [
                {"params": [d_omega_obj], "lr": float(opt["p2_lr_rot"])},
                {"params": [d_t_obj], "lr": float(opt["p2_lr_t"])},
            ]
        )
        sched2 = torch.optim.lr_scheduler.LambdaLR(
            optim2,
            lr_lambda=lambda step: 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / max(1, int(opt["p2_steps"])))),
        )

        for _ in range(int(opt["p2_steps"])):
            optim2.zero_grad()
            for s in range(0, F, chunk):
                e = min(s + chunk, F)
                w_c = (e - s) / float(F)
                g_c = group_idx[s:e]
                R_c = torch.matmul(rodrigues(d_omega_obj[g_c]), R_init[s:e])
                p_c = p_obj_1[s:e] + d_t_obj[g_c]
                vo_c = torch.einsum("fij,vj->fvi", R_c, v_obj_c_t) + p_c.unsqueeze(1)
                so_aa, zo, vo_ok = renderer.render(vo_c, f_obj_t, K, H, W)

                l_sil = silhouette_loss(
                    so_aa, targets["obj_mask"][s:e], targets["obj_sdf"][s:e], targets["obj_eval"][s:e], opt["min_mask_px"]
                )
                l_dep = depth_loss(
                    zo, targets["depth"][s:e], vo_ok, targets["obj_depth_eval"][s:e], opt["depth_huber_beta"], opt["min_depth_px"]
                )
                l_occ = occlusion_order_loss(
                    z_hand_1_all[s:e],
                    val_hand_1_all[s:e],
                    zo,
                    vo_ok,
                    targets["h_front"][s:e],
                    targets["o_front"][s:e],
                    opt["occ_margin"],
                    opt["min_occ_px"],
                )
                loss_c = opt["p2_w_sil"] * l_sil + opt["p2_w_depth"] * l_dep + opt["p2_w_occ"] * l_occ
                (w_c * loss_c).backward()

            R_all = torch.matmul(rodrigues(d_omega_obj[group_idx]), R_init)
            p_all = p_obj_1 + d_t_obj[group_idx]
            vr, ar = _vel_acc_loss(R_all)
            vt, at = _vel_acc_loss(p_all)
            loss_seq = (
                opt["p2_w_vel_rot"] * vr
                + opt["p2_w_acc_rot"] * ar
                + opt["p2_w_vel_t"] * vt
                + opt["p2_w_acc_t"] * at
                + opt["p2_w_reg_rot"] * (d_omega_obj[group_idx] ** 2).mean()
                + opt["p2_w_reg_t"] * (d_t_obj[group_idx] ** 2).mean()
                + opt["p2_w_f0_rot"] * (d_omega_obj[group_idx[0]] ** 2).sum()
            )
            loss_seq.backward()
            optim2.step()
            sched2.step()

        with torch.no_grad():
            R_2 = torch.matmul(rodrigues(d_omega_obj[group_idx]), R_init)
            p_2 = p_obj_1 + d_t_obj[group_idx]
    else:
        R_2 = R_init.clone()
        p_2 = p_obj_1.clone()

    # ---------------------------------------------------------------- Phase 3: Joint EasyHOI refinement
    if opt["run_phase3"]:
        joint_obj = bool(opt["phase3_joint_object"])
        if not joint_obj:
            z_obj_2_all = torch.zeros((F, H, W), device=device, dtype=torch.float32)
            val_obj_2_all = torch.zeros((F, H, W), device=device, dtype=torch.bool)
            with torch.no_grad():
                for s in range(0, F, chunk):
                    e = min(s + chunk, F)
                    vo_c = torch.einsum("fij,vj->fvi", R_2[s:e], v_obj_c_t) + p_2[s:e].unsqueeze(1)
                    _, zo, vo_ok = renderer.render(vo_c, f_obj_t, K, H, W)
                    z_obj_2_all[s:e] = zo
                    val_obj_2_all[s:e] = vo_ok

        raw_transl_hand = torch.zeros((F, 3), device=device, dtype=torch.float32, requires_grad=True)
        raw_orient_hand = torch.zeros((F, 3), device=device, dtype=torch.float32, requires_grad=True)
        raw_finger_pose = torch.zeros((F, 45), device=device, dtype=torch.float32, requires_grad=True)
        param_groups = [
            {"params": [raw_orient_hand, raw_finger_pose], "lr": float(opt["p3_lr_pose"])},
            {"params": [raw_transl_hand], "lr": float(opt["p3_lr_t"])},
        ]
        if joint_obj:
            d_omega_obj3 = torch.zeros((num_groups, 3), device=device, dtype=torch.float32, requires_grad=True)
            d_t_obj3 = torch.zeros((num_groups, 3), device=device, dtype=torch.float32, requires_grad=True)
            param_groups.append({"params": [d_omega_obj3], "lr": float(opt["p3_lr_pose"])})
            param_groups.append({"params": [d_t_obj3], "lr": float(opt["p3_lr_t"])})

        optim3 = torch.optim.Adam(param_groups)
        sched3 = torch.optim.lr_scheduler.LambdaLR(
            optim3,
            lr_lambda=lambda step: 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / max(1, int(opt["p3_steps"])))),
        )
        touch_both = targets["touch"][1:] & targets["touch"][:-1] if F > 1 else None
        with torch.no_grad():
            _, J_1 = mano(pose_0, betas_t, transl_1)
            uv_1 = _project_uv(J_1, K, opt["z_near"])
            w_obj_p3 = (
                torch.ones((F,), device=device, dtype=torch.float32)
                if joint_obj
                else compute_p3_object_trust(V_hand_1, J_1, R_2, p_2, sdf_args, opt)
            )

        for step in range(int(opt["p3_steps"])):
            optim3.zero_grad()
            d_transl_hand = _bounded_delta(raw_transl_hand, opt["p3_hand_t_max"])
            d_orient_hand = _bounded_delta(raw_orient_hand, opt["p3_orient_max"])
            d_finger_pose = _bounded_delta(raw_finger_pose, opt["p3_finger_max"])
            pose_3 = pose_0 + torch.cat([d_orient_hand, d_finger_pose], dim=1)
            transl_3 = transl_1 + d_transl_hand
            V_all, J_all = mano(pose_3, betas_t, transl_3)
            V_leaf = V_all.detach().requires_grad_(True)

            for s in range(0, F, chunk):
                e = min(s + chunk, F)
                w_c = (e - s) / float(F)
                vh_c = V_leaf[s:e]
                sh_aa, zh, vh_ok = renderer.render(vh_c, f_hand_t, K, H, W)
                l_hsil = silhouette_loss(
                    sh_aa, targets["hand_mask"][s:e], targets["hand_sdf"][s:e], targets["hand_eval"][s:e], opt["min_mask_px"]
                )

                if joint_obj:
                    g_c = group_idx[s:e]
                    R_c = torch.matmul(rodrigues(d_omega_obj3[g_c]), R_2[s:e])
                    p_c = p_2[s:e] + d_t_obj3[g_c]
                    vo_c = torch.einsum("fij,vj->fvi", R_c, v_obj_c_t) + p_c.unsqueeze(1)
                    so_aa, zo, vo_ok = renderer.render(vo_c, f_obj_t, K, H, W)
                    l_osil = silhouette_loss(
                        so_aa, targets["obj_mask"][s:e], targets["obj_sdf"][s:e], targets["obj_eval"][s:e], opt["min_mask_px"]
                    )
                else:
                    R_c = R_2[s:e]
                    p_c = p_2[s:e]
                    zo = z_obj_2_all[s:e]
                    vo_ok = val_obj_2_all[s:e]
                    l_osil = sh_aa.sum() * 0.0

                fw_p3 = None if joint_obj else w_obj_p3[s:e]
                l_occ = occlusion_order_loss(
                    zh,
                    vh_ok,
                    zo,
                    vo_ok,
                    targets["h_front"][s:e],
                    targets["o_front"][s:e],
                    opt["occ_margin"],
                    opt["min_occ_px"],
                    frame_weights=fw_p3,
                )
                local_h = torch.einsum("fvi,fij->fvj", vh_c - p_c.unsqueeze(1), R_c)
                sdf_v, in_box = sample_object_sdf(local_h, *sdf_args)
                l_pen = penetration_loss(sdf_v, in_box, opt["pen_margin"], opt["p3_pen_clip"], frame_weights=fw_p3)
                l_con = contact_loss(
                    sdf_v,
                    in_box,
                    targets["touch"][s:e],
                    tip_idx_t,
                    grasp_mask_t,
                    opt["p3_contact_range"] if opt.get("p3_contact_range") is not None else opt["contact_range"],
                    opt["grasp_range"],
                    frame_weights=fw_p3,
                )
                loss_c = (
                    opt["p3_w_hand_sil"] * l_hsil
                    + opt["p3_w_obj_sil"] * l_osil
                    + opt["p3_w_occ"] * l_occ
                    + opt["p3_w_pen"] * l_pen
                    + opt["p3_w_contact"] * l_con
                )
                (w_c * loss_c).backward()

            vp, ap = _pose_vel_acc_loss(pose_3)
            _, aj = _vel_acc_loss(J_all)
            anneal_start = float(opt["p3_prior_anneal"])
            frac = max(0.0, 1.0 - 2.0 * step / max(1, int(opt["p3_steps"])))
            prior_scale = 1.0 + (anneal_start - 1.0) * frac
            loss_seq = (
                (opt["p3_w_reg_finger"] * prior_scale) * (raw_finger_pose ** 2).mean()
                + (opt["p3_w_reg_orient"] * prior_scale) * (raw_orient_hand ** 2).mean()
                + (opt["p3_w_reg_hand_t"] * prior_scale) * (raw_transl_hand ** 2).mean()
                + opt["p3_w_vel_pose"] * vp
                + opt["p3_w_acc_pose"] * ap
                + opt["p3_w_acc_joints"] * aj
            )
            if float(opt.get("p3_w_aligned", 0.0)) > 0.0:
                dev = aligned_joint_change(J_all, J_1)
                loss_seq = loss_seq + float(opt["p3_w_aligned"]) * (torch.relu(dev - float(opt["p3_aligned_margin"])) ** 2).mean()
            if float(opt["p3_w_kpt2d"]) > 0.0:
                uv_3 = _project_uv(J_all, K, opt["z_near"])
                uv_margin = float(opt.get("p3_kpt2d_margin", 0.0))
                if uv_margin > 0.0:
                    uv_err = torch.sqrt(((uv_3 - uv_1) ** 2).sum(dim=-1) + 1e-8)
                    loss_seq = loss_seq + float(opt["p3_w_kpt2d"]) * (torch.relu(uv_err - uv_margin) ** 2).mean()
                else:
                    loss_seq = loss_seq + float(opt["p3_w_kpt2d"]) * Fn.smooth_l1_loss(
                        uv_3, uv_1, beta=float(opt["p3_kpt2d_beta"])
                    )
            if float(opt["p3_w_hand_t_vel"]) > 0.0 or float(opt["p3_w_hand_t_acc"]) > 0.0:
                v_ht, a_ht = _vel_acc_loss(d_transl_hand)
                loss_seq = (
                    loss_seq
                    + float(opt["p3_w_hand_t_vel"]) * v_ht
                    + float(opt["p3_w_hand_t_acc"]) * a_ht
                )

            if joint_obj:
                R_all = torch.matmul(rodrigues(d_omega_obj3[group_idx]), R_2)
                p_all = p_2 + d_t_obj3[group_idx]
                vr, ar = _vel_acc_loss(R_all)
                vt, at = _vel_acc_loss(p_all)
                loss_seq = (
                    loss_seq
                    + opt["p3_w_reg_obj_rot"] * (d_omega_obj3[group_idx] ** 2).mean()
                    + opt["p3_w_reg_obj_t"] * (d_t_obj3[group_idx] ** 2).mean()
                    + opt["p3_w_f0_obj_rot"] * (d_omega_obj3[group_idx[0]] ** 2).sum()
                    + opt["p3_w_vel_obj_rot"] * vr
                    + opt["p3_w_acc_obj_rot"] * ar
                    + opt["p3_w_vel_obj_t"] * vt
                    + opt["p3_w_acc_obj_t"] * at
                )
            else:
                R_all, p_all = R_2, p_2

            if touch_both is not None and touch_both.any():
                rel_c = torch.einsum("fji,fj->fi", R_all, J_all.mean(dim=1) - p_all)
                loss_seq = loss_seq + opt["p3_w_grasp_smooth"] * ((rel_c[1:] - rel_c[:-1])[touch_both] ** 2).mean()

            v_grad = V_leaf.grad if V_leaf.grad is not None else torch.zeros_like(V_all)
            (loss_seq + (V_all * v_grad).sum()).backward()
            optim3.step()
            sched3.step()

        with torch.no_grad():
            d_transl_hand = _bounded_delta(raw_transl_hand, opt["p3_hand_t_max"])
            d_orient_hand = _bounded_delta(raw_orient_hand, opt["p3_orient_max"])
            d_finger_pose = _bounded_delta(raw_finger_pose, opt["p3_finger_max"])
            pose_3 = pose_0 + torch.cat([d_orient_hand, d_finger_pose], dim=1)
            transl_3 = transl_1 + d_transl_hand
            if joint_obj:
                R_3 = torch.matmul(rodrigues(d_omega_obj3[group_idx]), R_2)
                p_3 = p_2 + d_t_obj3[group_idx]
            else:
                R_3, p_3 = R_2, p_2
            _, J_3 = mano(pose_3, betas_t, transl_3)
            dev3 = aligned_joint_change(J_3, J_1).cpu().numpy() * 1000
            print(f"[{video_id}] phase 3 joint change after alignment: median {np.median(dev3):.1f} mm, "
                  f"p95 {np.percentile(dev3, 95):.1f} mm, max {dev3.max():.1f} mm", flush=True)
            V_hand_3, J_hand_3 = mano(pose_3, betas_t, transl_3)
    else:
        pose_3 = pose_0.clone()
        transl_3 = transl_1.clone()
        R_3 = R_2.clone()
        p_3 = p_2.clone()
        V_hand_3, J_hand_3 = V_hand_1, J_hand_0 + (transl_1 - transl_0).unsqueeze(1)

    m3 = _evaluate_state(V_hand=V_hand_3, R_seq=R_3, p_seq=p_3, **eval_kw)

    pose_out = pose_3.detach().cpu().numpy().astype(np.float64)
    transl_out = transl_3.detach().cpu().numpy().astype(np.float64)
    if freeze_obj and (not opt["run_phase2"]) and not (opt["run_phase3"] and opt["phase3_joint_object"]):
        R_out = R_init_np.copy()
        p_out = p0_obj_np.copy()
    else:
        R_out = R_3.detach().cpu().numpy().astype(np.float64)
        p_out = p_3.detach().cpu().numpy().astype(np.float64)
    place_note = ""
    if bool(opt["place_object"]):
        d_place, rep = place_object(
            V_hand_3.detach().cpu().numpy(),
            J_hand_3.detach().cpu().numpy(),
            R_out,
            p_out,
            mesh_c,
            mano.part_vertex_masks(),
            targets_np["touch"],
            K.astype(np.float64),
            np.asarray(masks["hand"], dtype=bool),
            np.asarray(masks["object"], dtype=bool),
            {
                "near": opt["place_near"],
                "tau": opt["place_tau"],
                "cap_trusted": opt["place_cap_trusted"],
                "cap_untrusted": opt["place_cap_untrusted"],
                "step": opt["place_step"],
                "max_jump": opt["place_max_jump"],
                "grasp_tips": opt["place_grasp_tips"],
                "gate_pen_lo": opt["p3_gate_pen_lo"],
                "gate_pen_hi": opt["p3_gate_pen_hi"],
                "gate_palm_lo": opt["p3_gate_palm_lo"],
                "gate_palm_hi": opt["p3_gate_palm_hi"],
            },
        )
        p_out = p_out + d_place
        place_note = (
            f", place: target met {rep['met_before']}->{rep['met_after']}/{rep['frames']} "
            f"(unmet {rep['unmet_after']}, no part near {rep['no_target']}), "
            f"moved {rep['moved']} (<=10 mm {rep['moved_le10']}, 10-20 {rep['moved_10_20']}, >20 {rep['moved_gt20']}; "
            f"unmet {rep['moved_unmet']}), mean move {rep['mean_move_mm']:.1f} mm, "
            f"largest move after the mean {rep['max_residual_mm']:.1f} mm, largest jump {rep['max_jump_mm']:.1f} mm, "
            f"trusted {rep['trusted']}, grasp {rep['grasp']}, off-mask {rep['off_mask_before']:.1f}%->{rep['off_mask_after']:.1f}%"
        )
        if bool(opt["place_gather"]):
            d_gather, grep_ = gather_object(
                V_hand_3.detach().cpu().numpy(),
                R_out,
                p_out,
                mesh_c,
                mano.part_vertex_masks(),
                targets_np["touch"],
                {
                    "tau": opt["place_tau"],
                    "step": opt["place_step"],
                    "max_jump": opt["place_max_jump"],
                    "gather_near": opt["place_gather_near"],
                    "gather_cap": opt["place_gather_cap"],
                    "gather_w_len": opt["place_gather_w_len"],
                    "gather_w_off": opt["place_gather_w_off"],
                },
                K=K.astype(np.float64),
                hand_masks=np.asarray(masks["hand"], dtype=bool),
                obj_masks=np.asarray(masks["object"], dtype=bool),
                prior_offset=d_place,
            )
            p_out = p_out + d_gather
            off_str = (
                f", off-mask {grep_['off_mask_before']:.1f}%->{grep_['off_mask_after']:.1f}%"
                if "off_mask_before" in grep_ else ""
            )
            place_note += (
                f", gather: parts within {1000 * opt['place_gather_near']:.0f} mm on contact frames "
                f"{grep_['parts_before']:.2f}->{grep_['parts_after']:.2f} ({grep_['touch']} frames), "
                f"moved {grep_['moved']} (>20 mm {grep_['moved_gt20']}), largest jump {grep_['max_jump_mm']:.1f} mm{off_str}"
            )
    t_out = p_out - np.einsum("fij,j->fi", R_out, c_obj)
    cache.save("optimize", pose=pose_out, transl=transl_out, betas=hand_init["betas"], R=R_out, t=t_out)

    j_delta = np.linalg.norm((J_hand_3 - J_hand_0).detach().cpu().numpy(), axis=2)
    obj_ang = _rotation_angles_deg(R_init_np, R_out)
    obj_shift = np.linalg.norm(p_out - p0_obj_raw_np, axis=1)
    elapsed = time.time() - t_start
    print(
        f"[{video_id}] optimize hoi_joint ({elapsed:.1f}s): "
        f"hand_iou {m0['h_iou']:.3f}->{m3['h_iou']:.3f}, obj_iou {m0['o_iou']:.3f}->{m3['o_iou']:.3f}, "
        f"depth_err cm ({m0['h_derr_cm']:.2f},{m0['o_derr_cm']:.2f})->({m3['h_derr_cm']:.2f},{m3['o_derr_cm']:.2f}), "
        f"occ {m0['occ_pct']:.1f}%->{m3['occ_pct']:.1f}%, "
        f"sdf_pass {m0['sdf_pct']:.1f}%->{m3['sdf_pct']:.1f}%, "
        f"pen med {m0['pen_med_mm']:.1f}->{m3['pen_med_mm']:.1f} mm (>10mm {m0['pen10_pct']:.0f}%->{m3['pen10_pct']:.0f}%), "
        f"delta_j mean {1000 * j_delta.mean():.1f} mm, obj_rot med {np.median(obj_ang):.1f} deg, "
        f"obj_t med {1000 * np.median(obj_shift):.1f} mm{place_note}{vote_note}{table_note}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--mano_npz", required=True)
    ap.add_argument("--options", default="{}", help="JSON: the `optimize.hoi_joint` section of main/config.yaml")
    ap.add_argument("--renderer", choices=("nvdiffrast", "soft"), default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    opt = {**DEFAULTS, **json.loads(a.options)}
    if a.renderer is not None:
        opt["renderer"] = a.renderer
    data_dir, cache_dir = os.path.abspath(a.data_dir), os.path.abspath(a.cache_dir)

    device = torch.device("cuda" if opt["renderer"] == "nvdiffrast" and torch.cuda.is_available() else "cpu")
    mano = ManoLayer.from_npz(os.path.abspath(a.mano_npz)).to(device)
    renderer = build_renderer(opt)

    for video_id in a.videos:
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(a.seed)
        optimize_video(mano, renderer, video_id, data_dir, cache_dir, opt, device)


if __name__ == "__main__":
    main()
