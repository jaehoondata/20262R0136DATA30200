"""Stage `object_init` (environment: foundationpose): object pose of every frame.

Inputs from the cache: frames, metric depth and K (stage `depth`), hand and object masks (stage
`masks`), the object mesh and its pose on the SAM 3D frame (stage `object_mesh`).

FoundationPose alone is unreliable on these videos: it was trained on synthetic renders only, the
depth is estimated (MoGe-3) rather than measured, the mesh is generated (SAM 3D) rather than a CAD
model, the hand occludes the object, the objects are small, and boxes look almost the same when
turned by 180 degrees. Its tracker follows the previous pose without looking at the mask, so once it
is lost it does not come back. The stage therefore wraps it with these heuristics:

  A. start on the SAM 3D frame (chosen by hand, object not occluded) and add the SAM 3D pose of
     that frame to FoundationPose's pose hypotheses
  B. choose among the hypotheses with our own score: overlap (IoU) of the rendered silhouette with
     the SAM 3 object mask, agreement of rendered and estimated depth on the mask, and a small share
     of FoundationPose's own score; pixels covered by the hand are left out of the comparison
  C. track forward and backward from the start frame; register again on a frame where enough of
     the object is visible and the tracked pose no longer fits: its silhouette overlap drops below a
     threshold, or its rendered depth leaves the estimated depth (the tracker can drift away from the
     camera while the silhouette still overlaps; at 3 cm a slow turn of a box, 4-12 degrees per
     frame with the depth error at 1.7-2.1 cm, went through unnoticed on masks of another GPU, so the
     threshold is 2 cm). The new pose is chosen near the last pose that did
     fit, in rotation and in position, so that symmetric objects do not flip and the trajectory does
     not jump.
     With `max_step_deg`, a new registration keeps to the hypotheses within that angle of the last
     pose that fit, whenever one of them fits the frame; the score alone can prefer a far turn of a
     near-symmetric box whose depth agrees slightly better. The grading measures rotation relative
     to frame 0, so one such turn in the backward pass spoils every frame
  D. while the hand is away from the object and the object mask does not change, the object is at
     rest: those frames get one pose (the best scored one of the stretch) instead of a jittering one

Output: R (F,3,3), t (F,3): pose of the object mesh of the cache in the OpenCV camera frame.

Run by main/run.py as:  <foundationpose python> main/stages/object_init.py --videos easy_01 ...
"""
import argparse
import json
import logging
import os
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from main.cache import Cache, frame_paths, video_shape  # noqa: E402

DEFAULTS = {
    "fp_dir": "submodules/FoundationPose",
    "register_iterations": 5,       # refinement steps of FoundationPose's register (its default)
    "track_iterations": 2,          # refinement steps per tracked frame (its default)
    "depth_tolerance": 0.02,        # m: median depth error that counts as a full penalty
    "weight_depth": 0.5,
    "weight_fp_score": 0.1,
    "weight_rotation_change": 0.3,  # per radian of rotation away from the last pose that fit
    "reregister_iou": 0.5,          # register again below this silhouette IoU
    "reregister_depth": 0.02,       # m: ... or above this median depth error
    "weight_translation_change": 3.0,   # per meter away from the last pose that fit
    "min_visible": 0.3,             # ... only if at least this share of the object's usual area is visible
    "max_step_deg": None,           # degrees: a new registration keeps to hypotheses this close to the last
                                    # pose that fit, when one of them fits the frame
    "static_hand_gap": 20,          # px between the hand box and the object box for "hand away"
    "static_mask_iou": 0.9,         # object mask IoU with the previous frame for "not moving"
    "static_min_frames": 5,         # shortest stretch that is held fixed
    "backtrack_frames": 0,          # >0: after a large reregistration correction, locally backtrack this many frames
    "backtrack_min_deg": 15.0,      # degrees between pre- and post-reregistration pose to trigger local backtrack
    "render_batch": 64,
}


# ------------------------------------------------------------ pose helpers
def to_pose(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def rotation_angle(Ra, Rb):
    """Angle (radians) of the rotation between Ra and Rb; Rb can be a stack (N,3,3)."""
    Rb = np.asarray(Rb)
    rel = np.einsum("ji,...jk->...ik", np.asarray(Ra), Rb)                 # Ra^T Rb
    cos = (np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0
    # sine from the antisymmetric part: atan2 stays accurate for small angles, where arccos does not
    sin = np.linalg.norm(rel - np.swapaxes(rel, -1, -2), axis=(-2, -1)) / (2.0 * np.sqrt(2.0))
    return np.arctan2(sin, cos)


# --------------------------------------------------------- scoring (numpy)
def silhouette_iou(silhouettes, obj_mask, hand_mask):
    """IoU (N,) of rendered silhouettes (N,H,W) with the object mask, outside the hand mask."""
    keep = ~np.asarray(hand_mask, bool)
    sil = np.asarray(silhouettes, bool) & keep
    obj = np.asarray(obj_mask, bool) & keep
    inter = (sil & obj).sum(axis=(-2, -1))
    union = (sil | obj).sum(axis=(-2, -1))
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def depth_error(rendered_depth, depth, obj_mask, hand_mask):
    """Median |rendered - estimated depth| (N,) over the object mask outside the hand; inf if no overlap."""
    rd = np.asarray(rendered_depth, np.float64)
    region = np.asarray(obj_mask, bool) & ~np.asarray(hand_mask, bool) & (np.asarray(depth) > 0)
    errors = np.full(len(rd), np.inf)
    for i in range(len(rd)):
        both = region & (rd[i] > 0)
        if both.any():
            errors[i] = np.median(np.abs(rd[i][both] - depth[both]))
    return errors


def combined_score(iou, depth_err, opt, fp_score=None, angle=None, shift=None):
    """Score used to choose a pose: silhouette IoU minus penalties (higher is better).

    angle (radians) and shift (meters): distance from a reference pose, the last one that fit."""
    score = np.asarray(iou, np.float64) - opt["weight_depth"] * np.minimum(np.asarray(depth_err) / opt["depth_tolerance"], 1.0)
    if fp_score is not None:
        s = np.asarray(fp_score, np.float64)
        span = s.max() - s.min()
        score = score + opt["weight_fp_score"] * ((s - s.min()) / span if span > 0 else np.zeros_like(s))
    if angle is not None:
        score = score - opt["weight_rotation_change"] * np.asarray(angle)
    if shift is not None:
        score = score - opt["weight_translation_change"] * np.asarray(shift)
    return score


def fits(iou, depth_err, opt):
    """The pose fits the frame: enough silhouette overlap and rendered depth close to the estimated one."""
    return iou >= opt["reregister_iou"] and depth_err <= opt["reregister_depth"]


def keep_near(score, angle, iou, depth_err, opt):
    """Scores of registration hypotheses limited to those within `max_step_deg` of the reference pose,
    when one of those fits the frame; otherwise (or without `max_step_deg`) the scores unchanged."""
    if opt.get("max_step_deg") is None:
        return np.asarray(score, np.float64)
    near = np.degrees(np.asarray(angle)) <= opt["max_step_deg"]
    near_fit = near & (np.asarray(iou) >= opt["reregister_iou"]) & (np.asarray(depth_err) <= opt["reregister_depth"])
    return np.where(near, score, -np.inf) if near_fit.any() else np.asarray(score, np.float64)


def jumps(R, t, max_angle_deg=30.0, max_shift=0.05):
    """[(frame, degrees, meters)] where the pose changes more than a hand can move an object in one frame."""
    angle = np.degrees(rotation_angle(np.eye(3), np.einsum("fji,fjk->fik", R[:-1], R[1:])))
    shift = np.linalg.norm(np.diff(t, axis=0), axis=1)
    return [(int(i + 1), float(angle[i]), float(shift[i])) for i in np.where((angle > max_angle_deg) | (shift > max_shift))[0]]


# ----------------------------------------------------- static stretches (D)
def mask_box(mask):
    ys, xs = np.nonzero(mask)
    return None if len(xs) == 0 else np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float64)


def boxes_apart(a, b, gap):
    """True if box a and box b, grown by `gap` pixels, do not overlap (a missing box counts as apart)."""
    if a is None or b is None:
        return True
    return a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1]


def mask_iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def static_frames(obj_masks, hand_masks, opt):
    """(F,) bool: the hand is away from the object and the object mask is the same as on the frame before."""
    F = len(obj_masks)
    static = np.zeros(F, bool)
    for t in range(F):
        apart = boxes_apart(mask_box(hand_masks[t]), mask_box(obj_masks[t]), opt["static_hand_gap"])
        same = t == 0 or mask_iou(obj_masks[t], obj_masks[t - 1]) >= opt["static_mask_iou"]
        static[t] = apart and same and obj_masks[t].any()
    return static


def runs(flags, min_len):
    """[(start, end_exclusive)] of stretches of True of at least min_len frames."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def hold_static(R, t, static, quality, min_len):
    """One pose per static stretch: the pose of the frame with the best quality in it."""
    R, t = R.copy(), t.copy()
    held = 0
    for a, b in runs(static, min_len):
        best = a + int(np.nanargmax(quality[a:b]))
        R[a:b], t[a:b] = R[best], t[best]
        held += b - a
    return R, t, held


# -------------------------------------------------------- FoundationPose part
class PoseSearch:
    """FoundationPose for one object mesh, with our scoring around it. Poses are given and returned
    in the frame of the cached mesh; FoundationPose works on a copy of the mesh moved to its box centre."""

    def __init__(self, mesh, opt, scorer, refiner, glctx):
        import estimater
        import torch

        self.torch, self.opt = torch, opt
        self.est = estimater.FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                            scorer=scorer, refiner=refiner, glctx=glctx, debug=0,
                                            debug_dir=tempfile.mkdtemp(prefix="fp_"))
        self.est.glctx = glctx
        self.center = np.asarray(self.est.model_center, np.float64).reshape(3)

    # frames: ours <-> FoundationPose's centred mesh
    def to_centered(self, poses):
        T = np.eye(4)
        T[:3, 3] = self.center
        return np.asarray(poses) @ T

    def from_centered(self, poses):
        T = np.eye(4)
        T[:3, 3] = -self.center
        return np.asarray(poses) @ T

    def render(self, poses_centered, K, H, W):
        """Depth (N,H,W) of the mesh for each pose; the silhouette is depth > 0."""
        from Utils import nvdiffrast_render

        out = []
        for i in range(0, len(poses_centered), self.opt["render_batch"]):
            batch = self.torch.as_tensor(np.asarray(poses_centered[i:i + self.opt["render_batch"]]),
                                         device="cuda", dtype=self.torch.float)
            _, depth, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=batch, glctx=self.est.glctx,
                                            mesh_tensors=self.est.mesh_tensors)
            out.append(depth.float().cpu().numpy())
        return np.concatenate(out)

    def evaluate(self, poses_centered, K, depth, obj, hand):
        rd = self.render(poses_centered, K, *depth.shape)
        return silhouette_iou(rd > 0, obj, hand), depth_error(rd, depth, obj, hand)

    def distance(self, poses_ours, ref):
        """(angle in radians, shift in meters of the mesh's box centre) of each pose from the pose `ref`."""
        poses_ours = np.asarray(poses_ours)
        angle = rotation_angle(ref[:3, :3], poses_ours[:, :3, :3])
        shift = np.linalg.norm(self.to_centered(poses_ours)[:, :3, 3] - self.to_centered(ref[None])[0, :3, 3], axis=1)
        return angle, shift

    def register(self, rgb, depth, K, obj, hand, extra_poses=(), ref=None):
        """Pose hypotheses of FoundationPose plus `extra_poses` (ours), refined and scored together;
        with `ref` (a pose in our frame), hypotheses far from it in rotation or position are penalized.

        Returns (chosen pose in our frame, its IoU, its depth error, its combined score, index: 0 =
        FoundationPose's own pick, n = n-th best of FoundationPose's list, -1.. = one of the extra poses)."""
        from Utils import bilateral_filter_depth, erode_depth

        torch, est = self.torch, self.est
        est.register(K=K, rgb=rgb, depth=depth, ob_mask=obj.astype(np.uint8), iteration=self.opt["register_iterations"])
        poses = torch.as_tensor(est.poses).float().cpu().numpy()                    # centred frame, best first
        n_fp = len(poses)
        if len(extra_poses):
            # same depth preparation as FoundationPose's register
            from Utils import depth2xyzmap
            depth_t = bilateral_filter_depth(erode_depth(depth, radius=2, device="cuda"), radius=2, device="cuda")
            refined, _ = est.refiner.predict(mesh=est.mesh, mesh_tensors=est.mesh_tensors, rgb=rgb, depth=depth_t, K=K,
                                             ob_in_cams=self.to_centered(np.asarray(extra_poses)), normal_map=None,
                                             xyz_map=depth2xyzmap(depth_t, K), glctx=est.glctx,
                                             mesh_diameter=est.diameter, iteration=self.opt["register_iterations"])
            poses = np.concatenate([poses, refined.float().cpu().numpy()])
            fp_scores, _ = est.scorer.predict(mesh=est.mesh, rgb=rgb, depth=depth_t, K=K, ob_in_cams=poses, normal_map=None,
                                              mesh_tensors=est.mesh_tensors, glctx=est.glctx, mesh_diameter=est.diameter)
            fp_scores = torch.as_tensor(fp_scores).float().cpu().numpy()
        else:
            fp_scores = torch.as_tensor(est.scores).float().cpu().numpy()
        iou, derr = self.evaluate(poses, K, depth, obj, hand)
        ours = self.from_centered(poses)
        angle, shift = (None, None) if ref is None else self.distance(ours, ref)
        score = combined_score(iou, derr, self.opt, fp_scores, angle, shift)
        if ref is not None:
            score = keep_near(score, angle, iou, derr, self.opt)
        best = int(np.argmax(score))
        est.pose_last = torch.as_tensor(poses[best], device="cuda", dtype=torch.float)   # tracking continues from here
        return (ours[best], float(iou[best]), float(derr[best]), float(score[best]),
                (best if best < n_fp else n_fp - 1 - best))

    def start_tracking_from(self, pose_ours):
        self.est.pose_last = self.torch.as_tensor(self.to_centered(pose_ours[None])[0], device="cuda",
                                                  dtype=self.torch.float)

    def track(self, rgb, depth, K):
        return np.asarray(self.est.track_one(rgb=rgb, depth=depth, K=K, iteration=self.opt["track_iterations"]))


def _track_one_mesh(search, rgb, depth_all, K, obj_masks, hand_masks, start, opt, usual_area):
    F = len(obj_masks)
    t0 = int(start["frame"])
    poses = np.zeros((F, 4, 4))
    quality = np.full(F, np.nan)
    obs_quality = np.full(F, -np.inf)
    reregistered = []
    backtracked = 0

    pose0, iou0, derr0, score0, pick = search.register(rgb(t0), depth_all[t0], K, obj_masks[t0], hand_masks[t0],
                                                       extra_poses=[to_pose(start["R"], start["t"])])
    poses[t0], quality[t0] = pose0, score0
    obs_quality[t0] = float(combined_score([iou0], [derr0], opt)[0])

    bt_len = int(opt.get("backtrack_frames", 0) or 0)
    bt_min = float(opt.get("backtrack_min_deg", 15.0))

    for direction in (1, -1):
        search.start_tracking_from(pose0)
        good = pose0
        t = t0 + direction
        while 0 <= t < F:
            img, depth, obj, hand = rgb(t), depth_all[t], obj_masks[t], hand_masks[t]
            pose = search.track(img, depth, K)
            iou, derr = search.evaluate(search.to_centered(pose[None]), K, depth, obj, hand)
            iou, derr = float(iou[0]), float(derr[0])
            angle, shift = search.distance(pose[None], good)
            score = float(combined_score([iou], [derr], opt, angle=angle, shift=shift)[0])
            obs_sc = float(combined_score([iou], [derr], opt)[0])
            visible = obj.sum() >= opt["min_visible"] * usual_area
            if visible and not fits(iou, derr, opt):
                new, new_iou, new_derr, new_score, _ = search.register(img, depth, K, obj, hand,
                                                                       extra_poses=[pose, good], ref=good)
                if new_score > score:
                    corr_deg = float(np.degrees(rotation_angle(pose[:3, :3], new[:3, :3])))
                    pose, iou, derr, score = new, new_iou, new_derr, new_score
                    obs_sc = float(combined_score([iou], [derr], opt)[0])
                    reregistered.append(t)
                    if bt_len > 0 and corr_deg >= bt_min:
                        search.start_tracking_from(pose)
                        for step_b in range(1, bt_len + 1):
                            tb = t - direction * step_b
                            if tb == t0 or not (0 <= tb < F):
                                break
                            b_pose = search.track(rgb(tb), depth_all[tb], K)
                            if float(np.degrees(rotation_angle(b_pose[:3, :3], poses[tb, :3, :3]))) < 5.0:
                                break
                            b_iou, b_derr = search.evaluate(search.to_centered(b_pose[None]), K, depth_all[tb],
                                                            obj_masks[tb], hand_masks[tb])
                            b_iou, b_derr = float(b_iou[0]), float(b_derr[0])
                            b_obs = float(combined_score([b_iou], [b_derr], opt)[0])
                            if fits(b_iou, b_derr, opt) and b_obs > obs_quality[tb]:
                                poses[tb] = b_pose
                                obs_quality[tb] = b_obs
                                quality[tb] = max(quality[tb], b_obs)
                                backtracked += 1
                search.start_tracking_from(pose)
            if visible and fits(iou, derr, opt):
                good = pose
            poses[t], quality[t], obs_quality[t] = pose, score, obs_sc
            t += direction

    static = static_frames(obj_masks, hand_masks, opt)
    R, tr, held = hold_static(poses[:, :3, :3], poses[:, :3, 3], static, quality, opt["static_min_frames"])
    final = np.array([[x[0] for x in search.evaluate(search.to_centered(to_pose(R[t], tr[t])[None]), K, depth_all[t],
                                                     obj_masks[t], hand_masks[t])] for t in range(F)])
    final_iou, final_derr = final[:, 0], final[:, 1]
    seen = np.array([m.sum() >= opt["min_visible"] * usual_area for m in obj_masks])
    jump_list = jumps(R, tr + np.einsum("fij,j->fi", R, search.center))

    n_seen = max(int(seen.sum()), 1)
    med_iou = float(np.median(final_iou[seen])) if seen.any() else 0.0
    med_derr = float(np.median(final_derr[seen])) if seen.any() else np.inf
    low_iou_rate = float((final_iou[seen] < opt["reregister_iou"]).sum()) / n_seen
    rereg_rate = float(len(reregistered)) / max(F, 1)
    jump_rate = float(len(jump_list)) / max(F, 1)
    mesh_score = (
        med_iou
        - 0.5 * min(med_derr / max(float(opt["depth_tolerance"]), 1e-6), 1.0)
        - 0.5 * low_iou_rate
        - 0.3 * rereg_rate
        - 2.0 * jump_rate
    )
    return {
        "R": R, "t": tr, "held": held, "t0": t0, "iou0": iou0, "pick": pick,
        "final_iou": final_iou, "final_derr": final_derr, "seen": seen,
        "reregistered": reregistered, "jump_list": jump_list,
        "med_iou": med_iou, "med_derr": med_derr, "mesh_score": mesh_score,
    }


def run_video(search_factory, video_id, data_dir, cache_dir, opt):
    import glob
    import shutil
    import trimesh
    from PIL import Image

    F, H, W = video_shape(data_dir, video_id)
    cache = Cache(cache_dir, video_id, (F, H, W))
    masks = cache.load("masks")
    obj_masks, hand_masks = masks["object"], masks["hand"]
    d = cache.load("depth")
    depth_all, K = d["depth"], d["K"]
    paths = frame_paths(data_dir, video_id)
    rgb_cache = {}

    def rgb(t):
        if t not in rgb_cache:
            rgb_cache[t] = np.asarray(Image.open(paths[t]).convert("RGB"))
        return rgb_cache[t]

    usual_area = np.median([m.sum() for m in obj_masks if m.any()])

    cands_dir = os.path.join(cache.dir, "mesh_cands")
    cand_tracks = sorted(glob.glob(os.path.join(cands_dir, "cand_*_track.glb")))
    if len(cand_tracks) >= 2:
        best_res = None
        best_cand = None
        for track_path in cand_tracks:
            tag = os.path.basename(track_path)[:-len("_track.glb")]
            cut_path = os.path.join(cands_dir, f"{tag}_cut.glb")
            pose_path = os.path.join(cands_dir, f"{tag}_pose.npz")
            if not (os.path.exists(cut_path) and os.path.exists(pose_path)):
                continue
            mesh = trimesh.load(track_path, force="mesh")
            with np.load(pose_path) as pf:
                start = {"frame": int(pf["frame"]), "R": pf["R"].copy(), "t": pf["t"].copy()}
            res = _track_one_mesh(search_factory(mesh), rgb, depth_all, K, obj_masks, hand_masks, start, opt, usual_area)
            print(f"[{video_id}] object_init candidate {tag}: score {res['mesh_score']:.3f} "
                  f"(iou {res['med_iou']:.3f}, derr {100 * res['med_derr']:.2f} cm, "
                  f"rereg {len(res['reregistered'])}, jumps {len(res['jump_list'])})", flush=True)
            if best_res is None or res["mesh_score"] > best_res["mesh_score"]:
                best_res = res
                best_cand = (tag, track_path, cut_path, start)
        tag, track_path, cut_path, start = best_cand
        for src_p, stage_name in ((track_path, "object_mesh_track"), (cut_path, "object_mesh")):
            dst_p = cache.path(stage_name)
            tmp_p = dst_p + ".tmp.glb"
            shutil.copyfile(src_p, tmp_p)
            os.replace(tmp_p, dst_p)
        cache.save("object_mesh_pose", frame=np.array(start["frame"]), R=start["R"], t=start["t"])
        print(f"[{video_id}] object_init selected mesh {tag} (score {best_res['mesh_score']:.3f})", flush=True)
        res = best_res
    else:
        start = cache.load("object_mesh_pose")
        mesh = cache.load_mesh("object_mesh_track" if cache.has("object_mesh_track") else "object_mesh")
        res = _track_one_mesh(search_factory(mesh), rgb, depth_all, K, obj_masks, hand_masks, start, opt, usual_area)

    R, tr = res["R"], res["t"]
    cache.save("object_init", R=R, t=tr)

    final_iou, final_derr, seen = res["final_iou"], res["final_derr"], res["seen"]
    t0, iou0, pick, reregistered, held, jump_list = (
        res["t0"], res["iou0"], res["pick"], res["reregistered"], res["held"], res["jump_list"]
    )
    picked = "FoundationPose's own pick" if pick == 0 else (f"its #{pick + 1}" if pick > 0 else "the SAM 3D pose")
    print(f"[{video_id}] object_init: start frame {t0} IoU {iou0:.2f} ({picked}), "
          f"silhouette IoU on visible frames median {np.median(final_iou[seen]):.2f}, "
          f"below {opt['reregister_iou']} in {int((final_iou[seen] < opt['reregister_iou']).sum())}/{int(seen.sum())}, "
          f"depth error median {100 * np.median(final_derr[seen]):.1f} cm, above {100 * opt['reregister_depth']:.0f} cm in "
          f"{int((final_derr[seen] > opt['reregister_depth']).sum())}/{int(seen.sum())}, "
          f"registered again on {len(reregistered)} frames {reregistered[:20]}, held at rest {held} frames", flush=True)
    print(f"[{video_id}] object_init: {len(jump_list)} jumps (> 30 deg or > 5 cm between frames)"
          + "".join(f"; frame {f}: {a:.0f} deg, {100 * s:.1f} cm" for f, a, s in jump_list[:20]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--options", default="{}", help="JSON: the `object_init` section of main/config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    opt = {**DEFAULTS, **json.loads(a.options)}
    data_dir, cache_dir = os.path.abspath(a.data_dir), os.path.abspath(a.cache_dir)

    fp_dir = os.path.abspath(opt["fp_dir"])                # FoundationPose finds its weights relative to its folder
    os.chdir(fp_dir)
    sys.path.insert(0, fp_dir)

    import estimater
    import nvdiffrast.torch as dr
    import torch

    logging.getLogger().setLevel(logging.WARNING)
    scorer, refiner, glctx = estimater.ScorePredictor(), estimater.PoseRefinePredictor(), dr.RasterizeCudaContext()
    logging.getLogger().setLevel(logging.WARNING)
    for video_id in a.videos:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        run_video(lambda mesh: PoseSearch(mesh, opt, scorer, refiner, glctx), video_id, data_dir, cache_dir, opt)


if __name__ == "__main__":
    main()
