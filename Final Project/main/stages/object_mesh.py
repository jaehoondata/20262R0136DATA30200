"""Stage `object_mesh` (environment: sam3d, GPU with at least 32 GB): object mesh with SAM 3D Objects.

Input: the frame chosen by hand for each video (`sam3d_frame` in main/prompts.yaml), the object mask
of that frame (stage `masks`) and the metric depth and K (stage `depth`).

SAM 3D Objects reconstructs the full shape of the masked object from that single image and places
it in the camera ("layout": rotation, translation, scale). The point map of the depth stage is
given to it, so the object gets the metric scale of MoGe-3, the same depth source as the rest of
the pipeline (by default SAM 3D would run its own, older MoGe).

Outputs:
  object_mesh.glb       the mesh at real size in meters, in the object frame of SAM 3D, with
                        vertex colours (FoundationPose renders them), cleaned to the GLB requirements
                        by main/mesh_clean.py (outer shell, 9,000 faces, fewer when
                        decimation breaks the rules); used by all later stages
  object_mesh_raw.glb   the same mesh before cleaning, for reference
  object_mesh_pose.npz  frame, R (3,3), t (3,): that mesh in the camera frame (OpenCV) on the
                        SAM 3D frame, X_cam = R @ v + t; a starting point for the pose stage

Conventions of SAM 3D, from its source code:
  * camera frame: PyTorch3D (x left, y up, z forward) = OpenCV with x and y negated
  * the GLB is rotated from z-up to y-up (v_glb = v_local @ M), while the layout applies to the
    z-up local frame: X_p3d = ((v_local * scale) @ R(quat)) + translation   (row vectors)
  * quaternions are (w, x, y, z)

Run by main/run.py as:  <sam3d python> main/stages/object_mesh.py --videos easy_01 ... --prompts '{...}'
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
    "mesh_faces": 9000,             # faces after cleaning (README §5.2 allows at most 10,000)
    "sam3d_dir": "submodules/sam-3d-objects",
    "config": "checkpoints/sam3d/hf/pipeline.yaml",
    "use_depth_pointmap": True,     # give SAM 3D the MoGe-3 point map of the depth stage
    "upscale_weights": None,        # Real-ESRGAN x4plus weights: enlarge the frame x4 first (main/upscale.py)
    "floor_cut": False,             # cut off the thin part of the mesh under the surface the object stands on
    "floor_max_share": 0.25,        # ... only when at most this share of the vertices is under it (main/mesh_clean.py)
    "num_seeds": 1,                 # >1: generate multiple deterministic seeds (seed..seed+K-1) for object_init selection
}

P3D_FROM_CV = np.diag([-1.0, -1.0, 1.0])                                    # OpenCV <-> PyTorch3D camera
GLB_FROM_LOCAL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # v_glb = v_local @ M (z-up -> y-up)


def quaternion_to_matrix(q):
    """(w, x, y, z) -> 3x3 rotation matrix (same formula as pytorch3d.transforms.quaternion_to_matrix)."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pointmap_p3d(depth, K):
    """Metric depth (H,W) + K -> point map (H,W,3) in PyTorch3D camera coordinates; NaN where depth is 0.

    Pixel (i, j) is taken at its centre (j + 0.5, i + 0.5), as in MoGe.
    """
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    z = np.where(depth > 0, depth, np.nan).astype(np.float64)
    cv = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    return (cv @ P3D_FROM_CV).astype(np.float32)          # P3D_FROM_CV is diagonal: row form = column form


def layout_to_opencv(vertices_glb, quat, translation, scale):
    """SAM 3D mesh and layout -> mesh at real size in the object frame, and its OpenCV camera pose.

    Returns (vertices (N,3) meters, R (3,3), t (3,)) with X_cv = R @ v + t.
    """
    s = float(np.mean(scale))                                   # SAM 3D predicts one isotropic scale
    v_local = np.asarray(vertices_glb, dtype=np.float64) @ GLB_FROM_LOCAL.T    # undo z-up -> y-up
    vertices = s * v_local
    Rq = quaternion_to_matrix(quat)
    # X_p3d (row) = v @ Rq + t  ->  column form X_p3d = Rq^T v + t;  X_cv = D X_p3d
    R = P3D_FROM_CV @ Rq.T
    t = P3D_FROM_CV @ np.asarray(translation, dtype=np.float64).reshape(3)
    return vertices, R, t


def project(points, K):
    return points[:, :2] / points[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def mask_check(vertices_cam, K, mask):
    """Share of projected vertices on the object mask, and IoU of their bounding box with the mask's."""
    H, W = mask.shape
    uv = project(vertices_cam, K)
    u, v = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (vertices_cam[:, 2] > 0)
    on_mask = np.zeros(len(u), bool)
    on_mask[ok] = mask[v[ok], u[ok]]
    ys, xs = np.nonzero(mask)
    a = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
    b = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(on_mask.mean()), float(inter / union) if union > 0 else 0.0


def run_video(inference, video_id, data_dir, cache_dir, prompt, opt, seed):
    import torch
    import trimesh
    from PIL import Image

    F, H, W = video_shape(data_dir, video_id)
    t0 = prompt.get("sam3d_frame")
    if t0 is None or not 0 <= t0 < F:
        raise ValueError(f"{video_id}: sam3d_frame is {t0!r} in main/prompts.yaml")
    cache = Cache(cache_dir, video_id, (F, H, W))
    mask = cache.load("masks", keys=["object"])["object"][t0]
    if not mask.any():
        raise ValueError(f"{video_id}: the object mask is empty on frame {t0}")
    depth = cache.load("depth")
    K = depth["K"]
    image = np.asarray(Image.open(frame_paths(data_dir, video_id)[t0]).convert("RGB"))

    pointmap = None
    if opt["use_depth_pointmap"]:
        pointmap = pointmap_p3d(depth["depth"][t0], K)
    image_in, mask_in = image, mask
    if opt["upscale_weights"]:
        # the mesh is placed by the metric point map, so its camera pose and size keep the original K
        from main.upscale import repeat_x4, upscale_x4
        image_in = upscale_x4(image, os.path.join(REPO_ROOT, opt["upscale_weights"]))
        mask_in = repeat_x4(mask)
        if pointmap is not None:
            pointmap = repeat_x4(pointmap)
    if pointmap is not None:
        pointmap = torch.from_numpy(np.ascontiguousarray(pointmap))

    from sam3d_objects.utils.visualization.scene_visualizer import SceneVisualizer
    from main.mesh_clean import clean_mesh, plane_in_mesh_frame, support_plane

    hand_mask_t0 = cache.load("masks", keys=["hand"])["hand"][t0] if opt["floor_cut"] else None
    plane = support_plane(depth["depth"][t0], mask, hand_mask_t0, K) if opt["floor_cut"] else None

    num_seeds = max(1, int(opt.get("num_seeds", 1)))
    cands_dir = os.path.join(cache.dir, "mesh_cands")
    if num_seeds > 1:
        import shutil
        if os.path.exists(cands_dir):
            shutil.rmtree(cands_dir)
        os.makedirs(cands_dir, exist_ok=True)

    saved_primary = False
    valid_cands = 0
    last_err = None
    for k in range(num_seeds):
        s_k = int(seed) + k
        torch.manual_seed(s_k)
        np.random.seed(s_k)
        output = inference(image_in, mask_in, seed=s_k, pointmap=pointmap)
        glb = output.get("glb")
        if glb is None:
            last_err = RuntimeError(f"{video_id}: SAM 3D returned no mesh for seed {s_k}")
            continue
        if isinstance(glb, trimesh.Scene):
            glb = glb.to_mesh() if hasattr(glb, "to_mesh") else glb.dump(concatenate=True)

        quat = output["rotation"][0].float().cpu().numpy()
        trans = output["translation"][0].float().cpu().numpy()
        scale = output["scale"][0].float().cpu().numpy()
        vertices, R, t = layout_to_opencv(glb.vertices, quat, trans, scale)

        v_local = torch.tensor(np.asarray(glb.vertices) @ GLB_FROM_LOCAL.T, dtype=torch.float32)
        p3d = SceneVisualizer.object_pointcloud(points_local=v_local[None], quat_l2c=output["rotation"].float().cpu(),
                                                trans_l2c=output["translation"].float().cpu(),
                                                scale_l2c=output["scale"].float().cpu()).points_list()[0].numpy()
        cam = vertices @ R.T + t
        convention_diff = float(np.abs(p3d @ P3D_FROM_CV - cam).max())

        mesh = glb.copy()
        mesh.vertices = vertices
        if not saved_primary:
            cache.save_mesh(mesh, "object_mesh_raw")
        try:
            track_mesh, clean_report = clean_mesh(mesh, opt["mesh_faces"])
            cut_mesh = track_mesh
            if opt["floor_cut"]:
                if plane is not None:
                    cut_mesh, clean_report = clean_mesh(mesh, opt["mesh_faces"], plane_in_mesh_frame(plane, R, t), opt["floor_max_share"])
                else:
                    clean_report += " (floor: no supporting plane found)"
        except Exception as exc:
            last_err = exc
            print(f"[{video_id}] object_mesh seed {s_k} rejected: {exc}", flush=True)
            if num_seeds == 1:
                raise
            continue

        valid_cands += 1
        if num_seeds > 1:
            track_mesh.export(os.path.join(cands_dir, f"cand_{s_k}_track.glb"))
            cut_mesh.export(os.path.join(cands_dir, f"cand_{s_k}_cut.glb"))
            np.savez_compressed(os.path.join(cands_dir, f"cand_{s_k}_pose.npz"), frame=np.array(t0), R=R, t=t)

        if not saved_primary:
            cache.save_mesh(mesh, "object_mesh_raw")
            cache.save_mesh(track_mesh, "object_mesh_track")
            cache.save_mesh(cut_mesh)
            cache.save("object_mesh_pose", frame=np.array(t0), R=R, t=t)
            saved_primary = True

        on_mask, box_iou = mask_check(cam, K, mask)
        size = np.sort(trimesh.Trimesh(vertices, glb.faces, process=False).bounding_box_oriented.extents)[::-1]
        print(f"[{video_id}] object_mesh (seed {s_k}): frame {t0}, {len(vertices)} vertices, {len(glb.faces)} faces, "
              f"size {' x '.join(f'{100 * x:.1f}' for x in size)} cm, distance {t[2]:.3f} m, scale {np.mean(scale):.4f}, "
              f"convention check {1000 * convention_diff:.3f} mm, vertices on mask {100 * on_mask:.0f}%, "
              f"box IoU {box_iou:.2f}; cleaning: {clean_report}", flush=True)

    if not saved_primary:
        raise RuntimeError(f"{video_id}: all {num_seeds} SAM 3D seeds failed; last error: {last_err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--prompts", required=True, help='JSON {video_id: {"sam3d_frame": t, ...}}')
    ap.add_argument("--options", default="{}", help="JSON: the `object_mesh` section of main/config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    opt = {**DEFAULTS, **json.loads(a.options)}
    prompts = json.loads(a.prompts)
    data_dir, cache_dir = os.path.abspath(a.data_dir), os.path.abspath(a.cache_dir)
    config = os.path.abspath(opt["config"])

    # SAM 3D's notebook/inference.py reads CONDA_PREFIX at import time
    os.environ.setdefault("CONDA_PREFIX", sys.prefix)
    sam3d_dir = os.path.abspath(opt["sam3d_dir"])
    os.chdir(sam3d_dir)
    sys.path.insert(0, os.path.join(sam3d_dir, "notebook"))

    import torch
    from inference import Inference

    inference = Inference(config, compile=False)
    for video_id in a.videos:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        run_video(inference, video_id, data_dir, cache_dir, prompts[video_id], opt, a.seed)


if __name__ == "__main__":
    main()
