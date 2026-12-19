"""Write the final result files in the course format (README §5).

One video -> results/<video_id>.json (hand + object trajectory) and results/<video_id>.glb (object mesh).

Conventions (all enforced here, so the rest of the pipeline only passes plain arrays):
  * camera frame: OpenCV (+x right, +y down, +z forward), meters
  * hand: MANO right hand, use_pca=False, flat_hand_mean=True, one betas per video
  * object rotation: 6D = first two ROWS of R (object -> camera)
  * object mesh: real size, area-weighted centroid at the origin, exported with trimesh,
    one closed surface with at most 10,000 faces (README §5.2, update of Nov 16)
"""
import functools
import json
import os

import numpy as np
import torch
import trimesh

FORMAT_VERSION = "1.0"
MANO_DIR = "mano_models"
DECIMALS = 5

# GLB requirements of README §5.2
MAX_FACES = 10_000
MAX_VERTICES = 30_000
DIAGONAL_RANGE = (0.01, 1.0)          # bounding-box diagonal, meters
MAX_GLB_BYTES = 50 * 1024 * 1024


# ---------------------------------------------------------------- rotation 6D
def matrix_to_rot6d(R):
    """(F,3,3) -> (F,6): first two rows of R."""
    R = np.asarray(R, dtype=np.float64)
    return R[:, :2, :].reshape(len(R), 6)


def rot6d_to_matrix(rot6d):
    """(F,6) first two rows -> (F,3,3), Gram-Schmidt (same as the grader, README §5.1.2)."""
    rot6d = np.asarray(rot6d, dtype=np.float64)
    a1, a2 = rot6d[:, :3], rot6d[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)


# ----------------------------------------------------------------------- MANO
@functools.lru_cache(maxsize=2)
def _mano_layer(mano_dir):
    import smplx

    return smplx.MANO(mano_dir, is_rhand=True, use_pca=False, flat_hand_mean=True)


def mano_faces(mano_dir=MANO_DIR):
    """(1538,3) triangles of the MANO mesh."""
    return np.asarray(_mano_layer(mano_dir).faces, dtype=np.int64)


def mano_forward(pose, betas, transl, mano_dir=MANO_DIR):
    """MANO forward pass with the course settings.

    pose (F,48) axis-angle [global_orient(3) + hand_pose(45)], betas (10,), transl (F,3)
    -> vertices (F,778,3), joints (F,16,3), camera frame, meters.
    """
    pose = torch.as_tensor(np.asarray(pose), dtype=torch.float32)
    betas = torch.as_tensor(np.asarray(betas), dtype=torch.float32)
    transl = torch.as_tensor(np.asarray(transl), dtype=torch.float32)
    with torch.no_grad():
        out = _mano_layer(mano_dir)(
            global_orient=pose[:, :3],
            hand_pose=pose[:, 3:],
            betas=betas[None].expand(len(pose), -1),
            transl=transl,
        )
    return out.vertices.numpy(), out.joints.numpy()


# ----------------------------------------------------------------------- mesh
def as_single_mesh(mesh):
    """Scene or Trimesh -> one Trimesh with every node transform baked into the vertices."""
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_mesh() if hasattr(mesh, "to_mesh") else mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected a trimesh.Trimesh or Scene, got {type(mesh)}")
    return mesh


def mesh_problems(mesh):
    """Reasons why a mesh breaks the GLB requirements of README §5.2 (empty list = fine).

    Centering is not checked here: save_result centers the mesh itself.
    """
    problems = []
    if len(mesh.faces) > MAX_FACES:
        problems.append(f"{len(mesh.faces)} faces, at most {MAX_FACES} allowed (decimate the mesh)")
    if len(mesh.vertices) > MAX_VERTICES:
        problems.append(f"{len(mesh.vertices)} vertices, at most {MAX_VERTICES} allowed")
    diagonal = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    if not DIAGONAL_RANGE[0] <= diagonal <= DIAGONAL_RANGE[1]:
        problems.append(f"bounding-box diagonal is {diagonal:.4f} m, must be between "
                        f"{DIAGONAL_RANGE[0]} and {DIAGONAL_RANGE[1]} m (is the mesh in meters?)")
    # a GLB stores vertices split along texture seams; merge them before looking at the topology
    merged = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    if merged.body_count != 1:
        problems.append(f"{merged.body_count} separate parts, the file must contain the object only (one part)")
    if not merged.is_watertight:
        problems.append("surface is not closed (holes)")
    elif not merged.is_winding_consistent or merged.volume <= 0:
        problems.append("faces are flipped (inconsistent winding or inside out)")
    return problems


def center_mesh(mesh, R, t):
    """Move the mesh centroid to the origin and keep the object where it is in the camera.

    R (v - c) + (t + R c) = R v + t   (README §5.2.1)
    Returns (centered copy of the mesh, corrected t).
    """
    mesh = as_single_mesh(mesh).copy()
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    c = np.asarray(mesh.centroid, dtype=np.float64)  # area-weighted surface centroid
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) - c
    return mesh, t + np.einsum("fij,j->fi", R, c)


# ---------------------------------------------------------------------- write
def _round(a):
    return np.round(np.asarray(a, dtype=np.float64), DECIMALS).tolist()


def save_result(out_dir, video_id, K, pose, transl, betas, R, t, mesh, mano_dir=MANO_DIR):
    """Write <out_dir>/<video_id>.json and .glb.

    K      (3,3)   intrinsics in pixels at the input resolution
    pose   (F,48)  MANO axis-angle, flat_hand_mean=True convention
    transl (F,3)   MANO `transl` argument (not the wrist position), meters
    betas  (10,)   one hand shape for the whole video
    R, t   (F,3,3), (F,3)  object -> camera pose of `mesh`:  X_cam = R @ v + t
    mesh   trimesh.Trimesh at real size (meters); it does not need to be centered
    """
    pose = np.asarray(pose, dtype=np.float64)
    transl = np.asarray(transl, dtype=np.float64)
    betas = np.asarray(betas, dtype=np.float64).reshape(-1)
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    F = len(pose)
    shapes = {"K": (K.shape, (3, 3)), "pose": (pose.shape, (F, 48)), "transl": (transl.shape, (F, 3)),
              "betas": (betas.shape, (10,)), "R": (R.shape, (F, 3, 3)), "t": (t.shape, (F, 3))}
    for name, (got, want) in shapes.items():
        if got != want:
            raise ValueError(f"{name}: shape {got}, expected {want}")

    # Round the parameters first and run MANO on the rounded values, so the saved vertices
    # are exactly what the TAs recompute from the saved parameters.
    pose_r, transl_r, betas_r = (np.asarray(_round(a)) for a in (pose, transl, betas))
    vertices, joints = mano_forward(pose_r, betas_r, transl_r, mano_dir)

    mesh_c, t_c = center_mesh(mesh, R, t)
    problems = mesh_problems(mesh_c)
    if problems:
        raise ValueError(f"{video_id}: object mesh breaks the GLB requirements: " + "; ".join(problems))

    result = {
        "format_version": FORMAT_VERSION,
        "video_id": video_id,
        "num_frames": F,
        "intrinsics": _round(K),
        "mano": {
            "pose": pose_r.tolist(),
            "transl": transl_r.tolist(),
            "betas": betas_r.tolist(),
            "vertices": _round(vertices),
            "joints": _round(joints),
        },
        "object": {
            "mesh": f"{video_id}.glb",
            "rot6d": _round(matrix_to_rot6d(R)),
            "transl": _round(t_c),
        },
    }

    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{video_id}.json")
    glb_path = os.path.join(out_dir, f"{video_id}.glb")
    with open(json_path, "w") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)  # raises on NaN / Infinity
    mesh_c.export(glb_path)  # trimesh: no axis conversion, no node transform, everything embedded
    if os.path.getsize(glb_path) > MAX_GLB_BYTES:
        raise ValueError(f"{glb_path} is {os.path.getsize(glb_path) / 2**20:.1f} MB, at most 50 MB allowed")
    return json_path, glb_path
