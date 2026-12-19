"""Input frames and the on-disk cache that connects the stages.

Every stage writes one file under <cache_dir>/<video_id>/ and later stages read only these files.
The models run in different environments (and SAM 3D Objects on a different machine), so the
files below are the interface between them. Camera frame: OpenCV, meters.
This module is imported in every environment: it needs only numpy and Pillow (trimesh only for meshes).

  stage         file              arrays
  masks         masks.npz         hand (F,H,W) bool, object (F,H,W) bool
  depth         depth.npz         depth (F,H,W) float32 meters (0 = no valid depth), K (3,3) pixels
  hand_init     hand_init.npz     pose (F,48), transl (F,3), betas (10,)      MANO, course settings
  object_mesh   object_mesh.glb   one mesh at real size (meters), in its own object frame, within the
                                  GLB requirements (main/mesh_clean.py)
                object_mesh_raw.glb   the mesh as SAM 3D returned it (same frame), for reference
                object_mesh_track.glb the cleaned mesh before the cut at the supporting plane (same frame): the
                                      mesh the object_init stage tracks
                object_mesh_pose.npz  frame () int, R (3,3), t (3,)   pose of that mesh on the SAM 3D frame
  object_init   object_init.npz   R (F,3,3), t (F,3)       object -> camera pose of object_mesh
  optimize      optimized.npz     pose, transl, betas, R, t    same meaning as above, after optimization
"""
import glob
import os

import numpy as np
from PIL import Image

MESH_STAGE = "object_mesh"

# array name -> (shape, dtype kind); "F", "H", "W" are filled in from the video
STAGES = {
    "masks": ("masks.npz", {"hand": (("F", "H", "W"), "b"), "object": (("F", "H", "W"), "b")}),
    "depth": ("depth.npz", {"depth": (("F", "H", "W"), "f"), "K": ((3, 3), "f")}),
    "hand_init": ("hand_init.npz", {"pose": (("F", 48), "f"), "transl": (("F", 3), "f"), "betas": ((10,), "f")}),
    MESH_STAGE: ("object_mesh.glb", None),
    "object_mesh_raw": ("object_mesh_raw.glb", None),
    "object_mesh_track": ("object_mesh_track.glb", None),
    "object_mesh_pose": ("object_mesh_pose.npz", {"frame": ((), "i"), "R": ((3, 3), "f"), "t": ((3,), "f")}),
    "object_init": ("object_init.npz", {"R": (("F", 3, 3), "f"), "t": (("F", 3), "f")}),
    "optimize": ("optimized.npz", {"pose": (("F", 48), "f"), "transl": (("F", 3), "f"), "betas": ((10,), "f"),
                                   "R": (("F", 3, 3), "f"), "t": (("F", 3), "f")}),
}


# --------------------------------------------------------------------- frames
def list_videos(data_dir):
    """Video ids = sub-folders of data_dir that contain frames/*.jpg (helper folders are skipped)."""
    ids = []
    for name in sorted(os.listdir(data_dir)):
        if not name.startswith("_") and frame_paths(data_dir, name):
            ids.append(name)
    return ids


def frame_paths(data_dir, video_id):
    """Sorted frame files; index t in the list is frames/{t:06d}.jpg."""
    return sorted(glob.glob(os.path.join(data_dir, video_id, "frames", "*.jpg")))


def video_shape(data_dir, video_id):
    """(F, H, W) of a video."""
    paths = frame_paths(data_dir, video_id)
    if not paths:
        raise FileNotFoundError(f"no frames in {os.path.join(data_dir, video_id, 'frames')}")
    with Image.open(paths[0]) as im:
        w, h = im.size
    return len(paths), h, w


# ---------------------------------------------------------------------- cache
class Cache:
    """Cache of one video. Shapes are checked on every save and load."""

    def __init__(self, cache_dir, video_id, shape):
        self.dir = os.path.join(cache_dir, video_id)
        self.video_id = video_id
        self.dims = dict(zip("FHW", shape))

    def path(self, stage):
        return os.path.join(self.dir, STAGES[stage][0])

    def has(self, stage):
        return os.path.exists(self.path(stage))

    def _check(self, stage, name, a):
        shape, kind = STAGES[stage][1][name]
        want = tuple(self.dims.get(s, s) for s in shape)
        a = np.asarray(a)
        if a.shape != want:
            raise ValueError(f"{self.video_id}/{stage}.{name}: shape {a.shape}, expected {want}")
        if kind == "i" and a.dtype.kind not in "iu":
            raise ValueError(f"{self.video_id}/{stage}.{name}: dtype {a.dtype}, expected integer")
        if kind == "b" and a.dtype != bool:
            raise ValueError(f"{self.video_id}/{stage}.{name}: dtype {a.dtype}, expected bool")
        if kind == "f":
            if a.dtype.kind != "f":
                raise ValueError(f"{self.video_id}/{stage}.{name}: dtype {a.dtype}, expected float")
            if not np.isfinite(a).all():
                raise ValueError(f"{self.video_id}/{stage}.{name}: contains NaN or Infinity")
        return a

    def save(self, stage, **arrays):
        spec = STAGES[stage][1]
        if spec is None:
            raise ValueError(f"{stage} is a mesh stage, use save_mesh")
        if set(arrays) != set(spec):
            raise ValueError(f"{self.video_id}/{stage}: got arrays {sorted(arrays)}, expected {sorted(spec)}")
        arrays = {k: self._check(stage, k, v) for k, v in arrays.items()}
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.path(stage) + ".tmp.npz"       # write then rename: an interrupted run leaves no half file
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, self.path(stage))

    def load(self, stage, keys=None):
        """Arrays of a stage as a dict. `keys` loads only some of them (e.g. K without the depth maps)."""
        spec = STAGES[stage][1]
        if not self.has(stage):
            raise FileNotFoundError(f"{self.path(stage)} not found: run the '{stage}' stage first")
        with np.load(self.path(stage)) as f:
            return {k: self._check(stage, k, f[k]) for k in (keys or spec)}

    def save_mesh(self, mesh, stage=MESH_STAGE):
        import trimesh

        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.to_mesh() if hasattr(mesh, "to_mesh") else mesh.dump(concatenate=True)
        if len(mesh.vertices) == 0 or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"{self.video_id}/{stage}: empty mesh or non-finite vertices")
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.path(stage) + ".tmp.glb"
        mesh.export(tmp)
        os.replace(tmp, self.path(stage))

    def load_mesh(self, stage=MESH_STAGE):
        if not self.has(stage):
            raise FileNotFoundError(f"{self.path(stage)} not found: run the '{MESH_STAGE}' stage first")
        import trimesh

        return trimesh.load(self.path(stage), force="mesh")
