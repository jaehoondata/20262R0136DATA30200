"""Read/write COLMAP sparse models (text or binary) and PLY point clouds."""
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# COLMAP camera model id -> (name, number of params).
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
                 3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
                 6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
                 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


@dataclass
class SparseModel:
    """Minimal view of a sparse model: poses by image name and colored points."""
    cameras: dict  # camera id -> (model name, width, height, params)
    names: list  # image names sorted
    R: dict  # name -> world-to-camera rotation
    t: dict  # name -> world-to-camera translation
    xyz: np.ndarray
    rgb: np.ndarray
    errors: np.ndarray  # per-point mean reprojection error
    track_lengths: np.ndarray

    def intrinsics(self):
        """(f, cx, cy, width, height) of the first camera."""
        model, w, h, p = next(iter(self.cameras.values()))
        if model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
            return (p[0] + p[1]) / 2, p[2], p[3], w, h
        return p[0], p[1], p[2], w, h

    def center(self, name):
        return -self.R[name].T @ self.t[name]

    def centers(self, names=None):
        return np.array([self.center(n) for n in (names or self.names)])


def qvec_to_matrix(q):
    """COLMAP quaternion (w, x, y, z) -> rotation matrix."""
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def matrix_to_qvec(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


# ----------------------------------------------------------------- write

def write_model(rec, out_dir):
    """Write cameras.txt, images.txt, points3D.txt in COLMAP text format."""
    rec.check_consistency()  # before any file is opened, so a failure leaves no mixed model
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = rec.camera
    with open(out_dir / "cameras.txt", "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n# Number of cameras: 1\n")
        f.write(f"1 SIMPLE_RADIAL {cam.width} {cam.height} {cam.f:.6f} {cam.cx:.6f} {cam.cy:.6f} {cam.k1:.8f}\n")

    obs_err = {}
    for i, (pids, errs) in rec.observation_errors().items():
        for p, e in zip(pids, errs):
            obs_err.setdefault(int(p), []).append(e)

    reg = rec.registered
    point2d_idx = {}  # (view, keypoint) -> POINT2D_IDX, the position in the image's POINTS2D list
    with open(out_dir / "images.txt", "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(reg)}\n")
        for i in reg:
            v = rec.views[i]
            q = matrix_to_qvec(v.R)
            f.write(f"{i + 1} {' '.join(f'{x:.9f}' for x in q)} "
                    f"{' '.join(f'{x:.9f}' for x in v.t)} 1 {v.name}\n")
            kps = np.flatnonzero(v.p3d >= 0)
            point2d_idx.update({(i, int(k)): n for n, k in enumerate(kps)})
            f.write(" ".join(f"{v.uv[k, 0]:.2f} {v.uv[k, 1]:.2f} {v.p3d[k] + 1}" for k in kps) + "\n")

    with open(out_dir / "points3D.txt", "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(rec.points)}\n")
        for pid, p in rec.points.items():
            err = float(np.mean(obs_err.get(pid, [0.0])))
            track = " ".join(f"{i + 1} {point2d_idx[(i, kp)]}" for i, kp in p.track.items())
            f.write(f"{pid + 1} {p.xyz[0]:.9f} {p.xyz[1]:.9f} {p.xyz[2]:.9f} "
                    f"{int(p.color[0])} {int(p.color[1])} {int(p.color[2])} {err:.6f} {track}\n")


def write_ply(path, xyz, rgb):
    """Binary little-endian PLY with per-vertex colors (MeshLab, CloudCompare, Open3D)."""
    xyz = np.asarray(xyz, np.float32)
    rgb = np.asarray(rgb, np.uint8)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    data = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    data["p"], data["c"] = xyz, rgb
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())


# ----------------------------------------------------------------- read

def read_model(path):
    """Read a COLMAP model directory (text or binary) into a SparseModel."""
    path = Path(path)
    if (path / "images.txt").exists():
        cameras, images, points = _read_text(path)
    elif (path / "images.bin").exists():
        cameras, images, points = _read_binary(path)
    else:
        raise FileNotFoundError(f"No COLMAP model (images.txt / images.bin) in {path}")
    names = sorted(images)
    R = {n: qvec_to_matrix(images[n][0]) for n in names}
    t = {n: np.asarray(images[n][1], np.float64) for n in names}
    if points:
        xyz = np.array([p[0] for p in points])
        rgb = np.array([p[1] for p in points], np.uint8)
        err = np.array([p[2] for p in points])
        tl = np.array([p[3] for p in points])
    else:
        xyz, rgb, err, tl = np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0), np.zeros(0)
    return SparseModel(cameras, names, R, t, xyz, rgb, err, tl)


def _data_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def _read_text(path):
    cameras = {}
    for ln in _data_lines(path / "cameras.txt"):
        e = ln.split()
        cameras[int(e[0])] = (e[1], int(e[2]), int(e[3]), [float(x) for x in e[4:]])
    images = {}
    lines = []
    with open(path / "images.txt") as f:
        lines = [ln.rstrip("\n") for ln in f if not ln.startswith("#")]
    for k in range(0, len(lines) - 1, 2):  # header line, then (possibly empty) points line
        e = lines[k].split()
        if len(e) < 10:
            continue
        images[e[9]] = ([float(x) for x in e[1:5]], [float(x) for x in e[5:8]])
    points = []
    for ln in _data_lines(path / "points3D.txt"):
        e = ln.split()
        points.append(([float(x) for x in e[1:4]], [int(x) for x in e[4:7]], float(e[7]),
                       (len(e) - 8) // 2))
    return cameras, images, points


def _read_binary(path):
    def read(f, fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    cameras = {}
    with open(path / "cameras.bin", "rb") as f:
        for _ in range(read(f, "Q")[0]):
            cam_id, model_id, w, h = read(f, "iiQQ")
            name, n_params = CAMERA_MODELS[model_id]
            cameras[cam_id] = (name, w, h, list(read(f, "d" * n_params)))
    images = {}
    with open(path / "images.bin", "rb") as f:
        for _ in range(read(f, "Q")[0]):
            vals = read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            n2d = read(f, "Q")[0]
            f.seek(24 * n2d, 1)  # (x, y, point3D_id) per keypoint
            images[name.decode()] = (list(vals[1:5]), list(vals[5:8]))
    points = []
    with open(path / "points3D.bin", "rb") as f:
        for _ in range(read(f, "Q")[0]):
            vals = read(f, "QdddBBBd")
            n_track = read(f, "Q")[0]
            f.seek(8 * n_track, 1)
            points.append((list(vals[1:4]), list(vals[4:7]), vals[7], n_track))
    return cameras, images, points
