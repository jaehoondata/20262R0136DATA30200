"""Stage `depth` (environment: moge): metric depth of every frame and one intrinsic matrix per video.

MoGe-3 estimates each image on its own, so its field of view differs a little from frame to frame.
The camera is fixed, therefore the stage runs in two passes:
  1. estimate the horizontal field of view on every `fov_stride`-th frame and take the median;
  2. run every frame again with that field of view given, so all depth maps share one camera.

Output: depth (F,H,W) float32 in meters, 0 where MoGe-3 gives no valid depth; K (3,3) in pixels with
square pixels and the principal point at the image centre (this is the camera model of MoGe-3).

Run by main/run.py as:  <moge python> main/stages/depth.py --videos easy_01 ... --data_dir data ...
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from main.cache import Cache, frame_paths, video_shape  # noqa: E402

DEFAULTS = {
    "checkpoint": "checkpoints/moge/moge-3-vitl/model.pt",
    "refine_steps": 0,      # 0: same depth on every run (the refinement is nondeterministic, main/determinism.py)
    "resolution_level": 9,
    "fov_stride": 5,
    "fp16": False,
}


def fov_x_from_normalized_fx(fx_normalized):
    """Horizontal field of view in degrees from MoGe's normalized focal length (fx / image width)."""
    return float(np.degrees(2.0 * np.arctan(0.5 / fx_normalized)))


def intrinsics_from_fov(fov_x_deg, width, height):
    """K in pixels for a horizontal field of view: square pixels, principal point at the image centre."""
    f = 0.5 * width / np.tan(np.radians(fov_x_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def clean_depth(depth, valid=None):
    """Depth map with every invalid pixel (masked out, non-finite or not positive) set to 0."""
    depth = np.asarray(depth, dtype=np.float32)
    ok = np.isfinite(depth) & (depth > 0)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    return np.where(ok, depth, 0.0).astype(np.float32)


def run_video(model, video_id, data_dir, cache_dir, opt, device):
    import torch
    from PIL import Image

    paths = frame_paths(data_dir, video_id)
    F, H, W = video_shape(data_dir, video_id)
    infer = dict(resolution_level=opt["resolution_level"], refine_steps=opt["refine_steps"], use_fp16=opt["fp16"])

    def load(path):
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(rgb).permute(2, 0, 1).to(device)

    fovs = []
    for path in paths[:: opt["fov_stride"]]:
        out = model.infer(load(path), **infer)
        fovs.append(fov_x_from_normalized_fx(float(out["intrinsics"][0, 0])))
    fov_x = float(np.median(fovs))
    K = intrinsics_from_fov(fov_x, W, H)

    depth = np.zeros((F, H, W), dtype=np.float32)
    for t, path in enumerate(paths):
        out = model.infer(load(path), fov_x=fov_x, **infer)
        valid = out["mask"].cpu().numpy() if out.get("mask") is not None else None
        depth[t] = clean_depth(out["depth"].float().cpu().numpy(), valid)

    Cache(cache_dir, video_id, (F, H, W)).save("depth", depth=depth, K=K)
    used = depth[depth > 0]
    print(f"[{video_id}] depth: fov_x {fov_x:.2f} deg (per-frame estimates {min(fovs):.2f}..{max(fovs):.2f}), "
          f"f {K[0, 0]:.1f} px, depth {used.min():.3f}..{used.max():.3f} m, "
          f"valid pixels {100.0 * used.size / depth.size:.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--options", default="{}", help="JSON: the `depth` section of main/config.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    opt = {**DEFAULTS, **json.loads(a.options)}

    from main.determinism import make_deterministic

    make_deterministic()
    import torch
    from moge.model.v3 import MoGeModel

    device = torch.device("cuda")
    model = MoGeModel.from_pretrained(opt["checkpoint"]).to(device).eval()
    for video_id in a.videos:
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        run_video(model, video_id, a.data_dir, a.cache_dir, opt, device)


if __name__ == "__main__":
    main()
