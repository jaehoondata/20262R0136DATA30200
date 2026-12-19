"""Run the incremental SfM pipeline on a folder of frames.

    python run_sfm.py --images outputs/room/images --out outputs/room/ours
    python run_sfm.py --images outputs/room/images --out outputs/room/ours --focal 1450 --reuse

Outputs in --out: sparse/ (COLMAP text model), points.ply, summary.json, log.txt, figures/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from sfm.camera import Camera
from sfm.colmap_io import read_model, write_model, write_ply
from sfm.config import SfMConfig
from sfm.features import candidate_pairs, detect_features, list_images, load_cache, match_all, save_cache
from sfm.pipeline import IncrementalSfM
from sfm.reconstruction import Reconstruction
from sfm.selfcalib import estimate_focal
from sfm import visualization as viz


class Logger:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def features_and_matches(paths, cfg, cache_path, reuse, log):
    names = [p.name for p in paths]
    if reuse:
        cached = load_cache(cache_path, names)
        if cached is not None:
            log(f"Loaded features and matches from {cache_path}")
            return cached
    log(f"Detecting SIFT features in {len(paths)} images")
    t0 = time.time()
    feats = detect_features(paths, cfg.max_features)
    pairs = candidate_pairs(len(paths), cfg.matching, cfg.window, cfg.loop_stride)
    log(f"Matching {len(pairs)} candidate pairs ({cfg.matching}, window {cfg.window}, "
        f"loop stride {cfg.loop_stride})")
    matches = match_all(feats, pairs, cfg)
    log(f"  {len(matches)} verified pairs, {time.time() - t0:.0f}s")
    save_cache(cache_path, names, feats, matches)
    return feats, matches


def run(image_dir, out_dir, cfg, reuse=False):
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "log.txt")
    t_start = time.time()

    paths = list_images(image_dir)
    feats, matches = features_and_matches(paths, cfg, out_dir / "matches.npz", reuse, log)
    w, h = feats[0]["size"]
    camera = Camera.default(int(w), int(h), cfg.focal)
    rec = Reconstruction([p.name for p in paths], feats, matches, camera)
    focal_source = "given"
    if cfg.focal is None:
        f, calib = estimate_focal(rec, log=log)
        focal_source = "self-calibration" if f else "default 1.2 * max side"
        if f:
            camera.f = f
            viz.plot_focal_cost(calib, fig_dir / "focal_selfcalib.png")
    log(f"Camera {w}x{h}, initial focal {camera.f:.1f} px ({focal_source})")

    sfm = IncrementalSfM(rec, cfg, log)
    sfm.run()

    write_model(rec, out_dir / "sparse")
    model = read_model(out_dir / "sparse")
    write_ply(out_dir / "points.ply", model.xyz, model.rgb)
    summary = rec.summary()
    summary.update(seconds_total=time.time() - t_start, seconds_sfm=sfm.elapsed,
                   init_pair=[rec.views[i].name for i in rec.init_pair], focal_source=focal_source,
                   verified_pairs=len(matches))
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"summary": summary, "config": cfg.to_dict(), "history": sfm.history,
                   "bundle_adjustment": sfm.ba_log}, f, indent=2, default=_json_default)

    viz.plot_model(model, fig_dir / "reconstruction.png", "Our incremental SfM")
    viz.plot_growth(sfm.history, sfm.ba_log, fig_dir / "progress.png")
    viz.plot_matches_matrix(len(paths), matches, fig_dir / "match_matrix.png")

    log("\nResult")
    for k, v in summary.items():
        log(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    log(f"Saved model, point cloud and figures to {out_dir}")
    return rec, summary


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of frames (sorted by name = time order)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--focal", type=float, default=None, help="initial focal length in pixels")
    ap.add_argument("--fixed_intrinsics", action="store_true", help="do not refine f and k1 in BA")
    ap.add_argument("--matching", choices=["sequential", "exhaustive"], default="sequential")
    ap.add_argument("--window", type=int, default=SfMConfig.window)
    ap.add_argument("--loop_stride", type=int, default=SfMConfig.loop_stride)
    ap.add_argument("--max_features", type=int, default=SfMConfig.max_features)
    ap.add_argument("--reuse", action="store_true", help="reuse cached features/matches in --out")
    a = ap.parse_args()
    cfg = SfMConfig(focal=a.focal, refine_intrinsics=not a.fixed_intrinsics, matching=a.matching,
                    window=a.window, loop_stride=a.loop_stride, max_features=a.max_features)
    run(a.images, a.out, cfg, a.reuse)


if __name__ == "__main__":
    main()
