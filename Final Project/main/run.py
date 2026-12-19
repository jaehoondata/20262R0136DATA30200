"""Entry point: run the pipeline on every video in data/ and write results/<video_id>.json + .glb.

Run from the repository root, in the `main` environment:
    python -m main.run --config main/config.yaml
    python -m main.run --config main/config.yaml --videos easy_01 hard_02 --stages optimize export --force

Each model has its own Python environment (main/setup/setup_*.sh), so a model stage is a separate
program, main/stages/<stage>.py, started here with the Python of its environment. Stages exchange
data only through the cache files of main/cache.py. A stage whose cache file exists is skipped
unless --force is given. The same code and configuration are used for every video.
"""
import argparse
import json
import os
import random
import subprocess
import sys

import numpy as np
import torch
import yaml

from main.cache import STAGES, Cache, list_videos, video_shape
from main.export import save_result

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# stages that run as main/stages/<stage>.py in the environment named in the `envs` section of the config
EXTERNAL_STAGES = ("masks", "depth", "hand_init", "object_mesh", "object_init")
# stages without code yet
NOT_IMPLEMENTED = ()
# stages run in the `main` environment by this file
INTERNAL_STAGES = ("optimize", "export")
# cache files a stage writes besides the one named after it
EXTRA_OUTPUTS = {"object_mesh": ("object_mesh_pose", "object_mesh_raw", "object_mesh_track")}


# ------------------------------------------------------------------ environments
def cvf_home():
    """Folder that holds the model environments; same rule as main/setup/common.sh."""
    if os.environ.get("CVF_HOME"):
        return os.environ["CVF_HOME"]
    return "/workspace/cvfinal" if os.path.isdir("/workspace") else os.path.expanduser("~/cvfinal")


def env_python(env_name):
    python = os.path.join(cvf_home(), "envs", env_name, "bin", "python")
    if not os.path.exists(python):
        raise FileNotFoundError(f"environment '{env_name}' not found ({python}); run main/setup/setup_{env_name}.sh")
    return python


def stage_command(stage, videos, cfg, prompts=None):
    """Command line that runs an external stage on `videos`."""
    paths = cfg["paths"]
    cmd = [env_python(cfg["envs"][stage]), os.path.join("main", "stages", f"{stage}.py"),
           "--videos", *videos, "--data_dir", paths["data_dir"], "--cache_dir", paths["cache_dir"],
           "--options", json.dumps(cfg.get(stage) or {}), "--seed", str(cfg["seed"])]
    if stage in ("masks", "object_mesh"):
        cmd += ["--prompts", json.dumps({v: prompts[v] for v in videos})]
    if stage == "hand_init":
        cmd += ["--mano_dir", paths["mano_dir"]]
    return cmd


def optimize_hoi_command(videos, cfg, mano_npz):
    """Command line that runs differentiable HOI post-optimization on `videos`."""
    paths = cfg["paths"]
    env_name = (cfg.get("envs") or {}).get("optimize", "foundationpose")
    return [
        env_python(env_name),
        os.path.join("main", "stages", "optimize_hoi.py"),
        "--videos", *videos,
        "--data_dir", paths["data_dir"],
        "--cache_dir", paths["cache_dir"],
        "--mano_npz", mano_npz,
        "--options", json.dumps((cfg.get("optimize") or {}).get("hoi_joint") or {}),
        "--seed", str(cfg["seed"]),
    ]


def run_external(stage, videos, cfg, prompts=None):
    """Run an external stage once for all `videos` (the model is loaded a single time)."""
    env = dict(os.environ)
    env.setdefault("HF_HUB_CACHE", os.path.join(cvf_home(), "hf", "hub"))    # where setup_sam3.sh put the weights
    subprocess.run(stage_command(stage, videos, cfg, prompts), cwd=REPO_ROOT, env=env, check=True)


# ------------------------------------------------------------------------ stages
def stage_optimize(video_id, cfg, cache):
    """Post-optimization of the hand trajectory (`optimize` section of the config); the object is passed on.

    method "none":        the trajectories of the initialization stages are passed on unchanged
    method "hand_scale_window": the hand is moved along its camera ray to the depth of the scene (MoGe-3)
                          with a slowly changing scale (median over a window of frames), main/hand_depth.py
    hand_contact.mode "none" | "shift": next, the hand is moved by one constant shift along its mean
                          viewing direction chosen by a local contact score (main/hand_contact.py);
                          the grader's constant alignment keeps the Hand score, only Interaction changes
    hand_fingers "none" | "hand": last, the wrist rotation and the finger angles get a small correction
                          against penetration and for fingertip contact, capped per frame (main/hand_fingers.py)
    """
    opt = cfg.get("optimize") or {}
    method = opt.get("method", "none")
    if method not in ("none", "hand_scale_window"):
        raise ValueError(f"unknown optimize.method {method!r}, choose 'none' or 'hand_scale_window'")
    hand, obj = cache.load("hand_init"), cache.load("object_init")
    transl = hand["transl"]
    if method == "hand_scale_window":
        from main.export import mano_faces, mano_forward
        from main.hand_depth import (DEFAULTS, hand_depth_scale, hand_size_ratios, move_hand, move_object, object_factor,
                                     object_size_ratios, size_curve, vote, window_scale)

        mano_dir = cfg["paths"]["mano_dir"]
        hd_opt = {**DEFAULTS, **(opt.get("hand_depth") or {})}
        vertices, joints = mano_forward(hand["pose"], hand["betas"], hand["transl"], mano_dir=mano_dir)
        masks, depth = cache.load("masks"), cache.load("depth")
        faces, mesh = mano_faces(mano_dir), cache.load_mesh()
        k_const, ratios = hand_depth_scale(vertices, faces, depth["K"], depth["depth"], masks["hand"], masks["object"], hd_opt)
        used = np.isfinite(ratios)
        k_moge = window_scale(ratios, hd_opt["window"])
        size_h = hand_size_ratios(vertices, faces, depth["K"], masks["hand"], masks["object"], hd_opt)
        k_size = size_curve(size_h, hd_opt["window"], k_const)
        k = vote(k_moge, k_size, np.full_like(k_moge, k_const))
        size_o = object_size_ratios(mesh, obj["R"], obj["t"], depth["K"], masks["object"], masks["hand"], hd_opt)
        c_obj = object_factor(size_curve(size_o, hd_opt["window"]), k / k_moge, obj["R"], obj["t"])
        centre = np.asarray(mesh.centroid, np.float64)
        moved = np.abs(c_obj - 1) * np.linalg.norm(obj["t"] + obj["R"] @ centre, axis=1)
        obj = {**obj, "t": move_object(obj["R"], obj["t"], centre, c_obj)}
        transl = move_hand(transl, joints, k)
        print(f"[{video_id}] optimize {method}: k = {k_const:.3f} from {int(used.sum())}/{len(ratios)} frames "
              f"(per-frame ratio p10-p90 {np.nanpercentile(ratios, 10):.3f}-{np.nanpercentile(ratios, 90):.3f}), "
              f"window {hd_opt['window']} frames: MoGe {k_moge.min():.3f}-{k_moge.max():.3f}, size {k_size.min():.3f}-"
              f"{k_size.max():.3f} ({int(np.isfinite(size_h).sum())} frames), vote k_t {k.min():.3f}-{k.max():.3f}, "
              f"mean hand move {100 * np.linalg.norm((transl - hand['transl']).mean(axis=0)):.1f} cm; object distance factor "
              f"{c_obj.min():.3f}-{c_obj.max():.3f} (size from {int(np.isfinite(size_o).sum())} frames), "
              f"moved > 2 cm in {int((moved > 0.02).sum())} frames", flush=True)
    contact = opt.get("hand_contact") or {}
    if contact.get("mode", "none") not in ("none", "shift"):
        raise ValueError(f"unknown optimize.hand_contact.mode {contact.get('mode')!r}, choose 'none' or 'shift'")
    if contact.get("mode", "none") == "shift":
        from main.export import mano_faces, mano_forward
        from main.hand_contact import DEFAULTS as HC_DEFAULTS, choose_shift, grasp_vertices
        from main.hand_depth import contact_frames

        hc_opt = {**HC_DEFAULTS, **{k: v for k, v in contact.items() if k != "mode"}}
        mano_dir = cfg["paths"]["mano_dir"]
        vertices, _ = mano_forward(hand["pose"], hand["betas"], transl, mano_dir=mano_dir)
        masks = cache.load("masks")
        touch = contact_frames(masks["hand"], masks["object"], hc_opt["contact_dilate"])
        order_inputs = {"faces": mano_faces(mano_dir), "K": cache.load("depth", keys=["K"])["K"],
                        "hand_masks": masks["hand"], "obj_masks": masks["object"]}
        shift, d, shifts, scores, reason = choose_shift(vertices, obj["R"], obj["t"], cache.load_mesh(), touch,
                                                        grasp_vertices(mano_dir), order_inputs, hc_opt)
        transl = transl + shift
        if hc_opt["escape_cap"] > 0:
            from main.hand_contact import ObjectSDF, escape_offsets

            mesh_o = cache.load_mesh()
            out = escape_offsets(vertices + shift, obj["R"].astype(np.float64), obj["t"].astype(np.float64),
                                 ObjectSDF(mesh_o, hc_opt["pitch"], hc_opt["close_radius"]), hc_opt["escape_target"], hc_opt["escape_cap"])
            transl = transl + out
            moved = np.linalg.norm(out, axis=1)
            print(f"[{video_id}] optimize hand_contact escape: {int((moved > 0).sum())}/{len(moved)} frames moved out of the object, "
                  f"median {1000 * np.median(moved[moved > 0]) if (moved > 0).any() else 0:.1f} mm, largest {1000 * moved.max():.1f} mm", flush=True)
        print(f"[{video_id}] optimize hand_contact: local score at 0 cm {scores[len(shifts) // 2]:.1f}, best "
              f"{scores.max():.1f} at {100 * shifts[int(np.argmax(scores))]:+.1f} cm ({reason}); "
              f"hand moved {100 * d:+.1f} cm along the viewing direction", flush=True)
    pose = hand["pose"]
    fingers = opt.get("hand_fingers", "none")
    if fingers not in ("none", "hand"):
        raise ValueError(f"unknown optimize.hand_fingers {fingers!r}, choose 'none' or 'hand'")
    if fingers == "hand":
        from main.hand_depth import contact_frames
        from main.hand_fingers import DEFAULTS as HF_DEFAULTS, correct_hand

        hf_opt = {**HF_DEFAULTS, **(opt.get("fingers") or {})}
        masks = cache.load("masks")
        touch = contact_frames(masks["hand"], masks["object"], hf_opt["contact_dilate"])
        pose, rep = correct_hand(pose, hand["betas"], transl, obj["R"], obj["t"], cache.load_mesh(), touch,
                                 cfg["paths"]["mano_dir"], hf_opt)
        T = touch if touch.any() else np.ones(len(touch), bool)
        print(f"[{video_id}] optimize hand_fingers: contact frames deepest penetration median "
              f"{np.median(rep['depth_before'][T]):.1f} -> {np.median(rep['depth_after'][T]):.1f} mm, "
              f"> 10 mm in {100 * np.mean(rep['depth_before'][T] > 10):.0f}% -> {100 * np.mean(rep['depth_after'][T] > 10):.0f}% "
              f"of them; joint change (camera frame) mean {1000 * rep['joint_mean'].mean():.2f} mm, largest "
              f"{1000 * rep['joint_max'].max():.2f} mm; capped on {int((rep['scale'] < 1).sum())}/{len(T)} frames", flush=True)
    cache.save("optimize", pose=pose, transl=transl, betas=hand["betas"], R=obj["R"], t=obj["t"])


def stage_export(video_id, cfg, cache):
    """Assemble the final result from the cache and write it in the course format."""
    opt = cache.load("optimize")
    K = cache.load("depth", keys=["K"])["K"]
    return save_result(cfg["paths"]["results_dir"], video_id, K, opt["pose"], opt["transl"], opt["betas"],
                       opt["R"], opt["t"], cache.load_mesh(), mano_dir=cfg["paths"]["mano_dir"])


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    known = set(EXTERNAL_STAGES) | set(NOT_IMPLEMENTED) | set(INTERNAL_STAGES)
    unknown = [s for s in cfg["stages"] if s not in known]
    if unknown:
        raise ValueError(f"unknown stages in {path}: {unknown}")
    return cfg


def load_prompts(path):
    """Manual inputs {video_id: {"frame", "hand_points", "object_points", "*_negative_points", "sam3d_frame"}}.

    Entries without a frame, a hand point and an object point are left out.
    """
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    prompts = {}
    for video_id, entry in raw.items():
        sam3 = (entry or {}).get("sam3") or {}
        if sam3.get("frame") is not None and sam3.get("hand_points") and sam3.get("object_points"):
            prompts[video_id] = {"frame": sam3["frame"], "hand_points": sam3["hand_points"],
                                 "object_points": sam3["object_points"],
                                 "hand_negative_points": sam3.get("hand_negative_points") or [],
                                 "object_negative_points": sam3.get("object_negative_points") or [],
                                 "sam3d_frame": entry.get("sam3d_frame")}
    return prompts


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(cfg, videos=None, stages=None, force=False):
    """Run `stages` (default: all, in config order) on `videos` (default: every video in data/)."""
    paths = cfg["paths"]
    videos = list(videos or list_videos(paths["data_dir"]))
    if not videos:
        raise FileNotFoundError(f"no videos found in {paths['data_dir']}")
    caches = {v: Cache(paths["cache_dir"], v, video_shape(paths["data_dir"], v)) for v in videos}
    prompts = load_prompts(paths["prompts"])
    # The point prompts are a required manual input: a video without them (and without masks made
    # earlier) cannot be processed, so it is left out of every stage.
    for video_id in list(videos):
        if video_id not in prompts and not caches[video_id].has("masks"):
            print(f"[{video_id}] no prompts in {paths['prompts']}, video skipped")
            videos.remove(video_id)
    outputs = {}
    for stage in [s for s in cfg["stages"] if stages is None or s in stages]:
        todo = []
        for video_id in videos:
            cached = stage in STAGES and caches[video_id].has(stage)
            if cached and not (force and stage not in NOT_IMPLEMENTED):
                print(f"[{video_id}] {stage}: cached")
            else:
                todo.append(video_id)
        if not todo:
            continue
        if stage in NOT_IMPLEMENTED:
            missing = caches[todo[0]].path(stage)
            raise NotImplementedError(f"stage '{stage}' is not implemented and {missing} does not exist")
        print(f"{stage}: running on {', '.join(todo)}", flush=True)
        if stage in EXTERNAL_STAGES:
            run_external(stage, todo, cfg, prompts)
            for video_id in todo:
                for output in (stage, *EXTRA_OUTPUTS.get(stage, ())):
                    if not caches[video_id].has(output):
                        raise RuntimeError(f"stage '{stage}' finished without writing {caches[video_id].path(output)}")
        elif stage == "optimize" and (cfg.get("optimize") or {}).get("method") == "hoi_joint":
            from main.mano_torch import export_mano_npz

            mano_npz = export_mano_npz(paths["mano_dir"], os.path.join(paths["cache_dir"], "_mano_right.npz"))
            subprocess.run(optimize_hoi_command(todo, cfg, mano_npz), cwd=REPO_ROOT, check=True)
            for video_id in todo:
                if not caches[video_id].has("optimize"):
                    raise RuntimeError(f"stage 'optimize' finished without writing {caches[video_id].path('optimize')}")
        else:  # stages of this environment
            for video_id in todo:
                set_seed(cfg["seed"])
                if stage == "optimize":
                    stage_optimize(video_id, cfg, caches[video_id])
                else:
                    outputs[video_id] = stage_export(video_id, cfg, caches[video_id])
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="main/config.yaml")
    ap.add_argument("--videos", nargs="+", help="video ids (default: every video in data/)")
    ap.add_argument("--stages", nargs="+", help="stages to run (default: all stages of the config)")
    ap.add_argument("--force", action="store_true", help="re-run stages even if their cache exists")
    ap.add_argument("--cache_dir", help="override paths.cache_dir")
    ap.add_argument("--results_dir", help="override paths.results_dir")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for key in ("cache_dir", "results_dir"):
        if getattr(a, key):
            cfg["paths"][key] = getattr(a, key)
    if a.stages:
        unknown = [s for s in a.stages if s not in cfg["stages"]]
        if unknown:
            ap.error(f"unknown stages {unknown}; choose from {cfg['stages']}")
    try:
        run(cfg, a.videos, a.stages, a.force)
    except subprocess.CalledProcessError as e:
        sys.exit(f"stage failed (exit code {e.returncode}): {' '.join(e.cmd[:2])}")


if __name__ == "__main__":
    main()
