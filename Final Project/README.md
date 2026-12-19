# Final Project: 3D Hand–Object Interaction Reconstruction from Monocular RGB Video

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Seed 0](https://img.shields.io/badge/Seed-0-green.svg)](main/config.yaml)
[![Overall Score](https://img.shields.io/badge/Overall%20Score-85.6-orange.svg)](#results)
[![MANO](https://img.shields.io/badge/MANO-Required%20(Not%20Included)-lightgrey.svg)](#2-mano-and-input-data)

Given a single monocular RGB video from a fixed camera, reconstruct the **MANO right-hand trajectory**, the **metric 3D object mesh**, and the **per-frame 6-DoF object pose trajectory** using a single unified configuration across all six graded videos.

---

## Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Results](#results)
- [Setup](#setup)
- [Reproducing the Final Submission](#reproducing-the-final-submission)
- [Method Details](#method-details)
- [Reproducibility & Compliance](#reproducibility--compliance)
- [Repository Structure](#repository-structure)

---

## Pipeline Overview

Our pipeline combines feedforward perception models with drift-stabilized hand initialization, occlusion-aware object tracking with local backtracking, differentiable HOI refinement, and contact-aware object placement:

```text
Monocular RGB Video (data/<video_id>/frames/%06d.jpg) + Prompts (main/prompts.yaml)
  │
  ├─► Stage 1: Segmentation (`masks`)
  │     SAM 3 — per-frame hand and object masks from single-frame point prompts
  │
  ├─► Stage 2: Metric Depth & Intrinsics (`depth`)
  │     MoGe-3 (`refine_steps = 0`) — metric depth maps + fixed per-video camera intrinsics
  │
  ├─► Stage 3: Hand Trajectory Initialization (`hand_init`)
  │     HaPTIC — 8-frame windows with 6-frame overlap, triangular SO(3) blending,
  │     and Huber-screened least-squares depth anchoring
  │
  ├─► Stage 4: Metric 3D Object Reconstruction (`object_mesh`)
  │     Real-ESRGAN ×4 upscale → SAM 3D Objects (with MoGe-3 metric pointmap)
  │     → watertight mesh cleanup & volume check (`main/mesh_clean.py`)
  │     → thin bottom table-plane cut (≤ 25% vertices); uncut mesh kept for tracking
  │
  ├─► Stage 5: 6-DoF Object Pose Tracking (`object_init`)
  │     FoundationPose on uncut mesh — hand-unoccluded silhouette & depth scoring,
  │     2 cm / IoU < 0.5 re-registration within 40° of last fit, and 30-frame local backtracking
  │
  ├─► Stage 6: HOI Post-Optimization (`optimize`)
  │     Phase 1: Differentiable per-frame hand depth scale (`nvdiffrast`, depth vote) + table-plane palm pull
  │     Phase 3: Trust-gated bounded hand pose refinement (translation, SO(3) wrist, finger angles)
  │     Object Placement: Dynamic-programming translation refinement + contact gathering (`main/object_place.py`)
  │
  └─► Stage 7: Course-Format Export (`export`)
        ├─► results/<video_id>.json  (MANO hand trajectory, 6-DoF object poses, camera intrinsics)
        └─► results/<video_id>.glb   (closed, cleaned metric object mesh, ≤ 10,000 faces)
```

---

## Results

All six graded clips are run end-to-end from an empty cache with a single shared configuration ([`main/config.yaml`](main/config.yaml), `seed: 0`), improving the Overall score from **57.2** (initial baseline) to **85.6** (final submission, RTX 4090).

### Quantitative Scores

| Video | Weight | Frames | Score | Object | Hand | Interaction | Mesh View |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_01` | 0.10 | 131 | **94.8** | 100.0 | 87.0 | 100.0 | [MP4](mesh_views/easy_01.mp4) |
| `easy_02` | 0.10 | 451 | **88.9** | 86.0 | 90.0 | 92.2 | [MP4](mesh_views/easy_02.mp4) |
| `normal_01` | 0.15 | 321 | **87.1** | 82.2 | 94.4 | 82.2 | [MP4](mesh_views/normal_01.mp4) |
| `normal_02` | 0.15 | 331 | **87.9** | 94.6 | 76.7 | 96.7 | [MP4](mesh_views/normal_02.mp4) |
| `hard_01` | 0.25 | 601 | **83.0** | 85.2 | 83.9 | 76.9 | [MP4](mesh_views/hard_01.mp4) |
| `hard_02` | 0.25 | 481 | **81.0** | 61.3 | 97.9 | 86.5 | [MP4](mesh_views/hard_02.mp4) |
| **Overall** | **1.00** | — | **85.6** | **81.8** | **88.8** | **86.9** | — |

### 3-View Mesh Reconstruction Previews

Each visualization shows three synchronized 3D mesh views from left to right: **Camera View | Side View | Top View** (reconstructed MANO hand in cyan, object mesh in green; input RGB frames are excluded). Click any preview below to open the full-resolution 30 fps video in [`mesh_views/`](mesh_views/).

#### `easy_01` — Score `94.8` (Object `100.0` · Hand `87.0` · Interaction `100.0`)
[![easy_01 3-view mesh reconstruction](mesh_views/previews/easy_01.gif)](mesh_views/easy_01.mp4)

#### `easy_02` — Score `88.9` (Object `86.0` · Hand `90.0` · Interaction `92.2`)
[![easy_02 3-view mesh reconstruction](mesh_views/previews/easy_02.gif)](mesh_views/easy_02.mp4)

#### `normal_01` — Score `87.1` (Object `82.2` · Hand `94.4` · Interaction `82.2`)
[![normal_01 3-view mesh reconstruction](mesh_views/previews/normal_01.gif)](mesh_views/normal_01.mp4)

#### `normal_02` — Score `87.9` (Object `94.6` · Hand `76.7` · Interaction `96.7`)
[![normal_02 3-view mesh reconstruction](mesh_views/previews/normal_02.gif)](mesh_views/normal_02.mp4)

#### `hard_01` — Score `83.0` (Object `85.2` · Hand `83.9` · Interaction `76.9`)
[![hard_01 3-view mesh reconstruction](mesh_views/previews/hard_01.gif)](mesh_views/hard_01.mp4)

#### `hard_02` — Score `81.0` (Object `61.3` · Hand `97.9` · Interaction `86.5`)
[![hard_02 3-view mesh reconstruction](mesh_views/previews/hard_02.gif)](mesh_views/hard_02.mp4)

---

## Setup

### 1. Environments & Model Weights

Requires **Linux with an NVIDIA GPU**, `git`, and `curl` (no root required). SAM 3D Objects asks for 32 GB VRAM; the submitted results were produced on a 24 GB **NVIDIA RTX 4090** (driver `535.247.01`, CUDA 12.2).

Each model runs in an isolated conda environment under `$CVF_HOME/envs` (default `~/cvfinal/envs`, or `/workspace/cvfinal/envs` when `/workspace` exists). Before running, request Hugging Face access for the two gated repositories (`facebook/sam3` and `facebook/sam-3d-objects`) and authenticate via `hf auth login` or `HF_TOKEN`.

Run all setup commands from `Final Project/`:

```bash
bash main/setup/check_server.sh           # optional: prints GPU, disk, and tools
bash main/setup/setup_main.sh             # pipeline env (main/requirements.txt) + MANO check
bash main/setup/setup_sam3.sh             # SAM 3            (HF: facebook/sam3)
bash main/setup/setup_moge.sh             # MoGe-3           (HF: Ruicheng/moge-3-vitl)
bash main/setup/setup_haptic.sh           # HaPTIC / ViTPose (release archive)
bash main/setup/setup_sam3d.sh            # SAM 3D Objects   (HF: facebook/sam-3d-objects) + Real-ESRGAN x4plus
bash main/setup/setup_foundationpose.sh   # FoundationPose   (refiner + scorer + warp-lang==1.10.1)
```

Each script clones its model repository into `submodules/` at the exact pinned commit in [`main/setup/common.sh`](main/setup/common.sh), downloads weights into `checkpoints/`, and verifies model loading:

| Path | Repository | Pinned Commit |
| :--- | :--- | :---: |
| `submodules/sam3` | `facebookresearch/sam3` | `f92a5ef` |
| `submodules/MoGe` | `microsoft/MoGe` | `74fbce0` |
| `submodules/haptic` | `JudyYe/haptic` | `f9362c1` |
| `submodules/ViTPose` | `ViTAE-Transformer/ViTPose` | `d521645` |
| `submodules/sam-3d-objects` | `facebookresearch/sam-3d-objects` | `f91db41` |
| `submodules/FoundationPose` | `NVlabs/FoundationPose` | `a1b694b` |

> **Driver / Build Notes:** `setup_foundationpose.sh` pins `warp-lang==1.10.1` for compatibility with CUDA 12.x drivers. If `/usr/local/cuda` is older than CUDA 12 (e.g., CUDA 11.8) when building `detectron2` for HaPTIC, install a local `cuda-toolkit` 12.1 via conda and pass `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST` to `setup_haptic.sh` (see [`main/README.md`](main/README.md) for exact commands).

### 2. MANO and Input Data

1. Register at [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de), download **Models & Code**, and place `MANO_RIGHT.pkl` in `mano_models/` (never committed due to license restrictions).
2. Obtain the course input videos separately (not included in this repository) and extract frames at 30 fps:

```text
Final Project/
├── mano_models/MANO_RIGHT.pkl
└── data/<video_id>/frames/000000.jpg, 000001.jpg, ...
```

---

## Reproducing the Final Submission

Run the full seven-stage pipeline from `Final Project/` using the `main` conda environment:

```bash
~/cvfinal/envs/main/bin/python -m main.run --cache_dir data/_cache_new --results_dir results
```

- **Runtime:** ~33 minutes for all six graded videos from an empty cache on 1× RTX 4090 (~10 minutes for `optimize` + `export` alone); ~65 minutes on an earlier NVIDIA A10G run.
- **Caching & Flags:** Existing stage outputs in `--cache_dir` are skipped automatically; use a fresh cache directory or pass `--force` to recompute. Subset flags: `--videos easy_01 hard_02`, `--stages optimize export`, `--config FILE`.

### Step-by-Step Pipeline (`main/run.py`)

| Stage | Model / Method | Environment | Implementation | Cache / Output |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `masks` — SAM 3 | `sam3` | `main/stages/masks.py` | Hand and object segmentation masks |
| 2 | `depth` — MoGe-3 | `moge` | `main/stages/depth.py` | Metric depth maps + fixed camera intrinsics |
| 3 | `hand_init` — HaPTIC | `haptic` | `main/stages/hand_init.py` | Blended MANO pose, shape, translation |
| 4 | `object_mesh` — Real-ESRGAN + SAM 3D Objects | `sam3d` | `main/stages/object_mesh.py`<br>`main/upscale.py`, `main/mesh_clean.py` | Metric object mesh (`object_mesh_track.glb` uncut + trimmed watertight mesh) |
| 5 | `object_init` — FoundationPose | `foundationpose` | `main/stages/object_init.py` | Per-frame 6-DoF object poses (re-registration + backtracking) |
| 6 | `optimize` — Differentiable HOI (`hoi_joint`) | `foundationpose` | `main/stages/optimize_hoi.py`<br>`main/mano_torch.py`, `main/hand_depth.py`, `main/object_place.py` | Refined hand trajectory + contact-aware object placement |
| 7 | `export` — Course format exporter | `main` | `main/export.py` | `results/<video_id>.json` + `results/<video_id>.glb` |

---

## Method Details

### 1. Object Geometry & Table-Plane Trimming (`main/upscale.py`, `main/mesh_clean.py`)
- Because target objects occupy only 30–70 px in the input frames, the reference frame is enlarged **4× with Real-ESRGAN** before SAM 3D Objects runs with the MoGe-3 metric pointmap.
- `main/mesh_clean.py` enforces watertightness (`≤ 9,000` faces, 1 mm voxel sealing with 20 mm spherical-closing fallback) and rejects hollow shells (`solid_volume_ratio < 0.5`).
- A support plane is fitted to surrounding table depth on the reference frame; any bottom artifact containing `≤ 25%` of mesh vertices is trimmed and capped. Tracking still uses the uncut mesh (`object_mesh_track.glb`) to avoid destabilizing FoundationPose, while refinement and export use the trimmed mesh.

### 2. Drift-Stabilized Hand Initialization (`main/stages/hand_init.py`)
- Standard 1-frame-overlap HaPTIC accumulates depth drift across long sequences (`hard_01`, 601 frames).
- We blend 8-frame windows with **6-frame overlap** using triangular weights (projecting rotations onto SO(3)) and fuse per-frame depth increments with weak-perspective depth via a Huber-screened least-squares objective (`weight = 5e-4`, `3 cm` Huber threshold, `0.25×` on contact frames), improving `hard_01` Hand from **72.7 → 83.9**.

### 3. Occlusion-Aware Object Tracking & Local Backtracking (`main/stages/object_init.py`)
- Candidate poses are scored on hand-unoccluded silhouettes and metric depth. Re-registration triggers on visible frames when silhouette IoU `< 0.5` or median depth error `> 2 cm`, preferring fitting hypotheses within `40°` of the last fitting pose.
- Whenever a re-registration shifts orientation by `≥ 15°`, local backtracking sweeps up to **30 prior frames** (stopping within `5°`) and replaces earlier poses whenever a fitting hypothesis improves the score (`hard_02` Object **58.8 → 61.3**).

### 4. Differentiable HOI Refinement & Contact-Aware Object Placement (`main/stages/optimize_hoi.py`, `main/object_place.py`)
- **Phase 1 (Hand Depth & Table Pull):** Optimizes per-frame hand depth scale along camera rays and a constant offset (`nvdiffrast` + MANO + object SDF) bounded within `±3.2%` of the median of three depth-scale estimators (margin set to `0` when `> 25%` of contact frames place MoGe hand depth `> 4 cm` behind the object). Palms lying `> 10 mm` behind both frame-scaled and video-median table planes are then pulled forward (`≤ 3 mm/frame`, lifting `easy_01` Hand **80.9 → 87.0**).
- **Phase 3 (Trust-Gated Hand Articulation):** Optimizes bounded corrections to hand translation (`5 mm`), SO(3) wrist rotation (`0.08 rad`), and finger angles (`0.28 rad`) under silhouette, trust-gated occlusion/penetration/contact (`40 mm` range), 2D keypoint (`> 2.5 px`), Procrustes joint-change (`> 4 mm`), and smoothness losses.
- **Contact-Aware Object Placement (`main/object_place.py`):** Holding hand poses and object rotations fixed, refines object translations via dynamic programming on a `5 mm` grid (`10 mm` trusted / `40 mm` untrusted cap, `≤ 10 mm` penetration, `≤ 10 mm` inter-frame jump, two-fingertip palm-near objective), followed by a `≤ 30 mm` contact-gathering pass maximizing hand regions (five fingertips + palm) within `10 mm` of the surface.

---

## Reproducibility & Compliance

- **Single Configuration & Allowed Manual Inputs:** All per-video manual inputs are strictly confined to [`main/prompts.yaml`](main/prompts.yaml) (SAM 3 point prompts and the SAM 3D reference frame). All hyperparameters in [`main/config.yaml`](main/config.yaml) are identical across every video.
- **Run-to-Run Repeatability:** `masks`, `depth`, and `hand_init` are byte-identical across repeated runs (`depth.refine_steps: 0` + [`main/determinism.py`](main/determinism.py)). SAM 3D Objects and GPU differentiable rendering introduce small run-to-run variation (detailed repeatability benchmarks are documented in [`main/README.md`](main/README.md)).
- **Third-Party Licenses:** [`main/upscale.py`](main/upscale.py) includes a modified RRDBNet from BasicSR (Apache-2.0) and loads Real-ESRGAN x4plus weights (BSD-3-Clause); full notices and license texts are in [`main/THIRD_PARTY_LICENSES.txt`](main/THIRD_PARTY_LICENSES.txt). `MANO_RIGHT.pkl` is excluded from this repository in accordance with the MANO license.

---

## Repository Structure

```text
Final Project/
├── README.md                          # Project overview, results, previews, and method summary
├── data/
│   └── .gitkeep                       # Place extracted input frames in data/<video_id>/frames/
├── mano_models/
│   └── .gitkeep                       # Place MANO_RIGHT.pkl here (not redistributed)
├── mesh_views/
│   ├── {easy,normal,hard}_{01,02}.mp4 # Full 30 fps 3-view mesh videos (camera/side/top, 1440×480)
│   └── previews/
│       └── *.gif                      # 6 fps inline README previews generated from mesh_views/*.mp4
└── main/                              # Self-contained submission pipeline
    ├── README.md                      # Detailed setup & reproducibility notes
    ├── THIRD_PARTY_LICENSES.txt       # BasicSR / Real-ESRGAN copyright & license texts
    ├── config.yaml                    # Single shared configuration across all videos
    ├── prompts.yaml                   # Per-video SAM 3 point prompts & SAM 3D reference frames
    ├── requirements.txt               # Main environment dependencies
    ├── run.py                         # Pipeline orchestrator (`python -m main.run`)
    ├── cache.py, determinism.py, export.py
    ├── mano_torch.py, mesh_clean.py, object_place.py, upscale.py
    ├── hand_depth.py, hand_contact.py, hand_fingers.py
    ├── stages/                        # Stage implementations (masks, depth, hand_init, object_mesh, object_init, optimize_hoi)
    └── setup/                         # Reproducible conda env & model setup scripts + sam3d_lock.txt
```
