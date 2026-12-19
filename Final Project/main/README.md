# main/

Hand-object reconstruction from one RGB video. For every video in `data/` the pipeline writes
`results/<video_id>.json` (MANO hand trajectory, object pose trajectory, intrinsics) and
`results/<video_id>.glb` (object mesh) in the course format.

`main/` is self-contained: the pipeline code, its single configuration, the manual inputs and the
setup scripts (`main/setup/`). Unzip it into a folder next to the data:

```
<root>/
├── main/                      this folder
├── data/<video_id>/frames/    the input videos
└── mano_models/MANO_RIGHT.pkl
```

The setup scripts add `<root>/submodules/` (model code) and `<root>/checkpoints/` (weights). All
commands below are run from `<root>`.

## 1. Setup

Linux with an NVIDIA GPU, `git` and `curl`. No root is needed. SAM 3D Objects asks for 32 GB of GPU
memory; the submitted results were made on 24 GB (NVIDIA RTX 4090, driver 535.247.01 = CUDA 12.2).

Every model runs in its own conda environment under `$CVF_HOME/envs` (default `~/cvfinal/envs`;
set `CVF_HOME` to use another folder). Conda is installed into `$CVF_HOME` if the machine has none.
Two of the models are gated on Hugging Face: request access to `facebook/sam3` and
`facebook/sam-3d-objects`, then log in (`hf auth login`) or set `HF_TOKEN`.

```bash
bash main/setup/check_server.sh           # optional: prints GPU, disk and tools; changes nothing
bash main/setup/setup_main.sh             # the pipeline itself (main/requirements.txt), checks that MANO loads
bash main/setup/setup_sam3.sh             # SAM 3            weights: facebook/sam3 (Hugging Face)
bash main/setup/setup_moge.sh             # MoGe-3           weights: Ruicheng/moge-3-vitl (Hugging Face)
bash main/setup/setup_haptic.sh           # HaPTIC           weights: model archive of the HaPTIC repository
bash main/setup/setup_sam3d.sh            # SAM 3D Objects   weights: facebook/sam-3d-objects (Hugging Face)
                                          #   and Real-ESRGAN x4plus (release v0.1.0 of xinntao/Real-ESRGAN)
bash main/setup/setup_foundationpose.sh   # FoundationPose   weights: refiner and scorer of its repository
```

Each script clones its model repository into `submodules/` at the commit the results were made
with (the list is in `main/setup/common.sh`), creates the environment, downloads the weights into
`checkpoints/` and ends with a check that the model loads.

**`warp-lang` version:** FoundationPose's `requirements.txt` does not fix the version of `warp-lang`,
and the recent builds need an NVIDIA driver for CUDA 13: with an older driver `object_init` stops at
`wp.from_torch` with `IndexError: list index out of range`. `setup_foundationpose.sh` therefore
installs version 1.10.1, which also runs on drivers for CUDA 12.x. The submitted results were made
with it on an RTX 4090 with driver 535 (CUDA 12.2).

**Two manual steps for HaPTIC on the machine of the submitted results:**

* `setup_haptic.sh` builds detectron2 against PyTorch 2.1.1 (cu121), so `nvcc` must be CUDA 12.x.
  That machine had only CUDA 11.8 in `/usr/local/cuda`, and the build failed. A CUDA 12.1 toolkit
  was installed with conda (no root) and given to the script:

  ```bash
  conda create -y -p "$CVF_HOME/cuda121" -c nvidia/label/cuda-12.1.1 -c conda-forge --override-channels cuda-toolkit
  CUDA_HOME="$CVF_HOME/cuda121" TORCH_CUDA_ARCH_LIST=8.9 bash main/setup/setup_haptic.sh
  ```

  (`TORCH_CUDA_ARCH_LIST` is the compute capability of the GPU: 8.9 for an RTX 4090.)
* The download of the HaPTIC model from Google Drive (`gdown`) was refused there. The same archive,
  downloaded on another computer from the same Google Drive link, was copied to
  `checkpoints/haptic/` and unpacked as the script does
  (`tar -xf haptic_model.tar.gz -C checkpoints/haptic`) before running `setup_haptic.sh`, which then
  skips the download.

| Path | Repository | Commit |
|---|---|---|
| `submodules/sam3` | facebookresearch/sam3 | `f92a5ef` |
| `submodules/MoGe` | microsoft/MoGe | `74fbce0` |
| `submodules/haptic` | JudyYe/haptic | `f9362c1` |
| `submodules/ViTPose` | ViTAE-Transformer/ViTPose | `d521645` |
| `submodules/sam-3d-objects` | facebookresearch/sam-3d-objects | `f91db41` |
| `submodules/FoundationPose` | NVlabs/FoundationPose | `a1b694b` |

## 2. Run

With the Python of the `main` environment, from `<root>`:

```bash
~/cvfinal/envs/main/bin/python -m main.run --cache_dir data/_cache_new --results_dir results
```

(`$CVF_HOME/envs/main/bin/python` if `CVF_HOME` is set.) This runs every video that has an entry
in `main/prompts.yaml` with the single configuration `main/config.yaml`, and writes 12 files for
the six graded videos. `--cache_dir` and `--results_dir` are optional (defaults `data/_cache` and
`results`).

A stage is skipped when its output file already exists in the cache folder; the cache does not
notice changed code or a changed configuration. **Give an empty cache folder, as above, so that
every stage is computed again.** Other options: `--videos easy_01 hard_02` (only these videos),
`--stages optimize export` (only these stages), `--force` (compute a stage again although its
output exists), `--config FILE`.

On the RTX 4090 above the six graded videos took about 33 minutes from an empty cache (about 10 minutes
for `optimize` + `export` alone); on an NVIDIA A10G an earlier version took about 65 minutes.

## 3. What the pipeline does

| Stage | Model | Environment | Output in the cache |
|---|---|---|---|
| `masks` | SAM 3 | `sam3` | hand and object masks |
| `depth` | MoGe-3 | `moge` | metric depth, one intrinsic matrix per video |
| `hand_init` | HaPTIC | `haptic` | MANO pose, translation, shape |
| `object_mesh` | Real-ESRGAN, SAM 3D Objects | `sam3d` | object mesh at real size, cleaned to the GLB rules (`main/mesh_clean.py`); the frame is first enlarged x4 by Real-ESRGAN (`main/upscale.py`), because the objects fill only 30–70 px. A plane is fitted to the depth around the object on the SAM 3D frame (the surface it stands on); when at most a quarter of the mesh vertices lie under it, that thin layer is cut off and the cut is closed. The mesh before the cut is kept as `object_mesh_track.glb` |
| `object_init` | FoundationPose | `foundationpose` | object pose of every frame, tracked with the mesh before the cut (same mesh frame, so the poses hold for the cut mesh); registered again when the tracked pose stops fitting (silhouette IoU below 0.5 or depth error above 2 cm), and a new registration stays within 40° of the last pose that fitted when a hypothesis there fits |
| `optimize` | ours (`hoi_joint`) | `foundationpose` | differentiable HOI refinement (`main/stages/optimize_hoi.py`, `main/mano_torch.py`, `nvdiffrast`, and `main/hand_depth.py` depth vote; in a video where the MoGe depth puts the hand more than 4 cm behind the object beside it on over a quarter of the contact frames, the hand follows the vote exactly), after Phase 1 a palm (wrist and the four finger MCP joints) that lies more than 10 mm behind the table plane, both in the frame's own depth scale and in the video's median scale, is pulled towards the camera by that depth), then object placement on the final hand (`main/object_place.py`: the object's position of single frames, at most 10 mm or 40 mm; on a contact frame with the palm on the object, two fingertips must also reach it; then, on contact frames, the move of at most 30 mm that brings the most fingertips and the palm within 10 mm of the surface) |
| `export` | ours | `main` | the result files (`main/export.py`) |

`main/run.py` runs the first five stages as `main/stages/<stage>.py` and `optimize` (when `optimize.method: hoi_joint`) in the `foundationpose` environment, then writes the outputs in `main`. `main/mesh_clean.py` attempts 1 mm voxel sealing and a 20 mm spherical-closing fallback to strip inner walls, and raises an error if the cleaned mesh still has `solid_volume_ratio < 0.5` (rejecting hollow shells). Legacy post-optimization modules (`main/hand_depth.py`, `main/hand_contact.py`, `main/hand_fingers.py`) remain available when `optimize.method: hand_scale_window`.

`main/upscale.py` holds a modified copy of the RRDBNet network of BasicSR (Apache License 2.0) and
loads the Real-ESRGAN x4plus weights (BSD 3-Clause); the copyright notices and license texts are in
`main/THIRD_PARTY_LICENSES.txt`.

## 4. Manual inputs

`main/prompts.yaml` holds the only values that differ between videos, as the project rules allow:
the SAM 3 point prompts of the target hand and object, and the frame given to SAM 3D Objects.
Everything else is in `main/config.yaml` and is the same for all videos.

## 5. How closely a run repeats

The submitted results are one run of this code from an empty cache on the RTX 4090 above (the zip's
33 files, compared by hash before the run). The checks below were made earlier on an NVIDIA A10G with
an earlier version of the code; they describe the same stages:

* **This zip, one video, all stages.** The zip was unpacked into a new folder with only `data/`,
  `mano_models/`, the model code and the weights next to it, and `easy_01` was run from an empty
  cache through all seven stages; the two result files passed the format check. Installing the six
  environments from scratch was later done on the RTX 4090 machine with the two manual steps for
  HaPTIC in section 1.
* **`masks`, `depth`, `hand_init`** gave byte-identical files in two runs of the six videos
  (`depth.refine_steps: 0` and `main/determinism.py` make the depth repeat).
* **SAM 3D Objects gives a slightly different mesh on every run**, and the object tracking and the
  post-optimization that follow differ with it. Two runs with the same frames and configuration,
  compared from the result files:

  | | between the two runs |
  |---|---|
  | enclosed volume of the mesh | within 0.1 cm³ for all six videos |
  | object rotation relative to frame 0 | median difference 0.2° to 1.8° per video |
  | frames where it differs by more than 10° | 0 for four videos; 6 of 321 for `normal_01` (frames 96–101); 40 of 481 for `hard_02` (132–162 and 280–282, up to 54°) |
  | hand joints, after removing a constant offset | median 0.2 to 1.5 mm per video, largest 6 to 21 mm |
  | constant hand shift of `hard_02` | 0 in one run, −1.5 cm in the other (its score gain is at the threshold of 3 points) |

* **`optimize` (`hoi_joint`, GPU differentiable rendering)** also shows small GPU run-to-run variation even on identical cached inputs. Two repeats on the same solid-mesh cache (default `hoi_joint` config, `p1_freeze_obj: true`) gave unchanged object poses (`0.000 mm` diff) and hand joint differences per video of median `0.02–0.08 mm`, p95 `0.21–0.66 mm`, max `2.4–4.5 mm` on five videos, and max `15.4 mm` (`0.10%` of frames `> 5 mm`) on `hard_01`. The object placement step reads the final hand, so on the frames where the hand differs the object's position can differ too (its rotation does not).

A run from an empty cache therefore gives results close to, but not identical with, the submitted
files; `hard_02` varies the most across full runs. The SAM 3D mesh also differs between machines more
than between runs on one machine (for `hard_02` about 205 cm³ on the A10G, 211 cm³ on the RTX 4090
of the submitted results and 225 cm³ on another RTX 4090), and the later stages differ with it.
