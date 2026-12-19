# Incremental Structure from Motion

Place one video in `data/` (for example, `video.mp4` from the provided `Examples/bike/`), then run
from this directory with Python 3.11:

```bash
python -m pip install -r requirements.txt
python extract_frames.py data/video.mp4 --out outputs/images --fps 6
python run_sfm.py --images outputs/images --out outputs/ours
```

Results and visualizations are saved to `outputs/ours/`: `figures/reconstruction.png`, the point
cloud `points.ply` and a COLMAP text model in `sparse/`. The focal length is estimated
automatically; add `--focal <pixels>` to `run_sfm.py` if it is known.

To compare with COLMAP (requires `colmap` on `PATH`, tested with 4.2.1):

```bash
bash run_colmap.sh outputs/images outputs/colmap
python compare_colmap.py --ours outputs/ours/sparse --colmap outputs/colmap/sparse_txt --out outputs/comparison
```

Metrics and comparison plots are saved to `outputs/comparison/`.
