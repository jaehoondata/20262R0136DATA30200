"""Extract frames from a video for SfM (the same folder is the COLMAP input).

    python extract_frames.py data/room.mp4 --out outputs/room/images --fps 3
    python extract_frames.py data/room.mp4 --out outputs/room/images --step 10 --max_dim 1600

Within each sampling window the sharpest frame (variance of Laplacian) is kept,
which avoids motion-blurred frames from a hand-held camera.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def sharpness(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def resize_max(bgr, max_dim):
    h, w = bgr.shape[:2]
    s = max_dim / max(h, w) if max_dim else 1.0
    if s >= 1.0:
        return bgr
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def extract(video, out_dir, step=None, fps=None, max_dim=None, start=0.0, end=None,
            pick_sharpest=True, ext="png", max_frames=None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video {video}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if step is None:
        step = max(1, round(video_fps / fps)) if fps else 1
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"*.{ext}"):
        old.unlink()

    rows, window = [], []
    k = -1

    def flush():
        if not window:
            return
        best = max(window, key=lambda w: w[2]) if pick_sharpest else window[0]
        idx, img, score = best
        name = f"{len(rows):05d}.{ext}"
        cv2.imwrite(str(out_dir / name), img)
        rows.append({"name": name, "frame": idx, "time_s": round(idx / video_fps, 3),
                     "sharpness": round(score, 1), "width": img.shape[1], "height": img.shape[0]})
        window.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k += 1
        t = k / video_fps
        if t < start:
            continue
        if end is not None and t > end:
            break
        window.append((k, resize_max(frame, max_dim), sharpness(frame) if pick_sharpest and step > 1 else 0.0))
        if len(window) == step:
            flush()
            if max_frames and len(rows) >= max_frames:
                break
    flush()
    cap.release()

    with open(out_dir.parent / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    s = np.array([r["sharpness"] for r in rows])
    print(f"{video}: {n_total} frames @ {video_fps:.2f} fps, step {step} -> {len(rows)} images "
          f"({rows[0]['width']}x{rows[0]['height']}) in {out_dir}")
    if step > 1:
        print(f"  sharpness of kept frames: min {s.min():.0f}, median {np.median(s):.0f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True, help="output image folder")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--step", type=int, help="keep one frame per STEP video frames")
    g.add_argument("--fps", type=float, help="target frames per second (default: every frame)")
    ap.add_argument("--max_dim", type=int, default=None, help="resize so the longer side is at most this")
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--end", type=float, default=None, help="end time (s)")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--no_sharpest", action="store_true", help="take the first frame of each window")
    ap.add_argument("--ext", default="png", choices=["png", "jpg"])
    a = ap.parse_args()
    extract(a.video, a.out, a.step, a.fps, a.max_dim, a.start, a.end, not a.no_sharpest, a.ext, a.max_frames)


if __name__ == "__main__":
    main()
