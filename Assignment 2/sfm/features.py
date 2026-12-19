"""Feature detection (OpenCV SIFT), matching and two-view geometric verification."""
import time
from pathlib import Path

import cv2
import numpy as np

from .config import IMAGE_EXTENSIONS


def list_images(image_dir):
    paths = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if len(paths) < 2:
        raise ValueError(f"Need at least 2 images in {image_dir}, found {len(paths)}")
    return paths


def detect_features(paths, max_features):
    """Keypoints (N,2), SIFT descriptors and RGB colors for each image."""
    sift = cv2.SIFT_create(nfeatures=max_features)
    feats = []
    for i, path in enumerate(paths):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read image {path}")
        kps, desc = sift.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None)
        uv = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
        h, w = bgr.shape[:2]
        px = np.clip(np.round(uv).astype(int), 0, [w - 1, h - 1])
        colors = bgr[px[:, 1], px[:, 0], ::-1].copy()
        desc = np.zeros((0, 128), np.float32) if desc is None else desc.astype(np.float32)
        feats.append({"uv": uv, "desc": desc, "colors": colors, "size": (w, h)})
        print(f"  [{i + 1:3d}/{len(paths)}] {path.name}: {len(uv)} keypoints")
    return feats


def candidate_pairs(n, matching="sequential", window=10, loop_stride=5):
    """Image pairs to match: neighbors in time, plus all pairs of sparse keyframes for loop closure."""
    if matching == "exhaustive":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = {(i, j) for i in range(n) for j in range(i + 1, min(n, i + window + 1))}
    if loop_stride > 0:
        keys = range(0, n, loop_stride)
        pairs |= {(i, j) for i in keys for j in keys if i < j}
    return sorted(pairs)


def match_descriptors(desc1, desc2, ratio):
    """Brute-force (exact) kNN matching with Lowe's ratio test; returns (M,2) index pairs."""
    if len(desc1) < 2 or len(desc2) < 2:
        return np.zeros((0, 2), np.int32)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc1, desc2, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, n in (p for p in knn if len(p) == 2)
            if m.distance < ratio * n.distance]
    good = np.array(good, np.int32).reshape(-1, 2)
    # Keep one-to-one matches: drop train indices claimed by several queries.
    _, first, counts = np.unique(good[:, 1], return_index=True, return_counts=True)
    return good[np.sort(first[counts == 1])]


def verify_pair(uv1, uv2, matches, ransac_px):
    """Fundamental-matrix RANSAC; returns inlier matches (independent of intrinsics)."""
    if len(matches) < 8:
        return matches[:0]
    F, mask = cv2.findFundamentalMat(uv1[matches[:, 0]], uv2[matches[:, 1]],
                                     cv2.FM_RANSAC, ransac_px, 0.999, 5000)
    if F is None or mask is None:
        return matches[:0]
    return matches[mask.ravel().astype(bool)]


def match_all(feats, pairs, cfg):
    """Verified matches {(i, j): (M,2)} for pairs with at least cfg.min_inliers inliers."""
    matches = {}
    t0 = time.time()
    for k, (i, j) in enumerate(pairs):
        raw = match_descriptors(feats[i]["desc"], feats[j]["desc"], cfg.ratio_test)
        inl = verify_pair(feats[i]["uv"], feats[j]["uv"], raw, cfg.f_ransac_px)
        if len(inl) >= cfg.min_inliers:
            matches[(i, j)] = inl
        if (k + 1) % 50 == 0 or k + 1 == len(pairs):
            print(f"  matched {k + 1}/{len(pairs)} pairs, {len(matches)} verified "
                  f"({time.time() - t0:.0f}s)")
    return matches


# ----------------------------------------------------------------- cache

def save_cache(path, names, feats, matches):
    data = {"names": np.array(names)}
    for i, f in enumerate(feats):
        data[f"uv_{i}"] = f["uv"]
        data[f"colors_{i}"] = f["colors"]
        data[f"size_{i}"] = np.array(f["size"])
    for (i, j), m in matches.items():
        data[f"m_{i}_{j}"] = m
    np.savez_compressed(path, **data)


def load_cache(path, names):
    """Features (without descriptors) and matches, or None if the image list changed."""
    path = Path(path)
    if not path.exists():
        return None
    data = np.load(path)
    if list(data["names"]) != list(names):
        return None
    feats = [{"uv": data[f"uv_{i}"], "colors": data[f"colors_{i}"], "size": tuple(data[f"size_{i}"])}
             for i in range(len(names))]
    matches = {}
    for key in data.files:
        if key.startswith("m_"):
            _, i, j = key.split("_")
            matches[(int(i), int(j))] = data[key]
    return feats, matches
