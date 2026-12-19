"""Scene state: views, 3D points with tracks, and the match graph."""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .geometry import camera_center, reprojection_errors


@dataclass
class View:
    idx: int
    name: str
    uv: np.ndarray  # (N,2) keypoint pixels
    colors: np.ndarray  # (N,3) RGB at keypoints
    p3d: np.ndarray = None  # (N,) point id per keypoint, -1 if none
    R: np.ndarray = None  # world -> camera
    t: np.ndarray = None
    registered: bool = False
    trials: int = 0

    def __post_init__(self):
        self.p3d = np.full(len(self.uv), -1, dtype=np.int64)

    @property
    def center(self):
        return camera_center(self.R, self.t)


@dataclass
class Point3D:
    xyz: np.ndarray
    color: np.ndarray
    track: dict = field(default_factory=dict)  # view idx -> keypoint idx


class Reconstruction:
    def __init__(self, names, feats, matches, camera):
        self.camera = camera
        self.views = [View(i, n, f["uv"].astype(np.float64), f["colors"])
                      for i, (n, f) in enumerate(zip(names, feats))]
        self.points = {}
        self._next_pid = 0
        self.matches = matches
        # neighbors[i] = [(j, kp_i, kp_j), ...] for both pair orientations.
        self.neighbors = defaultdict(list)
        for (i, j), m in matches.items():
            self.neighbors[i].append((j, m[:, 0], m[:, 1]))
            self.neighbors[j].append((i, m[:, 1], m[:, 0]))
        self.init_pair = None

    # ------------------------------------------------------------- queries

    @property
    def registered(self):
        return [v.idx for v in self.views if v.registered]

    def num_observations(self):
        return sum(len(p.track) for p in self.points.values())

    def check_consistency(self):
        """Raise ValueError unless point tracks and keypoint assignments describe the same observations."""
        for pid, point in self.points.items():
            for i, kp in point.track.items():
                v = self.views[i]
                if not v.registered or v.p3d[kp] != pid:
                    raise ValueError(f"point {pid}: keypoint {kp} of {v.name} is assigned to point "
                                     f"{v.p3d[kp]} (view registered: {v.registered})")
        assigned = sum(int(np.count_nonzero(v.p3d >= 0)) for v in self.views)
        if assigned != self.num_observations():
            raise ValueError(f"{assigned} keypoints are assigned to points, but the tracks hold "
                             f"{self.num_observations()} observations")

    def correspondences_2d3d(self, i):
        """Unique (keypoint idx, point id) pairs linking view i to existing 3D points."""
        kps, pids = [], []
        for j, kp_i, kp_j in self.neighbors[i]:
            if not self.views[j].registered:
                continue
            pid = self.views[j].p3d[kp_j]
            ok = pid >= 0
            kps.append(kp_i[ok])
            pids.append(pid[ok])
        if not kps:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        kps = np.concatenate(kps)
        pids = np.concatenate(pids)
        _, first = np.unique(kps, return_index=True)  # one point per keypoint
        kps, pids = kps[first], pids[first]
        _, first = np.unique(pids, return_index=True)  # one keypoint per point
        return kps[first], pids[first]

    def covisible_views(self, i, max_views):
        """Registered views sharing the most 3D points with view i."""
        counts = defaultdict(int)
        for pid in self.views[i].p3d[self.views[i].p3d >= 0]:
            for j in self.points[pid].track:
                if j != i:
                    counts[j] += 1
        return [j for j, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:max_views]]

    # ------------------------------------------------------------- edits

    def add_point(self, xyz, track):
        pid = self._next_pid
        self._next_pid += 1
        first_view, first_kp = next(iter(track.items()))
        self.points[pid] = Point3D(np.asarray(xyz, np.float64),
                                   self.views[first_view].colors[first_kp], dict(track))
        for i, kp in track.items():
            self.views[i].p3d[kp] = pid
        return pid

    def add_observation(self, pid, i, kp):
        self.points[pid].track[i] = kp
        self.views[i].p3d[kp] = pid

    def remove_observation(self, pid, i):
        point = self.points[pid]
        self.views[i].p3d[point.track.pop(i)] = -1
        if len(point.track) < 2:
            self.delete_point(pid)

    def delete_point(self, pid):
        for i, kp in self.points.pop(pid).track.items():
            self.views[i].p3d[kp] = -1

    def merge_points(self, keep, drop):
        """Merge track of `drop` into `keep` when they do not share a view."""
        a, b = self.points[keep], self.points[drop]
        if set(a.track) & set(b.track):
            return False
        n_a, n_b = len(a.track), len(b.track)
        a.xyz = (n_a * a.xyz + n_b * b.xyz) / (n_a + n_b)
        for i, kp in b.track.items():
            a.track[i] = kp
            self.views[i].p3d[kp] = keep
        del self.points[drop]
        return True

    # ------------------------------------------------------------- stats

    def observation_errors(self):
        """Per-view arrays of (point ids, reprojection errors) for all observations."""
        out = {}
        for i in self.registered:
            v = self.views[i]
            kps = np.flatnonzero(v.p3d >= 0)
            if len(kps) == 0:
                continue
            pids = v.p3d[kps]
            X = np.array([self.points[p].xyz for p in pids])
            out[i] = (pids, reprojection_errors(X, v.uv[kps], v.R, v.t, self.camera))
        return out

    def mean_reprojection_error(self):
        errs = [e for _, e in self.observation_errors().values()]
        return float(np.mean(np.concatenate(errs))) if errs else float("nan")

    def summary(self):
        tracks = [len(p.track) for p in self.points.values()]
        return {
            "registered_images": len(self.registered),
            "total_images": len(self.views),
            "points": len(self.points),
            "observations": int(np.sum(tracks)) if tracks else 0,
            "mean_track_length": float(np.mean(tracks)) if tracks else 0.0,
            "mean_reprojection_error_px": self.mean_reprojection_error(),
            "focal": self.camera.f,
            "k1": self.camera.k1,
        }
