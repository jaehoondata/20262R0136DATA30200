"""Incremental SfM: two-view initialization, PnP registration, triangulation, BA, filtering."""
import time
from collections import defaultdict

import cv2
import numpy as np

from .bundle import bundle_adjust
from .geometry import (homography_ransac, max_triangulation_angle, pnp_ransac, reprojection_errors,
                       triangulate_multiview, triangulate_two_view, triangulation_angle)

MAX_INIT_CANDIDATES = 300
MAX_REG_CANDIDATES = 5


class SfMError(RuntimeError):
    pass


def unique_matches(m):
    """Mask of matches whose keypoints are used once on both sides (first occurrence kept)."""
    first_i = np.zeros(len(m), bool)
    first_i[np.unique(m[:, 0], return_index=True)[1]] = True
    first_j = np.zeros(len(m), bool)
    first_j[np.unique(m[:, 1], return_index=True)[1]] = True
    return first_i & first_j


class IncrementalSfM:
    def __init__(self, rec, cfg, log=print):
        self.rec = rec
        self.cfg = cfg
        self.log = log
        self.rng = np.random.default_rng(0)
        self.history = []  # per-step statistics for the report
        self.ba_log = []

    # ================================================================ initialization

    def _evaluate_pair(self, i, j, m):
        """Relative pose and triangulated points for a candidate initial pair, or None."""
        rec, cfg, cam = self.rec, self.cfg, self.rec.camera
        uv1 = rec.views[i].uv[m[:, 0]]
        uv2 = rec.views[j].uv[m[:, 1]]

        # Mostly-homography pairs (pure rotation / planar scene) give an unstable E.
        _, h_mask = homography_ransac(uv1, uv2, 4.0)  # own seeded RNG, independent of PnP sampling
        h_ratio = float(h_mask.mean()) if h_mask is not None else 1.0
        if h_ratio > cfg.init_max_h_ratio:
            return None

        E, e_mask = cv2.findEssentialMat(uv1, uv2, cam.K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3):
            return None
        _, R, t, pose_mask = cv2.recoverPose(E, uv1, uv2, cam.K, mask=e_mask)
        keep = pose_mask.ravel() > 0
        if keep.sum() < cfg.init_min_inliers:
            return None

        t = t.ravel()
        pose1, pose2 = (np.eye(3), np.zeros(3)), (R, t)
        X = triangulate_two_view(pose1, pose2, rec.camera.to_normalized(uv1[keep]),
                                 rec.camera.to_normalized(uv2[keep]))
        err1 = reprojection_errors(X, uv1[keep], *pose1, cam)
        err2 = reprojection_errors(X, uv2[keep], *pose2, cam)
        angle = triangulation_angle(np.zeros(3), -R.T @ t, X)
        ok = (err1 < cfg.max_reproj_px) & (err2 < cfg.max_reproj_px) & (angle > cfg.tri_min_angle_deg)
        ok[ok] = unique_matches(m[keep][ok])  # one point per keypoint; matches need not be one-to-one
        if ok.sum() < cfg.init_min_inliers:
            return None
        return {"R": R, "t": t, "matches": m[keep][ok], "X": X[ok], "h_ratio": h_ratio,
                "median_angle": float(np.median(angle[ok])), "n_points": int(ok.sum())}

    def initialize(self):
        rec, cfg = self.rec, self.cfg
        pairs = sorted(rec.matches.items(), key=lambda kv: -len(kv[1]))
        pairs = [(p, m) for p, m in pairs if len(m) >= cfg.init_min_inliers][:MAX_INIT_CANDIDATES]
        if not pairs:
            raise SfMError("No image pair has enough verified matches for initialization")

        best, best_relaxed = None, None
        for (i, j), m in pairs:
            res = self._evaluate_pair(i, j, m)
            if res is None:
                continue
            res["pair"] = (i, j)
            # Prefer many well-conditioned points; keep a fallback if no pair has a wide baseline.
            if res["median_angle"] >= cfg.init_min_angle_deg:
                if best is None or res["n_points"] > best["n_points"]:
                    best = res
            score = res["n_points"] * min(res["median_angle"], cfg.init_min_angle_deg)
            if best_relaxed is None or score > best_relaxed["score"]:
                best_relaxed = dict(res, score=score)
        if best is None:
            best = best_relaxed
            if best is None:
                raise SfMError("Two-view initialization failed for all candidate pairs")
            self.log(f"  warning: no pair reaches {cfg.init_min_angle_deg} deg median angle")

        i, j = best["pair"]
        vi, vj = rec.views[i], rec.views[j]
        vi.R, vi.t, vi.registered = np.eye(3), np.zeros(3), True
        vj.R, vj.t, vj.registered = best["R"], best["t"], True
        for (ki, kj), X in zip(best["matches"], best["X"]):
            rec.add_point(X, {i: int(ki), j: int(kj)})
        rec.init_pair = (i, j)
        self.log(f"  initial pair {vi.name} - {vj.name}: {best['n_points']} points, "
                 f"median angle {best['median_angle']:.2f} deg, H/F ratio {best['h_ratio']:.2f}")

        self._run_ba(list(rec.points), [j], "init")
        self.filter_points(list(rec.points))
        self._record("init")

    # ================================================================ registration

    def _candidates(self):
        cands = []
        for v in self.rec.views:
            if v.registered or v.trials >= self.cfg.max_reg_trials:
                continue
            kps, _ = self.rec.correspondences_2d3d(v.idx)
            if len(kps) >= self.cfg.pnp_min_inliers:
                cands.append((len(kps), v.idx))
        return [i for _, i in sorted(cands, reverse=True)]

    def register(self, i):
        rec, cfg = self.rec, self.cfg
        v = rec.views[i]
        v.trials += 1
        kps, pids = rec.correspondences_2d3d(i)
        X = np.array([rec.points[p].xyz for p in pids])
        res = pnp_ransac(X, v.uv[kps], rec.camera, cfg.pnp_ransac_px, cfg.pnp_max_iters, rng=self.rng)
        if res is None or res[2].sum() < cfg.pnp_min_inliers:
            n = 0 if res is None else int(res[2].sum())
            self.log(f"  {v.name}: PnP failed ({n}/{len(kps)} inliers)")
            return False
        v.R, v.t, inliers = res
        v.registered = True
        for kp, pid in zip(kps[inliers], pids[inliers]):
            rec.add_observation(int(pid), i, int(kp))
        self.log(f"  {v.name}: registered with {inliers.sum()}/{len(kps)} PnP inliers")
        return True

    # ================================================================ triangulation

    def triangulate_view(self, i):
        """Extend existing tracks into view i, merge tracks, and triangulate new points."""
        rec, cfg, cam = self.rec, self.cfg, self.rec.camera
        v = rec.views[i]
        extended = merged = created = 0
        new_tracks = defaultdict(dict)  # kp in view i -> {view j: kp}

        for j, kp_i, kp_j in rec.neighbors[i]:
            vj = rec.views[j]
            if not vj.registered:
                continue
            for a, b in zip(kp_i, kp_j):
                pa, pb = v.p3d[a], vj.p3d[b]
                if pa < 0 and pb < 0:
                    new_tracks[a][j] = b
                elif pa < 0 <= pb:
                    if i not in rec.points[pb].track and self._fits(pb, i, a):
                        rec.add_observation(pb, i, int(a))
                        extended += 1
                elif pb < 0 <= pa:
                    # Continue the new view's point into an older registered view.
                    if j not in rec.points[pa].track and self._fits(pa, j, b):
                        rec.add_observation(pa, j, int(b))
                        extended += 1
                elif pa >= 0 and pb >= 0 and pa != pb:
                    if self._try_merge(pa, pb):
                        merged += 1

        for a, track in new_tracks.items():
            if v.p3d[a] >= 0:  # got a point through track extension meanwhile
                continue
            track = {j: b for j, b in track.items() if rec.views[j].p3d[b] < 0}
            if not track:
                continue
            track[i] = a
            if self._triangulate_track(track) is not None:
                created += 1
        return {"extended": extended, "merged": merged, "created": created}

    def _fits(self, pid, i, kp):
        v = self.rec.views[i]
        X = self.rec.points[pid].xyz[None]
        return reprojection_errors(X, v.uv[kp][None], v.R, v.t, self.rec.camera)[0] < self.cfg.max_reproj_px

    def _try_merge(self, pa, pb):
        rec = self.rec
        A, B = rec.points[pa], rec.points[pb]
        if set(A.track) & set(B.track):
            return False
        # Both points must reproject well into all views of the other track.
        if not all(self._fits(pa, j, kp) for j, kp in B.track.items()):
            return False
        if not all(self._fits(pb, j, kp) for j, kp in A.track.items()):
            return False
        return rec.merge_points(pa, pb)

    def _triangulate_track(self, track):
        """Multi-view DLT; drop views with large error once, then check angle and depth."""
        rec, cfg, cam = self.rec, self.cfg, self.rec.camera
        for _ in range(2):
            views = list(track)
            poses = [(rec.views[j].R, rec.views[j].t) for j in views]
            uvs = np.array([rec.views[j].uv[track[j]] for j in views])
            X = triangulate_multiview(poses, cam.to_normalized(uvs))
            errs = np.array([reprojection_errors(X[None], uv[None], R, t, cam)[0]
                             for (R, t), uv in zip(poses, uvs)])
            good = errs < cfg.max_reproj_px
            if good.all():
                break
            track = {j: track[j] for j, g in zip(views, good) if g}
            if len(track) < 2:
                return None
        else:
            return None
        centers = np.array([rec.views[j].center for j in track])
        if max_triangulation_angle(centers, X) < cfg.tri_min_angle_deg:
            return None
        return rec.add_point(X, {j: int(kp) for j, kp in track.items()})

    # ================================================================ BA and filtering

    def _variable_views(self, views):
        fixed = self.rec.init_pair[0]  # gauge: first camera stays at the origin
        return [j for j in views if j != fixed and self.rec.views[j].registered]

    def _run_ba(self, point_ids, variable_views, kind, refine_intrinsics=False):
        cfg = self.cfg
        max_nfev = cfg.global_ba_max_nfev if kind.startswith("global") else cfg.local_ba_max_nfev
        t0 = time.time()
        stats = bundle_adjust(self.rec, point_ids, self._variable_views(variable_views),
                              refine_intrinsics, cfg.ba_loss_scale_px, max_nfev)
        if stats is not None:
            stats.update(kind=kind, seconds=time.time() - t0, registered=len(self.rec.registered))
            self.ba_log.append(stats)
        return stats

    def local_ba(self, i):
        rec = self.rec
        views = [i] + rec.covisible_views(i, self.cfg.local_ba_cameras)
        pids = set()
        for j in views:
            pids.update(int(p) for p in rec.views[j].p3d[rec.views[j].p3d >= 0])
        stats = self._run_ba(sorted(pids), views, "local")
        removed = self.filter_points(pids)
        return stats, removed

    def global_ba(self, refine_intrinsics=False, kind="global"):
        stats = self._run_ba(list(self.rec.points), self.rec.registered, kind, refine_intrinsics)
        removed = self.filter_points(list(self.rec.points))
        if stats:
            self.log(f"  {kind} BA: {stats['cameras']} cams, {stats['points']} pts, "
                     f"rms {stats['rms_before']:.2f} -> {stats['rms_after']:.2f} px, "
                     f"{removed} outlier obs removed, f={self.rec.camera.f:.1f} "
                     f"k1={self.rec.camera.k1:+.4f}, nfev {stats['nfev']}/{stats['max_nfev']} "
                     f"status {stats['status']} ({stats['seconds']:.1f}s)")
        return stats

    def filter_points(self, point_ids):
        """Remove observations with large reprojection error and points with a tiny baseline."""
        rec, cfg, cam = self.rec, self.cfg, self.rec.camera
        targets = np.fromiter((p for p in point_ids if p in rec.points), dtype=np.int64)
        bad = []
        for i in rec.registered:
            v = rec.views[i]
            kps = np.flatnonzero(np.isin(v.p3d, targets))
            if len(kps) == 0:
                continue
            pids = v.p3d[kps]
            X = np.array([rec.points[p].xyz for p in pids])
            err = reprojection_errors(X, v.uv[kps], v.R, v.t, cam)
            bad.extend((int(p), i) for p in pids[err > cfg.max_reproj_px])
        removed = 0
        for pid, i in bad:
            if pid in rec.points and i in rec.points[pid].track:
                rec.remove_observation(pid, i)
                removed += 1
        for pid in targets:
            if pid in rec.points:
                point = rec.points[pid]
                centers = np.array([rec.views[j].center for j in point.track])
                if max_triangulation_angle(centers, point.xyz) < cfg.tri_min_angle_deg:
                    rec.delete_point(pid)
        return removed

    # ================================================================ main loop

    def _record(self, step, view=None, **extra):
        s = self.rec.summary()
        s.update(step=step, view=view, **extra)
        self.history.append(s)

    def run(self):
        rec, cfg = self.rec, self.cfg
        t0 = time.time()
        self.log("Two-view initialization")
        self.initialize()

        self.log("Incremental registration")
        last_global = len(rec.registered)
        while True:
            registered = False
            for i in self._candidates()[:MAX_REG_CANDIDATES]:
                if self.register(i):
                    registered = True
                    break
            if not registered:
                break
            tri = self.triangulate_view(i)
            self.local_ba(i)
            n_reg = len(rec.registered)
            self.log(f"    +{tri['created']} new, {tri['extended']} extended, {tri['merged']} merged "
                     f"-> {n_reg}/{len(rec.views)} images, {len(rec.points)} points")
            if n_reg >= cfg.global_ba_growth * last_global:
                refine = cfg.refine_intrinsics and n_reg >= 10
                self.global_ba(refine_intrinsics=refine)
                last_global = n_reg
            self._record("register", rec.views[i].name, **tri)

        self.log("Final global bundle adjustment")
        for _ in range(2):
            self.global_ba(refine_intrinsics=cfg.refine_intrinsics and len(rec.registered) >= 3,
                           kind="global_final")
        self._record("final")
        self.elapsed = time.time() - t0
        unregistered = [v.name for v in rec.views if not v.registered]
        if unregistered:
            self.log(f"  unregistered images ({len(unregistered)}): {', '.join(unregistered[:10])}"
                     + (" ..." if len(unregistered) > 10 else ""))
        return rec
