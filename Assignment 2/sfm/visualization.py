"""Matplotlib figures of reconstructions (camera frustums + colored points) and pipeline stats."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e4e4e0"
OURS = "#d55e00"
COLMAP = "#0072b2"
CAM_CMAP = plt.get_cmap("viridis")

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "savefig.dpi": 200,
})


# ----------------------------------------------------------------- scene helpers

def upright_frame(model):
    """Rotation + offset that put the average camera 'up' on +Z and the scene center at 0.

    Camera y points down in the image, so world up is about -mean(R^T e_y).
    """
    up = -np.mean([model.R[n].T @ np.array([0, 1.0, 0]) for n in model.names], axis=0)
    up /= np.linalg.norm(up)
    fwd = np.mean([model.R[n].T @ np.array([0, 0, 1.0]) for n in model.names], axis=0)
    fwd -= up * (fwd @ up)
    if np.linalg.norm(fwd) < 1e-9:
        fwd = np.cross(up, [1.0, 0, 0])
    fwd /= np.linalg.norm(fwd)
    A = np.stack([np.cross(fwd, up), fwd, up])  # rows: new x (right), y (forward), z (up)
    pts = model.xyz if len(model.xyz) else model.centers()
    origin = np.median(pts, axis=0)
    return A, origin


def robust_mask(xyz, centers, pct=97.0, margin=1.5):
    """Hide far outliers: keep points within `margin` x the pct-radius around the median."""
    if len(xyz) == 0:
        return np.zeros(0, bool)
    med = np.median(xyz, axis=0)
    r = np.linalg.norm(xyz - med, axis=1)
    r_cam = np.linalg.norm(centers - med, axis=1).max() if len(centers) else 0.0
    return r <= max(np.percentile(r, pct), r_cam) * margin


def frustum_segments(model, names, scale, A, origin):
    """Line segments (pyramid + image rectangle) of each camera, in the display frame."""
    f, cx, cy, w, h = model.intrinsics()
    corners = np.array([[-cx, -cy], [w - cx, -cy], [w - cx, h - cy], [-cx, h - cy]]) / f
    corners_c = np.hstack([corners, np.ones((4, 1))]) * scale
    segs = []
    for n in names:
        R, t = model.R[n], model.t[n]
        C = -R.T @ t
        Cw = (corners_c - t) @ R  # R^T (Xc - t)
        P = (np.vstack([C, Cw]) - origin) @ A.T
        segs.append([[P[0], P[k]] for k in range(1, 5)] + [[P[k], P[k % 4 + 1]] for k in range(1, 5)])
    return segs


def _set_equal(ax, pts):
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    if hasattr(ax, "set_zlim"):
        ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_box_aspect((1, 1, 1))


def _style_3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor(GRID)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z (up)")


# ----------------------------------------------------------------- figures

def plot_model(model, path, title, max_points=60000, frame=None, elev=25, azim=-60):
    """Oblique 3D view and top-down view of points and camera frustums."""
    A, origin = frame if frame is not None else upright_frame(model)
    names = model.names
    centers = (model.centers() - origin) @ A.T
    xyz = (model.xyz - origin) @ A.T
    keep = robust_mask(xyz, centers)
    xyz, rgb = xyz[keep], model.rgb[keep] / 255.0
    if len(xyz) > max_points:
        idx = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    extent = np.ptp(np.vstack([xyz, centers]), axis=0).max() if len(xyz) else 1.0
    segs = frustum_segments(model, names, 0.03 * extent, A, origin)
    colors = CAM_CMAP(np.linspace(0, 1, len(names)))

    fig = plt.figure(figsize=(13, 6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(*xyz.T, c=rgb, s=0.6, linewidths=0, depthshade=False)
    for seg, c in zip(segs, colors):
        ax.add_collection3d(Line3DCollection(seg, colors=[c], linewidths=0.7))
    ax.plot(*centers.T, color=INK, lw=0.6, alpha=0.6)
    _set_equal(ax, np.vstack([xyz, centers]) if len(xyz) else centers)
    ax.view_init(elev=elev, azim=azim)
    _style_3d(ax)
    ax.set_title("3D view")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(xyz[:, 0], xyz[:, 1], c=rgb, s=0.4, linewidths=0)
    for seg, c in zip(segs, colors):
        for a, b in seg[:4]:
            ax2.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=0.6)
    sc = ax2.scatter(centers[:, 0], centers[:, 1], c=np.arange(len(names)), cmap=CAM_CMAP, s=8, zorder=3)
    ax2.plot(centers[:, 0], centers[:, 1], color=INK, lw=0.6, alpha=0.6)
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, lw=0.5)
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_title("Top view")
    cb = fig.colorbar(sc, ax=ax2, fraction=0.04, pad=0.02)
    cb.set_label("image order")

    fig.suptitle(f"{title}: {len(names)} cameras, {len(model.xyz):,} points", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- comparison figures

def plot_trajectories(aligned, ref, per_frame, frame, path):
    """Top and side views of both camera trajectories after similarity alignment."""
    A, origin = frame
    names = per_frame["names"]
    c_ours = (aligned.centers(names) - origin) @ A.T
    c_ref = (ref.centers(names) - origin) @ A.T
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (u, v), label in zip(axes, [(0, 1), (0, 2)], ["Top view (x-y)", "Side view (x-z)"]):
        for a, b in zip(c_ours, c_ref):
            ax.plot([a[u], b[u]], [a[v], b[v]], color=GRID, lw=0.8, zorder=1)
        ax.plot(c_ref[:, u], c_ref[:, v], "-o", color=COLMAP, ms=2.5, lw=1, label="COLMAP", zorder=2)
        ax.plot(c_ours[:, u], c_ours[:, v], "-o", color=OURS, ms=2.5, lw=1, label="Ours (aligned)", zorder=3)
        ax.scatter(*c_ref[0, [u, v]], s=50, marker="*", color=INK, zorder=4, label="first frame")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, lw=0.5)
        ax.set_xlabel("xyz"[u])
        ax.set_ylabel("xyz"[v])
        ax.set_title(label)
    axes[0].legend(loc="best", frameon=False)
    fig.suptitle("Camera trajectories (Sim(3)-aligned to COLMAP)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_pose_errors(per_frame, scale, path):
    """Per-image position error (% of scene size) and rotation error."""
    names = per_frame["names"]
    x = np.arange(len(names))
    pos = 100 * np.array(per_frame["position_error"]) / scale
    rot = np.array(per_frame["rotation_error_deg"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    axes[0].bar(x, pos, color=OURS, width=0.8)
    axes[0].set_ylabel("position error\n(% of scene)")
    axes[1].bar(x, rot, color=COLMAP, width=0.8)
    axes[1].set_ylabel("rotation error (deg)")
    step = max(1, len(names) // 15)
    axes[1].set_xticks(x[::step])
    axes[1].set_xticklabels([n.rsplit(".", 1)[0] for n in names[::step]], rotation=45, ha="right")
    for ax in axes:
        ax.grid(True, axis="y", lw=0.5)
    fig.suptitle("Per-image pose error w.r.t. COLMAP", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cloud_overlay(aligned, ref, frame, path, max_points=40000):
    """Both point clouds in one frame: COLMAP in blue, ours in orange."""
    A, origin = frame
    centers = (ref.centers() - origin) @ A.T
    rng = np.random.default_rng(0)
    clouds = []
    for model in (ref, aligned):
        xyz = (model.xyz - origin) @ A.T
        xyz = xyz[robust_mask(xyz, centers)]
        if len(xyz) > max_points // 2:
            xyz = xyz[rng.choice(len(xyz), max_points // 2, replace=False)]
        clouds.append(xyz)
    allpts = np.vstack(clouds + [centers])
    fig = plt.figure(figsize=(13, 6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for xyz, color, label in zip(clouds, [COLMAP, OURS], ["COLMAP", "Ours"]):
        ax.scatter(*xyz.T, s=0.4, color=color, alpha=0.5, linewidths=0, label=label, depthshade=False)
    _set_equal(ax, allpts)
    ax.view_init(elev=25, azim=-60)
    _style_3d(ax)
    ax.legend(markerscale=15, frameon=False)
    ax2 = fig.add_subplot(1, 2, 2)
    for xyz, color in zip(clouds, [COLMAP, OURS]):
        ax2.scatter(xyz[:, 0], xyz[:, 1], s=0.3, color=color, alpha=0.4, linewidths=0)
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.grid(True, lw=0.5)
    ax2.set_title("Top view")
    fig.suptitle("Point clouds after Sim(3) alignment", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_growth(history, ba_log, path):
    """Registered images and 3D points after each step, with global BA markers."""
    steps = np.arange(len(history))
    fig, ax1 = plt.subplots(figsize=(7, 3.2))
    ax1.plot(steps, [h["registered_images"] for h in history], color=OURS, label="registered images")
    ax1.set_xlabel("pipeline step")
    ax1.set_ylabel("registered images", color=OURS)
    ax2 = ax1.twinx()
    ax2.plot(steps, [h["points"] for h in history], color=COLMAP, label="3D points")
    ax2.set_ylabel("3D points", color=COLMAP)
    for b in ba_log:
        if b["kind"] == "global":
            k = next((s for s, h in enumerate(history) if h["registered_images"] >= b["registered"]), None)
            if k is not None:
                ax1.axvline(k, color=GRID, lw=1, zorder=0)
    ax1.grid(False)
    ax1.set_title("Incremental reconstruction progress (grey lines: global BA)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_focal_cost(calib, path):
    """Self-calibration cost (median singular-value gap of E = K^T F K) versus focal."""
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.semilogy(calib["grid"], calib["costs"], color=OURS)
    ax.axvline(calib["focal"], color=INK, lw=0.8, ls="--")
    ax.set_xlabel("focal length (px)")
    ax.set_ylabel("cost")
    ax.set_title(f"Focal self-calibration: f = {calib['focal']:.0f} px ({calib['pairs']} pairs)")
    ax.grid(True, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_matches_matrix(n, matches, path):
    """Number of verified matches between every image pair."""
    M = np.zeros((n, n))
    for (i, j), m in matches.items():
        M[i, j] = M[j, i] = len(m)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    im = ax.imshow(M, cmap="Blues", interpolation="nearest")
    ax.set_xlabel("image index")
    ax.set_ylabel("image index")
    ax.set_title("Verified matches per pair")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
