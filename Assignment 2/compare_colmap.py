"""Compare our reconstruction with COLMAP (text or binary model).

    python compare_colmap.py --ours outputs/room/ours/sparse --colmap outputs/room/colmap/sparse/0 \
        --out outputs/room/comparison

Images are matched by file name. Our model is aligned to COLMAP with a similarity transform
(rotation from camera orientations, scale and translation from camera centers, cameras with
errors above three times the median left out of the fit); errors are in % of the scene size.
"""
import argparse
import json
from pathlib import Path

from sfm.colmap_io import read_model, write_ply
from sfm.compare import compare_models
from sfm import visualization as viz


def markdown_table(m):
    def row(label, a, b, fmt="{}"):
        return f"| {label} | {fmt.format(a)} | {fmt.format(b)} |"

    lines = ["| | Ours | COLMAP |", "|---|---:|---:|",
             row("Registered images", m["images"]["ours"], m["images"]["colmap"]),
             row("3D points", m["points"]["ours"], m["points"]["colmap"], "{:,}"),
             row("Mean track length", m["mean_track_length"]["ours"], m["mean_track_length"]["colmap"], "{:.2f}"),
             row("Mean reprojection error (px)", m["mean_reprojection_error_px"]["ours"],
                 m["mean_reprojection_error_px"]["colmap"], "{:.3f}"),
             row("Focal length (px)", m["focal_px"]["ours"], m["focal_px"]["colmap"], "{:.1f}"),
             "", "| Pose error vs COLMAP | median | RMSE | max |", "|---|---:|---:|---:|"]
    pe, re = m["position_error_pct_of_scene"], m["rotation_error_deg"]
    lines.append(f"| Camera position (% of scene) | {pe['median']:.2f} | {pe['rmse']:.2f} | {pe['max']:.2f} |")
    lines.append(f"| Camera rotation (deg) | {re['median']:.3f} | {re['rmse']:.3f} | {re['max']:.3f} |")
    au = m["ate_umeyama_pct_of_scene"]
    lines.append(f"| ATE, center-only Umeyama (% of scene) | {au['median']:.2f} | {au['rmse']:.2f} | {au['max']:.2f} |")
    if m["rpe_rotation_deg"]:
        rt, rr = m["rpe_translation_pct_of_scene"], m["rpe_rotation_deg"]
        lines.append(f"| Relative translation, consecutive frames (% of scene) | {rt['median']:.3f} | "
                     f"{rt['rmse']:.3f} | {rt['max']:.3f} |")
        lines.append(f"| Relative rotation, consecutive frames (deg) | {rr['median']:.3f} | "
                     f"{rr['rmse']:.3f} | {rr['max']:.3f} |")
    if "cloud" in m:
        c = m["cloud"]
        lines += ["", "| Point cloud (tau = 1% of scene) | value |", "|---|---:|",
                  f"| Accuracy: median dist ours -> COLMAP (% of scene) | {c['accuracy_pct_of_scene']['median']:.3f} |",
                  f"| Completeness: median dist COLMAP -> ours (% of scene) | "
                  f"{c['completeness_pct_of_scene']['median']:.3f} |",
                  f"| Precision / Recall / F-score at tau | {c['precision_at_tau']:.3f} / "
                  f"{c['recall_at_tau']:.3f} / {c['fscore_at_tau']:.3f} |"]
    lines.append(f"\nCommon images: {m['images']['common']}, Sim(3) inliers: {m['images']['alignment_inliers']}, "
                 f"scale ours->COLMAP: {m['sim3']['scale']:.4f}, scene size: {m['scene_scale']:.4f} (COLMAP units)")
    return "\n".join(lines)


def run(ours_dir, colmap_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ours, ref = read_model(ours_dir), read_model(colmap_dir)
    aligned, metrics, per_frame = compare_models(ours, ref)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"metrics": metrics, "per_frame": per_frame}, f, indent=2)
    table = markdown_table(metrics)
    (out_dir / "metrics.md").write_text(table + "\n")
    write_ply(out_dir / "ours_aligned.ply", aligned.xyz, aligned.rgb)
    write_ply(out_dir / "colmap.ply", ref.xyz, ref.rgb)

    frame = viz.upright_frame(ref)  # same display frame for every figure
    viz.plot_model(ref, out_dir / "colmap_reconstruction.png", "COLMAP", frame=frame)
    viz.plot_model(aligned, out_dir / "ours_reconstruction_aligned.png", "Ours (aligned)", frame=frame)
    viz.plot_trajectories(aligned, ref, per_frame, frame, out_dir / "trajectories.png")
    viz.plot_pose_errors(per_frame, metrics["scene_scale"], out_dir / "pose_errors.png")
    viz.plot_cloud_overlay(aligned, ref, frame, out_dir / "cloud_overlay.png")
    print(table)
    print(f"\nSaved metrics and figures to {out_dir}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True, help="our model folder (sparse/)")
    ap.add_argument("--colmap", required=True, help="COLMAP model folder (e.g. sparse/0), .txt or .bin")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.ours, a.colmap, a.out)


if __name__ == "__main__":
    main()
