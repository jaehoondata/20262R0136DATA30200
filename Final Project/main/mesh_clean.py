"""Bring a SAM 3D Objects mesh within the GLB requirements of README §5.2, without moving it.

What SAM 3D returns (seen on the six videos): a closed surface of 250,000 to 570,000 faces, usually
made of two nested shells about 1-2 mm apart (an outer and an inner surface of a thin wall).

  1. merge the vertices that the GLB stores twice along texture seams
  2. keep the outer shell: the connected part with the largest enclosed volume. Sometimes the two
     shells are joined into one part (through an opening in the wall): a closed surface that
     encloses only the thin wall, hollow inside. Then the inner wall is removed (faces whose outer
     side looks into the cavity, found on a 1 mm voxel grid or via 20 mm spherical closing when a
     large opening connects the cavity to outside air) and the rims of the openings are closed,
     so that the mesh is always the solid object
  3. quadric decimation to `target_faces` (9,000; the limit is 10,000); if the result breaks the rules
     (decimation can leave a non-manifold edge, so the surface is no longer closed), the decimation is
     repeated with 1,000 faces fewer each time, down to `MIN_FACES` (5,000); a mesh that passes on the
     first target is not affected
  4. keep the largest connected part: decimation sometimes pinches off a two-triangle sliver
     (splitting into parts also closes holes of one triangle or quad, as trimesh repairs each part)
  5. vertex colours: copied from the nearest vertex of the input (FoundationPose renders them)
  6. post-check: verify `main.export.mesh_problems` is empty and the cleaned volume reaches at least
     `HOLLOW_RATIO` of the closed solid volume (raises `ValueError` if still hollow)

The mesh is neither moved, rotated nor scaled, so poses computed for the input mesh hold for the
output. A mesh that still breaks the rules or remains hollow raises an error instead of being written.
"""
import numpy as np
import trimesh

from main.export import mesh_problems

TARGET_FACES = 9_000
HOLLOW_RATIO = 0.5     # enclosed volume / volume of the bounded solid below which a part is a hollow shell
WALL_PITCH = 0.001     # m, voxel size of the grid used to tell the inner wall from the outer one
WALL_SEAL = 1          # voxels the surface is thickened by on that grid (seals small openings in the wall)
WALL_PROBE = 0.004     # m, how far off a face the way out of its outer side is followed
CLOSE_PITCH = 0.002    # m, voxel size for spherical-closing solidity check / large-opening fallback
CLOSE_RADIUS = 0.020   # m, closing radius to bridge large openings that connect a cavity to outside air
STEP_FACES = 1_000     # fewer faces on each retry after a decimation that breaks the GLB rules
MIN_FACES = 5_000      # last target tried; below it the error is raised


def outer_shell(mesh):
    """Connected part with the largest enclosed volume (vertices merged first)."""
    merged = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces))     # merges duplicates
    parts = merged.split(only_watertight=False)
    return max(parts, key=lambda p: abs(p.volume)), len(parts)


def close_rims(mesh):
    """Close every open rim of the surface with a fan of triangles around the centre of each simple cycle."""
    faces = np.asarray(mesh.faces)
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    rim = directed[counts[inverse.ravel()] == 1]                 # a -> b as the face next to the rim runs
    if len(rim) == 0:
        return mesh
    nxt = {}                                                     # the cap runs the other way: b -> a
    for a, b in rim:
        nxt.setdefault(int(b), []).append(int(a))
    verts = np.asarray(mesh.vertices)
    points, new_faces, n = [verts], [], len(verts)

    def cap(cyc):
        nonlocal n
        if len(cyc) < 3:
            return
        points.append(verts[cyc].mean(axis=0, keepdims=True))
        new_faces.extend([[cyc[i], cyc[(i + 1) % len(cyc)], n] for i in range(len(cyc))])
        n += 1

    for start in list(nxt):
        while nxt[start]:
            stack, pos = [start], {start: 0}
            v = nxt[start].pop()
            while True:
                if v in pos:                                     # split simple sub-cycle on pinch vertices
                    idx = pos[v]
                    cyc = stack[idx:]
                    cap(cyc)
                    for u in cyc[1:]:
                        del pos[u]
                    stack = stack[:idx + 1]
                    if not nxt.get(v):
                        break
                    v = nxt[v].pop()
                elif nxt.get(v):
                    pos[v] = len(stack)
                    stack.append(v)
                    v = nxt[v].pop()
                else:
                    break
    if not new_faces:
        return mesh
    return trimesh.Trimesh(np.concatenate(points), np.concatenate([faces, np.asarray(new_faces)]), process=False)


def _closed_solid_mask(mesh, pitch=CLOSE_PITCH, radius=CLOSE_RADIUS):
    """Boolean voxel grid of the interior bounded after sealing holes up to `radius`, plus (origin, pitch)."""
    from scipy.ndimage import binary_fill_holes, distance_transform_edt

    lo, hi = mesh.bounds
    r_vox = radius / pitch
    pad = (int(np.ceil(r_vox)) + 4) * pitch
    origin = lo - pad
    shape = np.ceil((hi - lo + 2 * pad) / pitch).astype(int) + 1
    n_samples = min(300_000, int(10 * mesh.area / pitch ** 2) + 10_000)
    pts = trimesh.sample.sample_surface(mesh, n_samples, seed=0)[0]
    grid = np.zeros(shape, bool)
    idx = np.clip(np.round((pts - origin) / pitch).astype(int), 0, shape - 1)
    grid[tuple(idx.T)] = True
    dist = distance_transform_edt(~grid)
    s_small = distance_transform_edt(binary_fill_holes(dist <= 1.0)) > 1.5
    s_big = distance_transform_edt(binary_fill_holes(dist <= r_vox)) > (r_vox + 0.5)
    return s_small | s_big, origin, pitch


def solid_volume_ratio(mesh, pitch=CLOSE_PITCH, radius=CLOSE_RADIUS):
    """Return (mesh_volume, closed_solid_volume, ratio, solid_mask, origin, pitch)."""
    solid, origin, pitch = _closed_solid_mask(mesh, pitch=pitch, radius=radius)
    vol = abs(float(mesh.volume))
    closed_vol = float(solid.sum()) * (pitch ** 3)
    ratio = vol / max(closed_vol, 1e-12)
    return vol, closed_vol, ratio, solid, origin, pitch


def solid_surface(shell):
    """(surface, True) with the inner wall of a hollow shell removed and its openings closed, or (shell, False)
    when the shell is not hollow.

    First tries 1 mm voxel sealing (WALL_PITCH, WALL_SEAL). If the result is still hollow against a 20 mm
    spherical closing volume (when a large opening connects the cavity to outside air), traces face normals
    against that closed solid interior to strip the inner wall."""
    if not shell.is_watertight:
        return shell, False

    from scipy.ndimage import binary_dilation, label

    lo, hi = shell.bounds
    pad = WALL_PROBE + 4 * WALL_PITCH
    origin = lo - pad
    shape = np.ceil((hi - lo + 2 * pad) / WALL_PITCH).astype(int) + 1
    pts = trimesh.sample.sample_surface(shell, int(30 * shell.area / WALL_PITCH ** 2) + 10_000, seed=0)[0]
    surf = np.zeros(shape, bool)
    surf[tuple(np.round((pts - origin) / WALL_PITCH).astype(int).T)] = True
    regions, _ = label(~binary_dilation(surf, iterations=WALL_SEAL))     # 0: the thickened surface
    outside = regions[0, 0, 0]                                           # the padding makes the corner voxel air
    candidate, hollow = shell, False
    if abs(shell.volume) < HOLLOW_RATIO * float((regions != outside).sum()) * WALL_PITCH ** 3:
        centre, normal = shell.triangles_center, shell.face_normals
        first = np.zeros(len(centre), np.int64)                          # first air region on the way out, 0: none
        for step in np.arange((WALL_SEAL + 0.5) * WALL_PITCH, WALL_PROBE + 1e-9, WALL_PITCH / 2):
            at = np.clip(np.round((centre + step * normal - origin) / WALL_PITCH).astype(int), 0, shape - 1)
            first = np.where(first == 0, regions[tuple(at.T)], first)
        inner = (first != 0) & (first != outside)
        if inner.any() and (~inner).any():
            wall = trimesh.Trimesh(np.asarray(shell.vertices), np.asarray(shell.faces)[~inner])
            candidate, hollow = close_rims(largest_part(wall)), True

    _, _, ratio, solid, s_origin, s_pitch = solid_volume_ratio(candidate)
    if ratio >= HOLLOW_RATIO:
        return candidate, hollow

    if candidate is not shell:
        _, _, _, solid, s_origin, s_pitch = solid_volume_ratio(shell)
    centre, normal = shell.triangles_center, shell.face_normals
    sh = np.array(solid.shape)
    inside_hits = np.zeros(len(centre), bool)
    outside_hits = np.zeros(len(centre), bool)
    for step in (0.002, 0.003, 0.004, 0.005):
        at = np.clip(np.round((centre + step * normal - s_origin) / s_pitch).astype(int), 0, sh - 1)
        val = solid[tuple(at.T)]
        inside_hits |= (~outside_hits) & val
        outside_hits |= (~inside_hits) & (~val)
    if inside_hits.any() and (~inside_hits).any():
        wall = trimesh.Trimesh(np.asarray(shell.vertices), np.asarray(shell.faces)[~inside_hits])
        return close_rims(largest_part(wall)), True
    return candidate, hollow


def largest_part(mesh):
    parts = mesh.split(only_watertight=False)
    return max(parts, key=lambda p: len(p.faces)) if len(parts) > 1 else mesh


def transfer_vertex_colors(target, source):
    """Colour of each target vertex = colour of the nearest source vertex (no-op if the source has none)."""
    if getattr(source.visual, "kind", None) != "vertex":
        return target
    from scipy.spatial import cKDTree

    nearest = cKDTree(np.asarray(source.vertices)).query(np.asarray(target.vertices))[1]
    target.visual.vertex_colors = np.asarray(source.visual.vertex_colors)[nearest]
    return target


FLOOR_RING = 70        # px around the object mask in which the supporting surface is looked for
FLOOR_GROW = 12        # px by which the object and hand masks are grown before that
FLOOR_THR = 0.006      # m, inlier distance of the plane fit
FLOOR_MIN_PX = 500     # pixels the plane needs
FLOOR_MIN_SHARE = 0.5  # inlier share the plane needs
FLOOR_MIN_RISE = 0.003 # m, the depth map's object surface must lie this far above the plane (median)
FLOOR_MAX_SHARE = 0.25  # the cut is made only when at most this share of the vertices lies below the plane: a thin
                        # layer under the surface is surplus of the mesh, while a mesh half under it has sunk as a
                        # whole (the depth map flattens low objects) and cutting it would make it too thin


def support_plane(depth, obj_mask, hand_mask, K, seed=0, iters=500):
    """Plane of the surface the object stands on, from one frame's depth map around the object mask.
    Returns (n, d) in the camera frame, height of a point X above the plane = n.X + d with the camera on the
    positive side, or None when there is no clear plane or the object does not rise above it."""
    from scipy.ndimage import binary_dilation, binary_erosion

    depth = np.asarray(depth, np.float64)
    obj_mask = np.asarray(obj_mask, bool)
    taken = obj_mask | np.asarray(hand_mask, bool) if hand_mask is not None else obj_mask
    ring = binary_dilation(obj_mask, iterations=FLOOR_RING) & ~binary_dilation(taken, iterations=FLOOR_GROW) & (depth > 0)
    ys, xs = np.nonzero(ring)
    if len(ys) < FLOOR_MIN_PX:
        return None
    rng = np.random.default_rng(seed)
    if len(ys) > 6000:
        sel = np.sort(rng.choice(len(ys), 6000, replace=False))
        ys, xs = ys[sel], xs[sel]
    z = depth[ys, xs]
    P = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)
    best, best_n = None, 0
    for _ in range(int(iters)):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        inl = np.abs((P - a) @ nrm) < FLOOR_THR
        if inl.sum() > best_n:
            best_n, best = int(inl.sum()), inl
    if best is None or best_n < FLOOR_MIN_PX or best_n < FLOOR_MIN_SHARE * len(P):
        return None
    Q = P[best]
    cen = Q.mean(axis=0)
    nrm = np.linalg.svd(Q - cen, full_matrices=False)[2][2]
    d = float(-nrm @ cen)
    if d < 0:
        nrm, d = -nrm, -d
    inner = binary_erosion(obj_mask, iterations=2) & (depth > 0)
    ys, xs = np.nonzero(inner)
    if len(ys) < 20:
        return None
    z = depth[ys, xs]
    rise = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1) @ nrm + d
    if np.median(rise) < FLOOR_MIN_RISE:
        return None
    return nrm, d


def plane_in_mesh_frame(plane, R, t):
    """Camera-frame plane (n, d) -> the same plane for mesh-frame points x, where X = R x + t."""
    n, d = plane
    return np.asarray(R, np.float64).T @ n, float(n @ np.asarray(t, np.float64) + d)


def cut_below_plane(mesh, floor, max_share=FLOOR_MAX_SHARE):
    """Remove the part of a closed surface below the plane `floor` = (n, d) of the mesh frame and close the cut
    with a flat cap (the part of a resting object under its supporting surface cannot exist). Triangles that
    cross the plane are clipped; the open rims are closed by `close_rims`.
    Returns (mesh, share of vertices that were below, largest depth below the plane in m)."""
    n, d = floor
    v = np.asarray(mesh.vertices, np.float64)
    f = np.asarray(mesh.faces)
    h = v @ n + d
    up = h >= 0
    share, deepest = float((~up).mean()), float(max(0.0, -h.min()))
    if up.all() or share > max_share:
        return mesh, 0.0, deepest
    cnt = up[f].sum(axis=1)
    faces = [f[cnt == 3]]
    points, on_edge, extra = [v], {}, []

    def cross(a, b):                                   # vertex where the edge a-b meets the plane
        key = (a, b) if a < b else (b, a)
        if key not in on_edge:
            w = h[a] / (h[a] - h[b])
            points.append((v[a] + w * (v[b] - v[a]))[None])
            on_edge[key] = len(v) + len(on_edge)
        return on_edge[key]

    for tri in f[(cnt == 1) | (cnt == 2)]:
        a, b, c = (int(x) for x in tri)
        for _ in range(3):                             # rotate (keeps the winding) until the odd vertex is first
            if up[a] != up[b] and up[a] != up[c]:
                break
            a, b, c = b, c, a
        ab, ac = cross(a, b), cross(a, c)
        if up[a]:                                      # one vertex above: its corner is kept
            extra.append([a, ab, ac])
        else:                                          # two above: the quadrilateral b, c, ac, ab is kept
            extra.append([ab, b, c])
            extra.append([ab, c, ac])
    if extra:
        faces.append(np.asarray(extra, dtype=f.dtype))
    cut = trimesh.Trimesh(np.concatenate(points), np.concatenate(faces), process=False)
    cut.remove_unreferenced_vertices()
    return largest_part(close_rims(cut)), share, deepest


def clean_mesh(mesh, target_faces=TARGET_FACES, floor=None, floor_max_share=FLOOR_MAX_SHARE):
    """SAM 3D mesh -> (mesh within the GLB rules, short report). Same frame and scale as the input.
    `floor`: optional plane (n, d) of the mesh frame (see `support_plane`); the part below it is cut off when it
    holds at most `floor_max_share` of the vertices."""
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_mesh() if hasattr(mesh, "to_mesh") else mesh.dump(concatenate=True)
    outer, n_parts = outer_shell(mesh)
    outer, hollow = solid_surface(outer)
    floor_note = ""
    if floor is not None:
        vol_before = abs(float(outer.volume))
        outer, share, deepest = cut_below_plane(outer, floor, floor_max_share)
        floor_note = (f" (floor: {100 * share:.0f}% of the vertices were under the supporting plane and cut off, deepest "
                      f"{1000 * deepest:.0f} mm, volume {abs(float(outer.volume)) / max(vol_before, 1e-12):.2f} of before)"
                      if share > 0 else f" (floor: not cut, deepest {1000 * deepest:.0f} mm under the supporting plane)")
    targets = [target_faces]
    if len(outer.faces) > target_faces:
        targets += list(range(target_faces - STEP_FACES, MIN_FACES - 1, -STEP_FACES))
    tried = []
    for target in targets:
        out = outer
        if len(outer.faces) > target:
            out = outer.simplify_quadric_decimation(face_count=target)
        out = largest_part(out)
        out = transfer_vertex_colors(out, mesh)
        problems = mesh_problems(out)
        if not problems:
            break
        tried.append(f"{target} faces: " + "; ".join(problems))
    if problems:
        raise ValueError("cleaned mesh still breaks the GLB requirements: " + " | ".join(tried))
    vol, closed_vol, ratio, _, _, _ = solid_volume_ratio(out)
    if ratio < HOLLOW_RATIO:
        raise ValueError(
            f"cleaned mesh is still hollow (volume {vol * 1e6:.1f} cm^3 vs filled "
            f"{closed_vol * 1e6:.1f} cm^3, ratio {ratio:.2f} < {HOLLOW_RATIO})"
        )
    retry = f" (after {len(tried)} failed target(s): {' | '.join(tried)})" if tried else ""
    retry += " (hollow shell: inner wall removed)" if hollow else ""
    retry += floor_note
    report = (f"{len(mesh.faces)} faces in {n_parts} part(s) -> outer shell {len(outer.faces)} -> {len(out.faces)} faces, "
              f"{len(out.vertices)} vertices, volume {abs(out.volume) / max(abs(outer.volume), 1e-12):.3f} of the outer shell"
              f"{retry}")
    return out, report
