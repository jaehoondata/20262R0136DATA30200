"""Pure-PyTorch differentiable MANO layer for environments without smplx/chumpy.

Supports the course MANO settings (right hand, use_pca=False, flat_hand_mean=True).
The main environment exports the MANO parameters once with `export_mano_npz`, and
model environments such as `foundationpose` load them via `ManoLayer.from_npz`.
"""
import os

import numpy as np
import torch
import trimesh

TIP_VERTICES = [745, 317, 444, 556, 673]
MANO_NPZ_KEYS = (
    "v_template",
    "shapedirs",
    "posedirs",
    "J_regressor",
    "parents",
    "lbs_weights",
    "pose_mean",
    "faces",
)


def export_mano_npz(mano_dir, out_path):
    """Export smplx MANO right-hand buffers to a compressed .npz atomically."""
    if os.path.exists(out_path):
        try:
            with np.load(out_path) as data:
                if all(k in data.files for k in MANO_NPZ_KEYS):
                    return out_path
        except Exception:
            pass

    import smplx

    layer = smplx.MANO(mano_dir, is_rhand=True, use_pca=False, flat_hand_mean=True)
    arrays = {
        "v_template": layer.v_template.detach().cpu().numpy().astype(np.float32),
        "shapedirs": layer.shapedirs.detach().cpu().numpy().astype(np.float32),
        "posedirs": layer.posedirs.detach().cpu().numpy().astype(np.float32),
        "J_regressor": layer.J_regressor.detach().cpu().numpy().astype(np.float32),
        "parents": layer.parents.detach().cpu().numpy().astype(np.int64),
        "lbs_weights": layer.lbs_weights.detach().cpu().numpy().astype(np.float32),
        "pose_mean": layer.pose_mean.detach().cpu().numpy().astype(np.float32),
        "faces": np.asarray(layer.faces, dtype=np.int32),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_path)
    return out_path


def rodrigues(axis_angle):
    """Convert axis-angle vectors (..., 3) to rotation matrices (..., 3, 3) smoothly at zero."""
    shape = axis_angle.shape[:-1]
    aa = axis_angle.reshape(-1, 3)
    theta2 = (aa * aa).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)

    # Use Taylor expansion near 0 so values and derivatives stay exact without 0/0 division.
    small = theta2 < 1e-8
    a_coeff = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b_coeff = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2.clamp(min=1e-12))

    zero = torch.zeros_like(aa[:, 0])
    kx, ky, kz = aa[:, 0], aa[:, 1], aa[:, 2]
    K = torch.stack(
        [
            torch.stack([zero, -kz, ky], dim=-1),
            torch.stack([kz, zero, -kx], dim=-1),
            torch.stack([-ky, kx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).unsqueeze(0)
    R = eye + a_coeff.unsqueeze(-1) * K + b_coeff.unsqueeze(-1) * (K @ K)
    return R.reshape(*shape, 3, 3)


class ManoLayer(torch.nn.Module):
    """Differentiable MANO forward pass matching smplx.MANO(..., use_pca=False, flat_hand_mean=True)."""

    def __init__(self, buffers):
        super().__init__()
        self.register_buffer("v_template", torch.as_tensor(buffers["v_template"], dtype=torch.float32))
        self.register_buffer("shapedirs", torch.as_tensor(buffers["shapedirs"], dtype=torch.float32))
        self.register_buffer("posedirs", torch.as_tensor(buffers["posedirs"], dtype=torch.float32))
        self.register_buffer("J_regressor", torch.as_tensor(buffers["J_regressor"], dtype=torch.float32))
        self.register_buffer("lbs_weights", torch.as_tensor(buffers["lbs_weights"], dtype=torch.float32))
        self.register_buffer("pose_mean", torch.as_tensor(buffers["pose_mean"], dtype=torch.float32))
        self.register_buffer("faces", torch.as_tensor(buffers["faces"], dtype=torch.int32))
        self.parents = [int(p) for p in np.asarray(buffers["parents"]).tolist()]

    @classmethod
    def from_npz(cls, path):
        with np.load(path) as data:
            buffers = {k: data[k] for k in MANO_NPZ_KEYS}
        return cls(buffers)

    def forward(self, pose, betas, transl):
        """pose (B,48), betas (10,) or (B,10), transl (B,3) -> (vertices (B,778,3), joints (B,16,3))."""
        B = pose.shape[0]
        if betas.ndim == 1:
            betas = betas.unsqueeze(0).expand(B, -1)

        v_shaped = self.v_template.unsqueeze(0) + torch.einsum("vdk,bk->bvd", self.shapedirs, betas)
        J = torch.einsum("jv,bvd->bjd", self.J_regressor, v_shaped)

        full_pose = pose + self.pose_mean.unsqueeze(0)
        rot_mats = rodrigues(full_pose.reshape(B, 16, 3))

        eye = torch.eye(3, device=pose.device, dtype=pose.dtype)
        pose_feat = (rot_mats[:, 1:] - eye).reshape(B, 135)
        v_posed = v_shaped + torch.matmul(pose_feat, self.posedirs).reshape(B, 778, 3)

        rot_list = [rot_mats[:, 0]]
        pos_list = [J[:, 0]]
        for j in range(1, 16):
            p = self.parents[j]
            rel_j = J[:, j] - J[:, p]
            r_j = torch.matmul(rot_list[p], rot_mats[:, j])
            t_j = pos_list[p] + torch.einsum("bij,bj->bi", rot_list[p], rel_j)
            rot_list.append(r_j)
            pos_list.append(t_j)

        joints = torch.stack(pos_list, dim=1)
        R_all = torch.stack(rot_list, dim=1)
        t_rel = joints - torch.einsum("bjik,bjk->bji", R_all, J)

        R_v = torch.einsum("vj,bjik->bvik", self.lbs_weights, R_all)
        t_v = torch.einsum("vj,bji->bvi", self.lbs_weights, t_rel)
        verts = torch.einsum("bvik,bvk->bvi", R_v, v_posed) + t_v

        t_off = transl.unsqueeze(1)
        return verts + t_off, joints + t_off

    def part_vertex_masks(self):
        """(6,778) bool: the vertices of the five fingertips (thumb to little finger) and of the palm."""
        with torch.no_grad():
            device = self.v_template.device
            v0, j0 = self.forward(torch.zeros((1, 48), device=device), torch.zeros((10,), device=device),
                                  torch.zeros((1, 3), device=device))
            V0, J0 = v0[0].cpu().numpy(), j0[0].cpu().numpy()
        normals = trimesh.Trimesh(V0, self.faces.cpu().numpy(), process=False).vertex_normals
        n = np.cross(J0[1] - J0[0], J0[7] - J0[0])
        n = n / np.linalg.norm(n)
        tips = [np.linalg.norm(V0 - V0[t], axis=1) < 0.015 for t in TIP_VERTICES]
        palm = (normals @ n > 0.5) & ~np.any(tips, axis=0)
        return np.stack(tips + [palm])

    def grasp_vertex_mask(self):
        """(778,) bool: fingertip and palm-side vertices of the flat MANO hand."""
        with torch.no_grad():
            device = self.v_template.device
            pose0 = torch.zeros((1, 48), device=device, dtype=torch.float32)
            betas0 = torch.zeros((10,), device=device, dtype=torch.float32)
            transl0 = torch.zeros((1, 3), device=device, dtype=torch.float32)
            v0, j0 = self.forward(pose0, betas0, transl0)
            V0 = v0[0].cpu().numpy()
            J0 = j0[0].cpu().numpy()
        normals = trimesh.Trimesh(V0, self.faces.cpu().numpy(), process=False).vertex_normals
        n = np.cross(J0[1] - J0[0], J0[7] - J0[0])
        n = n / np.linalg.norm(n)
        tip = np.min(np.linalg.norm(V0[:, None] - V0[TIP_VERTICES][None], axis=2), axis=1) < 0.015
        return tip | ((normals @ n > 0.5) & ~tip)
