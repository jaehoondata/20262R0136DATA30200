"""Bundle adjustment with scipy.optimize.least_squares and an analytic sparse Jacobian."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from .geometry import matrix_to_rvec, rvec_to_matrix

# Tolerances of the inner LSMR solve in each trust-region step. In our tests SciPy's defaults (1e-6)
# stopped each solve after one iteration, and BA then barely refined the shared f and k1.
LSMR_OPTIONS = {"atol": 1e-12, "btol": 1e-12}


def skew(v):
    """Batched cross-product matrices (N,3) -> (N,3,3)."""
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def rotation_jacobian(rvecs, R, X):
    """d(R(w) X)/dw for rotation vectors w (Gallego & Yezzi 2015); returns (N,3,3)."""
    theta2 = np.sum(rvecs ** 2, axis=1)
    small = theta2 < 1e-12
    W = skew(rvecs)
    Rt_minus_I = np.transpose(R, (0, 2, 1)) - np.eye(3)
    M = (rvecs[:, :, None] * rvecs[:, None, :] + Rt_minus_I @ W) / np.where(small, 1.0, theta2)[:, None, None]
    J = -R @ skew(X) @ M
    J[small] = -skew(X[small])  # limit at w = 0
    return J


class BAProblem:
    """Residuals and Jacobian for a fixed set of observations."""

    def __init__(self, rec, point_ids, variable_views, refine_intrinsics):
        self.cam = rec.camera
        self.point_ids = [p for p in point_ids if p in rec.points]
        obs_view, obs_pt, obs_uv = [], [], []
        for k, pid in enumerate(self.point_ids):
            for i, kp in rec.points[pid].track.items():
                obs_view.append(i)
                obs_pt.append(k)
                obs_uv.append(rec.views[i].uv[kp])
        self.n_obs = len(obs_view)
        if self.n_obs == 0:
            return
        obs_view = np.array(obs_view)
        self.obs_pt = np.array(obs_pt)
        self.obs_uv = np.array(obs_uv)

        self.views = np.unique(obs_view)
        self.var_views = [i for i in self.views if i in variable_views]
        slot = {i: s for s, i in enumerate(self.views)}
        var_slot = {i: s for s, i in enumerate(self.var_views)}
        self.obs_slot = np.array([slot[i] for i in obs_view])
        self.obs_var = np.array([var_slot.get(i, -1) for i in obs_view])
        self.var_idx = np.array([slot[i] for i in self.var_views], dtype=int)

        self.rvecs0 = np.array([matrix_to_rvec(rec.views[i].R) for i in self.views])
        self.tvecs0 = np.array([rec.views[i].t for i in self.views])
        self.n_cam = len(self.var_views)
        self.n_pt = len(self.point_ids)
        self.n_intr = 2 if refine_intrinsics else 0
        self.principal = np.array([self.cam.cx, self.cam.cy])
        self.x0 = np.concatenate([
            np.hstack([self.rvecs0[self.var_idx], self.tvecs0[self.var_idx]]).ravel(),
            np.array([rec.points[p].xyz for p in self.point_ids]).ravel(),
            [self.cam.f, self.cam.k1][:self.n_intr],
        ])

        # Sparsity pattern: point block, pose block (variable views only), intrinsics block.
        n = self.n_obs
        self.has_var = np.flatnonzero(self.obs_var >= 0)
        pt_col = 6 * self.n_cam + 3 * self.obs_pt
        blocks = [_block(np.arange(n), pt_col, 3),
                  _block(self.has_var, 6 * self.obs_var[self.has_var], 6)]
        if self.n_intr:
            blocks.append(_block(np.arange(n), np.full(n, 6 * self.n_cam + 3 * self.n_pt), 2))
        self.rows = np.concatenate([b[0] for b in blocks])
        self.cols = np.concatenate([b[1] for b in blocks])

    def unpack(self, x):
        rvecs, tvecs = self.rvecs0.copy(), self.tvecs0.copy()
        poses = x[:6 * self.n_cam].reshape(self.n_cam, 6)
        rvecs[self.var_idx] = poses[:, :3]
        tvecs[self.var_idx] = poses[:, 3:]
        X = x[6 * self.n_cam:6 * self.n_cam + 3 * self.n_pt].reshape(self.n_pt, 3)
        f, k1 = x[-2:] if self.n_intr else (self.cam.f, self.cam.k1)
        return rvecs, tvecs, X, f, k1

    def _forward(self, x):
        rvecs, tvecs, X, f, k1 = self.unpack(x)
        w = rvecs[self.obs_slot]
        R = Rotation.from_rotvec(w).as_matrix()
        Xw = X[self.obs_pt]
        Xc = np.einsum("nij,nj->ni", R, Xw) + tvecs[self.obs_slot]
        z = np.maximum(Xc[:, 2], 1e-6)
        xn = Xc[:, :2] / z[:, None]
        r2 = np.sum(xn ** 2, axis=1)
        d = 1.0 + k1 * r2
        proj = f * xn * d[:, None] + self.principal
        return w, R, Xw, Xc, z, xn, r2, d, f, k1, proj

    def residuals(self, x):
        return (self._forward(x)[-1] - self.obs_uv).ravel()

    def jacobian(self, x):
        w, R, Xw, Xc, z, xn, r2, d, f, k1, _ = self._forward(x)
        n = self.n_obs
        # d(xn)/d(Xc), then pixels = f * (d * I + 2 k1 xn xn^T) d(xn).
        dxn = np.zeros((n, 2, 3))
        dxn[:, 0, 0] = dxn[:, 1, 1] = 1.0 / z
        dxn[:, :, 2] = -xn / z[:, None]
        ddist = f * (d[:, None, None] * np.eye(2) + 2.0 * k1 * xn[:, :, None] * xn[:, None, :])
        J_c = ddist @ dxn  # (n,2,3) wrt camera-frame point
        blocks = [J_c @ R]  # wrt world point
        hv = self.has_var
        J_rot = J_c[hv] @ rotation_jacobian(w[hv], R[hv], Xw[hv])
        blocks.append(np.concatenate([J_rot, J_c[hv]], axis=2))  # wrt (w, t)
        if self.n_intr:
            blocks.append(np.stack([xn * d[:, None], f * xn * r2[:, None]], axis=2))  # wrt (f, k1)
        data = np.concatenate([b.ravel() for b in blocks])
        return csr_matrix((data, (self.rows, self.cols)), shape=(2 * n, len(self.x0)))

    def write_back(self, rec, x):
        rvecs, tvecs, X, f, k1 = self.unpack(x)
        slot = {i: s for s, i in enumerate(self.views)}
        for i in self.var_views:
            rec.views[i].R = rvec_to_matrix(rvecs[slot[i]])
            rec.views[i].t = tvecs[slot[i]]
        for k, pid in enumerate(self.point_ids):
            rec.points[pid].xyz = X[k]
        if self.n_intr:
            self.cam.f, self.cam.k1 = float(f), float(k1)


def bundle_adjust(rec, point_ids, variable_views, refine_intrinsics=False,
                  loss_scale=2.0, max_nfev=50):
    """Jointly refine the given points, the poses in `variable_views` and optionally (f, k1).

    Every registered view observing the points contributes residuals; views outside
    `variable_views` remain fixed. If only one camera pose is fixed, the global scale
    remains unconstrained.
    """
    prob = BAProblem(rec, point_ids, set(variable_views), refine_intrinsics)
    if prob.n_obs == 0:
        return None
    r0 = prob.residuals(prob.x0)
    sol = least_squares(prob.residuals, prob.x0, jac=prob.jacobian, method="trf",
                        tr_solver="lsmr", tr_options=LSMR_OPTIONS, x_scale="jac", loss="huber",
                        f_scale=loss_scale, max_nfev=max_nfev, ftol=1e-6, xtol=1e-8)
    prob.write_back(rec, sol.x)
    return {"cameras": prob.n_cam, "points": prob.n_pt, "observations": prob.n_obs,
            "rms_before": _rms(r0), "rms_after": _rms(sol.fun), "nfev": int(sol.nfev),
            "max_nfev": max_nfev, "status": int(sol.status), "success": bool(sol.success),
            "message": str(sol.message), "optimality": float(sol.optimality), "cost": float(sol.cost),
            "lsmr_options": dict(LSMR_OPTIONS)}


def _block(obs, col_start, width):
    """(row, col) indices linking both residuals of each observation to `width` columns."""
    r = 2 * obs[:, None, None] + np.arange(2)[None, :, None]
    c = col_start[:, None, None] + np.arange(width)[None, None, :]
    r, c = np.broadcast_arrays(r, c)
    return r.ravel(), c.ravel()


def _rms(r):
    """RMS pixel reprojection error from stacked (du, dv) residuals."""
    return float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1))))
