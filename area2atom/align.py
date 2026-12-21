"""Equivariant rotation-and-permutation target alignment (SO(3) x S_N(Z)).

Before linear interpolation `x_t = (1 - t) x0* + t eps`, each reference
structure `x0` is aligned to the centred Gaussian cloud `eps` over proper
rotations (`det = +1`) and permutations of atoms of the same element. This
combines principal-axis alignment (4 right-handed sign choices), exact
within-element assignment via the Jonker-Volgenant algorithm, and Kabsch
refinement with determinant +1 to preserve handedness.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

MISMATCH_COST = 1.0e6
_RIGHT_HANDED_SIGNS = (
    np.diag([1.0, 1.0, 1.0]),
    np.diag([1.0, -1.0, -1.0]),
    np.diag([-1.0, 1.0, -1.0]),
    np.diag([-1.0, -1.0, 1.0]),
)


def principal_axes(x: np.ndarray) -> np.ndarray:
    """Return right-handed principal axes (3 x 3 columns, det = +1) of `x`."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(x, full_matrices=False)
    v = vt.T.copy()
    if np.linalg.det(v) < 0:
        v[:, -1] *= -1.0
    return v


def kabsch_proper(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return proper rotation R (det = +1) minimizing ||p @ R.T - q||_F."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    h = p.T @ q
    u, _s, vt = np.linalg.svd(h)
    d = float(np.sign(np.linalg.det(vt.T @ u.T)) or 1.0)
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    if np.linalg.det(r) < 0:
        r = vt.T @ np.diag([1.0, 1.0, -1.0]) @ u.T
    return r


def align_x0_to_eps_equivariant(
    x0: np.ndarray,
    eps: np.ndarray,
    z: np.ndarray,
    return_info: bool = False,
):
    """Find `x0* = (pi x0) R^T` closest to `eps` over SO(3) x S_N(Z).

    The atomic-number sequence `z` is strictly preserved because mismatched
    elements carry a `1e6` assignment penalty.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    eps = np.asarray(eps, dtype=np.float64)
    z = np.asarray(z)
    x0 = x0 - x0.mean(axis=0, keepdims=True)
    eps = eps - eps.mean(axis=0, keepdims=True)

    vx = principal_axes(x0)
    ve = principal_axes(eps)
    same = z[:, None] == z[None, :]

    best = None
    for s in _RIGHT_HANDED_SIGNS:
        r = ve @ s @ vx.T
        x_rot = x0 @ r.T
        cost = ((x_rot[:, None, :] - eps[None, :, :]) ** 2).sum(-1)
        cost = np.where(same, cost, MISMATCH_COST)
        row, col = linear_sum_assignment(cost)
        x_perm = np.empty_like(x_rot)
        x_perm[col] = x_rot[row]
        z_perm = np.empty_like(z)
        z_perm[col] = z[row]
        rk = kabsch_proper(x_perm, eps)
        x_al = x_perm @ rk.T
        d = float(((x_al - eps) ** 2).sum())
        if best is None or d < best[0]:
            best = (d, x_al, z_perm, rk, row, col)

    assert best is not None
    d, x_al, z_perm, rk, row, col = best
    if return_info:
        return x_al, z_perm, dict(dist2=d, rotation=rk, row=row, col=col)
    return x_al, z_perm


def align_batch(x0, eps, bv, n_atoms, z):
    """Align every graph in a flat ragged PyTorch batch."""
    import torch

    device, dtype = x0.device, x0.dtype
    a = x0.detach().cpu().numpy().astype(np.float64)
    b = eps.detach().cpu().numpy().astype(np.float64)
    zz = z.detach().cpu().numpy()
    out = np.empty_like(a)
    z_out = np.empty_like(zz)
    start = 0
    for n in n_atoms.tolist():
        sl = slice(start, start + n)
        out[sl], z_out[sl] = align_x0_to_eps_equivariant(a[sl], b[sl], zz[sl])
        start += n
    return (
        torch.from_numpy(out).to(device=device, dtype=dtype),
        torch.from_numpy(z_out).to(device=device),
    )
