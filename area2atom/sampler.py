"""40-step stochastic/Heun sampler for Area2Atom.

Integration schedule
--------------------
* Power-law time grid `t_k = (1 - k / S)^1.5` from `t_0 = 1` (Gaussian cloud)
  to `t_S = 0` (atomic coordinates), concentrating steps near `t = 0`.
* For `t_k >= 0.08` with `eta > 0`: marginal-preserving stochastic update
      gamma_k = min(eta * sqrt(1 - (t_{k+1} / t_k)^2), 0.999)
      x_{k+1} = (1 - t_{k+1}) x0_hat
                + t_{k+1} (sqrt(1 - gamma_k^2) eps_hat + gamma_k z)
  where `z` is centred Gaussian noise. These early-step random perturbations
  prevent identical atoms from converging to overlapping sites.
* For `t_k < 0.08` (or `eta = 0`): deterministic second-order Heun solver,
  followed by final prediction `x = x0_hat(x, t_{S-1})` rescaled by `c_0 = 2.5 A`.
* Unconditional / composition-only sampling uses the learned missing-value
  embedding (`area_drop = True`), never zero area.
"""

from __future__ import annotations

import hashlib
import math

import torch

from area2atom.model import COORD_SCALE, Area2Atom, center_coords

T_GRID_POWER = 1.5
DEFAULT_STEPS = 40
ETA_T_MIN = 0.08


def time_grid(
    steps: int, device: torch.device | str, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Power-law time grid `t_k = (1 - k / steps)^1.5` from 1 to 0."""
    k = torch.arange(steps + 1, device=device, dtype=dtype) / float(steps)
    return (1.0 - k).clamp(min=0.0) ** T_GRID_POWER


def make_sampling_batch(
    targets: list[dict], k: int, device: torch.device | str
) -> dict:
    """Pack a list of targets (each repeated `k` times) into a flat ragged batch."""
    rows = [(t, j) for t in targets for j in range(k)]
    nmax = max(len(r[0]["atom_types"]) for r in rows)
    B = len(rows)
    z = torch.zeros(B, nmax, dtype=torch.long)
    mask = torch.zeros(B, nmax)
    n = torch.zeros(B, dtype=torch.long)
    area = torch.zeros(B)
    for i, (t, _j) in enumerate(rows):
        zz = torch.tensor(t["atom_types"], dtype=torch.long)
        z[i, : len(zz)] = zz
        n[i] = len(zz)
        mask[i, : len(zz)] = 1.0
        val = t.get("area_obs_A2")
        if val is None:
            val = t.get("ccs_obs_A2")
        area[i] = float(val)
    keep = mask.reshape(-1) > 0.5
    bv = torch.arange(B, device=device).repeat_interleave(n.to(device))
    return dict(
        rows=rows,
        B=B,
        n=n.to(device),
        area=area.to(device),
        bv=bv,
        zf=z.reshape(-1).to(device)[keep.to(device)],
        n_atoms_total=int(keep.sum()),
    )


def perturb_area(
    area: torch.Tensor,
    n_targets: int,
    k: int,
    sigma: float,
    mode: str = "target",
    seed: int = 20260531,
    chunk_idx: int = 0,
) -> torch.Tensor:
    """Apply reproducible multiplicative Gaussian noise to input collision areas."""
    if sigma <= 0.0:
        return area
    digest = hashlib.sha256(
        f"noise|{seed}|{chunk_idx}|{mode}".encode("utf-8")
    ).hexdigest()[:12]
    g = torch.Generator(device="cpu").manual_seed(int(digest, 16) % (2**63 - 1))
    if mode == "target":
        per_t = torch.randn(n_targets, generator=g, dtype=torch.float64) * sigma
        mult = per_t.repeat_interleave(k)
    elif mode == "candidate":
        mult = torch.randn(area.shape[0], generator=g, dtype=torch.float64) * sigma
    else:
        raise ValueError(f"Unknown noise mode: {mode}")
    return (area.to(torch.float64) * (1.0 + mult.to(area.device))).to(area.dtype)


class Area2AtomSampler:
    """Self-contained sampler loading weights and normalization buffers from a checkpoint."""

    def __init__(
        self,
        ckpt: str | Area2Atom,
        device: torch.device | str = "cpu",
        which: str = "ema",
        strict_cutoff_mask: bool = False,
    ) -> None:
        self.device = torch.device(device)
        if isinstance(ckpt, Area2Atom):
            self.core = ckpt.to(self.device).eval()
        else:
            payload = torch.load(ckpt, map_location=self.device, weights_only=False)
            self.core = Area2Atom(strict_cutoff_mask=strict_cutoff_mask).to(
                self.device
            )
            sd = payload.get(which) or payload.get("model") or payload
            self.core.load_state_dict(sd, strict=True)
            self.core.eval()

        self.coord_scale = float(COORD_SCALE)
        self.area_mean = float(self.core.ccs_mean)
        self.area_std = float(self.core.ccs_std)
        self.shape_mean = float(self.core.shape_mean)
        self.shape_std = float(self.core.shape_std)

    def uncond(
        self,
        xt: torch.Tensor,
        z: torch.Tensor,
        bv: torch.Tensor,
        tgraph: torch.Tensor,
        area: torch.Tensor,
    ) -> torch.Tensor:
        """Unconditional branch using the learned missing-value embedding (`area_drop=True`)."""
        drop = torch.ones(tgraph.size(0), dtype=torch.bool, device=xt.device)
        return self.core(z=z, pos=xt, batch=bv, t=tgraph, area=area, area_drop=drop)

    def x0_hat(
        self,
        xt: torch.Tensor,
        z: torch.Tensor,
        bv: torch.Tensor,
        B: int,
        tgraph: torch.Tensor,
        area: torch.Tensor,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """Denoised structure estimate in normalized centred coordinates."""
        if cfg_scale == 0.0:
            out = self.uncond(xt, z, bv, tgraph, area)
        else:
            out = self.core(z=z, pos=xt, batch=bv, t=tgraph, area=area)
            if cfg_scale != 1.0:
                out_u = self.uncond(xt, z, bv, tgraph, area)
                out = out_u + cfg_scale * (out - out_u)
        return center_coords(out, bv, B)

    @torch.no_grad()
    def sample(
        self,
        z: torch.Tensor,
        bv: torch.Tensor,
        B: int,
        n_atoms_total: int,
        area: torch.Tensor,
        steps: int = DEFAULT_STEPS,
        cfg_scale: float = 1.0,
        gen: torch.Generator | None = None,
        eta: float = 0.35,
        eta_t_min: float = ETA_T_MIN,
    ) -> torch.Tensor:
        """Generate physical 3D atomic coordinates in Angstroms for a ragged batch."""
        dev = self.device
        x = torch.randn(n_atoms_total, 3, device=dev, generator=gen)
        x = center_coords(x, bv, B)
        ts = time_grid(steps, dev, x.dtype)

        for i in range(steps):
            t0 = ts[i]
            if i == steps - 1:
                x = self.x0_hat(x, z, bv, B, t0.expand(B), area, cfg_scale)
                x = center_coords(x, bv, B)
                break
            t1 = ts[i + 1]
            if eta > 0.0 and float(t0) >= eta_t_min:
                x0h = self.x0_hat(x, z, bv, B, t0.expand(B), area, cfg_scale)
                eps_hat = (x - (1.0 - t0) * x0h) / t0
                gamma = min(
                    eta * math.sqrt(max(0.0, 1.0 - float((t1 / t0) ** 2))), 0.999
                )
                z_noise = center_coords(
                    torch.randn(x.shape, device=dev, generator=gen), bv, B
                )
                x = center_coords(
                    (1.0 - t1) * x0h
                    + t1
                    * (math.sqrt(1.0 - gamma**2) * eps_hat + gamma * z_noise),
                    bv,
                    B,
                )
                continue
            v0 = (x - self.x0_hat(x, z, bv, B, t0.expand(B), area, cfg_scale)) / t0
            xe = center_coords(x - (t0 - t1) * v0, bv, B)
            v1 = (xe - self.x0_hat(xe, z, bv, B, t1.expand(B), area, cfg_scale)) / t1
            x = center_coords(x - 0.5 * (t0 - t1) * (v0 + v1), bv, B)

        return x * self.coord_scale
