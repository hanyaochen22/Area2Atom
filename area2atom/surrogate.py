"""Standalone three-seed graph neural network collision-area predictor.

Trained solely on inorganic clusters (mean absolute error 1.06 A^2 on clusters),
used in Fig. 5b to contrast cross-domain transfer of data-driven area predictors
against physics-based IMoS collision simulations and in Table S4 surrogate-only
ranking controls.
"""

from __future__ import annotations

import os
import torch
from torch import nn


class DistanceBlock(nn.Module):
    def __init__(self, width: int, n_rbf: int) -> None:
        super().__init__()
        self.filters = nn.Sequential(
            nn.Linear(n_rbf, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.values = nn.Linear(width, width, bias=False)
        self.update = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.norm = nn.LayerNorm(width)

    def forward(
        self,
        h: torch.Tensor,
        radial: torch.Tensor,
        edge_mask: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        f = self.filters(radial) * edge_mask[..., None]
        msg = (f * self.values(h)[:, None, :, :]).sum(2)
        degree = edge_mask.sum(2).clamp_min(1).sqrt()[..., None]
        return self.norm(h + self.update(msg / degree)) * node_mask[..., None]


class AreaSurrogate(nn.Module):
    """E(3)-invariant distance-message-passing collision-area predictor."""

    def __init__(
        self, width: int = 64, depth: int = 3, n_rbf: int = 32, rbf_max_A: float = 12.0
    ) -> None:
        super().__init__()
        self.config = dict(width=width, depth=depth, n_rbf=n_rbf, rbf_max_A=rbf_max_A)
        self.embed = nn.Embedding(119, width, padding_idx=0)
        self.z_physical = nn.Linear(2, width, bias=False)
        self.register_buffer("rbf_centers", torch.linspace(0, rbf_max_A, n_rbf))
        self.rbf_gamma = 0.5 / (rbf_max_A / (n_rbf - 1)) ** 2
        self.blocks = nn.ModuleList(
            [DistanceBlock(width, n_rbf) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width + 4, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(
        self, z: torch.Tensor, pos_A: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        mask = mask.to(pos_A.dtype)
        n = mask.sum(1).clamp_min(1)
        center = (pos_A * mask[..., None]).sum(1) / n[:, None]
        p = (pos_A - center[:, None]) * mask[..., None]
        dr = p[:, :, None, :] - p[:, None, :, :]
        d = (dr.square().sum(-1) + 1e-8).sqrt()
        eye = torch.eye(z.shape[1], device=z.device, dtype=pos_A.dtype)[None]
        edges = mask[:, :, None] * mask[:, None, :] * (1 - eye)
        radial = torch.exp(
            -self.rbf_gamma * (d[..., None] - self.rbf_centers).square()
        )
        zz = z.to(pos_A.dtype)
        physical = torch.stack([zz / 100.0, torch.log1p(zz) / 5.0], -1)
        h = (self.embed(z) + self.z_physical(physical)) * mask[..., None]
        for block in self.blocks:
            h = block(h, radial, edges, mask)
        hs = h.sum(1)
        r2 = p.square().sum(-1)
        rg = ((r2 * mask).sum(1) / n + 1e-8).sqrt()
        rmax = (r2 + 1e-8).sqrt().max(1).values
        mean_d = (d * edges).sum((1, 2)) / edges.sum((1, 2)).clamp_min(1)
        shape = torch.stack([torch.log(n), rg / 5.0, rmax / 5.0, mean_d / 5.0], -1)
        return self.head(
            torch.cat([hs / n[:, None], hs / n.sqrt()[:, None], shape], -1)
        ).squeeze(-1)


def pack_rows(rows: list[dict], device: str | torch.device = "cpu"):
    nmax = max(len(r["z"]) for r in rows)
    z = torch.zeros(len(rows), nmax, dtype=torch.long, device=device)
    pos = torch.zeros(len(rows), nmax, 3, dtype=torch.float32, device=device)
    mask = torch.zeros(len(rows), nmax, dtype=torch.float32, device=device)
    for i, row in enumerate(rows):
        n = len(row["z"])
        if n < 2 or any(v < 1 or v > 118 for v in row["z"]):
            raise ValueError("Unsupported atom count or atomic number.")
        z[i, :n] = torch.tensor(row["z"], device=device)
        pos[i, :n] = torch.tensor(row["pos_A"], device=device)
        mask[i, :n] = 1.0
    if not torch.isfinite(pos).all():
        raise ValueError("Non-finite coordinates encountered.")
    return z, pos, mask


class AreaSurrogateEnsemble:
    """Three-seed ensemble predicting collision area in A^2 from 3D coordinates."""

    def __init__(self, ckpt_paths: list[str], device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.models: list[tuple[AreaSurrogate, float, float]] = []
        for p in ckpt_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            ck = torch.load(p, map_location=self.device, weights_only=False)
            cfg = ck.get("config", {})
            m = AreaSurrogate(
                width=int(cfg.get("width", 64)),
                depth=int(cfg.get("depth", 3)),
                n_rbf=int(cfg.get("n_rbf", 32)),
                rbf_max_A=float(cfg.get("rbf_max_A", 12.0)),
            ).to(self.device)
            sd = ck.get("state_dict") or ck.get("model") or ck
            m.load_state_dict(sd, strict=True)
            m.eval()
            mean = float(ck.get("mean", ck.get("ccs_mean", 0.0)))
            std = float(ck.get("std", ck.get("ccs_std", 1.0)))
            self.models.append((m, mean, std))

    @torch.no_grad()
    def predict(self, rows: list[dict]) -> torch.Tensor:
        z, pos, mask = pack_rows(rows, device=self.device)
        preds = [m(z, pos, mask) * std + mean for m, mean, std in self.models]
        return torch.stack(preds, dim=0).mean(dim=0)
