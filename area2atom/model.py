"""E(3)-equivariant 3D flow-matching network for Area2Atom.

Architecture summary
--------------------
* Five `EquivBlock` layers with hidden irreducible representations
  `52x0e + 20x1o + 8x1e + 10x2e` (4,030,491 learnable parameters) and spherical
  harmonics up to `l_max = 2`.
* Full-graph message passing (no self-loops) with 48 Gaussian radial basis
  functions (36 spanning 1.0–6.0 A and 12 spanning 6.0–15.0 A) weighted by a
  smooth cosine envelope.
* Distance- and scalar-dependent tensor products (`FullyConnectedTensorProduct`),
  degree-normalized aggregation (`1 / sqrt(deg)`), equivariant pre-normalization,
  gated quadratic self-contraction (`nu = 2`), per-graph adaptive layer
  normalization (AdaLN), and coordinate updates with exact zero mean.
* Dual-channel collision-area conditioning — the collision area `Omega` and the
  size-scaled value `Omega / N^(2/3)` — plus a learned missing-value embedding
  for classifier-free guidance and composition-only controls.
* Normalization statistics are stored as persistent module buffers so every
  checkpoint is self-contained. Pure-PyTorch `index_add_` reductions avoid any
  external `torch_scatter` dependency while keeping 100% `state_dict`
  compatibility with all published checkpoints.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Compatibility with e3nn 0.4.x Wigner constant tables under PyTorch >= 2.6
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import nn as enn
from e3nn import o3

COORD_SCALE = 2.5
SKIP_SCALING = False
CUTOFF = 15.0
NUM_RBF_DENSE, NUM_RBF_EXT = 36, 12
NUM_RBF = NUM_RBF_DENSE + NUM_RBF_EXT
R_DENSE_LO, R_DENSE_HI = 1.0, 6.0
R_EXT_HI = CUTOFF
HIDDEN = "52x0e + 20x1o + 8x1e + 10x2e"  # 4,030,491 parameters with 5 blocks
SH_LMAX = 2
NUM_BLOCKS = 5
COND_DIM = 64
RADIAL_HIDDEN = 128
RADIAL_OUT = 64


def center_coords(x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """Subtract per-graph arithmetic mean position using pure PyTorch `index_add_`."""
    cm = x.new_zeros((num_graphs, 3))
    cnt = x.new_zeros((num_graphs,))
    cm.index_add_(0, batch, x)
    cnt.index_add_(0, batch, torch.ones(x.size(0), device=x.device, dtype=x.dtype))
    return x - (cm / cnt.clamp(min=1.0).unsqueeze(-1))[batch]


def _rbf_init() -> tuple[torch.Tensor, torch.Tensor]:
    """Initialize 48 Gaussian radial basis centers and widths (1–6 A and 6–15 A)."""
    c1 = torch.linspace(R_DENSE_LO, R_DENSE_HI, NUM_RBF_DENSE)
    w1 = torch.full((NUM_RBF_DENSE,), (R_DENSE_HI - R_DENSE_LO) / NUM_RBF_DENSE)
    c2 = torch.linspace(R_DENSE_HI, R_EXT_HI, NUM_RBF_EXT)
    w2 = torch.full((NUM_RBF_EXT,), (R_EXT_HI - R_DENSE_HI) / NUM_RBF_EXT)
    return torch.cat([c1, c2]), torch.cat([w1, w2])


def _init_small(module: nn.Module, scale: float) -> None:
    with torch.no_grad():
        for p in module.parameters():
            p.mul_(scale)


class EquivariantPreNorm(nn.Module):
    """LayerNorm on scalar channels + per-multiplicity RMS norm on l > 0 irreps."""

    def __init__(self, irreps: str | o3.Irreps, eps: float = 1e-4) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.eps = float(eps)
        self.n_scal = 0
        for mul, ir in self.irreps:
            if ir.l != 0:
                break
            self.n_scal += mul * ir.dim
        self.high = o3.Irreps([(mul, ir) for mul, ir in self.irreps if ir.l != 0])
        self.ln = nn.LayerNorm(self.n_scal) if self.n_scal else nn.Identity()
        self.slices: list[tuple[int, int, int]] = []
        idx = 0
        for mul, ir in self.high:
            self.slices.append((idx, mul, ir.dim))
            idx += mul * ir.dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        if self.n_scal:
            out.append(self.ln(x[:, : self.n_scal]))
        if self.slices:
            hi = x[:, self.n_scal :]
            parts = []
            for start, mul, dim in self.slices:
                blk = hi[:, start : start + mul * dim].reshape(-1, mul, dim)
                norm = (blk.pow(2).mean(-1, keepdim=True) + self.eps**2).sqrt()
                parts.append((blk / norm).reshape(-1, mul * dim))
            out.append(torch.cat(parts, dim=-1))
        return torch.cat(out, dim=-1) if len(out) > 1 else out[0]


class PerGraphAdaLN(nn.Module):
    """Per-graph AdaLN-Zero on scalars + per-multiplicity scalar gates on l > 0."""

    def __init__(self, cond_dim: int, n_scal: int, n_high_mult: int) -> None:
        super().__init__()
        self.n_scal, self.n_high = n_scal, n_high_mult
        self.to_g = nn.Linear(cond_dim, n_scal)
        self.to_b = nn.Linear(cond_dim, n_scal)
        self.to_a = nn.Linear(cond_dim, max(n_high_mult, 1))
        for lin in (self.to_g, self.to_b, self.to_a):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(
        self, cond_graph: torch.Tensor, batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = cond_graph[batch]
        return self.to_g(c) + 1.0, self.to_b(c), torch.tanh(self.to_a(c))


class EquivBlock(nn.Module):
    """Single E(3)-equivariant interaction + gated self-contraction + coordinate block."""

    def __init__(
        self,
        irreps_in: str | o3.Irreps,
        irreps_out: str | o3.Irreps,
        cond_dim: int,
        sh_irreps: str | o3.Irreps,
    ) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.sh_irreps = o3.Irreps(sh_irreps)

        lead = 0
        for mul, ir in self.irreps_in:
            if ir.l != 0:
                break
            lead += mul * ir.dim
        if lead != sum(mul * ir.dim for mul, ir in self.irreps_in if ir.l == 0):
            raise ValueError("Scalar (l=0) irreps must precede higher-l irreps.")
        self.n_scal = lead
        self.high = o3.Irreps([(mul, ir) for mul, ir in self.irreps_out if ir.l != 0])

        exp: list[int] = []
        base = 0
        for mul, ir in self.high:
            for m in range(mul):
                exp += [base + m] * ir.dim
            base += mul
        self.register_buffer("high_expand", torch.tensor(exp, dtype=torch.long))
        self.n_high_mult = int(self.high.num_irreps)

        self.msg = o3.FullyConnectedTensorProduct(
            self.irreps_in,
            self.sh_irreps,
            self.irreps_out,
            shared_weights=False,
            internal_weights=False,
        )
        self.radial_mlp = nn.Sequential(
            nn.Linear(NUM_RBF + 2 * self.n_scal, RADIAL_HIDDEN),
            nn.SiLU(),
            nn.Linear(RADIAL_HIDDEN, RADIAL_OUT),
            nn.SiLU(),
            nn.Linear(RADIAL_OUT, self.msg.weight_numel),
        )

        self.pre_norm = EquivariantPreNorm(self.irreps_in)
        self.self_tp = o3.FullyConnectedTensorProduct(
            self.irreps_in,
            self.irreps_in,
            self.irreps_out,
            shared_weights=True,
            internal_weights=True,
        )
        with torch.no_grad():
            self.self_tp.weight.mul_(0.1)
        self.alpha2 = nn.Parameter(torch.tensor(0.1))

        self.act_scal = nn.SiLU()
        self.act_high = (
            enn.NormActivation(self.high, nn.SiLU(), normalize=True)
            if self.high
            else None
        )
        self.ada = PerGraphAdaLN(cond_dim, self.n_scal, self.n_high_mult)
        self.dx_proj = o3.Linear(self.irreps_out, "1x1o")
        _init_small(self.dx_proj, 0.1)

    def _radial(
        self, rbf: torch.Tensor, h_src: torch.Tensor, h_dst: torch.Tensor
    ) -> torch.Tensor:
        return self.radial_mlp(torch.cat([rbf, h_src, h_dst], dim=-1))

    def forward(
        self,
        h: torch.Tensor,
        edges: tuple[torch.Tensor, torch.Tensor],
        sh: torch.Tensor,
        rbf: torch.Tensor,
        deg: torch.Tensor,
        cond: torch.Tensor,
        batch: torch.Tensor,
        n_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edges
        w = self._radial(rbf, h[src][:, : self.n_scal], h[dst][:, : self.n_scal])
        m = self.msg(h[src], sh, w)
        agg = m.new_zeros((int(h.size(0)), m.size(-1)))
        agg.index_add_(0, dst, m)
        agg = agg / deg.clamp(min=1.0).sqrt().unsqueeze(-1)

        a_norm = self.pre_norm(agg)
        two = self.self_tp(a_norm, a_norm)
        h_mid = agg + self.alpha2 * two

        s = self.act_scal(h_mid[:, : self.n_scal])
        if self.high and self.act_high is not None:
            v = self.act_high(h_mid[:, self.n_scal :])
            out = torch.cat([s, v], dim=-1)
        else:
            out = s
        g, b, a = self.ada(cond, batch)
        h_new = out[:, : self.n_scal] * g + b
        if self.high:
            gate = 1.0 + a[:, : self.n_high_mult][:, self.high_expand]
            h_new = torch.cat([h_new, out[:, self.n_scal :] * gate], dim=-1)
        h_new = h_new + h
        dx = self.dx_proj(h_new).reshape(-1, 3)
        return h_new, dx


class Area2Atom(nn.Module):
    """E(3)-equivariant 3D flow-matching network conditioned on composition and collision area.

    Note on checkpoint buffer names
    -------------------------------
    The internal parameter/buffer keys (`ccs_mean`, `ccs_std`, `shape_mean`,
    `shape_std`, `ccs_mlp`, `null_ccs_emb`) are retained verbatim for strict
    `state_dict` compatibility with the published checkpoints.
    """

    def __init__(
        self,
        hidden: str = HIDDEN,
        blocks: int = NUM_BLOCKS,
        cutoff: float = CUTOFF,
        cond_dim: int = COND_DIM,
        max_z: int = 119,
        area_mean: float = 0.0,
        area_std: float = 1.0,
        shape_mean: float = 0.0,
        shape_std: float = 1.0,
        strict_cutoff_mask: bool = False,
    ) -> None:
        super().__init__()
        self.irreps_hidden = o3.Irreps(hidden)
        self.n_scal_emb = self.irreps_hidden.count(o3.Irrep(0, 1))
        self.cutoff = float(cutoff)
        self.blocks = int(blocks)
        self.coord_scale = float(COORD_SCALE)
        self.strict_cutoff_mask = bool(strict_cutoff_mask)

        # Persistent normalization buffers (locked to training-set statistics)
        self.register_buffer("ccs_mean", torch.tensor(float(area_mean)))
        self.register_buffer("ccs_std", torch.tensor(float(max(area_std, 1e-6))))
        self.register_buffer("shape_mean", torch.tensor(float(shape_mean)))
        self.register_buffer("shape_std", torch.tensor(float(max(shape_std, 1e-6))))

        self.emb = nn.Linear(max_z, self.n_scal_emb)
        centers, widths = _rbf_init()
        self.register_buffer("rbf_center", centers)
        self.register_buffer("rbf_width", widths)

        self.sh_irreps = o3.Irreps.spherical_harmonics(SH_LMAX)
        self.sh = o3.SphericalHarmonics(
            self.sh_irreps, normalize=True, normalization="integral"
        )

        self.cond_dim = int(cond_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        self.ccs_mlp = nn.Sequential(
            nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )
        self.null_ccs_emb = nn.Parameter(torch.zeros(1, cond_dim))

        self.layers = nn.ModuleList(
            [
                EquivBlock(
                    self.irreps_hidden, self.irreps_hidden, cond_dim, self.sh_irreps
                )
                for _ in range(self.blocks)
            ]
        )
        self.out_proj = o3.Linear(self.irreps_hidden, "1x1o")
        _init_small(self.out_proj, 0.1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _cond(
        self, t: torch.Tensor, area_n: torch.Tensor, area_drop: torch.Tensor | None
    ) -> torch.Tensor:
        tt = torch.log(t.clamp(min=1e-4)) * 10.0
        freqs = torch.exp(
            torch.linspace(0.0, 3.0, 32, device=t.device, dtype=t.dtype)
        )
        phase = tt[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        et = self.time_mlp(emb)
        ec = self.ccs_mlp(area_n)
        if area_drop is not None:
            ec = torch.where(
                area_drop.view(-1, 1), self.null_ccs_emb.expand_as(ec), ec
            )
        return et + ec

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
        t: torch.Tensor,
        area: torch.Tensor,
        area_drop: torch.Tensor | None = None,
        n_atoms: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict denoised zero-mean normalized coordinates `x0_hat`.

        Parameters
        ----------
        z : LongTensor of shape (N_total,)
            Atomic numbers.
        pos : Tensor of shape (N_total, 3)
            Normalized centred coordinates (`x_A / COORD_SCALE`).
        batch : LongTensor of shape (N_total,)
            Graph index in `[0, B - 1]` for each atom.
        t : Tensor of shape (B,)
            Flow time in `(0, 1]` (`t = 1` noise, `t = 0` equilibrium structure).
        area : Tensor of shape (B,)
            Target collision cross-section (collision area) in A^2.
        area_drop : BoolTensor of shape (B,), optional
            Boolean mask replacing the collision area with the learned missing-value
            embedding (`null_ccs_emb`).
        """
        B = int(batch.max()) + 1
        dev = pos.device
        dtype = pos.dtype
        area = area.to(device=dev, dtype=dtype)
        t = t.to(device=dev, dtype=dtype)
        if area_drop is not None:
            area_drop = area_drop.to(device=dev).view(-1)

        nv = torch.zeros(B, device=dev, dtype=dtype)
        nv.index_add_(0, batch, torch.ones_like(pos[:, 0]))
        c_glob = (area - self.ccs_mean) / self.ccs_std
        shape = area / nv.clamp(min=1.0).pow(2.0 / 3.0)
        c_shape = (shape - self.shape_mean) / self.shape_std
        area_n = torch.stack([c_glob, c_shape], dim=-1)
        cond = self._cond(t, area_n, area_drop)

        n = pos.size(0)
        idx = torch.arange(n, device=dev)
        src = idx.repeat_interleave(n)
        dst = idx.repeat(n)
        keep = (src != dst) & (batch[src] == batch[dst])
        src, dst = src[keep], dst[keep]

        deg = torch.zeros(n, device=dev, dtype=dtype)
        deg.index_add_(0, dst, torch.ones(src.size(0), device=dev, dtype=dtype))

        onehot = torch.zeros(n, self.emb.in_features, device=dev, dtype=dtype)
        onehot[torch.arange(n, device=dev), z.clamp(0, self.emb.in_features - 1)] = 1.0
        h = self.emb(onehot)
        if self.irreps_hidden.dim > self.n_scal_emb:
            h = torch.cat(
                [h, h.new_zeros(n, self.irreps_hidden.dim - self.n_scal_emb)], dim=-1
            )

        x = center_coords(pos, batch, B)
        skip = (1.0 - t.view(-1, 1)[batch]) if SKIP_SCALING else 1.0

        for blk in self.layers:
            vec_A = (x[dst] - x[src]) * self.coord_scale
            d_A = (vec_A.pow(2).sum(-1) + 1e-12).sqrt()
            rbf = torch.exp(
                -0.5
                * ((d_A[:, None] - self.rbf_center[None, :]) / self.rbf_width[None, :])
                ** 2
            )
            env = 0.5 * (1.0 + torch.cos(math.pi * d_A / self.cutoff))
            if self.strict_cutoff_mask:
                env = torch.where(d_A < self.cutoff, env, torch.zeros_like(env))
            else:
                env = env.clamp(min=0.0)
            rbf = rbf * env[:, None]
            sh = self.sh(vec_A / d_A[:, None])
            h, dx = blk(h, (src, dst), sh, rbf, deg, cond, batch, n)
            x = center_coords(x + dx, batch, B)

        x = x + self.out_proj(h).reshape(-1, 3)
        if SKIP_SCALING:
            x = x - (1.0 - skip) * pos
        return center_coords(x, batch, B)
