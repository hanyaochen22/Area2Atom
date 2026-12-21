"""Flow-time schedule, short-range repulsion loss, and optional sample weighting."""

from __future__ import annotations

import math

import numpy as np
import torch

from area2atom.model import COORD_SCALE

T_LOW, T_HIGH = 0.002, 0.998
REPULSION_R0_A = 0.8
REPULSION_WEIGHT = 2.0
REPULSION_T_GATED = True


def sample_t(
    batch_size: int, device: torch.device | str, gen: torch.Generator | None = None
) -> torch.Tensor:
    """Sample flow time from LogitNormal(0, 1) mapped to [T_LOW, T_HIGH]."""
    if gen is None:
        u = torch.randn(batch_size, device=device)
    else:
        u = torch.randn(batch_size, device=device, generator=gen)
    return torch.sigmoid(u) * (T_HIGH - T_LOW) + T_LOW


def repulsion_penalty(
    pos: torch.Tensor,
    batch: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    n_atoms: torch.Tensor | None = None,
    batch_size: int | None = None,
    r0_A: float = REPULSION_R0_A,
) -> torch.Tensor:
    """Undirected per-graph, per-atom hinge repulsion penalty for d_ij < r0_A.

    `src` and `dst` list both directed edge orders; the 0.5 factor removes
    double counting so the penalty equals:
        0.5 * sum_{undirected pairs} max(0, r0_A - d_ij)^2 / N_graph.
    """
    if src.numel() == 0:
        return pos.new_zeros(())
    vec_A = (pos[dst] - pos[src]) * COORD_SCALE
    d_A = (vec_A.pow(2).sum(-1) + 1e-12).sqrt()
    gap = (r0_A - d_A).clamp(min=0.0)
    per_edge = 0.5 * gap.pow(2)
    if n_atoms is None or batch_size is None:
        return per_edge.sum() / float(max(pos.size(0), 1))
    agg = torch.zeros(batch_size, device=pos.device, dtype=per_edge.dtype)
    agg.index_add_(0, batch[src], per_edge)
    return agg / n_atoms.to(pos.device).to(per_edge.dtype).clamp(min=1.0)


def compute_boltzmann_weights(
    records: list[dict], kT_eV: float = 0.25, max_rel_eV: float = 1.5
) -> tuple[list[dict], np.ndarray, int]:
    """Optional Boltzmann isomer reweighting used in ablation studies.

    Main Area2Atom cluster and molecular models use uniform sample weights
    (`boltzmann=False`).
    """
    w = np.ones(len(records), dtype=np.float64)
    dropped = 0
    for i, r in enumerate(records):
        e = float(r.get("energy_eV_clean", float("nan")))
        if int(r.get("group_size", 1)) >= 2:
            if not math.isfinite(e) or e > max_rel_eV:
                w[i] = 0.0
                dropped += 1
            else:
                w[i] = math.exp(-e / kT_eV)
    keep = w > 0
    kept = [r for r, ok in zip(records, keep.tolist()) if ok]
    w = w[keep]
    w = w / w.mean()
    return kept, w, dropped
