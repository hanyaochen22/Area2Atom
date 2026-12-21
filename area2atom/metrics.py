"""Exact geometric, shape, bonding, chemical, and bootstrap evaluation metrics.

Rotational superpositions use the proper Kabsch matrix `R = V D U^T` applied as
`p_centered @ R.T`. Element-preserving atom correspondence is solved by exact
enumeration when the same-element permutation product is <= 5,040 and by
deterministic multi-start principal-axis + Hungarian alignment otherwise.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

COVALENT_RADII = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Na": 1.66, "Mg": 1.41, "Al": 1.21,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "K": 2.03, "Ca": 1.76,
    "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32,
    "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20,
    "As": 1.19, "Se": 1.20, "Br": 1.20, "Rb": 2.20, "Sr": 1.95, "Y": 1.90,
    "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42,
    "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39, "Sb": 1.39,
    "Te": 1.38, "I": 1.39, "Cs": 2.44, "Ba": 2.15, "Hf": 1.75, "Ta": 1.70,
    "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36,
    "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48,
}


def kabsch_rmsd_ordered(
    p: np.ndarray, q: np.ndarray, allow_reflection: bool = False
) -> float:
    """Exact Kabsch RMSD for ordered coordinates (e.g. optimization displacement)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    h = pc.T @ qc
    u, _s, vt = np.linalg.svd(h)
    det = float(np.linalg.det(vt.T @ u.T))
    if not allow_reflection and det < 0.0:
        r = vt.T @ np.diag([1.0, 1.0, -1.0]) @ u.T
    else:
        r = vt.T @ u.T
    diff = pc @ r.T - qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def element_aware_rmsd(
    p: np.ndarray,
    q: np.ndarray,
    atom_types: list | np.ndarray,
    allow_reflection: bool = False,
    exact_perm_limit: int = 5040,
) -> float:
    """Element-preserving SO(3) (or O(3)) x S_N(Z) optimal-alignment RMSD."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    types = list(atom_types)
    if len(p) != len(q) or len(p) != len(types):
        raise ValueError("Coordinate and atom_type lengths must match.")
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)

    elems = sorted(set(types), key=str)
    idx_by_el = {e: [i for i, t in enumerate(types) if t == e] for e in elems}

    total_perms = 1
    for e in elems:
        total_perms *= math.factorial(len(idx_by_el[e]))
        if total_perms > exact_perm_limit:
            break

    best = float("inf")
    if total_perms <= exact_perm_limit:
        perm_lists = [list(itertools.permutations(idx_by_el[e])) for e in elems]
        for combo in itertools.product(*perm_lists):
            perm = np.empty(len(types), dtype=int)
            for e, pe in zip(elems, combo):
                for src, dst in zip(idx_by_el[e], pe):
                    perm[src] = dst
            rmsd = kabsch_rmsd_ordered(pc, qc[perm], allow_reflection=allow_reflection)
            if rmsd < best:
                best = rmsd
        return best

    _, _, vp = np.linalg.svd(pc, full_matrices=False)
    _, _, vq = np.linalg.svd(qc, full_matrices=False)
    for s0 in (-1.0, 1.0):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                r0 = vq.T @ np.diag([s0, s1, s2]) @ vp
                if not allow_reflection and np.linalg.det(r0) < 0.0:
                    continue
                pr = pc @ r0.T
                for _ in range(10):
                    perm = np.empty(len(types), dtype=int)
                    for e in elems:
                        ip = idx_by_el[e]
                        cost = np.sum(
                            (pr[ip, None, :] - qc[None, ip, :]) ** 2, axis=2
                        )
                        ri, ci = linear_sum_assignment(cost)
                        for a, b in zip(ri, ci):
                            perm[ip[a]] = ip[b]
                    q_ord = qc[perm]
                    u, _, vt = np.linalg.svd(pc.T @ q_ord)
                    det = float(np.linalg.det(vt.T @ u.T))
                    if not allow_reflection and det < 0.0:
                        r = vt.T @ np.diag([1.0, 1.0, -1.0]) @ u.T
                    else:
                        r = vt.T @ u.T
                    pr = pc @ r.T
                rmsd = float(np.sqrt(np.mean(np.sum((pr - q_ord) ** 2, axis=1))))
                if rmsd < best:
                    best = rmsd
    return best


def min_interatomic_distance(
    coords: np.ndarray, symbols: list[str] | None = None
) -> tuple[float, str | None]:
    """Return minimum pairwise distance (A) and closest sorted element pair."""
    x = np.asarray(coords, dtype=np.float64)
    if len(x) < 2:
        return 0.0, None
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    np.fill_diagonal(d, 1e9)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    pair = None
    if symbols is not None:
        a, b = sorted([str(symbols[i]), str(symbols[j])])
        pair = f"{a}-{b}"
    return float(d[i, j]), pair


def bond_edges(
    symbols: list[str], coords: np.ndarray, scale: float = 1.25
) -> set[tuple[int, int]]:
    """Bond graph defined by `d_ij < scale * (r_cov(i) + r_cov(j))`."""
    x = np.asarray(coords, dtype=np.float64)
    n = len(x)
    edges: set[tuple[int, int]] = set()
    for i in range(n - 1):
        ri = COVALENT_RADII.get(symbols[i], 1.40)
        for j in range(i + 1, n):
            rj = COVALENT_RADII.get(symbols[j], 1.40)
            if float(np.linalg.norm(x[i] - x[j])) < scale * (ri + rj):
                edges.add((i, j))
    return edges


def bond_jaccard(
    symbols: list[str], xa: np.ndarray, xb: np.ndarray, scale: float = 1.25
) -> float:
    """Jaccard similarity between inferred bond sets of two ordered geometries."""
    ea = bond_edges(symbols, xa, scale=scale)
    eb = bond_edges(symbols, xb, scale=scale)
    if not ea and not eb:
        return 1.0
    return len(ea & eb) / max(len(ea | eb), 1)


def coordination_number_mae(
    symbols: list[str], xa: np.ndarray, xb: np.ndarray, scale: float = 1.25
) -> float:
    """Mean absolute error in the number of inferred neighbours per atom."""
    n = len(symbols)
    ca = np.zeros(n, dtype=np.float64)
    cb = np.zeros(n, dtype=np.float64)
    for i, j in bond_edges(symbols, xa, scale=scale):
        ca[i] += 1.0
        ca[j] += 1.0
    for i, j in bond_edges(symbols, xb, scale=scale):
        cb[i] += 1.0
        cb[j] += 1.0
    return float(np.mean(np.abs(ca - cb)))


def shape_descriptors(coords: np.ndarray) -> dict[str, float]:
    """Compute out-of-plane thickness `z_rms`, radius of gyration `R_g`,
    principal-axis aspect ratio `a/b`, and flatness `z_rms/R_g` (Fig. 6).
    """
    x = np.asarray(coords, dtype=np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(xc, full_matrices=False)
    n = float(len(x))
    s1, s2, s3 = float(sv[0]), float(sv[1]), float(sv[2])
    z_rms = s3 / math.sqrt(n)
    rg = math.sqrt(float(np.mean(np.sum(xc * xc, axis=1))))
    aspect_ab = s1 / max(s2, 1e-8)
    flatness = z_rms / max(rg, 1e-8)
    return dict(z_rms=z_rms, R_g=rg, aspect_ab=aspect_ab, flatness=flatness)


def planarity_z_rms(coords: np.ndarray) -> float:
    """Out-of-plane RMS thickness (A) along the smallest principal axis."""
    return shape_descriptors(coords)["z_rms"]


def overlap_census(
    structures: list[tuple[list[str], np.ndarray]], threshold_A: float = 0.5
) -> dict:
    """Count candidates with `min_dist < threshold_A`, bucketed by closest element pair."""
    pairs: Counter[str] = Counter()
    min_dists: list[float] = []
    n_overlaps = 0
    for syms, xyz in structures:
        md, pair = min_interatomic_distance(xyz, syms)
        min_dists.append(md)
        if md < threshold_A:
            n_overlaps += 1
            if pair is not None:
                pairs[pair] += 1
    n_total = len(structures)
    n_same = sum(v for k, v in pairs.items() if k.split("-")[0] == k.split("-")[1])
    return dict(
        n_total=n_total,
        n_overlaps=n_overlaps,
        overlap_free_rate=round(1.0 - n_overlaps / max(n_total, 1), 4),
        same_element_share=round(n_same / n_overlaps, 4) if n_overlaps else 0.0,
        element_pair_counts=dict(pairs.most_common()),
        min_dist_median_A=round(float(np.median(min_dists)), 4) if min_dists else None,
    )


def rdkit_perceive_smiles(
    symbols: list[str],
    coords: np.ndarray,
    charge: int = 0,
    isomeric: bool = False,
) -> tuple[str | None, bool, str]:
    """Perceive covalent bond graph from 3D coordinates via RDKit `DetermineBonds`."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds

    RDLogger.DisableLog("rdApp.*")
    lines = [str(len(symbols)), ""]
    for s, c in zip(symbols, coords):
        lines.append(f"{s:<3s} {float(c[0]):12.6f} {float(c[1]):12.6f} {float(c[2]):12.6f}")
    xyz_block = "\n".join(lines) + "\n"
    try:
        mol = Chem.MolFromXYZBlock(xyz_block)
        if mol is None:
            return None, False, "xyz_parse"
        rdDetermineBonds.DetermineBonds(mol, charge=int(charge))
        Chem.SanitizeMol(mol)
        return (
            Chem.MolToSmiles(mol, canonical=True, isomericSmiles=bool(isomeric)),
            True,
            "",
        )
    except Exception as exc:
        return None, False, type(exc).__name__


def paired_formula_bootstrap(
    arm_vals: np.ndarray,
    baseline_vals: np.ndarray,
    groups: list[str],
    n_boot: int = 10000,
    seed: int = 20261218,
) -> dict:
    """Formula-clustered paired bootstrap of `arm - baseline` with conservative two-sided P."""
    diffs = np.asarray(arm_vals, dtype=np.float64) - np.asarray(
        baseline_vals, dtype=np.float64
    )
    by_g: dict[str, list[float]] = {}
    for d, g in zip(diffs, groups):
        if np.isfinite(d):
            by_g.setdefault(g, []).append(float(d))
    g_names = sorted(by_g)
    g_arrs = [np.asarray(by_g[g], dtype=np.float64) for g in g_names]
    rng = np.random.default_rng(seed)

    pooled_draws = np.empty(n_boot, dtype=np.float64)
    macro_draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, len(g_arrs), size=len(g_arrs))
        picked_vals = [g_arrs[i] for i in pick]
        macro_draws[b] = float(np.mean([a.mean() for a in picked_vals]))
        pooled_draws[b] = float(np.concatenate(picked_vals).mean())

    def _summ(obs: float, draws: np.ndarray) -> dict:
        lo, hi = np.percentile(draws, [2.5, 97.5])
        p_le = float(np.mean(draws <= 0.0))
        p_ge = float(np.mean(draws >= 0.0))
        p_two = min(1.0, 2.0 * min(p_le, p_ge))
        return dict(
            delta=round(float(obs), 5),
            ci95=[round(float(lo), 5), round(float(hi), 5)],
            p_two_sided=round(p_two, 5),
        )

    obs_pooled = float(np.concatenate(g_arrs).mean())
    obs_macro = float(np.mean([a.mean() for a in g_arrs]))
    return dict(
        n_groups=len(g_arrs),
        n_targets=int(sum(len(a) for a in g_arrs)),
        pooled=_summ(obs_pooled, pooled_draws),
        macro=_summ(obs_macro, macro_draws),
    )
