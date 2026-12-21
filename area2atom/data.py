"""Canonical formula utilities, zero-leakage split assertions, and structure I/O."""

from __future__ import annotations

import collections
import re

import numpy as np

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
    "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
    "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os "
    "Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm "
    "Md No Lr"
).split()
SYM2Z = {s: i + 1 for i, s in enumerate(ELEMENTS)}
Z2SYM = {i + 1: s for i, s in enumerate(ELEMENTS)}


def canonical_formula(formula: str) -> str:
    """Convert any composition string into charge- and order-agnostic form.

    Examples: `Au3Cu5+`, `Cu5Au3`, `Au1Cu2` -> `Au3Cu5`, `Au3Cu5`, `AuCu2`.
    """
    if not formula:
        return ""
    if "." in formula or "[" in formula:
        els = re.findall(r"[A-Z][a-z]?", formula)
        counts = collections.Counter(els)
    else:
        counts = collections.Counter()
        for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
            counts[el] += int(cnt) if cnt else 1
    return "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(counts.items()))


def parse_formula_to_symbols(formula: str) -> list[str]:
    """Expand a chemical formula (e.g. `Au7+`, `Au3Cu5`, `C7H8`) into atom symbols."""
    clean = re.sub(r"[\+\-\s]+$", "", formula.strip())
    symbols: list[str] = []
    for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", clean):
        if el not in SYM2Z:
            raise ValueError(f"Unknown element symbol '{el}' in formula '{formula}'.")
        symbols.extend([el] * (int(cnt) if cnt else 1))
    if not symbols:
        raise ValueError(f"Could not parse formula '{formula}'.")
    return symbols


def assert_zero_leakage(
    train: list[dict], val: list[dict], test: list[dict]
) -> dict[str, int]:
    """Hard-assert zero canonical formula (charge-agnostic) and ID overlap across splits."""
    def _canon_set(rows: list[dict]) -> set[str]:
        out = set()
        for r in rows:
            if "smi" in r and r["smi"]:
                out.add(canonical_formula(str(r["smi"])))
            else:
                z = r["z"].tolist() if hasattr(r["z"], "tolist") else list(r["z"])
                c = collections.Counter(Z2SYM[int(zi)] for zi in z)
                out.add("".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(c.items())))
        return out

    def _id_set(rows: list[dict]) -> set[str]:
        return {str(r["id"]) for r in rows if "id" in r}

    tr_f, va_f, te_f = _canon_set(train), _canon_set(val), _canon_set(test)
    tr_i, va_i, te_i = _id_set(train), _id_set(val), _id_set(test)

    if tr_f & va_f:
        raise AssertionError(f"Canonical formula leak (train/val): {sorted(tr_f & va_f)[:5]}")
    if tr_f & te_f:
        raise AssertionError(f"Canonical formula leak (train/test): {sorted(tr_f & te_f)[:5]}")
    if va_f & te_f:
        raise AssertionError(f"Canonical formula leak (val/test): {sorted(va_f & te_f)[:5]}")
    if (tr_i & va_i) or (tr_i & te_i) or (va_i & te_i):
        raise AssertionError("Structure ID overlap detected across splits.")

    return dict(
        n_train=len(train),
        n_val=len(val),
        n_test=len(test),
        n_train_formulas=len(tr_f),
        n_val_formulas=len(va_f),
        n_test_formulas=len(te_f),
    )


def compute_normalization_stats(
    train_records: list[dict],
) -> tuple[float, float, float, float]:
    """Compute `(area_mean, area_std, shape_mean, shape_std)` strictly on `train`."""
    areas = np.array(
        [float(r.get("area", r.get("ccs"))) for r in train_records], dtype=np.float64
    )
    n = np.array([len(r["z"]) for r in train_records], dtype=np.float64)
    if not np.all(np.isfinite(areas)):
        raise ValueError("Non-finite collision area encountered in training set.")
    shape = areas / np.power(n, 2.0 / 3.0)
    return (
        float(areas.mean()),
        float(areas.std()),
        float(shape.mean()),
        float(shape.std()),
    )


def collate_batch(batch: list[dict], device) -> dict:
    """Collate variable-size records into padded tensors on `device`."""
    import torch

    nmax = max(len(r["z"]) for r in batch)
    B = len(batch)
    z = torch.zeros(B, nmax, dtype=torch.long)
    pos = torch.zeros(B, nmax, 3, dtype=torch.float32)
    mask = torch.zeros(B, nmax, dtype=torch.float32)
    area = torch.tensor(
        [float(r.get("area", r.get("ccs"))) for r in batch], dtype=torch.float32
    )
    q = torch.tensor([int(r.get("dft_charge", 0)) for r in batch], dtype=torch.long)
    for i, r in enumerate(batch):
        n = len(r["z"])
        zt = r["z"] if isinstance(r["z"], torch.Tensor) else torch.tensor(r["z"], dtype=torch.long)
        pt = r["pos"] if isinstance(r["pos"], torch.Tensor) else torch.tensor(r["pos"], dtype=torch.float32)
        z[i, :n] = zt
        pos[i, :n] = pt
        mask[i, :n] = 1.0
    return dict(
        z=z.to(device),
        pos=pos.to(device),
        mask=mask.to(device),
        area=area.to(device),
        q=q.to(device),
        n=torch.tensor([len(r["z"]) for r in batch], device=device, dtype=torch.long),
    )


def read_sdf(path: str) -> tuple[list[str], np.ndarray]:
    """Read atomic symbols and Cartesian coordinates (A) from a V2000 SDF file."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = fh.read().splitlines()
    nat = int(lines[3][:3])
    els, xyz = [], []
    for ln in lines[4 : 4 + nat]:
        parts = ln.split()
        els.append(parts[3])
        xyz.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return els, np.asarray(xyz, dtype=np.float32)


def write_xyz(
    path: str,
    frames: list[tuple[list[str], np.ndarray, str]],
) -> None:
    """Write one or more 3D structures as a standard multi-frame XYZ file."""
    with open(path, "w", encoding="utf-8") as fh:
        for syms, coords, comment in frames:
            fh.write(f"{len(syms)}\n{comment}\n")
            for s, row in zip(syms, coords):
                fh.write(f"{s:2s} {float(row[0]):12.6f} {float(row[1]):12.6f} {float(row[2]):12.6f}\n")
