#!/usr/bin/env python3
"""Build a formula-disjoint, zero-leakage PyTorch dataset split (`train_split.pt`).

Supports inorganic cluster SDF/CSV collections (`--mode clusters`) and QM9
organic JSONL collections (`--mode qm9`), enforcing charge- and order-agnostic
canonical formula separation before saving.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

import numpy as np
import torch

from area2atom.data import SYM2Z, assert_zero_leakage, read_sdf


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_clusters(args: argparse.Namespace) -> None:
    with open(args.csv, newline="", encoding="utf-8") as fh:
        table = list(csv.DictReader(fh))
    rows = {i: r for i, r in enumerate(table)}
    split = json.load(open(args.split_json, encoding="utf-8"))

    sdf_index: dict[str, str] = {}
    for d in args.sdf_dir:
        for fn in os.listdir(d):
            if fn.endswith(".sdf"):
                sdf_index.setdefault(fn, os.path.join(d, fn))

    def _collect(indices: list[int]) -> list[dict]:
        out = []
        for idx in indices:
            r = rows.get(int(idx))
            if r is None or str(r.get("spin_pure", "1")) == "0":
                continue
            sdf = sdf_index.get(os.path.basename(r["structure_file"]))
            if sdf is None:
                continue
            els, xyz = read_sdf(sdf)
            z = [SYM2Z[e] for e in els]
            xyz = xyz - xyz.mean(axis=0, keepdims=True)
            area = float(r.get("area_A2", r.get("CCS")))
            e_str = r.get("energy_eV_clean", "")
            out.append(
                dict(
                    z=torch.tensor(z, dtype=torch.long),
                    pos=torch.tensor(xyz, dtype=torch.float32),
                    ccs=torch.tensor(area, dtype=torch.float32),
                    dft_charge=int(float(r.get("dft_charge", 0))),
                    multiplicity=int(float(r.get("multiplicity", 1))),
                    smi=r["SMI"],
                    id=r["ID"],
                    row_index=int(idx),
                    energy_eV_clean=float(e_str) if e_str not in ("", "NaN") else float("nan"),
                    group_size=int(float(r.get("energy_group_size", 1)) or 1),
                )
            )
        return out

    train, val, test = _collect(split["train"]), _collect(split["val"]), _collect(split["test"])
    info = assert_zero_leakage(train, val, test)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    torch.save(
        dict(
            train=train,
            val=val,
            test=test,
            split_sha256=sha256_file(args.split_json),
            zero_leakage_assertions="PASS",
        ),
        args.out,
    )
    print(f"ZERO-LEAKAGE PASS: {info} -> {args.out}")


def build_qm9(args: argparse.Namespace) -> None:
    sp = json.load(open(args.split_json, encoding="utf-8"))
    geom, areas = {}, {}
    for p in args.geom_jsonl:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                geom[r["target"]] = (r["symbols"], r.get("coords_relaxed") or r["coords"], r["composition"])
    for p in args.imos_jsonl:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                v = r.get("area_imos_A2") or r.get("ccs_imos_relaxed_A2") or r.get("ccs_imos_A2")
                if v is not None:
                    areas[r["target"]] = float(v)

    parts = {}
    for name in ("train", "valid", "blind"):
        keep = []
        for mid in sp["molecule_ids"][name]:
            tgt = mid.split("/", 1)[-1]
            if tgt not in geom or tgt not in areas:
                raise SystemExit(f"Missing geometry or IMoS area for {name}/{tgt}")
            syms, pos, formula = geom[tgt]
            xyz = np.asarray(pos, dtype=np.float32)
            xyz = xyz - xyz.mean(axis=0, keepdims=True)
            keep.append(
                dict(
                    z=torch.tensor([SYM2Z[s] for s in syms], dtype=torch.long),
                    pos=torch.tensor(xyz, dtype=torch.float32),
                    ccs=torch.tensor(areas[tgt], dtype=torch.float32),
                    dft_charge=0,
                    multiplicity=1,
                    smi=formula,
                    id=tgt,
                    row_index=len(keep),
                    energy_eV_clean=float("nan"),
                    group_size=1,
                )
            )
        parts[name] = keep

    info = assert_zero_leakage(parts["train"], parts["valid"], parts["blind"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    torch.save(
        dict(
            train=parts["train"],
            val=parts["valid"],
            test=parts["blind"],
            split_sha256=sha256_file(args.split_json),
            zero_leakage_assertions="PASS",
        ),
        args.out,
    )
    print(f"ZERO-LEAKAGE PASS: {info} -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build formula-disjoint zero-leakage splits for Area2Atom.")
    ap.add_argument("--mode", required=True, choices=["clusters", "qm9"])
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None, help="Cluster metadata CSV (mode=clusters).")
    ap.add_argument("--sdf-dir", nargs="+", default=[], help="Cluster SDF directories (mode=clusters).")
    ap.add_argument("--geom-jsonl", nargs="+", default=[], help="QM9 geometry JSONLs (mode=qm9).")
    ap.add_argument("--imos-jsonl", nargs="+", default=[], help="QM9 IMoS area JSONLs (mode=qm9).")
    args = ap.parse_args()
    if args.mode == "clusters":
        build_clusters(args)
    else:
        build_qm9(args)


if __name__ == "__main__":
    main()
