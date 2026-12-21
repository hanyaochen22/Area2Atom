#!/usr/bin/env python3
"""Evaluate generated Area2Atom 3D structure ensembles.

Computes:
  * Exact element-preserving SO(3) (or O(3)) x S_N(Z) best-of-K RMSD vs reference
  * Interatomic overlap census (< 0.5 A) bucketed by element pair
  * Optional RDKit valence checks and canonical SMILES matching (with or without stereochemistry)
  * Optional exact IMoS collision-area discrepancy summary
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from area2atom.metrics import (
    element_aware_rmsd,
    overlap_census,
    rdkit_perceive_smiles,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate generated Area2Atom ensembles.")
    ap.add_argument("--gen", required=True, help="Generated candidates JSONL (from scripts/sample.py).")
    ap.add_argument("--ref", default=None, help="Optional reference geometries JSONL ({target, symbols, coords}).")
    ap.add_argument("--imos", default=None, help="Optional IMoS collision-area JSONL.")
    ap.add_argument("--allow-reflection", action="store_true", help="Use O(3) instead of proper SO(3).")
    ap.add_argument("--rdkit", action="store_true", help="Run RDKit bond inference, valence checks and SMILES matching.")
    ap.add_argument("--isomeric", action="store_true", help="Retain stereochemical labels in SMILES matching (Table S4).")
    ap.add_argument("--out", required=True, help="Output summary JSON.")
    args = ap.parse_args()

    by_target: dict[str, list[dict]] = defaultdict(list)
    all_structs: list[tuple[list[str], np.ndarray]] = []
    for line in open(args.gen, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        by_target[r["target"]].append(r)
        all_structs.append((r["symbols"], np.asarray(r["coords"], dtype=np.float64)))

    summary: dict = {
        "n_targets": len(by_target),
        "n_candidates": len(all_structs),
        "overlaps": overlap_census(all_structs, threshold_A=0.5),
    }

    refs: dict[str, dict] = {}
    if args.ref:
        for line in open(args.ref, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                refs[r["target"]] = r

        best_rmsds = []
        for t, cands in sorted(by_target.items()):
            if t not in refs:
                continue
            ref_xyz = np.asarray(refs[t].get("coords") or refs[t].get("coords_relaxed"), dtype=np.float64)
            rmsds = [
                element_aware_rmsd(
                    np.asarray(c["coords"], dtype=np.float64),
                    ref_xyz,
                    c["symbols"],
                    allow_reflection=args.allow_reflection,
                )
                for c in cands
            ]
            best_rmsds.append(min(rmsds))
        if best_rmsds:
            arr = np.asarray(best_rmsds, dtype=np.float64)
            summary["best_of_K"] = {
                "n_scored": int(len(arr)),
                "group": "O(3)xS_N(Z)" if args.allow_reflection else "SO(3)xS_N(Z)",
                "median_A": round(float(np.median(arr)), 4),
                "p90_A": round(float(np.percentile(arr, 90)), 4),
                "rate_le_1_0": round(float(np.mean(arr <= 1.0)), 4),
                "rate_le_0_5": round(float(np.mean(arr <= 0.5)), 4),
            }

    if args.rdkit:
        ref_smi = {}
        for t, r in refs.items():
            smi, ok, _ = rdkit_perceive_smiles(
                r["symbols"],
                np.asarray(r.get("coords") or r.get("coords_relaxed"), dtype=np.float64),
                isomeric=args.isomeric,
            )
            if ok and smi is not None:
                ref_smi[t] = smi
        n_ok, n_scored_cands, n_hit_cands, n_hit_targets = 0, 0, 0, 0
        for t, cands in by_target.items():
            tgt_hit = False
            for c in cands:
                smi, ok, _ = rdkit_perceive_smiles(
                    c["symbols"],
                    np.asarray(c["coords"], dtype=np.float64),
                    charge=int(c.get("charge", 0)),
                    isomeric=args.isomeric,
                )
                if ok:
                    n_ok += 1
                if t in ref_smi:
                    n_scored_cands += 1
                    if ok and smi == ref_smi[t]:
                        n_hit_cands += 1
                        tgt_hit = True
            if tgt_hit:
                n_hit_targets += 1
        summary["rdkit"] = {
            "isomeric_smiles": bool(args.isomeric),
            "n_structures": len(all_structs),
            "n_perceivable_refs": len(ref_smi),
            "valence_valid_rate": round(n_ok / max(len(all_structs), 1), 4),
            "per_candidate_exact_match_rate": round(n_hit_cands / max(n_scored_cands, 1), 4) if n_scored_cands else None,
            "any_in_K_match_all_targets": round(n_hit_targets / max(len(by_target), 1), 4),
            "any_in_K_match_perceivable_targets": round(n_hit_targets / max(len(ref_smi), 1), 4) if ref_smi else None,
        }

    if args.imos:
        darea = []
        for line in open(args.imos, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            c_exact = r.get("area_imos_A2") or r.get("ccs_imos_A2") or r.get("ccs_imos_relaxed_A2")
            c_obs = r.get("area_obs_A2") or r.get("area_cond_A2") or r.get("ccs_obs_A2") or r.get("ccs_cond")
            if c_exact is not None and c_obs is not None:
                darea.append(abs(float(c_exact) - float(c_obs)))
        if darea:
            arr = np.asarray(darea, dtype=np.float64)
            summary["exact_imos"] = {
                "n": int(len(arr)),
                "median_abs_err_A2": round(float(np.median(arr)), 4),
                "mean_abs_err_A2": round(float(np.mean(arr)), 4),
                "p90_abs_err_A2": round(float(np.percentile(arr, 90)), 4),
                "frac_le_1A2": round(float(np.mean(arr <= 1.0)), 4),
            }

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
