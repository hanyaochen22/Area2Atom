#!/usr/bin/env python3
"""Optional physics-based cluster screening with MACE-MPA-0 and collision areas.

Implements the exact cluster screening pipeline described in Methods:
  1. Relax generated candidates using MACE-MPA-0 with L-BFGS (fmax < 0.03 eV/A,
     maximum 250 steps).
  2. Retain the eight lowest-energy candidates per target and export PDB/JSONL
     inputs for external IMoS v1.12 collision-area calculations (IMoS is a
     third-party tool and is not bundled with this repository).
  3. Given calculated IMoS collision areas (`--imos-json`), rank the eight
     candidates by:
         score = Delta_E / 0.10 + (Omega_IMoS - Omega_obs)^2 / (2 * 1.5^2)
     and select the top three candidates per target.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np


def relax_with_mace(
    gen_jsonl: str,
    model_path: str,
    out_jsonl: str,
    fmax: float = 0.03,
    max_steps: int = 250,
    device: str = "cuda",
) -> None:
    from ase import Atoms
    from ase.optimize import LBFGS
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=model_path, device=device, default_dtype="float32")
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)) or ".", exist_ok=True)

    with open(out_jsonl, "w", encoding="utf-8") as out_fh:
        for line in open(gen_jsonl, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            atoms = Atoms(symbols=r["symbols"], positions=np.asarray(r["coords"], dtype=np.float64))
            atoms.calc = calc
            opt = LBFGS(atoms, logfile=None)
            converged = bool(opt.run(fmax=fmax, steps=max_steps))
            energy_eV = float(atoms.get_potential_energy())
            r_out = dict(r)
            r_out["coords_relaxed"] = atoms.get_positions().tolist()
            r_out["energy_eV"] = energy_eV
            r_out["mace_steps"] = int(opt.nsteps)
            r_out["mace_converged"] = converged
            out_fh.write(json.dumps(r_out) + "\n")
    print(f"Relaxed candidates saved -> {out_jsonl}")


def select_top3(
    relaxed_jsonl: str,
    imos_json: str,
    out_json: str,
    top_n_energy: int = 8,
    top_k_final: int = 3,
) -> None:
    imos_map = json.load(open(imos_json, encoding="utf-8"))
    by_tgt: dict[str, list[dict]] = defaultdict(list)
    for line in open(relaxed_jsonl, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            by_tgt[r["target"]].append(r)

    selected = {}
    for tgt, cands in sorted(by_tgt.items()):
        cands_e = sorted(cands, key=lambda c: float(c["energy_eV"]))[:top_n_energy]
        e_min = min(float(c["energy_eV"]) for c in cands_e)
        scored = []
        for c in cands_e:
            key = f"{tgt}/k{c['k']}"
            area_imos = imos_map.get(key)
            if area_imos is None:
                continue
            area_obs = float(c.get("area_cond_A2", c.get("ccs_cond")))
            dE = float(c["energy_eV"]) - e_min
            score = dE / 0.10 + ((float(area_imos) - area_obs) ** 2) / (2.0 * (1.5**2))
            scored.append(
                dict(
                    k=int(c["k"]),
                    energy_eV=float(c["energy_eV"]),
                    delta_E_eV=round(dE, 5),
                    area_imos_A2=round(float(area_imos), 3),
                    area_obs_A2=round(area_obs, 3),
                    joint_score=round(score, 5),
                    symbols=c["symbols"],
                    coords_relaxed=c["coords_relaxed"],
                )
            )
        scored.sort(key=lambda x: x["joint_score"])
        selected[tgt] = scored[:top_k_final]

    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(selected, fh, indent=2)
    print(f"Selected top-{top_k_final} candidates for {len(selected)} targets -> {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description="MACE-MPA-0 relaxation and joint energy/area screening.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rel = sub.add_parser("relax", help="Relax candidates with MACE-MPA-0.")
    p_rel.add_argument("--gen", required=True, help="Generated JSONL from scripts/sample.py.")
    p_rel.add_argument("--mace-model", required=True, help="Path to mace-mpa-0-medium.model.")
    p_rel.add_argument("--out", required=True, help="Output relaxed JSONL.")
    p_rel.add_argument("--fmax", type=float, default=0.03)
    p_rel.add_argument("--max-steps", type=int, default=250)
    p_rel.add_argument("--device", default="cuda")

    p_sel = sub.add_parser("rank", help="Rank top-8 candidates by joint MACE energy and IMoS area.")
    p_sel.add_argument("--relaxed", required=True, help="Relaxed JSONL from `relax`.")
    p_sel.add_argument("--imos-json", required=True, help="JSON mapping '<target>/k<idx>' -> IMoS area (A^2).")
    p_sel.add_argument("--out", required=True, help="Output JSON of top-3 selected candidates.")

    args = ap.parse_args()
    if args.cmd == "relax":
        relax_with_mace(args.gen, args.mace_model, args.out, args.fmax, args.max_steps, args.device)
    else:
        select_top3(args.relaxed, args.imos_json, args.out)


if __name__ == "__main__":
    main()
