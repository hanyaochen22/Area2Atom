#!/usr/bin/env python3
"""One-minute quickstart demonstration of Area2Atom on Au7+ mobility peaks.

Generates 32 candidates at each of two calibrated collision areas for Au7+
(103.9 A^2 favouring compact cages and 107.0 A^2 favouring planar wheels),
reports out-of-plane thickness z_rms and overlap counts, and exports XYZ files.

Usage:
    python scripts/demo.py --ckpt checkpoints/area2atom_clusters.pt --out-dir outputs/demo_au7
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from area2atom.data import SYM2Z, parse_formula_to_symbols, write_xyz
from area2atom.metrics import overlap_census, shape_descriptors
from area2atom.sampler import Area2AtomSampler, make_sampling_batch


def main() -> None:
    ap = argparse.ArgumentParser(description="Area2Atom 1-minute quickstart demo on Au7+.")
    ap.add_argument("--ckpt", required=True, help="Path to area2atom_clusters.pt checkpoint.")
    ap.add_argument("--k", type=int, default=32, help="Number of candidates per area (default: 32).")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--eta", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20260531)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="outputs/demo_au7")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device(args.device)
    sampler = Area2AtomSampler(args.ckpt, device=dev)

    syms = parse_formula_to_symbols("Au7")
    targets = [
        dict(
            target="Au7_compact_peak",
            composition="Au7",
            symbols=syms,
            atom_types=[SYM2Z[s] for s in syms],
            area_obs_A2=103.9,
        ),
        dict(
            target="Au7_planar_peak",
            composition="Au7",
            symbols=syms,
            atom_types=[SYM2Z[s] for s in syms],
            area_obs_A2=107.0,
        ),
    ]

    t0 = time.time()
    batch = make_sampling_batch(targets, args.k, dev)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    coords_all = sampler.sample(
        batch["zf"],
        batch["bv"],
        batch["B"],
        batch["n_atoms_total"],
        batch["area"],
        steps=args.steps,
        cfg_scale=1.0,
        gen=gen,
        eta=args.eta,
    ).cpu().numpy()
    wall = time.time() - t0

    print(
        f"Generated {len(targets) * args.k} Au7 candidates on {dev} in {wall:.2f} s "
        f"({wall / (len(targets) * args.k):.3f} s/candidate)"
    )

    off = 0
    for tgt in targets:
        n = len(syms)
        frames = []
        z_rms_vals = []
        structs = []
        for j in range(args.k):
            xyz = coords_all[off : off + n]
            off += n
            sd = shape_descriptors(xyz)
            z_rms_vals.append(sd["z_rms"])
            structs.append((syms, xyz))
            frames.append(
                (syms, xyz, f"{tgt['target']} cand={j} area={tgt['area_obs_A2']:.1f} z_rms={sd['z_rms']:.3f}")
            )
        census = overlap_census(structs, threshold_A=0.5)
        planar_frac = 100.0 * float(np.mean(np.array(z_rms_vals) < 0.20))
        xyz_path = os.path.join(args.out_dir, f"{tgt['target']}_k{args.k}.xyz")
        write_xyz(xyz_path, frames)
        print(
            f"  {tgt['target']:18s} (area={tgt['area_obs_A2']:5.1f} A^2) | "
            f"median z_rms={np.median(z_rms_vals):.3f} A | planar (<0.20 A)={planar_frac:5.1f}% | "
            f"overlaps={census['n_overlaps']}/{args.k} -> {xyz_path}"
        )


if __name__ == "__main__":
    main()
