#!/usr/bin/env python3
"""Generate 3D atomic structures from composition and collision area with Area2Atom.

Supported modes
---------------
1. Single target:
       python scripts/sample.py --ckpt checkpoints/area2atom_clusters.pt \
           --formula Au7 --area 107.0 --k 32 --out outputs/Au7_gen.jsonl --xyz-dir outputs/xyz
2. Batch manifest (JSON containing a `targets` list):
       python scripts/sample.py --ckpt checkpoints/area2atom_clusters.pt \
           --targets data/examples/au7_two_peaks_example.json --k 32 --out outputs/au7_peaks.jsonl
3. Fixed-composition area sweep (as in Fig. 6):
       python scripts/sample.py --ckpt checkpoints/area2atom_clusters.pt \
           --formula Au7 --area-sweep 96 116 11 --k 32 --out outputs/au7_sweep.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from area2atom.data import SYM2Z, parse_formula_to_symbols, write_xyz
from area2atom.sampler import (
    DEFAULT_STEPS,
    ETA_T_MIN,
    Area2AtomSampler,
    make_sampling_batch,
    perturb_area,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample 3D atomic structures with Area2Atom.")
    ap.add_argument("--ckpt", required=True, help="Path to trained checkpoint (.pt).")
    ap.add_argument("--which", default="ema", choices=["ema", "model"])
    ap.add_argument("--targets", default=None, help="JSON manifest containing a `targets` list.")
    ap.add_argument("--formula", default=None, help="Chemical formula (e.g., Au7, Au3Cu5, C7H8).")
    ap.add_argument("--area", type=float, default=None, help="Target collision area in A^2 (with --formula).")
    ap.add_argument(
        "--area-sweep",
        nargs=3,
        type=float,
        metavar=("MIN_A2", "MAX_A2", "NUM_POINTS"),
        default=None,
        help="Generate independent ensembles across linearly spaced areas (with --formula).",
    )
    ap.add_argument("--k", type=int, default=32, help="Candidates per target (default: 32).")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--eta", type=float, default=0.35, help="Early-step perturbation strength (0.0 = deterministic).")
    ap.add_argument("--cfg", type=float, default=1.0, help="Guidance scale (0.0 for composition-only controls).")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260531)
    ap.add_argument("--seed-key", default=None, help="Fixed key for paired random seeds across runs.")
    ap.add_argument(
        "--area-noise-sigma",
        type=float,
        default=0.0,
        help="Relative multiplicative Gaussian area noise (e.g. 0.03 = 3%%).",
    )
    ap.add_argument("--area-noise-mode", default="target", choices=["target", "candidate"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="Output JSONL path.")
    ap.add_argument("--xyz-dir", default=None, help="Optional directory for multi-frame XYZ export.")
    args = ap.parse_args()

    if args.targets:
        raw = json.load(open(args.targets, encoding="utf-8"))
        if isinstance(raw, dict) and "targets" in raw:
            targets = raw["targets"]
        elif isinstance(raw, dict):
            targets = [dict(split=k.split("/")[0], target=k.split("/")[-1], **v) for k, v in raw.items()]
        else:
            targets = list(raw)
    elif args.formula and args.area_sweep is not None:
        lo, hi, npts = args.area_sweep[0], args.area_sweep[1], int(round(args.area_sweep[2]))
        syms = parse_formula_to_symbols(args.formula)
        z_list = [SYM2Z[s] for s in syms]
        targets = [
            dict(
                split="area_sweep",
                target=f"{args.formula}_area{val:.1f}",
                composition=args.formula,
                symbols=syms,
                atom_types=z_list,
                area_obs_A2=float(val),
            )
            for val in np.linspace(lo, hi, npts)
        ]
    elif args.formula and args.area is not None:
        syms = parse_formula_to_symbols(args.formula)
        targets = [
            dict(
                split="adhoc",
                target=args.formula,
                composition=args.formula,
                symbols=syms,
                atom_types=[SYM2Z[s] for s in syms],
                area_obs_A2=float(args.area),
            )
        ]
    else:
        raise SystemExit("Provide --targets <manifest.json>, or --formula with --area or --area-sweep.")

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    sampler = Area2AtomSampler(args.ckpt, device=dev, which=args.which)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    if args.xyz_dir:
        os.makedirs(args.xyz_dir, exist_ok=True)

    t_start = time.time()
    n_done = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for c0 in range(0, len(targets), args.chunk):
            chunk = targets[c0 : c0 + args.chunk]
            batch = make_sampling_batch(chunk, args.k, dev)
            batch["area"] = perturb_area(
                batch["area"],
                n_targets=len(chunk),
                k=args.k,
                sigma=args.area_noise_sigma,
                mode=args.area_noise_mode,
                seed=args.seed,
                chunk_idx=c0,
            )
            key = f"{args.seed}|{c0}|{os.path.basename(args.ckpt)}|{args.seed_key or args.out}"
            seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16) % (2**63 - 1)
            gen = torch.Generator(device=dev).manual_seed(seed)

            x = sampler.sample(
                batch["zf"],
                batch["bv"],
                batch["B"],
                batch["n_atoms_total"],
                batch["area"],
                steps=args.steps,
                cfg_scale=args.cfg,
                gen=gen,
                eta=args.eta,
            )
            xc = x.cpu().numpy()
            off = 0
            for t in chunk:
                syms = t["symbols"]
                n = len(syms)
                area_val = float(t.get("area_obs_A2", t.get("ccs_obs_A2")))
                xyz_frames = []
                for j in range(args.k):
                    coords = xc[off : off + n]
                    off += n
                    fh.write(
                        json.dumps(
                            dict(
                                split=t.get("split", "test"),
                                target=t["target"],
                                composition=t.get("composition", ""),
                                k=j,
                                area_cond_A2=area_val,
                                n_atoms=n,
                                symbols=syms,
                                coords=[[float(v) for v in row] for row in coords],
                                steps=args.steps,
                                cfg=args.cfg,
                                eta=args.eta,
                                eta_t_min=ETA_T_MIN,
                                area_noise_sigma=args.area_noise_sigma,
                                area_noise_mode=args.area_noise_mode,
                            )
                        )
                        + "\n"
                    )
                    xyz_frames.append((syms, coords, f"{t['target']} cand={j} area={area_val:.2f}"))
                if args.xyz_dir:
                    xyz_path = os.path.join(args.xyz_dir, f"{t['target']}_k{args.k}.xyz")
                    write_xyz(xyz_path, xyz_frames)
                n_done += 1
            fh.flush()
            print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{len(targets)} targets done", flush=True)

    wall = time.time() - t_start
    print(f"Finished {len(targets)} targets x K={args.k} in {wall:.2f} s ({wall / max(len(targets), 1):.3f} s/target)")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
