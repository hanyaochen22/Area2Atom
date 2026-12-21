#!/usr/bin/env python3
"""Train Area2Atom on a zero-leakage formula-disjoint dataset split.

Examples
--------
Inorganic cluster model (800 epochs, uniform weights):
    python scripts/train.py --split data/metal_train_split.pt --out-dir runs/clusters --tag clusters --epochs 800

Organic molecule model (identical architecture, QM9 split):
    python scripts/train.py --split data/qm9_train_split.pt --out-dir runs/qm9 --tag qm9 --epochs 800

Composition-only control (withholds collision area throughout training):
    python scripts/train.py --split data/metal_train_split.pt --out-dir runs/clusters_componly \
        --tag clusters_componly --cfg-dropout 1.0 --epochs 800
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from area2atom.align import align_batch
from area2atom.data import (
    assert_zero_leakage,
    collate_batch,
    compute_normalization_stats,
)
from area2atom.losses import (
    REPULSION_R0_A,
    REPULSION_T_GATED,
    REPULSION_WEIGHT,
    compute_boltzmann_weights,
    repulsion_penalty,
    sample_t,
)
from area2atom.model import COORD_SCALE, Area2Atom, center_coords


def random_rotation(
    B: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample uniform proper rotations R in SO(3) (det = +1)."""
    if gen is None:
        a = torch.randn(B, 3, 3, device=device, dtype=dtype)
    else:
        a = torch.randn(B, 3, 3, device=device, dtype=dtype, generator=gen)
    q, r = torch.linalg.qr(a)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * torch.sign(d).unsqueeze(-2)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q = q.clone()
    q[:, :, 0] = q[:, :, 0] * flip[:, None]
    return q


def graph_mean(per_atom: torch.Tensor, bv: torch.Tensor, B: int) -> torch.Tensor:
    out = torch.zeros(B, device=per_atom.device, dtype=per_atom.dtype)
    cnt = torch.zeros(B, device=per_atom.device, dtype=per_atom.dtype)
    out.index_add_(0, bv, per_atom)
    cnt.index_add_(0, bv, torch.ones_like(per_atom))
    return out / cnt.clamp(min=1.0)


def update_ema(
    ema_state: dict[str, torch.Tensor],
    model: Area2Atom,
    decay: float = 0.999,
) -> None:
    """Apply EMA strictly to learnable parameters; copy buffers verbatim."""
    param_names = {k for k, _ in model.named_parameters()}
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in param_names:
                ema_state[k].mul_(decay).add_((1.0 - decay) * v.detach().float())
            else:
                ema_state[k].copy_(v.detach())


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Area2Atom.")
    ap.add_argument("--split", required=True, help="Path to train_split.pt.")
    ap.add_argument("--out-dir", required=True, help="Output directory for ckpt/ and logs/.")
    ap.add_argument("--tag", default="area2atom", help="Run tag.")
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260531)
    ap.add_argument("--boltzmann", action="store_true", help="Optional Boltzmann reweighting.")
    ap.add_argument("--charge-only", action="store_true", help="Keep dft_charge == 1 subset only.")
    ap.add_argument("--init", default=None, help="Optional checkpoint for fine-tuning.")
    ap.add_argument("--cfg-dropout", type=float, default=0.15, help="Area dropout probability (1.0 = composition-only).")
    ap.add_argument("--repulsion-weight", type=float, default=REPULSION_WEIGHT)
    ap.add_argument("--repulsion-r0", type=float, default=REPULSION_R0_A)
    ap.add_argument("--strict-cutoff-mask", action="store_true", help="Explicitly zero RBF envelope for d >= 15 A.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps", type=int, default=10**9)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    ckpt_dir = os.path.join(args.out_dir, "ckpt")
    log_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    logf = open(os.path.join(log_dir, f"train_{args.tag}.log"), "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{args.tag} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    data = torch.load(args.split, weights_only=False)
    train, val, test = data["train"], data["val"], data.get("test", [])
    leak_info = assert_zero_leakage(train, val, test)
    log(f"ZERO-LEAKAGE PASS: {leak_info}")

    if args.charge_only:
        train = [r for r in train if int(r.get("dft_charge", 0)) == 1]
        log(f"charge-only subset: {len(train)} structures")

    if args.boltzmann:
        train, w_np, dropped = compute_boltzmann_weights(train)
        n_eff = float(w_np.sum() ** 2 / (w_np**2).sum())
        log(f"Boltzmann weighting: kept {len(train)} (dropped {dropped}), N_eff={n_eff:.1f}")
    else:
        w_np = np.ones(len(train), dtype=np.float64)
    weights = torch.tensor(w_np, dtype=torch.float32)

    stage1_sd, ref_stats = None, None
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        stage1_sd = ck.get("ema") or ck.get("model") or ck
        ref_stats = {
            k: float(stage1_sd[k])
            for k in ("ccs_mean", "ccs_std", "shape_mean", "shape_std")
        }
        cm, cs, sm, ss = (
            ref_stats["ccs_mean"],
            ref_stats["ccs_std"],
            ref_stats["shape_mean"],
            ref_stats["shape_std"],
        )
        log(f"Init checkpoint: locking normalization buffers {ref_stats}")
    else:
        cm, cs, sm, ss = compute_normalization_stats(train)
        log(f"Normalization (train-only): area={cm:.4f}+-{cs:.4f} | shape={sm:.5f}+-{ss:.5f}")

    model = Area2Atom(
        area_mean=cm,
        area_std=cs,
        shape_mean=sm,
        shape_std=ss,
        strict_cutoff_mask=args.strict_cutoff_mask,
    ).to(dev)

    if args.init and stage1_sd is not None and ref_stats is not None:
        model.load_state_dict(stage1_sd, strict=True)
        for k, expected in ref_stats.items():
            got = float(getattr(model, k))
            if abs(expected - got) > 1e-9 * max(1.0, abs(expected)):
                raise AssertionError(f"Normalization buffer drift on {k}: {expected} vs {got}")

    log(f"Model Area2Atom | {model.n_params() / 1e6:.3f}M params | epochs={args.epochs} batch={args.batch} lr={args.lr:g}")

    with open(os.path.join(ckpt_dir, f"config_{args.tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                tag=args.tag,
                params=int(model.n_params()),
                epochs=args.epochs,
                batch=args.batch,
                lr=args.lr,
                warmup=args.warmup,
                seed=args.seed,
                boltzmann=args.boltzmann,
                charge_only=args.charge_only,
                init=args.init,
                n_train=len(train),
                n_val=len(val),
                area_mean=cm,
                area_std=cs,
                shape_mean=sm,
                shape_std=ss,
                coord_scale=COORD_SCALE,
                cfg_dropout=args.cfg_dropout,
                repulsion_weight=args.repulsion_weight,
                repulsion_r0_A=args.repulsion_r0,
                repulsion_t_gated=bool(REPULSION_T_GATED),
                strict_cutoff_mask=bool(args.strict_cutoff_mask),
            ),
            fh,
            indent=2,
        )

    param_names = {k for k, _ in model.named_parameters()}
    ema = {
        k: (v.detach().clone().float() if k in param_names else v.detach().clone())
        for k, v in model.state_dict().items()
    }
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def lr_at(ep: int) -> float:
        if ep < args.warmup:
            return args.lr * (ep + 1) / max(args.warmup, 1)
        p = (ep - args.warmup) / max(args.epochs - args.warmup, 1)
        return 0.5 * args.lr * (1.0 + math.cos(math.pi * p))

    def loss_step(
        dataset: list[dict],
        batch_idx: list[int],
        ww: torch.Tensor,
        fixed_gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        batch = [dataset[i] for i in batch_idx]
        b = collate_batch(batch, dev)
        B = b["z"].shape[0]
        n_atoms = b["n"]
        keep = b["mask"].reshape(-1) > 0.5
        z = b["z"].reshape(-1)[keep]
        x0_A = b["pos"].reshape(-1, 3)[keep]
        bv = torch.arange(B, device=dev).repeat_interleave(n_atoms)
        x0 = center_coords(x0_A, bv, B) / COORD_SCALE

        if fixed_gen is not None:
            t = sample_t(B, dev, gen=fixed_gen)
            eps = torch.randn(x0.shape, device=dev, generator=fixed_gen)
            drop = torch.rand(B, device=dev, generator=fixed_gen) < args.cfg_dropout
            R = random_rotation(B, dev, dtype=x0.dtype, gen=fixed_gen)
        else:
            t = sample_t(B, dev)
            eps = torch.randn_like(x0)
            drop = torch.rand(B, device=dev) < args.cfg_dropout
            R = random_rotation(B, dev, dtype=x0.dtype)

        x0r = center_coords(torch.einsum("ni,nij->nj", x0, R[bv]), bv, B)
        eps = center_coords(eps, bv, B)
        x0r, z_al = align_batch(x0r, eps, bv, n_atoms, z)

        t_atom = t.repeat_interleave(n_atoms)
        xt = (1.0 - t_atom).unsqueeze(-1) * x0r + t_atom.unsqueeze(-1) * eps
        out = model(z=z_al, pos=xt, batch=bv, t=t, area=b["area"], area_drop=drop)

        per = graph_mean((out - x0r).pow(2).sum(-1), bv, B)
        lam = torch.clamp(1.0 / t.pow(2), max=10.0)
        loss = (ww * lam * per).sum() / ww.sum().clamp(min=1.0)

        if args.repulsion_weight > 0.0:
            n = out.size(0)
            idx_e = torch.arange(n, device=dev)
            sr = idx_e.repeat_interleave(n)
            ds = idx_e.repeat(n)
            keep_e = (sr != ds) & (bv[sr] == bv[ds])
            rep_g = repulsion_penalty(
                out, bv, sr[keep_e], ds[keep_e], n_atoms=n_atoms, batch_size=B, r0_A=args.repulsion_r0
            )
            if REPULSION_T_GATED:
                rep_g = (1.0 - t).pow(2) * rep_g
            loss = loss + args.repulsion_weight * ((ww * rep_g).sum() / ww.sum().clamp(min=1.0))
        return loss

    def eval_val(epoch_seed: int = 12345) -> float:
        g = torch.Generator(device=dev).manual_seed(epoch_seed)
        tot, nb = 0.0, 0
        for k in range(0, len(val), args.batch):
            idx = list(range(k, min(k + args.batch, len(val))))
            ww = torch.ones(len(idx), device=dev)
            for _ in range(4):
                tot += float(loss_step(val, idx, ww, fixed_gen=g))
                nb += 1
        return tot / max(nb, 1)

    t0 = time.time()
    step, best_val, ep = 0, float("inf"), 0
    stop = False
    for ep in range(args.epochs):
        model.train()
        lr_now = lr_at(ep)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        perm = torch.randperm(len(train))
        tot, nb = 0.0, 0
        for k in range(0, len(train), args.batch):
            idx = perm[k : k + args.batch].tolist()
            ww = weights[perm[k : k + args.batch]].to(dev)
            loss = loss_step(train, idx, ww)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model, decay=0.999)
            tot += float(loss)
            nb += 1
            step += 1
            if step >= args.max_steps:
                stop = True
                break

        model.eval()
        with torch.no_grad():
            vloss = eval_val()
        if vloss < best_val:
            best_val = vloss
            torch.save(
                dict(model=model.state_dict(), ema=ema, epoch=ep, val_loss=vloss, config=vars(args)),
                os.path.join(ckpt_dir, f"{args.tag}_best.pt"),
            )
        if ep % 10 == 0 or ep == args.epochs - 1:
            log(f"epoch {ep:4d} | train {tot / max(nb, 1):.5f} | val {vloss:.5f} | best {best_val:.5f}")
        if stop:
            break

    torch.save(
        dict(model=model.state_dict(), ema=ema, epoch=ep, val_loss=best_val, config=vars(args)),
        os.path.join(ckpt_dir, f"{args.tag}_final.pt"),
    )
    log(f"DONE best_val {best_val:.5f} | {(time.time() - t0) / 60:.2f} min | {step} steps | {ep + 1} epochs")
    logf.close()


if __name__ == "__main__":
    main()
