#!/usr/bin/env python3
"""Cross-instrument DMA-MS to IMoS v1.12 linear calibration and test-peak mapping.

Fits `Omega_IMoS = a * Omega_DMA + b` strictly on the 17 single-peak training
cations (`split_role == "train_overlap_cation"`), computes leave-one-composition-out
cross-validation (LOCO CV) errors, and maps the nine excluded test peaks onto
the calculated area scale used for training (Methods, Fig. S8, Table S7).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from area2atom.data import SYM2Z


def fit_linear_calibration(x: np.ndarray, y: np.ndarray) -> dict:
    A = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = a * x + b
    resid = y - pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse = float(np.sqrt(ss_res / max(len(x) - 2, 1)))
    mae = float(np.mean(np.abs(resid)))

    loo_err = []
    for i in range(len(x)):
        m = np.ones(len(x), dtype=bool)
        m[i] = False
        (ai, bi), *_ = np.linalg.lstsq(np.vstack([x[m], np.ones(m.sum())]).T, y[m], rcond=None)
        loo_err.append(float(ai * x[i] + bi - y[i]))
    loo_arr = np.asarray(loo_err, dtype=np.float64)
    return dict(
        a=round(float(a), 5),
        b=round(float(b), 4),
        r2=round(float(r2), 4),
        rmse_A2=round(rmse, 3),
        mae_A2=round(mae, 3),
        loco_rmse_A2=round(float(np.sqrt(np.mean(loo_arr**2))), 3),
        loco_mae_A2=round(float(np.mean(np.abs(loo_arr))), 3),
        loco_median_A2=round(float(np.median(np.abs(loo_arr))), 3),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate measured nitrogen DMA-MS areas to the IMoS scale.")
    ap.add_argument("--exp-json", default="data/experimental_dma_ms_peaks.json")
    ap.add_argument("--calib-imos", default="data/experimental_dma_ms_calib17_imos.json")
    ap.add_argument("--out", required=True, help="Output calibrated test-peak targets JSON.")
    args = ap.parse_args()

    exp = json.load(open(args.exp_json, encoding="utf-8"))
    imos_ref = json.load(open(args.calib_imos, encoding="utf-8"))

    cal_x, cal_y = [], []
    for p in exp["peaks"]:
        if p["split_role"] == "train_overlap_cation" and p["component"] == "Single":
            if p["peak_id"] in imos_ref:
                cal_x.append(float(p["area_dma_exp_A2"]))
                cal_y.append(float(imos_ref[p["peak_id"]]))

    fit = fit_linear_calibration(np.asarray(cal_x), np.asarray(cal_y))
    a, b = fit["a"], fit["b"]

    targets = []
    for p in exp["peaks"]:
        if p["split_role"] == "train_overlap_cation":
            continue
        syms = p["symbols"]
        targets.append(
            dict(
                split="experimental_test",
                target=p["peak_id"],
                composition=p["cluster_label"],
                symbols=syms,
                atom_types=[SYM2Z[s] for s in syms],
                area_dma_exp_A2=float(p["area_dma_exp_A2"]),
                area_obs_A2=round(float(a * float(p["area_dma_exp_A2"]) + b), 3),
                charge=int(p["charge"]),
                role=p["split_role"],
            )
        )

    payload = dict(n_calibration_points=len(cal_x), fit=fit, targets=targets)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(
        f"Fit (n={len(cal_x)}): Omega_IMoS = {a:.4f} * Omega_DMA + {b:.3f} "
        f"(R^2={fit['r2']}, RMSE={fit['rmse_A2']} A^2, LOCO MAE={fit['loco_mae_A2']} A^2)"
    )
    print(f"Mapped {len(targets)} excluded experimental peaks -> {args.out}")


if __name__ == "__main__":
    main()
