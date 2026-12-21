# Reproducibility Guide

This guide maps every model checkpoint, protocol, and verification test in *Atomic structures from a formula and an area* to the corresponding modules and commands in `area2atom`.

---

## 1. Pretrained Checkpoints

| Manuscript Model | Training Settings | Zenodo Checkpoint |
|---|---|---|
| **Area2Atom (inorganic clusters)** | 800 epochs, uniform weights, `SO(3)×S_N(Z)` alignment, `t`-gated repulsion (`w = 2.0, r_0 = 0.8 Å`), 15% area dropout | `checkpoints/area2atom_clusters.pt` |
| **Area2Atom (organic QM9)** | Identical 4.03M architecture and hyperparameters trained on 3,019 QM9 molecules (800 epochs) | `checkpoints/area2atom_qm9.pt` |
| **Composition-only cluster control** | Identical split/schedule with `--cfg-dropout 1.0`; sampled strictly with `--cfg 0.0` (Table S4) | `checkpoints/area2atom_clusters_componly.pt` |
| **Composition-only QM9 control** | Identical split/schedule with `--cfg-dropout 1.0`; sampled strictly with `--cfg 0.0` (Table S4) | `checkpoints/area2atom_qm9_componly.pt` |
| **Cluster area predictor (3-seed GNN)** | Three independent seeds trained solely on inorganic clusters (Fig. 5b, Table S4) | `checkpoints/surrogate_cluster_3seed/seed_*/best.pt` |

---

## 2. Protocol Mapping (Methods ↔ Code)

- **Model architecture (`area2atom/model.py`)**: 5 `EquivBlock` layers (`52x0e + 20x1o + 8x1e + 10x2e`, `l_max = 2`, 48 Gaussian RBFs across 1–6 Å and 6–15 Å, 4,030,491 parameters). Coordinates are centred and normalized by `c_0 = 2.5 Å`. Dual collision-area inputs (`Omega` and `Omega / N^(2/3)`) enter every block via adaptive layer normalization, with a learned missing-value embedding for classifier-free guidance and composition-only evaluation.
- **Target alignment and training (`area2atom/align.py`, `area2atom/losses.py`, `scripts/train.py`)**: Flow time $t \sim \text{LogitNormal}(0, 1)$ mapped to `[0.002, 0.998]`. Proper rotation and same-element assignment (`SO(3) × S_N(Z)`) align each target to the initial Gaussian cloud before linear interpolation. Trained with AdamW (`lr = 3e-4`, batch size 32, 20-epoch linear warm-up, cosine decay, EMA decay 0.999).
- **40-step sampling (`area2atom/sampler.py`, `scripts/sample.py`)**: Power-law grid $t_k = (1 - k/40)^{1.5}$; stochastic perturbations (`eta = 0.35`) for $t_k \ge 0.08$, deterministic second-order Heun steps for $t_k < 0.08$, and final rescaling by `c_0 = 2.5 Å`.
- **Cluster physics screening (`scripts/screen_candidates.py`)**: GPU MACE-MPA-0 relaxation (L-BFGS, `fmax < 0.03 eV/Å`, max 250 steps), retaining the 8 lowest-energy structures for exact IMoS v1.12 simulations (`298 K N2`, `101,325 Pa`, TMLJ 4–6–12, charge `+1`, 3 orientations, $10^6$ gas molecules per orientation, seed 13), and selecting the top 3 via $\Delta E / 0.10 + (\Omega_{\text{IMoS}} - \Omega_{\text{obs}})^2 / (2 \times 1.5^2)$.
- **DFT verification**: ORCA 6.1.1 (`PBE/def2-SVP` geometry optimization followed by `PBE0/def2-TZVP` single-point energy, `RI-J`, `def2/J`, scalar-relativistic `def2-ECP` for heavy elements, unrestricted Kohn–Sham for open-shell systems). Third-party software (IMoS v1.12, ORCA 6.1.1, MACE-MPA-0 weights) must be obtained from their respective distributors.
- **Cross-instrument experimental calibration (`scripts/calibrate_dma_to_imos.py`)**:
  ```bash
  python scripts/calibrate_dma_to_imos.py \
    --exp-json data/experimental_dma_ms_peaks.json \
    --calib-imos data/experimental_dma_ms_calib17_imos.json \
    --out outputs/calibrated_9peaks.json
  ```

---

## 3. Automated Integrity and Equivariance Suite (T1–T7)

Run all unit tests (pure NumPy/SciPy geometry checks run everywhere; PyTorch + e3nn tests verify the neural network):

```bash
python -m unittest discover -s tests -v
```

| Test | Verification Target |
|---|---|
| `test_t1_param_count_and_buffers` | Exact parameter count (`4,030,491`) and persistent normalization buffers |
| `test_t2_exact_e3_equivariance` | Proper rotations, reflections, and translations in `float32` (`< 1e-4 Å`) and `float64` (`< 1e-10 Å`) |
| `test_t3_batch_isolation` | Zero cross-graph leakage (`< 1e-6 Å`) and self-perturbation response (`> 0.1 Å`) |
| `test_t4_zero_leakage_canonical_guard` | Rejects reordered and charge-tagged composition aliases across splits |
| `test_t5_missing_area_embedding_consistency` | Exact match between `sampler.uncond()` and `model(..., area_drop=True)` |
| `test_t6_alignment_equivariance_and_invariants` | Proper rotation (`det = +1`), preserved distance spectrum, and exact $SO(3)$ equivariance (`< 1e-10 Å`) |
| `test_t7_schedule_repulsion_and_sampling` | LogitNormal schedule span, `0.8 Å` repulsion cutoff, and zero-mean stochastic generation |
