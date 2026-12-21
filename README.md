# Area2Atom

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25469348.svg)](https://doi.org/10.5281/zenodo.25469348)
[![Data & Checkpoints DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25468979.svg)](https://doi.org/10.5281/zenodo.25468979)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Atomic structures from a formula and an area.**

Area2Atom is an $E(3)$-equivariant flow-matching framework that generates three-dimensional atomic structures directly from a chemical formula and a single global collision cross-section (collision area), without requiring a predefined bond map. Given randomly placed atoms, a 4.03-million-parameter equivariant network updates atomic positions over 40 steps (~0.04 s per candidate, or 1.2 s for 32 candidates on one NVIDIA RTX 3080 Ti GPU). Using the same architecture, we train separate models for inorganic clusters (3–19 atoms across 48 elements) and organic molecules (10–22 atoms from QM9).

---

## Key Capabilities & Benchmark Highlights

- **Symmetry-Aligned Flow Matching ($SO(3) \times S_N(Z)$)**: Aligning each reference geometry to the initial Gaussian cloud over proper rotations and permutations of identical atoms lowers training loss after 1,000 steps from `2.13` (unaligned) and `0.91` (rotation only) to `0.13`, and reduces coordinate error from `0.98 Å` and `0.27 Å` to `0.13 Å` (Fig. 2a,b).
- **Early-Step Stochastic Perturbations ($\eta = 0.35$)**: Small random displacements for $t_k \ge 0.08$ eliminate identical-atom overlaps (`1.2% → 0%` across 510 validation candidates) while preserving high geometric fidelity before deterministic second-order Heun refinement for $t_k < 0.08$ (Fig. 2c,d).
- **Inorganic Clusters (113 Test Structures, 17 Unseen Formulas)**:
  - **92.0%** (104/113) contain a match within `1.0 Å` among 32 candidates (median RMSD `0.28 Å`; median bond similarity `0.98`).
  - Reference-free screening with MACE-MPA-0 and IMoS v1.12 retains a match among the top three for **54.0%** (raw) / **49.6%** (relaxed) of test targets (Table S3).
  - Independent ORCA DFT verification across 30 non-training clusters places **90%** (27/30) within `+0.10 eV` and **83%** (25/30) within `+27 meV` of the reference energy, outperforming a 200-start MACE-MPA-0 blind search verified across all 240/240 top-eight IMoS simulations at 11× lower per-target screening time (Fig. 3, Tables S5–S6).
- **Measured Ion-Mobility Peaks Without Retraining**:
  - Resolves compact cage vs. planar wheel candidates for two measured $\text{Au}_7^+$ mobility peaks (`ΔE = 354 meV`) and identifies a shared cage motif for closely spaced $\text{Au}_8\text{Ag}^+$ peaks (Fig. 4a,b).
  - Generalizes with zero retraining to published $\text{Cu}_5\text{O}_4^+$ and 17 $\text{Cu}_n\text{O}_m^+$ mobility peaks (`MAE = 1.31 Å²`, Fig. 4c, Fig. S9) and recovers the published $\text{Au}_7^+$ wheel within `0.09 Å` prior to refinement.
- **Organic Molecules Without a Bond Map (636 QM9 Test Molecules, 60 Unseen Formulas)**:
  - **90.6%** match within `1.0 Å` among 32 candidates (median RMSD `0.60 Å`; IMoS area $R^2 = 0.98$, median error `0.84 Å²`).
  - Supplying collision area enriches exact stereochemistry-sensitive molecular bonding patterns **2.62-fold** per candidate over composition alone (`4.56%` vs. `1.74%`, $P < 10^{-4}$; Fig. 5, Table S4).
- **Fixed-Composition Area Sweeps**: Varying the prescribed area at fixed composition smoothly reshapes $\text{Au}_7^+$ (cages to planar wheels), $\text{Si}_{18}^+$ (compact to elongated), and $\text{C}_7\text{H}_8$ (cages, toluene, open chains) with IMoS area agreement $R^2 = 0.99$ (Fig. 6).

---

## Installation

Python $\ge 3.10$ and PyTorch $\ge 2.1$ are required. `Area2Atom` uses pure-PyTorch `index_add_` reductions and **does not require `torch-scatter`**.

```bash
git clone https://github.com/hanyaochen22/Area2Atom.git
cd Area2Atom
pip install -e .
```

Or create a Conda environment including optional RDKit chemistry checks:

```bash
conda env create -f environment.yml
conda activate area2atom
```

Optional extras for RDKit bond checks, MACE-MPA-0 screening, and tests:

```bash
pip install -e ".[chemistry,screening,dev]"
```

Verify installation with the automated T1–T7 integrity and equivariance suite:

```bash
python -m unittest discover -s tests -v
```

---

## One-Minute Quickstart

Download `02a_Checkpoint_Area2Atom_Clusters.tar.gz` from the accompanying Zenodo archive ([doi:10.5281/zenodo.25468979](https://doi.org/10.5281/zenodo.25468979); see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)) and extract `checkpoints/area2atom_clusters.pt` into `checkpoints/`.

### 1. Run the 1-minute $\text{Au}_7^+$ demo

```bash
python scripts/demo.py \
  --ckpt checkpoints/area2atom_clusters.pt \
  --out-dir outputs/demo_au7
```

This generates 32 candidates at each calibrated $\text{Au}_7^+$ peak area (`103.9 Å²` and `107.0 Å²`), reports out-of-plane thickness $z_{\text{rms}}$ and overlap counts, and writes multi-frame `.xyz` files ready for visualization.

### 2. Generate 3D structures for any formula and collision area

```bash
python scripts/sample.py \
  --ckpt checkpoints/area2atom_clusters.pt \
  --formula Au3Cu5 \
  --area 99.2 \
  --k 32 \
  --eta 0.35 \
  --steps 40 \
  --out outputs/Au3Cu5.jsonl \
  --xyz-dir outputs/xyz
```

### 3. Sweep the prescribed area at fixed composition (Fig. 6)

```bash
python scripts/sample.py \
  --ckpt checkpoints/area2atom_clusters.pt \
  --formula Au7 \
  --area-sweep 96 116 11 \
  --k 32 \
  --out outputs/Au7_sweep.jsonl \
  --xyz-dir outputs/xyz_sweep
```

### 4. Evaluate generated ensembles

```bash
python scripts/evaluate.py \
  --gen outputs/test_gen.jsonl \
  --ref datasets/clusters/benchmark_clusters_215_refs.jsonl \
  --out outputs/eval_summary.json
```

For organic molecules, add `--rdkit` (and `--isomeric` for stereochemistry-sensitive SMILES matching as in Table S4).

### 5. Train from scratch (area-conditioned or composition-only control)

```bash
# Area-conditioned model (800 epochs, uniform weights, ~10.1 h clusters / 8.3 h QM9 on one RTX 3080 Ti)
python scripts/train.py \
  --split datasets/clusters/clusters_train_split.pt \
  --out-dir runs/clusters \
  --tag area2atom_clusters \
  --epochs 800

# Composition-only control (--cfg-dropout 1.0; evaluate with --cfg 0.0)
python scripts/train.py \
  --split datasets/clusters/clusters_train_split.pt \
  --out-dir runs/clusters_componly \
  --tag area2atom_clusters_componly \
  --cfg-dropout 1.0 \
  --epochs 800
```

---

## Repository Structure

```text
Area2Atom/
├── area2atom/
│   ├── model.py              # 4.03M E(3)-equivariant flow-matching network
│   ├── align.py              # Exact SO(3) x S_N(Z) rotation + Jonker-Volgenant alignment
│   ├── losses.py             # LogitNormal schedule, time-weighted MSE, t-gated repulsion
│   ├── sampler.py            # 40-step stochastic (eta=0.35) + Heun + final landing sampler
│   ├── metrics.py            # Exact RMSD, bond Jaccard, shape descriptors, overlaps, RDKit, bootstrap
│   ├── data.py               # Canonical formula zero-leakage guard, normalization, SDF/XYZ I/O
│   └── surrogate.py          # 3-seed GNN collision-area predictor (Fig. 5b & Table S4)
├── scripts/
│   ├── demo.py               # 1-minute Au7+ quickstart demonstration
│   ├── sample.py             # Single-target, manifest batch, area-noise, and area-sweep generation
│   ├── train.py              # Training for area-conditioned and composition-only models
│   ├── evaluate.py           # RMSD, overlap census, RDKit SMILES, and IMoS discrepancy evaluation
│   ├── build_dataset.py      # Formula-disjoint zero-leakage split builder
│   ├── calibrate_dma_to_imos.py  # Linear cross-instrument calibration + LOCO CV
│   └── screen_candidates.py  # Optional GPU MACE-MPA-0 relaxation + joint energy/area ranking
├── data/                     # Lightweight metadata & Data 1 split manifest (full archives on Zenodo)
├── tests/
│   └── test_area2atom.py     # Automated T1–T7 integrity and E(3)-equivariance verification suite
├── DATA_AVAILABILITY.md
├── REPRODUCIBILITY.md
├── CITATION.cff
└── LICENSE
```

---

## Pretrained Checkpoints, Datasets & Source Data

Pretrained checkpoints, all 4,190 curated inorganic cluster coordinates, the 4,095-molecule QM9 benchmark, experimental nitrogen collision areas, ORCA DFT assessment structures, the 240/240 exact IMoS blind-search verification ledger, and source data for Figs. 1–6 and S1–S12 are publicly archived on Zenodo at [https://doi.org/10.5281/zenodo.25468979](https://doi.org/10.5281/zenodo.25468979) (all-versions concept DOI: [https://doi.org/10.5281/zenodo.25468978](https://doi.org/10.5281/zenodo.25468978); see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)).

---

## Citation

If you use Area2Atom in your work, please cite the accompanying manuscript (see [CITATION.cff](CITATION.cff)):

> Han, Y., Mu, J., He, L., Du, Q. & Feng, J. Atomic structures from a formula and an area. (2026).

## Licence

Released under the [MIT Licence](LICENSE).
