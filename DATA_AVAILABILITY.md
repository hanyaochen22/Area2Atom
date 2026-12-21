# Data and Checkpoint Availability

## 1. Bundled Directly in This GitHub Repository (`data/`)

Lightweight metadata and split manifests required to inspect formula partitions, verify zero composition overlap, and run cross-instrument calibration are included in `data/`:

| File | Description | Records |
|---|---|---|
| `data/Supplementary_Data_1_Split_Manifest.csv` | Official Data 1 split allocation for all 723 canonical chemical formulas (inorganic clusters and organic QM9 molecules) | 723 formulas |
| `data/corpus_clusters_metadata.csv` | Curated inorganic cluster collection metadata (formula, atom count, DFT charge/multiplicity, DFT functional/basis, spin purity flag) | 4,191 initial (4,190 curated) |
| `data/experimental_dma_ms_peaks.json` | Ambient-nitrogen DMA-MS experimental peak positions and FWHMs (5-measurement means ± s.d.) | 36 peaks (17 calibration singlets, 9 excluded test peaks) |
| `data/experimental_dma_ms_calib17_imos.json` | Lowest-energy training-set IMoS v1.12 collision areas for the 17 calibration cations | 17 ions |
| `data/examples/au7_two_peaks_example.json` | Minimal two-peak $\text{Au}_7^+$ example manifest for `scripts/sample.py` | 2 targets |

---

## 2. Full Zenodo Deposit ([doi:10.5281/zenodo.25468979](https://doi.org/10.5281/zenodo.25468979))

All pretrained checkpoints, full 3D coordinate archives, ORCA DFT verification structures, and figure source data are publicly deposited on Zenodo at **[https://doi.org/10.5281/zenodo.25468979](https://doi.org/10.5281/zenodo.25468979)** (concept DOI for all versions: [https://doi.org/10.5281/zenodo.25468978](https://doi.org/10.5281/zenodo.25468978); CC-BY-4.0):

| Archive / File | Size | SHA-256 | Contents |
|---|---:|---|---|
| `01_Supplementary_Data_1_Split_Manifest.csv` | 0.05 MB | `4196209233f6cf71c42015d21d26f967f2fe54985f046ba3e7a5b89fc8acec4f` | Complete 723-formula split manifest (Data 1) |
| `02a_Checkpoint_Area2Atom_Clusters.tar.gz` | 29.73 MB | `aac6a4438fd063273423737b9c4000cb1ca7d30f76f4c7d6a4a51046c08377f9` | Flagship 800-epoch EMA inorganic-cluster model (`checkpoints/area2atom_clusters.pt`) and config |
| `02b_Checkpoint_Area2Atom_QM9.tar.gz` | 29.75 MB | `1d6dbbd1c9913562d1b3c39da3c885fae9cce6c9c3c3c6df84efed079d2d9d8e` | Flagship 800-epoch EMA organic-molecule model (`checkpoints/area2atom_qm9.pt`) and config |
| `02c_Checkpoint_Clusters_CompOnly.tar.gz` | 29.73 MB | `b51b490bd4b5c855f7e2421b86c216eb62eb1a54c1aa4ef3111851d007ccfaee` | Dedicated 800-epoch composition-only cluster control (`checkpoints/area2atom_clusters_componly.pt`) and config (Table S4) |
| `02d_Checkpoint_QM9_CompOnly_and_Surrogate.tar.gz` | 30.62 MB | `236552993b697fc6a97bf1aab46cb615964db02697fda507eecf0af8241c2c06` | Dedicated 800-epoch composition-only QM9 control (`checkpoints/area2atom_qm9_componly.pt`), config, and 3-seed cluster area predictor (`checkpoints/surrogate_cluster_3seed/`, Fig. 5b and Table S4) |
| `03_Curated_Datasets_Clusters_and_QM9.tar.gz` | 4.23 MB | `649882dadcd519f0cb566ee890e09a59b992b09dc46c3d4ba54b99f4deaf2bf4` | All 4,190 curated cluster coordinates (`JSONL` + `clusters_train_split.pt`) and 4,095 QM9 benchmark structures (`JSONL` + `qm9_train_split.pt` + SHA-256 split) with IMoS v1.12 collision areas |
| `04_Experimental_Nitrogen_Collision_Areas.tar.gz` | 0.01 MB | `bf6a32f5bb47d4a9389481f9f7d2663339975a75915080af3e7097938410b3dd` | In-house nitrogen DMA-MS tables (JSON + CSV), linear calibration fits, LOCO CV, 10,000-draw resampling, and 9-peak results |
| `05_DFT_Assessment_and_Sweep_Structures.tar.gz` | 0.21 MB | `416d5cfbcc1b0dba3605f190c003865e7ec3aa2d5fbde4316b506918221d1b61` | ORCA 6.1.1 structures (117 `.xyz` files + JSON coordinates/energies) for the 30 cluster targets, 9 experimental peaks, 30 QM9 targets, and 33 fixed-composition sweeps (Fig. 6), plus full 240/240 exact IMoS blind-search verification ledger (Table S6) |
| `06_Source_Data_Figs1_to_6_and_S1_to_S12.tar.gz` | 0.24 MB | `d76d4d9d2781e5631b68ddf046534a74a5e6f4beef40e48224dafa910853fc6e` | Structured source data supporting Figs. 1–6 and Supplementary Figs. S1–S12, indexed in `source_data/SOURCE_DATA_INDEX.md` |

Verify downloaded archives with:

```bash
sha256sum -c SHA256SUMS.txt
```

---

## 3. Data-Split Integrity Guarantees

All dataset splits are verified by `area2atom.data.assert_zero_leakage` using charge- and order-agnostic canonical formulas:

1. **Inorganic Clusters (4,191 initial → 4,190 curated after excluding 1 spin-contaminated training structure)**:
   - `3,975` training (324 formulas), `102` validation (18 formulas), and `113` test structures (17 formulas).
   - Zero canonical formula overlap across training, validation, and test splits regardless of charge state.
   - Normalization statistics (`area_mean = 128.75 Å²`, `area_std = 25.49 Å²`, `shape_mean = 26.89`, `shape_std = 5.09`) were computed strictly on the training set and stored inside the checkpoint buffers.
2. **Organic Molecules (QM9, 4,095 structures, 10–22 atoms, C/H/N/O)**:
   - Deterministic formula assignment via SHA-256 hashing prior to calculating collision areas: `3,019` training (264 formulas), `440` validation (40 formulas; 100 used for model checks, 340 reserved), and `636` test structures (60 formulas).
   - Normalization statistics (`area_mean = 115.85 Å²`, `area_std = 8.47 Å²`, `shape_mean = 19.63`, `shape_std = 1.87`) were computed strictly on training.
3. **Experimental Ion-Mobility Benchmarks**:
   - In-house nitrogen DMA-MS calibration uses exclusively 17 single-peak cations whose formulas appear in training; all 9 test peaks correspond to compositions absent from training in any charge state.
   - Published helium measurements are available in the original papers (Gilb et al., *J. Chem. Phys.* **116**, 4094–4101, 2002; Weis et al., *J. Chem. Phys.* **120**, 677–684, 2004; Latif et al., *ACS Omega* **3**, 18705–18713, 2018).
