# NOMOS

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://raw.githubusercontent.com/openevidence/nomos/main/paper/NOMOS.pdf)
[![PyPI version](https://img.shields.io/pypi/v/nomos-grn.svg)](https://pypi.org/project/nomos-grn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://raw.githubusercontent.com/openevidence/nomos/main/LICENSE)

**NOMOS** infers directed gene regulatory networks with finite-sample false discovery control from bulk or single-cell expression matrices, with zero tuning knobs.

Starting in **v2.8.0**, NOMOS drops PyTorch completely. It ships as a **0.95 MiB** wheel with a unified double-precision (FP64) NumPy/SciPy CPU backend and a built-in native CUDA driver (`ctypes`, Volta through Blackwell), cutting GPU host memory up to **6.5x**, cutting combined GPU+host memory up to **5.2x** (saving **4.03 GiB** at one million cells and **6.09 GiB** at 36,601 genes), speeding up CPU start-to-finish runs **2.04x to 3.14x** (fit alone **1.22x to 3.66x**), and keeping CPU and GPU outputs aligned across all 13 open benchmarks (relative L2 at most **2.14e-12** on Papalexi, **8.67e-15** on 310k-cell Replogle, maximum weight difference at most **2.57e-11** on Jackson, and 0 discovery flips). Across the 13 open benchmarks, 94 of 104 dataset-metric scores match v2.6.0 to four decimals, 8 move by under 0.04%, and NeurIPS bone marrow moves from 9.184 to 9.158 (-0.29%) overall while recovering v2.5.0's within-regulator early precision (8.63 to 9.18, +6.4%).

![NOMOS Benchmark Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

## What is new in v2.8.0

- **100% PyTorch-free CPU and GPU stack (0.95 MiB wheel):** `pip install nomos-grn` installs only NumPy, SciPy, and pandas. GPU acceleration uses bundled, bit-reproducible Volta-through-Blackwell CUDA binaries loaded directly through the NVIDIA driver, with automatic fallback to CPU if no compatible GPU is available.
- **Much lower memory and faster startup on matched hardware:** On the same NVIDIA L4 GPU, DREAM4 cold-start combined memory drops from 4,841 MiB to 936 MiB (5.17x less, 6.46x less host RAM) and total runtime drops from 12.73 s to 4.41 s; at one million cells, combined memory drops by 4.03 GiB on L4 (11,643 to 7,515 MiB) and 4.01 GiB on L40S (11,900 to 7,789 MiB, fitting in 23.46 s). On matched 16-vCPU CPU nodes, peak RAM drops 2.0x to 2.5x on DREAM4/DREAM5 and 10k cohorts while start-to-finish runtime speeds up 2.04x to 3.14x (fit alone 1.22x to 3.66x).
- **One unified FP64 engine across CPU and GPU:** CPU and native CUDA execute the same IEEE-754 double-precision equations, agreeing to at most 2.14e-12 relative L2 (Papalexi; 8.67e-15 on 310k-cell Replogle) and 2.57e-11 maximum weight difference (Jackson) with 0 discovery flips across all 13 open benchmarks.
- **Close v2.6.0 accuracy parity and zero open hand-set constants:** Replacing the fixed column-shrinkage constant (`16.0`) with the derived half-normal median minimax formula leaves zero open hand-set sensitive constants while keeping 94 of 104 dataset-metric scores identical to four decimals (mean AUPRC ratio 11.7327, AUROC 0.7723, direction accuracy 0.7465, within-target early precision 19.1531) and recovering v2.5.0's within-regulator early precision on NeurIPS bone marrow (8.63 in v2.6.0 to 9.18 in v2.8.0, matching v2.5.0's 9.1791).
- **Hardened GPU runtime and batch scale invariance:** Multi-batch variance harmonization now uses a scale-relative floor (invariant from 1e-11x to 1e+9x rescaling), CUDA memory pools release memory immediately on mid-fit exceptions, and non-finite inputs stay non-finite through packed matrix products.

## Installation and Quick Start

```bash
pip install nomos-grn
```

```python
import nomos

result = nomos.fit(
    X,                     # dense array, SciPy CSR/CSC matrix, or AnnData
    tf_names=tf_names,
    gene_names=gene_names,
    batch_key=batch_ids,   # optional batch/donor covariate
    device="auto",         # uses native CUDA GPU if present, else NumPy/SciPy CPU
)
edges = result.regulons(fdr=0.05)
```

## Benchmark Performance (13 Open Benchmarks)

Evaluated on the same 13 open benchmarks against eight published incumbents (Pearson, Spearman, PORTIA, GENIE3, GRNBoost2, PIDC, ppcor, and CellOracleRidge). NOMOS v2.8.0 leads the best incumbent on **11 of 13** datasets in early precision ratio (11 wins, 2 ties, 0 losses; +4.57 mean margin).

| Dataset | Best Incumbent EPR | v2.6.0 EPR | v2.8.0 EPR | v2.6.0 AUPRC Ratio | v2.8.0 AUPRC Ratio | v2.6.0 AUROC | v2.8.0 AUROC | v2.8.0 DirAcc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | 13.10 (Pearson) | 17.26 | **17.26** | 13.32 | **13.32** | 0.793 | **0.793** | 0.827 |
| DREAM4 Net 2 | 9.58 (Pearson) | 13.57 | **13.57** | 10.72 | **10.72** | 0.821 | **0.821** | 0.864 |
| DREAM4 Net 3 | 16.14 (GENIE3) | 19.27 | **19.27** | 15.38 | **15.38** | 0.790 | **0.790** | 0.741 |
| DREAM4 Net 4 | 15.34 (PORTIA) | 16.68 | **16.68** | 12.97 | **12.97** | 0.821 | **0.821** | 0.828 |
| DREAM4 Net 5 | 15.15 (GENIE3) | 19.67 | **19.67** | 15.60 | **15.60** | 0.829 | **0.829** | 0.868 |
| DREAM5 Net 1 (InSilico) | 27.95 (PORTIA) | 28.28 | **28.28** | 25.71 | **25.71** | 0.812 | **0.812** | 0.687 |
| DREAM5 Net 3 (E. coli) | 14.06 (PORTIA) | 14.52 | **14.52** | 9.36 | **9.36** | 0.642 | **0.642** | 0.580 |
| DREAM5 Net 4 (S. cerevisiae) | 3.69 (PORTIA) | 3.70 | **3.70** | 1.62 | **1.62** | 0.563 | **0.563** | 0.537 |
| Frangieh 2021 (Melanoma) | 16.65 (CellOracleRidge) | 44.16 | **44.16** | 25.29 | **25.29** | 0.954 | **0.954** | 0.816 |
| Jackson 2020 (Yeast scRNA) | 2.28 (CellOracleRidge) | 3.11 | **3.11** | 1.42 | **1.42** | 0.553 | **0.553** | 0.833 |
| NeurIPS 2021 BMMC | 6.80 (ppcor) | 9.18 | **9.16** | 3.29 | **3.29** | 0.695 | **0.695** | 0.538 |
| Papalexi 2021 (ECCITE-seq) | 8.53 (Pearson) | 13.72 | **13.72** | 11.57 | **11.57** | 0.941 | **0.941** | 0.778 |
| Replogle 2022 (K562) | 5.19 (Pearson) | 10.79 | **10.79** | 6.27 | **6.27** | 0.825 | **0.825** | 0.809 |
| **Mean (13 Open Benchmarks)** | **11.88** | **16.45** | **16.45** | **11.73** | **11.73** | **0.772** | **0.772** | **0.747** |

Across all 13 datasets, mean EPR is 16.4523 vs 16.4542 in v2.6.0 (-0.0019), mean direction accuracy is 0.7465 (above 0.50 on all 13 cohorts), mean within-regulator early precision rises from 54.96 to 55.00 (recovering v2.5.0's 9.18 on NeurIPS bone marrow from 8.63 in v2.6.0), mean within-regulator AUROC stays at 0.7817, mean within-target early precision stays at 19.1531, and mean within-target AUROC is 0.6848 vs 0.6849 in v2.6.0.

## Scaling, Memory, and Calibration

![NOMOS Scaling and Calibration Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

### Matched GPU Comparison (Same NVIDIA L4 24 GB and L40S 48 GB Hosts)

Every row compares live v2.6.0 (PyTorch GPU) and v2.8.0 (PyTorch-free native FP64 CUDA) in fresh subprocesses on the same GPU host, reporting host peak RAM (`VmHWM`), peak GPU VRAM (`nvidia-smi`), and their sum (using 1,024 MiB = 1 GiB).

| Benchmark (GPU) | v2.6.0 Host / VRAM / Combined (MiB) | v2.8.0 Host / VRAM / Combined (MiB) | Combined Saved | v2.6.0 Fit / Proc (s) | v2.8.0 Fit / Proc (s) |
|---|---:|---:|---:|---:|---:|
| DREAM4 Net 1 (L4 cold start) | 4,564 / 277 / 4,841 | **707 / 229 / 936** | **5.17x less** | 2.02 / 12.73 | **0.53 / 4.41** |
| DREAM5 Net 1 (L4) | 4,794 / 731 / 5,525 | **776 / 453 / 1,229** | **4.50x less** | 3.55 / 10.49 | **2.20 / 5.78** |
| NeurIPS BMMC 69k (L4) | 13,950 / 2,113 / 16,063 | **10,839 / 1,765 / 12,604** | **-3.38 GiB** | 16.51 / 93.26 | **17.83 / 84.67** |
| Frangieh 218k (L4) | 14,890 / 1,255 / 16,145 | **11,792 / 1,125 / 12,917** | **-3.15 GiB** | 5.30 / 54.25 | **4.73 / 49.58** |
| 100k x 2,000 (L4) | 5,170 / 1,175 / 6,345 | **1,897 / 1,283 / 3,180** | **2.00x less** | 11.95 / 26.35 | **7.33 / 16.64** |
| 1,000,000 x 2,000 (L4) | 9,286 / 2,357 / 11,643 | **6,136 / 1,379 / 7,515** | **-4.03 GiB** | 59.00 / 149.80 | **59.33 / 147.88** |
| 5,000 x 36,601 wide (L4) | 8,238 / 10,209 / 18,447 | **6,068 / 6,147 / 12,215** | **-6.09 GiB** | 42.86 / 54.96 | **124.37 / 132.73** |
| 1,000,000 x 2,000 (L40S) | 9,289 / 2,611 / 11,900 | **6,136 / 1,653 / 7,789** | **-4.01 GiB** | 24.07 / 77.81 | **23.46 / 72.88** |

When all 13 open benchmarks run sequentially inside one L4 subprocess per version, combined peak memory falls by 4.78 GiB (56,212 to 51,322 MiB; VRAM 2,452 to 1,988 MiB) while total fit time moves from 56.62 s to 58.14 s (+2.7%): DREAM4, DREAM5 Net 1, DREAM5 Net 4, Papalexi, and Replogle (12.78 to 10.52 s) run faster, while four full-FP64 fits run slower (Jackson 10.90 to 14.83 s [+36%], NeurIPS bone marrow 15.09 to 17.23 s [+14%], E. coli 2.71 to 2.96 s [+9%], and Frangieh 4.04 to 4.21 s [+4%]).

### Matched CPU Comparison (Same 16-vCPU AMD EPYC c3d Nodes)

Every row compares v2.6.0 (PyTorch CPU) against v2.8.0 (PyTorch-free NumPy/SciPy CPU, with PyTorch import blocked) on identical 16-vCPU nodes. Start-to-finish speedups range from 2.04x to 3.14x, and fit-alone speedups range from 1.22x to 3.66x.

| Cohort (16-vCPU CPU) | Shape (cells x genes) | v2.6.0 Peak RAM (MiB) | v2.8.0 Peak RAM (MiB) | v2.6.0 Total / Fit (s) | v2.8.0 Total / Fit (s) | Speedup (Total / Fit) |
|---|---:|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | 100 x 100 | 361.4 | **151.6** | 1.83 / 0.10 | **0.64 / 0.06** | **2.86x / 1.67x** |
| DREAM5 Net 1 | 805 x 1,643 | 761.4 | **372.9** | 12.87 / 4.10 | **5.65 / 3.13** | **2.28x / 1.31x** |
| DREAM5 Net 3 | 805 x 4,511 | 1,610.9 | **755.6** | 25.03 / 10.84 | **11.58 / 8.92** | **2.16x / 1.22x** |
| Papalexi 2021 (HVG) | 20,729 x 2,000 | 2,532.5 | **1,826.9** | 51.14 / 36.17 | **22.41 / 18.23** | **2.28x / 1.98x** |
| Norman 2019 (HVG) | 111,445 x 2,000 | 8,738.4 | **8,551.4** | 173.95 / 128.96 | **85.28 / 73.85** | **2.04x / 1.75x** |
| Frangieh 2021 (HVG) | 218,331 x 2,000 | 17,475.1 | **17,286.6** | 341.71 / 240.22 | **158.49 / 137.23** | **2.16x / 1.75x** |
| Synthetic 10k | 10,000 x 2,000 | 1,455.9 | **577.2** | 25.51 / 23.25 | **9.06 / 7.89** | **2.82x / 2.95x** |
| Synthetic 150k | 150,000 x 2,000 | 1,865.0 | **1,422.4** | 139.94 / 129.71 | **44.62 / 35.40** | **3.14x / 3.66x** |

### Null Calibration and Perturbation Simulation

- **All 17 core GPU null checks return 0 false discoveries:** 10x sequencing-depth ramps on raw counts, `normalize_total+log1p`, and binary `0/1` data; 3x binomial thinning; equal-depth multinomial simplex (49.2% to 49.4% negative); Norman depth-preserving Poisson null (0 of 65,940 across 3 seeds); row and column permutation invariance (0 flips, max weight drift <= 9.9e-13); 5-seed determinism (0 flips, Jaccard 1.0 on Papalexi and `[15]*5` on DREAM5 Net 1); role-swap nulls (0/10 in both directions); and negative-binomial scaling ladders up to 36,601 genes (0 of 3,660,000). On CPU, the synthetic null suite (10x depth ramps on raw/log1p/binary, simplex, 10-batch NB, 5-seed, 3-size Gaussian, and permutation <= 7.33e-15), 10k/150k CPU null scaling runs (0 calls), and all 13 open benchmarks (0 CPU-vs-GPU discovery flips) match GPU calibration identically.
- **Norman 2019 combinatorial perturbation prediction (2,074 genes, 102 singles, 129 held-out doubles):** When fit with `perturbation_key` on control + single-perturbation cells, both v2.6.0 and v2.8.0 achieve identical held-out double correlation of **0.8989** across all genes and **0.9512** on the top 20 changed genes (identical 7,941 discovery count); controls-only achieves 0.3051 / 0.3285 (16 discoveries). On this exact split, a simple additive sum-of-singles baseline scores **0.9128** / **0.9597**, still ahead of linear network propagation.
- **Test coverage without PyTorch:** On a clean NVIDIA L4 environment with neither PyTorch nor NVRTC installed (`LC_ALL=C PYTHONUTF8=0`), 186 tests pass and 0 fail (20 PyTorch-interoperability tests skip cleanly).

## Known Limitations

- **Full-FP64 GPU runtime on wide and select large matrices:** On very wide matrices (`5,000 x 36,601`), v2.8.0 cuts peak GPU VRAM by 3.97 GiB (9.97 to 6.00 GiB, -6.09 GiB combined) by running exact FP64 streaming instead of v2.6.0's FP32 fallback, increasing L4 fit time from 42.86 s to 124.37 s. In sequential Open-13 L4 runs, four cohorts are also slower under full FP64 (Jackson +36%, NeurIPS bone marrow +14%, E. coli +9%, Frangieh +4%).
- **Per-target AUROC on single-cell cohorts:** NOMOS leads overall early precision on 11 of 13 benchmarks, but per-target AUROC trails the best single-target incumbent on all five single-cell datasets (Frangieh 0.4935 vs PIDC 0.5295, Jackson 0.5460 vs CellOracleRidge 0.5555, BMMC 0.5693 vs PIDC 0.6075, Papalexi 0.5612 vs GRNBoost2 0.5856, Replogle 0.4906 vs PIDC 0.5135).
- **Hidden confounders and dense regulons:** Narrow latent factors affecting 5 to 147 genes can still trigger up to 145 false discoveries on normalized matrices (0 on raw counts for `k >= 30`), sparse programs yield 13 and 7 false calls at `K=6, f=10` and `K=12, f=30`, 24 dense shared programs yield `[1, 1, 0]` across 3 seeds, and true dense regulons of 40 or more targets are mostly absorbed by latent deflation (1 of 40, 0 of 60, 0 of 120).
- **Extreme low-UMI CLR and binary depth ramps:** Signed CLR transforms at very low depth (400 UMI/cell) still produce 112 to 471 false calls (0 on Pearson, row-centered, and per-cell z-score transforms at 400 UMI, and 0 of 24 at 2,000 UMI). A 10x sequencing-depth ramp on binary `0/1` data produces 0 false discoveries but still lowers edge-ranking power compared with count matrices.
- **Reference completeness and additive perturbation baselines:** Observed false discovery proportions on real single-cell datasets (0.71 to 0.92 against curated ChIP/Perturb-seq subsets) reflect incomplete biological references as well as indirect effects, and simple additive sums of observed single-perturbation profiles (0.9128) remain ahead of network-propagated predictions (0.8989) on Norman 2019 doubles.

## Citation and License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [CITATION.cff](https://raw.githubusercontent.com/openevidence/nomos/main/CITATION.cff) and [CHANGELOG.md](https://raw.githubusercontent.com/openevidence/nomos/main/CHANGELOG.md).
