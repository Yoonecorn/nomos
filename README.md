# NOMOS

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://raw.githubusercontent.com/openevidence/nomos/main/paper/NOMOS.pdf)
[![PyPI version](https://img.shields.io/pypi/v/nomos-grn.svg)](https://pypi.org/project/nomos-grn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://raw.githubusercontent.com/openevidence/nomos/main/LICENSE)

**NOMOS** infers directed gene regulatory networks with finite-sample false discovery control from bulk or single-cell expression matrices, with zero tuning knobs.

NOMOS ships as a PyTorch-free **0.98 MiB** wheel with one unified double-precision (FP64) NumPy/SciPy CPU and native CUDA (`ctypes`, Volta through Blackwell) engine. In **v2.9.0**, hardware-adaptive GPU-resident dual factors, dual-space Krylov subspace iteration, a fused single-pass CUDA exposure-and-rate kernel, and zero-leakage `prior_mask` column isolation speed up whole-transcriptome wide GPU fits (`5,000 x 36,601`) **2.93x** on NVIDIA L4 (`124.33 s` to **42.48 s**, saving **1.90 GiB** combined memory vs v2.8.0 and **7.99 GiB** vs PyTorch v2.6.0) and **3.05x** on NVIDIA L40S (`60.89 s` to **19.95 s**, saving **1.74 GiB**), speed up **11 of 13** open benchmarks vs v2.8.0 with none slower (`58.62 s` to **51.76 s** on L4, now **6.11 s** faster than PyTorch FP32 v2.6.0 in pure double precision), and eliminate all cross-column leakage under `prior_mask` (`2,180` unrelated weight mutations to **0**) while keeping four-decimal ranking parity across all 13 open benchmarks. On data with more genes than cells and more than 1,024 cells, v2.9.0 uses a different iterative route, and link weights differ slightly from v2.8.0 (by up to 0.065 on 5,000 x 36,601; no links are called by either version).

![NOMOS Benchmark Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

## What is new in v2.9.0

- **2.93x to 3.05x faster wide-gene pure-FP64 GPU fits (now faster than PyTorch FP32 on L4):** Keeping `dual_factor` matrices GPU-resident whenever free VRAM permits, switching wide-matrix Krylov iteration to the sample Gram, and routing large tridiagonal matrices (`n > 4096`) to BLAS-3 cut `5,000 x 36,601` fit wall time from 124.33 s to **42.48 s** on L4 (host RAM down 3.59 GiB, combined down 1.90 GiB) and from 60.89 s to **19.95 s** on L40S (combined down 1.74 GiB) with 0 false discoveries. On data with more genes than cells and more than 1,024 cells, v2.9.0 uses a different iterative route, and link weights differ slightly from v2.8.0 (by up to 0.065 on 5,000 x 36,601, `r = 0.99999996`, relative L2 `2.95e-4` to `3.20e-4`; no links are called by either version).
- **11 of 13 open benchmarks faster, none slower vs v2.8.0:** A fused `rate_views` CUDA kernel (one HBM pass instead of 14 kernel launches), in-place `add_product` residual updates, fused single-scan GPU `LogGram` up to 8,192 genes, and wider INT8 Tensor Core FP64 panels cut sequential L4 Open-13 fit time from 58.62 s to **51.76 s** (Jackson 15.00 to 12.20 s, NeurIPS bone marrow 17.41 to 15.06 s, Frangieh 4.21 to 3.74 s, Replogle 10.41 to 9.98 s, E. coli 2.99 to 2.69 s, yeast 2.45 to 2.19 s; DREAM4 networks 4 and 5 are level) and speed up one-million-cell fits on both L4 (59.50 to 57.63 s) and L40S (24.57 to 22.51 s).
- **Zero-leakage `prior_mask` column isolation:** Orthogonal predictor-Gram projection (`_condition_support`) isolates masked target columns so unmasked targets have exact 0.0 weight and perturbation-slope drift (`2,180` unrelated weight mutations and `180` slope mutations in v2.8.0 reduced to **0** in v2.9.0), while unmasked fits remain bit-aligned (`1.65e-13` on Norman 2019, `<= 1.94e-12` across all 13 open benchmarks, 0 discovery flips).
- **Clear CUDA driver diagnostics and verified CPU/GPU parity:** Requesting `device="cuda"` on a host without `libcuda.so.1` now raises a clear `RuntimeError` pointing to `device="cpu"` or `device="auto"`. On the 6 open benchmarks spot-checked on this build (DREAM4 Net 1, DREAM5 Net 1, Papalexi, NeurIPS bone marrow, Jackson, and Replogle [10,691 cells]), CPU and native CUDA agree within `<= 2.32e-12` relative L2 (`9.45e-15` on Replogle [10,691 cells], `<= 2.52e-11` maximum weight difference, 0 discovery flips); all 13 open benchmarks also showed 0 flips on an earlier pre-release build.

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

Evaluated on the same 13 open benchmarks against eight published incumbents (Pearson, Spearman, PORTIA, GENIE3, GRNBoost2, PIDC, ppcor, and CellOracleRidge). NOMOS v2.9.0 preserves exact four-decimal ranking parity with v2.8.0 across all 104 dataset-metric scores and leads the best incumbent on **11 of 13** datasets in early precision ratio (11 wins, 2 ties, 0 losses; +4.57 mean margin).

| Dataset | Best Incumbent EPR | v2.8.0 EPR | v2.9.0 EPR | v2.8.0 AUPRC Ratio | v2.9.0 AUPRC Ratio | v2.8.0 AUROC | v2.9.0 AUROC | v2.9.0 DirAcc |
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
| NeurIPS 2021 BMMC | 6.80 (ppcor) | 9.16 | **9.16** | 3.29 | **3.29** | 0.695 | **0.695** | 0.538 |
| Papalexi 2021 (ECCITE-seq) | 8.53 (Pearson) | 13.72 | **13.72** | 11.57 | **11.57** | 0.941 | **0.941** | 0.778 |
| Replogle 2022 (K562) | 5.19 (Pearson) | 10.79 | **10.79** | 6.27 | **6.27** | 0.825 | **0.825** | 0.809 |
| **Mean (13 Open Benchmarks)** | **11.88** | **16.45** | **16.45** | **11.73** | **11.73** | **0.772** | **0.772** | **0.747** |

Across all 13 datasets, v2.9.0 matches v2.8.0 to four decimals on every summary score: mean EPR 16.4523, mean AUPRC ratio 11.7327, mean AUROC 0.7723, mean direction accuracy 0.7465 (above 0.50 on all 13 cohorts), mean within-regulator early precision 55.0019, mean within-regulator AUROC 0.7817, mean within-target early precision 19.1531, and mean within-target AUROC 0.6848 (paired weight difference vs v2.8.0 at most 1.94e-12 relative L2, 0 discovery flips). None of these 13 benchmarks has more genes than cells with more than 1,024 cells, so their agreement does not cover the wide dual-Krylov route.

## Scaling, Memory, and Calibration

![NOMOS Scaling and Calibration Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

### Matched GPU Comparison (v2.8.0 vs v2.9.0 on Same NVIDIA L4 24 GB and L40S 48 GB Hosts)

Every row compares live v2.8.0 and v2.9.0 (both PyTorch-free native FP64 CUDA) in fresh subprocesses on the same GPU host, reporting host peak RAM (`VmHWM`), peak GPU VRAM (`nvidia-smi`), and their sum (using 1,024 MiB = 1 GiB).

| Benchmark (GPU) | v2.8.0 Host / VRAM / Combined (MiB) | v2.9.0 Host / VRAM / Combined (MiB) | v2.8.0 Fit / Proc (s) | v2.9.0 Fit / Proc (s) | Speedup / Change |
|---|---:|---:|---:|---:|---:|
| Open-13 sequential (L4) | 49,269 / 2,022 / 51,291 | **49,252 / 2,150 / 51,402** | 58.62 / — | **51.76 / —** | **-6.86 s (11 of 13 faster, none slower)** |
| 1,000,000 x 2,000 (L4) | 6,123 / 1,379 / 7,502 | **6,123 / 1,411 / 7,534** | 59.50 / 145.12 | **57.63 / 145.13** | **-1.87 s fit** |
| 5,000 x 36,601 wide (L4) | 7,066 / 6,147 / 13,213 | **3,390 / 7,875 / 11,265** | 124.33 / 132.80 | **42.48 / 51.33** | **2.93x faster fit, -1.90 GiB comb** |
| DREAM4 Net 1 (L40S) | 705 / 469 / 1,174 | **705 / 469 / 1,174** | 0.32 / 3.89 | **0.33 / 2.00** | **1.95x faster proc** |
| DREAM5 Net 1 (L40S) | 775 / 725 / 1,500 | **777 / 661 / 1,438** | 1.31 / 3.39 | **1.24 / 3.01** | **-0.38 s proc, -62 MiB** |
| NeurIPS BMMC 69k (L40S) | 11,143 / 1,973 / 13,116 | **10,838 / 2,069 / 12,907** | 7.22 / 58.97 | **6.24 / 53.06** | **1.16x faster fit, -209 MiB** |
| 1,000,000 x 2,000 (L40S) | 6,123 / 1,653 / 7,776 | **6,123 / 1,685 / 7,808** | 24.57 / 73.99 | **22.51 / 72.14** | **-2.06 s fit** |
| 5,000 x 36,601 wide (L40S) | 7,063 / 6,357 / 13,420 | **3,390 / 8,245 / 11,635** | 60.89 / 65.71 | **19.95 / 24.65** | **3.05x faster fit, -1.74 GiB comb** |

Compared directly against PyTorch FP32 v2.6.0 on the same L4 host, v2.9.0 runs Open-13 **6.11 s faster** overall (59.48 to 53.37 s, saving 4.70 GiB combined memory), one million cells **4.27 s faster** (60.92 to 56.65 s, saving 4.00 GiB combined), and `5,000 x 36,601` wide matrices **1.10 s faster** in fit time on L4 (42.70 to 41.60 s; 58.35 to 50.39 s process wall, saving 7.99 GiB combined). On L40S (measured on a pre-release v2.9.0 build vs v2.6.0), v2.9.0 finishes sooner start-to-finish on all 5 benchmarks (4 of 5 by fit time alone; wide `5,000 x 36,601` fit is level at 19.62 s in v2.6.0 vs 19.78 s in v2.9.0, while process wall drops 25.90 to 24.60 s and combined memory drops 7.88 GiB).

### Matched CPU Comparison (Same 16-vCPU AMD EPYC c3d Nodes)

On matched 16-vCPU CPU nodes with PyTorch blocked, v2.9.0 matches v2.8.0 directly on `10k x 2,000` (4.73 to 4.67 s fit, 5.67 to 5.56 s total, 650 MiB peak RAM) and `150k x 2,000` (28.86 to 29.05 s fit, 36.56 to 36.67 s total, 1,537 MiB peak RAM). In a 12-cohort comparison of a pre-release v2.9.0 build against PyTorch CPU v2.6.0, start-to-finish runs sped up **2.05x to 3.88x** (fit alone up to **4.36x**) with peak RAM **1.01x to 2.41x** lower (barely changing on Frangieh, 23,133 to 22,938 MiB), while discovery counts moved slightly on two HVG sets (Papalexi 42 to 46, Frangieh 32 to 36).

### Null Calibration, Zero-Leakage Masking, and Perturbation Simulation

- **All 17 core GPU null checks return 0 false discoveries:** 10x sequencing-depth ramps on raw counts, `normalize_total+log1p`, and binary `0/1` data; 3x binomial thinning; equal-depth multinomial simplex (49.2% to 49.4% negative); Norman depth-preserving Poisson null (0 of 65,940 across 3 seeds); row and column permutation invariance (0 flips, max weight drift <= 9.92e-13); 5-seed determinism (0 flips, Jaccard 1.0 on Papalexi and `[15]*5` on DREAM5 Net 1); role-swap nulls (0/10 in both directions); and negative-binomial scaling ladders up to 36,601 genes (0 of 3,660,000).
- **Zero-leakage `prior_mask` isolation:** On a 600 x 120 network with 20 regulators and 10 masked target columns (2,200 unmasked entries), v2.8.0 mutated 2,180 unmasked weights (max drift 4.545) and 180 perturbation slopes; v2.9.0 mutates **0** unmasked weights (max drift 0.0) and **0** slopes (max drift 0.0).
- **Norman 2019 combinatorial perturbation parity:** Side-by-side on the same Norman 2019 split (2,074 genes, 102 singles, 129 held-out doubles), v2.8.0 and v2.9.0 match to four decimals across all four modes (`ctrl_singles_fdr` 0.8029 all-gene / 0.9132 top-20, 8,188 discoveries; `max |dW| = 1.65e-13`, `max |dbeta| = 1.07e-14`) while v2.9.0 runs faster on every mode (`49.10` to `47.93 s`). On the earlier v2.8.0 HVG split, v2.8.0 matched v2.6.0 at 0.8989 / 0.9512 against a 0.9128 / 0.9597 additive baseline.
- **Test coverage without PyTorch:** On a clean NVIDIA L4 environment with neither PyTorch nor NVRTC installed (`LC_ALL=C PYTHONUTF8=0`), 194 tests pass and 0 fail (20 PyTorch-interoperability tests skip cleanly). On CPU-only hosts (`CUDA_VISIBLE_DEVICES=""`), all 90 CPU driver/core/target-support tests pass and 26 GPU tests skip cleanly.

## Known Limitations

- **Wide dual-Krylov route (`G > N` and `N > 1,024`):** On matrices with more genes than cells and more than 1,024 cells, v2.9.0 uses a dual sample-Gram Krylov iteration whose link weights differ slightly from v2.8.0 (by up to 0.065 on `5,000 x 36,601`, relative L2 `2.95e-4` to `3.20e-4`, `r = 0.99999996`, 0 discovery flips; and up to 0.015 to 0.098 across 1,500 x 4,000 CPU checks with 0 call flips).
- **Pure-FP64 GPU margin vs PyTorch FP32 on Jackson 2020 and NeurIPS BMMC:** While v2.9.0 cuts Jackson 2020 L4 fit time by 2.80 s vs v2.8.0 (15.00 to 12.20 s) and NeurIPS bone marrow by 2.35 s (17.41 to 15.06 s), and beats PyTorch FP32 v2.6.0 across total Open-13 wall time (-6.11 s), Jackson's four 5,981 x 5,981 pure-FP64 Grams sit 5% to 13% slower than v2.6.0's FP32 SGEMM fallback (12.58 vs 11.15 s in the matched sequential run), and NeurIPS bone marrow is 1.3% slower than v2.6.0 in that same run (15.46 vs 15.26 s).
- **Per-target AUROC on single-cell cohorts:** NOMOS leads overall early precision on 11 of 13 benchmarks, but per-target AUROC trails the best single-target incumbent on all five single-cell datasets (Frangieh 0.4935 vs PIDC 0.5295, Jackson 0.5460 vs CellOracleRidge 0.5555, BMMC 0.5693 vs PIDC 0.6075, Papalexi 0.5612 vs GRNBoost2 0.5856, Replogle 0.4906 vs PIDC 0.5135).
- **Hidden confounders and dense regulons:** Narrow latent factors affecting 5 to 147 genes can still trigger up to 145 false discoveries on normalized matrices (0 on raw counts for `k >= 30`), sparse programs yield 13 and 7 false calls at `K=6, f=10` and `K=12, f=30`, 24 dense shared programs yield `[1, 1, 0]` across 3 seeds, and true dense regulons of 40 or more targets are mostly absorbed by latent deflation (1 of 40, 0 of 60, 0 of 120).
- **Extreme low-UMI CLR and binary depth ramps:** Signed CLR transforms at very low depth (400 UMI/cell) still produce 112 to 471 false calls (0 on Pearson, row-centered, and per-cell z-score transforms at 400 UMI, and 0 of 24 at 2,000 UMI). A 10x sequencing-depth ramp on binary `0/1` data produces 0 false discoveries but still lowers edge-ranking power compared with count matrices.
- **Reference completeness and additive perturbation baselines:** Observed false discovery proportions on real single-cell datasets (0.71 to 0.92 against curated ChIP/Perturb-seq subsets) reflect incomplete biological references as well as indirect effects, and simple additive sums of observed single-perturbation profiles (0.9035 to 0.9128) remain ahead of network-propagated predictions (0.8029 to 0.8989) on Norman 2019 doubles.

## Citation and License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [CITATION.cff](https://raw.githubusercontent.com/openevidence/nomos/main/CITATION.cff) and [CHANGELOG.md](https://raw.githubusercontent.com/openevidence/nomos/main/CHANGELOG.md).
