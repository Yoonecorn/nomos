# NOMOS

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://raw.githubusercontent.com/openevidence/nomos/main/paper/NOMOS.pdf)
[![PyPI version](https://img.shields.io/pypi/v/nomos-grn.svg)](https://pypi.org/project/nomos-grn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://raw.githubusercontent.com/openevidence/nomos/main/LICENSE)

**NOMOS** infers directed, signed gene regulatory networks with finite-sample false discovery control from bulk or single-cell expression matrices, with zero tuning knobs.

NOMOS ships as a PyTorch-free **0.99 MiB** wheel with one unified double-precision (FP64) NumPy/SciPy CPU and native CUDA (`ctypes`, Volta through Blackwell) engine. In **v2.11.0** (built directly on live v2.9.0 with six byte-identical CUDA binaries), NOMOS raises mean early precision across the 13 open benchmarks from 16.45 to **17.20** (+0.75 over v2.9.0, **+5.32** over the best published incumbent across 11 wins, 2 ties within 2%, and 0 losses), lifts mean AUPRC ratio from 11.73 to **12.12** (+0.39) and mean AUROC from 0.772 to **0.783** (0.7835, +0.011), improves EPR on all five single-cell cohorts (Frangieh melanoma 44.16 to **49.23**, NeurIPS bone marrow 9.16 to **11.67** [+27.4%], Replogle K562 10.79 to **11.35**, Papalexi ECCITE-seq 13.72 to **14.18**, Jackson yeast 3.11 to **3.16**; Jackson AUPRC moves 1.424 to 1.418 and AUROC 0.553 to 0.552), introduces a scale-free inverse-Herfindahl exposure-link objective while preserving bit-exact zero-column padding invariance, adds collider-guarded sign polarity that eliminates confounded hidden-repressor sign inversions without disturbing coherent feed-forward loops, and resolves eleven root-cause mathematical and API invariants while keeping all 17 core GPU null checks and 6 multi-lineage atlas null checks at **0** false discoveries.

![NOMOS Benchmark Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

## What is new in v2.11.0

- **Higher single-cell and bulk ranking accuracy (+0.75 EPR, +0.39 AUPRC ratio, +0.011 AUROC across 13 open benchmarks):** Combining single-pass all-cell multi-lineage atlas weighting (supporting string batch labels), depth-residualized log-share co-expression with shift- and scale-invariant variance guarding, spectral target regulability scaling, damped Wiener combinatorial hub normalization, and a scale-free column-normalized TF-to-TF envelope raises Open-13 mean EPR from 16.45 to **17.20** (Frangieh 44.16 to **49.23**, NeurIPS bone marrow 9.16 to **11.67** with within-regulator EPR jumping 4.3x from 9.18 to **39.66** and within-target AUROC rising 0.569 to **0.577**, Replogle AUROC 0.825 to **0.860**, Papalexi 13.72 to **14.18**, Jackson 3.11 to **3.16**). On six tested parameter settings across three single-cell cohorts (BMMC, Papalexi, Frangieh), 0.5x/2x sweeps vary smoothly with no cliffs and keep every variant above v2.9.0. Tradeoffs are detailed in Known Limitations below (including DREAM4 Net 5 EPR 19.67 to 18.87, DREAM5 Net 1 EPR 28.28 to 27.57 and AUPRC 25.71 to 25.07, Frangieh within-regulator EPR 323.5 to 286.3, Replogle within-target EPR 1.44 to 0.87, and directionality dips on DREAM5 Net 1, Papalexi, and NeurIPS BMMC).
- **Scale-free inverse-Herfindahl exposure-link detection:** Replaces the unpenalized curvature search with the dimensionless objective $L(f) = \mathrm{CV}^2(\sum_j Y_{ij}(f)) \cdot H(0) / H(f)$ running natively on both CPU and CUDA. Bimodal raw counts across `1e-4x` to `1e4x` rescaling and ambient-subtracted counts stay strictly at `c_link = 0.0`, normalized `log1p` inputs across library scales from `1e3` to `1e6` (CPM) recover exact curvature (`abs_err <= 1e-6`) with smooth behavior under tiny dense jitter (`+1e-12`, `+2e-6`), and appending all-zero columns preserves bit-exact `nomos.fit()` weights and discoveries (`max |dW| = 0.0`, 0 flips on both CPU and CUDA, matching v2.9.0).
- **Collider-guarded sign polarity and scale-free rare-ON repressor directionality:** Smooth Hill-4 blending of non-TF deconfounded partial correlations keeps TF-to-TF edges on the unconditioned OAS sign, eliminating confounded hidden-repressor sign inversions (`50 / 150` wrong signs in v2.9.0 [50/50 Gaussian, 0/50 raw, 0/50 `log1p`] reduced to **`0 / 150`** in v2.11.0, plus `0 / 60` on large `1,000 x 4,005` networks) while keeping `7 / 7` coherent feed-forward loops positive and `beta_std` / `simulate_perturbation` unchanged. Scale-free skewness weighting (`z_sk = skew * sqrt(m / 6)`) raises rare-ON lineage repressor directionality from `0 / 50` in v2.9.0 to **`50 / 50` (100%)** on raw counts and `log1p` data and **`38 / 50` (76%)** on Gaussian data.
- **Perturbation, prior, spectral-boundary, and state-assignment invariants:** Shared cross-TF perturbation RMS prevents null perturbed regulators from outranking true targets (`AUROC = 0.404–0.646` in v2.9.0 to **`1.0000`** across Gaussian/raw/`log1p`, `0` null edges above true targets); union support across control and perturbed cells recovers `100%` of silent-in-control CRISPRa regulators and induced targets (`0/50, 0/25, 25/25` in v2.9.0 to **`50/50, 25/25, 25/25`**); continuous invariant-gene depth stratification (`w_inv_s`) and sparse CSR support fix large-control (`> 2,000`) perturbation runs (`max |dW| = 7.48e-15` CPU dense vs CSR on v2.11.0; `2.33e-15` CUDA on the pre-release build); padded Krylov seeds cut the `G = 1,024 -> 1,025` spectral boundary discrepancy 23x (`rel_L2 = 0.3665 -> 0.0160` for `T = 1`); homogeneous `denom_ir_all` restores exact `1.00x` positive scale invariance (`0` flips across `1e-4x` to `1e4x`, and `max |dW| = 4.80e-14` across `10^8x` on constant-depth multi-lineage counts); sparse priors normalize over nonzero entries only; closed log-rate Euclidean `assign_states` reaches `1.000` on Gaussian states and `>= 0.99` on raw UMI counts with 10x sequencing-depth variation; and `simulate_perturbation(..., state="global")` matches `state=None` to `0.0000`.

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
    batch_key=batch_ids,   # optional string or integer batch/donor covariate
    device="auto",         # uses native CUDA GPU if present, else NumPy/SciPy CPU
)
edges = result.regulons(fdr=0.05)
```

## Benchmark Performance (13 Open Benchmarks)

Evaluated on the same 13 open benchmarks against eight published incumbents (Pearson, Spearman, PORTIA, GENIE3, GRNBoost2, PIDC, ppcor, and CellOracleRidge). A tie is defined as within 2% of the best incumbent. NOMOS v2.11.0 leads the best incumbent on **11 of 13** datasets in early precision ratio (11 wins, 2 ties, 0 losses; **+5.32** mean margin vs +4.57 in v2.9.0; both ties, DREAM5 Net 1 at 27.57 vs 27.95 and DREAM5 Net 4 at 3.67 vs 3.69, now sit slightly below the incumbent where v2.9.0 sat slightly above). In AUPRC ratio, NOMOS moves from 9 wins, 2 ties, and 2 losses in v2.9.0 to **10 wins, 0 ties, and 3 losses** (DREAM5 Net 1 moves from a tie to a loss at 25.07 vs 25.78).

| Dataset | Best Incumbent EPR | v2.9.0 EPR | v2.11.0 EPR | v2.9.0 AUPRC Ratio | v2.11.0 AUPRC Ratio | v2.9.0 AUROC | v2.11.0 AUROC | v2.11.0 DirAcc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | 13.10 (Pearson) | 17.26 | **18.22** | 13.32 | **13.80** | 0.793 | **0.802** | 0.833 |
| DREAM4 Net 2 | 9.58 (Pearson) | 13.57 | **14.21** | 10.72 | **10.93** | 0.821 | **0.830** | 0.868 |
| DREAM4 Net 3 | 16.14 (GENIE3) | 19.27 | **19.53** | 15.38 | **15.77** | 0.790 | **0.802** | 0.757 |
| DREAM4 Net 4 | 15.34 (PORTIA) | 16.68 | **17.12** | 12.97 | **13.14** | 0.821 | **0.824** | 0.828 |
| DREAM4 Net 5 | 15.15 (GENIE3) | 19.67 | 18.87 | 15.60 | **16.00** | 0.829 | **0.849** | 0.884 |
| DREAM5 Net 1 (InSilico) | 27.95 (PORTIA) | 28.28 | 27.57 | 25.71 | 25.07 | 0.812 | **0.813** | 0.612 |
| DREAM5 Net 3 (E. coli) | 14.06 (PORTIA) | 14.52 | **14.84** | 9.36 | **9.47** | 0.642 | **0.666** | 0.602 |
| DREAM5 Net 4 (S. cerevisiae) | 3.69 (PORTIA) | 3.70 | 3.67 | 1.62 | **1.62** | 0.563 | **0.564** | 0.537 |
| Frangieh 2021 (Melanoma) | 16.65 (CellOracleRidge) | 44.16 | **49.23** | 25.29 | **27.69** | 0.954 | **0.960** | 0.868 |
| Jackson 2020 (Yeast scRNA) | 2.28 (CellOracleRidge) | 3.11 | **3.16** | 1.42 | 1.42 | 0.553 | 0.552 | 0.833 |
| NeurIPS 2021 BMMC | 6.80 (ppcor) | 9.16 | **11.67** | 3.29 | **3.85** | 0.695 | **0.717** | 0.519 |
| Papalexi 2021 (ECCITE-seq) | 8.53 (Pearson) | 13.72 | **14.18** | 11.57 | **11.88** | 0.941 | **0.945** | 0.667 |
| Replogle 2022 (K562) | 5.19 (Pearson) | 10.79 | **11.35** | 6.27 | **6.90** | 0.825 | **0.860** | 0.842 |
| **Mean (13 Open Benchmarks)** | **11.88** | **16.45** | **17.20** | **11.73** | **12.12** | **0.772** | **0.783** | 0.742 |

Across all 13 datasets, v2.11.0 reaches mean EPR **17.2017** (vs 16.4523 in v2.9.0), mean AUPRC ratio **12.1198** (vs 11.7327), mean AUROC **0.7835** (vs 0.7723), mean direction accuracy **0.7423** (vs 0.7465; all 13 cohorts above 0.50, with 8 of 13 having 95% confidence intervals strictly above 0.50 vs 9 of 13 in v2.9.0), mean within-regulator AUROC **0.7869** (vs 0.7817), mean within-regulator EPR **54.7172** (vs 55.0019), mean within-target AUROC **0.6915** (vs 0.6848), and mean within-target EPR **19.1375** (vs 19.1531). In a paired same-container sequential NVIDIA L4 run (`compute_fdr=True`), total Open-13 fit time is **54.60 s** for v2.11.0 vs **51.57 s** for v2.9.0 (+3.03 s).

## Scaling, Memory, and Calibration

![NOMOS Scaling and Calibration Plate](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

### Matched GPU Comparison (v2.9.0 vs v2.11.0 on Same NVIDIA L4 24 GB Host, `compute_fdr=True`)

Every row compares live v2.9.0 and v2.11.0 (both PyTorch-free native FP64 CUDA) in fresh subprocesses on the same NVIDIA L4 host with 50 ms polled `nvidia-smi` peak VRAM, reporting host peak RAM (`VmHWM`), peak GPU VRAM, and single-run fit wall time on dense `float32` lognormal-Poisson synthetic matrices generated in-process (a heavier dense workload than the sparse CSR rank-6 generator used in the v2.9.0 release table, so the v2.9.0 reference columns differ accordingly; all synthetic scaling runs return 0 false discoveries).

| Benchmark (NVIDIA L4 GPU) | v2.9.0 Host RAM (MiB) | v2.11.0 Host RAM (MiB) | v2.9.0 Peak VRAM (MiB) | v2.11.0 Peak VRAM (MiB) | v2.9.0 Fit (s) | v2.11.0 Fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| 5,000 x 36,601 wide (T=100) | 2882.5 | 5134.9 | 6435 | 6531 | 39.94 | 47.47 |
| 1,000,000 x 2,000 tall (T=50) | 9026.2 | 9027.0 | 1443 | 1507 | 66.02 | 82.06 |

On `1,000,000 x 2,000`, host peak RAM is flat (`9,026.2` vs `9,027.0 MiB`) and allocator peak VRAM rises by `1.0 MiB` (`1,083.4` to `1,084.4 MiB`; polled NVML `1,443` to `1,507 MiB`), while single-run wall time rose `+16.0 s` (`66.02` to `82.06 s`; an earlier paired L4 run on the pre-release build before the TF-to-TF envelope was added measured `75.67` to `80.78 s`, `+5.1 s`). On `5,000 x 36,601`, the all-cell scan adds `+7.5 s` (`39.94` to `47.47 s`), `+96 MiB` peak VRAM (`6,435` to `6,531 MiB`), and `+2,252 MiB` (+78%) host RAM (`2,882.5` to `5,134.9 MiB`).

### Matched CPU Comparison (v2.9.0 vs v2.11.0 on Same 16-vCPU AMD EPYC c3d Node, `compute_fdr=True`)

Paired runs on dense `float32` inputs on the same 16-vCPU node (synthetic sizes use the same dense lognormal-Poisson workload as the GPU table above, rather than the sparse CSR matrices in v2.9.0's release table):

| Benchmark (16-vCPU CPU) | v2.9.0 Peak RAM (MiB) | v2.11.0 Peak RAM (MiB) | v2.9.0 Fit (s) | v2.11.0 Fit (s) | Calls (v2.9.0 / v2.11.0) |
|---|---:|---:|---:|---:|---:|
| DREAM4 Net 1 | 189.0 | 184.5 | 0.06 | 0.06 | 0 / 0 |
| DREAM5 Net 1 | 411.4 | 398.2 | 3.17 | 3.30 | 15 / 15 |
| Papalexi 2021 (2,386 x 1,761) | 1039.3 | 1049.5 | 4.47 | 5.94 | 3 / 3 |
| 10,000 x 2,000 (T=50) | 595.6 | 687.3 | 5.60 | 10.27 | 0 / 0 |
| 150,000 x 2,000 (T=50) | 4746.2 | 4746.7 | 56.59 | 83.41 | 0 / 0 |

### Null Calibration, Parity, Perturbation Simulation, and Test Coverage

- **All 17 core GPU null checks and 6 multi-lineage atlas nulls return 0 false discoveries:** 10x sequencing-depth ramps on raw counts, `normalize_total+log1p`, and binary `0/1` data (`0 / 5,980`); 3x binomial thinning (`0 / 19,960`); equal-depth multinomial simplex (`0 / 7,960`, 49.2% negative); Norman raw-count depth-preserving Poisson null (`0 / 65,940` across 3 seeds); Papalexi row and column permutation invariance (`0` flips, `max |dW| <= 5.26e-14`); 5-seed determinism (`[0, 0, 0, 0, 0]` across `10,450` links/seed, Jaccard 1.0); role-swap nulls (`0 / 10` both directions); negative-binomial scaling ladders up to 36,601 genes (`0 / 3,660,000`); and 10,000-cell multi-lineage no-link atlases across 4, 6, and 10 cell types on raw counts and `log1p` (`6 / 6 = 0` false calls across `19,960` links each).
- **Verified CPU/GPU parity and zero-padding invariance:** Across four open benchmarks (DREAM4 Net 1, DREAM5 Net 1, NeurIPS bone marrow [1,500 cells], and Papalexi 2021), CPU and native CUDA agree to `<= 2.80e-11` maximum weight difference (`1.26e-13` on DREAM4 Net 1, `4.26e-13` on DREAM5 Net 1, `6.04e-12` on BMMC) with `0` discovery flips (on the pre-release build before the TF-to-TF envelope was added, synthetic dense `+1e-12`-jittered `log1p` inputs where every zero entry is perturbed agreed to `1.71e-7` with `c_link` diff `0.0`). Appending 200 all-zero columns preserves bit-exact `nomos.fit()` weights and discoveries (`max |dW| = 0.0`, `0` flips on CPU and CUDA, raw and `log1p`, matching v2.9.0).
- **Norman 2019 combinatorial perturbation parity:** Side-by-side on the same Norman 2019 split (top 2,000 variance genes plus all perturbed TFs = 2,074 genes, 129 held-out double perturbations), v2.9.0 and v2.11.0 match to four decimals in both all-gene correlation (**0.7851** vs 0.7851) and top-20 correlation (**0.7807** vs 0.7807), with **16,987** calls in v2.9.0 vs **16,794** in v2.11.0. *(Note: the v2.9.0 release README reported `0.8029 / 0.9132` and `8,188` calls on a different evaluation script and gene-selection/control-splitting pipeline; under that split, adding the two observed single-perturbation profiles scored `0.9035 / 0.9601`, remaining ahead of linear GRN propagation.)*
- **Test coverage without PyTorch:** On a clean NVIDIA L4 environment with neither PyTorch nor NVRTC installed (`LC_ALL=C PYTHONUTF8=0`), the built `nomos_grn-2.11.0-py3-none-any.whl` (`0.99 MiB`; 6 CUDA binaries byte-identical to v2.9.0; exact SHA-256 in `figures/figures_v2110_provenance.json`) passes **203** tests with **0** failures (21 PyTorch-interoperability/NVRTC tests skip cleanly when neither PyTorch nor NVRTC is installed). On CPU-only hosts (`CUDA_VISIBLE_DEVICES=""`), all **99** CPU driver, core, target-support, and invariant tests pass and 27 GPU tests skip cleanly.

## Known Limitations

- **Observational hidden-confounder deconfounding and dense regulon recall:** v2.11.0 intentionally preserves v2.9.0's nominal observational FDR calibration rather than adding heuristic thresholds or mode caps. Consequently, narrow latent factors affecting 5 to 147 genes can still trigger false calls on normalized matrices, dense true regulons of 40 or more targets remain partially absorbed by latent deflation, and hidden-repressor discovery recall under severe Simpson's paradox confounding (while sign-corrected at `0 / 150` wrong signs) awaits a unified cap-free observational deconfounding law in a future release.
- **Per-cohort ranking and directionality tradeoffs:** While Open-13 mean EPR (+0.75), AUPRC ratio (+0.39), and AUROC (+0.011) rise, individual metrics dip on specific cohorts: DREAM4 Net 5 EPR drops 19.67 to 18.87 (the largest per-dataset EPR drop); DREAM5 Net 1 EPR drops 28.28 to 27.57 and AUPRC ratio drops 25.71 to 25.07 (turning from a tie into a loss vs 25.78); within-target EPR falls on 8 of 13 datasets (Replogle drops 1.44 to 0.87, below random 1.0 and below the best incumbent at 1.30); within-regulator EPR drops on Frangieh (323.5 to 286.3, -11.5%) and Papalexi (14.81 to 13.05); Jackson AUPRC (1.424 to 1.418) and AUROC (0.553 to 0.552) edge slightly down; and direction accuracy falls on three cohorts — DREAM5 Net 1 (0.687 to 0.612), Papalexi (0.778 to 0.667, 1 of 9 pairs), and NeurIPS BMMC (0.538 to 0.519 on 2,553 links, whose 95% confidence interval now starts at 0.500, moving cohorts clearing chance at 95% from 9 to 8 of 13) — while rising on Frangieh (+5.26 pp, 0.816 to 0.868) and Replogle (+3.24 pp, 0.809 to 0.842).
- **Runtime and host-RAM overhead of the all-cell multi-lineage scan:** The additional all-cell scan increases L4 `5,000 x 36,601` host RAM by +2,252 MiB (+78%, 2,882.5 to 5,134.9 MiB; fit 39.94 to 47.47 s; VRAM 6,435 to 6,531 MiB), L4 `1,000,000 x 2,000` single-run fit time from 66.02 to 82.06 s (75.67 to 80.78 s in an earlier paired L4 run on the pre-release build before the TF-to-TF envelope was added, with flat host RAM and +1.0 MiB allocator VRAM), and 16-vCPU CPU fit times on `10,000 x 2,000` by +83% (5.60 to 10.27 s) and `150,000 x 2,000` by +47% (56.59 to 83.41 s, host RAM flat).
- **Per-target AUROC on single-cell cohorts:** While v2.11.0 raises within-target AUROC on NeurIPS BMMC (0.569 to 0.577), Frangieh (0.494 to 0.505), and Replogle (0.491 to 0.499), single-cell per-target AUROC still trails specialist mutual-information incumbents on individual cohorts.
- **Additive perturbation baseline, low-UMI CLR, and incomplete references:** On Norman 2019 doubles, simple additive sums of observed single-perturbation profiles (0.9035 all-gene / 0.9601 top-20 on the v2.9.0 split) remain ahead of linear GRN propagation. Signed CLR transforms at very low depth (400 UMI/cell) still produce false calls (0 on Pearson, row-centered, and per-cell z-score transforms at 400 UMI, and 0 of 24 at 2,000 UMI), and observed false discovery proportions on real single-cell cohorts (0.71 to 0.92) reflect incomplete curated references alongside indirect effects.

## Citation and License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [CITATION.cff](https://raw.githubusercontent.com/openevidence/nomos/main/CITATION.cff) and [CHANGELOG.md](https://raw.githubusercontent.com/openevidence/nomos/main/CHANGELOG.md).
