# NOMOS

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

[PyPI](https://pypi.org/project/nomos-grn/) · [Changelog](https://raw.githubusercontent.com/openevidence/nomos/main/CHANGELOG.md) · [MIT License](https://raw.githubusercontent.com/openevidence/nomos/main/LICENSE)

**NOMOS** infers directed gene regulatory networks with finite-sample false discovery control from bulk or single-cell expression data, with zero tuning knobs.

NOMOS installs as a lightweight package with no PyTorch dependency (`numpy`, `scipy`, and `pandas` only). It runs the same double-precision math across multi-core CPUs and NVIDIA GPUs through bundled native CUDA kernels, includes curated human and mouse transcription-factor catalogs, streams backed `.h5ad` and `.pbx` files directly, and supports compact AnnData export and model persistence.

## Installation and Quick Start

```bash
pip install nomos-grn
```

```python
import nomos

result = nomos.fit(
    X,                     # dense array, SciPy csr_matrix/csr_array, AnnData (in-memory or backed), or .pbx path/URL
    tf_names=tf_names,     # explicit list, bundled "human"/"mouse" catalog, or None (auto-detected for G > 4,096)
    gene_names=gene_names,
    batch_key=batch_ids,   # optional string or integer batch covariate
    device="auto",         # uses an NVIDIA GPU when present, otherwise multi-core CPU (set n_threads=...)
)
edges = result.regulons(fdr=0.05)          # high-confidence calls (may be empty on conservative cohorts)
top_edges = result.regulons(fdr=None, top_k=500)  # top-ranked candidate links
```

## Headline Results

- **Global ranking across 13 open benchmarks:** NOMOS reaches a mean early precision ratio of **17.20** (+5.32 ahead of the strongest of eight published baselines, winning 11 datasets and tying 2 within 2%), a mean AUPRC ratio of **12.12**, and a mean AUROC of **0.783**. In that open comparison, NOMOS ran on an NVIDIA L4 GPU while slower CPU baselines timed out at 600 seconds on the largest panels (`GENIE3` on 6 of 13, `PORTIA` on 3 of 5 single-cell, `GRNBoost2` on 2 of 5 single-cell); matched CPU-vs-CPU benchmarks confirm NOMOS's speed and memory advantage.
- **Strongest genuine within-target regulator ranking on bulk, simulated, and bacterial networks:** On DREAM4 multifactorial (early precision 18.2, 14.2, 19.5, 17.1, 18.9; within-target AUROC 0.80 to 0.87), DREAM5 synthetic (within-target AUROC 0.87), and unseen bacterial/archaeal networks (within-target AUROC 0.68), NOMOS accurately identifies which regulator drives each target.
- **Single-cell CRISPR global scores reflect strong target-gene marginal scaling:** Across five single-cell cohorts, global early precision reaches **49.2** on Frangieh melanoma, **14.2** on Papalexi immune cells, **11.7** on NeurIPS bone marrow, **11.4** on Replogle K562, and **3.2** on Jackson yeast. However, a zero-network baseline ranking strictly by target-gene variance or mean captures a large share of global early precision (for example, 37.9 on Frangieh, 10.1 on Papalexi, and 7.6 on Replogle), and within-target regulator ranking on unperturbed Perturb-seq screens is near chance (0.50 to 0.56 AUROC on open screens; 0.49 on unseen screens).
- **Directionality and sign recovery:** Edge direction sits above chance across the 13 open benchmarks (mean 74.2%, strongest on simulated and bacterial networks; 51.9% on curated mammalian bone-marrow regulator pairs). Sign accuracy is strong on simulated ODE networks (DREAM4 82.6%, tied with Pearson at 82.0%) and confounded synthetic benchmarks, whereas on real unperturbed biological CRISPR cohorts sign concordance is near chance (about 50.5%, trailing Spearman at 61.3% and Pearson at 59.6%).
- **Selective finite-sample false discovery control:** All 23 built-in null controls — covering steep sequencing-depth gradients, multi-lineage atlases with no true links, row and column shuffles, and sham perturbations — return zero false discoveries at 5% FDR. Because e-BH calibration is conservative, `regulons(fdr=0.05)` returns zero edges on 8 of 13 observational open benchmarks; use `fdr=None, top_k=...` for exploratory ranking.
- **Fast on CPU and GPU:** Fits one million cells across 2,000 genes in about 82 seconds on one NVIDIA L4 GPU using 1.5 GB of GPU memory, and keeps CPU and GPU link weights consistent to eleven decimal places.

![NOMOS benchmark performance across 13 open datasets](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

## Scaling and Calibration

![NOMOS scaling, memory, and calibration checks](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

## Reproduce

Run the fast (`<10 s`) self-contained honesty, null-control, and target-marginal comparison (`python3 benchmarks/reproduce_public.py`, or add `--public-dream4` to reproduce DREAM4 multifactorial), or run the full public benchmark downloader (`python3 benchmarks/reproduce.py --quick` or `python3 benchmarks/reproduce.py --all --data-dir ./data`).

## How It Works

NOMOS detects the measurement scale of the input counts automatically so raw UMI counts, log-normalized expression, and continuous matrices share one model. It separates direct regulator-to-target effects from shared cell-state variation, sequencing-depth shifts, and batch covariates, combines directional evidence across regulators and targets, and calibrates edge calls with empirical-Bayes e-values for finite-sample false discovery control without hand-tuned thresholds.

## Limitations and Trade-offs

- **Within-target ranking on single-cell Perturb-seq, primary tissues, and megascale atlases:** On unperturbed Perturb-seq screens, global early precision is heavily shaped by target expression variance while within-target regulator ranking sits near chance (0.50 to 0.56 AUROC on open screens; 0.49 on unseen screens). On unseen primary mammalian tissue atlases (about 1.55 early precision) and 140k to 170k megascale single-cell atlases (about 1.41 early precision), NOMOS ties or trails plain correlation and unguided Ridge regression.
- **Activator vs. repressor signs on real unperturbed data:** Conditioning across hundreds of correlated regulators leaves unperturbed biological sign accuracy near chance (about 50.5%); pass interventional `perturbation_key` labels or inspect direct correlations when sign polarity is the main goal.
- **Unobserved narrow confounders:** Without perturbation labels, hidden factors that act on only a small subset of genes can still produce false calls on both raw count matrices and normalized expression matrices, and very large true regulons can be partly absorbed into background variation.
- **Additive baselines on double perturbations:** On held-out double perturbations in Norman 2019, adding the two measured single-perturbation profiles remains more accurate than linear propagation through an inferred network.

## Citation and License

Full version history and detailed paired benchmark tables live in [CHANGELOG.md](https://raw.githubusercontent.com/openevidence/nomos/main/CHANGELOG.md). See [CITATION.cff](https://raw.githubusercontent.com/openevidence/nomos/main/CITATION.cff) for citation metadata.

```bibtex
@software{tarashansky2026nomos,
  author = {Tarashansky, Alexander and {OpenEvidence}},
  title = {nomos: Causal Gene Regulatory Network Inference and In-Silico Perturbation for Single-Cell Transcriptomics},
  year = {2026},
  url = {https://github.com/openevidence/nomos},
  note = {Corresponding author: OpenEvidence}
}
```

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
