# NOMOS

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

[PyPI](https://pypi.org/project/nomos-grn/) · [Changelog](https://raw.githubusercontent.com/openevidence/nomos/main/CHANGELOG.md) · [MIT License](https://raw.githubusercontent.com/openevidence/nomos/main/LICENSE)

**NOMOS** infers directed, signed gene regulatory networks with finite-sample false discovery control from bulk or single-cell expression data, with zero tuning knobs.

NOMOS installs as a lightweight package with no PyTorch dependency. It runs the same double-precision math across CPUs through NumPy and SciPy and across NVIDIA GPUs through bundled native CUDA kernels, includes curated human and mouse transcription-factor catalogs, streams backed `.h5ad` files and `.pbx` datasets directly, and supports compact AnnData export and model persistence.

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
edges = result.regulons(fdr=0.05)
```

## Headline Results

- **Leads published baselines across 13 open benchmarks:** NOMOS reaches a mean early precision ratio of **17.20** (ahead of the strongest of eight published baselines by **5.32** on average, winning 11 datasets and tying the other 2 within 2%), a mean AUPRC ratio of **12.12**, and a mean AUROC of **0.783**.
- **Strongest gains on single-cell data:** Across five single-cell cohorts, early precision reaches **49.2** on Frangieh melanoma, **14.2** on Papalexi immune cells, **11.7** on NeurIPS bone marrow, **11.4** on Replogle K562, and **3.2** on Jackson yeast.
- **Directed and signed networks:** Predicted edge direction sits above chance on all 13 benchmarks (mean **74.2%**), and collider-guarded partial correlations separate activators from repressors even when hidden factors confound the data.
- **Zero false calls on null controls:** All 23 built-in calibration checks — covering steep sequencing-depth gradients, multi-lineage atlases with no true links, row and column shuffles, and sham perturbations — return zero false discoveries at a 5% false discovery rate.
- **Fast on CPU and GPU:** Fits one million cells across 2,000 genes in about 82 seconds on a single NVIDIA L4 GPU using 1.5 GB of GPU memory, and keeps CPU and GPU link weights consistent to eleven decimal places with identical discoveries.

![NOMOS benchmark performance across 13 open datasets](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig1_nomos_benchmark_plate.png)

## Scaling and Calibration

![NOMOS scaling, memory, and calibration checks](https://raw.githubusercontent.com/openevidence/nomos/main/figures/fig2_nomos_scaling_calibration.png)

## Reproduce

Run the self-contained calibration and workflow suite (`python3 benchmarks/reproduce.py --quick`) or download the public open DREAM4, DREAM5, and Jackson yeast benchmarks (`python3 benchmarks/reproduce.py --all --data-dir ./data`).

## How It Works

NOMOS first detects the measurement scale of the input counts automatically so raw UMI counts, log-normalized expression, and continuous matrices are handled under one shared model. It then separates direct regulator-to-target effects from shared cell-state variation, sequencing-depth shifts, and batch covariates, combines directional evidence across regulators and targets, and calibrates edge calls with empirical-Bayes e-values so users get finite-sample false discovery control without choosing thresholds by hand.

## Current Limitations

- **Unobserved narrow confounders in observational data:** Without perturbation labels, hidden factors that act on only a small subset of genes can still produce false calls on normalized expression matrices, and very large true regulons can be partly absorbed into background variation.
- **Per-target ranking on sparse single-cell panels:** While overall ranking leads published baselines, ranking regulators for one target gene at a time still trails specialist mutual-information methods on some single-cell cohorts.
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
