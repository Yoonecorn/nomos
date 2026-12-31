#!/usr/bin/env python3
"""Reproduce NOMOS open GRN benchmarks and 5-class calibration controls from public data.

Two modes:
  --quick                  Fast (<60 s), self-contained 5-class null suite, planted-network
                           recovery vs baselines, and workflow checks (no downloads needed).
  --all --data-dir ./data  Downloads official public DREAM4, DREAM5, and Jackson 2020 yeast
                           scRNA archives into --data-dir, runs NOMOS and textbook baselines,
                           verifies all 5 null classes, and writes a JSON + Markdown summary.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import nomos
from metrics import evaluate_directed_grn


PUBLIC_URLS = {
    "dream4_zip": "https://gnw.sourceforge.net/resources/DREAM4%20in%20silico%20challenge.zip",
    "dream5_zip": "https://zenodo.org/api/records/17854236/files/1_Challenge_Data_Supplement.zip/content",
    "jackson_expr": "https://zenodo.org/api/records/5272314/files/GSE144820_GSE125162.tsv.gz/content",
    "jackson_gold": "https://zenodo.org/api/records/5272314/files/Tchourine_2018_yeast_gold_standard.tsv/content",
}


def _download(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {url} -> {dst} ...", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    return dst


def _baseline_pearson(X: np.ndarray, tf_idx: np.ndarray) -> np.ndarray:
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    sd = np.linalg.norm(Xc, axis=0, keepdims=True)
    Xn = Xc / np.where(sd > 1e-12, sd, 1.0)
    W = Xn[:, tf_idx].T @ Xn
    W[np.arange(len(tf_idx)), tf_idx] = 0.0
    return W


def _baseline_ridge(X: np.ndarray, tf_idx: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Textbook CellOracle-style standardized Ridge regression from TFs to all genes."""
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, keepdims=True)
    Xn = Xc / np.where(sd > 1e-12, sd, 1.0)
    Xtf = Xn[:, tf_idx]
    gram = Xtf.T @ Xtf + float(alpha) * np.eye(len(tf_idx), dtype=np.float64)
    W = np.linalg.solve(gram, Xtf.T @ Xn)
    W[np.arange(len(tf_idx)), tf_idx] = 0.0
    return W


_HINTED_MISSING: set[str] = set()


def _optional_incumbent_scores(X: np.ndarray, gene_names: list[str], tf_idx: np.ndarray) -> dict[str, np.ndarray]:
    """Run optional installed incumbents (GRNBoost2 via arboreto, PORTIA) if available on PATH."""
    out: dict[str, np.ndarray] = {}
    tf_names = [gene_names[i] for i in tf_idx]
    g_map = {g: i for i, g in enumerate(gene_names)}
    t_map = {t: i for i, t in enumerate(tf_names)}

    if importlib.util.find_spec("portia") is not None:
        try:
            import portia as pt
            ds = pt.GeneExpressionDataset()
            for i in range(X.shape[0]):
                ds.add(pt.Experiment(i, X[i]))
            W_pt = np.asarray(pt.run(ds, tf_idx=list(map(int, tf_idx)), method="fast"), dtype=np.float64)
            out["PORTIA"] = W_pt[tf_idx, :] if W_pt.shape[0] == X.shape[1] else W_pt
        except Exception as exc:
            print(f"  [note] PORTIA skipped on this panel: {exc}")
    elif "portia" not in _HINTED_MISSING:
        _HINTED_MISSING.add("portia")
        print("  [hint] Optional incumbent 'portia-grn' not installed (pip install portia-grn).")

    if importlib.util.find_spec("arboreto") is not None:
        try:
            from arboreto.algo import grnboost2
            df_e = pd.DataFrame(X, columns=gene_names)
            adj = grnboost2(expression_data=df_e, tf_names=tf_names, seed=42, verbose=False)
            W_gb = np.zeros((len(tf_idx), len(gene_names)), dtype=np.float64)
            for tf, tgt, imp in adj.itertuples(index=False):
                ti, gi = t_map.get(str(tf)), g_map.get(str(tgt))
                if ti is not None and gi is not None and gi != tf_idx[ti]:
                    W_gb[ti, gi] = float(imp)
            out["GRNBoost2"] = W_gb
        except Exception as exc:
            print(f"  [note] GRNBoost2 skipped on this panel: {exc}")
    elif "arboreto" not in _HINTED_MISSING:
        _HINTED_MISSING.add("arboreto")
        print("  [hint] Optional incumbent 'arboreto' (GRNBoost2) not installed (pip install arboreto).")

    return out


def _fit_kw(device: str, n_threads: int | None) -> dict:
    return {'device': device, 'n_threads': n_threads} if n_threads is not None else {'device': device}


def run_five_class_nulls(device: str = "cpu", n_threads: int | None = None) -> dict:
    """Verify all 5 finite-sample null calibration & structural invariance classes."""
    rng = np.random.default_rng(2026)
    res: dict[str, object] = {}

    # Class 1: depth-preserving Poisson null (raw, log1p float32, binary) + steep 100x depth gradient
    n_c, g_c = 500, 50
    tfs_c = list(range(8))
    L_c = rng.lognormal(7.0, 0.9, size=n_c)
    p_c = rng.dirichlet(np.full(g_c, 0.8))
    X_raw = rng.poisson(L_c[:, None] * p_c[None, :]).astype(np.float64)
    X_raw[X_raw.sum(axis=1) == 0, 0] = 1.0
    X_lp32 = np.log1p(1e4 * X_raw / X_raw.sum(axis=1, keepdims=True)).astype(np.float32)
    X_bin = (X_raw > 0).astype(np.float64)
    L_grad = np.geomspace(200.0, 20_000.0, n_c)
    X_grad = rng.poisson(L_grad[:, None] * p_c[None, :]).astype(np.float64)
    X_grad[X_grad.sum(axis=1) == 0, 0] = 1.0

    r_raw = nomos.fit(sp.csr_matrix(X_raw), tf_names=tfs_c, compute_fdr=True, **_fit_kw(device, n_threads))
    res["class1_poisson_raw_fp"] = int(r_raw.selected.sum())
    res["class1_log1p_f32_fp"] = int(
        nomos.fit(X_lp32, tf_names=tfs_c, compute_fdr=True, **_fit_kw(device, n_threads)).selected.sum()
    )
    res["class1_binary_fp"] = int(
        nomos.fit(sp.csr_matrix(X_bin), tf_names=tfs_c, compute_fdr=True, **_fit_kw(device, n_threads)).selected.sum()
    )
    res["class1_depth_gradient_fp"] = int(
        nomos.fit(sp.csr_matrix(X_grad), tf_names=tfs_c, compute_fdr=True, **_fit_kw(device, n_threads)).selected.sum()
    )

    # Class 2: row & column permutation invariance
    rp = rng.permutation(n_c)
    cp = rng.permutation(g_c)
    inv_cp = np.argsort(cp)
    r_perm = nomos.fit(
        sp.csr_matrix(X_raw[rp][:, cp]),
        tf_names=[int(inv_cp[i]) for i in tfs_c],
        compute_fdr=True,
        **_fit_kw(device, n_threads),
    )
    res["class2_perm_max_dW"] = float(np.max(np.abs(r_raw.weights - r_perm.weights[:, inv_cp])))
    res["class2_perm_flips"] = int(np.sum(r_raw.selected != r_perm.selected[:, inv_cp]))

    # Class 3: 5-seed determinism on planted signal
    X_sig = X_raw.copy()
    X_sig[:, 10] += rng.poisson(2.0 * X_sig[:, 0])
    sels = [
        nomos.fit(sp.csr_matrix(X_sig), tf_names=tfs_c, compute_fdr=True, seed=s, **_fit_kw(device, n_threads)).selected
        for s in range(5)
    ]
    res["class3_5seed_flips"] = int(sum(int(np.sum(s != sels[0])) for s in sels[1:]))

    # Class 4: role-asymmetric sham perturbation null
    pert_null = np.array(["control"] * 350 + ["G0"] * 75 + ["G1"] * 75)
    res["class4_sham_pert_fp"] = int(
        nomos.fit(
            sp.csr_matrix(X_raw),
            tf_names=["G0", "G1"],
            gene_names=[f"G{i}" for i in range(g_c)],
            perturbation_key=pert_null,
            compute_fdr=True,
            **_fit_kw(device, n_threads),
        ).selected.sum()
    )

    # Class 5: structureless Gaussian nulls across 3 regimes (dual N<G, square N=G, primal N>G)
    for tag, (nn, gg) in [("dual_80x160", (80, 160)), ("square_180x180", (180, 180)), ("primal_500x60", (500, 60))]:
        Xg = rng.standard_normal((nn, gg))
        res[f"class5_{tag}_fp"] = int(
            nomos.fit(Xg, tf_names=tfs_c, compute_fdr=True, **_fit_kw(device, n_threads)).selected.sum()
        )

    return res


def run_quick_planted_and_workflows(device: str = "cpu", n_threads: int | None = None) -> dict:
    """Fast self-contained planted GRN recovery + day-1 workflow contract check."""
    rng = np.random.default_rng(7)
    n, g, n_tfs = 600, 60, 10
    genes = [f"G{i}" for i in range(g)]
    tf_idx = np.arange(n_tfs, dtype=int)

    # Simulate confounded latent cell state + directed signed TF -> target edges
    z_lat = rng.normal(size=(n, 2))
    load = rng.normal(0.0, 0.6, size=(2, g))
    eta = z_lat @ load + rng.normal(0.0, 0.5, size=(n, g))
    true_edges: set[tuple[int, int]] = set()
    true_signs: dict[tuple[int, int], int] = {}
    for ti in range(n_tfs):
        for k in range(3):
            tgt = n_tfs + ti * 3 + k
            sgn = 1 if (k % 2 == 0) else -1
            eta[:, tgt] += sgn * 1.1 * eta[:, ti]
            true_edges.add((ti, tgt))
            true_signs[(ti, tgt)] = sgn
    depth = rng.lognormal(7.2, 0.8, size=n)
    probs = np.exp(np.clip(eta, -4.0, 4.0))
    probs /= probs.sum(axis=1, keepdims=True)
    X = rng.poisson(depth[:, None] * probs).astype(np.float64)
    X[X.sum(axis=1) == 0, 0] = 1.0
    X_csr_arr = sp.csr_array(X)

    t0 = time.perf_counter()
    m = nomos.Nomos(**_fit_kw(device, n_threads))
    res_n = m.fit(X_csr_arr, tf_names=genes[:n_tfs], gene_names=genes, compute_fdr=True)
    t_nomos = time.perf_counter() - t0
    m_nomos = evaluate_directed_grn(res_n.weights, tf_idx, true_edges, true_signs)
    m_pearson = evaluate_directed_grn(_baseline_pearson(np.log1p(X), tf_idx), tf_idx, true_edges, true_signs)
    m_ridge = evaluate_directed_grn(_baseline_ridge(np.log1p(X), tf_idx), tf_idx, true_edges, true_signs)

    # Verify save/load round-trip + bundled catalogs
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "quick.nomos"
        m.save(p)
        m2 = nomos.Nomos.load(p, device=device)
        save_load_max_dw = float(np.max(np.abs(m2.result_.weights - res_n.weights)))

    return {
        "planted_sc_nomos": {k: round(float(v), 4) if np.isfinite(v) else None for k, v in m_nomos.items()},
        "planted_sc_pearson": {k: round(float(v), 4) if np.isfinite(v) else None for k, v in m_pearson.items()},
        "planted_sc_ridge": {k: round(float(v), 4) if np.isfinite(v) else None for k, v in m_ridge.items()},
        "planted_nomos_time_s": round(t_nomos, 3),
        "save_load_max_dW": save_load_max_dw,
        "bundled_human_tfs": len(nomos.load_tf_names("human")),
        "bundled_mouse_tfs": len(nomos.load_tf_names("mouse")),
    }


def _eval_dataset(name: str, X: np.ndarray, gene_names: list[str], tf_idx: np.ndarray, true_edges, device: str, n_threads: int | None):
    t0 = time.perf_counter()
    res = nomos.fit(X, tf_names=tf_idx.tolist(), gene_names=gene_names, compute_fdr=True, **_fit_kw(device, n_threads))
    dt = time.perf_counter() - t0
    row = {
        "dataset": name,
        "shape": [int(X.shape[0]), int(X.shape[1])],
        "n_tfs": int(len(tf_idx)),
        "nomos_time_s": round(dt, 3),
        "nomos_calls_5pct": int(res.selected.sum()) if res.selected is not None else 0,
        "NOMOS": evaluate_directed_grn(res.weights, tf_idx, true_edges),
        "Pearson": evaluate_directed_grn(_baseline_pearson(X, tf_idx), tf_idx, true_edges),
        "Ridge": evaluate_directed_grn(_baseline_ridge(X, tf_idx), tf_idx, true_edges),
    }
    for inc_name, W_inc in _optional_incumbent_scores(X, gene_names, tf_idx).items():
        row[inc_name] = evaluate_directed_grn(W_inc, tf_idx, true_edges)
    return row


def run_public_dream4(data_dir: Path, device: str, n_threads: int | None) -> list[dict]:
    zpath = _download(PUBLIC_URLS["dream4_zip"], data_dir / "dream4_in_silico.zip")
    rows = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for k in range(1, 6):
            prefix = f"DREAM4 in-silico challenge/Size 100/DREAM4 training data/insilico_size100_{k}"
            parts = []
            mf_member = f"DREAM4 in-silico challenge/Size 100 multifactorial/DREAM4 training data/insilico_size100_{k}_multifactorial.tsv"
            if mf_member in zf.namelist():
                with zf.open(mf_member) as fh:
                    parts.append(pd.read_csv(fh, sep="\t"))
            for suffix in ("wildtype", "knockouts", "knockdowns"):
                member = f"{prefix}/insilico_size100_{k}_{suffix}.tsv"
                with zf.open(member) as fh:
                    parts.append(pd.read_csv(fh, sep="\t"))
            ts_member = f"{prefix}/insilico_size100_{k}_timeseries.tsv"
            with zf.open(ts_member) as fh:
                df_ts = pd.read_csv(fh, sep="\t").drop(columns=["Time"], errors="ignore")
            parts.append(df_ts)
            df_all = pd.concat(parts, axis=0, ignore_index=True)
            genes = list(map(str, df_all.columns))
            g_map = {g: i for i, g in enumerate(genes)}
            X = df_all.to_numpy(dtype=np.float64)
            gs_member = f"DREAM4 in-silico challenge/Size 100/DREAM4 gold standards/insilico_size100_{k}_goldstandard.tsv"
            true_edges = set()
            with zf.open(gs_member) as fh:
                for line in fh.read().decode("utf-8").splitlines():
                    u, v, lbl = line.strip().split("\t")
                    if int(float(lbl)) == 1 and u in g_map and v in g_map and u != v:
                        true_edges.add((g_map[u], g_map[v]))
            tf_idx = np.arange(len(genes), dtype=int)
            rows.append(_eval_dataset(f"DREAM4_Net{k}", X, genes, tf_idx, true_edges, device, n_threads))
    return rows


def run_public_dream5(data_dir: Path, device: str, n_threads: int | None) -> list[dict]:
    zpath = _download(PUBLIC_URLS["dream5_zip"], data_dir / "dream5_challenge_data.zip")
    rows = []
    for k, label in [(1, "DREAM5_Net1_InSilico"), (3, "DREAM5_Net3_Ecoli"), (4, "DREAM5_Net4_Yeast")]:
        with zipfile.ZipFile(zpath, "r") as zf:
            with zf.open(f"DREAM5_network_inference_challenge/Network{k}/input data/net{k}_expression_data.tsv") as fh:
                df_e = pd.read_csv(fh, sep="\t")
            with zf.open(f"DREAM5_network_inference_challenge/Network{k}/input data/net{k}_transcription_factors.tsv") as fh:
                tf_list = [l.strip() for l in fh.read().decode("utf-8").splitlines() if l.strip()]
            with zf.open(f"DREAM5_network_inference_challenge/Network{k}/gold standard/DREAM5_NetworkInference_GoldStandard_Network{k}.tsv") as fh:
                gs_lines = fh.read().decode("utf-8").splitlines()
        genes = list(map(str, df_e.columns))
        g_map = {g: i for i, g in enumerate(genes)}
        tf_idx = np.array([g_map[t] for t in tf_list if t in g_map], dtype=int)
        true_edges = set()
        for line in gs_lines:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and int(float(parts[2])) == 1:
                u, v = parts[0], parts[1]
                if u in g_map and v in g_map and u != v:
                    true_edges.add((g_map[u], g_map[v]))
        X = df_e.to_numpy(dtype=np.float64)
        rows.append(_eval_dataset(label, X, genes, tf_idx, true_edges, device, n_threads))
    return rows


def run_public_jackson_yeast(data_dir: Path, device: str, n_threads: int | None) -> dict:
    expr_p = _download(PUBLIC_URLS["jackson_expr"], data_dir / "jackson2020_yeast_expr.tsv.gz")
    gold_p = _download(PUBLIC_URLS["jackson_gold"], data_dir / "jackson2020_yeast_gold.tsv")
    with gzip.open(expr_p, "rt", encoding="utf-8") as fh:
        df_e = pd.read_csv(fh, sep="\t", index_col=0)
    # Keep top 2,000 most variable genes + gold-standard TFs
    gs = pd.read_csv(gold_p, sep="\t", index_col=0)
    genes_all = list(map(str, df_e.columns))
    g_set = set(genes_all)
    tf_names = [str(c) for c in gs.columns if str(c) in g_set]
    var = df_e.var(axis=0).sort_values(ascending=False)
    keep_genes = list(dict.fromkeys(tf_names + list(map(str, var.index[:2000]))))
    df_sub = df_e[keep_genes]
    g_map = {g: i for i, g in enumerate(keep_genes)}
    tf_idx = np.array([g_map[t] for t in tf_names], dtype=int)
    true_edges = set()
    for tgt in gs.index:
        tgt_s = str(tgt)
        if tgt_s not in g_map:
            continue
        gi = g_map[tgt_s]
        for tf_s in tf_names:
            if float(gs.loc[tgt, tf_s]) != 0.0 and g_map[tf_s] != gi:
                true_edges.add((g_map[tf_s], gi))
    X = df_sub.to_numpy(dtype=np.float32)
    return _eval_dataset("Jackson_2020_Yeast_scRNA", X, keep_genes, tf_idx, true_edges, device, n_threads)


def _fmt_metric(d: dict, key: str) -> str:
    val = d.get(key)
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "   n/a"
    return f"{float(val):6.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce NOMOS open GRN benchmarks and 5-class null calibration.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="Fast (<60 s) self-contained calibration + planted benchmark.")
    mode.add_argument("--all", action="store_true", help="Download public open benchmarks (DREAM4/DREAM5/Jackson) and run full comparison.")
    ap.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for downloaded public benchmark files (--all).")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    ap.add_argument("--n-threads", type=int, default=None, help="CPU worker / BLAS thread count.")
    ap.add_argument("--out", type=Path, default=None, help="Optional path for JSON summary output.")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print(f"NOMOS v{nomos.__version__} reproduction ({'quick' if args.quick else 'all'}, device={args.device})", flush=True)

    nulls = run_five_class_nulls(device=args.device, n_threads=args.n_threads)
    fp_keys = [k for k in nulls if k.endswith("_fp") or k.endswith("_flips")]
    total_fp = sum(int(nulls[k]) for k in fp_keys)
    print(f"5-class null suite: total_false_calls_and_flips={total_fp} (perm_max_dW={nulls['class2_perm_max_dW']:.2e})")
    assert total_fp == 0, f"Null calibration failure: {nulls}"

    summary: dict[str, object] = {
        "nomos_version": nomos.__version__,
        "mode": "quick" if args.quick else "all",
        "device": args.device,
        "five_class_nulls": nulls,
    }

    if args.quick:
        q = run_quick_planted_and_workflows(device=args.device, n_threads=args.n_threads)
        summary["quick_check"] = q
        print(
            f"Planted scRNA GRN | NOMOS EPR={q['planted_sc_nomos']['epr']} AUROC={q['planted_sc_nomos']['auroc']} "
            f"| Pearson EPR={q['planted_sc_pearson']['epr']} | Ridge EPR={q['planted_sc_ridge']['epr']} "
            f"| save/load dW={q['save_load_max_dW']:.1e} | TFs: human={q['bundled_human_tfs']}, mouse={q['bundled_mouse_tfs']}"
        )
    else:
        rows = []
        rows.extend(run_public_dream4(args.data_dir, args.device, args.n_threads))
        rows.extend(run_public_dream5(args.data_dir, args.device, args.n_threads))
        rows.append(run_public_jackson_yeast(args.data_dir, args.device, args.n_threads))
        summary["benchmarks"] = rows
        print("\n| Dataset | NOMOS EPR | Pearson EPR | Ridge EPR | NOMOS AUROC | Time (s) |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| {r['dataset']} | {_fmt_metric(r['NOMOS'], 'epr')} | {_fmt_metric(r['Pearson'], 'epr')} "
                f"| {_fmt_metric(r['Ridge'], 'epr')} | {_fmt_metric(r['NOMOS'], 'auroc')} | {r['nomos_time_s']:6.2f} |"
            )
        print(
            "\nAdditional public single-cell Perturb-seq/multiome accessions (loadable via GEO/SCP/pertpy): "
            "Papalexi 2021 (GSE153056), Frangieh 2021 (Broad SCP1064), NeurIPS 2021 BMMC (GSE194122), Replogle 2022 K562."
        )

    summary["elapsed_s"] = round(time.perf_counter() - t_start, 3)
    out_path = args.out or (None if args.quick else (args.data_dir / "reproduce_summary.json"))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"Wrote summary JSON -> {out_path}")
    print(f"Done in {summary['elapsed_s']}s.")


if __name__ == "__main__":
    main()
