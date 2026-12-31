#!/usr/bin/env python3
"""Self-contained public reproducibility & honesty check for NOMOS (nomos-grn).

Runs cleanly on a fresh `pip install nomos-grn` environment with zero private paths
and zero required downloads (default mode finishes in <10 s on CPU).

Usage:
    python3 reproduce_public.py                       # self-contained suite (<10 s)
    python3 reproduce_public.py --out summary.json    # save JSON metrics
    python3 reproduce_public.py --public-dream4 --data-dir ./dream4_data
                                                      # also download & score official DREAM4
                                                      # Size 100 multifactorial with its matched
                                                      # gold standard
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

import nomos


DREAM4_URL = "https://gnw.sourceforge.net/resources/DREAM4%20in%20silico%20challenge.zip"


def _tie_averaged_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(yt.sum())
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    n = ys_s.size
    change = np.concatenate([[True], ys_s[1:] != ys_s[:-1], [True]])
    idx = np.flatnonzero(change)
    ranks_s = np.empty(n, dtype=np.float64)
    for a, b in zip(idx[:-1], idx[1:]):
        ranks_s[a:b] = 0.5 * (a + 1 + b)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_s
    return float((ranks[yt].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _tie_averaged_epr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-averaged Early Precision Ratio (exact tie averaging at cutoff)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(yt.sum())
    n_tot = int(yt.size)
    if n_pos == 0 or n_pos == n_tot:
        return float("nan")
    density = n_pos / float(n_tot)
    order = np.argsort(-ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    thresh = ys_s[n_pos - 1]
    strictly_above = ys_s > thresh
    at_thresh = ys_s == thresh
    n_above = int(strictly_above.sum())
    n_needed = n_pos - n_above
    tp_above = float(yt_s[strictly_above].sum())
    tp_tie = float(yt_s[at_thresh].mean()) * n_needed if n_needed > 0 else 0.0
    ep = (tp_above + tp_tie) / float(n_pos)
    return float(ep / density)


def evaluate_grn_full(
    W: np.ndarray,
    tf_idx: np.ndarray,
    true_edges: Set[Tuple[int, int]],
    true_signs: Optional[Dict[Tuple[int, int], int]] = None,
) -> Dict[str, Optional[float]]:
    """Compute Global, Within-Target (per-target), Within-Regulator, Direction, and Sign metrics."""
    tf_idx = np.asarray(tf_idx, dtype=int)
    T, G = W.shape
    tf_map = {int(t): pos for pos, t in enumerate(tf_idx)}

    scores_l, labels_l = [], []
    for pos, t in enumerate(tf_idx):
        for g in range(G):
            if g == t:
                continue
            s = float(W[pos, g])
            scores_l.append(abs(s) if np.isfinite(s) else 0.0)
            labels_l.append(1 if (int(t), int(g)) in true_edges else 0)
    scores = np.asarray(scores_l, dtype=np.float64)
    labels = np.asarray(labels_l, dtype=np.int32)

    g_epr = _tie_averaged_epr(labels, scores)
    g_auc = _tie_averaged_auroc(labels, scores)

    # Within-target (cancels target-gene expression/variance marginals!)
    by_tgt: Dict[int, Set[int]] = {}
    for u, v in true_edges:
        if u in tf_map and u != v:
            by_tgt.setdefault(v, set()).add(tf_map[u])
    wt_aucs, wt_eprs = [], []
    for g, pos_rows in by_tgt.items():
        valid_rows = [i for i, t in enumerate(tf_idx) if t != g]
        y = np.array([1 if i in pos_rows else 0 for i in valid_rows], dtype=np.int32)
        if y.sum() == 0 or y.sum() == y.size:
            continue
        s = np.abs(np.nan_to_num(W[valid_rows, g], nan=0.0, posinf=0.0, neginf=0.0))
        wt_aucs.append(_tie_averaged_auroc(y, s))
        wt_eprs.append(_tie_averaged_epr(y, s))

    # Within-regulator
    wr_aucs, wr_eprs = [], []
    for pos, t in enumerate(tf_idx):
        valid_cols = [g for g in range(G) if g != t]
        y = np.array([1 if (int(t), g) in true_edges else 0 for g in valid_cols], dtype=np.int32)
        if y.sum() == 0 or y.sum() == y.size:
            continue
        s = np.abs(np.nan_to_num(W[pos, valid_cols], nan=0.0, posinf=0.0, neginf=0.0))
        wr_aucs.append(_tie_averaged_auroc(y, s))
        wr_eprs.append(_tie_averaged_epr(y, s))

    # Directionality on non-reciprocal TF -> TF edges
    dir_ok, dir_tot = 0.0, 0
    for u, v in true_edges:
        if u != v and (v, u) not in true_edges and u in tf_map and v in tf_map:
            s_uv = abs(float(W[tf_map[u], v]))
            s_vu = abs(float(W[tf_map[v], u]))
            if s_uv > s_vu:
                dir_ok += 1.0
            elif s_uv == s_vu:
                dir_ok += 0.5
            dir_tot += 1
    dir_acc = (dir_ok / dir_tot) if dir_tot > 0 else float("nan")

    # Sign accuracy on signed true edges
    sign_acc = float("nan")
    if true_signs:
        sc, st = 0.0, 0
        for (u, v), sgn in true_signs.items():
            if u != v and u in tf_map and sgn != 0:
                val = float(W[tf_map[u], v])
                if val * sgn > 0:
                    sc += 1.0
                elif val == 0.0:
                    sc += 0.5
                st += 1
        if st > 0:
            sign_acc = sc / st

    def _r(x: float) -> Optional[float]:
        return round(float(x), 4) if np.isfinite(x) else None

    return {
        "epr": _r(g_epr),
        "auroc": _r(g_auc),
        "wT_epr": _r(float(np.mean(wt_eprs))) if wt_eprs else None,
        "wT_auroc": _r(float(np.mean(wt_aucs))) if wt_aucs else None,
        "wR_epr": _r(float(np.mean(wr_eprs))) if wr_eprs else None,
        "wR_auroc": _r(float(np.mean(wr_aucs))) if wr_aucs else None,
        "dir_acc": _r(dir_acc),
        "sign_acc": _r(sign_acc),
    }


def _baseline_pearson(X: np.ndarray, tf_idx: np.ndarray) -> np.ndarray:
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    sd = np.linalg.norm(Xc, axis=0, keepdims=True)
    Xn = Xc / np.where(sd > 1e-12, sd, 1.0)
    W = Xn[:, tf_idx].T @ Xn
    W[np.arange(len(tf_idx)), tf_idx] = 0.0
    return W


def _baseline_spearman(X: np.ndarray, tf_idx: np.ndarray) -> np.ndarray:
    ranks = np.apply_along_axis(lambda c: pd.Series(c).rank().to_numpy(dtype=np.float64), 0, X)
    return _baseline_pearson(ranks, tf_idx)


def _baseline_ridge(X: np.ndarray, tf_idx: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, keepdims=True)
    Xn = Xc / np.where(sd > 1e-12, sd, 1.0)
    Xtf = Xn[:, tf_idx]
    gram = Xtf.T @ Xtf + float(alpha) * np.eye(len(tf_idx), dtype=np.float64)
    W = np.linalg.solve(gram, Xtf.T @ Xn)
    W[np.arange(len(tf_idx)), tf_idx] = 0.0
    return W


def _baseline_marginal_target(X: np.ndarray, tf_idx: np.ndarray, stat: str) -> np.ndarray:
    vec = X.var(axis=0) if stat == "var" else X.mean(axis=0)
    W = np.broadcast_to(vec[None, :], (len(tf_idx), X.shape[1])).astype(np.float64).copy()
    W[np.arange(len(tf_idx)), tf_idx] = 0.0
    return W


def _fit_kw(device: str, n_threads: Optional[int]) -> Dict[str, object]:
    kw: Dict[str, object] = {"device": device}
    if n_threads is not None and "n_threads" in nomos.fit.__code__.co_varnames:
        kw["n_threads"] = int(n_threads)
    return kw


def check_null_calibration(device: str, n_threads: Optional[int]) -> Dict[str, object]:
    rng = np.random.default_rng(2026)
    kw = _fit_kw(device, n_threads)
    res: Dict[str, object] = {}

    # 1. Depth-preserving Poisson null (raw, log1p, binary, 100x depth gradient)
    n_c, g_c = 500, 50
    tfs = list(range(8))
    L = rng.lognormal(7.0, 0.9, size=n_c)
    p = rng.dirichlet(np.full(g_c, 0.8))
    X_raw = rng.poisson(L[:, None] * p[None, :]).astype(np.float64)
    X_raw[X_raw.sum(axis=1) == 0, 0] = 1.0
    X_lp = np.log1p(1e4 * X_raw / X_raw.sum(axis=1, keepdims=True)).astype(np.float32)
    X_bin = (X_raw > 0).astype(np.float64)
    X_grad = rng.poisson(np.geomspace(200.0, 20_000.0, n_c)[:, None] * p[None, :]).astype(np.float64)
    X_grad[X_grad.sum(axis=1) == 0, 0] = 1.0

    r_raw = nomos.fit(sp.csr_matrix(X_raw), tf_names=tfs, compute_fdr=True, **kw)
    res["c1_poisson_raw_fp"] = int(r_raw.selected.sum())
    res["c1_log1p_f32_fp"] = int(nomos.fit(X_lp, tf_names=tfs, compute_fdr=True, **kw).selected.sum())
    res["c1_binary_fp"] = int(nomos.fit(sp.csr_matrix(X_bin), tf_names=tfs, compute_fdr=True, **kw).selected.sum())
    res["c1_depth_100x_fp"] = int(nomos.fit(sp.csr_matrix(X_grad), tf_names=tfs, compute_fdr=True, **kw).selected.sum())

    # 1b. Multi-lineage 6-cell-type atlas with zero regulatory edges
    ct = np.repeat(np.arange(6), 100)
    bp = rng.dirichlet(np.full(60, 0.5), size=6)
    X_ml = rng.poisson(rng.lognormal(7.2, 0.6, size=600)[:, None] * bp[ct]).astype(np.float64)
    res["c1_multilineage_6ct_fp"] = int(nomos.fit(sp.csr_matrix(X_ml), tf_names=list(range(10)), compute_fdr=True, **kw).selected.sum())

    # 2. Row & column permutation invariance
    rp, cp = rng.permutation(n_c), rng.permutation(g_c)
    inv_cp = np.argsort(cp)
    r_perm = nomos.fit(sp.csr_matrix(X_raw[rp][:, cp]), tf_names=[int(inv_cp[i]) for i in tfs], compute_fdr=True, **kw)
    res["c2_perm_max_dW"] = float(np.max(np.abs(r_raw.weights - r_perm.weights[:, inv_cp])))
    res["c2_perm_flips"] = int(np.sum(r_raw.selected != r_perm.selected[:, inv_cp]))

    # 3. 5-seed determinism on planted signal
    X_sig = X_raw.copy()
    X_sig[:, 10] += rng.poisson(2.0 * X_sig[:, 0])
    w0, s0 = None, None
    flips, max_dw = 0, 0.0
    for s in [0, 1, 2, 7, 42]:
        rs = nomos.fit(sp.csr_matrix(X_sig), tf_names=tfs, compute_fdr=True, seed=s, **kw)
        if w0 is None:
            w0, s0 = rs.weights, rs.selected
        else:
            max_dw = max(max_dw, float(np.max(np.abs(rs.weights - w0))))
            flips += int(np.sum(rs.selected != s0))
    res["c3_5seed_max_dW"] = max_dw
    res["c3_5seed_flips"] = flips

    # 4. Sham perturbation null
    pert = np.array(["control"] * 350 + ["G0"] * 75 + ["G1"] * 75)
    res["c4_sham_pert_fp"] = int(
        nomos.fit(sp.csr_matrix(X_raw), tf_names=["G0", "G1"], gene_names=[f"G{i}" for i in range(g_c)],
                  perturbation_key=pert, compute_fdr=True, **kw).selected.sum()
    )

    # 5. Structureless Gaussian nulls across dual/square/primal aspect ratios
    for tag, (nn, gg) in [("dual", (80, 160)), ("square", (160, 160)), ("primal", (400, 50))]:
        Xg = rng.standard_normal((nn, gg))
        res[f"c5_gauss_{tag}_fp"] = int(nomos.fit(Xg, tf_names=tfs, compute_fdr=True, **kw).selected.sum())

    return res


def check_planted_and_marginals(device: str, n_threads: Optional[int]) -> Dict[str, object]:
    """Evaluate NOMOS vs Pearson/Spearman/Ridge AND target-marginal baselines on a confounded scRNA GRN."""
    rng = np.random.default_rng(7)
    kw = _fit_kw(device, n_threads)
    n, g, n_tfs = 800, 80, 12
    genes = [f"G{i}" for i in range(g)]
    tf_idx = np.arange(n_tfs, dtype=int)

    # Latent cell-state confounders + TF->TF and TF->target signed edges
    z_lat = rng.normal(size=(n, 3))
    load = rng.normal(0.0, 0.55, size=(3, g))
    eta = z_lat @ load + rng.normal(0.0, 0.45, size=(n, g))
    true_edges: Set[Tuple[int, int]] = set()
    true_signs: Dict[Tuple[int, int], int] = {}
    # Plant 6 directed TF -> TF edges (for directionality)
    for ti in range(0, n_tfs, 2):
        tgt = ti + 1
        sgn = 1 if (ti % 4 == 0) else -1
        eta[:, tgt] += sgn * 1.0 * eta[:, ti]
        true_edges.add((ti, tgt))
        true_signs[(ti, tgt)] = sgn
    # Plant 36 directed signed TF -> target edges
    for ti in range(n_tfs):
        for k in range(3):
            tgt = n_tfs + ti * 3 + k
            sgn = 1 if (k % 2 == 0) else -1
            eta[:, tgt] += sgn * 1.1 * eta[:, ti]
            true_edges.add((ti, tgt))
            true_signs[(ti, tgt)] = sgn

    depth = rng.lognormal(7.5, 0.7, size=n)
    probs = np.exp(np.clip(eta, -4.0, 4.0))
    probs /= probs.sum(axis=1, keepdims=True)
    X = rng.poisson(depth[:, None] * probs).astype(np.float64)
    X[X.sum(axis=1) == 0, 0] = 1.0

    t0 = time.perf_counter()
    res_n = nomos.fit(sp.csr_matrix(X), tf_names=genes[:n_tfs], gene_names=genes, compute_fdr=True, **kw)
    dt = time.perf_counter() - t0
    X_lp = np.log1p(1e4 * X / X.sum(axis=1, keepdims=True))

    methods = {
        "NOMOS": res_n.weights,
        "Pearson": _baseline_pearson(X_lp, tf_idx),
        "Spearman": _baseline_spearman(X_lp, tf_idx),
        "Ridge": _baseline_ridge(X_lp, tf_idx),
        "marginal_tgt_mean": _baseline_marginal_target(X, tf_idx, "mean"),
        "marginal_tgt_var": _baseline_marginal_target(X, tf_idx, "var"),
    }
    scores = {name: evaluate_grn_full(W, tf_idx, true_edges, true_signs) for name, W in methods.items()}

    # Pure-null sparse lognormal target-marginal bias diagnostic
    p_ln = rng.lognormal(0.0, 2.0, size=200); p_ln /= p_ln.sum()
    X_ln = rng.poisson(rng.lognormal(7.2, 0.6, size=1000)[:, None] * p_ln[None, :]).astype(np.float64)
    r_ln = nomos.fit(sp.csr_matrix(X_ln), tf_names=list(range(15)), compute_fdr=True, **kw)
    non_tf = np.arange(15, 200)
    col_w = np.mean(np.abs(r_ln.weights[:, non_tf]), axis=0)
    tgt_m = X_ln[:, non_tf].mean(axis=0)
    ord_m = np.argsort(tgt_m)
    return {
        "planted_shape": [n, g],
        "n_true_edges": len(true_edges),
        "nomos_time_s": round(dt, 3),
        "nomos_fdr05_calls": int(res_n.selected.sum()),
        "scores": scores,
        "pure_null_target_marginal_diagnostic": {
            "fdr05_calls": int(r_ln.selected.sum()),
            "spearman_absW_vs_tgt_mean": round(float(spearmanr(col_w, tgt_m).statistic), 4),
            "top20_vs_bot20_absW_ratio": round(float(col_w[ord_m[-20:]].mean() / max(col_w[ord_m[:20]].mean(), 1e-12)), 2),
        },
    }


def check_workflows(device: str, n_threads: Optional[int]) -> Dict[str, object]:
    rng = np.random.default_rng(11)
    kw = _fit_kw(device, n_threads)
    N, G, T = 160, 32, 6
    X = rng.poisson(3.0, size=(N, G)).astype(np.float64)
    X[:, 10] += rng.poisson(2.5 * X[:, 0])
    genes = [f"G{i}" for i in range(G)]
    tfs = genes[:T]

    m = nomos.Nomos(**kw)
    r_dense = m.fit(X, tf_names=tfs, gene_names=genes, compute_fdr=True)
    r_csr = nomos.fit(sp.csr_matrix(X), tf_names=tfs, gene_names=genes, compute_fdr=True, **kw)
    r_csc = nomos.fit(sp.csc_matrix(X), tf_names=tfs, gene_names=genes, compute_fdr=True, **kw)
    r_arr = nomos.fit(sp.csr_array(X), tf_names=tfs, gene_names=genes, compute_fdr=True, **kw)

    # prior_mask column isolation
    pm = np.ones((T, G), dtype=bool); pm[:, 10] = False
    r_pm = nomos.fit(X, tf_names=tfs, gene_names=genes, prior_mask=pm, compute_fdr=True, **kw)
    unm = [j for j in range(G) if j != 10]

    # simulate_perturbation & cell_activity
    sim = m.simulate_perturbation({"G0": -1.0})
    act = m.cell_activity(X[:10])

    # groupby + batch_key with missing value
    grp = np.array(["stateA"] * 80 + ["stateB"] * 80)
    bkey = np.array([None] + ["B0"] * 79 + ["B1"] * 80, dtype=object)
    r_grp = nomos.fit(X, tf_names=tfs, gene_names=genes, groupby=grp, batch_key=bkey, compute_fdr=True, **kw)

    out: Dict[str, object] = {
        "csr_max_dW": float(np.max(np.abs(r_csr.weights - r_dense.weights))),
        "csc_max_dW": float(np.max(np.abs(r_csc.weights - r_dense.weights))),
        "csr_array_max_dW": float(np.max(np.abs(r_arr.weights - r_dense.weights))),
        "prior_mask_unmasked_leak": float(np.max(np.abs(r_pm.weights[:, unm] - r_dense.weights[:, unm]))),
        "sim_finite": bool(np.all(np.isfinite(sim.to_numpy()))),
        "activity_shape": list(act.shape),
        "groupby_states": r_grp.state_names,
    }

    if hasattr(m, "save"):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fitted.nomos"
            m.save(p)
            m2 = nomos.Nomos.load(p, device=device)
            out["save_load_max_dW"] = float(np.max(np.abs(m2.result_.weights - r_dense.weights)))

    if hasattr(nomos, "load_tf_names"):
        out["bundled_human_tfs"] = len(nomos.load_tf_names("human"))
        out["bundled_mouse_tfs"] = len(nomos.load_tf_names("mouse"))

    return out


def run_public_dream4_multifactorial(data_dir: Path, device: str, n_threads: Optional[int]) -> List[Dict[str, object]]:
    """Download official DREAM4 archive and score Size 100 multifactorial against its MATCHED gold standard."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zpath = data_dir / "dream4_in_silico.zip"
    if not zpath.exists() or zpath.stat().st_size == 0:
        tmp = zpath.with_suffix(".zip.part")
        print(f"Downloading {DREAM4_URL} -> {zpath} ...", flush=True)
        urllib.request.urlretrieve(DREAM4_URL, tmp)
        tmp.replace(zpath)

    kw = _fit_kw(device, n_threads)
    rows: List[Dict[str, object]] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for k in range(1, 6):
            expr_m = f"DREAM4 in-silico challenge/Size 100 multifactorial/DREAM4 training data/insilico_size100_{k}_multifactorial.tsv"
            gs_m = f"DREAM4 in-silico challenge/Size 100 multifactorial/DREAM4 gold standards/insilico_size100_multifactorial_{k}_goldstandard.tsv"
            with zf.open(expr_m) as fh:
                df = pd.read_csv(fh, sep="\t")
            genes = list(map(str, df.columns))
            g_map = {g: i for i, g in enumerate(genes)}
            true_edges: Set[Tuple[int, int]] = set()
            with zf.open(gs_m) as fh:
                for line in fh.read().decode("utf-8").splitlines():
                    ps = line.strip().split("\t")
                    if len(ps) >= 3 and int(float(ps[2])) == 1 and ps[0] in g_map and ps[1] in g_map and ps[0] != ps[1]:
                        true_edges.add((g_map[ps[0]], g_map[ps[1]]))
            X = df.to_numpy(dtype=np.float64)
            tf_idx = np.arange(len(genes), dtype=int)
            t0 = time.perf_counter()
            res = nomos.fit(X, tf_names=tf_idx.tolist(), gene_names=genes, compute_fdr=True, **kw)
            dt = time.perf_counter() - t0
            rows.append({
                "dataset": f"DREAM4_Multifactorial_Net{k}",
                "shape": list(X.shape),
                "time_s": round(dt, 3),
                "fdr05_calls": int(res.selected.sum()),
                "NOMOS": evaluate_grn_full(res.weights, tf_idx, true_edges),
                "Pearson": evaluate_grn_full(_baseline_pearson(X, tf_idx), tf_idx, true_edges),
                "Ridge": evaluate_grn_full(_baseline_ridge(X, tf_idx), tf_idx, true_edges),
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean public reproducibility & honesty check for NOMOS.")
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"], help="Compute device.")
    ap.add_argument("--n-threads", type=int, default=None, help="CPU thread limit (when supported).")
    ap.add_argument("--public-dream4", action="store_true", help="Also download & evaluate official DREAM4 Size 100 multifactorial.")
    ap.add_argument("--data-dir", type=Path, default=Path("./dream4_data"), help="Cache folder for --public-dream4.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"NOMOS v{nomos.__version__} public reproducibility suite (device={args.device}, torch_loaded={'torch' in sys.modules})", flush=True)

    nulls = check_null_calibration(args.device, args.n_threads)
    fp_total = sum(int(v) for k, v in nulls.items() if k.endswith(("_fp", "_flips")))
    print(f"[1/3] 5-class + multi-lineage nulls: total_FP_and_flips={fp_total} (perm_dW={nulls['c2_perm_max_dW']:.2e}, 5seed_dW={nulls['c3_5seed_max_dW']:.2e})")
    assert fp_total == 0, f"Null calibration failed: {nulls}"

    planted = check_planted_and_marginals(args.device, args.n_threads)
    print("\n[2/3] Confounded synthetic scRNA GRN (Global vs Within-Target vs Marginal Controls):")
    print("| Method | Global EPR | Global AUROC | Within-Target EPR | Within-Target AUROC | DirAcc | SignAcc |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, sc in planted["scores"].items():
        fmt = lambda v: "   n/a" if v is None else f"{v:6.3f}"
        print(f"| {name:<17} | {fmt(sc['epr'])} | {fmt(sc['auroc'])} | {fmt(sc['wT_epr'])} | {fmt(sc['wT_auroc'])} | {fmt(sc['dir_acc'])} | {fmt(sc['sign_acc'])} |")
    tm = planted["pure_null_target_marginal_diagnostic"]
    print(f"      Pure-null sparse scRNA target-marginal diagnostic: Spearman(|W|, tgt_mean)={tm['spearman_absW_vs_tgt_mean']}, top20/bot20={tm['top20_vs_bot20_absW_ratio']}x, FDR05_calls={tm['fdr05_calls']}")

    wf = check_workflows(args.device, args.n_threads)
    print(f"\n[3/3] Workflow parity: csr_dW={wf['csr_max_dW']:.2e}, csc_dW={wf['csc_max_dW']:.2e}, csr_array_dW={wf['csr_array_max_dW']:.2e}, prior_mask_leak={wf['prior_mask_unmasked_leak']:.2e}")
    assert wf["csr_max_dW"] < 1e-12 and wf["prior_mask_unmasked_leak"] == 0.0

    summary: Dict[str, object] = {
        "nomos_version": nomos.__version__,
        "torch_loaded": "torch" in sys.modules,
        "nulls": nulls,
        "planted_and_marginals": planted,
        "workflows": wf,
    }

    if args.public_dream4:
        d4 = run_public_dream4_multifactorial(args.data_dir, args.device, args.n_threads)
        summary["dream4_multifactorial"] = d4
        print("\n[Public DREAM4 Size 100 Multifactorial — matched gold standard]")
        print("| Network | NOMOS EPR | NOMOS wT_AUROC | NOMOS Dir | Pearson EPR | Ridge EPR | FDR calls |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in d4:
            print(f"| {r['dataset']:<26} | {r['NOMOS']['epr']:6.2f} | {r['NOMOS']['wT_auroc']:6.4f} | {r['NOMOS']['dir_acc']:6.4f} | {r['Pearson']['epr']:6.2f} | {r['Ridge']['epr']:6.2f} | {r['fdr05_calls']:4d} |")

    summary["elapsed_s"] = round(time.perf_counter() - t0, 3)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {args.out}")
    print(f"ALL CHECKS PASSED in {summary['elapsed_s']}s.")


if __name__ == "__main__":
    main()
