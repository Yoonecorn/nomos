import numpy as np
try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:
    def average_precision_score(y_true, y_score) -> float:
        """Exact tie-aware step-function average precision matching scikit-learn without sklearn installed."""
        yt = np.asarray(y_true, dtype=np.float64).ravel()
        ys = np.asarray(y_score, dtype=np.float64).ravel()
        n_pos = float(yt.sum())
        if n_pos <= 0.0:
            return 0.0
        order = np.argsort(-ys, kind="mergesort")
        ys_s = ys[order]
        yt_s = yt[order]
        distinct = np.flatnonzero(np.diff(ys_s))
        thresh_idx = np.concatenate([distinct, [ys_s.size - 1]])
        tps = np.cumsum(yt_s)[thresh_idx]
        fps = (1.0 + thresh_idx) - tps
        prec = tps / (tps + fps)
        rec = tps / n_pos
        d_rec = np.diff(np.concatenate([[0.0], rec]))
        return float(np.sum(d_rec * prec))

    def roc_auc_score(y_true, y_score) -> float:
        """Exact tie-averaged Mann-Whitney AUROC matching scikit-learn without sklearn installed."""
        yt = np.asarray(y_true, dtype=np.bool_).ravel()
        ys = np.asarray(y_score, dtype=np.float64).ravel()
        n_pos = int(yt.sum())
        n_neg = int(yt.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        order = np.argsort(ys, kind="mergesort")
        ys_s = ys[order]
        n = ys_s.size
        # Tie-averaged 1-based ranks
        change = np.concatenate([[True], ys_s[1:] != ys_s[:-1], [True]])
        idx = np.flatnonzero(change)
        ranks_s = np.empty(n, dtype=np.float64)
        for a, b in zip(idx[:-1], idx[1:]):
            ranks_s[a:b] = 0.5 * (a + 1 + b)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = ranks_s
        return float((ranks[yt].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _tie_averaged_epr(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-averaged Early Precision Ratio at top n_pos predictions."""
    yt = np.asarray(labels, dtype=np.float64).ravel()
    ys = np.asarray(scores, dtype=np.float64).ravel()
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


def evaluate_directed_grn(
    W: np.ndarray,
    tf_indices: np.ndarray,
    true_edges: set[tuple[int, int]],
    true_signs: dict[tuple[int, int], int] | None = None,
    tested_pairs: set[tuple[int, int]] | None = None,
) -> dict:
    """
    Evaluate a directed GRN score matrix W of shape (T, G) (or (G, G))
    where W[t_pos, g] is the directed regulatory score from tf_indices[t_pos] -> g.
    Self-loops (tf == g) are excluded following official BEELINE evaluation.
    When ``tested_pairs`` is supplied (e.g. DREAM5 official gold-standard universe),
    evaluation is restricted strictly to those tested (tf, target) pairs.
    """
    tf_indices = np.asarray(tf_indices, dtype=int)
    G = W.shape[1]
    if W.shape[0] == G and len(tf_indices) < G:
        W_tg = W[tf_indices, :]
    else:
        W_tg = W

    tf_map = {int(t): pos for pos, t in enumerate(tf_indices)}
    scores_list = []
    signed_list = []
    labels_list = []
    by_tgt_tested: dict[int, list[tuple[int, int]]] = {}
    if tested_pairs is not None:
        for (u, v) in sorted(tested_pairs):
            if u == v or u not in tf_map or not (0 <= v < G):
                continue
            pos = tf_map[u]
            s = float(W_tg[pos, v])
            lbl = 1 if (u, v) in true_edges else 0
            scores_list.append(abs(s))
            signed_list.append(s)
            labels_list.append(lbl)
            by_tgt_tested.setdefault(v, []).append((pos, lbl))
    else:
        for pos, t in enumerate(tf_indices):
            ti = int(t)
            for g in range(G):
                if g == ti:
                    continue
                s = float(W_tg[pos, g])
                lbl = 1 if (ti, g) in true_edges else 0
                scores_list.append(abs(s))
                signed_list.append(s)
                labels_list.append(lbl)

    scores = np.nan_to_num(np.asarray(scores_list, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    signed = np.nan_to_num(np.asarray(signed_list, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    labels = np.asarray(labels_list, dtype=np.int32)

    n_pos = int(labels.sum())
    n_tot = len(labels)
    if n_pos == 0 or n_pos == n_tot:
        return {
            "epr": np.nan, "auprc_ratio": np.nan, "auroc": np.nan,
            "wT_auroc": np.nan, "wT_epr": np.nan,
            "dir_acc": np.nan, "sign_acc": np.nan, "n_pos": n_pos,
        }

    density = n_pos / float(n_tot)
    epr = _tie_averaged_epr(labels, scores)
    auprc = float(average_precision_score(labels, scores))
    auprc_ratio = auprc / density
    auroc = float(roc_auc_score(labels, scores))

    # Within-target AUROC & EPR (cancels target-gene marginal expression/variance bias)
    wt_aucs, wt_eprs = [], []
    if tested_pairs is not None:
        for v, pairs_v in by_tgt_tested.items():
            rows_v = [p for p, _ in pairs_v]
            y_v = np.asarray([l for _, l in pairs_v], dtype=np.int32)
            if y_v.sum() == 0 or y_v.sum() == y_v.size:
                continue
            s_v = np.abs(np.nan_to_num(W_tg[rows_v, v], nan=0.0, posinf=0.0, neginf=0.0))
            wt_aucs.append(float(roc_auc_score(y_v, s_v)))
            wt_eprs.append(_tie_averaged_epr(y_v, s_v))
    else:
        by_tgt: dict[int, set[int]] = {}
        for (u, v) in true_edges:
            if u != v and u in tf_map and 0 <= v < G:
                by_tgt.setdefault(v, set()).add(tf_map[u])
        for g, pos_rows in by_tgt.items():
            valid_rows = [i for i, t in enumerate(tf_indices) if int(t) != g]
            y_v = np.asarray([1 if i in pos_rows else 0 for i in valid_rows], dtype=np.int32)
            if y_v.sum() == 0 or y_v.sum() == y_v.size:
                continue
            s_v = np.abs(np.nan_to_num(W_tg[valid_rows, g], nan=0.0, posinf=0.0, neginf=0.0))
            wt_aucs.append(float(roc_auc_score(y_v, s_v)))
            wt_eprs.append(_tie_averaged_epr(y_v, s_v))
    wt_auroc = float(np.mean(wt_aucs)) if wt_aucs else np.nan
    wt_epr = float(np.mean(wt_eprs)) if wt_eprs else np.nan

    # Directionality asymmetry: among non-reciprocal true edges (u->v) where v is also a TF
    dir_correct = 0.0
    dir_total = 0
    for (u, v) in true_edges:
        if u == v:
            continue
        if (v, u) not in true_edges and u in tf_map and v in tf_map:
            if tested_pairs is not None and ((u, v) not in tested_pairs or (v, u) not in tested_pairs):
                continue
            s_uv = abs(float(W_tg[tf_map[u], v]))
            s_vu = abs(float(W_tg[tf_map[v], u]))
            if s_uv > s_vu:
                dir_correct += 1.0
            elif s_uv == s_vu:
                dir_correct += 0.5
            dir_total += 1
    dir_acc = (dir_correct / dir_total) if dir_total > 0 else np.nan

    # Sign concordance on true signed edges
    sign_acc = np.nan
    if true_signs:
        sc = 0.0
        st = 0
        for (u, v), sgn in true_signs.items():
            if u == v or u not in tf_map or sgn == 0:
                continue
            val = float(W_tg[tf_map[u], v])
            if val * sgn > 0:
                sc += 1.0
            elif val == 0:
                sc += 0.5
            st += 1
        if st > 0:
            sign_acc = sc / st

    return {
        "epr": epr,
        "auprc_ratio": auprc_ratio,
        "auroc": auroc,
        "wT_auroc": wt_auroc,
        "wT_epr": wt_epr,
        "dir_acc": dir_acc,
        "sign_acc": sign_acc,
        "n_pos": n_pos,
        "n_tested": n_tot,
        "density": density,
    }


def evaluate_perturbation_shift(pred_delta: np.ndarray, true_delta: np.ndarray, exclude_idx: list[int] | None = None, top_k: int = 50) -> dict:
    mask = np.ones(len(true_delta), dtype=bool)
    if exclude_idx:
        for idx in exclude_idx:
            if 0 <= idx < len(mask):
                mask[idx] = False
    p = np.nan_to_num(np.asarray(pred_delta, dtype=np.float64)[mask])
    t = np.nan_to_num(np.asarray(true_delta, dtype=np.float64)[mask])
    if np.std(p) < 1e-12 or np.std(t) < 1e-12:
        r = 0.0
        cos = 0.0
    else:
        r = float(np.corrcoef(p, t)[0, 1])
        cos = float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12))
    k = min(top_k, len(t))
    top_idx = np.argsort(-np.abs(t))[:k]
    sign_top = float(np.mean(np.sign(p[top_idx]) == np.sign(t[top_idx])))
    r_top = float(np.corrcoef(p[top_idx], t[top_idx])[0, 1]) if (np.std(p[top_idx]) > 1e-12 and np.std(t[top_idx]) > 1e-12) else 0.0
    return {"pearson_r": r, "cosine": cos, "top50_sign_acc": sign_top, "top50_r": r_top}
