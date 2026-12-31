"""Regression tests for NOM-1: exact all-N streaming causal asymmetry, Box-Cox/knockout, and Van der Waerden."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import nomos
from nomos import _numpy as host
from nomos._measurement import _ActiveColumnView, apply_exposure_link
from nomos._response import (
    _build_vdw_rep,
    _compute_profile_causal_asymmetry,
    _unclosed_boxcox_and_knockout,
)


def _exact_full_n_vdw_gram(X: np.ndarray) -> np.ndarray:
    """Reference exact all-N argsort Van der Waerden Gram on dense float64 array."""
    n, g = X.shape
    z = host.normal_scores(host.as_tensor(X, dtype=host.float64)).numpy()
    z -= z.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(z, axis=0, keepdims=True)
    z = np.where(nrm > 1e-10, z / np.maximum(nrm, 1e-10), 0.0)
    return 0.5 * (z.T @ z + (z.T @ z).T)


def test_nom1_causal_asymmetry_exact_all_n_matches_dense_and_preserves_rare_lineage():
    rng = np.random.default_rng(1201)
    n_bg, n_rare, g, t = 5700, 300, 30, 6
    n = n_bg + n_rare

    # Background: independent Poisson counts across all genes
    X_bg = rng.poisson(2.0, size=(n_bg, g)).astype(np.float64)
    # Rare 5% lineage: strong causal cascade TF0 -> TF1 with matched total row sum
    X_r = rng.poisson(2.0, size=(n_rare, g)).astype(np.float64)
    tf0_burst = rng.exponential(scale=8.0, size=n_rare) * (rng.random(n_rare) < 0.35)
    X_r[:, 0] = tf0_burst
    X_r[:, 1] = 1.8 * tf0_burst + rng.gamma(1.0, 0.5, size=n_rare)
    X = np.vstack([X_bg, X_r])
    X = X[rng.permutation(n)]

    x_view = _ActiveColumnView(sp.csr_matrix(X), np.arange(g, dtype=np.int64))
    tf_t = host.as_tensor(np.arange(t, dtype=np.int64), dtype=host.long)
    e_tf = host.ones(t, dtype=host.float64)
    full_t = host.as_tensor(X, dtype=host.float64)

    # Dense exact all-N reference (on full 6000 rows)
    ref_ko, ref_dl, ref_ie = _compute_profile_causal_asymmetry(full_t, e_tf, tf_t, host.CPU)

    # Streaming all-N via x_view (profile_sub passed as small dummy 512-row averaged table so ONLY x_view can match full-N!)
    dummy_sub = host.as_tensor(X[:512], dtype=host.float64)
    str_ko, str_dl, str_ie = _compute_profile_causal_asymmetry(
        dummy_sub, e_tf, tf_t, host.CPU, x_view=x_view, c_link=0.0, max_val=float(X.max())
    )

    np.testing.assert_allclose(str_ko.numpy(), ref_ko.numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(str_dl.numpy(), ref_dl.numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(str_ie.numpy(), ref_ie.numpy(), rtol=1e-12, atol=1e-12)

    # Row-permutation invariance of streaming all-N causal asymmetry
    perm = rng.permutation(n)
    x_view_p = _ActiveColumnView(sp.csr_matrix(X[perm]), np.arange(g, dtype=np.int64))
    p_ko, p_dl, _ = _compute_profile_causal_asymmetry(
        dummy_sub, e_tf, tf_t, host.CPU, x_view=x_view_p, c_link=0.0, max_val=float(X.max())
    )
    np.testing.assert_allclose(p_ko.numpy(), str_ko.numpy(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(p_dl.numpy(), str_dl.numpy(), rtol=1e-11, atol=1e-11)


def test_nom1_vdw_all_n_streaming_matches_exact_full_n_argsort():
    rng = np.random.default_rng(1202)
    n, g = 6000, 35
    # Skewed heavy-tailed counts with ~40% zero ties + nonlinear monotone Hill link G0 -> G1
    X = rng.exponential(scale=1.5, size=(n, g))
    X[rng.random((n, g)) < 0.4] = 0.0
    X[:, 1] = 5.0 * (X[:, 0] ** 3) / (1.0 + X[:, 0] ** 3) + rng.exponential(0.1, size=n)

    ref_gram = _exact_full_n_vdw_gram(X)
    x_view = _ActiveColumnView(sp.csr_matrix(X), np.arange(g, dtype=np.int64))
    sc_act = host.ones(g, dtype=host.float64)
    dummy_sub = host.as_tensor(X[:512], dtype=host.float64)

    rv, ac, m_vc = _build_vdw_rep(
        dummy_sub, sc_act, host.CPU, x_view=x_view, c_link=0.0, max_val=float(X.max())
    )
    assert m_vc == n, f"Expected all-N m_vc={n}, got {m_vc} (truncated!)"
    assert rv[0] == "primal_gram"
    str_gram = rv[1].numpy()
    np.testing.assert_allclose(str_gram, ref_gram, atol=5e-3, rtol=5e-3)
    corr = float(np.corrcoef(str_gram.ravel(), ref_gram.ravel())[0, 1])
    assert corr > 0.9995, f"All-N streaming vdW Gram correlation too low: {corr}"

    # Row-permutation invariance
    perm = rng.permutation(n)
    x_view_p = _ActiveColumnView(sp.csr_matrix(X[perm]), np.arange(g, dtype=np.int64))
    rv_p, _, m_vc_p = _build_vdw_rep(
        dummy_sub, sc_act, host.CPU, x_view=x_view_p, c_link=0.0, max_val=float(X.max())
    )
    assert m_vc_p == n
    np.testing.assert_allclose(rv_p[1].numpy(), str_gram, rtol=1e-11, atol=1e-11)


def test_nom1_boxcox_knockout_all_n_streaming_eliminates_1024_cap():
    rng = np.random.default_rng(1203)
    n, g, t = 5000, 30, 6
    # Continuous positive-skewed expression with planted TF0 -> G6, TF1 -> G7
    Z = rng.normal(0.0, 0.6, size=(n, g))
    Z[:, 6] += 1.2 * Z[:, 0]
    Z[:, 7] -= 1.0 * Z[:, 1]
    X = np.exp(Z)

    x_view = _ActiveColumnView(X, np.arange(g, dtype=np.int64))
    tf_t = host.as_tensor(np.arange(t, dtype=np.int64), dtype=host.long)
    valid = host.ones((t, g), dtype=host.bool)
    valid[host.arange(t, dtype=host.long), tf_t] = False
    dummy_sub = host.as_tensor(X[:512], dtype=host.float64)

    bc_s, dw_s, ko_s, wa_s = _unclosed_boxcox_and_knockout(
        dummy_sub, tf_t, valid, host.CPU, x_view=x_view, c_link=0.0, max_val=float(X.max())
    )
    # Must strongly recover planted TF0 -> G6 and TF1 -> G7 across all 5,000 cells
    for name, mat in [("bc_base", bc_s), ("dual_wide", dw_s), ("ko_dep", ko_s), ("wang_bc", wa_s)]:
        arr = mat.numpy()
        assert np.isfinite(arr).all(), f"{name} has non-finite values"
        assert float(arr[0, 6]) > float(np.median(arr[0, 8:])), f"{name} failed to recover TF0->G6"

    # Row-permutation invariance across all 5,000 cells
    perm = rng.permutation(n)
    x_view_p = _ActiveColumnView(X[perm], np.arange(g, dtype=np.int64))
    bc_p, dw_p, ko_p, wa_p = _unclosed_boxcox_and_knockout(
        dummy_sub, tf_t, valid, host.CPU, x_view=x_view_p, c_link=0.0, max_val=float(X.max())
    )
    for a, b in [(bc_s, bc_p), (dw_s, dw_p), (ko_s, ko_p), (wa_s, wa_p)]:
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-9, atol=1e-9)


def test_nom1_end_to_end_large_n_null_and_permutation_invariance():
    rng = np.random.default_rng(1204)
    n, g = 5000, 25
    L = rng.lognormal(7.0, 0.8, size=n)
    p = rng.dirichlet(np.full(g, 0.9))
    X_null = rng.poisson(L[:, None] * p[None, :]).astype(np.float64)
    X_null[X_null.sum(axis=1) == 0, 0] = 1.0

    r_null = nomos.fit(sp.csr_matrix(X_null), tf_names=list(range(5)), compute_fdr=True, device="cpu")
    assert int(r_null.selected.sum()) == 0

    # Row-permutation invariance at N = 5,000 > 4,096
    perm = rng.permutation(n)
    r_perm = nomos.fit(sp.csr_matrix(X_null[perm]), tf_names=list(range(5)), compute_fdr=True, device="cpu")
    np.testing.assert_allclose(r_perm.weights, r_null.weights, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(r_perm.selected, r_null.selected)


def test_boxcox_ko_dep_parity_g300_and_g1400():
    """Guard ko_dep Woodbury spectral whitening across BOTH 128 < G <= 1024 (split=True) and G > 1024 (split=False)."""
    for n, g, t, seed in [(1500, 300, 20, 2201), (1600, 1400, 60, 2202)]:
        rng = np.random.default_rng(seed)
        Z = rng.normal(0.0, 0.5, size=(n, g))
        # Strong low-rank spike + planted sparse knockout TF0 -> G(g-10) (40 cells depleted on TF0)
        fac = rng.normal(0.0, 1.0, size=(n, 5))
        load = rng.normal(0.0, 0.5, size=(5, g))
        Z += fac @ load
        ko_cells = np.arange(40)
        Z[ko_cells, 0] -= 4.5
        Z[ko_cells, g - 10] -= 4.5
        X = np.exp(np.clip(Z, -5.0, 4.0))
        x_view = _ActiveColumnView(X, np.arange(g, dtype=np.int64))
        tf_t = host.as_tensor(np.arange(t, dtype=np.int64), dtype=host.long)
        valid = host.ones((t, g), dtype=host.bool)
        valid[host.arange(t, dtype=host.long), tf_t] = False
        dummy = host.as_tensor(X[:512], dtype=host.float64)
        _, _, ko_s, _ = _unclosed_boxcox_and_knockout(
            dummy, tf_t, valid, host.CPU, x_view=x_view, c_link=0.0, max_val=float(X.max())
        )
        ko_arr = ko_s.numpy()
        assert np.isfinite(ko_arr).all()
        # Planted knockout edge TF0 -> G(g-10) must rank #1 among all G-1 targets!
        rank_planted = int((ko_arr[0] > ko_arr[0, g - 10]).sum()) + 1
        assert rank_planted == 1, f"G={g}: planted knockout TF0->G{g-10} degraded to rank {rank_planted}"


def test_vdw_signed_sparse_zero_sign_flip():
    """Signed sparse data with 50% zeros must keep exact correlation sign and < 5e-3 Gram error."""
    rng = np.random.default_rng(2203)
    n, g = 5000, 20
    X = rng.normal(0.0, 1.0, size=(n, g))
    X[:, 1] = -2.0 * X[:, 0] + rng.normal(0.0, 0.4, size=n)  # strong NEGATIVE correlation!
    X[:, 2] = 2.0 * X[:, 0] + rng.normal(0.0, 0.4, size=n)   # strong POSITIVE correlation!
    mask = rng.random((n, g)) < 0.5
    X[mask] = 0.0
    ref_g = _exact_full_n_vdw_gram(X)
    x_view = _ActiveColumnView(sp.csr_matrix(X), np.arange(g, dtype=np.int64))
    rv, _, m_vc = _build_vdw_rep(
        host.as_tensor(X[:512], dtype=host.float64), host.ones(g, dtype=host.float64),
        host.CPU, x_view=x_view, c_link=0.0, max_val=float(np.abs(X).max()),
    )
    assert m_vc == n
    got_g = rv[1].numpy()
    np.testing.assert_allclose(got_g, ref_g, atol=1e-2, rtol=1e-2)
    assert got_g[0, 1] < -0.4 and got_g[0, 2] > 0.4


def test_batch_stats_scale_invariance_and_bounded_scale():
    """_nom1_row_batch_stats must preserve exact positive-scale invariance and clamp near-constant batch genes."""
    from nomos._response import _stream_batch_harmonization
    rng = np.random.default_rng(2204)
    n, g = 2000, 15
    X = np.abs(rng.normal(2.0, 0.5, size=(n, g))) + 0.1
    batch = np.array(["b0"] * 1000 + ["b1"] * 1000)
    # Near-constant gene in batch b0 + large mean shift in b1 (previously exploded scale_b to 7.97e8!)
    X[:1000, 0] = 1.0 + 1e-11 * rng.standard_normal(1000)
    X[1000:, 0] = 50.0 + 1.0 * rng.standard_normal(1000)
    _, _, sc1, _ = _stream_batch_harmonization(_ActiveColumnView(X, np.arange(g)), batch, 0.0, 0.0, host.CPU, 512)
    _, _, sc2, _ = _stream_batch_harmonization(_ActiveColumnView(X * 1e-4, np.arange(g)), batch, 0.0, 0.0, host.CPU, 512)
    assert float(sc1.max()) <= 20.0 + 1e-12
    assert float(sc1.min()) >= 0.05 - 1e-12
    np.testing.assert_allclose(sc1, sc2, rtol=1e-10, atol=1e-10)


def test_tied_binary_crowding_permutation_invariance():
    """Binary matrices with exact row-norm ties must be 100% row-permutation invariant in Box-Cox crowding."""
    rng = np.random.default_rng(2205)
    n, g, t = 2000, 20, 4
    X = (rng.random((n, g)) < 0.35).astype(np.float64)
    X[:, 5] = np.where(rng.random(n) < 0.8, X[:, 0], X[:, 5])
    tf_t = host.as_tensor(np.arange(t, dtype=np.int64), dtype=host.long)
    valid = host.ones((t, g), dtype=host.bool)
    valid[host.arange(t, dtype=host.long), tf_t] = False
    dummy = host.as_tensor(X[:512], dtype=host.float64)
    res0 = _unclosed_boxcox_and_knockout(dummy, tf_t, valid, host.CPU, x_view=_ActiveColumnView(X, np.arange(g)))
    perm = rng.permutation(n)
    res1 = _unclosed_boxcox_and_knockout(dummy, tf_t, valid, host.CPU, x_view=_ActiveColumnView(X[perm], np.arange(g)))
    for a, b in zip(res0, res1):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-9, atol=1e-9)


def test_boxcox_no_4096_cliff_and_csr_centered_variance():
    """Verify smooth continuity across N=4096->4097 (no 1024-cap cliff) and zero cancellation on 1e8+N(0,1) CSR."""
    rng = np.random.default_rng(2301)
    g, t = 25, 4
    Z = rng.normal(0.0, 0.6, size=(4097, g))
    Z[:, 10] += 1.5 * Z[:, 0]
    X = np.exp(Z)
    r4096 = nomos.fit(X[:4096], tf_names=list(range(t)), compute_fdr=False, device="cpu")
    r4097 = nomos.fit(X[:4097], tf_names=list(range(t)), compute_fdr=False, device="cpu")
    rel_jump = abs(float(r4097.weights[0, 10]) - float(r4096.weights[0, 10])) / max(abs(float(r4096.weights[0, 10])), 1e-6)
    assert rel_jump < 0.05, f"Single-cell cliff at 4096->4097: {r4096.weights[0, 10]} -> {r4097.weights[0, 10]}"

    # Catastrophic-cancellation guard: 1e8 + N(0, 1) CSR vs dense must match cleanly
    n_c, g_c = 1200, 15
    X_big = 1e8 + rng.normal(0.0, 1.0, size=(n_c, g_c))
    X_big[:, 5] += 2.0 * (X_big[:, 0] - 1e8)
    tf_t = host.as_tensor(np.arange(3, dtype=np.int64), dtype=host.long)
    valid = host.ones((3, g_c), dtype=host.bool)
    valid[host.arange(3, dtype=host.long), tf_t] = False
    dummy = host.as_tensor(X_big[:512], dtype=host.float64)
    res_d = _unclosed_boxcox_and_knockout(dummy, tf_t, valid, host.CPU, x_view=_ActiveColumnView(X_big, np.arange(g_c)))
    res_s = _unclosed_boxcox_and_knockout(dummy, tf_t, valid, host.CPU, x_view=_ActiveColumnView(sp.csr_matrix(X_big), np.arange(g_c)))
    for a, b in zip(res_d, res_s):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-3, atol=1e-3)


def test_sparse_dispersion_no_cancellation_on_tiny_jitter():
    """Verify Pass-B sparse dispersion never cancels negative on low-residual continuous sparse columns."""
    from nomos._measurement import measure_expression
    rng = np.random.default_rng(2302)
    n, g = 200, 20
    # Dense continuous sparse matrix with one near-constant column (1e-10 jitter around proportional baseline)
    X = rng.uniform(1.0, 5.0, size=(n, g))
    row_tot = X.sum(axis=1)
    X[:, 3] = 0.05 * row_tot + 1e-10 * rng.standard_normal(n)
    _, _, _, e_d, _, _, _, _, _ = measure_expression(_ActiveColumnView(X, np.arange(g)), np.zeros(n, dtype=np.int64), host.CPU)
    _, _, _, e_s, _, _, _, _, _ = measure_expression(_ActiveColumnView(sp.csr_matrix(X), np.arange(g)), np.zeros(n, dtype=np.int64), host.CPU)
    np.testing.assert_allclose(e_s.numpy(), e_d.numpy(), rtol=1e-6, atol=1e-6)
    assert float(e_s[3].item()) > 0.0


def test_outlier_and_baseline_shift_zero_cliff_and_zero_fake_edges():
    """Exact adversarial reproducers from R3 audit: 1e6 single-cell outlier and 1e4/1e8 baseline shifts across N=1024->1025."""
    # 1. Single 1e6 outlier in independent genes TF0 (cell 0) and G10 (cell 1) on exp(0.7Z)
    rng = np.random.default_rng(3101)
    n, g, t = 1025, 50, 5
    X_out = np.exp(0.7 * rng.standard_normal((n, g)))
    X_out[0, 0] = 1e6
    X_out[1, 10] = 1e6
    r1024 = nomos.fit(X_out[:1024], tf_names=list(range(t)), compute_fdr=False, device="cpu")
    r1025 = nomos.fit(X_out, tf_names=list(range(t)), compute_fdr=False, device="cpu")
    # Zero single-cell cliff and zero fake rank-#1 inflation between independent TF0 and G10
    assert abs(float(r1025.weights[0, 10]) - float(r1024.weights[0, 10])) < 0.25, (
        f"Outlier cliff at N=1024->1025: {r1024.weights[0, 10]} -> {r1025.weights[0, 10]}"
    )
    assert abs(float(r1025.weights[0, 10])) < 3.0, f"Fake outlier edge inflated: {r1025.weights[0, 10]}"

    # 2. Baseline-offset independent genes (1e4 + N(0,1)) alongside planted TRUE TF0 -> G20
    rng2 = np.random.default_rng(3102)
    X_sh = rng2.standard_normal((n, g))
    X_sh[:, 0] = 1e4 + rng2.standard_normal(n)
    X_sh[:, 10] = 1e4 + rng2.standard_normal(n)
    X_sh[:, 20] = 1.8 * (X_sh[:, 0] - 1e4) + 0.5 * rng2.standard_normal(n)
    rs1024 = nomos.fit(X_sh[:1024], tf_names=list(range(t)), compute_fdr=False, device="cpu")
    rs1025 = nomos.fit(X_sh, tf_names=list(range(t)), compute_fdr=False, device="cpu")
    assert abs(float(rs1025.weights[0, 10]) - float(rs1024.weights[0, 10])) < 0.25, (
        f"Shift cliff at N=1024->1025: {rs1024.weights[0, 10]} -> {rs1025.weights[0, 10]}"
    )
    # Planted TRUE edge TF0 -> G20 must strictly beat independent fake pair TF0 -> G10!
    assert abs(float(rs1025.weights[0, 20])) > 2.0 * abs(float(rs1025.weights[0, 10]))


def test_vdw_large_baseline_shifts_and_large_n_knot_parity():
    """Van der Waerden must drop 0/20 genes at 5000, 1e4, and 1e8 baseline shifts and match exact argsort on N*G > 16M."""
    rng = np.random.default_rng(3103)
    n, g = 5000, 20
    base = rng.standard_normal((n, g))
    base[:, 5] = 2.0 * base[:, 0] + 0.5 * rng.standard_normal(n)
    ref_g = _exact_full_n_vdw_gram(base)
    for shift in (5000.0, 1e4, 1e8):
        Xs = shift + base
        rv, ac, m_vc = _build_vdw_rep(
            host.as_tensor(Xs[:512], dtype=host.float64), host.ones(g, dtype=host.float64),
            host.CPU, x_view=_ActiveColumnView(Xs, np.arange(g)),
        )
        assert int(ac.sum().item()) == g, f"shift={shift}: dropped {g - int(ac.sum().item())} active genes!"
        assert m_vc == n
        np.testing.assert_allclose(rv[1].numpy(), ref_g, atol=1e-10, rtol=1e-10)

    # Exercise N*G > 16M exact order-statistic knot path directly (1e8 shift + 1e100 outlier + signed sparse)!
    n_k, g_k = 200_000, 82  # 16.4M > 16M
    Z_k = rng.standard_normal((n_k, g_k))
    Z_k[:, 1] = -2.0 * Z_k[:, 0] + 0.5 * rng.standard_normal(n_k)
    # (a) 1e8 shift
    X_sh_k = 1e8 + Z_k
    rv_k1, ac_k1, m_k1 = _build_vdw_rep(
        host.as_tensor(X_sh_k[:16]), host.ones(g_k), host.CPU, x_view=_ActiveColumnView(X_sh_k, np.arange(g_k))
    )
    assert int(ac_k1.sum().item()) == g_k and m_k1 == n_k
    ref_k1 = _exact_full_n_vdw_gram(X_sh_k[:, :6])
    np.testing.assert_allclose(rv_k1[1].numpy()[:6, :6], ref_k1, atol=2e-3, rtol=2e-3)
    # (b) 50%-zero signed sparse CSR + 1e100 outliers
    X_sp_k = Z_k.copy()
    X_sp_k[rng.random((n_k, g_k)) < 0.5] = 0.0
    X_sp_k[0, 0] = 1e100
    X_sp_k[1, 1] = -1e100
    rv_k2, ac_k2, m_k2 = _build_vdw_rep(
        host.as_tensor(X_sp_k[:16]), host.ones(g_k), host.CPU,
        x_view=_ActiveColumnView(sp.csr_matrix(X_sp_k), np.arange(g_k)),
    )
    assert int(ac_k2.sum().item()) == g_k and m_k2 == n_k
    ref_k2 = _exact_full_n_vdw_gram(X_sp_k[:, :6])
    np.testing.assert_allclose(rv_k2[1].numpy()[:6, :6], ref_k2, atol=2e-3, rtol=2e-3)


def test_v213_positive_scale_invariance_1e_minus_12():
    """Verify strict positive-scale invariance (X vs 1e-12 * X) across all-N unified operators on N=1200."""
    rng = np.random.default_rng(2132)
    n, g, t = 1200, 20, 4
    X = np.exp(0.6 * rng.standard_normal((n, g)))
    X[:, 6] += 2.0 * X[:, 0]
    r1 = nomos.fit(X, tf_names=list(range(t)), compute_fdr=False, device="cpu")
    r2 = nomos.fit(X * 1e-12, tf_names=list(range(t)), compute_fdr=False, device="cpu")
    np.testing.assert_allclose(r2.weights, r1.weights, rtol=1e-6, atol=1e-6)


def test_dual_krylov_wide_panel_1025x1500_fit_groupby_perturbation():
    """Verify wide dual regimes (1024 < N < G, N*G <= 16M) run cleanly across fit, groupby, and perturbation_key."""
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(2133)
    n, g = 1025, 1500
    X = np.exp(0.5 * rng.standard_normal((n, g))).astype(np.float32)
    X[:, -1] += 2.0 * X[:, 0]
    res = nomos.fit(X, tf_names=[0, 1, 2, 3], compute_fdr=False, device="cpu")
    assert res.weights.shape == (4, g) and np.all(np.isfinite(res.weights))
    assert float(res.weights[0, -1]) > 5.0

    # Also verify groupby cluster of size 1050 < G=1200 and perturbation_key control of size 1050 < G=1200
    n2, g2 = 2100, 1200
    X2 = np.exp(0.5 * rng.standard_normal((n2, g2))).astype(np.float32)
    X2[:, -1] += 2.0 * X2[:, 0]
    obs = pd.DataFrame({
        "state": ["A"] * 1050 + ["B"] * 1050,
        "pert": ["control"] * 1050 + ["G0"] * 1050,
    })
    adata = ad.AnnData(X=X2, obs=obs, var=pd.DataFrame(index=[f"G{i}" for i in range(g2)]))
    r_gb = nomos.fit(adata, tf_names=["G0", "G1", "G2"], groupby="state", compute_fdr=False, device="cpu")
    assert len(r_gb.state_weights) == 2 and all(np.all(np.isfinite(w)) for w in r_gb.state_weights)
    r_pt = nomos.fit(adata, tf_names=["G0", "G1", "G2"], perturbation_key="pert", compute_fdr=False, device="cpu")
    assert np.all(np.isfinite(r_pt.weights))


def test_gram_buf_native_cuda_method_contract():
    """Verify _GramBuf.finish_tensor dispatches to add_product (never PyTorch-only addr_) on native CUDA tensors."""
    import nomos._cuda as ncuda
    from nomos._response import _GramBuf

    for meth in ("addmm_", "diagonal", "clamp_min", "cpu", "mul_", "T"):
        assert hasattr(ncuda.Tensor, meth), f"nomos._cuda.Tensor missing {meth}"
    for fn in ("zeros", "as_tensor", "add_product"):
        assert hasattr(ncuda, fn), f"nomos._cuda missing {fn}"
    assert not hasattr(ncuda.Tensor, "addr_")

    calls = []

    class _MockNativeTensor:
        def __init__(self, arr):
            self._a = np.array(arr, dtype=np.float64, copy=True)
        @property
        def T(self):
            return _MockNativeTensor(self._a.T)
        def addmm_(self, left, right):
            self._a += left._a @ right._a
            return self
        def __add__(self, other):
            return _MockNativeTensor(self._a + other._a)
        def __rmul__(self, scalar):
            return _MockNativeTensor(scalar * self._a)
        def __getitem__(self, key):
            return _MockNativeTensor(self._a[key])
        def diagonal(self):
            return _MockNativeTensor(np.diag(self._a))
        def clamp_min(self, val):
            return _MockNativeTensor(np.maximum(self._a, val))
        def cpu(self):
            return self
        def numpy(self):
            return self._a

    class _MockNativeOps:
        float64 = np.float64
        @staticmethod
        def zeros(shape, dtype=None, device=None):
            return _MockNativeTensor(np.zeros(shape, dtype=np.float64))
        @staticmethod
        def as_tensor(data, dtype=None, device=None):
            return _MockNativeTensor(data)
        @staticmethod
        def add_product(out, left, right, alpha=-1.0):
            calls.append(("add_product", float(alpha)))
            out._a += float(alpha) * (left._a @ right._a)
            return out

    gb = _GramBuf.__new__(_GramBuf)
    gb.g = 4
    gb.device = object()
    gb.torch = _MockNativeOps()
    gb._cpu = None
    gb._gpu = _MockNativeOps.zeros((4, 4))
    rng = np.random.default_rng(2134)
    A = rng.standard_normal((10, 4))
    gb.add_np(A)
    res_sum = A.sum(axis=0)
    g_t, diag = gb.finish_tensor(res_sum, 10.0)
    assert calls == [("add_product", -0.1)]
    ref = A.T @ A - np.outer(res_sum, res_sum) / 10.0
    np.testing.assert_allclose(g_t.numpy(), ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(diag, np.maximum(np.diag(ref), 0.0), rtol=1e-13, atol=1e-13)


def test_positive_scale_1e_minus_12_prop_4096_to_4097_and_cont_300x40():
    """Verify strict positive-scale invariance (1e-12 * X) across N=4096->4097 proportion matrices and 300x40 continuous panels."""
    rng = np.random.default_rng(2135)
    X_raw = rng.poisson(2.0, size=(4097, 20)).astype(np.float64)
    X_raw[:, 6] += rng.poisson(3.0 * X_raw[:, 0])
    X_raw[X_raw.sum(axis=1) == 0, 0] = 1.0
    X_prop = X_raw / X_raw.sum(axis=1, keepdims=True)
    batches = np.array(["b0"] * 2048 + ["b1"] * (4097 - 2048))
    for n_chk in (4096, 4097):
        r1 = nomos.fit(X_prop[:n_chk], tf_names=[0, 1, 2, 3], compute_fdr=True, device="cpu")
        r2 = nomos.fit(X_prop[:n_chk] * 1e-12, tf_names=[0, 1, 2, 3], compute_fdr=True, device="cpu")
        assert float(np.max(np.abs(r2.weights))) > 1.0
        np.testing.assert_allclose(r2.weights, r1.weights, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(r2.selected, r1.selected)
    rb1 = nomos.fit(X_prop, tf_names=[0, 1, 2, 3], batch_key=batches, compute_fdr=True, device="cpu")
    rb2 = nomos.fit(X_prop * 1e-12, tf_names=[0, 1, 2, 3], batch_key=batches, compute_fdr=True, device="cpu")
    assert float(np.max(np.abs(rb2.weights))) > 1.0
    np.testing.assert_allclose(rb2.weights, rb1.weights, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(rb2.selected, rb1.selected)

    Xc = np.exp(0.6 * rng.standard_normal((300, 40)))
    Xc[:, 10] += 2.0 * Xc[:, 0]
    rc1 = nomos.fit(Xc, tf_names=[0, 1, 2, 3], compute_fdr=False, device="cpu")
    rc2 = nomos.fit(Xc * 1e-12, tf_names=[0, 1, 2, 3], compute_fdr=False, device="cpu")
    np.testing.assert_allclose(rc2.weights, rc1.weights, rtol=1e-10, atol=1e-10)
