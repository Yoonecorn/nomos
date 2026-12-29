import math
import numpy as np
import pytest
from scipy import sparse
import nomos
from nomos._backend import CPU, ops_for, resolve_device
from nomos._measurement import _ActiveColumnView, _fit_exposure_link
from nomos import _evidence as ne, _response as nr


def _has_cuda() -> bool:
    try:
        return resolve_device("cuda").type == "cuda"
    except Exception:
        return False


def test_sparse_prior_nonzero_rms_isolation():
    rng = np.random.default_rng(2101)
    x = rng.normal(size=(400, 60)).astype(np.float64)
    prior = np.zeros((10, 60), dtype=np.float64)
    prior[0, 10] = 1.0
    prior[0, 11] = -1.0
    r = nomos.fit(x, tf_names=list(range(10)), prior=prior, device="cpu", compute_fdr=False)
    assert abs(float(r.weights[0, 10])) < 3.0 and abs(float(r.weights[0, 11])) < 3.0


def test_perturbation_shared_rms_and_silent_control_support_union():
    rng = np.random.default_rng(2102)
    n_c, n_p, g = 300, 80, 50
    xc = rng.poisson(2.0, size=(n_c, g)).astype(np.float32)
    xc[:, 0] = 0.0
    xc[:, 10:15] = 0.0
    xp0 = rng.poisson(2.0, size=(n_p, g)).astype(np.float32)
    xp0[:, 0] = rng.poisson(10.0, size=n_p).astype(np.float32)
    xp0[:, 10:15] = rng.poisson(8.0, size=(n_p, 5)).astype(np.float32)
    xp1 = rng.poisson(2.0, size=(n_p, g)).astype(np.float32)
    xp2 = rng.poisson(2.0, size=(n_p, g)).astype(np.float32)
    x = np.vstack([xc, xp0, xp1, xp2])
    pk = np.array(["control"] * n_c + ["G0"] * n_p + ["G1"] * n_p + ["G2"] * n_p)
    genes = [f"G{i}" for i in range(g)]
    r = nomos.fit(
        x, gene_names=genes, tf_names=genes[:6], perturbation_key=pk, control_label="control",
        device="cpu", compute_fdr=True,
    )
    assert int(r.selected[0, 10:15].sum()) == 5
    assert float(np.min(np.abs(r.weights[0, 10:15]))) > 2.0 * float(np.max(np.abs(r.weights[1, 10:])))


def test_perturbation_invariant_depth_fraction_bounded_by_one():
    rng = np.random.default_rng(2110)
    n_c, n_p, g = 250, 120, 100
    dep_c = rng.lognormal(0.0, 0.35, size=(n_c, 1))
    dep_p = rng.lognormal(0.4, 0.35, size=(n_p, 1))
    xc = rng.poisson(dep_c * 3.0, size=(n_c, g)).astype(np.float64)
    xp = rng.poisson(dep_p * 3.0, size=(n_p, g)).astype(np.float64)
    xp[:, 1:71] = rng.poisson(dep_p * 9.0, size=(n_p, 70)).astype(np.float64)
    x = np.vstack([xc, xp])
    pk = np.array(["control"] * n_c + ["G0"] * n_p)
    genes = [f"G{i}" for i in range(g)]
    seen = []
    g_seen = []
    orig = ne._continuous_depth_score

    def _spy(tot_loo_a, tot_loo_z, det_loo_a, det_loo_z, tot_a, det_inc_a, g_cols):
        seen.append(float(np.mean(det_inc_a)) / float(max(g_cols, 1)))
        g_seen.append(float(g_cols))
        return orig(tot_loo_a, tot_loo_z, det_loo_a, det_loo_z, tot_a, det_inc_a, g_cols)

    ne._continuous_depth_score = _spy
    try:
        nomos.fit(
            x, gene_names=genes, tf_names=["G0"], perturbation_key=pk, control_label="control",
            device="cpu", compute_fdr=True,
        )
    finally:
        ne._continuous_depth_score = orig
    assert seen and max(seen) <= 1.0 and min(g_seen) < float(g) - 1.0


def test_assign_states_depth_normalized_and_global_simulation_parity():
    rng = np.random.default_rng(2103)
    dep_a = rng.uniform(1.0, 10.0, size=(200, 1))
    dep_b = rng.uniform(1.0, 10.0, size=(200, 1))
    pa = np.full((1, 80), 0.5); pa[0, :40] = 3.0
    pb = np.full((1, 80), 0.5); pb[0, 40:] = 3.0
    xu = np.vstack([rng.poisson(dep_a * pa), rng.poisson(dep_b * pb)]).astype(np.float64)
    st = np.array(["A"] * 200 + ["B"] * 200)
    m = nomos.Nomos(device="cpu")
    m.fit(xu, tf_names=list(range(10)), groupby=st, compute_fdr=False)
    assert float(np.mean(m.assign_states(xu).to_numpy() == st)) >= 0.99
    xu_inv = np.vstack([rng.poisson(10.0 * pa, size=(200, 80)), rng.poisson(1.0 * pb, size=(200, 80))]).astype(np.float64)
    assert float(np.mean(m.assign_states(xu_inv).to_numpy() == st)) >= 0.99
    s0 = m.simulate_perturbation({0: -1.0}, state=None)
    s1 = m.simulate_perturbation({0: -1.0}, state="global")
    assert float(np.max(np.abs(s0.values - s1.values))) == 0.0


def test_scale_free_herfindahl_exposure_link_and_zero_padding_invariance():
    rng = np.random.default_rng(1401)
    n, g = 600, 120
    x_bi = np.vstack([rng.poisson(3.0, (n // 2, g)), rng.poisson(0.5, (n // 2, g))]).astype(np.float64)
    x_bi[:n // 2, :20] = rng.poisson(40.0, (n // 2, 20))
    for x_c in (x_bi, x_bi * 1e-4, x_bi * 1e4, np.maximum(x_bi - 0.02, 0.0)):
        c_l = _fit_exposure_link(_ActiveColumnView(x_c, np.arange(g)), float(x_c.max()), (), CPU)
        assert c_l == 0.0
    dep = rng.lognormal(0.0, 0.5, size=(400, 1))
    raw_s = rng.poisson(dep * rng.lognormal(-0.5, 0.8, size=(1, 250))).astype(np.float64)
    p_ij = raw_s / np.maximum(raw_s.sum(axis=1, keepdims=True), 1.0)
    for scale_s in (1e3, 1e4, 1e5, 1e6):
        xl = np.log1p(scale_s * p_ij)
        m_xl = float(xl.max())
        c_est = _fit_exposure_link(_ActiveColumnView(xl, np.arange(250)), m_xl, (), CPU)
        assert abs(c_est - m_xl) < 1e-3
    lp10 = np.log1p(1e4 * p_ij)
    c0 = _fit_exposure_link(_ActiveColumnView(lp10, np.arange(250)), float(lp10.max()), (), CPU)
    c_100 = _fit_exposure_link(_ActiveColumnView(lp10 * 100.0, np.arange(250)), float((lp10 * 100.0).max()), (), CPU)
    assert abs(c0 - c_100) <= 1e-9
    for eps in (1e-12, 2e-6):
        lp_j = lp10 + eps
        c_j = _fit_exposure_link(_ActiveColumnView(lp_j, np.arange(250)), float(lp_j.max()), (), CPU)
        assert abs(c_j - c0) < 1e-3
    lp_pad = np.hstack([lp10, np.zeros((400, 200), dtype=np.float64)])
    r0 = nomos.fit(lp10, tf_names=list(range(8)), device="cpu", compute_fdr=False)
    r1 = nomos.fit(lp_pad, tf_names=list(range(8)), device="cpu", compute_fdr=False)
    assert float(np.max(np.abs(r0.weights - r1.weights[:, :250]))) == 0.0


def test_collider_guarded_polarity_coherent_ffl_and_confounded_repressor():
    rng = np.random.default_rng(2105)
    n, g = 1500, 80
    u = rng.normal(size=(n, 1))
    x = rng.normal(size=(n, g))
    x[:, 0:1] = 1.6 * u + 0.6 * rng.normal(size=(n, 1))
    x[:, 10:18] = 1.6 * u - 0.7 * x[:, 0:1] + 0.5 * rng.normal(size=(n, 8))
    x[:, 18:38] = 1.6 * u + 0.5 * rng.normal(size=(n, 20))
    r_sim = nomos.fit(x, tf_names=list(range(6)), device="cpu", compute_fdr=False)
    assert int((r_sim.weights[0, 10:18] > 0.0).sum()) == 0
    x_ffl = rng.normal(size=(1000, 50))
    x_ffl[:, 1] = 0.7 * x_ffl[:, 0] + 0.7 * rng.normal(size=1000)
    x_ffl[:, 10:15] = 0.6 * x_ffl[:, 0:1] + 0.6 * x_ffl[:, 1:2] + 0.5 * rng.normal(size=(1000, 5))
    m_ffl = nomos.Nomos(device="cpu")
    r_ffl = m_ffl.fit(x_ffl, tf_names=[0, 1, 2, 3, 4], compute_fdr=False)
    assert float(r_ffl.weights[0, 1]) > 0.0 and float(m_ffl._beta_std_[0, 1]) > 0.0


def test_krylov_and_top_r_sym_eig_tied_norm_and_antisymmetric_exactness():
    rng = np.random.default_rng(2111)
    # 1. True circulant tied-norm 1,100 x 1,050, T=2 WITHOUT overwriting cols 0..1 (fails R1 34765a12 & v2.9.0!)
    n, g = 1100, 1050
    base = rng.normal(size=n)
    x = np.empty((n, g), dtype=np.float64)
    for j in range(g):
        x[:, j] = np.roll(base, j)
    perm = np.concatenate([[0, 1], 2 + rng.permutation(g - 2)])
    r0 = nomos.fit(x, tf_names=[0, 1], device="cpu", compute_fdr=False)
    r1 = nomos.fit(x[:, perm], tf_names=[0, 1], device="cpu", compute_fdr=False)
    assert float(np.max(np.abs(r1.weights[:, np.argsort(perm)] - r0.weights))) <= 1e-10
    # 2. d=600 mirror-symmetric antisymmetric matrix: assert EXACT top-8 eigenvalues vs eigvalsh (fails R2 7a500447!)
    d = 600
    t_ops = ops_for(CPU)
    u = np.cos(np.outer(np.arange(1, 5), np.linspace(0.0, np.pi, d)))
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    a = np.eye(d) * 0.5 + (u.T * np.array([10.0, 9.0, 8.0, 7.0])) @ u
    p_d = rng.permutation(d)
    ev_true = np.linalg.eigvalsh(a)[-8:]
    ev0, _ = nr._top_r_sym_eig(t_ops.as_tensor(a, dtype=t_ops.float64, device=CPU), 8)
    ev1, _ = nr._top_r_sym_eig(t_ops.as_tensor(a[np.ix_(p_d, p_d)], dtype=t_ops.float64, device=CPU), 8)
    assert float(np.max(np.abs(ev0.cpu().numpy() - ev_true))) <= 1e-10
    assert float(np.max(np.abs(ev0.cpu().numpy() - ev1.cpu().numpy()))) <= 1e-10
    # 2b. d=600 boundary-straddling tied-block matrix (fails R1 34765a12 index-order tie-break at 5.83e-7 -> <=1e-12 on HEAD!)
    a_blk = np.diag(np.array([5.0] * 20 + [3.0] * 40 + [1.0] * 540, dtype=np.float64))
    a_blk[20:40, 20:40] += 0.2
    a_blk[40:60, 40:60] += 0.2
    ev_b0, _ = nr._top_r_sym_eig(t_ops.as_tensor(a_blk, dtype=t_ops.float64, device=CPU), 8)
    ev_b1, _ = nr._top_r_sym_eig(t_ops.as_tensor(a_blk[np.ix_(p_d, p_d)], dtype=t_ops.float64, device=CPU), 8)
    assert float(np.max(np.abs(ev_b0.cpu().numpy() - ev_b1.cpu().numpy()))) <= 1e-10
    assert float(np.max(np.abs(ev_b0.cpu().numpy() - np.linalg.eigvalsh(a_blk)[-8:]))) <= 1e-10
    # 3. d=600 598-fold degenerate antisymmetric [+1, -1] matrix (guards LAPACK dsyevr degenerate bug!)
    v_anti = np.concatenate([np.ones(300), -np.ones(300)]) / math.sqrt(600.0)
    v_sym = np.ones(600) / math.sqrt(600.0)
    a_deg = 8.0 * np.outer(v_anti, v_anti) + 3.0 * np.outer(v_sym, v_sym) + np.eye(d) * 0.5
    ev_d0, _ = nr._top_r_sym_eig(t_ops.as_tensor(a_deg, dtype=t_ops.float64, device=CPU), 8)
    ev_d1, _ = nr._top_r_sym_eig(t_ops.as_tensor(a_deg[np.ix_(p_d, p_d)], dtype=t_ops.float64, device=CPU), 8)
    ev_d_true = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 3.5, 8.5])
    assert float(np.max(np.abs(ev_d0.cpu().numpy() - ev_d_true))) <= 1e-10
    assert float(np.max(np.abs(ev_d0.cpu().numpy() - ev_d1.cpu().numpy()))) <= 1e-10


def test_matrix_free_multilineage_w_multi_and_string_batch_key():
    rng = np.random.default_rng(2112)
    t_ops = ops_for(CPU)
    # 1. String batch_key multi-lineage technical null -> w_multi == 0.0
    n, g, t = 400, 120, 12
    x_b = rng.poisson(1.0, size=(n, g)).astype(np.float64)
    batches = np.array(["donor_A"] * (n // 2) + ["donor_B"] * (n // 2))
    x_b[batches == "donor_B", t:t + 40] += 8.0
    tf_t = t_ops.as_tensor(np.arange(t, dtype=np.int64), dtype=t_ops.long, device=CPU)
    e_t = t_ops.ones(g, dtype=t_ops.float64, device=CPU)
    w_b = nr._exact_all_n_multi_weight(_ActiveColumnView(x_b, np.arange(g)), tf_t, e_t, 12.0, CPU, batch_ids=batches)
    assert w_b < 0.05
    # 2. Direct exercise of use_mf (N=8,250 > 8,192 AND G_n=8,193 > 8,192) on exact-tie balanced 10-cluster (fails R1 0.0 & R2 0.0!)
    n8, g8, t8 = 8250, 8203, 10
    rows_l, cols_l, vals_l = [], [], []
    for k in range(10):
        rr = np.arange(k * 825, (k + 1) * 825, dtype=np.int32)
        cc = np.arange(t8 + k * 819, t8 + (k + 1) * 819, dtype=np.int32)
        rows_l.append(np.repeat(rr, cc.size))
        cols_l.append(np.tile(cc, rr.size))
        vals_l.append(np.full(rr.size * cc.size, 5.0, dtype=np.float32))
    x_mf = sparse.csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n8, g8))
    tf8 = t_ops.as_tensor(np.arange(t8, dtype=np.int64), dtype=t_ops.long, device=CPU)
    e8 = t_ops.ones(g8, dtype=t_ops.float64, device=CPU)
    w_mf0 = nr._exact_all_n_multi_weight(_ActiveColumnView(x_mf, np.arange(g8)), tf8, e8, 10.0, CPU)
    pr8 = rng.permutation(n8)
    pc8 = np.concatenate([np.arange(t8), t8 + rng.permutation(g8 - t8)])
    w_mf1 = nr._exact_all_n_multi_weight(_ActiveColumnView(x_mf[pr8][:, pc8], np.arange(g8)), tf8, e8, 10.0, CPU)
    assert w_mf0 > 0.65 and abs(w_mf0 - w_mf1) <= 1e-10


def test_low_rank_and_balanced_atlases_zero_crash():
    rng = np.random.default_rng(2113)
    t_ops = ops_for(CPU)
    # 1. Tie-free 9-state 800 x 1,000 sparse count atlas (crashed use_dual on R2 7a500447!)
    sizes9 = [150, 120, 110, 95, 85, 75, 65, 55, 45]
    x9 = np.zeros((800, 1000), dtype=np.float64)
    r0 = 0
    for k, sz in enumerate(sizes9):
        dep = rng.uniform(1.0, 8.0, size=(sz, 1))
        x9[r0:r0 + sz, 20 + k * 100:20 + (k + 1) * 100] = dep * 3.0
        r0 += sz
    x9[:, :20] = rng.poisson(2.0, size=(800, 20))
    fit9 = nomos.fit(x9, tf_names=list(range(20)), device="cpu", compute_fdr=False)
    assert np.all(np.isfinite(fit9.weights))
    # 2. Balanced 10-cluster 600 x 1,020 (crashed use_dual on R2 7a500447!) & direct primal 605 x 620 (v_r_pre=None)
    x10 = np.zeros((600, 1020), dtype=np.float64)
    for k in range(10):
        x10[k * 60:(k + 1) * 60, 20 + k * 100:20 + (k + 1) * 100] = 5.0
    x10[:, :20] = rng.poisson(1.0, size=(600, 20))
    fit10 = nomos.fit(x10, tf_names=list(range(20)), device="cpu", compute_fdr=False)
    assert np.all(np.isfinite(fit10.weights))
    tf20 = t_ops.as_tensor(np.arange(20, dtype=np.int64), dtype=t_ops.long, device=CPU)
    w_bal = nr._exact_all_n_multi_weight(_ActiveColumnView(x10, np.arange(1020)), tf20, t_ops.ones(1020, dtype=t_ops.float64, device=CPU), 10.0, CPU)
    assert w_bal > 0.65
    xp = np.zeros((605, 620), dtype=np.float64)
    for k in range(4):
        xp[k * 150:(k + 1) * 150, 20 + k * 150:20 + (k + 1) * 150] = 5.0
    xp[:, :20] = rng.poisson(1.0, size=(605, 20))
    w_pr = nr._exact_all_n_multi_weight(_ActiveColumnView(xp, np.arange(620)), tf20, t_ops.ones(620, dtype=t_ops.float64, device=CPU), 10.0, CPU)
    assert np.isfinite(w_pr)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_cuda_float64_1e40_and_cpu_gram_g8202_fit():
    rng = np.random.default_rng(2114)
    # 1. R1-3 guard: 70,000 x 120 float64 active 20-cluster X vs X * 1e40 (overflowed to 0.63 on R1 34765a12!)
    ct = np.repeat(np.arange(20), 3500)
    x70 = rng.poisson(0.25, size=(70000, 120)).astype(np.float64)
    for k in range(20):
        x70[ct == k, 10 + k * 5:10 + (k + 1) * 5] = rng.poisson(4.0, size=(3500, 5)).astype(np.float64)
    r_1x = nomos.fit(x70, tf_names=list(range(10)), device="cuda", compute_fdr=False)
    r_e40 = nomos.fit(x70 * 1e40, tf_names=list(range(10)), device="cuda", compute_fdr=False)
    assert float(np.max(np.abs(r_1x.weights - r_e40.weights))) <= 1e-10
    del x70, r_1x, r_e40
    # 2. R2-1 guard: 8,250 x 8,202 (T=10, G > 8,192, G-T <= 8,192) CUDA fit (raised IndexError on R2 7a500447!)
    x8 = rng.poisson(0.3, size=(8250, 8202)).astype(np.float32)
    r8 = nomos.fit(x8, tf_names=list(range(10)), device="cuda", compute_fdr=False)
    assert np.all(np.isfinite(r8.weights))
