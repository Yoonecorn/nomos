"""Host numerical kernels and end-to-end behavior without an accelerator runtime."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy import sparse

from nomos import Nomos
from nomos import _numpy as host
from nomos._measurement import scan_active_columns


def test_cold_fit_and_queries_without_torch():
    # The installed environment can have torch present and pytest may have
    # imported it already: use an isolated interpreter to catch eager loads.
    code = textwrap.dedent("""\
        import sys
        sys.path.insert(0, sys.argv[1])

        class NoTorch:
            @classmethod
            def find_spec(cls, name, path=None, target=None):
                if name == 'torch' or name.startswith('torch.'):
                    raise AssertionError('A host fit attempted to load torch')

        sys.meta_path.insert(0, NoTorch)
        import numpy as np
        from scipy import sparse
        from nomos import Nomos
        rng = np.random.default_rng(3157)
        cells = sparse.csr_matrix(rng.poisson(1.0, size=(256, 30)))
        old = cells.copy()
        batch = np.arange(len(cells.indptr) - 1) % 3
        results = []
        for device in ['cpu', 'auto']:
            model = Nomos(device=device)
            result = model.fit(cells, tf_names=[0, 1, 2], batch_key=batch,
                               groupby=np.arange(cells.shape[0]) % 2)
            activity = model.cell_activity(cells, as_dataframe=False)
            states = model.assign_states(cells)
            assert activity.shape == (cells.shape[0], 3)
            assert np.isfinite(activity).all() and len(states) == cells.shape[0]
            assert all(np.isfinite(v).all() for v in
                       (result.weights, result.qvalues, result.evalues))
            assert (old != cells).nnz == 0
            results.append(result)
        np.testing.assert_array_equal(results[0].weights, results[1].weights)
        np.testing.assert_array_equal(results[0].selected, results[1].selected)
        assert 'torch' not in sys.modules
    """)
    import nomos
    cand = Path(__file__).resolve().parents[1] / 'src'
    src = cand if (cand / 'nomos').is_dir() else Path(nomos.__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-I', '-c', code, str(src)], check=True,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})


def test_batched_vector_solve_and_diagonal_view():
    rng = np.random.default_rng(833)
    a = rng.normal(size=(5, 3, 3))
    lhs = host.as_tensor(a @ a.swapaxes(1, 2) + np.eye(3))
    rhs = host.as_tensor(rng.normal(size=(5, 3)))
    x = host.linalg.solve(lhs, rhs)
    assert x.shape == rhs.shape
    np.testing.assert_allclose(np.einsum('ijk,ik->ij', lhs, x), rhs, atol=1e-13)
    gram = host.zeros((8, 8))
    gram.diagonal().add_(1.0)
    np.testing.assert_array_equal(gram, np.eye(8))


def test_sparse_scanner_accounts_for_implicit_zeros_and_duplicates():
    a = np.array([[0., 1., 2., 3.], [0., 1., 0., 3.], [0., 1., 2., 4.]])
    x = sparse.csr_matrix(a)
    np.testing.assert_array_equal(scan_active_columns(x, host.CPU), [2, 3])
    y = sparse.csr_matrix(([1., 1., 2., 1.], [0, 0, 0, 1], [0, 2, 4]), shape=(2, 2))
    np.testing.assert_array_equal(scan_active_columns(y, host.CPU), [1])
    x.data[-1] = np.nan
    with pytest.raises(ValueError):
        scan_active_columns(x, host.CPU)


def test_row_support_preserves_empty_rows_and_multiplicities():
    x = np.array([[0, 0, 0, 0], [-2, 2, 0, 1], [3, 3, 3, 3],
                  [0, 0, 0, 0], [2, 2, 0, -2]], dtype=np.float64)
    before = x.copy()
    mass = host.exposure_masses(*x.shape, lambda i, j: x[i:j], 3.0, 39.0)
    for c in (0.0, 2.1):
        y = np.expm1(c*abs(x)/3.)/np.expm1(c) if c else abs(x)/3.
        np.testing.assert_allclose(mass(c), y.sum(axis=1), rtol=1e-14)
    np.testing.assert_array_equal(x, before)
    s = sparse.csr_matrix(x)
    blocks = host.CSRBlocks(s.shape, s.indptr, s.indices, s.data, lambda y: y)
    scale = np.arange(1, 1 + len(x))
    y = x / scale[:, None]
    np.testing.assert_allclose(blocks.moments(scale),
                               [y.sum(axis=0), abs(y).sum(axis=0), (y*y).sum(axis=0)])
    weights = np.arange(1, x.shape[1]+1)
    np.testing.assert_allclose(blocks.abs_mv(weights), abs(x) @ weights)


@pytest.mark.parametrize("sparse_input", [False, True])
def test_float64_fit_agrees_with_tensor_equations(monkeypatch, sparse_input):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(488)
    x = rng.poisson(1.3, size=(480, 73)).astype(np.float64)
    if sparse_input:
        x = sparse.csr_matrix(x)
    model = Nomos(device="cpu")
    control = Nomos(device="cpu")
    # Resolve an explicit tensor device to exercise the independently executed
    # tensor equations on every machine, including hosts without a GPU.
    monkeypatch.setattr(control, "_resolve_device", lambda: torch.device("cpu"))
    args = dict(tf_names=list(range(8)), compute_fdr=True)
    trial, reference = model.fit(x, **args), control.fit(x, **args)
    np.testing.assert_array_equal(trial.selected, reference.selected)
    np.testing.assert_array_equal(np.sign(trial.weights), np.sign(reference.weights))
    for name in ("weights", "evalues", "qvalues"):
        np.testing.assert_allclose(getattr(trial, name), getattr(reference, name),
                                   rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(model._beta_std_, control._beta_std_, rtol=1e-10, atol=1e-10)


def test_integer_quadrature_matches_both_tensor_endpoints():
    torch = pytest.importorskip("torch")
    for n, count in [(2800, 1024), (36601, 1024), (537, 257), (201, 201)]:
        got = host.linspace(0, n-1, count, dtype=host.long)
        want = torch.linspace(0, n-1, count, dtype=torch.long).numpy()
        np.testing.assert_array_equal(got, want)


def test_centered_sparse_moments_and_adjoint():
    rng = np.random.default_rng(100)
    x = rng.poisson(0.26, size=(189, 173)) * rng.choice([-1, 1], size=173)
    x[::11] = 0
    x[:, ::7] = 0
    csr = sparse.csr_matrix(x)
    d = 1 + rng.uniform(size=x.shape[0])
    blocks = host.CSRBlocks(csr.shape, csr.indptr, csr.indices, csr.data, lambda x: x)
    implicit = host.CenteredLogRates(blocks, d)
    s1, s2 = implicit.moments()
    r = x / d[:, None]
    z = np.sign(r) * np.log1p(abs(r)*x.shape[1])
    np.testing.assert_allclose(s1, z.sum(axis=0))
    np.testing.assert_allclose(s2, (z*z).sum(axis=0))
    mu = z.mean(axis=0)
    z -= mu
    inv = 1 / np.maximum(np.linalg.norm(z, axis=0), 1)
    z *= inv
    implicit.standardize(mu, inv)
    cols = rng.permutation(x.shape[1])
    a, b = cols[143:], cols[:143]
    np.testing.assert_allclose(implicit.cross(a, b), z[:, a].T @ z[:, b], atol=1e-13)
    v = rng.normal(size=(len(a), 12))
    out = np.empty((len(x), 12))
    gram = implicit.apply_gram(a, v, output=out)
    np.testing.assert_allclose(out, z[:, a] @ v, atol=1e-13)
    np.testing.assert_allclose(gram, z[:, a].T @ out, atol=1e-13)


def test_weighted_design_and_tiled_update_are_the_same_normal_equations():
    rng = np.random.default_rng(821)
    v = rng.standard_normal((73, 12))
    w = rng.random((19, 73))
    y = rng.standard_normal(w.shape)
    ridge = np.eye(v.shape[1]) * np.sqrt(np.finfo(float).eps)
    target_a = np.stack([v.T @ (row[:, None] * v) + ridge for row in w])
    target_b = (w * y) @ v
    design = host.WeightedGram(host.as_tensor(v))
    for pass_number in range(2):
        a, b = design(w, y, ridge)
        np.testing.assert_allclose(a.numpy(), target_a, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(b.numpy(), target_b, rtol=1e-13, atol=1e-13)
        # Cross a panel boundary, then exercise the short last panel.
        design.cached = None
        design.rows = 23


def test_depth_subspace_preserves_intercept_and_inactive_rows():
    from nomos._measurement import _cpu_depth_basis
    # Includes a zero, a positive observation below the live-row floor,
    # and a wide range of live observations, not just the polynomial span.
    depth = np.r_[0., 2.e-9, 0.5 + np.geomspace(0.01, 7, 110)]
    floor = depth.mean() * 1.e-8
    eps = np.finfo(float).eps
    active = depth > floor
    inv = active / np.where(active, depth, 1.)
    raw = np.stack([np.ones_like(depth), active, inv, np.sqrt(inv),
                    np.sqrt(depth), depth], axis=1)
    raw /= np.linalg.norm(raw, axis=0)
    u, s, _ = np.linalg.svd(raw, full_matrices=False)
    ref = u[:, s > s[0] * max(raw.shape) * eps]
    q = _cpu_depth_basis(host.as_tensor(depth), floor, eps).numpy()
    np.testing.assert_allclose(q @ q.T, ref @ ref.T, rtol=1e-11, atol=1e-11)


def test_nearly_closed_depth_contrast_is_translation_stable():
    from nomos._measurement import _cpu_depth_basis
    eps = np.finfo(float).eps
    # Powers of two change only the units; near-equal depths retain the
    # same variation, not spurious extra dimensions after rescaling.
    d = np.linspace(1 - 1.e-7, 1 + 1.e-7, 320)
    q = _cpu_depth_basis(host.as_tensor(d), 1.e-8, eps).numpy()
    b = _cpu_depth_basis(host.as_tensor(1024*d), 1024.e-8, eps).numpy()
    assert q.shape == (len(d), 2)
    np.testing.assert_allclose(q @ q.T, b @ b.T, rtol=1e-12, atol=1e-12)


def test_log_gram_includes_intercept_residual_and_nonorthogonal_hermite():
    rng = np.random.default_rng(43)
    for n,g in [(67,24), (2100,97)]:
        y=rng.normal(size=(n,g))+rng.normal(loc=4,size=(1,g))
        mu=y.mean(0);inv=np.linalg.norm(y-mu,axis=0)**-1
        def blocks():
            for i in range(0,n,17):yield slice(i,i+17),y[i:i+17]
        c=host.LogGram(n,g,blocks);c.standardize(mu,inv);z=(y-mu)*inv
        a,b=np.arange(0,g,2),np.arange(1,g,2);v=rng.normal(size=(len(a),5));tmp=np.empty((n,5))
        np.testing.assert_allclose(c.cross(a,b),z[:,a].T@z[:,b],rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(c.apply_gram(a,v,tmp),z[:,a].T@(z[:,a]@v),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(tmp,z[:,a]@v,rtol=2e-12,atol=2e-12)
        groups=[];raw=y.copy()
        for j in range(3):
            rows=np.arange(j,n,3);u=rng.normal(size=(len(rows),6));u[:,0]=1.
            q=np.linalg.qr(u)[0];q[:,0]*=0.73;q[:,-1]*=0.4
            p=q.T@y[rows];groups.append((rows,q,(None,p)));raw[rows]-=q@p
        h=rng.normal(size=(n,5))/np.sqrt(2.*n);coef=h.T@raw;r=raw-h@coef
        c.residualize(groups,(h,None,None,coef))
        for sl,_ in blocks():c.adjust(sl.start,raw[sl])
        np.testing.assert_allclose(c.flush(),r.T@r,rtol=2e-12,atol=2e-12)


def test_row_key_order_matches_numeric_sort_and_ties():
    rng=np.random.default_rng(764)
    for dtype in ('<f4','>f8'):
        a=np.abs(rng.normal(size=(61,233))).astype(dtype)
        a[:,::3]=0.;a[15:19]=a[30];a=np.sort(a,axis=1)
        expected=np.lexsort(tuple(a[:,j] for j in range(a.shape[1]-1,-1,-1)))
        rows=np.ascontiguousarray(a,dtype='>f8')
        key=rows.view(np.dtype((np.void,8*rows.shape[1]))).ravel()
        np.testing.assert_array_equal(np.argsort(key,kind='stable'),expected)


def test_exact_dual_block_does_not_extrapolate_quadratic_to_a_large_spike():
    from nomos import _response as resp
    rng=np.random.default_rng(5347)
    n,g=181,1550
    v=rng.standard_normal((n,1))
    x=v@rng.normal(loc=1.,scale=.1,size=(1,g))+rng.standard_normal((n,g))*.08
    x/=np.linalg.norm(x,axis=0)
    tf=host.as_tensor(np.arange(0,g,53),dtype=host.long)
    on=host.as_tensor(np.ones(g,dtype=bool))
    eig,cache,_=resp._eig_from_rep(('dual_factor',host.as_tensor(x)),on,host.CPU,tf,n)
    a=.04
    def op(s):return s/((1.-a)*s+a)
    rows,diag=resp._eval_primal_subspace_chebyshev(cache,on,tf,op,host.CPU)
    # Independent SVD of the factor, with the same three interpolation nodes.
    _,s,vh=np.linalg.svd(x,full_matrices=False)
    lam=s**2; b=cache['b_bulk'];r=len(cache['ev_k'])
    knots=b*(1.+np.cos(np.pi*(np.arange(3)*2+1)/6.))/2
    p=np.polynomial.polynomial.polyfit(knots,op(knots),2)
    gain=np.polynomial.polynomial.polyval(lam,p);gain[:r]=op(lam[:r])
    target=(vh[:,tf].T*(gain-p[0]))@vh
    target[np.arange(len(tf)),tf]+=p[0]
    np.testing.assert_allclose(rows,target,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(diag,p[0]+(gain-p[0])@(vh*vh),rtol=0,atol=1.e-12)


def test_exposure_curve_has_uniform_precision_on_normalized_inputs():
    rng = np.random.default_rng(108)
    counts = rng.lognormal(size=(119, 2809))
    x = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    x[0] = 0.
    u = x / x.max()
    top = .975 / (1.-.975)
    massive = host.exposure_masses(*x.shape, lambda i,j: x[i:j], x.max(), top)
    for c in [0., np.finfo(float).eps, 1e-8, .1, x.max(), 7., 26., top]:
        y = np.expm1(c*u)/np.expm1(c) if c else u
        np.testing.assert_allclose(massive(c), y.sum(axis=1), atol=0., rtol=1e-14)


def test_posterior_series_at_zero_and_upper_bound():
    from scipy.integrate import quad
    p = np.array([1., 1.5, 2., 2.5, 20., 138., 505., 3.e5])[:, None]
    s = np.r_[0., np.geomspace(1.e-32, 1., 256)]
    z = s[None, :] / (1. + p)
    p = np.broadcast_to(p, z.shape)
    def integral(power, corr):
        def f(t):
            return t * np.exp(-power * np.log1p(-t * corr))
        return quad(f, 0., 1., epsabs=1e-14, epsrel=2e-14)[0]
    want = np.vectorize(integral)(p, z)
    np.testing.assert_allclose(host.small_angle_integral(p,z), want, rtol=2e-14, atol=0.)


@pytest.mark.parametrize('batch', [False, True])
def test_sparse_projection_mixed_sign_and_implicit_zeros(batch):
    rng = np.random.default_rng(4983)
    x = rng.poisson(.4, size=(803, 146)).astype(float)
    x *= rng.choice([-1., 1.], size=x.shape)
    x[::19] = 0.
    x[::7, 4] = 1.
    a = sparse.csr_matrix(x)
    opts = dict(tf_names=list(range(8)), batch_key=np.arange(len(x))%3 if batch else None)
    direct, packed = (Nomos(device='cpu').fit(y, **opts) for y in (x,a))
    np.testing.assert_array_equal(direct.selected, packed.selected)
    for k in ('weights', 'qvalues', 'evalues'):
        np.testing.assert_allclose(getattr(direct,k), getattr(packed,k), rtol=1.e-10, atol=1.e-10)


@pytest.mark.parametrize("size", [(1, 7), (31, 31), (15, 771)])
def test_host_cholesky_blocks_against_dense_augmented_inverse(size):
    t, g = size
    rng = np.random.default_rng(221)
    z = rng.normal(size=(120, g))
    z /= np.linalg.norm(z, axis=0)
    tf = rng.choice(g, t, replace=False)
    reg = z[:, tf]
    r = reg.T @ reg
    lam = .05
    a = (1. - lam)*r + (lam + 1.e-10)*np.eye(t)
    rt = reg.T @ z
    got, diag = host.normalized_partial(np.linalg.cholesky(a), rt, tf, 1. - lam)
    precision = np.linalg.inv(a)
    np.testing.assert_allclose(diag, np.diag(precision), rtol=1e-13, atol=0.)
    np.testing.assert_allclose(host.ridge_diagonal(r, lam), diag, rtol=1e-13)
    self_block = -precision / np.sqrt(diag[:, None] * diag)
    np.fill_diagonal(self_block, 0.)
    np.testing.assert_allclose(got[:,tf], self_block, rtol=0., atol=1e-13)
    for i in np.setdiff1d(np.arange(g), tf):
        aug = np.empty((t+1, t+1))
        aug[:-1,:-1] = a
        aug[-1,-1] = 1.
        aug[-1,:-1] = aug[:-1,-1] = (1. - lam) * rt[:,i]
        p = np.linalg.inv(aug)
        corr = -p[-1,:-1] / np.sqrt(p[-1,-1] * p.diagonal()[:-1])
        np.testing.assert_allclose(got[:,i], corr, rtol=0., atol=1e-13)


@pytest.mark.parametrize('n,r', [(3, 0), (3, 1), (3, 3), (168, 45), (657, 43)])
def test_host_partial_spectrum_retains_eigenvalues_and_subspace(n, r):
    rng = np.random.default_rng(8374)
    u = np.linalg.qr(rng.standard_normal((n,n)))[0]
    w = np.arange(n, dtype=float)
    if n > 3:
        w[-r:] = n
    a = (u * w) @ u.T
    copy = a.copy()
    lam, v = host.leading_eigh(a, r)
    np.testing.assert_array_equal(a, copy)
    np.testing.assert_allclose(lam, w, rtol=0., atol=np.finfo(float).eps * n**2 * 4.)
    np.testing.assert_allclose(v.T @ v, np.eye(r), atol=1.e-12)
    np.testing.assert_allclose(a @ v, v * lam[n-r:], rtol=0., atol=1.e-10)
    if r:
        basis = u[:, n-r:]
        np.testing.assert_allclose(v @ v.T, basis @ basis.T, rtol=0., atol=1.e-12)


def test_triangular_gram_accumulation_noncontiguous_last_block():
    rng = np.random.default_rng(744)
    x = rng.standard_normal((442, 159))[:, ::2]
    got = np.zeros((80,80))
    for i in range(0, len(x), 39):
        host.gram_update(got, x[i:i+39])
    host.gram_full(got)
    np.testing.assert_array_equal(got, got.T)
    np.testing.assert_allclose(got, x.T @ x, atol=1e-12, rtol=1e-13)


def test_incidence_cache_includes_mask_and_background():
    rng = np.random.default_rng(744)
    x = rng.standard_normal((195, 3018)) * 50.
    idx = np.where(rng.random(x.shape[1]) > .3)[0]
    m = rng.random(x.shape) > .5
    cache = host.incidence_factors(x, m, idx)
    test = np.vstack([x[:, idx], np.zeros(len(idx))])
    test = np.exp(test - test.max(0))
    test[:-1][~m[:, idx]] = 0.
    np.testing.assert_array_equal(cache, test)


@pytest.mark.parametrize("rank", [4, 29])
def test_regulator_grid_equals_direct_loo(rank):
    rng = np.random.default_rng(7002)
    # Include a singular block, an ill-conditioned tail and a separated mode.
    t, n, g = 29, 61, 57
    s = np.zeros(t)
    s[-rank:] = np.geomspace(1.e-11, 2., rank)
    v = np.linalg.qr(rng.standard_normal((t,t)))[0]
    b = rng.normal(size=(t,g)) * s[:,None]**.5
    b[:, :t] = v.T * s[:,None]
    x2 = np.divide(np.square(b), s[:,None], out=np.zeros_like(b), where=s[:,None] > 1.e-8)
    alphas = np.logspace(-2.5, 3, 24) * np.median(s[s>1.e-8])
    perp = rng.random(g)
    r = host.gcv_grid(s, alphas, x2, perp, n)
    q = host.gcv_regulator_grid(s, alphas, v, v*v, b[:, :t], n)
    inv = np.divide(1., s, out=np.zeros_like(s), where=s>1.e-10*s[-1])
    for i, a in enumerate(alphas):
        y = perp + (((a / (s + a))**2)[:, None] * x2).sum(axis=0)
        gap = max(1. - (s / (s+a)).sum()/n, 1.e-3)
        np.testing.assert_allclose(r[i], y / gap**2, rtol=1.e-13, atol=1.e-14)
        h = 1. / (s + a + 1.e-12)
        p = np.maximum((v*v*h).sum(axis=1), 1.e-12)
        d = (v*v*h**2).sum(axis=1)
        pred = b[:, :t] * h[:,None]
        scale = (v.T * pred).sum(axis=0) / p
        loo = pred - (v.T * h[:,None]) * scale
        rss = (np.square(s[:,None]*loo - b[:, :t]) * inv[:,None]).sum(axis=0)
        gap = 1. - ((t - 1.) - a * (h.sum() - d/p)) / n
        np.testing.assert_allclose(q[i], rss / gap**2, rtol=1.e-12, atol=1.e-14)


@pytest.mark.parametrize("n", [1, 12, 101, 1024])
def test_rank_boundaries_match_both_stable_orders(n):
    from scipy.special import erfinv
    rng = np.random.default_rng(2211)
    x = rng.integers(-4, 4, (n,39)).astype(float)
    x[:,0] = -0.
    x[:,1::3] = rng.normal(size=x[:,1::3].shape)
    lo, hi = (np.argsort(np.argsort(a, axis=0, kind='stable'), axis=0) for a in (x,-x))
    pos = (1. + .5 * (lo + (n-1-hi))) / float(n+1)
    expected = 2.**.5 * erfinv(2. * pos - 1.)
    np.testing.assert_array_equal(host.normal_scores(x), expected)
    np.testing.assert_allclose(host.median(x, 0, True), np.median(x, axis=0, keepdims=True))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_host_gemm_views(dtype):
    rng = np.random.default_rng(304)
    a = rng.normal(size=(28, 36)).astype(dtype)
    b = rng.normal(size=(36, 22)).astype(dtype)
    for v in (np.asarray, np.asfortranarray, np.flipud):
        for w in (np.asarray, np.asfortranarray, np.fliplr):
            for q in (1, 2):
                x, y = v(a)[::q, ::q], w(b)[::q, ::q]
                p = x @ y
                for z in (host.tensor(x) @ host.tensor(y), x @ host.tensor(y), host.tensor(x) @ y):
                    assert z.dtype == dtype
                    np.testing.assert_allclose(z, p, atol=100*np.finfo(dtype).eps)
    for k in (0, 3):
        x = host.tensor(np.empty((0, k), dtype))
        y = host.tensor(np.zeros((k, 8), dtype))
        assert (x @ y).shape == (0, 8)
    x, y = host.tensor(a), host.tensor(b)
    np.testing.assert_allclose(x[0] @ y, a[0] @ b, atol=100*np.finfo(dtype).eps)
    np.testing.assert_allclose(x @ y[:,0], a @ b[:,0], atol=100*np.finfo(dtype).eps)


@pytest.mark.parametrize('g', [127, 256, 257, 1027])
def test_lossless_dense_activation_cache(g):
    from nomos._measurement import _ActiveColumnView
    rng = np.random.default_rng(1014)
    x = rng.poisson(.05, (g+7, g+4)).astype(np.float32)[:, ::-1]
    x[:3] = 0
    x[0, -1] = np.finfo(x.dtype).smallest_subnormal
    x[4:, ::2] *= -1
    pick = np.arange(4, g+4)[::-1]
    v = _ActiveColumnView(x, pick)
    host.cache_nonzeros(v)
    assert v._csr_indptr is not None
    np.testing.assert_array_equal(v.slice_dense(0, len(x)), x[:,pick])
    np.testing.assert_array_equal(v.slice_dense(3, len(x)-5), x[3:-5,pick])
    assert v._csr_data.dtype == x.dtype
    assert v._csr_data.size == np.count_nonzero(x[:,pick])
    dense = _ActiveColumnView(np.ones_like(x), pick)
    host.cache_nonzeros(dense)
    assert dense._csr_indptr is None


def test_sparse_prediction_broadcast_and_ownership():
    rng = np.random.default_rng(918)
    a = rng.poisson(.22,(571,118))*rng.standard_normal((571,118))
    a[::11] = 0
    x = sparse.csr_matrix(a)
    x.data[::27] = 0.
    a = x.toarray()
    block = host.SparseRows(x.indptr, x.indices, x.data, x.shape[1])
    for p in [rng.normal(size=a.shape).T[::-1].T, rng.normal(size=a.shape[1]), rng.normal(size=(len(a),1))]:
        old = p.copy()
        np.testing.assert_array_equal((block - p), a - p)
        np.testing.assert_array_equal(p, old)
        np.testing.assert_array_equal(block.dense(), a)
        np.testing.assert_array_equal(block.square().dense(), a*a)


@pytest.mark.parametrize('axis', [0, 1])
def test_masked_quantiles_all_group_sizes(axis):
    rng = np.random.default_rng(8135)
    x = rng.normal(size=(1007, 439))
    mask = rng.uniform(size=x.shape) < rng.uniform(size=(1,x.shape[1]))
    x[~mask] = np.nan
    x[:, :3] = np.nan
    x[5,0] = 37
    x[7,:] = np.nan
    if not axis:
        x = x.T
    q = [0., .5, .75, .987, 1.]
    use = np.any(~np.isnan(x), axis=1)
    got = host.masked_quantiles(x, use, q)
    np.testing.assert_array_equal(got, np.nanquantile(x[use], q, axis=1))


@pytest.mark.parametrize('primal', [False, True])
def test_cached_schur_uses_raw_diagonal(primal):
    from nomos._response import schur_cate_partial_from_rep, _fast_eigh
    rng = np.random.default_rng(77092)
    t, g = 15, 135
    n = 355 if primal else 73
    y = rng.normal(size=(n, 3)) @ rng.normal(size=(3, g))
    y += .4*rng.normal(size=y.shape)
    y -= y.mean(0)
    y /= np.linalg.norm(y, axis=0)
    y[:, -1] = 0
    y[:, 2] = y[:, 0]
    mat = host.tensor(y.T @ y) if primal else host.tensor(y)
    rep = ('primal_gram' if primal else 'dual_factor', mat)
    tf = host.tensor(np.arange(t), dtype=host.long)
    act = host.tensor(np.ones(g, dtype=bool))
    ran = (rep, act, tf, n, host.CPU)
    np_ = rng.uniform(size=(t,g)) > .21
    np_[np.arange(t),np.arange(t)] = False
    args = dict(included_np=np_, protect_local_modules=True)
    x, k = schur_cate_partial_from_rep(*ran, **args)
    c = mat[:t,:] if primal else mat[:,:t].T @ mat
    d = mat.diagonal() if primal else mat.square().sum(dim=0)
    tt = (c[:,:t]+c[:,:t].T)/2
    y, h = schur_cate_partial_from_rep(*ran, measured=(tt,c,d,_fast_eigh(tt)), **args)
    assert k == h
    np.testing.assert_allclose(y, x, rtol=2.e-11, atol=2.e-11)


@pytest.mark.parametrize('batches', [1,3])
@pytest.mark.parametrize('w', [0.,.5])
def test_depth_panel_scatter_and_reuse(batches, w):
    rng = np.random.default_rng(123)
    n,g,h,r = 137, 191, 23, 7
    raw = rng.poisson(.15, size=(n,g)) * rng.normal(size=g)
    raw[:7] = 0
    Y = [raw, np.sign(raw)*np.log1p(abs(raw)), abs(raw), (raw != 0.).astype(float)]
    target = [y.copy() for y in Y]
    blks = []
    for k in range(batches):
        group = np.arange(k,n,batches)
        b = rng.normal(size=(len(group),r))/np.sqrt(n)
        cs = [b.T @ y[group] for y in Y]
        blks.append((group,b,cs))
        for y,c in zip(target,cs):
            y[group] -= b @ c
    target[3] *= w
    bank = host.ResidualPanels(blks,n,g,h,w)
    for i in range(0,n,h):
        sparse_rows = []
        for j,y in enumerate(Y):
            x = sparse.csr_matrix(y[i:i+h,:])
            sparse_rows.append(host.SparseRows(x.indptr,x.indices,x.data,g) if j != 2 else y[i:i+h])
        parts = bank.project(i,sparse_rows)
        for x,y in zip(parts,target):
            np.testing.assert_allclose(x,y[i:i+h,:],atol=1e-13,rtol=1e-13)


def test_in_place_cross_moment_with_strided_views():
    rng = np.random.default_rng(509)
    a = rng.normal(size=(88,61))
    b = rng.normal(size=(61,71))
    c = rng.normal(size=(88,71))
    for u in (a,a[:,::-1],np.asfortranarray(a)):
        for v in (b,b[::-1,:],np.asfortranarray(b)):
            out = c.copy()
            host.add_product(out,u,v,alpha=-1.)
            np.testing.assert_allclose(out,c-u@v,rtol=1e-13,atol=1e-13)


@pytest.mark.parametrize('n,g', [(109,97),(805,684)])
def test_parallel_log_profile_every_grid_member(n,g):
    rng = np.random.default_rng(3702)
    sample = rng.standard_normal((n,g))
    sample[:13, 6:120] = 0
    sample[:, 0] = 0
    sample[:, -1] = -1
    log_x = np.log(.001+np.abs(sample))
    log_x[0] += 64
    log_zero = np.full((1,g), np.log(.001))
    active = np.ptp(sample,axis=0)!=0
    original = sample.copy()
    powers = np.linspace(-.5,1.5,61)
    grid = host.profile_likelihood(log_x,log_zero,sample,active,powers)
    np.testing.assert_array_equal(sample, original)
    np.testing.assert_array_equal(grid[:,~active], 0.)
    z = log_x[:, active]
    base = log_zero[:, active]
    for i,p in enumerate(powers):
        y = (z - base if abs(p) < 1.e-6 else
             (np.exp(np.clip(p*z,-65,65)) - np.exp(np.clip(p*base,-65,65)))/p)
        var = np.var(y * np.sign(sample[:,active]),axis=0)
        expected = -.5*n*np.log(np.maximum(var,1.e-24)) + n*(p-1.)*z.mean(axis=0)
        np.testing.assert_allclose(grid[i,active], expected, atol=1.e-10, rtol=1.e-12)


def test_robust_loading_against_tensor_reference():
    torch = pytest.importorskip('torch')
    from nomos._response import _huber_cauchy_irls_fast
    rng = np.random.default_rng(8)
    v = rng.normal(size=(529, 11))
    y = rng.normal(size=(294, 529))
    orig = y.copy()
    y[:,::7] *= 70
    y[:,1::17] = 0.
    orig[:] = y
    a = _huber_cauchy_irls_fast(host.tensor(v),host.tensor(y))
    # Compare the two normal-equation factorizations in equal precision.
    import nomos._response as response
    old = response.work_dtype
    try:
        response.work_dtype = lambda mod: mod.float64
        b = _huber_cauchy_irls_fast(torch.tensor(v),torch.tensor(y))
    finally:
        response.work_dtype = old
    np.testing.assert_array_equal(y, orig)
    np.testing.assert_allclose(a,b.numpy(),atol=2.e-12,rtol=2.e-12)


@pytest.mark.parametrize('gram', [True,False])
def test_regulator_moments_mask_and_input_ownership(gram):
    rng = np.random.default_rng(345)
    z = rng.normal(size=(77,204))[:,::-1]
    mask = rng.uniform(size=z.shape[1]) > .3
    tf = rng.permutation(len(mask))[:81]
    x = z.T @ z if gram else z
    orig = x.copy()
    tt, tg, d = host.regulator_moments(gram,x,mask,tf)
    np.testing.assert_array_equal(x,orig)
    c = x if gram else (z*mask).T @ (z*mask)
    np.testing.assert_allclose(tt,c[np.ix_(tf,tf)],atol=1.e-12)
    np.testing.assert_allclose(tg,c[tf]*mask,atol=1.e-12)
    np.testing.assert_allclose(d,np.maximum(np.diag(c)*mask,1.e-12))


def test_wick_even_power_traces():
    rng = np.random.default_rng(2758)
    u = rng.normal(size=(349,5))
    x = u @ u.T
    v = np.linalg.eigvalsh(x)
    np.testing.assert_allclose(host.even_traces(x),[(v**2).sum(),(v**4).sum()],rtol=3.e-13)


@pytest.mark.parametrize('keep', [0.,.14,1.])
def test_masked_rms_ignores_invalid_values(keep):
    rng = np.random.default_rng(3482)
    x = rng.normal(size=(215,350))
    mask = rng.uniform(size=x.shape) < keep
    x[~mask] = np.nan
    out = np.zeros_like(x)
    if mask.any():
        out[mask] = x[mask] / np.sqrt(np.square(x[mask]).mean())
    a = host.normalize_rms(x,mask,inplace=False)
    assert not np.shares_memory(a,x)
    b = host.normalize_rms(x,mask,inplace=True)
    assert np.shares_memory(b,x)
    np.testing.assert_allclose(a,out,atol=1.e-13,rtol=1.e-13)
    np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('n,k',[(19,31),(72,25),(1,9),(36,36)])
def test_deleted_ridge_against_direct_solutions(n,k):
    rng = np.random.default_rng(48763)
    x = rng.normal(size=(n,k))
    g = x.T @ x / n
    h = g + np.diag(rng.normal(size=k))
    reg = np.geomspace(1.e-3,1.e3,k)
    s, v = np.linalg.eigh(g)
    d = 1. / (np.maximum(s,0.)[:,None]+reg[None,:])
    p = (d * v.T**2).sum(0)
    z = (v.T @ h)*d
    j = (v.T * z).sum(0)
    w = v @ (z - v.T * d * (j/p)[None,:])
    np.fill_diagonal(w,0.)
    before = h.copy()
    got = host.refine_deleted(g, h, v, d, p, reg, w)
    np.testing.assert_array_equal(h, before)
    for j in range(k):
        m = np.arange(k) != j
        a = g[np.ix_(m,m)] + reg[j]*np.eye(k-1)
        exact = np.linalg.solve(a, h[m,j])
        np.testing.assert_allclose(got[m,j],exact,rtol=1.e-11,atol=1.e-12)
        assert got[j,j] == 0.


@pytest.mark.parametrize('n,k,m',[(3,6,4),(110,18,110),(129,96,103),(213,6,83),
                                    (213,6,214),(213,6,426),(213,6,777)])
@pytest.mark.parametrize('diag',[True,False])
def test_spike_spectrum_and_median(n,k,m,diag):
    rng = np.random.default_rng(175)
    x = rng.normal(size=(n,n//2))
    a = x @ x.T if not diag else np.diag(np.arange(n)//4 - 2.)
    old = a.copy()
    values, vectors, median = host.spike_eigh(a,k,m)
    np.testing.assert_array_equal(a,old)
    truth = np.linalg.eigvalsh(a)
    baseline = np.zeros(m)
    baseline[:min(m,n)] = np.maximum(truth[::-1][:m],0.)
    np.testing.assert_allclose(values, truth[-k:],rtol=5.e-13,atol=1.e-12)
    np.testing.assert_allclose(a @ vectors,vectors * values,atol=1.e-11)
    np.testing.assert_allclose(vectors.T@vectors,np.eye(min(k,n)),atol=2.e-13)
    np.testing.assert_allclose(median, np.median(baseline),rtol=1.e-12,atol=1.e-12)


def test_numpy_tensor_preserves_numpy_and_torch_reduction_signatures():
    """Design-review fix: _numpy.Tensor supports both NumPy (axis/keepdims/out) and Torch (dim/keepdim) signatures."""
    raw = np.arange(12, dtype=np.float64).reshape(3, 4)
    t = host.as_tensor(raw)
    np.testing.assert_allclose(t.sum(axis=1, keepdims=True), raw.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(t.sum(dim=1, keepdim=True), raw.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(np.sum(t, axis=0, keepdims=True), np.sum(raw, axis=0, keepdims=True))
    out = np.empty((3,), dtype=np.float64)
    ret = t.sum(axis=1, out=out)
    assert ret is out
    np.testing.assert_allclose(out, raw.sum(axis=1))
    np.testing.assert_allclose(t.mean(axis=0, keepdims=True), raw.mean(axis=0, keepdims=True))
    np.testing.assert_allclose(t.std(axis=1, ddof=1, keepdims=True), raw.std(axis=1, ddof=1, keepdims=True))
    np.testing.assert_allclose(t.std(dim=1, unbiased=True, keepdim=True), raw.std(axis=1, ddof=1, keepdims=True))
    assert bool((t > 5).any(axis=None)) and not bool((t > 5).all(axis=None))


def test_numpy_tensor_expand_left_pads_higher_rank():
    """Design-review fix: Tensor.expand left-pads 1D -> 2D/3D instead of truncating via zip."""
    v = host.as_tensor(np.array([1.0, 2.0, 3.0]))
    e2 = v.expand(4, 3)
    assert e2.shape == (4, 3)
    np.testing.assert_allclose(e2, np.broadcast_to(v.numpy(), (4, 3)))
    e3 = v.expand(2, 4, -1)
    assert e3.shape == (2, 4, 3)
    np.testing.assert_allclose(e3, np.broadcast_to(v.numpy(), (2, 4, 3)))
    with pytest.raises(ValueError):
        host.zeros((2, 3)).expand(3)


def test_sparse_rows_mul_enforces_broadcast_shapes():
    """Design-review fix: SparseRows.__mul__ handles (1,g), (g,), (n,1), (n,g) and rejects mismatched 2D shapes."""
    dense = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 4.0]], dtype=np.float64)
    csr = sparse.csr_matrix(dense)
    sr = host.SparseRows(csr.indptr, csr.indices, csr.data, csr.shape[1])
    np.testing.assert_allclose((sr * np.array([2.0, 3.0, 5.0]))._matrix().toarray(), dense * np.array([2.0, 3.0, 5.0]))
    np.testing.assert_allclose((sr * np.array([[2.0, 3.0, 5.0]]))._matrix().toarray(), dense * np.array([[2.0, 3.0, 5.0]]))
    np.testing.assert_allclose((sr * np.array([[10.0], [20.0]]))._matrix().toarray(), dense * np.array([[10.0], [20.0]]))
    w2d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_allclose((sr * w2d)._matrix().toarray(), dense * w2d)
    with pytest.raises(ValueError):
        _ = sr * np.ones((2, 2))


def test_minimax_arith_v0_q50_hub_null_and_scale_relative_batch_floor():
    """Minimax half-normal median shrinkage keeps 0 hub FPs and scale-relative b_sd keeps 1e-11*X batch invariance."""
    import nomos
    rng = np.random.default_rng(2701)
    n, g, t = 2000, 120, 20
    Z = rng.normal(0.0, 1.0, (n, 3))
    B = rng.normal(0.0, 0.6, (3, g))
    X = rng.poisson(np.exp(np.clip(Z @ B - 1.5, -5, 3))).astype(np.float64)
    genes = [f"G{i}" for i in range(g)]
    res = nomos.Nomos(device="cpu").fit(X, tf_names=genes[:t], gene_names=genes, compute_fdr=True)
    assert int(res.selected.sum()) == 0

    bc = np.repeat(np.arange(4), 100)
    Xb = rng.poisson(0.8, size=(400, 40)).astype(np.float64)
    g40 = [f"G{i}" for i in range(40)]
    r1 = nomos.Nomos(device="cpu").fit(Xb, tf_names=g40[:10], gene_names=g40, batch_key=bc, compute_fdr=False)
    r2 = nomos.Nomos(device="cpu").fit(Xb * 1e-11, tf_names=g40[:10], gene_names=g40, batch_key=bc, compute_fdr=False)
    np.testing.assert_allclose(r1.weights, r2.weights, atol=1e-11, rtol=1e-11)


def test_readme_quickstart_code_executes():
    """The exact Quick Start code snippet in README.md must execute end-to-end."""
    import re, pathlib
    readme = pathlib.Path(__file__).resolve().parents[1] / "README.md"
    if not readme.is_file():
        pytest.skip("README.md not adjacent to installed wheel tests")
    blocks = re.findall(r"```python\n(.*?)```", readme.read_text(encoding="utf-8"), flags=re.S)
    qs = next(b for b in blocks if "import nomos" in b and "nomos.fit(" in b)
    rng = np.random.default_rng(7)
    X = rng.poisson(1.5, size=(120, 25)).astype(np.float64)
    gene_names = [f"G{i}" for i in range(25)]
    tf_names = gene_names[:5]
    batch_ids = np.repeat(["b0", "b1"], 60)
    ns = {"X": X, "tf_names": tf_names, "gene_names": gene_names, "batch_ids": batch_ids}
    exec(qs, ns)
    assert "edges" in ns and hasattr(ns["edges"], "columns")


def test_apply_exposure_link_int_and_float32_cpu():
    """apply_exposure_link on CPU must accept integer chunks and preserve float64 precision."""
    import nomos._numpy as nnp
    from nomos._measurement import apply_exposure_link
    x_i32 = nnp.as_tensor(np.array([[0, 1, 5, 10], [2, 0, 3, 8]], dtype=np.int32), device=nnp.CPU)
    y_i32 = apply_exposure_link(x_i32, 3.5, 10.0)
    x_f64 = nnp.as_tensor(np.array([[0, 1, 5, 10], [2, 0, 3, 8]], dtype=np.float64), device=nnp.CPU)
    y_f64 = apply_exposure_link(x_f64, 3.5, 10.0)
    assert np.allclose(y_i32.numpy(), y_f64.numpy(), atol=1e-12)
    x_f32 = nnp.as_tensor(np.array([[0.1, 2.5, 9.9]], dtype=np.float32), device=nnp.CPU)
    y_f32 = apply_exposure_link(x_f32, 20.0, 10.0)
    assert np.isfinite(y_f32.numpy()).all()


def test_randomized_response_accepts_string_device():
    """Standalone randomized_response() must accept string device names like 'cpu'."""
    from nomos._evidence import randomized_response
    rng = np.random.default_rng(11)
    prof = rng.poisson(1.0, size=(80, 15)).astype(np.float64)
    strata = np.zeros(80, dtype=np.int64)
    ctrl = np.arange(80) < 40
    cond = np.where(ctrl, -1, 0)
    tf = np.array([0], dtype=np.int64)
    out = randomized_response(prof, strata, ctrl, cond, tf, [f"G{i}" for i in range(15)], 0.05, compute_fdr=True, device="cpu")
    assert len(out) >= 2 and np.isfinite(out[0]).all()


def test_normalized_partial_float32_rtg():
    """normalized_partial must promote float32 rtg inputs cleanly without casting errors."""
    import nomos._numpy as nnp
    rng = np.random.default_rng(13)
    a = rng.standard_normal((60, 6))
    g = a.T @ a / 60.0 + np.eye(6) * 0.5
    fac, _ = nnp.inverse_cholesky(nnp.as_tensor(g, dtype=nnp.float64, device=nnp.CPU))
    rtg32 = nnp.as_tensor(rng.standard_normal((6, 20)).astype(np.float32) * 0.1, dtype=nnp.float32, device=nnp.CPU)
    rtg64 = nnp.as_tensor(rtg32.numpy().astype(np.float64), dtype=nnp.float64, device=nnp.CPU)
    tf = nnp.as_tensor(np.arange(6, dtype=np.int64), dtype=nnp.long, device=nnp.CPU)
    p32, _ = nnp.normalized_partial(fac, rtg32, tf, 0.8)
    p64, _ = nnp.normalized_partial(fac, rtg64, tf, 0.8)
    assert np.allclose(p32.numpy(), p64.numpy(), rtol=0.0, atol=1e-12)
