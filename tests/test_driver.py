"""CUDA driver and FP64 numerical contracts, with independent host oracles."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import eigvalsh

from nomos import Nomos
from nomos import _backend, _cuda as cu, _numpy as host
from nomos._evidence import randomized_response


@pytest.fixture(scope="module")
def gpu():
    if not _backend._cuda_present():
        pytest.skip("An NVIDIA CUDA device is required")
    return _backend.resolve_device("cuda:0")


def _context(dev):
    context = ct.c_void_p()
    assert dev.lib.cuCtxGetCurrent(ct.byref(context)) == 0
    return context.value


def test_isolated_driver_and_queries_without_torch(gpu):
    # Use a fresh interpreter: a different test may have imported an
    # external tensor library to supply independent reference equations.
    code = textwrap.dedent("""\
        import sys
        sys.path.insert(0, sys.argv[1])

        class NoTorch:
            @classmethod
            def find_spec(cls, name, path=None, target=None):
                if name == 'torch' or name.startswith('torch.'):
                    raise AssertionError('A CUDA fit attempted to load torch')
        sys.meta_path.insert(0, NoTorch)
        import numpy as np
        from scipy import sparse
        from nomos import Nomos
        from nomos._backend import resolve_device

        rng = np.random.default_rng(167)
        x = sparse.csr_matrix(rng.poisson(.5, size=(411, 67)))
        args = dict(tf_names=[0, 1, 2], batch_key=np.arange(x.shape[0]) % 3,
                    groupby=np.arange(x.shape[0]) % 2)
        before = x.copy()
        ref = Nomos(device='cpu')
        baseline = ref.fit(x, **args)
        device = resolve_device('auto')
        assert device.type == 'cuda'
        for label in ['auto', 'cuda', 'cuda:0']:
            model = Nomos(device=label)
            result = model.fit(x, **args)
            assert (x != before).nnz == 0
            for attr in ('weights', 'qvalues', 'evalues'):
                np.testing.assert_allclose(getattr(result, attr), getattr(baseline, attr),
                                           atol=1e-10, rtol=1e-10)
            np.testing.assert_array_equal(result.selected, baseline.selected)
            np.testing.assert_allclose(model.cell_activity(x, as_dataframe=False),
                                       ref.cell_activity(x, as_dataframe=False), atol=1e-10)
            np.testing.assert_array_equal(model.assign_states(x), ref.assign_states(x))
            assert device.current == 0 and device.peak > 0 and device.cache
        assert 'torch' not in sys.modules
    """)
    import nomos
    src = Path(nomos.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-I", "-c", code, str(src)], check=True)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_randomization_does_not_mutate_explicit_zeros_or_duplicates(backend, request):
    dev = request.getfixturevalue("gpu") if backend == "cuda" else host.CPU
    x = sparse.csr_matrix(([1., 0., 2., 3., -1., 4., 4.],
                           [1, 0, 0, 1, 1, 1, 1], [0, 2, 4, 6, 7]), shape=(4, 3))
    raw = (x.data, x.indices, x.indptr)
    before = [a.copy() for a in raw]
    args = (np.zeros(4, dtype=int), np.ones(4, dtype=bool), np.array(["ctrl"] * 4),
            np.array([0]), ["X"], .05)
    expected = randomized_response(x.toarray(), *args, device=host.CPU)
    observed = randomized_response(x, *args, device=dev)
    for a, b in zip(observed, expected):
        np.testing.assert_array_equal(a, b)
    for prev, actual in zip(before, (x.data, x.indices, x.indptr)):
        np.testing.assert_array_equal(prev, actual)


def test_direct_sparse_randomization_restores_context(gpu):
    rng = np.random.default_rng(22)
    n, g = 2080, 120
    x = rng.poisson(.25, size=(n, g)).astype(float)
    x[2050:, 0] += 8.
    x[2050, :] = 0.
    labels = np.array(["ctrl"] * 2050 + ["G0"] * 30)
    args = (np.zeros(n, dtype=int), labels == "ctrl", labels,
            np.arange(3), ["G0", "G1", "G2"], .05)
    before, live = _context(gpu), gpu.current
    trial = randomized_response(sparse.csr_matrix(x), *args)
    assert _context(gpu) == before and gpu.current == live
    oracle = randomized_response(x, *args, device=host.CPU)
    for a, b in zip(trial, oracle):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    assert trial[-1][0]
    with pytest.raises(IndexError):
        with gpu.session():
            cu.as_tensor(np.arange(6), device=gpu)[[9]].cpu()
    assert _context(gpu) == before


def test_reductions_on_views_and_masked_quantiles(gpu):
    rng = np.random.default_rng(991)
    x = rng.standard_normal((601, 79))
    x[:, 8] = 0.
    with gpu.session():
        y = gpu.from_array(x)
        for a, b in [(x, y), (x.T, y.T), (x[1::3, 7::2], y[1::3, 7::2]),
                     (x[::-1, :], y[::-1, :]), (x[0:1], y[0:1])]:
            for axis in (None, 0, 1):
                np.testing.assert_allclose(b.sum(axis).cpu(), a.sum(axis),
                                           rtol=1e-12, atol=1e-12)
        missing = x.copy()
        missing[missing < -.3] = np.nan
        missing[:, 8] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for a in (missing, missing.T):
                b = gpu.from_array(a)
                levels = np.array([0., .5, .75, 1.])
                q = gpu.from_array(levels)
                for axis in (None, 0, 1):
                    got = cu.nanquantile(b, q, axis).cpu()
                    want = np.nanquantile(a, levels, axis)
                    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-14,
                                               equal_nan=True)


def test_dot_products_over_long_and_strided_axes(gpu):
    rng = np.random.default_rng(391)
    x = rng.standard_normal((65539, 11))
    v = rng.standard_normal(len(x))
    y = rng.standard_normal(x.shape[1])
    with gpu.session():
        a, b, c = map(gpu.from_array, (x, v, y))
        for xx, vv, aa, bb in [(x, v, a, b), (x[::3, ::2], v[::3], a[::3, ::2], b[::3]),
                                (x[::-1], v[::-1], a[::-1], b[::-1]),
                                (x[:0], v[:0], a[:0], b[:0])]:
            ref = xx.T @ vv
            for result in (bb @ aa, aa.T @ bb):
                np.testing.assert_allclose(result.cpu(), ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose((a @ c).cpu(), x @ y, rtol=1e-12, atol=1e-12)


def test_column_ranks_with_exact_ties(gpu):
    rng = np.random.default_rng(351)
    with gpu.session():
        for n in (1, 27, 512, 539, 4097):
            a = rng.integers(-5, 5, size=(n, 19)).astype(float)
            a[:, 2] = 0.
            a[1::2, 2] = -0.
            scores = cu.normal_scores(gpu.from_array(a)).cpu()
            np.testing.assert_array_equal(scores, host.normal_scores(host.as_tensor(a)))


@pytest.mark.parametrize("shape", [(75, 111, 291), (32, 43, 16353), (129, 129, 1705)])
def test_signed_byte_products_and_cancellation(gpu, shape):
    if gpu.capability < 80:
        pytest.skip("Integer matrix instructions require Ampere or newer")
    m, n, k = shape
    rng = np.random.default_rng(54)
    a = rng.standard_normal((m, k)) * np.exp2(rng.integers(-100, 101, m))[:, None]
    a[0] = 32. - 128. / 255.
    a[0, -1] = 32.
    a[1] = np.where(np.arange(k) % 2, 1., -1.)
    a[2] = 0.
    b = a if m == n else rng.standard_normal((n, k))
    oracle = a @ b.T
    norms = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
    tol = k * np.finfo(float).eps * norms
    with gpu.session():
        for x in (gpu.from_array(a), gpu.from_array(a.T.copy()).T):
            y = None if a is b else gpu.from_array(b)
            actual = cu.packed_product(x, y).cpu().numpy()
            assert np.all(np.abs(actual - oracle) <= tol)
            if a is b:
                np.testing.assert_array_equal(actual, actual.T)
            out = gpu.from_array(-oracle)
            cu.packed_product(x, y, out=out)
            assert np.all(np.abs(out.cpu().numpy()) <= tol)


@pytest.mark.parametrize("kind", ["zero", "ties", "close", "low_rank", "large", "small"])
def test_truncated_spectrum_and_padded_median(gpu, kind):
    n, k = 317, 19
    rng = np.random.default_rng(771)
    x = rng.normal(size=(n, n))
    a = x + x.T
    if kind == "zero":
        a.fill(0.)
    elif kind == "ties":
        a = np.diag(np.arange(n) % 5.)
    elif kind == "close":
        a = a * 1e-15 + np.eye(n)
    elif kind == "low_rank":
        a = x[:, :8] @ x[:, :8].T
    elif kind == "large":
        a *= 1e140
    else:
        a *= 1e-140
    truth = eigvalsh(a)
    scale = max(1e-290, np.max(np.abs(truth)))
    with gpu.session():
        dev = gpu.from_array(a)
        for extent in (0, n, n + 5, 2 * n + 2):
            w, q, center = cu.spike_eigh(dev, k, extent)
            vals, basis = w.cpu().numpy(), q.cpu().numpy()
            np.testing.assert_allclose(vals / scale, truth[-k:] / scale, atol=1e-11)
            np.testing.assert_allclose(basis.T @ basis, np.eye(k), atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose((a @ basis - basis * vals) / scale, 0., atol=1e-11)
            padded = np.r_[np.maximum(truth, 0.)[::-1], np.zeros(extent)]
            want = np.median(padded[:extent]) if extent else 0.
            assert abs(center - want) / scale < 1e-11


def test_packed_product_preserves_nonfinite_nan_and_inf(gpu):
    """Regression test (Fix 2): Ozaki-INT8 packed_product must never convert NaN/Inf into finite garbage."""
    import nomos._cuda as _cu
    rng = np.random.default_rng(2801)
    a_np = rng.normal(size=(400, 400))
    b_np = rng.normal(size=(400, 400))
    a_np[0, 0] = np.nan
    with gpu.session():
        c_nan = (_cu.as_tensor(a_np, device=gpu) @ _cu.as_tensor(b_np, device=gpu)).cpu().numpy()
        assert np.all(np.isnan(c_nan[0, :]))
        assert np.all(np.isfinite(c_nan[1:, :]))
        a_np[0, 0] = np.inf
        b_np[0, 0] = np.inf
        c_inf = (_cu.as_tensor(a_np, device=gpu) @ _cu.as_tensor(b_np, device=gpu)).cpu().numpy()
        assert not np.isfinite(c_inf[0, 0])


def test_session_releases_pool_vram_on_exception(gpu):
    """Regression test (Fix 1): mid-session exception releases pooled VRAM back to cuMemGetInfo."""
    import gc
    import nomos._cuda as _cu
    with gpu.session():
        _ = _cu.zeros((64, 64), device=gpu)
    gc.collect()
    with gpu:
        free_before, _ = gpu.info()
    try:
        with gpu.session():
            big = _cu.zeros((4096, 4096), dtype=_cu.float64, device=gpu)
            raise RuntimeError("simulated mid-fit error")
    except RuntimeError:
        pass
    del big
    gc.collect()
    with gpu:
        gpu.synchronize()
        free_after, _ = gpu.info()
    assert gpu.current == 0
    assert free_before - free_after < 16 * 1024 * 1024


def test_auto_device_falls_back_cleanly_when_cuda_init_fails(monkeypatch):
    """Regression test (Fix 4): device='auto' falls back to CPU if CUDA device init or cubin load raises."""
    import nomos._backend as nb
    import nomos._cuda as _cu
    import nomos._numpy as _np_ops
    monkeypatch.setattr(nb, "_cuda_present", lambda: True)
    monkeypatch.setattr(_cu, "device", lambda label: (_ for _ in ()).throw(RuntimeError("no cubin")))
    assert nb.resolve_device("auto") is _np_ops.CPU


def test_backtransform_empty_columns(gpu):
    """_backtransform must handle 0 selected eigenvectors cleanly without CUDA_ERROR_INVALID_VALUE."""
    from nomos import _cuda
    dev = gpu
    with dev.session():
        refl = _cuda.eye(8, dtype=_cuda.float64, device=dev)
        z0 = np.zeros((8, 0), dtype=np.float64)
        out = _cuda._backtransform(refl, z0)
        assert tuple(out.shape) == (8, 0)


def test_quantile_infinite_endpoints_no_nan(gpu):
    """interpolate must preserve +-inf when both bracketing order statistics are identical infinities."""
    from nomos import _cuda
    dev = gpu
    with dev.session():
        x = _cuda.as_tensor(np.array([np.inf, np.inf, np.inf, np.inf], dtype=np.float64), device=dev)
        q = _cuda.as_tensor(np.array([0.25, 0.5, 0.75], dtype=np.float64), device=dev)
        out = _cuda.quantile(x, q).cpu().numpy()
        assert np.all(np.isposinf(out)), f"Expected +inf, got {out}"
        xn = _cuda.as_tensor(np.array([-np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float64), device=dev)
        outn = _cuda.quantile(xn, q).cpu().numpy()
        assert np.all(np.isneginf(outn)), f"Expected -inf, got {outn}"


def test_reflect_nan_propagates_and_raises(gpu):
    """Non-finite off-diagonals in cooperative reflect must propagate NaN into e[0] (not swallow to 0) and raise LinAlgError."""
    from nomos import _cuda
    dev = gpu
    with dev.session():
        a = np.eye(256, dtype=np.float64)
        a[0, 1] = a[1, 0] = np.nan
        t = _cuda.as_tensor(a, device=dev)
        _, _, offdiag = _cuda._tridiagonal(t)
        assert np.isnan(offdiag[0]), f"Expected NaN in offdiag[0], got {offdiag[0]}"
        with pytest.raises(np.linalg.LinAlgError):
            _cuda._dense_eigenpairs(t, 4)


def test_out_of_session_index_error_and_device_info(gpu):
    """Index bounds checks outside dev.session() must raise immediately, and dev.info/release work directly."""
    from nomos import _cuda
    dev = gpu
    free_b, total_b = dev.info()
    assert total_b > 0 and 0 <= free_b <= total_b
    dev.release()
    with dev:
        x = _cuda.zeros(4, dtype=_cuda.float64, device=dev)
        bad_idx = _cuda.as_tensor(np.array([99], dtype=np.int64), device=dev)
        with pytest.raises(IndexError):
            _ = x[bad_idx]


def test_resolve_device_cuda_missing_driver_raises_clear_runtime_error(monkeypatch):
    """Requesting device='cuda' without libcuda.so.1 must raise a clear RuntimeError, not raw OSError."""
    from nomos._backend import resolve_device
    from nomos import _driver
    orig_lib = _driver._lib
    orig_lib.cache_clear()
    monkeypatch.setattr(_driver, "_devices", {})
    try:
        monkeypatch.setattr(_driver, "_lib", lambda name: (_ for _ in ()).throw(OSError("libcuda.so.1: cannot open shared object file")))
        with pytest.raises(RuntimeError, match="no compatible NVIDIA driver"):
            resolve_device("cuda")
    finally:
        orig_lib.cache_clear()


def test_rate_views_tiny_scale_positive_link_matches_cpu(gpu):
    import nomos

    rng = np.random.default_rng(7)
    n, g, t = 400, 80, 10
    z = rng.standard_normal((n, g))
    for u in range(4):
        for j in range(t + u * 5, t + (u + 1) * 5):
            z[:, j] = 0.70 * z[:, u] + np.sqrt(1.0 - 0.70**2) * z[:, j]
    counts = rng.poisson(np.exp(np.clip(z + 0.5, -5.0, 5.0))).astype(np.float64)
    rs = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    x_tiny = np.log1p(counts / rs * 1e4) * 1e-13
    assert 0.0 < float(np.max(x_tiny)) < 1e-12
    genes = [f"G{i}" for i in range(g)]
    tfs = genes[:t]

    res_cpu = nomos.Nomos(device="cpu").fit(x_tiny, tf_names=tfs, gene_names=genes, compute_fdr=True)
    res_gpu = nomos.Nomos(device=gpu).fit(x_tiny, tf_names=tfs, gene_names=genes, compute_fdr=True)
    max_dw = float(np.max(np.abs(res_cpu.weights - res_gpu.weights)))
    flips = int(np.count_nonzero(res_cpu.selected != res_gpu.selected))
    assert max_dw < 1e-4, f"tiny-scale positive-link CPU vs CUDA diverged: max_dw={max_dw}"
    assert flips == 0, f"tiny-scale positive-link CPU vs CUDA call flips: {flips}"
