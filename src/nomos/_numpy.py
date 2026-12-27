"""Small NumPy/SciPy tensor vocabulary used by NOMOS on CPU.

This module contains numerical primitives, not a second model. The Tensor
view keeps the spelling, view semantics and scalar dimensions of the shared
equations; no library is patched and no runtime has to be installed or
initialized. Exports are ordinary NumPy arrays at every public boundary.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy import linalg as la, special


class _Host:
    type = "cpu"

    def __str__(self):
        return self.type


CPU = _Host()
float32, float64 = np.dtype("float32"), np.dtype("float64")
int8, int32, int64 = np.dtype("int8"), np.dtype("int32"), np.dtype("int64")
long, bool = int64, np.dtype("bool")
inf, finfo = np.inf, np.finfo


def device(name):
    if name != "cpu":
        raise ValueError(f"Not a CPU device: {name}")
    return CPU


def _array(x):
    return np.asarray(x).view(Tensor)


def gemm(a, b):
    """Real matrix multiply in row-major order, via the same BLAS as SYRK.

    Transposing a C matrix gives a Fortran-contiguous view. Express the
    product through its transpose to request a C-contiguous result too.
    This avoids initializing a second library with an independent pool of
    workers on systems where NumPy and SciPy ship separate BLAS builds.
    """
    x, y = np.asarray(a), np.asarray(b)
    if (x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or
            x.dtype != y.dtype or x.dtype not in (float32, float64)):
        return _array(x @ y)
    fn = la.blas.dgemm if x.dtype == float64 else la.blas.sgemm
    tx, ty = x.flags.f_contiguous, y.flags.f_contiguous
    u, v = y if ty else y.T, x if tx else x.T
    return _array(fn(1., u, v, trans_a=ty, trans_b=tx).T)


class Tensor(np.ndarray):
    """An ndarray view preserving rank-zero tensor methods on scalar results."""
    device = CPU

    def __matmul__(self, other):
        if not isinstance(other, np.ndarray):
            return NotImplemented
        return gemm(self, other)

    def __rmatmul__(self, other):
        if not isinstance(other, np.ndarray):
            return NotImplemented
        return gemm(other, self)

    def __getitem__(self, key):
        out = super().__getitem__(key)
        return out if isinstance(out, Tensor) else _array(out)

    def numpy(self):
        return np.asarray(self)

    def cpu(self):
        return self

    def to(self, dtype=None, *, device=None):
        if getattr(dtype, 'native', False):
            return dtype.from_array(self)
        if getattr(device, 'native', False):
            return device.from_array(self, dtype)
        if dtype is CPU or isinstance(dtype, str) and dtype == "cpu":
            return self
        if device is not None and device is not CPU and device != "cpu":
            raise ValueError(f"Unexpected device: {device}")
        return self.astype(dtype, copy=False) if dtype is not None else self

    def float(self):
        return self.to(float32)

    def double(self):
        return self.to(float64)

    def long(self):
        return self.to(int64)

    def numel(self):
        return self.size

    def clone(self):
        return self.copy()

    def contiguous(self):
        return _array(np.ascontiguousarray(self))

    def new_tensor(self, data):
        return tensor(data, dtype=self.dtype)

    def new_zeros(self, shape):
        return zeros(shape, dtype=self.dtype)

    def new_full(self, shape, value):
        return full(shape, value, dtype=self.dtype)

    def add_(self, value, *, alpha=1):
        self += value if alpha == 1 else alpha * value
        return self

    def sub_(self, value):
        self -= value
        return self

    def mul_(self, value):
        self *= value
        return self

    def div_(self, value):
        self /= value
        return self

    def addmm_(self, left, right):
        self += left @ right
        return self

    def masked_fill_(self, mask, value):
        np.copyto(self, value, where=mask)
        return self

    def copy_(self, other):
        self[...] = other
        return self

    def fill_diagonal_(self, value):
        np.fill_diagonal(self, value)
        return self

    def diagonal(self):
        # Einsum returns a *writable view*: diagonal().add_ must update self.
        return _array(np.einsum("ii->i", np.asarray(self)))

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, *, dim=None, keepdim=None, **kw):
        ax = dim if dim is not None else axis
        kd = keepdim if keepdim is not None else keepdims
        res = np.ndarray.sum(self, axis=ax, dtype=dtype, out=out, keepdims=kd, **kw)
        return res if out is not None else _array(res)

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, *, dim=None, keepdim=None, **kw):
        ax = dim if dim is not None else axis
        kd = keepdim if keepdim is not None else keepdims
        res = np.ndarray.mean(self, axis=ax, dtype=dtype, out=out, keepdims=kd, **kw)
        return res if out is not None else _array(res)

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, dim=None, unbiased=None, keepdim=None, **kw):
        ax = dim if dim is not None else axis
        kd = keepdim if keepdim is not None else keepdims
        df = int(unbiased) if unbiased is not None else ddof
        res = np.ndarray.std(self, axis=ax, dtype=dtype, out=out, ddof=df, keepdims=kd, **kw)
        return res if out is not None else _array(res)

    def any(self, axis=None, out=None, keepdims=False, *, dim=None, keepdim=None, **kw):
        ax = dim if dim is not None else axis
        kd = keepdim if keepdim is not None else keepdims
        res = np.ndarray.any(self, axis=ax, out=out, keepdims=kd, **kw)
        return res if out is not None else _array(res)

    def all(self, axis=None, out=None, keepdims=False, *, dim=None, keepdim=None, **kw):
        ax = dim if dim is not None else axis
        kd = keepdim if keepdim is not None else keepdims
        res = np.ndarray.all(self, axis=ax, out=out, keepdims=kd, **kw)
        return res if out is not None else _array(res)

    def amin(self, dim=None, keepdim=False):
        return _array(self.numpy().min(axis=dim, keepdims=keepdim))

    def amax(self, dim=None, keepdim=False):
        return _array(self.numpy().max(axis=dim, keepdims=keepdim))

    def cumsum(self, dim):
        return _array(self.numpy().cumsum(axis=dim))

    def clamp(self, min=None, max=None):
        return _array(np.clip(self.numpy(), min, max))

    def clamp_min(self, bound):
        return np.maximum(self, bound)

    def abs(self):
        return np.abs(self)

    def sign(self):
        return np.sign(self)

    def isfinite(self):
        return np.isfinite(self)

    def square(self):
        return np.square(self)

    def pow(self, power):
        return np.power(self, power)

    def sqrt(self):
        return np.sqrt(self)

    def rsqrt(self):
        with np.errstate(divide="ignore"):
            return np.reciprocal(np.sqrt(self))

    def log(self):
        return np.log(self)

    def gather(self, dim, indices):
        return _array(np.take_along_axis(self.numpy(), np.asarray(indices), axis=dim))

    def scatter_(self, dim, indices, values):
        np.put_along_axis(self.numpy(), np.asarray(indices), np.asarray(values), axis=dim)
        return self

    def expand(self, *shape):
        if len(shape) < self.ndim:
            raise ValueError("Invalid expansion")
        pad = len(shape) - self.ndim
        sh = (1,) * pad + self.shape
        sizes = tuple(s if k == -1 else k for s, k in zip(sh, shape))
        return _array(np.broadcast_to(self.numpy(), sizes))

    def expand_as(self, other):
        return _array(np.broadcast_to(self.numpy(), other.shape))

    def flip(self, dim):
        return _array(np.flip(self.numpy(), axis=dim).copy())

    def select(self, dim, index):
        return _array(self.numpy().take(index, axis=dim))

    def unsqueeze(self, dim):
        return _array(np.expand_dims(self.numpy(), axis=dim))

    def transpose(self, dim0, dim1):
        return self.swapaxes(dim0, dim1)

    def sort(self, dim=-1):
        return SimpleNamespace(values=_array(np.sort(self.numpy(), axis=dim)))


def _factory(fn):
    def make(*args, device=None, **kwargs):
        return _array(fn(*args, **kwargs))
    return make


zeros, ones, full, empty = map(_factory, (np.zeros, np.ones, np.full, np.empty))
zeros_like, ones_like = _factory(np.zeros_like), _factory(np.ones_like)
empty_like, full_like = _factory(np.empty_like), _factory(np.full_like)
arange, eye = _factory(np.arange), _factory(np.eye)
as_tensor, tensor = _factory(np.asarray), _factory(np.array)
logspace = _factory(np.logspace)
diagonal, clamp, rsqrt = Tensor.diagonal, Tensor.clamp, Tensor.rsqrt
sign, log, log1p, exp, expm1 = np.sign, np.log, np.log1p, np.exp, np.expm1
sqrt, hypot, isfinite = np.sqrt, np.hypot, np.isfinite
minimum, maximum, bmm = np.minimum, np.maximum, np.matmul
sigmoid, erfinv = special.expit, special.erfinv


def linspace(start, stop, steps, dtype=float32, device=None):
    # An integer profile quadrature is evaluated from the nearer endpoint,
    # then truncated. Computing every point from `start` moves exact interior
    # integers down by one when the step is not representable in binary.
    if np.issubdtype(dtype, np.integer) and steps > 1:
        i = np.arange(steps)
        step = (stop - start) / (steps - 1)
        points = np.where(i < steps // 2, start + i * step, stop - (steps - 1 - i) * step)
        return _array(points.astype(dtype))
    return _array(np.linspace(start, stop, steps).astype(dtype, copy=False))


def where(cond, *args):
    out = np.where(cond, *args)
    return _array(out) if args else tuple(map(_array, out))


def argsort(x, dim=-1, stable=False):
    return _array(np.argsort(np.asarray(x), axis=dim, kind="stable" if stable else "quicksort"))


def argmax(x, dim):
    return _array(np.argmax(np.asarray(x), axis=dim))


def diff(x, dim, prepend):
    return _array(np.diff(np.asarray(x), axis=dim, prepend=np.asarray(prepend)))


def stack(seq, dim=0):
    return _array(np.stack(seq, axis=dim))


def cat(seq, dim=0):
    return _array(np.concatenate(seq, axis=dim))


def unique(x):
    return _array(np.unique(np.asarray(x)))


def bincount(x, minlength):
    return _array(np.bincount(np.asarray(x), minlength=minlength))


def diag(x):
    return _array(np.diag(np.asarray(x)))


def softmax(x, dim):
    return _array(special.softmax(np.asarray(x), axis=dim))


def logsumexp(x, dim, keepdim):
    return _array(special.logsumexp(np.asarray(x), axis=dim, keepdims=keepdim))


def _softplus(x):
    # The default PyTorch softplus uses its linear asymptote above 20.
    return where(x > 20, x, np.logaddexp(0, x))


nn = SimpleNamespace(functional=SimpleNamespace(softplus=_softplus))


def refine_deleted(gram, rhs, vectors, inv, diag_inv, ridge, coef):
    """Refine all diagonal-constrained ridge solutions in data coordinates.

    The jth column solves (G + ridge[j] I) w = h with equation j
    deleted and w[j] fixed at zero. The deleted right-hand side is
    arbitrary.  Form the true residual without this entry: tiny directional
    coefficients should not depend on cancellation of the unit diagonal
    in the eigenbasis.  One solve with the same factored operator corrects
    roundoff in the projected solution; it is not another model fit.
    """
    w = np.asarray(coef)
    r = np.asarray(rhs).copy()
    add_product(r, gram, w, alpha=-1.)
    r -= w * np.asarray(ridge)[None, :]
    np.fill_diagonal(r, 0.)
    v = np.asarray(vectors)
    y = gemm(v.T, r).numpy()
    y *= np.asarray(inv)
    x = np.einsum('ij,ji->j', v.T, y.T) / np.asarray(diag_inv)
    y -= np.asarray(inv) * v.T * x[None, :]
    add_product(w, v, y)
    np.fill_diagonal(w, 0.)
    return coef


def gcv_grid(s2, alphas, power, perp, n_obs):
    """All target residual energies are a single squared-shrinkage product."""
    a = np.asarray(alphas)[:, None]
    s = np.asarray(s2)[None, :]
    rss = np.square(a / (s + a)) @ np.asarray(power) + np.asarray(perp)
    df = (s / (s + a)).sum(axis=1)
    gap = np.maximum(1. - df / max(n_obs, 1.), 1.e-3)
    rss /= np.square(gap[:, None])
    rss[df >= n_obs - 1.e-3] = 1.e30
    return _array(rss)


def gcv_regulator_grid(s2, alphas, vecs, v2, vtb, n_obs):
    """All leave-one-regulator-out RSS values without a stack of T^2 arrays.

    Let Q = 1 / (s + a), H = s Q, and let B be the rotated targets.
    The residual column for regulator i has coordinates
      (H - 1) B_i - H V_i (w_i / p_i),
    where p_i = sum(Q V_i^2), w_i = sum(Q V_i B_i). Thus three
    contractions give its squared norm under the inverse spectrum metric.
    A single scan over the fixed regulator products serves the whole grid.
    """
    a = np.asarray(alphas)[:, None]
    s = np.asarray(s2)[None, :]
    v, vv, b = np.asarray(vecs).T, np.asarray(v2).T, np.asarray(vtb)
    q = 1. / (s + a + 1.e-12)
    p_ii = np.maximum(q @ vv, 1.e-12)
    q_ii = np.square(q) @ vv
    cross = v * b
    scale = (q @ cross) / p_ii
    sinv = np.divide(1., np.maximum(s, 1.e-30), out=np.zeros_like(s),
                     where=s > 1.e-10 * max(float(s[0,-1]), 1.e-30))
    h = s * q
    delta = h - 1.
    rss = (sinv * np.square(delta)) @ np.square(b)
    rss -= (2. * scale) * ((sinv * delta * h) @ cross)
    rss += np.square(scale) * ((sinv * np.square(h)) @ vv)
    df = (s.size - 1) - a * (q.sum(axis=1, keepdims=True) - q_ii/p_ii)
    gap = 1. - df / max(n_obs, 1.)
    rss /= np.maximum(gap, 1.e-3)**2
    rss[gap <= 1.e-4] = 1.e30
    return _array(rss)


def median(x, dim, keepdim):
    """Select both central order statistics instead of sorting the tails."""
    a = np.asarray(x)
    if a.ndim == 1 and a.size == 0:
        return _array(np.zeros((), dtype=a.dtype))
    return _array(np.median(a, axis=dim, keepdims=keepdim))


def masked_quantiles(values, selected, levels):
    """NumPy linear quantiles, grouped by equal observed row length.

    Pack each group in row order, dropping exactly the NaNs marking
    excluded pairs. Partition both order statistics together. There is
    no row sampling, padding as observed zeros, or clipping of the tail.
    """
    a = np.asarray(values)
    ids = np.flatnonzero(selected)
    out = np.empty((len(levels), len(ids)), dtype=float64)
    step = tile_rows(a.shape[1])
    for i in range(0, len(ids), step):
        x = a[ids[i:i+step]]
        mask = ~np.isnan(x)
        counts = mask.sum(axis=1)
        for n in np.unique(counts):
            take = np.flatnonzero(counts == n)
            if n:
                observed = x[take][mask[take]].reshape(-1, n)
                out[:, i + take] = np.quantile(observed, levels, axis=1,
                                                overwrite_input=True)
            else:
                out[:, i + take] = np.nan
    return out


def _normal_score_table(n):
    p = np.arange(2, 2*n + 1, dtype=float64) / (2.*(n+1.))
    return np.sqrt(2.) * special.erfinv(2.*np.clip(p, 1.e-6, 1.-1.e-6) - 1.)


def normal_scores(x):
    """Use one sort per column and tabulate the 2 n - 1 mid-rank scores."""
    n, g = x.shape
    table = _normal_score_table(n)
    out = np.empty((n, g), dtype=float64)
    positions = np.arange(n)
    width = tile_rows(n)
    for start in range(0, g, width):
        sl = slice(start, start + width)
        v = np.asarray(x[:, sl]).T
        order = np.argsort(v, axis=1)
        z = np.take_along_axis(v, order, axis=1)
        diff = z[:, 1:] != z[:, :-1]
        lo = np.zeros_like(order)
        lo[:, 1:] = np.where(diff, positions[1:], 0)
        np.maximum.accumulate(lo, axis=1, out=lo)
        hi = np.full_like(order, n-1)
        hi[:, :-1] = np.where(diff, positions[:-1], n-1)
        np.minimum.accumulate(hi[:, ::-1], axis=1, out=hi[:, ::-1])
        np.put_along_axis(out[:, sl].T, order, table[lo+hi], axis=1)
    return _array(out)


def spike_eigh(matrix, columns, extent):
    """Leading eigenpairs and median of the clipped, truncated spectrum.

    The spike threshold needs only two order statistics from the full
    spectrum. Work in ascending order and select them by Sturm bisection.
    If the measured dimension extends beyond the matrix, its additional
    eigenvalues are exactly zero and precede the nonnegative spectrum.
    """
    n = len(matrix)
    if columns >= n:
        values, vectors = linalg.eigh(matrix)
        return values, vectors, _spectral_median(values, extent)
    q, d, e, tau = _tridiagonal(matrix)
    lo, hi = n - extent//2 - 1, n - (extent-1)//2 - 1
    median = 0.
    if extent and hi >= 0:
        mid = la.eigh_tridiagonal(d, e, select='i', select_range=(max(lo,0),hi),
                                  check_finite=False, eigvals_only=True,
                                  lapack_driver='stebz')
        median = float(np.maximum(mid,0.).sum()) / (hi-lo+1)
    values, vectors = _rightmost(q, d, e, tau, columns)
    return _array(values), _array(vectors), median


def _spectral_median(values, extent):
    n = len(values)
    if not extent:
        return 0.
    return .5 * sum(max(0., float(values[n-1-i])) if i < n else 0.
                    for i in ((extent-1)//2, extent//2))


def _tridiagonal(matrix):
    a = np.asarray(matrix, dtype=float64)
    n = len(a)
    work, status = la.lapack.dsytrd_lwork(n, lower=True)
    if status:
        raise np.linalg.LinAlgError("invalid tridiagonal workspace")
    q, d, e, tau, status = la.lapack.dsytrd(a, lower=True, lwork=int(work))
    if status:
        raise np.linalg.LinAlgError("symmetric tridiagonalization failed")
    return q, d, e, tau


def _rightmost(q, d, e, tau, columns):
    n = len(d)
    if not columns:
        return np.empty(0), np.empty((n,0))
    values, vec = la.eigh_tridiagonal(d, e, select='i',
                                      select_range=(n-columns,n-1),
                                      check_finite=False, lapack_driver='stebz')
    # The lower SYTRD reflectors below row zero use QR's representation.
    # Apply those reflectors to just the retained columns, without forming Q.
    qc = q[1:, :-1]
    work = la.lapack.dormqr('L','N',qc,tau,vec[1:],-1)[1]
    vec[1:], _, status = la.lapack.dormqr('L','N',qc,tau,vec[1:],int(work[0]))
    if status:
        raise np.linalg.LinAlgError("orthogonal transform failed")
    return values, vec


def leading_eigh(matrix, columns):
    """Full spectrum and the requested leading eigenvectors in ascending order."""
    if columns >= len(matrix):
        return linalg.eigh(matrix)
    q, d, e, tau = _tridiagonal(matrix)
    values = la.eigh_tridiagonal(d, e, eigvals_only=True, check_finite=False,
                                 lapack_driver='sterf')
    _, vectors = _rightmost(q, d, e, tau, columns)
    return _array(values), _array(vectors)


def positive_factor(a):
    return linalg.cholesky(a)


def inverse_cholesky(a):
    return linalg.cholesky_ex(a)


def inverse_partial(factor, rtg, tf, shrink):
    return normalized_partial(factor, rtg, tf, shrink)


def normalized_partial(chol, rtg, tf, shrink):
    """All partial correlations from a single factored regulator block.

    For each non-regulator target q = shrink * r, b = A^{-1} q.
    The target's unexplained variance is 1 - q^T b. Regulator-regulator
    edges come directly from A^{-1}; never solve for those columns twice.
    The only full-size output is the T by G result. Scratch is row tiled.
    """
    fac = np.asarray(chol)
    t, g = rtg.shape
    tf = np.asarray(tf)
    theta, info = la.lapack.dpotri(fac, lower=True)
    if info:
        raise np.linalg.LinAlgError("singular Cholesky factor")
    d = np.maximum(theta.diagonal(), 1.e-12)
    out = np.empty((t, g), dtype=fac.dtype)
    keep = np.ones(g, dtype=np.bool_)
    keep[tf] = False
    cols = np.flatnonzero(keep)
    width = tile_rows(t)
    for j in range(0, len(cols), width):
        idx = cols[j:j+width]
        q = np.asarray(rtg, dtype=np.float64)[:, idx]
        q *= shrink
        b = la.cho_solve((fac, True), q, check_finite=False)
        unexplained = np.maximum(1. - np.einsum('ij,ij->j', q, b), 1.e-6)
        np.square(b, out=q)
        q += unexplained * d[:, None]
        np.sqrt(q, out=q)
        np.divide(b, q, out=b)
        out[:, idx] = b
    # dpotri wrote the lower triangle only. Reflect it while normalizing.
    for j in range(0, t, width):
        sl = slice(j, j+width)
        i = np.arange(j, min(j+width, t))
        block = np.where(np.arange(t)[:, None] >= i, theta[:, sl], theta[sl].T)
        out[:, tf[sl]] = -block / np.sqrt(d[:, None] * d[None, sl])
    out[np.arange(t), tf] = 0.
    return _array(out), _array(d)


def ridge_diagonal(r, lam):
    """Only the diagonal of the inverse is needed for directional scaling."""
    a = (1. - lam) * np.asarray(r)
    diag = np.einsum('ii->i', a)
    diag += lam
    diag += 1.e-10
    l = la.cholesky(a, lower=True, check_finite=False, overwrite_a=True)
    inv, status = la.lapack.dtrtri(l, lower=True, overwrite_c=True)
    if status:
        raise np.linalg.LinAlgError("singular Cholesky factor")
    return _array(np.maximum(np.einsum('ij,ij->j', inv, inv), 1.e-12))


def cholesky_solve(rhs, chol):
    return _array(la.cho_solve((np.asarray(chol), True), np.asarray(rhs), check_finite=False))


def cholesky_inverse(chol):
    return cholesky_solve(np.eye(len(chol), dtype=chol.dtype), chol)


class linalg:
    @staticmethod
    def cholesky(x):
        return _array(la.cholesky(np.asarray(x), lower=True, check_finite=False))

    @staticmethod
    def cholesky_ex(x):
        potrf = la.get_lapack_funcs("potrf", (np.asarray(x),))
        factor, info = potrf(np.asarray(x), lower=True)
        return _array(factor), _array(info)

    @staticmethod
    def vector_norm(x, dim=None, keepdim=False):
        return _array(np.linalg.norm(np.asarray(x), axis=dim, keepdims=keepdim))

    @staticmethod
    def solve(a, b):
        # A batch of vector right-hand sides needs an explicit singleton
        # column in NumPy 2, unlike an unbatched vector or a matrix RHS.
        aa, bb = np.asarray(a), np.asarray(b)
        if aa.ndim > 2 and bb.ndim == aa.ndim - 1:
            return _array(np.linalg.solve(aa, bb[..., None])[..., 0])
        return _array(la.solve(aa, bb, assume_a="gen", check_finite=False))

    @staticmethod
    def inv(x):
        return _array(la.inv(np.asarray(x), check_finite=False))

    @staticmethod
    def eigh(x):
        return tuple(map(_array, la.eigh(np.asarray(x), driver="evd", check_finite=False)))

    @staticmethod
    def eigvalsh(x):
        return _array(la.eigvalsh(np.asarray(x), driver="evd", check_finite=False))

    @staticmethod
    def qr(x, mode):
        return tuple(map(_array, la.qr(np.asarray(x), mode="economic" if mode == "reduced" else mode, check_finite=False)))

    @staticmethod
    def svd(x, full_matrices):
        return tuple(map(_array, la.svd(np.asarray(x), full_matrices=full_matrices, check_finite=False)))


def _exposure_support(n, g, source, maximum):
    """Run-length encode each sorted row, retaining *all* values and weights.

    In particular a zero's transformed mass is identically zero, so a whole
    zero run needs no exponential. Keep every row (including empty rows) in the
    loss. For continuous data the representation need not shrink: tile the
    reduction so scratch memory does not scale with all rows times all genes.
    """
    chunks = []
    size = tile_rows(g)
    for first in range(0, n, size):
        # Do not normalize in-place in a possibly shared view of the input.
        block = np.abs(np.asarray(source(first, min(n, first + size)), dtype=float64))
        block /= maximum
        np.minimum(block, 1.0, out=block)
        block.sort(axis=1)
        changed = np.ones(block.shape, dtype=np.bool_)
        changed[:, 1:] = block[:, 1:] != block[:, :-1]
        starts = np.flatnonzero(changed)
        widths = np.diff(starts, append=block.size)
        values = block.ravel()[starts]
        use = values != 0
        count = np.bincount(starts[use] // g, minlength=len(block))
        offsets = np.cumsum(count) - count
        live = count != 0
        chunks.append((slice(first, first + len(block)), live, offsets[live],
                       values[use], widths[use].astype(np.int32)))
    return chunks


def exposure_masses(n, g, source, maximum, c_max):
    """Precompute a positive series for all masses in the bounded link search.

    Let u in [0,1].  The numerator sum(expm1(c*u)) / c is a power
    series with coefficients sum(u**k) / k! for k >= 1.  All moments are
    bounded by the first.  Discard a tail only when its geometric upper
    bound at the largest allowed c is below one ulp of the first term.
    No exposure candidates or nonzero rows are discarded.
    """
    k = 1
    term = 1.
    eps = np.finfo(float64).eps
    while term * (c_max / (k+1)) > eps * (1. - c_max / (k+2)):
        k += 1
        term *= c_max / k
    blocks = _exposure_support(n, g, source, maximum)
    # Retain whichever sufficient representation needs less persistent memory.
    if sum(v.nbytes + w.nbytes for _, _, _, v, w in blocks) <= n*k*float64.itemsize:
        def direct(c):
            out = np.zeros(n, dtype=float64)
            for sl, live, offsets, values, weights in blocks:
                if len(offsets):
                    y = np.expm1(c*values)/np.expm1(c) if c else values
                    out[sl][live] = np.add.reduceat(y*weights, offsets)
            return _array(out)
        return direct
    sums = np.zeros((k, n), dtype=float64)
    for sl, live, offsets, values, weights in blocks:
        if len(offsets):
            power = values * weights
            rows = sl.start + np.flatnonzero(live)
            for a in sums:
                a[rows] = np.add.reduceat(power, offsets)
                power *= values
    order = np.arange(1, k+1, dtype=float64)

    def masses(c):
        if c == 0.:
            return _array(sums[0])
        weights = np.cumprod(c / order) / np.expm1(c)
        return _array(np.einsum('i,ij->j', weights, sums))
    return masses


def parallel_columns(fn, panels):
    """Visit disjoint column intervals, returning results in input order.

    These kernels use ufuncs and reductions but never invoke threaded BLAS.
    Respect the same CPU affinity and thread limits as the rest of the fit.
    """
    from concurrent.futures import ThreadPoolExecutor
    import os
    cpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    workers = min(cpu, len(panels))
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        limit = os.environ.get(k, '')
        if limit.isdecimal() and int(limit) > 0:
            workers = min(workers, int(limit))
    if workers <= 1:
        return list(map(fn, panels))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, panels))


def regulator_moments(is_gram, matrix, active, tf):
    """Compute regulator blocks without materializing a second factor.

    Masking columns of Z commute with selecting regulator rows of Z'Z.
    The primal input already contains its own diagonal, so read it directly.
    """
    x = np.asarray(matrix)
    idx, mask = np.asarray(tf), np.asarray(active)
    if is_gram:
        tg = np.asarray(x[idx], dtype=float64)
        tt = tg[:, idx]
        tg[:, ~mask] = 0.
        d = x.diagonal().astype(float64, copy=True)
    else:
        u = x[:, idx].astype(float64, copy=False)
        u[:, ~mask[idx]] = 0.
        tg = gemm(u.T, x)
        tg[:, ~mask] = 0.
        tt = tg[:, idx]
        d = np.einsum('ij,ij->j', x, x, dtype=float64)
    d[~mask] = 0.
    return _array(.5*(tt+tt.T)), _array(tg), _array(np.maximum(d, 1.e-12))


def even_traces(x):
    """Sum of squared and fourth eigenvalues for a real symmetric matrix."""
    a = np.asarray(x)
    a2 = gemm(a, a)
    return np.einsum('ij,ij->', a, a), np.einsum('ij,ij->', a2, a2)


def normalize_rms(data, mask, *, inplace):
    """RMS over valid entries, leaving invalid positions exactly zero."""
    x, keep = np.asarray(data), np.asarray(mask)
    if not inplace:
        x = x.copy()
    x[~keep] = 0.
    ss = np.einsum('ij,ij->', x, x, dtype=float64)
    scale = np.sqrt(ss / max(np.count_nonzero(keep), 1))
    x /= max(scale, 1.e-12)
    return _array(x)


def gram_update(out, rows):
    """Upper triangle of out += rows.T @ rows, without a square temporary."""
    x, c = np.asarray(rows), np.asarray(out)
    # Transposed C-order storage exposes precisely the Fortran lower triangle.
    a = la.blas.dsyrk(1., x.T, beta=1., c=c.T, lower=True, overwrite_c=True)
    if not np.shares_memory(a, c):
        c[:] = a.T


def gram_full(out):
    """Finish the symmetric update without allocating triangle index arrays."""
    a = np.asarray(out)
    for i in range(1, len(a)):
        a[i, :i] = a[:i, i]
    return out


def incidence_factors(log_l, mask, columns):
    """Column likelihoods for the Jeffreys update, plus the zero log null."""
    u = np.asarray(log_l)
    idx = np.asarray(columns)
    a = np.empty((len(idx), len(u) + 1), dtype=float64)
    step = tile_rows(a.shape[1])
    for j in range(0, len(a), step):
        part = a[j:j+step]
        k = idx[j:j+step]
        part[:, :-1] = u[:, k].T
        part[:, -1] = 0.
        part -= part.max(axis=1, keepdims=True)
        np.exp(part, out=part)
        np.copyto(part[:, :-1], 0., where=~np.asarray(mask)[:, k].T)
    return _array(a.T)


def tile_rows(g):
    # Bound each live double-precision cell-by-gene tile to 2 MiB (one
    # large host page), or a single row if the input is wider than that.
    return max(1, (2 * 1024 * 1024) // (max(g, 1) * float64.itemsize))


def stratum_sum(out, labels, indptr, indices, values):
    """O(nnz) sparse histogram by stratum; no row permutation of all data."""
    from scipy.sparse import csr_matrix
    values, rows = np.asarray(values), np.asarray(labels)
    n, g = len(rows), out.shape[1]
    src = csr_matrix((values, indices, indptr), shape=(n, g), copy=False)
    order = np.argsort(rows, kind='stable')
    bins = rows[order]
    for start in range(0, n, tile_rows(g)):
        sl = slice(start, start + tile_rows(g))
        x = src[order[sl]]
        b = bins[sl]
        ids = np.r_[0, 1+np.flatnonzero(b[1:] != b[:-1])]
        edges = x.indptr[np.r_[ids, len(b)]]
        for i, l, r in zip(ids, edges, edges[1:]):
            out[b[i]] += np.bincount(x.indices[l:r], weights=x.data[l:r], minlength=g)


def cache_nonzeros(view):
    """Retain a dense input's exact nonzeros only when the copy is compact.

    A copy costs one native value and one column offset per nonzero plus
    a row pointer table. Limit that storage to the lesser of the input and
    one already-budgeted covariance. Backed inputs remain streamed.
    """
    x = view.base
    if not isinstance(x, np.ndarray) or isinstance(x, np.memmap):
        return
    n, g = view.shape
    if n < g or g == 0:
        return
    width = np.min_scalar_type(g - 1)
    size = x.dtype.itemsize + width.itemsize
    budget = min(n * g * x.dtype.itemsize, g * g * float64.itemsize)
    ptr = np.empty(n + 1, dtype=np.int64)
    ptr[0] = 0
    step = tile_rows(g)
    for i in range(0, n, step):
        a = view.slice_dense(i, min(n, i + step))
        ptr[i+1:i+len(a)+1] = ptr[i] + np.cumsum(np.count_nonzero(a, axis=1))
        if int(ptr[i+len(a)]) * size + ptr.nbytes >= budget:
            return
    cols = np.empty(int(ptr[n]), dtype=width)
    values = np.empty(len(cols), dtype=x.dtype)
    for i in range(0, n, step):
        a = view.slice_dense(i, min(n, i + step))
        use = np.flatnonzero(a)
        interval = slice(ptr[i], ptr[i+len(a)])
        cols[interval] = use % g
        values[interval] = a.ravel()[use]
    view._csr_indptr, view._csr_indices, view._csr_data = ptr, cols, values


class CSRBlocks:
    """Row-contiguous blocks of a CSR matrix with a zero-preserving link.

    Implicit zeros contribute exactly zero to the first, absolute and
    second moments. Iteration visits all stored values, including explicit
    zeros, without keeping a transpose or a second copy of the support.
    """
    def __init__(self, shape, indptr, indices, values, link):
        self.n, self.g = shape
        self.indptr, self.indices, self.values = indptr, indices, values
        self.link = link

    def blocks(self, row_limit=None):
        first = 0
        limit = tile_rows(1)
        while first < self.n:
            start = int(self.indptr[first])
            stop = np.searchsorted(self.indptr, start + limit, side="right") - 1
            if row_limit is not None:
                stop = min(stop, first + row_limit)
            stop = max(first + 1, stop)
            nnz = slice(start, int(self.indptr[stop]))
            block = _array(np.asarray(self.values[nnz], dtype=float64))
            yield (slice(first, stop), self.indptr[first:stop+1] - start,
                   self.indices[nnz], np.asarray(self.link(block)))
            first = stop

    def moments(self, divisor):
        s1, sa, s2 = np.zeros((3, self.g), dtype=float64)
        for rows, ptr, cols, values in self.blocks():
            rates = values / np.repeat(np.asarray(divisor[rows]), np.diff(ptr))
            s1 += np.bincount(cols, weights=rates, minlength=self.g)
            sa += np.bincount(cols, weights=np.abs(rates), minlength=self.g)
            s2 += np.bincount(cols, weights=rates * rates, minlength=self.g)
        return _array(s1), _array(sa), _array(s2)

    def abs_mv(self, weights):
        out = np.zeros(self.n, dtype=float64)
        w = np.asarray(weights)
        for rows, ptr, cols, values in self.blocks():
            nz = ptr[:-1] != ptr[1:]
            if np.any(nz):
                data = np.abs(values) * w[cols]
                out[rows][nz] = np.add.reduceat(data, ptr[:-1][nz])
        return _array(out)


class SparseRows:
    """A CSR tile for zero-preserving maps and dense left projections.

    Share a single index stream across all features of the current tile.
    There is no implicit dense conversion. The estimation code asks for
    exactly the same linear moments for sparse and dense inputs.
    """
    device = CPU
    __array_ufunc__ = None

    def __init__(self, ptr, cols, values, g, index=None):
        self.ptr = ptr
        self.cols = cols
        self.values = _array(values)
        self.shape = len(ptr) - 1, g
        if index is None:
            rows = np.repeat(np.arange(len(ptr)-1), np.diff(ptr))
            index = rows, rows * g + cols
        self.index = index

    def with_values(self, values):
        return SparseRows(self.ptr, self.cols, values, self.shape[1], self.index)

    def square(self):
        return self.with_values(self.values.square())

    def dense(self):
        out = np.empty(self.shape, dtype=self.values.dtype)
        out.fill(0)
        out.ravel()[self.index[1]] = self.values
        return _array(out)

    def __sub__(self, prediction):
        # Input CSR is canonical. All transformed views share the same
        # locations, so a residual needs only one dense allocation and
        # one indexed addition, not a second zero-filled dense panel.
        p = np.asarray(prediction)
        out = np.empty(self.shape, dtype=np.result_type(p, self.values))
        np.negative(p, out=out)
        out.ravel()[self.index[1]] += self.values
        return _array(out)

    def _matrix(self):
        from scipy.sparse import csr_matrix
        return csr_matrix((np.asarray(self.values), self.cols, self.ptr),
                          shape=self.shape, copy=False)

    def __getitem__(self, rows):
        x = self._matrix()[np.asarray(rows)]
        return SparseRows(x.indptr, x.indices, x.data, x.shape[1])

    def __rmatmul__(self, left):
        return _array((self._matrix().T @ np.asarray(left).T).T)

    def __truediv__(self, divisor):
        # The divisor is a column of row depths.
        return self.with_values(self.values / np.asarray(divisor)[self.index[0], 0])

    def __mul__(self, other):
        a = np.asarray(other)
        if a.ndim == 0 or a.size == 1:
            weights = a.item()
        elif a.ndim == 1 and a.shape[0] == self.shape[1]:
            weights = a[self.cols]
        elif a.ndim == 2 and a.shape == (1, self.shape[1]):
            weights = a[0, self.cols]
        elif a.ndim == 2 and a.shape == (self.shape[0], 1):
            weights = a[self.index[0], 0]
        elif a.ndim == 2 and a.shape == self.shape:
            weights = a[self.index[0], self.cols]
        else:
            raise ValueError(f"Cannot broadcast shape {a.shape} against SparseRows {self.shape}")
        return self.with_values(self.values * weights)

    __rmul__ = __mul__

    def __ne__(self, value):
        if value != 0:
            return NotImplemented
        return self.with_values(self.values != 0)

    def to(self, dtype):
        return self.with_values(self.values.to(dtype))

    def abs(self):
        return self.with_values(self.values.abs())

    def sum(self, dim, dtype):
        if dim != 0:
            raise ValueError("Sparse projection requires a column reduction")
        return _array(np.bincount(self.cols, weights=self.values,
                                  minlength=self.shape[1]).astype(dtype, copy=False))


def signed_sqrt(x):
    if isinstance(x, SparseRows):
        return x.with_values(signed_sqrt(x.values))
    y = np.abs(x)
    np.sqrt(y, out=y)
    return np.copysign(y, x, out=y)


def signed_log1p(x, scale):
    if isinstance(x, SparseRows):
        return x.with_values(signed_log1p(x.values, scale))
    y = np.abs(x)
    y *= scale
    np.log1p(y, out=y)
    return np.copysign(y, x, out=y)


def add_product(dst, left, right, alpha=1.):
    """C-contiguous FP64 matrix accumulation, with no square scratch."""
    out = np.asarray(dst)
    x, y = np.asarray(left), np.asarray(right)
    if not x.size or not y.size:
        return
    tx, ty = x.flags.f_contiguous, y.flags.f_contiguous
    u, v = y if ty else y.T, x if tx else x.T
    got = la.blas.dgemm(alpha, u, v, beta=1., c=out.T,
                          trans_a=ty, trans_b=tx, overwrite_c=True)
    if not np.shares_memory(out, got):
        out[:] = got.T


class ResidualPanels:
    """Reusable buffers for R_j = X_j - B (B.T X_j), by batch.

    All sources share row positions. Pack one dense output per channel;
    a sparse tile writes only stored entries into the cleared destination.
    The next call reuses these buffers; consumers accumulate before it.
    """
    def __init__(self, blocks, n, g, rows, detection):
        self.blocks = [(np.asarray(group), np.asarray(b), list(map(np.asarray, v)))
                       for group, b, v in blocks]
        self.common = len(blocks) == 1 and len(blocks[0][0]) == n
        self.work = np.empty((4, min(n, rows), g), dtype=float64)
        self.detection = detection

    def project(self, start, sources):
        m, g = sources[0].shape
        work = self.work[:, :m]
        for a, x in zip(work, sources):
            if isinstance(x, SparseRows):
                a.fill(0.)
                a.ravel()[x.index[1]] = x.values
            else:
                a[:] = x
        for index, basis, moments in self.blocks:
            if self.common:
                b = basis[start:start+m]
                for a, v in zip(work, moments):
                    add_product(a, b, v, alpha=-1.)
            else:
                lo, hi = np.searchsorted(index, (start, start+m))
                if lo == hi:
                    continue
                idx = index[lo:hi] - start
                b = basis[lo:hi]
                for a, v in zip(work, moments):
                    a[idx] -= gemm(b, v)
        work[3] *= self.detection
        return tuple(map(_array, work))


class LogGram:
    """Share the IRLS log-rate product across both subspace fits.

    For each depth block B and log rates Y, the residual is (I-B B')Y.
    The correction to a Gram is -A'(2 I-B'B)A with A=B'Y, valid even
    when the last basis vector is downweighted. The Hermite projection
    acts on that residual with the same identity. Form the original Gram
    with centered columns to avoid losing small variances to cancellation.
    """
    def __init__(self, n, g, blocks):
        self.n, self.g, self.blocks = n, g, blocks
        self.gram = None

    def standardize(self, mu, inv_std):
        self.mu, self.inv = np.asarray(mu), np.asarray(inv_std)
        self.gram = np.zeros((self.g, self.g), dtype=float64)
        # Pack just one channel, independently of transform width.
        height = min(self.n, 32 * tile_rows(self.g))
        panel = np.empty((height, self.g), dtype=float64)
        size = 0
        for _, x in self.blocks():
            while len(x):
                k = min(len(x), height - size)
                panel[size:size+k] = np.asarray(x[:k]) - self.mu
                x = x[k:]
                size += k
                if size == height:
                    gram_update(self.gram, panel)
                    size = 0
        if size:
            gram_update(self.gram, panel[:size])
        gram_full(self.gram)

    def cross(self, left, right):
        u, v = np.asarray(left), np.asarray(right)
        return _array(self.gram[np.ix_(u, v)] * self.inv[u, None] * self.inv[None, v])

    def apply_gram(self, columns, vectors, output=None):
        i = np.asarray(columns)
        v = np.zeros((self.g, vectors.shape[1]))
        v[i] = np.asarray(vectors) * self.inv[i, None]
        if output is not None:
            for rows, x in self.blocks():
                output[rows] = gemm(np.asarray(x) - self.mu, v)
        return _array((gemm(self.gram, v))[i] * self.inv[i, None])

    def _remove(self, basis, coefficients):
        k = 2.0 * np.eye(basis.shape[1]) - basis.T @ basis
        weighted = k @ coefficients
        # Restrict each update to a block of output rows.
        step = tile_rows(self.g)
        for j in range(0, self.g, step):
            self.gram[j:j+step] -= gemm(coefficients[:,j:j+step].T, weighted)

    def residualize(self, blocks, hermite):
        self.rem = np.zeros(self.n)
        self.back = np.zeros(self.g)
        for rows, basis, moments in blocks:
            b = np.asarray(basis)
            sums = b.sum(axis=0)
            self._remove(b, np.asarray(moments[1]) - sums[:, None] * self.mu)
            self.rem[np.asarray(rows)] = 1.0 - np.einsum('ij,j->i', b, sums)
        if hermite is not None:
            self._remove(np.asarray(hermite[0]), np.asarray(hermite[3]))

    def adjust(self, i, x):
        # Retain the intercept residual even if the design is rank deficient.
        self.back += np.einsum('i,ij->j', self.rem[i:i+len(x)], np.asarray(x))

    def flush(self):
        # R_c = R - rem mu'.  Expand R'R about R_c'R_c.
        t = self.back - 0.5 * np.dot(self.rem, self.rem) * self.mu
        step = tile_rows(self.g)
        for j in range(0, self.g, step):
            self.gram[j:j+step] += (t[j:j+step,None] * self.mu +
                                    self.mu[j:j+step,None] * t)
        a, self.gram = self.gram, None
        return _array(a)


class CenteredLogRates:
    """Implicit Z = (log_rates - mean) / norm, without filling CSR zeros.

    Products with Z and Z.T are a sparse matrix multiply plus an outer
    product. The same centering term accounts for every implicit zero, so
    the two products are adjoints even on empty rows and constant columns.
    """
    def __init__(self, blocks, divisor):
        self.source = blocks
        self.divisor = np.asarray(divisor)
        self.g = blocks.g

    def _rates(self):
        for rows, ptr, cols, values in self.source.blocks():
            rates = values / np.repeat(self.divisor[rows], np.diff(ptr))
            yield rows, ptr, cols, signed_log1p(rates, self.g)

    def moments(self):
        s1, s2 = np.zeros((2, self.g), dtype=float64)
        for _, _, cols, y in self._rates():
            s1 += np.bincount(cols, weights=y, minlength=self.g)
            s2 += np.bincount(cols, weights=y*y, minlength=self.g)
        return _array(s1), _array(s2)

    def _matrix(self, width):
        from scipy.sparse import csr_matrix
        row_limit = tile_rows(width)
        for rows, ptr, cols, y in self._rates():
            # Preserve the original sparse row order; cap dense right-hand
            # scratch even when there are long runs of all-zero cells.
            for i in range(0, len(ptr)-1, row_limit):
                j = min(len(ptr)-1, i+row_limit)
                sl = slice(ptr[i], ptr[j])
                yield (slice(rows.start+i, rows.start+j),
                       csr_matrix((y[sl], cols[sl], ptr[i:j+1]-ptr[i]), shape=(j-i, self.g)))

    def standardize(self, mu, inv_std):
        self.mu = np.asarray(mu)
        self.inv = np.asarray(inv_std)

    def cross(self, left, right):
        """Z[:, left].T @ Z[:, right], returning only that block.

        Expanding one cache-sized block enables one dense product, rather
        than repeated sparse scatters into the (typically wide) result.
        """
        acc = np.zeros((len(left), len(right)), dtype=float64)
        for _, x in self._matrix(self.g):
            z = x.toarray()
            z -= self.mu
            z *= self.inv
            acc += gemm(z[:, left].T, z[:, right])
        return _array(acc)

    def apply_gram(self, columns, vectors, output=None):
        """Z_c.T @ (Z_c @ vectors); optionally retain the inner product."""
        k = vectors.shape[1]
        v = np.zeros((self.g, k), dtype=float64)
        v[columns] = np.asarray(vectors) * self.inv[columns, None]
        shift = np.einsum('i,ij->j', self.mu, v)
        acc = np.zeros_like(v)
        offset = np.zeros(k, dtype=float64)
        for rows, x in self._matrix(k):
            y = x @ v
            y -= shift
            acc += x.T @ y
            offset += y.sum(axis=0)
            if output is not None:
                output[rows] = y
        result = acc[columns] - self.mu[columns, None] * offset
        return _array(result * self.inv[columns, None])


def bulk_moments(z, vals, vecs, n_top, tf):
    """Accumulate polynomial terms only on modes outside the exact block.

    Put Y = U_tail.T @ Z. Then C_tail = Y.T @ Y and
    C_tail**2 = Y.T @ diag(lambda_tail) @ Y. Subtracting the spikes
    only after evaluating a quadratic at their eigenvalues can lose
    many significant figures, even for a well-conditioned bulk.
    """
    n_tail = len(vals) - n_top
    y = gemm(vecs[:, :n_tail].T, z)
    e = np.asarray(vals[:n_tail])
    yt = y[:, np.asarray(tf)].T
    diag = np.einsum('ij,ij->j', y, y)
    diag2 = np.einsum('i,ij,ij->j', e, y, y)
    return tuple(map(_array, (diag, diag2, gemm(yt, y), gemm(yt * e, y))))


class WeightedGram:
    """Assemble V.T @ diag(w) @ V for many right-hand sides at once.

    The columns below contain v_i * v_j for i >= j. The data matrix V
    stays fixed throughout robust regression, so computing them once and
    applying one GEMM per reweighting avoids the batch of N x rank tiles.
    If the packed design would exceed a panel, recompute it by panel.
    """
    def __init__(self, v):
        self.vt = np.ascontiguousarray(v.T)
        k, n = self.vt.shape
        self.i, self.j = np.tril_indices(k)
        self.width = len(self.i)
        # The transient packed design and its product use separate
        # 64 MiB work panels. Keep a cached design across iterations
        # whenever that entire allocation would fit in their joint budget.
        self.rows = max(1, (2 * (64 << 20)) // (v.itemsize * self.width))
        self.cached = self._basis(self.vt) if n <= self.rows else None

    def _basis(self, vt):
        k, n = vt.shape
        a = np.empty((self.width, n), dtype=vt.dtype)
        for r in range(k):
            start = r * (r + 1) // 2
            np.multiply(vt[:r+1], vt[r], out=a[start:start+r+1])
        return a

    def __call__(self, weights, response, ridge):
        w = np.ascontiguousarray(weights)
        vt, i, j = self.vt, self.i, self.j
        k, n = vt.shape
        if self.cached is not None:
            packed = gemm(self.cached, w.T)
        else:
            packed = np.zeros((self.width, len(w)), dtype=vt.dtype)
            for r in range(0, n, self.rows):
                sl = slice(r, r+self.rows)
                packed += gemm(self._basis(vt[:, sl]), w[:, sl].T)
        a = np.empty((len(w), k, k), dtype=vt.dtype)
        a[:, i, j] = packed.T
        a[:, j, i] = packed.T
        d = np.arange(k)
        a[:, d, d] += np.diag(np.asarray(ridge))
        b = gemm(w * np.asarray(response), vt.T)
        return _array(a), _array(b)


def small_angle_integral(p, z):
    """Sum (p)_k z^k / (k! (k+2)) for (p+1)z <= 1.

    For k>=1, (p+k)z <= max((p+1)z) + (k-1)max(z).  This bounds
    the next/current term ratio by a decreasing scalar, for all p>=1.
    Horner evaluation needs no data-sized stopping comparison each step.
    """
    x, y = np.asarray(p), np.asarray(z)
    q = float(np.max((x+1.) * y))
    r = float(np.max(y))
    term = q / 3.
    k = 1
    while True:
        ratio = max(r, (q + (k-1)*r)/(k+1))
        term *= ratio
        if term <= np.finfo(y.dtype).eps * (1. - ratio) / 2.:
            break
        k += 1
    out = np.full_like(y, 1./(k+2))
    tmp = np.empty_like(y)
    for i in range(k, 0, -1):
        np.add(x, i-1, out=tmp)
        tmp *= 1./i
        tmp *= y
        out *= tmp
        out += 1./(i+1)
    return _array(out)


def profile_likelihood(log_x, log_zero, profile, active, grid):
    """Unclosed Box-Cox log likelihood, columns independent at fixed powers.

    Work on contiguous rows. Each worker uses one cache-local array reused
    for all powers; sums are centered explicitly, not by subtracting moments.
    No interpolation of the power grid or exclusion of observed entries.
    """
    x, z, values = map(np.asarray, (log_x, log_zero, profile))
    n, g = x.shape
    ll = np.zeros((len(grid), g), dtype=float64)
    powers = np.asarray(grid)
    # Reserve the same 2 MiB of temporary storage per worker as in a
    # measurement tile. Keep the three active arrays within that working set.
    width = max(1, tile_rows(n) // 3)
    cols = np.flatnonzero(active)
    panels = [cols[j:j+width] for j in range(0, len(cols), width)]

    def one_panel(idx):
        a = x[:, idx].T
        b = z[:, idx].T
        s = values[:, idx].T
        np.sign(s, out=s)
        work = np.empty_like(a, order='C')
        mean = a.mean(axis=1)
        for i, lam in enumerate(powers):
            if abs(lam) < 1.e-6:
                np.subtract(a, b, out=work)
            else:
                np.multiply(a, lam, out=work)
                np.clip(work, -65., 65., out=work)
                np.exp(work, out=work)
                work -= np.exp(np.clip(lam*b, -65., 65.))
                work /= lam
            work *= s
            work -= work.mean(axis=1, keepdims=True)
            np.square(work, out=work)
            var = np.maximum(work.mean(axis=1), 1.e-24)
            ll[i, idx] = -0.5*n*np.log(var) + n*(lam-1.)*mean

    parallel_columns(one_panel, panels)
    return _array(ll)
