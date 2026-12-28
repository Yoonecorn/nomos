"""Directed support constraints must condition one target without changing another."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from nomos import Nomos


def test_restricted_covariance_solves():
    from nomos._response import _project_columns

    rng = np.random.default_rng(71)
    n, t, g = 135, 23, 49
    tf = rng.permutation(g)[:t]
    z = rng.normal(size=(n, g))
    z /= np.linalg.norm(z, axis=0)
    gram, cov = z[:, tf].T @ z[:, tf], z[:, tf].T @ z
    initial = rng.normal(size=(t, g))
    initial[np.arange(t), tf] = 0
    w, beta = initial.copy(), initial.copy()
    allowed = rng.random((t, g)) > rng.random(g)
    allowed[:, :4] = True
    allowed[:, 4] = False
    allowed[:, 5:8] = allowed[:, 5:6]
    allowed[:, 8] = False
    allowed[8, 8] = True
    _project_columns(w, beta, tf, allowed, gram, cov)
    structural = np.ones_like(allowed)
    structural[np.arange(t), tf] = False
    support = structural & allowed
    changed = (structural & ~allowed).any(axis=0)
    np.testing.assert_array_equal(w[:, ~changed], initial[:, ~changed])
    np.testing.assert_array_equal(beta[:, ~changed], initial[:, ~changed])
    np.testing.assert_allclose((gram @ (w - initial))[support], 0., atol=1e-12)
    assert not w[~support].any() and not beta[~support].any()
    for j in np.flatnonzero(changed):
        s = np.flatnonzero(support[:, j])
        cols = z[:, np.r_[tf[s], j]]
        inv = np.linalg.inv(cols.T @ cols)
        expected = -inv[:-1, -1] / np.sqrt(inv.diagonal()[:-1] * inv[-1, -1])
        np.testing.assert_allclose(beta[s, j], expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("prior_kind", [None, "signed", "unsigned"])
def test_only_conditioned_targets_change(prior_kind):
    rng = np.random.default_rng(1041)
    n, t, g = 800, 12, 65
    z = rng.normal(size=(n, 4))
    rates = np.exp(z @ rng.normal(size=(4, g)) / 3.)
    x = csr_matrix(rng.poisson(rates).astype(np.float64))
    support = np.ones((t, g), dtype=bool)
    support[:5, 6] = False
    support[:8, t + 3] = False
    support[:, t + 6] = False
    unchanged = support.all(0)
    prior = None
    if prior_kind:
        prior = rng.normal(size=support.shape)
        if prior_kind == "unsigned":
            prior = np.abs(prior)

    def fit(allowed):
        model = Nomos(device="cpu")
        net = model.fit(x, tf_names=list(range(t)), prior=prior, prior_mask=allowed,
                        groupby=np.arange(n) % 2, compute_fdr=False)
        return [net.weights, model._beta_std_, *net.state_weights]

    free, restricted = fit(None), fit(support)
    assert np.max(np.abs(restricted[0] - free[0])) > 0.
    for before, after in zip(free, restricted):
        assert not after[~support].any()
        np.testing.assert_array_equal(after[:, unchanged], before[:, unchanged])


def test_intervention_design_is_fixed_across_target_masks():
    rng = np.random.default_rng(201)
    n, t, g = 500, 6, 36
    labels = np.repeat(["control", "G0", "G1"], [n, 160, 160])
    x = rng.normal(size=(len(labels), g)) * .5
    for name, effects in [("G0", [(0, 3.), (1, 1.4), (5, 4.), (6, 3.5)]),
                          ("G1", [(1, 3.), (0, 1.1), (7, 5.), (6, -1.)])]:
        for j, effect in effects:
            x[labels == name, j] += effect
    names = [f"G{i}" for i in range(g)]
    support = np.ones((t, g), dtype=bool)
    support[0, [1, 5]] = False
    support[:, 20] = False
    extended = support.copy()
    extended[1, 12:15] = False

    def fit(allowed):
        model = Nomos(device="cpu", seed=42)
        net = model.fit(x, tf_names=names[:t], gene_names=names,
                        perturbation_key=labels, control_label="control",
                        prior_mask=allowed, compute_fdr=False)
        return net.weights, model._beta_std_

    base, first, second = fit(None), fit(support), fit(extended)
    assert abs(base[1][0, 1]) > 0. and abs(base[1][1, 0]) > 0.
    for free, a, b in zip(base, first, second):
        assert not a[~support].any() and not b[~extended].any()
        np.testing.assert_array_equal(a[:, support.all(0)], free[:, support.all(0)])
        same = (support == extended).all(0)
        np.testing.assert_array_equal(a[:, same], b[:, same])


def test_single_regulator_retains_relative_prior_strength():
    rng = np.random.default_rng(131)
    x = rng.normal(size=(500, 20))
    x[:, 1:3] += x[:, :1]
    prior = np.ones((1, 20))
    prior[0, 1] = 6.
    fit = lambda p: Nomos(device="cpu").fit(x, tf_names=[0], prior=p, compute_fdr=False).weights[0]
    free = fit(None)
    weighted = fit(prior)
    assert abs(free[1]) > 0 and abs(free[2]) > 0
    assert weighted[1] / free[1] > weighted[2] / free[2]
