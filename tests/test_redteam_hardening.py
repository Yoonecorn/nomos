"""Regression tests for NOMOS v2.13.1 public API, container-quota, and export hardening."""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import nomos
from nomos import Nomos, _numpy, _tf_catalogs


def _make_panel(n: int = 160, g: int = 24, seed: int = 2131):
    rng = np.random.default_rng(seed)
    X = rng.poisson(2.5, size=(n, g)).astype(np.float64)
    X[:, 6] += rng.poisson(3.0 * X[:, 0])
    X[:, 7] += rng.poisson(2.5 * X[:, 1])
    genes = [f"G{i}" for i in range(g)]
    return X, genes


def test_to_anndata_no_sparse_qvalue_zero_footgun_and_persists_states():
    ad = pytest.importorskip("anndata")
    X, genes = _make_panel(n=180, g=24, seed=101)
    obs = pd.DataFrame({"state": ["A"] * 90 + ["B"] * 90})
    adata = ad.AnnData(X=sp.csr_matrix(X.astype(np.float32)), obs=obs, var=pd.DataFrame(index=genes))
    model = Nomos(device="cpu")
    res = model.fit(adata, tf_names=genes[:4], groupby="state", compute_fdr=True)

    res.to_anndata(adata, fdr=0.05)
    payload = adata.uns["nomos"]
    assert payload["format"] == "sparse_edges_v2"
    assert "qvalues" not in payload
    assert "neg_log10_qvalues" in payload and sp.issparse(payload["neg_log10_qvalues"])
    nlq_dense = payload["neg_log10_qvalues"].toarray()
    sel_dense = payload["selected"].toarray()
    assert int(sel_dense.sum()) == int(res.selected.sum())
    assert int((nlq_dense >= -np.log10(0.05) - 1e-12).sum()) == int(res.selected.sum())
    for ti in range(4):
        assert not bool(sel_dense[ti, ti])
        assert float(nlq_dense[ti, ti]) == 0.0

    assert payload["state_names"] == ["A", "B"]
    assert "states" in payload and set(payload["states"].keys()) == {"A", "B"}
    for st in ("A", "B"):
        assert "qvalues" not in payload["states"][st]
        assert sp.issparse(payload["states"][st]["weights"])
        assert sp.issparse(payload["states"][st]["neg_log10_qvalues"])
        assert sp.issparse(payload["states"][st]["selected"])

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "rt.h5ad")
        adata.write_h5ad(p)
        rt = ad.read_h5ad(p)
        assert rt.uns["nomos"]["format"] == "sparse_edges_v2"
        assert set(rt.uns["nomos"]["states"].keys()) == {"A", "B"}
        np.testing.assert_array_equal(rt.uns["nomos"]["selected"].toarray(), sel_dense)

    res.to_anndata(adata, key="nomos_dense", store_dense=True, compute_activity=False)
    dp = adata.uns["nomos_dense"]
    assert dp["format"] == "dense_v1"
    assert int((dp["qvalues"] <= 0.05).sum()) == int(res.selected.sum())
    assert set(dp["states"].keys()) == {"A", "B"}
    assert "qvalues" in dp["states"]["A"]


def test_groupby_respects_perturbation_key_without_mixing_perturbed_cells():
    rng = np.random.default_rng(202)
    n_ctrl, n_pert, g = 80, 40, 20
    X_a_ctrl = rng.poisson(3.0, size=(n_ctrl, g)).astype(np.float64)
    X_a_pert = rng.poisson(3.0, size=(n_pert, g)).astype(np.float64)
    X_a_pert[:, 15] = rng.poisson(25.0, size=n_pert).astype(np.float64)
    X_b_ctrl = rng.poisson(3.0, size=(n_ctrl, g)).astype(np.float64)

    X = np.vstack([X_a_ctrl, X_a_pert, X_b_ctrl])
    genes = [f"G{i}" for i in range(g)]
    groups = np.array(["A"] * (n_ctrl + n_pert) + ["B"] * n_ctrl)
    perts = np.array(["control"] * n_ctrl + ["UNRELATED_GUIDE"] * n_pert + ["control"] * n_ctrl)

    r_both = nomos.fit(X, tf_names=genes[:4], gene_names=genes, groupby=groups, perturbation_key=perts, device="cpu", compute_fdr=True)
    r_ctrl_a = nomos.fit(X_a_ctrl, tf_names=genes[:4], gene_names=genes, device="cpu", compute_fdr=True)
    r_all_a = nomos.fit(np.vstack([X_a_ctrl, X_a_pert]), tf_names=genes[:4], gene_names=genes, device="cpu", compute_fdr=True)

    w_a = r_both.cell_state_regulons("A").to_numpy(dtype=np.float64)
    d_ctrl = float(np.max(np.abs(w_a - r_ctrl_a.weights.astype(np.float32))))
    d_all = float(np.max(np.abs(w_a - r_all_a.weights.astype(np.float32))))
    assert d_ctrl == 0.0, f"Perturbed cells leaked into observational state A fit: d_ctrl={d_ctrl}"
    assert d_all > 1e-3


def test_query_validation_width_and_nan_inf_rejection():
    X, genes = _make_panel(n=100, g=20, seed=303)
    m = Nomos(device="cpu")
    m.fit(X, tf_names=genes[:4], gene_names=genes, groupby=["S0"] * 50 + ["S1"] * 50, compute_fdr=False)

    for bad_g in (25, 15):
        with pytest.raises(ValueError, match="columns"):
            m.cell_activity(np.ones((5, bad_g), dtype=np.float64))
        with pytest.raises(ValueError, match="columns"):
            m.assign_states(np.ones((5, bad_g), dtype=np.float64))

    for bad_val in (np.nan, np.inf, -np.inf):
        X_bad = X[:6].copy()
        X_bad[2, 3] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            m.cell_activity(X_bad)
        with pytest.raises(ValueError, match="NaN or Inf"):
            m.assign_states(X_bad)
        with pytest.raises(ValueError, match="NaN or Inf"):
            m.cell_activity(sp.csr_matrix(X_bad))


def test_simulate_perturbation_signature_parity_and_validation():
    X, genes = _make_panel(n=120, g=20, seed=404)
    m = Nomos(device="cpu")
    res = m.fit(X, tf_names=genes[:4], gene_names=genes, groupby=["S0"] * 60 + ["S1"] * 60, compute_fdr=False)

    s_model = m.simulate_perturbation({"G0": -1.0}, 3)
    s_res = res.simulate_perturbation({"G0": -1.0}, 3)
    np.testing.assert_array_equal(s_model.to_numpy(), s_res.to_numpy())

    for bad_steps in (0, -1, True):
        with pytest.raises(ValueError, match="n_steps"):
            m.simulate_perturbation({"G0": -1.0}, n_steps=bad_steps)
    for bad_delta in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            m.simulate_perturbation({"G0": bad_delta})
    with pytest.raises(IndexError):
        m.simulate_perturbation({999: -1.0})


def test_mixed_symbol_and_ensembl_tf_catalog_matching():
    ens_tfs = nomos.load_tf_names("human", id_type="ensembl")[:20]
    mixed_genes = ["TP53"] + [f"{e}.3" if i % 2 == 0 else e for i, e in enumerate(ens_tfs)] + [f"OTHER_{i}" for i in range(15)]
    matched, sp_hit = _tf_catalogs.resolve_catalog_tfs("human", mixed_genes)
    assert sp_hit == "human"
    assert len(matched) == 21
    assert matched[0] == "TP53"
    assert matched[1:] == mixed_genes[1:21]


def test_fdr_topk_validation_self_loop_exclusion_save_gz_and_warnings():
    X, genes = _make_panel(n=100, g=16, seed=505)
    for bad_alpha in (0.0, -0.1, 1.0, 1.5, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="fdr_alpha"):
            nomos.fit(X, tf_names=genes[:4], gene_names=genes, fdr_alpha=bad_alpha, device="cpu")

    with pytest.raises(TypeError, match="Complex"):
        nomos.fit(X.astype(np.complex128), tf_names=genes[:4], gene_names=genes, device="cpu")

    m = Nomos(device="cpu")
    with pytest.warns(UserWarning, match="did not match"):
        res = m.fit(X, tf_names=["G0", "G1", "TYPO_TF", -1, 9999], gene_names=genes, compute_fdr=True)
    assert list(res.tf_names) == ["G0", "G1"]
    assert not bool(res.selected[0, 0]) and not bool(res.selected[1, 1])

    for bad_fdr in (0.0, -0.05, 1.0, 1.5, np.nan, True):
        with pytest.raises(ValueError, match="fdr"):
            res.regulons(fdr=bad_fdr)
    for bad_k in (0, -5, True):
        with pytest.raises(ValueError, match="top_k"):
            res.regulons(fdr=None, top_k=bad_k)

    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(ValueError, match="ZIP"):
            m.save(os.path.join(td, "model.nomos.gz"))


def test_active_threads_respects_cgroup_v2_and_v1_quotas(monkeypatch, tmp_path):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(16)), raising=False)
    monkeypatch.setattr(_numpy, "_cgroup_cpu_quota", lambda: 3)
    assert _numpy.active_threads() == 3

    f_max = tmp_path / "cpu.max"
    f_max.write_text("700000 100000\n", encoding="utf-8")
    assert _numpy._parse_cgroup_v2_cpu_max(str(f_max)) == 7
    f_unb = tmp_path / "cpu_unb.max"
    f_unb.write_text("max 100000\n", encoding="utf-8")
    assert _numpy._parse_cgroup_v2_cpu_max(str(f_unb)) is None
