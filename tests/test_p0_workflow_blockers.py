"""Regression tests for all six P0 workflow blockers (NM-01 through NM-06)."""
from __future__ import annotations

import os
import tempfile
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import nomos
from nomos import Nomos, _numpy as host
from nomos._measurement import _ActiveColumnView, scan_active_columns


def _make_planted_panel(n: int = 360, g: int = 30, seed: int = 77):
    rng = np.random.default_rng(seed)
    L = rng.uniform(800.0, 2500.0, size=n)
    p = rng.dirichlet(np.full(g, 0.8))
    X = rng.poisson(L[:, None] * p[None, :]).astype(np.float64)
    # Plant strong TF0 -> G2 (+), TF1 -> G3 (+)
    X[:, 2] += rng.poisson(1.8 * X[:, 0])
    X[:, 3] += rng.poisson(1.6 * X[:, 1])
    X[X.sum(axis=1) == 0, 0] = 1.0
    genes = [f"G{i}" for i in range(g)]
    return X, genes


# ---------------------------------------------------------------------------
# NM-01: tile_rows(20000) >= 256, n_threads parameter & thread-count invariance
# ---------------------------------------------------------------------------
def test_nm01_tile_rows_and_n_threads_invariance():
    # Whole-transcriptome 20k- and 30k-gene panels must never shrink to 13-row tiles
    assert host.tile_rows(20_000) >= 256
    assert host.tile_rows(30_000) >= 256

    X, genes = _make_planted_panel(n=400, g=40, seed=101)
    X_sp = sp.csr_matrix(X)
    r1 = Nomos(device="cpu", n_threads=1).fit(X_sp, tf_names=genes[:4], gene_names=genes, compute_fdr=True)
    r4 = Nomos(device="cpu", n_threads=4).fit(X_sp, tf_names=genes[:4], gene_names=genes, compute_fdr=True)
    r_fn = nomos.fit(X_sp, tf_names=genes[:4], gene_names=genes, compute_fdr=True, device="cpu", n_threads=4)

    np.testing.assert_array_equal(r1.selected, r4.selected)
    np.testing.assert_allclose(r1.weights, r4.weights, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r1.evalues, r4.evalues, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r1.qvalues, r4.qvalues, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r4.weights, r_fn.weights, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError):
        Nomos(device="cpu", n_threads=0)
    with pytest.raises(TypeError):
        Nomos(device="cpu", n_threads=True)


# ---------------------------------------------------------------------------
# NM-02: Backed AnnData zero full-subset materialization under perturbation_key & groupby
# ---------------------------------------------------------------------------
class _GuardedBackedMatrix:
    """Simulated disk-backed matrix that forbids full-subset fancy indexing and rejects fancy indexing if requested."""

    def __init__(self, arr: np.ndarray, max_read_rows: int, forbid_fancy: bool = False):
        self._arr = arr
        self.shape = arr.shape
        self.dtype = arr.dtype
        self.max_read_rows = int(max_read_rows)
        self.forbid_fancy = bool(forbid_fancy)
        self.max_seen_rows = 0

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            n_req = len(range(start, stop, step))
            self.max_seen_rows = max(self.max_seen_rows, n_req)
            if n_req > self.max_read_rows:
                raise MemoryError(f"Full subset materialization detected: requested {n_req} > {self.max_read_rows} rows")
            return self._arr[key]
        if isinstance(key, (np.ndarray, list)):
            arr_k = np.asarray(key)
            n_req = int(arr_k.size)
            self.max_seen_rows = max(self.max_seen_rows, n_req)
            if n_req > self.max_read_rows:
                raise MemoryError(f"Full subset materialization detected: fancy-indexed {n_req} > {self.max_read_rows} rows")
            if self.forbid_fancy:
                raise TypeError("Fancy integer indexing unsupported on this backed store")
            return self._arr[arr_k]
        raise TypeError(f"Unsupported index type {type(key)}")


class _GuardedAnnData:
    def __init__(self, X, obs, var_names):
        self.X = X
        self.obs = obs
        self.var_names = list(var_names)


@pytest.mark.parametrize("fmt", ["dense", "csr", "csc"])
def test_nm02_backed_h5ad_perturbation_and_groupby_parity(fmt):
    X, genes = _make_planted_panel(n=300, g=25, seed=202)
    X_f32 = X.astype(np.float32)
    # Add realistic perturbation effect for G0
    X_f32[220:260, 0] = 0.0
    X_f32[220:260, 2] = np.maximum(0.0, X_f32[220:260, 2] * 0.25)
    obs = pd.DataFrame({
        "cell_type": ["A"] * 150 + ["B"] * 150,
        "pert": ["control"] * 220 + ["G0"] * 40 + ["G1"] * 40,
        "batch": [f"b{i % 2}" for i in range(300)],
    })
    mat = X_f32 if fmt == "dense" else (sp.csr_matrix(X_f32) if fmt == "csr" else sp.csc_matrix(X_f32))
    adata_mem = ad.AnnData(X=mat, obs=obs, var=pd.DataFrame(index=genes))
    r_mem = Nomos(device="cpu").fit(
        adata_mem, tf_names=["G0", "G1"], batch_key="batch", perturbation_key="pert", groupby="cell_type", compute_fdr=True
    )

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, f"backed_{fmt}.h5ad")
        adata_mem.write_h5ad(p)
        bk = ad.read_h5ad(p, backed="r")
        try:
            # Intercept direct full-subset indexing on bk.X
            orig_x = bk.X
            max_chunk = [0]

            class _SpyBacked:
                def __init__(self, inner):
                    self._inner = inner
                    self.shape = inner.shape
                    self.dtype = inner.dtype

                def __getitem__(self, key):
                    out = self._inner[key]
                    if hasattr(out, "shape") and len(out.shape) == 2:
                        max_chunk[0] = max(max_chunk[0], int(out.shape[0]))
                    return out

            spy_ad = _GuardedAnnData(_SpyBacked(orig_x), bk.obs, bk.var_names)
            r_bk = Nomos(device="cpu", chunk_size=64).fit(
                spy_ad, tf_names=["G0", "G1"], batch_key="batch", perturbation_key="pert", groupby="cell_type", compute_fdr=True
            )
            # Must NEVER issue a full control (220-row) or full group (150-row) read!
            assert max_chunk[0] < 150, f"Backed {fmt} materialized {max_chunk[0]} rows at once!"
            np.testing.assert_allclose(r_bk.weights, r_mem.weights, rtol=1e-11, atol=1e-11)
            np.testing.assert_array_equal(r_bk.selected, r_mem.selected)
            for sw_b, sw_m in zip(r_bk.state_weights, r_mem.state_weights):
                np.testing.assert_allclose(sw_b, sw_m, rtol=1e-6, atol=1e-6)
        finally:
            bk.file.close()


def test_nm02_backed_rejecting_fancy_indexing_succeeds():
    X, genes = _make_planted_panel(n=260, g=20, seed=203)
    # Interleaved groups and controls so indices are non-contiguous!
    obs = pd.DataFrame({
        "cell_type": ["A" if i % 2 == 0 else "B" for i in range(260)],
        "pert": ["control" if i % 5 != 0 else "G0" for i in range(260)],
    })
    adata_mem = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    r_mem = Nomos(device="cpu").fit(adata_mem, tf_names=["G0", "G1"], perturbation_key="pert", groupby="cell_type", compute_fdr=True)

    # Guarded backed store that raises TypeError on fancy indexing and forbids >128-row slices
    guarded = _GuardedBackedMatrix(X, max_read_rows=128, forbid_fancy=True)
    gad = _GuardedAnnData(guarded, obs, genes)
    r_gd = Nomos(device="cpu", chunk_size=64).fit(gad, tf_names=["G0", "G1"], perturbation_key="pert", groupby="cell_type", compute_fdr=True)
    assert guarded.max_seen_rows <= 128
    np.testing.assert_allclose(r_gd.weights, r_mem.weights, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(r_gd.selected, r_mem.selected)


# ---------------------------------------------------------------------------
# NM-03: Modern scipy.sparse.csr_array / csc_array uses the sparse fast path
# ---------------------------------------------------------------------------
def test_nm03_scipy_csr_array_and_csc_array_fast_path():
    X, genes = _make_planted_panel(n=300, g=30, seed=303)
    X_csr_mat = sp.csr_matrix(X)
    X_csr_arr = sp.csr_array(X)
    X_csc_arr = sp.csc_array(X)

    view = _ActiveColumnView(X_csr_arr, np.arange(30, dtype=np.int64))
    assert view._csr_indptr is not None, "csr_array bypassed _ActiveColumnView CSR fast path!"
    np.testing.assert_array_equal(scan_active_columns(X_csr_arr, host.CPU), scan_active_columns(X_csr_mat, host.CPU))

    r_mat = Nomos(device="cpu").fit(X_csr_mat, tf_names=genes[:4], gene_names=genes, compute_fdr=True)
    r_arr = Nomos(device="cpu").fit(X_csr_arr, tf_names=genes[:4], gene_names=genes, compute_fdr=True)
    r_csc = Nomos(device="cpu").fit(X_csc_arr, tf_names=genes[:4], gene_names=genes, compute_fdr=True)

    np.testing.assert_allclose(r_arr.weights, r_mat.weights, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(r_arr.evalues, r_mat.evalues, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(r_arr.selected, r_mat.selected)
    np.testing.assert_allclose(r_csc.weights, r_mat.weights, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(r_csc.selected, r_mat.selected)

    # Also verify AnnData wrapping csr_array directly
    ad_arr = ad.AnnData(X=X_csr_arr, var=pd.DataFrame(index=genes))
    r_ad = Nomos(device="cpu").fit(ad_arr, tf_names=genes[:4], compute_fdr=True)
    np.testing.assert_allclose(r_ad.weights, r_mat.weights, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# NM-04: groupby= cell-state regulons carry calibrated per-state FDR & filtering
# ---------------------------------------------------------------------------
def test_nm04_groupby_state_fdr_calibration_and_null_control():
    rng = np.random.default_rng(404)
    n_per, g = 400, 25
    genes = [f"G{i}" for i in range(g)]

    # State A: strong planted TF0 -> G2; State B: pure independent Poisson null (permuted / structureless)
    L_a = rng.uniform(900.0, 2500.0, size=n_per)
    p = rng.dirichlet(np.full(g, 0.9))
    X_a = rng.poisson(L_a[:, None] * p[None, :]).astype(np.float64)
    X_a[:, 2] += rng.poisson(3.0 * X_a[:, 0])
    X_a[X_a.sum(axis=1) == 0, 0] = 1.0

    L_b = rng.uniform(900.0, 2500.0, size=n_per)
    X_b = rng.poisson(L_b[:, None] * p[None, :]).astype(np.float64)
    X_b[X_b.sum(axis=1) == 0, 0] = 1.0

    adata = ad.AnnData(
        X=np.vstack([X_a, X_b]),
        obs=pd.DataFrame({"cell_type": ["A"] * n_per + ["B"] * n_per}),
        var=pd.DataFrame(index=genes),
    )
    res = Nomos(device="cpu").fit(adata, tf_names=["G0", "G1", "G4"], groupby="cell_type", compute_fdr=True, fdr_alpha=0.05)

    assert res.state_qvalues is not None and len(res.state_qvalues) == 2
    assert res.state_evalues is not None and len(res.state_evalues) == 2
    assert res.state_selected is not None and len(res.state_selected) == 2

    idx_a = res.state_names.index("A")
    idx_b = res.state_names.index("B")
    # State A recovers planted G0 -> G2 at 5% FDR
    assert bool(res.state_selected[idx_a][0, 2])
    assert float(res.state_qvalues[idx_a][0, 2]) <= 0.05
    # Null State B returns 0 false discoveries at 5% FDR
    assert int(res.state_selected[idx_b].sum()) == 0

    # cell_state_regulons(state, fdr=0.05) filters properly
    mat_b_filt = res.cell_state_regulons("B", fdr=0.05)
    assert float(np.max(np.abs(mat_b_filt.values))) == 0.0
    mat_a_filt = res.cell_state_regulons("A", fdr=0.05)
    assert float(mat_a_filt.loc["G0", "G2"]) > 0.0

    # Tidy state table via regulons(state=...) and cell_state_regulons(..., as_table=True)
    tbl_a = res.regulons(fdr=0.05, state="A")
    tbl_b = res.cell_state_regulons("B", fdr=0.05, as_table=True)
    assert len(tbl_b) == 0
    assert ((tbl_a["tf"] == "G0") & (tbl_a["target"] == "G2")).any()

    # compute_fdr=False keeps state_qvalues=None and raises ValueError on fdr=0.05
    res_nf = Nomos(device="cpu").fit(adata, tf_names=["G0", "G1"], groupby="cell_type", compute_fdr=False)
    assert res_nf.state_qvalues is None
    with pytest.raises(ValueError):
        res_nf.cell_state_regulons("A", fdr=0.05)


# ---------------------------------------------------------------------------
# NM-05: Compact to_anndata() (<50 MB at 1600x30k) + obsm['X_nomos_activity'] + Nomos.save/load
# ---------------------------------------------------------------------------
def test_nm05_to_anndata_compact_h5ad_activity_and_save_load():
    # Part A: End-to-end fit -> to_anndata -> write_h5ad -> read_h5ad + save/load parity
    X, genes = _make_planted_panel(n=200, g=30, seed=505)
    obs = pd.DataFrame({"cell_type": ["T"] * 100 + ["B"] * 100})
    adata = ad.AnnData(X=sp.csr_matrix(X.astype(np.float32)), obs=obs, var=pd.DataFrame(index=genes))
    model = Nomos(device="cpu")
    res = model.fit(adata, tf_names=genes[:4], groupby="cell_type", compute_fdr=True)

    res.to_anndata(adata)
    assert "X_nomos_activity" in adata.obsm
    assert adata.obsm["X_nomos_activity"].shape == (200, 4)
    assert adata.obsm["X_nomos_activity"].dtype == np.float32
    assert sp.issparse(adata.uns["nomos"]["weights"])
    assert "edges" in adata.uns["nomos"]
    assert all(v is not None for v in adata.uns["nomos"].values())

    with tempfile.TemporaryDirectory() as td:
        h5_path = os.path.join(td, "annotated.h5ad")
        adata.write_h5ad(h5_path)
        rt = ad.read_h5ad(h5_path)
        assert "X_nomos_activity" in rt.obsm
        np.testing.assert_allclose(rt.obsm["X_nomos_activity"], adata.obsm["X_nomos_activity"], atol=1e-6)
        assert sp.issparse(rt.uns["nomos"]["weights"])

        # Save / load fitted Nomos model with exact parity
        mdl_path = os.path.join(td, "fitted.nomos")
        model.save(mdl_path)
        assert os.path.isfile(mdl_path)
        loaded = Nomos.load(mdl_path, device="cpu")
        np.testing.assert_array_equal(loaded.result_.weights, res.weights)
        np.testing.assert_array_equal(loaded.result_.qvalues, res.qvalues)
        np.testing.assert_array_equal(loaded.result_.evalues, res.evalues)
        np.testing.assert_array_equal(loaded.result_.selected, res.selected)
        assert loaded.result_.state_names == res.state_names
        for sq_l, sq_r in zip(loaded.result_.state_qvalues, res.state_qvalues):
            np.testing.assert_array_equal(sq_l, sq_r)
        np.testing.assert_array_equal(
            loaded.cell_activity(adata, as_dataframe=False),
            model.cell_activity(adata, as_dataframe=False),
        )
        np.testing.assert_array_equal(
            loaded.simulate_perturbation({"G0": -1.5}, as_series=False),
            model.simulate_perturbation({"G0": -1.5}, as_series=False),
        )
        assert list(loaded.assign_states(adata)) == list(model.assign_states(adata))

    # Part B: Whole-transcriptome scale 1,600 TFs x 30,000 genes h5ad size < 50 MB
    T, G, N_cells = 1600, 30_000, 64
    rng = np.random.default_rng(506)
    W = np.zeros((T, G), dtype=np.float64)
    Q = np.ones((T, G), dtype=np.float64)
    E = np.zeros((T, G), dtype=np.float64)
    S = np.zeros((T, G), dtype=bool)
    # Populate 8,000 significant edges
    r_idx = rng.integers(0, T, size=8000)
    c_idx = rng.integers(T, G, size=8000)
    W[r_idx, c_idx] = rng.normal(0.0, 0.5, size=8000)
    Q[r_idx, c_idx] = 0.01
    E[r_idx, c_idx] = 40.0
    S[r_idx, c_idx] = True
    gnames_big = [f"G{i}" for i in range(G)]
    tnames_big = gnames_big[:T]
    big_res = nomos.GRNResult(
        weights=W, tf_names=tnames_big, gene_names=gnames_big,
        qvalues=Q, evalues=E, selected=S, state_names=None, diagnostics={"c_link": 0.0},
    )
    big_model = Nomos(device="cpu")
    big_model.result_ = big_res
    big_model._tf_indices_ = np.arange(T, dtype=np.int64)
    big_model._gene_to_idx_ = {g: i for i, g in enumerate(gnames_big)}
    big_model._active_idx_ = np.arange(G, dtype=np.int64)
    big_model._active_ = np.ones(G, dtype=bool)
    big_model._col_sd_ = np.ones(G, dtype=np.float64)
    big_res._model = big_model

    ad_big = ad.AnnData(
        X=sp.random(N_cells, G, density=0.02, format="csr", dtype=np.float32, random_state=1),
        var=pd.DataFrame(index=gnames_big),
    )
    big_res.to_anndata(ad_big)
    assert "X_nomos_activity" in ad_big.obsm and ad_big.obsm["X_nomos_activity"].shape == (N_cells, T)
    assert "state_names" not in ad_big.uns["nomos"]
    with tempfile.TemporaryDirectory() as td:
        p_big = os.path.join(td, "big_1600x30k.h5ad")
        ad_big.write_h5ad(p_big)
        size_mb = os.path.getsize(p_big) / (1024 * 1024)
        assert size_mb < 50.0, f"1600x30k .h5ad bloated to {size_mb:.1f} MB (expected <50 MB)"


# ---------------------------------------------------------------------------
# NM-06: Bundled Lambert-2018 human & MGI mouse TF catalogs + Day-1 G > 4096
# ---------------------------------------------------------------------------
def test_nm06_bundled_tf_catalogs_and_whole_transcriptome_default():
    h_tfs = nomos.load_tf_names("human")
    m_tfs = nomos.load_tf_names("mouse")
    assert len(h_tfs) == 1639
    assert len(m_tfs) >= 1700
    assert {"TP53", "SOX2", "MYC", "FOXP3", "GATA3", "SPI1", "KLF1", "CEBPE"}.issubset(set(h_tfs))
    assert {"Trp53", "Sox2", "Myc", "Foxp3", "Gata3", "Spi1", "Klf1", "Cebpe"}.issubset(set(m_tfs))

    # Build a 20,000-gene human AnnData with realistic sparse non-constant columns only on a subset
    # (active-column compaction makes the fit run in milliseconds while testing G=20,000 > 4096!)
    rng = np.random.default_rng(606)
    human_subset = ["TP53", "SOX2", "MYC", "FOXP3", "GATA3", "SPI1", "KLF1", "CEBPE"]
    other_genes = [f"HUMAN_GENE_{i}" for i in range(20_000 - len(human_subset))]
    all_genes = human_subset + other_genes
    N = 120
    # Populate expression in the first 30 genes (8 real human TFs + 22 target genes); rest are 0
    rows, cols, vals = [], [], []
    dense30 = rng.poisson(2.0, size=(N, 30)).astype(np.float32)
    dense30[:, 10] += rng.poisson(2.0 * dense30[:, 0])
    X20k = sp.hstack([sp.csr_matrix(dense30), sp.csr_matrix((N, 20_000 - 30), dtype=np.float32)], format="csr")
    ad_20k = ad.AnnData(X=X20k, var=pd.DataFrame(index=all_genes))

    # 1. Explicit tf_names="human"
    r_hum = nomos.fit(ad_20k, tf_names="human", compute_fdr=True, device="cpu")
    assert set(r_hum.tf_names) == set(human_subset)
    assert r_hum.weights.shape == (len(human_subset), 20_000)

    # 2. Day-1 tf_names=None on G=20,000 human AnnData auto-selects bundled human TFs without crashing!
    with pytest.warns(UserWarning, match="human"):
        r_auto = nomos.fit(ad_20k, tf_names=None, compute_fdr=True, device="cpu")
    assert r_auto.tf_names == r_hum.tf_names
    np.testing.assert_array_equal(r_auto.weights, r_hum.weights)

    # 3. Mouse catalog works identically
    mouse_subset = ["Trp53", "Sox2", "Myc", "Foxp3", "Gata3", "Spi1"]
    m_genes = mouse_subset + [f"MOUSE_GENE_{i}" for i in range(5000 - len(mouse_subset))]
    X5k = sp.hstack([sp.csr_matrix(dense30[:, :24]), sp.csr_matrix((N, 5000 - 24), dtype=np.float32)], format="csr")
    ad_m = ad.AnnData(X=X5k, var=pd.DataFrame(index=m_genes))
    r_ms = nomos.fit(ad_m, tf_names="mouse", compute_fdr=False, device="cpu")
    assert set(r_ms.tf_names) == set(mouse_subset)

    # 4. Synthetic non-human/non-mouse G > 4096 with tf_names=None still raises clear ValueError
    syn_genes = [f"SYN_{i}" for i in range(5000)]
    ad_syn = ad.AnnData(X=X5k, var=pd.DataFrame(index=syn_genes))
    with pytest.raises(ValueError):
        nomos.fit(ad_syn, tf_names=None, compute_fdr=False, device="cpu")


def test_nm04_groupby_tiny_state_and_prior_mask_fdr():
    X, genes = _make_planted_panel(n=203, g=20, seed=405)
    # State 'tiny' has only 3 cells (<4), State 'main' has 200 cells
    obs = pd.DataFrame({"cell_type": ["tiny"] * 3 + ["main"] * 200})
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    pmask = np.ones((2, 20), dtype=bool)
    pmask[0, 2] = False  # mask out planted G0 -> G2
    res = Nomos(device="cpu").fit(
        adata, tf_names=["G0", "G1"], groupby="cell_type", prior_mask=pmask, compute_fdr=True
    )
    i_tiny = res.state_names.index("tiny")
    i_main = res.state_names.index("main")
    assert int(res.state_selected[i_tiny].sum()) == 0
    assert np.all(res.state_qvalues[i_tiny] == 1.0)
    assert not bool(res.state_selected[i_main][0, 2])
    assert float(res.state_evalues[i_main][0, 2]) == 0.0


def test_nm05_save_load_fdr_off_empty_and_corrupt_archive():
    X, genes = _make_planted_panel(n=100, g=15, seed=507)
    adata = ad.AnnData(X=X.astype(np.float32), var=pd.DataFrame(index=genes))
    m_nf = Nomos(device="cpu", n_threads=2)
    r_nf = m_nf.fit(adata, tf_names=genes[:3], compute_fdr=False)
    r_nf.to_anndata(adata)
    assert "X_nomos_activity" in adata.obsm
    assert all(v is not None for v in adata.uns["nomos"].values())
    with tempfile.TemporaryDirectory() as td:
        p_h5 = os.path.join(td, "fdr_off.h5ad")
        adata.write_h5ad(p_h5)
        rt = ad.read_h5ad(p_h5)
        assert "X_nomos_activity" in rt.obsm

        p_mdl = os.path.join(td, "nf.nomos")
        r_nf.save(p_mdl)
        ld = Nomos.load(p_mdl)
        assert ld.n_threads == 2
        assert ld.result_.qvalues is None
        np.testing.assert_array_equal(ld.result_.weights, r_nf.weights)
        np.testing.assert_array_equal(
            ld.cell_activity(adata, as_dataframe=False),
            m_nf.cell_activity(adata, as_dataframe=False),
        )

        # Empty-input model round-trip
        m_emp = Nomos(device="cpu")
        with pytest.warns(UserWarning):
            m_emp.fit(np.zeros((0, 8)), compute_fdr=True)
        p_emp = os.path.join(td, "empty.nomos")
        m_emp.save(p_emp)
        ld_emp = Nomos.load(p_emp)
        assert ld_emp.result_.weights.shape == (0, 8)

        # Unfitted save raises RuntimeError; corrupt file raises ValueError
        with pytest.raises(RuntimeError):
            Nomos(device="cpu").save(os.path.join(td, "unfit.nomos"))
        bad = os.path.join(td, "bad.nomos")
        with open(bad, "wb") as fh:
            fh.write(b"not a zip")
        with pytest.raises(ValueError):
            Nomos.load(bad)


def test_nm06_human_ensembl_ids_and_species_validation():
    h_ens = nomos.load_tf_names("human", id_type="ensembl")
    assert len(h_ens) >= 1635 and all(e.startswith("ENSG") for e in h_ens)
    # Verify versioned Ensembl IDs (e.g. ENSG00000141510.18) match under tf_names="human" and tf_names=None
    rng = np.random.default_rng(607)
    picked = [f"{e}.1" for e in h_ens[:6]]
    genes = picked + [f"ENSG9999{i:07d}" for i in range(5000 - len(picked))]
    N = 100
    d24 = rng.poisson(2.0, size=(N, 24)).astype(np.float32)
    X5k = sp.hstack([sp.csr_matrix(d24), sp.csr_matrix((N, 5000 - 24), dtype=np.float32)], format="csr")
    ad_ens = ad.AnnData(X=X5k, var=pd.DataFrame(index=genes))
    r_ens = nomos.fit(ad_ens, tf_names="human", compute_fdr=False, device="cpu")
    assert r_ens.tf_names == picked
    with pytest.warns(UserWarning, match="human"):
        r_ens_auto = nomos.fit(ad_ens, tf_names=None, compute_fdr=False, device="cpu")
    assert r_ens_auto.tf_names == picked

    with pytest.raises(ValueError):
        nomos.load_tf_names("zebrafish")
    with pytest.raises(ValueError):
        nomos.fit(ad_ens, tf_names="zebrafish", device="cpu")


def test_nm01_parallel_unary_f_contiguous_and_strided_exact():
    from nomos._measurement import apply_exposure_link
    rng = np.random.default_rng(109)
    a_c = rng.normal(0.0, 2.0, size=(600, 500))  # 300k > 262_144 -> hits parallel path
    a_f = np.asfortranarray(a_c)
    a_s = rng.normal(0.0, 2.0, size=(600, 1000))[:, ::2]
    for arr in (a_c, a_f, a_s):
        ref_lg = np.sign(arr) * np.log1p(500.0 * np.abs(arr))
        ref_sq = np.sign(arr) * np.sqrt(np.abs(arr))
        with host.thread_scope(4):
            got_lg = host.signed_log1p(host.as_tensor(arr), 500.0).numpy()
            got_sq = host.signed_sqrt(host.as_tensor(arr)).numpy()
            got_lk = apply_exposure_link(host.as_tensor(arr), 2.5, float(np.max(np.abs(arr)))).numpy()
        np.testing.assert_allclose(got_lg, ref_lg, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(got_sq, ref_sq, rtol=1e-13, atol=1e-13)
        with host.thread_scope(1):
            ref_lk = apply_exposure_link(host.as_tensor(arr), 2.5, float(np.max(np.abs(arr)))).numpy()
        np.testing.assert_allclose(got_lk, ref_lk, rtol=1e-13, atol=1e-13)


def test_row_subset_view_bool_mask_and_scalar_index():
    from nomos._measurement import _RowSubsetView
    arr = np.arange(100, dtype=np.float64).reshape(20, 5)
    rows = np.array([2, 5, 7, 11, 13, 17, 19], dtype=np.int64)
    v = _RowSubsetView(arr, rows, max_read_rows=4)
    mask = np.array([True, False, True, False, True, False, False], dtype=bool)
    np.testing.assert_array_equal(v[mask], arr[rows[mask]])
    np.testing.assert_array_equal(v[mask, 1:4], arr[rows[mask], 1:4])
    np.testing.assert_array_equal(v[2], arr[rows[2]])
    np.testing.assert_array_equal(v[-1], arr[rows[-1]])
    np.testing.assert_array_equal(v[2, 1:3], arr[rows[2], 1:3])


def test_no_nested_thread_pools_and_bounded_cross_ram():
    import tracemalloc
    from concurrent.futures import ThreadPoolExecutor
    from nomos._measurement import apply_exposure_link
    seen_inside = []
    with host.thread_scope(2):
        def _probe(sl):
            seen_inside.append(host.active_threads())
            x = host.as_tensor(np.ones((600, 500), dtype=np.float64))
            _ = apply_exposure_link(x, 2.0, 1.0)
            return sl.start
        host.parallel_columns(_probe, [slice(0, 1), slice(1, 2), slice(2, 3), slice(3, 4)])
    assert seen_inside == [1, 1, 1, 1], f"Worker threads leaked active_threads(): {seen_inside}"

    # Verify CenteredLogRates.cross stays bounded in RAM (does not retain all ceil(N/4096) tiles simultaneously)
    rng = np.random.default_rng(2206)
    X = sp.random(24576, 400, density=0.05, format="csr", random_state=rng, dtype=np.float64)
    X.data[:] = np.abs(X.data) + 0.1
    blocks = host.CSRBlocks(X.shape, X.indptr, X.indices, X.data, lambda v: v)
    clr = host.CenteredLogRates(blocks, np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0))
    clr.standardize(np.zeros(400), np.ones(400))
    tracemalloc.start()
    with host.thread_scope(2):
        _ = clr.cross(np.arange(400), np.arange(50))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Single (400, 50) float64 tile is 160 KB; bounded round of <=2 workers must stay well under 15 MiB!
    assert peak < 15 * 1024 * 1024, f"CenteredLogRates.cross peak RAM too high: {peak / 1e6:.2f} MiB"


def test_to_anndata_f64_evalues_save_ndarray_and_load_missing_member():
    import zipfile
    X, genes = _make_planted_panel(n=120, g=20, seed=2207)
    adata = ad.AnnData(X=X.astype(np.float32), var=pd.DataFrame(index=genes))
    m = Nomos(device="cpu")
    res = m.fit(adata, tf_names=genes[:3], compute_fdr=True)
    # Inject huge e-value > float32 max (3.4e38) AND ndarray/NaN diagnostic to test serialization hardening!
    res.selected[0, 2] = True
    res.qvalues[0, 2] = 0.001
    res.evalues[0, 2] = 1e60
    res.diagnostics["vec_diag"] = np.array([1.0, 2.0, float("nan")])
    res.to_anndata(adata)
    assert adata.uns["nomos"]["evalues"].dtype == np.float64
    assert float(adata.uns["nomos"]["evalues"][0, 2]) == pytest.approx(1e60)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "diag.nomos")
        m.save(p)
        ld = Nomos.load(p)
        assert ld.result_.diagnostics["vec_diag"] == [1.0, 2.0, None]
        # Archive with valid meta.json but missing weights.npy must raise ValueError (not raw KeyError!)
        bad_zip = os.path.join(td, "missing_weights.nomos")
        with zipfile.ZipFile(p, "r") as zin, zipfile.ZipFile(bad_zip, "w") as zout:
            zout.writestr("meta.json", zin.read("meta.json"))
        with pytest.raises(ValueError):
            Nomos.load(bad_zip)


def test_groupby_large_state_wires_all_n_streaming():
    """Verify groupby state with ng > 4,096 matches global fit on that exact state slice (wires NOM-1)."""
    rng = np.random.default_rng(2208)
    n, g = 4500, 18
    Z = rng.normal(0.0, 0.7, size=(n, g))
    Z[:, 5] += 1.4 * Z[:, 0]
    X = np.exp(Z)
    genes = [f"G{i}" for i in range(g)]
    adata = ad.AnnData(X=X, obs=pd.DataFrame({"st": ["big"] * n}), var=pd.DataFrame(index=genes))
    r_glob = nomos.fit(adata, tf_names=genes[:3], compute_fdr=False, device="cpu")
    r_grp = nomos.fit(adata, tf_names=genes[:3], groupby="st", compute_fdr=False, device="cpu")
    np.testing.assert_allclose(r_grp.state_weights[0], r_glob.weights, rtol=1e-6, atol=1e-6)


def test_groupby_state_evalues_stay_float64():
    """Ensure state_evalues always stay float64 (never overflow >3.4e38 to inf on wide groupby panels)."""
    X, genes = _make_planted_panel(n=120, g=20, seed=2303)
    obs = pd.DataFrame({"ct": ["A"] * 60 + ["B"] * 60})
    ad_g = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    res = nomos.fit(ad_g, tf_names=genes[:3], groupby="ct", compute_fdr=True, device="cpu")
    assert all(ev.dtype == np.float64 for ev in res.state_evalues)


def test_v213_to_anndata_preserves_qvalues_nested_diag_and_load_file_not_found():
    """Store neg_log10_qvalues CSR safely in to_anndata(store_dense=False), recurse nested dict diagnostics, and raise FileNotFoundError on missing path."""
    X, genes = _make_planted_panel(n=180, g=20, seed=2130)
    adata = ad.AnnData(X=X.astype(np.float32), var=pd.DataFrame(index=genes))
    res = nomos.fit(adata, tf_names=genes[:3], compute_fdr=True, device="cpu")
    res.diagnostics["nested_meta"] = {"alpha": 0.05, "flag": True}
    res.to_anndata(adata, store_dense=False)
    assert "qvalues" not in adata.uns["nomos"]
    assert "neg_log10_qvalues" in adata.uns["nomos"]
    assert sp.issparse(adata.uns["nomos"]["neg_log10_qvalues"])
    assert adata.uns["nomos"]["neg_log10_qvalues"].dtype == np.float64
    assert isinstance(adata.uns["nomos"]["diagnostics"]["nested_meta"], dict)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "nested.h5ad")
        adata.write_h5ad(p)
        rt = ad.read_h5ad(p)
        assert "neg_log10_qvalues" in rt.uns["nomos"]
        assert rt.uns["nomos"]["diagnostics"]["nested_meta"]["alpha"] == pytest.approx(0.05)
        with pytest.raises(FileNotFoundError):
            Nomos.load(os.path.join(td, "does_not_exist.nomos"))


def test_v213_exposure_link_large_c_overflow_safe_and_row_subset_scalar_parity():
    """Overflow-safe apply_exposure_link for c_link >= 20 and exact scalar indexing on sparse _RowSubsetView."""
    from nomos._measurement import _RowSubsetView, apply_exposure_link, apply_exposure_link_np
    arr = np.array([-10.0, -1.0, 0.0, 2.5, 10.0], dtype=np.float64)
    y_np = apply_exposure_link_np(arr, 100.0, 10.0)
    y_t = apply_exposure_link(host.as_tensor(arr), 100.0, 10.0).numpy()
    assert np.all(np.isfinite(y_np)) and np.all(np.isfinite(y_t))
    np.testing.assert_allclose(y_np, y_t, rtol=1e-13, atol=1e-13)
    assert y_np[-1] == pytest.approx(1.0) and y_np[0] == pytest.approx(-1.0) and y_np[2] == 0.0

    # Sparse _RowSubsetView scalar indexing parity with scipy csr_matrix
    rng = np.random.default_rng(2131)
    M = sp.csr_matrix(rng.poisson(1.5, size=(12, 8)).astype(np.float32))
    idx = np.array([1, 4, 7, 10], dtype=np.int64)
    ref = M[idx]
    view = _RowSubsetView(M, idx, max_read_rows=2)
    assert float(view[2, 3]) == float(ref[2, 3])
    np.testing.assert_array_equal(view[2].toarray(), ref[2].toarray())
    np.testing.assert_array_equal(view[2, :].toarray(), ref[2, :].toarray())
