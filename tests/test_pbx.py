import base64
import http.server
import json
import struct
import sys
import threading
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import nomos



def _shuffle(arr: np.ndarray) -> bytes:
    w = arr.dtype.itemsize
    b = np.ascontiguousarray(arr).view(np.uint8)
    if w == 1:
        return b.tobytes()
    return np.ascontiguousarray(b.reshape(-1, w).T).tobytes()


def _deflate_raw(raw: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return comp.compress(raw) + comp.flush()


def _encode_shard(mat_cs: sparse.csr_matrix, lut: np.ndarray, width: int = 2) -> bytes:
    sizes = np.diff(mat_cs.indptr).astype("<u4")
    dt_i = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx = mat_cs.indices.astype(dt_i)
    gaps = np.empty_like(idx)
    if idx.size:
        gaps[0] = idx[0]
        gaps[1:] = idx[1:] - idx[:-1]
    vals = mat_cs.data.astype("<f4")
    lut_map = {float(v): k for k, v in enumerate(lut)}
    codes = np.empty(vals.size, dtype=np.uint8)
    esc_vals = []
    for k, v in enumerate(vals):
        code = lut_map.get(float(v), 255)
        codes[k] = code
        if code == 255:
            esc_vals.append(v)
    esc_arr = np.asarray(esc_vals, dtype="<f4")
    return _shuffle(sizes) + _shuffle(gaps) + codes.tobytes() + (_shuffle(esc_arr) if esc_arr.size else b"")


def _pbx_mod():
    from nomos import _pbx
    return _pbx


def _write_synthetic_pbx(
    path: Path,
    X_csr: sparse.csr_matrix,
    gene_names: list[str],
    cell_obs: dict[str, list[str]],
    *,
    gene_ids: list[str] | None = None,
    include_cell_chunks: bool = True,
) -> Path:
    n_cells, n_genes = X_csr.shape
    X_csr = X_csr.tocsr().astype(np.float32)
    X_csr.sort_indices()
    lut = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0], dtype="<f4")

    data_chunks = bytearray()
    blocks = []

    def _add_block(name: str, btype: str, raw: bytes, arrays: list[dict], extra: dict | None = None):
        pad = (-len(data_chunks)) % 8
        if pad:
            data_chunks.extend(b"\x00" * pad)
        off = len(data_chunks)
        packed = _deflate_raw(raw)
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        data_chunks.extend(packed)
        blk = {
            "name": name, "type": btype, "codec": _pbx_mod().CODEC_DEFLATE,
            "offset": off, "size": len(packed), "raw": len(raw), "crc": crc, "arrays": arrays,
        }
        if extra:
            blk.update(extra)
        blocks.append(blk)

    gn_raw = "\n".join(gene_names).encode("utf-8")
    _add_block("gene/name", "gene", gn_raw, [{"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn_raw)}])
    if gene_ids is not None:
        gi_raw = "\n".join(gene_ids).encode("utf-8")
        _add_block("gene/id", "gene", gi_raw, [{"name": "id", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gi_raw)}])
    bc_raw = "\n".join(f"cell_{i}" for i in range(n_cells)).encode("utf-8")
    _add_block("cell/barcode", "cell", bc_raw, [{"name": "barcode", "dtype": "utf8", "shape": [n_cells], "at": 0, "bytes": len(bc_raw)}])

    for col_name, vals in cell_obs.items():
        cats = sorted(set(vals))
        c_map = {c: i for i, c in enumerate(cats)}
        codes = np.array([c_map[v] for v in vals], dtype=np.uint8)
        _add_block(
            f"cell/{col_name}", "cell", codes.tobytes(),
            [{"name": col_name, "dtype": "u8", "shape": [n_cells], "at": 0, "bytes": codes.nbytes}],
            extra={"categories": cats},
        )

    X_csc = X_csr.tocsc()
    X_g = sparse.csr_matrix((X_csc.data, X_csc.indices, X_csc.indptr), shape=(n_genes, n_cells))
    X_g.sort_indices()
    pad = (-len(data_chunks)) % 8
    if pad:
        data_chunks.extend(b"\x00" * pad)
    g_raw = _encode_shard(X_g, lut, width=2)
    g_packed = _deflate_raw(g_raw)
    g_off = len(data_chunks)
    data_chunks.extend(g_packed)
    counts_dir = {
        "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
        "escape": 255,
        "genes": {
            "codec": _pbx_mod().CODEC_DEFLATE, "index_width": 2, "start": [0, n_genes],
            "offset": [g_off], "size": [len(g_packed)], "raw": [len(g_raw)],
            "values": [int(X_g.nnz)], "crc": [zlib.crc32(g_packed) & 0xFFFFFFFF],
        },
    }
    if include_cell_chunks:
        pad = (-len(data_chunks)) % 8
        if pad:
            data_chunks.extend(b"\x00" * pad)
        c_raw = _encode_shard(X_csr, lut, width=2)
        c_packed = _deflate_raw(c_raw)
        c_off = len(data_chunks)
        data_chunks.extend(c_packed)
        counts_dir["cells"] = {
            "codec": _pbx_mod().CODEC_DEFLATE, "index_width": 2, "start": [0, n_cells],
            "offset": [c_off], "size": [len(c_packed)], "raw": [len(c_raw)],
            "values": [int(X_csr.nnz)], "crc": [zlib.crc32(c_packed) & 0xFFFFFFFF],
        }

    directory = {"format": "pbx", "version": 1, "meta": {"species": "synthetic", "modality": "rna"}, "blocks": blocks, "counts": counts_dir}
    dir_raw = json.dumps(directory).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = 64
    data_offset = (dir_offset + len(dir_packed) + 7) & ~7
    dir_pad = data_offset - (dir_offset + len(dir_packed))
    file_length = data_offset + len(data_chunks)
    front_length = data_offset
    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        _pbx_mod().MAGIC, 1, 64, 0, n_cells, n_genes, dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length,
    )
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    hdr = _pbx_mod().HEADER.pack(
        _pbx_mod().MAGIC, 1, 64, 0, n_cells, n_genes, dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length, hdr_crc,
    )
    path.write_bytes(hdr + dir_packed + (b"\x00" * dir_pad) + bytes(data_chunks))
    return path


def test_pbx_direct_fit_covariates_assign_states_and_exact_csr_parity(tmp_path):
    rng = np.random.default_rng(2026)
    n_c, n_p, g = 180, 60, 45
    n = n_c + 2 * n_p
    xc = rng.poisson(1.5, size=(n_c, g)).astype(np.float32)
    xp0 = rng.poisson(1.5, size=(n_p, g)).astype(np.float32)
    xp0[:, 0] = rng.poisson(9.0, size=n_p).astype(np.float32)
    xp0[:, 10:15] = rng.poisson(7.0, size=(n_p, 5)).astype(np.float32)
    xp1 = rng.poisson(1.5, size=(n_p, g)).astype(np.float32)
    X_csr = sparse.csr_matrix(np.vstack([xc, xp0, xp1]))
    genes = [f"G{i}" for i in range(g)]
    batches = ["donor_A"] * (n // 2) + ["donor_B"] * (n - n // 2)
    states = ["S0"] * (n // 2) + ["S1"] * (n - n // 2)
    perts = ["control"] * n_c + ["G0"] * n_p + ["G1"] * n_p

    pbx_p = _write_synthetic_pbx(
        tmp_path / "cohort.pbx", X_csr, genes,
        {"donor": batches, "cluster": states, "perturbation": perts, "pseudotime": [f"p{i % 4}" for i in range(n)]},
    )
    assert _pbx_mod().is_pbx_source(pbx_p) and _pbx_mod().is_pbx_source(str(pbx_p))

    with _pbx_mod().PbxReader(pbx_p) as r:
        assert "cell/pseudotime" not in r.blocks
        c_cell = r.read_counts_csr(force_gene_fallback=False)
        c_gene = r.read_counts_csr(force_gene_fallback=True)
    assert "pseudotime" not in _pbx_mod().read_pbx(pbx_p)["obs"]
    assert float(np.max(np.abs((c_cell - X_csr).toarray()))) == 0.0
    assert float(np.max(np.abs((c_gene - X_csr).toarray()))) == 0.0

    r_pbx = nomos.fit(pbx_p, tf_names=genes[:6], batch_key="donor", device="cpu", compute_fdr=True)
    r_csr = nomos.fit(X_csr, gene_names=genes, tf_names=genes[:6], batch_key=np.array(batches), device="cpu", compute_fdr=True)
    assert float(np.max(np.abs(r_pbx.weights - r_csr.weights))) == 0.0
    assert int((r_pbx.selected != r_csr.selected).sum()) == 0

    r_pert = nomos.fit(
        str(pbx_p), tf_names=genes[:6], perturbation_key="perturbation", control_label="control",
        device="cpu", compute_fdr=True,
    )
    assert int(r_pert.selected[0, 10:15].sum()) == 5
    model = nomos.Nomos(device="cpu")
    res_g = model.fit(pbx_p, tf_names=genes[:6], groupby="cluster", compute_fdr=False)
    st_pred = model.assign_states(pbx_p)
    assert len(st_pred) == n and list(st_pred.index)[:2] == ["cell_0", "cell_1"]
    act = res_g.cell_activity(pbx_p)
    assert act.shape == (n, 6) and np.all(np.isfinite(act.to_numpy()))

    pbx_go = _write_synthetic_pbx(tmp_path / "genes_only.pbx", X_csr, genes, {"donor": batches}, include_cell_chunks=False)
    r_go = nomos.fit(pbx_go, tf_names=genes[:6], batch_key="donor", device="cpu", compute_fdr=False)
    assert float(np.max(np.abs(r_go.weights - r_csr.weights))) == 0.0


def test_pbx_http_url_and_corrupt_error_handling(tmp_path):
    rng = np.random.default_rng(2027)
    X_csr = sparse.csr_matrix(rng.poisson(1.5, size=(80, 30)).astype(np.float32))
    genes = [f"G{i}" for i in range(30)]
    pbx_p = _write_synthetic_pbx(tmp_path / "remote.pbx", X_csr, genes, {"donor": ["A"] * 40 + ["B"] * 40})

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(tmp_path), **kwargs)
        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/remote.pbx"
        assert _pbx_mod().is_pbx_source(url)
        r_url = nomos.fit(url, tf_names=genes[:5], batch_key="donor", device="cpu", compute_fdr=False)
        r_loc = nomos.fit(pbx_p, tf_names=genes[:5], batch_key="donor", device="cpu", compute_fdr=False)
        assert float(np.max(np.abs(r_url.weights - r_loc.weights))) == 0.0
    finally:
        srv.shutdown()
        srv.server_close()

    bad_magic = tmp_path / "bad_magic.pbx"
    bad_magic.write_bytes(b"NOPE" + pbx_p.read_bytes()[4:])
    with pytest.raises(_pbx_mod().PbxError):
        _pbx_mod().read_pbx(bad_magic)

    assert _pbx_mod().is_pbx_source("HTTPS://example.org/test.PBX?token=1")
    bad_crc = tmp_path / "bad_crc.pbx"
    raw_b = bytearray(pbx_p.read_bytes())
    raw_b[12] ^= 0x01
    bad_crc.write_bytes(bytes(raw_b))
    with pytest.raises(_pbx_mod().PbxError):
        _pbx_mod().read_pbx(bad_crc)
    short_eof = tmp_path / "short_eof.pbx"
    short_eof.write_bytes(pbx_p.read_bytes()[:-5])
    with pytest.raises(_pbx_mod().PbxError):
        _pbx_mod().read_pbx(short_eof)


def test_pbx_shard_bounds_uint32_overflow_starts_held_back_and_svg_categories(tmp_path):
    """Verify PbxError on uint32>=2**31 overflow, OOB indices, malformed starts/sizes/escapes,
    complete held-back prefix/basename stripping, and gene/svg category decoding."""
    pbx_mod = _pbx_mod()

    def _pack_custom(
        n_cells, n_genes, *,
        cell_starts, cell_sizes, cell_gaps, cell_codes, cell_width=4, cell_esc=b"",
        gene_starts=None, gene_sizes=None, gene_gaps=None, gene_codes=None, gene_width=4, gene_esc=b"",
        extra_blocks=None,
    ):
        lut = np.array([0.0, 1.0, 2.0], dtype="<f4")
        def _mk_shard(sizes_a, gaps_a, codes_a, width_v, esc_b):
            dt = np.dtype("<u2") if width_v == 2 else np.dtype("<u4")
            raw = (
                _shuffle(np.asarray(sizes_a, dtype="<u4"))
                + _shuffle(np.asarray(gaps_a, dtype=dt))
                + np.asarray(codes_a, dtype=np.uint8).tobytes()
                + esc_b
            )
            return raw, _deflate_raw(raw)

        c_raw, c_pak = _mk_shard(cell_sizes, cell_gaps, cell_codes, cell_width, cell_esc)
        if gene_starts is None:
            gene_starts = [0, n_genes]
            gene_sizes = [0] * n_genes
            gene_gaps = []
            gene_codes = []
        g_raw, g_pak = _mk_shard(gene_sizes, gene_gaps, gene_codes, gene_width, gene_esc)

        blocks_dir = []
        payload = bytearray()
        def _add_blk(name, arr_specs, raw_b, extra=None):
            pak = _deflate_raw(raw_b)
            off = len(payload)
            payload.extend(pak)
            entry = {
                "name": name, "codec": pbx_mod.CODEC_DEFLATE, "offset": off, "size": len(pak),
                "raw": len(raw_b), "crc": zlib.crc32(pak) & 0xFFFFFFFF, "arrays": arr_specs,
            }
            if extra:
                entry.update(extra)
            blocks_dir.append(entry)

        gn_b = "\n".join(f"g{i}" for i in range(n_genes)).encode("utf-8")
        _add_blk("gene/name", [{"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn_b)}], gn_b)
        _add_blk("gene/id", [{"name": "id", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn_b)}], gn_b)
        if extra_blocks:
            for nm, specs, rb, ex in extra_blocks:
                _add_blk(nm, specs, rb, ex)

        c_off = len(payload); payload.extend(c_pak)
        g_off = len(payload); payload.extend(g_pak)
        directory = {
            "meta": {"flow": {"legacy": 1}},
            "blocks": blocks_dir,
            "counts": {
                "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
                "cells": {
                    "start": cell_starts, "offset": [c_off], "size": [len(c_pak)],
                    "raw": [len(c_raw)], "crc": [zlib.crc32(c_pak) & 0xFFFFFFFF],
                    "values": [len(cell_codes)], "index_width": cell_width, "codec": pbx_mod.CODEC_DEFLATE,
                },
                "genes": {
                    "start": gene_starts, "offset": [g_off], "size": [len(g_pak)],
                    "raw": [len(g_raw)], "crc": [zlib.crc32(g_pak) & 0xFFFFFFFF],
                    "values": [len(gene_codes)], "index_width": gene_width, "codec": pbx_mod.CODEC_DEFLATE,
                },
            },
        }
        dir_raw = json.dumps(directory).encode("utf-8")
        dir_pak = _deflate_raw(dir_raw)
        dir_off = 64
        data_off = (dir_off + len(dir_pak) + 7) & ~7
        dir_pad = data_off - (dir_off + len(dir_pak))
        file_len = data_off + len(payload)
        dir_crc = zlib.crc32(dir_pak) & 0xFFFFFFFF
        hdr_wo = struct.pack(
            "<8sHHIQIIIIIIQI",
            pbx_mod.MAGIC, 1, 64, 0, n_cells, n_genes,
            dir_off, len(dir_pak), len(dir_raw), dir_crc,
            data_off, file_len, data_off,
        )
        hdr = pbx_mod.HEADER.pack(
            pbx_mod.MAGIC, 1, 64, 0, n_cells, n_genes,
            dir_off, len(dir_pak), len(dir_raw), dir_crc,
            data_off, file_len, data_off, zlib.crc32(hdr_wo) & 0xFFFFFFFF,
        )
        return hdr + dir_pak + (b"\x00" * dir_pad) + bytes(payload)

    # (a) uint32 >= 2**31 overflow in cell chunk -> PbxError (no silent int32 wrap!)
    p_u32_c = tmp_path / "u32_cell.pbx"
    p_u32_c.write_bytes(_pack_custom(2, 10, cell_starts=[0, 2], cell_sizes=[1, 0], cell_gaps=[2**31 + 5], cell_codes=[1]))
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod.read_pbx(p_u32_c)

    # (b) OOB gene index in cell chunk -> PbxError
    p_oob_c = tmp_path / "oob_cell.pbx"
    p_oob_c.write_bytes(_pack_custom(2, 4, cell_starts=[0, 2], cell_sizes=[1, 0], cell_gaps=[4], cell_codes=[1]))
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod.read_pbx(p_oob_c)

    # (c) uint32 >= 2**31 overflow & OOB cell index in gene shard -> PbxError (no SIGSEGV!)
    p_u32_g = tmp_path / "u32_gene.pbx"
    p_u32_g.write_bytes(_pack_custom(
        3, 2, cell_starts=[0, 3], cell_sizes=[0, 0, 0], cell_gaps=[], cell_codes=[],
        gene_starts=[0, 2], gene_sizes=[1, 0], gene_gaps=[2**31 + 5], gene_codes=[1],
    ))
    with pytest.raises(pbx_mod.PbxError):
        with pbx_mod.PbxReader(p_u32_g) as r:
            r.read_counts_csr(force_gene_fallback=True)

    p_oob_g = tmp_path / "oob_gene.pbx"
    p_oob_g.write_bytes(_pack_custom(
        3, 2, cell_starts=[0, 3], cell_sizes=[0, 0, 0], cell_gaps=[], cell_codes=[],
        gene_starts=[0, 2], gene_sizes=[1, 0], gene_gaps=[4], gene_codes=[1],
    ))
    with pytest.raises(pbx_mod.PbxError):
        with pbx_mod.PbxReader(p_oob_g) as r:
            r.read_counts_csr(force_gene_fallback=True)

    # (d) Malformed cell starts table, bad sizes sum, & bad escape length -> PbxError
    p_bad_st = tmp_path / "bad_starts.pbx"
    p_bad_st.write_bytes(_pack_custom(5, 4, cell_starts=[0, 1], cell_sizes=[1], cell_gaps=[0], cell_codes=[1]))
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod.read_pbx(p_bad_st)

    p_bad_sz = tmp_path / "bad_sizes.pbx"
    p_bad_sz.write_bytes(_pack_custom(2, 4, cell_starts=[0, 2], cell_sizes=[2, 0], cell_gaps=[0], cell_codes=[1]))
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod.read_pbx(p_bad_sz)

    p_bad_esc = tmp_path / "bad_esc.pbx"
    p_bad_esc.write_bytes(_pack_custom(2, 4, cell_starts=[0, 2], cell_sizes=[1, 0], cell_gaps=[0], cell_codes=[255], cell_esc=b"\x00\x00"))
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod.read_pbx(p_bad_esc)

    # (e) Complete held-back prefix/basename stripping (cell/rheon_nosrc, cell/branch without source) + gene/svg categories decoding!
    qval_b = np.array([0.01, 0.5, 0.2, 0.8], dtype="<f4").tobytes()
    cat_b = np.array([0, 1, 0, 1], dtype=np.uint8).tobytes()
    dummy_c = np.array([0, 1], dtype="<f4").tobytes()
    p_meta = tmp_path / "held_and_svg.pbx"
    p_meta.write_bytes(_pack_custom(
        2, 4, cell_starts=[0, 2], cell_sizes=[1, 0], cell_gaps=[0], cell_codes=[1],
        extra_blocks=[
            ("cell/rheon_nosrc", [{"name": "rheon_nosrc", "dtype": "f32", "shape": [2], "at": 0, "bytes": 8}], dummy_c, None),
            ("cell/branch", [{"name": "branch", "dtype": "f32", "shape": [2], "at": 0, "bytes": 8}], dummy_c, None),
            (
                "gene/svg",
                [
                    {"name": "qval", "dtype": "f32", "shape": [4], "at": 0, "bytes": len(qval_b)},
                    {"name": "category", "dtype": "u8", "shape": [4], "at": len(qval_b), "bytes": len(cat_b)},
                ],
                qval_b + cat_b,
                {"categories": ["domain_gradient", "background"]},
            ),
        ],
    ))
    d_meta = pbx_mod.read_pbx(p_meta)
    assert "rheon_nosrc" not in d_meta["obs"]
    assert "branch" not in d_meta["obs"]
    assert "flow" not in d_meta["uns"]
    assert list(d_meta["var"]["svg_category"]) == ["domain_gradient", "background", "domain_gradient", "background"]


def test_pbx_post_review_hardening_guards(tmp_path):
    """Verify up-front starts monotonicity, categorical -1/OOB handling, bool-mask slicing, _unshuffle, and reader ownership."""
    from scipy import sparse as _sp
    from nomos import _pbx as pbx_mod

    # (a) _unshuffle non-divisible buffer length -> PbxError
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod._unshuffle(np.zeros(5, dtype=np.uint8), np.dtype("<u4"))

    # (b) Categorical sentinel -1 -> None (not wrapping to last category!) & OOB >= len(categories) -> PbxError
    dec = pbx_mod.PbxReader._decode_categories(np.array([0, -1, 1], dtype=np.int16), ["alpha", "beta"], "cell/test")
    assert dec[0] == "alpha" and dec[1] is None and dec[2] == "beta"
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod.PbxReader._decode_categories(np.array([0, 2], dtype=np.int16), ["alpha", "beta"], "cell/test")
    with pytest.raises(pbx_mod.PbxError):
        pbx_mod.PbxReader._decode_categories(np.array([-2, 0], dtype=np.int16), ["alpha", "beta"], "cell/test")

    # (c) _PbxDataset boolean row & column mask slicing selects exact True obs_names/var_names!
    X_sp = _sp.csr_matrix(np.arange(20, dtype=np.float32).reshape(4, 5))
    ds = pbx_mod._PbxDataset(
        X_sp,
        var_names=["g0", "g1", "g2", "g3", "g4"],
        obs_names=["c0", "c1", "c2", "c3"],
        obs={"grp": np.array(["A", "B", "C", "D"], dtype=object)},
        meta={},
    )
    sub = ds[np.array([False, True, False, True]), np.array([False, False, True, False, True])]
    assert sub.obs_names == ["c1", "c3"]
    assert sub.var_names == ["g2", "g4"]
    assert list(sub.obs["grp"]) == ["B", "D"]
    assert sub.shape == (2, 2)

    # (d) Up-front non-monotonic gene_starts [0, 5, 4] raises PbxError (not NumPy ValueError)!
    p_ok = tmp_path / "ok.pbx"
    _write_synthetic_pbx(p_ok, _sp.csr_matrix(np.eye(4, dtype=np.float32)), ["g0", "g1", "g2", "g3"], {})
    with pbx_mod.PbxReader(p_ok) as rdr:
        # Caller-owned PbxReader stays open after read_pbx() and load_pbx_dataset()
        _ = pbx_mod.read_pbx(rdr)
        assert not rdr._source._fh.closed
        _ = pbx_mod.load_pbx_dataset(rdr)
        assert not rdr._source._fh.closed
        # Mutate directory starts to non-monotonic [0, 5, 4] -> must raise PbxError cleanly!
        rdr.directory["counts"]["genes"]["start"] = [0, 5, 4]
        with pytest.raises(pbx_mod.PbxError):
            rdr.read_counts_csr(force_gene_fallback=True)


def test_pbx_deflate_bomb_prealloc_dos_and_unaligned_sliced_views(tmp_path):
    """T-436: Reject deflate bombs / nnz=10^9 pre-alloc DoS before allocating, and handle unaligned sliced views."""
    import base64, json, struct, zlib
    from nomos import _pbx as pbx_mod
    from nomos._pbx import PbxError, PbxReader

    # (a) Direct _decompress deflate bomb (1 KB compressed zeros claiming small raw_size or huge raw_size)
    comp = zlib.compressobj(level=9, wbits=-15)
    bomb_bytes = comp.compress(b"\x00" * (2 * 1024 * 1024)) + comp.flush()
    assert len(bomb_bytes) < 4096
    with pytest.raises(PbxError):
        pbx_mod._decompress(bomb_bytes, pbx_mod.CODEC_DEFLATE, 10**9)
    with pytest.raises(PbxError):
        pbx_mod._decompress(bomb_bytes, pbx_mod.CODEC_DEFLATE, 1024)

    # (b) Synthetic .pbx header claiming nnz=10^9 inside a 1 KB file: must raise PbxError BEFORE np.empty(10^9)!
    def _write_malicious_pbx(path, directory, payload):
        dir_raw = json.dumps(directory).encode("utf-8")
        c_obj = zlib.compressobj(level=6, wbits=-15)
        dir_pak = c_obj.compress(dir_raw) + c_obj.flush()
        dir_off = 64
        dir_pad = (-len(dir_pak)) % 8
        data_off = dir_off + len(dir_pak) + dir_pad
        file_len = data_off + len(payload)
        dir_crc = zlib.crc32(dir_pak) & 0xFFFFFFFF
        hdr_wo = struct.pack(
            "<8sHHIQIIIIIIQI",
            pbx_mod.MAGIC, 1, 64, 0, int(directory["n_cells"]), int(directory["n_genes"]),
            dir_off, len(dir_pak), len(dir_raw), dir_crc,
            data_off, file_len, data_off,
        )
        hdr = pbx_mod.HEADER.pack(
            pbx_mod.MAGIC, 1, 64, 0, int(directory["n_cells"]), int(directory["n_genes"]),
            dir_off, len(dir_pak), len(dir_raw), dir_crc,
            data_off, file_len, data_off, zlib.crc32(hdr_wo) & 0xFFFFFFFF,
        )
        path.write_bytes(hdr + dir_pak + (b"\x00" * dir_pad) + payload)

    payload = b"\x00" * 64
    mal_dir = {
        "n_cells": 100000, "n_genes": 20000, "quant_lut": [0.0, 1.0], "blocks": {},
        "counts": {
            "dictionary": base64.b64encode(np.array([0.0, 1.0], dtype="<f4").tobytes()).decode("ascii"),
            "cells": {
                "start": [0, 100000], "offset": [0], "size": [len(payload)],
                "raw": [400000 + 50_000_000 * 3], "values": [50_000_000],
                "crc": [zlib.crc32(payload) & 0xFFFFFFFF], "index_width": 2, "codec": pbx_mod.CODEC_DEFLATE,
            }
        },
    }
    p_bomb = tmp_path / "bomb_nnz.pbx"
    _write_malicious_pbx(p_bomb, mal_dir, payload)
    with PbxReader(p_bomb) as rdr:
        with pytest.raises(PbxError):
            rdr.read_counts_csr()

    # Also test impossible 4*rows + nnz*(w+1) > raw_i with modest raw_i!
    mal_dir["counts"]["cells"]["raw"] = [1024]
    p_raw = tmp_path / "bad_minraw.pbx"
    _write_malicious_pbx(p_raw, mal_dir, payload)
    with PbxReader(p_raw) as rdr:
        with pytest.raises(PbxError):
            rdr.read_counts_csr()

    # (c) Unaligned / non-contiguous sliced views X[:, 1::2] and X[1::2, 1::2] across float32, float64, int32!
    rng = np.random.default_rng(4360)
    base_f64 = rng.poisson(2.0, size=(240, 60)).astype(np.float64)
    base_f64[:, 3] = rng.poisson(2.0 + 1.5 * base_f64[:, 1])
    for dt in (np.float32, np.float64, np.int32):
        arr = base_f64.astype(dt)
        view_c = arr[:, 1::2]
        view_rc = arr[1::2, 1::2]
        assert not view_c.flags["C_CONTIGUOUS"] and not view_rc.flags["C_CONTIGUOUS"]
        gs = [f"g{i}" for i in range(view_c.shape[1])]
        f_v = nomos.fit(view_c, gene_names=gs, tf_names=gs[:6], device="cpu", compute_fdr=True)
        f_c = nomos.fit(np.ascontiguousarray(view_c), gene_names=gs, tf_names=gs[:6], device="cpu", compute_fdr=True)
        assert float(np.max(np.abs(f_v.weights - f_c.weights))) <= 1e-12
        assert np.array_equal(f_v.selected, f_c.selected)
        f_v2 = nomos.fit(view_rc, gene_names=gs, tf_names=gs[:6], device="cpu", compute_fdr=True)
        f_c2 = nomos.fit(np.ascontiguousarray(view_rc), gene_names=gs, tf_names=gs[:6], device="cpu", compute_fdr=True)
        assert float(np.max(np.abs(f_v2.weights - f_c2.weights))) <= 1e-12
        assert np.array_equal(f_v2.selected, f_c2.selected)


def test_pbx_duplicate_gene_names_disambiguation(tmp_path, monkeypatch):
    rng = np.random.default_rng(2112)
    n, g = 140, 24
    X = rng.poisson(1.8, size=(n, g)).astype(np.float32)
    X[:, 10] = rng.poisson(1.0 + 2.5 * (X[:, 0] > 2), size=n).astype(np.float32)
    X_csr = sparse.csr_matrix(X)

    # Include Ensembl-style repeated symbols ("Y_RNA" x3, "U6" x2), an empty symbol,
    # a symbol whose plain name collides with "Y_RNA_ENSG0001", and a duplicated gene_id fallback.
    raw_names = [
        "TF0", "TF1", "TF2",
        "Y_RNA", "Y_RNA", "Y_RNA",
        "Y_RNA_ENSG0001",
        "U6", "U6",
        "",
    ] + [f"GENE{i}" for i in range(10, g)]
    raw_ids = [
        "ENSG_TF0", "ENSG_TF1", "ENSG_TF2",
        "ENSG0001", "ENSG0002", "ENSG0002",
        "ENSG_COLLIDE",
        "U6", "U6",
        "ENSG_EMPTY",
    ] + [f"ENSG_{i:04d}" for i in range(10, g)]

    pbx_p = _write_synthetic_pbx(
        tmp_path / "ensembl_dups.pbx",
        X_csr,
        raw_names,
        {"batch": ["B0"] * (n // 2) + ["B1"] * (n - n // 2)},
        gene_ids=raw_ids,
    )

    # Raw read_pbx preserves exact on-disk metadata unchanged.
    raw_d = nomos.read_pbx(pbx_p)
    assert list(raw_d["var"]["gene_name"]) == raw_names
    assert list(raw_d["var"]["gene_id"]) == raw_ids

    # load_pbx_dataset disambiguates ONLY duplicate/empty symbols while keeping unique plain names intact.
    ds = _pbx_mod().load_pbx_dataset(pbx_p)
    expected = [
        "TF0", "TF1", "TF2",
        "Y_RNA_ENSG0001_1", "Y_RNA_ENSG0002", "Y_RNA_ENSG0002_1",
        "Y_RNA_ENSG0001",
        "U6", "U6_1",
        "ENSG_EMPTY",
    ] + [f"GENE{i}" for i in range(10, g)]
    assert ds.var_names == expected
    assert len(set(ds.var_names)) == g

    # Direct nomos.fit(pbx_path) succeeds with plain tf_names and matches explicit CSR fit bit-for-bit.
    res_pbx = nomos.fit(pbx_p, tf_names=["TF0", "TF1", "TF2"], batch_key="batch", device="cpu", compute_fdr=True)
    res_csr = nomos.fit(
        X_csr,
        gene_names=expected,
        tf_names=["TF0", "TF1", "TF2"],
        batch_key=["B0"] * (n // 2) + ["B1"] * (n - n // 2),
        device="cpu",
        compute_fdr=True,
    )
    assert list(res_pbx.gene_names) == expected
    assert list(res_pbx.tf_names) == ["TF0", "TF1", "TF2"]
    assert float(np.max(np.abs(np.asarray(res_pbx.weights) - np.asarray(res_csr.weights)))) == 0.0
    assert float(np.max(np.abs(np.asarray(res_pbx.evalues) - np.asarray(res_csr.evalues)))) == 0.0

    # assign_states and cell_activity also accept duplicate-symbol .pbx directly.
    model = nomos.Nomos(device="cpu")
    model.fit(pbx_p, tf_names=["TF0", "TF1", "TF2"], compute_fdr=False)
    st = model.assign_states(pbx_p)
    act = model.cell_activity(pbx_p)
    assert len(st) == n and act.shape == (n, 3)

    # Mocked panbiota_atlas fast path produces identical disambiguated var_names.
    import pandas as pd
    import types

    class _FakeAnnData:
        def __init__(self):
            self.X = X_csr
            self.var = pd.DataFrame({"gene_name": raw_names, "gene_id": raw_ids}, index=raw_ids)
            self.var_names = pd.Index(raw_ids)
            self.obs = pd.DataFrame({"batch": ["B0"] * (n // 2) + ["B1"] * (n - n // 2)})
            self.obs_names = pd.Index([f"cell_{i}" for i in range(n)])
            self.uns = {"pbx": {"species": "synthetic"}}

    class _FakePbxFile:
        def __init__(self, path):
            self.path = path
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def to_anndata(self):
            return _FakeAnnData()

    fake_mod = types.SimpleNamespace(PbxFile=_FakePbxFile)
    monkeypatch.setitem(sys.modules, "panbiota_atlas", fake_mod)
    ds_fast = _pbx_mod().load_pbx_dataset(pbx_p)
    assert ds_fast.var_names == expected
