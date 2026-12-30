"""Zero-dependency reader for PBX v1 (.pbx) single-cell files and HTTP(S) URLs.

Delegates to ``panbiota_atlas.PbxFile`` when installed, and otherwise implements
the exact PBX1 v1 binary specification using only Python's standard library
(``zlib``, ``struct``, ``json``, ``base64``, ``urllib.request``, ``tempfile``)
plus ``numpy`` and ``scipy.sparse`` (with optional ``compression.zstd`` or
``zstandard`` and automatic deflate-raw gene-shard fallback).
"""
from __future__ import annotations

import base64
import json
import os
import struct
import tempfile
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "flow", "branch", "fates",
    "fate_entropy", "cyclic_phase", "growth_rate",
})
_HELD_BACK_BASENAMES = frozenset(name.rsplit("/", 1)[-1] for name in HELD_BACK_BLOCKS)


def _is_held_back_name(name: str, source: str = "") -> bool:
    base = name.rsplit("/", 1)[-1]
    src_base = source.rsplit("/", 1)[-1] if source else ""
    if (
        name in HELD_BACK_BLOCKS
        or base in _HELD_BACK_BASENAMES
        or f"cell/{base}" in HELD_BACK_BLOCKS
    ):
        return True
    return (
        name.startswith(_HELD_BACK_PREFIXES)
        or base.startswith(_HELD_BACK_PREFIXES)
        or (bool(source) and (source.startswith(_HELD_BACK_PREFIXES) or src_base.startswith(_HELD_BACK_PREFIXES)))
    )


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when ``obj`` is a ``.pbx`` path, ``.pbx`` HTTP(S) URL, or PBX1 file."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


_RFC1951_MAX_RATIO = 1032


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Invalid negative uncompressed PBX block size: {raw_size}")
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        if raw_size > len(data) * _RFC1951_MAX_RATIO + 64:
            raise PbxError(
                f"PBX deflate block declares impossible expansion: raw={raw_size} from {len(data)} bytes"
            )
        decomp = zlib.decompressobj(-15)
        try:
            out = decomp.decompress(data, raw_size + 1)
            if not decomp.eof:
                tail = decomp.flush(1)
                if tail or not decomp.eof:
                    raise PbxError(f"PBX deflate stream exceeds declared raw size {raw_size}")
        except zlib.error as exc:
            raise PbxError(f"Corrupt PBX deflate stream: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            d_z = _py_zstd.ZstdDecompressor()
            out = d_z.decompress(data, max_length=raw_size + 1)
            if not d_z.eof:
                raise PbxError(f"PBX zstd stream exceeds declared raw size {raw_size}")
        except PbxError:
            raise
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    if buf.size % w != 0:
        raise PbxError(f"Corrupt shuffled buffer length {buf.size} not divisible by item size {w}")
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', 'array')}: slice [{at}:{at + size}] exceeds raw block length {len(raw)}")
    if spec["dtype"] == "utf8":
        n = int(spec["shape"][0])
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    dt = np.dtype(DTYPES[spec["dtype"]])
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(spec["shape"]).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid PBX shard parameters: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated PBX shard: need >= {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.int64)) != nnz:
        raise PbxError(f"PBX shard row-size sum {int(sizes.sum(dtype=np.int64))} != nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    esc_mask = codes == ESCAPE
    n_esc = int(np.count_nonzero(esc_mask))
    tail_bytes = b.size - (q + nnz)
    if tail_bytes != 4 * n_esc:
        raise PbxError(f"Corrupt PBX shard escape payload: expected {4 * n_esc} bytes, got {tail_bytes}")
    if n_esc:
        values[esc_mask] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    """HTTP(S) Range reader with automatic TemporaryDirectory fallback when Range is ignored."""

    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._local: _FileSource | None = None

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if self._local is not None:
            return self._local.read(offset, length)
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            status = getattr(resp, "status", 200)
            if status == 206:
                cr = resp.headers.get("Content-Range") if hasattr(resp, "headers") and resp.headers else None
                if cr is not None:
                    # Expected format: "bytes <start>-<end>/<total>"
                    parts = cr.strip().split()
                    if len(parts) != 2 or parts[0].lower() != "bytes" or "-" not in parts[1]:
                        raise PbxError(f"Malformed HTTP 206 Content-Range header: {cr!r}")
                    span = parts[1].split("/", 1)[0]
                    start_s, end_s = span.split("-", 1)
                    try:
                        r_start, r_end = int(start_s), int(end_s)
                    except ValueError as exc:
                        raise PbxError(f"Malformed HTTP 206 Content-Range span: {cr!r}") from exc
                    if r_start != offset or r_end < r_start:
                        raise PbxError(f"HTTP 206 Content-Range mismatch: requested {offset}, got {cr!r}")
                chunk = resp.read()
                if len(chunk) > length or (offset > 0 and len(chunk) != length):
                    raise PbxError(f"HTTP 206 byte-length mismatch: requested {length}, got {len(chunk)}")
                return chunk
            # Server ignored Range header (HTTP 200): spool full response into a TemporaryDirectory once.
            self._tmpdir = tempfile.TemporaryDirectory(prefix="nomos_pbx_")
            dst = os.path.join(self._tmpdir.name, "input.pbx")
            with open(dst, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            self._local = _FileSource(dst)
            return self._local.read(offset, length)

    def close(self) -> None:
        if self._local is not None:
            self._local.close()
            self._local = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


class PbxReader:
    """Lightweight reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source = _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if (
                self.file_length < HEADER_LENGTH
                or dir_offset < HEADER_LENGTH
                or dir_length <= 0
                or dir_offset + dir_length > self.file_length
                or self.data_offset < dir_offset + dir_length
                or self.data_offset > self.file_length
            ):
                raise PbxError("PBX header offsets exceed file_length or are out of bounds")
            if isinstance(self._source, _FileSource):
                actual_len = os.path.getsize(self._source.path)
                if actual_len < self.file_length:
                    raise PbxError(f"Truncated PBX file: {actual_len} < header file_length {self.file_length}")
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            if isinstance(self.meta.get("flow"), dict):
                self.meta.pop("flow", None)
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if not _is_held_back_name(str(b["name"]), str(b.get("source", "")))
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                d = np.frombuffer(base64.b64decode(c["dictionary"]), "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.file_length:
            raise PbxError(f"PBX read out of bounds: offset={offset}, size={size}, file_length={self.file_length}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    def _validate_shard_table(self, t: dict[str, Any], expected_end: int, label: str) -> int:
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        if width not in (2, 4):
            raise PbxError(f"Invalid {label} index_width {width}")
        if (
            not starts
            or int(starts[0]) != 0
            or int(starts[-1]) != expected_end
            or any(int(starts[k + 1]) < int(starts[k]) for k in range(len(starts) - 1))
        ):
            raise PbxError(f"Malformed {label} starts table")
        n_shards = len(starts) - 1
        vals = t["values"]
        raws = t["raw"]
        sizes = t["size"]
        if len(vals) != n_shards or len(raws) != n_shards or len(sizes) != n_shards:
            raise PbxError(f"Mismatched {label} directory array lengths")
        total_nnz = 0
        for i in range(n_shards):
            rows_i = int(starts[i + 1]) - int(starts[i])
            nnz_i = int(vals[i])
            raw_i = int(raws[i])
            comp_i = int(sizes[i])
            if nnz_i < 0 or raw_i < 0 or comp_i < 0:
                raise PbxError(f"Negative {label} directory entry at shard {i}")
            min_raw = 4 * rows_i + nnz_i * (width + 1)
            if min_raw > raw_i:
                raise PbxError(
                    f"Corrupt {label} shard {i}: declared nnz={nnz_i} requires >= {min_raw} bytes > raw={raw_i}"
                )
            if codec == CODEC_DEFLATE and raw_i > comp_i * _RFC1951_MAX_RATIO + 64:
                raise PbxError(
                    f"Corrupt {label} shard {i}: impossible deflate expansion raw={raw_i} from {comp_i} bytes"
                )
            total_nnz += nnz_i
        if total_nnz > self.n_cells * self.n_genes:
            raise PbxError(f"Corrupt {label} total_nnz={total_nnz} exceeds dense matrix size")
        return total_nnz

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        self._validate_shard_table(t, self.n_cells, "cell-chunk")
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            if b < a:
                raise PbxError(f"Non-monotonic cell chunk {i}: {a}..{b}")
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut)
            if idx.size and (int(idx.max()) >= self.n_genes or int(idx.max()) >= 2**31):
                raise PbxError(f"Out-of-bounds gene index in cell chunk {i}")
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full ``(n_cells, n_genes)`` float32 ``scipy.sparse.csr_matrix``."""
        from scipy import sparse

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            total_nnz = self._validate_shard_table(t_cells, self.n_cells, "cell-chunk")
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            if pos != total_nnz:
                raise PbxError(f"Cell-chunk nnz mismatch: unpacked {pos} != {total_nnz}")
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        t_genes = c["genes"]
        total_nnz = self._validate_shard_table(t_genes, self.n_genes, "gene-shard")
        starts = t_genes["start"]
        width = int(t_genes["index_width"])
        codec = int(t_genes["codec"])
        g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
        g_indptr[0] = 0
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            if b < a:
                raise PbxError(f"Non-monotonic gene shard {i}: {a}..{b}")
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut)
            if idx.size and (int(idx.max()) >= self.n_cells or int(idx.max()) >= 2**31):
                raise PbxError(f"Out-of-bounds cell index in gene shard {i}")
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
            g_data[pos : pos + nnz] = vals
            pos += nnz
        if pos != total_nnz:
            raise PbxError(f"Gene-shard nnz mismatch: unpacked {pos} != {total_nnz}")
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    @staticmethod
    def _decode_categories(codes: np.ndarray, categories: list[Any], name: str) -> np.ndarray:
        arr = np.asarray(codes)
        if not np.issubdtype(arr.dtype, np.integer):
            raise PbxError(f"Non-integer categorical codes in {name}: {arr.dtype}")
        n_cat = len(categories)
        if arr.size:
            c_min = int(arr.min())
            c_max = int(arr.max())
            if c_min < -1 or c_max >= n_cat:
                raise PbxError(
                    f"Out-of-range categorical code in {name}: min={c_min}, max={c_max}, n_categories={n_cat}"
                )
        cat_arr = np.asarray(categories, dtype=object)
        out = np.empty(arr.shape, dtype=object)
        valid = arr >= 0
        if np.any(valid):
            out[valid] = cat_arr[arr[valid]]
        if not np.all(valid):
            out[~valid] = None
        return out

    def to_dict(self, *, load_counts: bool = True) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = self._decode_categories(arr, b["categories"], f"cell/{col}")
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            var["svg_category"] = (
                self._decode_categories(svg["category"], cats, "gene/svg") if cats is not None else svg["category"]
            )
        return {
            "X": self.read_counts_csr() if load_counts else None,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (self.n_cells, self.n_genes),
        }


class _PbxDataset:
    """Lightweight AnnData-compatible wrapper over a loaded .pbx file (zero anndata dependency)."""

    def __init__(
        self,
        X: Any,
        var_names: list[str],
        obs_names: list[str],
        obs: dict[str, Any],
        meta: dict[str, Any],
    ):
        self.X = X
        self.var_names = list(var_names)
        self.obs_names = list(obs_names)
        self.obs = obs
        self.uns = {"pbx": meta}
        self.shape = X.shape

    def __getitem__(self, key: Any) -> "_PbxDataset":
        if isinstance(key, tuple) and len(key) == 2:
            row_idx, col_idx = key
            if not isinstance(row_idx, slice):
                r_arr = np.asarray(row_idx)
                if r_arr.dtype == bool:
                    row_idx = np.flatnonzero(r_arr)
            if not isinstance(col_idx, slice):
                c_arr = np.asarray(col_idx)
                if c_arr.dtype == bool:
                    col_idx = np.flatnonzero(c_arr)
            X_sub = self.X[row_idx, col_idx] if (isinstance(row_idx, slice) or isinstance(col_idx, slice)) else self.X[row_idx, :][:, col_idx]
            if isinstance(col_idx, slice):
                v_sub = self.var_names[col_idx]
            else:
                v_sub = [self.var_names[int(j)] for j in col_idx]
            if isinstance(row_idx, slice):
                o_sub = self.obs_names[row_idx]
                obs_sub = {k: v[row_idx] for k, v in self.obs.items()}
            else:
                o_sub = [self.obs_names[int(i)] for i in row_idx]
                obs_sub = {k: np.asarray(v)[row_idx] for k, v in self.obs.items()}
            return _PbxDataset(X_sub, v_sub, o_sub, obs_sub, self.uns["pbx"])
        raise TypeError(f"Unsupported _PbxDataset index: {type(key).__name__}")


def _disambiguate_gene_names(
    names: list[str],
    ids: list[str] | None = None,
) -> list[str]:
    """Make duplicate or empty .pbx gene symbols unique while keeping unique plain names unchanged."""
    n = len(names)
    clean_names = ["" if x is None else str(x).strip() for x in names]
    if len(set(clean_names)) == n and "" not in clean_names:
        return clean_names
    clean_ids = (
        ["" if x is None else str(x).strip() for x in ids]
        if ids is not None and len(ids) == n
        else None
    )
    counts: dict[str, int] = {}
    for nm in clean_names:
        counts[nm] = counts.get(nm, 0) + 1
    used = {nm for nm, c in counts.items() if c == 1 and nm != ""}
    out: list[str] = []
    for idx, nm in enumerate(clean_names):
        if nm != "" and counts[nm] == 1:
            out.append(nm)
            continue
        gid = clean_ids[idx] if clean_ids is not None else ""
        if nm == "":
            base = gid if gid else f"gene_{idx}"
        elif gid and gid != nm:
            base = f"{nm}_{gid}"
        else:
            base = nm
        cand = base
        suffix = 1
        while cand == "" or cand in used:
            cand = f"{base}_{suffix}"
            suffix += 1
        used.add(cand)
        out.append(cand)
    return out


def _load_via_panbiota(source: str | os.PathLike[str]) -> _PbxDataset | None:
    s = os.fspath(source)
    if s.lower().startswith(("http://", "https://")):
        return None
    try:
        from panbiota_atlas import PbxFile  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        with PbxFile(s) as pf:
            a = pf.to_anndata()
        raw_names = list(a.var["gene_name"]) if "gene_name" in a.var else list(a.var_names)
        raw_ids = list(a.var["gene_id"]) if "gene_id" in a.var else (list(a.var_names) if "gene_name" in a.var else None)
        gnames = _disambiguate_gene_names(raw_names, raw_ids)
        obs = {
            c: np.asarray(a.obs[c], dtype=object)
            for c in a.obs.columns
            if not _is_held_back_name(str(c))
        }
        meta = dict(a.uns.get("pbx", {})) if hasattr(a, "uns") else {}
        if isinstance(meta.get("flow"), dict):
            meta.pop("flow", None)
        return _PbxDataset(a.X.tocsr(), gnames, list(map(str, a.obs_names)), obs, meta)
    except Exception:
        return None


def read_pbx(source: str | os.PathLike[str] | PbxReader) -> dict[str, Any]:
    """Read a ``.pbx`` path, URL, or caller-owned ``PbxReader`` (left open) into a plain dict."""
    if isinstance(source, PbxReader):
        return source.to_dict(load_counts=True)
    with PbxReader(source) as r:
        return r.to_dict(load_counts=True)


def load_pbx_dataset(source: str | os.PathLike[str] | PbxReader) -> _PbxDataset:
    """Load a ``.pbx`` path, URL, or caller-owned ``PbxReader`` (left open) into a ``_PbxDataset``."""
    if isinstance(source, PbxReader):
        d = source.to_dict(load_counts=True)
    else:
        fast = _load_via_panbiota(source)
        if fast is not None:
            return fast
        d = read_pbx(source)
    raw_names = d["var"].get("gene_name")
    raw_ids = d["var"].get("gene_id")
    n_genes = int(d["shape"][1])
    if raw_names is not None and len(raw_names) == n_genes:
        gnames = _disambiguate_gene_names(
            list(raw_names),
            list(raw_ids) if raw_ids is not None and len(raw_ids) == n_genes else None,
        )
    elif raw_ids is not None and len(raw_ids) == n_genes:
        gnames = _disambiguate_gene_names(list(raw_ids), None)
    else:
        gnames = [f"gene_{i}" for i in range(n_genes)]
    return _PbxDataset(
        X=d["X"],
        var_names=gnames,
        obs_names=list(map(str, d["barcodes"])),
        obs=dict(d["obs"]),
        meta=dict(d["uns"].get("pbx", {})),
    )


def maybe_load_pbx(data: Any) -> Any:
    """If ``data`` is a ``.pbx`` path, URL, or ``PbxReader``, load it; otherwise return ``data`` unchanged."""
    if is_pbx_source(data):
        return load_pbx_dataset(data)
    return data
