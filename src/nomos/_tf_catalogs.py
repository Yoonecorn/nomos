"""Bundled curated human (Lambert et al., Cell 2018) and mouse (MGI/cisTarget) TF catalogs."""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Dict, List, Sequence, Tuple


_HUMAN_ALIASES = frozenset({"human", "homo_sapiens", "hsapiens", "hgnc", "hg38", "hg19", "lambert2018"})
_MOUSE_ALIASES = frozenset({"mouse", "mus_musculus", "mmusculus", "mgi", "mm10", "mm39"})


def _normalize_species(species: str) -> str:
    key = str(species).strip().lower().replace("-", "_").replace(" ", "_")
    if key in _HUMAN_ALIASES:
        return "human"
    if key in _MOUSE_ALIASES:
        return "mouse"
    if key == "auto":
        return "auto"
    raise ValueError(
        f"Unknown TF catalog species {species!r}. Expected 'human', 'mouse', or 'auto' "
        "(or pass an explicit sequence of TF gene names / column indices)."
    )


@lru_cache(maxsize=1)
def _load_human_pairs() -> Tuple[Tuple[str, str], ...]:
    txt = resources.files("nomos").joinpath("_data/human_lambert2018.tsv").read_text(encoding="utf-8")
    pairs = []
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        sym, ens = line.split("\t", 1)
        pairs.append((sym, ens))
    return tuple(pairs)


@lru_cache(maxsize=1)
def _load_mouse_symbols() -> Tuple[str, ...]:
    txt = resources.files("nomos").joinpath("_data/mouse_mgi_tfs.txt").read_text(encoding="utf-8")
    return tuple(line.strip() for line in txt.splitlines() if line.strip())


def load_tf_names(species: str = "human", *, id_type: str = "symbol") -> List[str]:
    """Return a fresh list of bundled transcription factor identifiers.

    Parameters
    ----------
    species : {'human', 'mouse'}
        Curated human TFs (Lambert et al., *Cell* 2018 v1.01, 1,639 TFs) or
        curated mouse TFs (Aerts Lab cisTarget / MGI, 1,860 TFs).
    id_type : {'symbol', 'ensembl'}
        Gene symbol (HGNC for human, MGI for mouse) or Ensembl gene ID (``ENSG...``, human only).
    """
    sp = _normalize_species(species)
    if sp == "auto":
        raise ValueError("load_tf_names() requires an explicit species ('human' or 'mouse'), not 'auto'.")
    id_kind = str(id_type).strip().lower()
    if sp == "human":
        pairs = _load_human_pairs()
        if id_kind == "symbol":
            return [sym for sym, _ in pairs]
        if id_kind == "ensembl":
            return [ens for _, ens in pairs if ens.startswith("ENSG")]
        raise ValueError(f"Unknown id_type {id_type!r}. Expected 'symbol' or 'ensembl'.")
    if id_kind == "symbol":
        return list(_load_mouse_symbols())
    raise ValueError(f"Mouse TF catalog only bundles MGI gene symbols (got id_type={id_type!r}).")


def _match_gene_names(
    gene_names: Sequence[str],
    symbols: Sequence[str],
    ensembl_ids: Sequence[str] = (),
) -> List[str]:
    """Match catalog symbols (or Ensembl IDs with optional .version suffix) preserving input gene order."""
    sym_set = frozenset(symbols)
    matched = [g for g in gene_names if g in sym_set]
    if matched or not ensembl_ids:
        return matched
    ens_set = frozenset(ensembl_ids)
    out = []
    for g in gene_names:
        base = g.split(".", 1)[0] if g.startswith("ENSG") else g
        if base in ens_set:
            out.append(g)
    return out


def resolve_catalog_tfs(species: str, gene_names: Sequence[str]) -> Tuple[List[str], str]:
    """Match a bundled TF catalog ('human', 'mouse', or 'auto') against ``gene_names``."""
    sp = _normalize_species(species)
    if sp == "human":
        pairs = _load_human_pairs()
        syms = [s for s, _ in pairs]
        enss = [e for _, e in pairs]
        return _match_gene_names(gene_names, syms, enss), "human"
    if sp == "mouse":
        return _match_gene_names(gene_names, _load_mouse_symbols()), "mouse"
    # Auto-detect between human and mouse strictly by exact-match count
    pairs = _load_human_pairs()
    h_match = _match_gene_names(gene_names, [s for s, _ in pairs], [e for _, e in pairs])
    m_match = _match_gene_names(gene_names, _load_mouse_symbols())
    if len(h_match) == 0 and len(m_match) == 0:
        return [], "none"
    if len(h_match) >= len(m_match):
        return h_match, "human"
    return m_match, "mouse"
