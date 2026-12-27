"""Reproducible consistent structured rank-6 sparse CSR scaling benchmark (10k -> 1,000,000 cells)."""
from __future__ import annotations

import argparse
import gc
import resource
import subprocess
import threading
import time
import numpy as np
import scipy.sparse as sp
import nomos
from nomos._backend import resolve_device


def make_structured_sparse_counts(N: int, G: int = 2000, K: int = 6, seed: int = 42):
    """Consistent low-rank latent-program sparse Poisson CSR matrix at all cell counts."""
    rng = np.random.default_rng(seed)
    L = rng.normal(0, 0.5, size=(G, K)).astype(np.float32)
    chunk = 25_000
    blocks = []
    for s in range(0, N, chunk):
        b = min(chunk, N - s)
        H = rng.normal(0, 1, size=(b, K)).astype(np.float32)
        rate = np.exp(np.clip(H @ L.T - 2.6, -5.0, 2.5))
        blocks.append(sp.csr_matrix(rng.poisson(rate).astype(np.float32)))
    return sp.vstack(blocks, format="csr")


def _host_peak_mib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _gpu_used_mib(ordinal: int = 0) -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={ordinal}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="NOMOS sparse CSR scaling benchmark (PyTorch-free).")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 50_000, 250_000, 1_000_000], help="Cell counts.")
    ap.add_argument("--genes", type=int, default=2000, help="Gene count.")
    ap.add_argument("--tfs", type=int, default=150, help="Regulator count.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = ap.parse_args()

    dev = resolve_device(args.device)
    is_gpu = getattr(dev, "type", "cpu") == "cuda"
    ordinal = int(getattr(dev, "index", 0))
    dev_label = f"cuda:{ordinal}" if is_gpu else "cpu"

    G, T = args.genes, min(args.tfs, args.genes)
    tfs = list(range(T))
    # Warmup
    _ = nomos.Nomos(device=args.device, seed=args.seed).fit(
        make_structured_sparse_counts(min(2000, max(args.sizes)), min(200, G), seed=0),
        tf_names=list(range(min(20, T))),
    )
    for N in args.sizes:
        X = make_structured_sparse_counts(N, G=G, K=6, seed=args.seed)
        peak_vram = [0.0]
        stop = threading.Event()
        if is_gpu:
            with dev:
                base_free, total_b = dev.info()
            peak_vram[0] = max(_gpu_used_mib(ordinal), (total_b - base_free) / (1024.0 ** 2))

            def _poll():
                while not stop.is_set():
                    v = _gpu_used_mib(ordinal)
                    if v > peak_vram[0]:
                        peak_vram[0] = v
                    time.sleep(0.05)

            th = threading.Thread(target=_poll, daemon=True)
            th.start()
        t0 = time.perf_counter()
        res = nomos.Nomos(device=args.device, seed=args.seed).fit(X, tf_names=tfs, compute_fdr=True)
        dt = time.perf_counter() - t0
        if is_gpu:
            stop.set()
            th.join()
            with dev:
                end_free, total_b = dev.info()
            vram_mib = max(peak_vram[0], (total_b - end_free) / (1024.0 ** 2))
        else:
            vram_mib = 0.0
        host_mib = _host_peak_mib()
        print(
            f"N={N:>9,d} x G={G} (T={T}) | {dev_label}: {dt:6.2f}s | host_RAM={host_mib:6.1f} MiB "
            f"| peak_VRAM={vram_mib:6.1f} MiB | dim={res.diagnostics.get('dim', 0)} "
            f"| calls={int(res.selected.sum()) if res.selected is not None else 0} | finite={bool(np.isfinite(res.weights).all())}"
        )
        del X, res
        gc.collect()


if __name__ == "__main__":
    main()
