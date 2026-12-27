"""Build optional CUDA images for an installable NOMOS wheel.

Install the NVIDIA NVRTC library or its Python package, then run this file
before building the wheel. A GPU or CUDA driver is not needed to compile.
The source distribution always contains the CUDA kernel source as well.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src' / 'nomos'


def main():
    driver = runpy.run_path(str(SRC / '_driver.py'))
    lib = driver['_lib']('nvrtc')
    check = driver['_check']
    count = ct.c_int()
    check(lib.nvrtcGetNumSupportedArchs, ct.byref(count))
    archs = (ct.c_int * count.value)()
    check(lib.nvrtcGetSupportedArchs, archs)
    # A cubin for x.y runs directly on all x.z with z >= y. Use the
    # first minor revision in each supported family. Signed int8 matrix
    # kernels need Ampere, so use that as the forward-compatible PTX ISA.
    first = {}
    for arch in sorted(archs):
        if arch >= 70:
            first.setdefault(arch // 10, arch)
    if 8 not in first:
        raise RuntimeError('Building the CUDA images requires a compiler supporting Ampere')
    source = (SRC / '_kernels.cu').read_bytes()
    print('source', hashlib.sha256(source).hexdigest())
    for arch, ptx in [(a, False) for a in first.values()] + [(first[8], True)]:
        target = f'compute{arch}.ptx' if ptx else f'sm{arch}.cubin'
        image = driver['compile_kernel'](source, arch, ptx=ptx)
        path = SRC / ('_kernels_' + target)
        path.write_bytes(image)
        print(path.name, len(image), hashlib.sha256(image).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
