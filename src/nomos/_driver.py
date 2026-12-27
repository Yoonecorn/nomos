"""Minimal CUDA driver bindings for the numerical kernels.

No CUDA library is imported on CPU. Device memory belongs to the primary
context that allocated it, not to the most recently selected device.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import sysconfig
import threading

P, I, L, D = ct.c_void_p, ct.c_int, ct.c_longlong, ct.c_double
ref = ct.byref


def _check(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned status {status}")


@lru_cache(None)
def _lib(name):
    """Use a system library, then the matching NVIDIA Python distribution."""
    if name == 'cuda':
        return ct.WinDLL('nvcuda.dll') if os.name == 'nt' else ct.CDLL('libcuda.so.1')
    candidates = []
    if os.name != 'nt':
        for suffix in ('', '.13', '.12', '.11'):
            candidates.append('lib' + name + '.so' + suffix)
        names = (f'lib{name}.so.*', f'lib{name}.so')
    else:
        names = (name + '64*.dll',)
    roots = dict.fromkeys([Path(sysconfig.get_path('purelib'))] +
                          [Path(v) for v in sys.path if v.endswith('site-packages')])
    for root in roots:
        for pattern in names:
            for directory in ('lib', 'bin'):
                candidates += [str(v) for v in sorted((root/'nvidia').glob(
                    '*/' + directory + '/' + pattern), reverse=True)]
    errors = []
    for path in candidates:
        try:
            return ct.CDLL(path)
        except OSError as exc:
            errors.append(str(exc))
    raise OSError(f"CUDA library {name!r} unavailable: {'; '.join(errors)}")


def compile_kernel(code, capability, *, ptx=False):
    """Compile the complete source for a single target, without any headers."""
    nv = _lib('nvrtc')
    program = P()
    _check(nv.nvrtcCreateProgram, ref(program), code, b'nomos.cu', 0, None, None)
    try:
        arch = ('compute_' if ptx else 'sm_') + str(capability)
        opts = [('--gpu-architecture=' + arch).encode(), b'--std=c++17', b'--fmad=false']
        options = (ct.c_char_p * len(opts))(*opts)
        length = ct.c_size_t()
        if nv.nvrtcCompileProgram(program, len(opts), options):
            _check(nv.nvrtcGetProgramLogSize, program, ref(length))
            text = ct.create_string_buffer(length.value)
            _check(nv.nvrtcGetProgramLog, program, text)
            raise RuntimeError(text.value.decode('utf8', errors='replace'))
        what = 'PTX' if ptx else 'CUBIN'
        _check(getattr(nv, 'nvrtcGet' + what + 'Size'), program, ref(length))
        text = ct.create_string_buffer(length.value)
        _check(getattr(nv, 'nvrtcGet' + what), program, text)
        return text.raw
    finally:
        _check(nv.nvrtcDestroyProgram, ref(program))


def _code_for(arch):
    directory = Path(__file__).parent
    # CUDA cubins are forward-compatible within a compute major version.
    for code in range(arch, 10 * (arch // 10) - 1, -1):
        image = directory / f'_kernels_sm{code}.cubin'
        if image.is_file():
            return image.read_bytes()
    ptx = directory / '_kernels_compute80.ptx'
    if arch >= 80 and ptx.is_file():
        return ptx.read_bytes()
    try:
        return compile_kernel((directory / '_kernels.cu').read_bytes(), arch)
    except OSError as exc:
        raise RuntimeError(
            f'No bundled kernel for sm_{arch} and no CUDA compiler was found. '
            'Install a NOMOS binary wheel or the CUDA NVRTC library.'
        ) from exc


class _Storage:
    __slots__ = ('address', 'nbytes', 'device')

    def __init__(self, device, size):
        self.device, self.nbytes, self.address = device, size, None
        if size:
            ptr = P()
            _check(device.lib.cuMemAllocFromPoolAsync, ref(ptr), ct.c_size_t(size),
                   device.pool, None)
            self.address = ptr.value
            device.current += size
            device.peak = max(device.peak, device.current)

    def __del__(self):
        addr = self.address
        if addr and not sys.is_finalizing() and self.device.pid == os.getpid():
            self.address = None
            dev = self.device
            here = P()
            _check(dev.lib.cuCtxGetCurrent, ref(here))
            changed = here.value != dev.context.value
            if changed:
                _check(dev.lib.cuCtxSetCurrent, dev.context)
            try:
                _check(dev.lib.cuMemFreeAsync, P(addr), None)
                dev.current -= self.nbytes
            finally:
                if changed:
                    _check(dev.lib.cuCtxSetCurrent, here)


class Device:
    """Primary context and isolated stream-ordered pool for one GPU."""
    type = 'cuda'
    native = True

    def __init__(self, index):
        self.index = index
        self.pid = os.getpid()
        self.lib = lib = _lib('cuda')
        self.context, self.ordinal = P(), I()
        self.cache, self.local = {}, threading.local()
        self.current = self.peak = 0
        self.module = P()
        self.pool = P()
        _check(lib.cuInit, 0)
        _check(lib.cuDeviceGet, ref(self.ordinal), index)
        _check(lib.cuDevicePrimaryCtxRetain, ref(self.context), self.ordinal)
        try:
            with self:
                major, minor = I(), I()
                _check(lib.cuDeviceGetAttribute, ref(major), 75, self.ordinal)
                _check(lib.cuDeviceGetAttribute, ref(minor), 76, self.ordinal)
                self.capability = major.value * 10 + minor.value
                sm_count, l2 = I(), I()
                _check(lib.cuDeviceGetAttribute, ref(sm_count), 16, self.ordinal)
                _check(lib.cuDeviceGetAttribute, ref(l2), 38, self.ordinal)
                self.multiprocessors, self.cache_bytes = sm_count.value, l2.value
                cooperative, shared = I(), I()
                _check(lib.cuDeviceGetAttribute, ref(cooperative), 95, self.ordinal)
                _check(lib.cuDeviceGetAttribute, ref(shared), 8, self.ordinal)
                self.cooperative, self.shared_bytes = bool(cooperative.value), shared.value
                # Pool properties: pinned device allocation, no IPC handles,
                # CU_MEM_LOCATION_TYPE_DEVICE and the current device ordinal.
                fields = (I * 64)(1, 0, 1, self.ordinal.value)
                _check(lib.cuMemPoolCreate, ref(self.pool), ref(fields))
        except Exception:
            lib.cuDevicePrimaryCtxRelease(self.ordinal)
            raise

    def __str__(self):
        return 'cuda:' + str(self.index)

    def __enter__(self):
        if self.pid != os.getpid():
            raise RuntimeError('CUDA contexts cannot be inherited across fork')
        prior = P()
        _check(self.lib.cuCtxGetCurrent, ref(prior))
        if prior.value != self.context.value:
            _check(self.lib.cuCtxSetCurrent, self.context)
        if not hasattr(self.local, 'stack'):
            self.local.stack = []
        self.local.stack.append(prior)
        return self

    def __exit__(self, *exc):
        prior = self.local.stack.pop()
        if prior.value != self.context.value:
            _check(self.lib.cuCtxSetCurrent, prior)

    def _set_limit(self, amount):
        _check(self.lib.cuMemPoolSetAttribute, self.pool, 4, ref(ct.c_ulonglong(amount)))

    def info(self):
        with self:
            free, total = ct.c_size_t(), ct.c_size_t()
            _check(self.lib.cuMemGetInfo_v2, ref(free), ref(total))
            return free.value, total.value

    def reserved_peak(self):
        n = ct.c_ulonglong()
        _check(self.lib.cuMemPoolGetAttribute, self.pool, 6, ref(n))
        return n.value

    def synchronize(self):
        _check(self.lib.cuStreamSynchronize, None)

    @contextmanager
    def session(self):
        with self:
            outer = len(self.local.stack) == 1
            if outer:
                self.local.in_session = True
                self._set_limit((1 << 64) - 1)
            try:
                yield self
                self.check_indices()
            finally:
                if outer:
                    self.local.in_session = False
                    self.local.boundary = None
                    try:
                        self._set_limit(0)
                        self.release()
                    except Exception:
                        pass

    def from_array(self, value, dtype=None):
        from ._cuda import as_tensor
        return as_tensor(value, dtype=dtype, device=self)

    def error_word(self):
        storage = getattr(self.local, 'boundary', None)
        if storage is None:
            self.local.boundary = storage = self.allocate(ct.sizeof(I))
            self.zero(storage.address, storage.nbytes)
        self.local.indexed = True
        return P(storage.address)

    def check_indices(self):
        storage = getattr(self.local, 'boundary', None)
        if storage and self.local.indexed:
            word = I()
            _check(self.lib.cuMemcpyDtoH_v2, ref(word), P(storage.address), ct.c_size_t(storage.nbytes))
            self.local.indexed = False
            if word.value:
                self.zero(storage.address, storage.nbytes)
                raise IndexError('Invalid CUDA tensor index')

    def release(self):
        with self:
            self.synchronize()
            _check(self.lib.cuMemPoolTrimTo, self.pool, ct.c_size_t(0))

    def allocate(self, nbytes):
        return _Storage(self, int(nbytes))

    def upload(self, to, source):
        if source.nbytes:
            _check(self.lib.cuMemcpyHtoD_v2, P(to), P(source.ctypes.data), ct.c_size_t(source.nbytes))

    def download(self, dest, address):
        if dest.nbytes:
            _check(self.lib.cuMemcpyDtoH_v2, P(dest.ctypes.data), P(address), ct.c_size_t(dest.nbytes))

    def zero(self, to, size):
        if size:
            _check(self.lib.cuMemsetD8Async, P(to), 0, ct.c_size_t(size), None)

    def function(self, name):
        if name not in self.cache:
            if not self.module.value:
                code = _code_for(self.capability)
                _check(self.lib.cuModuleLoadData, ref(self.module), code)
            fn = P()
            _check(self.lib.cuModuleGetFunction, ref(fn), self.module, name.encode('ascii'))
            self.cache[name] = fn
        return self.cache[name]

    def launch(self, name, grid, block, *params, shared=0):
        if not all(grid):
            return
        fn = self.cache.get(name) or self.function(name)
        params_c = (P * len(params))(*(ct.addressof(v) for v in params))
        _check(self.lib.cuLaunchKernel, fn, *grid, *block, int(shared), None, params_c, None)


_devices = {}
_lock = threading.Lock()


def device(index=0):
    key = os.getpid(), index
    with _lock:
        if key not in _devices:
            _devices[key] = Device(index)
        return _devices[key]


def current():
    ctx=P()
    _check(_lib('cuda').cuCtxGetCurrent,ref(ctx))
    with _lock:
        for (pid,_),dev in _devices.items():
            if pid==os.getpid() and dev.context.value==ctx.value:
                return dev
    raise RuntimeError('No active NOMOS CUDA context')
