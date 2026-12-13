"""Bridge model operators to the in-process Rust CUDA engine."""

import ctypes as C
from collections import Counter

import torch


_CHUNK = C.CFUNCTYPE(C.c_int, C.c_size_t)
_FRAME = C.CFUNCTYPE(C.c_int, C.c_size_t, C.c_size_t)


def _check(status):
    if status:
        raise RuntimeError(f"GB10 engine status {status}")


class GpuEngine:
    def __init__(self, library, ops, policy):
        self.lib = C.CDLL(str(library.resolve()))
        self.ops = C.CDLL(str(ops.resolve()))
        self.policy = policy
        self.calls = Counter()
        self._direct = self.ops.gb10_grouped_bf16
        self._direct.argtypes = [C.c_void_p] * 5 + [C.c_int] * 5 + [C.c_void_p]
        self._direct.restype = C.c_int
        self._launch = C.cast(self._direct, C.c_void_p)
        self.use_queue = True
        v, z, i, u = C.c_void_p, C.c_size_t, C.c_int, C.c_uint64
        signatures = {
            "open": (i, C.POINTER(v)), "close": (None, v),
            "stream": (z, v, z),
            "kv": (i, v, u, z, C.POINTER(u)),
            "gemm": (i, *([v] * 7), *([i] * 5)),
            "run": (i, v, z, _CHUNK, _CHUNK, C.POINTER(C.c_float)),
            "stats": (None, v, C.POINTER(u * 5)),
        }
        for name, (restype, *args) in signatures.items():
            fn = getattr(self.lib, "gb10_engine_" + name)
            fn.argtypes, fn.restype = args, restype
            setattr(self, "_" + name, fn)
        self.engine = v()
        _check(self._open(C.byref(self.engine)))
        self.compute = torch.cuda.ExternalStream(self._stream(self.engine, 0), device=0)
        self.media = torch.cuda.ExternalStream(self._stream(self.engine, 1), device=0)
        self._frames = getattr(self.lib, "gb10_engine_run_frames", None)
        if self._frames is not None:
            self._frames.argtypes = [v, z, _CHUNK, _CHUNK, _FRAME, z, C.c_double, i, C.POINTER(C.c_float)]
            self._frames.restype = i
            self.restore = torch.cuda.ExternalStream(self._stream(self.engine, 2), device=0)

    def close(self):
        self._close(self.engine)
        self.engine = None

    def launch_graph(self, handle):
        if not hasattr(self, "_graph_launch"):
            self._graph_launch = self.lib.gb10_engine_graph_launch
            self._graph_launch.argtypes = [C.c_void_p, C.c_size_t]
            self._graph_launch.restype = C.c_int
        _check(self._graph_launch(self.engine, handle))

    def reserve_kv(self, layer, count, heads, k):
        parts = []
        for half in range(2):
            p = C.c_uint64()
            _check(self._kv(self.engine, id(layer) * 2 + half, count * heads * 128 * 2, C.byref(p)))
            parts.append(torch.ops.gb10_w8a8.borrow_bf16(p.value, count, heads, k))
        return tuple(parts)

    def matmul(self, values, shape):
        m, n, k, g = shape
        if g not in (64, 128) or values[-1].dtype != torch.bfloat16:
            self.calls[("triton", *shape)] += 1
            return False
        choices = self.policy.get("shapes", {})
        variant = choices.get(",".join(map(str, shape)), self.policy.get("default"))
        if variant is None:
            self.calls[("triton", *shape)] += 1
            return False
        ptrs = [x.data_ptr() for x in values]
        if self.use_queue:
            _check(self._gemm(self.engine, self._launch, *ptrs, m, n, k, g, variant))
        else:
            _check(self._direct(*ptrs, m, n, k, g, variant, torch.cuda.current_stream().cuda_stream))
        self.calls[("cuda", *shape)] += 1
        return True

    def stats(self):
        data = (C.c_uint64 * 5)()
        self._stats(self.engine, C.byref(data))
        return list(data)

    def run(self, count, calculate, decode, *, submit=None, lead_s=0.0):
        errors = []

        def bridge(op, callback=_CHUNK):
            @callback
            def execute(*args):
                try:
                    with torch.inference_mode():
                        op(*args)
                    return 0
                except BaseException as exc:
                    errors.append(exc)
                    return -1
            return execute

        elapsed = C.c_float()
        if submit is None:
            status = self._run(self.engine, count, bridge(calculate), bridge(decode), C.byref(elapsed))
        else:
            if self._frames is None:
                raise RuntimeError("Missing frame queue. Rebuild with scripts/build.sh --gb10")
            # Six slots, with adaptive credits. Match the GB10 frame scheduler ABI.
            status = self._frames(self.engine, count, bridge(calculate), bridge(decode),
                                  bridge(submit, _FRAME), 6, lead_s, 1, C.byref(elapsed))
        if errors:
            raise errors[0]
        _check(status)
        return elapsed.value / 1000.0
