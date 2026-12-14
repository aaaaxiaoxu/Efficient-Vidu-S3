"""Stream-bound AscendC kernels for a 256x512 canvas and 117 text tokens."""

import ctypes as C
import struct
from pathlib import Path

import torch

DIR = Path(__file__).resolve().parents[1] / "build" / "lib"
if not __debug__:
    raise RuntimeError("Do not disable tensor assertions for the fixed-shape AscendC kernels.")


class Direct:
    """One NPU stream, fixed BF16 TND query (1536,32,128), 80% top-16."""

    def __init__(self):
        self.lib = C.CDLL(str(DIR / "libvidu_fx12.so"))
        self.fn = self.lib.aclrtlaunch_vidu_fx12
        self.fn.argtypes = [C.c_uint32] + [C.c_void_p] * 17
        self.fn.restype = C.c_uint32
        self.stream = torch.npu.current_stream().npu_stream
        self.out = torch.empty((1536, 32, 128), device="npu", dtype=torch.bfloat16)
        self.lse = torch.empty((1536, 32, 1), device="npu", dtype=torch.float32)
        self.ws = torch.empty(240 << 20, device="npu", dtype=torch.uint8)
        self.cores = getattr(torch.npu.get_device_properties(0), "cube_core_num", 20)
        assert 1 <= self.cores <= 24
        # Fixed layout of BlockSparseAttentionTilingData on the A2 Cube cores.
        unit = 65536 * 3 * self.cores
        stack, group, nz = 4, 12, False
        vals = [
            1,
            32,
            32,
            128,
            128,
            0,
            384,
            384,
            stack,
            128**-0.5,
            384,
            384,
            128,
            128,
            90,
            12,
            0,
            0,
            int(nz),
            int(nz),
            1536,
            11520,
            1,
            1,
            0,
            0,
            0,
            4 * unit,
            2 * unit,
            4 * unit,
            4 * unit,
            self.ws.numel(),
            *([0] * 18),
            group,
            0,
        ]
        raw = struct.pack("<9If2I2Q10I8Q20I", *vals)
        assert len(raw) == 248
        self.tiling = torch.tensor(list(raw), dtype=torch.uint8, device="npu")
        self.tail = [self.tiling.data_ptr()] * 8 + [
            x.data_ptr() for x in (self.out, self.lse, self.ws, self.tiling)
        ]

    def __call__(self, q, k, v, ids):
        assert q.shape == (1536, 32, 128) and k.shape == v.shape == (11520, 32, 128)
        assert ids.shape == (32, 12, 16) and ids.dtype == torch.int32
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert all(x.is_contiguous() and x.device == self.out.device for x in (q, k, v, ids))
        if not getattr(self, "bound", False):
            assert self.stream == torch.npu.current_stream().npu_stream
        rc = self.fn(self.cores, self.stream, q.data_ptr(), k.data_ptr(), v.data_ptr(), ids.data_ptr(), *self.tail)
        if rc:
            raise RuntimeError(rc)
        return self.out


def buffers():
    # All valid tokens are written before first use. The unfilled final tail
    # must be zero because values are multiplied before the reduction.
    pair = [torch.empty((11520, 32, 128), dtype=torch.bfloat16, device="npu") for _ in range(2)]
    for tensor in pair:
        tensor[11406:].zero_()
    return pair


class Rotation:
    def __init__(self, phase, widths):
        lib = C.CDLL(str(DIR / "libvidu_rotate.so"))
        self.fn = lib.aclrtlaunch_vidu_rotate
        self.fn.argtypes = [C.c_uint32] + [C.c_void_p] * 13 + [C.c_uint32] * 2
        self.fn.restype = C.c_uint32
        self.stream = torch.npu.current_stream().npu_stream
        ix = list(range(128))
        sign = [1.0] * 128
        start = 0
        for w in widths:
            m = start + w // 2
            end = start + w
            ix[start:end] = ix[m:end] + ix[start:m]
            sign[start:m] = [-1.0] * (w // 2)
            start = end
        self.offset = (torch.arange(4096).view(32, 128)[:, ix].flatten() * 4).int().npu()
        self.n = phase.tokens
        self.table = torch.cat(
            [phase.cos.view(-1, 128), phase.sin.view(-1, 128) * torch.tensor(sign).npu()], 1
        ).contiguous()
        assert self.table.dtype == torch.float32 and self.table.shape == (self.n, 256)

    def __call__(self, inputs, buf, other, identity, mode):
        n = self.n
        sizes = [512] + [1536] * 6 if mode & 4 else [n] * (1 + (mode & 1))
        assert len(inputs) == len(sizes) and all(
            x.is_contiguous()
            and x.shape == (s, 32, 128)
            and x.dtype == torch.bfloat16
            and x.device == self.table.device
            for x, s in zip(inputs, sizes)
        )
        assert all(
            x.is_contiguous()
            and x.dtype == torch.bfloat16
            and x.device == self.table.device
            and x.shape == (t, 32, 128)
            for x, t in [(buf, 11520 if mode & 2 and not mode & 1 else n), (other, 11520 if mode & 2 else n)]
        )
        assert (
            identity.dtype == torch.float32
            and identity.is_contiguous()
            and identity.numel() == 128
            and identity.device == self.table.device
        )
        if not getattr(self, "bound", False):
            assert self.stream == torch.npu.current_stream().npu_stream
        args = [x.data_ptr() for x in inputs]
        args += [args[0]] * (7 - len(args))
        rc = self.fn(
            40,
            self.stream,
            *args,
            buf.data_ptr(),
            other.data_ptr(),
            self.table.data_ptr(),
            self.offset.data_ptr(),
            identity.data_ptr(),
            n,
            mode,
        )
        if rc:
            raise RuntimeError(rc)


class Rank:
    def __init__(self):
        self.idx = torch.arange(128, dtype=torch.int32, device="npu")
        self.out = torch.empty((32, 12, 16), device="npu", dtype=torch.int32)
        self.fn = C.CDLL(str(DIR / "libvidu_rank.so")).aclrtlaunch_vidu_rank
        self.fn.argtypes = [C.c_uint32] + [C.c_void_p] * 4
        self.fn.restype = C.c_uint32
        self.stream = torch.npu.current_stream().npu_stream

    def __call__(self, x):
        assert (
            x.shape == (32, 12, 80)
            and x.device == self.out.device
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )
        rc = self.fn(32, self.stream, x.data_ptr(), self.out.data_ptr(), self.idx.data_ptr())
        if rc:
            raise RuntimeError(rc)
        return self.out


class Values:
    def __init__(self):
        self.lib = C.CDLL(str(DIR / "libvidu_value.so"))
        self.fn = self.lib.aclrtlaunch_vidu_value
        self.fn.argtypes = [C.c_uint32] + [C.c_void_p] * 17 + [C.c_uint32]
        self.fn.restype = C.c_uint32
        self.stream = torch.npu.current_stream().npu_stream

    def prepare(self, hk, vs, cond, buf):
        # Only position-correct, immutable tensors of one layer and chunk.
        parts = (hk, *vs, *cond.audio, *cond.caption, *buf)
        assert len(vs) == 7 and len(buf) == 2
        assert all(
            x.is_contiguous()
            and x.dtype == torch.bfloat16
            and x.shape == (t, 32, 128)
            and x.device == buf[0].device
            for x, t in zip(parts, (9728, 512, 1536, 1536, 1536, 1536, 1536, 1536, 25, 25, 117, 117, 11520, 11520))
        )
        if not getattr(self, "bound", False):
            assert torch.npu.current_stream().npu_stream == self.stream
        ptrs = [x.data_ptr() for x in parts]
        ret = self.fn(40, self.stream, *ptrs[:8], ptrs[0], ptrs[0], *ptrs[8:], 2)
        if ret:
            raise RuntimeError(ret)

    def current(self, k, v, buf):
        assert k.shape == v.shape == (1536, 32, 128) and k.is_contiguous() and v.is_contiguous()
        assert k.dtype == v.dtype == torch.bfloat16 and k.device == v.device == buf[0].device
        if not getattr(self, "bound", False):
            assert torch.npu.current_stream().npu_stream == self.stream
        d = k.data_ptr()
        ret = self.fn(
            40, self.stream, *([d] * 8), d, v.data_ptr(), *([d] * 4), buf[0].data_ptr(), buf[1].data_ptr(), 0
        )
        if ret:
            raise RuntimeError(ret)


def selected16(q, k, rank, mem, step):
    qm = q.view(12, 128, 32, 128).mean(1)
    if mem is None:
        km = k[1024:11264].view(80, 128, 32, 128).mean(1)
    else:
        if step == 0:
            torch.mean(k[1024:11264].view(80, 128, 32, 128), 1, out=mem)
        else:
            torch.mean(k[9216:11264].view(16, 128, 32, 128), 1, out=mem[64:])
        km = mem
    return rank(torch.bmm(qm.transpose(0, 1), km.permute(1, 2, 0)))


class Split:
    def __init__(self):
        self.fn = C.CDLL(str(DIR / "libvidu_split.so")).aclrtlaunch_vidu_split
        self.fn.argtypes = [C.c_uint32] + [C.c_void_p] * 5 + [C.c_uint32]
        self.fn.restype = C.c_uint32
        self.stream = torch.npu.current_stream().npu_stream

    def __call__(self, x):
        assert (
            x.is_contiguous()
            and x.shape == (1536, 32, 3, 128)
            and x.dtype == torch.bfloat16
            and x.device.type == "npu"
        )
        ys = [torch.empty((1536, 32, 128), device=x.device, dtype=x.dtype) for _ in range(3)]
        rc = self.fn(40, self.stream, x.data_ptr(), *(y.data_ptr() for y in ys), 1536)
        if rc:
            raise RuntimeError(rc)
        return ys


class Attention:
    """One request's rolling video pages and captured audio condition graph."""

    def __init__(self, sparse):
        self.active = False
        self.sparse = sparse
        self.state = None
        self.pages = []
        self.cond_cache = {}
        self.calls = 0
        if not sparse:
            return
        self.memo = {}
        self.ident = {}
        self.split = Split()
        self.pack = Values()
        self.direct = Direct()
        self.order = Rank()
        self.tmp = torch.empty_like(self.direct.out)
        self.zero = torch.zeros(128, device="npu", dtype=torch.float32)
        self.kmean = [torch.empty((80, 32, 128), device="npu", dtype=torch.bfloat16) for _ in range(24)]
        self.seen = [None] * 24

    def begin(self, index):
        self.i = index
        self.active = self.sparse and index >= 7
        self.n = 0
        if self.active:
            assert self.direct.stream == torch.npu.current_stream().npu_stream

    def init_rotors(self, rotations):
        self.rotors = {k: Rotation(v, v.phases.widths) for k, v in rotations.items()}
        self.memo = rotations
        for op in (*self.rotors.values(), self.pack, self.direct, self.order, self.split):
            assert op.stream == self.direct.stream
            op.bound = True

    def history(self, layer, keys, values, cond, identity):
        assert self.seen[layer] is None
        if layer == len(self.pages):
            self.pages.append(buffers())
        if layer not in self.ident:
            self.ident[layer] = identity.float().contiguous()
        buf = self.pages[layer]
        self.rotors["hist"](keys, buf[0], buf[0], self.ident[layer], 14)
        self.pack.prepare(buf[0][:9728], values, cond, buf)
        self.seen[layer] = (self.i, cond)

    def fused(self, layer, q, k, v, cond):
        assert self.seen[layer] == (self.i, cond) and layer == self.n % 24 and self.i >= 7
        buf = self.pages[layer]
        self.rotors["vid"]((q, k), self.tmp, buf[0], self.ident[layer], 11)
        self.pack.current(k, v, buf)
        ids = selected16(self.tmp, buf[0], self.order, self.kmean[layer], self.n // 24)
        out = self.direct(self.tmp, *buf, ids)
        if self.n >= 48:
            self.seen[layer] = None
        self.n += 1
        self.calls += 1
        return out
