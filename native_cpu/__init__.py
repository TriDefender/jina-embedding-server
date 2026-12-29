"""Optional native BF16 kernels for the packed Jina CPU path."""

from __future__ import annotations

import ctypes as ct
import logging
import os
import sys
from functools import lru_cache

import torch
from torch.nn import functional as F

_LOG = logging.getLogger("uvicorn.error")
_PTR = ct.c_void_p
_INT = ct.c_int


class _View(ct.Structure):
    _fields_ = [("data", _PTR), ("batch", _INT), ("head", _INT), ("row", _INT)]

    @classmethod
    def of(cls, x):
        return cls(x.data_ptr(), *x.stride()[:3])


def _plain(t):
    return (
        t.dtype == torch.bfloat16
        and t.device.type == "cpu"
        and t.layout == torch.strided
        and t.is_contiguous()
        and not t.is_neg()
    )


def _packed_ptr(t, n, k):
    # The tested BRGEMM path blocks the output dimension by 64, including
    # the 32- and 96-channel LoRA A matrices. Never reinterpret a dense tensor.
    size = ((n + 63) // 64) * 64 * k * 2
    if (
        t.shape != (n, k)
        or not t.is_mkldnn
        or t.device.type != "cpu"
        or t.dtype != torch.bfloat16
        or torch.ops.mkldnn._nbytes(t) != size
    ):
        raise ValueError("unexpected packed BF16 layout")
    return torch.ops.mkldnn.data_ptr(t)


class Panels(ct.Structure):
    """Borrow the existing oneDNN buffers. No duplicate weight storage."""

    _fields_ = [
        ("main", _PTR),
        ("a", _PTR),
        ("b", _PTR * 3),
        ("k", _INT),
        ("n", _INT),
    ]

    def __init__(self, main, sizes, a=None, bs=()):
        super().__init__()
        self.owners = main, a, tuple(bs)
        self.n, self.k = main.shape
        if (self.k, tuple(sizes)) not in {
            (1024, (2048, 1024, 1024)),
            (2048, (1024,)),
            (1024, (3072, 3072)),
            (3072, (1024,)),
        }:
            raise ValueError("unexpected Qwen3 projection")
        self.main = _packed_ptr(main, sum(sizes), self.k)
        if a is not None:
            self.a = _packed_ptr(a, len(sizes) * 32, self.k)
            for i, (n, w) in enumerate(zip(sizes, bs, strict=True)):
                self.b[i] = _packed_ptr(w, n, 32)


class Workspace:
    """Private to a forward pass. No shared mutable scratch between requests."""

    def __init__(self):
        self.storage = None

    def reserve(self, size):
        if self.storage is None or self.storage.nbytes < size:
            self.storage = torch.empty(size, device="cpu", dtype=torch.uint8)
        return self.storage


class Backend:
    """Stateless, synchronous calls. Retain Python owners of all C++ buffers."""

    def __init__(self, path):
        dll = ct.CDLL(str(path))
        self._attention = dll.jina_attention
        self._attention.argtypes = [_View] * 3 + [_PTR] + [_INT] * 6 + [_PTR, _INT]
        self._attention.restype = _INT
        self._workspace = dll.jina_workspace
        self._workspace.argtypes = [_INT, _INT, _INT]
        self._workspace.restype = _INT
        self._project = dll.jina_project
        self._project.argtypes = [ct.POINTER(Panels), _PTR, _PTR, _INT, _INT]
        self._project.restype = _INT
        self._norm = dll.jina_norm
        self._norm.argtypes = [_PTR] * 3 + [_INT, ct.c_float, _INT]
        self._norm.restype = _INT
        self._rope = dll.jina_rope
        self._rope.argtypes = [_PTR] * 5 + [_INT, _INT, ct.c_float, _INT]
        self._rope.restype = _INT

    def project(self, x, panels):
        rows = x.numel() // panels.k
        if not 1 <= rows <= 128 or x.size(-1) != panels.k or not _plain(x):
            return None
        y = x.new_empty((*x.shape[:-1], panels.n))
        status = self._project(
            panels, x.data_ptr(), y.data_ptr(), rows, torch.get_num_threads()
        )
        return None if status else y

    def norm(self, x, module):
        weight = module.weight
        if (
            x.size(-1) == 1024
            and weight.shape == (1024,)
            and _plain(x)
            and _plain(weight)
        ):
            out = torch.empty_like(x)
            status = self._norm(
                x.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                x.numel() // 1024,
                module.variance_epsilon,
                torch.get_num_threads(),
            )
            if not status:
                return out
        return module(x)

    def rotate(self, qkv, q_norm, k_norm, rope):
        """Normalize and rotate Q and K in the fresh, private projection buffer."""
        qw, kw = q_norm.weight, k_norm.weight
        cos, sin = rope
        if (
            qkv.ndim != 3
            or qkv.size(-1) != 4096
            or qw.shape != (128,)
            or kw.shape != (128,)
            or q_norm.variance_epsilon != k_norm.variance_epsilon
            or cos.shape != (1, qkv.size(1), 128)
            or sin.shape != cos.shape
            or not all(_plain(t) for t in (qkv, qw, kw, cos, sin))
        ):
            return False
        status = self._rope(
            qkv.data_ptr(),
            qw.data_ptr(),
            kw.data_ptr(),
            cos.data_ptr(),
            sin.data_ptr(),
            qkv.numel() // 4096,
            cos.size(1),
            q_norm.variance_epsilon,
            torch.get_num_threads(),
        )
        return not status

    def attention(self, q, k, v, prefix=0, width=None, workspace=None):
        """Causal SDPA on query rows [prefix, prefix + qlen), or None to fall back."""
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return None
        batch, heads, length, dim = q.shape
        if width is None:
            width = k.size(2)
        if (
            heads != 16
            or dim != 128
            or not 1 <= batch <= 1024
            or not 16 <= width <= 8192
            or not 0 <= prefix < prefix + length <= k.size(2) <= width
            or k.shape != (batch, 8, k.size(2), 128)
            or k.shape != v.shape
        ):
            return None
        for x in (q, k, v):
            if (
                x.device.type != "cpu"
                or x.dtype != torch.bfloat16
                or x.layout != torch.strided
                or x.stride(-1) != 1
                or min(x.stride()) < 0
                or max(x.stride()) >= 1 << 31
                or x.stride(2) >= 1 << 18
                or x.is_neg()
            ):
                return None
        # PyTorch uses scalar exp for a partial final 16-column vector. Only
        # queries that actually see one of those keys need that reference path.
        rows = length
        if prefix + length > width // 16 * 16:
            tile = 32 if width < 192 else 64 if width < 768 else 256
            # Preserve the short GEMM variant for a partial final query tile.
            tail = min(width % tile, 16)
            rows = width - tail - prefix
        if rows <= 0:
            return None
        threads = min(64, torch.get_num_threads())
        size = self._workspace(batch, prefix + rows, threads)
        scratch = (workspace or Workspace()).reserve(size)
        dst = torch.empty((batch, length, heads, dim), device="cpu", dtype=q.dtype)
        status = self._attention(
            _View.of(q),
            _View.of(k),
            _View.of(v),
            dst.data_ptr(),
            batch,
            rows,
            prefix,
            width,
            length,
            threads,
            scratch.data_ptr(),
            scratch.nbytes,
        )
        if status:
            return None
        dst = dst.transpose(1, 2)
        if rows < length:
            padding = width - k.size(2)
            if padding:
                k, v = (F.pad(t, (0, 0, 0, padding)) for t in (k, v))
            queries = q[:, :, rows:]
            if width > prefix + length:
                queries = F.pad(queries, (0, 0, 0, width - prefix - length))
            mask = None
            if tail > 1:
                mask = torch.full(
                    (tail, width), -torch.inf, device="cpu", dtype=torch.float32
                ).triu_(prefix + rows + 1)
            dst[:, :, rows:] = (
                torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(
                    queries, k, v, attn_mask=mask, is_causal=False
                )[0][:, :, : length - rows]
            )
        return dst

    @torch.inference_mode()
    def check(self):
        """Check reduction order and GQA against this process's actual ATen."""
        gen = torch.Generator(device="cpu").manual_seed(384751)
        for width, prefix, crop in ((143, 96, 13), (259, 0, 0), (529, 0, 0)):
            q, k, v = (
                torch.randn(1, width, h, 128, generator=gen, device="cpu")
                .bfloat16()
                .transpose(1, 2)
                for h in (16, 8, 8)
            )
            end = width - crop
            ref = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )[:, :, prefix:end]
            result = self.attention(
                q[:, :, prefix:end], k[:, :, :end], v[:, :, :end], prefix, width
            )
            if result is None or not torch.equal(result, ref):
                raise RuntimeError(f"BF16 attention check failed at {width} tokens")


def supported():
    """The reference reductions and oneDNN blocking are build-dependent."""
    if (
        sys.platform != "win32"
        or torch.__version__ != "2.11.0+cpu"
        or torch.version.git_version != "70d99e998b4955e0049d13a98d77ae1b14db1f45"
    ):
        return False
    caps = torch.cpu.get_capabilities()
    features = (
        "avx512_bf16",
        "avx512_f",
        "avx512_bw",
        "avx512_vl",
        "avx512_dq",
        "fma3",
    )
    return (
        caps.get("cpu_name") == "AMD Ryzen 9 9900X"
        and all(caps.get(f) for f in features)
        and torch.backends.cpu.get_cpu_capability() == "AVX512"
    )


@lru_cache(maxsize=1)
def _load():
    from .build import library_path

    path = library_path()
    if not path.exists():
        _LOG.info("Jina native DLL missing. Using packed PyTorch kernels.")
        return None
    backend = Backend(path)
    backend.check()
    _LOG.info("Jina native BF16 self-test passed (%s)", path.name)
    return backend


def configure():
    """Return (use compact queries, optional native backend). No runtime build."""
    mode = os.getenv("JINA_CPU_NATIVE", "0").strip().lower()
    if mode not in {"1", "true", "on", "torch"}:
        return False, None
    try:
        if not supported():
            _LOG.warning(
                "Jina native kernels unavailable for this CPU or PyTorch build"
            )
            return False, None
        if mode == "torch":
            return True, None
        backend = _load()
        return backend is not None, backend
    except (OSError, AttributeError, RuntimeError, ValueError, ct.ArgumentError) as exc:
        _LOG.warning("Jina native kernels disabled, using packed PyTorch: %s", exc)
        return False, None
