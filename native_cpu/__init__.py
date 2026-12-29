"""Optional native BF16 kernels for the packed Jina CPU path."""

from __future__ import annotations

import ctypes as ct
import logging
import os
import sys
import weakref
from functools import lru_cache

import torch
from torch.nn import functional as F

_LOG = logging.getLogger("uvicorn.error")
_PTR = ct.c_void_p
_INT = ct.c_int
MAX_CCD_WIDTH = 1024


class _View(ct.Structure):
    _fields_ = [("data", _PTR), ("batch", _INT), ("head", _INT), ("row", _INT)]

    @classmethod
    def of(cls, x):
        return cls(x.data_ptr(), *x.stride()[:3])


def _attention_view(x):
    return (
        x.device.type == "cpu"
        and x.dtype == torch.bfloat16
        and x.layout == torch.strided
        and x.stride(-1) == 1
        and min(x.stride()) >= 0
        and max(x.stride()) < 1 << 31
        and x.stride(2) < 1 << 18
        and not x.is_neg()
    )


class Prefix(ct.Structure):
    """Read-only template views. Keep the underlying tensors alive."""

    _fields_ = [
        ("k", _View),
        ("v", _View),
        ("suffix_k", _View),
        ("suffix_v", _View),
        ("common", _INT),
        ("limit", _INT),
    ]

    def __init__(self, base, suffix=None):
        super().__init__()
        self.owners = base, suffix
        for kv in (base, suffix):
            if kv is None:
                continue
            k, v = kv
            if (
                k.ndim != 4
                or k.shape != (1, 8, k.size(2), 128)
                or k.shape != v.shape
                or not all(_attention_view(t) for t in kv)
            ):
                raise ValueError("invalid K/V template")
        self.k, self.v = map(_View.of, base)
        self.common = self.limit = base[0].size(2)
        if suffix is not None:
            self.suffix_k, self.suffix_v = map(_View.of, suffix)
            self.limit += suffix[0].size(2)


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


class _Segments(ct.Structure):
    _fields_ = [("panels", _PTR * 4), ("end", _INT * 4), ("count", _INT)]


class Adapters:
    """Request-local row boundaries, including one pooled row per request."""

    def __init__(self, names, lengths):
        self.names = tuple(names)
        if not 2 <= len(names) <= 4 or len(lengths) != len(names) or min(lengths) < 2:
            raise ValueError("expected two to four multi-token sequences")
        self.tokens = _Segments()
        self.pooled = _Segments()
        self.tokens.count = self.pooled.count = len(names)
        total = 0
        for i, length in enumerate(lengths):
            total += length
            self.tokens.end[i] = total
            self.pooled.end[i] = i + 1

    def project(self, backend, x, panels, **kwargs):
        spec = self.pooled if x.size(1) == len(self.names) else self.tokens
        for i, name in enumerate(self.names):
            spec.panels[i] = ct.addressof(panels[name])
        result = backend.project(x, panels[self.names[0]], segments=spec, **kwargs)
        if result is None:
            raise RuntimeError("unsupported mixed LoRA projection")
        return result


class Workspace:
    """Private to a forward pass. No shared mutable scratch between requests."""

    def __init__(self):
        self.storage = None

    def reserve(self, size):
        if self.storage is None or self.storage.nbytes < size:
            self.storage = torch.empty(size, device="cpu", dtype=torch.uint8)
        return self.storage


class _Pool:
    """Layout and counters for the existing OpenMP pool, shared by both models."""

    def __init__(self, dll):
        create = dll.jina_create
        create.argtypes, create.restype = [], _PTR
        destroy = dll.jina_destroy
        destroy.argtypes, destroy.restype = [_PTR], None
        self._location = dll.jina_location
        self._location.argtypes, self._location.restype = [_PTR, _INT], _INT
        self._counter = dll.jina_count
        self._counter.argtypes, self._counter.restype = [_PTR, _INT], ct.c_uint64
        self.ptr = create()
        if not self.ptr:
            raise RuntimeError(
                "expected two six-core L3 groups and a fixed 12-thread OpenMP team"
            )
        self._cleanup = weakref.finalize(self, destroy, self.ptr)
        if -1 in self.locations():
            raise RuntimeError("incomplete worker layout")
        # SiLU's input and output are both BF16. Use the running build's
        # exact function at all 65536 input bit patterns, not an approximation.
        values = torch.arange(65536, device="cpu", dtype=torch.int32)
        self.silu = F.silu(values.short().view(torch.bfloat16)).float()

    def locations(self):
        return tuple(self._location(self.ptr, i) for i in range(12))

    def placement(self):
        """Observe actual placement, including cross-group spill or migration."""
        return dict(
            locations=self.locations(),
            slots=self._counter(self.ptr, 0),
            off_group=self._counter(self.ptr, 1),
        )


class Backend:
    """Stateless, synchronous calls. Retain Python owners of all C++ buffers."""

    def __init__(self, path, *, ccd=False):
        dll = ct.CDLL(str(path))
        # A second binding to the same DLL. Both paths borrow the same model
        # weights. The per-request selection never changes shared state.
        self.regular = Backend(path) if ccd else None
        self.pool = _Pool(dll) if ccd else None
        self.team = self.pool.ptr if ccd else None
        self.fixed_threads = 12 if ccd else None
        self._attention = dll.jina_attention
        self._attention.argtypes = (
            [_View] * 3 + [_PTR] + [_INT] * 6 + [_PTR, _INT, _PTR, ct.POINTER(Prefix)]
        )
        self._attention.restype = _INT
        self._workspace = dll.jina_workspace
        self._workspace.argtypes = [_INT, _INT, _INT]
        self._workspace.restype = _INT
        self._project = dll.jina_project
        self._project.argtypes = [
            ct.POINTER(Panels),
            _PTR,
            _PTR,
            _INT,
            _INT,
            _PTR,
            _PTR,
            _PTR,
            ct.POINTER(_Segments),
        ]
        self._project.restype = _INT
        self._norm = dll.jina_norm
        self._norm.argtypes = [_PTR] * 3 + [_INT, ct.c_float, _INT, _PTR]
        self._norm.restype = _INT
        self._rope = dll.jina_rope
        self._rope.argtypes = [_PTR] * 5 + [_INT, _INT, ct.c_float, _INT, _PTR]
        self._rope.restype = _INT

    def for_width(self, width):
        # Keep long prompts on the existing native/OpenMP path. Intermittent
        # differences at 1154 tokens are still under investigation.
        if self.regular is not None and width > MAX_CCD_WIDTH:
            return self.regular
        return self

    def project(self, x, panels, *, residual=None, activate=False, segments=None):
        rows = x.numel() // panels.k
        if (
            not 1 <= rows <= (8192 if self.pool else 128)
            or x.size(-1) != panels.k
            or not _plain(x)
        ):
            return None
        if activate and (not self.pool or panels.n != 6144):
            return None
        if residual is not None and (
            not self.pool
            or panels.n != 1024
            or not _plain(residual)
            or residual.shape != (*x.shape[:-1], panels.n)
        ):
            return None
        y = x.new_empty((*x.shape[:-1], 3072 if activate else panels.n))
        status = self._project(
            panels,
            x.data_ptr(),
            y.data_ptr(),
            rows,
            self.fixed_threads or torch.get_num_threads(),
            self.team,
            residual.data_ptr() if residual is not None else None,
            self.pool.silu.data_ptr() if activate else None,
            segments,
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
                self.fixed_threads or torch.get_num_threads(),
                self.team,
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
            self.fixed_threads or torch.get_num_threads(),
            self.team,
        )
        return not status

    def attention(self, q, k, v, prefix=0, width=None, workspace=None, *, cache=None):
        """Causal SDPA on query rows [prefix, prefix + qlen), or None to fall back."""
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return None
        batch, heads, length, dim = q.shape
        available = k.size(2) + (prefix if cache is not None else 0)
        if width is None:
            width = available
        if (
            heads != 16
            or dim != 128
            or not 1 <= batch <= 1024
            or not 16 <= width <= 8192
            or not 0 <= prefix < prefix + length <= available <= width
            or k.shape != (batch, 8, k.size(2), 128)
            or k.shape != v.shape
        ):
            return None
        if not all(_attention_view(x) for x in (q, k, v)):
            return None
        # PyTorch uses scalar exp for a partial final 16-column vector. Only
        # queries that actually see one of those keys need that reference path.
        rows = length
        if prefix + length > width // 16 * 16:
            tile = 32 if width < 192 else 64 if width < 768 else 256
            # Preserve the short GEMM variant for a partial final query tile.
            tail = min(width % tile, 16)
            rows = width - tail - prefix
        if rows <= 0 or (cache is not None and rows != length):
            return None
        threads = self.fixed_threads or min(64, torch.get_num_threads())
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
            self.team,
            cache,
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
        if self.regular is not None:
            self.regular.check()
        gen = torch.Generator(device="cpu").manual_seed(384751)
        cases = [(143, 96, 13), (259, 0, 0), (529, 0, 0)]
        if self.team:
            cases.extend(((539, 117, 13), (MAX_CCD_WIDTH, 0, 0)))
        for width, prefix, crop in cases:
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
            if result is None or not torch.equal(
                result.view(torch.int16), ref.view(torch.int16)
            ):
                raise RuntimeError(f"BF16 attention check failed at {width} tokens")
            if self.team and prefix > 96:
                cache = Prefix(
                    (k[:, :, :96], v[:, :, :96]),
                    (k[:, :, 96:prefix], v[:, :, 96:prefix]),
                )
                result = self.attention(
                    q[:, :, prefix:end],
                    k[:, :, prefix:end],
                    v[:, :, prefix:end],
                    prefix,
                    width,
                    cache=cache,
                )
                if result is None or not torch.equal(
                    result.view(torch.int16), ref.view(torch.int16)
                ):
                    raise RuntimeError("BF16 template attention check failed")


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


@lru_cache(maxsize=2)
def _load(allow_ccd=True):
    from .build import library_path

    path = library_path()
    if not path.exists():
        _LOG.info("Jina native DLL missing. Using packed PyTorch kernels.")
        return None
    ccd = allow_ccd and os.getenv("JINA_CPU_CCD", "0").strip().lower() in {
        "1",
        "true",
        "on",
    }
    if ccd and torch.get_num_threads() == 12:
        try:
            backend = Backend(path, ccd=True)
            backend.check()
            _LOG.info("Jina native BF16 self-test passed (%s)", path.name)
            _LOG.info(
                "Jina native CCD workers sampled on LPs %s", backend.pool.locations()
            )
            return backend
        except (OSError, RuntimeError, ValueError) as exc:
            _LOG.warning(
                "CCD unavailable. Retrying native kernels with OpenMP: %s", exc
            )
    elif ccd:
        _LOG.warning("CCD requires 12 inference threads. Keeping native OpenMP.")
    backend = Backend(path)
    backend.check()
    _LOG.info("Jina native BF16 self-test passed (%s)", path.name)
    return backend


def configure(*, allow_ccd=True):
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
        backend = _load(allow_ccd)
        return backend is not None, backend
    except (OSError, AttributeError, RuntimeError, ValueError, ct.ArgumentError) as exc:
        _LOG.warning("Jina native kernels disabled, using packed PyTorch: %s", exc)
        return False, None
