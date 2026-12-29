"""A pinned retrieval adapter and one reusable oneDNN slot for other tasks.

All access is inside the service's embedding_lock. Only the loader writes to
the slot, and never to a layer that has been handed to the inference thread.
The on-disk images are disposable, fixed-layout BF16 data, never pickles.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import mmap
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from native_cpu import Panels

_LOG = logging.getLogger("uvicorn.error")
_HEADER = 4096
_FORMAT = b"JINA-LORA-1"
_HOT = "retrieval"


def _descriptor(tensor):
    return torch.ops.mkldnn._get_mkldnn_serialized_md(tensor).numpy().tobytes()


def _view(tensor):
    """Borrow only the tensor's own oneDNN allocation, never a file-provided size."""
    if (
        not tensor.is_mkldnn
        or tensor.dtype != torch.bfloat16
        or tensor.device.type != "cpu"
    ):
        raise ValueError("expected CPU BF16 oneDNN adapter")
    n = torch.ops.mkldnn._nbytes(tensor)
    ptr = torch.ops.mkldnn.data_ptr(tensor)
    if not ptr or n < tensor.numel() * 2:
        raise ValueError("invalid oneDNN allocation")
    return memoryview((ctypes.c_ubyte * n).from_address(ptr)).cast("B")


def _config(folder):
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    # The shipped adapters differ in target ordering and training dropout.
    config["target_modules"] = sorted(config["target_modules"])
    config.pop("lora_dropout", None)
    return config


def _stamp(st):
    # On Windows, path.stat() and os.fstat() disagree about st_ctime.
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _source_id(path):
    stat = path.stat()
    return str(path.resolve()), (*_stamp(stat), stat.st_ctime_ns)


def _reader(path, direct):
    """Optionally bypass the Windows file cache with aligned reads."""
    if direct and sys.platform == "win32":
        import _winapi
        import msvcrt

        handle = _winapi.CreateFile(
            str(path),
            _winapi.GENERIC_READ,
            1 | 4,
            0,
            _winapi.OPEN_EXISTING,
            0x20000000,
            0,  # FILE_FLAG_NO_BUFFERING
        )
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            _winapi.CloseHandle(handle)
            raise
        return os.fdopen(fd, "rb", buffering=0)
    return path.open("rb", buffering=0)


def _read_layer(file, scratch, index, digest, targets):
    file.seek(_HEADER + index * len(scratch))
    if file.readinto(scratch) != len(scratch):
        raise OSError("short LoRA image read")
    if hashlib.sha256(scratch).digest() != digest:
        raise OSError("LoRA image checksum mismatch")
    with memoryview(scratch) as data:
        offset = 0
        for target in targets:
            end = offset + len(target)
            target[:] = data[offset:end]
            offset = end


def _schedule(stack, path, size, digests, layers, direct):
    # Each reader owns its file offset and one aligned scratch layer. All
    # workers drain before their buffers can be closed or the slot reused.
    readers = []
    for _ in range(2):
        file = stack.enter_context(_reader(path, direct))
        scratch = stack.enter_context(mmap.mmap(-1, size))
        pool = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="lora-io"))
        readers.append((pool, file, scratch))
    jobs = []
    for i, (digest, targets) in enumerate(zip(digests, layers, strict=True)):
        pool, file, scratch = readers[i % 2]
        jobs.append(pool.submit(_read_layer, file, scratch, i, digest, targets))
    return jobs


def _matrices(proj):
    a, bs = proj.adapters[_HOT]
    yield [name + ".lora_A.weight" for name in proj.lora_names], a
    for name, b in zip(proj.lora_names, bs, strict=True):
        yield [name + ".lora_B.weight"], b


def _fill(projection, source, buffers):
    from cpu_inference import _pack

    for names, reference in _matrices(projection):
        tensors = [source.get_tensor(name) for name in names]
        rows, cols = reference.shape
        if any(
            t.shape != (rows // len(names), cols) or t.dtype != torch.bfloat16
            for t in tensors
        ):
            raise ValueError(f"invalid BF16 LoRA tensors for {names}")
        weight = _pack(tensors)
        if _descriptor(weight) != _descriptor(reference):
            raise ValueError("unexpected oneDNN adapter layout")
        next(buffers)[:] = _view(weight)


class AdapterCache:
    """Keep the pinned adapter and at most one complete replacement slot."""

    def __init__(self, model_dir, layers, tasks, cache_dir=None, *, direct=False):
        root = Path(model_dir).resolve() / "adapters"
        self.direct = direct
        self.directory = Path(cache_dir or Path(__file__).parent / "build" / "lora")
        self.projections = [
            (layer.qkv, layer.o, layer.gate_up, layer.down) for layer in layers
        ]
        self.sources = {}
        self.keys = {}
        self.headers = {}
        self.current = None
        self.buffers = []
        self.slot = []
        self.hits = self.misses = self.rebuilds = 0

        config = _config(root / _HOT)
        layout = hashlib.sha256(_FORMAT)
        layout.update(str((torch.__version__, torch.version.git_version)).encode())
        layout.update(json.dumps(config, sort_keys=True).encode())
        sizes = []
        for group in self.projections:
            size = 0
            for proj in group:
                for names, weight in _matrices(proj):
                    layout.update(json.dumps(names).encode())
                    layout.update(_descriptor(weight))
                    size += len(_view(weight))
            sizes.append(size)
        if (
            len(set(sizes)) != 1
            or sizes[0] % _HEADER
            or 64 + 32 * len(layers) > _HEADER
        ):
            raise ValueError("unsupported LoRA layer layout")
        self.layer_bytes = sizes[0]
        for name in tasks:
            if (
                not name.replace("-", "").isalnum()
                or name == _HOT
                or name in self.sources
            ):
                raise ValueError("invalid cold task name")
            if _config(root / name) != config:
                raise ValueError(f"incompatible adapter config for {name}")
            path = root / name / "adapter_model.safetensors"
            self.sources[name] = path, _source_id(path)
            self.keys[name] = hashlib.sha256(
                layout.digest() + json.dumps(self.sources[name][1]).encode()
            ).digest()
            # Fetch 4 KiB of metadata, never the actual adapter tensors.
            # Avoid a separate, blocking disk wake-up on the first miss.
            try:
                self._header(name)
            except OSError:
                pass  # Absent or stale images are rebuilt on demand.

    def reserve(self):
        """Allocate a slot without accessing or activating any cold adapter."""
        # Clones retain the exact oneDNN descriptors for ATen fallbacks. Native
        # panels borrow the same storage. No second native-only copy is needed.
        if not self.buffers:
            slot = []
            buffers = []
            for group in self.projections:
                targets = []
                for proj in group:
                    a, bs = proj.adapters[_HOT]
                    clones = [w.clone() for w in (a, *bs)]
                    for src, dst in zip((a, *bs), clones, strict=True):
                        if _descriptor(src) != _descriptor(dst) or (
                            torch.ops.mkldnn.data_ptr(src)
                            == torch.ops.mkldnn.data_ptr(dst)
                        ):
                            raise ValueError("expected independent oneDNN storage")
                        targets.append(_view(dst))
                    pair = clones[0], tuple(clones[1:])
                    panels = (
                        Panels(proj.weight, proj.sizes, *pair) if proj.panels else None
                    )
                    slot.append((proj, pair, panels))
                buffers.append(targets)
            self.slot = slot
            self.buffers = buffers

    def _bind(self, task):
        self.reserve()
        for proj, pair, panels in self.slot:
            proj.adapters[task] = pair
            if panels is not None:
                proj.panels[task] = panels

    def _unbind(self, task):
        if task is not None:
            for proj, _, _ in self.slot:
                proj.adapters.pop(task, None)
                proj.panels.pop(task, None)
        self.current = None

    def _path(self, task):
        return self.directory / (task + ".bf16")

    def _header(self, task):
        path = self._path(task)
        cached = self.headers.get(task)
        if cached is not None and _stamp(path.stat()) == cached[0]:
            return cached[1]
        count = len(self.projections)
        with path.open("rb", buffering=0) as f:
            stat = os.fstat(f.fileno())
            if stat.st_size != _HEADER + count * self.layer_bytes:
                raise OSError("incorrect LoRA image size")
            header = f.read(_HEADER)
        key = self.keys[task]
        if len(header) != _HEADER or header[:32] != key:
            raise OSError("stale LoRA image")
        hashes = header[64 : 64 + 32 * count]
        if hashlib.sha256(key + hashes).digest() != header[32:64]:
            raise OSError("bad LoRA image header")
        checks = [hashes[i : i + 32] for i in range(0, len(hashes), 32)]
        self.headers[task] = _stamp(stat), checks
        return checks

    def _save(self, task):
        self.directory.mkdir(parents=True, exist_ok=True)
        out = tempfile.NamedTemporaryFile(dir=self.directory, delete=False)
        tmp = Path(out.name)
        try:
            with out as f:
                f.seek(_HEADER)
                hashes = bytearray()
                for layer in self.buffers:
                    digest = hashlib.sha256()
                    for block in layer:
                        digest.update(block)
                        f.write(block)
                    hashes.extend(digest.digest())
                key = self.keys[task]
                f.seek(0)
                f.write(key + hashlib.sha256(key + hashes).digest() + hashes)
            tmp.replace(self._path(task))
        finally:
            tmp.unlink(missing_ok=True)

    def _rebuild(self, task, *, strict):
        source, stamp = self.sources[task]
        if _source_id(source) != stamp:
            raise RuntimeError("LoRA source changed, restart to reload the model")
        with safe_open(source, framework="pt", device="cpu") as data:
            expected = {
                n
                for group in self.projections
                for p in group
                for names, _ in _matrices(p)
                for n in names
            }
            if set(data.keys()) != expected:
                raise ValueError(f"unexpected LoRA keys for {task}")
            for group, targets in zip(self.projections, self.buffers, strict=True):
                buffers = iter(targets)
                for proj in group:
                    _fill(proj, data, buffers)
        if _source_id(source) != stamp:
            raise RuntimeError("LoRA source changed during packing")
        self.rebuilds += 1
        try:
            self._save(task)
        except OSError as exc:
            if strict:
                raise
            _LOG.warning("Could not persist packed LoRA %s: %s", task, exc)

    def prepare(self):
        """Populate or validate each image offline using just one live slot."""
        for task in self.sources:
            with self.use((task,), preparing=True):
                pass
            self._header(task)
            yield self._path(task)

    @contextmanager
    def use(self, names, *, preparing=False):
        """Fence reads per layer. No partial slot survives a failed request."""
        cold = set(names) - {_HOT}
        if not cold:
            yield None
            return
        if len(cold) != 1 or not cold.issubset(self.sources):
            raise ValueError("expected a single supported cold adapter")
        task = cold.pop()
        if self.current == task and not preparing:
            self.hits += 1
            yield None
            return
        self.misses += 1
        self._unbind(self.current)
        try:
            source, stamp = self.sources[task]
            if _source_id(source) != stamp:
                raise RuntimeError("LoRA source changed, restart to reload the model")
            self._bind(task)
            with ExitStack() as stack:
                try:
                    checks = self._header(task)
                    jobs = _schedule(
                        stack,
                        self._path(task),
                        self.layer_bytes,
                        checks,
                        self.buffers,
                        self.direct,
                    )
                except OSError:
                    stack.close()
                    self._rebuild(task, strict=preparing)
                    jobs = []

                def wait(i):
                    if jobs:
                        try:
                            jobs[i].result()
                        except OSError as exc:
                            # Stop all writes first. Layers already consumed passed
                            # their checks. Rebuild from the same source generation.
                            _LOG.warning("Rebuilding LoRA %s: %s", task, exc)
                            stack.close()
                            jobs.clear()
                            self._rebuild(task, strict=preparing)

                yield wait
                for i in range(len(jobs)):
                    wait(i)
            self.current = task
        finally:
            if self.current is None:
                self._unbind(task)
