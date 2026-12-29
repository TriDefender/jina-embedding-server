"""
Jina Embedding & Reranker Server
OpenAI-compatible API for embeddings + reranking

Endpoints:
  - POST /v1/embeddings  (OpenAI compatible)
  - POST /v1/rerank      (Jina/Cohere style)
  - POST /v1/files       (OpenAI Files API)
  - POST /v1/batches     (OpenAI Batch API)
"""

import asyncio
import copy
import os
import sys
import time
import uuid
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Union, Dict, Any
from contextlib import asynccontextmanager
import platform

# =============================================================================
# Thread configuration — MUST be set before torch import
# =============================================================================
# CPU-serving defaults measured on the local 12-core Ryzen 9 9900X. Environment
# overrides keep the same tuning surface available on different CPU topologies.
def _inference_threads():
    requested = max(1, int(os.environ.get("JINA_TORCH_THREADS", "12")))
    # A smaller OpenMP team than oneDNN expects can leave output tiles
    # unwritten. Set a consistent thread count before importing torch.
    limit = os.getenv("OMP_THREAD_LIMIT", "").strip()
    return min(requested, int(limit)) if limit.isdecimal() and int(limit) else requested


MAX_THREADS = _inference_threads()
TORCH_INTEROP_THREADS = max(
    1, int(os.environ.get("JINA_TORCH_INTEROP_THREADS", "2"))
)
os.environ["OMP_NUM_THREADS"] = str(MAX_THREADS)
os.environ["MKL_NUM_THREADS"] = str(MAX_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(MAX_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(MAX_THREADS)


import torch

torch.set_num_threads(MAX_THREADS)
# `python jina_server.py` executes this file once as __main__ and Uvicorn then
# imports it again by module name. PyTorch permits this setting exactly once.
if os.environ.get("_JINA_INTEROP_THREADS_CONFIGURED") != "1":
    torch.set_num_interop_threads(TORCH_INTEROP_THREADS)
    os.environ["_JINA_INTEROP_THREADS_CONFIGURED"] = "1"

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator, model_validator
from sentence_transformers import SentenceTransformer


# =============================================================================
# Configuration
# =============================================================================

MODELS_DIR = r".\jinaai"

EMBEDDING_MODEL_PATH = os.path.join(MODELS_DIR, "jina-embeddings-v5-text-small")
RERANKER_MODEL_PATH = os.path.join(MODELS_DIR, "jina-reranker-v3")

# Valid task types for jina-embeddings-v5-text-small (LoRA task adapters)
# See: https://huggingface.co/jinaai/jina-embeddings-v5-text-small
VALID_EMBEDDING_TASKS = ("retrieval", "text-matching", "clustering", "classification")
# For retrieval task, prompt_name selects query vs document prefix
VALID_PROMPT_NAMES = ("query", "document")
# Jina cloud API sends dot-notation tasks; map them to (task, prompt_name)
TASK_ALIAS_MAP = {
    "retrieval.query": ("retrieval", "query"),
    "retrieval.passage": ("retrieval", "document"),
    "text-matching": ("text-matching", None),
    "classification": ("classification", None),
    "clustering": ("clustering", None),
    "separation": ("text-matching", None),
}

EMBEDDING_INFERENCE_WORKERS = max(
    1, int(os.environ.get("JINA_EMBEDDING_INFERENCE_WORKERS", "1"))
)
RERANKER_INFERENCE_WORKERS = max(
    1, int(os.environ.get("JINA_RERANKER_INFERENCE_WORKERS", "1"))
)
RERANKER_DEFAULT_BLOCK_SIZE = int(os.environ.get("JINA_RERANKER_BLOCK_SIZE", "16"))
if not 1 <= RERANKER_DEFAULT_BLOCK_SIZE <= 256:
    raise ValueError("JINA_RERANKER_BLOCK_SIZE must be between 1 and 256")

MODEL_DTYPE_NAME = os.environ.get("JINA_MODEL_DTYPE", "bfloat16").lower()
MODEL_DTYPE = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}.get(MODEL_DTYPE_NAME)
if MODEL_DTYPE is None:
    raise ValueError("JINA_MODEL_DTYPE must be 'bfloat16', 'float16', or 'float32'")
# Opt-in: pre-merge each task's LoRA into a dedicated plain backbone copy.
# Measured on the local 9900X: ~3x faster single-text forward and ~1.7x
# batch-10 forward vs unmerged PEFT — but it keeps 4 merged copies resident
# (~+4.8 GB RAM), so it is OFF by default. Enable with JINA_LORA_MERGE=1 on
# machines with RAM to spare. Task switching stays runtime-cheap either way:
# with the pool it re-points to another merged copy; without it, PEFT's
# set_adapter swaps module references.
LORA_MERGE_ENABLED = os.environ.get("JINA_LORA_MERGE", "0") not in {"0", "false", "False"}
# Eager mode avoids compile warmup/recompilation cost for variable-length API
# traffic. Enable explicitly after benchmarking a stable production workload.
TORCH_COMPILE_ENABLED = os.environ.get("JINA_TORCH_COMPILE", "0") not in {
    "0",
    "false",
    "False",
}
TORCH_COMPILE_MODE = os.environ.get("JINA_TORCH_COMPILE_MODE", "max-autotune")
# Prepack BF16 projections on supported CPUs, retaining one backbone per service.
# This is an eager-only inference path, independent of the merged LoRA pool.
CPU_PACK_ENABLED = (
    os.getenv("JINA_CPU_PACK", "1").lower() not in {"0", "false", "off"}
    and MODEL_DTYPE == torch.bfloat16
    and not TORCH_COMPILE_ENABLED
    and not LORA_MERGE_ENABLED
    and torch.backends.mkldnn.is_available()
    and torch.backends.mkldnn.enabled
    and getattr(torch.cpu, "get_capabilities", dict)().get("avx512_bf16", False)
)
LORA_CACHE = os.getenv("JINA_LORA_CACHE", "resident").strip().lower()
if LORA_CACHE not in {"resident", "hot", "hot-direct"}:
    raise ValueError("JINA_LORA_CACHE must be 'resident', 'hot' or 'hot-direct'")
if LORA_CACHE == "hot-direct" and sys.platform != "win32":
    raise ValueError("hot-direct requires Windows. Use hot on other platforms.")
REQUEST_TIMING_LOG = os.environ.get("JINA_REQUEST_TIMING_LOG", "0") in {
    "1",
    "true",
    "True",
}
ACCESS_LOG_ENABLED = os.environ.get("JINA_ACCESS_LOG", "0") in {
    "1",
    "true",
    "True",
}


# Check CPU capabilities
def check_cpu_capabilities():
    """Check CPU instruction set support using py-cpuinfo."""
    import cpuinfo

    info = cpuinfo.get_cpu_info()
    cpu_info = {
        "cpu_count": os.cpu_count(),
        "pytorch_threads": torch.get_num_threads(),
        "pytorch_interop_threads": torch.get_num_interop_threads(),
        "platform": platform.platform(),
        "cpu_brand": info.get("brand_raw", "Unknown"),
        "avx": False,
        "avx2": False,
        "avx512": False,
        "avx512f": False,
        "avx512_vnni": False,
    }

    # Get all CPU flags
    flags = info.get("flags", [])

    # Check instruction set support
    cpu_info["avx"] = "avx" in flags
    cpu_info["avx2"] = "avx2" in flags
    cpu_info["avx512f"] = "avx512f" in flags
    cpu_info["avx512_vnni"] = "avx512vnni" in flags

    # AVX512 considered supported if F (foundation) is present
    cpu_info["avx512"] = cpu_info["avx512f"]

    # Log detailed AVX512 subsets if available
    if cpu_info["avx512"]:
        avx512_subsets = [f for f in flags if f.startswith("avx512")]
        cpu_info["avx512_subsets"] = avx512_subsets

    return cpu_info


# Global model references
embedding_model = None
reranker_model = None
embedding_executor: ThreadPoolExecutor | None = None
reranker_executor: ThreadPoolExecutor | None = None
_merge_thread: threading.Thread | None = None
reranker_lock = threading.Lock()  # Protects reranker_model._block_size mutations
embedding_lock = threading.Lock()  # custom_st and PEFT share mutable adapter state
_mixed_ready = False

# In-memory storage for Files and Batches
files_storage: Dict[str, Dict[str, Any]] = {}  # file_id -> file metadata + content
batches_storage: Dict[str, Dict[str, Any]] = {}  # batch_id -> batch metadata

# ---------------------------------------------------------------------------
# Dynamic batching infrastructure for /v1/embeddings
# ---------------------------------------------------------------------------
# A short queue window lets concurrent bursts coalesce into shared encode
# batches (measured ~1.4x more req/s under 8 concurrent clients than an
# immediate flush) while adding only ~2 ms to an isolated request. 32
# requests matched the best observed CPU encoder batch on this machine.
BATCH_WINDOW_MS = max(0, int(os.environ.get("JINA_EMBEDDING_BATCH_WINDOW_MS", "2")))
BATCH_MAX_SIZE = max(1, int(os.environ.get("JINA_EMBEDDING_BATCH_MAX_SIZE", "32")))
HIGH_RES_BATCH_TIMER = (
    sys.platform == "win32"
    and sys.version_info >= (3, 11)
    and 0 < BATCH_WINDOW_MS < 16
    and os.getenv("JINA_HIGH_RES_BATCH_TIMER", "1").lower() not in {"0", "false", "off"}
)


class _PendingEmbedRequest:
    """Holds a single request awaiting batch encoding."""

    __slots__ = ("texts", "task", "prompt_name", "batch_size", "future")

    def __init__(self, texts, task, prompt_name, batch_size, future):
        self.texts = texts
        self.task = task
        self.prompt_name = prompt_name
        self.batch_size = batch_size
        self.future = future


_pending_embeddings: list[_PendingEmbedRequest] = []
_batch_flush_lock: asyncio.Lock | None = None
_batch_timer_handle: asyncio.TimerHandle | asyncio.Future | None = None


# ---------------------------------------------------------------------------
# Per-task LoRA-merged model pool
# ---------------------------------------------------------------------------
# The embedding model is a Qwen3 backbone wrapped in PEFT with one LoRA
# adapter per task. Unmerged PEFT forwards pay wrapper dispatch plus two
# extra matmuls per target module on every layer (~3x slower at batch=1 on
# this machine). The pool pre-merges each task adapter into its own plain
# backbone copy in a background thread at startup; until a task's merged
# copy exists, requests for that task fall back to the PEFT model.
class TaskModelPool(torch.nn.Module):
    """Serves per-task LoRA-merged plain backbone copies with PEFT fallback.

    Drop-in replacement for the PEFT model inside custom_st.Transformer:
    exposes set_adapter()/forward()/device and delegates unknown attributes.
    """

    def __init__(self, peft_model, task_names: List[str]):
        super().__init__()
        self.peft = peft_model
        self.task_names = list(task_names)
        self.merged = torch.nn.ModuleDict()
        self._active_key: Optional[str] = None  # None -> peft, else task name
        self._lock = threading.Lock()

    # -- merge management (background thread) --------------------------------
    @property
    def merge_progress(self) -> str:
        return f"{len(self.merged)}/{len(self.task_names)} tasks merged"

    def merge_one(self, task: str) -> None:
        """Merge one task adapter into a private plain-model copy."""
        merged = copy.deepcopy(self.peft).merge_and_unload(adapter_names=[task])
        merged.eval()
        with self._lock:
            self.merged[task] = merged

    def _active_model(self) -> torch.nn.Module:
        if self._active_key is None:
            return self.peft
        return self.merged[self._active_key]

    # -- inference API (drop-in for the PEFT model) ---------------------------
    def train(self, mode: bool = True):
        # Inference-only pool. SentenceTransformer.encode() calls .eval() and
        # .to() on the whole module tree on EVERY request; with peft + 4 merged
        # copies that is ~90 ms of pure Python traversal per call. Children are
        # put in eval mode once (at load / after each merge) instead.
        return self

    def _apply(self, fn, recurse=True):
        # Shield the subtree from per-request .to() sweeps: ST's Module.to()
        # recurses via _apply (not .to), so overriding to() alone is not
        # enough. The pool always serves from CPU in MODEL_DTYPE.
        return self

    def to(self, *args, **kwargs):
        # Pool always serves from CPU in MODEL_DTYPE; skip the per-call
        # whole-tree sweep (semantically a no-op for this server).
        return self

    def set_adapter(self, task: str) -> None:
        with self._lock:
            if task in self.merged:
                self._active_key = task
            else:
                # Not merged yet (or merging disabled): use PEFT with the
                # requested adapter active. PEFT adapter activation only
                # swaps module references, and the single inference worker
                # serializes requests, so this is safe.
                self.peft.set_adapter(task)
                self._active_key = None

    def forward(self, *args, **kwargs):
        return self._active_model()(*args, **kwargs)

    @property
    def device(self):
        return next(self._active_model().parameters()).device

    def __getattr__(self, name):
        # nn.Module.__getattr__ resolves registered parameters/buffers/modules
        # (including self.peft itself); delegate anything else to the PEFT
        # model so existing callers (config, tokenizer, ...) keep working.
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        _peft = self.__dict__.get("_modules", {}).get("peft")
        if _peft is not None:
            try:
                return getattr(_peft, name)
            except AttributeError:
                pass
        raise AttributeError(
            f"{type(self).__name__} object has no attribute {name!r}"
        )


def _short_circuit_module_sweeps(model: torch.nn.Module) -> None:
    """Instance-level to/_apply/train no-ops for the stock PEFT model.

    Same rationale as TaskModelPool.to/_apply/train: SentenceTransformer.encode()
    calls .eval() and .to() on the whole tree on EVERY request (~4.6k submodule
    visits). The model serves from CPU in MODEL_DTYPE and stays in eval mode,
    so the sweeps are semantically no-ops — we only skip their cost. Bound as
    instance attributes so parent recursion (which reads child.train/_apply
    from the instance) picks them up, without touching the library class.
    Must be called AFTER the final .to(device, dtype) / .eval() on the model.
    """
    import types

    def _noop(self, *args, **kwargs):
        return self

    model.train = types.MethodType(_noop, model)
    model._apply = types.MethodType(_noop, model)
    model.to = types.MethodType(_noop, model)
    model.training = False


def _encode_embeddings_sync(texts: List[str], encode_kwargs: Dict[str, Any]):
    """Run the blocking embedding model call outside the event loop."""
    if embedding_model is None:
        raise RuntimeError("Embedding model not loaded")
    with embedding_lock:
        return embedding_model.encode(texts, **encode_kwargs)


async def _encode_embeddings(texts: List[str], encode_kwargs: Dict[str, Any]):
    """Offload embedding inference to the dedicated inference worker."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        embedding_executor,
        _encode_embeddings_sync,
        list(texts),
        dict(encode_kwargs),
    )


def _patch_reranker_forward(model) -> None:
    """Bind a faster forward() onto the trust_remote_code reranker class.

    The stock JinaForRanking.forward runs Qwen3ForCausalLM.forward with
    output_hidden_states=True and then uses only the LAST layer, so every
    call materializes all 29 per-layer hidden states (~243 MB of allocation
    traffic at 4k tokens) and walks an identity lm_head. The patched forward
    calls the Qwen3Model backbone directly — identical math, ~3% faster on
    this machine. Done at runtime (instead of editing modeling.py) so it
    survives re-downloading the model directory, which is git-ignored.
    """
    # Under torch.compile the model is wrapped in OptimizedModule; patching
    # that class would corrupt every compiled module in the process and miss
    # the real class, so unwrap first.
    if type(model).__name__ == "OptimizedModule":
        model = model._orig_mod
    modeling = sys.modules.get(type(model).__module__)
    output_cls = getattr(modeling, "CausalLMOutputWithScores", None)
    if output_cls is None:
        raise RuntimeError(
            "CausalLMOutputWithScores not found in reranker modeling module"
        )

    def forward(self, *args, **kwargs):
        kwargs.pop("output_hidden_states", None)
        kwargs.pop("use_cache", None)
        assert kwargs.pop("labels", None) is None, (
            "labels should not be passed to forward()"
        )
        input_ids = kwargs.pop("input_ids", None)
        outputs = self.model(input_ids=input_ids, use_cache=False, **kwargs)
        hidden_states = outputs.last_hidden_state

        batch_size, _, dim = hidden_states.shape
        query_idx = torch.eq(input_ids, self.query_embed_token_id)
        doc_idx = torch.eq(input_ids, self.doc_embed_token_id)
        doc_embeds = hidden_states[doc_idx].view(batch_size, -1, dim)
        query_embeds = hidden_states[query_idx].unsqueeze(1)
        doc_embeds = self.projector(doc_embeds)
        query_embeds = self.projector(query_embeds)
        scores = torch.nn.functional.cosine_similarity(
            doc_embeds, query_embeds.expand_as(doc_embeds), dim=-1
        ).squeeze(-1)
        return output_cls(
            loss=None,
            logits=None,
            scores=scores,
            query_embeds=query_embeds,
            doc_embeds=doc_embeds,
            past_key_values=outputs.past_key_values,
            hidden_states=None,
            attentions=outputs.attentions,
        )

    model.forward = forward.__get__(model)


def _rerank_sync(query: str, documents: List[str], top_n: Optional[int], batch_size: int):
    """Run reranking with temporary batch-size mutation safely restored."""
    if reranker_model is None:
        raise RuntimeError("Reranker model not loaded")

    # Thread-safe: protect _block_size mutation from concurrent requests
    with reranker_lock:
        original_block_size = getattr(reranker_model, "_block_size", 125)
        reranker_model._block_size = batch_size
        try:
            return reranker_model.rerank(
                query=query,
                documents=documents,
                top_n=top_n,
            )
        finally:
            reranker_model._block_size = original_block_size


async def _rerank_documents(
    query: str, documents: List[str], top_n: Optional[int], batch_size: int
):
    """Offload reranker inference to the dedicated inference worker."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        reranker_executor,
        _rerank_sync,
        query,
        list(documents),
        top_n,
        batch_size,
    )


def _try_mixed_sync(inputs):
    from cpu_inference import encode_mixed

    with embedding_lock:
        return encode_mixed(embedding_model, inputs)


def _adapter_cache():
    if embedding_model is None or LORA_CACHE == "resident":
        return None
    return getattr(embedding_model._first_module().model, "adapter_cache", None)


def _ordered_groups(groups):
    """Use resident weights before eviction. Keep each prompt batch intact."""
    if len(groups) < 2 or (cache := _adapter_cache()) is None:
        return groups.items()
    # current is only a scheduling hint. The worker rechecks under embedding_lock.
    priority = {"retrieval": 0, cache.current: 1}
    for task, _ in groups:
        priority.setdefault(task, len(priority))
    return sorted(groups.items(), key=lambda entry: priority[entry[0][0]])


async def _check_mixed():
    """Confirm tokenization, prompts, LoRA routing and the full output path."""
    if os.getenv("JINA_CPU_CCD_BATCH", "0") != "1":
        return False
    samples = [
        ("retrieval", "query", "What is machine learning?"),
        ("text-matching", None, "上海港"),
        ("clustering", "document", "Air freight and shipping"),
        ("classification", "query", "cargo 📦"),
    ]
    try:
        if _adapter_cache() is not None:
            # Never load or evict a cold adapter during the startup check.
            samples = [samples[0], ("retrieval", "document", "上海港")]
        result = await asyncio.get_running_loop().run_in_executor(
            embedding_executor, _try_mixed_sync, samples
        )
        if result is None:
            return False
        for (task, prompt, text), value in zip(samples, result, strict=True):
            options = dict(task=task, normalize_embeddings=True, convert_to_numpy=False)
            if prompt is not None:
                options["prompt_name"] = prompt
            reference = await _encode_embeddings([text], options)
            if not torch.equal(value, reference[0]):
                raise RuntimeError("mixed LoRA output mismatch")
        return True
    except Exception as exc:
        print(f"      [WARN] Mixed LoRA disabled: {exc}")
        return False


async def _flush_embedding_batch():
    """Drain pending requests, group by (task, prompt_name), batch-encode."""
    global _pending_embeddings
    if not _pending_embeddings:
        return
    # Grab everything in the queue
    batch = _pending_embeddings[:]
    _pending_embeddings = []

    # Group by (task, prompt_name)
    groups: Dict[tuple, List[_PendingEmbedRequest]] = {}
    for req in batch:
        key = (req.task, req.prompt_name)
        groups.setdefault(key, []).append(req)

    # Keep every existing same-task batch intact. Do not wait for partners.
    if (
        _mixed_ready
        and 2 <= len(batch) <= 4
        and len(batch) == len(groups)
        and all(len(r.texts) == 1 for r in batch)
    ):
        ready = batch
        cache = _adapter_cache()
        if cache is not None and len({r.task for r in batch} - {"retrieval"}) > 1:
            # Several cold tasks cannot share a slot in one forward. Still
            # combine already resident groups, then serve the remaining ones.
            resident = {"retrieval", cache.current}
            ready = [r for r in batch if r.task in resident]
        values = None
        if len(ready) >= 2:
            inputs = [(r.task, r.prompt_name, r.texts[0]) for r in ready]
            try:
                values = await asyncio.get_running_loop().run_in_executor(
                    embedding_executor, _try_mixed_sync, inputs
                )
            except Exception:
                # A failed group should not fail unrelated requests.
                pass
        if values is not None and len(values) == len(ready):
            for req, value in zip(ready, values):
                del groups[(req.task, req.prompt_name)]
                if not req.future.done():
                    req.future.set_result([value])

    for (task, prompt_name), reqs in _ordered_groups(groups):
        try:
            # Flatten texts, track which request they belong to
            flat_texts: List[str] = []
            spans: List[tuple] = []  # (req_index, start, end)
            offset = 0
            for idx, r in enumerate(reqs):
                flat_texts.extend(r.texts)
                spans.append((idx, offset, offset + len(r.texts)))
                offset += len(r.texts)

            max_bs = max(r.batch_size for r in reqs)
            encode_kwargs = {
                "task": task,
                "normalize_embeddings": True,
                "batch_size": max_bs,
                "convert_to_numpy": False,
            }
            if prompt_name is not None:
                encode_kwargs["prompt_name"] = prompt_name

            all_embs = await _encode_embeddings(flat_texts, encode_kwargs)

            # Distribute results back
            for req_idx, start, end in spans:
                future = reqs[req_idx].future
                if not future.done():
                    future.set_result(all_embs[start:end])
        except Exception as e:
            # If encoding fails, propagate to all requests in group
            for r in reqs:
                if not r.future.done():
                    r.future.set_exception(e)


def _schedule_batch_flush():
    """Schedule a flush after BATCH_WINDOW_MS unless one is already pending."""
    global _batch_timer_handle
    loop = asyncio.get_running_loop()
    if _batch_timer_handle is not None and not _batch_timer_handle.cancelled():
        return  # Already scheduled
    delay = BATCH_WINDOW_MS / 1000.0
    if HIGH_RES_BATCH_TIMER:
        # A 2 ms Proactor timer can wait a full Windows tick (~15.6 ms).
        # Python 3.11+ sleep uses a waitable timer. Use one idle worker per
        # pending window, without blocking the loop or changing system timers.
        _batch_timer_handle = loop.run_in_executor(None, time.sleep, delay)
        _batch_timer_handle.add_done_callback(
            lambda f: None if f.cancelled() else loop.create_task(_safe_flush())
        )
    else:
        _batch_timer_handle = loop.call_later(
            delay, lambda: loop.create_task(_safe_flush())
        )


async def _safe_flush():
    """Flush with lock to prevent concurrent flushes."""
    global _batch_timer_handle
    if _batch_flush_lock is None:
        return
    async with _batch_flush_lock:
        if _batch_timer_handle is not None:
            _batch_timer_handle.cancel()  # A full batch may have flushed early.
        _batch_timer_handle = None  # Allow next request to schedule new timer
        await _flush_embedding_batch()


# =============================================================================
# Lifespan
# =============================================================================


def _load_embedding(*, hot=False):
    """Build hot mode as a transaction. Never serve a retrieval-only PEFT model."""
    options = {}
    if hot:
        path = os.path.join(EMBEDDING_MODEL_PATH, "config.json")
        with open(path, encoding="utf-8") as f:
            tasks = json.load(f)["task_names"]
        if sorted(tasks) != sorted(VALID_EMBEDDING_TASKS):
            raise ValueError("unexpected embedding task list")
        # Jina's loader iterates config.task_names when loading PEFT weights.
        options["config_kwargs"] = {"task_names": ["retrieval"]}
    encoder = SentenceTransformer(
        EMBEDDING_MODEL_PATH,
        trust_remote_code=True,
        model_kwargs={
            "default_task": "retrieval",
            "default_prompt": "query",
            "dtype": MODEL_DTYPE,
            "attn_implementation": "sdpa",
        },
        **options,
    )
    encoder.to(device=torch.device("cpu"), dtype=MODEL_DTYPE)
    if hot:
        from cpu_inference import pack_embedding

        pack_embedding(
            encoder._first_module(),
            cold_tasks=tuple(name for name in tasks if name != "retrieval"),
            cache_dir=os.getenv("JINA_LORA_CACHE_DIR"),
            direct=LORA_CACHE == "hot-direct",
        )
        if LORA_CACHE == "hot":
            # Move slot allocation off the first cold request. The direct
            # policy keeps the smaller retrieval-only footprint until needed.
            encoder._first_module().model.adapter_cache.reserve()
    return encoder


def _load_embedding_with_fallback():
    if LORA_CACHE != "resident":
        if CPU_PACK_ENABLED:
            try:
                return _load_embedding(hot=True), True
            except Exception as exc:
                print(f"      [WARN] Hot LoRA unavailable, retrying resident: {exc}")
        else:
            print("      [WARN] Hot LoRA requires packed BF16 CPU inference")
    return _load_embedding(), False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    global embedding_model, reranker_model, _batch_flush_lock, _mixed_ready
    global embedding_executor, reranker_executor, _merge_thread

    stage_t0 = time.perf_counter()

    def stage(msg: str) -> None:
        nonlocal stage_t0
        now = time.perf_counter()
        print(f"  [STARTUP] {msg} (+{now - stage_t0:.2f}s)", flush=True)
        stage_t0 = now

    # Display CPU capabilities
    cpu_caps = check_cpu_capabilities()
    print("=" * 60)
    print("System Information")
    print("=" * 60)
    print(f"  Platform:        {cpu_caps['platform']}")
    print(f"  CPU:             {cpu_caps['cpu_brand']}")
    print(f"  CPU Cores:       {cpu_caps['cpu_count']}")
    print(f"  PyTorch Threads: {cpu_caps['pytorch_threads']}")
    print(f"  Interop Threads: {cpu_caps['pytorch_interop_threads']}")
    print(f"  AVX:             {cpu_caps['avx']}")
    print(f"  AVX2:            {cpu_caps['avx2']}")
    print(f"  AVX-512:         {cpu_caps['avx512']}")
    if cpu_caps.get("avx512"):
        print(f"  AVX-512 Subsets: {', '.join(cpu_caps.get('avx512_subsets', []))}")
    print("=" * 60)

    print("\nLoading models...")
    print("=" * 60)

    # Load embedding model
    print(f"\n[1/2] Loading embedding model from: {EMBEDDING_MODEL_PATH}")
    try:
        embedding_model, hot = _load_embedding_with_fallback()
        if hot:
            print(f"      [OK] Hot LoRA: retrieval pinned, one BF16 slot ({LORA_CACHE})")
            stage("embedding BF16 projections packed")
        print(
            f"      [OK] Embedding model loaded (dim={embedding_model.get_sentence_embedding_dimension()})"
        )
        stage("embedding model loaded")
    except Exception as e:
        print(f"      [FAIL] Failed to load embedding model: {e}")
        raise
    if TORCH_COMPILE_ENABLED:
        # dynamic=True accommodates request batches with different text lengths.
        print("\n[OPTIMIZE] torch.compile() on embedding model...")
        try:
            embedding_model = torch.compile(
                embedding_model, dynamic=True, mode=TORCH_COMPILE_MODE
            )
            print(f"      [OK] torch.compile applied ({TORCH_COMPILE_MODE})")
        except Exception as e:
            print(f"      [WARN] torch.compile() failed (falling back to eager): {e}")
    else:
        pass  # eager by default; see LORA_MERGE_ENABLED note above

    # Install the per-task merged-model pool inside the SentenceTransformer
    # pipeline (replaces the PEFT model object; custom_st keeps working since
    # the pool exposes set_adapter/__call__/device).
    if LORA_MERGE_ENABLED:
        try:
            _transformer = embedding_model._first_module()
            _task_names = list(_transformer.config.task_names)
            _pool = TaskModelPool(_transformer.model, _task_names)
            _transformer.model = _pool
            # Swap the most common task to a merged copy synchronously so the
            # very first user request is already on the fast path; the rest
            # merge in the background while the server serves traffic.
            _pool.merge_one("retrieval")
            _pool.set_adapter("retrieval")
            stage("LoRA pool installed, retrieval merged")
            def _merge_remaining():
                # Brief grace period: don't contend with the first burst of
                # real requests that typically arrives right after readiness.
                time.sleep(3.0)
                for _task in _task_names:
                    if _task == "retrieval":
                        continue
                    t0 = time.perf_counter()
                    try:
                        _pool.merge_one(_task)
                        print(
                            f"  [MERGE] task '{_task}' merged in {time.perf_counter() - t0:.1f}s"
                            f" ({_pool.merge_progress})",
                            flush=True,
                        )
                    except Exception as _e:
                        # Isolate failures: the task stays on the PEFT fallback
                        # (correct output, slower) instead of killing the merge
                        # thread and stranding every later task too.
                        print(
                            f"  [MERGE] task '{_task}' FAILED ({_e}); "
                            "staying on PEFT fallback",
                            flush=True,
                        )
                # Warm each merged model once (oneDNN shape kernels + first
                # forward on the fresh weights) so user requests never hit a
                # cold path. Runs here instead of blocking startup; forwards
                # go straight to the merged copy (not pool.set_adapter) so
                # they never race the inference worker's active model. The
                # tokenizer call must mirror custom_st's truncation settings:
                # the shared Rust backend's truncation state is mutated per
                # call, so a no-truncation call here could race the inference
                # worker into encoding without truncation.
                for _task in _task_names:
                    if _task == "retrieval" or _task not in _pool.merged:
                        continue
                    try:
                        with torch.no_grad():
                            _b = _transformer.tokenizer(
                                [f"warmup {_task}"],
                                return_tensors="pt",
                                padding=True,
                                truncation=True,
                                max_length=_transformer.max_seq_length,
                            )
                            _pool.merged[_task](**_b)
                    except Exception as _e:  # warmup is best-effort
                        print(f"  [MERGE] warmup '{_task}' failed: {_e}", flush=True)

            _merge_thread = threading.Thread(
                target=_merge_remaining, name="lora-merge", daemon=True
            )
            # Started after the sync warmup below: merging in parallel with the
            # warmup encodes contends for all 12 threads and slows readiness.
        except Exception as e:
            print(f"      [WARN] LoRA merge pool failed, staying on PEFT: {e}")
    else:
        # Stock PEFT path: still short-circuit the per-request .to()/.eval()
        # module-tree sweeps (see TaskModelPool.train/_apply notes). Measured
        # ~-17 ms per single-text request and ~-21 ms per 10-text batch on
        # this machine, at zero memory cost.
        if CPU_PACK_ENABLED and not hot:
            try:
                from cpu_inference import pack_embedding

                pack_embedding(embedding_model._first_module())
                stage("embedding BF16 projections packed")
            except Exception as e:
                print(f"      [WARN] embedding packing skipped, using PEFT: {e}")
        try:
            _short_circuit_module_sweeps(embedding_model._first_module().model)
            stage("embedding sweep short-circuit applied")
        except Exception as e:
            print(f"      [WARN] sweep short-circuit failed: {e}")

    # Load reranker model
    print(f"\n[2/2] Loading reranker model from: {RERANKER_MODEL_PATH}")
    try:
        from transformers import AutoModel

        reranker_model = AutoModel.from_pretrained(
            RERANKER_MODEL_PATH,
            trust_remote_code=True,
            dtype=MODEL_DTYPE,
            attn_implementation="sdpa",
        )
        reranker_model.to(device=torch.device("cpu"), dtype=MODEL_DTYPE)
        reranker_model.eval()
        if TORCH_COMPILE_ENABLED:
            reranker_model = torch.compile(
                reranker_model, mode=TORCH_COMPILE_MODE, dynamic=True
            )
        print("      [OK] Reranker model loaded")
        try:
            _patch_reranker_forward(reranker_model)
        except Exception as e:
            print(f"      [WARN] reranker forward patch failed (using stock): {e}")
        else:
            if CPU_PACK_ENABLED:
                try:
                    from cpu_inference import pack_reranker

                    pack_reranker(reranker_model)
                    stage("reranker BF16 projections packed")
                except Exception as e:
                    print(f"      [WARN] reranker packing skipped, using eager: {e}")
        stage("reranker model loaded")
    except Exception as e:
        print(f"      [FAIL] Failed to load reranker model: {e}")
        raise

    # Experimental. Validate both local tokenizers before exposing either path.
    if (
        os.getenv("JINA_FAST_TOKENIZERS", "0").lower() in {"1", "true", "on"}
        and not TORCH_COMPILE_ENABLED
        and not LORA_MERGE_ENABLED
    ):
        try:
            from cpu_tokenizers import install

            install(embedding_model._first_module(), reranker_model)
            stage("fast tokenizers verified")
        except Exception as exc:
            print(f"      [WARN] Using original tokenizers: {exc}")

    embedding_executor = ThreadPoolExecutor(
        max_workers=EMBEDDING_INFERENCE_WORKERS,
        thread_name_prefix="embedding-inference",
    )
    reranker_executor = ThreadPoolExecutor(
        max_workers=RERANKER_INFERENCE_WORKERS,
        thread_name_prefix="reranker-inference",
    )
    print(
        "      [OK] Inference workers ready "
        f"(embedding={EMBEDDING_INFERENCE_WORKERS}, reranker={RERANKER_INFERENCE_WORKERS})"
    )

    # Initialize dynamic batching lock (needs running event loop)
    _batch_flush_lock = asyncio.Lock()

    print("\n" + "=" * 60)
    print("Server ready!")
    print("=" * 60)

    # Warmup: pre-allocate memory, trigger oneDNN JIT kernel compilation and
    # leave the fast path hot. Only the dominant retrieval workload (both
    # prompt variants + a 32-text batch) and the reranker block the startup;
    # the other tasks are warmed in the background merge thread.
    print("\n[WARMUP] Pre-warming models...")
    warm_tasks = [
        ("retrieval", "query"),
        ("retrieval", "document"),
    ]
    warm_batch = [
        "dummy_text_here_put_your_string_lol1234567890 vgyfsFewwg4rgeghrafW\tEDDDDD₫fvvv俄国v恶个过程各方位"
    ]
    for task, prompt in warm_tasks:
        kwargs = {
            "task": task,
            "convert_to_numpy": False,
            "normalize_embeddings": True,
        }
        if prompt is not None:
            kwargs["prompt_name"] = prompt
        _ = await _encode_embeddings(warm_batch, kwargs)
    # batched shape warmup (32 short texts in one encode call)
    _ = await _encode_embeddings(
        [f"warmup text {i}" for i in range(32)],
        {
            "task": "retrieval",
            "prompt_name": "query",
            "convert_to_numpy": False,
            "normalize_embeddings": True,
            "batch_size": 32,
        },
    )
    try:
        _ = await _rerank_documents(
            "warmup query",
            ["dummy_text_here_put_your_string_lol"],
            top_n=1,
            batch_size=64,
        )
        _ = await _rerank_documents(
            "warmup query",
            [f"warmup document number {i} with some content" for i in range(16)],
            top_n=1,
            batch_size=16,
        )
    except Exception:
        pass
    _mixed_ready = await _check_mixed()
    if _mixed_ready:
        print("      [OK] Mixed LoRA batch check passed")
    print("      [OK] Models pre-warmed")
    stage("warmup done")

    # Now that the server is warm and about to accept traffic, merge the
    # remaining task adapters in the background (each takes ~1.5 s; until a
    # task's merge lands, its requests use the stock PEFT path).
    if _merge_thread is not None:
        _merge_thread.start()

    try:
        yield
    finally:
        # Cleanup
        print("Shutting down...")
        _mixed_ready = False
        if embedding_executor is not None:
            embedding_executor.shutdown(wait=True, cancel_futures=False)
            embedding_executor = None
        if reranker_executor is not None:
            reranker_executor.shutdown(wait=True, cancel_futures=False)
            reranker_executor = None


app = FastAPI(
    title="Jina Embedding & Reranker Server",
    description="OpenAI-compatible API for embeddings + reranking",
    version="1.5.0",
    lifespan=lifespan,
)


# =============================================================================
# Request/Response Models
# =============================================================================


class EmbeddingRequest(BaseModel):
    """OpenAI-compatible embedding request."""

    input: Union[str, List[str]] = Field(..., description="Text to embed")
    model: str = Field(default="jina-embeddings-v5-text-small")
    encoding_format: str = Field(default="float", description="float or base64")
    batch_size: int = Field(
        default=32, ge=1, le=128, description="Batch size for processing"
    )
    task: str = Field(
        default="retrieval",
        description="Task adapter: retrieval, text-matching, clustering, classification",
    )
    prompt_name: Optional[str] = Field(
        default="query",
        description="For retrieval task only: 'query' or 'document'. Required when task='retrieval'.",
    )

    @field_validator("task")
    @classmethod
    def validate_task(cls, v: str) -> str:
        # Accept both plain tasks ("retrieval") and Jina cloud aliases ("retrieval.query")
        # Aliases are resolved after validation — see model_validator below
        if v not in VALID_EMBEDDING_TASKS and v not in TASK_ALIAS_MAP:
            raise ValueError(
                f"Invalid task '{v}'. Must be one of: {VALID_EMBEDDING_TASKS} or aliases: {list(TASK_ALIAS_MAP.keys())}"
            )
        return v

    @field_validator("prompt_name")
    @classmethod
    def validate_prompt_name(cls, v: Optional[str], info) -> Optional[str]:
        if v is not None and v not in VALID_PROMPT_NAMES:
            raise ValueError(
                f"Invalid prompt_name '{v}'. Must be one of: {VALID_PROMPT_NAMES}"
            )
        return v

    @model_validator(mode="after")
    def resolve_task_alias(self) -> "EmbeddingRequest":
        """Expand dot-notation task aliases (e.g. 'retrieval.query') into task + prompt_name."""
        if self.task in TASK_ALIAS_MAP:
            resolved_task, resolved_prompt = TASK_ALIAS_MAP[self.task]
            object.__setattr__(self, "task", resolved_task)
            if self.prompt_name is None:
                object.__setattr__(self, "prompt_name", resolved_prompt)
        # Retrieval task requires prompt_name
        if self.task == "retrieval" and self.prompt_name is None:
            raise ValueError(
                "prompt_name is required when task='retrieval'. Use 'query' or 'document'."
            )
        return self


class EmbeddingObject(BaseModel):
    """Single embedding object."""

    object: str = "embedding"
    index: int
    embedding: List[float]


class EmbeddingResponse(BaseModel):
    """OpenAI-compatible embedding response."""

    object: str = "list"
    data: List[EmbeddingObject]
    model: str
    usage: dict


class RerankRequest(BaseModel):
    """Rerank request (Jina/Cohere style)."""

    model: str = Field(default="jina-reranker-v3")
    query: str = Field(..., description="Search query")
    documents: List[str] = Field(..., description="Documents to rerank")
    top_n: Optional[int] = Field(default=None, description="Return only top N results")
    return_documents: bool = Field(
        default=False, description="Include document text in response"
    )
    batch_size: int = Field(
        default=RERANKER_DEFAULT_BLOCK_SIZE,
        ge=1,
        le=256,
        description="Maximum documents in one reranker forward pass",
    )


class RerankResult(BaseModel):
    """Single rerank result."""

    index: int
    relevance_score: float
    document: Optional[str] = None


class RerankResponse(BaseModel):
    """Rerank response."""

    model: str
    results: List[RerankResult]
    usage: dict


# =============================================================================
# File & Batch Models (OpenAI Batch API)
# =============================================================================


class FileObject(BaseModel):
    """OpenAI File object."""

    id: str
    object: str = "file"
    bytes: int
    created_at: int
    filename: str
    purpose: str
    status: str = "uploaded"


class FileListResponse(BaseModel):
    """List of files."""

    object: str = "list"
    data: List[FileObject]


class BatchRequest(BaseModel):
    """Batch creation request."""

    input_file_id: str
    endpoint: str = "/v1/embeddings"
    completion_window: str = "24h"
    metadata: Optional[Dict[str, str]] = None


class BatchObject(BaseModel):
    """OpenAI Batch object."""

    id: str
    object: str = "batch"
    endpoint: str
    errors: Optional[Dict[str, Any]] = None
    input_file_id: str
    completion_window: str
    status: str
    output_file_id: Optional[str] = None
    error_file_id: Optional[str] = None
    created_at: int
    in_progress_at: Optional[int] = None
    expires_at: Optional[int] = None
    finalizing_at: Optional[int] = None
    completed_at: Optional[int] = None
    failed_at: Optional[int] = None
    expired_at: Optional[int] = None
    cancelling_at: Optional[int] = None
    cancelled_at: Optional[int] = None
    request_counts: Dict[str, int] = Field(
        default_factory=lambda: {"total": 0, "completed": 0, "failed": 0}
    )
    metadata: Optional[Dict[str, str]] = None


class BatchListResponse(BaseModel):
    """List of batches."""

    object: str = "list"
    data: List[BatchObject]


# =============================================================================
# Endpoints
# =============================================================================


@app.get("/")
async def root():
    """Health check."""
    return {
        "status": "ok",
        "models": {
            "embedding": embedding_model is not None,
            "reranker": reranker_model is not None,
        },
    }


@app.get("/v1/models")
async def list_models():
    """List available models."""
    return {
        "object": "list",
        "data": [
            {
                "id": "jina-embeddings-v5-text-small",
                "object": "model",
                "owned_by": "jina-ai",
            },
            {
                "id": "jina-reranker-v3",
                "object": "model",
                "owned_by": "jina-ai",
            },
        ],
    }


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    """
    Create embeddings for input text(s).
    OpenAI-compatible endpoint with dynamic batching.
    """
    if embedding_model is None:
        raise HTTPException(status_code=503, detail="Embedding model not loaded")

    # Normalize input to list
    texts = [request.input] if isinstance(request.input, str) else request.input

    if not texts:
        raise HTTPException(status_code=400, detail="Input cannot be empty")

    start_time = time.time()

    # Submit to dynamic batch queue when available and request is small enough
    if _batch_flush_lock is not None and len(texts) <= BATCH_MAX_SIZE:
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        _pending_embeddings.append(
            _PendingEmbedRequest(
                texts=texts,
                task=request.task,
                prompt_name=request.prompt_name,
                batch_size=request.batch_size,
                future=future,
            )
        )

        # Flush immediately if we hit max batch size, otherwise schedule timer
        if len(_pending_embeddings) == BATCH_MAX_SIZE:
            loop.create_task(_safe_flush())
        else:
            _schedule_batch_flush()

        all_embeddings = await future
    else:
        # Fallback: encode directly (large single requests or before lifespan init)
        encode_kwargs = {
            "task": request.task,
            "normalize_embeddings": True,
            "batch_size": request.batch_size,
            "convert_to_numpy": False,
        }
        if request.prompt_name is not None:
            encode_kwargs["prompt_name"] = request.prompt_name
        all_embeddings = await _encode_embeddings(texts, encode_kwargs)

    if REQUEST_TIMING_LOG:
        elapsed = time.time() - start_time
        print(
            f"  [INFO] Processed {len(texts)} texts in {elapsed:.2f}s "
            f"({len(texts) / elapsed:.1f} texts/s)",
            flush=True,
        )

    # Build response
    data = []
    total_tokens = 0

    for i, emb in enumerate(all_embeddings):
        data.append(
            EmbeddingObject(
                object="embedding",
                index=i,
                embedding=emb.tolist(),
            )
        )
        # Estimate tokens (rough)
        total_tokens += len(texts[i].split()) * 2

    return EmbeddingResponse(
        object="list",
        data=data,
        model=request.model,
        usage={
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
            "batch_size": request.batch_size,
        },
    )


@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest):
    """
    Rerank documents based on query relevance.
    Jina/Cohere style endpoint.
    """
    if reranker_model is None:
        raise HTTPException(status_code=503, detail="Reranker model not loaded")

    if not request.documents:
        raise HTTPException(status_code=400, detail="Documents cannot be empty")

    if not request.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Rerank using model's built-in rerank method with batch control
    start_time = time.time()
    results = await _rerank_documents(
        query=request.query,
        documents=request.documents,
        top_n=request.top_n,
        batch_size=request.batch_size,
    )

    elapsed = time.time() - start_time
    if REQUEST_TIMING_LOG:
        print(
            f"  [INFO] Reranked {len(request.documents)} documents in {elapsed:.2f}s "
            f"(batch_size={request.batch_size})"
        )

    # Build response
    rerank_results = []
    for r in results:
        rerank_results.append(
            RerankResult(
                index=r["index"],
                relevance_score=r["relevance_score"],
                document=r["document"] if request.return_documents else None,
            )
        )

    # Estimate tokens
    total_tokens = len(request.query.split()) * 2
    for doc in request.documents:
        total_tokens += len(doc.split()) * 2

    return RerankResponse(
        model=request.model,
        results=rerank_results,
        usage={
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
            "batch_size": request.batch_size,
            "elapsed_time": f"{elapsed:.3f}s",
        },
    )


# =============================================================================
# File Endpoints (OpenAI Files API)
# =============================================================================


@app.post("/v1/files", response_model=FileObject)
async def upload_file(file: UploadFile = File(...), purpose: str = "batch"):
    """
    Upload a file for batch processing.
    Expects JSONL format with one request per line.
    """
    if purpose != "batch":
        raise HTTPException(status_code=400, detail="Only 'batch' purpose is supported")

    # Read file content
    content = await file.read()

    # Generate file ID
    file_id = f"file-{uuid.uuid4().hex[:24]}"
    created_at = int(time.time())

    # Store file
    files_storage[file_id] = {
        "id": file_id,
        "bytes": len(content),
        "created_at": created_at,
        "filename": file.filename or "batch.jsonl",
        "purpose": purpose,
        "status": "uploaded",
        "content": content,
    }

    print(f"  [INFO] Uploaded file {file_id}: {file.filename} ({len(content)} bytes)")

    return FileObject(
        id=file_id,
        bytes=len(content),
        created_at=created_at,
        filename=file.filename or "batch.jsonl",
        purpose=purpose,
        status="uploaded",
    )


@app.get("/v1/files", response_model=FileListResponse)
async def list_files(purpose: str = "batch"):
    """List all uploaded files."""
    files = []
    for file_id, file_data in files_storage.items():
        if purpose and file_data.get("purpose") != purpose:
            continue
        files.append(
            FileObject(
                id=file_data["id"],
                bytes=file_data["bytes"],
                created_at=file_data["created_at"],
                filename=file_data["filename"],
                purpose=file_data["purpose"],
                status=file_data.get("status", "uploaded"),
            )
        )
    return FileListResponse(object="list", data=files)


@app.get("/v1/files/{file_id}", response_model=FileObject)
async def get_file(file_id: str):
    """Get file metadata."""
    if file_id not in files_storage:
        raise HTTPException(status_code=404, detail="File not found")

    file_data = files_storage[file_id]
    return FileObject(
        id=file_data["id"],
        bytes=file_data["bytes"],
        created_at=file_data["created_at"],
        filename=file_data["filename"],
        purpose=file_data["purpose"],
        status=file_data.get("status", "uploaded"),
    )


@app.delete("/v1/files/{file_id}")
async def delete_file(file_id: str):
    """Delete a file."""
    if file_id not in files_storage:
        raise HTTPException(status_code=404, detail="File not found")

    del files_storage[file_id]
    print(f"  [INFO] Deleted file {file_id}")
    return {"id": file_id, "object": "file", "deleted": True}


@app.get("/v1/files/{file_id}/content")
async def get_file_content(file_id: str):
    """Get file content (for output files)."""
    if file_id not in files_storage:
        raise HTTPException(status_code=404, detail="File not found")

    file_data = files_storage[file_id]
    content = file_data.get("content", b"")
    return Response(
        content=content,
        media_type="application/jsonl",
        headers={
            "Content-Disposition": f'attachment; filename="{file_data["filename"]}"'
        },
    )


# =============================================================================
# Batch Processing Logic
# =============================================================================


def _build_batch_object(batch: Dict[str, Any]) -> BatchObject:
    """Construct a BatchObject from batch storage dict."""
    return BatchObject(
        id=batch["id"],
        endpoint=batch["endpoint"],
        input_file_id=batch["input_file_id"],
        completion_window=batch["completion_window"],
        status=batch["status"],
        created_at=batch["created_at"],
        in_progress_at=batch.get("in_progress_at"),
        completed_at=batch.get("completed_at"),
        failed_at=batch.get("failed_at"),
        output_file_id=batch.get("output_file_id"),
        error_file_id=batch.get("error_file_id"),
        errors=batch.get("errors"),
        request_counts=batch.get(
            "request_counts", {"total": 0, "completed": 0, "failed": 0}
        ),
        metadata=batch.get("metadata"),
    )


async def process_batch_job(batch_id: str):
    """Background task to process a batch job.

    Optimization: collect all texts from same task/prompt_name group,
    batch-encode them in a single model call, then distribute results.
    """
    global embedding_model

    if batch_id not in batches_storage:
        return

    batch = batches_storage[batch_id]
    input_file_id = batch["input_file_id"]

    if input_file_id not in files_storage:
        batch["status"] = "failed"
        batch["failed_at"] = int(time.time())
        batch["errors"] = {"message": "Input file not found"}
        return

    # Update status to in_progress
    batch["status"] = "in_progress"
    batch["in_progress_at"] = int(time.time())
    print(f"  [BATCH] Starting batch {batch_id}")

    try:
        # Read input file
        input_content = files_storage[input_file_id]["content"].decode("utf-8")
        lines = [
            line.strip() for line in input_content.strip().split("\n") if line.strip()
        ]

        total_requests = len(lines)
        default_batch_size = 32

        # ---- Phase 1: Parse all requests, collect valid embedding tasks ----
        # Group: (task, prompt_name) -> [(line_index, text_list)]
        task_groups: Dict[tuple, List[tuple]] = {}
        # Per-line metadata for reconstruction
        line_meta: List[Dict[str, Any]] = []
        parse_errors: List[tuple] = []  # (index, custom_id, error_msg)

        for i, line in enumerate(lines):
            custom_id = f"request-{i}"
            try:
                request_data = json.loads(line)
                custom_id = request_data.get("custom_id", f"request-{i}")
                body = request_data.get("body", {})

                endpoint = request_data.get("endpoint") or batch.get("endpoint")
                if endpoint != "/v1/embeddings":
                    raise ValueError(f"Unsupported endpoint: {endpoint}")

                # Extract input texts
                input_texts = body.get("input", [])
                if isinstance(input_texts, str):
                    input_texts = [input_texts]
                if not input_texts or embedding_model is None:
                    raise ValueError("No input texts or model not loaded")

                # Resolve task/prompt_name
                task = body.get("task", "retrieval")
                prompt_name = body.get("prompt_name", None)
                if task in TASK_ALIAS_MAP:
                    task, prompt_name = TASK_ALIAS_MAP[task]
                if task not in VALID_EMBEDDING_TASKS:
                    raise ValueError(
                        f"Invalid task '{task}'. Must be one of: {VALID_EMBEDDING_TASKS}"
                    )
                if prompt_name is not None and prompt_name not in VALID_PROMPT_NAMES:
                    raise ValueError(
                        f"Invalid prompt_name '{prompt_name}'. Must be one of: {VALID_PROMPT_NAMES}"
                    )

                group_key = (task, prompt_name)
                if group_key not in task_groups:
                    task_groups[group_key] = []
                task_groups[group_key].append((i, input_texts))

                line_meta.append(
                    {
                        "index": i,
                        "custom_id": custom_id,
                        "group_key": group_key,
                        "text_count": len(input_texts),
                        "model": body.get("model", "jina-embeddings-v5-text-small"),
                        "texts": input_texts,
                    }
                )

            except Exception as e:
                parse_errors.append((i, custom_id, str(e)))

        # ---- Phase 2: Batch-encode per (task, prompt_name) group ----
        # Maps: line_index -> list[torch.Tensor] (embeddings for that line)
        embeddings_by_line: Dict[int, list] = {}

        for (task, prompt_name), entries in _ordered_groups(task_groups):
            # Flatten all texts in this group, tracking which line they belong to
            flat_texts: List[str] = []
            line_spans: List[tuple] = []  # (line_index, start, end)
            offset = 0
            for line_idx, texts in entries:
                flat_texts.extend(texts)
                line_spans.append((line_idx, offset, offset + len(texts)))
                offset += len(texts)

            encode_kwargs = {
                "task": task,
                "normalize_embeddings": True,
                "batch_size": default_batch_size,
                "convert_to_numpy": False,
            }
            if prompt_name is not None:
                encode_kwargs["prompt_name"] = prompt_name

            all_embs = await _encode_embeddings(flat_texts, encode_kwargs)

            # Distribute embeddings back to their originating lines
            for line_idx, start, end in line_spans:
                embeddings_by_line[line_idx] = all_embs[start:end]

        # ---- Phase 3: Build results ----
        results: List[Dict[str, Any]] = []
        completed = 0
        failed = len(parse_errors)

        # Successful lines (in original order)
        for meta in line_meta:
            idx = meta["index"]
            embs = embeddings_by_line.get(idx, [])
            response_data = []
            total_tokens = 0
            for emb_idx, emb in enumerate(embs):
                response_data.append(
                    {
                        "object": "embedding",
                        "index": emb_idx,
                        "embedding": emb.tolist(),
                    }
                )
                total_tokens += len(meta["texts"][emb_idx].split()) * 2

            results.append(
                {
                    "id": f"resp-{uuid.uuid4().hex[:24]}",
                    "custom_id": meta["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": {
                            "object": "list",
                            "data": response_data,
                            "model": meta["model"],
                            "usage": {
                                "prompt_tokens": total_tokens,
                                "total_tokens": total_tokens,
                            },
                        },
                    },
                    "error": None,
                }
            )
            completed += 1

        # Failed lines from parse errors
        for err_idx, custom_id, err_msg in parse_errors:
            results.append(
                {
                    "id": f"resp-{uuid.uuid4().hex[:24]}",
                    "custom_id": custom_id,
                    "response": None,
                    "error": {"message": err_msg, "type": "processing_error"},
                }
            )

        # Preserve the existing custom_id ordering regardless of inference order.
        results.sort(key=lambda r: r["custom_id"])

        # Update progress
        batch["request_counts"] = {
            "total": total_requests,
            "completed": completed,
            "failed": failed,
        }

        # ---- Phase 4: Create output file ----
        output_content = "\n".join(json.dumps(r) for r in results)
        output_bytes = output_content.encode("utf-8")
        output_file_id = f"file-{uuid.uuid4().hex[:24]}"
        files_storage[output_file_id] = {
            "id": output_file_id,
            "bytes": len(output_bytes),
            "created_at": int(time.time()),
            "filename": f"batch_{batch_id}_output.jsonl",
            "purpose": "batch_output",
            "status": "uploaded",
            "content": output_bytes,
        }

        # Update batch status
        batch["status"] = "completed"
        batch["completed_at"] = int(time.time())
        batch["output_file_id"] = output_file_id
        batch["request_counts"] = {
            "total": total_requests,
            "completed": completed,
            "failed": failed,
        }

        print(
            f"  [BATCH] Completed batch {batch_id}: {completed}/{total_requests} succeeded, {failed} failed"
        )

    except Exception as e:
        batch["status"] = "failed"
        batch["failed_at"] = int(time.time())
        batch["errors"] = {"message": str(e)}
        print(f"  [BATCH] Failed batch {batch_id}: {e}")


# =============================================================================
# Batch Endpoints (OpenAI Batch API)
# =============================================================================


@app.post("/v1/batches", response_model=BatchObject)
async def create_batch(request: BatchRequest, background_tasks: BackgroundTasks):
    """Create a new batch job."""
    if request.input_file_id not in files_storage:
        raise HTTPException(status_code=404, detail="Input file not found")

    if request.endpoint != "/v1/embeddings":
        raise HTTPException(
            status_code=400, detail="Only /v1/embeddings endpoint is supported"
        )

    # Generate batch ID
    batch_id = f"batch_{uuid.uuid4().hex[:24]}"
    created_at = int(time.time())

    # Create batch
    batch = {
        "id": batch_id,
        "endpoint": request.endpoint,
        "input_file_id": request.input_file_id,
        "completion_window": request.completion_window,
        "status": "validating",
        "created_at": created_at,
        "metadata": request.metadata,
        "request_counts": {"total": 0, "completed": 0, "failed": 0},
    }
    batches_storage[batch_id] = batch

    print(f"  [BATCH] Created batch {batch_id} with input file {request.input_file_id}")

    # Start background processing
    background_tasks.add_task(process_batch_job, batch_id)

    return _build_batch_object(batch)


@app.get("/v1/batches", response_model=BatchListResponse)
async def list_batches(limit: int = 20):
    """List all batch jobs."""
    batches = [
        _build_batch_object(batch_data) for batch_data in batches_storage.values()
    ]
    return BatchListResponse(object="list", data=batches[:limit])


@app.get("/v1/batches/{batch_id}", response_model=BatchObject)
async def get_batch(batch_id: str):
    """Get batch job status."""
    if batch_id not in batches_storage:
        raise HTTPException(status_code=404, detail="Batch not found")

    batch = batches_storage[batch_id]
    return _build_batch_object(batch)


@app.post("/v1/batches/{batch_id}/cancel", response_model=BatchObject)
async def cancel_batch(batch_id: str):
    """Cancel a batch job."""
    if batch_id not in batches_storage:
        raise HTTPException(status_code=404, detail="Batch not found")

    batch = batches_storage[batch_id]

    if batch["status"] in ["completed", "failed", "cancelled", "expired"]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot cancel batch with status: {batch['status']}",
        )

    batch["status"] = "cancelled"
    batch["cancelled_at"] = int(time.time())

    print(f"  [BATCH] Cancelled batch {batch_id}")

    return _build_batch_object(batch)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    if "--prepare-lora" in sys.argv[1:]:
        if not CPU_PACK_ENABLED:
            raise SystemExit("LoRA preparation requires packed BF16 CPU inference")
        encoder = _load_embedding(hot=True)
        cache = encoder._first_module().model.adapter_cache
        for image in cache.prepare():
            print(f"  [OK] {image} ({image.stat().st_size / 2**20:.2f} MiB)")
        print(f"Prepared {len(cache.sources)} LoRA images, rebuilt {cache.rebuilds}")
        raise SystemExit(0)

    import uvicorn

    print("""
    ============================================================
         Jina Embedding & Reranker Server
    ============================================================
      Endpoints:
         POST /v1/embeddings  - Create embeddings
         POST /v1/rerank      - Rerank documents
         POST /v1/files       - Upload batch file
         GET  /v1/files       - List files
         GET  /v1/files/{id}  - Get file info
         GET  /v1/files/{id}/content - Download file
         POST /v1/batches     - Create batch job
         GET  /v1/batches     - List batches
         GET  /v1/batches/{id}- Get batch status
         GET  /v1/models      - List models
         GET  /               - Health check
    ============================================================
      Server running on http://0.0.0.0:8000
    ============================================================
    """)

    uvicorn.run(
        "jina_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        access_log=ACCESS_LOG_ENABLED,
    )
