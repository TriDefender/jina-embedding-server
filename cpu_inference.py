"""Inference-only BF16 projections for the local Jina Qwen3 checkpoints.

The backbone is packed once. A and B remain separate per task: even with
unit scale, adding B(A(x)) after rounding W(x) differs from merging weights.
"""

from __future__ import annotations

import copy
import json
import logging
import mmap
import os
import sys
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from transformers.modeling_outputs import BaseModelOutputWithPast

from native_cpu import Adapters, Panels, Prefix, Workspace, configure


def pack_embedding(transformer, *, cold_tasks=(), cache_dir=None, direct=False):
    """Swap the inference backbone only after all weight conversions succeed."""
    if transformer.tokenizer.padding_side != "right":
        raise ValueError("expected a right-padding embedding tokenizer")
    tasks = tuple(transformer.config.task_names)
    if not tasks or "retrieval" not in tasks:
        raise ValueError("unknown adapter configuration")
    backbone = transformer.model.base_model.model
    candidate = Packed(backbone, tasks=tasks)
    if cold_tasks:
        from lora_cache import AdapterCache

        if tasks != ("retrieval",):
            raise ValueError("expected only the pinned retrieval adapter")
        candidate.adapter_cache = AdapterCache(
            backbone.name_or_path,
            candidate.layers,
            cold_tasks,
            cache_dir,
            direct=direct,
        )
        candidate.tasks = tasks + tuple(cold_tasks)
    candidate.set_adapter(getattr(transformer, "_active_task", None) or "retrieval")
    # custom_st validates the selected task before calling set_adapter().
    if cold_tasks:
        transformer.config.task_names = list(candidate.tasks)
    transformer.model = candidate


@torch.inference_mode()
def encode_mixed(encoder, inputs):
    """Fast path for already queued independent one-text task groups."""
    if not 2 <= len(inputs) <= 4 or len(encoder) != 1 or encoder.truncate_dim:
        return None
    transformer = encoder._first_module()
    model = transformer.model
    if not isinstance(model, Packed) or not model.native or not model.native.team:
        return None
    names = [task for task, _, _ in inputs]
    if not model.can_mix(names):
        return None
    ids = []
    for task, prompt, text in inputs:
        if len(text) > 384:
            return None
        name = prompt if prompt is not None else encoder.default_prompt_name
        prefix = encoder.prompts[name] if name is not None else ""
        batch = encoder.tokenize([prefix + text], task=task)
        tokens = batch["input_ids"]
        if not 2 <= tokens.size(1) <= 64 or not batch["attention_mask"].all():
            return None
        ids.append(tokens)
    if sum(x.size(1) for x in ids) > 240:
        return None
    hidden = model.mixed(ids, names)
    # Repeat the custom transformer normalization and SentenceTransformer's
    # normalize_embeddings=True pass at the original one-row shape.
    return [F.normalize(F.normalize(row, dim=-1), dim=1)[0] for row in hidden.split(1)]


def pack_reranker(model):
    """Cache only the template preceding the document count, never request data."""
    markers = (model.doc_embed_token_id, model.query_embed_token_id)
    candidate = Packed(model.model, markers=markers)
    model._ensure_tokenizer()
    formatter = sys.modules[type(model).__module__].format_docs_prompts_func

    def prompt_ids(count, query="Q"):
        prompt = formatter(
            query, ["D"] * count, special_tokens=model.special_tokens, no_thinking=True
        )
        return model._tokenizer([prompt], return_tensors="pt").input_ids

    first, second = prompt_ids(1), prompt_ids(2)
    # The shipped template has 96 shared tokens. Recheck actual token IDs
    # on every request, and bypass the prefix if the template ever changes.
    if (
        first.size(1) >= 128
        and second.size(1) >= 128
        and torch.equal(first[:, :96], second[:, :96])
        and first[0, 96] != second[0, 96]
        and all(token not in first[:, :96] for token in markers)
    ):
        candidate.prime(first, 96)
        if candidate.native:
            # Only fixed templates, created before accepting any request.
            # Bound the extra cache even if users vary the document count.
            suffixes = []
            for count in (1, 2, 3, 4, 8, 16):
                a, b = prompt_ids(count), prompt_ids(count, "猫")
                limit = min(128, a.size(1), b.size(1))
                diff = (a[:, :limit] != b[:, :limit]).nonzero()
                if diff.numel() and torch.equal(a[:, :96], candidate.prefix_ids):
                    end = int(diff[0, 1])
                    if end > 96 and all(t not in a[:, :end] for t in markers):
                        suffixes.append(a[0, 96:end])
            candidate.prime_suffixes(suffixes)
    # The projector and tied lm_head can keep the original file mapping live.
    # The service forward only uses the projector and never computes LM logits.
    projector = copy.deepcopy(model.projector)
    model.model = candidate
    model.projector = projector
    model.lm_head = nn.Identity()


class _Weights:
    """Read just one projection at a time from an already loaded safetensors file.

    Touching the entire original mmap keeps it resident alongside packed weights
    until the last view (often a tiny norm) dies. Map independent short ranges.
    The checkpoint has already been validated by the transformers loader.
    """

    def __init__(self, file, prefix):
        self.file = file
        self.prefix = prefix
        size = int.from_bytes(file.read(8), "little")
        self.header = json.loads(file.read(size))
        self.start = 8 + size

    def read(self, name, shape):
        spec = self.header[self.prefix + name + ".weight"]
        start, end = spec["data_offsets"]
        if (
            spec["dtype"] != "BF16"
            or spec["shape"] != list(shape)
            or end - start != 2 * shape.numel()
        ):
            raise ValueError(f"unexpected BF16 weight: {name}")
        offset = self.start + start
        skip = offset % mmap.ALLOCATIONGRANULARITY
        view = mmap.mmap(
            self.file.fileno(),
            skip + end - start,
            access=mmap.ACCESS_COPY,
            offset=offset - skip,
        )
        return torch.frombuffer(view, dtype=torch.bfloat16, offset=skip).view(shape)


def _pack(weights):
    w = torch.cat(weights) if len(weights) > 1 else weights[0]
    return torch.ops.mkldnn._reorder_linear_weight(w.detach(), 64)


def _linear(x, w):
    return torch.ops.mkldnn._linear_pointwise(x, w, None, "none", [], None)


class _Projection:
    """Concatenate projections sharing the same input, including LoRA A."""

    def __init__(self, weights, tasks, parent, path, *names):
        modules = [getattr(parent, name) for name in names]
        for m in modules:
            if (
                m.bias is not None
                or m.weight.dtype != torch.bfloat16
                or m.weight.device.type != "cpu"
            ):
                raise ValueError("expected bias-free BF16 projections")
        self.weight = _pack(
            [
                weights.read(path + name, m.weight.shape)
                for name, m in zip(names, modules)
            ]
        )
        self.sizes = [m.out_features for m in modules]
        self.lora_names = tuple("base_model.model." + path + name for name in names)
        self.adapters = {}
        self.panels = {}
        for task in tasks:
            for m in modules:
                if (
                    m.scaling[task] != 1
                    or m.merged
                    or m.disable_adapters
                    or task in getattr(m, "lora_variant", {})
                    or m.lora_A[task].out_features != 32
                    or m.lora_A[task].weight.dtype != torch.bfloat16
                    or m.lora_B[task].weight.dtype != torch.bfloat16
                    or m.lora_A[task].bias is not None
                    or m.lora_B[task].bias is not None
                ):
                    raise ValueError("expected unmerged rank-32 unit-scale LoRA")
            a = _pack([m.lora_A[task].weight for m in modules])
            bs = [_pack([m.lora_B[task].weight]) for m in modules]
            self.adapters[task] = a, bs

    def bind(self):
        if self.adapters:
            self.panels = {
                task: Panels(self.weight, self.sizes, a, bs)
                for task, (a, bs) in self.adapters.items()
            }
        else:
            self.panels[None] = Panels(self.weight, self.sizes)

    def project(self, x, task, native=None):
        if native is not None:
            if isinstance(task, Adapters):
                return task.project(native, x, self.panels)
            result = native.project(x, self.panels[task])
            if result is not None:
                return result
        y = _linear(x, self.weight)
        if task is not None:
            parts = y.split(self.sizes, -1) if len(self.sizes) > 1 else (y,)
            a, bs = self.adapters[task]
            low = _linear(x, a)
            for out, h, b in zip(parts, low.chunk(len(parts), -1), bs):
                out.add_(_linear(h.contiguous(), b))
        return y

    def __call__(self, x, task, native=None):
        y = self.project(x, task, native)
        return y.split(self.sizes, -1) if len(self.sizes) > 1 else y

    def add(self, residual, x, task, native):
        if native and native.team:
            if isinstance(task, Adapters):
                return task.project(native, x, self.panels, residual=residual)
            out = native.project(x, self.panels[task], residual=residual)
            if out is not None:
                return out
        return residual + self.project(x, task, native)

    def activate(self, x, task, native):
        if native and native.team:
            if isinstance(task, Adapters):
                return task.project(native, x, self.panels, activate=True)
            out = native.project(x, self.panels[task], activate=True)
            if out is not None:
                return out
        gate, up = self(x, task, native)
        return F.silu(gate).mul_(up)


class _Layer:
    def __init__(self, layer, tasks, weights, index):
        attn = layer.self_attn
        mlp = layer.mlp
        self.pre = copy.deepcopy(layer.input_layernorm)
        self.post = copy.deepcopy(layer.post_attention_layernorm)
        self.q_norm = copy.deepcopy(attn.q_norm)
        self.k_norm = copy.deepcopy(attn.k_norm)
        a = f"layers.{index}.self_attn."
        b = f"layers.{index}.mlp."
        self.qkv = _Projection(weights, tasks, attn, a, "q_proj", "k_proj", "v_proj")
        self.o = _Projection(weights, tasks, attn, a, "o_proj")
        self.gate_up = _Projection(weights, tasks, mlp, b, "gate_proj", "up_proj")
        self.down = _Projection(weights, tasks, mlp, b, "down_proj")
        self.prefix = None
        self.suffixes = None
        self.templates = {}

    def __call__(self, x, task, rope, attention, save, select=None):
        native = attention.native
        pre = native.norm(x, self.pre) if native else self.pre(x)
        qkv = self.qkv.project(pre, task, native)
        del pre
        rotated = native and native.rotate(qkv, self.q_norm, self.k_norm, rope)
        heads = (*x.shape[:2], -1, 128)
        q, k, v = (part.view(heads) for part in qkv.split(self.qkv.sizes, -1))
        if not rotated:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if not rotated:
            q, k = apply_rotary_pos_emb(q, k, *rope)
        if attention.prefix:
            if save:
                self.suffixes = (k.clone(), v.clone())
            y = attention.prefixed(self, q, k, v)
        else:
            if save:
                self.prefix = (k[:, :, :save].clone(), v[:, :, :save].clone())
            y = attention(q, k, v)
        # Free prompt-sized buffers before the much wider gate/up projection.
        del qkv, q, k, v
        # Once the last attention has seen the entire context, the remaining
        # operations are position-wise. Only pooling / scoring rows are needed.
        if select is not None:
            x = x.flatten(0, 1).index_select(0, select)[None]
            y = y.flatten(0, 1).index_select(0, select)[None]
        x = self.o.add(x, y, task, native)
        del y
        post = native.norm(x, self.post) if native else self.post(x)
        hidden = self.gate_up.activate(post, task, native)
        del post
        return self.down.add(x, hidden, task, native)


class _Attention:
    """Plan once per prompt. The cached rerank prefix contains K/V only."""

    def __init__(self, width, prefix, compact, native, variant=None):
        self.width = width
        self.prefix = prefix
        self.native = native
        self.variant = variant
        self.workspace = Workspace()
        self.skip = 0
        self.mask = None
        if compact and prefix == 96 and self.native is None:
            # Drop whole query tiles, keeping ATen's original tile size.
            if width < 192:
                self.skip = 96
            elif 256 <= width <= 512:
                self.skip = 64
            if self.skip:
                self.mask = torch.full(
                    (width - self.skip, width), -torch.inf, dtype=torch.float32
                ).triu_(1 + self.skip)

    def with_prefix(self, base, suffixes, k, v):
        def attach(i, x):
            common = base[i].expand(x.size(0), -1, -1, -1)
            if self.variant is None:
                return torch.cat((common, x), 2)
            extra = self.prefix - common.size(2)
            fixed = suffixes[i][self.variant : self.variant + 1, :, :extra]
            return torch.cat((common, fixed, x), 2)

        return attach(0, k), attach(1, v)

    def prefixed(self, layer, q, k, v):
        # A partial final vector still needs the joined tensors for ATen.
        if (
            self.native
            and self.native.team
            and q.size(0) == 1
            and self.prefix + q.size(2) <= self.width // 16 * 16
            and self.variant in layer.templates
        ):
            y = self.native.attention(
                q,
                k,
                v,
                self.prefix,
                self.width,
                self.workspace,
                cache=layer.templates[self.variant],
            )
            if y is not None:
                return y.transpose(1, 2).flatten(2)
        return self(q, *self.with_prefix(layer.prefix, layer.suffixes, k, v))

    def __call__(self, q, k, v):
        if self.native is not None and self.width >= 32:
            y = self.native.attention(q, k, v, self.prefix, self.width, self.workspace)
            if y is not None:
                return y.transpose(1, 2).flatten(2)
        # Preserve both logical widths in the reference SDPA. Trailing keys
        # after the last scoring marker are never visible to a retained row.
        start = self.prefix - self.skip
        tail = self.width - k.size(2)
        length = q.size(2)
        if tail:
            k, v = (F.pad(t, (0, 0, 0, tail)) for t in (k, v))
        if start or tail:
            q = F.pad(q, (0, 0, start, tail))
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=self.mask, is_causal=not self.skip, enable_gqa=True
        )
        return y[:, :, start : start + length].transpose(1, 2).flatten(2)


class _SeparateAttention:
    """Preserve each original SDPA width, causal context and tail algorithm."""

    prefix = 0

    def __init__(self, lengths, native):
        self.lengths = lengths
        self.uniform = len(set(lengths)) == 1
        self.native = native
        self.plans = [_Attention(n, 0, True, native) for n in lengths]
        scratch = Workspace()
        for plan in self.plans:
            plan.workspace = scratch

    def __call__(self, q, k, v):
        if self.uniform:
            # A common width already matches each independent SDPA. Separate
            # sequences along the batch axis without ever padding a request.
            def batch(t):
                return t[0].unflatten(1, (len(self.lengths), -1)).transpose(0, 1)

            return self.plans[0](batch(q), batch(k), batch(v)).flatten(0, 1)[None]
        parts = (t.split(self.lengths, dim=2) for t in (q, k, v))
        return torch.cat(
            [plan(*args) for plan, *args in zip(self.plans, *parts, strict=True)], dim=1
        )


class _Layout:
    """Right-padded batches. Keep projections compact across all 28 layers."""

    prefix = 0

    def __init__(self, mask, compact=False, native=None):
        self.rows = mask.flatten().nonzero().flatten()
        lengths = mask.sum(1)
        self.last = lengths.cumsum(0) - 1
        # Padding is strictly to the right and never attended by a real query.
        # Gather one filler row at pad locations to avoid repeated zero fills.
        gather = mask.flatten().cumsum(0).sub(1).clamp_min_(0).view_as(mask)
        # Keep complete CPU SDPA key tiles. Simply removing all padding from
        # attention changes BF16 reductions, even with an identical causal mask.
        groups = {}
        sizes = lengths.tolist()
        self.width = mask.size(1)
        self.native = native
        self.sizes = sizes
        self.workspace = Workspace()
        for row, length in enumerate(sizes):
            width = 128 if length <= 64 else ((length + 511) // 512) * 512
            width = min(mask.size(1), width)
            groups.setdefault(width, []).append(row)
        self.groups = []
        for width, batch in groups.items():
            indices = gather[batch, :width].flatten()
            qlen = width
            if compact:
                tile, floor = (
                    (32, 32)
                    if width < 192
                    else (64, 192)
                    if width < 768
                    else (256, 768)
                )
                longest = max(sizes[i] for i in batch)
                qlen = min(width, max(floor, (longest + tile - 1) // tile * tile))
            query = indices.view(len(batch), width)[:, :qlen].reshape(-1)
            valid = mask[batch, :qlen].flatten().nonzero().flatten()
            self.groups.append((len(batch), query, indices, valid, query[valid]))

    def __call__(self, q, k, v):
        if self.native is not None and self.width >= 32 and min(self.sizes) > 0:
            # All three inputs are already compact. Retain the original key
            # reduction panels without expanding any padding in memory.
            outputs = []
            start = 0
            for size in self.sizes:
                stop = start + size
                y = self.native.attention(
                    q[:, :, start:stop],
                    k[:, :, start:stop],
                    v[:, :, start:stop],
                    width=self.width,
                    workspace=self.workspace,
                )
                if y is None:
                    break
                outputs.append(y.transpose(1, 2).flatten(2))
                start = stop
            else:
                return torch.cat(outputs, 1)
        return self.attention(q, k, v)

    def attention(self, q, k, v):
        output = None
        for count, query, indices, valid, dest in self.groups:

            def expand(h, rows):
                expanded = h[0].transpose(0, 1).index_select(0, rows)
                return expanded.view(count, -1, *expanded.shape[1:]).transpose(1, 2)

            y = F.scaled_dot_product_attention(
                expand(q, query),
                expand(k, indices),
                expand(v, indices),
                is_causal=True,
                enable_gqa=True,
            )
            y = y.transpose(1, 2).flatten(2).flatten(0, 1).index_select(0, valid)
            if len(self.groups) == 1:
                return y[None]
            if output is None:
                output = y.new_empty((self.rows.numel(), y.size(-1)))
            output.index_copy_(0, dest, y)
        return output[None]


def _distinct_rows(ids, mask):
    """Share work only within this padded embedding batch.

    A literal pad token and tokenizer padding can have the same ID. Include
    the real length, and preserve the original width for SDPA.
    """
    if ids.size(0) == 1:
        return ids, mask, None
    lengths = mask.sum(1, keepdim=True)
    rows, inverse = torch.unique(
        torch.cat((lengths, ids), dim=1), dim=0, return_inverse=True
    )
    if rows.size(0) == ids.size(0):
        return ids, mask, None
    return rows[:, 1:], torch.arange(ids.size(1)) < rows[:, :1], inverse


class Packed(nn.Module):
    """Service-only forward. Consumers read pooled positions or ranking markers."""

    @torch.no_grad()
    def __init__(self, model, tasks=(), markers=None):
        super().__init__()
        cfg = model.config
        if (
            type(model).__name__ != "Qwen3Model"
            or cfg.hidden_size != 1024
            or cfg.head_dim != 128
            or cfg.num_attention_heads != 16
            or cfg.num_key_value_heads != 8
            or cfg.hidden_act != "silu"
            or cfg._attn_implementation != "sdpa"
            or cfg.sliding_window
            or len(model.layers) != 28
        ):
            raise ValueError("unsupported Qwen3 configuration")
        self.config = cfg
        self.compact, self.native = configure()
        self.norm = copy.deepcopy(model.norm)
        self.rotary_emb = model.rotary_emb
        self.task = "retrieval" if tasks else None
        self.tasks = tuple(tasks)
        self.adapter_cache = None
        self.prefix_ids = None
        self.suffix_ids = ()
        self.markers = markers
        path = os.path.join(model.name_or_path, "model.safetensors")
        with open(path, "rb") as file:
            weights = _Weights(file, "" if tasks else "model.")
            table = weights.read("embed_tokens", model.embed_tokens.weight.shape)
            self.embed_tokens = nn.Embedding.from_pretrained(table)
            self.layers = [
                _Layer(layer, tasks, weights, i) for i, layer in enumerate(model.layers)
            ]
        self.eval()
        while self.native is not None:
            try:
                self._prepare_native()
                break
            except (AttributeError, RuntimeError, ValueError) as exc:
                if self.native.team:
                    logging.getLogger("uvicorn.error").warning(
                        "CCD model check failed. Retrying regular native kernels: %s",
                        exc,
                    )
                    self.compact, self.native = configure(allow_ccd=False)
                    continue
                logging.getLogger("uvicorn.error").warning(
                    "Using PyTorch CPU kernels for this model: %s", exc
                )
                self.compact, self.native = False, None

    @torch.inference_mode()
    def _prepare_native(self):
        for layer in self.layers:
            for proj in (layer.qkv, layer.o, layer.gate_up, layer.down):
                proj.bind()
        # Exercise the actual model's prepacked buffers, BF16 norms, RoPE and
        # LoRA rounding. Check both the single-row and multi-row GEMM paths.
        first = self.layers[0]
        gen = torch.Generator(device="cpu").manual_seed(71923)
        for length in (1, 7, 64, 241) if self.native.team else (1, 7, 64):
            x = torch.randn(1, length, 1024, generator=gen, device="cpu").bfloat16()
            rope = self.rotary_emb(x, torch.arange(length)[None])
            reference = first(x, self.task, rope, _Attention(length, 0, False, None), 0)
            result = first(
                x, self.task, rope, _Attention(length, 0, True, self.native), 0
            )
            if not torch.equal(result.view(torch.int16), reference.view(torch.int16)):
                raise RuntimeError(f"native layer mismatch at {length} tokens")
        logging.getLogger("uvicorn.error").info("Jina native BF16 model check passed")

    def set_adapter(self, task):
        if task not in self.tasks:
            raise ValueError(f"unknown adapter: {task}")
        self.task = task

    def can_mix(self, names):
        if any(n not in self.tasks for n in names):
            return False
        return self.adapter_cache is None or len(set(names) - {"retrieval"}) <= 1

    def _run_layers(self, x, task, rope, attention, save, select):
        # Both the oneDNN and native paths borrow the same storage. A cold
        # layer becomes visible only after its read and checksum have finished.
        load = nullcontext()
        if self.adapter_cache is not None and task != "retrieval":
            names = task.names if isinstance(task, Adapters) else (task,)
            load = self.adapter_cache.use(names)
        with load as wait:
            last = len(self.layers) - 1
            for index, layer in enumerate(self.layers):
                if wait is not None:
                    wait(index)
                x = layer(
                    x, task, rope, attention, save, select if index == last else None
                )
        return x

    @property
    def device(self):
        return self.embed_tokens.weight.device

    @torch.inference_mode()
    def mixed(self, ids, names):
        """Pack independent, unpadded singleton inputs from ready task groups."""
        if self.markers is not None or not self.native or not self.native.team:
            raise ValueError("mixed LoRA requires CCD embedding inference")
        if not self.can_mix(names):
            raise ValueError("mixed LoRA tasks exceed available adapters")
        if any(x.ndim != 2 or x.shape[0] != 1 for x in ids):
            raise ValueError("expected one sequence per task group")
        lengths = [x.size(1) for x in ids]
        tasks = Adapters(names, lengths)
        if sum(lengths) > 240:
            raise ValueError("mixed inputs exceed one projection window")
        positions = torch.cat([torch.arange(n) for n in lengths])[None]
        select = torch.tensor(lengths).cumsum(0) - 1
        x = self.embed_tokens(torch.cat(ids, dim=1))
        rope = self.rotary_emb(x, positions)
        attention = _SeparateAttention(lengths, self.native)
        x = self._run_layers(x, tasks, rope, attention, 0, select)
        return self.norm(x)[0]

    @torch.inference_mode()
    def prime(self, ids, length):
        self.forward(ids, save=length)
        self.prefix_ids = ids[:, :length].clone()
        if self.native and self.native.team:
            for layer in self.layers:
                layer.templates = {None: Prefix(layer.prefix)}

    @torch.inference_mode()
    def prime_suffixes(self, suffixes):
        """Precompute the template after the document count with one shared prefix."""
        if not suffixes:
            return
        ids = nn.utils.rnn.pad_sequence(suffixes, batch_first=True)
        start = self.prefix_ids.size(1)
        x = self.embed_tokens(ids)
        rope = self.rotary_emb(x, torch.arange(start, start + ids.size(1))[None])
        # Width 128 keeps all static tokens in a single P @ V reduction panel.
        attention = _Attention(128, start, True, self.native)
        for layer in self.layers:
            x = layer(x, None, rope, attention, ids.size(1))
        # Counts such as 1 and 16 can share the same first number token.
        self.suffix_ids = tuple(tokens.clone() for tokens in suffixes)
        if self.native and self.native.team:
            for layer in self.layers:
                for i, tokens in enumerate(self.suffix_ids):
                    suffix = tuple(
                        t[i : i + 1, :, : tokens.numel()] for t in layer.suffixes
                    )
                    layer.templates[i] = Prefix(layer.prefix, suffix)

    def _prefix(self, ids):
        width = ids.size(1)
        if self.prefix_ids is None or ids.size(0) != 1 or width < 128:
            return 0, None
        length = self.prefix_ids.size(1)
        if not torch.equal(ids[:, :length], self.prefix_ids):
            return 0, None
        if self.native:
            for index, tokens in enumerate(self.suffix_ids):
                end = length + tokens.numel()
                if torch.equal(ids[0, length:end], tokens):
                    # A different first P @ V panel changes BF16 reductions
                    # even for the same prompt prefix. Reuse only that panel.
                    if 192 < width <= 384:
                        end = min(end, width // 2)
                    return end, index
        return length, None

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask=None, use_cache=False, save=0):
        shape = input_ids.shape
        native = self.native.for_width(shape[1]) if self.native else None
        prefix, variant = self._prefix(input_ids)
        layout = None
        inverse = None
        # Right padding never affects the real tokens of a causal decoder.
        # Compact expensive projections but keep attention boundaries intact.
        positions = torch.arange(prefix, shape[1])[None]
        ids = input_ids[:, prefix:]
        if self.markers is None and attention_mask is not None:
            if (attention_mask[:, 1:] > attention_mask[:, :-1]).any():
                raise ValueError("expected right padding")
            ids, attention_mask, inverse = _distinct_rows(ids, attention_mask)
        if attention_mask is not None and not attention_mask.all():
            if self.markers is not None:
                raise ValueError("expected one unpadded reranker prompt")
            if attention_mask.sum() < 0.85 * ids.numel():
                layout = _Layout(attention_mask, self.compact, native)
                ids = ids.flatten().index_select(0, layout.rows)[None]
                positions = (layout.rows % shape[1])[None]
        if self.markers is None:
            lengths = (
                attention_mask.sum(1)
                if attention_mask is not None
                else torch.full((shape[0],), shape[1])
            )
            targets = torch.arange(len(lengths)) * shape[1] + lengths - 1
            select = layout.last if layout is not None else targets
            if inverse is not None:
                targets = torch.arange(shape[0]) * shape[1] + lengths[inverse] - 1
        else:
            doc, query = self.markers
            targets = (
                ((input_ids == doc) | (input_ids == query))
                .flatten()
                .nonzero()
                .flatten()
            )
            select = targets - prefix
            if (
                prefix
                and self.compact
                and targets.numel()
                and (shape[1] <= 512 or native is not None)
            ):
                # Causality makes positions after the last marker irrelevant
                # at every layer. Keep the original input/output shapes.
                end = int(targets[-1]) + 1
                if end - prefix >= 2:  # don't switch to a one-row reduction
                    ids = ids[:, : end - prefix]
                    positions = positions[:, : end - prefix]
        attention = layout or _Attention(
            shape[1], prefix, self.compact, native, variant
        )
        x = self.embed_tokens(ids)
        rope = self.rotary_emb(x, positions)
        x = self._run_layers(x, self.task, rope, attention, save, select)
        x = self.norm(x)
        if inverse is not None:
            x = x.index_select(1, inverse)
        full = x.new_zeros((*shape, x.size(-1)))
        full.flatten(0, 1).index_copy_(0, targets, x[0])
        return BaseModelOutputWithPast(last_hidden_state=full)
