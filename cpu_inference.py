"""Inference-only BF16 projections for the local Jina Qwen3 checkpoints.

The backbone is packed once. A and B remain separate per task: even with
unit scale, adding B(A(x)) after rounding W(x) differs from merging weights.
"""

from __future__ import annotations

import copy
import json
import mmap
import os
import sys

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from transformers.modeling_outputs import BaseModelOutputWithPast


def pack_embedding(transformer):
    """Swap the inference backbone only after all weight conversions succeed."""
    if transformer.tokenizer.padding_side != "right":
        raise ValueError("expected a right-padding embedding tokenizer")
    tasks = tuple(transformer.config.task_names)
    if not tasks or "retrieval" not in tasks:
        raise ValueError("unknown adapter configuration")
    candidate = Packed(transformer.model.base_model.model, tasks=tasks)
    candidate.set_adapter(getattr(transformer, "_active_task", None) or "retrieval")
    transformer.model = candidate


def pack_reranker(model):
    """Cache only the template preceding the document count, never request data."""
    markers = (model.doc_embed_token_id, model.query_embed_token_id)
    candidate = Packed(model.model, markers=markers)
    model._ensure_tokenizer()
    formatter = sys.modules[type(model).__module__].format_docs_prompts_func

    def prompt_ids(count):
        prompt = formatter(
            "Q", ["D"] * count, special_tokens=model.special_tokens, no_thinking=True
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
        self.adapters = {}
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

    def __call__(self, x, task):
        y = _linear(x, self.weight)
        parts = y.split(self.sizes, -1) if len(self.sizes) > 1 else (y,)
        if task is not None:
            a, bs = self.adapters[task]
            low = _linear(x, a)
            for out, h, b in zip(parts, low.chunk(len(parts), -1), bs):
                out.add_(_linear(h.contiguous(), b))
        return parts if len(parts) > 1 else y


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

    def __call__(self, x, task, rope, prefix, save, layout, select=None):
        q, k, v = self.qkv(self.pre(x), task)
        heads = (*x.shape[:2], -1, 128)
        q = self.q_norm(q.view(heads)).transpose(1, 2)
        k = self.k_norm(k.view(heads)).transpose(1, 2)
        v = v.view(heads).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rope)
        if save:
            self.prefix = (k[:, :, :save].clone(), v[:, :, :save].clone())
        if prefix:
            # Retain the original causal SDPA shape and reduction order.
            q = F.pad(q, (0, 0, prefix, 0))
            k = torch.cat((self.prefix[0], k), dim=2)
            v = torch.cat((self.prefix[1], v), dim=2)
        if layout is not None:
            y = layout.attention(q, k, v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            y = y.transpose(1, 2).flatten(2)[:, prefix:]
        # Once the last attention has seen the entire context, the remaining
        # operations are position-wise. Only pooling / scoring rows are needed.
        if select is not None:
            x = x.flatten(0, 1).index_select(0, select)[None]
            y = y.flatten(0, 1).index_select(0, select)[None]
        x = x + self.o(y, task)
        gate, up = self.gate_up(self.post(x), task)
        return x + self.down(F.silu(gate).mul_(up), task)


class _Layout:
    """Right-padded batches. Keep projections compact across all 28 layers."""

    def __init__(self, mask):
        self.rows = mask.flatten().nonzero().flatten()
        lengths = mask.sum(1)
        self.last = lengths.cumsum(0) - 1
        # Padding is strictly to the right and never attended by a real query.
        # Gather one filler row at pad locations to avoid repeated zero fills.
        gather = mask.flatten().cumsum(0).sub(1).clamp_min_(0).view_as(mask)
        # Keep complete CPU SDPA key tiles. Simply removing all padding from
        # attention changes BF16 reductions, even with an identical causal mask.
        groups = {}
        for row, length in enumerate(lengths.tolist()):
            width = 128 if length <= 64 else ((length + 511) // 512) * 512
            width = min(mask.size(1), width)
            groups.setdefault(width, []).append(row)
        self.groups = []
        for width, batch in groups.items():
            indices = gather[batch, :width].flatten()
            valid = mask[batch, :width].flatten().nonzero().flatten()
            self.groups.append((len(batch), width, indices, valid, indices[valid]))

    def attention(self, q, k, v):
        output = None
        for count, width, indices, valid, dest in self.groups:

            def expand(h):
                expanded = h[0].transpose(0, 1).index_select(0, indices)
                return expanded.view(count, width, *expanded.shape[1:]).transpose(1, 2)

            y = F.scaled_dot_product_attention(
                expand(q), expand(k), expand(v), is_causal=True, enable_gqa=True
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
        self.norm = copy.deepcopy(model.norm)
        self.rotary_emb = model.rotary_emb
        self.task = "retrieval" if tasks else None
        self.prefix_ids = None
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

    def set_adapter(self, task):
        if task not in self.layers[0].qkv.adapters:
            raise ValueError(f"unknown adapter: {task}")
        self.task = task

    @property
    def device(self):
        return self.embed_tokens.weight.device

    @torch.inference_mode()
    def prime(self, ids, length):
        self.forward(ids, save=length)
        self.prefix_ids = ids[:, :length].clone()

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask=None, use_cache=False, save=0):
        shape = input_ids.shape
        prefix = 0
        layout = None
        inverse = None
        if self.prefix_ids is not None and shape[1] >= 128:
            n = self.prefix_ids.size(1)
            if torch.equal(input_ids[:, :n], self.prefix_ids):
                prefix = n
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
                layout = _Layout(attention_mask)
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
        x = self.embed_tokens(ids)
        rope = self.rotary_emb(x, positions)
        task = self.task
        for layer in self.layers[:-1]:
            x = layer(x, task, rope, prefix, save, layout)
        x = self.layers[-1](x, task, rope, prefix, save, layout, select)
        x = self.norm(x)
        if inverse is not None:
            x = x.index_select(1, inverse)
        full = x.new_zeros((*shape, x.size(-1)))
        full.flatten(0, 1).index_copy_(0, targets, x[0])
        return BaseModelOutputWithPast(last_hidden_state=full)
