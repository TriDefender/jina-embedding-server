"""Service-only adapters for Jina's two independent Qwen fast tokenizers.

Each backend belongs to one model. The server already serializes its calls
under that model's inference lock. Keep the original tokenizer and vocabulary.
"""

import json
import re
import sys

import numpy as np
import torch
from tokenizers import models, normalizers, processors


# Only these exact pre-tokenizer rules justify cutting very long inputs early.
_QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_BREAK = re.compile(r"[a-zA-Z0-9一-龥](?=[ ,，。！？])|\n(?=[a-zA-Z0-9一-龥])")


def _can_cut(backend):
    if backend.pre_tokenizer is None:
        return False
    state = json.loads(backend.pre_tokenizer.__getstate__())
    parts = state.get("pretokenizers", ())
    return (
        state["type"] == "Sequence"
        and len(parts) == 2
        and parts[0]
        == {
            "type": "Split",
            "pattern": {"Regex": _QWEN_SPLIT},
            "behavior": "Isolated",
            "invert": False,
        }
        and parts[1]["type"] == "ByteLevel"
        and not parts[1]["add_prefix_space"]
        and not parts[1]["use_regex"]
        and all(
            not (t.lstrip or t.rstrip or t.normalized or t.single_word)
            and not any(c in t.content for c in " ,，。！？\n")
            for t in backend.get_added_tokens_decoder().values()
        )
    )


def _prefix(text, limit):
    # A letter/number run ends before these separators. LF cannot attach to
    # the following letter/number. Neither cut crosses an NFC composition,
    # an added token or a Qwen regex match. Lengths only guide the search.
    if len(text) >= 12 * limit:
        start = limit * (8 if text.isascii() else 5)
        match = _BREAK.search(text, start, start + limit)
        if match:
            return text[: match.end()]
    return text


def _limited(backend, can_cut, texts, limit, query_limit=None):
    """Avoid tokenizing discarded tails. The optional query is the last row."""
    backend.no_padding()
    backend.enable_truncation(max_length=max(limit, query_limit or limit))
    try:
        if not can_cut or max(map(len, texts)) < 12 * min(limit, query_limit or limit):
            # Avoid waking a cross-CCD Rayon pool for a few short strings.
            # This estimate selects a schedule only, never a truncation point.
            if (
                1 < len(texts) <= 8
                and sum(len(s) if s.isascii() else 3 * len(s) for s in texts) <= 320
            ):
                return [row for s in texts for row in backend.encode_batch_fast([s])]
            return backend.encode_batch_fast(texts)
        limits = [limit] * len(texts)
        if query_limit is not None:
            limits[-1] = query_limit
        parts = [_prefix(text, cap) for text, cap in zip(texts, limits)]
        rows = backend.encode_batch_fast(parts)
        for i, (part, cap) in enumerate(zip(parts, limits)):
            if part is not texts[i] and len(rows[i]) < cap:
                rows[i] = backend.encode_batch_fast([texts[i]])[0]
        return rows
    finally:
        backend.no_truncation()


def _backend(tokenizer):
    backend = tokenizer.backend_tokenizer
    if (
        type(tokenizer).__name__ not in {"Qwen2Tokenizer", "Qwen2TokenizerFast"}
        or tokenizer.model_input_names != ["input_ids", "attention_mask"]
        or tokenizer.truncation_side != "right"
        or tokenizer.split_special_tokens
        or backend.encode_special_tokens
        or not hasattr(backend, "encode_batch_fast")
        or not isinstance(backend.model, models.BPE)
        or backend.model.dropout is not None
        or not isinstance(backend.normalizer, normalizers.NFC)
        or not isinstance(backend.post_processor, processors.ByteLevel)
        or backend.num_special_tokens_to_add(False)
    ):
        raise ValueError("unsupported Qwen tokenizer configuration")
    return backend


def _share_tables(left, right):
    """Reuse only identical read-only tables, never special tokens or settings."""
    # Transformers 5 also keeps the constructor inputs in Python.
    for attr in ("_vocab", "_merges"):
        table = getattr(left, attr, None)
        if isinstance(table, (dict, list)) and table == getattr(right, attr, None):
            setattr(right, attr, table)
    # Compare the entire BPE model, including merge order and options.
    model = left.backend_tokenizer.model
    state = model.__getstate__()
    if (
        isinstance(state, bytes)
        and state
        and state == right.backend_tokenizer.model.__getstate__()
    ):
        right.backend_tokenizer.model = model


def _one(ids):
    tokens = torch.tensor([ids], dtype=torch.long)
    return {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}


def embedding_tokenizer(transformer):
    """Skip offsets and pad after extracting the unpadded rows from Rust."""
    tokenizer = transformer.tokenizer
    backend = _backend(tokenizer)
    can_cut = _can_cut(backend)
    pad = tokenizer.pad_token_id
    if tokenizer.padding_side != "right" or pad is None:
        raise ValueError("expected right padding")
    original = transformer.tokenize

    def tokenize(texts, padding=True, *, task=None):
        if (
            padding is not True
            or not isinstance(texts, list)
            or not texts
            or not isinstance(texts[0], str)
        ):
            return original(texts, padding=padding)
        if len(texts) == 1:
            return _one(
                _limited(backend, can_cut, texts, transformer.max_seq_length)[0].ids
            )

        # Scope deduplication to this batch. Restore every original row before
        # inference, including real occurrences of the pad token in user text.
        unique = list(dict.fromkeys(texts))
        rows = _limited(backend, can_cut, unique, transformer.max_seq_length)
        width = max(map(len, rows))
        by_text = {text: row.ids for text, row in zip(unique, rows)}
        ids = np.full((len(texts), width), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, text in enumerate(texts):
            row = by_text[text]
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        return {
            "input_ids": torch.from_numpy(ids),
            "attention_mask": torch.from_numpy(mask),
        }

    return tokenize


class RerankTokenizer:
    """Keep the model's formatter, block scheduling, scoring and sorting."""

    def __init__(self, model):
        self.model = model
        self.tokenizer = model._tokenizer
        backend = self.backend = _backend(self.tokenizer)
        self.can_cut = _can_cut(backend)
        self.formatter = sys.modules[type(model).__module__].format_docs_prompts_func
        self.marker = model.special_tokens["doc_embed_token"]
        query_marker = model.special_tokens["query_embed_token"]
        start = "<|im_start|>"
        # Split only at atomic added tokens. No other added token can span
        # these boundaries, and none can strip whitespace around the cuts.
        added = backend.get_added_tokens_decoder()
        for token in added.values():
            value = token.content
            if (
                not value.startswith("<")
                or not value.endswith(">")
                or "<" in value[1:]
                or ">" in value[:-1]
                or token.lstrip
                or token.rstrip
                or token.single_word
                or token.normalized
            ):
                raise ValueError("unsupported added tokens")
        for marker in (start, self.marker, query_marker):
            if not added[backend.token_to_id(marker)].special:
                raise ValueError("expected atomic ranking markers")
        self.marker_id = backend.token_to_id(self.marker)
        sample = self.prompt("Q", ["D"])
        head, sep, _ = sample.partition(start + "user\n")
        _, end, tail = sample.rpartition(query_marker)
        if not (head and sep and end and tail):
            raise ValueError("unknown reranker template")
        self.head = head + start
        self.tail = end + tail
        backend.no_truncation()
        backend.no_padding()
        self.head_ids = backend.encode(self.head).ids
        self.tail_ids = backend.encode(self.tail).ids

    def prompt(self, query, docs, instruction=None):
        return self.formatter(
            query,
            docs,
            instruction=instruction,
            special_tokens=self.model.special_tokens,
            no_thinking=True,
        )

    def truncate(self, query, documents, max_query_length=512, max_doc_length=2048):
        # One Rust batch, exact lengths. The tokenizer adds no BOS/EOS and
        # truncates on the right. As in Jina, decode even at the exact limit.
        rows = _limited(
            self.backend,
            self.can_cut,
            [*documents, query],
            max_doc_length,
            max_query_length,
        )
        q = rows.pop()
        if len(q) >= max_query_length:
            query = self.tokenizer.decode(q.ids[:max_query_length])
        docs = list(documents)
        lengths = []
        for i, row in enumerate(rows):
            lengths.append(min(len(row), max_doc_length))
            if len(row) >= max_doc_length:
                docs[i] = self.tokenizer.decode(row.ids[:max_doc_length])
        return query, docs, lengths, min(len(q), max_query_length)

    def batch(self, query, docs, instruction=None):
        prompt = self.prompt(query, docs, instruction)
        self.backend.no_truncation()
        self.backend.no_padding()
        if not prompt.startswith(self.head) or not prompt.endswith(self.tail):
            return _one(self.backend.encode_batch_fast([prompt])[0].ids)
        body = prompt[len(self.head) : -len(self.tail)]
        # Keep both sides of every ordinary BPE boundary together. On larger
        # prompts, distribute independent passages across the existing pool.
        parts = body.split(self.marker) if len(body) >= 1024 else [body]
        ids = self.head_ids.copy()
        for i, row in enumerate(self.backend.encode_batch_fast(parts)):
            if i:
                ids.append(self.marker_id)
            ids.extend(row.ids)
        ids.extend(self.tail_ids)
        return _one(ids)

    def compute(self, query, docs, instruction=None):
        return self.model.forward(**self.batch(query, docs, instruction))


def _check_batch(expected, actual):
    if expected.keys() != actual.keys() or any(
        value.dtype != actual[key].dtype or not torch.equal(value, actual[key])
        for key, value in expected.items()
    ):
        raise ValueError("token IDs or attention masks changed")


def install(transformer, reranker):
    """Check both local tokenizers before replacing any service methods."""
    reranker._ensure_tokenizer()
    embed = embedding_tokenizer(transformer)
    rank = RerankTokenizer(reranker)
    query = "Query: e\u0301📦 \n"
    docs = ["", "a<|endoftext|>", query, query, "运输 42\n" * 200]
    _check_batch(transformer.tokenize(docs), embed(docs))
    if reranker._truncate_texts(query, docs, 4, 8) != rank.truncate(query, docs, 4, 8):
        raise ValueError("reranker truncation changed")
    _check_batch(
        reranker._tokenizer(
            [rank.prompt(query, docs)],
            padding=True,
            padding_side="left",
            return_tensors="pt",
        ),
        rank.batch(query, docs),
    )
    _share_tables(transformer.tokenizer, reranker._tokenizer)
    transformer.tokenize = embed
    reranker._truncate_texts = rank.truncate
    reranker._compute_single_batch = rank.compute
