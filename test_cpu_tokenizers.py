"""Compare service tokenization with Transformers, without downloading models."""

import unittest
from types import SimpleNamespace

import torch
from tokenizers import (
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from transformers import Qwen2TokenizerFast

import cpu_tokenizers as fast


DOC = "<|embed_token|>"
QUERY = "<|rerank_token|>"


def tokenizer(ranking=False, merge=True):
    # A tiny byte vocabulary with an intentionally compressible run of 'a'.
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    merges = []
    if merge:
        for n in (1, 2, 4, 8):
            merges.append(("a" * n, "a" * n))
            vocab["a" * (2 * n)] = len(vocab)
    backend = Tokenizer(models.BPE(vocab, merges))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(fast._QWEN_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    backend.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    if ranking:
        backend.add_special_tokens([DOC, QUERY])
    return Qwen2TokenizerFast(
        tokenizer_object=backend, padding_side="left" if ranking else "right"
    )


def format_docs_prompts_func(query, docs, instruction, special_tokens, no_thinking):
    def clean(text):
        return text.replace(DOC, "").replace(QUERY, "")

    return (
        "<|im_start|>system\nTest<|im_end|>\n<|im_start|>user\n"
        + (instruction or "")
        + "\n".join(f"{i}:\n{clean(doc)}{DOC}" for i, doc in enumerate(docs))
        + f"\n{clean(query)}{QUERY}<|im_end|>\n"
    )


class Ranker:
    special_tokens = {"doc_embed_token": DOC, "query_embed_token": QUERY}

    def __init__(self):
        self._tokenizer = tokenizer(ranking=True)

    def _ensure_tokenizer(self):
        pass

    def _truncate_texts(self, query, docs, q_limit, d_limit):
        def truncate(text, limit):
            ids = self._tokenizer(text, truncation=True, max_length=limit).input_ids
            return (self._tokenizer.decode(ids) if len(ids) == limit else text), len(
                ids
            )

        q, size = truncate(query, q_limit)
        pairs = [truncate(doc, d_limit) for doc in docs]
        return q, [d for d, _ in pairs], [n for _, n in pairs], size

    def forward(self, **features):
        return features


class TokenizerTests(unittest.TestCase):
    def setUp(self):
        tok = tokenizer()
        tr = self.tr = SimpleNamespace(tokenizer=tok, max_seq_length=64)
        tr.tokenize = lambda texts, padding=True: tok(
            texts,
            padding=padding,
            truncation=True,
            max_length=tr.max_seq_length,
            return_tensors="pt",
        )
        self.model = Ranker()

    def assert_batch(self, expected, actual):
        self.assertEqual(set(expected), set(actual))
        for k, value in expected.items():
            self.assertEqual(value.dtype, actual[k].dtype)
            self.assertTrue(torch.equal(value, actual[k]), k)

    def test_padding_dedup_and_truncation(self):
        encode = fast.embedding_tokenizer(self.tr)
        for texts in (
            [""],
            ["", ""],
            ["猫"],
            ["", "a", "a<|endoftext|>", "a", "👩‍🚀", "e\u0301", "999" * 80],
        ):
            self.assert_batch(self.tr.tokenize(texts), encode(texts, task="retrieval"))
        self.assert_batch(
            self.tr.tokenize(["ab"], padding=False), encode(["ab"], padding=False)
        )

    def test_safe_prefix_and_retry(self):
        backend = self.tr.tokenizer.backend_tokenizer
        self.assertTrue(fast._can_cut(backend))
        cap = self.tr.max_seq_length
        english = "a test word " * 150
        chinese = "在这里测试，运输问题。" * 150
        dense = "a" * (8 * cap + 16) + " 0123456789" * 100
        for text in (english, chinese, dense):
            self.assertLess(len(fast._prefix(text, cap)), len(text))
        self.assertLess(len(backend.encode(fast._prefix(dense, cap))), cap)
        unbroken = "x" * 2000
        self.assertIs(fast._prefix(unbroken, cap), unbroken)
        texts = [english, chinese, dense, unbroken, dense, ""]
        self.assert_batch(
            self.tr.tokenize(texts), fast.embedding_tokenizer(self.tr)(texts)
        )
        backend.add_special_tokens(["<embedded space>"])
        self.assertFalse(fast._can_cut(backend))

    def test_exact_limits_query_and_docs(self):
        rank = fast.RerankTokenizer(self.model)
        for q, d in ((3, 8), (8, 3), (512, 2048)):
            query = "9" * (q - 1) + "😀" + "word " * 1300
            docs = ["e\u0301", "", "3" * d, query, "8" * (d - 1) + "猫", "字。" * 12500]
            expected = self.model._truncate_texts(query, docs, q, d)
            self.assertEqual(expected, rank.truncate(query, docs, q, d))
            self.assertIsNone(rank.backend.truncation)

    def test_prompt_boundaries_and_install(self):
        fast.install(self.tr, self.model)
        tok = self.model._tokenizer
        for docs in (
            [""],
            ["\n", "猫", "e\u0301", DOC],
            ["x\n" * 800, "  ", QUERY, "🧑🏿‍🔧"],
        ):
            prompt = format_docs_prompts_func(" Query!\n", docs, "abc", None, True)
            expected = tok([prompt], padding=True, return_tensors="pt")
            got = self.model._compute_single_batch(" Query!\n", docs, instruction="abc")
            self.assert_batch(expected, got)
        self.assertNotEqual(tok(DOC).input_ids, self.tr.tokenizer(DOC).input_ids)
        self.assertIsNot(tok.backend_tokenizer, self.tr.tokenizer.backend_tokenizer)

    def test_different_merges_are_not_shared(self):
        other = tokenizer(merge=False)
        expected = other("aaaa").input_ids
        self.assertNotEqual(expected, self.tr.tokenizer("aaaa").input_ids)
        fast._share_tables(self.tr.tokenizer, other)
        self.assertEqual(expected, other("aaaa").input_ids)

    def test_failed_check_keeps_original_methods(self):
        original = self.tr.tokenize
        self.model._truncate_texts = lambda *args: None
        with self.assertRaisesRegex(ValueError, "truncation changed"):
            fast.install(self.tr, self.model)
        self.assertIs(self.tr.tokenize, original)
        self.assertFalse(hasattr(self.model, "_compute_single_batch"))
        self.tr.tokenizer.padding_side = "left"
        with self.assertRaisesRegex(ValueError, "right padding"):
            fast.embedding_tokenizer(self.tr)
