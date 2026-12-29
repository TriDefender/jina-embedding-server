"""Offline native regressions. Build the optional DLL with python -m native_cpu.build."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb

import native_cpu
from cpu_inference import Packed, _Attention, _Layout, _linear, _pack
from native_cpu import Backend, Panels, Workspace
from native_cpu.build import library_path


class GuardTests(unittest.TestCase):
    def test_explicit_opt_in_and_fallback(self):
        for mode in ("", "0", "off", "unknown"):
            with (
                patch.dict(os.environ, JINA_CPU_NATIVE=mode),
                patch.object(native_cpu, "_load") as load,
            ):
                self.assertEqual(native_cpu.configure(), (False, None))
                load.assert_not_called()
        with (
            patch.dict(os.environ, JINA_CPU_NATIVE="1"),
            patch.object(native_cpu, "supported", return_value=False),
        ):
            self.assertEqual(native_cpu.configure(), (False, None))
        with (
            patch.dict(os.environ, JINA_CPU_NATIVE="1"),
            patch.object(native_cpu, "supported", return_value=True),
            patch.object(native_cpu, "_load", side_effect=OSError("missing DLL")),
            self.assertLogs("uvicorn.error", "WARNING"),
        ):
            self.assertEqual(native_cpu.configure(), (False, None))

    def test_prefix_requires_exact_template_and_panel(self):
        common = torch.arange(96)[None]
        one = torch.arange(100, 120)
        sixteen = torch.cat((one[:1], torch.arange(150, 170)))
        packed = SimpleNamespace(
            native=True, prefix_ids=common, suffix_ids=(one, sixteen)
        )
        ids = torch.zeros(1, 512, dtype=torch.long)
        ids[:, :96] = common
        for idx, suffix in enumerate(packed.suffix_ids):
            ids[:, 96 : 96 + len(suffix)] = suffix
            for n in (128, 192, 193, 199, 202, 231, 232, 233, 234, 384, 385, 512):
                end = 96 + len(suffix)
                if 192 < n <= 384:
                    end = min(end, n // 2)
                self.assertEqual(Packed._prefix(packed, ids[:, :n]), (end, idx))
        ids[:, 99] = -1
        self.assertEqual(Packed._prefix(packed, ids), (96, None))
        ids[:, 60] = -1
        self.assertEqual(Packed._prefix(packed, ids), (0, None))
        self.assertEqual(Packed._prefix(packed, ids[:, :127]), (0, None))

    def test_reject_dense_panels(self):
        with self.assertRaises(ValueError):
            Panels(torch.empty(1024, 2048, dtype=torch.bfloat16), [1024])


@unittest.skipUnless(
    native_cpu.supported() and library_path().is_file(),
    "requires the local Windows BF16 DLL and supported PyTorch build",
)
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = Backend(library_path())
        cls.backend.check()

    def setUp(self):
        self.generator = torch.Generator().manual_seed(102909)

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.generator).bfloat16()

    def qkv(self, batch, length):
        return tuple(
            x.view(batch, length, -1, 128).transpose(1, 2)
            for x in self.rand(batch, length, 4096).split([2048, 1024, 1024], -1)
        )

    def test_guards(self):
        q, k, v = self.qkv(1, 64)
        for tensors in (
            (q.float(), k, v),
            (q, k[:, :7], v),
            (q, k, v[:, :, :-1]),
            (q[..., ::2], k, v),
        ):
            self.assertIsNone(self.backend.attention(*tensors))
        self.assertIsNone(self.backend.attention(q, k, v, prefix=1))
        self.assertIsNone(self.backend.attention(q, k, v, width=9000))

    @torch.inference_mode()
    def test_attention_boundaries_and_reused_workspace(self):
        work = Workspace()
        for n in (
            32,
            49,
            64,
            127,
            128,
            143,
            190,
            192,
            193,
            194,
            195,
            202,
            231,
            256,
            257,
            259,
            301,
            317,
            383,
            384,
            385,
            511,
            512,
            513,
            529,
            767,
            768,
            769,
            1025,
        ):
            with self.subTest(width=n):
                q, k, v = self.qkv(2 if n < 256 else 1, n)
                q.mul_(1.75)
                y = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
                for prefix, crop in [(0, 0), (96 if n >= 128 else 0, 13)]:
                    end = n - crop
                    result = self.backend.attention(
                        q[:, :, prefix:end],
                        k[:, :, :end],
                        v[:, :, :end],
                        prefix,
                        n,
                        work,
                    )
                    self.assertTrue(torch.equal(result, y[:, :, prefix:end]))
                    work.storage.fill_(255)

    @torch.inference_mode()
    def test_ragged(self):
        lengths = [1, 7, 65, 129, 512, 553]
        mask = torch.arange(553)[None] < torch.tensor(lengths)[:, None]
        tensors = self.qkv(len(lengths), 553)
        ref = F.scaled_dot_product_attention(*tensors, is_causal=True, enable_gqa=True)
        packed = [z.transpose(1, 2)[mask][None].transpose(1, 2) for z in tensors]
        for backend in (None, self.backend):
            layout = _Layout(mask, True, backend)
            y = layout(*packed)
            self.assertTrue(torch.equal(y[0], ref.transpose(1, 2).flatten(2)[mask]))

    def test_concurrent_scratch(self):
        tensors = [self.qkv(1, n) for n in (194, 257)]
        refs = [
            F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
            for inputs in tensors
        ]

        def run(i):
            plan = _Attention(tensors[i][0].size(2), 0, True, self.backend)
            ref = refs[i].transpose(1, 2).flatten(2)
            for _ in range(3):
                self.assertTrue(torch.equal(plan(*tensors[i]), ref))

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run, (0, 1)))

    @torch.inference_mode()
    def test_normalization_and_rotary(self):
        def make_norm(n):
            norm = Qwen3RMSNorm(n, eps=1e-6).bfloat16()
            norm.weight.copy_(self.rand(n))
            return norm

        norm, qnorm, knorm = make_norm(1024), make_norm(128), make_norm(128)
        for batch, length in ((1, 1), (3, 7), (2, 127), (1, 530)):
            x = self.rand(batch, length, 1024)
            self.assertTrue(torch.equal(self.backend.norm(x, norm), norm(x)))
            qkv = self.rand(batch, length, 4096)
            rope = self.rand(1, length, 128), self.rand(1, length, 128)
            heads = qkv.view(batch, length, 32, 128).transpose(1, 2)
            q, k, v = heads.split((16, 8, 8), 1)
            expected_q, expected_k = apply_rotary_pos_emb(qnorm(q), knorm(k), *rope)
            expected_v = v.clone()
            self.assertTrue(self.backend.rotate(qkv, qnorm, knorm, rope))
            for actual, expected in zip(
                (q, k, v), (expected_q, expected_k, expected_v), strict=True
            ):
                self.assertTrue(torch.equal(actual, expected))

    @torch.inference_mode()
    def test_projection_and_unmerged_adapters(self):
        for k, sizes in (
            (1024, (2048, 1024, 1024)),
            (2048, (1024,)),
            (1024, (3072, 3072)),
            (3072, (1024,)),
        ):
            base = _pack([self.rand(sum(sizes), k)])
            a = _pack([self.rand(32, k) for _ in sizes])
            bs = [_pack([self.rand(n, 32)]) for n in sizes]
            packed = Panels(base, sizes, a, bs)
            direct = Panels(base, sizes)
            for m in (1, 2, 7, 17, 64, 127, 128):
                with self.subTest(k=k, sizes=sizes, rows=m):
                    x = self.rand(1, m, k)
                    expected = _linear(x, base)
                    self.assertTrue(
                        torch.equal(self.backend.project(x, direct), expected)
                    )
                    low = _linear(x, a).split(32, -1)
                    for part, h, b in zip(
                        expected.split(sizes, -1), low, bs, strict=True
                    ):
                        part.add_(_linear(h.contiguous(), b))
                    self.assertTrue(
                        torch.equal(self.backend.project(x, packed), expected)
                    )
            self.assertIsNone(self.backend.project(self.rand(1, 129, k), packed))


if __name__ == "__main__":
    unittest.main()
