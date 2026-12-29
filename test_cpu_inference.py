"""Small offline regression tests. No model download or running server required."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jina_server as server
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from cpu_inference import _Layout, _Projection, _Weights, _distinct_rows, pack_embedding


class PackedTests(unittest.TestCase):
    def test_openmp_thread_limit(self):
        for limit, expected in (("3", 3), ("12", 12), ("16", 12), ("", 12), ("0", 12)):
            with patch.dict(
                server.os.environ, JINA_TORCH_THREADS="12", OMP_THREAD_LIMIT=limit
            ):
                self.assertEqual(server._inference_threads(), expected)

    def test_duplicate_inputs_keep_width_and_mask(self):
        ids = torch.tensor([[9, 0, 0], [8, 1, 2], [9, 0, 0], [9, 0, 0]])
        mask = torch.tensor([[1, 0, 0], [1, 1, 1], [1, 1, 0], [1, 0, 0]])
        compact, valid, inverse = _distinct_rows(ids, mask)
        self.assertEqual(tuple(compact.shape), (3, 3))
        self.assertTrue(torch.equal(compact[inverse], ids))
        self.assertTrue(torch.equal(valid[inverse], mask.bool()))
        self.assertIsNone(_distinct_rows(ids[:3], mask[:3])[2])

    def test_file_ranges_and_dtype(self):
        # Include non-page-aligned tensors and cross a mapping boundary.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            tensors = {
                "a.weight": torch.randn(700, 64, dtype=torch.bfloat16),
                "b.weight": torch.randn(32, 64, dtype=torch.bfloat16),
                "c.weight": torch.randn(9, 16),
            }
            save_file(tensors, path)
            with path.open("rb") as f:
                reader = _Weights(f, "")
                value = reader.read("b", tensors["b.weight"].shape)
                with self.assertRaises(ValueError):
                    reader.read("c", tensors["c.weight"].shape)
                with self.assertRaises(ValueError):
                    reader.read("a", torch.Size((1, 2)))
            self.assertTrue(torch.equal(value, tensors["b.weight"]))
            del value

    def test_unsupported_tokenizer_keeps_original(self):
        original = object()
        tr = SimpleNamespace(
            model=original, tokenizer=SimpleNamespace(padding_side="left")
        )
        with self.assertRaises(ValueError):
            pack_embedding(tr)
        self.assertIs(tr.model, original)

    @unittest.skipUnless(server.CPU_PACK_ENABLED, "requires CPU BF16 oneDNN")
    @torch.inference_mode()
    def test_unmerged_lora(self):
        tasks = ("one", "two")
        modules = {}
        for name, size in (("q", 256), ("k", 128), ("v", 128)):
            layer = nn.Linear(128, size, bias=False, dtype=torch.bfloat16)
            layer.lora_A = nn.ModuleDict(
                {k: nn.Linear(128, 32, bias=False, dtype=torch.bfloat16) for k in tasks}
            )
            layer.lora_B = nn.ModuleDict(
                {
                    k: nn.Linear(32, size, bias=False, dtype=torch.bfloat16)
                    for k in tasks
                }
            )
            layer.scaling = dict.fromkeys(tasks, 1)
            layer.merged = layer.disable_adapters = False
            modules[name] = layer
        reader = SimpleNamespace(read=lambda name, shape: modules[name].weight)
        args = reader, tasks, SimpleNamespace(**modules), "", *modules
        proj = _Projection(*args)
        for length in (1, 7, 49, 133):
            x = torch.randn(2, length, 128, dtype=torch.bfloat16)
            for task in ("one", "two", "one"):
                outputs = proj(x, task)
                for y, m in zip(outputs, modules.values(), strict=True):
                    reference = m(x) + m.lora_B[task](m.lora_A[task](x))
                    self.assertTrue(torch.equal(y, reference))
        modules["k"].scaling["two"] = 0.5
        with self.assertRaises(ValueError):
            _Projection(*args)

    @unittest.skipUnless(server.CPU_PACK_ENABLED, "requires BF16 SDPA")
    def test_right_padding_matches_masked_sdpa(self):
        generator = torch.Generator().manual_seed(37)
        for lengths in ([7, 11, 4], [1, 183, 17, 64], [28, 553, 116, 17, 512]):
            width = max(lengths)
            mask = torch.arange(width)[None] < torch.tensor(lengths)[:, None]
            layout = _Layout(mask)
            full, packed = [], []
            for heads in (4, 2, 2):
                z = torch.randn(
                    len(lengths),
                    width,
                    heads,
                    128,
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                full.append(z.transpose(1, 2))
                packed.append(z[mask][None].transpose(1, 2))
            q, k, v = full
            allowed = (
                torch.ones(width, width, dtype=torch.bool).tril()
                & mask[:, None, None, :]
            )
            ref = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(2, 1),
                v.repeat_interleave(2, 1),
                attn_mask=allowed,
            )
            actual = layout.attention(*packed)
            self.assertTrue(
                torch.equal(actual[0], ref.transpose(1, 2).flatten(2)[mask])
            )
            self.assertEqual(
                layout.rows[layout.last].tolist(),
                [i * width + n - 1 for i, n in enumerate(lengths)],
            )


class BatchingTests(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_preserves_prompts_and_cancelled_slots(self):
        loop = asyncio.get_running_loop()
        requests = [
            server._PendingEmbedRequest([text], task, prompt, 32, loop.create_future())
            for text, task, prompt in (
                ("a", "retrieval", "query"),
                ("b", "retrieval", "document"),
                ("c", "classification", None),
            )
        ]
        requests[1].future.cancel()
        with (
            patch.object(server, "_pending_embeddings", requests),
            patch.object(server, "_mixed_ready", True),
            patch.object(server, "_try_mixed_sync", return_value=[1, 2, 3]) as mixed,
            patch.object(server, "_encode_embeddings") as original,
        ):
            await server._flush_embedding_batch()
            mixed.assert_called_once_with(
                [
                    ("retrieval", "query", "a"),
                    ("retrieval", "document", "b"),
                    ("classification", None, "c"),
                ]
            )
            original.assert_not_called()
            self.assertEqual(await requests[0].future, [1])
            self.assertTrue(requests[1].future.cancelled())
            self.assertEqual(await requests[2].future, [3])

    async def test_mixed_fallback_keeps_original_batches(self):
        loop = asyncio.get_running_loop()
        for reason in ("unavailable", "error", "same", "multi"):
            a, b = loop.create_future(), loop.create_future()
            first = ["a", "b"] if reason == "multi" else ["a"]
            second = "retrieval" if reason == "same" else "text-matching"
            requests = [
                server._PendingEmbedRequest(first, "retrieval", "query", 1, a),
                server._PendingEmbedRequest(["c"], second, "query", 2, b),
            ]
            with (
                patch.object(server, "_pending_embeddings", requests),
                patch.object(server, "_mixed_ready", True),
                patch.object(server, "_try_mixed_sync", return_value=None) as mixed,
                patch.object(
                    server, "_encode_embeddings", side_effect=lambda texts, _: texts
                ) as original,
            ):
                if reason == "error":
                    mixed.side_effect = RuntimeError("test")
                await server._flush_embedding_batch()
                self.assertEqual(await a, first)
                self.assertEqual(await b, ["c"])
                self.assertEqual(mixed.call_count, int(reason not in {"same", "multi"}))
                self.assertEqual(original.await_count, 1 if reason == "same" else 2)

    async def test_one_timer_coalesces_requests(self):
        loop = asyncio.get_running_loop()
        for high_res in [True, False]:
            futures = [loop.create_future() for _ in range(2)]
            batch = [
                server._PendingEmbedRequest([str(i)], "retrieval", "query", 8, future)
                for i, future in enumerate(futures)
            ]
            with (
                patch.object(server, "_pending_embeddings", batch),
                patch.object(server, "_batch_timer_handle", None),
                patch.object(server, "_batch_flush_lock", asyncio.Lock()),
                patch.object(server, "HIGH_RES_BATCH_TIMER", high_res),
                patch.object(server, "BATCH_WINDOW_MS", 1),
                patch.object(
                    server, "_encode_embeddings", return_value=["a", "b"]
                ) as encode,
            ):
                server._schedule_batch_flush()
                handle = server._batch_timer_handle
                server._schedule_batch_flush()
                self.assertIs(handle, server._batch_timer_handle)
                self.assertEqual(
                    await asyncio.wait_for(asyncio.gather(*futures), 2), [["a"], ["b"]]
                )
                encode.assert_awaited_once()
                self.assertIsNone(server._batch_timer_handle)

    async def test_cancelled_request_does_not_break_its_batch(self):
        loop = asyncio.get_running_loop()
        cancelled, live = loop.create_future(), loop.create_future()
        cancelled.cancel()
        batch = [
            server._PendingEmbedRequest([str(i)], "retrieval", "query", 8, future)
            for i, future in enumerate((cancelled, live))
        ]
        with (
            patch.object(server, "_pending_embeddings", batch),
            patch.object(server, "_encode_embeddings", return_value=["a", "b"]),
        ):
            await server._flush_embedding_batch()
            self.assertEqual(live.result(), ["b"])


if __name__ == "__main__":
    unittest.main()
