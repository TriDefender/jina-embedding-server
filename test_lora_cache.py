"""Offline tests for the single cold LoRA slot, with small BF16 checkpoints."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import jina_server as server
import torch
from safetensors.torch import save_file

import lora_cache as lc
from cpu_inference import Packed, _pack


class SelectionTests(unittest.TestCase):
    def test_service_requests_only_retrieval_from_peft(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.json").write_text(
                json.dumps({"task_names": server.VALID_EMBEDDING_TASKS})
            )
            for mode in ("hot", "hot-direct"):
                with (
                    patch.object(server, "EMBEDDING_MODEL_PATH", folder),
                    patch.object(server, "LORA_CACHE", mode),
                    patch.object(server, "SentenceTransformer") as init,
                    patch("cpu_inference.pack_embedding") as pack,
                ):
                    encoder = server._load_embedding(hot=True)
                self.assertEqual(
                    init.call_args.kwargs["config_kwargs"],
                    {"task_names": ["retrieval"]},
                )
                self.assertEqual(
                    set(pack.call_args.kwargs["cold_tasks"]),
                    set(server.VALID_EMBEDDING_TASKS) - {"retrieval"},
                )
                self.assertEqual(pack.call_args.kwargs["direct"], mode == "hot-direct")
                reserved = encoder._first_module().model.adapter_cache.reserve.called
                self.assertEqual(reserved, mode == "hot")

    def test_hot_load_failure_recreates_full_model(self):
        full = object()
        with (
            patch.object(server, "LORA_CACHE", "hot"),
            patch.object(server, "CPU_PACK_ENABLED", True),
            patch.object(
                server, "_load_embedding", side_effect=[ValueError("bad layout"), full]
            ) as load,
        ):
            self.assertEqual(server._load_embedding_with_fallback(), (full, False))
            self.assertEqual(load.call_args_list, [call(hot=True), call()])

    def test_incompatible_options_never_limit_peft_tasks(self):
        for mode, packed in (("resident", True), ("hot", False)):
            with (
                patch.object(server, "LORA_CACHE", mode),
                patch.object(server, "CPU_PACK_ENABLED", packed),
                patch.object(server, "_load_embedding") as load,
            ):
                self.assertFalse(server._load_embedding_with_fallback()[1])
                load.assert_called_once_with()

    def test_mixed_batches_require_at_most_one_distinct_cold_task(self):
        model = SimpleNamespace(tasks=("retrieval", "a", "b"), adapter_cache=True)
        self.assertTrue(Packed.can_mix(model, ("a", "retrieval", "a")))
        self.assertFalse(Packed.can_mix(model, ("a", "b")))
        self.assertFalse(Packed.can_mix(model, ("retrieval", "missing")))
        model.adapter_cache = None
        self.assertTrue(Packed.can_mix(model, ("a", "b")))


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    def test_reuse_loaded_tasks_before_evicting(self):
        groups = {
            ("a", "document"): 1,
            ("b", None): 2,
            ("retrieval", "query"): 3,
            ("c", None): 4,
            ("a", "query"): 5,
        }
        with patch.object(
            server, "_adapter_cache", return_value=SimpleNamespace(current="c")
        ):
            self.assertEqual(
                [v for _, v in server._ordered_groups(groups)], [3, 4, 1, 5, 2]
            )
        with patch.object(server, "_adapter_cache", return_value=None):
            self.assertEqual(list(server._ordered_groups(groups)), list(groups.items()))

    async def test_partial_mixed_batch_returns_each_result_once(self):
        loop = asyncio.get_running_loop()
        for mixed in (["C", "R"], None):
            reqs = [
                server._PendingEmbedRequest([text], name, None, 1, loop.create_future())
                for text, name in (
                    ("A", "a"),
                    ("C", "c"),
                    ("B", "b"),
                    ("R", "retrieval"),
                )
            ]
            with (
                patch.object(server, "_pending_embeddings", reqs),
                patch.object(server, "_mixed_ready", True),
                patch.object(
                    server, "_adapter_cache", return_value=SimpleNamespace(current="c")
                ),
                patch.object(server, "_try_mixed_sync", return_value=mixed) as join,
                patch.object(
                    server, "_encode_embeddings", side_effect=lambda texts, _: texts
                ) as encode,
            ):
                await server._flush_embedding_batch()
            join.assert_called_once_with([("c", None, "C"), ("retrieval", None, "R")])
            self.assertEqual(
                [await r.future for r in reqs], [["A"], ["C"], ["B"], ["R"]]
            )
            self.assertEqual(
                [call.args[1]["task"] for call in encode.await_args_list],
                ["a", "b"] if mixed else ["retrieval", "c", "a", "b"],
            )


@unittest.skipUnless(server.CPU_PACK_ENABLED, "requires CPU BF16 oneDNN")
class CacheTests(unittest.TestCase):
    tasks = ("a", "b", "c")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.directory = self.root / "images"
        self.layers = []
        self.weights = {task: {} for task in ("retrieval", *self.tasks)}
        rng = torch.Generator().manual_seed(193)
        for i in range(3):
            group = {}
            for attr, count in (("qkv", 3), ("o", 1), ("gate_up", 2), ("down", 1)):
                names = [
                    f"base_model.model.layers.{i}.{attr}.{j}" for j in range(count)
                ]
                for tensors in self.weights.values():
                    for name in names:
                        for kind, shape in (("A", (32, 128)), ("B", (128, 32))):
                            tensors[f"{name}.lora_{kind}.weight"] = torch.randn(
                                shape, generator=rng, dtype=torch.bfloat16
                            )
                hot = self.weights["retrieval"]
                a = _pack([hot[n + ".lora_A.weight"] for n in names])
                bs = [_pack([hot[n + ".lora_B.weight"]]) for n in names]
                group[attr] = SimpleNamespace(
                    lora_names=names, adapters={"retrieval": (a, bs)}, panels={}
                )
            self.layers.append(SimpleNamespace(**group))
        for name, tensors in self.weights.items():
            target = self.root / "adapters" / name
            target.mkdir(parents=True)
            cfg = dict(r=32, target_modules=["o", "q"], lora_dropout=0.05)
            if name == "retrieval":
                cfg.update(target_modules=["q", "o"], lora_dropout=0.1)
            (target / "adapter_config.json").write_text(json.dumps(cfg))
            save_file(tensors, target / "adapter_model.safetensors")
        self.cache = self.new_cache()

    def new_cache(self):
        return lc.AdapterCache(self.root, self.layers, self.tasks, self.directory)

    def check_layer(self, task, i):
        for proj in self.cache.projections[i]:
            for names, reference in lc._matrices(proj):
                expected = _pack([self.weights["retrieval"][key] for key in names])
                self.assertEqual(lc._view(expected), lc._view(reference))
            if task != "retrieval":
                a, bs = proj.adapters[task]
                self.assertEqual(set(proj.adapters), {"retrieval", task})
                for (names, _), value in zip(lc._matrices(proj), (a, *bs), strict=True):
                    expected = _pack([self.weights[task][key] for key in names])
                    self.assertEqual(lc._view(expected), lc._view(value))

    def use(self, task):
        with self.cache.use(("retrieval", task)) as wait:
            for i in range(len(self.layers)):
                if wait:
                    wait(i)
                self.check_layer(task, i)

    def test_one_slot_and_pinned_hot_task(self):
        self.use("retrieval")
        self.assertFalse(self.cache.buffers)
        self.assertFalse(self.directory.exists())
        self.use("a")
        refs = [id(b.obj) for row in self.cache.buffers for b in row]
        with patch.object(lc, "_reader", side_effect=AssertionError("unexpected read")):
            self.use("retrieval")
            self.use("a")
        self.use("b")
        with patch.object(
            lc, "safe_open", side_effect=AssertionError("unexpected repack")
        ):
            self.use("a")
        self.assertEqual(self.cache.current, "a")
        self.assertEqual(
            (self.cache.hits, self.cache.misses, self.cache.rebuilds), (1, 3, 2)
        )
        self.assertEqual(refs, [id(b.obj) for row in self.cache.buffers for b in row])
        for bad in (("unknown",), ("a", "b")):
            with self.assertRaises(ValueError), self.cache.use(bad):
                self.fail("invalid cache selection")
        self.assertEqual(self.cache.current, "a")

    def test_reserving_storage_does_not_read_or_select_cold_weights(self):
        with patch.object(
            lc, "safe_open", side_effect=AssertionError("unexpected source read")
        ):
            self.cache.reserve()
            self.assertIsNone(self.cache.current)
            self.assertEqual(self.cache.misses, 0)
            self.assertFalse(self.directory.exists())
            self.assertEqual(set(self.layers[0].qkv.adapters), {"retrieval"})
            slot = self.cache.slot
            self.cache.reserve()
            self.assertIs(slot, self.cache.slot)
        self.use("a")
        self.assertIs(slot, self.cache.slot)

    def test_first_use_and_corrupt_images(self):
        self.assertEqual(len(list(self.cache.prepare())), 3)
        for offset in (0, 64, lc._HEADER + self.cache.layer_bytes + 47, None):
            self.use("b")
            path = self.cache._path("a")
            with path.open("r+b") as f:
                if offset is None:
                    f.truncate(3)
                else:
                    f.seek(offset)
                    value = f.read(1)[0]
                    f.seek(offset)
                    f.write(bytes([value ^ 1]))
            before = self.cache.rebuilds
            self.use("a")
            self.assertEqual(self.cache.rebuilds, before + 1)
        self.assertEqual(len(list(self.directory.iterdir())), 3)
        self.assertEqual(len(list(self.cache.prepare())), 3)
        self.assertEqual(self.cache.rebuilds, 7)

    def test_new_instance_reuses_metadata_and_packed_images(self):
        list(self.cache.prepare())
        self.cache._unbind(self.cache.current)
        self.cache = self.new_cache()
        self.assertFalse(self.cache.buffers)
        self.assertEqual(set(self.cache.headers), set(self.tasks))
        for task in self.tasks:
            cached = self.cache.headers[task][1]
            self.assertIs(self.cache._header(task), cached)
            self.use(task)
        self.assertEqual(self.cache.rebuilds, 0)

    def test_bad_source_or_cancelled_forward_cannot_leave_a_hit(self):
        self.use("a")
        self.use("b")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with self.cache.use(("a",)) as wait:
                wait(0)
                raise RuntimeError("cancelled")
        self.assertIsNone(self.cache.current)
        self.assertEqual(set(self.layers[0].qkv.adapters), {"retrieval"})
        self.use("a")
        path, _ = self.cache.sources["c"]
        os.utime(path, (0, 0))
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            self.use("c")
        self.assertIsNone(self.cache.current)
        self.use("retrieval")
        self.use("b")

    def test_read_and_write_errors_use_original_data(self):
        self.use("a")
        self.use("b")
        with (
            patch.object(lc, "_reader", side_effect=OSError("no direct reads")),
            patch.object(self.cache, "_save", side_effect=PermissionError("read-only")),
        ):
            self.use("a")
        self.assertEqual(self.cache.rebuilds, 3)

    def test_offline_preparation_reports_write_failure(self):
        with patch.object(
            self.cache, "_save", side_effect=PermissionError("read-only")
        ):
            with self.assertRaisesRegex(PermissionError, "read-only"):
                list(self.cache.prepare())
        self.assertIsNone(self.cache.current)
        self.use("retrieval")

    def test_source_change_invalidates_persisted_image(self):
        self.use("a")
        self.use("b")
        path, _ = self.cache.sources["a"]
        first = next(iter(self.weights["a"].values()))
        first.zero_()
        save_file(self.weights["a"], path)
        os.utime(path, (1, 1))
        with self.assertRaisesRegex(RuntimeError, "source changed"):
            self.use("a")
        self.cache = self.new_cache()
        self.assertNotIn("a", self.cache.headers)
        self.use("a")
        self.assertEqual(self.cache.rebuilds, 1)

    def test_reject_incompatible_config_or_tensors(self):
        folder = self.root / "adapters" / "c"
        (folder / "adapter_config.json").write_text(
            json.dumps(dict(r=8, target_modules=["o", "q"]))
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.new_cache()
        folder = self.root / "adapters" / "a"
        tensors = self.weights["a"].copy()
        tensors[next(iter(tensors))] = torch.ones(32, 128, dtype=torch.float32)
        save_file(tensors, folder / "adapter_model.safetensors")
        self.cache = lc.AdapterCache(self.root, self.layers, ("a",), self.directory)
        with self.assertRaisesRegex(ValueError, "invalid BF16"):
            self.use("a")
        self.assertIsNone(self.cache.current)


if __name__ == "__main__":
    unittest.main()
