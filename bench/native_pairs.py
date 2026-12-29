"""Paired, isolated HTTP comparison and optional embedding task-switch probe.

Run from the repository root after building the optional native kernels.
The private loopback server runs only one benchmark batch at a time.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from unittest.mock import patch

from cpu_compare import cases

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASKS = ("retrieval", "text-matching", "clustering", "classification")


class Client:
    def __init__(self, address):
        self.conn = http.client.HTTPConnection(*address, timeout=120)
        self.conn.connect()

    def post(self, payload):
        path = "/v1/rerank" if "documents" in payload else "/v1/embeddings"
        body = json.dumps(payload).encode()
        start = time.perf_counter_ns()
        self.conn.request("POST", path, body, {"Content-Type": "application/json"})
        response = self.conn.getresponse()
        first = response.read(1)
        ttfb = (time.perf_counter_ns() - start) / 1e6
        raw = first + response.read()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if response.status != 200:
            raise RuntimeError(raw[:300])
        result = json.loads(raw)
        result["usage"].pop("elapsed_time", None)
        return result, ttfb, elapsed


def mixed_pairs(clients, args):
    """Measure first response and makespan for two or four queued task groups."""
    import jina_server as service

    if not service._mixed_ready:
        raise RuntimeError("Mixed LoRA startup check did not pass")
    bodies = [
        dict(input="What is machine learning?", task=TASKS[0], prompt_name="query"),
        dict(input="如何办理运输保险？", task=TASKS[1]),
        dict(input="Transporting commodities over long distances.", task=TASKS[2]),
        dict(input="航空货物运输 📦", task=TASKS[3], prompt_name="document"),
        dict(input="Transport via sea", task=TASKS[0], prompt_name="document"),
        dict(input="Large text for guard " * 30, task=TASKS[3]),
    ]
    refs = []
    for payload in bodies:
        time.sleep(args.pause)
        refs.append(clients[0].post(payload)[0])

    def post(barrier, client, body):
        barrier.wait(timeout=10)
        return client.post(body)

    calls = []
    original = service._try_mixed_sync

    def record(inputs):
        values = original(inputs)
        if values is not None:
            calls.append(len(inputs))
        return values

    results = {}
    with (
        ThreadPoolExecutor(4) as pool,
        patch.object(service, "_try_mixed_sync", record),
        patch.object(service, "_mixed_ready", False),
    ):
        for name, indices in (
            ("two", [0, 1]),
            ("four", [3, 1, 0, 2]),
            ("prompts", [0, 4]),
            ("long_control", [0, 5]),
        ):
            samples = {"serial": [], "mixed": []}
            for i in range(args.runs + 1):
                for mode in list(samples)[:: (-1 if i % 2 else 1)]:
                    service._mixed_ready = mode == "mixed"
                    calls.clear()
                    time.sleep(args.pause)
                    barrier = threading.Barrier(len(indices) + 1)
                    pending = [
                        pool.submit(post, barrier, clients[j], bodies[index])
                        for j, index in enumerate(indices)
                    ]
                    start = time.perf_counter_ns()
                    barrier.wait(timeout=10)
                    replies = [f.result() for f in pending]
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    if [r[0] for r in replies] != [refs[j] for j in indices]:
                        raise AssertionError(f"Mixed response changed for {name}")
                    if calls and (mode == "serial" or name == "long_control"):
                        raise AssertionError(f"Unexpected mixed inference for {name}")
                    if i:
                        samples[mode].append(
                            dict(
                                first_ms=round(min(r[1] for r in replies), 3),
                                all_ms=round(elapsed, 3),
                                groups=calls.copy(),
                            )
                        )
            results[name] = samples
            print(
                name,
                "exact",
                {
                    key: dict(
                        first_ms=statistics.median(r["first_ms"] for r in rows),
                        all_ms=statistics.median(r["all_ms"] for r in rows),
                        joined=sum(r["groups"] == [len(indices)] for r in rows),
                        partial=sum(
                            bool(r["groups"]) and r["groups"] != [len(indices)]
                            for r in rows
                        ),
                    )
                    for key, rows in samples.items()
                },
                flush=True,
            )
    return results


def benchmark(address, models, args):
    kernels = [m.native for m in models]
    cache = models[0].adapter_cache
    if (
        os.getenv("JINA_LORA_CACHE", "resident").strip().lower() != "resident"
        and not cache
    ):
        raise RuntimeError("Requested LoRA cache is inactive")
    if not all(kernels):
        raise RuntimeError("Both models must pass native startup checks")
    baseline = None
    labels = ("packed", "native")
    if args.ccd:
        if not all(kernel.team for kernel in kernels):
            raise RuntimeError("Both models must pass CCD startup checks")
        baseline = kernels[0].regular
        labels = ("native", "ccd")
    clients = [Client(address) for _ in range(8)]

    def select(enabled):
        # Switch only after all requests in the previous batch have returned.
        for model, native in zip(models, kernels, strict=True):
            model.native = native if enabled else baseline
            model.compact = enabled or args.ccd

    def check(actual, expected, label):
        if actual != expected:
            raise AssertionError(f"Response changed for {label}")

    results = {}
    try:
        with ThreadPoolExecutor(8) as pool:
            for name, body in cases():
                if name not in args.cases:
                    continue
                if args.ccd:
                    before = kernels[0].pool.placement()["slots"]
                reference = None
                samples = {key: [] for key in labels}
                for i in range(args.runs + 1):
                    for enabled in (False, True) if i % 2 == 0 else (True, False):
                        select(enabled)
                        time.sleep(args.pause)
                        if isinstance(body, list):
                            start = time.perf_counter_ns()
                            pending = [
                                pool.submit(c.post, p)
                                for c, p in zip(clients, body, strict=True)
                            ]
                            result = [f.result()[0] for f in pending]
                            elapsed = (time.perf_counter_ns() - start) / 1e6
                        else:
                            result, _, elapsed = clients[0].post(body)
                        if reference is None:
                            reference = result
                        check(result, reference, name)
                        if i:
                            samples[labels[enabled]].append(round(elapsed, 3))
                results[name] = samples
                if args.ccd:
                    delta = kernels[0].pool.placement()["slots"] - before
                    results.setdefault("ccd_slots", {})[name] = delta
                    if not delta:
                        print(name, "used the regular native fallback")
                print(
                    name,
                    "exact",
                    {k: statistics.median(v) for k, v in samples.items()},
                    flush=True,
                )
        if args.switches:
            # A task's first request follows a different adapter. Its second
            # request uses identical text and the same adapter. Check both
            # against a fresh reference for the destination task.
            payloads = {
                t: dict(input="What is machine learning?", task=t) for t in TASKS
            }
            select(False)
            references = {}
            for task, payload in payloads.items():
                time.sleep(args.pause)
                references[task] = clients[0].post(payload)[0]
            select(True)
            changes = []
            last = TASKS[-1]
            time.sleep(args.pause)
            clients[0].post(payloads[last])
            for i in range(args.runs):
                for task in TASKS:
                    row = {"from": last, "to": task}
                    if cache:
                        row["cache"] = (
                            "pinned"
                            if task == "retrieval"
                            else "hit"
                            if task == cache.current
                            else "miss"
                        )
                    for label in ("switched", "same"):
                        time.sleep(args.pause)
                        result, ttfb, _ = clients[0].post(payloads[task])
                        check(result, references[task], task)
                        row[label] = round(ttfb, 3)
                    changes.append(row)
                    last = task
            results["switch_ttfb_ms"] = changes
            if cache:
                for kind in ("pinned", "hit", "miss"):
                    rows = [r for r in changes if r["cache"] == kind]
                    if rows:
                        print(
                            kind,
                            len(rows),
                            "switch / same (ms)",
                            statistics.median(r["switched"] for r in rows),
                            statistics.median(r["same"] for r in rows),
                        )
            print(
                "switches exact",
                {
                    k: statistics.median(r[k] for r in changes)
                    for k in ("switched", "same")
                },
                "median paired delta",
                round(statistics.median(r["switched"] - r["same"] for r in changes), 3),
            )
        if args.mixed:
            select(True)
            results["mixed"] = mixed_pairs(clients, args)
        if cache:
            results["lora_cache"] = dict(
                hits=cache.hits,
                misses=cache.misses,
                rebuilds=cache.rebuilds,
                direct=cache.direct,
            )
            print("LoRA cache", results["lora_cache"])
        if args.ccd:
            results["placement"] = kernels[0].pool.placement()
            print(results["placement"])
        return results
    finally:
        select(True)
        for c in clients:
            c.conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--pause", type=float, default=0.3)
    parser.add_argument("--switches", action="store_true")
    parser.add_argument(
        "--ccd", action="store_true", help="Compare native OpenMP with CCD scheduling"
    )
    parser.add_argument(
        "--mixed", action="store_true", help="Also compare queued mixed LoRA requests"
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=[n for n, _ in cases()],
        default=["repeat32", "queries8", "clients8"],
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "bench" / "results" / "native_pairs.json"
    )
    args = parser.parse_args()
    if args.runs < 1 or args.pause < 0:
        parser.error("runs must be positive and pause nonnegative")
    if args.mixed and not args.ccd:
        parser.error("--mixed requires --ccd")
    if args.ccd:
        os.environ.update(JINA_CPU_CCD="1", JINA_CPU_CCD_BATCH=str(int(args.mixed)))
    os.environ.update(
        JINA_CPU_NATIVE="1",
        JINA_CPU_PACK="1",
        JINA_LORA_MERGE="0",
        JINA_MODEL_DTYPE="bfloat16",
        JINA_TORCH_COMPILE="0",
        HF_HUB_OFFLINE="1",
    )
    import jina_server as service
    import uvicorn
    import psutil
    import torch

    cfg = uvicorn.Config(
        service.app,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        access_log=False,
        timeout_keep_alive=120,
    )
    server = uvicorn.Server(cfg)
    sock = cfg.bind_socket()
    worker = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    worker.start()
    try:
        deadline = time.monotonic() + 150
        while not server.started:
            if not worker.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("Server startup failed")
            time.sleep(0.1)
        process = psutil.Process()
        metadata = dict(
            threads=torch.get_num_threads(),
            affinity=process.cpu_affinity(),
            pause=args.pause,
            kmp_affinity=os.getenv("KMP_AFFINITY"),
            kmp_blocktime=os.getenv("KMP_BLOCKTIME"),
        )
        print(metadata, flush=True)
        models = (
            service.embedding_model._first_module().model,
            service.reranker_model.model,
        )
        data = benchmark(sock.getsockname(), models, args)
        if metadata["affinity"] != process.cpu_affinity():
            raise RuntimeError("CPU affinity changed during the benchmark")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(
            json.dumps(dict(config=metadata, results=data), indent=2), encoding="utf8"
        )
    finally:
        server.should_exit = True
        worker.join(timeout=30)
        sock.close()


if __name__ == "__main__":
    main()
