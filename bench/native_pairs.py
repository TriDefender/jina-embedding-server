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


def benchmark(address, models, args):
    clients = [Client(address) for _ in range(8)]
    kernels = [m.native for m in models]
    if not all(kernels):
        raise RuntimeError("Both models must pass native startup checks")

    def select(enabled):
        # Switch only after all requests in the previous batch have returned.
        for model, native in zip(models, kernels, strict=True):
            model.native = native if enabled else None
            model.compact = enabled

    def check(actual, expected, label):
        if actual != expected:
            raise AssertionError(f"Response changed for {label}")

    results = {}
    try:
        with ThreadPoolExecutor(8) as pool:
            for name, body in cases():
                if name not in args.cases:
                    continue
                reference = None
                samples = {"packed": [], "native": []}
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
                            samples["native" if enabled else "packed"].append(
                                round(elapsed, 3)
                            )
                results[name] = samples
                print(
                    name,
                    "exact",
                    {k: statistics.median(v) for k, v in samples.items()},
                    flush=True,
                )
        if args.switches:
            # A task's first request follows a different adapter. Its second
            # request uses identical text and the same adapter. Check both
            # against a fresh packed reference for the destination task.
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
                    for label in ("switched", "same"):
                        time.sleep(args.pause)
                        result, ttfb, _ = clients[0].post(payloads[task])
                        check(result, references[task], task)
                        row[label] = round(ttfb, 3)
                    changes.append(row)
                    last = task
            results["switch_ttfb_ms"] = changes
            print(
                "switches exact",
                {
                    k: statistics.median(r[k] for r in changes)
                    for k in ("switched", "same")
                },
            )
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
