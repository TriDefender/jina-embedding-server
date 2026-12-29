"""Compare CPU inference paths via real loopback HTTP in separate processes.

Run from the repository root: python bench/cpu_compare.py [--runs 5]
"""

import argparse
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import psutil
import numpy as np
import requests
from http_bench import DOCS, QUERIES

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TEXTS = [
    "",
    "海运和空运的费用？",
    "cargo 📦",
    "Ελληνικά",
    "この文書は日本語です",
    *DOCS,
]


def cases(*, tokenizers=False):
    for name, task, prompt in [
        ("query", "retrieval", "query"),
        ("passage", "retrieval", "document"),
        ("match", "text-matching", None),
        ("cluster", "clustering", None),
        ("classify", "classification", None),
        ("alias", "retrieval.passage", None),
    ]:
        yield (
            name,
            dict(
                input=QUERIES[0] if name == "query" else TEXTS[:6],
                task=task,
                prompt_name=prompt,
            ),
        )
    yield "batch8", dict(input=DOCS, prompt_name="document")
    articles = [f"{i}. {DOCS[i % len(DOCS)]}" for i in range(32)]
    yield "batch32", dict(input=articles, prompt_name="document")
    yield "repeat32", dict(input=DOCS * 4, prompt_name="document")
    yield "skew", dict(input=TEXTS + [" ".join(DOCS)], batch_size=16)
    yield "split", dict(input=TEXTS, batch_size=4, task="separation")
    yield "long", dict(input=" ".join(DOCS * 6))
    for n, b in [(1, 16), (4, 16), (8, 16), (17, 16), (7, 3), (32, 16)]:
        docs = DOCS[:n] if n <= 8 else articles[:n]
        yield (
            f"rank{n}",
            dict(query=QUERIES[0], documents=docs, batch_size=b, return_documents=True),
        )
    yield "rankCN", dict(query="如何进行语义检索？", documents=TEXTS, top_n=5)
    yield (
        "rankLong",
        dict(
            query=QUERIES[1], documents=[" ".join(DOCS * 3), " ".join(DOCS * 4), "天气"]
        ),
    )
    yield "queries8", dict(input=QUERIES)
    yield "query4", dict(input=QUERIES[4])
    # Equal token counts prevent changes in the scheduler's coalescing choices
    # from changing SDPA's padded width between the two server processes.
    yield "clients8", [dict(input=f"How does topic {i} work?") for i in range(8)]
    if tokenizers:
        # Include the exact limits and cuts that can split a UTF-8 sequence.
        yield (
            "edge-doc",
            dict(
                input=[
                    "",
                    "\r\n",
                    "\0",
                    "\u0344",
                    "é",
                    "e\u0301",
                    "<|endoftext|>",
                    "🚌🫠",
                    "<|embed_token|>",
                    "<|rerank_token|>",
                    "<|im_end|>",
                    "<think>",
                    "a\t\r\n",
                ],
                prompt_name="document",
                batch_size=7,
            ),
        )
        yield (
            "edge-rank",
            dict(
                query="\n今天进行<|embed_token|>是什么\t？",
                documents=[
                    "",
                    "   ",
                    " <|endoftext|>",
                    "<|rerank_token|>",
                    "<|im_start|>",
                    "e\u0301 日本語。",
                    "📦\r\n",
                    "📦\r\n",
                ],
                return_documents=True,
                batch_size=3,
            ),
        )
        yield (
            "rankQ512",
            dict(
                query="9" * 511 + "😀" + " 再见，超出范围\n" * 1170,
                documents=["alpha", "beta"],
            ),
        )
        yield (
            "rankD2048",
            dict(
                query="rare",
                documents=["9" * 2046 + "😂some data " + "one two three four. " * 1600],
            ),
        )
        yield (
            "rankDrepeat",
            dict(
                query="abc", documents=["9" * 2048 + "test " * 10001] * 2, batch_size=1
            ),
        )


def request(url, payload):
    path = "rerank" if "documents" in payload else "embeddings"
    r = requests.post(url + "/v1/" + path, json=payload, timeout=180)
    if not r.ok:
        raise RuntimeError(r.text[:500])
    data = r.json()
    data["usage"].pop("elapsed_time", None)
    return data


def run(
    label, runs, pause=0, selected=(), native=False, lora_cache=None, tokenizers=False
):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        JINA_CPU_PACK="0" if label.startswith("ref") and not native else "1",
        JINA_HIGH_RES_BATCH_TIMER="0"
        if label.startswith("ref") and not native
        else "1",
        JINA_MODEL_DTYPE="bfloat16",
        JINA_LORA_MERGE="0",
        JINA_TORCH_COMPILE="0",
        PYTHONUNBUFFERED="1",
        PYTHONFAULTHANDLER="1",
    )
    if native:
        env["JINA_CPU_NATIVE"] = "0" if label.startswith("ref") else "1"
    if lora_cache or tokenizers:
        env.update(
            JINA_CPU_PACK="1",
            JINA_HIGH_RES_BATCH_TIMER="1",
            JINA_CPU_NATIVE=str(int(native)),
        )
    if lora_cache:
        env["JINA_LORA_CACHE"] = "resident" if label.startswith("ref") else lora_cache
    if tokenizers:
        env["JINA_FAST_TOKENIZERS"] = "0" if label.startswith("ref") else "1"
    log = RESULTS / f"{label}.server.log"
    with log.open("w") as out:
        start = time.perf_counter()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "jina_server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-access-log",
            ],
            cwd=HERE.parent,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        results = {}
        try:
            while time.perf_counter() - start < 150 and proc.poll() is None:
                try:
                    if requests.get(url + "/", timeout=1).ok:
                        break
                except requests.RequestException:
                    time.sleep(0.2)
            else:
                raise RuntimeError(log.read_text(errors="replace")[-2000:])
            print(label, "startup", round(time.perf_counter() - start, 2), flush=True)
            if native or lora_cache or tokenizers or not label.startswith("ref"):
                startup = log.read_text(errors="replace")
                if startup.count("BF16 projections packed") != 2:
                    raise RuntimeError("Expected both packed models. See " + str(log))
                if lora_cache and ("Hot LoRA: retrieval pinned" in startup) != (
                    env["JINA_LORA_CACHE"] != "resident"
                ):
                    raise RuntimeError("Unexpected LoRA policy. See " + str(log))
                if tokenizers and ("fast tokenizers verified" in startup) != (
                    env["JINA_FAST_TOKENIZERS"] == "1"
                ):
                    raise RuntimeError("Unexpected tokenizer path. See " + str(log))
                if (
                    native
                    and (lora_cache or tokenizers or not label.startswith("ref"))
                    and startup.count("Jina native BF16 model check passed") != 2
                ):
                    raise RuntimeError("Expected both native models. See " + str(log))
            root = psutil.Process(proc.pid)
            process = max(
                [root, *root.children(recursive=True)],
                key=lambda p: p.memory_info().rss,
            )
            affinity = (
                process.cpu_affinity() if hasattr(process, "cpu_affinity") else None
            )
            print(label, "logical CPUs:", affinity, flush=True)
            with ThreadPoolExecutor(8) as pool:
                for name, body in cases(tokenizers=tokenizers):
                    if selected and name not in selected:
                        continue
                    times = []
                    replies = []
                    for _ in range(runs + 1):
                        if pause:
                            time.sleep(pause)
                        begin = time.perf_counter()
                        if isinstance(body, list):
                            reply = list(pool.map(lambda b: request(url, b), body))
                        else:
                            reply = [request(url, body)]
                        times.append(round(1000 * (time.perf_counter() - begin), 2))
                        if reply not in replies:
                            replies.append(reply)
                    mem = process.memory_info()
                    if affinity is not None and process.cpu_affinity() != affinity:
                        raise RuntimeError(f"CPU affinity changed during {name}")
                    results[name] = dict(
                        ms=times[1:],
                        responses=replies,
                        rss=mem.rss,
                        peak=getattr(mem, "peak_wset", mem.rss),
                        commit=getattr(mem, "private", mem.vms),
                        peak_commit=getattr(mem, "peak_pagefile", mem.vms),
                        affinity=affinity,
                        threads=env.get("JINA_TORCH_THREADS", "12"),
                    )
                    print(
                        label,
                        name,
                        statistics.median(times[1:]),
                        len(replies),
                        mem.rss // 2**20,
                        flush=True,
                    )
                    (RESULTS / f"{label}.json").write_text(json.dumps(results))
        finally:
            if proc.poll() is None:
                for child in psutil.Process(proc.pid).children(recursive=True):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                if proc.poll() is None:
                    proc.terminate()
            else:
                print("Unexpected server exit", proc.returncode)
            proc.wait(timeout=20)
    return results


def compare(ref, fast):
    if ref.keys() != fast.keys():
        raise ValueError("Reference and optimized runs cover different cases")
    differences = []
    for name in ref:
        a, b = ref[name], fast[name]
        if any(a.get(k) != b.get(k) for k in ("affinity", "threads")):
            raise ValueError(f"Different CPU configuration for {name}")
        before, after = [statistics.median(r["ms"]) for r in (a, b)]
        print(
            name, round(before, 2), round(after, 2), round(before / after, 3), end=" "
        )
        if len(a["responses"]) != 1 or len(b["responses"]) != 1:
            differences.append(f"{name} (unstable output)")
        for response in b["responses"]:
            if response in a["responses"]:
                print("exact", end=" ")
                continue
            differences.append(name)
            for r, s in zip(a["responses"][0], response, strict=True):
                assert r["model"] == s["model"] and r["usage"] == s["usage"]
                if "data" in r:
                    x, y = [
                        np.asarray([e["embedding"] for e in v["data"]]) for v in (r, s)
                    ]
                    cos = (x * y).sum(1) / (
                        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
                    )
                    print("max", np.max(abs(x - y)), "min_cos", cos.min(), end=" ")
                else:
                    x, y = [
                        {e["index"]: e["relevance_score"] for e in v["results"]}
                        for v in (r, s)
                    ]
                    print(
                        "order",
                        list(x) == list(y),
                        "max",
                        max(
                            (abs(x[k] - y[k]) for k in x.keys() & y.keys()),
                            default=None,
                        ),
                        end=" ",
                    )
        print()
    for r in (ref, fast):
        print(
            {
                k: max(v[k] for v in r.values()) // 2**20
                for k in ("rss", "peak", "commit", "peak_commit")
            }
        )
    if differences:
        raise SystemExit("Review response differences: " + ", ".join(differences))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--tag", default="cpu")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--lora-cache",
        choices=["hot", "hot-direct"],
        help="Compare resident and hot LoRA on the same backend (--native for both)",
    )
    variant.add_argument(
        "--tokenizers",
        action="store_true",
        help="Compare original and optimized tokenizers on the same backend (--native for both)",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Compare packed PyTorch against native kernels with identical batch timers",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0,
        help="Seconds between requests, outside timings",
    )
    parser.add_argument(
        "--cases", nargs="+", choices=[name for name, _ in cases(tokenizers=True)]
    )
    parser.add_argument(
        "--mode", choices=["ref", "fast", "both", "compare"], default="both"
    )
    args = parser.parse_args()
    if args.runs < 1 or args.pause < 0:
        parser.error("runs must be positive and pause nonnegative")
    if args.cases and set(args.cases).difference(
        n for n, _ in cases(tokenizers=args.tokenizers)
    ):
        parser.error("Tokenizer boundary cases require --tokenizers")
    RESULTS.mkdir(exist_ok=True)
    data = []
    for side in ("ref", "fast"):
        label = side + "_" + args.tag
        if args.mode in ("both", side):
            data.append(
                run(
                    label,
                    args.runs,
                    args.pause,
                    args.cases,
                    args.native,
                    args.lora_cache,
                    args.tokenizers,
                )
            )
        elif args.mode == "compare":
            data.append(json.loads((RESULTS / f"{label}.json").read_text()))
    if len(data) == 2:
        compare(*data)
