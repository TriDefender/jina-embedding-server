"""Compare rerank document IDs before decoding. No model weights or server."""

from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

from transformers import AutoTokenizer

from http_bench import DOCS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from cpu_tokenizers import _backend, _can_cut, _limited, _prefix

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "jinaai" / "jina-reranker-v3", local_files_only=True
    )
    backend = _backend(tokenizer)
    can_cut = _can_cut(backend)
    limit = 2048

    def original(text):
        return tokenizer([text], truncation=True, max_length=limit).input_ids[0]

    def optimized(text):
        return _limited(backend, can_cut, [text], limit)[0].ids

    for language, sample in (
        ("en", " ".join(DOCS) + " "),
        ("zh", "这是一篇很长的文档，包含多种写法和一些数字。"),
    ):
        for size in (1024, 32768, 131072):
            text = (sample * (size // len(sample) + 1))[:size]
            reference = original(text)
            times = {original: [], optimized: []}
            for i in range(10):
                for fn in reversed(times) if i % 2 else times:
                    start = perf_counter_ns()
                    ids = fn(text)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    if ids != reference:
                        raise AssertionError(f"IDs changed for {language} {size}")
                    if i:
                        times[fn].append(elapsed)
            trial = len(_prefix(text, limit)) if can_cut else size
            print(
                language,
                size,
                "trial",
                trial,
                "tokens",
                len(reference),
                "exact",
                {fn.__name__ + "_ms": round(median(v), 3) for fn, v in times.items()},
            )


if __name__ == "__main__":
    main()
