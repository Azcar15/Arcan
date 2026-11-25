"""Check the matrix prefill against the FP32 path and measure it on the same prompt."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from run_inkling import DEFAULT_MODEL, Decoder, tokenize_or_fallback


PROMPTS = (
    "def stable_topological_sort(graph):\n    pending = {vertex: 0 for vertex in graph}\n",
    "Warszawa jest stolicą Polski. Napisz krótko, jak działa sortowanie topologiczne.\n",
    "The door opened slowly. A bright light covered the field and the visitors stopped talking.\n",
)


def repeat(unit, n):
    return (unit * ((n + len(unit) - 1) // len(unit)))[:n]


def probs(logits):
    z = logits.astype(np.float64)
    z -= z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def compare(ref, actual):
    if not np.isfinite(actual).all() or np.max(np.abs(actual)) > 30.00001:
        raise FloatingPointError("matrix prefill returned invalid logits")
    p, q = probs(ref), probs(actual)
    kl = (np.exp(p) * (p - q)).sum(axis=-1)
    return {
        "positions": len(ref), "same_top1": int(np.sum(ref.argmax(axis=-1) == actual.argmax(axis=-1))),
        "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
        "logit_rms": float(np.sqrt(np.mean((ref.astype(np.float64) - actual) ** 2))),
    }


def compare_prompt(decoder, tokens, start, width):
    decoder.reset()
    if start:
        decoder.prefill(tokens[:start], 4)
    expected = np.asarray([decoder.step(t)[0] for t in tokens[start:start + width + 2]])
    decoder.reset()
    if start:
        decoder.prefill(tokens[:start], 4)
    matrix = decoder.prefill_block(tokens[start:start + width], all_logits=True)
    tail = np.asarray([decoder.step(t)[0] for t in tokens[start + width:start + width + 2]])
    return compare(expected, np.concatenate((matrix, tail), axis=0))


def timed(decoder, ids, width):
    decoder.reset()
    start = perf_counter()
    logits = decoder.prefill(ids, width)
    elapsed = perf_counter() - start
    if not np.isfinite(logits).all() or np.max(np.abs(logits)) > 30.00001:
        raise FloatingPointError("bad prefill output")
    return elapsed, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--widths", type=int, nargs="+", default=[4, 16, 32])
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--check-wrap", action="store_true")
    parser.add_argument("--matrix", action="store_true")
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if min(*args.lengths, args.samples) < 1 or any(not 1 <= width <= 2048 for width in args.widths):
        parser.error("invalid benchmark settings")
    fallbacks = (
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        [11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133],
        [15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125],
    )
    units = [tokenize_or_fallback(args.model, text, fb) for text, fb in zip(PROMPTS, fallbacks)]
    context = max(2048, 1009 + max(args.widths) + 2, *args.lengths)
    with Decoder(args.model, context) as decoder:
        decoder.use_prefill_matrix(args.matrix)
        for index, unit in enumerate(units):
            starts = (1009,) if args.check_wrap and index == 0 else (7,)
            for start in starts:
                for width in args.widths:
                    ids = repeat(unit, start + width + 2)
                    print(json.dumps({"test": "quality", "matrix": args.matrix, "prompt": index, "start": start, "width": width,
                                      **compare_prompt(decoder, ids, start, width)}), flush=True)
        for length in args.lengths:
            ids = repeat(units[0], length)
            results = {width: [] for width in args.widths}
            for width in args.widths:
                timed(decoder, ids, width)
            for sample in range(args.samples):
                widths = args.widths if sample % 2 == 0 else reversed(args.widths)
                for width in widths:
                    elapsed, logits = timed(decoder, ids, width)
                    results[width].append(elapsed)
            print(json.dumps({"test": "speed", "matrix": args.matrix, "length": length,
                              "tok_s": {w: length / median(samples) for w, samples in results.items()},
                              "samples_s": results}), flush=True)


if __name__ == "__main__":
    main()

