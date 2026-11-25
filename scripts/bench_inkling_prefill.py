"""Check causal prefill batching and measure prompt throughput on the native Inkling decoder."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from run_inkling import DEFAULT_MODEL, Decoder, tokenize_or_fallback


def replay(decoder, tokens, width):
    decoder.reset()
    begin = perf_counter()
    output = decoder.prefill(tokens, width)
    return output, perf_counter() - begin


def validate(decoder, tokens, wrapped):
    positions = [0, 67, 1022] if wrapped else [0, 67]
    for start in positions:
        prefix = tokens[:start]
        continuation = tokens[start:start + 5]
        decoder.reset()
        if prefix:
            decoder.prefill(prefix, 1)
        expected = np.stack([decoder.step(token)[0] for token in continuation])
        for width in (2, 3, 4):
            decoder.reset()
            if prefix:
                decoder.prefill(prefix, 4)
            logits = decoder.prefill_block(continuation[:width], all_logits=True)
            final = [decoder.step(token)[0] for token in continuation[width:]]
            actual = np.concatenate((logits, np.stack(final)), axis=0)
            if not np.isfinite(actual).all():
                raise ValueError("nonfinite logits after prefill batching")
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            yield {"position": start, "width": width, "rows": len(expected), "bit_identical": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--check-wrap", action="store_true")
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if min(args.samples, *args.lengths) < 1:
        parser.error("lengths and samples must be positive")
    prompt = ("def stable_topological_sort(graph):\n"
              "    # Keep the insertion order when two vertices have zero incoming edges.\n"
              "    pending = {vertex: 0 for vertex in graph}\n")
    unit = tokenize_or_fallback(
        args.model, prompt, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]
    )
    count = max(*args.lengths, 1027 if args.check_wrap else 72)
    ids = (unit * ((count + len(unit) - 1) // len(unit)))[:count]
    with Decoder(args.model, max(2048, count)) as decoder:
        print(json.dumps({"test": "initializing", "prompt_lengths": args.lengths}), flush=True)
        for length in args.lengths:
            tokens = ids[:length]
            results_by_width = {1: [], 4: []}
            expected, _ = replay(decoder, tokens, 1)
            actual, _ = replay(decoder, tokens, 4)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            for sample in range(args.samples):
                for width in ((1, 4) if sample % 2 == 0 else (4, 1)):
                    output, elapsed = replay(decoder, tokens, width)
                    np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
                    results_by_width[width].append(elapsed)
            rates = {width: length / median(values) for width, values in results_by_width.items()}
            print(json.dumps({"test": "prefill", "tokens": length, "tok_s": rates,
                              "speedup": rates[4] / rates[1], "samples_s": results_by_width}), flush=True)
        for row in validate(decoder, ids, args.check_wrap):
            print(json.dumps({"test": "parity", **row}), flush=True)


if __name__ == "__main__":
    main()

