"""Measure direct and HIP-graph Inkling decode on one model residency."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from run_inkling import DEFAULT_MODEL, Decoder, tokenize_or_fallback


def replay(decoder, graph, tokens, prefix, keep=False):
    decoder.reset()
    decoder.use_graph(graph)
    warm = perf_counter()
    for token in tokens[:prefix]:
        decoder.step(token, logits=False)
    prefix_time = perf_counter() - warm
    start = perf_counter()
    values = []
    for token in tokens[prefix:]:
        logits, _ = decoder.step(token)
        if keep:
            values.append(logits)
    elapsed = perf_counter() - start
    return elapsed, prefix_time, values if keep else logits


def replay_argmax(decoder, graph, tokens, prefix, keep=False):
    decoder.reset()
    decoder.use_graph(graph)
    warm = perf_counter()
    for token in tokens[:prefix]:
        decoder.step(token, logits=False)
    prefix_time = perf_counter() - warm
    start = perf_counter()
    values = []
    for token in tokens[prefix:]:
        tok = decoder.step_argmax(token)
        if keep:
            values.append(tok)
    elapsed = perf_counter() - start
    return elapsed, prefix_time, values if keep else tok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--prefix", type=int, default=16)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--argmax", action="store_true",
                        help="benchmark on-GPU greedy argmax (4B D2H per token) and verify token parity")
    parser.add_argument("--prompt", default="def stable_topological_sort(graph):")
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if min(args.prefix, args.steps, args.repeats) < 1:
        parser.error("prefix, steps and repeats must be positive")
    count = args.prefix + args.steps
    unit = tokenize_or_fallback(
        args.model, args.prompt, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]
    )
    if not unit:
        parser.error("expected a nonempty token sequence")
    ids = (unit * ((count + len(unit) - 1) // len(unit)))[:count]
    timings = {False: [], True: []}
    with Decoder(args.model, max(2048, count)) as decoder:
        direct, _, expected = replay(decoder, False, ids, args.prefix, keep=True)
        if args.argmax:
            expected_tokens = [int(np.argmax(row)) for row in expected]
            direct, _, got_direct = replay_argmax(decoder, False, ids, args.prefix, keep=True)
            cold, cold_prefill, actual = replay_argmax(decoder, True, ids, args.prefix, keep=True)
            for index, (exp_tok, dir_tok, gr_tok) in enumerate(zip(expected_tokens, got_direct, actual)):
                if dir_tok != exp_tok or gr_tok != exp_tok:
                    raise AssertionError(
                        f"argmax mismatch at position {args.prefix + index}: expected={exp_tok}, direct={dir_tok}, graph={gr_tok}"
                    )
            for index in range(args.repeats):
                modes = (False, True) if index % 2 == 0 else (True, False)
                for graph in modes:
                    elapsed, _, tok = replay_argmax(decoder, graph, ids, args.prefix)
                    assert tok == expected_tokens[-1]
                    timings[graph].append(elapsed)
        else:
            cold, cold_prefill, actual = replay(decoder, True, ids, args.prefix, keep=True)
            for index, (left, right) in enumerate(zip(expected, actual)):
                if not np.isfinite(right).all() or not np.array_equal(left.view(np.uint32), right.view(np.uint32)):
                    raise AssertionError(f"graph logits differ at position {args.prefix + index}")
            for index in range(args.repeats):
                modes = (False, True) if index % 2 == 0 else (True, False)
                for graph in modes:
                    elapsed, _, logits = replay(decoder, graph, ids, args.prefix)
                    np.testing.assert_array_equal(logits, expected[-1])
                    timings[graph].append(elapsed)
    A, B = median(timings[False]), median(timings[True])
    print(json.dumps({
        "prefix": args.prefix, "steps": args.steps, "repeats_per_arm": args.repeats,
        "argmax": args.argmax,
        "direct_first_decode_s": direct, "graph_first_decode_s": cold,
        "graph_first_prefill_s": cold_prefill, "direct_tok_s": args.steps / A,
        "graph_tok_s": args.steps / B, "speedup": A / B,
        ("exact_argmax_tokens" if args.argmax else "bit_identical_logit_rows"): len(actual),
        "direct_decode_s": timings[False], "graph_decode_s": timings[True],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

