"""Replay greedy Inkling routing with two legal schedules for the loop core."""

import argparse
import json
from pathlib import Path
from statistics import median


CORE = range(6, 18)
PASSED_SLOT = {layer: (layer, layer + 18, layer + 30) for layer in CORE}
IQ4_EXPERT_BYTES = 3 * 2304 * 1152 * 18 // 32


def read_trace(path):
    trace = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for entry in trace:
        if len(entry["routes"]) != 48 or any(
            len(routes) != 8 or len(set(routes)) != 8 or any(not 0 <= expert < 128 for expert in routes)
            for routes in entry["routes"]
        ):
            raise ValueError(f"invalid expert IDs at position {entry['position']}")
    if any(b["position"] != a["position"] + 1 for a, b in zip(trace, trace[1:])):
        raise ValueError("trace positions must be sequential")
    return [[set(routes) for routes in entry["routes"]] for entry in trace]


def expert_loads(batch, schedules):
    return sum(
        len(set().union(*(batch[token][slots[iteration]] for iteration, token in wave)))
        for slots in PASSED_SLOT.values()
        for wave in schedules
    )


def pass_order(tokens):
    return [[(iteration, token) for token in range(tokens)] for iteration in range(3)]


def interleaved_order(tokens, chunk_size):
    chunks = [range(i, min(i + chunk_size, tokens)) for i in range(0, tokens, chunk_size)]
    return [
        [(iteration, token)
         for iteration in range(3)
         if 0 <= wave - iteration < len(chunks)
         for token in chunks[wave - iteration]]
        for wave in range(len(chunks) + 2)
    ]


def analyze(trace, block_width, chunk_size):
    if len(trace) < block_width:
        raise ValueError("trace is shorter than one block")
    baseline, interleaved, intersections, next_intersections = [], [], [], []
    for slots in PASSED_SLOT.values():
        for index, row in enumerate(trace):
            for current, following in zip(slots, slots[1:]):
                intersections.append(len(row[current] & row[following]))
                if index:
                    next_intersections.append(len(row[current] & trace[index - 1][following]))
    for start in range(len(trace) - block_width + 1):
        batch = trace[start:start + block_width]
        baseline.append(expert_loads(batch, pass_order(block_width)))
        interleaved.append(expert_loads(batch, interleaved_order(block_width, chunk_size)))
    difference = [mixed - regular for regular, mixed in zip(baseline, interleaved)]
    return {
        "trace_tokens": len(trace),
        "block_width": block_width,
        "chunk_size": chunk_size,
        "windows": len(difference),
        "same_token_adjacent_pass_shared_experts_mean": sum(intersections) / len(intersections),
        "adjacent_tokens_adjacent_pass_shared_experts_mean": sum(next_intersections) / len(next_intersections),
        "pass_order_median_core_expert_loads": median(baseline),
        "interleaved_median_core_expert_loads": median(interleaved),
        "interleaved_median_extra_unique_weight_bytes_per_block": median(difference) * IQ4_EXPERT_BYTES,
        "interleaved_winning_windows": sum(delta < 0 for delta in difference),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--block-width", type=int, default=6)
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    if args.block_width < 2 or not all(1 <= chunk <= args.block_width for chunk in args.chunk_sizes):
        parser.error("invalid block width or chunk sizes")
    trace = read_trace(args.trace)
    print(json.dumps([analyze(trace, args.block_width, chunk) for chunk in args.chunk_sizes], indent=2))


if __name__ == "__main__":
    main()

