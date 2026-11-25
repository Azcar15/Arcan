"""Break down native Inkling decode and prompt chunks using diagnostic HIP events."""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from run_inkling import DEFAULT_MODEL, ROOT, VOCAB, P, I, Decoder, tokenize_or_fallback, bind, check


class Times(C.Structure):
    _fields_ = [(k, C.c_float) for k in (
        "total_ms", "attn_inputs_ms", "qkv_ms", "kv_setup_ms", "kv_scan_ms", "attn_output_ms",
        "ffn_inputs_ms", "router_ms", "gate_up_ms", "down_ms", "combine_ms", "ffn_tail_ms", "head_ms",
    )]


def profile(decoder, measure, tokens, prefix, width, steps):
    groups = [tokens[i:i + width] for i in range(prefix, prefix + steps * width, width)]
    decoder.reset()
    decoder.prefill(tokens[:prefix])
    golden = []
    start = perf_counter()
    for index, chunk in enumerate(groups):
        read = width == 1 or index == len(groups) - 1
        golden.append(decoder.prefill_block(chunk, logits=read))
    clean_ms = (perf_counter() - start) * 1000 / len(groups)
    decoder.reset()
    decoder.prefill(tokens[:prefix])
    rows, checked = [], 0
    for chunk, expected in zip(groups, golden):
        stats = Times()
        packet = (I * width)(*chunk)
        pointer = decoder.logits if expected is not None else None
        check(measure(decoder.handle, packet, width, pointer, C.byref(stats)), "profiling Inkling phases")
        decoder.position += width
        if pointer:
            actual = decoder.device.read(decoder.logits, (VOCAB,))
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            checked += 1
        row = {key: float(getattr(stats, key)) for key, _ in Times._fields_}
        row["other_ms"] = row["total_ms"] - sum(value for key, value in row.items() if key != "total_ms")
        rows.append(row)
    return {
        "prefix": prefix, "width": width, "steps": steps, "bit_identical_rows": checked,
        "clean_ms_per_group": clean_ms, "clean_ms_per_position": clean_ms / width,
        "instrumented_median_ms_per_group": {name: median(row[name] for row in rows) for name in rows[0]},
        "samples_ms": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--prefixes", nargs="+", type=int, default=[16, 1024])
    parser.add_argument("--widths", nargs="+", type=int, choices=(1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048), default=[1, 4])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--matrix", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if min(args.steps, *args.prefixes) < 1:
        parser.error("prefix and steps must be positive")
    unit = tokenize_or_fallback(
        args.model,
        "def stable_topological_sort(graph):\n    queue = []",
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
    )
    count = max(args.prefixes) + max(args.widths) * args.steps
    ids = (unit * ((count + len(unit) - 1) // len(unit)))[:count]
    with Decoder(args.model, max(2048, count)) as decoder:
        decoder.use_prefill_matrix(args.matrix)
        dll = C.CDLL(str(ROOT / "build" / "inkling_decode.dll"))
        measure = bind(dll, "inkling_session_profile_phases", [P, C.POINTER(I), I, P, C.POINTER(Times)])
        records = []
        for prefix in args.prefixes:
            for width in args.widths:
                row = profile(decoder, measure, ids, prefix, width, args.steps)
                row["matrix"] = args.matrix
                records.append(row)
                print(json.dumps({key: value for key, value in row.items() if key != "samples_ms"}), flush=True)
    if args.out:
        args.out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

