"""Measure the time ranges of the native Inkling token pipeline with HIP events."""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from run_inkling import DEFAULT_MODEL, ROOT, VOCAB, P, I, Decoder, tokenize_or_fallback, bind, check


class Times(C.Structure):
    _fields_ = [(key, C.c_float) for key in
                ("total_ms", "attention_ms", "ffn_input_ms", "moe_ms", "ffn_tail_ms", "head_ms")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--prefix", type=int, default=16)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if min(args.prefix, args.steps) < 1:
        parser.error("prefix and steps must be positive")
    unit = tokenize_or_fallback(
        args.model,
        "def stable_topological_sort(graph):",
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
    )
    count = args.prefix + args.steps
    ids = (unit * ((count + len(unit) - 1) // len(unit)))[:count]
    with Decoder(args.model, max(2048, count)) as decoder:
        lib = C.CDLL(str(ROOT / "build" / "inkling_decode.dll"))
        measure = bind(lib, "inkling_session_profile_step", [P, I, P, C.POINTER(Times)])
        decoder.prefill(ids[:args.prefix], 1)
        golden = []
        starting = perf_counter()
        for token in ids[args.prefix:]:
            golden.append(decoder.step(token)[0])
        clean_ms = (perf_counter() - starting) * 1000 / args.steps
        decoder.reset()
        decoder.prefill(ids[:args.prefix], 1)
        rows = []
        for token, expected in zip(ids[args.prefix:], golden):
            times = Times()
            check(measure(decoder.handle, token, decoder.logits, C.byref(times)), "profiling one Inkling token")
            decoder.position += 1
            actual = decoder.device.read(decoder.logits, (VOCAB,))
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            row = {key: float(getattr(times, key)) for key, _ in Times._fields_}
            row["remaining_ms"] = row["total_ms"] - sum(value for key, value in row.items() if key != "total_ms")
            rows.append(row)
    print(json.dumps({"prefix": args.prefix, "steps": args.steps, "clean_wall_ms_per_token": clean_ms,
                      "median_ms": {key: median(row[key] for row in rows) for key in rows[0]},
                      "samples_ms": rows, "bit_identical_rows": len(rows)}, indent=2), flush=True)


if __name__ == "__main__":
    main()

