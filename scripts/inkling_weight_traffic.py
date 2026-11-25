"""Estimate Inkling weight traffic for independent and ideal batched verification."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys

from run_inkling import DEFAULT_MODEL, GGUF_SOURCE, VOCAB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="*", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--gguf-source", type=Path, default=GGUF_SOURCE)
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if args.gguf_source is not None and args.gguf_source.is_dir():
        sys.path.insert(0, str(args.gguf_source))
    from gguf import GGUFReader

    model = GGUFReader(args.model, mode="r")
    fields = model.fields
    if fields["general.architecture"].contents() != "inkling2_loop":
        raise ValueError("expected Inkling 2 Mini")
    start, end, passes = (fields[f"inkling2_loop.loop.{key}"].contents()
                          for key in ("start", "end", "count"))
    physical = fields["inkling2_loop.block_count"].contents()
    experts = fields["inkling2_loop.expert_count"].contents()
    active = fields["inkling2_loop.expert_used_count"].contents()
    padded = fields["inkling2_loop.vocab_size"].contents()
    trunk = [0] * physical
    controllers = [0] * physical
    banks = [0] * physical
    total = {tensor.name: tensor.n_bytes for tensor in model.tensors}
    for name, size in total.items():
        if not name.startswith("blk."):
            continue
        _, index, kind = name.split(".", 2)
        layer = int(index)
        if kind.endswith("_exps.weight"):
            banks[layer] += size
        elif kind.startswith("loop_"):
            controllers[layer] += size
        else:
            trunk[layer] += size

    slots = [*range(physical), *(list(range(start, end)) * (passes - 1))]
    by_slot = [banks[layer] // experts for layer in slots]
    breakdown = {
        "attention_router_norm_convs": sum(trunk[layer] for layer in slots),
        "routed_experts": sum(by_slot) * active,
        "loop_controllers": sum(controllers[layer] for layer in slots[physical:]),
        "lm_head": total["output.weight"] // padded * VOCAB,
        "embedding_row": total["token_embd.weight"] // padded,
    }
    budget = sum(breakdown.values())
    fixed = budget - breakdown["routed_experts"]
    output = {"bytes_per_category": breakdown, "nominal_weight_bytes_per_token": budget,
              "no_reuse_gb_s_at_200_tok_s": budget * 200 / 1e9,
              "time_ms_at_800_gb_s_no_reuse": budget / 800e9 * 1e3,
              "excludes": "cache hits, rereads, KV traffic, activations, dispatch and compute",
              "ideal_batched_reuse": {}}
    for path in args.traces:
        rows = [json.loads(line)["routes"] for line in path.read_text(encoding="utf-8-sig").splitlines()]
        if len(rows) < 8 or any(len(row) != len(slots) or any(len(ids) != active for ids in row) for row in rows):
            raise ValueError(f"unexpected route trace dimensions in {path}")
        variants = {}
        for width in (1, 2, 4, 6, 8):
            windows = [rows[i:i + width] for i in range(len(rows) - width + 1)]
            selected = [sum(size * len({e for token in group for e in token[slot]})
                            for slot, size in enumerate(by_slot)) for group in windows]
            per_position = (fixed + mean(selected)) / width
            variants[str(width)] = {
                "windows": len(windows),
                "mean_expert_bytes_per_block": mean(selected),
                "ideal_logical_weight_bytes_per_position": per_position,
                "share_of_baseline": per_position / budget,
            }
        output["ideal_batched_reuse"][path.name] = variants
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

