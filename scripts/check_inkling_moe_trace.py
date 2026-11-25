"""Check HIP Inkling MoE against activations, route IDs and output from llama.cpp."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from bench_inkling_experts import Hip, INTERMEDIATE, ROUTES, WIDTH, routed_reference

SLOTS = (6, 20, 24, 36)
PHYSICAL = {6: 6, 20: 20, 24: 6, 36: 6}


def verify_slot(hip, tensors, dequantize, slot, observed, routes):
    layer = PHYSICAL[slot]
    prefix = f"blk.{layer}."
    gate = tensors[prefix + "ffn_gate_up_exps.weight"]
    down = tensors[prefix + "ffn_down_exps.weight"]
    router = tensors[prefix + "ffn_gate_inp.weight"].data
    bias = tensors[prefix + "exp_probs_b.bias"].data
    weights = [hip.upload(value) for value in (gate.data, down.data, router, bias)]
    gate_ptr, down_ptr, router_ptr, bias_ptr = weights
    logits, groups, hidden, contributions, coefficients, output = [
        hip.allocate(4 * count * 4) for count in
        (128, ROUTES * 6, ROUTES * INTERMEDIATE, ROUTES * WIDTH, ROUTES, WIDTH)
    ]
    cpu = routed_reference(dequantize, gate, down, np.ascontiguousarray(observed[:, 0]), router, bias)
    for tokens in (1, 2, 3, 4):
        max_cpu_abs = 0.0
        max_vulkan_abs = 0.0
        sum_error_squared = 0.0
        sum_reference_squared = 0.0
        matching = 0
        tested = 0
        for start in range(0, len(observed) - tokens + 1, tokens):
            block = observed[start:start + tokens]
            inputs = np.ascontiguousarray(block[:, 0])
            vulkan = block[:, 1]
            expected_routes = routes[start:start + tokens]
            input_ptr = hip.upload(inputs)
            error_code = hip.moe(int(gate.tensor_type), tokens, gate_ptr, down_ptr, input_ptr,
                                 router_ptr, bias_ptr, logits, groups, hidden, contributions,
                                 coefficients, output, hip.stream)
            if error_code:
                raise RuntimeError(f"inkling_moe_forward returned HIP error {error_code}")
            actual = hip.read(output, (tokens, WIDTH))
            routes_on_device = hip.read(groups, (tokens * ROUTES, 6)).view(np.int32)
            recovered = np.full((tokens, ROUTES), -1, dtype=np.int32)
            for entry in routes_on_device:
                expert, size = entry[:2]
                if expert >= 0:
                    for job in entry[2:2 + size]:
                        token, rank = divmod(job, ROUTES)
                        recovered[token, rank] = expert
            matching += int(np.sum(np.all(np.sort(recovered, axis=1) == np.sort(expected_routes, axis=1), axis=1)))
            tested += tokens

            expected = cpu[start:start + tokens]
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=4e-4)
            max_cpu_abs = max(max_cpu_abs, float(np.max(np.abs(actual - expected))))
            delta = actual - vulkan
            max_vulkan_abs = max(max_vulkan_abs, float(np.max(np.abs(delta))))
            sum_error_squared += float(np.sum(delta.astype(np.float64) ** 2))
            sum_reference_squared += float(np.sum(vulkan.astype(np.float64) ** 2))

        print(json.dumps({
            "slot": slot, "physical_layer": layer, "quant": gate.tensor_type.name,
            "batch": tokens, "positions": tested, "identical_top8_sets": matching,
            "max_abs_vs_cpu": max_cpu_abs, "max_abs_vs_vulkan": max_vulkan_abs,
            "relative_l2_vs_vulkan": float(np.sqrt(sum_error_squared / sum_reference_squared)),
        }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("activations", type=Path)
    parser.add_argument("--gguf-source", type=Path,
                        default=Path(os.environ["INKLING_GGUF_SOURCE"]) if os.environ.get("INKLING_GGUF_SOURCE") else None)
    parser.add_argument("--hip-bin", type=Path,
                        default=Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\6.2").rstrip("\\/")) / "bin")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.routes.read_text(encoding="utf-8").splitlines()]
    if len(rows) < 4:
        parser.error("need at least four traced tokens")
    routes = np.asarray([row["routes"] for row in rows], dtype=np.int32)
    values = np.fromfile(args.activations, dtype="<f4").reshape(len(rows), len(SLOTS), 2, WIDTH)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite reference activations")

    if args.gguf_source and args.gguf_source.is_dir():
        sys.path.insert(0, str(args.gguf_source))
    from gguf import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(args.model, mode="r")
    if reader.fields["general.architecture"].contents() != "inkling2_loop":
        raise ValueError("expected an inkling2_loop GGUF")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    for index, slot in enumerate(SLOTS):
        hip = Hip(args.hip_bin.resolve())
        try:
            verify_slot(hip, tensors, dequantize, slot, values[:, index], routes[:, slot])
        finally:
            hip.close()


if __name__ == "__main__":
    main()

