"""Verify and time the standalone Inkling expert kernels with GGUF weights."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WIDTH, INTERMEDIATE, ROUTES = 2304, 1152, 8
P, I = C.c_void_p, C.c_int


class Hip:
    def __init__(self, hip_bin):
        self.search = os.add_dll_directory(str(hip_bin))
        self.runtime = C.CDLL(str(hip_bin / "amdhip64_6.dll"))
        self.engine = C.CDLL(str(ROOT / "build" / "inkling_experts.dll"))
        self.forward = self.engine.inkling_experts_forward
        self.forward.argtypes = [I, I, P, P, P, P, I, I, P, P, P, P, P]
        self.moe = self.engine.inkling_moe_forward
        self.moe.argtypes = [I, I] + [P] * 12
        self.buffers = []
        for name, args in {
            "hipMalloc": [C.POINTER(P), C.c_size_t],
            "hipFree": [P],
            "hipMemcpy": [P, P, C.c_size_t, I],
            "hipStreamCreate": [C.POINTER(P)],
            "hipStreamDestroy": [P],
            "hipStreamSynchronize": [P],
            "hipEventCreate": [C.POINTER(P)],
            "hipEventDestroy": [P],
            "hipEventRecord": [P, P],
            "hipEventSynchronize": [P],
            "hipEventElapsedTime": [C.POINTER(C.c_float), P, P],
        }.items():
            getattr(self.runtime, name).argtypes = args
        self.stream, self.start, self.stop = P(), P(), P()
        self.call("hipStreamCreate", C.byref(self.stream))
        self.call("hipEventCreate", C.byref(self.start))
        self.call("hipEventCreate", C.byref(self.stop))

    def call(self, name, *args):
        code = getattr(self.runtime, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with HIP error {code}")

    def allocate(self, size):
        ptr = P()
        self.call("hipMalloc", C.byref(ptr), size)
        self.buffers.append(ptr)
        return ptr

    def upload(self, value):
        value = np.ascontiguousarray(value)
        ptr = self.allocate(value.nbytes)
        self.call("hipMemcpy", ptr, value.ctypes.data, value.nbytes, 1)
        return ptr

    def read(self, ptr, shape):
        result = np.empty(shape, np.float32)
        self.call("hipStreamSynchronize", self.stream)
        self.call("hipMemcpy", result.ctypes.data, ptr, result.nbytes, 2)
        return result

    def run(self, args):
        code = self.forward(*args, self.stream)
        if code:
            raise RuntimeError(f"inkling_experts_forward failed with HIP error {code}")

    def measure(self, calls):
        self.call("hipEventRecord", self.start, self.stream)
        for call in calls:
            self.run(call)
        self.call("hipEventRecord", self.stop, self.stream)
        self.call("hipEventSynchronize", self.stop)
        elapsed = C.c_float()
        self.call("hipEventElapsedTime", C.byref(elapsed), self.start, self.stop)
        return elapsed.value * 1000 / len(calls)

    def close(self):
        self.call("hipStreamSynchronize", self.stream)
        for ptr in reversed(self.buffers):
            self.call("hipFree", ptr)
        self.call("hipEventDestroy", self.start)
        self.call("hipEventDestroy", self.stop)
        self.call("hipStreamDestroy", self.stream)
        self.search.close()


def pack_groups(experts, capacity):
    by_expert = {}
    for job, expert in enumerate(experts.ravel()):
        by_expert.setdefault(int(expert), []).append(job)
    records = []
    for expert, jobs in by_expert.items():
        for offset in range(0, len(jobs), capacity):
            chunk = jobs[offset:offset + capacity]
            records.append([expert, len(chunk), *chunk, *([-1] * (4 - len(chunk)))])
    return np.asarray(records, dtype=np.int32)


def routes_for(rng, tokens, shared):
    common = rng.choice(128, size=shared, replace=False)
    remaining = np.setdiff1d(np.arange(128), common)
    private = rng.choice(remaining, size=(tokens, ROUTES - shared), replace=False)
    experts = np.concatenate([np.broadcast_to(common, (tokens, shared)), private], axis=1)
    for row in experts:
        rng.shuffle(row)
    return experts


def reference(dequantize, gate, down, inputs, experts, coefficients):
    output = np.zeros((len(inputs), WIDTH), dtype=np.float32)
    for expert in np.unique(experts):
        rows, slots = np.nonzero(experts == expert)
        gmat = dequantize(gate.data[expert], gate.tensor_type)
        dmat = dequantize(down.data[expert], down.tensor_type)
        g, up = np.split(inputs[rows] @ gmat.T, 2, axis=1)
        hidden = (4 * np.tanh(g / 4) / (1 + np.exp(-g))) * (25 * np.tanh(up / 25))
        output[rows] += coefficients[rows, slots, None] * (hidden @ dmat.T)
    return output


def routed_reference(dequantize, gate, down, inputs, router, bias):
    probabilities = 1 / (1 + np.exp(-(inputs @ router.T)))
    decision = np.argsort(-(probabilities + bias), axis=1, kind="stable")[:, :ROUTES]
    weights = np.take_along_axis(probabilities, decision, axis=1)
    weights *= 8 / (weights.sum(axis=1, keepdims=True) + np.float32(1e-20))
    return reference(dequantize, gate, down, inputs, decision, weights)


def check_layer(tensors, dequantize, hip_bin, layer, trace):
    gate = tensors[f"blk.{layer}.ffn_gate_up_exps.weight"]
    down = tensors[f"blk.{layer}.ffn_down_exps.weight"]
    quant = int(gate.tensor_type)
    if quant not in (8, 20) or quant != int(down.tensor_type):
        raise ValueError(f"unsupported expert bank quantization at layer {layer}")
    if tuple(gate.shape) != (WIDTH, 2 * INTERMEDIATE, 128) or tuple(down.shape) != (INTERMEDIATE, WIDTH, 128):
        raise ValueError(f"unexpected expert bank shape at layer {layer}")

    rng = np.random.default_rng(239 + layer)
    inputs = rng.normal(0, 0.7, (4, WIDTH)).astype(np.float32)
    coefficients = rng.uniform(0.5, 1.5, (4, ROUTES)).astype(np.float32)
    coefficients *= 8 / coefficients.sum(axis=1, keepdims=True)
    hip = Hip(hip_bin)
    try:
        gate_ptr = hip.upload(gate.data)
        down_ptr = hip.upload(down.data)
        input_ptr = hip.upload(inputs)
        coeff_ptr = hip.upload(coefficients)
        activation = hip.allocate(4 * ROUTES * INTERMEDIATE * 4)
        contributions = hip.allocate(4 * ROUTES * WIDTH * 4)
        output = hip.allocate(4 * WIDTH * 4)

        def invocation(experts, capacity):
            groups = pack_groups(experts, capacity)
            return (quant, capacity, gate_ptr, down_ptr, input_ptr, hip.upload(groups), len(groups),
                    len(experts), activation, contributions, coeff_ptr, output)

        experts = routes_for(rng, 4, 7)
        expected = reference(dequantize, gate, down, inputs, experts, coefficients)
        hip.run(invocation(experts, 1))
        separate = hip.read(output, (4, WIDTH))
        hip.run(invocation(experts, 4))
        grouped = hip.read(output, (4, WIDTH))
        np.testing.assert_allclose(grouped, expected, rtol=3e-4, atol=4e-4)
        np.testing.assert_array_equal(separate, grouped)
        print(json.dumps({"layer": layer, "quant": gate.tensor_type.name, "grouped_bit_equal": True,
                          "cpu_max_abs_error": float(np.max(np.abs(grouped - expected)))}), flush=True)

        router = tensors[f"blk.{layer}.ffn_gate_inp.weight"].data
        bias = tensors[f"blk.{layer}.exp_probs_b.bias"].data
        router_ptr, bias_ptr = hip.upload(router), hip.upload(bias)
        device_logits = hip.allocate(4 * 128 * 4)
        device_groups = hip.allocate(4 * ROUTES * 6 * 4)
        device_coefficients = hip.allocate(4 * ROUTES * 4)
        max_router_error = 0.0
        expected = routed_reference(dequantize, gate, down, inputs, router, bias)
        for tokens in (1, 2, 3, 4):
            if hip.moe(quant, tokens, gate_ptr, down_ptr, input_ptr, router_ptr, bias_ptr,
                       device_logits, device_groups, activation, contributions, device_coefficients,
                       output, hip.stream):
                raise RuntimeError("device MoE failed")
            actual = hip.read(output, (tokens, WIDTH))
            np.testing.assert_allclose(actual, expected[:tokens], rtol=3e-4, atol=4e-4)
            max_router_error = max(max_router_error, float(np.max(np.abs(actual - expected[:tokens]))))
        print(json.dumps({"layer": layer, "device_router_validated": [1, 2, 3, 4],
                          "cpu_max_abs_error": max_router_error}), flush=True)

        cases = []
        for tokens, shared in ((1, 0), (2, 4), (3, 4), (4, 0), (4, 4), (4, 8)):
            cases.append((f"synthetic_overlap_{shared}", [routes_for(rng, tokens, shared) for _ in range(24)]))
        if trace:
            for tokens in (2, 4):
                cases.append(("observed_routes", [np.asarray([row[layer] for row in trace[pos:pos + tokens]])
                                                   for pos in range(0, min(len(trace) - tokens + 1, 96), tokens)]))
        for label, assignments in cases:
            tokens = len(assignments[0])
            arms = {capacity: [invocation(r, capacity) for r in assignments] for capacity in (1, 4)}
            samples = {1: [], 4: []}
            for calls in arms.values():
                hip.measure(calls)
            for capacity in (1, 4, 4, 1, 4, 1, 1, 4):
                samples[capacity].append(hip.measure(arms[capacity]))
            print(json.dumps({"layer": layer, "tokens": tokens, "routes": label,
                              "median_groups": float(np.median([len(pack_groups(ids, 4)) for ids in assignments])),
                              "median_separate_us": round(float(np.median(samples[1])), 2),
                              "median_grouped_us": round(float(np.median(samples[4])), 2),
                              "samples_us": samples}), flush=True)
    finally:
        hip.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gguf-source", type=Path,
                        default=Path(os.environ["INKLING_GGUF_SOURCE"]) if os.environ.get("INKLING_GGUF_SOURCE") else None)
    parser.add_argument("--hip-bin", type=Path,
                        default=Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\6.2").rstrip("\\/")) / "bin")
    parser.add_argument("--layers", nargs="+", type=int, default=[6, 20])
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.gguf_source and args.gguf_source.is_dir():
        sys.path.insert(0, str(args.gguf_source))
    from gguf import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(args.model, mode="r")
    if reader.fields["general.architecture"].contents() != "inkling2_loop":
        raise ValueError("expected an inkling2_loop GGUF")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    trace = [json.loads(line)["routes"] for line in args.trace.read_text(encoding="utf-8").splitlines()] if args.trace else []
    if args.trace and len(trace) < 4:
        parser.error("expected at least four trace tokens")
    for layer in args.layers:
        check_layer(tensors, dequantize, args.hip_bin.resolve(), layer, trace)


if __name__ == "__main__":
    main()




