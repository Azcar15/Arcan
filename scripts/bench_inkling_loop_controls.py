"""Validate the Inkling 2 Mini loop controllers and time both schedules on HIP."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys

import numpy as np

from bench_inkling_experts import Hip, I, INTERMEDIATE, P, ROOT, ROUTES, routed_reference

WIDTH, RANK, STREAMS = 2304, 64, 4
LABELS = ("q", "k", "v", "ffn")
CONTROL_EPS = 1e-6


def rms(array, eps=CONTROL_EPS):
    return array / np.sqrt(np.mean(array * array, axis=-1, keepdims=True) + np.float32(eps))


def reference(bank, inputs, query, down, gain, forget, gamma, eps):
    normalized = rms(bank)
    scores = np.einsum("twj,sj->stw", normalized, query) / np.float32(np.sqrt(WIDTH))
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    message = np.einsum("stw,twj->stj", probs, normalized)
    joined = np.concatenate((rms(inputs), rms(message)), axis=-1)
    rank_state = joined @ down.transpose(0, 2, 1)
    retain = np.tanh(rank_state @ forget.transpose(0, 2, 1))
    amplify = np.tanh(rank_state @ gain.transpose(0, 2, 1))
    mixed = inputs - retain * inputs + amplify * message
    return message, rms(mixed, eps) * gamma[:, None, :]


def weights(tensors, physical):
    def tensor(name, shape):
        item = tensors[f"blk.{physical}.{name}.weight"]
        if int(item.tensor_type) != 0 or item.data.shape != shape:
            raise ValueError(f"unexpected {item.name} layout {item.data.shape}, type {item.tensor_type}")
        return item.data

    qkv = [f"attn_{stream}_inp_norm" for stream in LABELS[:3]]
    if f"blk.{physical}.attn_norm.weight" in tensors:
        qkv = ["attn_norm"] * 3
    return {
        "query": tensor("loop_msg_query", (STREAMS, WIDTH)),
        "down": np.stack([tensor(f"loop_{stream}_ctrl_down", (RANK, WIDTH * 2)) for stream in LABELS]),
        "gain": np.stack([tensor(f"loop_{stream}_ctrl_gain", (WIDTH, RANK)) for stream in LABELS]),
        "forget": np.stack([tensor(f"loop_{stream}_ctrl_forget", (WIDTH, RANK)) for stream in LABELS]),
        "gamma": np.stack([tensor(name, (WIDTH,)) for name in qkv + ["ffn_norm"]]),
    }


def offset(ptr, floats):
    return P(ptr.value + floats * C.sizeof(C.c_float))


class LoopBench:
    def __init__(self, hip, tensors, eps, tokens):
        self.hip, self.eps, self.tokens = hip, eps, tokens
        self.first_layer = 6
        self.layers = tuple(range(self.first_layer, 18))
        self.model = {layer: weights(tensors, layer) for layer in self.layers}
        self.weights = {name: hip.upload(np.stack([self.model[layer][name] for layer in self.layers]))
                        for name in self.model[self.first_layer]}
        self.engine = C.CDLL(str(ROOT / "build" / "inkling_loop_controls.dll"))
        self.normalize = self.engine.inkling_loop_normalize_bank
        self.normalize.argtypes = [I] + [P] * 3
        self.prepare = self.engine.inkling_loop_prepare
        self.prepare.argtypes = [I, I] + [P] * 7
        self.step = self.engine.inkling_loop_apply
        self.step.argtypes = [I, I, C.c_float] + [P] * 12
        self.bank_rows = hip.allocate(tokens * 2 * WIDTH * 4)
        self.rows_per_layer = STREAMS * tokens
        rows = self.rows_per_layer * len(self.layers)
        self.message = hip.allocate(rows * WIDTH * 4)
        self.scale = hip.allocate(rows * 4)
        self.partial = hip.allocate(rows * RANK * 4)
        self.projected = hip.allocate(self.rows_per_layer * RANK * 4)
        self.merged = hip.allocate(self.rows_per_layer * WIDTH * 4)
        self.output = hip.allocate(rows * WIDTH * 4)

    def checked(self, fn, *args):
        error = fn(*args, self.hip.stream)
        if error:
            raise RuntimeError(f"{fn.__name__} returned HIP error {error}")

    def begin(self, bank, precalculate):
        self.checked(self.normalize, self.tokens, bank, self.bank_rows)
        self.checked(self.prepare, self.tokens, len(self.layers), self.bank_rows, self.weights["query"],
                     self.weights["down"], self.message, self.scale, self.partial if precalculate else None)

    def apply(self, incoming, precalculate):
        for index in range(len(self.layers)):
            rows = index * self.rows_per_layer
            model_rows = index * STREAMS
            feed = offset(incoming, rows * WIDTH)
            message = offset(self.message, rows * WIDTH)
            scale = offset(self.scale, rows)
            partial = offset(self.partial, rows * RANK) if precalculate else None
            down = offset(self.weights["down"], model_rows * RANK * 2 * WIDTH)
            gain = offset(self.weights["gain"], model_rows * WIDTH * RANK)
            forget = offset(self.weights["forget"], model_rows * WIDTH * RANK)
            gamma = offset(self.weights["gamma"], model_rows * WIDTH)
            output = offset(self.output, rows * WIDTH)
            for stage in (0, 1):
                self.checked(self.step, self.tokens, stage, self.eps, feed, message, scale, partial,
                             down, gain, forget, gamma, self.projected, self.merged, output)

    def replay(self, bank, incoming, precalculate):
        self.begin(bank, precalculate)
        self.apply(incoming, precalculate)

    def check_moe(self, tensors, dequantize, bank, incoming):
        hip, tokens = self.hip, self.tokens
        layer = self.first_layer
        bank_gpu, incoming_gpu = hip.upload(bank), hip.upload(incoming)
        self.replay(bank_gpu, incoming_gpu, True)
        ffn = offset(self.output, 3 * tokens * WIDTH)
        prefix = f"blk.{layer}."
        gate = tensors[prefix + "ffn_gate_up_exps.weight"]
        down = tensors[prefix + "ffn_down_exps.weight"]
        router = tensors[prefix + "ffn_gate_inp.weight"].data
        bias = tensors[prefix + "exp_probs_b.bias"].data
        output = hip.allocate(tokens * WIDTH * 4)
        scratch = [hip.allocate(tokens * floats * 4) for floats in
                   (128, ROUTES * 6, ROUTES * INTERMEDIATE, ROUTES * WIDTH, ROUTES)]
        self.checked(hip.moe, int(gate.tensor_type), tokens, hip.upload(gate.data), hip.upload(down.data),
                     ffn, hip.upload(router), hip.upload(bias), *scratch, output)
        actual = hip.read(output, (tokens, WIDTH))
        _, controlled = reference(bank, incoming[0], **self.model[layer], eps=self.eps)
        expected = routed_reference(dequantize, gate, down, controlled[3], router, bias)
        np.testing.assert_allclose(actual, expected, atol=4e-5, rtol=3e-4)
        print(json.dumps({"test": "controller_to_moe", "layer": layer, "tokens": tokens,
                          "cpu_max_abs_error": float(np.max(np.abs(actual - expected)))}), flush=True)

    def validate(self, bank, incoming):
        bank_gpu, incoming_gpu = self.hip.upload(bank), self.hip.upload(incoming)
        expected = [reference(bank, x, **self.model[layer], eps=self.eps)
                    for layer, x in zip(self.layers, incoming)]
        wanted_messages = np.stack([pair[0] for pair in expected])
        wanted_output = np.stack([pair[1] for pair in expected])
        outputs = []
        for precalculate in (False, True):
            self.replay(bank_gpu, incoming_gpu, precalculate)
            messages = self.hip.read(self.message, incoming.shape)
            output = self.hip.read(self.output, incoming.shape)
            np.testing.assert_allclose(messages, wanted_messages, atol=4e-6, rtol=2e-5)
            np.testing.assert_allclose(output, wanted_output, atol=4e-5, rtol=3e-4)
            outputs.append(output)
        np.testing.assert_array_equal(*outputs)
        return {
            "message_max_abs": float(np.max(np.abs(messages - wanted_messages))),
            "output_max_abs": max(float(np.max(np.abs(output - wanted_output))) for output in outputs),
            "schedule_max_abs": float(np.max(np.abs(outputs[1] - outputs[0]))),
            "schedule_bit_identical": bool(np.array_equal(*outputs)),
        }


class GraphTimings:
    def __init__(self, hip):
        self.hip = hip
        self.graphs = []
        for name, args in {
            "hipStreamBeginCapture": [P, I],
            "hipStreamEndCapture": [P, C.POINTER(P)],
            "hipGraphInstantiate": [C.POINTER(P), P, C.POINTER(P), P, C.c_size_t],
            "hipGraphDestroy": [P],
            "hipGraphExecDestroy": [P],
            "hipGraphLaunch": [P, P],
        }.items():
            getattr(hip.runtime, name).argtypes = args

    def capture(self, submit):
        graph, executable = P(), P()
        self.hip.call("hipStreamBeginCapture", self.hip.stream, 0)
        try:
            submit()
        finally:
            self.hip.call("hipStreamEndCapture", self.hip.stream, C.byref(graph))
        try:
            self.hip.call("hipGraphInstantiate", C.byref(executable), graph, None, None, 0)
        finally:
            self.hip.call("hipGraphDestroy", graph)
        self.graphs.append(executable)
        return executable

    def measure(self, graph, repeats):
        hip = self.hip
        hip.call("hipEventRecord", hip.start, hip.stream)
        for _ in range(repeats):
            hip.call("hipGraphLaunch", graph, hip.stream)
        hip.call("hipEventRecord", hip.stop, hip.stream)
        hip.call("hipEventSynchronize", hip.stop)
        time_ms = C.c_float()
        hip.call("hipEventElapsedTime", C.byref(time_ms), hip.start, hip.stop)
        return time_ms.value * 1000 / repeats

    def close(self):
        for graph in self.graphs:
            self.hip.call("hipGraphExecDestroy", graph)


def test_batch(tensors, eps, hip_bin, tokens, samples, dequantize):
    hip = Hip(hip_bin)
    timing = GraphTimings(hip)
    try:
        bench = LoopBench(hip, tensors, eps, tokens)
        rng = np.random.default_rng(931 + tokens)
        shape = (len(bench.layers), STREAMS, tokens, WIDTH)
        bank = rng.standard_normal((tokens, 2, WIDTH), dtype=np.float32)
        incoming = rng.standard_normal(shape, dtype=np.float32)
        for variant in ("normal", "zero", "opposite", "unequal_scale"):
            b, x = bank.copy(), incoming.copy()
            if variant == "zero":
                b.fill(0)
                x.fill(0)
            elif variant == "opposite":
                b[:, 1] = -b[:, 0]
            elif variant == "unequal_scale":
                b[:, 0] *= np.float32(1e-4)
                b[:, 1] *= np.float32(1e2)
                x[:, 3] *= np.float32(1e-4)
            result = bench.validate(b, x)
            print(json.dumps({"test": "correctness", "tokens": tokens, "case": variant, **result}), flush=True)

        if dequantize:
            bench.check_moe(tensors, dequantize, bank, incoming)

        bank_gpu, incoming_gpu = hip.upload(bank), hip.upload(incoming)
        for scope in ("whole_pass", "apply"):
            graphs = {}
            for mode in (False, True):
                if scope == "whole_pass":
                    graphs[mode] = timing.capture(lambda: bench.replay(bank_gpu, incoming_gpu, mode))
                else:
                    graphs[mode] = timing.capture(lambda: bench.apply(incoming_gpu, mode))
            bench.begin(bank_gpu, True)
            timings = {False: [], True: []}
            for graph in graphs.values():
                timing.measure(graph, 5)
            for index in range(samples):
                for mode in (False, True) if index % 2 == 0 else (True, False):
                    timings[mode].append(timing.measure(graphs[mode], 50))
            print(json.dumps({"test": "timing", "scope": scope, "tokens": tokens, "layers": len(bench.layers),
                              "direct_median_us": float(np.median(timings[False])),
                              "precalculate_median_us": float(np.median(timings[True])),
                              "direct_samples_us": timings[False], "precalculate_samples_us": timings[True]}),
                  flush=True)
    finally:
        timing.close()
        hip.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gguf-source", type=Path,
                        default=Path(os.environ["INKLING_GGUF_SOURCE"]) if os.environ.get("INKLING_GGUF_SOURCE") else None)
    parser.add_argument("--hip-bin", type=Path,
                        default=Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\6.2").rstrip("\\/")) / "bin")
    parser.add_argument("--tokens", nargs="+", type=int, choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--with-moe", action="store_true", help="Also validate the HIP controller feeding the HIP MoE")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.gguf_source and args.gguf_source.is_dir():
        sys.path.insert(0, str(args.gguf_source))
    from gguf import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(args.model, mode="r")
    if reader.fields["general.architecture"].contents() != "inkling2_loop":
        raise ValueError("expected an inkling2_loop GGUF")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    eps = float(reader.fields["inkling2_loop.attention.layer_norm_rms_epsilon"].contents())
    for tokens in args.tokens:
        test_batch(tensors, eps, args.hip_bin.resolve(), tokens, args.samples, dequantize if args.with_moe else None)


if __name__ == "__main__":
    main()

