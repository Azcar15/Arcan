"""Compare all-GPU and CPU-assisted Inkling controllers from a GPU-resident bank."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from bench_inkling_experts import Hip, I, P
from bench_inkling_loop_controls import GraphTimings, LoopBench, RANK, STREAMS, WIDTH, rms


class Pinned:
    def __init__(self, hip, shape):
        self.hip = hip
        self.ptr = P()
        self.size = int(np.prod(shape))
        hip.call("hipHostMalloc", C.byref(self.ptr), self.size * 4, 0)
        array_type = C.c_float * self.size
        self.array = np.ctypeslib.as_array(array_type.from_address(self.ptr.value)).reshape(shape)

    def close(self):
        self.hip.call("hipHostFree", self.ptr)


def control_weights(bench):
    query = np.stack([bench.model[layer]["query"] for layer in bench.layers])
    down = np.stack([bench.model[layer]["down"][..., WIDTH:] for layer in bench.layers])
    return query.reshape(-1, WIDTH), down.reshape(-1, RANK, WIDTH)


def project_previous_pass(bank, query, down, target):
    normalized = rms(bank)
    scores = (query @ normalized.transpose(0, 2, 1)).transpose(1, 0, 2)
    scores /= np.float32(np.sqrt(WIDTH))
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    messages = np.einsum("stb,tbw->stw", probs, normalized)
    normalized_messages = rms(messages)
    np.matmul(normalized_messages, down.transpose(0, 2, 1), out=target)


def emit(**row):
    print(json.dumps(row), flush=True)


def run_case(tensors, eps, hip_bin, tokens, threads, samples, repeats):
    hip = Hip(hip_bin)
    graphs = GraphTimings(hip)
    pinned = []
    ready = P()
    runtime = hip.runtime
    for name, args in {
        "hipHostMalloc": [C.POINTER(P), C.c_size_t, C.c_uint],
        "hipHostFree": [P],
        "hipMemcpyAsync": [P, P, C.c_size_t, I, P],
        "hipEventCreateWithFlags": [C.POINTER(P), C.c_uint],
    }.items():
        getattr(runtime, name).argtypes = args
    try:
        rng = np.random.default_rng(621 + tokens)
        bench = LoopBench(hip, tensors, eps, tokens)
        bank = rng.standard_normal((tokens, 2, WIDTH), dtype=np.float32)
        shape = (len(bench.layers), STREAMS, tokens, WIDTH)
        incoming = rng.standard_normal(shape, dtype=np.float32)
        bank_dev, inputs_dev = hip.upload(bank), hip.upload(incoming)
        query, down = control_weights(bench)
        pinned.append(Pinned(hip, bank.shape))
        pinned.append(Pinned(hip, (len(query), tokens, RANK)))
        bank_host, partial_host = pinned
        hip.call("hipEventCreateWithFlags", C.byref(ready), 2)

        def launch(graph):
            hip.call("hipGraphLaunch", graph, hip.stream)

        def synchronize():
            hip.call("hipStreamSynchronize", hip.stream)

        def cpu_projection():
            project_previous_pass(bank_host.array, query, down, partial_host.array)

        gpu = graphs.capture(lambda: bench.replay(bank_dev, inputs_dev, True))
        messages_only = graphs.capture(lambda: bench.begin(bank_dev, False))
        apply = graphs.capture(lambda: bench.apply(inputs_dev, True))

        def gpu_step():
            launch(gpu)
            synchronize()

        def hybrid_step():
            start = perf_counter_ns()
            hip.call("hipMemcpyAsync", bank_host.ptr, bank_dev, bank_host.array.nbytes, 2, hip.stream)
            hip.call("hipEventRecord", ready, hip.stream)
            launch(messages_only)
            hip.call("hipEventSynchronize", ready)
            after_bank = perf_counter_ns()
            cpu_projection()
            after_cpu = perf_counter_ns()
            hip.call("hipMemcpyAsync", bench.partial, partial_host.ptr, partial_host.array.nbytes, 1, hip.stream)
            launch(apply)
            synchronize()
            end = perf_counter_ns()
            return np.array((end - start, after_bank - start, after_cpu - after_bank, end - after_cpu))

        gpu_step()
        reference_output = hip.read(bench.output, shape)
        wall_samples = []
        for count in threads:
            with threadpool_limits(limits=count, user_api="blas"):
                backend = threadpool_info()
                for _ in range(8):
                    hybrid_step()
                hybrid_output = hip.read(bench.output, shape)
                np.testing.assert_allclose(hybrid_output, reference_output, atol=4e-5, rtol=3e-4)
                max_error = float(np.max(np.abs(hybrid_output - reference_output)))
                times = {"gpu": [], "hybrid": [], "cpu_only": []}
                segments = []
                for sample in range(samples):
                    arms = ("gpu", "hybrid") if sample % 2 == 0 else ("hybrid", "gpu")
                    for which in arms:
                        if which == "hybrid":
                            values = np.asarray([hybrid_step() for _ in range(repeats)])
                            means = values.mean(axis=0) / 1000
                            times[which].append(float(means[0]))
                            segments.append(means[1:].tolist())
                        else:
                            start = perf_counter_ns()
                            for _ in range(repeats):
                                gpu_step()
                            times[which].append((perf_counter_ns() - start) / (1000 * repeats))
                    start = perf_counter_ns()
                    for _ in range(repeats):
                        cpu_projection()
                    times["cpu_only"].append((perf_counter_ns() - start) / (1000 * repeats))

                row = {
                    "tokens": tokens,
                    "blas_threads": count,
                    "blas": [f"{p['internal_api']} {p.get('version')}" for p in backend if p["user_api"] == "blas"],
                    "layers": len(bench.layers),
                    "controllers": len(query),
                    "bank_d2h_bytes": bank_host.array.nbytes,
                    "partial_h2d_bytes": partial_host.array.nbytes,
                    "max_abs_controller_error": max_error,
                    "wall_median_us": {key: float(np.median(values)) for key, values in times.items()},
                    "wall_samples_us": times,
                    "hybrid_segment_median_us": dict(zip(
                        ("bank_ready_and_message_submission", "cpu_projection", "upload_and_apply"),
                        np.median(segments, axis=0).tolist()
                    )),
                }
                emit(test="cpu_gpu", **row)
                wall_samples.append(row)

        best = min(wall_samples, key=lambda item: item["wall_median_us"]["hybrid"])
        emit(test="best_hybrid", tokens=tokens, blas_threads=best["blas_threads"],
             gpu_wall_us=best["wall_median_us"]["gpu"], hybrid_wall_us=best["wall_median_us"]["hybrid"],
             cpu_only_us=best["wall_median_us"]["cpu_only"])
    finally:
        hip.call("hipStreamSynchronize", hip.stream)
        if ready:
            hip.call("hipEventDestroy", ready)
        for buffer in reversed(pinned):
            buffer.close()
        graphs.close()
        hip.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gguf-source", type=Path,
                        default=Path(os.environ["INKLING_GGUF_SOURCE"]) if os.environ.get("INKLING_GGUF_SOURCE") else None)
    parser.add_argument("--hip-bin", type=Path,
                        default=Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\6.2").rstrip("\\/")) / "bin")
    parser.add_argument("--tokens", nargs="+", type=int, choices=range(1, 5), default=[1, 4])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if min(*args.threads, args.samples, args.repeats) < 1:
        parser.error("threads, samples and repeats must be positive")
    if args.gguf_source and args.gguf_source.is_dir():
        sys.path.insert(0, str(args.gguf_source))
    from gguf import GGUFReader

    reader = GGUFReader(args.model, mode="r")
    if reader.fields["general.architecture"].contents() != "inkling2_loop":
        raise ValueError("expected an inkling2_loop GGUF")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    eps = float(reader.fields["inkling2_loop.attention.layer_norm_rms_epsilon"].contents())
    for tokens in args.tokens:
        run_case(tensors, eps, args.hip_bin.resolve(), tokens, args.threads, args.samples, args.repeats)


if __name__ == "__main__":
    main()

