"""Run native and Vulkan Inkling in separate processes or compare their captures."""

import argparse
import subprocess
from tempfile import TemporaryDirectory
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from run_inkling import DEFAULT_MODEL, DEFAULT_REF, ROOT, VISITS, VOCAB, WIDTH, Decoder, Reference


def capture_reference(args, tokens, selected):
    with TemporaryDirectory(prefix="inkling-ref-") as temp:
        folder = Path(temp)
        ids, at, logits_file, trace_file = (folder / name for name in ("ids", "at", "logits", "trace"))
        np.asarray(tokens, dtype="<i4").tofile(ids)
        np.asarray(selected, dtype="<i4").tofile(at)
        command = [
            str(ROOT / "build" / "inkling-reference.exe"), str(args.runtime.resolve()), str(args.model.resolve()),
            str(args.context), str(ids), str(at), str(logits_file), str(trace_file) if args.trace else "-",
            str(args.warmup),
        ]
        completed = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
        elapsed = float(completed.stdout.strip())
        logits = np.fromfile(logits_file, dtype="<f4").reshape(len(selected), VOCAB)
        traces = (np.fromfile(trace_file, dtype="<f4").reshape(len(selected), VISITS, WIDTH)
                  if args.trace else np.empty(0, dtype=np.float32))
        return logits, traces, elapsed, None, None


def capture_native(args, tokens, selected):
    snapshots, traces = [], []
    wanted = set(selected)
    reset_equal = None
    rollback_equal = None
    with Decoder(args.model, args.context) as engine:
        engine.use_graph(args.hip_graph)
        start = perf_counter()
        for i, token in enumerate(tokens):
            if i == args.warmup:
                engine.device.call("hipStreamSynchronize", engine.device.stream)
                start = perf_counter()
            take = i in wanted
            logits, layers = engine.step(token, logits=take or args.all_heads, trace=take and args.trace)
            if take:
                if not np.isfinite(logits).all() or np.max(np.abs(logits)) > 30.00001:
                    raise FloatingPointError(f"invalid values returned at token position {i}")
                snapshots.append(logits)
                if args.trace:
                    traces.append(layers)
            if (i + 1) % 256 == 0:
                print(f"hip: {i + 1}/{len(tokens)} tokens", flush=True)
        engine.device.call("hipStreamSynchronize", engine.device.stream)
        elapsed = perf_counter() - start
        if args.check_reset:
            engine.reset()
            last = selected[0]
            for i, token in enumerate(tokens[:last + 1]):
                again, _ = engine.step(token, logits=i == last)
            np.testing.assert_array_equal(again, snapshots[0])
            reset_equal = True
        if args.rollback_at is not None:
            point = args.rollback_at
            if not 0 <= point <= len(tokens) - 5 or selected[-1] < point + 2:
                raise ValueError("rollback needs at least five tokens after the checkpoint and a later logit snapshot")
            engine.reset()
            for token in tokens[:point]:
                engine.step(token, logits=False)
            # Test rejecting all candidates, then keeping only a prefix.
            engine.begin_draft()
            for token in tokens[point:point + 4]:
                engine.step((token + 17) % VOCAB, logits=False)
            engine.settle_draft(0)
            engine.begin_draft()
            for index, token in enumerate(tokens[point:point + 4]):
                engine.step(token if index < 2 else (token + 31) % VOCAB, logits=False)
            engine.settle_draft(2)
            for i in range(point + 2, selected[-1] + 1):
                again, _ = engine.step(tokens[i], logits=i == selected[-1])
            np.testing.assert_array_equal(again, snapshots[-1])
            rollback_equal = True
    return np.stack(snapshots), np.asarray(traces), elapsed, reset_equal, rollback_equal


def capture(args):
    with Reference(args.model, args.runtime) as tokenizer:
        tokens = tokenizer.tokenize(args.prompt)
    if len(tokens) < 2:
        raise ValueError("comparison requires a prompt of at least two tokens")
    if args.positions is not None:
        tokens = (tokens * ((args.positions + len(tokens) - 1) // len(tokens)))[:args.positions]
    if not tokens or len(tokens) > args.context or not 0 <= args.warmup < len(tokens):
        raise ValueError("comparison token sequence or warmup is outside the context")
    selected = (sorted(set(args.at)) if args.at is not None else list(range(len(tokens))))
    if not selected or selected[0] < 0 or selected[-1] >= len(tokens):
        raise ValueError("snapshot indices must be inside the sequence")
    backend = capture_native if args.mode == "hip" else capture_reference
    logits, traces, elapsed, reset_equal, rollback_equal = backend(args, tokens, selected)
    result = {
        "backend": args.mode,
        "tokens": len(tokens),
        "timed_tokens": len(tokens) - args.warmup,
        "elapsed_s": elapsed,
        "tokens_per_s": (len(tokens) - args.warmup) / elapsed,
        "top_ids": [int(np.argmax(row)) for row in logits],
        "reset_equal": reset_equal,
        "rollback_equal": rollback_equal,
    }
    print(json.dumps(result), flush=True)
    np.savez(args.output, tokens=np.asarray(tokens, dtype=np.int32), selected=selected,
             logits=logits, traces=traces, result=json.dumps(result))



def compare(args):
    with np.load(args.hip) as hip, np.load(args.vulkan) as ref:
        np.testing.assert_array_equal(hip["tokens"], ref["tokens"])
        np.testing.assert_array_equal(hip["selected"], ref["selected"])
        actual, expected = hip["logits"].astype(np.float64), ref["logits"].astype(np.float64)
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("nonfinite logits")
        difference = actual - expected
        matched = actual.argmax(axis=1) == expected.argmax(axis=1)
        def log_probs(logits):
            shifted = logits - logits.max(axis=1, keepdims=True)
            return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        ref_logp, actual_logp = log_probs(expected), log_probs(actual)
        kl = (np.exp(ref_logp) * (ref_logp - actual_logp)).sum(axis=1)
        scores = {
            "hip": json.loads(str(hip["result"])),
            "vulkan": json.loads(str(ref["result"])),
            "compared_positions": hip["selected"].tolist(),
            "equal_top1": matched.tolist(),
            "logit_max_abs": float(np.max(np.abs(difference))),
            "logit_rms": float(np.sqrt(np.mean(difference ** 2))),
            "mean_kl": float(kl.mean()),
            "max_kl": float(kl.max()),
        }
        if hip["traces"].size and ref["traces"].size:
            delta = hip["traces"] - ref["traces"]
            norms = np.linalg.norm(ref["traces"], axis=-1)
            relative = np.linalg.norm(delta, axis=-1) / np.maximum(norms, 1e-12)
            chronological = [*range(18), *range(24, 48), *range(18, 24)]
            scores["worst_visit_relative_l2"] = float(relative.max())
            scores["first_position_visit_order_relative_l2"] = relative[0, chronological].tolist()
        print(json.dumps(scores, indent=2))
        if args.assert_parity:
            if not matched.all() or scores["mean_kl"] > args.max_mean_kl:
                raise AssertionError("native-text logit parity outside allowed tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for backend in ("hip", "vulkan"):
        command = commands.add_parser(backend)
        command.add_argument("output", type=Path)
        command.add_argument("--prompt", default="The capital of France is Paris. Warsaw is the capital of Poland.")
        command.add_argument("--context", type=int, default=2048)
        command.add_argument("--positions", type=int)
        command.add_argument("--at", type=int, nargs="+")
        command.add_argument("--trace", action="store_true")
        command.add_argument("--warmup", type=int, default=0)
        command.add_argument("--all-heads", action="store_true")
        command.add_argument("--hip-graph", action="store_true")
        command.add_argument("--check-reset", action="store_true")
        command.add_argument("--rollback-at", type=int)
        command.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        command.add_argument("--runtime", type=Path, default=DEFAULT_REF)
    command = commands.add_parser("compare")
    command.add_argument("hip", type=Path)
    command.add_argument("vulkan", type=Path)
    command.add_argument("--assert-parity", action="store_true")
    command.add_argument("--max-mean-kl", type=float, default=0.003)
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args)
    else:
        if args.model is None:
            parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
        capture(args)


if __name__ == "__main__":
    main()

