"""Standalone prefill and decode benchmark suite for Arcan (zero llama.cpp dependency)."""

import argparse
import ctypes as C
import gc
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from run_inkling import DEFAULT_MODEL, GGUF_SOURCE, HIP_BIN, ROOT, Decoder, I, P  # noqa: E402


SEED_UNIT = [
    10, 20, 30, 40, 50, 60, 70, 80,
    90, 100, 110, 120, 130, 140, 150, 160,
]


def find_session_fields(session_ptr: int, expected_context: int, expected_pos: int) -> int:
    """Locate (context, position, draft_start) inside inkling_session."""
    words = (C.c_int32 * 16384).from_address(session_ptr)
    for idx in range(16380):
        if words[idx] == expected_context and words[idx + 1] == expected_pos and words[idx + 2] == -1:
            return idx
    raise RuntimeError(f"Could not locate (context={expected_context}, position={expected_pos}, -1) in inkling_session")


def check_vram(decoder: Decoder, label: str, min_mib: float = 350.0) -> float:
    free_mib = decoder.device.free_bytes() / (1024 * 1024)
    if free_mib <= min_mib:
        raise RuntimeError(f"VRAM safety guard triggered at {label}: free={free_mib:.1f} MiB <= {min_mib:.1f} MiB")
    return free_mib


def bench_decode_at_pos(
    decoder: Decoder,
    ctx_word_idx: int,
    words,
    pos: int,
    seed_tok: int,
    steps: int = 64,
    repeats: int = 2,
) -> dict:
    """Benchmark decode latency from logical position `pos` without overwriting prior KV entries."""
    out = {}
    for use_g, key in ((True, "graph"), (False, "direct")):
        if use_g:
            check_vram(decoder, f"before_graph_p={pos}")
        decoder.use_graph(use_g)

        words[ctx_word_idx + 1] = pos
        decoder.position = pos
        cur = seed_tok
        for _ in range(4):
            cur = decoder.step_argmax(cur)
        words[ctx_word_idx + 1] = pos + steps - 1
        decoder.position = pos + steps - 1
        decoder.step_argmax(cur)

        if use_g:
            check_vram(decoder, f"after_graph_p={pos}")

        runs_s = []
        for _ in range(repeats):
            words[ctx_word_idx + 1] = pos
            decoder.position = pos
            cur = seed_tok
            t0 = perf_counter()
            for _ in range(steps):
                cur = decoder.step_argmax(cur)
            runs_s.append(perf_counter() - t0)
        med_s = median(runs_s)
        out[key] = {
            "tok_s": steps / med_s,
            "ms_per_tok": (med_s * 1000.0) / steps,
        }
    return out


def run_resident(model: Path, hip_bin: Path, gguf_source: Path | None) -> list[dict]:
    tokens_32k = (SEED_UNIT * (32768 // len(SEED_UNIT)))[:32768]
    rows = []

    print("\n=== PHASE 1: SHORT CONTEXT RESIDENT (ctx=4096) ===", flush=True)
    with Decoder(model, 4096, hip_bin, gguf_source) as decoder:
        check_vram(decoder, "p1_load")
        decoder.use_prefill_matrix(True)
        decoder.reset()
        lw = decoder.prefill(tokens_32k[:256], batch=1024)
        seed_w = int(np.argmax(lw))
        check_vram(decoder, "p1_wide")
        for g in (False, True):
            decoder.reset()
            decoder.use_graph(g)
            decoder.prefill(tokens_32k[:16], batch=1024)
            cur = seed_w
            for _ in range(4):
                cur = decoder.step_argmax(cur)

        decoder.reset()
        sess_addr = decoder.handle.value
        ctx_word_idx = find_session_fields(sess_addr, 4096, 0)
        words = (C.c_int32 * 16384).from_address(sess_addr)

        for p_len in (16, 256, 1024, 2048):
            sub = tokens_32k[:p_len]
            pf_times = []
            last_lg = None
            for _ in range(3):
                decoder.reset()
                t0 = perf_counter()
                last_lg = decoder.prefill(sub, batch=1024)
                pf_times.append(perf_counter() - t0)
            med_pf = median(pf_times)
            seed_t = int(np.argmax(last_lg))
            dres = bench_decode_at_pos(decoder, ctx_word_idx, words, p_len, seed_t, steps=64, repeats=3)
            free_mib = check_vram(decoder, f"p1_{p_len}")
            row = {
                "prefix": f"{p_len:,}",
                "prefill": f"{med_pf * 1000.0:.2f} ms ({p_len / med_pf:.1f} tok/s)",
                "chunk": "—",
                "graph": f"{dres['graph']['tok_s']:.2f} tok/s ({dres['graph']['ms_per_tok']:.2f} ms)",
                "direct": f"{dres['direct']['tok_s']:.2f} tok/s",
                "notes": f"Resident (ctx=4096), {free_mib:.0f} MiB free",
            }
            rows.append(row)
            print(f"  P={p_len:6d} | pf={row['prefill']} | graph={row['graph']} | dir={row['direct']}", flush=True)
    gc.collect()

    print("\n=== PHASE 2: MEDIUM/32K RESIDENT (ctx=32768) ===", flush=True)
    with Decoder(model, 32768, hip_bin, gguf_source) as decoder:
        check_vram(decoder, "p2_load")
        decoder.use_prefill_matrix(True)
        decoder.reset()
        decoder.prefill_block(tokens_32k[:256], logits=True)
        check_vram(decoder, "p2_wide")

        decoder.reset()
        cum_s = 0.0
        seed_32k = 0
        pf_32k = {}
        for start in range(0, 32768, 1024):
            end = start + 1024
            t0 = perf_counter()
            lg = decoder.prefill_block(tokens_32k[start:end], logits=(end == 32768))
            dt = perf_counter() - t0
            cum_s += dt
            if end == 32768:
                seed_32k = int(np.argmax(lg))
            if end in (4096, 8192, 16384, 32768):
                pf_32k[end] = (cum_s, end / cum_s, 1024.0 / dt)
                print(
                    f"  PF P={end:6d} | cum={cum_s:6.3f} s ({end / cum_s:7.1f} tok/s) | chunk_1024={1024.0 / dt:7.1f} tok/s",
                    flush=True,
                )

        sess_addr = decoder.handle.value
        ctx_word_idx = find_session_fields(sess_addr, 32768, 32768)
        words = (C.c_int32 * 16384).from_address(sess_addr)

        dec_32k = {}
        for pos, label_key in ((32640, 32768), (16384, 16384), (8192, 8192), (4096, 4096)):
            dres = bench_decode_at_pos(decoder, ctx_word_idx, words, pos, seed_32k, steps=64, repeats=2)
            free_mib = check_vram(decoder, f"p2_{pos}")
            dec_32k[label_key] = (pos, dres, free_mib)
            print(
                f"  DEC P={pos:6d} | graph={dres['graph']['tok_s']:.2f} tok/s ({dres['graph']['ms_per_tok']:.2f} ms) | "
                f"dir={dres['direct']['tok_s']:.2f} tok/s | free={free_mib:.0f} MiB",
                flush=True,
            )

        for key in (4096, 8192, 16384, 32768):
            cum_s, avg_tok, chunk_tok = pf_32k[key]
            pos, dres, free_mib = dec_32k[key]
            note_pos = f", dec @ {pos:,}" if pos != key else ""
            rows.append({
                "prefix": f"{key:,}",
                "prefill": f"{cum_s:.3f} s ({avg_tok:.1f} tok/s)",
                "chunk": f"{chunk_tok:.1f} tok/s",
                "graph": f"{dres['graph']['tok_s']:.2f} tok/s ({dres['graph']['ms_per_tok']:.2f} ms)",
                "direct": f"{dres['direct']['tok_s']:.2f} tok/s",
                "notes": f"Resident (ctx=32768{note_pos}), {free_mib:.0f} MiB free",
            })
    gc.collect()
    return rows


def run_long_ring(model: Path, hip_bin: Path, gguf_source: Path | None) -> list[dict]:
    p2048 = (SEED_UNIT * (2048 // len(SEED_UNIT)))[:2048]
    alloc_ctx = 32768
    long_prompts = [4096, 12288, 16384, 24576, 32768, 65536, 131072, 262144]
    rows = []

    print("\n=== LONG-CONTEXT DECODE RING (alloc_ctx=32768, Q8 global KV bandwidth scan) ===", flush=True)
    with Decoder(model, alloc_ctx, hip_bin, gguf_source) as decoder:
        dll = C.CDLL(str(ROOT / "build" / "inkling_decode.dll"))
        set_skip = getattr(dll, "inkling_decode_set_skip_mask")
        set_skip.argtypes = [I]
        set_skip.restype = None

        decoder.use_graph(False)
        decoder.reset()
        t_p0 = perf_counter()
        decoder.prefill(p2048)
        t_p1 = perf_counter()
        print(f"  Base 2048-token prefill: {(t_p1 - t_p0) * 1000.0:.2f} ms ({2048.0 / (t_p1 - t_p0):.1f} tok/s)")

        sess_addr = decoder.handle.value
        ctx_word_idx = find_session_fields(sess_addr, alloc_ctx, 2048)
        words = (C.c_int32 * 16384).from_address(sess_addr)

        slots_base = sess_addr + (ctx_word_idx * 4) - (48 * 32)
        row_bytes = 2048 * 1024 * 2
        global_slots = []
        for il in range(48):
            s_addr = slots_base + il * 32
            k_ptr = C.c_uint64.from_address(s_addr).value
            v_ptr = C.c_uint64.from_address(s_addr + 8).value
            cap = C.c_int32.from_address(s_addr + 24).value
            if cap == alloc_ctx:
                global_slots.append((k_ptr, v_ptr))
        if len(global_slots) != 8:
            raise RuntimeError(f"Expected 8 global KV slots, found {len(global_slots)}")

        for k_ptr, v_ptr in global_slots:
            for dst_tok in range(2048, alloc_ctx, 2048):
                off = dst_tok * 1024 * 2
                decoder.device.call("hipMemcpy", P(k_ptr + off), P(k_ptr), row_bytes, 3)
                decoder.device.call("hipMemcpy", P(v_ptr + off), P(v_ptr), row_bytes, 3)
        decoder.device.call("hipStreamSynchronize", decoder.device.stream)

        words[ctx_word_idx] = 262208
        decoder.context = 262208

        for p_len in long_prompts:
            steps = 16
            decoder.use_graph(False)
            set_skip(0)
            words[ctx_word_idx + 1] = p_len - 1
            decoder.position = p_len - 1
            decoder.step_argmax(42)
            t0 = perf_counter()
            for _ in range(steps):
                words[ctx_word_idx + 1] = p_len - 1
                decoder.position = p_len - 1
                decoder.step_argmax(42)
            d_ms = (perf_counter() - t0) * 1000.0 / steps

            set_skip(2)
            words[ctx_word_idx + 1] = p_len - 1
            decoder.position = p_len - 1
            decoder.step_argmax(42)
            t0 = perf_counter()
            for _ in range(steps):
                words[ctx_word_idx + 1] = p_len - 1
                decoder.position = p_len - 1
                decoder.step_argmax(42)
            no_attn_ms = (perf_counter() - t0) * 1000.0 / steps
            set_skip(0)

            decoder.use_graph(True)
            words[ctx_word_idx + 1] = p_len - 1
            decoder.position = p_len - 1
            decoder.step_argmax(42)
            t0 = perf_counter()
            for _ in range(steps):
                words[ctx_word_idx + 1] = p_len - 1
                decoder.position = p_len - 1
                decoder.step_argmax(42)
            g_ms = (perf_counter() - t0) * 1000.0 / steps
            attn_ms = d_ms - no_attn_ms

            print(
                f"  {p_len // 1024:3d}k ({p_len:6d}) | dir={1000.0 / d_ms:6.2f} tok/s ({d_ms:6.3f} ms) | "
                f"graph={1000.0 / g_ms:6.2f} tok/s ({g_ms:6.3f} ms) | 48x_attn={attn_ms:5.3f} ms | non_attn={no_attn_ms:5.3f} ms",
                flush=True,
            )
            if p_len >= 65536:
                rows.append({
                    "prefix": f"{p_len:,} ({p_len // 1024}k)*",
                    "prefill": "—*",
                    "chunk": "—",
                    "graph": f"{1000.0 / g_ms:.2f} tok/s ({g_ms:.3f} ms)",
                    "direct": f"{1000.0 / d_ms:.2f} tok/s",
                    "notes": f"Decode-only Q8 ring* (48x Attend: {attn_ms:.3f} ms, Non-Attn: {no_attn_ms:.3f} ms)",
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=("resident", "long-ring", "all"), default="resident")
    parser.add_argument("--hip-bin", type=Path, default=HIP_BIN)
    parser.add_argument("--gguf-source", type=Path, default=GGUF_SOURCE)
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")

    all_rows = []
    if args.mode in ("resident", "all"):
        all_rows.extend(run_resident(args.model, args.hip_bin, args.gguf_source))
    if args.mode in ("long-ring", "all"):
        all_rows.extend(run_long_ring(args.model, args.hip_bin, args.gguf_source))

    print("\n=== MARKDOWN SUMMARY ===")
    print("| Prefix | Prefill | Last 1024-tok Chunk | Decode (HIP Graph) | Decode (Direct) | Notes |")
    print("|---:|---:|---:|---:|---:|---|")
    for row in all_rows:
        print(f"| {row['prefix']} | {row['prefill']} | {row['chunk']} | {row['graph']} | {row['direct']} | {row['notes']} |")


if __name__ == "__main__":
    main()
