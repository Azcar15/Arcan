# Arcan

> *Vibecoded with Gemini and a human in the loop.*

**Arcan** is a custom native **AMD HIP (RDNA3 / `gfx1100`)** inference engine written from scratch in HIP C++ for **`Inkling-2-Mini` (`inkling2_loop`, `IQ4_NL`)**, built to squeeze maximum memory-bandwidth and tensor utilization out of an **AMD Radeon RX 7900 XT (20 GB VRAM)** on Windows 11 + ROCm 6.2.

- **144.65 tok/s** lossless batch-1 decode (`6.91 ms/tok`) at short context
- **5,018.7 tok/s** cumulative (`5,207–5,234 tok/s` up to 2k) WMMA prefill throughput
- **122.55 tok/s** resident decode & **4,118.9 tok/s** cumulative prefill at `32,768` context (`1,490 MiB` free VRAM)
- **Zero speculative decoding (`bit_identical=True`, `TDR_DELTA=0`)**

---

## Pure Custom HIP Engine (No `llama.cpp` / `ggml` / PyTorch Runtime)

Arcan's inference runtime is **100% custom handwritten HIP C++**:
- **Inference runtime (`build/inkling_decode.dll`, `inkling_experts.dll`, `inkling_loop_controls.dll`)** uses only raw `amdhip64_6.dll` calls and custom RDNA3 Wave32 kernels — **no `llama.cpp`, no `ggml`, no PyTorch, and no rocBLAS**.
- **Python (`scripts/run_inkling.py`)** acts purely as a thin `ctypes` driver and GGUF weight uploader (reading raw tensor bytes via `gguf` + `numpy`).
- **Optional reference bridge (`scripts/inkling_reference.cpp` / `inkling_route_trace.cpp`)** is strictly optional and only needed if you want BPE text tokenization/detokenization via `--prompt` or Vulkan logit parity verification; `--tokens` and all built-in benchmarks (`bench_arcan.py`, `bench_inkling_graph.py`, `bench_inkling_prefill.py`, `bench_inkling_matrix_prefill.py`) run standalone out-of-the-box without `llama.cpp`.

### Kernel Highlights
- **Native RDNA3 (`gfx1100`) Wave32 kernels:** explicit `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` matrix prefill (`inkling_wmma.hip.hpp`), zero register spilling verified against compiled ISA.
- **MoE & dense quantization repacking:** GPU-side repacking of `Q8_0` dense projections / LM head (`Q8Tile16`) and `IQ4_NL` top-8 routed experts (`IQ4Tile16`, 128 experts, 48 layer visits per token = 24 physical blocks with a 3-pass looped 12-layer core).
- **Hybrid KV cache & long-context GQA decode:** 40 local sliding-window (`window=1024`) FP16 KV layers + 8 global `Q8`-quantized KV layers with split-chunk GQA decode scaling chunk widths (`64 -> 128 -> 256 -> 512 -> 1024`) across context lengths.
- **Fused epilogues & CUDA/HIP Graphs:** fused residual/attention-read/router-input tail kernels (`inkling_fused_tail.hip.hpp`), cooperative loop-control gates, on-GPU 200k-vocab argmax (4-byte D2H readout), and multi-level HIP Graph capture.

---

## Benchmarks (RX 7900 XT 20 GB VRAM, Windows 11, ROCm 6.2)

- **Model:** `Inkling-2-Mini-IQ4_NL` (`16.41 GiB` GGUF, `5.41 BPW`, 24 layers × loop core, `vocab=200,058`)
- **Mode:** Lossless batch-1 greedy argmax (`TDR_DELTA=0`), `batch=1024` WMMA matrix prefill

| Prefix (tokens) | Prefill (cumulative) | Last 1024-tok Chunk | Decode (HIP Graph) | Decode (Direct) | Notes / Free VRAM |
|---:|---:|---:|---:|---:|---|
| `16` | `36.17 ms` (`442.4 tok/s`) | — | **`144.65 tok/s`** (`6.91 ms`) | `144.66 tok/s` | Resident (`ctx=4096`), `2398 MiB` free |
| `256` | `94.05 ms` (`2721.9 tok/s`) | — | **`143.41 tok/s`** (`6.97 ms`) | `142.99 tok/s` | Resident (`ctx=4096`), `2386 MiB` free |
| `1,024` | `204.04 ms` (`5018.7 tok/s`) | — | **`138.57 tok/s`** (`7.22 ms`) | `138.65 tok/s` | Resident (`ctx=4096`), `2374 MiB` free |
| `2,048` | `419.62 ms` (`4880.6 tok/s`) | — | **`137.62 tok/s`** (`7.27 ms`) | `137.45 tok/s` | Resident (`ctx=4096`), `2362 MiB` free |
| `4,096` | `0.843 s` (`4859.3 tok/s`) | `4699.5 tok/s` | **`135.10 tok/s`** (`7.40 ms`) | `135.93 tok/s` | Resident (`ctx=32768`), `1465 MiB` free |
| `8,192` | `1.738 s` (`4713.9 tok/s`) | `4502.8 tok/s` | **`134.16 tok/s`** (`7.45 ms`) | `134.19 tok/s` | Resident (`ctx=32768`), `1478 MiB` free |
| `16,384` | `3.649 s` (`4490.2 tok/s`) | `4122.7 tok/s` | **`129.68 tok/s`** (`7.71 ms`) | `130.11 tok/s` | Resident (`ctx=32768`), `1490 MiB` free |
| `32,768` (`32k`) | `7.956 s` (`4118.9 tok/s`) | `3527.7 tok/s` | **`122.55 tok/s`** (`8.16 ms`) | `121.54 tok/s` | Resident (`ctx=32768`, dec @ `32,640`), `1490 MiB` free |
| `65,536` (`64k`)* | —* | — | **`114.29 tok/s`** (`8.750 ms`) | `115.05 tok/s` | Decode-only Q8 KV scan* (`48x Attend`: `2.302 ms`, `Non-Attn`: `6.390 ms`) |
| `131,072` (`128k`)* | —* | — | **`100.51 tok/s`** (`9.949 ms`) | `100.04 tok/s` | Decode-only Q8 KV scan* (`48x Attend`: `3.571 ms`, `Non-Attn`: `6.425 ms`) |
| `262,144` (`256k`)* | —* | — | **`78.80 tok/s`** (`12.690 ms`) | `78.13 tok/s` | Decode-only Q8 KV scan* (`48x Attend`: `6.370 ms`, `Non-Attn`: `6.430 ms`) |

> **Methodology & VRAM notes:**
> - **Resident (`16 .. 32,768`):** Full WMMA prefill (`batch=1024`) + steady-state HIP Graph & Direct argmax decode inside a single 20 GB VRAM allocation (`16.41 GiB` model weights + KV cache + `~750 MiB` `WideScratch`, leaving `1,490 MiB` free VRAM at `32k`).
> - **Decode-only long-context (`64k / 128k / 256k`)*:** Measured using a `32,768`-token (`1.0 GiB`) Q8 KV ring buffer (`alloc_ctx=32768`; prefill is not run past `32k` because the current global Q8 KV page allocator reserves FP16-sized `32 KiB/token` backing pages to share page-0 FP16 mirrors, so resident `>32k` allocations would spill into WDDM host memory on a 20 GB card). Because `1.0 GiB` is `>12x` larger than the 7900 XT's 80 MB Infinity Cache and the split-K attention kernel reads the full logical context span (`64k..256k`) from GDDR6 on every token step, this isolates true single-token Q8 KV decode bandwidth (`32k` ring cross-check: `122.26 tok/s` vs `122.55 tok/s` resident).

### Cold-Start End-to-End Reference (Fresh Process, 1st Token Graph Capture)
- **Short chat prompt (`31` tokens, `ctx=4096`, `256` emitted tokens):**
  - Model load & GPU repack: `30.085 s`
  - Cold prefill: `60.15 ms` (`515.40 tok/s`)
  - 1st decode step (includes HIP Graph capture): `3,037.98 ms`
  - Steady decode (steps `2..255`): **`142.65 tok/s`** (`6.946 ms` median, `6.871 ms` min)
- **32k prompt (`32,000` tokens, `ctx=32768`, `512` emitted tokens):**
  - Model load & GPU repack: `30.103 s` (`2,252.0 MiB` free after load, `1,501.9 MiB` free after prefill)
  - Cold prefill (`batch=1024`): `7.714 s` (`4,148.35 tok/s`; first 1024 chunk `4,882.46 tok/s`, last full chunk `3,613.23 tok/s`)
  - 1st decode step (includes HIP Graph capture): `3,028.74 ms`
  - Steady decode (steps `2..511`): **`122.43 tok/s`** (`8.128 ms` median, `8.060 ms` min)

---

## Requirements

- **GPU:** AMD RDNA3 (`gfx1100`, e.g., Radeon RX 7900 XT 20 GB / RX 7900 XTX 24 GB)
- **OS & Drivers:** Windows 11 + AMD ROCm 6.2 (`amdhip64_6.dll`, `hipcc`)
- **Build Tools:** Visual Studio 2022 (`vcvars64.bat` / Build Tools for Windows)
- **Python:** 3.10+ with `numpy>=1.26` and `gguf>=0.10`
- **Model Weights:** `Inkling-2-Mini-IQ4_NL.gguf` (`inkling2_loop` GGUF)

---

## Quick Start (RX 7900 XT)

### 1. Clone & Install Python Dependencies
```powershell
git clone https://github.com/Azcar15/Arcan.git
cd Arcan
pip install -r requirements.txt
```

### 2. Build Native HIP DLLs
```cmd
scripts\build-inkling.cmd
```
This auto-detects Visual Studio 2022 (`vcvars64.bat`) and ROCm `hipcc` (`%HIP_PATH%` or `PATH`) and compiles:
- `build\inkling_experts.dll`
- `build\inkling_loop_controls.dll`
- `build\inkling_decode.dll`

Optional environment overrides for `build-inkling.cmd`:
- `INKLING_ARCH` — target GPU arch (default: `gfx1100`)
- `INKLING_HIPCC` — explicit path to `hipcc.bin.exe` / `hipcc.exe` / `hipcc.bat`
- `VCVARS` — explicit path to `vcvars64.bat`

### 3. Run Benchmarks (No `llama.cpp` Required)
Set your model path via `--model` or `INKLING_MODEL`:
```powershell
$env:INKLING_MODEL = "path\to\Inkling-2-Mini-IQ4_NL.gguf"

# Full resident prefill + decode suite (16 .. 32k)
python scripts\bench_arcan.py --mode resident

# Include synthetic long-context decode-only Q8 KV ring scan (4k .. 256k)
python scripts\bench_arcan.py --mode all

# Direct vs HIP Graph argmax decode parity & throughput
python scripts\bench_inkling_graph.py --argmax --prefix 16 --steps 64 --repeats 5

# Prefill throughput & parity checks
python scripts\bench_inkling_prefill.py --lengths 128 512 --check-wrap
python scripts\bench_inkling_matrix_prefill.py --matrix --lengths 512 1024 --widths 64 512 1024 --check-wrap
```

### 4. Token-ID Smoke Run (No `llama.cpp` Required)
```powershell
python scripts\run_inkling.py --model path\to\Inkling-2-Mini-IQ4_NL.gguf --tokens 10,20,30,40 --generate 32
```

### 5. Optional: Full Text Generation (`--prompt`) & Vulkan Reference Parity
If you want text BPE tokenization (`--prompt` / `--prompt-file`) or Vulkan reference comparison (`check_inkling_decode.py`), pass your matching `llama.cpp` source root to `build-inkling.cmd`:
```cmd
scripts\build-inkling.cmd C:\path\to\llama.cpp
```
Set `INKLING_REF_DIR` to the folder containing `llama.dll` / `ggml.dll` (or `--runtime <dir>`), then run:
```powershell
python scripts\run_inkling.py --model path\to\Inkling-2-Mini-IQ4_NL.gguf --runtime path\to\llama_dlls --prompt "Write a topological sort in Python:" --generate 128
```

---

## Tuning & Environment Variables

| Variable | Effect | Default |
|---|---|---|
| `HIP_PATH` | ROCm root directory (used to locate `amdhip64_6.dll` and `hipcc`) | `C:\Program Files\AMD\ROCm\6.2` |
| `INKLING_MODEL` | Default `.gguf` model path for CLI & benchmark scripts | unset |
| `INKLING_GGUF_SOURCE` | Optional local `gguf-py` directory override if `gguf` is not pip-installed | unset |
| `INKLING_REF_DIR` | Optional directory containing `llama.dll` / `ggml.dll` for text tokenization | `build/llama-ref` |
| `INKLING_ARCH` | `--offload-arch` passed to `hipcc` in `build-inkling.cmd` | `gfx1100` |
| `INKLING_LOCAL_Q8` | Store local SWA KV cache in 8-bit (`1`) instead of FP16 (`0`) | `0` |

> **Windows 11 / 20 GB VRAM tip:** Keep active context allocations at or below `32768` (`--context 32768`) when mixing WMMA prefill (`~750 MiB` `WideScratch`) and HIP Graph levels on a 20 GB card (`RX 7900 XT`), leaving `~1.46 GiB` headroom so WDDM does not page allocations out to system RAM.

---

## Repository Layout

```text
Arcan/
├── kernels/
│   ├── inkling_decode.h / .hip.cpp        # Decoder session, attention, GQA Q8/F16 KV, HIP Graphs, argmax
│   ├── inkling_experts.h / .hip.cpp       # Top-8 IQ4_NL & Q8_0 MoE GEMV + WMMA expert prefill
│   ├── inkling_loop_controls.h / .hip.cpp # Looped-core gate/forget/shortconv controllers
│   ├── inkling_fused_tail.hip.hpp         # Fused residual, RMSNorm & projection epilogues
│   ├── inkling_megakernel.hip.hpp         # Experimental megakernel scaffolding
│   └── inkling_wmma.hip.hpp               # RDNA3 Wave32 16x16x16 FP16 WMMA helpers
└── scripts/
    ├── build-inkling.cmd                  # Portable Windows ROCm + MSVC DLL builder
    ├── run_inkling.py                     # Core ctypes GGUF uploader, Python Decoder API & CLI
    ├── bench_arcan.py                     # Standalone resident (16..32k) & ring (64k..256k) suite
    ├── bench_inkling_*.py                 # Graph, prefill, matrix WMMA, MoE & controller benchmarks
    ├── profile_inkling_*.py               # HIP-event step and phase profilers
    ├── check_inkling_*.py                 # Native vs Vulkan parity & MoE trace validators
    ├── analyze_inkling_routes.py          # Routing schedule & expert reuse analyzer
    ├── inkling_weight_traffic.py          # Per-token weight bandwidth estimator
    ├── probe_inkling_early.py             # First-pass residual readout probe
    └── inkling_reference.cpp / inkling_route_trace.cpp  # Optional llama.cpp tokenizer/ref bridge
```

---

## License

[MIT](LICENSE) — Copyright (c) 2026 Azcar15
