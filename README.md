# Arcan

> *Vibecoded with Gemini and a human in the loop.*

**Arcan** is a custom native **AMD HIP (RDNA3 / `gfx1100`)** inference engine written from scratch in HIP C++ for the **`Inkling-2-Mini`** (`inkling2_loop`) model family, engineered to push memory-bandwidth and tensor utilization near hardware limits on consumer RDNA3 GPUs (**AMD Radeon RX 7900 XT 20 GB VRAM**, Windows 11 + ROCm 6.2).

- **158.9 tok/s** (`6.29 ms/tok`) lossless batch-1 decode at short context (`NVFP4-All`, `kv=q4`, no MTP / no speculative decoding)
- **120.3–121.9 tok/s** at `128k` & **101.1–101.9 tok/s** (`9.82–9.89 ms/tok`) at **`256k` 100% resident** in 20 GB VRAM (`3,048 MiB` free, full dense exact attention, **`82.0%`** of raw GDDR6 ceiling averaged across the entire token)
- **76.3 tok/s** at **`512k` resident** *(experimental, `1,195 MiB` free on 20 GB)* & **48.9 tok/s** at **`1M`** *(experimental KV4 scan, `85.8%` of raw VRAM ceiling)*
- **6,616 tok/s** WMMA prefill at `4k` (`5,673–5,797 tok/s` cumulative at `32k`, `4,996–5,120 tok/s` cumulative at `64k`)
- **13.3 ms** first-token HIP Graph capture (~`228×` faster than v0.1), **~19–20 s** model load
- **100% standalone** — pure-Python GGUF tokenizer + multi-protocol HTTP API server (**OpenAI**, **Anthropic**, **Ollama**, **llama.cpp**), zero `llama.cpp` / `ggml` / PyTorch / rocBLAS runtime dependency
- **Multi-quantization compatible** — native GPU repacking & fused kernels for **`NVFP4`**, **`IQ4_NL`**, **`Q5_K`**, **`Q8_0`**, **`BF16`**, and mixed-quant GGUFs (including Unsloth Dynamic **`UD-Q4_K_M`**)

---

## Pure Custom HIP Engine (Zero External ML Frameworks)

Arcan's inference stack is **handwritten RDNA3 HIP C++**:
- **Native HIP runtime (`build/inkling_decode.dll`, `inkling_experts.dll`, `inkling_loop_controls.dll`)** calls only `amdhip64_6.dll` and custom Wave32 kernels — **no `llama.cpp`, no `ggml`, no PyTorch, no rocBLAS**.
- **Pure-Python driver & tokenizer (`scripts/run_inkling.py`, `scripts/inkling_tokenizer.py`)** handles GGUF loading (`gguf` + `numpy`), `WeightArena` slab allocation, `o200k_base` / `inkling2` BPE tokenization, and the full `Inkling2` chat template (`reasoning_effort`, tool calls, system/user/assistant roles).
- **Multi-protocol HTTP server (`scripts/arcan_server.py`)** serves OpenAI, Anthropic, Ollama, and llama.cpp clients out of the box with prefix KV caching, incremental thinking/tool-call parsing, and full sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`).
- **Optional reference bridge (`scripts/inkling_reference.cpp`)** is strictly optional and only needed for Vulkan logit-parity cross-checking.

### Architecture & Kernel Highlights
- **Native RDNA3 (`gfx1100`) Wave32 WMMA FlashAttention & GEMM (`inkling_wmma.hip.hpp`):** explicit `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` matrix prefill with FP16 pre-scaled queries, full 4-block/WGP occupancy (`V=184, Priv=0`) on Q4/Q8 global attention, and WDDM-safe adaptive K-slicing (`SYS_TDR=0`).
- **Multi-Quant GPU Repacking & Fused MoE Tails (`inkling_experts.hip.cpp`, `inkling_fused_tail.hip.hpp`):** on-GPU repacking of dense `Q8_0`/`BF16` projections (`Q8Tile16`) and top-8 routed experts (`MegaNVFP4Tile16`, `MegaIQ4Tile16`, `MegaQ5KTile16`, `Q8Tile16`, plus mixed `Q5_K`/`Q8_0`) across all 48 layer visits (24 physical blocks with a 3-pass looped 12-layer core). Persistent 168-block cooperative tails fuse `W_o → post-conv → depth_read → Q8 loop controllers → Q8 router → Gate/Up → SiTU → Down → next-layer depth_read`.
- **High-Bandwidth Paged `Q4` & `Q8` Hybrid KV Cache (`inkling_decode.hip.cpp`):** 40 local SWA (`window=1024`) `Q8`-quantized KV layers + 8 global paged `Q4` or `Q8` KV layers (`2,048` tokens/page, up to `512` pages = `1M` tokens). The global Q4 attention kernel (`attend_decode_q4_far_exactwgp`, `V=186, Priv=0`, full 4 blk/WGP) uses page-aligned 256-token dynamic work-stealing tiles, 128B-coalesced non-temporal scale loads into double-buffered LDS (preserving the 80 MB Infinity Cache for weights), and an exact boundary handoff to `fused_qkv_global_near_q4_decode` (126-block fused global QKV + near-window attention).
- **Zero-Copy Decode Loop & HIP Graphs:** fused `embed_and_layer0_q8`, fused pass-start `prepare_pass_fused_q8_decode` (eliminating standalone FP16 loop-control launches), multi-level HIP Graph capture (~`13 ms`), and zero-copy `hipHostMallocMapped` step input + on-GPU 200k-vocab argmax readout (no per-step `graph_input` kernel launch or D2H `hipMemcpyAsync`).

---

## Supported Models & Multi-Quantization Matrix

Arcan natively supports any **`Inkling-2-Mini` (`inkling2_loop`)** GGUF using per-layer combinations of `Q8_0` / `BF16` dense weights and `NVFP4`, `IQ4_NL`, `Q5_K`, or `Q8_0` MoE experts. All five community/official quantizations below were verified end-to-end on **RX 7900 XT (20 GB, Windows 11, ROCm 6.2, `kv=q4`, `SYS_TDR=0`)**:

| Model Variant (`Inkling-2-Mini`) | GGUF Size | MoE Formats (`gate_up` / `down`) | Prefill `4k` | Prefill `32k` | Decode `64` | Decode `32k` | Decode `128k` | Decode `256k` | Free VRAM |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`NVFP4-All`** | `14.52 GiB` | `NVFP4` / `NVFP4` | `6,598 tok/s` | `5,737 tok/s` | **`157.18 tok/s`** | **`140.54 tok/s`** | **`120.49 tok/s`** | **`101.22 tok/s`** | `3,048 MiB` @ 256k |
| **`NVFP4-23`** | `14.99 GiB` | `NVFP4 + Q8_0` | `6,575 tok/s` | `5,729 tok/s` | **`154.00 tok/s`** | **`138.51 tok/s`** | **`119.48 tok/s`** | **`99.95 tok/s`** | `2,562 MiB` @ 256k |
| **`UD-Q4_K_M`** | `15.47 GiB` | `NVFP4 + Q5_K` / `NVFP4 + Q8_0` | `6,556 tok/s` | `5,715 tok/s` | **`154.89 tok/s`** | **`138.58 tok/s`** | **`119.26 tok/s`** | *fits in 20 GB* | `3,072 MiB` @ 128k |
| **`NVFP4`** | `16.42 GiB` | `NVFP4 + Q8_0` | `6,570 tok/s` | `5,717 tok/s` | **`150.17 tok/s`** | **`135.53 tok/s`** | **`116.69 tok/s`** | *fits in 20 GB* | `2,262 MiB` @ 128k |
| **`IQ4_NL`** | `16.42 GiB` | `IQ4_NL + Q8_0` | `6,511 tok/s` | `5,679 tok/s` | **`150.68 tok/s`** | **`135.88 tok/s`** | **`117.81 tok/s`** | *fits in 20 GB* | `2,262 MiB` @ 128k |

---

## Benchmarks (RX 7900 XT 20 GB VRAM, Windows 11, ROCm 6.2)

- **Flagship Model:** `Inkling-2-Mini-NVFP4-All.gguf` (`14.52 GiB`, 24 physical layers × 3-pass looped core = 48 visits, 128 experts / top-8 routed, `vocab=200,058`)
- **Mode:** Batch-1 greedy argmax, **full dense exact attention**, zero speculative decoding / MTP, zero active kernel register spills (`Priv=0`), **`SYS_TDR=0, LKE=0`**.
- **Parity (`32k` vs untouched reference build):** `kv=q4` **`cos=0.9999901, 32/32 exact tokens`**; `kv=q8` **`cos=0.9999991, 32/32 exact tokens`**.

### Full Context Matrix (`NVFP4-All`, `16 .. 256k` Resident)

| Context (tokens) | Prefill `q4` (cumul) | Prefill `q8` (cumul) | Decode `q4` (HIP Graph) | Decode `q4` (Direct) | Decode `q8` (HIP Graph) | KV VRAM / Free VRAM (`q4`) |
|---:|---:|---:|---:|---:|---:|---|
| **`16`** | `34.61 ms` (`462.3 tok/s`) | `34.70 ms` (`461.0 tok/s`) | **`158.94 tok/s`** (`6.29 ms`) | `158.62 tok/s` | `158.60 tok/s` | `0.10 GiB` / `4,899 MiB` free |
| **`256`** | `71.18 ms` (`3,596.7 tok/s`) | `71.28 ms` (`3,591.4 tok/s`) | **`157.35 tok/s`** (`6.36 ms`) | `157.39 tok/s` | `157.14 tok/s` | `0.10 GiB` / `4,887 MiB` free |
| **`1,024`** | `177.37 ms` (`5,773.3 tok/s`) | `177.69 ms` (`5,762.7 tok/s`) | **`154.24 tok/s`** (`6.48 ms`) | `154.32 tok/s` | `154.28 tok/s` | `0.10 GiB` / `4,875 MiB` free |
| **`2,048`** | `321.53 ms` (`6,369.6 tok/s`) | `321.64 ms` (`6,367.5 tok/s`) | **`153.17 tok/s`** (`6.53 ms`) | `153.12 tok/s` | `153.01 tok/s` | `0.11 GiB` / `4,844 MiB` free |
| **`4,096`** | `0.619 s` (**`6,615.9 tok/s`**) | `0.619 s` (**`6,611.8 tok/s`**) | **`149.71 tok/s`** (`6.68 ms`) | `149.75 tok/s` | `150.00 tok/s` | `2.35 GiB` / `3,048 MiB` free* |
| **`8,192`** | `1.283 s` (`6,385.5 tok/s`) | `1.268 s` (`6,461.2 tok/s`) | **`146.82 tok/s`** (`6.81 ms`) | `146.44 tok/s` | `146.47 tok/s` | `2.35 GiB` / `3,048 MiB` free* |
| **`16,384`** | `2.671 s` (`6,132.9 tok/s`) | `2.637 s` (`6,212.5 tok/s`) | **`142.31 tok/s`** (`7.03 ms`) | `141.85 tok/s` | `140.40 tok/s` | `2.35 GiB` / `3,048 MiB` free* |
| **`32,768` (`32k`)** | `5.777 s` (`5,672.6 tok/s`) | `5.652 s` (`5,797.2 tok/s`) | **`141.81 tok/s`** (`7.05 ms`) | `141.86 tok/s` | `134.78 tok/s` | `2.35 GiB` / `3,048 MiB` free* |
| **`65,536` (`64k`)** | `13.117 s` (`4,996.2 tok/s`) | `12.800 s` (`5,120.0 tok/s`) | **`133.72 tok/s`** (`7.48 ms`) | `133.97 tok/s` | `121.58 tok/s` | `2.35 GiB` / `3,048 MiB` free* |
| **`131,072` (`128k`)** | — | — | **`120.32–121.89 tok/s`** (`8.20–8.31 ms`) | `119.82–121.51 tok/s` | **`102.30 tok/s`** (`9.78 ms`) | `2.35 GiB` / `3,048 MiB` free* (`q8`: `3,264 MiB`) |
| **`204,800` (`200k`)** | — | — | **`108.81 tok/s`** (`9.19 ms`) | `108.78 tok/s` | — | `2.35 GiB` / `3,048 MiB` free* |
| **`262,144` (`256k`)** | *E2E verified* | — | **`101.13–101.87 tok/s`** (`9.82–9.89 ms`) | `100.97–101.71 tok/s` | — | **`2.35 GiB` / `3,048 MiB` free (100% resident)** |

> *\*`4k..64k` WMMA prefill measured with `batch=4096` (`ctx=64k`, `3,913 MiB` free for `q4`, `3,435 MiB` free for `q8`); `4k..256k` decode measured inside a single resident `ctx=264,192` allocation (`q4`: `2.35 GiB` KV, `3,048 MiB` free; `q8` up to `128k`: `2.14 GiB` KV, `3,264 MiB` free). Cold/warm `128k` & `256k` verified on both steady-state and fresh-cache runs (`121.89` / `101.87 tok/s` cold-med5; `121.36` / `101.52 tok/s` warm-med32).*

### Experimental Long Context (`512k` & `1M`, `kv=q4`)

Arcan's paged KV allocator (`kMaxKvPages = 512 × 2,048 = 1,048,576`) and multi-level HIP Graphs natively support contexts up to **1M tokens**. On a **20 GB RX 7900 XT**, `512k` fits **100% resident** with `INKLING_HOST_EMBED=1` (offloading only `token_embd.weight` = `0.48 GiB`, zero decode penalty), while `1M` requires a **24 GB+ GPU** (e.g., RX 7900 XTX) for full residency and is benchmarked on 20 GB via a `1.2 GiB` KV4 ring (`15×` larger than the 80 MB L3 Infinity Cache):

| Experimental Context | Mode (`NVFP4-All`, `kv=q4`) | Decode (HIP Graph) | Decode (Direct) | Total Data / Token | Avg. Full-Token BW (% of `764.1 GB/s`) | VRAM Budget (20 GB vs 24 GB GPU) |
|---:|---|---:|---:|---:|---:|---|
| **`524,288` (`512k`)** | **100% Resident** (`INKLING_HOST_EMBED=1`) | **`76.32 tok/s`** (`13.10 ms`) | **`76.39 tok/s`** (`13.09 ms`) | `8.58 GB` | **`655.4 GB/s` (`85.8%`)** | `4.60 GiB` KV4 — **fits 20 GB (`1,195 MiB` free)** / `~5 GiB` free on 24 GB |
| **`1,048,576` (`1M`)** | **Decode-only KV4 Ring** (`1.2 GiB` ring) | **`48.90 tok/s`** (`20.45 ms`) | **`48.87 tok/s`** (`20.46 ms`) | `13.41 GB` | **`655.8 GB/s` (`85.8%`)** | `9.08 GiB` KV4 — exceeds 20 GB (~`23.2 GiB` total); **resident on 24 GB+ GPU** |

### Apples-to-Apples `v0.1 → v0.2` (`IQ4_NL`, `kv=q8`)

Measured on the exact same `Inkling-2-Mini-IQ4_NL.gguf` (`16.42 GiB`) and `kv=q8` mode from the initial release (`6046da4`):

| Metric (`IQ4_NL`, `kv=q8`) | v0.1 (`6046da4`) | **v0.2** | Improvement |
|---|---:|---:|---:|
| Short decode (`P=16`) | `144.65 tok/s` | **`151.41 tok/s`** *(Direct: `152.06`)* | **`+4.7%`** |
| `4k` prefill / decode | `4,859 tok/s` / `135.10 tok/s` | **`6,369 tok/s`** / **`145.69 tok/s`** | **`+31.1%`** / **`+7.8%`** |
| `32k` prefill / decode | `4,119 tok/s` / `122.55 tok/s` | **`5,696 tok/s`** / **`129.05 tok/s`** *(with `kv=q4`: **`135.88 tok/s`**)* | **`+38.3%`** / **`+5.3%`** *(+10.9% `q4`)* |
| Free VRAM at `32k` (`kv=q8`) | `1,490 MiB` | **`2,831 MiB`** | **`+1,341 MiB` headroom** |
| 1st decode step (HIP Graph capture) | `3,038 ms` | **`~13.3 ms`** | **`~228×` faster** |

### Cold-Start End-to-End & 10-ns Hardware X-Ray Roofline (`NVFP4-All`, `kv=q4`)

- **Fresh-process short chat (`34` prompt tokens, `ctx=4096`, `InklingTokenizer`):**
  - Model load & GPU repack: **`19.75 s`** (`5,376 MiB` free)
  - Cold prefill: **`57.61 ms`** (`590.2 tok/s`)
  - 1st decode step (includes HIP Graph capture): **`13.29 ms`**
  - Steady decode: **`157.95 tok/s`** (`6.331 ms` median, `6.237 ms` min)
- **Fresh-process `32k` prompt (`32,768` tokens, `ctx=34816`):**
  - Model load & GPU repack: **`19.18 s`**
  - Cold prefill (`batch=4096`): **`5.788 s`** (**`5,661.7 tok/s`**), `5,088 MiB` free after `release_wide()`
  - 1st decode step (includes HIP Graph capture): **`13.58 ms`**
  - Steady decode: **`141.63 tok/s`** (`7.061 ms` median, `7.001 ms` min)

**10-ns GPU hardware clock breakdown at `pos = 262,144` (`256k`, `NVFP4-All`, `kv=q4`):**

| Decode Stage (per token, 48 visits) | Time (ms) | Share | Notes / Effective Bandwidth |
|---|---:|---:|---|
| `Q4FAR8` (8× global KV4 scan + merge) | **`3.21–3.26 ms`** | `32.5%` | `2.41 GB` KV4; inner scan loop **`3.08–3.12 ms` = `772 GB/s` (101% raw VRAM via L3)** |
| `LOOP24` (24× fused looped-core tails) | **`1.86–1.87 ms`** | `18.8%` | `W_o` + `ffn_read` + Q8 ctrl + Q8 router + `Gate/Up` + `Down` + next Q8 ctrl |
| `PLAIN24` (24× fused non-looped tails) | **`1.70–1.72 ms`** | `17.2%` | `W_o` + `ffn_read` + Q8 router + `Gate/Up` + `Down` + next `depth_read` |
| `LOCAL40` (40× fused QKV + SWA-1024 Q8 attn) | **`1.51 ms`** | `15.2%` | `qkv`: `1.19 ms` (`754 GB/s`), local SWA attention: `0.32 ms` |
| `LM Head + Argmax` (`200,058` vocab) | **`0.64 ms`** | `6.4%` | `Q8Tile16` NT GEMV + on-GPU reduction (`761 GB/s`, `99.6%` raw VRAM) |
| `Global QKV + Near8` (8× fused) | **`0.33 ms`** | `3.3%` | `fused_qkv_global_near_q4_decode<<<126, 256>>>` (`V=71, P=0`) |
| `PrepPass` (2× fused loop-pass init + `ip=6` ctrl) | **`0.05 ms`** | `0.5%` | `prepare_pass_fused_q8_decode<2>` (`V=92, P=0`) |
| Graph dispatch gaps + WDDM sync + `embed0` | **`~0.55 ms`** | `5.6%` | Zero-copy `hipHostMallocMapped` step & argmax + fused `embed_and_layer0_q8` |
| **Total (`256k` token, `6.17 GB` VRAM traffic)** | **`9.85–9.89 ms`** | **`100%`** | **`101.1–101.9 tok/s` — `626.6 GB/s` (`82.0%` of `764.1 GB/s` raw GDDR6)** |

---

## Requirements

- **GPU:** AMD RDNA3 (`gfx1100`, e.g., Radeon RX 7900 XT 20 GB / RX 7900 XTX 24 GB)
- **OS & Drivers:** Windows 11 + AMD ROCm 6.2 (`amdhip64_6.dll`, `hipcc`)
- **Build Tools:** Visual Studio 2022 (`vcvars64.bat` / Build Tools for Windows)
- **Python:** 3.10+ with `numpy>=1.26`, `gguf>=0.10`, `regex>=2023.10`
- **Model Weights:** Any `Inkling-2-Mini` (`inkling2_loop`) GGUF (`NVFP4-All`, `NVFP4-23`, `UD-Q4_K_M`, `NVFP4`, `IQ4_NL`, `Q5_K`, `Q8_0`)

---

## Quick Start (Standalone — No `llama.cpp` Required)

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

Optional build overrides: `INKLING_ARCH` (default `gfx1100`), `INKLING_HIPCC`, `VCVARS`.

### 3. Generate Text Directly from CLI (`--prompt`, Zero `llama.cpp`)
```powershell
$env:INKLING_MODEL = "path\to\Inkling-2-Mini-NVFP4-All.gguf"

# Direct prompt generation using built-in pure-Python InklingTokenizer + KV4
python scripts\run_inkling.py --kv-type q4 --context 32768 --prompt "Explain RDNA3 Wave32 WMMA in 3 sentences." --generate 128

# Experimental 512k resident context on 20 GB VRAM (1M on 24 GB+ GPUs)
$env:INKLING_HOST_EMBED = "1"
python scripts\run_inkling.py --kv-type q4 --context 524288 --prompt "Hello from 512k context!" --generate 64

# Raw token-ID smoke test
python scripts\run_inkling.py --kv-type q4 --tokens 10,20,30,40 --generate 32
```

### 4. Multi-Protocol HTTP API Server (`OpenAI` / `Anthropic` / `Ollama` / `llama.cpp`)
```powershell
python scripts\arcan_server.py --model path\to\Inkling-2-Mini-NVFP4-All.gguf --kv-type q4 --context 65536 --port 8080
```
Supported endpoints:
- **OpenAI:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`
- **Anthropic:** `POST /v1/messages`
- **Ollama:** `GET /api/version`, `GET /api/tags`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`
- **llama.cpp / Health:** `POST /completion`, `GET /health`

Example request:
```powershell
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":64,\"temperature\":0}"
```

### 5. Run Built-in Benchmarks
```powershell
# Resident prefill + decode suite (up to 128k / 256k / experimental 512k on kv=q4)
python scripts\bench_arcan.py --mode resident --kv-type q4 --max-resident 256k

# Include decode-only long-context ring scan
python scripts\bench_arcan.py --mode all --kv-type q4

# Direct vs HIP Graph argmax parity & throughput
python scripts\bench_inkling_graph.py --argmax --prefix 16 --steps 64 --repeats 5

# Unit tests for server sampling / repeat penalty
python -m unittest discover -s scripts -p "test_arcan_sampling.py" -v
```

### 6. Optional: Vulkan Reference Parity Bridge
Only needed if you want logit-level comparison against `llama.cpp`'s Vulkan backend (`check_inkling_decode.py`):
```cmd
scripts\build-inkling.cmd C:\path\to\llama.cpp
```

---

## Tuning & Environment Variables

| Variable | Effect | Default |
|---|---|---|
| `HIP_PATH` | ROCm root directory (`amdhip64_6.dll` and `hipcc`) | `C:\Program Files\AMD\ROCm\6.2` |
| `INKLING_MODEL` | Default `.gguf` model path for CLI, server & benchmarks | unset |
| `INKLING_KV_TYPE` | Global KV cache format: `q4` (recommended for 128k–512k+) or `q8` | `q8` (or `--kv-type`) |
| `INKLING_LOCAL_Q8` | Store 40 local SWA-1024 KV layers in `Q8` (`1`) vs `FP16` (`0`) | `1` |
| `INKLING_HOST_EMBED` | Offload `token_embd.weight` (`0.48 GiB`) to host-mapped RAM (`1`/`0`/auto) | auto |
| `INKLING_HOST_HEAD` | Experimental: offload `output.weight` to host-mapped RAM (Linux 24 GB `1M`) | `0` |
| `INKLING_Q4_FAR_SPLITS` | Override global Q4 attention split count (`21` ≤64k, `42` ≤128k, `36` >128k) | auto |
| `INKLING_FUSE_QKV_GLOBAL` | Fuse global `QKV + near_split8` (`126`-block kernel) | `1` |
| `INKLING_FUSE_QKV_LOCAL` | Fuse local `QKV + SWA-1024` attention (`84`-block kernel) | `1` |
| `INKLING_XRAY_DECODE` | Enable 10-ns hardware clock per-stage decode profiling (`1`/`0`) | `0` |
| `INKLING_WDDM_YIELD_MS` | Optional explicit inter-chunk yield (ms) on Windows WDDM | adaptive |
| `INKLING_GGUF_SOURCE` | Local `gguf-py` path override if `gguf` is not pip-installed | unset |
| `INKLING_ARCH` | `--offload-arch` passed to `hipcc` in `build-inkling.cmd` | `gfx1100` |
| `ARCAN_API_KEY` | Optional Bearer / `x-api-key` auth token for `arcan_server.py` | unset |

> **VRAM guidelines (RX 7900 XT 20 GB, Windows 11):**
> - Up to **`256k` resident:** use `--kv-type q4` (`NVFP4-All` leaves **`~3.0 GiB` free VRAM**).
> - **`512k` resident (experimental):** use `NVFP4-All` + `--kv-type q4` + `INKLING_HOST_EMBED=1` (`~1.2 GiB` free VRAM).
> - **`1M` resident (experimental):** requires a **24 GB+** GPU (e.g. RX 7900 XTX) with `kv=q4` and host-mapped embedding/head.

---

## Repository Layout

```text
Arcan/
├── kernels/
│   ├── inkling_decode.h / .hip.cpp        # Session, paged Q4/Q8 KV, WMMA prefill, fused QKV+Attn, HIP Graphs, argmax
│   ├── inkling_experts.h / .hip.cpp       # Multi-quant (NVFP4/IQ4_NL/Q5_K/Q8_0) MoE repack, GEMV & WMMA prefill
│   ├── inkling_loop_controls.h / .hip.cpp # Looped-core gate/forget/shortconv controllers
│   ├── inkling_fused_tail.hip.hpp         # Persistent 168-block fused tails & pass-start Q8 loop controllers
│   ├── inkling_megakernel.hip.hpp         # Experimental megakernel scaffolding
│   └── inkling_wmma.hip.hpp               # RDNA3 Wave32 16x16x16 FP16 WMMA primitives
├── scripts/
│   ├── build-inkling.cmd                  # Portable Windows ROCm + MSVC DLL builder
│   ├── run_inkling.py                     # Core ctypes GGUF WeightArena uploader, Python Decoder API & CLI
│   ├── inkling_tokenizer.py               # Standalone pure-Python GGUF BPE tokenizer & Inkling2 chat template
│   ├── arcan_server.py                    # Multi-protocol HTTP API server (OpenAI, Anthropic, Ollama, llama.cpp)
│   ├── test_arcan_sampling.py             # Unit tests for sampling & repeat penalty
│   ├── bench_arcan.py                     # Resident (16..512k) & ring-scan benchmark suite
│   ├── bench_inkling_*.py                 # Graph, prefill, matrix WMMA, MoE & controller microbenchmarks
│   ├── profile_inkling_*.py               # HIP-event step and phase profilers
│   ├── check_inkling_*.py                 # Native vs Vulkan parity & MoE trace validators
│   ├── analyze_inkling_routes.py          # Routing schedule & expert reuse analyzer
│   ├── inkling_weight_traffic.py          # Per-token weight bandwidth estimator
│   ├── probe_inkling_early.py             # First-pass residual readout probe
│   └── inkling_reference.cpp / inkling_route_trace.cpp  # Optional llama.cpp Vulkan reference bridge
├── CHANGELOG.md
├── LICENSE
└── requirements.txt
```

---

## License

[MIT](LICENSE) — Copyright (c) 2026 Azcar15
