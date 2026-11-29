# Changelog

All notable changes to **Arcan** are documented in this file.

## [0.2.0] - 2026-11-29

### Highlights
- **101+ tok/s dense exact decode at `256k` context** (`101.1–101.9 tok/s`, `9.82–9.89 ms/tok`, `3,048 MiB` free VRAM on RX 7900 XT 20 GB) and **120–122 tok/s at `128k`**, reaching **`626.6 GB/s` (`82.0%` of raw GDDR6 ceiling)** averaged across the full 48-visit token without MTP or sparse attention.
- **Experimental `512k` resident & `1M` context support:** `512k` runs **100% resident** on 20 GB VRAM (`76.3 tok/s`, `1,195 MiB` free with `INKLING_HOST_EMBED=1`); `1M` KV4 decode bandwidth verified at `48.9 tok/s` (`655.8 GB/s`, `85.8%` of raw VRAM ceiling; full residency targeted at 24 GB+ GPUs).
- **6,616 tok/s WMMA prefill at `4k`** (`+31–38%` faster prefill vs v0.1 across `4k..32k` on the exact same `IQ4_NL` model).
- **228× faster HIP Graph capture** (`~13.3 ms` vs `3,038 ms` in v0.1) and ~`35%` faster model loading via chunked `WeightArena` slabs.
- **100% standalone text generation & multi-protocol HTTP server** — zero `llama.cpp` dependency required.

### Multi-Quantization & Memory Architecture
- Added native GPU repacking and fused decode/prefill kernels for **`NVFP4`** (`MegaNVFP4Tile16` with per-expert scales), **`Q5_K`** (`MegaQ5KTile16`), mixed **`Q5_K` + `Q8_0`** experts, and **`BF16`** dense weights (auto-converted on upload to `Q8Tile16`), supporting all 5 `Inkling-2-Mini` GGUF variants (`NVFP4-All`, `NVFP4-23`, `UD-Q4_K_M`, `NVFP4`, `IQ4_NL`).
- Added paged **`Q4`** global KV cache (`18.0 MiB` per `2,048`-token page, up to `512` pages = `1M` tokens) alongside **`Q8`** global KV and default **`Q8`** local SWA-1024 KV (`INKLING_LOCAL_Q8=1`), plus `inkling_session_create_ex`, `inkling_session_reserve_kv`, `inkling_session_kv_stats`, and `inkling_session_release_wide`.
- Added `WeightArena` chunked slab allocator and automatic host-mapped embedding offload (`INKLING_HOST_EMBED`) to minimize VRAM fragmentation on Windows WDDM.

### Decode & Prefill Kernel Optimizations
- **Global Q4 Decode Attention (`attend_decode_q4_far_exactwgp`):** page-aligned 256-token dynamic work-stealing tiles, 128B-coalesced non-temporal scale loads into double-buffered LDS (avoiding Infinity Cache L3 eviction), and aligned `far_end = far_raw & ~255` boundary handoff to near attention (`V=186, Priv=0`, full 4 blocks/WGP; `772 GB/s` effective inner-loop scan via L3).
- **Fused Global QKV + Near Attention (`fused_qkv_global_near_q4_decode`):** fuses 8 global QKV/rel/sink/gate/dyn projections with near-window Q4 attention on a 126-block grid with 2-way half-row tail splitting (`V=71, Priv=0`).
- **Fused Local QKV + SWA Attention (`fused_qkv_local_attn_decode`):** fuses all 40 local QKV projections and SWA-1024 Q8 attention into a single 84-block kernel.
- **Persistent Fused Tails & Q8 Loop Controllers (`inkling_fused_tail.hip.hpp`):** quantized router & loop-control projections (`Q8`), fused pass-start `ip=6` attention control inside `prepare_pass_fused_q8_decode<2/3>`, and fused `embed_and_layer0_q8`.
- **Zero-Copy Decode Loop:** `hipHostMallocMapped` zero-copy `Step` input and `argmax` output eliminate per-token `graph_input` kernel launches and D2H `hipMemcpyAsync` transfers, with pre-launch sentinel guarding against stale readouts.
- **WMMA Prefill (`inkling_decode.hip.cpp`):** reduced register pressure on `attend_wide_wmma_gqa_r4_h1_256t_far_f16<Q4/Q8>` (`V=184, Priv=0`, full 4 blk/WGP), `attend_wide_wmma_gqa_r3` (`V=222, Priv=0`), and `depth_wide_fused_t` (`V=85..92, Priv=0`), added pre-scaled FP16 query path, and WDDM-safe adaptive K-slicing.
- **Built-in 10-ns Hardware X-Ray (`INKLING_XRAY_DECODE=1`):** optional zero-overhead per-stage hardware clock instrumentation for decode bottleneck profiling.

### Standalone Ecosystem
- Added [`scripts/inkling_tokenizer.py`](scripts/inkling_tokenizer.py): pure-Python GGUF `o200k_base` / `inkling2` BPE tokenizer and full `Inkling2` chat-template formatter (`reasoning_effort`, tool calls).
- Added [`scripts/arcan_server.py`](scripts/arcan_server.py): streaming multi-protocol HTTP API server supporting OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), Anthropic (`/v1/messages`), Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version`), and llama.cpp (`/completion`, `/health`) with prefix KV caching and sampling controls.
- Added [`scripts/test_arcan_sampling.py`](scripts/test_arcan_sampling.py) unit test suite for sampling and `repeat_penalty`.

### Verification
- Verified `32k` logit and greedy token parity against v0.1 reference (`kv=q4`: `cos=0.9999901, 32/32`; `kv=q8`: `cos=0.9999991, 32/32`), ELF register audit (`Priv=0` on all active kernels across all 3 DLLs), unit tests, HTTP server smoke tests, and `SYS_TDR=0 / LKE=0` stability across all benchmarks.

## [0.1.0] - Initial Public Release (`6046da4`)
- Native AMD HIP (RDNA3 / `gfx1100`) inference engine for `Inkling-2-Mini` (`IQ4_NL`, `Q8` global KV, `FP16` local KV, WMMA prefill, HIP Graphs, on-GPU argmax, resident up to `32k`).
