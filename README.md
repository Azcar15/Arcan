# Arcan — Native AMD RDNA3 HIP Inference Engine for Inkling-2-Mini

> *Vibecoded with Gemini and a human in the loop.*

**Arcan** is a custom native **AMD HIP (RDNA3 / `gfx1100`)** inference engine written from scratch in HIP C++ for the **`Inkling-2-Mini`** (`inkling2_loop`) model family, engineered to push memory-bandwidth, tensor utilization, and lossless speculative decoding near hardware limits on consumer RDNA3 GPUs (**AMD Radeon RX 7900 XT 20 GB VRAM**, Windows 11 + ROCm 6.2).

- **Up to `410–425 tok/s` (`2.33×`)** on Python code & **`270–295 tok/s`** on C++20 code (**`256–265 tok/s`** at `T=0.6` exact sampling) via **100% lossless speculative decoding (DFlash2 MTP + parallel GPU UBTree + SAM)**, including native UBTree support for `T > 0` with repeat/presence/frequency penalties and WDDM-safe `auto` quantization (`0 TDR` through `60k+` on both `kv=q4` & `kv=q8`)
- **`186.2 tok/s`** (`5.37 ms/tok`, `P=16`, `kv=q4` & `kv=q8`) **100% lossless batch-1 decode** (`NVFP4-All`, no MTP) via a 4-launch `216`-block persistent megakernel (`V=94..95, 16w/SIMD`) + exact 2-stage **`Q2→Q8` LM Head** (`0.207 ms`) + auto-`OVERLAP_GATE` + `WO=36` MALL tuning (**`176.3 t/s`** @512, **`158.9 t/s`** @4k, **`149.6–156.0 t/s`** @32k)
- **`140.2 tok/s`** (`q4`) / **`127.9 tok/s`** (`q8`) at `64k`, **`126.4 tok/s`** (`q4`) / **`106.5 tok/s`** (`q8`) at `128k`, & **`105.05 tok/s`** at **`256k` 100% resident** in 20 GB VRAM (full dense exact attention, zero offloading)
- **Lossless DFlash2 MTP across long context:** **`176.2 tok/s`** (`1.21×`, `q4`) / **`160.7 tok/s`** (`1.17×`, `q8`) at `60k`, **`175.4 tok/s`** (`q4`) / **`155.3 tok/s`** (`q8`) at `128k`, and **`126.6 tok/s`** at **`256k` resident** (`v0.32` baseline)
- **`76.5 tok/s`** at **`512k` resident** *(exact uncompressed KV4, `1,211 MiB` free on 20 GB w/ `INKLING_HOST_EMBED=1`)* & **`48.9 tok/s`** at **`1M`** *(experimental KV4 scan, `85.8%` of raw VRAM ceiling)*
- **Experimental PHOTON KV compression (temporarily disabled):** prototype `B=4/8` KV compression kernels remain in the codebase strictly as an **experimental format** (`INKLING_PHOTON_EXPERIMENTAL=1`) and are **temporarily disabled** due to **very high quality loss** ([status note](docs/HYBRID_DIAGONAL_PHOTON.md))
- **`6,359 tok/s`** WMMA prefill at `4k` (`batch=2048`; `6,627 t/s` w/ `batch=4096`), **`5,618 t/s` (`q4`) / `5,666 t/s` (`q8`)** at `32k`, **`4,937 t/s`** at `64k` (`+16%` on Windows WDDM, `0 TDR`), **`2,508 t/s`** at `128k`
- **100% standalone** — pure-Python GGUF tokenizer + multi-protocol HTTP API server (**OpenAI**, **Anthropic**, **Ollama**, **llama.cpp**), zero `llama.cpp` / `ggml` / PyTorch / rocBLAS runtime dependency
- **Multi-quantization first-class parity** — native GPU repacking, fused decode/prefill tails, `MaxB=4` verify, and **universal hybrid INT8 WMMA verify (`B=8..64`)** for **`NVFP4`**, **`IQ4_NL`**, **`Q5_K`**, **`Q8_0`**, and mixed-quant GGUFs (`UD-Q4_K_M`)

---

## Pure Custom HIP Engine (Zero External ML Frameworks)

Arcan's inference stack is **handwritten RDNA3 HIP C++**:
- **Native HIP runtime (`build/inkling_decode.dll`, `inkling_experts.dll`, `inkling_loop_controls.dll`, `inkling_dflash2.dll`)** calls only `amdhip64_6.dll` and custom Wave32 kernels — **no `llama.cpp`, no `ggml`, no PyTorch, no rocBLAS**, zero register spills (`Priv=0, VSp=0, SSp=0`) across all active decode, prefill, loop-control, verify, and DFlash2 kernels.
- **Native DFlash2 + UBTree Speculative Engine (`kernels/inkling_dflash2.hip.cpp`, `kernels/inkling_verify.hip.hpp`, `scripts/dflash2_spec.py`):** custom RDNA3 block-parallel draft model (`q4`/`q8` weights, `q8`/`bf16` codebook, `~1.30–1.72 ms/step` tree draft with shared zero-extra-VRAM `Q2/Q4→Q8` LM head), 4-wave parallel on-GPU **UBTree** tree builder (`df_ubtree_builder_kernel`, `V=50, 16w/SIMD, Priv=0`, **`0.030 ms`** selector at `B=16`, zero retraining), dynamic-topology tree verification (`inkling_session_verify_tree` with `uint16_t tree_mask[16]`, ancestor-indexed 4-tap `k/v/attn/ffn` ShortConvs, fused `W_o + attn_post_conv`, `16w/SIMD` `verify_moe_down_hybrid<NVFP4>`, WGP-aligned `31/63` global KV splits for `B=12/16`, 100% reuse of captured verify HIP Graphs, and `~20 µs` `settle_tree_rows`), SAM-inspired suffix extension (**SAM**), KV-aware Bayesian block-size selector, Hybrid Deep-Chain auto-switch, automatic `direct_fallback` floor protection, and lossless tree / Leviathan verification for `T > 0` including ancestor-path penalties (`inkling_dflash2_prep_verify_sample_tree`).
- **Pure-Python driver & tokenizer (`scripts/run_inkling.py`, `scripts/inkling_tokenizer.py`)** handles GGUF loading (`gguf` + `numpy`), `WeightArena` slab allocation, KV snapshot/restore, `o200k_base` / `inkling2` BPE tokenization, and the full `Inkling2` chat template (`reasoning_effort`, tool calls, system/user/assistant roles).
- **Multi-protocol HTTP server (`scripts/arcan_server.py`)** serves OpenAI, Anthropic, Ollama, and llama.cpp clients out of the box with prefix KV caching, incremental thinking/tool-call parsing, and full sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`).
- **Optional reference bridge (`scripts/inkling_reference.cpp`)** is strictly optional and only needed for Vulkan logit-parity cross-checking.

### Architecture & Kernel Highlights
- **Native RDNA3 (`gfx1100`) Wave32 WMMA FlashAttention, Prefill & Verify (`inkling_wmma.hip.hpp`, `inkling_verify.hip.hpp`):** explicit FP16 & INT8 Wave32 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` and `wmma_i32_16x16x16_iu8_w32`) with FP16 pre-scaled queries, full 4-block/WGP occupancy (`V=184, Priv=0`) on Q4/Q8 global prefill attention, non-temporal `load_coop_b` in `down_coop` (preventing L3 eviction of `parts_f16` and cutting `reduce_routes` 3–4×), and universal hybrid Scalar (`cnt<=4`) + INT8 WMMA (`cnt>=5`) MoE verification across `NVFP4`, `IQ4_NL`, `Q5_K`, and `Q8_0`.
- **4-Launch Persistent `216`-Block Decode Megakernel & Multi-Quant MoE Tails (`inkling_fused_tail.hip.hpp`, `inkling_experts.hip.cpp`, `inkling_megakernel.hip.hpp`):** on-GPU repacking of dense `Q8_0`/`BF16` projections (`Q8Tile16`) and top-8 routed experts (`MegaNVFP4Tile16`, `MegaIQ4Tile16`, `MegaQ5KTile16`, `Q8Tile16`, plus mixed `Q5_K`/`Q8_0`) across all 48 layer visits (24 physical blocks with a 3-pass looped 12-layer core). Persistent `216`-block (`6 blk/WGP`, `V=94..95, 16w/SIMD, Priv=0, VSp=0, SSp=0`) megakernels (`mega_local_run_plain_decode` / `mega_local_run_loop_decode`) collapse all 48 visits, 8 global layers, and 2 `prep_pass` stages into **4 total launches** (`can_mega_full` for `pos < 1008`), combining `512 B` LDS `UE4M3` LUT, `v_perm_b32(..., sel=8)` NVFP4/IQ4 unpack, `wgp_bal_bid_216` WGP-balanced bijection, `Q8×Q8 sudot4` routing, `MegaRunArgs` LDS scalar stashing (`SSp 14 → 0`), auto-`OVERLAP_GATE` (`pos <= 1024`), `buffer_gl1_inv` barriers, unified 2-deep FIFO prefetch, and MALL-tuned `WO=36` non-temporal `nt_moe`/`nt_wo` loads across all formats including `Q8_0`.
- **High-Bandwidth Paged `Q4` & `Q8` Hybrid KV Cache (`inkling_decode.hip.cpp`):** 40 local SWA (`window=1024`) `Q8`-quantized KV layers + 8 global paged `Q4` or `Q8` KV layers (`2,048` tokens/page, up to `512` pages = `1M` tokens). Global Q4 decode attention (`attend_decode_q4_far_exactwgp`, `V=186, Priv=0`, full 4 blk/WGP) combines zero-atomic static stride on short contexts (`<=32k`) with dynamic `atomicAdd` work-stealing on long contexts (`>=64k`), eliminating WGP tail imbalance (`full - tot = 0.063 ms` at `256k`). *(An experimental PHOTON KV compression prototype also exists in `inkling_photon.hip.hpp`, but is temporarily disabled by default due to very high quality loss.)*
- **Exact 2-Stage `Q2→Q8` LM Head, Zero-Copy Decode Loop & Hybrid Dispatch:** `INKLING_HEAD_BITS=2` (default, `144 MiB` shared shadow buffer reused by `B=1`, `Verify`, and `DFlash2` with `0 B` extra draft VRAM) screens the `200,058`-vocab in 2-bit and exact-reranks top candidates in `Q8Tile16`, cutting `B=1` LM Head + argmax from **`0.633 → 0.207 ms`** (`Verify head: 0.680 → 0.402 ms`, `DFlash2 head: 0.702 → 0.393 ms`, bit-exact argmax). Paired with 24-block 1-head zero-partial `LOCAL40` attention + non-overlapping `smem.att1` + deferred KV history updates (`144..151`), `inkling_prod_cons_barrier` + `s_sleep(0)`, direct 4-launch `fast_mega_direct` bypass of `hipGraphLaunch` for `pos < 1008`, multi-level HIP Graphs for longer contexts, Windows WDDM-safe LRU verify graph budgeting (`INKLING_VERIFY_MAX_SEGS=8`), and zero-copy `hipHostMallocMapped` step input + on-GPU argmax readout.

---

## Supported Models & Multi-Quantization Matrix (`v0.32`)

Arcan natively supports any **`Inkling-2-Mini` (`inkling2_loop`)** GGUF using per-layer combinations of `Q8_0` / `BF16` dense weights and `NVFP4`, `IQ4_NL`, `Q5_K`, or `Q8_0` MoE experts. All five models below were verified end-to-end on the same **`v0.32`** build (**RX 7900 XT 20 GB, Windows 11, ROCm 6.2, `kv=q4`, `SYS_TDR=0`**):

| Model Variant (`Inkling-2-Mini`) | GGUF Size | MoE Formats (`gate_up` / `down`) | Prefill `4k` | Prefill `32k` | Decode `64` | Decode `32k` | Decode `128k` | Decode `256k` | Verify `B4/B8/B12` | MTP Code (`T=0` / `T=0.6`) | Free VRAM |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`NVFP4-All`** | `14.52 GiB` | `NVFP4` / `NVFP4` | **`6,627 t/s`** | **`5,785 t/s`** | **`156.49 t/s`** | **`141.58 t/s`** | **`120.11 t/s`** *(best `120.59`)* | **`101.13 t/s`** *(best `101.33`)* | `10.55 / 12.87 / 14.52 ms` | **`286.2`** / **`265.2 t/s`** *(1.83×)* | `3,052 MiB` @ 256k |
| **`NVFP4-23`** | `14.99 GiB` | 23× `NVFP4` + 1× `Q8_0` | **`6,603 t/s`** | **`5,768 t/s`** | **`155.54 t/s`** | **`139.68 t/s`** | **`119.97 t/s`** *(best `120.47`)* | **`100.59 t/s`** *(best `100.93`)* | `10.60 / 12.89 / 14.68 ms` | **`274.0`** / **`265.6 t/s`** *(1.76×)* | `2,566 MiB` @ 256k |
| **`UD-Q4_K_M`** | `15.47 GiB` | `NVFP4 + Q5_K` / `NVFP4 + Q8_0` | **`6,567 t/s`** | **`5,757 t/s`** | **`154.36 t/s`** | **`139.22 t/s`** | **`119.40 t/s`** *(best `119.80`)* | **`100.13 t/s`** *(host emb)* | `10.62 / 12.96 / 14.81 ms` | **`278.3`** / **`243.7 t/s`** *(1.80×)* | `2,388 MiB` @ 256k |
| **`NVFP4`** | `16.42 GiB` | 20× `NVFP4` + 4× `Q8_0` | **`6,586 t/s`** | **`5,754 t/s`** | **`152.61 t/s`** | **`138.47 t/s`** | **`118.08 t/s`** *(best `118.65`)* | *fits w/ host emb* | `10.81 / 13.17 / 14.96 ms` | **`269.0`** / **`237.4 t/s`** *(1.76×)* | `2,210 MiB` @ 128k |
| **`IQ4_NL`** | `16.42 GiB` | 20× `IQ4_NL` + 4× `Q8_0` | **`6,524 t/s`** | **`5,715 t/s`** | **`153.14 t/s`** | **`138.97 t/s`** | **`118.81 t/s`** *(best `119.45`)* | *fits w/ host emb* | `10.71 / 12.93 / 14.67 ms` | **`276.5`** / **`237.1 t/s`** *(1.81×)* | `2,210 MiB` @ 128k |

> *Prefill measured with `batch=4096` (`ctx=36,864`); Verify `B4/B8/B12` measured on warm HIP Graphs (`Verify B32`: `25.04 ms` on `IQ4_NL`, `25.36 ms` on `NVFP4-All`); MTP Code measured on a fresh 1,024-token C++20 falling-sand/fluid physics simulation prompt (`DFlash2` stock `q8/bf16`, `T=0.0` greedy & `T=0.6` `top_p=0.95` exact Leviathan rejection sampling, peak 256-tok buckets up to `311–388 tok/s`). Notice `IQ4_NL` (`16.42 GiB`) matches or beats `NVFP4` (`16.42 GiB`) across **every** batch size (`B=1` through `B=32`) thanks to universal `MaxB=4` + hybrid INT8 WMMA verify.*

---

## Benchmarks (`v0.36` & `v0.32` Reference, RX 7900 XT 20 GB VRAM, Windows 11, ROCm 6.2)

- **Flagship Model:** `Inkling-2-Mini-NVFP4-All.gguf` (`14.52 GiB`, 24 physical layers × 3-pass looped core = 48 visits, 128 experts / top-8 routed, `vocab=200,058`) + official `Inkling-2-Mini-DFlash2` draft model.
- **Validation (`v0.36`):** **`0` active register spills (`Priv=0, VSp=0, SSp=0`) across 100% of active kernels in all 4 DLLs** (`inkling_decode.dll`: `608` kernels, `inkling_dflash2.dll`: `153`, `inkling_experts.dll`: `216`, `inkling_loop_controls.dll`: `89`; `mega_local_run <= 95 VGPR`), 100% bit-exact `Q2→Q8` LM-head argmax parity (`384/384` + `992/992` `Q4`/`Q8`/`32k`), DFlash2 `480/480` exact greedy parity & `16/16` shadow-head verify parity, UBTree `T>0 + penalties` `max_abs_diff = 9.54e-7`, `test_arcan_sampling.py` (`6/6`), and **`SYS_TDR=0`** across the entire `Q4` & `Q8` benchmark suite through `60k–256k`.

### 1. Lossless Persistent Megakernel Decode (`v0.36`, `NVFP4-All`, `16 .. 256k`, No MTP)

100% lossless dense exact attention (`Q2→Q8` exact rerank LM Head, auto-`OVERLAP_GATE`, `WO=36` MALL tuning, `chunk_sz` fix; **RX 7900 XT 20 GB, Windows 11, `SYS_TDR=0`**):

| Context (`P`) | `v0.32` `Q4` | `v0.35` `Q4` | **`v0.36` `Q4` (`ms/tok`)** | `v0.32` `Q8` | **`v0.36` `Q8` (`ms/tok`)** | Gain (`v0.32 → v0.36`, `Q4` / `Q8`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`16`** | `158.33 t/s` | `177.3 t/s`* | **`186.17 t/s`** (`5.371 ms`) | `159.09 t/s` | **`186.24 t/s`** (`5.369 ms`) | **`+27.8`** / **`+27.2 t/s` (`+17.5%`)** |
| **`512`** | `155.2 t/s` | `170.49 t/s` | **`176.30 t/s`** (`5.672 ms`) | `~156 t/s` | **`176.24 t/s`** (`5.674 ms`) | **`+21.1`** / **`+20.2 t/s`** |
| **`1,024`** | `152.65 t/s` | `161.91 t/s` | **`166.30 t/s`** (`6.013 ms`) | `154.79 t/s` | **`167.96 t/s`** (`5.954 ms`) | **`+13.7`** / **`+13.2 t/s`** |
| **`2,048`** | `150.54 t/s` | `160.18 t/s` | **`163.54 t/s`** (`6.115 ms`) | `153.43 t/s` | **`166.85 t/s`** (`5.993 ms`) | **`+13.0`** / **`+13.4 t/s`** |
| **`4,096`** | `149.69 t/s` | `155.38 t/s` | **`158.85 t/s`** (`6.295 ms`) | `150.37 t/s` | **`158.26 t/s`** (`6.319 ms`) | **`+9.2`** / **`+7.9 t/s`** |
| **`8,192`** | `148.75 t/s` | `153.89 t/s` | **`157.13 t/s`** (`6.364 ms`) | `147.36 t/s` | **`153.11 t/s`** (`6.531 ms`) | **`+8.4`** / **`+5.8 t/s`** |
| **`16,384`** | `146.25 t/s` | `150.91 t/s` | **`153.93 t/s`** (`6.496 ms`) | `141.32 t/s` | **`152.65 t/s`** (`6.551 ms`) | **`+7.7`** / **`+11.3 t/s`** |
| **`32,768` (`32k`)** | `141.58 t/s` | `146.67 t/s` | **`149.59–155.97 t/s`**† | `135.53 t/s` | **`142.67–149.72 t/s`**† | **`+8.0..+14.4`** / **`+7.1..+14.2 t/s`** |
| **`65,536` (`64k`)** | `134.07 t/s` | `139.63 t/s` | **`140.17 t/s`** (`7.134 ms`) | `121.89 t/s` | **`127.92 t/s`** (`7.817 ms`) | **`+6.1`** / **`+6.0 t/s`** |
| **`131,072` (`128k`)** | `121.03 t/s` | `125.38 t/s` | **`126.38 t/s`** (`7.913 ms`) | `103.24 t/s` | **`106.50 t/s`** (`9.390 ms`) | **`+5.4`** / **`+3.3 t/s`** |
| **`262,144` (`256k`)** | `101.32 t/s` | `104.50 t/s` | **`105.05 t/s`** (`9.519 ms`) | *(>20 GB)* | *(>20 GB)* | **`+3.7 t/s`** (`100%` resident) |

> *\*`v0.35` `P=16` was `177.28 t/s` (`kv=q8`). †`32k` lower bound from resident sweep (`bench_arcan.py`), upper bound (`155.97 t/s Q4` / `149.72 t/s Q8`) from warm isolated `N=64` decode. 10-ns X-Ray GPU breakdown at `P=16` (`5.371 ms` = `186.17 t/s`): `QKV` `0.937 ms`, `Gate||Attn16` `0.649 ms`, `Gate+Up` `1.571 ms`, `Down+Wo (WO=36)` `1.168 ms`, `Glue+Ctrl+Rtr` `0.673 ms`, `LM Head Q2+Q8rr` **`0.207 ms`** (down from `0.633 ms` in `v0.32` and `0.339 ms` in `v0.35`). On `UD-Q4_K_M` and `IQ4_NL`, `v0.35+` persistent megakernel lifts `P=64` to `168.81 t/s` and `167.86 t/s` respectively.*

---

### 2. WMMA Prefill & Multi-Turn Append (`v0.36`, Windows 11 WDDM, `0 TDR`)

Zero-spill `DB=2` (`smem.kv[2]`) in `Q8 far_iu8`, overlapped K+V loads in `Q4/Q8 far_f16`, 32-bit `a_off` in MoE `gate_coop`, and VRAM-aware `batch=2048` WDDM pacing (removing the old `bs=512`/`256` cap and `sleep()` yields on Windows):

| Context | Prefill `v0.36` `Q4` (`batch=2048`) | Prefill `v0.36` `Q8` (`batch=2048`) | Append `+1024` (`Q4`) | Append `+512` (`Q4`) | Append `+256` (`Q4`) |
|---:|---:|---:|---:|---:|---:|
| **`0 → 4k`** | **`6,359.4 t/s`** (`0.644 s`)* | — | `4,954.5 t/s` | `4,726.2 t/s` | `3,660.5 t/s` |
| **`16k`** | **`6,027.7 t/s`** (`2.718 s`) | — | `4,374.1 t/s` | `4,243.8 t/s` | `3,049.7 t/s` |
| **`32k`** | **`5,617.7 t/s`** (`5.833 s`, **`+4.1%`**) | **`5,666.4 t/s`** (`5.783 s`, **`+4.8%`**) | `3,838.7 t/s` | `3,767.5 t/s` | `2,736.1 t/s` |
| **`64k`** | **`4,937.2 t/s`** (`13.27 s`, **`+16%`** vs Win `v0.35`) | — | `3,226.4 t/s` | `3,113.8 t/s` | `1,729.3 t/s` |
| **`128k`** | **`2,507.9 t/s`** (`52.27 s` @ `bs=256`, **`+12.4%`**) | — | `2,016.5 t/s` | `1,992.5 t/s` | `1,902.1 t/s` |

> *\*With explicit `batch=4096` (`pos + total < 16384`), `4k` single-shot prefill reaches **`6,627 tok/s`** (`0.624 s`).*

---

### 3. Lossless DFlash2 + UBTree + SAM Speculative Decoding (`v0.36` & `v0.32` Scaling)

#### 3.1 `v0.36` Kernel Wins & End-to-End (`NVFP4-All`, default `wq=auto/cbq=auto → q4/q8`, `0 TDR`)

- **Draft & UBTree (`P=2048`):** shared `Q2/Q4` LM head (`0.702 → 0.393 ms`, `0 B` extra VRAM), 4-wave parallel `df_ubtree_builder_kernel` (`V=50, 16w`, selector `B=16`: **`0.268 → 0.030 ms`**), full tree draft **`1.302 / 1.454 / 1.614 ms`** (`wq=q4`, `B=8/12/16`) and **`1.517 / 1.608 / 1.720 ms`** (`wq=q8`).
- **Verify XRAY (`B=4/8/12/16`):** `verify head` **`0.680 → 0.402 ms`**, fused `W_o + post_conv` **`1.455 → 1.340 ms`**, `verify_moe_down_hybrid<NVFP4>` **`98 → 90 VGPR (16w/SIMD)`**, and WGP-aligned `31/63` global KV splits (`B=12/16`):
  - **`Q4` `P=75`**: `10.90 / 13.07 / 14.91 / 15.92 ms` | **`Q4` `P=32k`**: `13.26 / 15.11 /` **`17.33 (-0.43)`** `/` **`18.61 (-0.20) ms`**
  - **`Q8` `P=75`**: `10.86 / 12.84 / 14.61 /` **`15.55 (-0.67) ms`** | **`Q8` `P=32k`**: **`13.57 (-0.66)`** `/ 15.50 /` **`18.36 (-0.20)`** `/` **`19.37 (-0.42) ms`**
- **End-to-End (`N=256`, isolated WDDM-safe runs, `wq=auto/cbq=auto → q4/q8`, `0 TDR`):**

| Benchmark (`v0.36`, `NVFP4-All`) | `P` | `Q4` `B=1` | **`Q4` MTP (`tau`, speedup)** | `Q4` Free VRAM | `Q8` `B=1` | **`Q8` MTP (`tau`, speedup)** | `Q8` Free VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Python AVL Tree (`T=0.0`)** | 54 | `176.43 t/s` | **`410.67 t/s`** (`7.97`, **`2.33×`**)* | `4,498 MiB` | `179.19 t/s` | **`347.25 t/s`** (`6.89`, **`1.94×`**) | `4,508 MiB` |
| **C++20 SPSC Ring (`T=0.0`)** | 66 | `178.32 t/s` | **`270.52 t/s`** (`4.81`, **`1.52×`**) | `4,498 MiB` | `177.61 t/s` | **`258.28 t/s`** (`4.47`, **`1.45×`**) | `4,484 MiB` |
| **C++20 SPSC Ring (`T=0.6`, `top_p=0.95`)** | 66 | — | **`256.14 t/s`** (`4.47`) | `4,474 MiB` | — | **`264.53 t/s`** (`4.72`) | `4,459 MiB` |
| **Hard C++20 Prompt (`T=0.0`, prose/design)** | 75 | `178.03 t/s` | **`203.53 t/s`** (`2.80`, **`1.14×`**) | `4,498 MiB` | `176.93 t/s` | **`197.84 t/s`** (`2.90`, **`1.12×`**) | `4,520 MiB` |
| **Long Context `32k` (`T=0.0`)** | 32,768 | `153.43 t/s` | **`159.67 t/s`** (`2.80`, **`1.04×`**) | `3,815 MiB` | `147.25 t/s` | **`154.85 t/s`** (`2.65`, **`1.05×`**) | `3,556 MiB` |
| **Long Context `60k` (`T=0.0`)** | 60,000 | `146.15 t/s` | **`176.21 t/s`** (`3.40`, **`1.21×`**) | `4,050 MiB` | `137.27 t/s` | **`160.65 t/s`** (`3.15`, **`1.17×`**) | `3,603 MiB` |

> *\*Post-rebuild Python AVL smoke (`N=160`) reached **`424.65 tok/s`** (`tau=8.37`); `T=0` C++ code suite (`Track 2`) reached **`294.6 tok/s`** (`+12.3%` vs `262.3`) and `T=0.7` with repeat/presence/frequency penalties jumped **`136.4 → 146.5 tok/s` (`+7.4%`)** via native on-GPU UBTree ancestor-path penalties (`inkling_dflash2_prep_verify_sample_tree`, `max_abs_diff = 9.54e-7`).*

#### 3.2 Full Context MTP Scaling Reference (`v0.32`, `16 .. 256k`, `kv=q4` & `kv=q8`)

Measured end-to-end on real code-corpus prefix + Python/Dijkstra completion (`T=0.0`, `160` tokens, `NVFP4-All`):

| Prefix | `kv=q4` Real Prefill (GPU) | `kv=q4` `B=1` | **`kv=q4` MTP (`tau`, speedup)** | `kv=q4` Free VRAM (`MTP`) | `kv=q8` `B=1` | **`kv=q8` MTP (`tau`, speedup)** | `kv=q8` Free VRAM (`MTP`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16`** | `35.7 ms` (`448 t/s`) | `158.18 t/s` | **`232.48 t/s`** (`4.02`, `1.47×`) | `4,528 MiB` | `157.62 t/s` | **`279.64 t/s`** (`4.71`, `1.77×`) | `4,514 MiB` |
| **`512`** | `118.7 ms` (`4,312 t/s`) | `155.23 t/s` | **`246.64 t/s`** (`4.54`, `1.59×`) | `4,528 MiB` | — | — | — |
| **`1,024`** | `187.6 ms` (`5,459 t/s`) | `152.80 t/s` | **`229.88 t/s`** (`4.30`, `1.50×`) | `4,528 MiB` | `154.14 t/s` | **`229.96 t/s`** (`4.30`, `1.49×`) | `4,514 MiB` |
| **`4,096`** | `0.680 s` (`6,028 t/s`) | `148.29 t/s` | **`234.05 t/s`** (`4.54`, `1.58×`) | `4,492 MiB` | `150.44 t/s` | **`257.83 t/s`** (`5.35`, `1.71×`) | `4,449 MiB` |
| **`16,384`** | `2.931 s` (`5,591 t/s`) | `145.44 t/s` | **`234.83 t/s`** (`4.76`, `1.61×`) | `4,384 MiB` | `140.99 t/s` | **`237.27 t/s`** (`4.97`, `1.68×`) | `4,254 MiB` |
| **`32,768` (`32k`)** | `6.485 s` (`5,053 t/s`) | `140.12 t/s` | **`232.24 t/s`** (`4.85`, `1.66×`) | `4,240 MiB` | `134.50 t/s` | **`209.56 t/s`** (`4.57`, `1.56×`) | `3,994 MiB` |
| **`65,536` (`64k`)*** | `18.99 s` (`3,451 t/s`) | `132.06 t/s` | **`178.03 t/s`** (`4.63`, `1.35×`) | `3,837 MiB` | `121.44 t/s` | **`174.83 t/s`** (`4.57`, `1.44×`) | `3,359 MiB` |
| **`131,072` (`128k`)*** | `58.76 s` (`2,231 t/s`) | `119.31 t/s` | **`175.38 t/s`** (`4.35`, `1.47×`) | `3,261 MiB` | `101.87 t/s` | **`155.30 t/s`** (`4.10`, `1.52×`) | `2,307 MiB` |
| **`262,144` (`256k`)*** | `254.27 s` (`1,031 t/s`) | `98.79 t/s` | **`126.63 t/s`** (`3.64`, `1.28×`) | **`2,453 MiB`** | — | *(exceeds 20 GB in `q8`)* | — |

> *\*`64k`, `128k`, and `256k` run in isolated fresh processes, so their `MTP` numbers include one-time cold verify graph capture; in warm multi-turn server sessions, steady-state `MTP` at `256k` reaches `131–177 tok/s` on coding tasks. `NVFP4-23` (`14.99 GiB`) also runs `16..256k` 100% resident without `host_mapped` (`169.0 tok/s` @128k `q8/bf16` with `2,764 MiB` free; `125.8 tok/s` @256k `q4/q8` with `1,967 MiB` free).*

#### Cold-Start Creative Coding & Reasoning (`NVFP4-23`, `1,024` tokens, `B=1 = 154.2 t/s`)
- **True Cold C++20 Falling-Sand/Fluid Physics Sim (`0` warmup, `T=0.0`):** **`266.7 tok/s`** (`1.73×`, `TTFT = 97.7 ms`, `tau = 6.06`, peak bucket **`332.0 tok/s`**; warm rerun: `267.5 tok/s` — cold capture overhead `< 0.5%` over 1k tokens).
- **C++20 Falling-Sand Sim (`T=0.6`, exact Leviathan rejection sampling):** **`309.9 tok/s`** (`2.01×`, `TTFT = 65.1 ms`, `tau = 6.45`, peak bucket **`414.1 tok/s`**).
- **HTML5 Canvas Game *BeltCraft* (`T=0.0` / `T=0.6`):** **`261.5 tok/s`** (`1.70×`, peak `312.6`) / **`243.8 tok/s`** (`1.58×`, peak `306.0`).
- **Mixed Polish Intro → C++17 Ecosystem Sim (`T=0.0` / `T=0.6`):** **`217.0 tok/s`** (`1.41×`) / **`213.0 tok/s`** (`1.38×`, `direct_fallback` holds `154.8–165.1 t/s` during Polish intro, then jumps to **`279–365 tok/s`** in C++17).
- **Chain-of-Thought Reasoning (`reasoning_effort=0.5`, all 5 models × `T=0/0.6`):** **`10/10` faster than `B=1`** even during free-form thinking prose (`1.02×–1.14×`: `155–176 tok/s`, zero slowdown below `B=1`), jumping to `205–310+ tok/s` once code emission begins.
- **Zero-Training Native GPU UBTree + Depth Calibration (`INKLING_DFLASH2_TREE=1`, default on; `lam_decay=0.85`, `cal_temp=1.25`):** expands the stock DFlash2 candidate selector into a dynamic `B=4/8/12/16` speculative token tree on-GPU (`~20 µs` tree settle, zero extra verify HIP Graphs or VRAM) while keeping pure SAM (`B=8..64`) and Hybrid Deep-Chain active:
  - **Reasoning (`T=0.6`, 3-seed avg, `NVFP4-23 kv=q4`):** **`364.4–372.5 tok/s`** (`tau = 7.13–7.28`, **`+5.3%` to `+31.0%`** over linear DFlash2 `284.4–346.0 tok/s`).
  - **English Prose (`T=0.0` / `T=0.6`, `B=1 = 155 t/s`):** **`158.8–162.0 tok/s`** / **`156.5 tok/s`** (**`+7.5%` to `+11.4%`** over linear, breaking `B=1` even at `T=0.6`); **Polish Prose (`T=0.0`):** **`153.3–154.2 tok/s`** (**`+6.6–6.9%`** over linear, matching `B=1`).
  - **Hard C++20 Lock-Free SPSC (`T=0.0`):** **`190.9 tok/s`** adaptive (**`+7.9%`** over linear `176.9 t/s`; fixed `UB-B8` reaches **`206.4 tok/s`**, `tau = 3.59`, **`+27.8%`**).
  - **Long-Context EN Prose (`128k` `NVFP4-23` / `256k` `NVFP4-All` resident, `kv=q4`):** **`124.9 tok/s`** at `128k` (`tau = 2.22`, **`+9.1%`** over linear `114.5 t/s`); **`99.2 tok/s`** (`T=0.0`) / **`94.8 tok/s`** (`T=0.6`) at `256k` (`2,501–2,525 MiB` free VRAM, `+1.5%` over linear, `SYS_TDR=0`).

---

### 4. PHOTON KV Compression (Experimental — Temporarily Disabled)

> **Temporarily disabled:** PHOTON KV-cache compression is an **experimental format** and has been **temporarily disabled by default** because it exhibits **very high quality loss** in real-world generation. All previously reported PHOTON benchmark, perplexity, and NIAH results have been removed.
>
> For long-context inference, use Arcan's exact uncompressed `Q4` or `Q8` paged KV cache (`128k–256k` resident on 20 GB VRAM, `512k` resident with `INKLING_HOST_EMBED=1`). The experimental kernels remain gated behind `INKLING_PHOTON_EXPERIMENTAL=1` for R&D only — see [`docs/HYBRID_DIAGONAL_PHOTON.md`](docs/HYBRID_DIAGONAL_PHOTON.md).

---

### 5. Experimental Exact Long Context (`512k` & `1M`, `kv=q4`, Uncompressed)

Arcan's paged KV allocator (`kMaxKvPages = 512 × 2,048 = 1,048,576`) and multi-level HIP Graphs natively support contexts up to **1M tokens**. On a **20 GB RX 7900 XT**, `512k` fits **100% resident** with `INKLING_HOST_EMBED=1` (offloading only `token_embd.weight` = `0.48 GiB`, zero decode penalty), while `1M` requires a **24 GB+ GPU** (e.g., RX 7900 XTX) for full residency and is benchmarked on 20 GB via a `1.2 GiB` KV4 ring (`15×` larger than the 80 MB L3 Infinity Cache):

| Experimental Context | Mode (`NVFP4-All`, `kv=q4`) | Decode (HIP Graph) | Decode (Direct) | Total Data / Token | Avg. Full-Token BW (% of `764.1 GB/s`) | VRAM Budget (20 GB vs 24 GB GPU) |
|---:|---|---:|---:|---:|---:|---|
| **`524,288` (`512k`)** | **100% Resident** (`INKLING_HOST_EMBED=1`) | **`76.46 tok/s`** (`13.08 ms`) | **`76.14 tok/s`** (`13.13 ms`) | `8.58 GB` | **`656.0 GB/s` (`85.9%`)** | `4.60 GiB` KV4 — **fits 20 GB (`1,211 MiB` free)** / `~5 GiB` free on 24 GB |
| **`1,048,576` (`1M`)** | **Decode-only KV4 Ring** (`1.2 GiB` ring) | **`48.90 tok/s`** (`20.45 ms`) | **`48.87 tok/s`** (`20.46 ms`) | `13.41 GB` | **`655.8 GB/s` (`85.8%`)** | `9.08 GiB` KV4 — exceeds 20 GB (~`23.2 GiB` total); **resident on 24 GB+ GPU** |

---

### 6. Apples-to-Apples Evolution: `v0.1 → v0.2 → v0.32 → v0.35` (`IQ4_NL`, `kv=q8` & `kv=q4` + MTP)

Measured on the exact same `Inkling-2-Mini-IQ4_NL.gguf` (`16.42 GiB`) from the initial public release (`6046da4`):

| Metric (`IQ4_NL`) | v0.1 (`6046da4`, `q8`) | v0.2 (`46cdfb9`, `q8`) | **v0.32 (`q8`)** | **v0.32 (`q4` + MTP)** | Total Gain (`v0.1 → v0.32`) |
|---|---:|---:|---:|---:|---:|
| Short decode (`P=16`) | `144.65 tok/s` | `151.41 tok/s` *(Dir: `152.06`)* | **`155.20 tok/s`** *(Dir: `155.43`)* | **`276.5 tok/s`** *(MTP `T=0`, `T=0.6`: `237.1`)* | **`+7.3%`** (`B=1`) / **`+91.2%`** (`MTP`) |
| `4k` prefill / decode | `4,859` / `135.10 t/s` | `6,369` / `145.69 t/s` | **`6,517`** / **`147.77 t/s`** | `6,524` / **`153.14 t/s`** (`@64`) | **`+34.1%`** PF / **`+9.4%`** Dec |
| `32k` prefill / decode | `4,119` / `122.55 t/s` | `5,696` / `129.05 t/s` | **`5,734`** / **`133.05 t/s`** | `5,715` / **`138.97 t/s`** (`q4`) | **`+39.2%`** PF / **`+8.6%` (`+13.4% q4`)** |
| `128k` resident decode | *OOM* | `117.81 tok/s` (`q4`) | *fits in 20 GB* | **`118.81–119.45 tok/s`** (`2,210 MiB` free) | **`+1.0–1.6 t/s`** vs `v0.2` |
| Free VRAM at `32k` (`kv=q8`) | `1,490 MiB` | `2,831 MiB` | **`2,911 MiB`** | **`3,074 MiB`** (`q4`) | **`+1,421 MiB`** headroom |
| 1st decode step (Graph capture) | `3,038 ms` | `~13.3 ms` | **`~17.8 ms`** | **`~98 ms` TTFT** *(cold MTP)* | **`~170×`** faster than `v0.1` |

> **`v0.35` leap on the same `IQ4_NL` (`16.42 GiB`) model:** the 4-launch persistent decode megakernel + exact 2-stage `Q4→Q8` LM Head pushes lossless `B=1` decode (`kv=q4`, `P=64`) from `153.14` → **`167.86 tok/s`** (**`+9.6%` vs `v0.32`**, **`+16.0%` vs `v0.1`**; see Section 1 for full `v0.35` `NVFP4-All` `177.3 tok/s` and `UD-Q4_K_M` `168.8 tok/s` results).

---

### 7. 10-ns Hardware X-Ray Roofline at `256k` (`v0.32`, `NVFP4-All`, `kv=q4`)

**10-ns GPU hardware clock breakdown at `pos = 262,016..262,088` (`256k`, `NVFP4-All`, `kv=q4`, `3,052 MiB` free):**

| Decode Stage (per token, 48 visits) | Time (ms) | Share | Notes / Effective Bandwidth |
|---|---:|---:|---|
| `Q4FAR8` (8× global KV4 scan + merge) | **`3.251 ms`** | `32.9%` | `2.41 GB` KV4; inner loop `3.114 ms`, `tot=3.188 ms`, **`full-tot = 0.063 ms`** via dynamic work-stealing |
| `LOOP24` (24× fused looped-core tails) | **`1.866 ms`** | `18.9%` | `W_o` + `ffn_read` + Q8 ctrl + Q8 router + `Gate/Up` + `Down` + next Q8 ctrl |
| `PLAIN24` (24× fused non-looped tails) | **`1.714 ms`** | `17.4%` | `W_o` + `ffn_read` + Q8 router + `Gate/Up` + `Down` + next `depth_read` |
| `LOCAL40` (40× fused QKV + SWA-1024 Q8 attn) | **`1.480 ms`** | `15.0%` | `qkv`: `1.193 ms` (double-buffered `qkv_partials`), local SWA attention: `0.287 ms` (`-0.03 ms` vs `v0.2`) |
| `LM Head + Argmax` (`200,058` vocab) | **`0.638 ms`** | `6.5%` | `Q8Tile16` NT GEMV + on-GPU reduction (`~761 GB/s`) |
| `Global QKV + Near8` (8× fused) | **`0.340 ms`** | `3.4%` | `fused_qkv_global_near_q4_decode<<<126, 256>>>` (`V=71, Priv=0`) |
| `PrepPass` (2× fused loop-pass init + `ip=6` ctrl) | **`0.047 ms`** | `0.5%` | `prepare_pass_fused_q8_decode<2>` (`V=92, Priv=0`) |
| Graph dispatch gaps + WDDM sync + `embed0` | **`0.534 ms`** | `5.4%` | Zero-copy `hipHostMallocMapped` step & argmax + fused `embed_and_layer0_q8` |
| **Total (`256k` token, `6.17 GB` VRAM traffic)** | **`9.870 ms`** | **`100%`** | **`101.32 tok/s` — `625.1 GB/s` (`81.8%` of `764.1 GB/s` raw GDDR6)** |

---

## Requirements

- **GPU:** AMD RDNA3 (`gfx1100`, e.g., Radeon RX 7900 XT 20 GB / RX 7900 XTX 24 GB)
- **OS & Drivers:** Windows 11 + AMD ROCm 6.2 (`amdhip64_6.dll`, `hipcc`)
- **Build Tools:** Visual Studio 2022 (`vcvars64.bat` / Build Tools for Windows)
- **Python:** 3.10+ with `numpy>=1.26`, `gguf>=0.10`, `regex>=2023.10`
- **Model Weights:** Any `Inkling-2-Mini` (`inkling2_loop`) GGUF (`NVFP4-All`, `NVFP4-23`, `UD-Q4_K_M`, `NVFP4`, `IQ4_NL`, `Q5_K`, `Q8_0`), plus optional `Inkling-2-Mini-DFlash2` draft weights for MTP speculative decoding.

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
This auto-detects Visual Studio 2022 (`vcvars64.bat`) and ROCm `hipcc` (`%HIP_PATH%` or `PATH`) and compiles all 4 DLLs:
- `build\inkling_experts.dll`
- `build\inkling_loop_controls.dll`
- `build\inkling_decode.dll`
- `build\inkling_dflash2.dll`

Optional build overrides: `INKLING_ARCH` (default `gfx1100`), `INKLING_HIPCC`, `VCVARS`.

### 3. Generate Text Directly from CLI (`--prompt`, Zero `llama.cpp`)
```powershell
$env:INKLING_MODEL = "path\to\Inkling-2-Mini-NVFP4-All.gguf"

# Direct prompt generation using built-in pure-Python InklingTokenizer + KV4
python scripts\run_inkling.py --kv-type q4 --context 32768 --prompt "Explain RDNA3 Wave32 WMMA in 3 sentences." --generate 128

# Lossless DFlash2 MTP + SAM speculative generation (Python API)
python -c "from pathlib import Path; import sys; sys.path.insert(0, 'scripts'); from run_inkling import Decoder; from inkling_tokenizer import InklingTokenizer; from dflash2_spec import DFlash2Draft; m=Path(r'path\to\Inkling-2-Mini-NVFP4-All.gguf'); d=Path(r'path\to\Inkling-2-Mini-DFlash2'); tk=InklingTokenizer(m); ids=tk.encode(tk.apply_chat_template([{'role':'user','content':'Write a C++20 ring buffer.'}], reasoning_effort=0.0), parse_special=True); dec=Decoder(m, context=8192, kv_type='q4'); df=DFlash2Draft(d, dec); out=df.generate_speculative(ids, max_new_tokens=256, temperature=0.0); print(f\"{out['tok_s']:.1f} tok/s (tau={out['tau']:.2f})\")"

# Experimental 512k exact uncompressed resident context on 20 GB VRAM (1M on 24 GB+ GPUs)
$env:INKLING_HOST_EMBED = "1"
python scripts\run_inkling.py --kv-type q4 --context 524288 --prompt "Hello from 512k exact context!" --generate 64
```

### 4. Multi-Protocol HTTP API Server (`OpenAI` / `Anthropic` / `Ollama` / `llama.cpp`)
```powershell
# Standard B=1 serving (kv=q4 for 64k-256k resident context)
python scripts\arcan_server.py --model path\to\Inkling-2-Mini-NVFP4-All.gguf --kv-type q4 --context 65536 --port 8080

# Lossless DFlash2 MTP + SAM speculative serving (2-3x faster, real-time SSE/NDJSON + multi-turn prefix KV cache)
python scripts\arcan_server.py --model path\to\Inkling-2-Mini-NVFP4-All.gguf --draft path\to\Inkling-2-Mini-DFlash2 --kv-type q4 --context 65536 --port 8080
```
Supported endpoints:
- **OpenAI:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`
- **Anthropic:** `POST /v1/messages`
- **Ollama:** `GET /api/version`, `GET /api/tags`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`
- **llama.cpp / Health:** `POST /completion`, `GET /health`, `GET /props`, `GET /slots`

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
| `INKLING_PHOTON` | **[EXPERIMENTAL / TEMPORARILY DISABLED — high quality loss]** Path to experimental PHOTON `.safetensors` weights (`--photon`; requires `INKLING_PHOTON_EXPERIMENTAL=1`) | unset |
| `INKLING_PHOTON_EXPERIMENTAL` | Explicit opt-in (`1`) to unlock temporarily disabled experimental PHOTON KV compression (very high quality loss) | `0` |
| `INKLING_PHOTON_KEEP_EXACT` | **[EXPERIMENTAL]** Comma-separated global physical layers kept 1:1 uncompressed when `INKLING_PHOTON_EXPERIMENTAL=1` | auto / unset |
| `INKLING_PHOTON_FORCE_DENSE` | **[EXPERIMENTAL]** Force dense `1024×(B·1024)` PHOTON compressor path instead of block-diagonal fast path (`1`/`0`) | `0` |
| `INKLING_LOCAL_Q8` | Store 40 local SWA-1024 KV layers in `Q8` (`1`) vs `FP16` (`0`) | `1` |
| `INKLING_HOST_EMBED` | Offload `token_embd.weight` (`0.48 GiB`) to host-mapped RAM (`1`/`0`/auto) | auto |
| `INKLING_HOST_HEAD` | Experimental: offload `output.weight` to host-mapped RAM (Linux 24 GB `1M`) | `0` |
| `INKLING_Q4_FAR_SPLITS` | Override global Q4 attention split count (`1` ≤1k, `12` ≤4k, `21` ≤16k, `42` >16k) | auto |
| `INKLING_DFLASH2_DRAFT` | Default DFlash2 draft directory path for `arcan_server.py --draft` | unset |
| `INKLING_DFLASH2_WQUANT` | DFlash2 draft weight quantization (`q8`, `q4`, `auto`: `q4` on ≤20 GB Windows WDDM, `q8` when ≥5.8 GiB headroom / Linux) | `auto` |
| `INKLING_DFLASH2_CBQUANT` | DFlash2 draft codebook quantization (`bf16`, `q8`, `auto`: `q8` on ≤20 GB Windows WDDM, `bf16` when ≥5.8 GiB headroom / Linux) | `auto` |
| `INKLING_DFLASH2_TREE` | Enable zero-training on-GPU UBTree speculative decoding (`1`=enabled, `0`=linear DFlash2) | `1` |
| `INKLING_UBTREE_LAM_DECAY` | UBTree Depth Calibration bigram decay (`λ_i = decay^i`, `0.0..1.0`) | `0.85` |
| `INKLING_UBTREE_CAL_TEMP` | UBTree Depth Calibration softmax temperature for tree probability calibration | `1.25` |
| `INKLING_UBTREE_MAX_BRANCH` | Maximum children pushed per expanded UBTree node (`1..16`) | `8` |
| `INKLING_VERIFY_MOE_WMMA` | Hybrid INT8 WMMA MoE verify (`0`=scalar, `1`=WMMA for `B>=8`, `2`=always) | `1` |
| `INKLING_VERIFY_HEAD_WMMA` | WMMA LM-Head verify threshold (`3`=WMMA for `B>=4`) | `3` |
| `INKLING_VERIFY_MAX_SEGS` | Windows PAL verify graph segment cap (`2..12`) | `8` |
| `INKLING_HEAD_BITS` | Exact 2-stage LM-head screening width (`2`: `144 MiB` `Q2→Q8`, `4`: `259 MiB` `Q4→Q8`, `8`/`0`: exact `Q8` single-stage) | `2` |
| `INKLING_OVERLAP_GATE` | Overlap gate projection with local SWA attention in decode megakernel (`auto`: `pos <= 1024`, `1`/`0`) | auto |
| `INKLING_MALL_WO_MB` | MALL L3 working-set cap (MiB) for `W_o` non-temporal load policy | `36` |
| `INKLING_MEGA_RUN` | Enable `216`-block persistent local-run decode megakernels (`1`/`0`) | `1` |
| `INKLING_MEGA_FULL` | Enable 4-launch full-model decode megakernel + direct dispatch for `pos < 1008` (`1`/`0`) | `1` |
| `INKLING_FUSE_QKV_GLOBAL` | Fuse global `QKV + near_split8` (`126`-block kernel) | `1` |
| `INKLING_FUSE_QKV_LOCAL` | Fuse local `QKV + SWA-1024` attention (`84`-block kernel) | `1` |
| `INKLING_XRAY_DECODE` | Enable 10-ns hardware clock per-stage decode profiling (`1`/`0`) | `0` |
| `INKLING_WDDM_YIELD_MS` | Optional explicit inter-chunk yield (ms) on Windows WDDM | adaptive |
| `INKLING_GGUF_SOURCE` | Local `gguf-py` path override if `gguf` is not pip-installed | unset |
| `INKLING_ARCH` | `--offload-arch` passed to `hipcc` in `build-inkling.cmd` | `gfx1100` |
| `ARCAN_API_KEY` | Optional Bearer / `x-api-key` auth token for `arcan_server.py` | unset |

> **VRAM guidelines (RX 7900 XT 20 GB, Windows 11):**
> - Up to **`256k` resident (Plain `B=1` & DFlash2 MTP):** use `--kv-type q4` (`NVFP4-All` leaves **`~3.0 GiB` free** in `B=1` / **`~2.45 GiB` free** during `MTP`; `NVFP4-23` leaves **`~2.57 GiB`** in `B=1` / **`~1.97 GiB`** during `MTP`).
> - Up to **`128k` resident in `kv=q8` (Plain `B=1` & DFlash2 MTP):** `NVFP4-All` leaves **`~3.21 GiB` free** in `B=1` / **`~2.31 GiB` free** during `MTP`.
> - **`512k` exact uncompressed (experimental):** use `NVFP4-All` + `--kv-type q4` + `INKLING_HOST_EMBED=1` (`~1.21 GiB` free VRAM).
> - **`1M` resident (experimental):** requires a **24 GB+** GPU (e.g. RX 7900 XTX) with `kv=q4` and host-mapped embedding/head.

---

## Repository Layout

```text
Arcan/
├── docs/
│   └── HYBRID_DIAGONAL_PHOTON.md          # Experimental PHOTON KV compression status note (temporarily disabled — high quality loss)
├── kernels/
│   ├── inkling_decode.h / .hip.cpp        # Session, paged Q4/Q8 KV, WMMA prefill, fused QKV+Attn, HIP Graphs, argmax, verify dispatch
│   ├── inkling_photon.hip.hpp             # Experimental PHOTON (B=4/8) KV compression kernels (temporarily disabled by default)
│   ├── inkling_verify.hip.hpp             # Multi-token & UBTree verify (B=4..64), MaxB=4 & universal hybrid INT8 WMMA MoE, tree KV/conv settle
│   ├── inkling_dflash2.h / .hip.cpp       # Native RDNA3 DFlash2 + on-GPU UBTree draft model (q8/q4 weights, bf16/q8 KV, ~2 ms/step)
│   ├── inkling_experts.h / .hip.cpp       # Multi-quant (NVFP4/IQ4_NL/Q5_K/Q8_0) MoE repack, GEMV & WMMA prefill (ntload coop)
│   ├── inkling_loop_controls.h / .hip.cpp # Looped-core gate/forget/shortconv controllers (decode, wide & fused verify)
│   ├── inkling_fused_tail.hip.hpp         # Persistent 216-block decode megakernels (4-launch can_mega_full, LDS UE4M3 LUT, wgp_bal_bid_216, MegaRunArgs) & Q8 loop controllers
│   ├── inkling_megakernel.hip.hpp         # Megakernel tile unpack helpers (v_perm_b32 sel=8 NVFP4/IQ4, UE4M3 conversion) & shared primitives
│   └── inkling_wmma.hip.hpp               # RDNA3 Wave32 16x16x16 FP16 & INT8 WMMA, producer-consumer barriers & gl2/nt load primitives
├── scripts/
│   ├── build-inkling.cmd                  # Portable Windows ROCm + MSVC 4-DLL builder
│   ├── run_inkling.py                     # Core ctypes GGUF WeightArena uploader, KV snapshot/restore, Python Decoder API & CLI
│   ├── dflash2_spec.py                    # Lossless DFlash2 + SAM adaptive speculative decoding driver (T=0 & Leviathan T>0)
│   ├── inkling_tokenizer.py               # Standalone pure-Python GGUF BPE tokenizer & Inkling2 chat template
│   ├── arcan_server.py                    # Multi-protocol HTTP API server (OpenAI, Anthropic, Ollama, llama.cpp; optional --draft MTP)
│   ├── test_arcan_sampling.py             # Unit tests for sampling, repeat penalty & DFlash2 server streaming/cache/cancel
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

## References & Acknowledgments

Arcan is an independent clean-room HIP C++ engine that implements and builds upon models, algorithms, and formats introduced by the broader open-source and research community:

### Models & Target Architecture
- **Inkling-2-Mini (`inkling2_loop`)** — Thinking Machines Lab ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0)
- **Inkling-2-Mini-DFlash2** — Inco AI ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), Apache-2.0)
- **Attention Residuals** — Kimi Team / Moonshot AI, *"Attention Residuals"* ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031))
- **`o200k_base` BPE vocabulary** — OpenAI `tiktoken` (used by the `Inkling-2-Mini` tokenizer)

### Speculative Decoding & Tree Drafting
- **Speculative Decoding / Rejection Sampling (`T > 0`)** — Yaniv Leviathan, Matan Kalman & Yossi Matias (Google Research, ICML 2023), *"Fast Inference from Transformers via Speculative Decoding"* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)); Charlie Chen et al. (DeepMind, 2023), *"Accelerating Large Language Model Decoding with Speculative Sampling"* ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318))
- **DFlash** — Jian Chen, Yesheng Liang & Zhijian Liu (z-lab / UC San Diego), *"DFlash: Block Diffusion for Flash Speculative Decoding"* ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036), [z-lab/dflash](https://github.com/z-lab/dflash))
- **DFlash 2** — Inco AI, *"DFlash 2: Keep Drafting Parallel"* ([inco.ai/blog/dflash2/](https://inco.ai/blog/dflash2/))
- **UBTree** — Chumeng Liang, Linxuan Wang, Xinyu Peng et al. (Inclusion AI, UIUC, Purdue), *"UBTree: Parallel Tree Drafting via Unigram and Bigram Models for Speculative Decoding"* ([arXiv:2609.39972](https://arxiv.org/abs/2609.39972)) — adapted in Arcan's zero-training on-GPU `df_ubtree_builder_kernel` with depth calibration
- **SAM-Decoding** — Yuxuan Hu, Ke Wang, Xiaokang Zhang et al., *"SAM-Decoding: Speculative Decoding via Suffix Automaton"* ([arXiv:2411.10666](https://arxiv.org/abs/2411.10666)) — inspiration for Arcan's lightweight `SuffixMatcher` continuation lookup

### KV Compression & Adaptation (Experimental)
- **PHOTON** — Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa & Akira Sakai (Fujitsu, RIKEN AIP, Institute of Science Tokyo, Tokai University), *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) — inspiration for Arcan's experimental PHOTON KV-cache compression prototype (temporarily disabled due to high quality loss)
- **LoRA** — Edward J. Hu, Yelong Shen, Phillip Wallis et al. (Microsoft, 2021), *"LoRA: Low-Rank Adaptation of Large Language Models"* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685))

### Attention Kernels, Sampling & Ecosystem Formats
- **Online Softmax & FlashAttention / FlashAttention-2** — Maxim Milakov & Natalia Gimelshein (2018), *"Online normalizer calculation for softmax"* ([arXiv:1805.02867](https://arxiv.org/abs/1805.02867)); Tri Dao et al. ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135), [arXiv:2307.08691](https://arxiv.org/abs/2307.08691))
- **Min-p Sampling** — Minh Nhat Nguyen, Andrew Baker, Clement Neo et al. (2024), *"Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs"* ([arXiv:2407.01082](https://arxiv.org/abs/2407.01082))
- **GGUF / `ggml` / `llama.cpp` (`Q8_0`, `Q5_K`, `IQ4_NL`, `gguf-py`)** — Georgi Gerganov & [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) contributors (MIT)
- **Quantization, Serialization & Runtime Standards** — Unsloth Dynamic GGUF (`UD-Q4_K_M`, Unsloth AI), NVFP4 (`E2M1` + `UE4M3`, NVIDIA), Safetensors (Hugging Face), AMD ROCm / HIP SDK, and OpenAI / Anthropic / Ollama / `llama.cpp` HTTP API specifications

---

## License

[MIT](LICENSE) — Copyright (c) 2026 Azcar15
