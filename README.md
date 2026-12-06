# Arcan — Native AMD RDNA3 HIP Inference Engine for Inkling-2-Mini

> *Vibecoded with Gemini and a human in the loop.*

**Arcan** is a custom native **AMD HIP (RDNA3 / `gfx1100`)** inference engine written from scratch in HIP C++ for the **`Inkling-2-Mini`** (`inkling2_loop`) model family, engineered to push memory-bandwidth, tensor utilization, and lossless speculative decoding near hardware limits on consumer RDNA3 GPUs (**AMD Radeon RX 7900 XT 20 GB VRAM**, Windows 11 + ROCm 6.2).

- **269–286 tok/s (`1.76–1.83×`**, up to **`388–414 tok/s`** peak buckets) **100% lossless speculative decoding (DFlash2 MTP + SAM-inspired suffix matcher)** on creative C++20 code (`T=0.0` greedy & exact Leviathan rejection sampling `T=0.6`: **`237–310 tok/s`**) across **all 5 quantizations** (`NVFP4-All`, `NVFP4-23`, `UD-Q4_K_M`, `NVFP4`, `IQ4_NL`)
- **177.3 tok/s** (`5.64 ms/tok`, Direct & Graph `kv=q8`) & **175.3 tok/s** (`kv=q4` @64) **100% lossless batch-1 decode** (`NVFP4-All`, no MTP) via a 4-launch `216`-block persistent megakernel + exact 2-stage `Q4→Q8` LM Head (**`155.4 tok/s`** @4k, **`146.7 tok/s`** @32k; **`168.8 tok/s`** `UD-Q4_K_M`, **`167.9 tok/s`** `IQ4_NL`)
- **120.4–121.0 tok/s** (`kv=q4`) / **102.8–103.2 tok/s** (`kv=q8`) at `128k` & **101.1–101.3 tok/s** (`9.87–9.89 ms/tok`) at **`256k` 100% resident** in 20 GB VRAM (`3,052 MiB` free, full dense exact attention); **`NVFP4-23`** (`100.6–100.9 tok/s`) & **`UD-Q4_K_M`** (`100.1–100.3 tok/s`) also clear `100+ tok/s` at `256k`
- **Lossless DFlash2 MTP up to `256k` resident:** **`175.4 tok/s`** (`1.47×`, `q4`) / **`155.3 tok/s`** (`1.52×`, `q8`) at `128k`, and **`126.6 tok/s`** at **`256k` resident** (`2,453 MiB` free VRAM)
- **104.5 tok/s (`9.57 ms/tok`) at `512k` 100% resident with ZERO weight offloading** & **`124.8 tok/s` at `256k` (`+25%` faster, `2.13×` smaller KV)** using **Hybrid Diagonal PHOTON (`B=4`, `5,23`)** full-context KV compression — **`35/35` (`100%`) strict 5-NIAH exact match (`4k → 512k`)**, **`+0.036` (`0.48%`) PPL**, `2.06 GiB` KV (`2.96 GiB` free VRAM on 20 GB), **no sparse/eviction attention** ([deep dive](docs/HYBRID_DIAGONAL_PHOTON.md))
- **76.5 tok/s** at **`512k` resident** *(exact uncompressed KV4, `1,211 MiB` free on 20 GB w/ `INKLING_HOST_EMBED=1`)* & **48.9 tok/s** at **`1M`** *(experimental KV4 scan, `85.8%` of raw VRAM ceiling)*
- **6,627 tok/s** WMMA prefill at `4k` (`5,785 tok/s` at `32k`, `5,087 tok/s` at `64k`, `2,233 tok/s` GPU at `128k`, `1,031 tok/s` GPU at `256k`)
- **100% standalone** — pure-Python GGUF tokenizer + multi-protocol HTTP API server (**OpenAI**, **Anthropic**, **Ollama**, **llama.cpp**), zero `llama.cpp` / `ggml` / PyTorch / rocBLAS runtime dependency
- **Multi-quantization first-class parity** — native GPU repacking, fused decode/prefill tails, `MaxB=4` verify, and **universal hybrid INT8 WMMA verify (`B=8..64`)** for **`NVFP4`**, **`IQ4_NL`**, **`Q5_K`**, **`Q8_0`**, and mixed-quant GGUFs (`UD-Q4_K_M`)

---

## Pure Custom HIP Engine (Zero External ML Frameworks)

Arcan's inference stack is **handwritten RDNA3 HIP C++**:
- **Native HIP runtime (`build/inkling_decode.dll`, `inkling_experts.dll`, `inkling_loop_controls.dll`, `inkling_dflash2.dll`)** calls only `amdhip64_6.dll` and custom Wave32 kernels — **no `llama.cpp`, no `ggml`, no PyTorch, no rocBLAS**, zero register spills (`Priv=0, VSp=0, SSp=0`) across all active decode, prefill, loop-control, verify, and DFlash2 kernels.
- **Native DFlash2 + UBTree Speculative Engine (`kernels/inkling_dflash2.hip.cpp`, `kernels/inkling_verify.hip.hpp`, `scripts/dflash2_spec.py`):** custom RDNA3 block-parallel draft model (`q8`/`q4` weights, `bf16`/`q8` KV cache, `~1.9–2.1 ms/step`), on-GPU **UBTree** parallel tree builder with **Depth Calibration** (`df_ubtree_builder_kernel`, `V=71/72, Priv=0`, zero retraining), dynamic-topology tree verification (`inkling_session_verify_tree` with `uint16_t tree_mask[16]`, ancestor-indexed 4-tap `k/v/attn/ffn` ShortConvs, 100% reuse of existing captured verify HIP Graphs, and `~20 µs` KV/conv/aux compaction via `settle_tree_rows`), fused multi-token target verification (`B=4, 8, 12, 16, 24, 32, 48, 64`) with **universal hybrid Scalar + INT8 WMMA MoE verify** across all 4 tile formats (`NVFP4`, `IQ4_NL`, `Q5_K`, `Q8_0`), SAM-inspired suffix phrase extension (**SAM**), online-calibrated Bayesian block-size selector, Hybrid Deep-Chain auto-switch, automatic `direct_fallback` floor protection, and lossless tree / Leviathan verification for `T > 0`.
- **Pure-Python driver & tokenizer (`scripts/run_inkling.py`, `scripts/inkling_tokenizer.py`)** handles GGUF loading (`gguf` + `numpy`), `WeightArena` slab allocation, KV snapshot/restore, `o200k_base` / `inkling2` BPE tokenization, and the full `Inkling2` chat template (`reasoning_effort`, tool calls, system/user/assistant roles).
- **Multi-protocol HTTP server (`scripts/arcan_server.py`)** serves OpenAI, Anthropic, Ollama, and llama.cpp clients out of the box with prefix KV caching, incremental thinking/tool-call parsing, and full sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`).
- **Optional reference bridge (`scripts/inkling_reference.cpp`)** is strictly optional and only needed for Vulkan logit-parity cross-checking.

### Architecture & Kernel Highlights
- **Native RDNA3 (`gfx1100`) Wave32 WMMA FlashAttention, Prefill & Verify (`inkling_wmma.hip.hpp`, `inkling_verify.hip.hpp`):** explicit FP16 & INT8 Wave32 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` and `wmma_i32_16x16x16_iu8_w32`) with FP16 pre-scaled queries, full 4-block/WGP occupancy (`V=184, Priv=0`) on Q4/Q8 global prefill attention, non-temporal `load_coop_b` in `down_coop` (preventing L3 eviction of `parts_f16` and cutting `reduce_routes` 3–4×), and universal hybrid Scalar (`cnt<=4`) + INT8 WMMA (`cnt>=5`) MoE verification across `NVFP4`, `IQ4_NL`, `Q5_K`, and `Q8_0`.
- **4-Launch Persistent `216`-Block Decode Megakernel & Multi-Quant MoE Tails (`inkling_fused_tail.hip.hpp`, `inkling_experts.hip.cpp`, `inkling_megakernel.hip.hpp`):** on-GPU repacking of dense `Q8_0`/`BF16` projections (`Q8Tile16`) and top-8 routed experts (`MegaNVFP4Tile16`, `MegaIQ4Tile16`, `MegaQ5KTile16`, `Q8Tile16`, plus mixed `Q5_K`/`Q8_0`) across all 48 layer visits (24 physical blocks with a 3-pass looped 12-layer core). Persistent `216`-block (`6 blk/WGP`, `V=101..105, Priv=0, VSp=0, SSp=0`) megakernels (`mega_local_run_plain_decode` / `mega_local_run_loop_decode`) collapse all 48 visits, 8 global layers, and 2 `prep_pass` stages into **4 total launches** (`can_mega_full` for `pos < 1008`), combining `512 B` LDS `UE4M3` LUT, `v_perm_b32(..., sel=8)` NVFP4/IQ4 unpack, `wgp_bal_bid_216` WGP-balanced bijection, `Q8×Q8 sudot4` routing, `MegaRunArgs` LDS scalar stashing (`SSp 14 → 0`), unified 2-deep FIFO prefetch, and L3-preserving non-temporal `nt_moe`/`nt_wo` loads across all formats including `Q8_0`.
- **High-Bandwidth Paged `Q4` & `Q8` Hybrid KV Cache + Native Hybrid Diagonal PHOTON (`inkling_decode.hip.cpp`, `inkling_photon.hip.hpp`):** 40 local SWA (`window=1024`) `Q8`-quantized KV layers + 8 global paged `Q4` or `Q8` KV layers (`2,048` tokens/page, up to `512` pages = `1M` tokens). Optional **Hybrid `5,23` PHOTON (`B=4`)** keeps entry/exit global visits (`L5`, `L23`) 100% exact (`exact_slabs`) while compressing the 6 looped core global visits (`L11`, `L17`) `4:1` in an independent `far_slabs` pool (`2.29×` global KV compression, auto-detected block-diagonal `Priv=0` / `4–32 B` LDS fast path saving `32 MB` VRAM and eliminating the `pos % 4 == 3` decode spike with automatic dense fallback, load-time LoRA merge, zero sparse/eviction heuristics). Global Q4 decode attention (`attend_decode_q4_far_exactwgp`, `V=186, Priv=0`, full 4 blk/WGP) combines zero-atomic static stride on short contexts (`<=32k`) with dynamic `atomicAdd` work-stealing on long contexts (`>=64k`), eliminating WGP tail imbalance (`full - tot = 0.063 ms` at `256k`).
- **Exact 2-Stage `Q4→Q8` LM Head, Zero-Copy Decode Loop & Hybrid Dispatch:** `lm_head_tile16_q4_rerank_argmax` (`INKLING_HEAD_Q4=1`) screens the `200,058`-vocab in 4-bit (~260 MB shadow buffer) and exact-reranks top candidates in `Q8Tile16`, cutting LM Head + argmax from **`0.633 → 0.339 ms`** (`~771 GB/s`, bit-exact argmax). Paired with 24-block 1-head zero-partial `LOCAL40` attention + non-overlapping `smem.att1` + deferred KV history updates (`144..151`), `inkling_prod_cons_barrier` + `s_sleep(0)`, direct 4-launch `fast_mega_direct` bypass of `hipGraphLaunch` for `pos < 1008` (`+4.6 tok/s`), multi-level HIP Graphs for longer contexts, Windows WDDM-safe LRU verify graph budgeting, and zero-copy `hipHostMallocMapped` step input + on-GPU argmax readout.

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

## Benchmarks (`v0.35` & `v0.32` Reference, RX 7900 XT 20 GB VRAM, Windows 11, ROCm 6.2)

- **Flagship Model:** `Inkling-2-Mini-NVFP4-All.gguf` (`14.52 GiB`, 24 physical layers × 3-pass looped core = 48 visits, 128 experts / top-8 routed, `vocab=200,058`) + official `Inkling-2-Mini-DFlash2` draft model.
- **Validation (`v0.35`):** **`0` active register spills (`Priv=0, VSp=0, SSp=0`) across 100% of active kernels in all 4 DLLs** (decode, prefill, loop-control, verify, DFlash2, and all dense + diagonal PHOTON compressors), exact argmax parity (`64/64` Direct & Graph, `17/17` `dec64`, `9/9` `pf4k_dec8`, DFlash2 `64/64`), bit-exact prefill (`pf512` & `pf4096` `cos=1.0000000, max_abs=0.00000` across `NVFP4-All`, `UD-Q4_K_M`, and `IQ4_NL`), Hybrid Diagonal PHOTON `35/35` strict 5-NIAH (`4k→512k`, `wide/step/snapshot` `max_diff=0.00000`, `DIAG` vs `DENSE` `0.0000000` on `2,048`-tok `verify_committed` & `pf1280`/`st1280`, `32/32` exact decode tokens), `test_arcan_sampling.py` (`6/6`), and **`SYS_TDR=0`** across the entire benchmark suite.

### 1. Lossless Persistent Megakernel Decode (`v0.35`, No MTP)

Zero lossy quantization — 100% bit-exact argmax parity against the scalar/Q8 reference (`NVFP4-All`, `UD-Q4_K_M`, `IQ4_NL`, RX 7900 XT 20 GB, Windows 11, `SYS_TDR=0`):

| Model & Benchmark (`v0.35`) | Mode / Context | `v0.32` Baseline | **`v0.35` Measured** | Gain vs `v0.32` | Parity |
|---|---|---:|---:|---:|---|
| **`NVFP4-All`** (`kv=q8`, `P=16, +64`) | Direct / Graph | `159.09 t/s` (`6.29 ms`) | **`177.28` / `177.26 t/s`** (`5.641 ms`, best `177.53`) | **`+18.2 t/s` (`+11.4%`)** | `64/64` exact argmax |
| **`NVFP4-All`** (`kv=q4`, `P=64..128`) | 10-ns X-Ray | `157.43 t/s` (`6.352 ms`) | **`175.26 t/s`** (`5.706 ms`, GPU sum `5.529 ms`) | **`+17.8 t/s` (`+11.3%`)** | exact |
| **`NVFP4-All`** (`kv=q4`, `P=64`) | `verify_and_bench` | `156.49 t/s` (`6.39 ms`) | **`174.19 t/s`** (`5.741 ms`, best `5.69 ms`) | **`+17.7 t/s` (`+11.3%`)** | `17/17` Direct & Graph |
| **`NVFP4-All`** (`kv=q4`, `P=4,096`) | `verify_and_bench` | `149.69 t/s` (`6.68 ms`) | **`155.38 t/s`** (`6.436 ms`) | **`+5.7 t/s` (`+3.8%`)** | `9/9` `pf4k_dec8` |
| **`NVFP4-All`** (`kv=q4`, `P=32,768`) | `verify_and_bench` | `141.58 t/s` (`7.06 ms`) | **`146.67 t/s`** (`6.818 ms`) | **`+5.1 t/s` (`+3.6%`)** | `pf32k_512` exact |
| **`UD-Q4_K_M`** (`kv=q4`, `P=64`) | `verify_and_bench` | `154.36 t/s` (`6.48 ms`) | **`168.81 t/s`** (`5.924 ms`) | **`+14.5 t/s` (`+9.4%`)** | `17/17`, `9/9`, `cos=1.0` |
| **`IQ4_NL`** (`kv=q4`, `P=64`) | `verify_and_bench` | `153.14 t/s` (`6.53 ms`) | **`167.86 t/s`** (`5.957 ms`) | **`+14.7 t/s` (`+9.6%`)** | `17/17`, `9/9`, `cos=1.0` |

> *10-ns X-Ray GPU breakdown at `pos=128` (`NVFP4-All`, `kv=q4`, `5.529 ms` GPU sum / `5.706 ms` wall = `175.26 tok/s`): `LOCAL40` `1.673 ms` (`qkv=1.400, loc=0.273`), `PLAIN24` `1.665 ms` (`wo=0.232, gu=0.794, dn=0.394, nr=0.103`), `LOOP24` `1.814 ms` (`wo=0.243, gu=0.802, dn=0.396, nc_dn=0.073, nc_gf=0.052`), `prep_pass` `0.038 ms`, `LM Head` `0.339 ms` (down from `0.633 ms`). DFlash2 speculative smoke on `v0.35`: `237.41 tok/s` (`tau=4.85`, `64/64` greedy match vs `176.09 tok/s` `B=1` baseline).*

---

### 2. Full Context Matrix (`v0.32` Reference, `NVFP4-All`, `16 .. 256k` Resident — `kv=q4` & `kv=q8`, No MTP)

| Context (tokens) | Prefill `q4` (cumul) | Prefill `q8` (cumul) | Decode `q4` (HIP Graph) | Decode `q4` (Direct) | Decode `q8` (HIP Graph) | Free VRAM (`q4` / `q8`) |
|---:|---:|---:|---:|---:|---:|---|
| **`16`** | `33.52 ms` (`477.3 t/s`) | `33.45 ms` (`478.3 t/s`) | **`158.33 t/s`** (`6.32 ms`) | `157.61 t/s` | **`159.09 t/s`** (`6.29 ms`) | `5,213` / `5,199 MiB` |
| **`256`** | `68.52 ms` (`3,735.9 t/s`) | `68.23 ms` (`3,751.9 t/s`) | **`156.48 t/s`** (`6.39 ms`) | `155.51 t/s` | **`157.53 t/s`** (`6.35 ms`) | `5,213` / `5,199 MiB` |
| **`1,024`** | `175.24 ms` (`5,843.4 t/s`) | `174.26 ms` (`5,876.2 t/s`) | **`152.65 t/s`** (`6.55 ms`) | `152.90 t/s` | **`154.79 t/s`** (`6.46 ms`) | `5,108` / `5,093 MiB` |
| **`2,048`** | `319.50 ms` (`6,410.0 t/s`) | `318.05 ms` (`6,439.3 t/s`) | **`150.54 t/s`** (`6.64 ms`) | `149.90 t/s` | **`153.43 t/s`** (`6.52 ms`) | `4,879` / `4,850 MiB` |
| **`4,096`** | `0.624 s` (`6,561.7 t/s`)* | `0.624 s` (`6,567.6 t/s`) | **`149.69 t/s`** (`6.68 ms`) | `150.15 t/s` | **`150.37 t/s`** (`6.65 ms`) | `5,302` / `5,226 MiB` |
| **`8,192`** | `1.277 s` (`6,412.8 t/s`) | `1.275 s` (`6,427.5 t/s`) | **`148.75 t/s`** (`6.72 ms`) | `149.22 t/s` | **`147.36 t/s`** (`6.79 ms`) | `5,266` / `5,161 MiB` |
| **`16,384`** | `2.656 s` (`6,169.8 t/s`) | `2.650 s` (`6,182.3 t/s`) | **`146.25 t/s`** (`6.84 ms`) | `146.18 t/s` | **`141.32 t/s`** (`7.08 ms`) | `5,194` / `5,031 MiB` |
| **`32,768` (`32k`)** | `5.702 s` (`5,746.6 t/s`)* | `5.670 s` (`5,779.5 t/s`) | **`140.57–141.58 t/s`** (`7.06 ms`) | `141.75 t/s` | **`135.53 t/s`** (`7.38 ms`) | `5,050` / `4,771 MiB` |
| **`65,536` (`64k`)** | `13.000 s` (`5,041.4 t/s`) | `12.884 s` (`5,086.7 t/s`) | **`133.14–134.07 t/s`** (`7.46 ms`) | `133.68 t/s` | **`121.89 t/s`** (`8.20 ms`) | `4,762` / `4,251 MiB` |
| **`131,072` (`128k`)** | `58.76 s` (`2,231 t/s`)† | `58.71 s` (`2,233 t/s`)† | **`120.37–121.03 t/s`** (`8.26–8.31 ms`) | `119.80 t/s` | **`102.82–103.24 t/s`** (`9.69–9.73 ms`) | `4,186` / `3,211 MiB` |
| **`204,800` (`200k`)** | `152.66 s` @192k (`1,288 t/s`)† | — | **`108.26 t/s`** (`9.24 ms`) | `108.32 t/s` | — | `3,538 MiB` (`q4`) |
| **`262,144` (`256k`)** | `254.27 s` (`1,031 t/s`)† | — | **`100.51–101.32 t/s`** (`9.87–9.95 ms`) | `100.81 t/s` | — | **`3,052 MiB` (`q4`, 100% resident)** |

> *\*`4k..64k` WMMA prefill measured with `batch=4096` (`ctx=67,584`; single-shot `ctx=36,864` reaches `6,627 t/s` @4k and `5,785 t/s` @32k). †`128k..256k` prefill measured end-to-end on real Python source corpus with WDDM-safe adaptive chunking (`2048 -> 1024 -> 512 -> 256 -> 128`, GPU compute time; wall time including WDDM yields: `69.4 s` @128k, `302.8 s` @256k).*

---

### 3. Lossless DFlash2 MTP + SAM Scaling (`v0.32`, `16 .. 256k`, `kv=q4` & `kv=q8`)

Measured end-to-end with **default unmodified `DFlash2Draft`** (`q8/bf16` up to `128k`, automatic VRAM-safe `q4/q8` at `256k`) on real code-corpus prefix + Python/Dijkstra completion (`T=0.0`, `160` tokens, `NVFP4-All`):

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

### 4. Hybrid Diagonal PHOTON (`B=4`, `5,23`) — `4k → 512k` Full-Context Resident (`v0.35`, Zero Offload)

Exploiting `Inkling-2-Mini`'s looped architecture (keeping single-visit global entry/exit layers `L5` & `L23` 100% uncompressed 1:1 while applying head-isolated block-diagonal **PHOTON `B=4`** compression + FP32 LoRA strictly to the 6 looped core global visits `L11` & `L17`), Arcan achieves **`2.29×` global KV compression** with **no sparse/eviction attention** and **`PPL4.5K = 7.434`** vs Vanilla `7.399` (**`+0.036` / `0.48%`**). See [`docs/HYBRID_DIAGONAL_PHOTON.md`](docs/HYBRID_DIAGONAL_PHOTON.md) for the full design & ablation study.

Measured end-to-end on **`Inkling-2-Mini-NVFP4-All.gguf`** (`kv=q4`, `use_graph=True`, RX 7900 XT 20 GB, Windows 11, **[`inkling2_mini_hybrid523_B4_diag_BEST.safetensors`](https://github.com/Azcar15/Arcan/releases/download/v0.35/inkling2_mini_hybrid523_B4_diag_BEST.safetensors)** (`39.5 MB`, SHA-256 `13550f82...09b4700`), **`35/35` strict 5-NIAH exact match & `35/35` clean stop**):

| Context (`L`) | 5-NIAH Strict | Clean Stop | Prefill Speed (Time) | `B=1` Decode (Latency) | Total KV Cache | Free VRAM | Offloading |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4,086` (`4k`) | **`5/5`** | `5/5` | `5,867 tok/s` (`0.7s`) | — | `122.9 MB` | `4.92 GiB` | None |
| `16,409` (`16k`) | **`5/5`** | `5/5` | `5,548 tok/s` (`3.0s`) | **`151.3 tok/s`** (`6.61 ms`) | `184.3 MB` | `4.81 GiB` | None |
| `32,763` (`32k`) | **`5/5`** | `5/5` | `5,226 tok/s` (`6.3s`) | — | `231.5 MB` | `4.76 GiB` | None |
| `65,524` (`64k`) | **`5/5`** | `5/5` | `4,076 tok/s` (`16.1s`) | — | `363.6 MB` | `4.64 GiB` | None |
| `131,040` (`128k`) | **`5/5`** | `5/5` | `3,400 tok/s` (`38.5s`) | **`135.6 tok/s`** (`7.37 ms`) | `627.8 MB` | `4.40 GiB` | None |
| `262,161` (`256k`) | **`5/5`** | `5/5` | `2,856 tok/s` (`91.8s`) | **`124.8 tok/s`** (`8.01 ms`, **`+25%`**) | **`1,175.2 MB`** (`2.13×` smaller) | `3.89 GiB` | None |
| **`524,267` (`512k`)** | **`5/5`** | **`5/5`** | **`1,985 tok/s` (`4.4 min`)** | **`104.5 tok/s`** (`9.57 ms`) | **`2,213.3 MB` (`2.06 GiB`)** | **`2.96 GiB`** | **None** |

> **Diagonal PHOTON fast path (`v0.35`):** When loading a block-diagonal checkpoint (`off_max == 0`, auto-detected in `run_inkling.py`; override with `INKLING_PHOTON_FORCE_DENSE=1`), Arcan uploads compact `FP16[B][1024]` weights (`-32 MB` VRAM) and dispatches `photon_compress_*_diag` (`V=28..32, LDS=4..32 B, Priv=0, 8 blk/WGP`), slashing the `pos % 4 == 3` compression spike (`+0.409 → +0.032 ms` `q4`, `+0.408 → +0.038 ms` `q8`) and lifting `NVFP4-All` PHOTON throughput (`Dec@4k`: **`155.31 t/s`** `q4` / **`152.34 t/s`** `q8`; `Dec@16k`: **`153.82 t/s`** `q4`; `PF4k`: **`6,295 t/s`** `q4` / **`6,300 t/s`** `q8`; `PF16k`: **`6,070 t/s`** `q4`, `-60.3 ms`).
>
> **`1M` (`1,048,576`) note:** Hybrid `5,23` compresses `1M` KV to **`4.03 GiB` (`4,327 MB`)** vs Vanilla `9.00 GiB` and prefills all `1,046,532` tokens cleanly on 20 GB at **`1,399 tok/s` (`12.5 min`)**, leaving `1.43 GiB` free VRAM (`host_mapped=[token_embd]`). On a live Windows 11 desktop, `< 1.5 GiB` free hits WDDM PCIe paging TDR (`Event ID 4101`), so **`512k` (`2.96 GiB` free, zero offload)** is the production Windows desktop ceiling; full `1M` targets headless Linux ROCm or `24 GB+` GPUs.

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

> **`v0.35` leap on the same `IQ4_NL` (`16.42 GiB`) model:** the 4-launch persistent decode megakernel + exact 2-stage `Q4→Q8` LM Head pushes lossless `B=1` decode (`kv=q4`, `P=64`) from `153.14` → **`167.86 tok/s`** (**`+9.6%` vs `v0.32`**, **`+16.0%` vs `v0.1`**; see Section 1 for full `v0.35` `NVFP4-All` `177.3 tok/s`, `UD-Q4_K_M` `168.8 tok/s`, and `512k` Hybrid Diagonal PHOTON `104.5 tok/s` results).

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

# 512k full-context resident on 20 GB VRAM (zero offload) via Hybrid Diagonal PHOTON (5,23)
python scripts\run_inkling.py --kv-type q4 --context 528384 --photon path\to\inkling2_mini_hybrid523_B4_diag_BEST.safetensors --prompt "Hello from 512k resident PHOTON!" --generate 64

# Experimental 512k exact uncompressed resident context on 20 GB VRAM (1M on 24 GB+ GPUs)
$env:INKLING_HOST_EMBED = "1"
python scripts\run_inkling.py --kv-type q4 --context 524288 --prompt "Hello from 512k exact context!" --generate 64
```
> **Download PHOTON weights (`39.5 MB`):** [`inkling2_mini_hybrid523_B4_diag_BEST.safetensors`](https://github.com/Azcar15/Arcan/releases/download/v0.35/inkling2_mini_hybrid523_B4_diag_BEST.safetensors) (attached to [Release `v0.35`](https://github.com/Azcar15/Arcan/releases/tag/v0.35), SHA-256: `13550f82704359412bb6f59b121de19369fb3c07ffca3943c3842666f09b4700`).

### 4. Multi-Protocol HTTP API Server (`OpenAI` / `Anthropic` / `Ollama` / `llama.cpp`)
```powershell
# Standard B=1 serving (kv=q4 for 64k-256k resident context)
python scripts\arcan_server.py --model path\to\Inkling-2-Mini-NVFP4-All.gguf --kv-type q4 --context 65536 --port 8080

# Lossless DFlash2 MTP + SAM speculative serving (2-3x faster, real-time SSE/NDJSON + multi-turn prefix KV cache)
python scripts\arcan_server.py --model path\to\Inkling-2-Mini-NVFP4-All.gguf --draft path\to\Inkling-2-Mini-DFlash2 --kv-type q4 --context 65536 --port 8080

# 512k full-context resident serving on 20 GB VRAM via Hybrid Diagonal PHOTON (5,23)
python scripts\arcan_server.py --model path\to\Inkling-2-Mini-NVFP4-All.gguf --photon path\to\inkling2_mini_hybrid523_B4_diag_BEST.safetensors --kv-type q4 --context 528384 --port 8080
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
| `INKLING_PHOTON` | Path to Hybrid Diagonal PHOTON `.safetensors` weights (`--photon`) | unset |
| `INKLING_PHOTON_KEEP_EXACT` | Comma-separated global physical layers kept 1:1 uncompressed (e.g. `5,23`; auto-detected for Hybrid checkpoints) | auto / unset |
| `INKLING_PHOTON_FORCE_DENSE` | Force dense `1024×(B·1024)` PHOTON compressor path instead of auto-detected block-diagonal fast path (`1`/`0`) | `0` |
| `INKLING_LOCAL_Q8` | Store 40 local SWA-1024 KV layers in `Q8` (`1`) vs `FP16` (`0`) | `1` |
| `INKLING_HOST_EMBED` | Offload `token_embd.weight` (`0.48 GiB`) to host-mapped RAM (`1`/`0`/auto) | auto |
| `INKLING_HOST_HEAD` | Experimental: offload `output.weight` to host-mapped RAM (Linux 24 GB `1M`) | `0` |
| `INKLING_Q4_FAR_SPLITS` | Override global Q4 attention split count (`1` ≤1k, `12` ≤4k, `21` ≤16k, `42` >16k) | auto |
| `INKLING_DFLASH2_DRAFT` | Default DFlash2 draft directory path for `arcan_server.py --draft` | unset |
| `INKLING_DFLASH2_WQUANT` | DFlash2 draft weight quantization (`q8`, `q4`, `auto`: `q8` <196k, `q4` ≥196k) | `auto` |
| `INKLING_DFLASH2_CBQUANT` | DFlash2 draft context-KV quantization (`bf16`, `q8`, `auto`: `bf16` <196k, `q8` ≥196k) | `auto` |
| `INKLING_DFLASH2_TREE` | Enable zero-training on-GPU UBTree speculative decoding (`1`=enabled, `0`=linear DFlash2) | `1` |
| `INKLING_UBTREE_LAM_DECAY` | UBTree Depth Calibration bigram decay (`λ_i = decay^i`, `0.0..1.0`) | `0.85` |
| `INKLING_UBTREE_CAL_TEMP` | UBTree Depth Calibration softmax temperature for tree probability calibration | `1.25` |
| `INKLING_UBTREE_MAX_BRANCH` | Maximum children pushed per expanded UBTree node (`1..16`) | `8` |
| `INKLING_VERIFY_MOE_WMMA` | Hybrid INT8 WMMA MoE verify (`0`=scalar, `1`=WMMA for `B>=8`, `2`=always) | `1` |
| `INKLING_VERIFY_HEAD_WMMA` | WMMA LM-Head verify threshold (`3`=WMMA for `B>=4`) | `3` |
| `INKLING_VERIFY_MAX_SEGS` | Windows PAL verify graph segment cap (`2..8`) | `6` |
| `INKLING_HEAD_Q4` | Exact 2-stage `Q4→Q8` LM Head screening (`~260 MB` shadow buffer, `-0.29 ms/tok`, exact argmax) | `1` |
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
> - **`512k` resident via Hybrid Diagonal PHOTON (`5,23`):** use `NVFP4-All` + `--kv-type q4` + `--photon ...hybrid523_B4_diag_BEST.safetensors` (**`2.96 GiB` free VRAM**, zero weight offloading, `104.5 tok/s`, `35/35` strict NIAH).
> - **`512k` exact uncompressed (experimental):** use `NVFP4-All` + `--kv-type q4` + `INKLING_HOST_EMBED=1` (`~1.21 GiB` free VRAM).
> - **`1M` resident (experimental):** requires a **24 GB+** GPU (e.g. RX 7900 XTX) with `kv=q4` and host-mapped embedding/head.

---

## Repository Layout

```text
Arcan/
├── docs/
│   └── HYBRID_DIAGONAL_PHOTON.md          # Hybrid Diagonal PHOTON (5,23) architecture, ablations & 4k–512k/1M benchmarks
├── kernels/
│   ├── inkling_decode.h / .hip.cpp        # Session, paged Q4/Q8 KV, dual exact/far PHOTON pools, WMMA prefill, fused QKV+Attn, HIP Graphs, argmax, verify dispatch
│   ├── inkling_photon.hip.hpp             # Native PHOTON (B=4/8) WMMA prefill, decode/verify/settle compressors & Q8 near/far decode kernels
│   ├── inkling_verify.hip.hpp             # Multi-token & UBTree verify (B=4..64), MaxB=4 & universal hybrid INT8 WMMA MoE, tree KV/conv settle
│   ├── inkling_dflash2.h / .hip.cpp       # Native RDNA3 DFlash2 + on-GPU UBTree draft model (q8/q4 weights, bf16/q8 KV, ~2 ms/step)
│   ├── inkling_experts.h / .hip.cpp       # Multi-quant (NVFP4/IQ4_NL/Q5_K/Q8_0) MoE repack, GEMV & WMMA prefill (ntload coop)
│   ├── inkling_loop_controls.h / .hip.cpp # Looped-core gate/forget/shortconv controllers (decode, wide & fused verify)
│   ├── inkling_fused_tail.hip.hpp         # Persistent 216-block decode megakernels (4-launch can_mega_full, LDS UE4M3 LUT, wgp_bal_bid_216, MegaRunArgs) & Q8 loop controllers
│   ├── inkling_megakernel.hip.hpp         # Megakernel tile unpack helpers (v_perm_b32 sel=8 NVFP4/IQ4, UE4M3 conversion) & shared primitives
│   └── inkling_wmma.hip.hpp               # RDNA3 Wave32 16x16x16 FP16 & INT8 WMMA, producer-consumer barriers & gl2/nt load primitives
├── scripts/
│   ├── build-inkling.cmd                  # Portable Windows ROCm + MSVC 4-DLL builder
│   ├── run_inkling.py                     # Core ctypes GGUF WeightArena uploader, PHOTON .safetensors loader, KV snapshot/restore, Python Decoder API & CLI
│   ├── dflash2_spec.py                    # Lossless DFlash2 + SAM adaptive speculative decoding driver (T=0 & Leviathan T>0)
│   ├── inkling_tokenizer.py               # Standalone pure-Python GGUF BPE tokenizer & Inkling2 chat template
│   ├── arcan_server.py                    # Multi-protocol HTTP API server (OpenAI, Anthropic, Ollama, llama.cpp; optional --draft MTP & --photon)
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

### KV Compression & Adaptation
- **PHOTON** — Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa & Akira Sakai (Fujitsu, RIKEN AIP, Institute of Science Tokyo, Tokai University), *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) — inspiration for Arcan's Hybrid Diagonal PHOTON (`5,23`, `B=4`) KV-cache compression retrofit
- **LoRA** — Edward J. Hu, Yelong Shen, Phillip Wallis et al. (Microsoft, 2021), *"LoRA: Low-Rank Adaptation of Large Language Models"* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685))
- **FineWeb-Edu** — Guilherme Penedo et al. (Hugging Face, 2024), *"The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"* ([arXiv:2406.17557](https://arxiv.org/abs/2406.17557)) — prose corpus used during Hybrid Diagonal PHOTON distillation

### Attention Kernels, Sampling & Ecosystem Formats
- **Online Softmax & FlashAttention / FlashAttention-2** — Maxim Milakov & Natalia Gimelshein (2018), *"Online normalizer calculation for softmax"* ([arXiv:1805.02867](https://arxiv.org/abs/1805.02867)); Tri Dao et al. ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135), [arXiv:2307.08691](https://arxiv.org/abs/2307.08691))
- **Min-p Sampling** — Minh Nhat Nguyen, Andrew Baker, Clement Neo et al. (2024), *"Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs"* ([arXiv:2407.01082](https://arxiv.org/abs/2407.01082))
- **GGUF / `ggml` / `llama.cpp` (`Q8_0`, `Q5_K`, `IQ4_NL`, `gguf-py`)** — Georgi Gerganov & [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) contributors (MIT)
- **Quantization, Serialization & Runtime Standards** — Unsloth Dynamic GGUF (`UD-Q4_K_M`, Unsloth AI), NVFP4 (`E2M1` + `UE4M3`, NVIDIA), Safetensors (Hugging Face), AMD ROCm / HIP SDK, and OpenAI / Anthropic / Ollama / `llama.cpp` HTTP API specifications

---

## License

[MIT](LICENSE) — Copyright (c) 2026 Azcar15
