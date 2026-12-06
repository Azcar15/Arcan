# Changelog

All notable changes to **Arcan** are documented in this file.

## [0.35] - 2026-12-06

### Highlights
- **Hybrid Diagonal PHOTON (`B=4`, `5,23`) Full-Context KV Compression (`kernels/inkling_photon.hip.hpp`, `kernels/inkling_decode.hip.cpp`, `kernels/inkling_verify.hip.hpp`, `scripts/run_inkling.py`, `scripts/arcan_server.py`, [`docs/HYBRID_DIAGONAL_PHOTON.md`](docs/HYBRID_DIAGONAL_PHOTON.md)):**
  - **Looped-Transformer-Aware Hybrid `5,23` Architecture:** keeps single-visit entry/exit global layers `L5` and `L23` **100% uncompressed 1:1** (`exact_slabs`) while applying **PHOTON `B=4`** compression (exact 1,024-token near ring + `4:1` compressed far pages) strictly to the **6 looped core global visits** (`L11` & `L17`: visits `11, 17, 29, 35, 41, 47`) in an independent `far_slabs` pool — delivering **`2.29×` global KV compression** with zero wasted VRAM and **no sparse/eviction attention** (no Quest).
  - **Head-Clean Block-Diagonal Compression + FP32 LoRA (`inkling2_mini_hybrid523_B4_diag_BEST.safetensors`, `39.5 MB`):** fixes BF16 AdamW ULP underflow (FP32 master weights), compressed key norm collapse (`k_norm ≈ 2.50`), and dense `1024×4096` GQA cross-head smearing via a hard block-diagonal mask (`off_max = 0.000000`), achieving **`PPL4.5K = 7.434`** vs Vanilla `7.399` (**`+0.036` / `0.48%` overhead**).
  - **Verified `35/35` (`100%`) strict 5-NIAH exact match & `35/35` clean stop across `4k → 512k`** on a single 20 GB RX 7900 XT (`NVFP4-All`, `kv=q4`, Windows 11):
    - **`512k` (`524,267` tokens) 100% resident with zero weight offloading:** **`104.5 tok/s`** (`9.57 ms/tok` `B=1`), `1,985 tok/s` prefill (`4.4 min`), **`2.06 GiB` (`2,213 MB`) total KV**, **`2.96 GiB` free VRAM** (`5/5` strict).
    - **`256k` (`262,161` tokens):** **`124.8 tok/s`** (`8.01 ms/tok`, **`+25%` faster** than Vanilla Q4 `99.8 tok/s`), **`1,175 MB` KV** (**`2.13×` smaller** than Vanilla `2,501 MB`), `3.89 GiB` free VRAM (`5/5` strict).
    - **`128k` / `16k`:** **`135.6 tok/s`** (`627.8 MB` KV, `4.40 GiB` free) / **`151.3 tok/s`** (`184.3 MB` KV, `4.81 GiB` free).
  - **`1M` (`1,048,576`) Physical Fit & Windows WDDM Ceiling:** Hybrid `5,23` compresses `1M` KV to **`4.03 GiB` (`4,327 MB`)** vs Vanilla `9.00 GiB` and prefills all `1,046,532` tokens cleanly at **`1,399 tok/s`** (`1.43 GiB` free with `host_mapped=[token_embd]`); on a live Windows 11 desktop, `< 1.5 GiB` free triggers WDDM PCIe paging TDR (`Event ID 4101`), making `512k` the zero-offload Windows desktop ceiling and targeting headless Linux ROCm or 24 GB+ GPUs for full `1M` decode.
  - **Native HIP PHOTON Kernels, Zero-Spill Cleanup & Auto-Detected Block-Diagonal Fast Path:**
    - Added `kernels/inkling_photon.hip.hpp`: WMMA prefill chunk compressor (`photon_compress_wide_wmma`), HIP-Graph-safe `B=1` step compressor (`photon_compress_decode_step`), verify committed compressor (`photon_compress_verify_committed`), settle ring compressor (`photon_compress_ring_range`), and `Q8` near/far decode kernels; eliminated `v_buf[8]` register spills (`Priv=144 → 0`) across all dense ring compressors so **100% of active kernels across all 4 DLLs are zero-spill (`Priv=0`)**.
    - Added automatic exact block-diagonal detection (`off_max == 0`, override via `INKLING_PHOTON_FORCE_DENSE=1`) in `scripts/run_inkling.py` + `photon_compress_{decode_step,ring_range,verify_committed,wide}_diag` (`2` blocks/chunk, `V=28..32, LDS=4..32 B, Priv=0, 8 blk/WGP`, saving `32 MB` VRAM while keeping 100% dense checkpoint fallback): slashes the every-4th-token `pos % 4 == 3` decode spike from **`+0.409 → +0.032 ms`** (`q4`) / **`+0.408 → +0.038 ms`** (`q8`), lifting `NVFP4-All` PHOTON `Dec@4k` from **`152.70 → 155.31 tok/s`** (`q4`, `+2.61 t/s`) / **`151.03 → 152.34 tok/s`** (`q8`), `Dec@16k` **`151.51 → 153.82 tok/s`** (`+2.31 t/s`), `PF4k` **`6,191 → 6,295 tok/s`** (`q4`) / **`6,184 → 6,300 tok/s`** (`q8`), and `PF16k` **`5,937 → 6,070 tok/s`** (`-60.3 ms`).
    - Extended `attend_decode_q4_far_exactwgp`, WMMA global prefill, and `verify_attend_split_k` with `PhotonFarSlot` + `coarse_bias` support and dual independent `exact_slabs` / `far_slabs` KV page pools.
    - Pure-Python `.safetensors` loader in `scripts/run_inkling.py` with automatic Hybrid `keep_exact` detection from `present_layers`, load-time `L11`/`L17` LoRA merge into `Q8Tile16`, `--photon` / `--photon-keep-exact` CLI & `arcan_server.py` flags, `INKLING_PHOTON` / `INKLING_PHOTON_KEEP_EXACT` env vars, and `/health` PHOTON telemetry.
    - Exact parity verified across `wide2048/graph=1`, `wide1024/graph=0`, `step200+wide`, and `save_state/restore_state` (`max_diff = 0.00000`), plus `DIAG` vs `DENSE` bit-exact **`0.0000000`** on `verify_committed` (`2,048` tokens / `256` far chunks, `q4` & `q8`) and `pf1280`+`st1280` (`q8`), `32/32` exact decode tokens, and `PF4k cos = 0.9999995` (`q4`) / `0.9999697` (`q8`).

- **Lossless Persistent Decode Megakernel & `177.3 tok/s` Plain Decode (`kernels/inkling_fused_tail.hip.hpp`, `kernels/inkling_decode.hip.cpp`, `kernels/inkling_megakernel.hip.hpp`, `kernels/inkling_wmma.hip.hpp`):**
  - **`177.28 tok/s` Direct / `177.26 tok/s` Graph (`5.641 ms/tok`, `kv=q8`, `pos=16..80`, `NVFP4-All`, no MTP)** — up **`+18.2 tok/s` (`+11.4%`)** vs `v0.32` (`159.1 tok/s`) with **zero lossy quantization** (`64/64` exact argmax).
  - **Multi-Context & Multi-Quant Gains (`kv=q4`):** **`175.26 tok/s`** (`5.706 ms/tok` w/ 10-ns X-Ray, `pos=64..128`), **`174.19 tok/s`** (`pos=64`), **`155.38 tok/s`** at `4k` (`+5.7 tok/s` vs `v0.32`), **`146.67 tok/s`** at `32k` (`+5.1 tok/s` vs `v0.32`); **`UD-Q4_K_M`** jumps to **`168.81 tok/s`** (`+14.5 tok/s` vs `v0.32`) and **`IQ4_NL`** to **`167.86 tok/s`** (`+14.7 tok/s` vs `v0.32`).

### Kernel & Runtime Optimizations
- **4-Launch Persistent `216`-Block Decode Megakernel (`inkling_fused_tail.hip.hpp`, `inkling_decode.hip.cpp`, `inkling_wmma.hip.hpp`):**
  - `mega_local_run_plain_decode` + `mega_local_run_loop_decode` (`216` blocks = `6 blk/WGP`, `V=101..105, S=107, LDS=13,168 B, Priv=0, VSp=0, SSp=0`) collapses all 48 layer visits, 8 global layers, and 2 `prep_pass` stages into **4 total launches** (`can_mega_full` for `pos < 1008`, down from 31–39 launches; toggleable via `INKLING_MEGA_RUN` / `INKLING_MEGA_FULL`).
  - Stashed megakernel scalar descriptors in LDS via `MegaRunArgs` to eliminate SGPR spills (`SSp 14 → 0`), added `inkling_prod_cons_barrier` + `s_sleep(0)` spin-wait + `inkling_gload_gl2`, and bypassed `hipGraphLaunch` on the 4-launch `pos < 1008` path (`fast_mega_direct`, recovering `+4.6 tok/s` on Graph and removing cold short-context capture overhead).
- **Exact 2-Stage `Q4→Q8` LM Head (`inkling_decode.hip.cpp`, `INKLING_HEAD_Q4=1`):**
  - Added `repack_q8_head_to_q4_tiles` (~260 MB shadow 4-bit head) and `lm_head_tile16_q4_rerank_argmax`, which screens the `200,058`-token vocabulary in 4-bit and exact-reranks top candidates against the original `Q8Tile16` weights — slashing LM Head + argmax latency from **`0.633 ms → 0.339 ms`** (`~771 GB/s`, 100% exact argmax parity).
- **RDNA3 Micro-Architecture Tuning Across `LOCAL40`, `PLAIN24` & `LOOP24` (`inkling_fused_tail.hip.hpp`, `inkling_megakernel.hip.hpp`):**
  - Added 24-block 1-head zero-partial `LOCAL40` Q8/Q4 attention with non-overlapping `smem.att1` (`-48` `lds_sync` barriers, overlapped `gate` prefetch) and deferred K/V short-conv history updates on idle blocks `144..151` (`LOCAL40`: `qkv_tot=1.400 ms, loc_tot=0.273 ms` @128).
  - Added bit-exact `512 B` LDS `UE4M3` scale LUT (`ue4m3_lut[128]`), `v_perm_b32(..., sel=8)` NVFP4/IQ4 sign-mask (`-8` VALU/tile), `wgp_bal_bid_216` WGP-balanced block bijection for `QKV` (`15→13`) and `Gate+Up` (`8→7`), `Q8×Q8` `sudot4` router with Wave-5 `inv` overlap, and full `216`-block (`3×72`) `next_ctrl_gf` / `nr_bl` / `lnr_bl`.
- **Zero-Spill Cleanup Across Prefill, Loop Controls, Verify & DFlash2 (`inkling_experts.hip.cpp`, `inkling_loop_controls.hip.cpp`, `inkling_verify.hip.hpp`, `inkling_dflash2.hip.cpp`):**
  - Eliminated register spills across `expert_wmma_repacked_f16_{gate,down}_coop_clean`, `project_messages_wide_wmma_m64_n128`, `merge_wide_wmma_n64` / `merge_wide_3ch_f16` (`load_frag_swz64`), `loop_apply_verify_q8_fused`, `gemm_q8_tile16_verify_wmma_m32`, `verify_router_q8_fused`, `verify_moe_down_hybrid`, and `df_gemm_q8_tile16_wmma_m32_kernel`, and exposed tunable prefill/MoE thresholds (`INKLING_MOE_DUO_MIN`, `INKLING_MOE_QUAD256_MIN`, `INKLING_MOE_DYN192_MIN`, `INKLING_R4_SPLITK`, `INKLING_LOCAL_R3_H1_MAX`, `INKLING_APPEND_VERIFY_MAX`).

### Verification
- **Hybrid Diagonal PHOTON (`5,23`):** `35/35` (`100%`) strict 5-NIAH exact match & `35/35` clean stop across `4k → 512k`, `PPL4.5K = 7.434` (`+0.036` vs Vanilla `7.399`), and `max_diff = 0.00000` parity across `wide2048/graph=1`, `wide1024/graph=0`, `step200+wide`, and `save_state/restore_state`.
- **Lossless Decode, Prefill & Multi-Quant Parity:** `64/64` exact argmax (`bench_inkling_graph.py --argmax`), `verify_and_bench.py --mode full` (`NVFP4-All` `kv=q4`: `pf64` `13/13`, `dec64` `17/17` Direct & Graph, `pf4k_dec8` `9/9`, `pf512` & `pf4096` `cos=1.0000000, max_abs=0.00000`, `pf32k_512` & `pf64k_128` exact), `--mode multiquant` (`UD-Q4_K_M` & `IQ4_NL` `17/17`, `9/9`, `pf4096 cos=1.0000000, max_abs=0.00000`), DFlash2 smoke (`237.41 tok/s`, `64/64` greedy match, `first_diff=None`), and `test_arcan_sampling.py` (`6/6`).
- **ELF Register Gate & Stability:** **`0` active spills (`Priv=0, VSp=0, SSp=0`) across 100% of active kernels in all 4 DLLs** (decode, prefill, loop-control, verify, DFlash2, and all dense + diagonal PHOTON compressors), and **`SYS_TDR=0`** across all verified runs.

## [0.32] - 2026-12-04

### Highlights
- **Native Lossless DFlash2 MTP + Suffix Automaton (SAM) Speculative Decoding (`kernels/inkling_dflash2.hip.cpp`, `kernels/inkling_verify.hip.hpp`, `scripts/dflash2_spec.py`):**
  - **269–286 tok/s (`1.76–1.83×`)** on creative C++20 code (`T=0.0`, peak buckets up to `388–414 tok/s`) and **237–310 tok/s** with exact Leviathan rejection sampling (`T=0.6`, `top_p=0.95`) across **all 5 `Inkling-2-Mini` quantizations** (`NVFP4-All`, `NVFP4-23`, `UD-Q4_K_M`, `NVFP4`, `IQ4_NL`).
  - **Full resident MTP scaling up to `256k` (`kv=q4`) and `128k` (`kv=q8`)** on 20 GB RX 7900 XT: **`175.4 tok/s`** (`1.47×`, `q4`, `3,261 MiB` free) / **`155.3 tok/s`** (`1.52×`, `q8`, `2,307 MiB` free) at `128k`, and **`126.6 tok/s`** at **`256k` resident** (`2,453 MiB` free VRAM).
  - **Zero slowdown on hard prose & reasoning (`reasoning_effort=0.5`):** automatic `direct_fallback` protects the `B=1` floor (`10/10` runs faster than `B=1` across all 5 models × `T=0/0.6`, `1.02–1.14×` during chain-of-thought prose before accelerating into code).
  - **Zero-Training Native GPU UBTree + Depth Calibration (`INKLING_DFLASH2_TREE=1`, `lam_decay=0.85`, `cal_temp=1.25`):**
    - On-GPU parallel tree builder (`df_ubtree_builder_kernel<CbQ8>`, `V=71/72, Priv=0`) extends the stock DFlash2 candidate selector into a dynamic `B=4/8/12/16` speculative tree (`~1.9–2.1 ms/step`, zero retraining).
    - Extended target verify (`inkling_session_verify_tree`) with `uint16_t tree_mask[16]`, relative tree-depth attention (`verify_attend_wmma_q8` & `verify_attend_split_k`, all `Priv=0`), and ancestor-indexed 4-tap `k/v/attn/ffn` ShortConvs — reusing 100% of existing captured verify HIP Graphs with zero extra VRAM.
    - Added single-launch `settle_tree_rows` (`V=21, Priv=0`) + `compact_tree_aux` (`V=6, Priv=0`) for in-place KV compaction, SWA-1024 ring-wrap undo restoration, and exact 4-tap conv history commit (`~0.02 ms/step`), paired with online `tree_tau_calib` Bayesian `B`-selection, lossless deterministic tree verification (`T > 0`), pure SAM (`B=8..64`), and Hybrid Deep-Chain auto-switching.
    - Live A/B wins over linear DFlash2 (`NVFP4-23 kv=q4`, `B=1 = 155 t/s`): **`+5.3%` to `+31.0%`** on `T=0.6` reasoning (`364.4–372.5 t/s`, `tau: 5.15–6.49 → 7.13–7.28`), **`+7.5–11.4%`** on EN prose (`156.5–162.0 t/s`, beating `B=1` even at `T=0.6`), **`+6.6–6.9%`** on Polish prose (`153.3–154.2 t/s`), **`+7.9%`** adaptive / **`+27.8%`** fixed `B=8` (`206.4 t/s`) on hard C++20 SPSC, **`+9.1%`** on `128k` EN prose (`114.5 → 124.9 t/s`), and `+1.5%` at `256k` resident (`NVFP4-All`, `2,501 MiB` free VRAM).
  - **Full HTTP/SSE server integration (`scripts/arcan_server.py --draft <dir>`):** real-time block-streaming SSE/NDJSON across OpenAI, Anthropic, Ollama, and llama.cpp endpoints, synchronized multi-turn target + draft prefix KV caching, `stop_sequences`, `presence_penalty`/`frequency_penalty`, `speculative` health/timing telemetry, and clean mid-stream client-abort cancellation.
- **Universal First-Class Multi-Quant Verify (`NVFP4`, `IQ4_NL`, `Q5_K`, `Q8_0`):**
  - Unlocked lightweight **`MaxB=4`** 2-deep FIFO MoE verify (`verify_moe_gate_up_q8` / `verify_moe_down_q8`, `Priv=0`) and templatized **hybrid Scalar + INT8 WMMA MoE verify** (`verify_moe_gate_up_hybrid` / `verify_moe_down_hybrid`, `NTiles=1,2`, `Priv=0`) across **all 4 tile formats** (`MegaNVFP4Tile16`, `MegaIQ4Tile16`, `MegaQ5KTile16`, `Q8Tile16`, including 16B half-wave `Q8_0` loads and Q5_K `sx_tot` sum correction).
  - **`IQ4_NL` (`16.42 GiB`) verify latency slashed** by **`-0.70 ms` @B4** (`11.07 → 10.37 ms`), **`-0.45 ms` @B8** (`12.63 → 12.18 ms`), and **`-0.88 ms` @B12** (`14.71 → 13.83 ms`), making `IQ4_NL` faster than `NVFP4` across every batch size (`B=1..32`) and matching `NVFP4-All` in `Verify B=32` (`25.04 ms`).
- **New Plain Decode, Prefill & `kv=q8` Records Across All 5 Models (Zero Regressions):**
  - **`NVFP4-All`:** **`159.09 tok/s`** @16 (`q8`), **`146.25 tok/s`** @16k (`q4`, `+3.9 tok/s` vs `v0.2`), **`102.82–103.24 tok/s`** @128k (`q8`), **`101.32 tok/s`** (`9.87 ms`) @256k (`q4`, `3,052 MiB` free), **`76.46 tok/s`** @512k resident (`1,211 MiB` free), and **`6,627 tok/s`** @4k / **`5,785 tok/s`** @32k WMMA prefill.
  - **`NVFP4-23` (`14.99 GiB`) & `UD-Q4_K_M` (`15.47 GiB`):** both break **`100+ tok/s` at `256k` resident** (`100.59–100.93 tok/s` and `100.13–100.25 tok/s`).
  - **`NVFP4` & `IQ4_NL` (`16.42 GiB`):** **`+2.4 to +3.1 tok/s`** faster `B=1` decode across `16..32k` (`IQ4_NL` `kv=q8`: `151.41 → 155.20 tok/s` @16, `129.05 → 133.05 tok/s` @32k).

### Kernel & Runtime Optimizations
- **Infinity Cache L3 Preservation for `Q8_0` & Prefill (`inkling_decode.hip.cpp`, `inkling_experts.hip.cpp`, `inkling_fused_tail.hip.hpp`):**
  - Enabled non-temporal `nt_moe` / `nt_wo` loads for `Q8_0` expert layers (`expert_quant == 108`), preventing `blk.20..23` from flushing the 80 MB L3 cache on `NVFP4`, `IQ4_NL`, `NVFP4-23`, and `UD-Q4_K_M`.
  - Upgraded `Q8Tile16` in `fused_gate_up_stage` and `fused_down_stage` from 1-deep to unified 2-deep FIFO prefetch (`V=66, Priv=0`, full `8 blk/WGP`).
  - Switched `load_coop_b` (`IQ4`, `NVFP4`, `Q5K`, `Q8`) in `down_coop` and `parts_f16` reads in `reduce_routes_post_conv_f16` to `inkling_ntload`, stopping single-use prefill MoE weights from evicting `parts_f16` from L3 (`reduce_routes` 3–4× faster).
- **Hybrid Work-Stealing Global Q4 Attention (`inkling_decode.hip.cpp`):**
  - `attend_decode_q4_far_exactwgp` (`V=186, Priv=0`) uses zero-atomic static stride for `num_tiles < 128` (`<=32k`) and dynamic `atomicAdd` work-stealing for `num_tiles >= 128` (`>=64k`), cutting WGP tail imbalance by ~90% (`full - tot = 0.063 ms` at `256k`, recovering `+4.1–4.5 tok/s` at `256k`).
- **Double-Buffered Fused QKV & Loop/Verify Fusion (`inkling_decode.hip.cpp`, `inkling_loop_controls.hip.cpp`):**
  - Double-buffered `qkv_partials[2]` eliminates the second `lds_sync()` in `fused_qkv_local_attn_decode` (`1.51 → 1.48 ms` across 40 layers) and `fused_qkv_global_near_q4_decode`.
  - Added fused verify loop-control kernels (`loop_apply_verify_q8_fused`), WMMA QKV/LM-Head verify (`B>=4`), fused `verify_router_q8_fused`, fused `verify_attn_post_conv_72` / `verify_moe_combine_post_conv_72`, KV state `snapshot_size` / `save_state` / `restore_state`, and strict Windows PAL LRU graph budgeting (`INKLING_VERIFY_MAX_SEGS`).

### Verification
- Hard Zero-Spill ELF Gate PASS across all 4 DLLs (`inkling_decode.dll`: `845` kernels, `inkling_experts.dll`: `216`, `inkling_loop_controls.dll`: `87`, `inkling_dflash2.dll`: `146`; `Priv=0` on all active decode, prefill, verify `MaxB=4`, hybrid INT8 WMMA, UBTree verify/settle, and DFlash2 kernels).
- Verified exact `B=12` (`11/11`) & `B=24` (`23/23`) token parity across `NVFP4-23`, `NVFP4`, `IQ4_NL`, `Q5_K` INT8 WMMA vs scalar logit parity (`12/12 argmax_eq, cos=0.999974..0.999998`), branching 12-node UBTree verify & non-contiguous path settle parity (`12/12` argmax across `kv=q4` & `kv=q8`, SWA-1024 ring-wrap undo, HIP Graph dynamic star/chain/UBTree reuse, 11-child twin-star `0.000000` branch isolation), prefill parity (`cos=1.000000, max_abs=0.0000`), `arcan_server.py --draft` multi-protocol HTTP/SSE/NDJSON E2E (`OpenAI`/`Anthropic`/`Ollama`/`llama.cpp`, multi-turn KV cache hit & mid-stream abort recovery, UBTree enabled), `test_arcan_sampling.py` (`6/6`), and **`SYS_TDR=0`** across the entire 5-model `q4` + `q8` benchmark matrix up to `256k`/`512k`.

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
