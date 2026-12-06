# Hybrid Diagonal PHOTON for Looped Transformers (`Inkling-2-Mini` in Arcan v0.35)

**Goal:** Fit `512k–1M` full-context inference (`NVFP4-All`, `Q4` global KV / `Q8` local SWA KV) into a single 20 GB consumer GPU (**AMD Radeon RX 7900 XT**, Windows 11, ROCm 6.2, native HIP engine **Arcan**) with **100% strict NIAH accuracy** and **no sparse or eviction attention** (no Quest) — using full-context **PHOTON (`B=4`)** KV compression.

**Headline Result:** **35/35 (`100%`) strict exact match** and **35/35 clean stop** across `4k → 512k` (`524,267` tokens) at **`104.5 tok/s` (`B=1`)**, **`+0.036` (`0.48%`) PPL overhead**, and **`2.06 GiB` total KV (`2.96 GiB` VRAM free, zero weight offloading)**.

---

## 1. Hybrid `5,23` Architecture (Exploiting Looped Global Layers)

`thinkingmachines/Inkling-2-Mini` executes **24 physical layers across 48 logical visits** (`L0–L5` prelude, `L6–L17` core looped 3×, `L18–L23` postlude), including **8 global attention visits**:

- **`L5` (entry)** and **`L23` (exit)** execute **once each** (`2/8` global visits).
- **`L11` and `L17`** sit inside the 3× looped core and execute **6 times total** (`visits 11, 17, 29, 35, 41, 47`).

Compressing all 8 global visits collapsed multi-needle exact recall (`6/30` across `4k–256k`), because `L5` and `L23` anchor verbatim lexical copy-in and copy-out.

**Hybrid `5,23` Design (`kernels/inkling_photon.hip.hpp`, `kernels/inkling_decode.hip.cpp`):**
- Keep `L5` and `L23` **100% uncompressed 1:1** in a dedicated `exact_slabs` page pool.
- Apply **PHOTON `B=4`** compression (exact 1,024-token near ring + `4:1` compressed far pages) strictly to the **6 looped core visits** (`L11`, `L17`) in an independent `far_slabs` pool (zero wasted VRAM).
- **Net global KV compression:** `8 / (2 + 6/4) = 2.29×` (cutting total KV at `256k` from `2,501 MB` → `1,175 MB`, and at `512k` down to `2,213 MB / 2.06 GiB`).
- Simply switching from uniform 8/8 compression to Hybrid `5,23` immediately jumped multi-needle recall from `6/30` → `26/30` zero-shot.

---

## 2. Two Silent Physics Bugs Fixed

1. **BF16 AdamW ULP Underflow:** Storing trainable compressor parameters in `bfloat16` made AdamW updates (`lr = 1.2e-4`) smaller than half a BF16 ULP (`~0.0039` around `1.0`), freezing `k_norm`, `v_norm`, and `coarse_bias` completely (`0.000000` movement). Switching all trainable parameters to **FP32 master weights** fixed optimization.
2. **Compressed Key Norm Collapse (`0.38×`):** Averaging 4 key vectors after RMSNorm damped compressed key L2 norms by `2.6×` relative to exact keys (and native key L2-clip only clips *down*, never up), starving far-context softmax logits. Calibrating **`k_norm ≈ 2.50`** restored `||k_c|| / ||k_raw|| ≈ 0.95` — instantly lifting *untrained* zero-shot mean-pool Hybrid `5,23` from **`0/5` → `5/5` strict** at both `16k` and `64k`.

---

## 3. Core Discovery: Dense Projection Smears GQA Heads

Training the full dense `1024 × 4096` (`8.4M`-param per layer) `k_proj_w` and `v_proj_w` matrices in FP32 on a small distillation budget (~600 docs) **degraded** recall from `5/5` zero-shot down to `1/5` at `64k`. A 10-config factorial ablation (`16K @ LS=256K`) isolated the exact cause:

| Config (`16K @ LS=256K`) | Strict NIAH | Clean Stop | `PPL4.5K` | `ΔPPL` | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `0_VANILLA_EXACT` (uncompressed ref) | `5/5` | `5/5` | `7.399` | `+0.000` | Exact baseline |
| `7_ZERO_knorm1.0` (untrained, `k_norm=1.0`) | `0/5` | `3/5` | `7.578` | `+0.179` | Key norm collapse (`0.38×`) starves far attention |
| `8_ZERO_knorm2.5` (untrained, `k_norm=2.5`, no LoRA) | `5/5` | `5/5` | `7.483` | `+0.084` | Restoring key norm alone recovers `5/5` (and `5/5` at `64k`) |
| `9_PURE_SWA_L11_L17` (`coarse_bias = -100`) | `0/5` | `2/5` | `7.553` | `+0.154` | Looped core far-context is mandatory (`L5+L23` alone fail) |
| `1_FP32_s150_orig` (naive dense `1024×4096`, 150 steps) | `3/5` | `4/5` | `7.468` | `+0.069` | `4.2M` noisy off-diagonal weights smear the 8 GQA KV heads |
| `6_OLDcomp_NEWlora` (clean compressor + new LoRA) | `5/5` | `5/5` | `7.473` | `+0.074` | Proved LoRA helped while dense `k_proj_w/v_proj_w` hurt |
| **`Phase 3 Diagonal diag_BEST` (75 steps)** | **`5/5`** | **`5/5`** | **`7.434`** | **`+0.036`** | **Head-isolated diagonal mask cuts PPL gap by >2×, 100% recall** |

---

## 4. Head-Clean Diagonal PHOTON + FP32 LoRA (`75 steps`, `39.5 MB`)

- **Hard Block-Diagonal Mask (`DIAG_MASK = [I_1024, I_1024, I_1024, I_1024]`):** Initialized from calibrated `k_norm = 2.50` mean-pool (`5/5` at step 0) and masked `k_proj_w` / `v_proj_w` weights and gradients every step (`off_max = 0.000000` permanently). Only the `4,096` head-isolated temporal weights per matrix + `k_norm`/`v_norm`/biases + `coarse_bias` + FP32 `LoRA (r=32)` on `L11` & `L17` (`Q/K/V/O/Gate`) are trained (`L5` & `L23` stay frozen 1:1).
- **100% Kernel Drop-In & Auto-Detected Block-Diagonal Fast Path:** Loaded via a pure-Python `.safetensors` reader in `scripts/run_inkling.py` (`39.47 MB`, 34 tensors; `present_layers` auto-detects Hybrid `5,23`) with LoRA deltas merged directly into `L11`/`L17` Q8 weights on upload. When `off_max == 0` (exact block-diagonal checkpoint; override via `INKLING_PHOTON_FORCE_DENSE=1`), Arcan automatically compacts the compressor weights to `FP16[B][1024]` (**`-32 MB` VRAM**) and dispatches `photon_compress_{decode_step,ring_range,verify_committed,wide}_diag` (`2` blocks/chunk, `V=28..32, LDS=4..32 B, Priv=0, 8 blk/WGP`) while retaining full dense fallback. This eliminates the every-4th-token `pos % 4 == 3` decode compression spike (**`+0.409 → +0.032 ms`** `q4`, **`+0.408 → +0.038 ms`** `q8`) and lifts `NVFP4-All` PHOTON throughput (`Dec@4k`: **`155.31 t/s`** `q4` / **`152.34 t/s`** `q8`; `Dec@16k`: **`153.82 t/s`** `q4`; `PF4k`: **`6,295 t/s`** `q4` / **`6,300 t/s`** `q8`; `PF16k`: **`6,070 t/s`** `q4`, `-60.3 ms`), with `0.0000000` `DIAG`-vs-`DENSE` parity on `verify_committed` (`2,048` tokens) and `pf1280`/`st1280` and `32/32` exact decode tokens.
- **Distillation Recipe (44 min on Colab G4 96 GB):** Pure-KL distillation + weighted hidden-state cosine alignment (`0.25·cos18 + 0.35·cos23`) on **50% FineWeb-Edu prose** + **50% hard multi-needle chat** (repetitive log templates, twice-repeated distractors, and **`160×` loss weight on the first 2 answer tokens** + `40×` on remaining answer & `<|end_message|>` tokens to prevent teacher-forcing dilution).
- **OOD Validation (`step 75`):** `PPL4.5K = 7.434` (`+0.036` / `0.48%` over Vanilla `7.399`), `20/20` strict (`5/5` each across `16K/32K × LS=256K/512K`).

---

## 5. Verified Benchmarks on RX 7900 XT (20 GB VRAM, Windows 11, Arcan)

Measured with `Inkling-2-Mini-NVFP4-All.gguf`, `kv_type=q4`, `use_graph=True`, and `inkling2_mini_hybrid523_B4_diag_BEST.safetensors`:

### 5.1 End-to-End `4k → 512k` OOD 5-Needle Recall, Speed & VRAM

| Context (`L`) | 5-NIAH Strict | Clean Stop | Prefill Speed (Time) | `B=1` Decode (Latency) | Total KV Cache | Free VRAM | Offloading |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4,086` (`4k`) | **`5/5`** | `5/5` | `5,867 tok/s` (`0.7s`) | — | `122.9 MB` | `4.92 GiB` | None |
| `16,409` (`16k`) | **`5/5`** | `5/5` | `5,548 tok/s` (`3.0s`) | **`151.3 tok/s`** (`6.61 ms`) | `184.3 MB` | `4.81 GiB` | None |
| `32,763` (`32k`) | **`5/5`** | `5/5` | `5,226 tok/s` (`6.3s`) | — | `231.5 MB` | `4.76 GiB` | None |
| `65,524` (`64k`) | **`5/5`** | `5/5` | `4,076 tok/s` (`16.1s`) | — | `363.6 MB` | `4.64 GiB` | None |
| `131,040` (`128k`) | **`5/5`** | `5/5` | `3,400 tok/s` (`38.5s`) | **`135.6 tok/s`** (`7.37 ms`) | `627.8 MB` | `4.40 GiB` | None |
| `262,161` (`256k`) | **`5/5`** | `5/5` | `2,856 tok/s` (`91.8s`) | **`124.8 tok/s`** (`8.01 ms`) | **`1,175.2 MB`** | `3.89 GiB` | None |
| **`524,267` (`512k`)** | **`5/5`** | **`5/5`** | **`1,985 tok/s` (`4.4 min`)** | **`104.5 tok/s`** (`9.57 ms`) | **`2,213.3 MB` (`2.06 GiB`)** | **`2.96 GiB`** | **None** |
| **Total (`4k → 512k`)** | **`35/35` (`100%`)** | **`35/35` (`100%`)** | — | **`+25%` vs Vanilla at `256k`** | **`2.13×` smaller vs Vanilla at `256k`** | — | **Zero offload** |

- **vs. Vanilla Q4 at `256k`:** Hybrid Diagonal PHOTON runs at **`124.8 tok/s` vs `99.8 tok/s` (`+25%` faster)** with **`1,175 MB` vs `2,501 MB` total KV (`2.13×` smaller)** and zero recall loss (`5/5` strict).
- **Parity check (`wide2048/graph=1` vs `wide1024/graph=0` vs `step200+wide` vs `save_state/restore_state`):** `max_diff = 0.00000`, `toks_eq = True`.

### 5.2 `1M` (`1,048,576`) Feasibility & Windows 11 WDDM Ceiling

- **Physical Memory Fit & Prefill Verified:** At `context = 1,048,576`, Hybrid `5,23` requires **`4,327.2 MB` (`4.03 GiB`) total KV** (`512` exact pages + `128` far pages + `40` local SWA pages + `6` near rings) vs **`9.00 GiB` Vanilla Q4** (hard OOM on 20 GB). Full **`1,046,532`-token prefill succeeded 100%** at **`1,399 tok/s` (`12.5 min`)**, leaving `1.43 GiB` free VRAM (`host_mapped=[token_embd]`).
- **Windows 11 Desktop WDDM Ceiling (`< 1.5 GiB` Free):** On a live Windows 11 desktop, reserving all `4.03 GiB` of `1M` KV commits `~18.5 / 20 GiB` of VRAM alongside DWM/UI, leaving `< 1.5 GiB` free. At that threshold, WDDM begins paging GPU buffers over PCIe and trips Windows' 2-second display TDR (`Event ID 4101: amduw23g`) during `B=1` decode or `wide_buf` allocation — reproduced in 25 seconds even at `L = 0` immediately after `reserve_kv(1M)`.
- **Practical Takeaway:** **`512k` (`2.96 GiB` free, zero offload, `104.5 tok/s`, `35/35`) is the rock-solid production ceiling on a 20 GB Windows 11 desktop.** Full `1M` fits physically inside 20 GB VRAM and requires either headless Linux ROCm (no WDDM compositor/2s TDR) or a `24 GB+` GPU.

---

## 6. Usage (CLI & HTTP Server)

Download the trained checkpoint from [Arcan Release `v0.35`](https://github.com/Azcar15/Arcan/releases/tag/v0.35):
- **Weights (`39.47 MB`):** [`inkling2_mini_hybrid523_B4_diag_BEST.safetensors`](https://github.com/Azcar15/Arcan/releases/download/v0.35/inkling2_mini_hybrid523_B4_diag_BEST.safetensors)
- **SHA-256:** `13550f82704359412bb6f59b121de19369fb3c07ffca3943c3842666f09b4700`

```powershell
# CLI inference up to 512k resident on RX 7900 XT (20 GB, zero offload)
python scripts\run_inkling.py `
  --model path\to\Inkling-2-Mini-NVFP4-All.gguf `
  --kv-type q4 `
  --context 528384 `
  --photon path\to\inkling2_mini_hybrid523_B4_diag_BEST.safetensors `
  --prompt "Hello from 512k resident Hybrid Diagonal PHOTON!" `
  --generate 128

# Multi-protocol HTTP server (OpenAI / Anthropic / Ollama / llama.cpp)
python scripts\arcan_server.py `
  --model path\to\Inkling-2-Mini-NVFP4-All.gguf `
  --kv-type q4 `
  --context 528384 `
  --photon path\to\inkling2_mini_hybrid523_B4_diag_BEST.safetensors `
  --port 8080
```

> Optional overrides: `--photon-keep-exact 5,23` (or `INKLING_PHOTON_KEEP_EXACT=5,23`; Hybrid `5,23` checkpoints containing only `L11`/`L17` tensors auto-detect `keep_exact=[5, 23]` automatically) and `INKLING_PHOTON_FORCE_DENSE=1` (force dense `1024×(B·1024)` compressor fallback).

---

## 7. References

- **PHOTON:** Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa & Akira Sakai, *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) — inspiration for Arcan's Hybrid Diagonal KV-cache compression retrofit.
- **Inkling-2-Mini:** Thinking Machines Lab ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0).
- **LoRA:** Edward J. Hu, Yelong Shen, Phillip Wallis et al., *"LoRA: Low-Rank Adaptation of Large Language Models"* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)).
- **FineWeb-Edu:** Guilherme Penedo et al. (Hugging Face), *"The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"* ([arXiv:2406.17557](https://arxiv.org/abs/2406.17557)).
