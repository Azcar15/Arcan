# Hybrid Diagonal PHOTON KV Compression (Experimental — Temporarily Disabled)

> **Status: EXPERIMENTAL / TEMPORARILY DISABLED**
>
> PHOTON KV-cache compression in Arcan is currently an **experimental format** and has been **temporarily disabled by default** because it suffers from **very high quality loss** in real-world generation.
>
> All previously reported PHOTON benchmark, perplexity, and NIAH results have been removed. Do **not** use PHOTON for production inference — use Arcan's exact uncompressed `Q4` or `Q8` paged KV cache instead (`128k–256k` resident on 20 GB VRAM, `512k` resident with `INKLING_HOST_EMBED=1`).

---

## Why PHOTON Is Disabled

- Compressing global KV states (`4:1` chunked pooling/projection) introduces **very high quality loss** on real long-context reasoning, coding, and generation tasks, even when synthetic recall probes appear to pass.
- Until a genuinely low-loss compression formulation or training recipe is validated on full downstream quality benchmarks, the PHOTON runtime path is gated off by default in `scripts/run_inkling.py` and `scripts/arcan_server.py`.

---

## Experimental Architecture Overview (Code Reference Only)

The experimental HIP kernels remain in the repository strictly for research and future iteration:

- **Files:** `kernels/inkling_photon.hip.hpp`, dual `exact_slabs`/`far_slabs` pools in `kernels/inkling_decode.hip.cpp`, and the `.safetensors` loader in `scripts/run_inkling.py`.
- **Design:** Keeps single-visit global layers (`L5`, `L23`) uncompressed (`exact_slabs`) while applying chunked `B=4`/`B=8` compression (`photon_compress_*_diag` / `photon_compress_*_wmma`) to the looped core global visits (`L11`, `L17`).
- **Explicit Research Opt-In:** Passing `--photon` or `INKLING_PHOTON` raises an error unless `INKLING_PHOTON_EXPERIMENTAL=1` is also set explicitly in the environment.

---

## References

- **PHOTON:** Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa & Akira Sakai, *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"* ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) — inspiration for Arcan's experimental KV-cache compression prototype.
- **Inkling-2-Mini:** Thinking Machines Lab ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0).
