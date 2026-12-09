#ifndef INKLING_VERIFY_HIP_HPP
#define INKLING_VERIFY_HIP_HPP

// Dedicated small-batch (B <= 8) speculative verification kernels for Arcan:
//   - Multi-token Q8Tile16 dense GEMM (QKV/Gate/Rel/Sink/k_dyn/v_dyn/W_o)
//   - Multi-Q Split-K Attention for local Q8 SWA and global paged Q4/Q8/F16 KV
//   - Exact UndoVisit snapshot for begin_draft()/settle_draft() rollback
//   - On-GPU B<=8 router + LDS expert grouping + grouped small-M NVFP4/IQ4/Q5K/Q8 MoE
//   - Multi-token Q8Tile16 LM Head with on-GPU argmax + optional softcapped logits
//   - Zero-cost 4-layer DFlash2 auxiliary feature capture [visit 5, 23, 41, 48]

namespace {

constexpr int verify_max_b = 64;
constexpr int verify_tree_max_b = 16;
constexpr int verify_max_groups = verify_max_b * 8; // 512
constexpr int verify_max_splits = 64;
constexpr int verify_attn_partial_slots = 32 * verify_max_splits; // 2048 (count * n_splits <= 2048 -> zero extra VRAM!)

struct VerifyStep {
    int32_t  tokens[verify_max_b];
    int32_t  position;
    int32_t  draft_start; // -1 if outside draft, else >= 0
    int32_t  is_tree;     // 0 = linear, 1 = UBTree topology (count <= 16)
    int32_t  pad;
    int8_t   tree_depth[verify_tree_max_b];
    int8_t   tree_parent[verify_tree_max_b];
    int8_t   tree_p2[verify_tree_max_b];
    int8_t   tree_p3[verify_tree_max_b];
    uint16_t tree_mask[verify_tree_max_b];
};

struct VerifyExpertGroup {
    int32_t expert;
    int32_t count;
    int32_t jobs[verify_max_b]; // each job = tok * 8 + route
};

struct VerifyAuxScratch {
    alignas(16) VerifyStep dev_step;
    alignas(16) InklingQ8Act q8_in[3 * verify_max_b * (q_width / 32)];
    alignas(16) uint32_t q_i8[verify_max_b][q_heads][32];
    alignas(16) float q_sc[verify_max_b][q_heads];
    alignas(16) float r_f32[verify_max_b][q_heads][rel_width];
    alignas(16) float attn_partial[verify_attn_partial_slots * q_heads * partial_width];
    alignas(16) float router_logits[verify_max_b][128];
    alignas(16) float route_weights[verify_max_groups];
    alignas(16) VerifyExpertGroup groups[verify_max_groups];
    uint32_t num_groups;
    uint32_t num_heavy_groups;
    uint32_t router_done;
    uint32_t pad_g;
    alignas(16) InklingQ8Act hidden_q8[verify_max_groups * (1152 / 32)];
    alignas(16) float moe_contrib[verify_max_groups * width];
    alignas(16) InklingQ8Act head_q8[verify_max_b * (width / 32)];
    alignas(16) float arg_val[verify_max_b * argmax_blocks];
    alignas(16) int32_t arg_idx[verify_max_b * argmax_blocks];
    uint32_t arg_done;
    uint32_t pad_a[3];
    alignas(16) uint64_t xray_ticks[16];
    uint64_t xray_prev;
    uint64_t xray_pad;
    alignas(16) float loop_block_sq[3 * verify_max_b * (width / 32)];
    alignas(16) uint32_t loop_done[64];
    alignas(16) uint32_t attn_far_ctr[kv_heads * 4];
};

__global__ __launch_bounds__(1) void verify_xray_stamp(VerifyAuxScratch * __restrict__ va, int prev_tag, bool is_first) {
    const uint64_t now = inkling_realtime();
    if (is_first) {
        for (int i = 0; i < 16; ++i) va->xray_ticks[i] = 0ull;
    } else if (prev_tag >= 0 && prev_tag < 16) {
        const uint64_t prev = va->xray_prev;
        if (now > prev) va->xray_ticks[prev_tag] += (now - prev);
    }
    va->xray_prev = now;
}

// ---------------------------------------------------------------------------
// 0. Graph-capturable VerifyStep wrappers (embed / kv_prep / kv_commit / post_conv)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(block) void verify_embed_step(
        const Q8 * __restrict__ weights, const VerifyStep * __restrict__ host_step,
        VerifyAuxScratch * __restrict__ va, const float * __restrict__ gamma,
        WideScratch * __restrict__ ws) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && host_step) {
        va->dev_step = *host_step;
    }
    const int t = blockIdx.x;
    const int tok = host_step ? host_step->tokens[t] : va->dev_step.tokens[t];
    embed_row(weights, tok, gamma, ws->residual[0][t]);
}

template<int TokBlk = 4>
__global__ __launch_bounds__(128) void verify_prepare_kv_step(
        WideScratch * scratch, Slot slot, const float * k_conv, const float * v_conv,
        bool local, const VerifyStep * step, int pos_imm, int count) {
    const int position = step ? step->position : pos_imm;
    const int kv_head = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int c4 = kv_head * 32 + lane;
    const int c0 = c4 * 4;
    const int t0 = blockIdx.y * TokBlk;
    const int t_end = count < (t0 + TokBlk) ? count : (t0 + TokBlk);

    const float4 * kt = reinterpret_cast<const float4 *>(k_conv) + c0;
    const float4 * vt = reinterpret_cast<const float4 *>(v_conv) + c0;
    const float4 kt0 = kt[0], kt1 = kt[1], kt2 = kt[2], kt3 = kt[3];
    const float4 vt0 = vt[0], vt1 = vt[1], vt2 = vt[2], vt3 = vt[3];

    auto load_kv_row = [&](int s, const float * hist_base, auto && src_fn) -> float4 {
        const int abs_p = position + s;
        if (s >= 0) return src_fn(s);
        if (abs_p >= 0) {
            return reinterpret_cast<const float4 *>(hist_base + size_t(abs_p % 3) * kv_width)[c4];
        }
        return float4{0.0f, 0.0f, 0.0f, 0.0f};
    };

    auto k_src = [&](int s) -> float4 { return reinterpret_cast<const float4 *>(scratch->k[s])[c4]; };
    auto v_src = [&](int s) -> float4 { return reinterpret_cast<const float4 *>(scratch->v[s])[c4]; };
    const float * hk = slot.history;
    const float * hv = slot.history + 3 * kv_width;

    float4 kr0 = load_kv_row(t0 - 3, hk, k_src);
    float4 kr1 = load_kv_row(t0 - 2, hk, k_src);
    float4 kr2 = load_kv_row(t0 - 1, hk, k_src);
    float4 vr0 = load_kv_row(t0 - 3, hv, v_src);
    float4 vr1 = load_kv_row(t0 - 2, hv, v_src);
    float4 vr2 = load_kv_row(t0 - 1, hv, v_src);

    for (int t = t0; t < t_end; ++t) {
        const float4 kr3 = reinterpret_cast<const float4 *>(scratch->k[t])[c4];
        const float4 vr3 = reinterpret_cast<const float4 *>(scratch->v[t])[c4];
        const float4 k_dt = !local
            ? *reinterpret_cast<const float4 *>(scratch->k_taps[t] + kv_head * 4)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        const float4 v_dt = !local
            ? *reinterpret_cast<const float4 *>(scratch->v_taps[t] + kv_head * 4)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};

        const float k0 = conv4_ch(kr0.x, kr1.x, kr2.x, kr3.x, kt0, !local, k_dt);
        const float k1 = conv4_ch(kr0.y, kr1.y, kr2.y, kr3.y, kt1, !local, k_dt);
        const float k2 = conv4_ch(kr0.z, kr1.z, kr2.z, kr3.z, kt2, !local, k_dt);
        const float k3 = conv4_ch(kr0.w, kr1.w, kr2.w, kr3.w, kt3, !local, k_dt);
        const float v0 = conv4_ch(vr0.x, vr1.x, vr2.x, vr3.x, vt0, !local, v_dt);
        const float v1 = conv4_ch(vr0.y, vr1.y, vr2.y, vr3.y, vt1, !local, v_dt);
        const float v2 = conv4_ch(vr0.z, vr1.z, vr2.z, vr3.z, vt2, !local, v_dt);
        const float v3 = conv4_ch(vr0.w, vr1.w, vr2.w, vr3.w, vt3, !local, v_dt);

        const float ks = wave_sum_all(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
        const float vs = wave_sum_all(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
        const float k_sc = fminf(1.0f, 22.627416610717773f / (sqrtf(ks) + epsilon));
        const float v_sc = rsqrtf(vs / dim + epsilon);

        struct { __half2 a, b; } kh{
            __floats2half2_rn(k0 * k_sc, k1 * k_sc),
            __floats2half2_rn(k2 * k_sc, k3 * k_sc)
        };
        struct { __half2 a, b; } vh{
            __floats2half2_rn(v0 * v_sc, v1 * v_sc),
            __floats2half2_rn(v2 * v_sc, v3 * v_sc)
        };
        __builtin_memcpy(reinterpret_cast<uint2 *>(scratch->key[t]) + c4, &kh, 8);
        __builtin_memcpy(reinterpret_cast<uint2 *>(scratch->value[t]) + c4, &vh, 8);

        kr0 = kr1; kr1 = kr2; kr2 = kr3;
        vr0 = vr1; vr1 = vr2; vr2 = vr3;
    }
}

__global__ __launch_bounds__(block) void verify_commit_kv_step(
        WideScratch * scratch, Slot slot, const VerifyStep * step, int pos_imm, int count) {
    const int position = step ? step->position : pos_imm;
    const int t = blockIdx.x;
    const int pos = position + t;
    const int c8 = threadIdx.x;
    if (t >= count - slot.capacity) {
        if (slot.kv_kind == kv_kind_q8) {
            commit_wide_kv_token_q8(scratch, slot, t, pos, c8);
        } else if (slot.kv_kind == kv_kind_q4) {
            commit_wide_kv_token_q4(scratch, slot, t, pos, c8);
        } else {
            const size_t dst = size_t(pos % slot.capacity) * (kv_width / 8) + c8;
            reinterpret_cast<uint4 *>(slot.k)[dst] = reinterpret_cast<const uint4 *>(scratch->key[t])[c8];
            reinterpret_cast<uint4 *>(slot.v)[dst] = reinterpret_cast<const uint4 *>(scratch->value[t])[c8];
        }
    }
    if (t >= max(0, count - 3)) {
        const size_t row = size_t(pos % 3) * (kv_width / 4);
        const float4 * sk = reinterpret_cast<const float4 *>(scratch->k[t]);
        const float4 * sv = reinterpret_cast<const float4 *>(scratch->v[t]);
        float4 * hk = reinterpret_cast<float4 *>(slot.history) + row;
        float4 * hv = reinterpret_cast<float4 *>(slot.history + 3 * kv_width) + row;
        hk[c8] = sk[c8];
        hk[c8 + 128] = sk[c8 + 128];
        hv[c8] = sv[c8];
        hv[c8 + 128] = sv[c8 + 128];
    }
}

struct VerifyQ8ActUni {
    uint4 q0;
    uint4 q1;
    float scale;
};

__device__ __forceinline__ VerifyQ8ActUni verify_load_act_uni(const InklingQ8Act * __restrict__ xp) {
    VerifyQ8ActUni out;
    out.q0 = *reinterpret_cast<const uint4 *>(&xp->q[0]);
    out.q1 = *reinterpret_cast<const uint4 *>(&xp->q[4]);
    out.scale = xp->scale;
    return out;
}

__device__ __forceinline__ float verify_eval_q8_half_dot_f(
        const uint4 & v, float wsf, float xs, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
    int32_t acc = inkling_sudot4(v.x, x0, 0);
    acc = inkling_sudot4(v.y, x1, acc);
    acc = inkling_sudot4(v.z, x2, acc);
    acc = inkling_sudot4(v.w, x3, acc);
    return float(acc) * (wsf * xs);
}

struct VerifyUnpackedNVFP4 {
    uint32_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    float d_lo, d_hi;
};

struct VerifyUnpackedIQ4 {
    uint32_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    float sc;
};

struct VerifyUnpackedQ5K {
    uint32_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    float d, m;
};

struct VerifyUnpackedQ8 {
    uint4 v0, v1;
    float sc;
};

__device__ __forceinline__ VerifyUnpackedNVFP4 verify_unpack_tile(const FusedNVFP4Raw & raw) {
    return {
        mega_nvfp4_lookup_4(raw.v.x), mega_nvfp4_lookup_4(raw.v.x >> 4),
        mega_nvfp4_lookup_4(raw.v.y), mega_nvfp4_lookup_4(raw.v.y >> 4),
        mega_nvfp4_lookup_4(raw.v.z), mega_nvfp4_lookup_4(raw.v.z >> 4),
        mega_nvfp4_lookup_4(raw.v.w), mega_nvfp4_lookup_4(raw.v.w >> 4),
        mega_ue4m3_to_f32(raw.sc_pair & 0xFFu),
        mega_ue4m3_to_f32(raw.sc_pair >> 8)
    };
}

__device__ __forceinline__ VerifyUnpackedIQ4 verify_unpack_tile(const FusedIQ4Raw & raw) {
    return {
        mega_iq4_lookup_4(raw.v.x), mega_iq4_lookup_4(raw.v.x >> 4),
        mega_iq4_lookup_4(raw.v.y), mega_iq4_lookup_4(raw.v.y >> 4),
        mega_iq4_lookup_4(raw.v.z), mega_iq4_lookup_4(raw.v.z >> 4),
        mega_iq4_lookup_4(raw.v.w), mega_iq4_lookup_4(raw.v.w >> 4),
        __half2float(raw.sc)
    };
}

__device__ __forceinline__ VerifyUnpackedQ5K verify_unpack_tile(const FusedQ5KRaw & raw) {
    const uint32_t qh = raw.meta.x;
    Half2 dm_v;
    __builtin_memcpy(&dm_v, &raw.meta.y, 4);
    return {
        mega_q5k_unpack_4(raw.v.x, qh), mega_q5k_unpack_4(raw.v.x >> 4, qh >> 16),
        mega_q5k_unpack_4(raw.v.y, qh >> 4), mega_q5k_unpack_4(raw.v.y >> 4, qh >> 20),
        mega_q5k_unpack_4(raw.v.z, qh >> 8), mega_q5k_unpack_4(raw.v.z >> 4, qh >> 24),
        mega_q5k_unpack_4(raw.v.w, qh >> 12), mega_q5k_unpack_4(raw.v.w >> 4, qh >> 28),
        float(dm_v[0]), float(dm_v[1])
    };
}

__device__ __forceinline__ VerifyUnpackedQ8 verify_unpack_tile(const FusedQ8Raw & raw) {
    return {raw.v0, raw.v1, __half2float(raw.sc)};
}

__device__ __forceinline__ float verify_eval_unpacked(const VerifyUnpackedNVFP4 & u, const VerifyQ8ActUni & x) {
    int32_t acc_lo = inkling_sudot4(u.lo0, x.q0.x, 0);
    int32_t acc_hi = inkling_sudot4(u.hi0, x.q1.x, 0);
    acc_lo = inkling_sudot4(u.lo1, x.q0.y, acc_lo);
    acc_hi = inkling_sudot4(u.hi1, x.q1.y, acc_hi);
    acc_lo = inkling_sudot4(u.lo2, x.q0.z, acc_lo);
    acc_hi = inkling_sudot4(u.hi2, x.q1.z, acc_hi);
    acc_lo = inkling_sudot4(u.lo3, x.q0.w, acc_lo);
    acc_hi = inkling_sudot4(u.hi3, x.q1.w, acc_hi);
    return fmaf(float(acc_lo), u.d_lo, float(acc_hi) * u.d_hi) * x.scale;
}

__device__ __forceinline__ float verify_eval_unpacked(const VerifyUnpackedIQ4 & u, const VerifyQ8ActUni & x) {
    int32_t acc = inkling_sudot4(u.lo0, x.q0.x, 0);
    acc = inkling_sudot4(u.hi0, x.q1.x, acc);
    acc = inkling_sudot4(u.lo1, x.q0.y, acc);
    acc = inkling_sudot4(u.hi1, x.q1.y, acc);
    acc = inkling_sudot4(u.lo2, x.q0.z, acc);
    acc = inkling_sudot4(u.hi2, x.q1.z, acc);
    acc = inkling_sudot4(u.lo3, x.q0.w, acc);
    acc = inkling_sudot4(u.hi3, x.q1.w, acc);
    return (u.sc * x.scale) * float(acc);
}

__device__ __forceinline__ float verify_eval_unpacked(const VerifyUnpackedQ5K & u, const VerifyQ8ActUni & x) {
    int32_t acc = inkling_sudot4(u.lo0, x.q0.x, 0);
    acc = inkling_sudot4(u.hi0, x.q1.x, acc);
    acc = inkling_sudot4(u.lo1, x.q0.y, acc);
    acc = inkling_sudot4(u.hi1, x.q1.y, acc);
    acc = inkling_sudot4(u.lo2, x.q0.z, acc);
    acc = inkling_sudot4(u.hi2, x.q1.z, acc);
    acc = inkling_sudot4(u.lo3, x.q0.w, acc);
    acc = inkling_sudot4(u.hi3, x.q1.w, acc);
    int32_t sx = inkling_sudot4(0x01010101u, x.q0.x, 0);
    sx = inkling_sudot4(0x01010101u, x.q0.y, sx);
    sx = inkling_sudot4(0x01010101u, x.q0.z, sx);
    sx = inkling_sudot4(0x01010101u, x.q0.w, sx);
    sx = inkling_sudot4(0x01010101u, x.q1.x, sx);
    sx = inkling_sudot4(0x01010101u, x.q1.y, sx);
    sx = inkling_sudot4(0x01010101u, x.q1.z, sx);
    sx = inkling_sudot4(0x01010101u, x.q1.w, sx);
    return fmaf(float(acc), u.d, float(sx) * u.m) * x.scale;
}

__device__ __forceinline__ float verify_eval_unpacked(const VerifyUnpackedQ8 & u, const VerifyQ8ActUni & x) {
    int32_t acc = inkling_sudot4(u.v0.x, x.q0.x, 0);
    acc = inkling_sudot4(u.v0.y, x.q0.y, acc);
    acc = inkling_sudot4(u.v0.z, x.q0.z, acc);
    acc = inkling_sudot4(u.v0.w, x.q0.w, acc);
    acc = inkling_sudot4(u.v1.x, x.q1.x, acc);
    acc = inkling_sudot4(u.v1.y, x.q1.y, acc);
    acc = inkling_sudot4(u.v1.z, x.q1.z, acc);
    acc = inkling_sudot4(u.v1.w, x.q1.w, acc);
    return (u.sc * x.scale) * float(acc);
}

__device__ __forceinline__ float verify_eval_unpacked_vgpr(const VerifyUnpackedNVFP4 & u, const FusedQ8ActVgpr & x) {
    int32_t acc_lo = inkling_sudot4(u.lo0, x.qlo.x, 0);
    int32_t acc_hi = inkling_sudot4(u.hi0, x.qhi.x, 0);
    acc_lo = inkling_sudot4(u.lo1, x.qlo.y, acc_lo);
    acc_hi = inkling_sudot4(u.hi1, x.qhi.y, acc_hi);
    acc_lo = inkling_sudot4(u.lo2, x.qlo.z, acc_lo);
    acc_hi = inkling_sudot4(u.hi2, x.qhi.z, acc_hi);
    acc_lo = inkling_sudot4(u.lo3, x.qlo.w, acc_lo);
    acc_hi = inkling_sudot4(u.hi3, x.qhi.w, acc_hi);
    return fmaf(float(acc_lo), u.d_lo, float(acc_hi) * u.d_hi) * x.scale;
}

__device__ __forceinline__ float verify_eval_unpacked_vgpr(const VerifyUnpackedIQ4 & u, const FusedQ8ActVgpr & x) {
    int32_t acc = inkling_sudot4(u.lo0, x.qlo.x, 0);
    acc = inkling_sudot4(u.hi0, x.qhi.x, acc);
    acc = inkling_sudot4(u.lo1, x.qlo.y, acc);
    acc = inkling_sudot4(u.hi1, x.qhi.y, acc);
    acc = inkling_sudot4(u.lo2, x.qlo.z, acc);
    acc = inkling_sudot4(u.hi2, x.qhi.z, acc);
    acc = inkling_sudot4(u.lo3, x.qlo.w, acc);
    acc = inkling_sudot4(u.hi3, x.qhi.w, acc);
    return (u.sc * x.scale) * float(acc);
}

__device__ __forceinline__ float verify_eval_unpacked_vgpr(const VerifyUnpackedQ5K & u, const FusedQ8ActVgpr & x) {
    int32_t acc = inkling_sudot4(u.lo0, x.qlo.x, 0);
    acc = inkling_sudot4(u.hi0, x.qhi.x, acc);
    acc = inkling_sudot4(u.lo1, x.qlo.y, acc);
    acc = inkling_sudot4(u.hi1, x.qhi.y, acc);
    acc = inkling_sudot4(u.lo2, x.qlo.z, acc);
    acc = inkling_sudot4(u.hi2, x.qhi.z, acc);
    acc = inkling_sudot4(u.lo3, x.qlo.w, acc);
    acc = inkling_sudot4(u.hi3, x.qhi.w, acc);
    int32_t sx = inkling_sudot4(0x01010101u, x.qlo.x, 0);
    sx = inkling_sudot4(0x01010101u, x.qlo.y, sx);
    sx = inkling_sudot4(0x01010101u, x.qlo.z, sx);
    sx = inkling_sudot4(0x01010101u, x.qlo.w, sx);
    sx = inkling_sudot4(0x01010101u, x.qhi.x, sx);
    sx = inkling_sudot4(0x01010101u, x.qhi.y, sx);
    sx = inkling_sudot4(0x01010101u, x.qhi.z, sx);
    sx = inkling_sudot4(0x01010101u, x.qhi.w, sx);
    return fmaf(float(acc), u.d, float(sx) * u.m) * x.scale;
}

__device__ __forceinline__ float verify_eval_unpacked_vgpr(const VerifyUnpackedQ8 & u, const FusedQ8ActVgpr & x) {
    int32_t acc = inkling_sudot4(u.v0.x, x.qlo.x, 0);
    acc = inkling_sudot4(u.v0.y, x.qlo.y, acc);
    acc = inkling_sudot4(u.v0.z, x.qlo.z, acc);
    acc = inkling_sudot4(u.v0.w, x.qlo.w, acc);
    acc = inkling_sudot4(u.v1.x, x.qhi.x, acc);
    acc = inkling_sudot4(u.v1.y, x.qhi.y, acc);
    acc = inkling_sudot4(u.v1.z, x.qhi.z, acc);
    acc = inkling_sudot4(u.v1.w, x.qhi.w, acc);
    return (u.sc * x.scale) * float(acc);
}

// Co-launched Q-prep + KV-prep in ONE kernel (eliminates 48 barriers/verify step!)
__global__ __launch_bounds__(32) void verify_prepare_qkv_step(
        WideScratch * __restrict__ ws, VerifyAuxScratch * __restrict__ va,
        Slot slot, const float * __restrict__ k_conv, const float * __restrict__ v_conv,
        const float * __restrict__ q_clip, const float * __restrict__ r_clip,
        bool local, const VerifyStep * __restrict__ step, int pos_imm, int count) {
    const int position = step ? step->position : pos_imm;
    const bool is_tree = (step != nullptr) && (step->is_tree != 0);
    const int bid = blockIdx.x;
    const int lane = threadIdx.x;
    const int q_blocks = q_heads * count;
    if (bid < q_blocks) {
        const int t = bid / q_heads;
        const int head = bid - t * q_heads;
        const int pos = position + (is_tree ? int(step->tree_depth[t]) : t);
        const float tau = (local || pos < 8192) ? 1.0f : (1.0f + 0.1f * logf((pos + 1) / 8192.0f));
        const float4 qsv = reinterpret_cast<const float4 *>(q_clip + head * dim)[lane];
        const float4 qv = reinterpret_cast<const float4 *>(ws->q[t] + head * dim)[lane];
        const float4 v{qv.x * qsv.x, qv.y * qsv.y, qv.z * qsv.z, qv.w * qsv.w};
        const float qs = wave_sum_dpp32(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float q_sc = fminf(1.0f, 22.627416610717773f / (sqrtf(qs) + epsilon)) * tau;
        const float a0 = v.x * q_sc, a1 = v.y * q_sc, a2 = v.z * q_sc, a3 = v.w * q_sc;
        float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int q0 = __float2int_rn(a0 * inv);
        const int q1 = __float2int_rn(a1 * inv);
        const int q2 = __float2int_rn(a2 * inv);
        const int q3 = __float2int_rn(a3 * inv);
        va->q_i8[t][head][lane] = (uint32_t(q0) & 0xFFu)
                                | ((uint32_t(q1) & 0xFFu) << 8)
                                | ((uint32_t(q2) & 0xFFu) << 16)
                                | ((uint32_t(q3) & 0xFFu) << 24);
        if (lane == 0) {
            va->q_sc[t][head] = (amax * (1.0f / 127.0f)) * scale_attn;
        }
        const float rv = (lane < rel_width) ? (ws->r[t][head * rel_width + lane] * r_clip[head * rel_width + lane]) : 0.0f;
        const float rs = wave_sum_dpp32(rv * rv);
        if (lane < rel_width) {
            va->r_f32[t][head][lane] = rv * fminf(1.0f, 8.0f / (sqrtf(rs) + epsilon)) * tau;
        }
        return;
    }
    // KV prep blocks: 2 token chunks (TokBlk=4) x 8 kv_heads = 16 blocks
    const int kbid = bid - q_blocks;
    const int kv_head = kbid & 7;
    const int t0 = (kbid >> 3) * 4;
    if (t0 >= count) return;
    const int t_end = (count < t0 + 4) ? count : (t0 + 4);
    const int c4 = kv_head * 32 + lane;
    const int c0 = c4 * 4;
    const float4 * kt = reinterpret_cast<const float4 *>(k_conv) + c0;
    const float4 * vt = reinterpret_cast<const float4 *>(v_conv) + c0;
    const float4 kt0 = kt[0], kt1 = kt[1], kt2 = kt[2], kt3 = kt[3];
    const float4 vt0 = vt[0], vt1 = vt[1], vt2 = vt[2], vt3 = vt[3];
    auto load_kv_row = [&](int s, const float * hist_base, auto && src_fn) -> float4 {
        const int abs_p = position + s;
        if (s >= 0) return src_fn(s);
        if (abs_p >= 0) return reinterpret_cast<const float4 *>(hist_base + size_t(abs_p % 3) * kv_width)[c4];
        return float4{0.0f, 0.0f, 0.0f, 0.0f};
    };
    auto k_src = [&](int s) -> float4 { return reinterpret_cast<const float4 *>(ws->k[s])[c4]; };
    auto v_src = [&](int s) -> float4 { return reinterpret_cast<const float4 *>(ws->v[s])[c4]; };
    const float * hk = slot.history;
    const float * hv = slot.history + 3 * kv_width;
    float4 kr0{}, kr1{}, kr2{}, vr0{}, vr1{}, vr2{};
    if (!is_tree) {
        kr0 = load_kv_row(t0 - 3, hk, k_src);
        kr1 = load_kv_row(t0 - 2, hk, k_src);
        kr2 = load_kv_row(t0 - 1, hk, k_src);
        vr0 = load_kv_row(t0 - 3, hv, v_src);
        vr1 = load_kv_row(t0 - 2, hv, v_src);
        vr2 = load_kv_row(t0 - 1, hv, v_src);
    }
    for (int t = t0; t < t_end; ++t) {
        if (is_tree) {
            const int p3 = int(step->tree_p3[t]);
            const int p2 = int(step->tree_p2[t]);
            const int p1 = int(step->tree_parent[t]);
            kr0 = load_kv_row(p3, hk, k_src);
            kr1 = load_kv_row(p2, hk, k_src);
            kr2 = load_kv_row(p1, hk, k_src);
            vr0 = load_kv_row(p3, hv, v_src);
            vr1 = load_kv_row(p2, hv, v_src);
            vr2 = load_kv_row(p1, hv, v_src);
        }
        const float4 kr3 = reinterpret_cast<const float4 *>(ws->k[t])[c4];
        const float4 vr3 = reinterpret_cast<const float4 *>(ws->v[t])[c4];
        const float4 k_dt = !local ? *reinterpret_cast<const float4 *>(ws->k_taps[t] + kv_head * 4) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        const float4 v_dt = !local ? *reinterpret_cast<const float4 *>(ws->v_taps[t] + kv_head * 4) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        const float k0 = conv4_ch(kr0.x, kr1.x, kr2.x, kr3.x, kt0, !local, k_dt);
        const float k1 = conv4_ch(kr0.y, kr1.y, kr2.y, kr3.y, kt1, !local, k_dt);
        const float k2 = conv4_ch(kr0.z, kr1.z, kr2.z, kr3.z, kt2, !local, k_dt);
        const float k3 = conv4_ch(kr0.w, kr1.w, kr2.w, kr3.w, kt3, !local, k_dt);
        const float v0 = conv4_ch(vr0.x, vr1.x, vr2.x, vr3.x, vt0, !local, v_dt);
        const float v1 = conv4_ch(vr0.y, vr1.y, vr2.y, vr3.y, vt1, !local, v_dt);
        const float v2 = conv4_ch(vr0.z, vr1.z, vr2.z, vr3.z, vt2, !local, v_dt);
        const float v3 = conv4_ch(vr0.w, vr1.w, vr2.w, vr3.w, vt3, !local, v_dt);
        const float ks = wave_sum_all(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
        const float vs = wave_sum_all(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
        const float k_sc = fminf(1.0f, 22.627416610717773f / (sqrtf(ks) + epsilon));
        const float v_sc = rsqrtf(vs / dim + epsilon);
        struct { __half2 a, b; } kh{__floats2half2_rn(k0 * k_sc, k1 * k_sc), __floats2half2_rn(k2 * k_sc, k3 * k_sc)};
        struct { __half2 a, b; } vh{__floats2half2_rn(v0 * v_sc, v1 * v_sc), __floats2half2_rn(v2 * v_sc, v3 * v_sc)};
        __builtin_memcpy(reinterpret_cast<uint2 *>(ws->key[t]) + c4, &kh, 8);
        __builtin_memcpy(reinterpret_cast<uint2 *>(ws->value[t]) + c4, &vh, 8);
        if (!is_tree) {
            kr0 = kr1; kr1 = kr2; kr2 = kr3;
            vr0 = vr1; vr1 = vr2; vr2 = vr3;
        }
    }
}

// Co-launched Attention Merge/Gate/Q8-Quantize + KV Undo Snapshot + KV Commit (eliminates 96 barriers/verify step!)
__global__ __launch_bounds__(128) void verify_merge_and_commit_kv_q8(
        WideScratch * __restrict__ ws, VerifyAuxScratch * __restrict__ va,
        Slot slot, UndoVisit * __restrict__ undo_base, int il,
        const VerifyStep * __restrict__ step, int pos_imm, int draft_start_imm,
        int count, int n_splits) {
    const int bid = blockIdx.x;
    const int q_blocks = q_heads * count;
    if (bid < q_blocks) {
        const int t = bid / q_heads;
        const int head = bid - t * q_heads;
        const int col = threadIdx.x;
        const int sub4 = col >> 5;
        const int lane = col & 31;
        constexpr float log2e = 1.4426950408889634f;
        const float * base = va->attn_partial + size_t(t * q_heads + head) * n_splits * partial_width;
        float f_max = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            f_max = fmaxf(f_max, base[size_t(s) * partial_width + dim]);
        }
        float f_total = exp2f(-f_max);
        float f_val = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float sm = base[size_t(s) * partial_width + dim];
            if (sm > -INFINITY) {
                const float w = exp2f(sm - f_max);
                f_val = fmaf(base[size_t(s) * partial_width + col], w, f_val);
                f_total = fmaf(base[size_t(s) * partial_width + dim + 1], w, f_total);
            }
        }
        const int offset = head * dim + col;
        const float out_v = f_val / (f_total * (1.0f + exp2f(-ws->gate[t][offset] * log2e)));
        inkling_quantize_wave_q8(out_v, va->q8_in[size_t(t) * (q_width / 32) + head * 4 + sub4], lane);
        return;
    }

    // KV undo snapshot + KV page commit + k/v conv history commit (4 waves parallel over t=wave_id..count-1!)
    const int wave_id = threadIdx.x >> 5;
    const int kv_head = bid - q_blocks;
    const int lane = threadIdx.x & 31;
    const int c4 = kv_head * 32 + lane;
    const int base_pos = step ? step->position : pos_imm;
    const int dstart = step ? step->draft_start : draft_start_imm;
    const bool is_tree = (step != nullptr) && (step->is_tree != 0);
    const bool do_undo = (undo_base != nullptr) && (dstart >= 0);
    const int kv_kind = slot.kv_kind;
    const int p_toks = (kv_kind == kv_kind_q8) ? kv_q8_slot_page_tokens(slot.capacity) : 2048;
    const size_t sc_off = size_t(p_toks) * kv_width;

    // 1. Snapshot k_conv & v_conv history BEFORE overwriting slot.history (4 tokens in parallel!)
    //    In tree mode, store node t's raw k/v in undo[t] and leave slot.history untouched for settle_tree_rows!
    if (do_undo) {
        for (int t = wave_id; t < count; t += 4) {
            const int pos = base_pos + t;
            if (is_tree) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                reinterpret_cast<float4 *>(undo->k_conv)[c4] = reinterpret_cast<const float4 *>(ws->k[t])[c4];
                reinterpret_cast<float4 *>(undo->v_conv)[c4] = reinterpret_cast<const float4 *>(ws->v[t])[c4];
            } else if (pos >= 3) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                if (t < 3) {
                    const size_t hrow = size_t(pos % 3) * (kv_width / 4) + c4;
                    reinterpret_cast<float4 *>(undo->k_conv)[c4] = reinterpret_cast<const float4 *>(slot.history)[hrow];
                    reinterpret_cast<float4 *>(undo->v_conv)[c4] = reinterpret_cast<const float4 *>(slot.history + 3 * kv_width)[hrow];
                } else {
                    reinterpret_cast<float4 *>(undo->k_conv)[c4] = reinterpret_cast<const float4 *>(ws->k[t - 3])[c4];
                    reinterpret_cast<float4 *>(undo->v_conv)[c4] = reinterpret_cast<const float4 *>(ws->v[t - 3])[c4];
                }
            }
        }
    }
    lds_sync();

    // 2. For each token t (4 tokens in parallel; count <= 32 < slot.capacity -> distinct row_i, zero races!):
    for (int t = wave_id; t < count; t += 4) {
        const int pos = base_pos + t;
        const int row_i = (kv_kind != kv_kind_f16) ? wrap_q8_row(pos, slot.capacity) : (pos % slot.capacity);
        if (do_undo && pos >= slot.capacity) {
            UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
            if (kv_kind == kv_kind_q8) {
                const char * kp = slot.k_pages[uint32_t(row_i) >> 11];
                const char * vp = slot.v_pages[uint32_t(row_i) >> 11];
                const int in_page = row_i & 2047;
                reinterpret_cast<uint32_t *>(undo->key)[c4] =
                    reinterpret_cast<const uint32_t *>(kp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
                reinterpret_cast<uint32_t *>(undo->value)[c4] =
                    reinterpret_cast<const uint32_t *>(vp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
                if (lane == 0) {
                    undo->key[512 + kv_head] = reinterpret_cast<const __half *>(kp + sc_off)[size_t(kv_head) * p_toks + in_page];
                    undo->value[512 + kv_head] = reinterpret_cast<const __half *>(vp + sc_off)[size_t(kv_head) * p_toks + in_page];
                }
            } else if (kv_kind == kv_kind_q4) {
                const char * kp = slot.k_pages[uint32_t(row_i) >> 11];
                const char * vp = slot.v_pages[uint32_t(row_i) >> 11];
                const int in_page = row_i & 2047;
                reinterpret_cast<uint16_t *>(undo->key)[c4] =
                    reinterpret_cast<const uint16_t *>(kp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
                reinterpret_cast<uint16_t *>(undo->value)[c4] =
                    reinterpret_cast<const uint16_t *>(vp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
                if ((lane & 7) == 0) {
                    const size_t sc_idx = (size_t(kv_head) * 2048 + in_page) * 4 + (lane >> 3);
                    undo->key[256 + kv_head * 4 + (lane >> 3)] = reinterpret_cast<const __half *>(kp + kv_q4_sc_offset)[sc_idx];
                    undo->value[256 + kv_head * 4 + (lane >> 3)] = reinterpret_cast<const __half *>(vp + kv_q4_sc_offset)[sc_idx];
                }
            } else {
                const size_t idx4 = size_t(row_i) * (kv_width / 4) + c4;
                __builtin_memcpy(undo->key + c4 * 4, reinterpret_cast<const uint2 *>(slot.k) + idx4, 8);
                __builtin_memcpy(undo->value + c4 * 4, reinterpret_cast<const uint2 *>(slot.v) + idx4, 8);
            }
        }

        if (t >= count - slot.capacity) {
            const uint2 ku = reinterpret_cast<const uint2 *>(ws->key[t])[c4];
            const uint2 vu = reinterpret_cast<const uint2 *>(ws->value[t])[c4];
            if (kv_kind == kv_kind_q8) {
                struct { __half2 a, b; } kh, vh;
                __builtin_memcpy(&kh, &ku, 8);
                __builtin_memcpy(&vh, &vu, 8);
                const float2 kf0 = __half22float2(kh.a), kf1 = __half22float2(kh.b);
                const float2 vf0 = __half22float2(vh.a), vf1 = __half22float2(vh.b);
                uint32_t k_q8, v_q8;
                __half k_qsc, v_qsc;
                quantize_kv_head_wave_q8(kf0.x, kf0.y, kf1.x, kf1.y, k_q8, k_qsc);
                quantize_kv_head_wave_q8(vf0.x, vf0.y, vf1.x, vf1.y, v_q8, v_qsc);
                store_kv_page_q8(slot.k_pages, row_i, kv_head, lane, k_q8, k_qsc, slot.capacity);
                store_kv_page_q8(slot.v_pages, row_i, kv_head, lane, v_q8, v_qsc, slot.capacity);
            } else if (kv_kind == kv_kind_q4) {
                struct { __half2 a, b; } kh, vh;
                __builtin_memcpy(&kh, &ku, 8);
                __builtin_memcpy(&vh, &vu, 8);
                const float2 kf0 = __half22float2(kh.a), kf1 = __half22float2(kh.b);
                const float2 vf0 = __half22float2(vh.a), vf1 = __half22float2(vh.b);
                uint16_t k_q4, v_q4;
                __half k_qsc, v_qsc;
                quantize_kv_head_wave_q4(kf0.x, kf0.y, kf1.x, kf1.y, k_q4, k_qsc);
                quantize_kv_head_wave_q4(vf0.x, vf0.y, vf1.x, vf1.y, v_q4, v_qsc);
                store_kv_page_q4(slot.k_pages, row_i, kv_head, lane, k_q4, k_qsc);
                store_kv_page_q4(slot.v_pages, row_i, kv_head, lane, v_q4, v_qsc);
            } else {
                const size_t idx4 = size_t(row_i) * (kv_width / 4) + c4;
                reinterpret_cast<uint2 *>(slot.k)[idx4] = ku;
                reinterpret_cast<uint2 *>(slot.v)[idx4] = vu;
            }
        }
    }

    // 3. Commit last <=3 tokens' k & v conv history (waves 0..2 in parallel! Skipped in tree mode -> committed by settle_tree_rows)
    if (!is_tree) {
        const int t_hist = max(0, count - 3) + wave_id;
        if (t_hist < count) {
            const int pos = base_pos + t_hist;
            const size_t hrow = size_t(pos % 3) * (kv_width / 4) + c4;
            reinterpret_cast<float4 *>(slot.history)[hrow] = reinterpret_cast<const float4 *>(ws->k[t_hist])[c4];
            reinterpret_cast<float4 *>(slot.history + 3 * kv_width)[hrow] = reinterpret_cast<const float4 *>(ws->v[t_hist])[c4];
        }
    }
}

// Fused post-conv + optional undo snapshot + conv history commit (+ optional MoE 8-route combine & aux capture!)
// 32 threads/block x 72 blocks = 2304 dims -> 86% CU saturation on 84-CU RX 7900 XT (4x wider than 18x32)!
template<bool ffn>
__global__ __launch_bounds__(32) void verify_post_conv_commit_step(
        WideScratch * __restrict__ scratch, const VerifyAuxScratch * __restrict__ va,
        float * __restrict__ history, const float * __restrict__ weights,
        UndoVisit * __restrict__ undo_base, int il,
        const VerifyStep * __restrict__ step, int pos_imm, int draft_start_imm,
        int count, int block_row, float * __restrict__ aux_features, int aux_slot) {
    const int position = step ? step->position : pos_imm;
    const int dstart = step ? step->draft_start : draft_start_imm;
    const bool do_undo = (undo_base != nullptr) && (dstart >= 0);
    const int c = blockIdx.x * 32 + threadIdx.x;
    if (c >= width) return;
    const float4 tw = reinterpret_cast<const float4 *>(weights)[c];
    auto load_hist = [&](int s) -> float {
        const int abs_p = position + s;
        if (abs_p >= 0) return history[size_t(abs_p % 3) * width + c];
        return 0.0f;
    };
    float r0 = load_hist(-3), r1 = load_hist(-2), r2 = load_hist(-1);
    for (int t = 0; t < count; ++t) {
        const int pos = position + t;
        float r3;
        if constexpr (ffn) {
            r3 = 0.0f;
            const float * cb = va->moe_contrib + size_t(t * 8) * width + c;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                r3 += cb[size_t(r) * width];
            }
        } else {
            r3 = scratch->attn_out[t][c];
        }
        if (do_undo && pos >= 3) {
            UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
            (ffn ? undo->ffn_conv : undo->attn_conv)[c] = r0;
        }
        const float y = conv4_ch(r0, r1, r2, r3, tw);
        if constexpr (ffn) {
            const float out_r = y + scratch->residual[1][t][c];
            scratch->residual[0][t][c] = out_r;
            if (aux_features && aux_slot >= 0) {
                aux_features[(size_t(t) * 4 + aux_slot) * width + c] = out_r;
            }
        } else {
            scratch->residual[1][t][c] = block_row >= 0 ? y : (y + scratch->residual[0][t][c]);
        }
        if (t >= count - 3) {
            history[size_t(pos % 3) * width + c] = r3;
        }
        r0 = r1; r1 = r2; r2 = r3;
    }
}

template<bool ffn>
__global__ __launch_bounds__(192) void verify_post_conv_step(
        WideScratch * scratch, const float * history, const float * weights,
        const VerifyStep * step, int pos_imm, int count, int block_row) {
    const int position = step ? step->position : pos_imm;
    const int c4 = blockIdx.x * 192 + threadIdx.x;
    if (c4 >= width / 4) return;
    const float4 * tp = reinterpret_cast<const float4 *>(weights) + c4 * 4;
    const float4 tw0 = tp[0], tw1 = tp[1], tw2 = tp[2], tw3 = tp[3];
    auto load_src = [&](int s) -> float4 {
        const int abs_p = position + s;
        if (s >= 0) return reinterpret_cast<const float4 *>(ffn ? scratch->outputs[s] : scratch->attn_out[s])[c4];
        if (abs_p >= 0) return reinterpret_cast<const float4 *>(history + size_t(abs_p % 3) * width)[c4];
        return float4{0.0f, 0.0f, 0.0f, 0.0f};
    };
    float4 r0 = load_src(-3), r1 = load_src(-2), r2 = load_src(-1);
    for (int t = 0; t < count; ++t) {
        const float4 r3 = reinterpret_cast<const float4 *>(ffn ? scratch->outputs[t] : scratch->attn_out[t])[c4];
        const float4 y{
            conv4_ch(r0.x, r1.x, r2.x, r3.x, tw0),
            conv4_ch(r0.y, r1.y, r2.y, r3.y, tw1),
            conv4_ch(r0.z, r1.z, r2.z, r3.z, tw2),
            conv4_ch(r0.w, r1.w, r2.w, r3.w, tw3)
        };
        if constexpr (ffn) {
            const float4 res1 = reinterpret_cast<const float4 *>(scratch->residual[1][t])[c4];
            reinterpret_cast<float4 *>(scratch->residual[0][t])[c4] =
                float4{y.x + res1.x, y.y + res1.y, y.z + res1.z, y.w + res1.w};
        } else {
            const float4 res0 = reinterpret_cast<const float4 *>(scratch->residual[0][t])[c4];
            reinterpret_cast<float4 *>(scratch->residual[1][t])[c4] =
                block_row >= 0 ? y : float4{y.x + res0.x, y.y + res0.y, y.z + res0.z, y.w + res0.w};
        }
        r0 = r1; r1 = r2; r2 = r3;
    }
}

// Parallel float4 post-conv + undo snapshot + residual (+ optional aux capture), zero cross-chunk history race!
// For count <= 4 (WriteHist=true, gridDim.y==1) commits conv history inline; for count > 4 call verify_commit_conv_history_step after.
template<bool ffn, int TokBlk, bool WriteHist = false>
__global__ __launch_bounds__(32) void verify_post_conv_f4(
        WideScratch * __restrict__ scratch, float * __restrict__ history,
        const float * __restrict__ weights, UndoVisit * __restrict__ undo_base, int il,
        const VerifyStep * __restrict__ step, int pos_imm, int draft_start_imm,
        int count, int block_row, float * __restrict__ aux_features, int aux_slot) {
    const int c4 = blockIdx.x * 32 + threadIdx.x;
    if (c4 >= width / 4) return;
    const int t0 = int(blockIdx.y) * TokBlk;
    const int t_end = min(count, t0 + TokBlk);
    if (t0 >= t_end) return;
    const int position = step ? step->position : pos_imm;
    const int dstart = step ? step->draft_start : draft_start_imm;
    const bool do_undo = (undo_base != nullptr) && (dstart >= 0);

    const float4 * tp = reinterpret_cast<const float4 *>(weights) + c4 * 4;
    const float4 tw0 = tp[0], tw1 = tp[1], tw2 = tp[2], tw3 = tp[3];
    auto load_src = [&](int s) -> float4 {
        if (s >= 0) return reinterpret_cast<const float4 *>(ffn ? scratch->outputs[s] : scratch->attn_out[s])[c4];
        const int abs_p = position + s;
        if (abs_p >= 0) return reinterpret_cast<const float4 *>(history + size_t(abs_p % 3) * width)[c4];
        return float4{0.0f, 0.0f, 0.0f, 0.0f};
    };
    float4 r0 = load_src(t0 - 3), r1 = load_src(t0 - 2), r2 = load_src(t0 - 1);
    for (int t = t0; t < t_end; ++t) {
        const int pos = position + t;
        const float4 r3 = reinterpret_cast<const float4 *>(ffn ? scratch->outputs[t] : scratch->attn_out[t])[c4];
        if (do_undo && pos >= 3) {
            UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
            reinterpret_cast<float4 *>(ffn ? undo->ffn_conv : undo->attn_conv)[c4] = r0;
        }
        const float4 y{
            conv4_ch(r0.x, r1.x, r2.x, r3.x, tw0),
            conv4_ch(r0.y, r1.y, r2.y, r3.y, tw1),
            conv4_ch(r0.z, r1.z, r2.z, r3.z, tw2),
            conv4_ch(r0.w, r1.w, r2.w, r3.w, tw3)
        };
        if constexpr (ffn) {
            const float4 res1 = reinterpret_cast<const float4 *>(scratch->residual[1][t])[c4];
            const float4 out_r{y.x + res1.x, y.y + res1.y, y.z + res1.z, y.w + res1.w};
            reinterpret_cast<float4 *>(scratch->residual[0][t])[c4] = out_r;
            if (aux_features && aux_slot >= 0) {
                reinterpret_cast<float4 *>(aux_features + (size_t(t) * 4 + aux_slot) * width)[c4] = out_r;
            }
        } else {
            const float4 res0 = reinterpret_cast<const float4 *>(scratch->residual[0][t])[c4];
            reinterpret_cast<float4 *>(scratch->residual[1][t])[c4] =
                block_row >= 0 ? y : float4{y.x + res0.x, y.y + res0.y, y.z + res0.z, y.w + res0.w};
        }
        if constexpr (WriteHist) {
            if (t >= count - 3) {
                reinterpret_cast<float4 *>(history + size_t(pos % 3) * width)[c4] = r3;
            }
        }
        r0 = r1; r1 = r2; r2 = r3;
    }
}

template<bool ffn>
__global__ __launch_bounds__(block) void verify_commit_conv_history_step(
        const WideScratch * scratch, float * history, const VerifyStep * step, int pos_imm, int count) {
    const int position = step ? step->position : pos_imm;
    const int col4 = blockIdx.x * block + threadIdx.x;
    if (col4 >= width / 4) return;
    const int keep = count < 3 ? count : 3;
    if (int(blockIdx.y) >= keep) return;
    const int t = count - keep + blockIdx.y;
    const int pos = position + t;
    reinterpret_cast<float4 *>(history + (pos % 3) * width)[col4] =
        reinterpret_cast<const float4 *>(ffn ? scratch->outputs[t] : scratch->attn_out[t])[col4];
}

// Single-launch 72-block x 256-thread (576 waves!) parallel LDS FIR Attn post-conv + undo + history commit (B <= 16).
// Eliminates verify_commit_conv_history_step (-48 barriers on B=8/12) and parallelizes all tokens across 8 waves/block!
template<bool AddRes>
__global__ __launch_bounds__(256) void verify_attn_post_conv_72(
        WideScratch * __restrict__ scratch, float * __restrict__ history,
        const float * __restrict__ weights, UndoVisit * __restrict__ undo_base, int il,
        const VerifyStep * __restrict__ step, int pos_imm, int draft_start_imm,
        int count) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 32 + lane;
    if (c >= width) return;
    const int position = step ? step->position : pos_imm;
    const int dstart = step ? step->draft_start : draft_start_imm;
    const bool is_tree = (step != nullptr) && (step->is_tree != 0);
    const bool do_undo = (undo_base != nullptr) && (dstart >= 0);

    __shared__ float s_r[verify_max_b + 3][32];
    if (wave_id < 3) {
        const int abs_p = position - 3 + wave_id;
        s_r[wave_id][lane] = (abs_p >= 0) ? history[size_t(abs_p % 3) * width + c] : 0.0f;
    }
    for (int t = wave_id; t < count; t += 8) {
        s_r[3 + t][lane] = scratch->attn_out[t][c];
    }
    const float4 tw = reinterpret_cast<const float4 *>(weights)[c];
    lds_sync();

    for (int t = wave_id; t < count; t += 8) {
        const int pos = position + t;
        const float r0 = s_r[is_tree ? (3 + int(step->tree_p3[t])) : t][lane];
        const float r1 = s_r[is_tree ? (3 + int(step->tree_p2[t])) : (t + 1)][lane];
        const float r2 = s_r[is_tree ? (3 + int(step->tree_parent[t])) : (t + 2)][lane];
        const float r3 = s_r[t + 3][lane];
        if (do_undo) {
            if (is_tree) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                undo->attn_conv[c] = r3;
            } else if (pos >= 3) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                undo->attn_conv[c] = r0;
            }
        }
        const float y = conv4_ch(r0, r1, r2, r3, tw);
        if constexpr (AddRes) {
            scratch->residual[1][t][c] = y + scratch->residual[0][t][c];
        } else {
            scratch->residual[1][t][c] = y;
        }
        if (!is_tree && t >= count - 3) {
            history[size_t(pos % 3) * width + c] = r3;
        }
    }
}

// Single-launch 72-block x 256-thread (576 waves!) parallel LDS FIR MoE combine + FFN post-conv + undo + history commit (+ aux) for B <= 16.
// Eliminates serialized 1-wave/block DRAM stalls (8x wave occupancy!), verify_moe_combine_f4, and ws->outputs VRAM traffic!
__global__ __launch_bounds__(256) void verify_moe_combine_post_conv_72(
        const VerifyAuxScratch * __restrict__ va, WideScratch * __restrict__ scratch,
        float * __restrict__ history, const float * __restrict__ weights,
        UndoVisit * __restrict__ undo_base, int il,
        const VerifyStep * __restrict__ step, int pos_imm, int draft_start_imm,
        int count, float * __restrict__ aux_features, int aux_slot) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 32 + lane;
    if (c >= width) return;
    const int position = step ? step->position : pos_imm;
    const int dstart = step ? step->draft_start : draft_start_imm;
    const bool is_tree = (step != nullptr) && (step->is_tree != 0);
    const bool do_undo = (undo_base != nullptr) && (dstart >= 0);

    __shared__ float s_r[verify_max_b + 3][32];
    if (wave_id < 3) {
        const int abs_p = position - 3 + wave_id;
        s_r[wave_id][lane] = (abs_p >= 0) ? history[size_t(abs_p % 3) * width + c] : 0.0f;
    }
    for (int t = wave_id; t < count; t += 8) {
        const float * base = va->moe_contrib + size_t(t * 8) * width + c;
        float r3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) r3 += base[size_t(r) * width];
        s_r[3 + t][lane] = r3;
    }
    const float4 tw = reinterpret_cast<const float4 *>(weights)[c];
    lds_sync();

    for (int t = wave_id; t < count; t += 8) {
        const int pos = position + t;
        const float r0 = s_r[is_tree ? (3 + int(step->tree_p3[t])) : t][lane];
        const float r1 = s_r[is_tree ? (3 + int(step->tree_p2[t])) : (t + 1)][lane];
        const float r2 = s_r[is_tree ? (3 + int(step->tree_parent[t])) : (t + 2)][lane];
        const float r3 = s_r[t + 3][lane];
        if (do_undo) {
            if (is_tree) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                undo->ffn_conv[c] = r3;
            } else if (pos >= 3) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                undo->ffn_conv[c] = r0;
            }
        }
        const float y = conv4_ch(r0, r1, r2, r3, tw);
        const float out_r = y + scratch->residual[1][t][c];
        scratch->residual[0][t][c] = out_r;
        if (aux_features && aux_slot >= 0) {
            aux_features[(size_t(t) * 4 + aux_slot) * width + c] = out_r;
        }
        if (!is_tree && t >= count - 3) {
            history[size_t(pos % 3) * width + c] = r3;
        }
    }
}

// Fused depth-read + RMSNorm + direct InklingQ8Act quantize for verify_layer (non-looped stages).
// Grid: dim3(count, streams) -> 3x more blocks on 3-stream layers, eliminates 48 quantize launches!
// Block: 256 (8 waves x 32 lanes, each wave processes 9 contiguous Q8 chunks = 72 chunks = 2304 dims).
template<bool MultiQuery, bool WriteF32>
__global__ __launch_bounds__(256) void verify_depth_read_q8(
        WideScratch * __restrict__ wide, const float * __restrict__ query,
        const float * __restrict__ gamma, int retained, int count, int streams, bool ffn,
        InklingQ8Act * __restrict__ out_q8) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int k_blocks = width / 32; // 72
    const float * __restrict__ current = wide->residual[ffn ? 1 : 0][t];
    const float * __restrict__ g_row = gamma + (MultiQuery ? size_t(s) * width : 0);
    const size_t row_idx = size_t(s) * count + t;
    InklingQ8Act * __restrict__ dst_q8 = out_q8 + row_idx * k_blocks;
    float * __restrict__ dst_f32 = WriteF32 ? wide->input[row_idx] : nullptr;

    __shared__ float s_red[8];
    __shared__ float s_inv_out;

    if (!query) {
        float vals[9];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int kb = wave_id + k * 8;
            const float v = current[kb * 32 + lane];
            vals[k] = v;
            sq = fmaf(v, v, sq);
        }
        sq = wave_sum_dpp32(sq);
        if (lane == 0) s_red[wave_id] = sq;
        lds_sync();
        if (wave_id == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = wave_sum_dpp32(tot);
            if (lane == 0) s_inv_out = rsqrtf(tot / float(width) + epsilon);
        }
        lds_sync();
        const float inv = s_inv_out;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int kb = wave_id + k * 8;
            const int i = kb * 32 + lane;
            const float nv = vals[k] * inv * g_row[i];
            if constexpr (WriteF32) dst_f32[i] = nv;
            inkling_quantize_wave_q8(nv, dst_q8[kb], lane);
        }
        return;
    }

    const int row_count = retained + 1;
    const float * __restrict__ q_row = query + (MultiQuery ? size_t(s) * width : 0);
    __shared__ float sh_sq[5][8];
    __shared__ float sh_d[5][8];
    __shared__ float s_w[5];

    float qv[9];
    float cur_v[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = (wave_id + k * 8) * 32 + lane;
        qv[k] = q_row[i];
        cur_v[k] = current[i];
    }

    for (int r = 0; r < retained; ++r) {
        const _Float16 * __restrict__ br = wide->blocks[retained - 1 - r][t];
        float sq = 0.0f, dd = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int i = (wave_id + k * 8) * 32 + lane;
            const float v = float(br[i]);
            sq = fmaf(v, v, sq);
            dd = fmaf(v, qv[k], dd);
        }
        sq = wave_sum_dpp32(sq);
        dd = wave_sum_dpp32(dd);
        if (lane == 0) {
            sh_sq[r][wave_id] = sq;
            sh_d[r][wave_id] = dd;
        }
    }
    {
        float sq = 0.0f, dd = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const float v = cur_v[k];
            sq = fmaf(v, v, sq);
            dd = fmaf(v, qv[k], dd);
        }
        sq = wave_sum_dpp32(sq);
        dd = wave_sum_dpp32(dd);
        if (lane == 0) {
            sh_sq[retained][wave_id] = sq;
            sh_d[retained][wave_id] = dd;
        }
    }
    lds_sync();

    if (tid == 0) {
        float s_inv[5];
        float top = -INFINITY;
        for (int r = 0; r < row_count; ++r) {
            const float sq_sum = ((sh_sq[r][0] + sh_sq[r][1]) + (sh_sq[r][2] + sh_sq[r][3]))
                               + ((sh_sq[r][4] + sh_sq[r][5]) + (sh_sq[r][6] + sh_sq[r][7]));
            const float d_sum = ((sh_d[r][0] + sh_d[r][1]) + (sh_d[r][2] + sh_d[r][3]))
                              + ((sh_d[r][4] + sh_d[r][5]) + (sh_d[r][6] + sh_d[r][7]));
            const float inv = rsqrtf(sq_sum / float(width) + epsilon);
            s_inv[r] = inv;
            const float sc = d_sum * inv / 48.0f;
            s_w[r] = sc;
            top = fmaxf(top, sc);
        }
        float total = 0.0f;
        for (int r = 0; r < row_count; ++r) {
            s_w[r] = expf(s_w[r] - top);
            total += s_w[r];
        }
        for (int r = 0; r < row_count; ++r) s_w[r] *= s_inv[r] / total;
        for (int r = row_count; r < 5; ++r) s_w[r] = 0.0f;
    }
    lds_sync();

    const float w_cur = s_w[retained];
    float vals[9];
    float sq_v = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = (wave_id + k * 8) * 32 + lane;
        float v = w_cur * cur_v[k];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < retained) {
                v = fmaf(s_w[r], float(wide->blocks[retained - 1 - r][t][i]), v);
            }
        }
        vals[k] = v;
        sq_v = fmaf(v, v, sq_v);
    }
    sq_v = wave_sum_dpp32(sq_v);
    if (lane == 0) s_red[wave_id] = sq_v;
    lds_sync();
    if (wave_id == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave_sum_dpp32(tot);
        if (lane == 0) s_inv_out = rsqrtf(tot / float(width) + epsilon);
    }
    lds_sync();
    const float inv = s_inv_out;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int kb = wave_id + k * 8;
        const int i = kb * 32 + lane;
        const float nv = vals[k] * inv * g_row[i];
        if constexpr (WriteF32) dst_f32[i] = nv;
        inkling_quantize_wave_q8(nv, dst_q8[kb], lane);
    }
}

// ---------------------------------------------------------------------------
// 1. Fast F32 -> InklingQ8Act row quantizer (1 wave per 32 elements)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void verify_quantize_rows_q8(
        const float * __restrict__ src, InklingQ8Act * __restrict__ dst,
        int rows, int cols) {
    const int k_blocks = cols >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x * 8 + wave_id;
    const int row = blockIdx.y;
    if (row >= rows || kb >= k_blocks) return;
    const float v = src[size_t(row) * cols + kb * 32 + lane];
    inkling_quantize_wave_q8(v, dst[size_t(row) * k_blocks + kb], lane);
}

// ---------------------------------------------------------------------------
// 2. Multi-token Q8Tile16 Dense GEMM (reads weights ONCE across all B tokens!)
// ---------------------------------------------------------------------------
struct VerifyProjOp {
    const Q8Tile16 * weights;
    const InklingQ8Act * xq; // [B, in/32]
    float * y;               // [B, rows]
    int in_blocks;
    int rows;
    int m_tile_start;
    int m_tile_count;
};

struct VerifyProjBatch {
    VerifyProjOp op[8];
    int count;
    int total_m_tiles;
    void add(const void * w, const InklingQ8Act * xq, float * y, int in_dim, int rows) {
        const int mt = (rows + 15) >> 4;
        op[count++] = {static_cast<const Q8Tile16 *>(w), xq, y, in_dim >> 5, rows, total_m_tiles, mt};
        total_m_tiles += mt;
    }
};

template<int B, bool ExactB = true, bool NonTemporal = false, int KWaves = 4>
__global__ __launch_bounds__(KWaves * 32) void gemm_q8_tile16_verify(VerifyProjBatch batch, int actual_b) {
    const int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count && bid >= batch.op[op_idx].m_tile_start + batch.op[op_idx].m_tile_count) {
        ++op_idx;
    }
    const VerifyProjOp & o = batch.op[op_idx];
    const int m_tile = bid - o.m_tile_start;
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    const int row = (m_tile << 4) + r;
    const int k_blocks = o.in_blocks;
    const Q8Tile16 * __restrict__ tiles = o.weights + size_t(m_tile) * k_blocks;
    const uint32_t v_off = uint32_t(lane) * 16u;
    const uint32_t s_off = 512u + uint32_t(r) * 2u;
    const uint32_t xq_off = uint32_t(hq) * 16u;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    if constexpr (KWaves == 8) {
        if (ks < k_blocks) {
            uint4 vA, vB;
            __half wsA, wsB;
            load_q8_tile16_uni<NonTemporal>(tiles + ks, v_off, s_off, vA, wsA);
            if (ks + 8 < k_blocks) {
                load_q8_tile16_uni<NonTemporal>(tiles + ks + 8, v_off, s_off, vB, wsB);
            }
            for (int kb = ks; kb < k_blocks; kb += 8) {
                uint4 vC;
                __half wsC;
                const int kb2 = kb + 16;
                if (kb2 < k_blocks) {
                    load_q8_tile16_uni<NonTemporal>(tiles + kb2, v_off, s_off, vC, wsC);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                const float wsf = __half2float(wsA);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    if (ExactB || t < actual_b) {
                        const Q8ActHalfVgpr xv = load_q8_act_half_vgpr(o.xq + size_t(t) * k_blocks + kb, xq_off);
                        acc[t] += verify_eval_q8_half_dot_f(vA, wsf, xv.scale, xv.q.x, xv.q.y, xv.q.z, xv.q.w);
                    }
                }
                vA = vB; wsA = wsB;
                vB = vC; wsB = wsC;
            }
        }
    } else {
        uint4 v_cur;
        __half ws_cur;
        load_q8_tile16_uni<NonTemporal>(tiles + ks, v_off, s_off, v_cur, ws_cur);
        for (int kb = ks; kb < k_blocks; kb += 4) {
            uint4 v_nxt;
            __half ws_nxt;
            const int next_kb = kb + 4;
            if (next_kb < k_blocks) {
                load_q8_tile16_uni<NonTemporal>(tiles + next_kb, v_off, s_off, v_nxt, ws_nxt);
            }
            const float wsf = __half2float(ws_cur);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                if (ExactB || t < actual_b) {
                    const Q8ActHalfVgpr xv = load_q8_act_half_vgpr(o.xq + size_t(t) * k_blocks + kb, xq_off);
                    acc[t] += verify_eval_q8_half_dot_f(v_cur, wsf, xv.scale, xv.q.x, xv.q.y, xv.q.z, xv.q.w);
                }
            }
            v_cur = v_nxt;
            ws_cur = ws_nxt;
        }
    }

    __shared__ float partials[B][KWaves][16];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        float s = wave_xor1_add_dec(acc[t]);
        if (hq == 0) partials[t][ks][r] = s;
    }
    lds_sync();

    if constexpr (KWaves == 8) {
        if (wave_id < B && hq == 0 && row < o.rows && (ExactB || wave_id < actual_b)) {
            const float s0 = (partials[wave_id][0][r] + partials[wave_id][1][r])
                           + (partials[wave_id][2][r] + partials[wave_id][3][r]);
            const float s1 = (partials[wave_id][4][r] + partials[wave_id][5][r])
                           + (partials[wave_id][6][r] + partials[wave_id][7][r]);
            o.y[size_t(wave_id) * o.rows + row] = s0 + s1;
        }
    } else if (wave_id == 0 && hq == 0 && row < o.rows) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (ExactB || t < actual_b) {
                const float total = (partials[t][0][r] + partials[t][1][r])
                                  + (partials[t][2][r] + partials[t][3][r]);
                o.y[size_t(t) * o.rows + row] = total;
            }
        }
    }
}

template<bool NonTemporal>
__device__ __forceinline__ void verify_load_q8_wmma_tile(
        const Q8Tile16 * __restrict__ tile, int a_lane, int half_wave,
        uint4 & w_mine, __half & ws_out) {
    const char * base = reinterpret_cast<const char *>(tile);
    const uint32_t v_off = uint32_t(a_lane) * 32u + uint32_t(half_wave) * 16u;
    const uint32_t s_off = 512u + uint32_t(a_lane) * 2u;
    if constexpr (NonTemporal) {
        w_mine = inkling_ntload(reinterpret_cast<const uint4 *>(base + v_off));
        ws_out = inkling_ntload(reinterpret_cast<const __half *>(base + s_off));
    } else {
        w_mine = *reinterpret_cast<const uint4 *>(base + v_off);
        ws_out = *reinterpret_cast<const __half *>(base + s_off);
    }
}

__device__ __forceinline__ void verify_swap_halfwave_i8(
        const uint4 & mine, int half_wave, InklingI8Fragment & lo_out, InklingI8Fragment & hi_out) {
    uint4 other;
    other.x = __shfl_xor(mine.x, 16, 32);
    other.y = __shfl_xor(mine.y, 16, 32);
    other.z = __shfl_xor(mine.z, 16, 32);
    other.w = __shfl_xor(mine.w, 16, 32);
    const uint4 u_lo = half_wave ? other : mine;
    const uint4 u_hi = half_wave ? mine : other;
    __builtin_memcpy(&lo_out, &u_lo, 16);
    __builtin_memcpy(&hi_out, &u_hi, 16);
}

// Single-read RDNA3 INT8 WMMA Q8Tile16 dense GEMM for B <= 16*NTiles.
// KWaves=8 (256 threads) doubles active waves/CU on W_o (144 M-tiles) with 2-deep 128-bit ntload & Occ=16!
template<int NTiles, bool NonTemporal = false, int KWaves = 4>
__global__ __launch_bounds__(KWaves * 32) void gemm_q8_tile16_verify_wmma(VerifyProjBatch batch, int actual_b) {
    const int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count && bid >= batch.op[op_idx].m_tile_start + batch.op[op_idx].m_tile_count) {
        ++op_idx;
    }
    const VerifyProjOp & o = batch.op[op_idx];
    const int m_tile = bid - o.m_tile_start;
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int k_blocks = o.in_blocks;
    const Q8Tile16 * __restrict__ tiles = o.weights + size_t(m_tile) * k_blocks;

    float acc[NTiles][8]{};

    if (ks < k_blocks) {
        uint4 wA, wB;
        __half wsA, wsB;
        verify_load_q8_wmma_tile<NonTemporal>(tiles + ks, a_lane, half_wave, wA, wsA);
        if (ks + KWaves < k_blocks) {
            verify_load_q8_wmma_tile<NonTemporal>(tiles + ks + KWaves, a_lane, half_wave, wB, wsB);
        }

        for (int kb = ks; kb < k_blocks; kb += KWaves) {
            uint4 wC;
            __half wsC;
            const int kb2 = kb + 2 * KWaves;
            if (kb2 < k_blocks) {
                verify_load_q8_wmma_tile<NonTemporal>(tiles + kb2, a_lane, half_wave, wC, wsC);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            InklingI8Fragment b_lo, b_hi;
            verify_swap_halfwave_i8(wA, half_wave, b_lo, b_hi);
            const float sw = __half2float(wsA);

            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int tok = nt * 16 + a_lane;
                uint4 x_mine{0u, 0u, 0u, 0u};
                float xs_mine = 0.0f;
                if (tok < actual_b) {
                    const InklingQ8Act * __restrict__ xp = o.xq + size_t(tok) * k_blocks + kb;
                    x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                    xs_mine = xp->scale;
                }
                InklingI8Fragment a_lo, a_hi;
                verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
                InklingI32Accumulator iacc{};
                iacc = inkling_wmma_i8(a_lo, b_lo, iacc);
                iacc = inkling_wmma_i8(a_hi, b_hi, iacc);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                    acc[nt][i] = fmaf(float(iacc[i]) * sw, sa, acc[nt][i]);
                }
            }
            wA = wB; wsA = wsB;
            wB = wC; wsB = wsC;
        }
    }

    __shared__ float partials[KWaves][16][17];
    const int r_out = (m_tile << 4) + a_lane;
    const int t_sub0 = wave_id * 2 + half_wave;
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            partials[ks][2 * i + half_wave][a_lane] = acc[nt][i];
        }
        lds_sync();
        if (r_out < o.rows) {
            if constexpr (KWaves == 8) {
                const int tok = nt * 16 + t_sub0;
                if (tok < actual_b) {
                    const float s0 = (partials[0][t_sub0][a_lane] + partials[1][t_sub0][a_lane])
                                   + (partials[2][t_sub0][a_lane] + partials[3][t_sub0][a_lane]);
                    const float s1 = (partials[4][t_sub0][a_lane] + partials[5][t_sub0][a_lane])
                                   + (partials[6][t_sub0][a_lane] + partials[7][t_sub0][a_lane]);
                    o.y[size_t(tok) * o.rows + r_out] = s0 + s1;
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int tl = t_sub0 + p * 8;
                    const int tok = nt * 16 + tl;
                    if (tok < actual_b) {
                        o.y[size_t(tok) * o.rows + r_out] =
                            (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                          + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                    }
                }
            }
        }
        if (nt + 1 < NTiles) lds_sync();
    }
}

// 2-M-Tile (32 rows/block) single-read RDNA3 INT8 WMMA Q8Tile16 dense GEMM for B <= 16:
//   - Loads o.xq ONCE across TWO M-tiles (halves scattered activation gathers & shuffles!)
//   - Doubles VMEM weight ILP (2 Q8Tile16 tiles in flight per wave) & eliminates W_o's 144->72 tail wave!
//   - KWaves=4 preserves exact KSplit=4 FP32 summation order; KWaves=8 (256t) saturates W_o in 1 single 72-block wave!
template<bool NonTemporal = true, int KWaves = 4>
__global__ __launch_bounds__(KWaves * 32, 32 / KWaves) void gemm_q8_tile16_verify_wmma_m32(VerifyProjBatch batch, int actual_b) {
    int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count) {
        const int pairs = (batch.op[op_idx].m_tile_count + 1) >> 1;
        if (bid < pairs) break;
        bid -= pairs;
        ++op_idx;
    }
    const VerifyProjOp & o = batch.op[op_idx];
    const int m0 = bid * 2;
    const int m1 = m0 + 1;
    const bool has_m1 = (m1 < o.m_tile_count);
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int k_blocks = o.in_blocks;
    const Q8Tile16 * __restrict__ tiles0 = o.weights + size_t(m0) * k_blocks;
    const Q8Tile16 * __restrict__ tiles1 = o.weights + size_t(has_m1 ? m1 : m0) * k_blocks;

    float acc0[8]{};
    float acc1[8]{};

    if (ks < k_blocks) {
        uint4 w0_cur, w1_cur;
        __half ws0_cur, ws1_cur;
        verify_load_q8_wmma_tile<NonTemporal>(tiles0 + ks, a_lane, half_wave, w0_cur, ws0_cur);
        if (has_m1) verify_load_q8_wmma_tile<NonTemporal>(tiles1 + ks, a_lane, half_wave, w1_cur, ws1_cur);

        for (int kb = ks; kb < k_blocks; kb += KWaves) {
            uint4 w0_nxt, w1_nxt;
            __half ws0_nxt, ws1_nxt;
            const int next_kb = kb + KWaves;
            if (next_kb < k_blocks) {
                verify_load_q8_wmma_tile<NonTemporal>(tiles0 + next_kb, a_lane, half_wave, w0_nxt, ws0_nxt);
                if (has_m1) verify_load_q8_wmma_tile<NonTemporal>(tiles1 + next_kb, a_lane, half_wave, w1_nxt, ws1_nxt);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            uint4 x_mine{0u, 0u, 0u, 0u};
            float xs_mine = 0.0f;
            if (a_lane < actual_b) {
                const InklingQ8Act * __restrict__ xp = o.xq + size_t(a_lane) * k_blocks + kb;
                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                xs_mine = xp->scale;
            }
            InklingI8Fragment a_lo, a_hi;
            verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

            {
                InklingI8Fragment b0_lo, b0_hi;
                verify_swap_halfwave_i8(w0_cur, half_wave, b0_lo, b0_hi);
                const float sw0 = __half2float(ws0_cur);
                InklingI32Accumulator iacc0{};
                iacc0 = inkling_wmma_i8(a_lo, b0_lo, iacc0);
                iacc0 = inkling_wmma_i8(a_hi, b0_hi, iacc0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                    acc0[i] = fmaf(float(iacc0[i]) * sw0, sa, acc0[i]);
                }
            }
            w0_cur = w0_nxt; ws0_cur = ws0_nxt;
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            if (has_m1) {
                float xs_m1 = xs_mine;
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(xs_m1));
#endif
                InklingI8Fragment b1_lo, b1_hi;
                verify_swap_halfwave_i8(w1_cur, half_wave, b1_lo, b1_hi);
                const float sw1 = __half2float(ws1_cur);
                InklingI32Accumulator iacc1{};
                iacc1 = inkling_wmma_i8(a_lo, b1_lo, iacc1);
                iacc1 = inkling_wmma_i8(a_hi, b1_hi, iacc1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sa = __shfl(xs_m1, 2 * i + half_wave, 32);
                    acc1[i] = fmaf(float(iacc1[i]) * sw1, sa, acc1[i]);
                }
                w1_cur = w1_nxt; ws1_cur = ws1_nxt;
            }
        }
    }

    __shared__ float partials[KWaves][16][17];
    const int t_sub0 = wave_id * 2 + half_wave;
    auto emit_tile = [&](int m_t, const float (&ac)[8]) {
        const int r_out = (m_t << 4) + a_lane;
        #pragma unroll
        for (int i = 0; i < 8; ++i) partials[ks][2 * i + half_wave][a_lane] = ac[i];
        lds_sync();
        if (r_out < o.rows) {
            if constexpr (KWaves == 8) {
                if (t_sub0 < actual_b) {
                    const float s0 = (partials[0][t_sub0][a_lane] + partials[1][t_sub0][a_lane])
                                   + (partials[2][t_sub0][a_lane] + partials[3][t_sub0][a_lane]);
                    const float s1 = (partials[4][t_sub0][a_lane] + partials[5][t_sub0][a_lane])
                                   + (partials[6][t_sub0][a_lane] + partials[7][t_sub0][a_lane]);
                    o.y[size_t(t_sub0) * o.rows + r_out] = s0 + s1;
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int tl = t_sub0 + p * 8;
                    if (tl < actual_b) {
                        o.y[size_t(tl) * o.rows + r_out] =
                            (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                          + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                    }
                }
            }
        }
    };
    emit_tile(m0, acc0);
    if (has_m1) {
        lds_sync();
        emit_tile(m1, acc1);
    }
}

// Single-launch fused W_o (72x256 INT8 WMMA M=32, KWaves=8) + Attn post-conv + undo + history commit (B <= 16).
// Identical 72-block x 256-thread grid & column ownership (c = blockIdx.x*32 + lane):
// eliminates 48 kernel launches, 48 global barriers, and 48 scratch->attn_out VRAM write+read roundtrips (100% bit-exact!).
template<bool NonTemporal = true, bool AddRes = true>
__global__ __launch_bounds__(256, 4) void gemm_wo_post_conv_verify_wmma(
        const Q8Tile16 * __restrict__ wo_weights, const VerifyAuxScratch * __restrict__ va,
        WideScratch * __restrict__ scratch, float * __restrict__ history,
        const float * __restrict__ conv_weights, UndoVisit * __restrict__ undo_base, int il,
        const VerifyStep * __restrict__ step, int pos_imm, int draft_start_imm, int actual_b) {
    const int bid = blockIdx.x; // 0..71 (each block owns 32 output cols = 2 Q8Tile16 tiles m0, m1)
    const int m0 = bid * 2;
    const int m1 = m0 + 1;
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    constexpr int k_blocks = q_width / 32; // 96 (96 / 8 = 12 iters/wave)
    const Q8Tile16 * __restrict__ tiles0 = wo_weights + size_t(m0) * k_blocks;
    const Q8Tile16 * __restrict__ tiles1 = wo_weights + size_t(m1) * k_blocks;
    const InklingQ8Act * __restrict__ xq_base = va->q8_in;

    float acc0[8]{};
    float acc1[8]{};

    {
        uint4 w0_cur, w1_cur;
        __half ws0_cur, ws1_cur;
        verify_load_q8_wmma_tile<NonTemporal>(tiles0 + ks, a_lane, half_wave, w0_cur, ws0_cur);
        verify_load_q8_wmma_tile<NonTemporal>(tiles1 + ks, a_lane, half_wave, w1_cur, ws1_cur);

        for (int kb = ks; kb < k_blocks; kb += 8) {
            uint4 w0_nxt, w1_nxt;
            __half ws0_nxt, ws1_nxt;
            const int next_kb = kb + 8;
            if (next_kb < k_blocks) {
                verify_load_q8_wmma_tile<NonTemporal>(tiles0 + next_kb, a_lane, half_wave, w0_nxt, ws0_nxt);
                verify_load_q8_wmma_tile<NonTemporal>(tiles1 + next_kb, a_lane, half_wave, w1_nxt, ws1_nxt);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            uint4 x_mine{0u, 0u, 0u, 0u};
            float xs_mine = 0.0f;
            if (a_lane < actual_b) {
                const InklingQ8Act * __restrict__ xp = xq_base + size_t(a_lane) * k_blocks + kb;
                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                xs_mine = xp->scale;
            }
            InklingI8Fragment a_lo, a_hi;
            verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

            {
                InklingI8Fragment b0_lo, b0_hi;
                verify_swap_halfwave_i8(w0_cur, half_wave, b0_lo, b0_hi);
                const float sw0 = __half2float(ws0_cur);
                InklingI32Accumulator iacc0{};
                iacc0 = inkling_wmma_i8(a_lo, b0_lo, iacc0);
                iacc0 = inkling_wmma_i8(a_hi, b0_hi, iacc0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                    acc0[i] = fmaf(float(iacc0[i]) * sw0, sa, acc0[i]);
                }
            }
            w0_cur = w0_nxt; ws0_cur = ws0_nxt;
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            {
                float xs_m1 = xs_mine;
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(xs_m1));
#endif
                InklingI8Fragment b1_lo, b1_hi;
                verify_swap_halfwave_i8(w1_cur, half_wave, b1_lo, b1_hi);
                const float sw1 = __half2float(ws1_cur);
                InklingI32Accumulator iacc1{};
                iacc1 = inkling_wmma_i8(a_lo, b1_lo, iacc1);
                iacc1 = inkling_wmma_i8(a_hi, b1_hi, iacc1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sa = __shfl(xs_m1, 2 * i + half_wave, 32);
                    acc1[i] = fmaf(float(iacc1[i]) * sw1, sa, acc1[i]);
                }
                w1_cur = w1_nxt; ws1_cur = ws1_nxt;
            }
        }
    }

    __shared__ float partials[8][16][17];
    __shared__ float s_r[19][32]; // 3 history rows + up to 16 token rows x 32 cols
    const int t_sub0 = wave_id * 2 + half_wave;

    #pragma unroll
    for (int i = 0; i < 8; ++i) partials[ks][2 * i + half_wave][a_lane] = acc0[i];
    lds_sync();
    if (t_sub0 < actual_b) {
        const float s0 = (partials[0][t_sub0][a_lane] + partials[1][t_sub0][a_lane])
                       + (partials[2][t_sub0][a_lane] + partials[3][t_sub0][a_lane]);
        const float s1 = (partials[4][t_sub0][a_lane] + partials[5][t_sub0][a_lane])
                       + (partials[6][t_sub0][a_lane] + partials[7][t_sub0][a_lane]);
        s_r[3 + t_sub0][a_lane] = s0 + s1;
    }
    lds_sync();

    #pragma unroll
    for (int i = 0; i < 8; ++i) partials[ks][2 * i + half_wave][a_lane] = acc1[i];
    lds_sync();
    if (t_sub0 < actual_b) {
        const float s0 = (partials[0][t_sub0][a_lane] + partials[1][t_sub0][a_lane])
                       + (partials[2][t_sub0][a_lane] + partials[3][t_sub0][a_lane]);
        const float s1 = (partials[4][t_sub0][a_lane] + partials[5][t_sub0][a_lane])
                       + (partials[6][t_sub0][a_lane] + partials[7][t_sub0][a_lane]);
        s_r[3 + t_sub0][16 + a_lane] = s0 + s1;
    }

    const int c = bid * 32 + lane;
    const int position = step ? step->position : pos_imm;
    const int dstart = step ? step->draft_start : draft_start_imm;
    const bool is_tree = (step != nullptr) && (step->is_tree != 0);
    const bool do_undo = (undo_base != nullptr) && (dstart >= 0);

    if (wave_id < 3) {
        const int abs_p = position - 3 + wave_id;
        s_r[wave_id][lane] = (abs_p >= 0) ? history[size_t(abs_p % 3) * width + c] : 0.0f;
    }
    const float4 tw = reinterpret_cast<const float4 *>(conv_weights)[c];
    lds_sync();

    for (int t = wave_id; t < actual_b; t += 8) {
        const int pos = position + t;
        const float r0 = s_r[is_tree ? (3 + int(step->tree_p3[t])) : t][lane];
        const float r1 = s_r[is_tree ? (3 + int(step->tree_p2[t])) : (t + 1)][lane];
        const float r2 = s_r[is_tree ? (3 + int(step->tree_parent[t])) : (t + 2)][lane];
        const float r3 = s_r[t + 3][lane];
        if (do_undo) {
            if (is_tree) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                undo->attn_conv[c] = r3;
            } else if (pos >= 3) {
                UndoVisit * undo = undo_base + size_t(pos - dstart) * visits + il;
                undo->attn_conv[c] = r0;
            }
        }
        const float y = conv4_ch(r0, r1, r2, r3, tw);
        if constexpr (AddRes) {
            scratch->residual[1][t][c] = y + scratch->residual[0][t][c];
        } else {
            scratch->residual[1][t][c] = y;
        }
        if (!is_tree && t >= actual_b - 3) {
            history[size_t(pos % 3) * width + c] = r3;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Multi-Q Split-K Attention (Q8 SWA + Paged Q4/Q8/F16 Global)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32) void verify_prepare_q_q8(
        const WideScratch * __restrict__ ws, VerifyAuxScratch * __restrict__ va,
        const float * __restrict__ q_clip, const float * __restrict__ r_clip,
        const VerifyStep * __restrict__ step, int base_pos, bool local) {
    const int bp = step ? step->position : base_pos;
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = bp + t;
    const float tau = (local || pos < 8192) ? 1.0f : (1.0f + 0.1f * logf((pos + 1) / 8192.0f));

    const float4 qsv = reinterpret_cast<const float4 *>(q_clip + head * dim)[lane];
    const float4 qv = reinterpret_cast<const float4 *>(ws->q[t] + head * dim)[lane];
    const float4 v{qv.x * qsv.x, qv.y * qsv.y, qv.z * qsv.z, qv.w * qsv.w};
    const float qs = wave_sum_dpp32(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
    const float q_sc = fminf(1.0f, 22.627416610717773f / (sqrtf(qs) + epsilon)) * tau;
    const float a0 = v.x * q_sc, a1 = v.y * q_sc, a2 = v.z * q_sc, a3 = v.w * q_sc;

    float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int q0 = __float2int_rn(a0 * inv);
    const int q1 = __float2int_rn(a1 * inv);
    const int q2 = __float2int_rn(a2 * inv);
    const int q3 = __float2int_rn(a3 * inv);
    va->q_i8[t][head][lane] = (uint32_t(q0) & 0xFFu)
                            | ((uint32_t(q1) & 0xFFu) << 8)
                            | ((uint32_t(q2) & 0xFFu) << 16)
                            | ((uint32_t(q3) & 0xFFu) << 24);
    if (lane == 0) {
        va->q_sc[t][head] = (amax * (1.0f / 127.0f)) * scale_attn;
    }

    const float rv = (lane < rel_width) ? (ws->r[t][head * rel_width + lane] * r_clip[head * rel_width + lane]) : 0.0f;
    const float rs = wave_sum_dpp32(rv * rv);
    if (lane < rel_width) {
        va->r_f32[t][head][lane] = rv * fminf(1.0f, 8.0f / (sqrtf(rs) + epsilon)) * tau;
    }
}

__device__ __forceinline__ int32_t verify_wave_sum_i32(int32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __builtin_amdgcn_mov_dpp(v, 0xb1, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x4e, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x114, 0xf, 0xf, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x118, 0xf, 0xf, true);
    return __builtin_amdgcn_readlane(v, 15) + __builtin_amdgcn_readlane(v, 31);
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
#endif
}

template<int KvKind>
struct VerifyAttnSmem;

template<>
struct VerifyAttnSmem<kv_kind_q8> {
    uint32_t k[32][32];
    uint32_t v[32][32];
    float ksc[32];
    float vsc[32];
};

template<>
struct VerifyAttnSmem<kv_kind_q4> {
    uint16_t k[64][32];
    uint16_t v[64][32];
    __half ksc[64][4];
    __half vsc[64][4];
};

template<>
struct VerifyAttnSmem<kv_kind_f16> {
    uint2 k[32][32];
    uint2 v[32][32];
};

__device__ __forceinline__ float4 unpack_i8x4_f32(uint32_t w) {
    const int32_t s = static_cast<int32_t>(w);
    return float4{
        float((s << 24) >> 24),
        float((s << 16) >> 24),
        float((s << 8) >> 24),
        float(s >> 24)
    };
}

__device__ __forceinline__ float4 unpack_q4_u16_f32(uint16_t raw) {
    const uint32_t x = uint32_t(raw) ^ 0x8888u;
    return float4{
        float(int(x & 0xFu) - 8),
        float(int((x >> 4) & 0xFu) - 8),
        float(int((x >> 8) & 0xFu) - 8),
        float(int((x >> 12) & 0xFu) - 8)
    };
}

template<int KvKind, bool Local>
__global__ __launch_bounds__(256) void verify_attend_split_k(
        const WideScratch * __restrict__ ws, VerifyAuxScratch * __restrict__ va,
        const float * __restrict__ bias, Slot slot, const VerifyStep * __restrict__ step,
        int pos_imm, int count, int n_splits, PhotonFarSlot photon = {}) {
    const int base_pos = step ? step->position : pos_imm;
    const int head = blockIdx.x;          // 0..23 (1 Q head per block -> ~60 VGPRs, Occ=16, Priv=0!)
    const int kv_head = head / 3;         // 0..7 (3 GQA heads hit L2/L3 together!)
    const int split_id = blockIdx.y;
    const int wave_id = threadIdx.x >> 5; // 0..7 = query token t
    const int lane = threadIdx.x & 31;    // 4 sub-waves x 8 lanes (16 dims/lane)
    const int sub_k = lane >> 3;          // 0..3 = 4 K-tokens in parallel per wave
    const int d_sub = lane & 7;           // 0..7 = 16 contiguous dims per lane
    constexpr float log2e = 1.4426950408889634f;

    const int hist_first = Local ? max(0, base_pos - window + 1) : 0;
    const int hist_len = max(0, base_pos - hist_first);

    bool is_far_split = false;
    int k_start, k_end;
    bool do_self = (split_id == n_splits - 1);
    if (!Local && photon.chunk_size > 0) {
        const int far_end_raw = max(0, base_pos - window + 1) & ~255;
        const int far_slots = far_end_raw >> photon.chunk_shift;
        if (far_slots > 0 && n_splits >= 2) {
            const int n_near_splits = max(1, min(n_splits - 1, (n_splits <= 4) ? 1 : ((n_splits <= 8) ? 2 : 4)));
            const int n_far_splits = n_splits - n_near_splits;
            if (split_id < n_far_splits) {
                is_far_split = true;
                const int chunk = (far_slots + n_far_splits - 1) / n_far_splits;
                k_start = split_id * chunk;
                k_end = min(far_slots, k_start + chunk);
                do_self = false;
            } else {
                const int near_sp = split_id - n_far_splits;
                const int near_len = max(0, base_pos - far_end_raw);
                const int chunk = (near_len + n_near_splits - 1) / n_near_splits;
                k_start = far_end_raw + near_sp * chunk;
                k_end = min(base_pos, k_start + chunk);
            }
        } else {
            const int chunk = (hist_len + n_splits - 1) / n_splits;
            k_start = hist_first + split_id * chunk;
            k_end = min(base_pos, k_start + chunk);
        }
    } else {
        const int chunk = (hist_len + n_splits - 1) / n_splits;
        k_start = hist_first + split_id * chunk;
        k_end = min(base_pos, k_start + chunk);
    }

    const int t_idx = int(blockIdx.z) * 8 + wave_id;
    const bool active_q = (t_idx < count);
    const int t = active_q ? t_idx : 0;
    const bool is_tree = (step != nullptr) && (step->is_tree != 0) && (count <= verify_tree_max_b);
    const int q_depth = is_tree ? int(step->tree_depth[t]) : t;
    const int q_pos = base_pos + q_depth;

    uint4 q_u4{};
    float q_sc_log2 = 0.0f;
    float2 r_val{0.0f, 0.0f};
    float sink_raw = 0.0f;
    float far_mask_log2 = 0.0f;
    float out_v[16]{};
    float max_sc = -INFINITY;
    float norm_v = 0.0f;

    if (active_q) {
        q_u4 = *reinterpret_cast<const uint4 *>(&va->q_i8[t][head][d_sub * 4]);
        q_sc_log2 = va->q_sc[t][head] * log2e;
        r_val = *reinterpret_cast<const float2 *>(&va->r_f32[t][head][d_sub * 2]);
        sink_raw = ws->sink[t][head];
        far_mask_log2 = (is_far_split && photon.coarse_bias != nullptr)
            ? ((photon.coarse_bias[head] - sink_raw) * log2e)
            : (__half2float(__float2half_rn(-sink_raw)) * log2e);
    }

    constexpr int TILE = (KvKind == kv_kind_q4) ? 64 : 32;
    alignas(16) __shared__ VerifyAttnSmem<KvKind> smem;

    const int src_cap = is_far_split ? photon.far_capacity : slot.capacity;
    char * const * src_k_pages = is_far_split ? photon.k_pages : slot.k_pages;
    char * const * src_v_pages = is_far_split ? photon.v_pages : slot.v_pages;
    const int p_toks = (KvKind == kv_kind_q8) ? kv_q8_slot_page_tokens(src_cap) : 2048;
    const size_t q8_sc_off = size_t(p_toks) * kv_width;

    auto update_online16 = [&](float sc, const float vf[16], float vsc, bool valid) {
        const float ms = max_sc;
        if (__any(valid && sc > ms)) {
            if (valid) {
                if (sc > ms) {
                    const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - sc);
                    norm_v = fmaf(norm_v, ow, 1.0f);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) out_v[j] = fmaf(out_v[j], ow, vsc * vf[j]);
                    max_sc = sc;
                } else {
                    const float w = exp2f(sc - ms);
                    const float wv = w * vsc;
                    norm_v += w;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) out_v[j] = fmaf(wv, vf[j], out_v[j]);
                }
            }
        } else if (valid) {
            const float w = exp2f(sc - ms);
            const float wv = w * vsc;
            norm_v += w;
            #pragma unroll
            for (int j = 0; j < 16; ++j) out_v[j] = fmaf(wv, vf[j], out_v[j]);
        }
    };

    for (int tile_pos = k_start; tile_pos < k_end; tile_pos += TILE) {
        const int tile_cnt = min(TILE, k_end - tile_pos);
        if constexpr (KvKind == kv_kind_q4) {
            const int tk = threadIdx.x >> 2;
            const int sub4 = threadIdx.x & 3;
            if (tk < tile_cnt) {
                const int row_i = wrap_q8_row(tile_pos + tk, src_cap);
                const char * kp = src_k_pages[uint32_t(row_i) >> 11];
                const char * vp = src_v_pages[uint32_t(row_i) >> 11];
                const int in_page = row_i & 2047;
                const size_t off_b = (size_t(in_page) * kv_heads + kv_head) * 64 + size_t(sub4) * 16;
                *reinterpret_cast<uint4 *>(&smem.k[tk][sub4 * 8]) =
                    *reinterpret_cast<const uint4 *>(kp + off_b);
                *reinterpret_cast<uint4 *>(&smem.v[tk][sub4 * 8]) =
                    *reinterpret_cast<const uint4 *>(vp + off_b);
                const size_t sc_idx = (size_t(kv_head) * 2048 + in_page) * 4 + sub4;
                smem.ksc[tk][sub4] = reinterpret_cast<const __half *>(kp + kv_q4_sc_offset)[sc_idx];
                smem.vsc[tk][sub4] = reinterpret_cast<const __half *>(vp + kv_q4_sc_offset)[sc_idx];
            }
        } else if constexpr (KvKind == kv_kind_q8) {
            const int tk = threadIdx.x >> 3;
            const int sub8 = threadIdx.x & 7;
            if (tk < tile_cnt) {
                const int row_i = wrap_q8_row(tile_pos + tk, src_cap);
                const char * kp = src_k_pages[uint32_t(row_i) >> 11];
                const char * vp = src_v_pages[uint32_t(row_i) >> 11];
                const int in_page = row_i & 2047;
                const size_t off_b = (size_t(in_page) * kv_heads + kv_head) * 128 + size_t(sub8) * 16;
                *reinterpret_cast<uint4 *>(&smem.k[tk][sub8 * 4]) =
                    *reinterpret_cast<const uint4 *>(kp + off_b);
                *reinterpret_cast<uint4 *>(&smem.v[tk][sub8 * 4]) =
                    *reinterpret_cast<const uint4 *>(vp + off_b);
                if (sub8 == 0) {
                    const size_t sc_idx = size_t(kv_head) * p_toks + in_page;
                    smem.ksc[tk] = __half2float(reinterpret_cast<const __half *>(kp + q8_sc_off)[sc_idx]);
                    smem.vsc[tk] = __half2float(reinterpret_cast<const __half *>(vp + q8_sc_off)[sc_idx]);
                }
            }
        } else {
            const int tk = threadIdx.x >> 3;
            const int sub8 = threadIdx.x & 7;
            if (tk < tile_cnt) {
                const int row_i = (tile_pos + tk) % slot.capacity;
                const size_t base_idx = (size_t(row_i) * kv_heads + kv_head) * 32 + sub8 * 4;
                const uint4 k0 = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint2 *>(slot.k) + base_idx);
                const uint4 k1 = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint2 *>(slot.k) + base_idx + 2);
                const uint4 v0 = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint2 *>(slot.v) + base_idx);
                const uint4 v1 = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint2 *>(slot.v) + base_idx + 2);
                *reinterpret_cast<uint4 *>(&smem.k[tk][sub8 * 4]) = k0;
                *reinterpret_cast<uint4 *>(&smem.k[tk][sub8 * 4 + 2]) = k1;
                *reinterpret_cast<uint4 *>(&smem.v[tk][sub8 * 4]) = v0;
                *reinterpret_cast<uint4 *>(&smem.v[tk][sub8 * 4 + 2]) = v1;
            }
        }
        lds_sync();

        if (active_q) {
            const bool tile_all_far = is_far_split || ((!Local) && (base_pos - (tile_pos + tile_cnt - 1) >= window));
            if (tile_all_far) {
                for (int tk = sub_k; tk < tile_cnt; tk += 4) {
                    if constexpr (KvKind == kv_kind_q4) {
                        const uint2 kq4_u2 = *reinterpret_cast<const uint2 *>(&smem.k[tk][d_sub * 4]);
                        const uint2 vq4_u2 = *reinterpret_cast<const uint2 *>(&smem.v[tk][d_sub * 4]);
                        const uint32_t k0 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.x));
                        const uint32_t k1 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.x >> 16));
                        const uint32_t k2 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.y));
                        const uint32_t k3 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.y >> 16));
                        const uint32_t v0 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.x));
                        const uint32_t v1 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.x >> 16));
                        const uint32_t v2 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.y));
                        const uint32_t v3 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.y >> 16));
                        const float ksc = __half2float(smem.ksc[tk][d_sub >> 1]);
                        const float vsc = __half2float(smem.vsc[tk][d_sub >> 1]);
                        int32_t acc = inkling_sudot4(k0, q_u4.x, 0);
                        acc = inkling_sudot4(k1, q_u4.y, acc);
                        acc = inkling_sudot4(k2, q_u4.z, acc);
                        acc = inkling_sudot4(k3, q_u4.w, acc);
                        const float dot = sub8_sum_dpp(float(acc) * ksc);
                        const float sc = fmaf(dot, q_sc_log2, far_mask_log2);
                        const float vf[16] = {
                            float(inkling_sbfe_i8<0>(v0)), float(inkling_sbfe_i8<8>(v0)),
                            float(inkling_sbfe_i8<16>(v0)), float(inkling_sbfe_i8<24>(v0)),
                            float(inkling_sbfe_i8<0>(v1)), float(inkling_sbfe_i8<8>(v1)),
                            float(inkling_sbfe_i8<16>(v1)), float(inkling_sbfe_i8<24>(v1)),
                            float(inkling_sbfe_i8<0>(v2)), float(inkling_sbfe_i8<8>(v2)),
                            float(inkling_sbfe_i8<16>(v2)), float(inkling_sbfe_i8<24>(v2)),
                            float(inkling_sbfe_i8<0>(v3)), float(inkling_sbfe_i8<8>(v3)),
                            float(inkling_sbfe_i8<16>(v3)), float(inkling_sbfe_i8<24>(v3))
                        };
                        update_online16(sc, vf, vsc, true);
                    } else if constexpr (KvKind == kv_kind_q8) {
                        const uint4 k_u4 = *reinterpret_cast<const uint4 *>(&smem.k[tk][d_sub * 4]);
                        const uint4 v_u4 = *reinterpret_cast<const uint4 *>(&smem.v[tk][d_sub * 4]);
                        const float ksc = smem.ksc[tk];
                        const float vsc = smem.vsc[tk];
                        int32_t acc = inkling_sudot4(k_u4.x, q_u4.x, 0);
                        acc = inkling_sudot4(k_u4.y, q_u4.y, acc);
                        acc = inkling_sudot4(k_u4.z, q_u4.z, acc);
                        acc = inkling_sudot4(k_u4.w, q_u4.w, acc);
                        const float dot = sub8_sum_dpp(float(acc)) * ksc;
                        const float sc = fmaf(dot, q_sc_log2, far_mask_log2);
                        const float vf[16] = {
                            float(inkling_sbfe_i8<0>(v_u4.x)), float(inkling_sbfe_i8<8>(v_u4.x)),
                            float(inkling_sbfe_i8<16>(v_u4.x)), float(inkling_sbfe_i8<24>(v_u4.x)),
                            float(inkling_sbfe_i8<0>(v_u4.y)), float(inkling_sbfe_i8<8>(v_u4.y)),
                            float(inkling_sbfe_i8<16>(v_u4.y)), float(inkling_sbfe_i8<24>(v_u4.y)),
                            float(inkling_sbfe_i8<0>(v_u4.z)), float(inkling_sbfe_i8<8>(v_u4.z)),
                            float(inkling_sbfe_i8<16>(v_u4.z)), float(inkling_sbfe_i8<24>(v_u4.z)),
                            float(inkling_sbfe_i8<0>(v_u4.w)), float(inkling_sbfe_i8<8>(v_u4.w)),
                            float(inkling_sbfe_i8<16>(v_u4.w)), float(inkling_sbfe_i8<24>(v_u4.w))
                        };
                        update_online16(sc, vf, vsc, true);
                    } else {
                        float d = 0.0f;
                        float vf[16];
                        const float4 q0 = unpack_i8x4_f32(q_u4.x), q1 = unpack_i8x4_f32(q_u4.y);
                        const float4 q2 = unpack_i8x4_f32(q_u4.z), q3 = unpack_i8x4_f32(q_u4.w);
                        const float4 qa[4] = {q0, q1, q2, q3};
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const uint2 ku = smem.k[tk][d_sub * 4 + s];
                            const uint2 vu = smem.v[tk][d_sub * 4 + s];
                            struct { __half2 a, b; } kh, vh;
                            __builtin_memcpy(&kh, &ku, 8);
                            __builtin_memcpy(&vh, &vu, 8);
                            const float2 k0 = __half22float2(kh.a), k1 = __half22float2(kh.b);
                            const float2 v0 = __half22float2(vh.a), v1 = __half22float2(vh.b);
                            d = fmaf(qa[s].x, k0.x, fmaf(qa[s].y, k0.y, fmaf(qa[s].z, k1.x, fmaf(qa[s].w, k1.y, d))));
                            vf[s * 4 + 0] = v0.x; vf[s * 4 + 1] = v0.y; vf[s * 4 + 2] = v1.x; vf[s * 4 + 3] = v1.y;
                        }
                        const float sc = fmaf(sub8_sum_dpp(d), q_sc_log2, far_mask_log2);
                        update_online16(sc, vf, 1.0f, true);
                    }
                }
            } else {
                const int n_iters = (tile_cnt + 3) >> 2;
                for (int it = 0; it < n_iters; ++it) {
                    const int tk = it * 4 + sub_k;
                    const bool in_tile = (tk < tile_cnt);
                    const int tk_safe = in_tile ? tk : 0;
                    const int dist = q_pos - (tile_pos + tk_safe);
                    const bool valid = in_tile && ((!Local) || (dist < window));
                    const bool in_win = valid && (dist < window);
                    const float2 b2 = in_win
                        ? *reinterpret_cast<const float2 *>(bias + dist * rel_width + d_sub * 2)
                        : float2{0.0f, 0.0f};
                    const float rd = sub8_sum_dpp(fmaf(r_val.x, b2.x, r_val.y * b2.y));
                    const float mask_log2 = in_win
                        ? (__half2float(__float2half_rn(rd - sink_raw)) * log2e)
                        : far_mask_log2;

                    if constexpr (KvKind == kv_kind_q4) {
                        const uint2 kq4_u2 = *reinterpret_cast<const uint2 *>(&smem.k[tk_safe][d_sub * 4]);
                        const uint2 vq4_u2 = *reinterpret_cast<const uint2 *>(&smem.v[tk_safe][d_sub * 4]);
                        const uint32_t k0 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.x));
                        const uint32_t k1 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.x >> 16));
                        const uint32_t k2 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.y));
                        const uint32_t k3 = unpack_q4_u16_to_i8x4(uint16_t(kq4_u2.y >> 16));
                        const uint32_t v0 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.x));
                        const uint32_t v1 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.x >> 16));
                        const uint32_t v2 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.y));
                        const uint32_t v3 = unpack_q4_u16_to_i8x4(uint16_t(vq4_u2.y >> 16));
                        const float ksc = __half2float(smem.ksc[tk_safe][d_sub >> 1]);
                        const float vsc = __half2float(smem.vsc[tk_safe][d_sub >> 1]);
                        int32_t acc = inkling_sudot4(k0, q_u4.x, 0);
                        acc = inkling_sudot4(k1, q_u4.y, acc);
                        acc = inkling_sudot4(k2, q_u4.z, acc);
                        acc = inkling_sudot4(k3, q_u4.w, acc);
                        const float dot = sub8_sum_dpp(float(acc) * ksc);
                        const float sc = fmaf(dot, q_sc_log2, mask_log2);
                        const float vf[16] = {
                            float(inkling_sbfe_i8<0>(v0)), float(inkling_sbfe_i8<8>(v0)),
                            float(inkling_sbfe_i8<16>(v0)), float(inkling_sbfe_i8<24>(v0)),
                            float(inkling_sbfe_i8<0>(v1)), float(inkling_sbfe_i8<8>(v1)),
                            float(inkling_sbfe_i8<16>(v1)), float(inkling_sbfe_i8<24>(v1)),
                            float(inkling_sbfe_i8<0>(v2)), float(inkling_sbfe_i8<8>(v2)),
                            float(inkling_sbfe_i8<16>(v2)), float(inkling_sbfe_i8<24>(v2)),
                            float(inkling_sbfe_i8<0>(v3)), float(inkling_sbfe_i8<8>(v3)),
                            float(inkling_sbfe_i8<16>(v3)), float(inkling_sbfe_i8<24>(v3))
                        };
                        update_online16(sc, vf, vsc, valid);
                    } else if constexpr (KvKind == kv_kind_q8) {
                        const uint4 k_u4 = *reinterpret_cast<const uint4 *>(&smem.k[tk_safe][d_sub * 4]);
                        const uint4 v_u4 = *reinterpret_cast<const uint4 *>(&smem.v[tk_safe][d_sub * 4]);
                        const float ksc = smem.ksc[tk_safe];
                        const float vsc = smem.vsc[tk_safe];
                        int32_t acc = inkling_sudot4(k_u4.x, q_u4.x, 0);
                        acc = inkling_sudot4(k_u4.y, q_u4.y, acc);
                        acc = inkling_sudot4(k_u4.z, q_u4.z, acc);
                        acc = inkling_sudot4(k_u4.w, q_u4.w, acc);
                        const float dot = sub8_sum_dpp(float(acc)) * ksc;
                        const float sc = fmaf(dot, q_sc_log2, mask_log2);
                        const float vf[16] = {
                            float(inkling_sbfe_i8<0>(v_u4.x)), float(inkling_sbfe_i8<8>(v_u4.x)),
                            float(inkling_sbfe_i8<16>(v_u4.x)), float(inkling_sbfe_i8<24>(v_u4.x)),
                            float(inkling_sbfe_i8<0>(v_u4.y)), float(inkling_sbfe_i8<8>(v_u4.y)),
                            float(inkling_sbfe_i8<16>(v_u4.y)), float(inkling_sbfe_i8<24>(v_u4.y)),
                            float(inkling_sbfe_i8<0>(v_u4.z)), float(inkling_sbfe_i8<8>(v_u4.z)),
                            float(inkling_sbfe_i8<16>(v_u4.z)), float(inkling_sbfe_i8<24>(v_u4.z)),
                            float(inkling_sbfe_i8<0>(v_u4.w)), float(inkling_sbfe_i8<8>(v_u4.w)),
                            float(inkling_sbfe_i8<16>(v_u4.w)), float(inkling_sbfe_i8<24>(v_u4.w))
                        };
                        update_online16(sc, vf, vsc, valid);
                    } else {
                        float d = 0.0f;
                        float vf[16];
                        const float4 qa[4] = {
                            unpack_i8x4_f32(q_u4.x), unpack_i8x4_f32(q_u4.y),
                            unpack_i8x4_f32(q_u4.z), unpack_i8x4_f32(q_u4.w)
                        };
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const uint2 ku = smem.k[tk_safe][d_sub * 4 + s];
                            const uint2 vu = smem.v[tk_safe][d_sub * 4 + s];
                            struct { __half2 a, b; } kh, vh;
                            __builtin_memcpy(&kh, &ku, 8);
                            __builtin_memcpy(&vh, &vu, 8);
                            const float2 k0 = __half22float2(kh.a), k1 = __half22float2(kh.b);
                            const float2 v0 = __half22float2(vh.a), v1 = __half22float2(vh.b);
                            d = fmaf(qa[s].x, k0.x, fmaf(qa[s].y, k0.y, fmaf(qa[s].z, k1.x, fmaf(qa[s].w, k1.y, d))));
                            vf[s * 4 + 0] = v0.x; vf[s * 4 + 1] = v0.y; vf[s * 4 + 2] = v1.x; vf[s * 4 + 3] = v1.y;
                        }
                        const float sc = fmaf(sub8_sum_dpp(d), q_sc_log2, mask_log2);
                        update_online16(sc, vf, 1.0f, valid);
                    }
                }
            }
        }
        lds_sync();
    }

    // Score the `count` new uncommitted keys (causal: j <= t, or tree ancestor mask) inside the last split, 4 at a time!
    if (do_self && active_q) {
        const int n_self = (t + 4) >> 2;
        const uint16_t tmask = is_tree ? step->tree_mask[t] : 0xFFFFu;
        const float4 qa[4] = {
            unpack_i8x4_f32(q_u4.x), unpack_i8x4_f32(q_u4.y),
            unpack_i8x4_f32(q_u4.z), unpack_i8x4_f32(q_u4.w)
        };
        for (int it = 0; it < n_self; ++it) {
            const int j = it * 4 + sub_k;
            const bool valid = (j <= t) && ((!is_tree) || (((tmask >> j) & 1u) != 0u));
            const int j_safe = valid ? j : 0;
            const int k_depth = is_tree ? int(step->tree_depth[j_safe]) : j_safe;
            const int dist = valid ? (q_depth - k_depth) : 0;
            const float2 b2 = (valid && dist < window)
                ? *reinterpret_cast<const float2 *>(bias + dist * rel_width + d_sub * 2)
                : float2{0.0f, 0.0f};
            float d = 0.0f;
            float vf[16];
            const uint2 * kptr = reinterpret_cast<const uint2 *>(ws->key[j_safe] + kv_head * dim) + d_sub * 4;
            const uint2 * vptr = reinterpret_cast<const uint2 *>(ws->value[j_safe] + kv_head * dim) + d_sub * 4;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint2 ku = kptr[s], vu = vptr[s];
                struct { __half2 a, b; } kh, vh;
                __builtin_memcpy(&kh, &ku, 8);
                __builtin_memcpy(&vh, &vu, 8);
                const float2 k0 = __half22float2(kh.a), k1 = __half22float2(kh.b);
                const float2 v0 = __half22float2(vh.a), v1 = __half22float2(vh.b);
                d = fmaf(qa[s].x, k0.x, fmaf(qa[s].y, k0.y, fmaf(qa[s].z, k1.x, fmaf(qa[s].w, k1.y, d))));
                vf[s * 4 + 0] = v0.x; vf[s * 4 + 1] = v0.y; vf[s * 4 + 2] = v1.x; vf[s * 4 + 3] = v1.y;
            }
            const float rd = sub8_sum_dpp(fmaf(r_val.x, b2.x, r_val.y * b2.y));
            const float mask_log2 = __half2float(__float2half_rn(rd - sink_raw)) * log2e;
            const float sc = fmaf(sub8_sum_dpp(d), q_sc_log2, mask_log2);
            update_online16(sc, vf, 1.0f, valid);
        }
    }

    // Merge the 4 sub_k sub-waves via pure register shuffles and write split-K partial!
    if (active_q) {
        float * dst = va->attn_partial + (size_t(t * q_heads + head) * n_splits + split_id) * partial_width;
        float gm = max_sc;
        gm = fmaxf(gm, __shfl_xor(gm, 8, 32));
        gm = fmaxf(gm, __shfl_xor(gm, 16, 32));
        const float scale_sub = (max_sc > -INFINITY) ? exp2f(max_sc - gm) : 0.0f;
        float gn = norm_v * scale_sub;
        gn += __shfl_xor(gn, 8, 32);
        gn += __shfl_xor(gn, 16, 32);
        float o4[4];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float ov = out_v[k] * scale_sub;
            ov += __shfl_xor(ov, 8, 32);
            ov += __shfl_xor(ov, 16, 32);
            o4[k & 3] = ov;
            if ((k & 3) == 3 && sub_k == 0) {
                *reinterpret_cast<float4 *>(dst + d_sub * 16 + (k & ~3)) =
                    float4{o4[0], o4[1], o4[2], o4[3]};
            }
        }
        if (lane == 0) {
            dst[dim] = gm;
            dst[dim + 1] = gn;
        }
    }
}

__device__ __forceinline__ InklingHalfFragment load_v_frag_swz16(
        const _Float16 (*buf)[16], int d) {
    const int swz = (d >> 2) & 1;
    const uint4 lo = *reinterpret_cast<const uint4 *>(&buf[d][swz * 8]);
    const uint4 hi = *reinterpret_cast<const uint4 *>(&buf[d][(1 ^ swz) * 8]);
    InklingHalfFragment frag;
    __builtin_memcpy(&frag, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&frag) + 16, &hi, 16);
    return frag;
}

// Native RDNA3 INT8/FP16 WMMA Split-K Attention for Q8/Q4 KV cache (all 40 local SWA layers
// AND all 8 global layers):
//   - 1 block = 1 KV head = ALL 3 GQA heads x count(<=8) tokens = up to 24 queries!
//   - Loads K/V ONCE per KV head (3x less VRAM bandwidth vs 1-head-per-block!).
//   - 16-col swizzled Vs_T (9.6-10.1 KB LDS -> 6 blocks/CU, +50% occupancy!), even local tile splits,
//     do_self-first + newest->oldest scan, and deferred V load for BOTH Q4 and Q8!
template<bool Local, int MaxB = 8, bool IsQ4 = false, bool EagerV = (Local && !IsQ4)>
__global__ __launch_bounds__((MaxB > 16) ? 192 : ((MaxB > 8) ? 96 : 64))
void verify_attend_wmma_q8(
        const WideScratch * __restrict__ ws, VerifyAuxScratch * __restrict__ va,
        const float * __restrict__ bias, Slot slot, const VerifyStep * __restrict__ step,
        int pos_imm, int count, int n_splits, PhotonFarSlot photon = {}, int pass_mode = 0,
        int n_near_splits = 1, float lazy_thresh = 26.0f) {
    constexpr int NumWaves = (MaxB > 16) ? 6 : ((MaxB > 8) ? 3 : 2);
    constexpr int BlockThreads = NumWaves * 32;
    constexpr int LoadThreads = (MaxB > 16) ? 128 : 64;
    const int base_pos = step ? step->position : pos_imm;
    const int kv_head = blockIdx.x;       // 0..7
    const int split_id = (!Local && pass_mode == 1) ? (n_splits - n_near_splits + int(blockIdx.y)) : int(blockIdx.y); // 0..n_splits-1
    const int tid = threadIdx.x;          // 0..63 (MaxB<=8), 0..95 (MaxB=16), or 0..191 (MaxB=32)
    const int wave_id = tid >> 5;         // 0..1, 0..2, or 0..5
    const int lane = tid & 31;
    const int a_lane = lane & 15;         // 0..15
    const int half_wave = lane >> 4;      // 0..1
    constexpr float log2e = 1.4426950408889634f;

    if constexpr (!Local) {
        if (pass_mode == 1 && int(blockIdx.y) == 0 && tid == 0) {
            va->attn_far_ctr[int(blockIdx.z) * kv_heads + kv_head] = 0u;
        }
    }

    const int t_base = (MaxB > 16) ? (int(blockIdx.z) * 32) : ((MaxB > 8) ? (int(blockIdx.z) * 16) : 0);
    const int t_rem = (MaxB > 16) ? max(0, min(32, count - t_base))
                    : ((MaxB > 8) ? max(0, min(16, count - t_base)) : count);
    const int q_row = wave_id * 16 + a_lane;
    const int g = (MaxB > 16) ? (wave_id >> 1) : ((MaxB > 8) ? wave_id : (q_row >> 3));
    const int t_loc = (MaxB > 16) ? (((wave_id & 1) << 4) + a_lane) : ((MaxB > 8) ? a_lane : (q_row & 7));
    const bool active_q = (g < 3) && (t_loc < t_rem);
    const int head = kv_head * 3 + (g < 3 ? g : 0);
    const int t_safe = active_q ? (t_base + t_loc) : t_base;
    const bool is_tree = (MaxB <= verify_tree_max_b) && (step != nullptr) && (step->is_tree != 0);
    const int q_pos = base_pos + (is_tree ? int(step->tree_depth[t_safe]) : t_safe);

    const int hist_first = Local ? max(0, base_pos + t_base - window + 1) : 0;
    const int hist_len = max(0, base_pos - hist_first);
    bool is_far_split = false;
    bool do_self = (split_id == n_splits - 1);
    int k_start, k_end;
    if constexpr (Local) {
        if (hist_len >= 512) {
            const int total_tiles = (hist_len + 31) >> 5;
            const int ts0 = (split_id * total_tiles) / n_splits;
            const int ts1 = ((split_id + 1) * total_tiles) / n_splits;
            k_start = hist_first + ts0 * 32;
            k_end = min(base_pos, hist_first + ts1 * 32);
        } else {
            const int raw_chunk = (hist_len + n_splits - 1) / n_splits;
            k_start = hist_first + split_id * raw_chunk;
            k_end = min(base_pos, k_start + raw_chunk);
        }
    } else if (pass_mode == 1) {
        const int near_sp = int(blockIdx.y);
        do_self = (near_sp == n_near_splits - 1);
        const int near_lo = max(0, base_pos - window) & ~31;
        const int near_len = max(0, base_pos - near_lo);
        const int total_near_tiles = (near_len + 31) >> 5;
        const int ts0 = (near_sp * total_near_tiles) / n_near_splits;
        const int ts1 = ((near_sp + 1) * total_near_tiles) / n_near_splits;
        k_start = near_lo + ts0 * 32;
        k_end = min(base_pos, near_lo + ts1 * 32);
    } else if (pass_mode == 2) {
        do_self = false;
        k_start = 0;
        k_end = max(0, base_pos - window) & ~31;
    } else if (photon.chunk_size > 0) {
        const int far_end_raw = max(0, base_pos - window + 1) & ~255;
        const int far_slots = far_end_raw >> photon.chunk_shift;
        if (far_slots > 0 && n_splits >= 2) {
            const int n_near_splits = max(1, min(n_splits - 1, (n_splits <= 4) ? 1 : ((n_splits <= 8) ? 2 : 4)));
            const int n_far_splits = n_splits - n_near_splits;
            if (split_id < n_far_splits) {
                is_far_split = true;
                do_self = false;
                const int total_tiles = far_slots >> 5;
                const int ts0 = (split_id * total_tiles) / n_far_splits;
                const int ts1 = ((split_id + 1) * total_tiles) / n_far_splits;
                k_start = ts0 * 32;
                k_end = ts1 * 32;
            } else {
                const int near_sp = split_id - n_far_splits;
                const int near_len = max(0, base_pos - far_end_raw);
                const int total_tiles = (near_len + 31) >> 5;
                const int ts0 = (near_sp * total_tiles) / n_near_splits;
                const int ts1 = ((near_sp + 1) * total_tiles) / n_near_splits;
                k_start = far_end_raw + ts0 * 32;
                k_end = min(base_pos, far_end_raw + ts1 * 32);
            }
        } else {
            const int raw_chunk = (hist_len + n_splits - 1) / n_splits;
            const int chunk = (hist_len >= 512) ? ((raw_chunk + 31) & ~31) : raw_chunk;
            k_start = hist_first + split_id * chunk;
            k_end = min(base_pos, k_start + chunk);
        }
    } else {
        // Exact 32-key aligned chunks preserve 2048-page alignment (glob_fast_page=true) at 256k!
        const int raw_chunk = (hist_len + n_splits - 1) / n_splits;
        const int chunk = (hist_len >= 512) ? ((raw_chunk + 31) & ~31) : raw_chunk;
        k_start = hist_first + split_id * chunk;
        k_end = min(base_pos, k_start + chunk);
    }

    if (k_start >= k_end && !do_self) {
        if (active_q && half_wave == 0) {
            float * dst = va->attn_partial + (size_t(t_safe * q_heads + head) * n_splits + split_id) * partial_width;
            dst[dim] = -INFINITY;
            dst[dim + 1] = 0.0f;
        }
        return;
    }

    InklingI8Fragment q_frag[8]{};
    if (active_q) {
        const uint4 * __restrict__ qp = reinterpret_cast<const uint4 *>(&va->q_i8[t_safe][head][0]);
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            const uint4 qv = qp[dm];
            __builtin_memcpy(&q_frag[dm], &qv, 16);
        }
    }

    Half2 r_h2[8]{};
    float qsc = 0.0f;
    float sink_raw = 0.0f;
    float far_mask_log2 = 0.0f;

    if (active_q) {
        const float * __restrict__ r_ptr = va->r_f32[t_safe][head];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float2 rv = *reinterpret_cast<const float2 *>(r_ptr + m * 2);
            r_h2[m] = Half2{static_cast<_Float16>(rv.x), static_cast<_Float16>(rv.y)};
        }
        qsc = va->q_sc[t_safe][head] * log2e;
        sink_raw = ws->sink[t_safe][head];
        far_mask_log2 = (is_far_split && photon.coarse_bias != nullptr)
            ? ((photon.coarse_bias[head] - sink_raw) * log2e)
            : (__half2float(__float2half_rn(-sink_raw)) * log2e);
    }

    float max_score2 = -INFINITY;
    float norm = 0.0f;
    float near_floor = 0.0f;
    if constexpr (!Local) {
        if (pass_mode == 2 && active_q) {
            float nf = 0.0f;
            const size_t base_row = size_t(t_safe * q_heads + head) * n_splits + (n_splits - n_near_splits);
            for (int ns = 0; ns < n_near_splits; ++ns) {
                nf = fmaxf(nf, va->attn_partial[(base_row + ns) * partial_width + dim]);
            }
            near_floor = nf;
        }
    }
    InklingAccumulator O[8]{};

    constexpr bool EagerLocalV = EagerV;
    struct VerifyWmmaQ8Smem {
        alignas(16) int8_t Ks_i8[32][128];
        alignas(16) _Float16 Vs_T[EagerLocalV ? 2 : 1][dim][16];
        alignas(16) float K_sc[32];
        alignas(16) float K_sc4[IsQ4 ? 32 : 1][4];
        alignas(16) _Float16 Bias_s[32 + MaxB][16];
        uint32_t need_v[2];
        int s_wu;
        int8_t tree_depth_s[verify_tree_max_b];
    };
    alignas(16) __shared__ VerifyWmmaQ8Smem smem;

    const int src_cap = is_far_split ? photon.far_capacity : slot.capacity;
    char * const * src_k_pages = is_far_split ? photon.k_pages : slot.k_pages;
    char * const * src_v_pages = is_far_split ? photon.v_pages : slot.v_pages;
    const int p_toks = kv_q8_slot_page_tokens(src_cap);
    const size_t q8_sc_off = size_t(p_toks) * kv_width;

    auto dec_q8 = [](uint2 u8, __half sc) -> uint4 {
        const _Float16 hsc = static_cast<_Float16>(sc);
        return inkling_u8x8_to_u4(u8.x ^ 0x80808080u, u8.y ^ 0x80808080u, InklingHalf2{hsc, hsc});
    };

    auto eval_rbias = [&](int bi) -> float {
        const _Float16 * br = smem.Bias_s[bi];
        const uint4 b_lo = *reinterpret_cast<const uint4 *>(&br[0]);
        const uint4 b_hi = *reinterpret_cast<const uint4 *>(&br[8]);
        Half2 br2[8];
        __builtin_memcpy(&br2[0], &b_lo, 16);
        __builtin_memcpy(&br2[4], &b_hi, 16);
        float rd = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
#if defined(__HIP_DEVICE_COMPILE__)
            rd = __builtin_amdgcn_fdot2(r_h2[m], br2[m], rd, false);
#else
            rd = fmaf(float(r_h2[m][0]), float(br2[m][0]), fmaf(float(r_h2[m][1]), float(br2[m][1]), rd));
#endif
        }
        return rd;
    };

    auto apply_sub16_pv = [&](const float s_acc[8], float m_half, int v_slot) {
        const float m_tile = fmaxf(m_half, __shfl_xor(m_half, 16, 32));
        // Exact IEEE-754 underflow skip (implicit sink at 0.0f AND near_max seed -> f_max >= max(max_score2, near_floor)):
        // 16*exp2(-32) < 0.04 ULP of FP32 norm AND exact 0.0h in FP16 p_frag!
        const float thr = Local ? 32.0f : lazy_thresh;
        if (!__any(m_tile > -INFINITY && m_tile > fmaxf(max_score2, near_floor) - thr)) return;
        const bool has_valid = (m_tile > -INFINITY);
        const float revised = has_valid ? fmaxf(max_score2, m_tile) : max_score2;
        const float ow = has_valid
            ? ((max_score2 == -INFINITY) ? 0.0f : exp2f(max_score2 - revised))
            : 1.0f;
        if (ow != 1.0f) {
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) O[dm][i] *= ow;
            }
        }
        float l_half = 0.0f;
        InklingHalfFragment p_frag;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w0 = (has_valid && s_acc[2 * k] > -INFINITY) ? exp2f(s_acc[2 * k] - revised) : 0.0f;
            const float w1 = (has_valid && s_acc[2 * k + 1] > -INFINITY) ? exp2f(s_acc[2 * k + 1] - revised) : 0.0f;
            l_half += w0 + w1;
            const Half2 my_h{static_cast<_Float16>(w0), static_cast<_Float16>(w1)};
            uint32_t my_u; __builtin_memcpy(&my_u, &my_h, 4);
            const uint32_t pat_u = __shfl_xor(my_u, 16, 32);
            Half2 pat_h; __builtin_memcpy(&pat_h, &pat_u, 4);
            const Half2 a0 = half_wave ? pat_h : my_h;
            const Half2 a1 = half_wave ? my_h : pat_h;
            p_frag[4 * k + 0] = a0[0]; p_frag[4 * k + 1] = a1[0];
            p_frag[4 * k + 2] = a0[1]; p_frag[4 * k + 3] = a1[1];
        }
        if (has_valid) {
            norm = fmaf(norm, ow, l_half + __shfl_xor(l_half, 16, 32));
            max_score2 = revised;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            O[dm] = inkling_wmma_mma(load_v_frag_swz16(smem.Vs_T[v_slot], dm * 16 + a_lane), p_frag, O[dm]);
#if defined(__HIP_DEVICE_COMPILE__)
            if (dm & 1) __builtin_amdgcn_sched_barrier(0);
#endif
        }
    };

    // Run causal self-keys FIRST so max_score2 starts high before scanning history newest->oldest!
    if (do_self) {
        const int max_self_k = t_base + t_rem;
        #pragma nounroll
        for (int self_k0 = 0; self_k0 < max_self_k; self_k0 += 16) {
            const int self_cnt = min(16, count - self_k0);
            #pragma nounroll
            for (int j = wave_id; j < 16; j += NumWaves) {
                const int sc16 = lane >> 2;
                const int swz = j & 7;
                if (j < self_cnt) {
                    const uint2 ku = reinterpret_cast<const uint2 *>(ws->key[self_k0 + j] + kv_head * dim)[lane];
                    struct { __half2 a, b; } kh;
                    __builtin_memcpy(&kh, &ku, 8);
                    const float2 k0 = __half22float2(kh.a), k1 = __half22float2(kh.b);
                    float amax = fmaxf(fmaxf(fabsf(k0.x), fabsf(k0.y)), fmaxf(fabsf(k1.x), fabsf(k1.y)));
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    auto qi = [&](float f) -> uint32_t {
                        int iv = __float2int_rn(f * inv);
                        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
                        return uint32_t(uint8_t(int8_t(iv)));
                    };
                    const uint32_t pk = qi(k0.x) | (qi(k0.y) << 8) | (qi(k1.x) << 16) | (qi(k1.y) << 24);
                    *reinterpret_cast<uint32_t *>(&smem.Ks_i8[j][((sc16 ^ swz) * 16) + (lane & 3) * 4]) = pk;
                    if (lane == 0) smem.K_sc[j] = amax * (1.0f / 127.0f);
                } else {
                    *reinterpret_cast<uint32_t *>(&smem.Ks_i8[j][((sc16 ^ swz) * 16) + (lane & 3) * 4]) = 0u;
                    if (lane == 0) smem.K_sc[j] = 0.0f;
                }
            }
            if (tid < 64) {
                const int c8 = tid & 15;
                const int r_base = (tid >> 4) * 2;
                #pragma nounroll
                for (int u = 0; u < 2; ++u) {
                    const int r0 = r_base + u * 8;
                    _Float16 v0h[8]{}, v1h[8]{};
                    if (r0 < self_cnt) {
                        const uint4 vu0 = *reinterpret_cast<const uint4 *>(ws->value[self_k0 + r0] + kv_head * dim + c8 * 8);
                        __builtin_memcpy(v0h, &vu0, 16);
                    }
                    if (r0 + 1 < self_cnt) {
                        const uint4 vu1 = *reinterpret_cast<const uint4 *>(ws->value[self_k0 + r0 + 1] + kv_head * dim + c8 * 8);
                        __builtin_memcpy(v1h, &vu1, 16);
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = c8 * 8 + j;
                        const int vc = (((r0 >> 3) ^ ((d >> 2) & 1)) * 8) + (r0 & 7);
                        const Half2 p2{v0h[j], v1h[j]};
                        __builtin_memcpy(&smem.Vs_T[0][d][vc], &p2, 4);
                    }
                }
            }
            const int d_start = max(0, t_base - (self_k0 + self_cnt - 1));
            const int d_end = min(window, (t_base + t_rem - 1) - self_k0 + 1);
            const int d_cnt = max(0, d_end - d_start);
            for (int idx = tid; idx < d_cnt * 16; idx += BlockThreads) {
                const int bi = idx >> 4;
                const int bm = idx & 15;
                smem.Bias_s[bi][bm] = static_cast<_Float16>(bias[(d_start + bi) * rel_width + bm]);
            }
            if constexpr (MaxB <= verify_tree_max_b) {
                if (tid < verify_tree_max_b) {
                    smem.tree_depth_s[tid] = is_tree ? step->tree_depth[tid] : int8_t(tid);
                }
            }
            lds_sync();

            InklingI32Accumulator i0{};
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
                i0 = inkling_wmma_i8(load_i8_swz128(smem.Ks_i8, a_lane, dm * 16), q_frag[dm], i0);
            }
            float sf[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float m_half = -INFINITY;
            constexpr int SelfPairs = (MaxB > 8) ? 8 : 4;
            if constexpr (MaxB <= verify_tree_max_b) {
                if (is_tree) {
                    const uint16_t tmask = step->tree_mask[t_safe];
                    const int qd = q_pos - base_pos;
                    #pragma unroll
                    for (int i = 0; i < SelfPairs; ++i) {
                        const int k0 = 2 * i + half_wave;
                        const bool valid = active_q && (k0 < self_cnt) && (((tmask >> k0) & 1u) != 0u);
                        const int bi = valid ? ((qd - int(smem.tree_depth_s[k0])) - d_start) : 0;
                        const float rd = eval_rbias(bi);
                        const float m0 = __half2float(__float2half_rn(rd - sink_raw)) * log2e;
                        const float sc = fmaf(float(i0[i]) * smem.K_sc[k0], qsc, m0);
                        sf[i] = valid ? sc : -INFINITY;
                        m_half = fmaxf(m_half, sf[i]);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < SelfPairs; ++i) {
                        const int k0 = 2 * i + half_wave;
                        const bool valid = active_q && (k0 < self_cnt) && (k0 <= t_safe);
                        const int bi = valid ? ((t_safe - k0) - d_start) : 0;
                        const float rd = eval_rbias(bi);
                        const float m0 = __half2float(__float2half_rn(rd - sink_raw)) * log2e;
                        const float sc = fmaf(float(i0[i]) * smem.K_sc[k0], qsc, m0);
                        sf[i] = valid ? sc : -INFINITY;
                        m_half = fmaxf(m_half, sf[i]);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < SelfPairs; ++i) {
                    const int k0 = 2 * i + half_wave;
                    const int k_abs = self_k0 + k0;
                    const bool valid = active_q && (k0 < self_cnt) && (k_abs <= t_safe);
                    const int bi = valid ? ((t_safe - k_abs) - d_start) : 0;
                    const float rd = eval_rbias(bi);
                    const float m0 = __half2float(__float2half_rn(rd - sink_raw)) * log2e;
                    const float sc = fmaf(float(i0[i]) * smem.K_sc[k0], qsc, m0);
                    sf[i] = valid ? sc : -INFINITY;
                    m_half = fmaxf(m_half, sf[i]);
                }
            }
            apply_sub16_pv(sf, m_half, 0);
            if (self_k0 + 16 < max_self_k || k_start < k_end) lds_sync();
        }
    }

    const char * const loc_kp = Local ? inkling_uniform_ptr(slot.k_pages[0]) : nullptr;
    const char * const loc_vp = Local ? inkling_uniform_ptr(slot.v_pages[0]) : nullptr;
    const int loc_mask = slot.capacity - 1;
    const bool loc_pow2 = Local && ((slot.capacity & loc_mask) == 0);

    const int n_tiles = (k_end > k_start) ? ((k_end - k_start + 31) >> 5) : 0;
    const int total_wu = (!Local && pass_mode == 2) ? ((n_tiles + 7) >> 3) : ((n_tiles > 0) ? 1 : 0);
    for (int wu_iter = 0; ; ++wu_iter) {
        int ti_lo = 0, ti_hi = n_tiles - 1;
        if constexpr (!Local) {
            if (pass_mode == 2) {
                if (tid == 0) {
                    smem.s_wu = int(atomicAdd(&va->attn_far_ctr[int(blockIdx.z) * kv_heads + kv_head], 1u));
                }
                lds_sync();
                const int wu = smem.s_wu;
                if (wu >= total_wu) break;
                const int rev_wu = total_wu - 1 - wu;
                ti_lo = rev_wu * 8;
                ti_hi = min(n_tiles, ti_lo + 8) - 1;
            } else {
                if (wu_iter > 0 || n_tiles <= 0) break;
            }
        } else {
            if (wu_iter > 0 || n_tiles <= 0) break;
        }
    #pragma nounroll
    for (int ti = ti_hi; ti >= ti_lo; --ti) {
        const int tile_pos = k_start + ti * 32;
        const int tile_cnt = min(32, k_end - tile_pos);
        const bool tile_all_far = is_far_split || ((!Local) && ((base_pos + t_base) - (tile_pos + tile_cnt - 1) >= window));
        const int tile_row0 = (!Local) ? wrap_q8_row(tile_pos, src_cap) : 0;
        const bool glob_fast_page = (!Local) && ((tile_row0 & 2047) + tile_cnt <= 2048);
        const char * const tile_kp = Local ? loc_kp
            : (glob_fast_page ? inkling_uniform_ptr(src_k_pages[uint32_t(tile_row0) >> 11]) : nullptr);
        const char * const tile_vp = Local ? loc_vp
            : (glob_fast_page ? inkling_uniform_ptr(src_v_pages[uint32_t(tile_row0) >> 11]) : nullptr);

        auto resolve_k = [&](int r, const char *& kp_out, int & ip_out) {
            if constexpr (Local) {
                if (loc_pow2) {
                    kp_out = tile_kp;
                    ip_out = (tile_pos + r) & loc_mask;
                    return;
                }
            } else if (glob_fast_page) {
                kp_out = tile_kp;
                ip_out = (tile_row0 & 2047) + r;
                return;
            }
            const int row_i = wrap_q8_row(tile_pos + r, src_cap);
            kp_out = src_k_pages[uint32_t(row_i) >> 11];
            ip_out = row_i & 2047;
        };
        auto resolve_v = [&](int r, const char *& vp_out, int & ip_out) {
            if constexpr (Local) {
                if (loc_pow2) {
                    vp_out = tile_vp;
                    ip_out = (tile_pos + r) & loc_mask;
                    return;
                }
            } else if (glob_fast_page) {
                vp_out = tile_vp;
                ip_out = (tile_row0 & 2047) + r;
                return;
            }
            const int row_i = wrap_q8_row(tile_pos + r, src_cap);
            vp_out = src_v_pages[uint32_t(row_i) >> 11];
            ip_out = row_i & 2047;
        };

        // Cooperative batched load of 32 K rows ONLY (V deferred to per-sub16 after exact Q@K^T underflow check for BOTH Q4 & Q8!)
        if constexpr (!EagerLocalV) {
            if (tid == 0) {
                smem.need_v[0] = 0u;
                smem.need_v[1] = 0u;
            }
        }
        if (tid < LoadThreads) {
            if constexpr (IsQ4) {
                constexpr int Q4Iters = (LoadThreads == 128) ? 1 : 2;
                const int q4_r = tid >> 2;       // 0..15 (64t) or 0..31 (128t)
                const int q4_g = tid & 3;        // 0..3 (32 dims = 16 B = 1 Q4 scale group)

                uint4 k_raw[Q4Iters]{};
                __half k_sch[Q4Iters]{};
                #pragma unroll
                for (int u = 0; u < Q4Iters; ++u) {
                    const int kr = q4_r + u * 16;
                    if (kr < tile_cnt) {
                        const char * kp; int in_page;
                        resolve_k(kr, kp, in_page);
                        k_raw[u] = inkling_ntload(reinterpret_cast<const uint4 *>(
                            kp + (size_t(in_page) * kv_heads + kv_head) * 64u + size_t(q4_g) * 16u));
                        k_sch[u] = inkling_ntload(reinterpret_cast<const __half *>(
                            kp + kv_q4_sc_offset) + (size_t(kv_head) * 2048 + in_page) * 4 + q4_g);
                    }
                }

                #pragma unroll
                for (int u = 0; u < Q4Iters; ++u) {
                    const int kr = q4_r + u * 16;
                    const int c_lo = q4_g * 2;
                    const int c_hi = c_lo + 1;
                    if (kr < tile_cnt) {
                        const uint4 lo_i8{
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].x)),
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].x >> 16)),
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].y)),
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].y >> 16))
                        };
                        const uint4 hi_i8{
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].z)),
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].z >> 16)),
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].w)),
                            unpack_q4_u16_to_i8x4(uint16_t(k_raw[u].w >> 16))
                        };
                        *reinterpret_cast<uint4 *>(&smem.Ks_i8[kr][(c_lo ^ (kr & 7)) * 16]) = lo_i8;
                        *reinterpret_cast<uint4 *>(&smem.Ks_i8[kr][(c_hi ^ (kr & 7)) * 16]) = hi_i8;
                        smem.K_sc4[kr][q4_g] = __half2float(k_sch[u]);
                    } else {
                        *reinterpret_cast<uint4 *>(&smem.Ks_i8[kr][(c_lo ^ (kr & 7)) * 16]) = uint4{0u, 0u, 0u, 0u};
                        *reinterpret_cast<uint4 *>(&smem.Ks_i8[kr][(c_hi ^ (kr & 7)) * 16]) = uint4{0u, 0u, 0u, 0u};
                        smem.K_sc4[kr][q4_g] = 0.0f;
                    }
                }
                if constexpr (EagerLocalV) {
                    auto load_v_q4 = [&](int r_abs, int v4_c, int v4_g, uint2 & v0, uint2 & v1, __half & s0, __half & s1) {
                        if (r_abs < tile_cnt) {
                            const char * vp0; int ip0;
                            resolve_v(r_abs, vp0, ip0);
                            v0 = inkling_ntload(reinterpret_cast<const uint2 *>(
                                vp0 + (size_t(ip0) * kv_heads + kv_head) * 64u + size_t(v4_c) * 8u));
                            s0 = inkling_ntload(reinterpret_cast<const __half *>(
                                vp0 + kv_q4_sc_offset) + (size_t(kv_head) * 2048 + ip0) * 4 + v4_g);
                        } else {
                            v0 = uint2{0u, 0u}; s0 = __float2half(0.0f);
                        }
                        if (r_abs + 1 < tile_cnt) {
                            const char * vp1; int ip1;
                            resolve_v(r_abs + 1, vp1, ip1);
                            v1 = inkling_ntload(reinterpret_cast<const uint2 *>(
                                vp1 + (size_t(ip1) * kv_heads + kv_head) * 64u + size_t(v4_c) * 8u));
                            s1 = inkling_ntload(reinterpret_cast<const __half *>(
                                vp1 + kv_q4_sc_offset) + (size_t(kv_head) * 2048 + ip1) * 4 + v4_g);
                        } else {
                            v1 = uint2{0u, 0u}; s1 = __float2half(0.0f);
                        }
                    };
                    auto store_v_q4 = [&](int v_slot, int r_loc, int r_abs, int v4_c, uint2 vr0, uint2 vr1, __half vs0, __half vs1) {
                        uint4 vv0_lo{0u, 0u, 0u, 0u}, vv0_hi{0u, 0u, 0u, 0u};
                        uint4 vv1_lo{0u, 0u, 0u, 0u}, vv1_hi{0u, 0u, 0u, 0u};
                        if (r_abs < tile_cnt) {
                            const uint2 u0_lo{unpack_q4_u16_to_i8x4(uint16_t(vr0.x)), unpack_q4_u16_to_i8x4(uint16_t(vr0.x >> 16))};
                            const uint2 u0_hi{unpack_q4_u16_to_i8x4(uint16_t(vr0.y)), unpack_q4_u16_to_i8x4(uint16_t(vr0.y >> 16))};
                            vv0_lo = dec_q8(u0_lo, vs0);
                            vv0_hi = dec_q8(u0_hi, vs0);
                        }
                        if (r_abs + 1 < tile_cnt) {
                            const uint2 u1_lo{unpack_q4_u16_to_i8x4(uint16_t(vr1.x)), unpack_q4_u16_to_i8x4(uint16_t(vr1.x >> 16))};
                            const uint2 u1_hi{unpack_q4_u16_to_i8x4(uint16_t(vr1.y)), unpack_q4_u16_to_i8x4(uint16_t(vr1.y >> 16))};
                            vv1_lo = dec_q8(u1_lo, vs1);
                            vv1_hi = dec_q8(u1_hi, vs1);
                        }
                        _Float16 v0a[8], v1a[8], v0b[8], v1b[8];
                        __builtin_memcpy(v0a, &vv0_lo, 16);
                        __builtin_memcpy(v1a, &vv1_lo, 16);
                        __builtin_memcpy(v0b, &vv0_hi, 16);
                        __builtin_memcpy(v1b, &vv1_hi, 16);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int d0 = v4_c * 16 + j;
                            const int vc0 = (((r_loc >> 3) ^ ((d0 >> 2) & 1)) * 8) + (r_loc & 7);
                            const Half2 p0{v0a[j], v1a[j]};
                            __builtin_memcpy(&smem.Vs_T[v_slot][d0][vc0], &p0, 4);
                            const int d1 = d0 + 8;
                            const int vc1 = (((r_loc >> 3) ^ ((d1 >> 2) & 1)) * 8) + (r_loc & 7);
                            const Half2 p1{v0b[j], v1b[j]};
                            __builtin_memcpy(&smem.Vs_T[v_slot][d1][vc1], &p1, 4);
                        }
                    };
                    if constexpr (LoadThreads == 64) {
                        const int r_loc = (tid >> 3) * 2;
                        const int v4_c = tid & 7;
                        const int v4_g = v4_c >> 1;
                        uint2 va0, va1, vb0, vb1; __half sa0, sa1, sb0, sb1;
                        load_v_q4(r_loc,      v4_c, v4_g, va0, va1, sa0, sa1);
                        load_v_q4(16 + r_loc, v4_c, v4_g, vb0, vb1, sb0, sb1);
                        store_v_q4(0, r_loc, r_loc,      v4_c, va0, va1, sa0, sa1);
                        store_v_q4(1, r_loc, 16 + r_loc, v4_c, vb0, vb1, sb0, sb1);
                    } else {
                        const int v_slot = tid >> 6;
                        const int lt = tid & 63;
                        const int r_loc = (lt >> 3) * 2;
                        const int v4_c = lt & 7;
                        const int v4_g = v4_c >> 1;
                        uint2 v0, v1; __half s0, s1;
                        load_v_q4(v_slot * 16 + r_loc, v4_c, v4_g, v0, v1, s0, s1);
                        store_v_q4(v_slot, r_loc, v_slot * 16 + r_loc, v4_c, v0, v1, s0, s1);
                    }
                }
            } else {
                const int c16 = tid & 7;
                const int kr_base = tid >> 3;
                const int c8 = tid & 15;
                const int r_base = (tid >> 4) * 2;
                constexpr int KStride = LoadThreads >> 3; // 8 (64t) or 16 (128t)
                auto load_k_row = [&](int kr, uint4 & out_v, __half & out_s) {
                    if (kr < tile_cnt) {
                        const char * kp; int in_page;
                        resolve_k(kr, kp, in_page);
                        out_v = inkling_ntload(reinterpret_cast<const uint4 *>(
                            kp + (size_t(in_page) * kv_heads + kv_head) * dim + c16 * 16u));
                        if (c16 == 0) {
                            out_s = reinterpret_cast<const __half *>(kp + q8_sc_off)[size_t(kv_head) * p_toks + in_page];
                        }
                    } else {
                        out_v = uint4{0u, 0u, 0u, 0u};
                        out_s = __float2half(0.0f);
                    }
                };
                auto store_k_row = [&](int kr, const uint4 & v, __half sc) {
                    *reinterpret_cast<uint4 *>(&smem.Ks_i8[kr][(c16 ^ (kr & 7)) * 16]) = v;
                    if (c16 == 0) smem.K_sc[kr] = (kr < tile_cnt) ? __half2float(sc) : 0.0f;
                };

                uint4 k0{}, k1{}; __half ks0{}, ks1{};
                load_k_row(kr_base + 0 * KStride, k0, ks0);
                load_k_row(kr_base + 1 * KStride, k1, ks1);
                if constexpr (LoadThreads == 64) {
                    uint4 k2{}, k3{}; __half ks2{}, ks3{};
                    load_k_row(kr_base + 2 * KStride, k2, ks2);
                    load_k_row(kr_base + 3 * KStride, k3, ks3);
                    store_k_row(kr_base + 0 * KStride, k0, ks0);
                    store_k_row(kr_base + 1 * KStride, k1, ks1);
                    store_k_row(kr_base + 2 * KStride, k2, ks2);
                    store_k_row(kr_base + 3 * KStride, k3, ks3);
                } else {
                    store_k_row(kr_base + 0 * KStride, k0, ks0);
                    store_k_row(kr_base + 1 * KStride, k1, ks1);
                }

                // For Local Q8 (40/48 layers), eagerly batch-load ALL 32 V rows into Vs_T[0..1] BEFORE the single lds_sync()!
                // Eliminates 3 extra lds_sync() barriers and 2 extra serialized DRAM round-trips per 32 keys!
                if constexpr (EagerLocalV) {
                    auto load_v_pair_e = [&](int r_abs, uint2 & v0, uint2 & v1, __half & s0, __half & s1) {
                        if (r_abs < tile_cnt) {
                            const char * vp0; int ip0;
                            resolve_v(r_abs, vp0, ip0);
                            v0 = inkling_ntload(reinterpret_cast<const uint2 *>(
                                vp0 + (size_t(ip0) * kv_heads + kv_head) * dim + c8 * 8u));
                            s0 = reinterpret_cast<const __half *>(vp0 + q8_sc_off)[size_t(kv_head) * p_toks + ip0];
                        } else {
                            v0 = uint2{0u, 0u}; s0 = __float2half(0.0f);
                        }
                        if (r_abs + 1 < tile_cnt) {
                            const char * vp1; int ip1;
                            resolve_v(r_abs + 1, vp1, ip1);
                            v1 = inkling_ntload(reinterpret_cast<const uint2 *>(
                                vp1 + (size_t(ip1) * kv_heads + kv_head) * dim + c8 * 8u));
                            s1 = reinterpret_cast<const __half *>(vp1 + q8_sc_off)[size_t(kv_head) * p_toks + ip1];
                        } else {
                            v1 = uint2{0u, 0u}; s1 = __float2half(0.0f);
                        }
                    };
                    auto store_v_pair_e = [&](int v_slot, int r_loc, int r_abs, uint2 v0, uint2 v1, __half s0, __half s1) {
                        const uint4 vv0 = (r_abs < tile_cnt) ? dec_q8(v0, s0) : uint4{0u, 0u, 0u, 0u};
                        const uint4 vv1 = (r_abs + 1 < tile_cnt) ? dec_q8(v1, s1) : uint4{0u, 0u, 0u, 0u};
                        _Float16 v0h[8], v1h[8];
                        __builtin_memcpy(v0h, &vv0, 16);
                        __builtin_memcpy(v1h, &vv1, 16);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int d = c8 * 8 + j;
                            const int vc = (((r_loc >> 3) ^ ((d >> 2) & 1)) * 8) + (r_loc & 7);
                            const Half2 p2{v0h[j], v1h[j]};
                            __builtin_memcpy(&smem.Vs_T[v_slot][d][vc], &p2, 4);
                        }
                    };
                    if constexpr (LoadThreads == 64) {
                        uint2 va0, va1, vb0, vb1; __half sa0, sa1, sb0, sb1;
                        load_v_pair_e(r_base,      va0, va1, sa0, sa1);
                        load_v_pair_e(16 + r_base, vb0, vb1, sb0, sb1);
                        store_v_pair_e(0, r_base, r_base,      va0, va1, sa0, sa1);
                        store_v_pair_e(1, r_base, 16 + r_base, vb0, vb1, sb0, sb1);
                        load_v_pair_e(r_base + 8,      va0, va1, sa0, sa1);
                        load_v_pair_e(16 + r_base + 8, vb0, vb1, sb0, sb1);
                        store_v_pair_e(0, r_base + 8, r_base + 8,      va0, va1, sa0, sa1);
                        store_v_pair_e(1, r_base + 8, 16 + r_base + 8, vb0, vb1, sb0, sb1);
                    } else {
                        uint2 va0, va1, vb0, vb1; __half sa0, sa1, sb0, sb1;
                        load_v_pair_e(r_base,      va0, va1, sa0, sa1);
                        load_v_pair_e(16 + r_base, vb0, vb1, sb0, sb1);
                        store_v_pair_e(0, r_base, r_base,      va0, va1, sa0, sa1);
                        store_v_pair_e(1, r_base, 16 + r_base, vb0, vb1, sb0, sb1);
                    }
                }
            }
        }

        const int b_start = max(0, (base_pos + t_base) - (tile_pos + tile_cnt - 1));
        if (!tile_all_far) {
            const int b_end = min(window, (base_pos + t_base + t_rem - 1) - tile_pos + 1);
            const int b_cnt = max(0, b_end - b_start);
            for (int idx = tid; idx < b_cnt * 16; idx += BlockThreads) {
                const int bi = idx >> 4;
                const int bm = idx & 15;
                smem.Bias_s[bi][bm] = static_cast<_Float16>(bias[(b_start + bi) * rel_width + bm]);
            }
        }
        lds_sync();

        // Process 32 keys as two 16-key WMMA sub-tiles newest->oldest (sub=1 then sub=0)
        #pragma nounroll
        for (int sub = 1; sub >= 0; --sub) {
            const int sub_off = sub * 16;
            if (sub_off >= tile_cnt) continue;

            float dot[8]{};
            if constexpr (IsQ4) {
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    InklingI32Accumulator gacc{};
                    gacc = inkling_wmma_i8(load_i8_swz128(smem.Ks_i8, sub_off + a_lane, (grp * 2 + 0) * 16), q_frag[grp * 2 + 0], gacc);
                    gacc = inkling_wmma_i8(load_i8_swz128(smem.Ks_i8, sub_off + a_lane, (grp * 2 + 1) * 16), q_frag[grp * 2 + 1], gacc);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int k0 = sub_off + 2 * i + half_wave;
                        dot[i] = fmaf(float(gacc[i]), smem.K_sc4[k0][grp], dot[i]);
                    }
                }
            } else {
                InklingI32Accumulator iacc{};
                #pragma unroll
                for (int dm = 0; dm < 8; ++dm) {
                    iacc = inkling_wmma_i8(load_i8_swz128(smem.Ks_i8, sub_off + a_lane, dm * 16), q_frag[dm], iacc);
#if defined(__HIP_DEVICE_COMPILE__)
                    if (dm & 1) __builtin_amdgcn_sched_barrier(0);
#endif
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k0 = sub_off + 2 * i + half_wave;
                    dot[i] = float(iacc[i]) * smem.K_sc[k0];
                }
            }

            float m_half = -INFINITY;
            if (tile_all_far && (sub_off + 16 <= tile_cnt)) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sc = fmaf(dot[i], qsc, far_mask_log2);
                    dot[i] = active_q ? sc : -INFINITY;
                    m_half = fmaxf(m_half, dot[i]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k0 = sub_off + 2 * i + half_wave;
                    const int dist = q_pos - (tile_pos + k0);
                    const bool valid = active_q && (k0 < tile_cnt) && ((!Local) || (dist < window));
                    const bool in_win = valid && (dist < window);
                    const int bi = in_win ? (dist - b_start) : 0;
                    const float rd = in_win ? eval_rbias(bi) : 0.0f;
                    const float m0 = in_win
                        ? (__half2float(__float2half_rn(rd - sink_raw)) * log2e)
                        : far_mask_log2;
                    const float sc = fmaf(dot[i], qsc, m0);
                    dot[i] = valid ? sc : -INFINITY;
                    m_half = fmaxf(m_half, dot[i]);
                }
            }
            if constexpr (EagerLocalV) {
                apply_sub16_pv(dot, m_half, sub);
            } else {
                const float m_tile = fmaxf(m_half, __shfl_xor(m_half, 16, 32));
                const float thr = Local ? 32.0f : lazy_thresh;
                const bool wave_need = __any(m_tile > -INFINITY && m_tile > fmaxf(max_score2, near_floor) - thr);
                if (lane == 0 && wave_need) smem.need_v[sub] = 1u;
                lds_sync();
                if (smem.need_v[sub] != 0u) {
                    if (tid < 64) {
                        if constexpr (IsQ4) {
                            const int r_loc = (tid >> 3) * 2;
                            const int r0 = sub_off + r_loc;
                            const int v4_c = tid & 7;
                            const int v4_g = v4_c >> 1;
                            uint2 vr0{0u, 0u}, vr1{0u, 0u};
                            __half vs0 = __float2half(0.0f), vs1 = __float2half(0.0f);
                            if (r0 < tile_cnt) {
                                const char * vp0; int ip0;
                                resolve_v(r0, vp0, ip0);
                                vr0 = inkling_ntload(reinterpret_cast<const uint2 *>(
                                    vp0 + (size_t(ip0) * kv_heads + kv_head) * 64u + size_t(v4_c) * 8u));
                                vs0 = reinterpret_cast<const __half *>(
                                    vp0 + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + ip0) * 4 + v4_g];
                            }
                            if (r0 + 1 < tile_cnt) {
                                const char * vp1; int ip1;
                                resolve_v(r0 + 1, vp1, ip1);
                                vr1 = inkling_ntload(reinterpret_cast<const uint2 *>(
                                    vp1 + (size_t(ip1) * kv_heads + kv_head) * 64u + size_t(v4_c) * 8u));
                                vs1 = reinterpret_cast<const __half *>(
                                    vp1 + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + ip1) * 4 + v4_g];
                            }
                            uint4 vv0_lo{0u, 0u, 0u, 0u}, vv0_hi{0u, 0u, 0u, 0u};
                            uint4 vv1_lo{0u, 0u, 0u, 0u}, vv1_hi{0u, 0u, 0u, 0u};
                            if (r0 < tile_cnt) {
                                const uint2 u0_lo{unpack_q4_u16_to_i8x4(uint16_t(vr0.x)), unpack_q4_u16_to_i8x4(uint16_t(vr0.x >> 16))};
                                const uint2 u0_hi{unpack_q4_u16_to_i8x4(uint16_t(vr0.y)), unpack_q4_u16_to_i8x4(uint16_t(vr0.y >> 16))};
                                vv0_lo = dec_q8(u0_lo, vs0);
                                vv0_hi = dec_q8(u0_hi, vs0);
                            }
                            if (r0 + 1 < tile_cnt) {
                                const uint2 u1_lo{unpack_q4_u16_to_i8x4(uint16_t(vr1.x)), unpack_q4_u16_to_i8x4(uint16_t(vr1.x >> 16))};
                                const uint2 u1_hi{unpack_q4_u16_to_i8x4(uint16_t(vr1.y)), unpack_q4_u16_to_i8x4(uint16_t(vr1.y >> 16))};
                                vv1_lo = dec_q8(u1_lo, vs1);
                                vv1_hi = dec_q8(u1_hi, vs1);
                            }
                            _Float16 v0a[8], v1a[8], v0b[8], v1b[8];
                            __builtin_memcpy(v0a, &vv0_lo, 16);
                            __builtin_memcpy(v1a, &vv1_lo, 16);
                            __builtin_memcpy(v0b, &vv0_hi, 16);
                            __builtin_memcpy(v1b, &vv1_hi, 16);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int d0 = v4_c * 16 + j;
                                const int vc0 = (((r_loc >> 3) ^ ((d0 >> 2) & 1)) * 8) + (r_loc & 7);
                                const Half2 p0{v0a[j], v1a[j]};
                                __builtin_memcpy(&smem.Vs_T[0][d0][vc0], &p0, 4);
                                const int d1 = d0 + 8;
                                const int vc1 = (((r_loc >> 3) ^ ((d1 >> 2) & 1)) * 8) + (r_loc & 7);
                                const Half2 p1{v0b[j], v1b[j]};
                                __builtin_memcpy(&smem.Vs_T[0][d1][vc1], &p1, 4);
                            }
                        } else {
                            const int c8 = tid & 15;
                            const int r_base = (tid >> 4) * 2;
                            auto load_v_pair = [&](int r_abs, uint2 & v0, uint2 & v1, __half & s0, __half & s1) {
                                if (r_abs < tile_cnt) {
                                    const char * vp0; int ip0;
                                    resolve_v(r_abs, vp0, ip0);
                                    v0 = *reinterpret_cast<const uint2 *>(
                                        vp0 + (size_t(ip0) * kv_heads + kv_head) * dim + c8 * 8u);
                                    s0 = reinterpret_cast<const __half *>(vp0 + q8_sc_off)[size_t(kv_head) * p_toks + ip0];
                                } else {
                                    v0 = uint2{0u, 0u}; s0 = __float2half(0.0f);
                                }
                                if (r_abs + 1 < tile_cnt) {
                                    const char * vp1; int ip1;
                                    resolve_v(r_abs + 1, vp1, ip1);
                                    v1 = *reinterpret_cast<const uint2 *>(
                                        vp1 + (size_t(ip1) * kv_heads + kv_head) * dim + c8 * 8u);
                                    s1 = reinterpret_cast<const __half *>(vp1 + q8_sc_off)[size_t(kv_head) * p_toks + ip1];
                                } else {
                                    v1 = uint2{0u, 0u}; s1 = __float2half(0.0f);
                                }
                            };
                            auto store_v_pair = [&](int r_loc, int r_abs, uint2 v0, uint2 v1, __half s0, __half s1) {
                                const uint4 vv0 = (r_abs < tile_cnt) ? dec_q8(v0, s0) : uint4{0u, 0u, 0u, 0u};
                                const uint4 vv1 = (r_abs + 1 < tile_cnt) ? dec_q8(v1, s1) : uint4{0u, 0u, 0u, 0u};
                                _Float16 v0h[8], v1h[8];
                                __builtin_memcpy(v0h, &vv0, 16);
                                __builtin_memcpy(v1h, &vv1, 16);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const int d = c8 * 8 + j;
                                    const int vc = (((r_loc >> 3) ^ ((d >> 2) & 1)) * 8) + (r_loc & 7);
                                    const Half2 p2{v0h[j], v1h[j]};
                                    __builtin_memcpy(&smem.Vs_T[0][d][vc], &p2, 4);
                                }
                            };
                            uint2 v00, v01, v10, v11; __half s00, s01, s10, s11;
                            load_v_pair(sub_off + r_base, v00, v01, s00, s01);
                            load_v_pair(sub_off + r_base + 8, v10, v11, s10, s11);
                            store_v_pair(r_base, sub_off + r_base, v00, v01, s00, s01);
                            store_v_pair(r_base + 8, sub_off + r_base + 8, v10, v11, s10, s11);
                        }
                    }
                    lds_sync();
                    apply_sub16_pv(dot, m_half, 0);
                }
            }
        }
        lds_sync();
    }
    }

    {
        int tid_ep = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid_ep));
#endif
        const int wid_ep = tid_ep >> 5;
        const int al_ep = tid_ep & 15;
        const int hw_ep = (tid_ep >> 4) & 1;
        const int qrow_ep = wid_ep * 16 + al_ep;
        const int g_ep = (MaxB > 16) ? (wid_ep >> 1) : ((MaxB > 8) ? wid_ep : (qrow_ep >> 3));
        const int tloc_ep = (MaxB > 16) ? (((wid_ep & 1) << 4) + al_ep) : ((MaxB > 8) ? al_ep : (qrow_ep & 7));
        if ((g_ep < 3) && (tloc_ep < t_rem)) {
            const int head_ep = kv_head * 3 + g_ep;
            const int tsafe_ep = t_base + tloc_ep;
            float * dst = va->attn_partial + (size_t(tsafe_ep * q_heads + head_ep) * n_splits + split_id) * partial_width;
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst[dm * 16 + 2 * i + hw_ep] = O[dm][i];
                }
            }
            if (hw_ep == 0) {
                dst[dim] = max_score2;
                dst[dim + 1] = norm;
            }
        }
    }
}

__global__ __launch_bounds__(128) void verify_merge_attn_q8(
        WideScratch * __restrict__ ws, VerifyAuxScratch * __restrict__ va, int n_splits) {
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int col = threadIdx.x; // 0..127
    const int sub4 = col >> 5;
    const int lane = col & 31;
    constexpr float log2e = 1.4426950408889634f;

    const float * base = va->attn_partial + size_t(t * q_heads + head) * n_splits * partial_width;
    float f_max = 0.0f; // implicit sink logit at 0.0
    for (int s = 0; s < n_splits; ++s) {
        f_max = fmaxf(f_max, base[size_t(s) * partial_width + dim]);
    }
    float f_total = exp2f(-f_max);
    float f_val = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float sm = base[size_t(s) * partial_width + dim];
        if (sm > -INFINITY) {
            const float w = exp2f(sm - f_max);
            f_val = fmaf(base[size_t(s) * partial_width + col], w, f_val);
            f_total = fmaf(base[size_t(s) * partial_width + dim + 1], w, f_total);
        }
    }
    const int offset = head * dim + col;
    const float out_v = f_val / (f_total * (1.0f + exp2f(-ws->gate[t][offset] * log2e)));
    inkling_quantize_wave_q8(out_v, va->q8_in[size_t(t) * (q_width / 32) + head * 4 + sub4], lane);
}

// ---------------------------------------------------------------------------
// 4. Exact UndoVisit Snapshots for begin_draft() / settle_draft() Rollback
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32) void snapshot_verify_kv_undo(
        const WideScratch * __restrict__ ws, Slot slot, UndoVisit * __restrict__ undo_base,
        int il, const VerifyStep * __restrict__ step, int base_pos, int draft_start) {
    if (step) {
        if (step->draft_start < 0) return;
        base_pos = step->position;
        draft_start = step->draft_start;
    }
    const int kv_head = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = base_pos + t;
    UndoVisit * undo = undo_base + size_t(pos - draft_start) * visits + il;
    const int c4 = kv_head * 32 + lane;

    if (pos >= slot.capacity) {
        const int kv_kind = slot.kv_kind;
        const int row_i = (kv_kind != kv_kind_f16) ? wrap_q8_row(pos, slot.capacity) : (pos % slot.capacity);
        if (kv_kind == kv_kind_q8) {
            const char * kp = slot.k_pages[uint32_t(row_i) >> 11];
            const char * vp = slot.v_pages[uint32_t(row_i) >> 11];
            const int in_page = row_i & 2047;
            const int p_toks = kv_q8_slot_page_tokens(slot.capacity);
            const size_t sc_off = size_t(p_toks) * kv_width;
            reinterpret_cast<uint32_t *>(undo->key)[c4] =
                reinterpret_cast<const uint32_t *>(kp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
            reinterpret_cast<uint32_t *>(undo->value)[c4] =
                reinterpret_cast<const uint32_t *>(vp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
            if (lane == 0) {
                undo->key[512 + kv_head] = reinterpret_cast<const __half *>(kp + sc_off)[size_t(kv_head) * p_toks + in_page];
                undo->value[512 + kv_head] = reinterpret_cast<const __half *>(vp + sc_off)[size_t(kv_head) * p_toks + in_page];
            }
        } else if (kv_kind == kv_kind_q4) {
            const char * kp = slot.k_pages[uint32_t(row_i) >> 11];
            const char * vp = slot.v_pages[uint32_t(row_i) >> 11];
            const int in_page = row_i & 2047;
            reinterpret_cast<uint16_t *>(undo->key)[c4] =
                reinterpret_cast<const uint16_t *>(kp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
            reinterpret_cast<uint16_t *>(undo->value)[c4] =
                reinterpret_cast<const uint16_t *>(vp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
            if ((lane & 7) == 0) {
                const size_t sc_idx = (size_t(kv_head) * 2048 + in_page) * 4 + (lane >> 3);
                undo->key[256 + kv_head * 4 + (lane >> 3)] = reinterpret_cast<const __half *>(kp + kv_q4_sc_offset)[sc_idx];
                undo->value[256 + kv_head * 4 + (lane >> 3)] = reinterpret_cast<const __half *>(vp + kv_q4_sc_offset)[sc_idx];
            }
        } else {
            const size_t idx4 = size_t(row_i) * (kv_width / 4) + c4;
            __builtin_memcpy(undo->key + c4 * 4, reinterpret_cast<const uint2 *>(slot.k) + idx4, 8);
            __builtin_memcpy(undo->value + c4 * 4, reinterpret_cast<const uint2 *>(slot.v) + idx4, 8);
        }
    }

    if (pos >= 3) {
        if (t < 3) {
            const size_t hrow = size_t(pos % 3) * (kv_width / 4) + c4;
            reinterpret_cast<float4 *>(undo->k_conv)[c4] = reinterpret_cast<const float4 *>(slot.history)[hrow];
            reinterpret_cast<float4 *>(undo->v_conv)[c4] = reinterpret_cast<const float4 *>(slot.history + 3 * kv_width)[hrow];
        } else {
            reinterpret_cast<float4 *>(undo->k_conv)[c4] = reinterpret_cast<const float4 *>(ws->k[t - 3])[c4];
            reinterpret_cast<float4 *>(undo->v_conv)[c4] = reinterpret_cast<const float4 *>(ws->v[t - 3])[c4];
        }
    }
}

template<bool IsFfn>
__global__ __launch_bounds__(128) void snapshot_verify_post_conv_undo(
        const WideScratch * __restrict__ ws, const float * __restrict__ hist,
        UndoVisit * __restrict__ undo_base, int il, const VerifyStep * __restrict__ step,
        int base_pos, int draft_start) {
    if (step) {
        if (step->draft_start < 0) return;
        base_pos = step->position;
        draft_start = step->draft_start;
    }
    const int i = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    const int pos = base_pos + t;
    if (pos < 3 || i >= width) return;
    UndoVisit * undo = undo_base + size_t(pos - draft_start) * visits + il;
    float * dst = IsFfn ? undo->ffn_conv : undo->attn_conv;
    if (t < 3) {
        dst[i] = hist[size_t(pos % 3) * width + i];
    } else {
        dst[i] = IsFfn ? ws->outputs[t - 3][i] : ws->attn_out[t - 3][i];
    }
}

// ---------------------------------------------------------------------------
// 5. Fast On-GPU B<=8 Router + LDS Grouping + Grouped Small-M MoE
// ---------------------------------------------------------------------------
template<bool RouterF16>
__global__ __launch_bounds__(288) void verify_router_gemm(
        const void * __restrict__ router, const float * __restrict__ input,
        VerifyAuxScratch * __restrict__ va, int count) {
    // 128 x ceil(count/16) blocks x 288 threads (9 waves x 8 dims = 2304 exact, single weight load for B<=16, 0 spills!)
    const int exp = blockIdx.x;
    const int t0 = int(blockIdx.y) * 16;
    const int tc = min(16, count - t0);
    if (tc <= 0) return;
    const int tid = threadIdx.x;       // 0..287
    const int wave_id = tid >> 5;      // 0..8
    const int lane = tid & 31;         // 0..31
    __shared__ float s_part[16][9];

    float4 w0, w1;
    if constexpr (RouterF16) {
        const uint4 ru = reinterpret_cast<const uint4 *>(
            static_cast<const _Float16 *>(router) + size_t(exp) * width)[tid];
        struct { __half2 a, b, c, d; } rh;
        __builtin_memcpy(&rh, &ru, 16);
        const float2 f0 = __half22float2(rh.a), f1 = __half22float2(rh.b);
        const float2 f2 = __half22float2(rh.c), f3 = __half22float2(rh.d);
        w0 = {f0.x, f0.y, f1.x, f1.y};
        w1 = {f2.x, f2.y, f3.x, f3.y};
    } else {
        const float4 * rw4 = reinterpret_cast<const float4 *>(
            static_cast<const float *>(router) + size_t(exp) * width);
        w0 = rw4[tid * 2 + 0];
        w1 = rw4[tid * 2 + 1];
    }
    for (int t = 0; t < tc; ++t) {
        const float4 * xp = reinterpret_cast<const float4 *>(input + size_t(t0 + t) * width);
        const float4 x0 = xp[tid * 2 + 0];
        const float4 x1 = xp[tid * 2 + 1];
        float s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w,
                  fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, w1.w * x1.w)))))));
        s = wave_sum_dpp32(s);
        if (lane == 0) s_part[t][wave_id] = s;
    }
    lds_sync();
    if (wave_id == 0 && lane < tc) {
        const float s0 = (s_part[lane][0] + s_part[lane][1]) + (s_part[lane][2] + s_part[lane][3]);
        const float s1 = (s_part[lane][4] + s_part[lane][5]) + (s_part[lane][6] + s_part[lane][7]);
        va->router_logits[t0 + lane][exp] = (s0 + s1) + s_part[lane][8];
    }
}

__global__ __launch_bounds__(512) void verify_route_and_group(
        VerifyAuxScratch * __restrict__ va, const float * __restrict__ bias, int count) {
    // 16 waves (1 tok/wave for B<=16, 2 for B<=32) + single-pass 4-bin descending compaction!
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ int32_t s_exp_cnt[128];
    __shared__ int32_t s_exp_jobs[128][verify_max_b];
    __shared__ uint32_t s_bin_cnt[4];
    __shared__ uint32_t s_bin_off[4];

    if (threadIdx.x < 128) s_exp_cnt[threadIdx.x] = 0;
    if (threadIdx.x < 4) s_bin_cnt[threadIdx.x] = 0;
    lds_sync();

    for (int t = wave_id; t < count; t += 16) {
        const float * lg = va->router_logits[t];
        float p0 = 1.0f / (1.0f + expf(-lg[lane]));
        float p1 = 1.0f / (1.0f + expf(-lg[lane + 32]));
        float p2 = 1.0f / (1.0f + expf(-lg[lane + 64]));
        float p3 = 1.0f / (1.0f + expf(-lg[lane + 96]));
        float sc0 = p0 + bias[lane];
        float sc1 = p1 + bias[lane + 32];
        float sc2 = p2 + bias[lane + 64];
        float sc3 = p3 + bias[lane + 96];

        float sel_p[8];
        int32_t sel_e[8];
        float total = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float bv = sc0, bp = p0; int be = lane;
            if (sc1 > bv) { bv = sc1; bp = p1; be = lane + 32; }
            if (sc2 > bv) { bv = sc2; bp = p2; be = lane + 64; }
            if (sc3 > bv) { bv = sc3; bp = p3; be = lane + 96; }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_xor(bv, d, 32);
                const float op = __shfl_xor(bp, d, 32);
                const int oe = __shfl_xor(be, d, 32);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; bp = op; be = oe; }
            }
            sel_e[r] = be;
            sel_p[r] = bp;
            total += bp;
            if (be == lane) sc0 = -INFINITY;
            else if (be == lane + 32) sc1 = -INFINITY;
            else if (be == lane + 64) sc2 = -INFINITY;
            else if (be == lane + 96) sc3 = -INFINITY;
        }
        if (lane == 0) {
            const float inv = 8.0f / (total + 1e-20f);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int job = t * 8 + r;
                const int e = sel_e[r];
                va->route_weights[job] = sel_p[r] * inv;
                const int slot = atomicAdd(&s_exp_cnt[e], 1);
                s_exp_jobs[e][slot] = job;
            }
        }
    }
    lds_sync();

    int my_bin = -1;
    uint32_t my_slot = 0u;
    int my_cnt = 0;
    if (threadIdx.x < 128) {
        my_cnt = s_exp_cnt[threadIdx.x];
        if (my_cnt > 0) {
            my_bin = (my_cnt >= 5) ? 0 : ((my_cnt >= 3) ? 1 : ((my_cnt == 2) ? 2 : 3));
            my_slot = atomicAdd(&s_bin_cnt[my_bin], 1u);
        }
    }
    lds_sync();
    if (threadIdx.x == 0) {
        const uint32_t c0 = s_bin_cnt[0], c1 = s_bin_cnt[1], c2 = s_bin_cnt[2], c3 = s_bin_cnt[3];
        s_bin_off[0] = 0u;
        s_bin_off[1] = c0;
        s_bin_off[2] = c0 + c1;
        s_bin_off[3] = c0 + c1 + c2;
        va->num_groups = c0 + c1 + c2 + c3;
    }
    lds_sync();
    if (my_bin >= 0) {
        const int e = threadIdx.x;
        const uint32_t gi = s_bin_off[my_bin] + my_slot;
        va->groups[gi].expert = e;
        va->groups[gi].count = my_cnt;
        for (int j = 0; j < my_cnt; ++j) va->groups[gi].jobs[j] = s_exp_jobs[e][j];
    }
}

// Single-launch Q8 Router GEMM + Last-Block-Arrive Top-8 + 4-Bin Grouping!
// Specialized by MaxB (16 -> 4.6 KB LDS & 320t = 0 idle waves, 6 blk/WGP; 64 -> 16.9 KB LDS & 512t, 6 blk/WGP):
//   - 2 experts/block (waves 0..4 = exp0, waves 5..9 = exp1) -> ZERO tail wave on 84 CUs, 2x fewer atomics!
//   - Unrolled-by-2 token loop overlaps va->q8_in loads with sudot4!
//   - Last block runs Top-8 across all waves (10 waves for B<=16, 16 waves for B<=64)!
template<int MaxB = verify_max_b, int BlockThreads = 512>
__global__ __launch_bounds__(BlockThreads) void verify_router_q8_fused(
        const int8_t * __restrict__ router_q8_q, const __half * __restrict__ router_q8_sc,
        const float * __restrict__ bias, VerifyAuxScratch * __restrict__ va, int count) {
    const int exp0 = blockIdx.x * 2;   // 0, 2, ..., 126
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;         // 0..31
    constexpr int k_blocks = width / 32; // 72
    constexpr int n_waves = BlockThreads >> 5;
    constexpr float log2e = 1.4426950408889634f;

    union RouterFusedSmem {
        float part[2][MaxB][5];
        struct {
            int32_t exp_cnt[128];
            uint16_t exp_jobs[128][MaxB];
            uint32_t bin_cnt[4];
            uint32_t bin_off[4];
        } grp;
    };
    __shared__ RouterFusedSmem smem;

    const int local_e = (wave_id < 5) ? 0 : ((wave_id < 10) ? 1 : -1);
    const int local_w = (local_e == 0) ? wave_id : (wave_id - 5);
    const int local_t = local_w * 32 + lane;
    const bool gemm_act = (local_e >= 0) && (local_t < 144);

    uint4 wq{0u, 0u, 0u, 0u};
    float wsc = 0.0f;
    const int kb = local_t >> 1; // 0..71 when gemm_act
    const int hq = local_t & 1;  // 0..1
    if (gemm_act) {
        const int my_exp = exp0 + local_e;
        wq = reinterpret_cast<const uint4 *>(router_q8_q + size_t(my_exp) * width)[local_t];
        wsc = __half2float(router_q8_sc[size_t(my_exp) * k_blocks + kb]);
    }
    if (local_e >= 0) {
        int t = 0;
        for (; t + 1 < count; t += 2) {
            float v0 = 0.0f, v1 = 0.0f;
            if (gemm_act) {
                const InklingQ8Act & a0 = va->q8_in[size_t(t) * k_blocks + kb];
                const InklingQ8Act & a1 = va->q8_in[size_t(t + 1) * k_blocks + kb];
                const uint4 x0 = *reinterpret_cast<const uint4 *>(&a0.q[hq * 4]);
                const uint4 x1 = *reinterpret_cast<const uint4 *>(&a1.q[hq * 4]);
                const float s0 = a0.scale;
                const float s1 = a1.scale;
                int32_t d0 = inkling_sudot4(wq.x, x0.x, 0);
                d0 = inkling_sudot4(wq.y, x0.y, d0);
                d0 = inkling_sudot4(wq.z, x0.z, d0);
                d0 = inkling_sudot4(wq.w, x0.w, d0);
                int32_t d1 = inkling_sudot4(wq.x, x1.x, 0);
                d1 = inkling_sudot4(wq.y, x1.y, d1);
                d1 = inkling_sudot4(wq.z, x1.z, d1);
                d1 = inkling_sudot4(wq.w, x1.w, d1);
                v0 = float(d0) * (wsc * s0);
                v1 = float(d1) * (wsc * s1);
            }
            v0 = wave_sum_dpp32(v0);
            v1 = wave_sum_dpp32(v1);
            if (lane == 0) {
                smem.part[local_e][t][local_w] = v0;
                smem.part[local_e][t + 1][local_w] = v1;
            }
        }
        if (t < count) {
            float v0 = 0.0f;
            if (gemm_act) {
                const InklingQ8Act & a0 = va->q8_in[size_t(t) * k_blocks + kb];
                const uint4 x0 = *reinterpret_cast<const uint4 *>(&a0.q[hq * 4]);
                int32_t d0 = inkling_sudot4(wq.x, x0.x, 0);
                d0 = inkling_sudot4(wq.y, x0.y, d0);
                d0 = inkling_sudot4(wq.z, x0.z, d0);
                d0 = inkling_sudot4(wq.w, x0.w, d0);
                v0 = float(d0) * (wsc * a0.scale);
            }
            v0 = wave_sum_dpp32(v0);
            if (lane == 0) smem.part[local_e][t][local_w] = v0;
        }
    }
    lds_sync();
    if (wave_id < 2) {
        for (int t = lane; t < count; t += 32) {
            const float s0 = (smem.part[wave_id][t][0] + smem.part[wave_id][t][1])
                           + (smem.part[wave_id][t][2] + smem.part[wave_id][t][3]);
            va->router_logits[t][exp0 + wave_id] = s0 + smem.part[wave_id][t][4];
        }
    }

    if (!inkling_last_block_arrive(&va->router_done, 64u)) return;

    if (tid < 128) smem.grp.exp_cnt[tid] = 0;
    if (tid < 4) smem.grp.bin_cnt[tid] = 0;
    lds_sync();

    for (int t = wave_id; t < count; t += n_waves) {
        const float * lg = va->router_logits[t];
        const float l0 = inkling_gload(lg + lane);
        const float l1 = inkling_gload(lg + lane + 32);
        const float l2 = inkling_gload(lg + lane + 64);
        const float l3 = inkling_gload(lg + lane + 96);
        float p0 = __frcp_rn(1.0f + exp2f(-l0 * log2e));
        float p1 = __frcp_rn(1.0f + exp2f(-l1 * log2e));
        float p2 = __frcp_rn(1.0f + exp2f(-l2 * log2e));
        float p3 = __frcp_rn(1.0f + exp2f(-l3 * log2e));
        float sc0 = p0 + bias[lane];
        float sc1 = p1 + bias[lane + 32];
        float sc2 = p2 + bias[lane + 64];
        float sc3 = p3 + bias[lane + 96];

        float my_p = 0.0f;
        int32_t my_e = 0;
        float total = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float bv = sc0, bp = p0; int be = lane;
            if (sc1 > bv) { bv = sc1; bp = p1; be = lane + 32; }
            if (sc2 > bv) { bv = sc2; bp = p2; be = lane + 64; }
            if (sc3 > bv) { bv = sc3; bp = p3; be = lane + 96; }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_xor(bv, d, 32);
                const float op = __shfl_xor(bp, d, 32);
                const int oe = __shfl_xor(be, d, 32);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; bp = op; be = oe; }
            }
            if (lane == r) { my_e = be; my_p = bp; }
            total += bp;
            if (be == lane) sc0 = -INFINITY;
            else if (be == lane + 32) sc1 = -INFINITY;
            else if (be == lane + 64) sc2 = -INFINITY;
            else if (be == lane + 96) sc3 = -INFINITY;
        }
        if (lane < 8) {
            const int job = t * 8 + lane;
            va->route_weights[job] = my_p * (8.0f / (total + 1e-20f));
            const int slot = atomicAdd(&smem.grp.exp_cnt[my_e], 1);
            smem.grp.exp_jobs[my_e][slot] = static_cast<uint16_t>(job);
        }
    }
    lds_sync();

    int my_bin = -1;
    uint32_t my_slot = 0u;
    int my_cnt = 0;
    if (tid < 128) {
        my_cnt = smem.grp.exp_cnt[tid];
        if (my_cnt > 0) {
            my_bin = (my_cnt >= 5) ? 0 : ((my_cnt >= 3) ? 1 : ((my_cnt == 2) ? 2 : 3));
            my_slot = atomicAdd(&smem.grp.bin_cnt[my_bin], 1u);
        }
    }
    lds_sync();
    if (tid == 0) {
        const uint32_t c0 = smem.grp.bin_cnt[0], c1 = smem.grp.bin_cnt[1];
        const uint32_t c2 = smem.grp.bin_cnt[2], c3 = smem.grp.bin_cnt[3];
        smem.grp.bin_off[0] = 0u;
        smem.grp.bin_off[1] = c0;
        smem.grp.bin_off[2] = c0 + c1;
        smem.grp.bin_off[3] = c0 + c1 + c2;
        va->num_groups = c0 + c1 + c2 + c3;
    }
    lds_sync();
    if (my_bin >= 0) {
        const uint32_t gi = smem.grp.bin_off[my_bin] + my_slot;
        va->groups[gi].expert = tid;
        va->groups[gi].count = my_cnt;
        for (int j = 0; j < my_cnt; ++j) va->groups[gi].jobs[j] = int(smem.grp.exp_jobs[tid][j]);
    }
}

// Single-launch Hybrid MegaNVFP4Tile16 MoE Gate+Up:
//   - cnt in {1, 2, 3, 4}: fast 32-row/wave scalar path (4 VGPRs, zero extra kernel barrier!)
struct VerifyWmmaQ8Raw {
    uint4 v;
    __half sc;
};

template<class TileQuant, bool NonTemporal>
__device__ __forceinline__ auto verify_load_wmma_tile(
        const TileQuant * __restrict__ p, uint32_t v_off, uint32_t s_off) {
    if constexpr (std::is_same_v<TileQuant, Q8Tile16>) {
        const char * base = reinterpret_cast<const char *>(p);
        return VerifyWmmaQ8Raw{
            NonTemporal ? inkling_ntload(reinterpret_cast<const uint4 *>(base + v_off))
                        : inkling_gload(reinterpret_cast<const uint4 *>(base + v_off)),
            NonTemporal ? inkling_ntload(reinterpret_cast<const __half *>(base + s_off))
                        : inkling_gload(reinterpret_cast<const __half *>(base + s_off))
        };
    } else {
        return fused_load_tile_uni<NonTemporal>(p, v_off, s_off);
    }
}

// Single-launch Hybrid MoE Gate+Up for all repacked tile quantizations (NVFP4, IQ4_NL, Q5_K, Q8_0):
//   - cnt in {1, 2, 3, 4}: fast 32-row/wave scalar path (2-deep FIFO, zero extra kernel barrier!)
//   - cnt >= 5 (up to 32): native RDNA3 INT8 WMMA single-DRAM-read path (zero 2x/3x weight re-reads!)
template<class TileQuant, bool NtMoe = false, int NTiles = 1>
__global__ __launch_bounds__(256) void verify_moe_gate_up_hybrid(
        const void * __restrict__ gate_up, const float * __restrict__ gate_up_scale,
        const InklingQ8Act * __restrict__ xq_all, VerifyAuxScratch * __restrict__ va) {
    const uint32_t n_grp = va->num_groups;
    if (blockIdx.y >= n_grp) return;
    const int m_tile32 = blockIdx.x; // 0..35
    const int wave_id = threadIdx.x >> 5;
    const int is_up = wave_id >> 2;
    const int ks = readfirst_dec_i(wave_id & 3);
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const uint32_t sh = half_wave ? 4u : 0u;

    constexpr bool is_nvfp4 = std::is_same_v<TileQuant, MegaNVFP4Tile16>;
    constexpr bool is_iq4   = std::is_same_v<TileQuant, MegaIQ4Tile16>;
    constexpr bool is_q5k   = std::is_same_v<TileQuant, MegaQ5KTile16>;
    constexpr bool is_q8    = std::is_same_v<TileQuant, Q8Tile16>;
    constexpr uint32_t row_stride = is_q8 ? 32u : 16u;
    constexpr uint32_t sc_base    = is_q8 ? 512u : 256u;
    constexpr uint32_t sc_stride  = is_q5k ? 8u : 2u;

    constexpr int k_blocks = width / 32; // 72
    constexpr int up_off = (1152 / 16) * k_blocks;
    const TileQuant * __restrict__ gu_base = static_cast<const TileQuant *>(gate_up);
    const uint32_t sub_bytes = half_wave ? uint32_t(k_blocks * sizeof(TileQuant)) : 0u;
    const uint32_t v_off_sc = sub_bytes + uint32_t(a_lane) * row_stride;
    const uint32_t s_off_sc = sub_bytes + sc_base + uint32_t(a_lane) * sc_stride;
    const uint32_t v_off_w = uint32_t(a_lane) * row_stride + (is_q8 ? uint32_t(half_wave) * 16u : 0u);
    const uint32_t s_off_w = sc_base + uint32_t(a_lane) * sc_stride;

    union GuHybridSmem {
        float sc[4][2][4][32];
        struct {
            float p[2][4][16][17];
            float gu[2][NTiles * 16][32];
        } w;
    };
    __shared__ GuHybridSmem smem;
    __shared__ int32_t s_jobs[verify_max_b];
    __shared__ int32_t s_toks[verify_max_b];

    for (uint32_t gi = blockIdx.y; gi < n_grp; gi += gridDim.y) {
        const VerifyExpertGroup & g = va->groups[gi];
        const int expert = readfirst_dec_i(g.expert);
        const int cnt = readfirst_dec_i(g.count);
        const float gs = (is_nvfp4 && gate_up_scale) ? readfirst_dec_f(gate_up_scale[expert]) : 1.0f;

        if (cnt <= 4) {
            const TileQuant * __restrict__ wp =
                gu_base + (size_t(expert) * (2 * 1152 / 16) + size_t(m_tile32) * 2) * k_blocks
                + (is_up ? up_off : 0) + ks;
            float sum[4]{};
            int j0 = readfirst_dec_i(g.jobs[0]);
            int j1 = (cnt > 1) ? readfirst_dec_i(g.jobs[1]) : 0;
            int j2 = (cnt > 2) ? readfirst_dec_i(g.jobs[2]) : 0;
            int j3 = (cnt > 3) ? readfirst_dec_i(g.jobs[3]) : 0;

            if (cnt == 1) {
                const InklingQ8Act * __restrict__ xp0 = xq_all + size_t(j0 >> 3) * k_blocks + ks;
                auto wA = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                auto wB = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                auto x0_cur = fused_load_act_vgpr(xp0);
                #pragma nounroll
                for (int it = 0; it < 16; ++it) {
                    const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                    wp += 4;
                    xp0 += 4;
                    const auto x0_nxt = fused_load_act_vgpr(xp0);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
                    wA = wB; wB = wC; x0_cur = x0_nxt;
                }
                xp0 += 4;
                const auto x0_last = fused_load_act_vgpr(xp0);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
                sum[0] += fused_eval_tile_vgpr(wB, x0_last);
            } else if (cnt == 2) {
                const InklingQ8Act * __restrict__ xp0 = xq_all + size_t(j0 >> 3) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp1 = xq_all + size_t(j1 >> 3) * k_blocks + ks;
                auto wA = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                auto wB = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                #pragma nounroll
                for (int it = 0; it < 16; ++it) {
                    const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                    wp += 4;
                    const auto x0 = fused_load_act_vgpr(xp0);
                    const auto x1 = fused_load_act_vgpr(xp1);
                    xp0 += 4; xp1 += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    const auto u = verify_unpack_tile(wA);
                    sum[0] += verify_eval_unpacked_vgpr(u, x0);
                    sum[1] += verify_eval_unpacked_vgpr(u, x1);
                    wA = wB; wB = wC;
                }
                {
                    const auto x0 = fused_load_act_vgpr(xp0);
                    const auto x1 = fused_load_act_vgpr(xp1);
                    xp0 += 4; xp1 += 4;
                    const auto u = verify_unpack_tile(wA);
                    sum[0] += verify_eval_unpacked_vgpr(u, x0);
                    sum[1] += verify_eval_unpacked_vgpr(u, x1);
                }
                {
                    const auto x0 = fused_load_act_vgpr(xp0);
                    const auto x1 = fused_load_act_vgpr(xp1);
                    const auto u = verify_unpack_tile(wB);
                    sum[0] += verify_eval_unpacked_vgpr(u, x0);
                    sum[1] += verify_eval_unpacked_vgpr(u, x1);
                }
            } else {
                const InklingQ8Act * __restrict__ xp0 = xq_all + size_t(j0 >> 3) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp1 = xq_all + size_t(j1 >> 3) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp2 = xq_all + size_t(j2 >> 3) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp3 = xq_all + size_t(j3 >> 3) * k_blocks + ks;
                auto wA = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                auto wB = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                #pragma nounroll
                for (int it = 0; it < 16; ++it) {
                    const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                    wp += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    const auto u = verify_unpack_tile(wA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp0));
                    sum[1] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp1));
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[2] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp2));
                    if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp3));
                    xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4;
                    wA = wB; wB = wC;
                }
                {
                    const auto u = verify_unpack_tile(wA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp0));
                    sum[1] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp1));
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[2] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp2));
                    if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp3));
                    xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4;
                }
                {
                    const auto u = verify_unpack_tile(wB);
                    sum[0] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp0));
                    sum[1] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp1));
                    sum[2] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp2));
                    if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp3));
                }
            }

            for (int j = 0; j < cnt; ++j) smem.sc[j][is_up][ks][lane] = sum[j];
            lds_sync();
            if (wave_id < cnt) {
                const float gv = (smem.sc[wave_id][0][0][lane] + smem.sc[wave_id][0][1][lane])
                               + (smem.sc[wave_id][0][2][lane] + smem.sc[wave_id][0][3][lane]);
                const float uv = (smem.sc[wave_id][1][0][lane] + smem.sc[wave_id][1][1][lane])
                               + (smem.sc[wave_id][1][2][lane] + smem.sc[wave_id][1][3][lane]);
                const float act = mega_situ(gv * gs, uv * gs);
                const int job = (wave_id == 0) ? j0 : (wave_id == 1) ? j1 : (wave_id == 2) ? j2 : j3;
                inkling_quantize_wave_q8(act, va->hidden_q8[size_t(job) * 36 + m_tile32], lane);
            }
        } else {
            if (threadIdx.x < cnt) {
                const int jb = g.jobs[threadIdx.x];
                s_jobs[threadIdx.x] = jb;
                s_toks[threadIdx.x] = jb >> 3;
            }
            lds_sync();

            constexpr int TileSpan = NTiles * 16;
            for (int j0 = 0; j0 < cnt; j0 += TileSpan) {
                const int j_cnt = min(TileSpan, cnt - j0);
                for (int sub_w = 0; sub_w < 2; ++sub_w) {
                    const TileQuant * __restrict__ wp =
                        gu_base + (size_t(expert) * (2 * 1152 / 16) + size_t(m_tile32) * 2 + size_t(sub_w)) * k_blocks
                        + (is_up ? up_off : 0) + ks;

                    float acc[NTiles][8]{};
                    auto wA = verify_load_wmma_tile<TileQuant, NtMoe>(wp, v_off_w, s_off_w);
                    wp += 4;
                    auto wB = verify_load_wmma_tile<TileQuant, NtMoe>(wp, v_off_w, s_off_w);
                    wp += 4;
                    #pragma nounroll
                    for (int it = 0; it < 18; ++it) {
                        decltype(wA) wC{};
                        if (it < 16) {
                            wC = verify_load_wmma_tile<TileQuant, NtMoe>(wp, v_off_w, s_off_w);
                            wp += 4;
                        }
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        uint4 u_mine{};
                        if constexpr (is_nvfp4) {
                            u_mine = {
                                mega_nvfp4_lookup_4(wA.v.x >> sh),
                                mega_nvfp4_lookup_4(wA.v.y >> sh),
                                mega_nvfp4_lookup_4(wA.v.z >> sh),
                                mega_nvfp4_lookup_4(wA.v.w >> sh)
                            };
                        } else if constexpr (is_iq4) {
                            u_mine = {
                                mega_iq4_lookup_4(wA.v.x >> sh),
                                mega_iq4_lookup_4(wA.v.y >> sh),
                                mega_iq4_lookup_4(wA.v.z >> sh),
                                mega_iq4_lookup_4(wA.v.w >> sh)
                            };
                        } else if constexpr (is_q5k) {
                            const uint32_t qh_h = half_wave ? (wA.meta.x >> 16) : wA.meta.x;
                            u_mine = {
                                mega_q5k_unpack_4(wA.v.x >> sh, qh_h),
                                mega_q5k_unpack_4(wA.v.y >> sh, qh_h >> 4),
                                mega_q5k_unpack_4(wA.v.z >> sh, qh_h >> 8),
                                mega_q5k_unpack_4(wA.v.w >> sh, qh_h >> 12)
                            };
                        } else {
                            u_mine = wA.v;
                        }
                        InklingI8Fragment b_lo, b_hi;
                        verify_swap_halfwave_i8(u_mine, half_wave, b_lo, b_hi);
                        float d_lo = 0.0f, d_hi = 0.0f;
                        if constexpr (is_nvfp4) {
                            d_lo = mega_ue4m3_to_f32(wA.sc_pair & 0xFFu);
                            d_hi = mega_ue4m3_to_f32(wA.sc_pair >> 8);
                        } else if constexpr (is_q5k) {
                            Half2 dm_v;
                            __builtin_memcpy(&dm_v, &wA.meta.y, 4);
                            d_lo = float(dm_v[0]);
                            d_hi = float(dm_v[1]);
                        } else {
                            d_lo = __half2float(wA.sc);
                        }
                        const int kb = ks + it * 4;

                        #pragma unroll
                        for (int nt = 0; nt < NTiles; ++nt) {
                            if (nt == 1 && j_cnt <= 16) break;
                            const int j_loc = nt * 16 + a_lane;
                            uint4 x_mine{0u, 0u, 0u, 0u};
                            float xs_mine = 0.0f;
                            if (j_loc < j_cnt) {
                                const InklingQ8Act * __restrict__ xp = xq_all + size_t(s_toks[j0 + j_loc]) * k_blocks + kb;
                                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                                xs_mine = xp->scale;
                            }
                            InklingI8Fragment a_lo, a_hi;
                            verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
                            if constexpr (is_nvfp4) {
                                InklingI32Accumulator ilo{}, ihi{};
                                ilo = inkling_wmma_i8(a_lo, b_lo, ilo);
                                ihi = inkling_wmma_i8(a_hi, b_hi, ihi);
                                if (j_cnt <= 8) {
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), d_lo, float(ihi[i]) * d_hi);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), d_lo, float(ihi[i]) * d_hi);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                }
                            } else if constexpr (is_q5k) {
                                int32_t sx_h = inkling_sudot4(0x01010101u, x_mine.x, 0);
                                sx_h = inkling_sudot4(0x01010101u, x_mine.y, sx_h);
                                sx_h = inkling_sudot4(0x01010101u, x_mine.z, sx_h);
                                sx_h = inkling_sudot4(0x01010101u, x_mine.w, sx_h);
                                const float sx_tot = float(sx_h + __shfl_xor(sx_h, 16, 32));
                                InklingI32Accumulator ilo{};
                                ilo = inkling_wmma_i8(a_lo, b_lo, ilo);
                                ilo = inkling_wmma_i8(a_hi, b_hi, ilo);
                                if (j_cnt <= 8) {
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float sxt = __shfl(sx_tot, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), d_lo, sxt * d_hi);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float sxt = __shfl(sx_tot, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), d_lo, sxt * d_hi);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                }
                            } else {
                                InklingI32Accumulator ilo{};
                                ilo = inkling_wmma_i8(a_lo, b_lo, ilo);
                                ilo = inkling_wmma_i8(a_hi, b_hi, ilo);
                                if (j_cnt <= 8) {
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        acc[nt][i] = fmaf(float(ilo[i]) * d_lo, sa, acc[nt][i]);
                                    }
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        acc[nt][i] = fmaf(float(ilo[i]) * d_lo, sa, acc[nt][i]);
                                    }
                                }
                            }
                        }
                        wA = wB; wB = wC;
                    }

                    #pragma unroll
                    for (int nt = 0; nt < NTiles; ++nt) {
                        if (nt == 1 && j_cnt <= 16) break;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            smem.w.p[is_up][ks][2 * i + half_wave][a_lane] = acc[nt][i];
                        }
                        lds_sync();
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int tl = ks * 2 + half_wave + p * 8;
                            const int j_loc = nt * 16 + tl;
                            if (j_loc < j_cnt) {
                                smem.w.gu[is_up][j_loc][sub_w * 16 + a_lane] =
                                    (smem.w.p[is_up][0][tl][a_lane] + smem.w.p[is_up][1][tl][a_lane])
                                  + (smem.w.p[is_up][2][tl][a_lane] + smem.w.p[is_up][3][tl][a_lane]);
                            }
                        }
                        lds_sync();
                    }
                }

                for (int j = wave_id; j < j_cnt; j += 8) {
                    const float gv = smem.w.gu[0][j][lane];
                    const float uv = smem.w.gu[1][j][lane];
                    const float act = mega_situ(gv * gs, uv * gs);
                    inkling_quantize_wave_q8(act, va->hidden_q8[size_t(s_jobs[j0 + j]) * 36 + m_tile32], lane);
                }
                if (j0 + TileSpan < cnt) lds_sync();
            }
        }
        if (gi + gridDim.y < n_grp) lds_sync();
    }
}

// Single-launch Hybrid MoE Down for all repacked tile quantizations (NVFP4, IQ4_NL, Q5_K, Q8_0):
//   - cnt in {1, 2, 3, 4}: fast 32-row/wave scalar path (low-VGPR 1-deep FIFO, max occupancy!)
//   - cnt >= 5 (up to 32): native RDNA3 INT8 WMMA single-DRAM-read path (zero 2x/3x weight re-reads!)
template<class TileQuant, bool NtMoe = false, int NTiles = 1>
__global__ __launch_bounds__(128) void verify_moe_down_hybrid(
        const void * __restrict__ down, const float * __restrict__ down_scale,
        VerifyAuxScratch * __restrict__ va) {
    const uint32_t n_grp = va->num_groups;
    if (blockIdx.y >= n_grp) return;
    const int m_tile32 = blockIdx.x; // 0..71
    const int ks = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const uint32_t sh = half_wave ? 4u : 0u;
    const int row_sc = m_tile32 * 32 + lane;

    constexpr bool is_nvfp4 = std::is_same_v<TileQuant, MegaNVFP4Tile16>;
    constexpr bool is_iq4   = std::is_same_v<TileQuant, MegaIQ4Tile16>;
    constexpr bool is_q5k   = std::is_same_v<TileQuant, MegaQ5KTile16>;
    constexpr bool is_q8    = std::is_same_v<TileQuant, Q8Tile16>;
    constexpr uint32_t row_stride = is_q8 ? 32u : 16u;
    constexpr uint32_t sc_base    = is_q8 ? 512u : 256u;
    constexpr uint32_t sc_stride  = is_q5k ? 8u : 2u;

    constexpr int k_blocks = 1152 / 32; // 36
    const TileQuant * __restrict__ dn_base = static_cast<const TileQuant *>(down);
    const uint32_t sub_bytes = half_wave ? uint32_t(k_blocks * sizeof(TileQuant)) : 0u;
    const uint32_t v_off_sc = sub_bytes + uint32_t(a_lane) * row_stride;
    const uint32_t s_off_sc = sub_bytes + sc_base + uint32_t(a_lane) * sc_stride;
    const uint32_t v_off_w = uint32_t(a_lane) * row_stride + (is_q8 ? uint32_t(half_wave) * 16u : 0u);
    const uint32_t s_off_w = sc_base + uint32_t(a_lane) * sc_stride;

    union DnHybridSmem {
        float sc[4][4][32];
        float w[4][16][17];
    };
    __shared__ DnHybridSmem smem;
    __shared__ int32_t s_jobs[verify_max_b];

    for (uint32_t gi = blockIdx.y; gi < n_grp; gi += gridDim.y) {
        const VerifyExpertGroup & g = va->groups[gi];
        const int expert = readfirst_dec_i(g.expert);
        const int cnt = readfirst_dec_i(g.count);
        const float ds = (is_nvfp4 && down_scale) ? readfirst_dec_f(down_scale[expert]) : 1.0f;

        if (cnt <= 4) {
            const TileQuant * __restrict__ wp =
                dn_base + (size_t(expert) * (width / 16) + size_t(m_tile32) * 2) * k_blocks + ks;
            float sum[4]{};
            int j0 = readfirst_dec_i(g.jobs[0]);
            int j1 = (cnt > 1) ? readfirst_dec_i(g.jobs[1]) : 0;
            int j2 = (cnt > 2) ? readfirst_dec_i(g.jobs[2]) : 0;
            int j3 = (cnt > 3) ? readfirst_dec_i(g.jobs[3]) : 0;

            if (cnt == 1) {
                const InklingQ8Act * __restrict__ xp0 = va->hidden_q8 + size_t(j0) * k_blocks + ks;
                auto wA = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                auto x0_cur = fused_load_act_vgpr(xp0);
                #pragma nounroll
                for (int it = 0; it < 8; ++it) {
                    const auto wB = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                    wp += 4; xp0 += 4;
                    const auto x0_nxt = fused_load_act_vgpr(xp0);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
                    wA = wB; x0_cur = x0_nxt;
                }
                sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
            } else if (cnt == 2) {
                const InklingQ8Act * __restrict__ xp0 = va->hidden_q8 + size_t(j0) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp1 = va->hidden_q8 + size_t(j1) * k_blocks + ks;
                auto wA = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                #pragma nounroll
                for (int it = 0; it < 8; ++it) {
                    const auto wB = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                    wp += 4;
                    const auto x0 = fused_load_act_vgpr(xp0);
                    const auto x1 = fused_load_act_vgpr(xp1);
                    xp0 += 4; xp1 += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    const auto u = verify_unpack_tile(wA);
                    sum[0] += verify_eval_unpacked_vgpr(u, x0);
                    sum[1] += verify_eval_unpacked_vgpr(u, x1);
                    wA = wB;
                }
                {
                    const auto x0 = fused_load_act_vgpr(xp0);
                    const auto x1 = fused_load_act_vgpr(xp1);
                    const auto u = verify_unpack_tile(wA);
                    sum[0] += verify_eval_unpacked_vgpr(u, x0);
                    sum[1] += verify_eval_unpacked_vgpr(u, x1);
                }
            } else {
                const InklingQ8Act * __restrict__ xp0 = va->hidden_q8 + size_t(j0) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp1 = va->hidden_q8 + size_t(j1) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp2 = va->hidden_q8 + size_t(j2) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp3 = va->hidden_q8 + size_t(j3) * k_blocks + ks;
                auto wA = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                wp += 4;
                #pragma nounroll
                for (int it = 0; it < 8; ++it) {
                    const auto wB = fused_load_tile_uni<NtMoe>(wp, v_off_sc, s_off_sc);
                    wp += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    const auto u = verify_unpack_tile(wA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp0));
                    sum[1] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp1));
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[2] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp2));
                    if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp3));
                    xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4;
                    wA = wB;
                }
                {
                    const auto u = verify_unpack_tile(wA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp0));
                    sum[1] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp1));
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[2] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp2));
                    if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp3));
                }
            }

            for (int j = 0; j < cnt; ++j) smem.sc[j][ks][lane] = sum[j];
            lds_sync();
            if (ks < cnt) {
                const float total = (smem.sc[ks][0][lane] + smem.sc[ks][1][lane])
                                  + (smem.sc[ks][2][lane] + smem.sc[ks][3][lane]);
                const int job = (ks == 0) ? j0 : (ks == 1) ? j1 : (ks == 2) ? j2 : j3;
                va->moe_contrib[size_t(job) * width + row_sc] = total * (va->route_weights[job] * ds);
            }
        } else {
            if (int(threadIdx.x) < cnt) s_jobs[threadIdx.x] = g.jobs[threadIdx.x];
            lds_sync();

            constexpr int TileSpan = NTiles * 16;
            for (int j0 = 0; j0 < cnt; j0 += TileSpan) {
                const int j_cnt = min(TileSpan, cnt - j0);
                for (int sub_w = 0; sub_w < 2; ++sub_w) {
                    const int m_tile16 = m_tile32 * 2 + sub_w;
                    const int row_w = m_tile16 * 16 + a_lane;
                    const TileQuant * __restrict__ wp =
                        dn_base + (size_t(expert) * (width / 16) + size_t(m_tile16)) * k_blocks + ks;

                    float acc[NTiles][8]{};
                    auto wA = verify_load_wmma_tile<TileQuant, NtMoe>(wp, v_off_w, s_off_w);
                    wp += 4;
                    #pragma nounroll
                    for (int it = 0; it < 9; ++it) {
                        decltype(wA) wB{};
                        if (it < 8) {
                            wB = verify_load_wmma_tile<TileQuant, NtMoe>(wp, v_off_w, s_off_w);
                            wp += 4;
                        }
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        uint4 u_mine{};
                        if constexpr (is_nvfp4) {
                            u_mine = {
                                mega_nvfp4_lookup_4(wA.v.x >> sh),
                                mega_nvfp4_lookup_4(wA.v.y >> sh),
                                mega_nvfp4_lookup_4(wA.v.z >> sh),
                                mega_nvfp4_lookup_4(wA.v.w >> sh)
                            };
                        } else if constexpr (is_iq4) {
                            u_mine = {
                                mega_iq4_lookup_4(wA.v.x >> sh),
                                mega_iq4_lookup_4(wA.v.y >> sh),
                                mega_iq4_lookup_4(wA.v.z >> sh),
                                mega_iq4_lookup_4(wA.v.w >> sh)
                            };
                        } else if constexpr (is_q5k) {
                            const uint32_t qh_h = half_wave ? (wA.meta.x >> 16) : wA.meta.x;
                            u_mine = {
                                mega_q5k_unpack_4(wA.v.x >> sh, qh_h),
                                mega_q5k_unpack_4(wA.v.y >> sh, qh_h >> 4),
                                mega_q5k_unpack_4(wA.v.z >> sh, qh_h >> 8),
                                mega_q5k_unpack_4(wA.v.w >> sh, qh_h >> 12)
                            };
                        } else {
                            u_mine = wA.v;
                        }
                        InklingI8Fragment b_lo, b_hi;
                        verify_swap_halfwave_i8(u_mine, half_wave, b_lo, b_hi);
                        float d_lo = 0.0f, d_hi = 0.0f;
                        if constexpr (is_q5k) {
                            Half2 dm_v;
                            __builtin_memcpy(&dm_v, &wA.meta.y, 4);
                            d_lo = float(dm_v[0]);
                            d_hi = float(dm_v[1]);
                        } else if constexpr (!is_nvfp4) {
                            d_lo = __half2float(wA.sc);
                        }
                        const int kb = ks + it * 4;

                        #pragma unroll
                        for (int nt = 0; nt < NTiles; ++nt) {
                            if (nt == 1 && j_cnt <= 16) break;
                            const int j_loc = nt * 16 + a_lane;
                            uint4 x_mine{0u, 0u, 0u, 0u};
                            float xs_mine = 0.0f;
                            if (j_loc < j_cnt) {
                                const InklingQ8Act * __restrict__ xp = va->hidden_q8 + size_t(s_jobs[j0 + j_loc]) * k_blocks + kb;
                                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                                xs_mine = xp->scale;
                            }
                            InklingI8Fragment a_lo, a_hi;
                            verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
                            if constexpr (is_nvfp4) {
                                InklingI32Accumulator ilo{}, ihi{};
                                ilo = inkling_wmma_i8(a_lo, b_lo, ilo);
                                ihi = inkling_wmma_i8(a_hi, b_hi, ihi);
#if defined(__HIP_DEVICE_COMPILE__)
                                __builtin_amdgcn_sched_barrier(0);
#endif
                                const float dl = mega_ue4m3_to_f32(wA.sc_pair & 0xFFu);
                                const float dh = mega_ue4m3_to_f32(wA.sc_pair >> 8);
                                if (j_cnt <= 8) {
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), dl, float(ihi[i]) * dh);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), dl, float(ihi[i]) * dh);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                }
                            } else if constexpr (is_q5k) {
                                int32_t sx_h = inkling_sudot4(0x01010101u, x_mine.x, 0);
                                sx_h = inkling_sudot4(0x01010101u, x_mine.y, sx_h);
                                sx_h = inkling_sudot4(0x01010101u, x_mine.z, sx_h);
                                sx_h = inkling_sudot4(0x01010101u, x_mine.w, sx_h);
                                const float sx_tot = float(sx_h + __shfl_xor(sx_h, 16, 32));
                                InklingI32Accumulator ilo{};
                                ilo = inkling_wmma_i8(a_lo, b_lo, ilo);
                                ilo = inkling_wmma_i8(a_hi, b_hi, ilo);
                                if (j_cnt <= 8) {
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float sxt = __shfl(sx_tot, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), d_lo, sxt * d_hi);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        const float sxt = __shfl(sx_tot, 2 * i + half_wave, 32);
                                        const float v = fmaf(float(ilo[i]), d_lo, sxt * d_hi);
                                        acc[nt][i] = fmaf(v, sa, acc[nt][i]);
                                    }
                                }
                            } else {
                                InklingI32Accumulator ilo{};
                                ilo = inkling_wmma_i8(a_lo, b_lo, ilo);
                                ilo = inkling_wmma_i8(a_hi, b_hi, ilo);
                                if (j_cnt <= 8) {
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        acc[nt][i] = fmaf(float(ilo[i]) * d_lo, sa, acc[nt][i]);
                                    }
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) {
                                        const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                                        acc[nt][i] = fmaf(float(ilo[i]) * d_lo, sa, acc[nt][i]);
                                    }
                                }
                            }
                        }
                        wA = wB;
                    }

                    #pragma unroll
                    for (int nt = 0; nt < NTiles; ++nt) {
                        if (nt == 1 && j_cnt <= 16) break;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            smem.w[ks][2 * i + half_wave][a_lane] = acc[nt][i];
                        }
                        lds_sync();
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int tl = ks * 2 + half_wave + p * 8;
                            const int j_loc = nt * 16 + tl;
                            if (j_loc < j_cnt) {
                                const float total = (smem.w[0][tl][a_lane] + smem.w[1][tl][a_lane])
                                                  + (smem.w[2][tl][a_lane] + smem.w[3][tl][a_lane]);
                                const int job = s_jobs[j0 + j_loc];
                                va->moe_contrib[size_t(job) * width + row_w] = total * (va->route_weights[job] * ds);
                            }
                        }
                        if ((nt + 1 < NTiles && j_cnt > 16) || sub_w == 0) lds_sync();
                    }
                }
                if (j0 + TileSpan < cnt) lds_sync();
            }
        }
        if (gi + gridDim.y < n_grp) lds_sync();
    }
}

template<class TileQuant, bool NtMoe = false, int MaxB = 8>
__global__ __launch_bounds__(256) void verify_moe_gate_up_q8(
        const void * __restrict__ gate_up, const float * __restrict__ gate_up_scale,
        const InklingQ8Act * __restrict__ xq_all, VerifyAuxScratch * __restrict__ va) {
    const uint32_t n_grp = va->num_groups;
    const int m_tile32 = blockIdx.x; // 0..35 (32 intermediate rows per block!)
    const int wave_id = threadIdx.x >> 5;
    const int is_up = wave_id >> 2;  // 0 = gate, 1 = up
    const int ks = wave_id & 3;      // 0..3
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 4;       // 0..1 (two 16-row tiles = 32 rows)
    const int r = lane & 15;

    constexpr int k_blocks = width / 32; // 72
    constexpr int up_off = (1152 / 16) * k_blocks; // 72 * 72
    constexpr bool is_q8 = std::is_same_v<TileQuant, Q8Tile16>;
    constexpr bool is_q5k = std::is_same_v<TileQuant, MegaQ5KTile16>;
    constexpr uint32_t row_stride = is_q8 ? 32u : 16u;
    constexpr uint32_t sc_base = is_q8 ? 512u : 256u;
    constexpr uint32_t sc_stride = is_q5k ? 8u : 2u;
    const TileQuant * __restrict__ gu_base = static_cast<const TileQuant *>(gate_up);
    const uint32_t sub_bytes = sub ? uint32_t(k_blocks * sizeof(TileQuant)) : 0u;
    const uint32_t v_off = sub_bytes + uint32_t(r) * row_stride;
    const uint32_t s_off = sub_bytes + sc_base + uint32_t(r) * sc_stride;
    __shared__ float partials[MaxB][2][4][32];
    __shared__ int32_t s_jobs[MaxB];

    for (uint32_t gi = blockIdx.y; gi < n_grp; gi += gridDim.y) {
        const VerifyExpertGroup & g = va->groups[gi];
        const int expert = readfirst_dec_i(g.expert);
        const int cnt_all = readfirst_dec_i(g.count);

        for (int j0 = 0; j0 < cnt_all; j0 += MaxB) {
            const int cnt = min(MaxB, cnt_all - j0);
            if (threadIdx.x < cnt) s_jobs[threadIdx.x] = g.jobs[j0 + threadIdx.x];
            lds_sync();

            const TileQuant * __restrict__ wp =
                gu_base + (size_t(expert) * (2 * 1152 / 16) + size_t(m_tile32) * 2) * k_blocks
                + (is_up ? up_off : 0) + ks;

            float sum[MaxB]{};
            if (cnt == 1) {
                const InklingQ8Act * __restrict__ xp0 = xq_all + size_t(readfirst_dec_i(s_jobs[0]) >> 3) * k_blocks + ks;
                if constexpr (MaxB == 4) {
                    auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto x0_cur = fused_load_act_vgpr(xp0);
                    #pragma nounroll
                    for (int it = 0; it < 16; ++it) {
                        const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        wp += 4; xp0 += 4;
                        const auto x0_nxt = fused_load_act_vgpr(xp0);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
                        wA = wB; wB = wC; x0_cur = x0_nxt;
                    }
                    xp0 += 4;
                    const auto x0_last = fused_load_act_vgpr(xp0);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
                    sum[0] += fused_eval_tile_vgpr(wB, x0_last);
                } else {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    auto x0_cur = fused_load_act_vgpr(xp0);
                    #pragma nounroll
                    for (int it = 0; it < 17; ++it) {
                        wp += 4; xp0 += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto x0_nxt = fused_load_act_vgpr(xp0);
                        sum[0] += fused_eval_tile_vgpr(w_cur, x0_cur);
                        w_cur = w_nxt; x0_cur = x0_nxt;
                    }
                    sum[0] += fused_eval_tile_vgpr(w_cur, x0_cur);
                }
            } else if (cnt == 2) {
                const InklingQ8Act * __restrict__ xp0 = xq_all + size_t(readfirst_dec_i(s_jobs[0]) >> 3) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp1 = xq_all + size_t(readfirst_dec_i(s_jobs[1]) >> 3) * k_blocks + ks;
                if constexpr (MaxB == 4) {
                    auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    #pragma nounroll
                    for (int it = 0; it < 16; ++it) {
                        const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        wp += 4;
                        const auto x0 = fused_load_act_vgpr(xp0);
                        const auto x1 = fused_load_act_vgpr(xp1);
                        xp0 += 4; xp1 += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        const auto u = verify_unpack_tile(wA);
                        sum[0] += verify_eval_unpacked_vgpr(u, x0);
                        sum[1] += verify_eval_unpacked_vgpr(u, x1);
                        wA = wB; wB = wC;
                    }
                    const auto x0a = fused_load_act_vgpr(xp0);
                    const auto x1a = fused_load_act_vgpr(xp1);
                    xp0 += 4; xp1 += 4;
                    const auto x0b = fused_load_act_vgpr(xp0);
                    const auto x1b = fused_load_act_vgpr(xp1);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    const auto uA = verify_unpack_tile(wA);
                    sum[0] += verify_eval_unpacked_vgpr(uA, x0a);
                    sum[1] += verify_eval_unpacked_vgpr(uA, x1a);
                    const auto uB = verify_unpack_tile(wB);
                    sum[0] += verify_eval_unpacked_vgpr(uB, x0b);
                    sum[1] += verify_eval_unpacked_vgpr(uB, x1b);
                } else {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    #pragma nounroll
                    for (int it = 0; it < 17; ++it) {
                        wp += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto x0 = fused_load_act_vgpr(xp0);
                        const auto x1 = fused_load_act_vgpr(xp1);
                        xp0 += 4; xp1 += 4;
                        const auto u = verify_unpack_tile(w_cur);
                        sum[0] += verify_eval_unpacked_vgpr(u, x0);
                        sum[1] += verify_eval_unpacked_vgpr(u, x1);
                        w_cur = w_nxt;
                    }
                    const auto x0_last = fused_load_act_vgpr(xp0);
                    const auto x1_last = fused_load_act_vgpr(xp1);
                    const auto u_last = verify_unpack_tile(w_cur);
                    sum[0] += verify_eval_unpacked_vgpr(u_last, x0_last);
                    sum[1] += verify_eval_unpacked_vgpr(u_last, x1_last);
                }
            } else if (MaxB == 4 || cnt <= 4) {
                if constexpr (MaxB == 4) {
                    const InklingQ8Act * __restrict__ xp0 = xq_all + size_t(readfirst_dec_i(s_jobs[0]) >> 3) * k_blocks + ks;
                    const InklingQ8Act * __restrict__ xp1 = xq_all + size_t(readfirst_dec_i(s_jobs[1]) >> 3) * k_blocks + ks;
                    const InklingQ8Act * __restrict__ xp2 = xq_all + size_t(readfirst_dec_i(s_jobs[2]) >> 3) * k_blocks + ks;
                    const InklingQ8Act * __restrict__ xp3 = (cnt == 4) ? (xq_all + size_t(readfirst_dec_i(s_jobs[3]) >> 3) * k_blocks + ks) : xp2;
                    auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    #pragma nounroll
                    for (int it = 0; it < 16; ++it) {
                        const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        wp += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        const auto u = verify_unpack_tile(wA);
                        sum[0] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp0));
                        sum[1] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp1));
                        sum[2] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp2));
                        if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp3));
                        xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4;
                        wA = wB; wB = wC;
                    }
                    {
                        const auto uA = verify_unpack_tile(wA);
                        sum[0] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp0));
                        sum[1] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp1));
                        sum[2] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp2));
                        if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp3));
                        xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4;
                    }
                    {
                        const auto uB = verify_unpack_tile(wB);
                        sum[0] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp0));
                        sum[1] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp1));
                        sum[2] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp2));
                        if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp3));
                    }
                } else {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    #pragma nounroll
                    for (int it = 0; it < 17; ++it) {
                        wp += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto u = verify_unpack_tile(w_cur);
                        const int kb = ks + it * 4;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (j < cnt) {
                                const auto xj = fused_load_act_vgpr(xq_all + size_t(readfirst_dec_i(s_jobs[j]) >> 3) * k_blocks + kb);
                                sum[j] += verify_eval_unpacked_vgpr(u, xj);
                            }
                        }
                        w_cur = w_nxt;
                    }
                    const auto u_last = verify_unpack_tile(w_cur);
                    const int kb_last = ks + 17 * 4;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (j < cnt) {
                            sum[j] += verify_eval_unpacked_vgpr(u_last, fused_load_act_vgpr(xq_all + size_t(readfirst_dec_i(s_jobs[j]) >> 3) * k_blocks + kb_last));
                        }
                    }
                }
            } else {
                if constexpr (MaxB > 4) {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    #pragma nounroll
                    for (int it = 0; it < 17; ++it) {
                        wp += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto u = verify_unpack_tile(w_cur);
                        const int kb = ks + it * 4;
                        #pragma unroll
                        for (int j = 0; j < MaxB; ++j) {
                            if (j < cnt) {
                                const auto xj = fused_load_act_vgpr(xq_all + size_t(readfirst_dec_i(s_jobs[j]) >> 3) * k_blocks + kb);
                                sum[j] += verify_eval_unpacked_vgpr(u, xj);
                            }
                        }
                        w_cur = w_nxt;
                    }
                    const auto u_last = verify_unpack_tile(w_cur);
                    const int kb_last = ks + 17 * 4;
                    #pragma unroll
                    for (int j = 0; j < MaxB; ++j) {
                        if (j < cnt) {
                            sum[j] += verify_eval_unpacked_vgpr(u_last, fused_load_act_vgpr(xq_all + size_t(readfirst_dec_i(s_jobs[j]) >> 3) * k_blocks + kb_last));
                        }
                    }
                }
            }

            const float gs = (std::is_same_v<TileQuant, MegaNVFP4Tile16> && gate_up_scale) ? gate_up_scale[expert] : 1.0f;
            for (int j = 0; j < cnt; ++j) {
                partials[j][is_up][ks][lane] = sum[j];
            }
            lds_sync();
            for (int j = wave_id; j < cnt; j += 8) {
                const float gv = (partials[j][0][0][lane] + partials[j][0][1][lane])
                               + (partials[j][0][2][lane] + partials[j][0][3][lane]);
                const float uv = (partials[j][1][0][lane] + partials[j][1][1][lane])
                               + (partials[j][1][2][lane] + partials[j][1][3][lane]);
                const float act = (std::is_same_v<TileQuant, MegaNVFP4Tile16>)
                    ? mega_situ(gv * gs, uv * gs) : mega_situ(gv, uv);
                inkling_quantize_wave_q8(act, va->hidden_q8[size_t(s_jobs[j]) * 36 + m_tile32], lane);
            }
            if (j0 + MaxB < cnt_all || gi + gridDim.y < n_grp) lds_sync();
        }
    }
}

template<class TileQuant, bool NtMoe = false, int MaxB = 8>
__global__ __launch_bounds__(128) void verify_moe_down_q8(
        const void * __restrict__ down, const float * __restrict__ down_scale,
        VerifyAuxScratch * __restrict__ va) {
    const uint32_t n_grp = va->num_groups;
    const int m_tile32 = blockIdx.x; // 0..71 (32 output rows per block!)
    const int ks = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 4;
    const int r = lane & 15;
    const int row = m_tile32 * 32 + lane;

    constexpr int k_blocks = 1152 / 32; // 36
    constexpr bool is_q8 = std::is_same_v<TileQuant, Q8Tile16>;
    constexpr bool is_q5k = std::is_same_v<TileQuant, MegaQ5KTile16>;
    constexpr uint32_t row_stride = is_q8 ? 32u : 16u;
    constexpr uint32_t sc_base = is_q8 ? 512u : 256u;
    constexpr uint32_t sc_stride = is_q5k ? 8u : 2u;
    const TileQuant * __restrict__ dn_base = static_cast<const TileQuant *>(down);
    const uint32_t sub_bytes = sub ? uint32_t(k_blocks * sizeof(TileQuant)) : 0u;
    const uint32_t v_off = sub_bytes + uint32_t(r) * row_stride;
    const uint32_t s_off = sub_bytes + sc_base + uint32_t(r) * sc_stride;
    __shared__ float partials[MaxB][4][32];
    __shared__ int32_t s_jobs[MaxB];

    for (uint32_t gi = blockIdx.y; gi < n_grp; gi += gridDim.y) {
        const VerifyExpertGroup & g = va->groups[gi];
        const int expert = readfirst_dec_i(g.expert);
        const int cnt_all = readfirst_dec_i(g.count);

        for (int j0 = 0; j0 < cnt_all; j0 += MaxB) {
            const int cnt = min(MaxB, cnt_all - j0);
            if (threadIdx.x < cnt) s_jobs[threadIdx.x] = g.jobs[j0 + threadIdx.x];
            lds_sync();

            const TileQuant * __restrict__ wp =
                dn_base + (size_t(expert) * (width / 16) + size_t(m_tile32) * 2) * k_blocks + ks;

            float sum[MaxB]{};
            if (cnt == 1) {
                const InklingQ8Act * __restrict__ xp0 = va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[0])) * k_blocks + ks;
                if constexpr (MaxB == 4) {
                    auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto x0_cur = fused_load_act_vgpr(xp0);
                    #pragma nounroll
                    for (int it = 0; it < 7; ++it) {
                        const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        wp += 4; xp0 += 4;
                        const auto x0_nxt = fused_load_act_vgpr(xp0);
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
                        wA = wB; wB = wC; x0_cur = x0_nxt;
                    }
                    xp0 += 4;
                    const auto x0_last = fused_load_act_vgpr(xp0);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum[0] += fused_eval_tile_vgpr(wA, x0_cur);
                    sum[0] += fused_eval_tile_vgpr(wB, x0_last);
                } else {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    auto x0_cur = fused_load_act_vgpr(xp0);
                    #pragma nounroll
                    for (int it = 0; it < 8; ++it) {
                        wp += 4; xp0 += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto x0_nxt = fused_load_act_vgpr(xp0);
                        sum[0] += fused_eval_tile_vgpr(w_cur, x0_cur);
                        w_cur = w_nxt; x0_cur = x0_nxt;
                    }
                    sum[0] += fused_eval_tile_vgpr(w_cur, x0_cur);
                }
            } else if (cnt == 2) {
                const InklingQ8Act * __restrict__ xp0 = va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[0])) * k_blocks + ks;
                const InklingQ8Act * __restrict__ xp1 = va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[1])) * k_blocks + ks;
                if constexpr (MaxB == 4) {
                    auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    #pragma nounroll
                    for (int it = 0; it < 7; ++it) {
                        const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        wp += 4;
                        const auto x0 = fused_load_act_vgpr(xp0);
                        const auto x1 = fused_load_act_vgpr(xp1);
                        xp0 += 4; xp1 += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        const auto u = verify_unpack_tile(wA);
                        sum[0] += verify_eval_unpacked_vgpr(u, x0);
                        sum[1] += verify_eval_unpacked_vgpr(u, x1);
                        wA = wB; wB = wC;
                    }
                    {
                        const auto x0 = fused_load_act_vgpr(xp0);
                        const auto x1 = fused_load_act_vgpr(xp1);
                        xp0 += 4; xp1 += 4;
                        const auto u = verify_unpack_tile(wA);
                        sum[0] += verify_eval_unpacked_vgpr(u, x0);
                        sum[1] += verify_eval_unpacked_vgpr(u, x1);
                    }
                    {
                        const auto x0 = fused_load_act_vgpr(xp0);
                        const auto x1 = fused_load_act_vgpr(xp1);
                        const auto u = verify_unpack_tile(wB);
                        sum[0] += verify_eval_unpacked_vgpr(u, x0);
                        sum[1] += verify_eval_unpacked_vgpr(u, x1);
                    }
                } else {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    #pragma nounroll
                    for (int it = 0; it < 8; ++it) {
                        wp += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto x0 = fused_load_act_vgpr(xp0);
                        const auto x1 = fused_load_act_vgpr(xp1);
                        xp0 += 4; xp1 += 4;
                        const auto u = verify_unpack_tile(w_cur);
                        sum[0] += verify_eval_unpacked_vgpr(u, x0);
                        sum[1] += verify_eval_unpacked_vgpr(u, x1);
                        w_cur = w_nxt;
                    }
                    const auto x0_last = fused_load_act_vgpr(xp0);
                    const auto x1_last = fused_load_act_vgpr(xp1);
                    const auto u_last = verify_unpack_tile(w_cur);
                    sum[0] += verify_eval_unpacked_vgpr(u_last, x0_last);
                    sum[1] += verify_eval_unpacked_vgpr(u_last, x1_last);
                }
            } else if (MaxB == 4 || cnt <= 4) {
                if constexpr (MaxB == 4) {
                    const InklingQ8Act * __restrict__ xp0 = va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[0])) * k_blocks + ks;
                    const InklingQ8Act * __restrict__ xp1 = va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[1])) * k_blocks + ks;
                    const InklingQ8Act * __restrict__ xp2 = va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[2])) * k_blocks + ks;
                    const InklingQ8Act * __restrict__ xp3 = (cnt == 4) ? (va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[3])) * k_blocks + ks) : xp2;
                    auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    wp += 4;
                    #pragma nounroll
                    for (int it = 0; it < 7; ++it) {
                        const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        wp += 4;
#if defined(__HIP_DEVICE_COMPILE__)
                        __builtin_amdgcn_sched_barrier(0);
#endif
                        const auto u = verify_unpack_tile(wA);
                        sum[0] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp0));
                        sum[1] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp1));
                        sum[2] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp2));
                        if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(u, fused_load_act_vgpr(xp3));
                        xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4;
                        wA = wB; wB = wC;
                    }
                    {
                        const auto uA = verify_unpack_tile(wA);
                        sum[0] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp0));
                        sum[1] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp1));
                        sum[2] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp2));
                        if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(uA, fused_load_act_vgpr(xp3));
                        xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4;
                    }
                    {
                        const auto uB = verify_unpack_tile(wB);
                        sum[0] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp0));
                        sum[1] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp1));
                        sum[2] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp2));
                        if (cnt == 4) sum[3] += verify_eval_unpacked_vgpr(uB, fused_load_act_vgpr(xp3));
                    }
                } else {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    #pragma nounroll
                    for (int it = 0; it < 8; ++it) {
                        wp += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto u = verify_unpack_tile(w_cur);
                        const int kb = ks + it * 4;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (j < cnt) {
                                const auto xj = fused_load_act_vgpr(va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[j])) * k_blocks + kb);
                                sum[j] += verify_eval_unpacked_vgpr(u, xj);
                            }
                        }
                        w_cur = w_nxt;
                    }
                    const auto u_last = verify_unpack_tile(w_cur);
                    const int kb_last = ks + 8 * 4;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (j < cnt) {
                            sum[j] += verify_eval_unpacked_vgpr(u_last, fused_load_act_vgpr(va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[j])) * k_blocks + kb_last));
                        }
                    }
                }
            } else {
                if constexpr (MaxB > 4) {
                    auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                    #pragma nounroll
                    for (int it = 0; it < 8; ++it) {
                        wp += 4;
                        const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                        const auto u = verify_unpack_tile(w_cur);
                        const int kb = ks + it * 4;
                        #pragma unroll
                        for (int j = 0; j < MaxB; ++j) {
                            if (j < cnt) {
                                const auto xj = fused_load_act_vgpr(va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[j])) * k_blocks + kb);
                                sum[j] += verify_eval_unpacked_vgpr(u, xj);
                            }
                        }
                        w_cur = w_nxt;
                    }
                    const auto u_last = verify_unpack_tile(w_cur);
                    const int kb_last = ks + 8 * 4;
                    #pragma unroll
                    for (int j = 0; j < MaxB; ++j) {
                        if (j < cnt) {
                            sum[j] += verify_eval_unpacked_vgpr(u_last, fused_load_act_vgpr(va->hidden_q8 + size_t(readfirst_dec_i(s_jobs[j])) * k_blocks + kb_last));
                        }
                    }
                }
            }

            const float ds = (std::is_same_v<TileQuant, MegaNVFP4Tile16> && down_scale) ? down_scale[expert] : 1.0f;
            for (int j = 0; j < cnt; ++j) {
                partials[j][ks][lane] = sum[j];
            }
            lds_sync();
            for (int j = ks; j < cnt; j += 4) {
                const float total = (partials[j][0][lane] + partials[j][1][lane])
                                  + (partials[j][2][lane] + partials[j][3][lane]);
                const float coeff = va->route_weights[s_jobs[j]] * ds;
                va->moe_contrib[size_t(s_jobs[j]) * width + row] = total * coeff;
            }
            if (j0 + MaxB < cnt_all || gi + gridDim.y < n_grp) lds_sync();
        }
    }
}

__global__ __launch_bounds__(64) void verify_moe_combine_f4(
        const VerifyAuxScratch * __restrict__ va, WideScratch * __restrict__ ws) {
    const int c4 = blockIdx.x * 64 + threadIdx.x;
    const int t = blockIdx.y;
    if (c4 >= width / 4) return;
    const float * base = va->moe_contrib + size_t(t * 8) * width;
    float4 s{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 v = reinterpret_cast<const float4 *>(base + size_t(r) * width)[c4];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    reinterpret_cast<float4 *>(ws->outputs[t])[c4] = s;
}

__global__ __launch_bounds__(128) void verify_moe_combine(
        const VerifyAuxScratch * __restrict__ va, WideScratch * __restrict__ ws) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= width) return;
    float s = 0.0f;
    const float * base = va->moe_contrib + size_t(t * 8) * width + i;
    #pragma unroll
    for (int r = 0; r < 8; ++r) s += base[size_t(r) * width];
    ws->outputs[t][i] = s;
}

// ---------------------------------------------------------------------------
// 6. DFlash2 4-layer Aux Feature Capture + Multi-Token Q8Tile16 LM Head
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void verify_capture_aux_visit(
        const WideScratch * __restrict__ ws, float * __restrict__ aux_features, int slot_idx) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= width) return;
    aux_features[(size_t(t) * 4 + slot_idx) * width + i] = ws->residual[0][t][i];
}

template<bool WriteQ8 = true>
__global__ __launch_bounds__(256) void verify_head_read_q8(
        const WideScratch * __restrict__ ws, VerifyAuxScratch * __restrict__ va,
        const float * __restrict__ head_read, const float * __restrict__ head_norm,
        float * __restrict__ aux_features) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_dot[5];
    __shared__ float s_inv[5];
    __shared__ float s_w[5];
    __shared__ float s_red[8];

    // 5 rows: blocks[0..3][t] (FP16) + residual[0][t] (FP32)
    for (int row = 0; row < 5; ++row) {
        float sq = 0.0f, dt = 0.0f;
        for (int i = tid; i < width; i += 256) {
            const float x = (row < 4) ? float(ws->blocks[row][t][i]) : ws->residual[0][t][i];
            sq = fmaf(x, x, sq);
            dt = fmaf(x, head_read[i], dt);
        }
        sq = wave_sum_dpp32(sq);
        dt = wave_sum_dpp32(dt);
        if (lane == 0) s_red[wave_id] = sq;
        lds_sync();
        if (wave_id == 0) {
            float s = (lane < 8) ? s_red[lane] : 0.0f;
            s = wave_sum_dpp32(s);
            if (lane == 0) s_inv[row] = rsqrtf(s / float(width) + epsilon);
        }
        lds_sync();
        if (lane == 0) s_red[wave_id] = dt;
        lds_sync();
        if (wave_id == 0) {
            float d = (lane < 8) ? s_red[lane] : 0.0f;
            d = wave_sum_dpp32(d);
            if (lane == 0) s_dot[row] = d * s_inv[row] / 48.0f;
        }
        lds_sync();
    }

    if (tid == 0) {
        float top = s_dot[0];
        #pragma unroll
        for (int r = 1; r < 5; ++r) top = fmaxf(top, s_dot[r]);
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            s_w[r] = expf(s_dot[r] - top);
            tot += s_w[r];
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) s_w[r] *= s_inv[r] / tot;
    }
    lds_sync();

    // Compute ctx = sum_r s_w[r] * row[r], RMSNorm, then quantize to head_q8[t] & optional aux slot 3
    float ctx_sq = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float c = s_w[0] * float(ws->blocks[0][t][i])
                + s_w[1] * float(ws->blocks[1][t][i])
                + s_w[2] * float(ws->blocks[2][t][i])
                + s_w[3] * float(ws->blocks[3][t][i])
                + s_w[4] * ws->residual[0][t][i];
        ctx_sq = fmaf(c, c, ctx_sq);
    }
    ctx_sq = wave_sum_dpp32(ctx_sq);
    if (lane == 0) s_red[wave_id] = ctx_sq;
    lds_sync();
    __shared__ float s_ctx_inv;
    if (wave_id == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = wave_sum_dpp32(s);
        if (lane == 0) s_ctx_inv = rsqrtf(s / float(width) + epsilon);
    }
    lds_sync();
    const float cinv = s_ctx_inv;

    constexpr int k_blocks = width / 32; // 72
    for (int kb = wave_id; kb < k_blocks; kb += 8) {
        const int i = kb * 32 + lane;
        const float c = s_w[0] * float(ws->blocks[0][t][i])
                      + s_w[1] * float(ws->blocks[1][t][i])
                      + s_w[2] * float(ws->blocks[2][t][i])
                      + s_w[3] * float(ws->blocks[3][t][i])
                      + s_w[4] * ws->residual[0][t][i];
        const float h = c * cinv * head_norm[i];
        if constexpr (WriteQ8) {
            inkling_quantize_wave_q8(h, va->head_q8[size_t(t) * k_blocks + kb], lane);
        }
        if (aux_features) {
            aux_features[(size_t(t) * 4 + 3) * width + i] = h;
        }
    }
}

template<bool WriteLogits, int B, bool ExactB = true, bool NonTemporal = true>
__global__ __launch_bounds__(128) void lm_head_tile16_q8_verify(
        const Q8Tile16 * __restrict__ weights, VerifyAuxScratch * __restrict__ va,
        int actual_b, float * __restrict__ logits, int32_t * __restrict__ out_tokens,
        int tok_off = 0) {
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int blocks = width / 32; // 72
    constexpr int m_tiles = (vocabulary + 15) / 16;

    const int t0 = (m_tiles * int(blockIdx.x)) / argmax_blocks;
    const int t1 = (m_tiles * (int(blockIdx.x) + 1)) / argmax_blocks;
    const uint32_t v_off = uint32_t(lane) * 16u;
    const uint32_t s_off = 512u + uint32_t(r) * 2u;

    const InklingQ8Act * __restrict__ hq_base = va->head_q8 + size_t(tok_off) * blocks;
    float * __restrict__ l_base = WriteLogits ? (logits + size_t(tok_off) * vocabulary) : nullptr;

    __shared__ float partials[B][4][16];
    float best_val[B];
    int32_t best_idx[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        best_val[t] = -INFINITY;
        best_idx[t] = 0x7fffffff;
    }

    for (int m_tile = t0; m_tile < t1; ++m_tile) {
        const Q8Tile16 * __restrict__ tiles = weights + size_t(m_tile) * blocks;
        float acc[B];
        #pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = 0.0f;

        uint4 v_cur;
        __half ws_cur;
        load_q8_tile16_uni<NonTemporal>(tiles + ks, v_off, s_off, v_cur, ws_cur);
        for (int kb = ks; kb < blocks; kb += 4) {
            uint4 v_nxt;
            __half ws_nxt;
            const int next_kb = kb + 4;
            if (next_kb < blocks) {
                load_q8_tile16_uni<NonTemporal>(tiles + next_kb, v_off, s_off, v_nxt, ws_nxt);
            }
            const float wsf = __half2float(ws_cur);
            const InklingQ8Act * __restrict__ hp = hq_base + kb;
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                if (ExactB || t < actual_b) {
                    const VerifyQ8ActUni xu = verify_load_act_uni(hp + size_t(t) * blocks);
                    const uint4 xh = hq ? xu.q1 : xu.q0;
                    acc[t] += verify_eval_q8_half_dot_f(v_cur, wsf, xu.scale, xh.x, xh.y, xh.z, xh.w);
                }
            }
            v_cur = v_nxt;
            ws_cur = ws_nxt;
        }
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float s = wave_xor1_add_dec(acc[t]);
            if (hq == 0) partials[t][ks][r] = s;
        }
        lds_sync();

        if (wave_id == 0 && hq == 0) {
            const int row = (m_tile << 4) + r;
            if (row < vocabulary) {
                float * __restrict__ lp = WriteLogits ? (l_base + row) : nullptr;
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    if (ExactB || t < actual_b) {
                        const float total = (partials[t][0][r] + partials[t][1][r])
                                          + (partials[t][2][r] + partials[t][3][r]);
                        const float val = WriteLogits ? (30.0f * tanhf(total * (1.0f / 30.0f))) : total;
                        if constexpr (WriteLogits) lp[size_t(t) * vocabulary] = val;
                        if (!isfinite(val)) {
                            best_idx[t] = -1;
                        } else if (best_idx[t] >= 0 && (val > best_val[t] || (val == best_val[t] && row < best_idx[t]))) {
                            best_val[t] = val;
                            best_idx[t] = row;
                        }
                    }
                }
            }
        }
        lds_sync();
    }

    if (out_tokens) {
        if (wave_id == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                if (ExactB || t < actual_b) {
                    float bv = (hq == 0) ? best_val[t] : -INFINITY;
                    int32_t bi = (hq == 0) ? best_idx[t] : 0x7fffffff;
                    bool bad = (hq == 0) ? (best_idx[t] < 0) : false;
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) {
                        const float ov = __shfl_xor(bv, d, 32);
                        const int32_t oi = __shfl_xor(bi, d, 32);
                        const bool ob = __shfl_xor(bad ? 1 : 0, d, 32) != 0;
                        bad = bad || ob;
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) {
                        va->arg_val[size_t(t) * argmax_blocks + blockIdx.x] = bad ? NAN : bv;
                        va->arg_idx[size_t(t) * argmax_blocks + blockIdx.x] = bad ? -1 : bi;
                    }
                }
            }
        }
        if (inkling_last_block_arrive(&va->arg_done, argmax_blocks)) {
            if (out_tokens && wave_id == 0) {
                for (int t = 0; t < actual_b; ++t) {
                    float bv = -INFINITY;
                    int32_t bi = 0x7fffffff;
                    bool bad = false;
                    for (int blk = lane; blk < argmax_blocks; blk += 32) {
                        const float v = inkling_gload(&va->arg_val[size_t(t) * argmax_blocks + blk]);
                        const int32_t idx = inkling_gload(&va->arg_idx[size_t(t) * argmax_blocks + blk]);
                        if (!isfinite(v) || idx < 0) bad = true;
                        else if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
                    }
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) {
                        const float ov = __shfl_xor(bv, d, 32);
                        const int32_t oi = __shfl_xor(bi, d, 32);
                        const bool ob = __shfl_xor(bad ? 1 : 0, d, 32) != 0;
                        bad = bad || ob;
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) out_tokens[tok_off + t] = bad ? -1 : bi;
                }
            }
        }
    }
}

// Single-read RDNA3 INT8 WMMA LM Head for B <= 16 (NTiles=1) or B <= 32 (NTiles=2).
// Reads Q8Tile16 head ONCE across ALL B tokens with 2-deep 128-bit ntload & KWaves=8 (256t, 9 iters/tile, 0 spills)!
template<bool WriteLogits, int NTiles, bool NonTemporal = true, int KWaves = 4>
__global__ __launch_bounds__(KWaves * 32) void lm_head_tile16_q8_verify_wmma(
        const Q8Tile16 * __restrict__ weights, VerifyAuxScratch * __restrict__ va,
        int actual_b, float * __restrict__ logits, int32_t * __restrict__ out_tokens) {
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    constexpr int blocks = width / 32; // 72
    constexpr int m_tiles = (vocabulary + 15) / 16;

    const int t0 = (m_tiles * int(blockIdx.x)) / argmax_blocks;
    const int t1 = (m_tiles * (int(blockIdx.x) + 1)) / argmax_blocks;
    const InklingQ8Act * __restrict__ hq_base = va->head_q8;

    __shared__ float partials[KWaves][16][17]; // +1 padding avoids LDS bank conflicts during wave-0 transpose argmax
    float best_val[NTiles];
    int32_t best_idx[NTiles];
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        best_val[nt] = -INFINITY;
        best_idx[nt] = 0x7fffffff;
    }

    const int t_sub0 = wave_id * 2 + half_wave;
    for (int m_tile = t0; m_tile < t1; ++m_tile) {
        const Q8Tile16 * __restrict__ tiles = weights + size_t(m_tile) * blocks;
        float acc[NTiles][8]{};

        uint4 wA, wB;
        __half wsA, wsB;
        verify_load_q8_wmma_tile<NonTemporal>(tiles + ks, a_lane, half_wave, wA, wsA);
        verify_load_q8_wmma_tile<NonTemporal>(tiles + ks + KWaves, a_lane, half_wave, wB, wsB);

        for (int kb = ks; kb < blocks; kb += KWaves) {
            uint4 wC;
            __half wsC;
            const int kb2 = kb + 2 * KWaves;
            if (kb2 < blocks) {
                verify_load_q8_wmma_tile<NonTemporal>(tiles + kb2, a_lane, half_wave, wC, wsC);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            InklingI8Fragment b_lo, b_hi;
            verify_swap_halfwave_i8(wA, half_wave, b_lo, b_hi);
            const float sw = __half2float(wsA);

            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int tok = nt * 16 + a_lane;
                uint4 x_mine{0u, 0u, 0u, 0u};
                float xs_mine = 0.0f;
                if (tok < actual_b) {
                    const InklingQ8Act * __restrict__ xp = hq_base + size_t(tok) * blocks + kb;
                    x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                    xs_mine = xp->scale;
                }
                InklingI8Fragment a_lo, a_hi;
                verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
                InklingI32Accumulator iacc{};
                iacc = inkling_wmma_i8(a_lo, b_lo, iacc);
                iacc = inkling_wmma_i8(a_hi, b_hi, iacc);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                    acc[nt][i] = fmaf(float(iacc[i]) * sw, sa, acc[nt][i]);
                }
            }
            wA = wB; wsA = wsB;
            wB = wC; wsB = wsC;
        }

        const int row_base = m_tile << 4;
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                partials[ks][2 * i + half_wave][a_lane] = acc[nt][i];
            }
            lds_sync();

            if constexpr (WriteLogits) {
                const int r_out = row_base + a_lane;
                if (r_out < vocabulary) {
                    if constexpr (KWaves == 8) {
                        const int tok = nt * 16 + t_sub0;
                        if (tok < actual_b) {
                            const float s0 = (partials[0][t_sub0][a_lane] + partials[1][t_sub0][a_lane])
                                           + (partials[2][t_sub0][a_lane] + partials[3][t_sub0][a_lane]);
                            const float s1 = (partials[4][t_sub0][a_lane] + partials[5][t_sub0][a_lane])
                                           + (partials[6][t_sub0][a_lane] + partials[7][t_sub0][a_lane]);
                            logits[size_t(tok) * vocabulary + r_out] = 30.0f * tanhf((s0 + s1) * (1.0f / 30.0f));
                        }
                    } else {
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int tl = t_sub0 + p * 8;
                            const int tok = nt * 16 + tl;
                            if (tok < actual_b) {
                                const float total = (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                                                  + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                                logits[size_t(tok) * vocabulary + r_out] = 30.0f * tanhf(total * (1.0f / 30.0f));
                            }
                        }
                    }
                }
            }

            if (out_tokens && wave_id == 0) {
                const int tok = nt * 16 + a_lane;
                if (tok < actual_b) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = 2 * i + half_wave;
                        const int row = row_base + r;
                        if (row < vocabulary) {
                            float total;
                            if constexpr (KWaves == 8) {
                                const float s0 = (partials[0][a_lane][r] + partials[1][a_lane][r])
                                               + (partials[2][a_lane][r] + partials[3][a_lane][r]);
                                const float s1 = (partials[4][a_lane][r] + partials[5][a_lane][r])
                                               + (partials[6][a_lane][r] + partials[7][a_lane][r]);
                                total = s0 + s1;
                            } else {
                                total = (partials[0][a_lane][r] + partials[1][a_lane][r])
                                      + (partials[2][a_lane][r] + partials[3][a_lane][r]);
                            }
                            const float val = WriteLogits ? (30.0f * tanhf(total * (1.0f / 30.0f))) : total;
                            if (!isfinite(val)) {
                                best_idx[nt] = -1;
                            } else if (best_idx[nt] >= 0 && (val > best_val[nt] || (val == best_val[nt] && row < best_idx[nt]))) {
                                best_val[nt] = val;
                                best_idx[nt] = row;
                            }
                        }
                    }
                }
            }
            lds_sync();
        }
    }

    if (out_tokens) {
        if (wave_id == 0) {
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const int tok = nt * 16 + a_lane;
                if (tok < actual_b) {
                    float bv = best_val[nt];
                    int32_t bi = best_idx[nt];
                    bool bad = (bi < 0);
                    const float ov = __shfl_xor(bv, 16, 32);
                    const int32_t oi = __shfl_xor(bi, 16, 32);
                    const bool ob = __shfl_xor(bad ? 1 : 0, 16, 32) != 0;
                    bad = bad || ob;
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    if (half_wave == 0) {
                        va->arg_val[size_t(tok) * argmax_blocks + blockIdx.x] = bad ? NAN : bv;
                        va->arg_idx[size_t(tok) * argmax_blocks + blockIdx.x] = bad ? -1 : bi;
                    }
                }
            }
        }
        if (inkling_last_block_arrive(&va->arg_done, argmax_blocks)) {
            for (int t = wave_id; t < actual_b; t += KWaves) {
                float bv = -INFINITY;
                int32_t bi = 0x7fffffff;
                bool bad = false;
                for (int blk = lane; blk < argmax_blocks; blk += 32) {
                    const float v = inkling_gload(&va->arg_val[size_t(t) * argmax_blocks + blk]);
                    const int32_t idx = inkling_gload(&va->arg_idx[size_t(t) * argmax_blocks + blk]);
                    if (!isfinite(v) || idx < 0) bad = true;
                    else if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
                }
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    const float ov = __shfl_xor(bv, d, 32);
                    const int32_t oi = __shfl_xor(bi, d, 32);
                    const bool ob = __shfl_xor(bad ? 1 : 0, d, 32) != 0;
                    bad = bad || ob;
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) out_tokens[t] = bad ? -1 : bi;
            }
        }
    }
}

// 100% Bit-Exact 2-Stage Greedy Verify LM Head (B <= 32, logits == nullptr):
// Stage 1: KWaves=8 (256t), 2 M-tiles/wave (100% contiguous zero-duplicate ntload, 9 K-iters, 2x activation reuse),
// 8x parallel per-wave epilogue extracting top-2/block (1008 candidates/tok).
// Stage 2: Dedicated parallel kernel <<<actual_b, 256>>> (8 waves/token across actual_b WGPs simultaneously!)
// performing 7-step binary search -> top-64 exact Q8Tile16 ntload rerank!
template<int ShadowBits, int NTiles, bool NonTemporal = true>
__global__ __launch_bounds__(256, NTiles == 1 ? 4 : 2) void lm_head_tile16_shadow_verify_wmma_stage1(
        const void * __restrict__ weights_shadow,
        VerifyAuxScratch * __restrict__ va,
        int actual_b) {
    static_assert(ShadowBits == 2 || ShadowBits == 4);
    static_assert(NTiles == 1 || NTiles == 2);
    constexpr int KWaves = 8;
    constexpr int kThreads = 256;
    constexpr int kPerBlk = 2;
    const int tid = int(threadIdx.x);
    const int wave_id = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = tid & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    constexpr int blocks = width / 32; // 72 (72 / 8 = 9 iters!)
    constexpr int m_tiles = (vocabulary + 15) / 16;
    constexpr int m_pairs = (m_tiles + 1) >> 1;
    const InklingQ8Act * __restrict__ hq_base = va->head_q8;

    __shared__ int16_t s_xsum[NTiles * 16][blocks];
    __shared__ float partials[KWaves][16][33];

    for (int idx = tid; idx < actual_b * blocks; idx += kThreads) {
        const int tok = idx / blocks;
        const int kb = idx - tok * blocks;
        const uint4 xlo = *reinterpret_cast<const uint4 *>(&hq_base[idx].q[0]);
        const uint4 xhi = *reinterpret_cast<const uint4 *>(&hq_base[idx].q[4]);
        int32_t sx = 0;
        sx = inkling_sudot4(0x01010101u, xlo.x, sx);
        sx = inkling_sudot4(0x01010101u, xlo.y, sx);
        sx = inkling_sudot4(0x01010101u, xlo.z, sx);
        sx = inkling_sudot4(0x01010101u, xlo.w, sx);
        sx = inkling_sudot4(0x01010101u, xhi.x, sx);
        sx = inkling_sudot4(0x01010101u, xhi.y, sx);
        sx = inkling_sudot4(0x01010101u, xhi.z, sx);
        sx = inkling_sudot4(0x01010101u, xhi.w, sx);
        s_xsum[tok][kb] = int16_t(ShadowBits == 2 ? (sx * 3) : (sx << 3));
    }
    lds_sync();

    float b1_v[NTiles], b2_v[NTiles];
    int32_t b1_i[NTiles], b2_i[NTiles];
    bool any_bad[NTiles];
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        b1_v[nt] = -INFINITY; b1_i[nt] = 0x7fffffff;
        b2_v[nt] = -INFINITY; b2_i[nt] = 0x7fffffff;
        any_bad[nt] = false;
    }

    for (int mp = int(blockIdx.x); mp < m_pairs; mp += argmax_blocks) {
        const int m0 = mp * 2;
        const int m1 = m0 + 1;
        const bool has_m1 = (m1 < m_tiles);
        const int my_m = (half_wave == 0 || !has_m1) ? m0 : m1;
        float acc0[NTiles][8]{};
        float acc1[NTiles][8]{};

        if constexpr (ShadowBits == 2) {
            const Q2HeadTile16 * __restrict__ tiles =
                static_cast<const Q2HeadTile16 *>(weights_shadow) + size_t(my_m) * blocks;
            const uint32_t v_off = uint32_t(a_lane) * 8u;
            const uint32_t s_off = 128u + uint32_t(a_lane) * 2u;
            uint2 w_cur;
            __half ws_cur;
            load_q2_head_uni<NonTemporal>(tiles + ks, v_off, s_off, w_cur, ws_cur);

            #pragma nounroll
            for (int kb = ks; kb < blocks; kb += KWaves) {
                uint2 w_nxt{};
                __half ws_nxt{};
                if (kb + KWaves < blocks) {
                    load_q2_head_uni<NonTemporal>(tiles + kb + KWaves, v_off, s_off, w_nxt, ws_nxt);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint2 w_oth{__shfl_xor(w_cur.x, 16, 32), __shfl_xor(w_cur.y, 16, 32)};
                const float sw_m = __half2float(ws_cur);
                const float sw_o = __shfl_xor(sw_m, 16, 32);

                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    const int tok = nt * 16 + a_lane;
                    uint4 x_mine{0u, 0u, 0u, 0u};
                    float xs_mine = 0.0f;
                    int32_t s3_mine = 0;
                    if (tok < actual_b) {
                        const InklingQ8Act * __restrict__ xp = hq_base + size_t(tok) * blocks + kb;
                        x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                        xs_mine = xp->scale;
                        s3_mine = int32_t(s_xsum[tok][kb]);
                    }
                    InklingI8Fragment a_lo, a_hi;
                    verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

                    {
                        const uint2 w0 = half_wave ? w_oth : w_cur;
                        const float sw0 = half_wave ? sw_o : sw_m;
                        const uint4 bu_lo{
                            w0.x & 0x03030303u, (w0.x >> 2) & 0x03030303u,
                            (w0.x >> 4) & 0x03030303u, (w0.x >> 6) & 0x03030303u
                        };
                        const uint4 bu_hi{
                            w0.y & 0x03030303u, (w0.y >> 2) & 0x03030303u,
                            (w0.y >> 4) & 0x03030303u, (w0.y >> 6) & 0x03030303u
                        };
                        InklingI8Fragment b_lo, b_hi;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        InklingI32Accumulator iacc{};
                        iacc = inkling_wmma_i8(a_lo, b_lo, iacc);
                        iacc = inkling_wmma_i8(a_hi, b_hi, iacc);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tl = 2 * i + half_wave;
                            const float sa = __shfl(xs_mine, tl, 32);
                            const int32_t s3 = __shfl(s3_mine, tl, 32);
                            acc0[nt][i] = fmaf(float((iacc[i] << 1) - s3) * sw0, sa, acc0[nt][i]);
                        }
                    }
                    if (has_m1) {
                        const uint2 w1 = half_wave ? w_cur : w_oth;
                        const float sw1 = half_wave ? sw_m : sw_o;
                        const uint4 bu_lo{
                            w1.x & 0x03030303u, (w1.x >> 2) & 0x03030303u,
                            (w1.x >> 4) & 0x03030303u, (w1.x >> 6) & 0x03030303u
                        };
                        const uint4 bu_hi{
                            w1.y & 0x03030303u, (w1.y >> 2) & 0x03030303u,
                            (w1.y >> 4) & 0x03030303u, (w1.y >> 6) & 0x03030303u
                        };
                        InklingI8Fragment b_lo, b_hi;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        InklingI32Accumulator iacc{};
                        iacc = inkling_wmma_i8(a_lo, b_lo, iacc);
                        iacc = inkling_wmma_i8(a_hi, b_hi, iacc);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tl = 2 * i + half_wave;
                            const float sa = __shfl(xs_mine, tl, 32);
                            const int32_t s3 = __shfl(s3_mine, tl, 32);
                            acc1[nt][i] = fmaf(float((iacc[i] << 1) - s3) * sw1, sa, acc1[nt][i]);
                        }
                    }
                }
                w_cur = w_nxt; ws_cur = ws_nxt;
            }
        } else {
            const Q4HeadTile16 * __restrict__ tiles =
                static_cast<const Q4HeadTile16 *>(weights_shadow) + size_t(my_m) * blocks;
            const uint32_t v_off = uint32_t(a_lane) * 16u;
            const uint32_t s_off = 256u + uint32_t(a_lane) * 2u;
            uint4 w_cur;
            __half ws_cur;
            load_q4_head_uni<NonTemporal>(tiles + ks, v_off, s_off, w_cur, ws_cur);

            #pragma nounroll
            for (int kb = ks; kb < blocks; kb += KWaves) {
                uint4 w_nxt{};
                __half ws_nxt{};
                if (kb + KWaves < blocks) {
                    load_q4_head_uni<NonTemporal>(tiles + kb + KWaves, v_off, s_off, w_nxt, ws_nxt);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                const uint4 w_oth{
                    __shfl_xor(w_cur.x, 16, 32), __shfl_xor(w_cur.y, 16, 32),
                    __shfl_xor(w_cur.z, 16, 32), __shfl_xor(w_cur.w, 16, 32)
                };
                const float sw_m = __half2float(ws_cur);
                const float sw_o = __shfl_xor(sw_m, 16, 32);

                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    const int tok = nt * 16 + a_lane;
                    uint4 x_mine{0u, 0u, 0u, 0u};
                    float xs_mine = 0.0f;
                    int32_t s8_mine = 0;
                    if (tok < actual_b) {
                        const InklingQ8Act * __restrict__ xp = hq_base + size_t(tok) * blocks + kb;
                        x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                        xs_mine = xp->scale;
                        s8_mine = int32_t(s_xsum[tok][kb]);
                    }
                    InklingI8Fragment a_lo, a_hi;
                    verify_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

                    {
                        const uint4 w0 = half_wave ? w_oth : w_cur;
                        const float sw0 = half_wave ? sw_o : sw_m;
                        const uint4 bu_lo{
                            w0.x & 0x0f0f0f0fu, w0.y & 0x0f0f0f0fu,
                            w0.z & 0x0f0f0f0fu, w0.w & 0x0f0f0f0fu
                        };
                        const uint4 bu_hi{
                            (w0.x >> 4) & 0x0f0f0f0fu, (w0.y >> 4) & 0x0f0f0f0fu,
                            (w0.z >> 4) & 0x0f0f0f0fu, (w0.w >> 4) & 0x0f0f0f0fu
                        };
                        InklingI8Fragment b_lo, b_hi;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        InklingI32Accumulator iacc{};
                        iacc = inkling_wmma_i8(a_lo, b_lo, iacc);
                        iacc = inkling_wmma_i8(a_hi, b_hi, iacc);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tl = 2 * i + half_wave;
                            const float sa = __shfl(xs_mine, tl, 32);
                            const int32_t s8 = __shfl(s8_mine, tl, 32);
                            acc0[nt][i] = fmaf(float(iacc[i] - s8) * sw0, sa, acc0[nt][i]);
                        }
                    }
                    if (has_m1) {
                        const uint4 w1 = half_wave ? w_cur : w_oth;
                        const float sw1 = half_wave ? sw_m : sw_o;
                        const uint4 bu_lo{
                            w1.x & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu,
                            w1.z & 0x0f0f0f0fu, w1.w & 0x0f0f0f0fu
                        };
                        const uint4 bu_hi{
                            (w1.x >> 4) & 0x0f0f0f0fu, (w1.y >> 4) & 0x0f0f0f0fu,
                            (w1.z >> 4) & 0x0f0f0f0fu, (w1.w >> 4) & 0x0f0f0f0fu
                        };
                        InklingI8Fragment b_lo, b_hi;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        InklingI32Accumulator iacc{};
                        iacc = inkling_wmma_i8(a_lo, b_lo, iacc);
                        iacc = inkling_wmma_i8(a_hi, b_hi, iacc);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int tl = 2 * i + half_wave;
                            const float sa = __shfl(xs_mine, tl, 32);
                            const int32_t s8 = __shfl(s8_mine, tl, 32);
                            acc1[nt][i] = fmaf(float(iacc[i] - s8) * sw1, sa, acc1[nt][i]);
                        }
                    }
                }
                w_cur = w_nxt; ws_cur = ws_nxt;
            }
        }

        const int row0 = (m0 << 4) + a_lane;
        const int row1 = (m1 << 4) + a_lane;
        const int t_in_tile = wave_id * 2 + half_wave;
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                partials[ks][2 * i + half_wave][a_lane] = acc0[nt][i];
                partials[ks][2 * i + half_wave][16 + a_lane] = acc1[nt][i];
            }
            lds_sync();

            const int tok = nt * 16 + t_in_tile;
            if (tok < actual_b) {
                if (row0 < vocabulary) {
                    const float tot0 = ((partials[0][t_in_tile][a_lane] + partials[1][t_in_tile][a_lane])
                                      + (partials[2][t_in_tile][a_lane] + partials[3][t_in_tile][a_lane]))
                                     + ((partials[4][t_in_tile][a_lane] + partials[5][t_in_tile][a_lane])
                                      + (partials[6][t_in_tile][a_lane] + partials[7][t_in_tile][a_lane]));
                    if (!isfinite(tot0)) {
                        any_bad[nt] = true;
                    } else if (tot0 > b1_v[nt] || (tot0 == b1_v[nt] && row0 < b1_i[nt])) {
                        b2_v[nt] = b1_v[nt]; b2_i[nt] = b1_i[nt];
                        b1_v[nt] = tot0; b1_i[nt] = row0;
                    } else if (tot0 > b2_v[nt] || (tot0 == b2_v[nt] && row0 < b2_i[nt])) {
                        b2_v[nt] = tot0; b2_i[nt] = row0;
                    }
                }
                if (has_m1 && row1 < vocabulary) {
                    const float tot1 = ((partials[0][t_in_tile][16 + a_lane] + partials[1][t_in_tile][16 + a_lane])
                                      + (partials[2][t_in_tile][16 + a_lane] + partials[3][t_in_tile][16 + a_lane]))
                                     + ((partials[4][t_in_tile][16 + a_lane] + partials[5][t_in_tile][16 + a_lane])
                                      + (partials[6][t_in_tile][16 + a_lane] + partials[7][t_in_tile][16 + a_lane]));
                    if (!isfinite(tot1)) {
                        any_bad[nt] = true;
                    } else if (tot1 > b1_v[nt] || (tot1 == b1_v[nt] && row1 < b1_i[nt])) {
                        b2_v[nt] = b1_v[nt]; b2_i[nt] = b1_i[nt];
                        b1_v[nt] = tot1; b1_i[nt] = row1;
                    } else if (tot1 > b2_v[nt] || (tot1 == b2_v[nt] && row1 < b2_i[nt])) {
                        b2_v[nt] = tot1; b2_i[nt] = row1;
                    }
                }
            }
            lds_sync();
        }
    }

    // Extract top-2/block per token via pure 16-lane warp shuffles (0 barriers!)
    const int t_in_tile = wave_id * 2 + half_wave;
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        const int tok = nt * 16 + t_in_tile;
        if (tok < actual_b) {
            int bad_i = any_bad[nt] ? 1 : 0;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) bad_i |= __shfl_xor(bad_i, d, 16);
            float c1v = b1_v[nt], c2v = b2_v[nt];
            int32_t c1i = b1_i[nt], c2i = b2_i[nt];
            #pragma unroll
            for (int pick = 0; pick < kPerBlk; ++pick) {
                float bv = c1v;
                int32_t bi = c1i;
                if (c2v > bv || (c2v == bv && c2i < bi)) { bv = c2v; bi = c2i; }
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) {
                    const float ov = __shfl_xor(bv, d, 16);
                    const int32_t oi = __shfl_xor(bi, d, 16);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (a_lane == 0) {
                    const bool is_err = (pick == 0 && bad_i != 0);
                    va->arg_val[size_t(tok * kPerBlk + pick) * argmax_blocks + blockIdx.x] = is_err ? NAN : bv;
                    va->arg_idx[size_t(tok * kPerBlk + pick) * argmax_blocks + blockIdx.x] = is_err ? -1 : bi;
                }
                if (c1i == bi) { c1v = -INFINITY; c1i = 0x7fffffff; }
                else if (c2i == bi) { c2v = -INFINITY; c2i = 0x7fffffff; }
            }
        }
    }
}

// Parallel Stage-2 Exact Q8Tile16 Rerank: 1 block (256t = 8 waves) PER TOKEN, all actual_b tokens in parallel!
__global__ __launch_bounds__(256, 4) void lm_head_tile16_verify_rerank_stage2(
        const Q8Tile16 * __restrict__ weights_q8,
        const VerifyAuxScratch * __restrict__ va,
        int32_t * __restrict__ out_tokens) {
    constexpr int KWaves = 8;
    constexpr int kThreads = 256;
    constexpr int blocks = width / 32; // 72
    constexpr int kPerBlk = 2;
    constexpr int total_cands = kPerBlk * argmax_blocks; // 1008
    constexpr uint32_t kMaxRerank = 64u;
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ uint4 s_xlo[blocks];
    alignas(16) __shared__ uint4 s_xhi[blocks];
    __shared__ float s_xsc[blocks];
    __shared__ int32_t s_idx[kMaxRerank];
    __shared__ float s_wmax[KWaves];
    __shared__ float s_wmin[KWaves];
    __shared__ uint32_t s_wcnt[KWaves];
    __shared__ int32_t s_wbad[KWaves];
    __shared__ float s_bcast_f[2];
    __shared__ uint32_t s_bcast_u;
    __shared__ uint32_t s_cnt;
    __shared__ int32_t s_any_bad;

    if (tid < blocks) {
        const InklingQ8Act * __restrict__ xp = va->head_q8 + size_t(tok) * blocks + tid;
        s_xlo[tid] = *reinterpret_cast<const uint4 *>(&xp->q[0]);
        s_xhi[tid] = *reinterpret_cast<const uint4 *>(&xp->q[4]);
        s_xsc[tid] = xp->scale;
    }

    const float * __restrict__ vp = &va->arg_val[size_t(tok * kPerBlk) * argmax_blocks];
    const int32_t * __restrict__ ip = &va->arg_idx[size_t(tok * kPerBlk) * argmax_blocks];
    float cv[4];
    int32_t ci[4];
    float lmax = -INFINITY;
    float lmin = INFINITY;
    int lbad = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * kThreads;
        if (idx < total_cands) {
            const float v = inkling_gload(vp + idx);
            const int32_t id = inkling_gload(ip + idx);
            cv[k] = v;
            ci[k] = id;
            if (!isfinite(v) || id < 0) {
                if (idx < argmax_blocks) lbad = 1;
            } else if (id < vocabulary) {
                if (v > lmax) lmax = v;
                if (v < lmin) lmin = v;
            }
        } else {
            cv[k] = -INFINITY;
            ci[k] = -1;
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, d, 32));
        lmin = fminf(lmin, __shfl_xor(lmin, d, 32));
        lbad |= __shfl_xor(lbad, d, 32);
    }
    if (lane == 0) {
        s_wmax[wave_id] = lmax;
        s_wmin[wave_id] = lmin;
        s_wbad[wave_id] = lbad;
    }
    lds_sync();
    if (wave_id == 0) {
        float gm = (lane < KWaves) ? s_wmax[lane] : -INFINITY;
        float gn = (lane < KWaves) ? s_wmin[lane] : INFINITY;
        int gb = (lane < KWaves) ? s_wbad[lane] : 0;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            gm = fmaxf(gm, __shfl_xor(gm, d, 32));
            gn = fminf(gn, __shfl_xor(gn, d, 32));
            gb |= __shfl_xor(gb, d, 32);
        }
        if (lane == 0) {
            s_bcast_f[0] = gn;
            s_bcast_f[1] = gm;
            s_any_bad = gb;
            s_cnt = 0u;
        }
    }
    lds_sync();
    if (s_any_bad != 0) {
        if (tid == 0) out_tokens[tok] = -1;
        return;
    }

    float lo = s_bcast_f[0];
    float hi = s_bcast_f[1];
    if (isfinite(lo) && isfinite(hi) && hi > lo) {
        #pragma unroll
        for (int iter = 0; iter < 7; ++iter) {
            const float mid = 0.5f * (lo + hi);
            uint32_t c = 0u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (ci[k] >= 0 && ci[k] < vocabulary && cv[k] >= mid) ++c;
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) c += __shfl_xor(c, d, 32);
            if (lane == 0) s_wcnt[wave_id] = c;
            lds_sync();
            if (wave_id == 0) {
                uint32_t tot = (lane < KWaves) ? s_wcnt[lane] : 0u;
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1) tot += __shfl_xor(tot, d, 32);
                if (lane == 0) s_bcast_u = tot;
            }
            lds_sync();
            if (s_bcast_u > kMaxRerank) lo = mid;
            else hi = mid;
        }
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (ci[k] >= 0 && ci[k] < vocabulary && cv[k] >= hi) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < kMaxRerank) s_idx[pos] = ci[k];
        }
    }
    lds_sync();
    const int n_rr = int(s_cnt < kMaxRerank ? s_cnt : kMaxRerank);

    auto dot32 = [](uint4 v0, uint4 v1, __half ws, uint4 xlo, uint4 xhi, float xsc) -> float {
        const float sc = __half2float(ws) * xsc;
        int32_t a0 = inkling_sudot4(v0.x, xlo.x, 0);
        a0 = inkling_sudot4(v0.y, xlo.y, a0);
        a0 = inkling_sudot4(v0.z, xlo.z, a0);
        a0 = inkling_sudot4(v0.w, xlo.w, a0);
        int32_t a1 = inkling_sudot4(v1.x, xhi.x, 0);
        a1 = inkling_sudot4(v1.y, xhi.y, a1);
        a1 = inkling_sudot4(v1.z, xhi.z, a1);
        a1 = inkling_sudot4(v1.w, xhi.w, a1);
        return float(a0 + a1) * sc;
    };

    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;
    for (int c = wave_id; c < n_rr; c += KWaves) {
        const int row = s_idx[c];
        const int mt = row >> 4;
        const int rr = row & 15;
        const Q8Tile16 * __restrict__ tw_base = weights_q8 + size_t(mt) * blocks;
        const uint4 v0a = inkling_ntload(reinterpret_cast<const uint4 *>(&tw_base[lane].values[rr][0]));
        const uint4 v1a = inkling_ntload(reinterpret_cast<const uint4 *>(&tw_base[lane].values[rr][4]));
        const __half sa = inkling_ntload(&tw_base[lane].scales[rr]);
        const uint4 v0b = inkling_ntload(reinterpret_cast<const uint4 *>(&tw_base[lane + 32].values[rr][0]));
        const uint4 v1b = inkling_ntload(reinterpret_cast<const uint4 *>(&tw_base[lane + 32].values[rr][4]));
        const __half sb = inkling_ntload(&tw_base[lane + 32].scales[rr]);
        uint4 v0c{}, v1c{};
        __half sc_h{};
        if (lane < 8) {
            v0c = inkling_ntload(reinterpret_cast<const uint4 *>(&tw_base[lane + 64].values[rr][0]));
            v1c = inkling_ntload(reinterpret_cast<const uint4 *>(&tw_base[lane + 64].values[rr][4]));
            sc_h = inkling_ntload(&tw_base[lane + 64].scales[rr]);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        float sum = dot32(v0a, v1a, sa, s_xlo[lane], s_xhi[lane], s_xsc[lane])
                  + dot32(v0b, v1b, sb, s_xlo[lane + 32], s_xhi[lane + 32], s_xsc[lane + 32]);
        if (lane < 8) {
            sum += dot32(v0c, v1c, sc_h, s_xlo[lane + 64], s_xhi[lane + 64], s_xsc[lane + 64]);
        }
        sum = wave_sum_dpp32(sum);
        if (lane == 0) {
            if (sum > best_v || (sum == best_v && row < best_i)) {
                best_v = sum;
                best_i = row;
            }
        }
    }
    if (lane == 0) {
        s_wmax[wave_id] = best_v;
        s_wbad[wave_id] = best_i;
    }
    lds_sync();
    if (wave_id == 0) {
        float gv = (lane < KWaves) ? s_wmax[lane] : -INFINITY;
        int32_t gi = (lane < KWaves) ? s_wbad[lane] : 0x7fffffff;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            const float ov = __shfl_xor(gv, d, 32);
            const int32_t oi = __shfl_xor(gi, d, 32);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0) out_tokens[tok] = (gi == 0x7fffffff) ? -1 : gi;
    }
}

struct TreeSettlePath {
    int32_t path_len;
    int32_t path[verify_tree_max_b];
};

__global__ __launch_bounds__(block) void settle_tree_rows(
        Slots slots, int base_pos, int count, const UndoVisit * undo_base, TreeSettlePath tsp) {
    const int i = blockIdx.x * block + threadIdx.x;
    const int il = blockIdx.y;
    const Slot & slot = slots.row[il];

    // 1. Compact accepted KV slots along ascending k = 0 .. path_len - 1 (path[k] >= k -> in-place safe!)
    for (int k = 0; k < tsp.path_len; ++k) {
        const int src_t = tsp.path[k];
        if (src_t == k) continue;
        const int dst_pos = base_pos + k;
        const int src_pos = base_pos + src_t;
        if (slot.kv_kind == kv_kind_q8) {
            const int dst_row = wrap_q8_row(dst_pos, slot.capacity);
            const int src_row = wrap_q8_row(src_pos, slot.capacity);
            const int p_toks = kv_q8_slot_page_tokens(slot.capacity);
            const size_t sc_off = size_t(p_toks) * kv_width;
            char * const dkp = slot.k_pages[uint32_t(dst_row) >> 11];
            char * const dvp = slot.v_pages[uint32_t(dst_row) >> 11];
            const char * const skp = slot.k_pages[uint32_t(src_row) >> 11];
            const char * const svp = slot.v_pages[uint32_t(src_row) >> 11];
            const int dip = dst_row & 2047;
            const int sip = src_row & 2047;
            if (i < 512) {
                reinterpret_cast<__half *>(dkp)[size_t(dip) * 512 + i] =
                    reinterpret_cast<const __half *>(skp)[size_t(sip) * 512 + i];
                reinterpret_cast<__half *>(dvp)[size_t(dip) * 512 + i] =
                    reinterpret_cast<const __half *>(svp)[size_t(sip) * 512 + i];
            } else if (i < 520) {
                const int kv_head = i - 512;
                reinterpret_cast<__half *>(dkp + sc_off)[size_t(kv_head) * p_toks + dip] =
                    reinterpret_cast<const __half *>(skp + sc_off)[size_t(kv_head) * p_toks + sip];
                reinterpret_cast<__half *>(dvp + sc_off)[size_t(kv_head) * p_toks + dip] =
                    reinterpret_cast<const __half *>(svp + sc_off)[size_t(kv_head) * p_toks + sip];
            }
        } else if (slot.kv_kind == kv_kind_q4) {
            const int dst_row = wrap_q8_row(dst_pos, slot.capacity);
            const int src_row = wrap_q8_row(src_pos, slot.capacity);
            char * const dkp = slot.k_pages[uint32_t(dst_row) >> 11];
            char * const dvp = slot.v_pages[uint32_t(dst_row) >> 11];
            const char * const skp = slot.k_pages[uint32_t(src_row) >> 11];
            const char * const svp = slot.v_pages[uint32_t(src_row) >> 11];
            const int dip = dst_row & 2047;
            const int sip = src_row & 2047;
            if (i < 256) {
                reinterpret_cast<__half *>(dkp)[size_t(dip) * 256 + i] =
                    reinterpret_cast<const __half *>(skp)[size_t(sip) * 256 + i];
                reinterpret_cast<__half *>(dvp)[size_t(dip) * 256 + i] =
                    reinterpret_cast<const __half *>(svp)[size_t(sip) * 256 + i];
            } else if (i < 288) {
                const int kv_head = (i - 256) >> 2;
                const int grp = (i - 256) & 3;
                reinterpret_cast<__half *>(dkp + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + dip) * 4 + grp] =
                    reinterpret_cast<const __half *>(skp + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + sip) * 4 + grp];
                reinterpret_cast<__half *>(dvp + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + dip) * 4 + grp] =
                    reinterpret_cast<const __half *>(svp + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + sip) * 4 + grp];
            }
        } else if (i < kv_width) {
            const size_t dcache = size_t(dst_pos % slot.capacity) * kv_width + i;
            const size_t scache = size_t(src_pos % slot.capacity) * kv_width + i;
            slot.k[dcache] = slot.k[scache];
            slot.v[dcache] = slot.v[scache];
        }
    }

    // 2. Restore overwritten KV slots for rejected tail indices t = path_len .. count - 1
    for (int t = tsp.path_len; t < count; ++t) {
        const int pos = base_pos + t;
        if (pos < slot.capacity) continue;
        const UndoVisit & undo = undo_base[size_t(t) * visits + il];
        if (slot.kv_kind == kv_kind_q8) {
            const int row_i = wrap_q8_row(pos, slot.capacity);
            const int in_page = row_i & 2047;
            const int p_toks = kv_q8_slot_page_tokens(slot.capacity);
            const size_t sc_off = size_t(p_toks) * kv_width;
            char * const kp = slot.k_pages[uint32_t(row_i) >> 11];
            char * const vp = slot.v_pages[uint32_t(row_i) >> 11];
            if (i < 512) {
                reinterpret_cast<__half *>(kp)[size_t(in_page) * 512 + i] = undo.key[i];
                reinterpret_cast<__half *>(vp)[size_t(in_page) * 512 + i] = undo.value[i];
            } else if (i < 520) {
                const int kv_head = i - 512;
                reinterpret_cast<__half *>(kp + sc_off)[size_t(kv_head) * p_toks + in_page] = undo.key[i];
                reinterpret_cast<__half *>(vp + sc_off)[size_t(kv_head) * p_toks + in_page] = undo.value[i];
            }
        } else if (slot.kv_kind == kv_kind_q4) {
            const int row_i = wrap_q8_row(pos, slot.capacity);
            const int in_page = row_i & 2047;
            char * const kp = slot.k_pages[uint32_t(row_i) >> 11];
            char * const vp = slot.v_pages[uint32_t(row_i) >> 11];
            if (i < 256) {
                reinterpret_cast<__half *>(kp)[size_t(in_page) * 256 + i] = undo.key[i];
                reinterpret_cast<__half *>(vp)[size_t(in_page) * 256 + i] = undo.value[i];
            } else if (i < 288) {
                const int kv_head = (i - 256) >> 2;
                const int grp = (i - 256) & 3;
                reinterpret_cast<__half *>(kp + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + in_page) * 4 + grp] = undo.key[i];
                reinterpret_cast<__half *>(vp + kv_q4_sc_offset)[(size_t(kv_head) * 2048 + in_page) * 4 + grp] = undo.value[i];
            }
        } else if (i < kv_width) {
            const size_t cache = size_t(pos % slot.capacity) * kv_width + i;
            slot.k[cache] = undo.key[i];
            slot.v[cache] = undo.value[i];
        }
    }

    // 3. Commit conv history for the last <=3 accepted nodes along tsp.path (pre-draft slots stay intact!)
    const int k_start = max(0, tsp.path_len - 3);
    for (int k = k_start; k < tsp.path_len; ++k) {
        const int src_t = tsp.path[k];
        const int row = (base_pos + k) % 3;
        const UndoVisit & undo = undo_base[size_t(src_t) * visits + il];
        if (i < kv_width) {
            slot.history[row * kv_width + i] = undo.k_conv[i];
            slot.history[(3 + row) * kv_width + i] = undo.v_conv[i];
        }
        slot.history[6 * kv_width + row * width + i] = undo.attn_conv[i];
        slot.history[6 * kv_width + (3 + row) * width + i] = undo.ffn_conv[i];
    }
}

__global__ __launch_bounds__(block) void compact_tree_aux(float * __restrict__ aux_features, TreeSettlePath tsp) {
    const int i = blockIdx.x * block + threadIdx.x;
    if (i >= 4 * width) return;
    for (int k = 0; k < tsp.path_len; ++k) {
        const int src_t = tsp.path[k];
        if (src_t != k) {
            aux_features[size_t(k) * (4 * width) + i] = aux_features[size_t(src_t) * (4 * width) + i];
        }
    }
}

} // namespace

#endif
