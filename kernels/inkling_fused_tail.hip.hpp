#pragma once

// Clean 168x256 (2 blocks/CU on 84 CUs, 2-deep prefetch) fused layer-tail kernels for gfx1100 decode.
// Included inside the anonymous namespace of inkling_decode.hip.cpp.

constexpr int fused_grid = 168;
constexpr int mega_run_grid = 216;
constexpr int fused_row_tiles = 144;

template<typename T>
__device__ __forceinline__ T inkling_ctrl_load(const T * p, bool nt) {
    return nt ? inkling_ntload(p) : inkling_gload(p);
}
constexpr int fused_intermediate = 1152;
constexpr int fused_routes = 8;
constexpr int fused_experts = 128;

struct FusedTailDesc {
    const Q8Tile16 * wo;
    const void * gate_up;
    const void * down;
    const float * gate_up_scale;
    const float * down_scale;
    const float * attn_conv;
    float * attn_hist;
    const float * ffn_conv;
    float * ffn_hist;
    float * block_dst;
    int32_t new_block;
    int32_t ffn_row_count;
    const float * ffn_rows[5];
    const float * ffn_query;
    const float * ffn_gamma;
    const _Float16 * router_f16;
    const int8_t * router_q8_q;
    const __half * router_q8_sc;
    const float * router_bias;
    const inkling_next_read * next_read;
    Scratch * scratch;
    float epsilon;
    const _Float16 * ctrl_msg_f16;
    const float * ctrl_msg_partial;
    const int8_t * ctrl_down_q8_q;
    const __half * ctrl_down_q8_sc;
    const int8_t * ctrl_gain_q8_q;
    const __half * ctrl_gain_q8_sc;
    const int8_t * ctrl_forget_q8_q;
    const __half * ctrl_forget_q8_sc;
    const float * ctrl_norm;
    const _Float16 * next_ctrl_msg_f16;
    const float * next_ctrl_msg_partial;
    const int8_t * next_ctrl_down_q8_q;
    const __half * next_ctrl_down_q8_sc;
    const int8_t * next_ctrl_gain_q8_q;
    const __half * next_ctrl_gain_q8_sc;
    const int8_t * next_ctrl_forget_q8_q;
    const __half * next_ctrl_forget_q8_sc;
    const float * next_ctrl_norm;
    int32_t next_mode;
    int32_t wo_cached;
    int32_t router_nt;
};

struct FusedIQ4Raw {
    uint4 v;
    __half sc;
};

struct FusedNVFP4Raw {
    uint4 v;
    uint16_t sc_pair;
};

struct FusedQ5KRaw {
    uint4 v;
    uint2 meta;
};

struct FusedQ8Raw {
    uint4 v0;
    uint4 v1;
    __half sc;
};

struct FusedQ8ActVgpr {
    uint4 qlo;
    uint4 qhi;
    float scale;
};

__device__ __forceinline__ FusedQ8ActVgpr fused_load_act_vgpr(const InklingQ8Act * __restrict__ p) {
    return {
        inkling_gload(reinterpret_cast<const uint4 *>(&p->q[0])),
        inkling_gload(reinterpret_cast<const uint4 *>(&p->q[4])),
        inkling_gload(&p->scale)
    };
}

template<class TileQuant>
struct FusedTileRawSelector;

template<>
struct FusedTileRawSelector<MegaIQ4Tile16> {
    using type = FusedIQ4Raw;
};

template<>
struct FusedTileRawSelector<MegaNVFP4Tile16> {
    using type = FusedNVFP4Raw;
};

template<>
struct FusedTileRawSelector<MegaQ5KTile16> {
    using type = FusedQ5KRaw;
};

template<>
struct FusedTileRawSelector<Q8Tile16> {
    using type = FusedQ8Raw;
};

template<bool NonTemporal = false>
__device__ __forceinline__ FusedIQ4Raw fused_load_tile_uni(
        const MegaIQ4Tile16 * __restrict__ p, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(p);
    return {
        NonTemporal ? inkling_ntload(reinterpret_cast<const uint4 *>(base + v_off))
                    : inkling_gload(reinterpret_cast<const uint4 *>(base + v_off)),
        NonTemporal ? inkling_ntload(reinterpret_cast<const __half *>(base + s_off))
                    : inkling_gload(reinterpret_cast<const __half *>(base + s_off))
    };
}

template<bool NonTemporal = false>
__device__ __forceinline__ FusedNVFP4Raw fused_load_tile_uni(
        const MegaNVFP4Tile16 * __restrict__ p, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(p);
    return {
        NonTemporal ? inkling_ntload(reinterpret_cast<const uint4 *>(base + v_off))
                    : inkling_gload(reinterpret_cast<const uint4 *>(base + v_off)),
        NonTemporal ? inkling_ntload(reinterpret_cast<const uint16_t *>(base + s_off))
                    : inkling_gload(reinterpret_cast<const uint16_t *>(base + s_off))
    };
}

template<bool NonTemporal = false>
__device__ __forceinline__ FusedQ5KRaw fused_load_tile_uni(
        const MegaQ5KTile16 * __restrict__ p, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(p);
    return {
        NonTemporal ? inkling_ntload(reinterpret_cast<const uint4 *>(base + v_off))
                    : inkling_gload(reinterpret_cast<const uint4 *>(base + v_off)),
        NonTemporal ? inkling_ntload(reinterpret_cast<const uint2 *>(base + s_off))
                    : inkling_gload(reinterpret_cast<const uint2 *>(base + s_off))
    };
}

template<bool NonTemporal = false>
__device__ __forceinline__ FusedQ8Raw fused_load_tile_uni(
        const Q8Tile16 * __restrict__ p, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(p);
    return {
        NonTemporal ? inkling_ntload(reinterpret_cast<const uint4 *>(base + v_off))
                    : inkling_gload(reinterpret_cast<const uint4 *>(base + v_off)),
        NonTemporal ? inkling_ntload(reinterpret_cast<const uint4 *>(base + v_off + 16))
                    : inkling_gload(reinterpret_cast<const uint4 *>(base + v_off + 16)),
        NonTemporal ? inkling_ntload(reinterpret_cast<const __half *>(base + s_off))
                    : inkling_gload(reinterpret_cast<const __half *>(base + s_off))
    };
}

__device__ __forceinline__ float fused_eval_tile(
        const FusedIQ4Raw & raw, const Q8ActUniform & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.x), xb.q[0], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.x >> 4), xb.q[4], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.y), xb.q[1], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.y >> 4), xb.q[5], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.z), xb.q[2], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.z >> 4), xb.q[6], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.w), xb.q[3], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.w >> 4), xb.q[7], acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float fused_eval_tile(
        const FusedQ8Raw & raw, const Q8ActUniform & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(raw.v0.x, xb.q[0], acc);
    acc = inkling_sudot4(raw.v0.y, xb.q[1], acc);
    acc = inkling_sudot4(raw.v0.z, xb.q[2], acc);
    acc = inkling_sudot4(raw.v0.w, xb.q[3], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(raw.v1.x, xb.q[4], acc);
    acc = inkling_sudot4(raw.v1.y, xb.q[5], acc);
    acc = inkling_sudot4(raw.v1.z, xb.q[6], acc);
    acc = inkling_sudot4(raw.v1.w, xb.q[7], acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float fused_eval_tile_vgpr(
        const FusedIQ4Raw & raw, const FusedQ8ActVgpr & xv) {
    int32_t acc = 0;
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.x), xv.qlo.x, acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.x >> 4), xv.qhi.x, acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.y), xv.qlo.y, acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.y >> 4), xv.qhi.y, acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.z), xv.qlo.z, acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.z >> 4), xv.qhi.z, acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.w), xv.qlo.w, acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.w >> 4), xv.qhi.w, acc);
    return (__half2float(raw.sc) * xv.scale) * float(acc);
}

__device__ __forceinline__ float fused_eval_tile_vgpr(
        const FusedNVFP4Raw & raw, const FusedQ8ActVgpr & xv) {
    int32_t acc_lo = 0;
    int32_t acc_hi = 0;
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.x), xv.qlo.x, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.x >> 4), xv.qhi.x, acc_hi);
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.y), xv.qlo.y, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.y >> 4), xv.qhi.y, acc_hi);
    const float d_lo = mega_ue4m3_to_f32(raw.sc_pair & 0xFFu);
    const float d_hi = mega_ue4m3_to_f32(raw.sc_pair >> 8);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.z), xv.qlo.z, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.z >> 4), xv.qhi.z, acc_hi);
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.w), xv.qlo.w, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.w >> 4), xv.qhi.w, acc_hi);
    return fmaf(float(acc_lo), d_lo, float(acc_hi) * d_hi) * xv.scale;
}

__device__ __forceinline__ float fused_eval_tile_vgpr(
        const FusedQ5KRaw & raw, const FusedQ8ActVgpr & xv) {
    const uint32_t qh = raw.meta.x;
    int32_t acc = 0;
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.x, qh), xv.qlo.x, acc);
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.x >> 4, qh >> 16), xv.qhi.x, acc);
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.y, qh >> 4), xv.qlo.y, acc);
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.y >> 4, qh >> 20), xv.qhi.y, acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.z, qh >> 8), xv.qlo.z, acc);
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.z >> 4, qh >> 24), xv.qhi.z, acc);
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.w, qh >> 12), xv.qlo.w, acc);
    acc = inkling_sudot4(mega_q5k_unpack_4(raw.v.w >> 4, qh >> 28), xv.qhi.w, acc);
    int32_t sx = 0;
    sx = inkling_sudot4(0x01010101u, xv.qlo.x, sx);
    sx = inkling_sudot4(0x01010101u, xv.qlo.y, sx);
    sx = inkling_sudot4(0x01010101u, xv.qlo.z, sx);
    sx = inkling_sudot4(0x01010101u, xv.qlo.w, sx);
    sx = inkling_sudot4(0x01010101u, xv.qhi.x, sx);
    sx = inkling_sudot4(0x01010101u, xv.qhi.y, sx);
    sx = inkling_sudot4(0x01010101u, xv.qhi.z, sx);
    sx = inkling_sudot4(0x01010101u, xv.qhi.w, sx);
    Half2 dm_v;
    __builtin_memcpy(&dm_v, &raw.meta.y, 4);
    return fmaf(float(acc), float(dm_v[0]), float(sx) * float(dm_v[1])) * xv.scale;
}

__device__ __forceinline__ float fused_eval_tile_vgpr(
        const FusedQ8Raw & raw, const FusedQ8ActVgpr & xv) {
    int32_t acc = 0;
    acc = inkling_sudot4(raw.v0.x, xv.qlo.x, acc);
    acc = inkling_sudot4(raw.v0.y, xv.qlo.y, acc);
    acc = inkling_sudot4(raw.v0.z, xv.qlo.z, acc);
    acc = inkling_sudot4(raw.v0.w, xv.qlo.w, acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(raw.v1.x, xv.qhi.x, acc);
    acc = inkling_sudot4(raw.v1.y, xv.qhi.y, acc);
    acc = inkling_sudot4(raw.v1.z, xv.qhi.z, acc);
    acc = inkling_sudot4(raw.v1.w, xv.qhi.w, acc);
    return (__half2float(raw.sc) * xv.scale) * float(acc);
}

template<class RawTile>
__device__ __forceinline__ float fused_eval_tile_vgpr_lut(
        const RawTile & raw, const FusedQ8ActVgpr & xv, const float * __restrict__) {
    return fused_eval_tile_vgpr(raw, xv);
}

__device__ __forceinline__ int wgp_bal_bid_216(int bid) {
    const int slot = bid / 42;
    const int wgp = bid - slot * 42;
    return (wgp >= 6) ? (slot * 36 + (wgp - 6)) : (180 + slot * 6 + wgp);
}

__device__ __forceinline__ float fused_eval_tile_vgpr_lut(
        const FusedNVFP4Raw & raw, const FusedQ8ActVgpr & xv, const float * __restrict__ ue4m3_lut) {
    int32_t acc_lo = 0;
    int32_t acc_hi = 0;
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.x), xv.qlo.x, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.x >> 4), xv.qhi.x, acc_hi);
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.y), xv.qlo.y, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.y >> 4), xv.qhi.y, acc_hi);
    const float d_lo = ue4m3_lut[raw.sc_pair & 0x7Fu];
    const float d_hi = ue4m3_lut[(raw.sc_pair >> 8) & 0x7Fu];
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.z), xv.qlo.z, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.z >> 4), xv.qhi.z, acc_hi);
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.w), xv.qlo.w, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.w >> 4), xv.qhi.w, acc_hi);
    return fmaf(float(acc_lo), d_lo, float(acc_hi) * d_hi) * xv.scale;
}

__device__ __forceinline__ float fused_eval_tile_sel(
        const FusedIQ4Raw & raw, const Q8ActUniform & x0, const Q8ActUniform & x1, int sel) {
    int32_t acc = 0;
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.x & 0x0f0f0f0fu), sel ? x1.q[0] : x0.q[0], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.x >> 4) & 0x0f0f0f0fu), sel ? x1.q[4] : x0.q[4], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.y & 0x0f0f0f0fu), sel ? x1.q[1] : x0.q[1], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.y >> 4) & 0x0f0f0f0fu), sel ? x1.q[5] : x0.q[5], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.z & 0x0f0f0f0fu), sel ? x1.q[2] : x0.q[2], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.z >> 4) & 0x0f0f0f0fu), sel ? x1.q[6] : x0.q[6], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.w & 0x0f0f0f0fu), sel ? x1.q[3] : x0.q[3], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.w >> 4) & 0x0f0f0f0fu), sel ? x1.q[7] : x0.q[7], acc);
    return (__half2float(raw.sc) * (sel ? x1.scale : x0.scale)) * float(acc);
}

__device__ __forceinline__ float fused_eval_tile_sel(
        const FusedQ8Raw & raw, const Q8ActUniform & x0, const Q8ActUniform & x1, int sel) {
    int32_t acc = 0;
    acc = inkling_sudot4(raw.v0.x, sel ? x1.q[0] : x0.q[0], acc);
    acc = inkling_sudot4(raw.v0.y, sel ? x1.q[1] : x0.q[1], acc);
    acc = inkling_sudot4(raw.v0.z, sel ? x1.q[2] : x0.q[2], acc);
    acc = inkling_sudot4(raw.v0.w, sel ? x1.q[3] : x0.q[3], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(raw.v1.x, sel ? x1.q[4] : x0.q[4], acc);
    acc = inkling_sudot4(raw.v1.y, sel ? x1.q[5] : x0.q[5], acc);
    acc = inkling_sudot4(raw.v1.z, sel ? x1.q[6] : x0.q[6], acc);
    acc = inkling_sudot4(raw.v1.w, sel ? x1.q[7] : x0.q[7], acc);
    return (__half2float(raw.sc) * (sel ? x1.scale : x0.scale)) * float(acc);
}

__device__ __forceinline__ float fused_post_conv(
        float val, int row, const float * __restrict__ conv, float * __restrict__ history, int pos) {
    const float r0 = 3 <= pos ? history[((pos - 3) % 3) * width + row] : 0.0f;
    const float r1 = 2 <= pos ? history[((pos - 2) % 3) * width + row] : 0.0f;
    const float r2 = 1 <= pos ? history[((pos - 1) % 3) * width + row] : 0.0f;
    history[(pos % 3) * width + row] = val;
    const float4 taps = reinterpret_cast<const float4 *>(conv)[row];
    float csum = fmaf(r0, taps.x, 0.0f);
    csum = fmaf(r1, taps.y, csum);
    csum = fmaf(r2, taps.z, csum);
    csum = fmaf(val, taps.w, csum);
    return (csum + val) * 0.4472135954999579f;
}

__device__ __forceinline__ void fused_router_top8_lds(
        const float * __restrict__ probs, const float * __restrict__ scores,
        int * __restrict__ s_experts, float * __restrict__ s_coeffs,
        inkling_expert_group * __restrict__ g_groups, float * __restrict__ g_coeffs,
        int lane, bool write_global) {
    float p0 = probs[lane],      sc0 = scores[lane];
    float p1 = probs[lane + 32], sc1 = scores[lane + 32];
    float p2 = probs[lane + 64], sc2 = scores[lane + 64];
    float p3 = probs[lane + 96], sc3 = scores[lane + 96];
    float sel_p[fused_routes];
    float total = 0.0f;
    #pragma nounroll
    for (int r = 0; r < fused_routes; ++r) {
        float best_sc = sc0;
        int best_id = lane;
        {
            const int e1 = lane + 32;
            const bool t1 = (sc1 > best_sc) | ((sc1 == best_sc) & (e1 < best_id));
            best_sc = t1 ? sc1 : best_sc;
            best_id = t1 ? e1 : best_id;
            const int e2 = lane + 64;
            const bool t2 = (sc2 > best_sc) | ((sc2 == best_sc) & (e2 < best_id));
            best_sc = t2 ? sc2 : best_sc;
            best_id = t2 ? e2 : best_id;
            const int e3 = lane + 96;
            const bool t3 = (sc3 > best_sc) | ((sc3 == best_sc) & (e3 < best_id));
            best_sc = t3 ? sc3 : best_sc;
            best_id = t3 ? e3 : best_id;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        {
            const float osc = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_sc), 0xb1, 0xf, 0xf, true));
            const int oid = __builtin_amdgcn_mov_dpp(best_id, 0xb1, 0xf, 0xf, true);
            const bool tk = (osc > best_sc) | ((osc == best_sc) & (oid < best_id));
            best_sc = tk ? osc : best_sc;
            best_id = tk ? oid : best_id;
        }
        {
            const float osc = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_sc), 0x4e, 0xf, 0xf, true));
            const int oid = __builtin_amdgcn_mov_dpp(best_id, 0x4e, 0xf, 0xf, true);
            const bool tk = (osc > best_sc) | ((osc == best_sc) & (oid < best_id));
            best_sc = tk ? osc : best_sc;
            best_id = tk ? oid : best_id;
        }
        {
            const float osc = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_sc), 0x114, 0xf, 0xf, true));
            const int oid = __builtin_amdgcn_mov_dpp(best_id, 0x114, 0xf, 0xf, true);
            const bool tk = (osc > best_sc) | ((osc == best_sc) & (oid < best_id));
            best_sc = tk ? osc : best_sc;
            best_id = tk ? oid : best_id;
        }
        {
            const float osc = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(best_sc), 0x118, 0xf, 0xf, true));
            const int oid = __builtin_amdgcn_mov_dpp(best_id, 0x118, 0xf, 0xf, true);
            const bool tk = (osc > best_sc) | ((osc == best_sc) & (oid < best_id));
            best_sc = tk ? osc : best_sc;
            best_id = tk ? oid : best_id;
        }
        {
            const int isc = __float_as_int(best_sc);
            const float r0_sc = __int_as_float(__builtin_amdgcn_readlane(isc, 15));
            const int r0_id = __builtin_amdgcn_readlane(best_id, 15);
            const float r1_sc = __int_as_float(__builtin_amdgcn_readlane(isc, 31));
            const int r1_id = __builtin_amdgcn_readlane(best_id, 31);
            const bool tk = (r1_sc > r0_sc) | ((r1_sc == r0_sc) & (r1_id < r0_id));
            best_id = tk ? r1_id : r0_id;
        }
#else
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const float other_sc = __shfl_xor(best_sc, delta, 32);
            const int other_id = __shfl_xor(best_id, delta, 32);
            if (other_sc > best_sc || (other_sc == best_sc && other_id < best_id)) {
                best_sc = other_sc;
                best_id = other_id;
            }
        }
#endif
        const int win_lane = best_id & 31;
        const int win_k = best_id >> 5;
        const float p_k = (win_k == 0) ? p0 : ((win_k == 1) ? p1 : ((win_k == 2) ? p2 : p3));
#if defined(__HIP_DEVICE_COMPILE__)
        const float win_p = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(p_k), win_lane));
#else
        const float win_p = __shfl(p_k, win_lane, 32);
#endif
        const bool match = (lane == win_lane);
        sc0 = (match && win_k == 0) ? -INFINITY : sc0;
        sc1 = (match && win_k == 1) ? -INFINITY : sc1;
        sc2 = (match && win_k == 2) ? -INFINITY : sc2;
        sc3 = (match && win_k == 3) ? -INFINITY : sc3;
        if (lane == 0) {
            s_experts[r] = best_id;
            if (write_global) g_groups[r] = inkling_expert_group{best_id, 1, {r, 0, 0, 0}};
            sel_p[r] = win_p;
            total += win_p;
        }
    }
    if (lane == 0) {
        const float scale = 8.0f / (total + 1e-20f);
        #pragma unroll
        for (int r = 0; r < fused_routes; ++r) {
            const float c = sel_p[r] * scale;
            s_coeffs[r] = c;
            if (write_global) g_coeffs[r] = c;
        }
    }
}

__device__ __forceinline__ float wave_sum_dpp8_dec(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
    return v;
#else
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
#endif
}

__device__ __forceinline__ float wave_sum_dpp4_dec(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, true));
    return v;
#else
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    return v;
#endif
}

__device__ __forceinline__ float fast_tanh_dec(float x) {
    const float e = __expf(-2.0f * fabsf(x));
    return copysignf((1.0f - e) / (1.0f + e), x);
}

__device__ __forceinline__ float dot_q8_u2_f4x2(
        uint2 wq, float scale, float4 x0, float4 x1, float acc) {
    float s = float(inkling_sbfe_i8<0>(wq.x)) * x0.x;
    s = fmaf(float(inkling_sbfe_i8<8>(wq.x)), x0.y, s);
    s = fmaf(float(inkling_sbfe_i8<16>(wq.x)), x0.z, s);
    s = fmaf(float(inkling_sbfe_i8<24>(wq.x)), x0.w, s);
    s = fmaf(float(inkling_sbfe_i8<0>(wq.y)), x1.x, s);
    s = fmaf(float(inkling_sbfe_i8<8>(wq.y)), x1.y, s);
    s = fmaf(float(inkling_sbfe_i8<16>(wq.y)), x1.z, s);
    s = fmaf(float(inkling_sbfe_i8<24>(wq.y)), x1.w, s);
    return fmaf(s, scale, acc);
}

__device__ __forceinline__ float dot_q8_u4_f4x4(
        uint4 wq, float scale, float4 x0, float4 x1, float4 x2, float4 x3, float acc) {
    float s = float(inkling_sbfe_i8<0>(wq.x)) * x0.x;
    s = fmaf(float(inkling_sbfe_i8<8>(wq.x)), x0.y, s);
    s = fmaf(float(inkling_sbfe_i8<16>(wq.x)), x0.z, s);
    s = fmaf(float(inkling_sbfe_i8<24>(wq.x)), x0.w, s);
    s = fmaf(float(inkling_sbfe_i8<0>(wq.y)), x1.x, s);
    s = fmaf(float(inkling_sbfe_i8<8>(wq.y)), x1.y, s);
    s = fmaf(float(inkling_sbfe_i8<16>(wq.y)), x1.z, s);
    s = fmaf(float(inkling_sbfe_i8<24>(wq.y)), x1.w, s);
    s = fmaf(float(inkling_sbfe_i8<0>(wq.z)), x2.x, s);
    s = fmaf(float(inkling_sbfe_i8<8>(wq.z)), x2.y, s);
    s = fmaf(float(inkling_sbfe_i8<16>(wq.z)), x2.z, s);
    s = fmaf(float(inkling_sbfe_i8<24>(wq.z)), x2.w, s);
    s = fmaf(float(inkling_sbfe_i8<0>(wq.w)), x3.x, s);
    s = fmaf(float(inkling_sbfe_i8<8>(wq.w)), x3.y, s);
    s = fmaf(float(inkling_sbfe_i8<16>(wq.w)), x3.z, s);
    s = fmaf(float(inkling_sbfe_i8<24>(wq.w)), x3.w, s);
    return fmaf(s, scale, acc);
}

__device__ __forceinline__ float dot_f16_u4_f4x2(
        uint4 wu, float4 x0, float4 x1, float acc) {
    InklingHalf2 h[4];
    __builtin_memcpy(h, &wu, 16);
    acc = fmaf(float(h[0][0]), x0.x, acc);
    acc = fmaf(float(h[0][1]), x0.y, acc);
    acc = fmaf(float(h[1][0]), x0.z, acc);
    acc = fmaf(float(h[1][1]), x0.w, acc);
    acc = fmaf(float(h[2][0]), x1.x, acc);
    acc = fmaf(float(h[2][1]), x1.y, acc);
    acc = fmaf(float(h[3][0]), x1.z, acc);
    acc = fmaf(float(h[3][1]), x1.w, acc);
    return acc;
}

__device__ __forceinline__ void fused_router_compute_logit(
        const FusedTailDesc * __restrict__ d, int bid, int tid, int wave_id, int lane,
        const float * __restrict__ ag_f32, float inv, float * __restrict__ reduce,
        float * __restrict__ router_probs, float * __restrict__ router_scores) {
    const float4 * __restrict__ ag4 = reinterpret_cast<const float4 *>(ag_f32);
    float acc = 0.0f;
    if (d->router_f16) {
        if (tid < 144) {
            const uint4 * __restrict__ r_f16 = reinterpret_cast<const uint4 *>(d->router_f16 + size_t(bid) * width);
            const uint4 w0 = inkling_gload(r_f16 + tid);
            const uint4 w1 = inkling_gload(r_f16 + tid + 144);
            acc = dot_f16_u4_f4x2(w0, ag4[tid * 2 + 0], ag4[tid * 2 + 1], 0.0f);
            acc = dot_f16_u4_f4x2(w1, ag4[(tid + 144) * 2 + 0], ag4[(tid + 144) * 2 + 1], acc);
        }
    } else {
        if (tid < 144) {
            const bool r_nt = (readfirst_dec_i(d->router_nt) != 0);
            const uint4 * __restrict__ r_q4 = reinterpret_cast<const uint4 *>(d->router_q8_q + size_t(bid) * width);
            const __half * __restrict__ r_sc = d->router_q8_sc + size_t(bid) * (width / 32);
            const uint4 wq = inkling_ctrl_load(r_q4 + tid, r_nt);
            const __half sc = inkling_ctrl_load(r_sc + (tid >> 1), r_nt);
            acc = dot_q8_u4_f4x4(wq, __half2float(sc),
                ag4[tid * 4 + 0], ag4[tid * 4 + 1], ag4[tid * 4 + 2], ag4[tid * 4 + 3], 0.0f);
        }
    }
    if (wave_id < 5) {
        acc = wave_sum_dpp32(acc);
        if (lane == 0) reduce[wave_id] = acc;
    }
    lds_sync();
    if (tid == 0) {
        const float total = ((reduce[0] + reduce[1]) + (reduce[2] + reduce[3])) + reduce[4];
        const float logit = total * inv;
        const float prob = 1.0f / (1.0f + exp2f(-logit * 1.4426950408889634f));
        router_probs[bid] = prob;
        router_scores[bid] = prob + d->router_bias[bid];
    }
}

__device__ __forceinline__ void fused_router_compute_logit_q8_ovl(
        const FusedTailDesc * __restrict__ d, int bid, int tid, int wave_id, int lane,
        const InklingQ8Act * __restrict__ x_q8, const float * __restrict__ dr_out_sq, float eps,
        float * __restrict__ rms3_out, float * __restrict__ reduce,
        float * __restrict__ router_probs, float * __restrict__ router_scores) {
    float acc = 0.0f;
    if (tid < 144) {
        const bool r_nt = (readfirst_dec_i(d->router_nt) != 0);
        const int kb = tid >> 1;
        const int hq = tid & 1;
        const uint4 * __restrict__ r_q4 = reinterpret_cast<const uint4 *>(d->router_q8_q + size_t(bid) * width);
        const __half * __restrict__ r_sc = d->router_q8_sc + size_t(bid) * (width / 32);
        const uint4 wq = inkling_ctrl_load(r_q4 + tid, r_nt);
        const float wsc = __half2float(inkling_ctrl_load(r_sc + kb, r_nt));
        const uint4 xq = inkling_gload(reinterpret_cast<const uint4 *>(&x_q8[kb].q[hq * 4]));
        const float xsc = x_q8[kb].scale;
        int32_t dot = inkling_sudot4(wq.x, xq.x, 0);
        dot = inkling_sudot4(wq.y, xq.y, dot);
        dot = inkling_sudot4(wq.z, xq.z, dot);
        dot = inkling_sudot4(wq.w, xq.w, dot);
        acc = float(dot) * (wsc * xsc);
    }
    if (wave_id < 5) {
        acc = wave_sum_dpp32(acc);
        if (lane == 0) reduce[wave_id] = acc;
    } else if (wave_id == 5) {
        float p_sq = dr_out_sq[lane] + dr_out_sq[32 + lane];
        if (lane < 8) p_sq += dr_out_sq[64 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
        if (lane == 0) {
            reduce[5] = inv;
            if (bid == 0 && rms3_out) *rms3_out = inv;
        }
    }
    lds_sync();
    if (tid == 0) {
        const float total = ((reduce[0] + reduce[1]) + (reduce[2] + reduce[3])) + reduce[4];
        const float logit = total * reduce[5];
        const float prob = 1.0f / (1.0f + exp2f(-logit * 1.4426950408889634f));
        router_probs[bid] = prob;
        router_scores[bid] = prob + d->router_bias[bid];
    }
}

union FusedTailShared {
    struct { float partials[8][16]; } wo;
    struct {
        float reduce[8];
        float inv[5];
        float w[5];
    } ffn;
    struct {
        float reduce[8];
        float inv[5];
        float w[5];
        float gv[32];
        float fv[32];
    } lffn;
    struct {
        float reduce[8];
        float inv_x[3];
        float inv[5];
        float w[3][5];
        float gv[3][32];
        float fv[3][32];
    } lattn;
    struct {
        alignas(16) uint4 x_q[width / 32][2];
        float x_sc[width / 32];
        float partials[2][4][32];
    } gu;
    struct {
        float partials[8][16];
    } dn;
    struct {
        float inv[5];
        float w[3][5];
    } nr;
};

template<bool SaveToLds, bool NtWo = false>
__device__ __forceinline__ void fused_wo_stage(
        const FusedTailDesc * __restrict__ d, InputStep step, int bid,
        FusedTailShared & smem, float * __restrict__ s_res_next, float * __restrict__ s_res0,
        int salt) {
    if (bid >= fused_row_tiles) return;
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int k_blocks = q_width / 32; // 96
    Scratch * __restrict__ s = d->scratch;
    const Q8Tile16 * __restrict__ tiles = d->wo + size_t(bid) * k_blocks;
    float sum;
    if constexpr (NtWo) {
        if (readfirst_dec_i(d->wo_cached) != 0) {
            sum = dot_q8_tile16_range_pipelined<8, k_blocks, false>(tiles, s->attn_q8, k_blocks, wave_id, lane, r, hq);
        } else {
            sum = dot_q8_tile16_range_pipelined<8, k_blocks, true>(tiles, s->attn_q8, k_blocks, wave_id, lane, r, hq);
        }
    } else {
        sum = dot_q8_tile16_range_pipelined<8, k_blocks, false>(tiles, s->attn_q8, k_blocks, wave_id, lane, r, hq);
    }
    sum = wave_xor1_add_dec(sum);
    if (hq == 0) smem.wo.partials[wave_id][r] = sum;
    lds_sync();
    if (wave_id == 0 && hq == 0) {
        const int row = bid * 16 + r;
        const int pos = readfirst_dec_i(step.position());
        const float total = ((smem.wo.partials[0][r] + smem.wo.partials[1][r])
                           + (smem.wo.partials[2][r] + smem.wo.partials[3][r]))
                          + ((smem.wo.partials[4][r] + smem.wo.partials[5][r])
                           + (smem.wo.partials[6][r] + smem.wo.partials[7][r]));
        const float res0 = s->residual[0][row];
        if (d->new_block && d->block_dst) d->block_dst[row] = res0;
        const float cval = fused_post_conv(total, row, d->attn_conv, d->attn_hist, pos);
        const float res_next = d->new_block ? cval : (cval + res0);
        s->residual[1][row] = res_next;
        if constexpr (SaveToLds) {
            s_res_next[r] = res_next;
            s_res0[r] = res0;
        }
    }
    if constexpr (SaveToLds) lds_sync();
}

template<int GridN = fused_grid>
__device__ __forceinline__ bool fused_ffn_read_router_stage(
        const FusedTailDesc * __restrict__ d, int bid,
        FusedTailShared & smem, const float * __restrict__ s_res_next, const float * __restrict__ s_res0,
        int * __restrict__ s_experts, float * __restrict__ s_coeffs,
        int salt, bool xr = false) {
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int idx16 = bid * 16 + lane;
    Scratch * __restrict__ s = d->scratch;
    float * __restrict__ ag_f32 = &s->dr_blend[0][0];
    float * __restrict__ dr_sq = &s->dr_sq[0][0];
    float * __restrict__ dr_dot = &s->dr_dot[0][0][0];
    float * __restrict__ dr_out_sq = &s->dr_out_sq[0][0];
    const float * __restrict__ query = d->ffn_query;
    const float * __restrict__ gamma = d->ffn_gamma;
    const int row_count = readfirst_dec_i(d->ffn_row_count);
    const float eps = d->epsilon;

    if (!query) {
        if (bid < fused_row_tiles && wave_id == 0) {
            const float v = (lane < 16) ? s_res_next[lane] : 0.0f;
            if (lane < 16) ag_f32[idx16] = v * gamma[idx16];
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[bid] = sq;
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        xray_mark(s, xr, 6);
        if (bid < 137) {
            float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
            if (lane < 16) p_sq += dr_out_sq[128 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
            if (bid == 0 && tid == 0) s->rms[3] = 1.0f;
            if (bid < fused_experts) {
                fused_router_compute_logit(d, bid, tid, wave_id, lane, ag_f32, inv, smem.ffn.reduce,
                    s->router_logits, s->ctrl_sq[0]);
            } else {
                const int kb = (bid - fused_experts) * 8 + wave_id;
                const int idx32 = kb * 32 + lane;
                const float val = ag_f32[idx32] * inv;
                inkling_quantize_wave_q8(val, s->input_q8[3][kb], lane);
            }
        }
    } else {
        if (bid < fused_row_tiles && wave_id < row_count) {
            float v = 0.0f;
            float qv = 0.0f;
            if (lane < 16) {
                if (wave_id == row_count - 1) {
                    v = s_res_next[lane];
                } else if (d->new_block && wave_id == 0) {
                    v = s_res0[lane];
                } else {
                    v = d->ffn_rows[wave_id][idx16];
                }
                qv = query[idx16];
            }
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * qv);
            if (lane == 0) {
                dr_sq[wave_id * 144 + bid] = sq;
                dr_dot[wave_id * 144 + bid] = dq;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        xray_mark(s, xr, 6);

        // Scale-invariant Q8 quantization directly into input_q8[3] (72 blocks x 32 lanes, ZERO ag_f32!)
        if (bid < 72) {
            if (wave_id < row_count) {
                const float * __restrict__ sq_row = dr_sq + wave_id * 144;
                const float * __restrict__ dq_row = dr_dot + wave_id * 144;
                float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
                float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                if (lane < 16) {
                    sq_p += sq_row[128 + lane];
                    dq_p += dq_row[128 + lane];
                }
                const float inv_r = rsqrtf(wave_sum_dpp32(sq_p) / width + eps);
                const float dq_r = wave_sum_dpp32(dq_p);
                if (lane == 0) {
                    smem.ffn.inv[wave_id] = inv_r;
                    smem.ffn.w[wave_id] = dq_r * inv_r / 48.0f;
                }
            }
            lds_sync();
            if (wave_id == 0) {
                const float sw0 = smem.ffn.w[0];
                const float sw1 = (row_count > 1) ? smem.ffn.w[1] : -INFINITY;
                const float sw2 = (row_count > 2) ? smem.ffn.w[2] : -INFINITY;
                const float sw3 = (row_count > 3) ? smem.ffn.w[3] : -INFINITY;
                const float sw4 = (row_count > 4) ? smem.ffn.w[4] : -INFINITY;
                const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
                constexpr float log2e = 1.4426950408889634f;
                const float w0 = exp2f((sw0 - top) * log2e);
                const float w1 = (row_count > 1) ? exp2f((sw1 - top) * log2e) : 0.0f;
                const float w2 = (row_count > 2) ? exp2f((sw2 - top) * log2e) : 0.0f;
                const float w3 = (row_count > 3) ? exp2f((sw3 - top) * log2e) : 0.0f;
                const float w4 = (row_count > 4) ? exp2f((sw4 - top) * log2e) : 0.0f;
                const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
                const int idx32 = bid * 32 + lane;
                const float * __restrict__ r0 = d->ffn_rows[0];
                const float * __restrict__ r1 = (row_count > 1) ? d->ffn_rows[1] : r0;
                const float * __restrict__ r2 = (row_count > 2) ? d->ffn_rows[2] : r0;
                const float * __restrict__ r3 = (row_count > 3) ? d->ffn_rows[3] : r0;
                const float * __restrict__ r4 = (row_count > 4) ? d->ffn_rows[4] : r0;
                const float v0 = inkling_gload(r0 + idx32);
                const float v1 = inkling_gload(r1 + idx32);
                const float v2 = inkling_gload(r2 + idx32);
                const float v3 = inkling_gload(r3 + idx32);
                const float v4 = inkling_gload(r4 + idx32);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                float a0 = (w0 * (smem.ffn.inv[0] * inv_tot)) * v0;
                if (row_count > 1) a0 = fmaf(w1 * (smem.ffn.inv[1] * inv_tot), v1, a0);
                if (row_count > 2) a0 = fmaf(w2 * (smem.ffn.inv[2] * inv_tot), v2, a0);
                if (row_count > 3) a0 = fmaf(w3 * (smem.ffn.inv[3] * inv_tot), v3, a0);
                if (row_count > 4) a0 = fmaf(w4 * (smem.ffn.inv[4] * inv_tot), v4, a0);
                const float sq0 = wave_sum_dpp32(a0 * a0);
                if (lane == 0) dr_out_sq[bid] = sq0;
                const float y = a0 * gamma[idx32];
                if (__builtin_expect(d->router_f16 != nullptr, 0)) ag_f32[idx32] = y;
                inkling_quantize_wave_q8(y, s->input_q8[3][bid], lane);
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        xray_mark(s, xr, 7);

        if (bid < fused_experts) {
            if (__builtin_expect(d->router_f16 != nullptr, 0)) {
                float p_sq = dr_out_sq[lane] + dr_out_sq[32 + lane];
                if (lane < 8) p_sq += dr_out_sq[64 + lane];
                const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
                if (bid == 0 && tid == 0) s->rms[3] = inv;
                fused_router_compute_logit(d, bid, tid, wave_id, lane, ag_f32, inv, smem.ffn.reduce,
                    s->router_logits, s->ctrl_sq[0]);
            } else {
                fused_router_compute_logit_q8_ovl(d, bid, tid, wave_id, lane, s->input_q8[3], dr_out_sq, eps,
                    &s->rms[3], smem.ffn.reduce, s->router_logits, s->ctrl_sq[0]);
            }
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
    if (wave_id == 0) {
        fused_router_top8_lds(s->router_logits, s->ctrl_sq[0], s_experts, s_coeffs, s->groups, s->weights, lane, bid == 0);
    }
    lds_sync();
    xray_mark(s, xr, 8);
    return true;
}

template<class TileQuant, bool NtMoe = false, bool DynamicGu = false, bool ApplyRms3 = false, int GridN = fused_grid>
__device__ __forceinline__ bool fused_gate_up_stage(
        const FusedTailDesc * __restrict__ d, int bid,
        FusedTailShared & smem, const int * __restrict__ s_experts, const float * __restrict__ s_ue4m3_lut, int salt,
        bool xr = false, int xr_slot = -1) {
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int is_up = readfirst_dec_i(wave_id >> 2);
    const int ks = readfirst_dec_i(wave_id & 3);
    const int lane = tid & 31;
    const int r = lane & 15;
    const int sub = lane >> 4;
    constexpr int k_blocks = width / 32; // 72
    constexpr size_t up_off = size_t(fused_intermediate / 16) * k_blocks;
    constexpr bool is_q8 = std::is_same_v<TileQuant, Q8Tile16>;
    constexpr bool is_q5k = std::is_same_v<TileQuant, MegaQ5KTile16>;
    constexpr uint32_t row_stride = is_q8 ? 32u : 16u;
    constexpr uint32_t sc_base = is_q8 ? 512u : 256u;
    constexpr uint32_t sc_stride = is_q5k ? 8u : 2u;
    const TileQuant * __restrict__ gu_base = static_cast<const TileQuant *>(d->gate_up);
    Scratch * __restrict__ s = d->scratch;

    // Cache input_q8[3] (2592 B) once into LDS; UE4M3 scales decoded inline via 5-op VALU (zero LDS bank conflicts).
    if (tid < k_blocks * 2) {
        const int kb = tid >> 1;
        const int hq = tid & 1;
        smem.gu.x_q[kb][hq] = inkling_gload(reinterpret_cast<const uint4 *>(&s->input_q8[3][kb].q[hq * 4]));
    } else if (tid < k_blocks * 3) {
        const int kb = tid - k_blocks * 2;
        const float x_inv = ApplyRms3 ? readfirst_dec_f(s->rms[3]) : 1.0f;
        smem.gu.x_sc[kb] = inkling_gload(&s->input_q8[3][kb].scale) * x_inv;
    }
    lds_sync();

    const int b_gu = (GridN == 216) ? readfirst_dec_i(wgp_bal_bid_216(bid)) : bid;
    #pragma nounroll
    for (int job = b_gu; job < 288; job += GridN) {
        const int m_tile32 = readfirst_dec_i(job >> 3);
        const int ej = readfirst_dec_i(job & 7);
        const int expert = readfirst_dec_i(s_experts[ej]);
        const TileQuant * __restrict__ rw =
            gu_base + (size_t(expert) * (2 * fused_intermediate / 16) + size_t(m_tile32) * 2) * k_blocks
            + (is_up ? up_off : 0);
        const uint32_t sub_bytes = sub ? uint32_t(k_blocks * sizeof(TileQuant)) : 0u;
        uint32_t v_off = sub_bytes + uint32_t(r) * row_stride;
        uint32_t s_off = sub_bytes + sc_base + uint32_t(r) * sc_stride;
        const TileQuant * __restrict__ wp = rw + ks;
        float sum = 0.0f;
        {
            auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            wp += 4;
            #pragma nounroll
            for (int it = 0; it < 8; ++it) {
                const int kA = it * 8 + ks;
                const int kB = kA + 4;
                const auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                wp += 4;
                const FusedQ8ActVgpr xA{smem.gu.x_q[kA][0], smem.gu.x_q[kA][1], smem.gu.x_sc[kA]};
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += fused_eval_tile_vgpr_lut(wA, xA, s_ue4m3_lut);
                wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                wp += 4;
                const FusedQ8ActVgpr xB{smem.gu.x_q[kB][0], smem.gu.x_q[kB][1], smem.gu.x_sc[kB]};
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += fused_eval_tile_vgpr_lut(wB, xB, s_ue4m3_lut);
#if defined(__HIP_DEVICE_COMPILE__)
                asm("" : "+v"(v_off), "+v"(s_off));
#endif
            }
            const auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            const FusedQ8ActVgpr xA{smem.gu.x_q[64 + ks][0], smem.gu.x_q[64 + ks][1], smem.gu.x_sc[64 + ks]};
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += fused_eval_tile_vgpr_lut(wA, xA, s_ue4m3_lut);
            const FusedQ8ActVgpr xB{smem.gu.x_q[68 + ks][0], smem.gu.x_q[68 + ks][1], smem.gu.x_sc[68 + ks]};
            sum += fused_eval_tile_vgpr_lut(wB, xB, s_ue4m3_lut);
        }
        smem.gu.partials[is_up][ks][lane] = sum;
        lds_sync();
        if (wave_id == 0) {
            const float g = (smem.gu.partials[0][0][lane] + smem.gu.partials[0][1][lane])
                          + (smem.gu.partials[0][2][lane] + smem.gu.partials[0][3][lane]);
            const float u = (smem.gu.partials[1][0][lane] + smem.gu.partials[1][1][lane])
                          + (smem.gu.partials[1][2][lane] + smem.gu.partials[1][3][lane]);
            if constexpr (std::is_same_v<TileQuant, MegaNVFP4Tile16>) {
                const float gs = d->gate_up_scale ? readfirst_dec_f(d->gate_up_scale[expert]) : 1.0f;
                inkling_quantize_wave_q8(mega_situ(g * gs, u * gs), s->hidden_q8[ej][m_tile32], lane);
            } else {
                inkling_quantize_wave_q8(mega_situ(g, u), s->hidden_q8[ej][m_tile32], lane);
            }
        }
        if (job + GridN < 288) lds_sync();
    }

    if (xr_slot >= 0) xray_mark(s, xr, xr_slot);
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
    if (xr_slot >= 0) xray_mark(s, xr, xr_slot + 1);
    return true;
}

template<class TileQuant, bool WritePrelude, bool NtMoe = false>
__device__ __forceinline__ void fused_down_stage(
        const FusedTailDesc * __restrict__ d, InputStep step, int bid,
        FusedTailShared & smem, const int * __restrict__ s_experts, const float * __restrict__ s_coeffs,
        const float * __restrict__ s_ue4m3_lut, float * __restrict__ s_res_out, int salt) {
    if (bid >= fused_row_tiles) return;
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    const int expert = readfirst_dec_i(s_experts[wave_id]);
    const float coeff = (std::is_same_v<TileQuant, MegaNVFP4Tile16> && d->down_scale)
        ? (s_coeffs[wave_id] * readfirst_dec_f(d->down_scale[expert])) : s_coeffs[wave_id];
    constexpr int k_blocks = fused_intermediate / 32; // 36
    constexpr bool is_q8 = std::is_same_v<TileQuant, Q8Tile16>;
    constexpr bool is_q5k = std::is_same_v<TileQuant, MegaQ5KTile16>;
    constexpr uint32_t row_stride = is_q8 ? 32u : 16u;
    constexpr uint32_t sc_base = is_q8 ? 512u : 256u;
    constexpr uint32_t sc_stride = is_q5k ? 8u : 2u;
    const TileQuant * __restrict__ dn_base = static_cast<const TileQuant *>(d->down);
    Scratch * __restrict__ s = d->scratch;
    // Stream each wave's own hidden_q8[wave_id][0..35] directly via GL0 (13.5 KB fits in 32 KB GL0,
    // zero LDS copy, zero prelude lds_sync stall before first down weight DRAM load, inline VALU UE4M3!).
    const TileQuant * __restrict__ wp = dn_base + (size_t(expert) * (width / 16) + bid) * k_blocks;
    const InklingQ8Act * __restrict__ hp = s->hidden_q8[wave_id];
    uint32_t v_off = uint32_t(k_half) * uint32_t(sizeof(TileQuant)) + uint32_t(r) * row_stride;
    uint32_t s_off = uint32_t(k_half) * uint32_t(sizeof(TileQuant)) + sc_base + uint32_t(r) * sc_stride;
    uint32_t h_off = uint32_t(k_half) * uint32_t(sizeof(InklingQ8Act));
    auto load_h = [&](const InklingQ8Act * __restrict__ p) -> FusedQ8ActVgpr {
        const char * base = reinterpret_cast<const char *>(p);
        return {
            inkling_gload(reinterpret_cast<const uint4 *>(base + h_off)),
            inkling_gload(reinterpret_cast<const uint4 *>(base + h_off + 16u)),
            inkling_gload(reinterpret_cast<const float *>(base + h_off + 32u))
        };
    };
    float sum = 0.0f;
    {
        auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
        auto xA = load_h(hp);
        wp += 2;
        hp += 2;
        #pragma nounroll
        for (int it = 0; it < 8; ++it) {
            const auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            const auto xB = load_h(hp);
            wp += 2;
            hp += 2;
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += fused_eval_tile_vgpr_lut(wA, xA, s_ue4m3_lut);
            wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            xA = load_h(hp);
            wp += 2;
            hp += 2;
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += fused_eval_tile_vgpr_lut(wB, xB, s_ue4m3_lut);
#if defined(__HIP_DEVICE_COMPILE__)
            asm("" : "+v"(v_off), "+v"(s_off), "+v"(h_off));
#endif
        }
        const auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
        const auto xB = load_h(hp);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sum += fused_eval_tile_vgpr_lut(wA, xA, s_ue4m3_lut);
        sum += fused_eval_tile_vgpr_lut(wB, xB, s_ue4m3_lut);
    }
    sum += __shfl_xor(sum, 16, 32);
    if (k_half == 0) smem.dn.partials[wave_id][r] = sum * coeff;
    lds_sync();
    if (wave_id == 0 && k_half == 0) {
        const float moe_val = ((smem.dn.partials[0][r] + smem.dn.partials[1][r])
                             + (smem.dn.partials[2][r] + smem.dn.partials[3][r]))
                            + ((smem.dn.partials[4][r] + smem.dn.partials[5][r])
                             + (smem.dn.partials[6][r] + smem.dn.partials[7][r]));
        const int row = bid * 16 + r;
        const int pos = readfirst_dec_i(step.position());
        const float cval = fused_post_conv(moe_val, row, d->ffn_conv, d->ffn_hist, pos);
        const float res_out = cval + s->residual[1][row];
        s->residual[0][row] = res_out;
        if constexpr (WritePrelude) {
            const inkling_next_read * __restrict__ nr = d->next_read;
            if (nr && nr->prelude_copy) nr->prelude_copy[row] = res_out;
        }
        s_res_out[r] = res_out;
    }
    if constexpr (WritePrelude) lds_sync();
}

template<int MultiQueryMode, int GridN = fused_grid>
__device__ __forceinline__ bool fused_next_read_coop144(
        Scratch * __restrict__ s, const inkling_next_read * __restrict__ nr,
        const float * __restrict__ s_res_out, int m_tile, FusedTailShared & smem, int salt,
        bool defer_rms = false) {
    const bool mq = (MultiQueryMode == 1) ? true : ((MultiQueryMode == 0) ? false : (readfirst_dec_i(nr->multi_query) != 0));
    const int q_count = mq ? 3 : 1;
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int idx16 = m_tile * 16 + lane;
    const int row_count = readfirst_dec_i(nr->row_count);
    const int eff_streams = readfirst_dec_i(nr->out_streams);
    const float * __restrict__ query = nr->query;
    const float * __restrict__ gamma = nr->gamma;
    const float eps = nr->epsilon;
    float * __restrict__ out_f32 = nr->out_f32;
    _Float16 * __restrict__ out_f16 = static_cast<_Float16 *>(nr->out_f16);
    InklingQ8Act * __restrict__ out_q8 = static_cast<InklingQ8Act *>(nr->out_q8);
    float * __restrict__ out_rms = nr->out_rms;

    const float * __restrict__ p0 = nr->rows[0];
    const float * __restrict__ p1 = row_count > 1 ? nr->rows[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? nr->rows[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? nr->rows[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? nr->rows[4] : p0;

    float * __restrict__ dr_sq = &s->dr_sq[0][0];
    float * __restrict__ dr_dot = &s->dr_dot[0][0][0];
    float * __restrict__ dr_out_sq = &s->dr_out_sq[0][0];

    if (!query) {
        if (m_tile < fused_row_tiles && wave_id == 0) {
            const float v = (lane < 16) ? s_res_out[lane] : 0.0f;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[m_tile] = sq;
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        if (m_tile < 72 && wave_id < eff_streams) {
            const int kb = m_tile;
            const int idx32 = kb * 32 + lane;
            const int st = wave_id;
            float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
            if (lane < 16) p_sq += dr_out_sq[128 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
            if (!gamma && out_rms && kb == 0 && lane == 0) out_rms[st] = inv;
            if (defer_rms && kb == 0 && lane == 0) s->rms[st] = 1.0f;
            const float raw = s->residual[0][idx32];
            const float * g = gamma ? (gamma + (mq ? st * width : 0)) : nullptr;
            const float val = g ? (raw * inv * g[idx32]) : raw;
            if (out_f32) out_f32[size_t(st) * width + idx32] = val;
            if (out_f16) out_f16[size_t(st) * width + idx32] = static_cast<_Float16>(val);
            if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(st) * 72 + kb], lane);
        }
        if (defer_rms) {
            if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        }
        return true;
    }

    // Scale-invariant Q8 depth_read (zero dr_gram, zero inter-layer barrier when defer_rms=true!)
    if (m_tile < fused_row_tiles && wave_id < row_count) {
        float v = 0.0f;
        float q0v = 0.0f, q1v = 0.0f, q2v = 0.0f;
        if (lane < 16) {
            if (wave_id == row_count - 1) {
                v = s_res_out[lane];
            } else {
                const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
                v = px[idx16];
            }
            q0v = query[idx16];
            if (mq) {
                q1v = query[width + idx16];
                q2v = query[2 * width + idx16];
            }
        }
        const float sq = wave_sum_dpp32(v * v);
        const float d0 = wave_sum_dpp32(v * q0v);
        if (lane == 0) {
            dr_sq[wave_id * 144 + m_tile] = sq;
            dr_dot[0 * 720 + wave_id * 144 + m_tile] = d0;
        }
        if (mq) {
            const float d1 = wave_sum_dpp32(v * q1v);
            const float d2 = wave_sum_dpp32(v * q2v);
            if (lane == 0) {
                dr_dot[1 * 720 + wave_id * 144 + m_tile] = d1;
                dr_dot[2 * 720 + wave_id * 144 + m_tile] = d2;
            }
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;

    const bool q8_only = (!out_f32 && !out_f16 && out_q8 != nullptr && gamma != nullptr);
    const bool par3 = (GridN >= 216) && (eff_streams == 3);
    if (m_tile < (par3 ? 216 : 72)) {
        const int st_p = par3 ? readfirst_dec_i((m_tile >= 144) ? 2 : ((m_tile >= 72) ? 1 : 0)) : 0;
        const int kb_p = par3 ? readfirst_dec_i(m_tile - st_p * 72) : m_tile;
        if (wave_id < row_count) {
            const float * __restrict__ sq_row = dr_sq + wave_id * 144;
            float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
            if (lane < 16) sq_p += sq_row[128 + lane];
            const float inv_r = rsqrtf(wave_sum_dpp32(sq_p) / width + eps);
            if (lane == 0) smem.nr.inv[wave_id] = inv_r;
            if (par3) {
                const int q = mq ? st_p : 0;
                const float * __restrict__ dq_row = dr_dot + q * 720 + wave_id * 144;
                float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                if (lane < 16) dq_p += dq_row[128 + lane];
                const float dq_r = wave_sum_dpp32(dq_p);
                if (lane == 0) smem.nr.w[0][wave_id] = dq_r * inv_r / 48.0f;
            } else {
                for (int q = 0; q < q_count; ++q) {
                    const float * __restrict__ dq_row = dr_dot + q * 720 + wave_id * 144;
                    float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                    if (lane < 16) dq_p += dq_row[128 + lane];
                    const float dq_r = wave_sum_dpp32(dq_p);
                    if (lane == 0) smem.nr.w[q][wave_id] = dq_r * inv_r / 48.0f;
                }
            }
        }
        lds_sync();

        if (par3 ? (wave_id == 0) : (wave_id < eff_streams)) {
            const int kb = kb_p;
            const int idx32 = kb * 32 + lane;
            const int st = par3 ? st_p : wave_id;
            const int q = par3 ? 0 : (mq ? st : 0);
            const float sw0 = smem.nr.w[q][0];
            const float sw1 = (row_count > 1) ? smem.nr.w[q][1] : -INFINITY;
            const float sw2 = (row_count > 2) ? smem.nr.w[q][2] : -INFINITY;
            const float sw3 = (row_count > 3) ? smem.nr.w[q][3] : -INFINITY;
            const float sw4 = (row_count > 4) ? smem.nr.w[q][4] : -INFINITY;
            const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
            constexpr float log2e = 1.4426950408889634f;
            const float w0 = exp2f((sw0 - top) * log2e);
            const float w1 = (row_count > 1) ? exp2f((sw1 - top) * log2e) : 0.0f;
            const float w2 = (row_count > 2) ? exp2f((sw2 - top) * log2e) : 0.0f;
            const float w3 = (row_count > 3) ? exp2f((sw3 - top) * log2e) : 0.0f;
            const float w4 = (row_count > 4) ? exp2f((sw4 - top) * log2e) : 0.0f;
            const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);

            const float * __restrict__ r0 = (row_count == 1) ? s->residual[0] : p0;
            const float * __restrict__ r1 = (row_count == 2) ? s->residual[0] : p1;
            const float * __restrict__ r2 = (row_count == 3) ? s->residual[0] : p2;
            const float * __restrict__ r3 = (row_count == 4) ? s->residual[0] : p3;
            const float * __restrict__ r4 = (row_count > 4) ? s->residual[0] : r0;
            const float v0 = inkling_gload(r0 + idx32);
            const float v1 = inkling_gload(r1 + idx32);
            const float v2 = inkling_gload(r2 + idx32);
            const float v3 = inkling_gload(r3 + idx32);
            const float v4 = inkling_gload(r4 + idx32);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            float raw = (w0 * (smem.nr.inv[0] * inv_tot)) * v0;
            if (row_count > 1) raw = fmaf(w1 * (smem.nr.inv[1] * inv_tot), v1, raw);
            if (row_count > 2) raw = fmaf(w2 * (smem.nr.inv[2] * inv_tot), v2, raw);
            if (row_count > 3) raw = fmaf(w3 * (smem.nr.inv[3] * inv_tot), v3, raw);
            if (row_count > 4) raw = fmaf(w4 * (smem.nr.inv[4] * inv_tot), v4, raw);
            const float sq_raw = wave_sum_dpp32(raw * raw);
            if (lane == 0) {
                dr_out_sq[st * 72 + kb] = sq_raw;
                if (defer_rms && kb == 0) s->rms[st] = 0.0f;
            }
            if (q8_only) {
                const float * g = gamma + (mq ? st * width : 0);
                inkling_quantize_wave_q8(raw * g[idx32], out_q8[size_t(st) * 72 + kb], lane);
            } else {
                s->dr_blend[st][idx32] = raw;
            }
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;

    if (!defer_rms) {
        if (q8_only) {
            if (m_tile == 0 && wave_id < eff_streams) {
                const int st = wave_id;
                const float * __restrict__ o_sq = dr_out_sq + st * 72;
                float p_sq = o_sq[lane] + o_sq[32 + lane];
                if (lane < 8) p_sq += o_sq[64 + lane];
                const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
                out_q8[size_t(st) * 72 + lane].scale *= inv;
                out_q8[size_t(st) * 72 + 32 + lane].scale *= inv;
                if (lane < 8) out_q8[size_t(st) * 72 + 64 + lane].scale *= inv;
            }
        } else if (m_tile < 72 && wave_id < eff_streams) {
            const int kb = m_tile;
            const int idx32 = kb * 32 + lane;
            const int st = wave_id;
            const float * __restrict__ o_sq = dr_out_sq + st * 72;
            float p_sq = o_sq[lane] + o_sq[32 + lane];
            if (lane < 8) p_sq += o_sq[64 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
            if (!gamma && out_rms && kb == 0 && lane == 0) out_rms[st] = inv;
            const float raw = s->dr_blend[st][idx32];
            const float * g = gamma ? (gamma + (mq ? st * width : 0)) : nullptr;
            const float val = g ? (raw * inv * g[idx32]) : raw;
            if (out_f32) out_f32[size_t(st) * width + idx32] = val;
            if (out_f16) out_f16[size_t(st) * width + idx32] = static_cast<_Float16>(val);
            if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(st) * 72 + kb], lane);
        }
    }
    return true;
}

__global__ __launch_bounds__(256, 4) void gemv_o_144_post_conv_decode(
        const FusedTailDesc * __restrict__ d, InputStep step) {
    __shared__ FusedTailShared smem;
    const int bid = readfirst_dec_i(int(blockIdx.x));
    if (bid < fused_row_tiles) fused_wo_stage<false>(d, step, bid, smem, nullptr, nullptr, 1);
}

template<class GateQuant, int NextMode, bool NtMoe = false, class DownQuant = GateQuant>
__global__ __launch_bounds__(256, 4) void fused_moe_gu_down_next_decode(
        const FusedTailDesc * __restrict__ d, InputStep step) {
    __shared__ FusedTailShared smem;
    __shared__ float s_res_out[16];
    __shared__ int s_experts[fused_routes];
    __shared__ float s_coeffs[fused_routes];
    __shared__ float s_ue4m3_lut[128];
    const int bid = readfirst_dec_i(int(blockIdx.x));
    Scratch * __restrict__ s = d->scratch;
    if (threadIdx.x < fused_routes) {
        s_experts[threadIdx.x] = s->groups[threadIdx.x].expert;
        s_coeffs[threadIdx.x] = s->weights[threadIdx.x];
    }
    if constexpr (std::is_same_v<GateQuant, MegaNVFP4Tile16> || std::is_same_v<DownQuant, MegaNVFP4Tile16>) {
        if (threadIdx.x < 128) s_ue4m3_lut[threadIdx.x] = mega_ue4m3_to_f32(uint32_t(threadIdx.x));
    }
    lds_sync();
    if (!fused_gate_up_stage<GateQuant, NtMoe>(d, bid, smem, s_experts, s_ue4m3_lut, 3)) return;
    if (bid < fused_row_tiles) {
        fused_down_stage<DownQuant, (NextMode >= 0), NtMoe>(d, step, bid, smem, s_experts, s_coeffs, s_ue4m3_lut, s_res_out, 4);
    }
    if constexpr (NextMode >= 0) {
        if (!fused_next_read_coop144<(NextMode == 1)>(s, d->next_read, s_res_out, bid, smem, 5)) return;
    }
}

template<class GateQuant, int NextMode, bool NtMoe = false, bool NtWo = false, class DownQuant = GateQuant>
__global__ __launch_bounds__(256, 4) void fused_o_ffn_moe_next_decode(
        const FusedTailDesc * __restrict__ d, InputStep step) {
    __shared__ FusedTailShared smem;
    __shared__ float s_res_out[16];
    __shared__ float s_res_next[16];
    __shared__ float s_res0[16];
    __shared__ int s_experts[fused_routes];
    __shared__ float s_coeffs[fused_routes];
    __shared__ float s_ue4m3_lut[128];
    if constexpr (std::is_same_v<GateQuant, MegaNVFP4Tile16> || std::is_same_v<DownQuant, MegaNVFP4Tile16>) {
        if (threadIdx.x < 128) s_ue4m3_lut[threadIdx.x] = mega_ue4m3_to_f32(uint32_t(threadIdx.x));
    }
    const int bid = readfirst_dec_i(int(blockIdx.x));
    Scratch * __restrict__ xs = d->scratch;
    const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
    xray_start(xs, xr);
    if (bid < fused_row_tiles) {
        fused_wo_stage<true, NtWo>(d, step, bid, smem, s_res_next, s_res0, 1);
    }
    xray_mark(xs, xr, 5);
    if (!fused_ffn_read_router_stage(d, bid, smem, s_res_next, s_res0, s_experts, s_coeffs, 2, xr)) return;
    if (!fused_gate_up_stage<GateQuant, NtMoe, false, true>(d, bid, smem, s_experts, s_ue4m3_lut, 3, xr, 9)) return;
    if (bid < fused_row_tiles) {
        fused_down_stage<DownQuant, (NextMode >= 0), NtMoe>(d, step, bid, smem, s_experts, s_coeffs, s_ue4m3_lut, s_res_out, 4);
    }
    xray_mark(xs, xr, 11);
    if constexpr (NextMode >= 0) {
        if (!fused_next_read_coop144<(NextMode == 1)>(xs, d->next_read, s_res_out, bid, smem, 5)) return;
    }
    xray_mark(xs, xr, 12);
}

template<int GridN = fused_grid>
__device__ __forceinline__ bool fused_loop_ffn_ctrl_router_stage(
        const FusedTailDesc * __restrict__ d, int bid,
        FusedTailShared & smem, float * __restrict__ s_res_next, const float * __restrict__ s_res0,
        int * __restrict__ s_experts, float * __restrict__ s_coeffs,
        int salt, bool xr = false) {
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int idx16 = bid * 16 + lane;
    Scratch * __restrict__ s = d->scratch;
    float * __restrict__ dr_sq = &s->dr_sq[0][0];
    float * __restrict__ dr_dot = &s->dr_dot[0][0][0];
    float * __restrict__ dr_out_sq = &s->dr_out_sq[0][0];
    float * __restrict__ x_blend_f32 = &s->dr_blend[0][0];
    float * __restrict__ ag_f32 = &s->dr_blend[1][0];
    const float * __restrict__ query = d->ffn_query;
    const int row_count = readfirst_dec_i(d->ffn_row_count);
    constexpr float ctrl_eps = 1e-6f;

    if (!query) {
        if (bid < fused_row_tiles && wave_id == 0) {
            const float v = (lane < 16) ? s_res_next[lane] : 0.0f;
            if (lane < 16) x_blend_f32[idx16] = v;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[bid] = sq;
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        xray_mark(s, xr, 14);
        if (bid < 64) {
            float acc = 0.0f;
            if (tid < 144) {
                const uint4 * __restrict__ d_q4 = reinterpret_cast<const uint4 *>(
                    d->ctrl_down_q8_q + (size_t(3) * 64 + bid) * width);
                const __half * __restrict__ d_sc = d->ctrl_down_q8_sc + (size_t(3) * 64 + bid) * (width / 32);
                const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(x_blend_f32);
                const bool ctrl_nt = (s->xray_flags & 8u) != 0u;
                const uint4 wq = inkling_ctrl_load(d_q4 + tid, ctrl_nt);
                const __half sc = inkling_ctrl_load(d_sc + (tid >> 1), ctrl_nt);
                acc = dot_q8_u4_f4x4(wq, __half2float(sc),
                    x4[tid * 4 + 0], x4[tid * 4 + 1], x4[tid * 4 + 2], x4[tid * 4 + 3], 0.0f);
            }
            if (wave_id < 5) {
                acc = wave_sum_dpp32(acc);
                if (lane == 0) smem.lffn.reduce[wave_id] = acc;
            } else if (wave_id == 5) {
                float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
                if (lane < 16) p_sq += dr_out_sq[128 + lane];
                const float inv_x = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
                if (lane == 0) smem.lffn.reduce[5] = inv_x;
            }
            lds_sync();
            if (tid == 0) {
                const float total =
                    ((smem.lffn.reduce[0] + smem.lffn.reduce[1]) + (smem.lffn.reduce[2] + smem.lffn.reduce[3]))
                  + smem.lffn.reduce[4];
                s->rank_state[3][bid] = fmaf(smem.lffn.reduce[5], total, d->ctrl_msg_partial[size_t(3) * 64 + bid]);
            }
        }
    } else {
        if (bid < fused_row_tiles && wave_id < row_count) {
            float v = 0.0f;
            float qv = 0.0f;
            if (lane < 16) {
                if (wave_id == row_count - 1) {
                    v = s_res_next[lane];
                } else if (d->new_block && wave_id == 0) {
                    v = s_res0[lane];
                } else {
                    v = d->ffn_rows[wave_id][idx16];
                }
                qv = query[idx16];
            }
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * qv);
            if (lane == 0) {
                dr_sq[wave_id * 144 + bid] = sq;
                dr_dot[wave_id * 144 + bid] = dq;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        xray_mark(s, xr, 14);

        if (bid < 72) {
            if (wave_id < row_count) {
                const float * __restrict__ sq_row = dr_sq + wave_id * 144;
                const float * __restrict__ dq_row = dr_dot + wave_id * 144;
                float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
                float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                if (lane < 16) {
                    sq_p += sq_row[128 + lane];
                    dq_p += dq_row[128 + lane];
                }
                const float inv_r = rsqrtf(wave_sum_dpp32(sq_p) / width + ctrl_eps);
                const float dq_r = wave_sum_dpp32(dq_p);
                if (lane == 0) {
                    smem.lffn.inv[wave_id] = inv_r;
                    smem.lffn.w[wave_id] = dq_r * inv_r / 48.0f;
                }
            }
            lds_sync();
            if (wave_id == 0) {
                const float sw0 = smem.lffn.w[0];
                const float sw1 = (row_count > 1) ? smem.lffn.w[1] : -INFINITY;
                const float sw2 = (row_count > 2) ? smem.lffn.w[2] : -INFINITY;
                const float sw3 = (row_count > 3) ? smem.lffn.w[3] : -INFINITY;
                const float sw4 = (row_count > 4) ? smem.lffn.w[4] : -INFINITY;
                const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
                constexpr float log2e = 1.4426950408889634f;
                const float w0 = exp2f((sw0 - top) * log2e);
                const float w1 = (row_count > 1) ? exp2f((sw1 - top) * log2e) : 0.0f;
                const float w2 = (row_count > 2) ? exp2f((sw2 - top) * log2e) : 0.0f;
                const float w3 = (row_count > 3) ? exp2f((sw3 - top) * log2e) : 0.0f;
                const float w4 = (row_count > 4) ? exp2f((sw4 - top) * log2e) : 0.0f;
                const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
                const int idx32 = bid * 32 + lane;
                const float * __restrict__ r0 = d->ffn_rows[0];
                const float * __restrict__ r1 = (row_count > 1) ? d->ffn_rows[1] : r0;
                const float * __restrict__ r2 = (row_count > 2) ? d->ffn_rows[2] : r0;
                const float * __restrict__ r3 = (row_count > 3) ? d->ffn_rows[3] : r0;
                const float * __restrict__ r4 = (row_count > 4) ? d->ffn_rows[4] : r0;
                const float v0 = inkling_gload(r0 + idx32);
                const float v1 = inkling_gload(r1 + idx32);
                const float v2 = inkling_gload(r2 + idx32);
                const float v3 = inkling_gload(r3 + idx32);
                const float v4 = inkling_gload(r4 + idx32);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                float a0 = (w0 * (smem.lffn.inv[0] * inv_tot)) * v0;
                if (row_count > 1) a0 = fmaf(w1 * (smem.lffn.inv[1] * inv_tot), v1, a0);
                if (row_count > 2) a0 = fmaf(w2 * (smem.lffn.inv[2] * inv_tot), v2, a0);
                if (row_count > 3) a0 = fmaf(w3 * (smem.lffn.inv[3] * inv_tot), v3, a0);
                if (row_count > 4) a0 = fmaf(w4 * (smem.lffn.inv[4] * inv_tot), v4, a0);
                const float sq0 = wave_sum_dpp32(a0 * a0);
                if (lane == 0) dr_out_sq[bid] = sq0;
                x_blend_f32[idx32] = a0;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        if (bid < 64) {
            float acc = 0.0f;
            if (tid < 144) {
                const uint4 * __restrict__ d_q4 = reinterpret_cast<const uint4 *>(
                    d->ctrl_down_q8_q + (size_t(3) * 64 + bid) * width);
                const __half * __restrict__ d_sc = d->ctrl_down_q8_sc + (size_t(3) * 64 + bid) * (width / 32);
                const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(x_blend_f32);
                const bool ctrl_nt = (s->xray_flags & 8u) != 0u;
                const uint4 wq = inkling_ctrl_load(d_q4 + tid, ctrl_nt);
                const __half sc = inkling_ctrl_load(d_sc + (tid >> 1), ctrl_nt);
                acc = dot_q8_u4_f4x4(wq, __half2float(sc),
                    x4[tid * 4 + 0], x4[tid * 4 + 1], x4[tid * 4 + 2], x4[tid * 4 + 3], 0.0f);
            }
            if (wave_id < 5) {
                acc = wave_sum_dpp32(acc);
                if (lane == 0) smem.lffn.reduce[wave_id] = acc;
            } else if (wave_id == 5) {
                float p_sq = dr_out_sq[lane] + dr_out_sq[32 + lane];
                if (lane < 8) p_sq += dr_out_sq[64 + lane];
                const float inv_x = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
                if (lane == 0) smem.lffn.reduce[5] = inv_x;
            }
            lds_sync();
            if (tid == 0) {
                const float total =
                    ((smem.lffn.reduce[0] + smem.lffn.reduce[1]) + (smem.lffn.reduce[2] + smem.lffn.reduce[3]))
                  + smem.lffn.reduce[4];
                s->rank_state[3][bid] = fmaf(smem.lffn.reduce[5], total, d->ctrl_msg_partial[size_t(3) * 64 + bid]);
            }
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
    xray_mark(s, xr, 15);

    // 72-block uint4 ctrl_gf + scale-invariant direct Q8 quantization into input_q8[3] (ZERO ag_f32!)
    if (bid < 72) {
        {
            const int is_f = readfirst_dec_i(tid >> 7);
            const int tid128 = tid & 127;
            const int row32 = tid128 >> 2;
            const int sub = tid128 & 3;
            const int8_t * __restrict__ gf_q_base = is_f ? d->ctrl_forget_q8_q : d->ctrl_gain_q8_q;
            const __half * __restrict__ gf_sc_base = is_f ? d->ctrl_forget_q8_sc : d->ctrl_gain_q8_sc;
            const size_t row_off = size_t(3) * width + size_t(bid * 32 + row32);
            const bool ctrl_nt = (s->xray_flags & 8u) != 0u;
            const uint4 wq = inkling_ctrl_load(reinterpret_cast<const uint4 *>(gf_q_base + row_off * 64) + sub, ctrl_nt);
            const __half ws = inkling_ctrl_load(gf_sc_base + row_off * 2 + (sub >> 1), ctrl_nt);
            const float4 * __restrict__ z4 = reinterpret_cast<const float4 *>(s->rank_state[3]);
            const float dot = wave_sum_dpp4_dec(dot_q8_u4_f4x4(
                wq, __half2float(ws), z4[sub * 4 + 0], z4[sub * 4 + 1], z4[sub * 4 + 2], z4[sub * 4 + 3], 0.0f));
            if (sub == 0) {
                if (is_f) smem.lffn.fv[row32] = dot;
                else smem.lffn.gv[row32] = dot;
            }
            lds_sync();
        }
        if (wave_id == 0) {
            const int idx32 = bid * 32 + lane;
            const size_t i = size_t(3) * width + idx32;
            const float x = x_blend_f32[idx32];
            const float m = float(d->ctrl_msg_f16[i]);
            const float mv_reg = fmaf(fast_tanh_dec(smem.lffn.gv[lane]), m, fmaf(-fast_tanh_dec(smem.lffn.fv[lane]), x, x));
            const float sq0 = wave_sum_dpp32(mv_reg * mv_reg);
            if (lane == 0) dr_out_sq[bid] = sq0;
            const float y = mv_reg * d->ctrl_norm[i];
            if (__builtin_expect(d->router_f16 != nullptr, 0)) ag_f32[idx32] = y;
            inkling_quantize_wave_q8(y, s->input_q8[3][bid], lane);
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
    xray_mark(s, xr, 16);

    if (bid < fused_experts) {
        if (__builtin_expect(d->router_f16 != nullptr, 0)) {
            float p_sq = dr_out_sq[lane] + dr_out_sq[32 + lane];
            if (lane < 8) p_sq += dr_out_sq[64 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + d->epsilon);
            if (bid == 0 && tid == 0) s->rms[3] = inv;
            fused_router_compute_logit(d, bid, tid, wave_id, lane, ag_f32, inv, smem.lffn.reduce,
                s->router_logits, s->ctrl_sq[0]);
        } else {
            fused_router_compute_logit_q8_ovl(d, bid, tid, wave_id, lane, s->input_q8[3], dr_out_sq, d->epsilon,
                &s->rms[3], smem.lffn.reduce, s->router_logits, s->ctrl_sq[0]);
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
    if (wave_id == 0) {
        fused_router_top8_lds(s->router_logits, s->ctrl_sq[0], s_experts, s_coeffs, s->groups, s->weights, lane, bid == 0);
    }
    lds_sync();
    xray_mark(s, xr, 17);
    return true;
}

template<int MultiQueryMode, int GridN = fused_grid>
__device__ __forceinline__ bool fused_next_loop_attn_ctrl_stage(
        const FusedTailDesc * __restrict__ d, const float * __restrict__ s_res_out,
        int m_tile, FusedTailShared & smem, int salt, bool xr = false, bool defer_rms = false) {
    const bool mq = (MultiQueryMode == 1) ? true : ((MultiQueryMode == 0) ? false : (readfirst_dec_i(d->next_mode) == 3));
    const int q_count = mq ? 3 : 1;
    constexpr float ctrl_eps = 1e-6f;
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int idx16 = m_tile * 16 + lane;
    Scratch * __restrict__ s = d->scratch;
    const inkling_next_read * __restrict__ nr = d->next_read;
    const int row_count = readfirst_dec_i(nr->row_count);
    const float * __restrict__ query = nr->query;

    const float * __restrict__ p0 = nr->rows[0];
    const float * __restrict__ p1 = row_count > 1 ? nr->rows[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? nr->rows[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? nr->rows[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? nr->rows[4] : p0;

    float * __restrict__ dr_sq = &s->dr_sq[0][0];
    float * __restrict__ dr_dot = &s->dr_dot[0][0][0];
    float * __restrict__ dr_out_sq = &s->dr_out_sq[0][0];
    float * __restrict__ dr_blend = &s->dr_blend[0][0];

    if (!query) {
        if (m_tile < fused_row_tiles && wave_id == 0) {
            const float v = (lane < 16) ? s_res_out[lane] : 0.0f;
            if (lane < 16) dr_blend[idx16] = v;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[m_tile] = sq;
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        xray_mark(s, xr, 21);

        auto run_cd_nq = [&](int job) {
            const int st = readfirst_dec_i(job >> 6);
            const int r_idx = readfirst_dec_i(job & 63);
            float acc = 0.0f;
            if (tid < 144) {
                const uint4 * __restrict__ d_q4 = reinterpret_cast<const uint4 *>(
                    d->next_ctrl_down_q8_q + size_t(job) * width);
                const __half * __restrict__ d_sc = d->next_ctrl_down_q8_sc + size_t(job) * (width / 32);
                const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(dr_blend);
                const bool ctrl_nt = (s->xray_flags & 8u) != 0u;
                const uint4 wq = inkling_ctrl_load(d_q4 + tid, ctrl_nt);
                const __half sc = inkling_ctrl_load(d_sc + (tid >> 1), ctrl_nt);
                acc = dot_q8_u4_f4x4(wq, __half2float(sc),
                    x4[tid * 4 + 0], x4[tid * 4 + 1], x4[tid * 4 + 2], x4[tid * 4 + 3], 0.0f);
            }
            if (wave_id < 5) {
                acc = wave_sum_dpp32(acc);
                if (lane == 0) smem.lattn.reduce[wave_id] = acc;
            } else if (wave_id == 5) {
                float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
                if (lane < 16) p_sq += dr_out_sq[128 + lane];
                const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
                if (lane == 0) smem.lattn.reduce[5] = inv;
            }
            lds_sync();
            if (tid == 0) {
                const float total =
                    ((smem.lattn.reduce[0] + smem.lattn.reduce[1]) + (smem.lattn.reduce[2] + smem.lattn.reduce[3]))
                  + smem.lattn.reduce[4];
                s->rank_state[st][r_idx] = fmaf(smem.lattn.reduce[5], total, d->next_ctrl_msg_partial[job]);
            }
        };
        if (m_tile < 192) run_cd_nq(m_tile);
        if constexpr (GridN < 192) {
            if (m_tile + GridN < 192) {
                lds_sync();
                run_cd_nq(m_tile + GridN);
            }
        }
    } else {
        if (m_tile < fused_row_tiles && wave_id < row_count) {
            float v = 0.0f;
            float q0v = 0.0f, q1v = 0.0f, q2v = 0.0f;
            if (lane < 16) {
                if (wave_id == row_count - 1) {
                    v = s_res_out[lane];
                } else {
                    const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
                    v = px[idx16];
                }
                q0v = query[idx16];
                if (mq) {
                    q1v = query[width + idx16];
                    q2v = query[2 * width + idx16];
                }
            }
            const float sq = wave_sum_dpp32(v * v);
            const float d0 = wave_sum_dpp32(v * q0v);
            if (lane == 0) {
                dr_sq[wave_id * 144 + m_tile] = sq;
                dr_dot[0 * 720 + wave_id * 144 + m_tile] = d0;
            }
            if (mq) {
                const float d1 = wave_sum_dpp32(v * q1v);
                const float d2 = wave_sum_dpp32(v * q2v);
                if (lane == 0) {
                    dr_dot[1 * 720 + wave_id * 144 + m_tile] = d1;
                    dr_dot[2 * 720 + wave_id * 144 + m_tile] = d2;
                }
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        xray_mark(s, xr, 21);

        const bool par3 = (GridN >= 216) && mq;
        if (m_tile < (par3 ? 216 : 72)) {
            const int st_p = par3 ? readfirst_dec_i((m_tile >= 144) ? 2 : ((m_tile >= 72) ? 1 : 0)) : 0;
            const int kb_p = par3 ? readfirst_dec_i(m_tile - st_p * 72) : m_tile;
            if (wave_id < row_count) {
                const float * __restrict__ sq_row = dr_sq + wave_id * 144;
                float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
                if (lane < 16) sq_p += sq_row[128 + lane];
                const float inv_r = rsqrtf(wave_sum_dpp32(sq_p) / width + ctrl_eps);
                if (lane == 0) smem.lattn.inv[wave_id] = inv_r;
                if (par3) {
                    const float * __restrict__ dq_row = dr_dot + st_p * 720 + wave_id * 144;
                    float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                    if (lane < 16) dq_p += dq_row[128 + lane];
                    const float dq_r = wave_sum_dpp32(dq_p);
                    if (lane == 0) smem.lattn.w[0][wave_id] = dq_r * inv_r / 48.0f;
                } else {
                    for (int q = 0; q < q_count; ++q) {
                        const float * __restrict__ dq_row = dr_dot + q * 720 + wave_id * 144;
                        float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                        if (lane < 16) dq_p += dq_row[128 + lane];
                        const float dq_r = wave_sum_dpp32(dq_p);
                        if (lane == 0) smem.lattn.w[q][wave_id] = dq_r * inv_r / 48.0f;
                    }
                }
            }
            lds_sync();
            if (par3 ? (wave_id == 0) : (wave_id < q_count)) {
                const int kb = kb_p;
                const int idx32 = kb * 32 + lane;
                const int q_idx = par3 ? st_p : wave_id;
                const int w_slot = par3 ? 0 : wave_id;
                const float sw0 = smem.lattn.w[w_slot][0];
                const float sw1 = (row_count > 1) ? smem.lattn.w[w_slot][1] : -INFINITY;
                const float sw2 = (row_count > 2) ? smem.lattn.w[w_slot][2] : -INFINITY;
                const float sw3 = (row_count > 3) ? smem.lattn.w[w_slot][3] : -INFINITY;
                const float sw4 = (row_count > 4) ? smem.lattn.w[w_slot][4] : -INFINITY;
                const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
                constexpr float log2e = 1.4426950408889634f;
                const float w0 = exp2f((sw0 - top) * log2e);
                const float w1 = (row_count > 1) ? exp2f((sw1 - top) * log2e) : 0.0f;
                const float w2 = (row_count > 2) ? exp2f((sw2 - top) * log2e) : 0.0f;
                const float w3 = (row_count > 3) ? exp2f((sw3 - top) * log2e) : 0.0f;
                const float w4 = (row_count > 4) ? exp2f((sw4 - top) * log2e) : 0.0f;
                const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
                const float v0 = inkling_gload(p0 + idx32);
                const float v1 = inkling_gload(p1 + idx32);
                const float v2 = inkling_gload(p2 + idx32);
                const float v3 = inkling_gload(p3 + idx32);
                const float v4 = inkling_gload(p4 + idx32);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                float a0 = (w0 * (smem.lattn.inv[0] * inv_tot)) * v0;
                if (row_count > 1) a0 = fmaf(w1 * (smem.lattn.inv[1] * inv_tot), v1, a0);
                if (row_count > 2) a0 = fmaf(w2 * (smem.lattn.inv[2] * inv_tot), v2, a0);
                if (row_count > 3) a0 = fmaf(w3 * (smem.lattn.inv[3] * inv_tot), v3, a0);
                if (row_count > 4) a0 = fmaf(w4 * (smem.lattn.inv[4] * inv_tot), v4, a0);
                const float sq0 = wave_sum_dpp32(a0 * a0);
                if (lane == 0) dr_out_sq[q_idx * 72 + kb] = sq0;
                dr_blend[q_idx * width + idx32] = a0;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
        auto run_cd = [&](int job) {
            const int st = readfirst_dec_i(job >> 6);
            const int r_idx = readfirst_dec_i(job & 63);
            const int q_idx = mq ? st : 0;
            float acc = 0.0f;
            if (tid < 144) {
                const uint4 * __restrict__ d_q4 = reinterpret_cast<const uint4 *>(
                    d->next_ctrl_down_q8_q + size_t(job) * width);
                const __half * __restrict__ d_sc = d->next_ctrl_down_q8_sc + size_t(job) * (width / 32);
                const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(dr_blend + q_idx * width);
                const bool ctrl_nt = (s->xray_flags & 8u) != 0u;
                const uint4 wq = inkling_ctrl_load(d_q4 + tid, ctrl_nt);
                const __half sc = inkling_ctrl_load(d_sc + (tid >> 1), ctrl_nt);
                acc = dot_q8_u4_f4x4(wq, __half2float(sc),
                    x4[tid * 4 + 0], x4[tid * 4 + 1], x4[tid * 4 + 2], x4[tid * 4 + 3], 0.0f);
            }
            if (wave_id < 5) {
                acc = wave_sum_dpp32(acc);
                if (lane == 0) smem.lattn.reduce[wave_id] = acc;
            } else if (wave_id == 5) {
                const float * __restrict__ o_sq = dr_out_sq + q_idx * 72;
                float p_sq = o_sq[lane] + o_sq[32 + lane];
                if (lane < 8) p_sq += o_sq[64 + lane];
                const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
                if (lane == 0) smem.lattn.reduce[5] = inv;
            }
            lds_sync();
            if (tid == 0) {
                const float total =
                    ((smem.lattn.reduce[0] + smem.lattn.reduce[1]) + (smem.lattn.reduce[2] + smem.lattn.reduce[3]))
                  + smem.lattn.reduce[4];
                s->rank_state[st][r_idx] = fmaf(smem.lattn.reduce[5], total, d->next_ctrl_msg_partial[job]);
            }
        };
        if (m_tile < 192) run_cd(m_tile);
        if constexpr (GridN < 192) {
            if (m_tile + GridN < 192) {
                lds_sync();
                run_cd(m_tile + GridN);
            }
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
    xray_mark(s, xr, 22);

    // Bit-exact 216-block (3x72 parallel streams) next_ctrl_gf when GridN >= 216!
    if constexpr (GridN >= 216) {
        if (m_tile < 216) {
            const int st = readfirst_dec_i((m_tile >= 144) ? 2 : ((m_tile >= 72) ? 1 : 0));
            const int blk = readfirst_dec_i(m_tile - st * 72);
            {
                const int is_f = readfirst_dec_i(tid >> 7);
                const int tid128 = tid & 127;
                const int row32 = tid128 >> 2;
                const int sub = tid128 & 3;
                const int8_t * __restrict__ gf_q_base = is_f ? d->next_ctrl_forget_q8_q : d->next_ctrl_gain_q8_q;
                const __half * __restrict__ gf_sc_base = is_f ? d->next_ctrl_forget_q8_sc : d->next_ctrl_gain_q8_sc;
                const size_t rr = size_t(st) * width + size_t(blk * 32 + row32);
                const bool ctrl_nt = (s->xray_flags & 8u) != 0u;
                const uint4 wq = inkling_ctrl_load(reinterpret_cast<const uint4 *>(gf_q_base + rr * 64) + sub, ctrl_nt);
                const __half ws = inkling_ctrl_load(gf_sc_base + rr * 2 + (sub >> 1), ctrl_nt);
                const float4 * __restrict__ z = reinterpret_cast<const float4 *>(s->rank_state[st]);
                const float dv = wave_sum_dpp4_dec(dot_q8_u4_f4x4(
                    wq, __half2float(ws), z[sub * 4 + 0], z[sub * 4 + 1], z[sub * 4 + 2], z[sub * 4 + 3], 0.0f));
                if (sub == 0) {
                    if (is_f) smem.lattn.fv[0][row32] = dv;
                    else smem.lattn.gv[0][row32] = dv;
                }
                lds_sync();
            }
            if (wave_id == 0) {
                const int q_idx = (mq && query) ? st : 0;
                const int idx32 = blk * 32 + lane;
                const size_t off = size_t(st) * width + idx32;
                const float m = float(d->next_ctrl_msg_f16[off]);
                const float x = dr_blend[q_idx * width + idx32];
                const float mv_reg = fmaf(fast_tanh_dec(smem.lattn.gv[0][lane]), m, fmaf(-fast_tanh_dec(smem.lattn.fv[0][lane]), x, x));
                const float sq_out = wave_sum_dpp32(mv_reg * mv_reg);
                if (lane == 0) {
                    dr_out_sq[st * 72 + blk] = sq_out;
                    if (defer_rms && blk == 0) s->rms[st] = 0.0f;
                }
                const float y = mv_reg * d->next_ctrl_norm[off];
                inkling_quantize_wave_q8(y, s->input_q8[st][blk], lane);
            }
        }
    } else {
        if (m_tile < 72) {
            {
                const int is_f = readfirst_dec_i(tid >> 7);
                const int tid128 = tid & 127;
                const int row32 = tid128 >> 2;
                const int sub = tid128 & 3;
                const int8_t * __restrict__ gf_q_base = is_f ? d->next_ctrl_forget_q8_q : d->next_ctrl_gain_q8_q;
                const __half * __restrict__ gf_sc_base = is_f ? d->next_ctrl_forget_q8_sc : d->next_ctrl_gain_q8_sc;
                #pragma nounroll
                for (int st = 0; st < 3; ++st) {
                    const size_t rr = size_t(st) * width + size_t(m_tile * 32 + row32);
                    const uint4 wq = inkling_gload(reinterpret_cast<const uint4 *>(gf_q_base + rr * 64) + sub);
                    const __half ws = inkling_gload(gf_sc_base + rr * 2 + (sub >> 1));
                    const float4 * __restrict__ z = reinterpret_cast<const float4 *>(s->rank_state[st]);
                    const float dv = wave_sum_dpp4_dec(dot_q8_u4_f4x4(
                        wq, __half2float(ws), z[sub * 4 + 0], z[sub * 4 + 1], z[sub * 4 + 2], z[sub * 4 + 3], 0.0f));
                    if (sub == 0) {
                        if (is_f) smem.lattn.fv[st][row32] = dv;
                        else smem.lattn.gv[st][row32] = dv;
                    }
                }
                lds_sync();
            }
            if (wave_id < 3) {
                const int st = wave_id;
                const int q_idx = (mq && query) ? st : 0;
                const int idx32 = m_tile * 32 + lane;
                const size_t off = size_t(st) * width + idx32;
                const float m = float(d->next_ctrl_msg_f16[off]);
                const float x = dr_blend[q_idx * width + idx32];
                const float mv_reg = fmaf(fast_tanh_dec(smem.lattn.gv[st][lane]), m, fmaf(-fast_tanh_dec(smem.lattn.fv[st][lane]), x, x));
                const float sq_out = wave_sum_dpp32(mv_reg * mv_reg);
                if (lane == 0) {
                    dr_out_sq[st * 72 + m_tile] = sq_out;
                    if (defer_rms && m_tile == 0) s->rms[st] = 0.0f;
                }
                const float y = mv_reg * d->next_ctrl_norm[off];
                inkling_quantize_wave_q8(y, s->input_q8[st][m_tile], lane);
            }
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;

    if (!defer_rms) {
        if (m_tile == 0 && wave_id < 3) {
            const int st = wave_id;
            const float * __restrict__ o_sq = dr_out_sq + st * 72;
            float p_sq = o_sq[lane] + o_sq[32 + lane];
            if (lane < 8) p_sq += o_sq[64 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + d->epsilon);
            s->input_q8[st][lane].scale *= inv;
            s->input_q8[st][32 + lane].scale *= inv;
            if (lane < 8) s->input_q8[st][64 + lane].scale *= inv;
        }
    }
    xray_mark(s, xr, 23);
    return true;
}

template<class GateQuant, int NextMode, bool NtMoe = false, bool NtWo = false, class DownQuant = GateQuant>
__global__ __launch_bounds__(256, 4) void fused_loop_o_ffn_moe_next_decode(
        const FusedTailDesc * __restrict__ d, InputStep step) {
    __shared__ FusedTailShared smem;
    __shared__ float s_res_out[16];
    __shared__ float s_res_next[16];
    __shared__ float s_res0[16];
    __shared__ int s_experts[fused_routes];
    __shared__ float s_coeffs[fused_routes];
    __shared__ float s_ue4m3_lut[128];
    if constexpr (std::is_same_v<GateQuant, MegaNVFP4Tile16> || std::is_same_v<DownQuant, MegaNVFP4Tile16>) {
        if (threadIdx.x < 128) s_ue4m3_lut[threadIdx.x] = mega_ue4m3_to_f32(uint32_t(threadIdx.x));
    }
    const int bid = readfirst_dec_i(int(blockIdx.x));
    Scratch * __restrict__ xs = d->scratch;
    const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
    xray_start(xs, xr);
    if (bid < fused_row_tiles) {
        fused_wo_stage<true, NtWo>(d, step, bid, smem, s_res_next, s_res0, 1);
    }
    xray_mark(xs, xr, 13);
    if (!fused_loop_ffn_ctrl_router_stage(d, bid, smem, s_res_next, s_res0, s_experts, s_coeffs, 2, xr)) return;
    if (!fused_gate_up_stage<GateQuant, NtMoe, false, true>(d, bid, smem, s_experts, s_ue4m3_lut, 3, xr, 18)) return;
    if (bid < fused_row_tiles) {
        fused_down_stage<DownQuant, (NextMode >= 0), NtMoe>(d, step, bid, smem, s_experts, s_coeffs, s_ue4m3_lut, s_res_out, 4);
    }
    xray_mark(xs, xr, 20);
    if constexpr (NextMode == 0 || NextMode == 1) {
        if (!fused_next_read_coop144<(NextMode == 1)>(xs, d->next_read, s_res_out, bid, smem, 5)) return;
        xray_mark(xs, xr, 21);
    } else if constexpr (NextMode == 2 || NextMode == 3) {
        if (!fused_next_loop_attn_ctrl_stage<(NextMode == 3)>(d, s_res_out, bid, smem, 5, xr)) return;
    }
}

template<int NextMode>
__global__ __launch_bounds__(256, 4) void prepare_pass_fused_q8_decode(
        Scratch * __restrict__ s,
        const float * __restrict__ ctrl_query,
        const int8_t * __restrict__ down_msg_q8_q,
        const __half * __restrict__ down_msg_q8_sc,
        const FusedTailDesc * __restrict__ next_desc = nullptr,
        Scratch * xray_s = nullptr) {
    const int bid = readfirst_dec_i(int(blockIdx.x));
    const int tid = int(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const bool xr = (xray_s != nullptr) && (bid == 0) && (tid == 0);
    const uint64_t t0 = xr ? inkling_realtime() : 0ull;

    __shared__ union {
        struct {
            float bank_sq[8];
            struct {
                float part[5][8];
                float w[2];
            } coeff;
            float dots[4][5];
        } prep;
        FusedTailShared ft;
    } smem;

    // Stage 1: normalize bank[0] (s->blocks[2]) and bank[1] (s->residual[0]) + copy prelude -> residual[0]
    if (bid < 2) {
        const float4 * src = reinterpret_cast<const float4 *>(bid ? s->residual[0] : s->blocks[2]);
        const float4 * pre = bid ? reinterpret_cast<const float4 *>(s->prelude) : nullptr;
        float4 * res = bid ? reinterpret_cast<float4 *>(s->residual[0]) : nullptr;
        float4 * bn = reinterpret_cast<float4 *>(s->bank_norm[bid]);
        uint2 * bn16 = reinterpret_cast<uint2 *>(s->bank_norm_f16[bid]);
        const float4 x0 = src[tid];
        const float4 x1 = src[tid + 256];
        float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, fmaf(x0.w, x0.w, 0.0f))));
        sq = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, sq))));
        float4 x2{};
        if (tid < 64) {
            x2 = src[tid + 512];
            sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x2.z, x2.z, fmaf(x2.w, x2.w, sq))));
        }
        sq = wave_sum_dpp32(sq);
        if (lane == 0) smem.prep.bank_sq[wave_id] = sq;
        lds_sync();
        const float sum_sq = ((smem.prep.bank_sq[0] + smem.prep.bank_sq[1]) + (smem.prep.bank_sq[2] + smem.prep.bank_sq[3]))
                           + ((smem.prep.bank_sq[4] + smem.prep.bank_sq[5]) + (smem.prep.bank_sq[6] + smem.prep.bank_sq[7]));
        const float inv = rsqrtf(sum_sq / width + epsilon);
        auto store_one = [&](int i4, const float4 & x) {
            const float4 n{x.x * inv, x.y * inv, x.z * inv, x.w * inv};
            bn[i4] = n;
            struct { Half2 a, b; } h{
                Half2{static_cast<_Float16>(n.x), static_cast<_Float16>(n.y)},
                Half2{static_cast<_Float16>(n.z), static_cast<_Float16>(n.w)}
            };
            __builtin_memcpy(&bn16[i4], &h, 8);
            if (bid) res[i4] = pre[i4];
        };
        store_one(tid, x0);
        store_one(tid + 256, x1);
        if (tid < 64) store_one(tid + 512, x2);
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return;

    // Stage 2: compute msg_coeff, msg_scale, msg_f16 for all 48 channels (12 layers x 4 streams)
    if (bid < 48) {
        const int s_ch = bid;
        const float * __restrict__ bn0 = s->bank_norm[0];
        const float * __restrict__ bn1 = s->bank_norm[1];
        const float * __restrict__ qp = ctrl_query + size_t(s_ch) * width;
        float av[9], bv[9];
        float sa = 0.0f, sb = 0.0f, aa = 0.0f, ab = 0.0f, bb = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int idx = (k * 8 + wave_id) * 32 + lane;
            const float a = bn0[idx];
            const float b = bn1[idx];
            const float q = qp[idx];
            av[k] = a;
            bv[k] = b;
            sa = fmaf(q, a, sa);
            sb = fmaf(q, b, sb);
            aa = fmaf(a, a, aa);
            ab = fmaf(a, b, ab);
            bb = fmaf(b, b, bb);
        }
        sa = wave_sum_dpp32(sa);
        sb = wave_sum_dpp32(sb);
        aa = wave_sum_dpp32(aa);
        ab = wave_sum_dpp32(ab);
        bb = wave_sum_dpp32(bb);
        if (lane == 0) {
            smem.prep.coeff.part[0][wave_id] = sa;
            smem.prep.coeff.part[1][wave_id] = sb;
            smem.prep.coeff.part[2][wave_id] = aa;
            smem.prep.coeff.part[3][wave_id] = ab;
            smem.prep.coeff.part[4][wave_id] = bb;
        }
        lds_sync();
        if (tid == 0) {
            auto sum8 = [](const float * p) {
                return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            };
            const float t_sa = sum8(smem.prep.coeff.part[0]);
            const float t_sb = sum8(smem.prep.coeff.part[1]);
            const float t_aa = sum8(smem.prep.coeff.part[2]);
            const float t_ab = sum8(smem.prep.coeff.part[3]);
            const float t_bb = sum8(smem.prep.coeff.part[4]);
            const float s0 = t_sa / 48.0f;
            const float s1 = t_sb / 48.0f;
            const float top = fmaxf(s0, s1);
            const float ea = expf(s0 - top);
            const float eb = expf(s1 - top);
            const float wa = ea / (ea + eb);
            const float wb = eb / (ea + eb);
            const float squares = fmaxf(0.0f, wa * wa * t_aa + 2.0f * wa * wb * t_ab + wb * wb * t_bb);
            float * mc = &s->msg_coeff[0][0][0];
            float * ms = &s->msg_scale[0][0];
            mc[s_ch * 2 + 0] = wa;
            mc[s_ch * 2 + 1] = wb;
            ms[s_ch] = rsqrtf(squares / width + epsilon);
            smem.prep.coeff.w[0] = wa;
            smem.prep.coeff.w[1] = wb;
        }
        lds_sync();
        const float wa = smem.prep.coeff.w[0];
        const float wb = smem.prep.coeff.w[1];
        _Float16 * __restrict__ m_dst = &s->msg_f16[0][0][0] + size_t(s_ch) * width;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int kb = k * 8 + wave_id;
            const int idx = kb * 32 + lane;
            const float mv = fmaf(wa, av[k], wb * bv[k]);
            m_dst[idx] = static_cast<_Float16>(mv);
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return;

    // Stage 3: project_messages in contiguous Q8 weights (7.07 MB NT) x FP16 msg_f16 across ALL 168 blocks!
    constexpr int k_blocks = width / 32; // 72
    const int kb = tid >> 1;
    const float * __restrict__ ms_base = &s->msg_scale[0][0];
    float * __restrict__ mp_base = &s->msg_partial[0][0][0];
    for (int job = bid; job < 48 * 16; job += fused_grid) {
        const int s_ch = job >> 4;
        const int row0 = (job & 15) * 4;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (tid < 144) {
            const uint4 * __restrict__ mp = reinterpret_cast<const uint4 *>(
                &s->msg_f16[0][0][0] + size_t(s_ch) * width);
            const uint4 m0 = inkling_gload(mp + tid * 2 + 0);
            const uint4 m1 = inkling_gload(mp + tid * 2 + 1);
            Half2 h[8];
            __builtin_memcpy(&h[0], &m0, 16);
            __builtin_memcpy(&h[4], &m1, 16);
            const float x0 = float(h[0][0]), x1 = float(h[0][1]), x2 = float(h[1][0]), x3 = float(h[1][1]);
            const float x4 = float(h[2][0]), x5 = float(h[2][1]), x6 = float(h[3][0]), x7 = float(h[3][1]);
            const float x8 = float(h[4][0]), x9 = float(h[4][1]), xa = float(h[5][0]), xb = float(h[5][1]);
            const float xc = float(h[6][0]), xd = float(h[6][1]), xe = float(h[7][0]), xf = float(h[7][1]);
            const size_t r_base = size_t(s_ch) * 64 + row0;
            auto eval_row = [&](size_t r) -> float {
                const uint4 wq = inkling_gload(reinterpret_cast<const uint4 *>(down_msg_q8_q + r * width) + tid);
                const float wsc = __half2float(inkling_gload(down_msg_q8_sc + r * k_blocks + kb));
                auto sb = [](uint32_t w, int sh) -> float {
                    return float(static_cast<int8_t>((w >> sh) & 0xFFu));
                };
                float s_acc = sb(wq.x, 0) * x0;
                s_acc = fmaf(sb(wq.x, 8),  x1, s_acc);
                s_acc = fmaf(sb(wq.x, 16), x2, s_acc);
                s_acc = fmaf(sb(wq.x, 24), x3, s_acc);
                s_acc = fmaf(sb(wq.y, 0),  x4, s_acc);
                s_acc = fmaf(sb(wq.y, 8),  x5, s_acc);
                s_acc = fmaf(sb(wq.y, 16), x6, s_acc);
                s_acc = fmaf(sb(wq.y, 24), x7, s_acc);
                s_acc = fmaf(sb(wq.z, 0),  x8, s_acc);
                s_acc = fmaf(sb(wq.z, 8),  x9, s_acc);
                s_acc = fmaf(sb(wq.z, 16), xa, s_acc);
                s_acc = fmaf(sb(wq.z, 24), xb, s_acc);
                s_acc = fmaf(sb(wq.w, 0),  xc, s_acc);
                s_acc = fmaf(sb(wq.w, 8),  xd, s_acc);
                s_acc = fmaf(sb(wq.w, 16), xe, s_acc);
                s_acc = fmaf(sb(wq.w, 24), xf, s_acc);
                return s_acc * wsc;
            };
            d0 = eval_row(r_base + 0);
            d1 = eval_row(r_base + 1);
            d2 = eval_row(r_base + 2);
            d3 = eval_row(r_base + 3);
        }
        if (wave_id < 5) {
            d0 = wave_sum_dpp32(d0);
            d1 = wave_sum_dpp32(d1);
            d2 = wave_sum_dpp32(d2);
            d3 = wave_sum_dpp32(d3);
            if (lane == 0) {
                smem.prep.dots[0][wave_id] = d0;
                smem.prep.dots[1][wave_id] = d1;
                smem.prep.dots[2][wave_id] = d2;
                smem.prep.dots[3][wave_id] = d3;
            }
        }
        lds_sync();
        if (tid < 4) {
            const float * p = smem.prep.dots[tid];
            const float sum = ((p[0] + p[1]) + (p[2] + p[3])) + p[4];
            mp_base[s_ch * 64 + row0 + tid] = ms_base[s_ch] * sum;
        }
        lds_sync();
    }

    // Stage 4 (Pack #4): fuse pass-start ip=6 loop_attn_ctrl directly on Q8 weights!
    if constexpr (NextMode == 2 || NextMode == 3) {
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return;
        __shared__ float s_res_out[16];
        if (bid < fused_row_tiles && tid < 16) {
            s_res_out[tid] = s->residual[0][bid * 16 + tid];
        }
        lds_sync();
        if (!fused_next_loop_attn_ctrl_stage<(NextMode == 3)>(next_desc, s_res_out, bid, smem.ft, 5, false)) return;
    }

    if (xr) {
        atomicAdd(reinterpret_cast<unsigned long long *>(&xray_s->xray_ticks[29]),
                  static_cast<unsigned long long>(inkling_realtime() - t0));
    }
}

// ============================================================================
// Phase 2: Zero-Spill Persistent 168x256 Multi-Layer Local-Run Decode Megakernel
// Fuses embed + leading global tail + contiguous local layers (QKV + LocalAttn + W_o +
// FFN/LoopCtrl + Router + MoE GateUp + Down + NextRead + optional aux capture) into 1 launch!
// ============================================================================

struct MegaRed3Smem {
    alignas(16) float s_sum[3][8][132];
    float s_max[3][8];
    float s_norm[3][8];
};

template<bool ShortOnly = false>
union MegaLocalRunShared {
    FusedTailShared ft;
    struct {
        float partials[2][8][16];
        float rms[3];
    } qkv;
    std::conditional_t<ShortOnly, uint32_t, AttendPrepSmem<128, kv_kind_q8>> prep;
    struct {
        AttendPrepSmem<128, kv_kind_q8> prep;
        alignas(16) float s_sum[8][132];
        float s_max[8];
        float s_norm[8];
    } att1;
    std::conditional_t<ShortOnly, uint32_t, MegaRed3Smem> red3;
    struct {
        float bank_sq[8];
        struct {
            float part[5][8];
            float w[2];
        } coeff;
        float dots[4][5];
    } prep_pass;
};

template<int GridN = mega_run_grid, bool ShortOnly = false>
__device__ __forceinline__ bool mega_prepare_pass_core_168(
        Scratch * __restrict__ s, int bid, MegaLocalRunShared<ShortOnly> & smem, int salt, bool pre_bar) {
    if (pre_bar) {
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;
    }
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;

    // Stage 1: normalize bank[0] (s->blocks[2]) and bank[1] (s->residual[0]) + copy prelude -> residual[0]
    if (bid < 2) {
        const float4 * src = reinterpret_cast<const float4 *>(bid ? s->residual[0] : s->blocks[2]);
        const float4 * pre = bid ? reinterpret_cast<const float4 *>(s->prelude) : nullptr;
        float4 * res = bid ? reinterpret_cast<float4 *>(s->residual[0]) : nullptr;
        float4 * bn = reinterpret_cast<float4 *>(s->bank_norm[bid]);
        uint2 * bn16 = reinterpret_cast<uint2 *>(s->bank_norm_f16[bid]);
        const float4 x0 = src[tid];
        const float4 x1 = src[tid + 256];
        float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, fmaf(x0.w, x0.w, 0.0f))));
        sq = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, sq))));
        float4 x2{};
        if (tid < 64) {
            x2 = src[tid + 512];
            sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x2.z, x2.z, fmaf(x2.w, x2.w, sq))));
        }
        sq = wave_sum_dpp32(sq);
        if (lane == 0) smem.prep_pass.bank_sq[wave_id] = sq;
        lds_sync();
        const float sum_sq = ((smem.prep_pass.bank_sq[0] + smem.prep_pass.bank_sq[1])
                            + (smem.prep_pass.bank_sq[2] + smem.prep_pass.bank_sq[3]))
                           + ((smem.prep_pass.bank_sq[4] + smem.prep_pass.bank_sq[5])
                            + (smem.prep_pass.bank_sq[6] + smem.prep_pass.bank_sq[7]));
        const float inv = rsqrtf(sum_sq / width + epsilon);
        auto store_one = [&](int i4, const float4 & x) {
            const float4 n{x.x * inv, x.y * inv, x.z * inv, x.w * inv};
            bn[i4] = n;
            struct { Half2 a, b; } h{
                Half2{static_cast<_Float16>(n.x), static_cast<_Float16>(n.y)},
                Half2{static_cast<_Float16>(n.z), static_cast<_Float16>(n.w)}
            };
            __builtin_memcpy(&bn16[i4], &h, 8);
            if (bid) res[i4] = pre[i4];
        };
        store_one(tid, x0);
        store_one(tid + 256, x1);
        if (tid < 64) store_one(tid + 512, x2);
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;

    // Stage 2: compute msg_coeff, msg_scale, msg_f16 for all 48 channels (12 layers x 4 streams)
    if (bid < 48) {
        const int s_ch = bid;
        const float * __restrict__ bn0 = s->bank_norm[0];
        const float * __restrict__ bn1 = s->bank_norm[1];
        const float * __restrict__ qp = s->prep_ctrl_query + size_t(s_ch) * width;
        float sa = 0.0f, sb = 0.0f, aa = 0.0f, ab = 0.0f, bb = 0.0f;
        #pragma nounroll
        for (int k = 0; k < 9; ++k) {
            const int idx = (k * 8 + wave_id) * 32 + lane;
            const float a = bn0[idx];
            const float b = bn1[idx];
            const float q = qp[idx];
            sa = fmaf(q, a, sa);
            sb = fmaf(q, b, sb);
            aa = fmaf(a, a, aa);
            ab = fmaf(a, b, ab);
            bb = fmaf(b, b, bb);
        }
        sa = wave_sum_dpp32(sa);
        sb = wave_sum_dpp32(sb);
        aa = wave_sum_dpp32(aa);
        ab = wave_sum_dpp32(ab);
        bb = wave_sum_dpp32(bb);
        if (lane == 0) {
            smem.prep_pass.coeff.part[0][wave_id] = sa;
            smem.prep_pass.coeff.part[1][wave_id] = sb;
            smem.prep_pass.coeff.part[2][wave_id] = aa;
            smem.prep_pass.coeff.part[3][wave_id] = ab;
            smem.prep_pass.coeff.part[4][wave_id] = bb;
        }
        lds_sync();
        if (tid == 0) {
            auto sum8 = [](const float * p) {
                return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
            };
            const float t_sa = sum8(smem.prep_pass.coeff.part[0]);
            const float t_sb = sum8(smem.prep_pass.coeff.part[1]);
            const float t_aa = sum8(smem.prep_pass.coeff.part[2]);
            const float t_ab = sum8(smem.prep_pass.coeff.part[3]);
            const float t_bb = sum8(smem.prep_pass.coeff.part[4]);
            const float s0 = t_sa / 48.0f;
            const float s1 = t_sb / 48.0f;
            const float top = fmaxf(s0, s1);
            const float ea = expf(s0 - top);
            const float eb = expf(s1 - top);
            const float wa = ea / (ea + eb);
            const float wb = eb / (ea + eb);
            const float squares = fmaxf(0.0f, wa * wa * t_aa + 2.0f * wa * wb * t_ab + wb * wb * t_bb);
            float * mc = &s->msg_coeff[0][0][0];
            float * ms = &s->msg_scale[0][0];
            mc[s_ch * 2 + 0] = wa;
            mc[s_ch * 2 + 1] = wb;
            ms[s_ch] = rsqrtf(squares / width + epsilon);
            smem.prep_pass.coeff.w[0] = wa;
            smem.prep_pass.coeff.w[1] = wb;
        }
        lds_sync();
        const float wa = smem.prep_pass.coeff.w[0];
        const float wb = smem.prep_pass.coeff.w[1];
        _Float16 * __restrict__ m_dst = &s->msg_f16[0][0][0] + size_t(s_ch) * width;
        #pragma nounroll
        for (int k = 0; k < 9; ++k) {
            const int kb = k * 8 + wave_id;
            const int idx = kb * 32 + lane;
            const float mv = fmaf(wa, bn0[idx], wb * bn1[idx]);
            m_dst[idx] = static_cast<_Float16>(mv);
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN))) return false;

    // Stage 3: project_messages in contiguous Q8 weights (7.07 MB NT) x FP16 msg_f16 across ALL blocks!
    constexpr int k_blocks = width / 32; // 72
    const int kb = tid >> 1;
    const int8_t * __restrict__ down_msg_q8_q = s->prep_down_msg_q8_q;
    const __half * __restrict__ down_msg_q8_sc = s->prep_down_msg_q8_sc;
    const float * __restrict__ ms_base = &s->msg_scale[0][0];
    float * __restrict__ mp_base = &s->msg_partial[0][0][0];
    #pragma nounroll
    for (int job = bid; job < 48 * 16; job += GridN) {
        const int s_ch = job >> 4;
        const int row0 = (job & 15) * 4;
        float4 x0{}, x1{}, x2{}, x3{};
        if (tid < 144) {
            const uint4 * __restrict__ mp = reinterpret_cast<const uint4 *>(
                &s->msg_f16[0][0][0] + size_t(s_ch) * width);
            const uint4 m0 = inkling_gload(mp + tid * 2 + 0);
            const uint4 m1 = inkling_gload(mp + tid * 2 + 1);
            Half2 h[8];
            __builtin_memcpy(&h[0], &m0, 16);
            __builtin_memcpy(&h[4], &m1, 16);
            x0 = float4{float(h[0][0]), float(h[0][1]), float(h[1][0]), float(h[1][1])};
            x1 = float4{float(h[2][0]), float(h[2][1]), float(h[3][0]), float(h[3][1])};
            x2 = float4{float(h[4][0]), float(h[4][1]), float(h[5][0]), float(h[5][1])};
            x3 = float4{float(h[6][0]), float(h[6][1]), float(h[7][0]), float(h[7][1])};
        }
        const size_t r_base = size_t(s_ch) * 64 + row0;
        #pragma nounroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            float d_val = 0.0f;
            if (tid < 144) {
                const size_t r = r_base + r_i;
                const bool ctrl_nt = (s->xray_flags & 8u) != 0u;
                const uint4 wq = inkling_ctrl_load(reinterpret_cast<const uint4 *>(down_msg_q8_q + r * width) + tid, ctrl_nt);
                const float wsc = __half2float(inkling_ctrl_load(down_msg_q8_sc + r * k_blocks + kb, ctrl_nt));
                d_val = dot_q8_u4_f4x4(wq, wsc, x0, x1, x2, x3, 0.0f);
            }
            if (wave_id < 5) {
                d_val = wave_sum_dpp32(d_val);
                if (lane == 0) smem.prep_pass.dots[r_i][wave_id] = d_val;
            }
        }
        lds_sync();
        if (tid < 4) {
            const float * p = smem.prep_pass.dots[tid];
            const float sum = ((p[0] + p[1]) + (p[2] + p[3])) + p[4];
            mp_base[s_ch * 64 + row0 + tid] = ms_base[s_ch] * sum;
        }
        lds_sync();
    }
    return inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN));
}

template<int GridN = mega_run_grid, bool ShortOnly = false>
__device__ __forceinline__ bool mega_embed_stage_168(
        Scratch * __restrict__ s, int bid,
        InputStep step, const Step * __restrict__ host_step_src,
        MegaLocalRunShared<ShortOnly> & smem, int salt) {
    if (bid == 0) {
        const int tid = mega_stage_tid(salt);
        const int wave_id = readfirst_dec_i(tid >> 5);
        const int lane = tid & 31;
        __shared__ int s_tok;
        if (tid == 0) {
            const Step st = host_step_src ? *host_step_src : Step{step.token(), step.position()};
            if (host_step_src) s->graph_input = st;
            s_tok = st.token;
        }
        lds_sync();
        const Q8 * __restrict__ embed_w = s->embed_w;
        const float * __restrict__ embed_norm = s->embed_norm;
        const float * __restrict__ attn0_norm = s->attn0_norm;
        const Q8 * __restrict__ row = embed_w + size_t(s_tok) * (width / 32);
        float x[9];
        float sq0 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int kb = k * 8 + wave_id;
            const Q8 & w = row[kb];
            const float v = __half2float(w.scale) * float(w.values[lane]);
            x[k] = v;
            sq0 = fmaf(v, v, sq0);
        }
        sq0 = wave_sum_dpp32(sq0);
        if (lane == 0) smem.ft.ffn.reduce[wave_id] = sq0;
        lds_sync();
        const float inv0 = rsqrtf((((smem.ft.ffn.reduce[0] + smem.ft.ffn.reduce[1])
                                  + (smem.ft.ffn.reduce[2] + smem.ft.ffn.reduce[3]))
                                 + ((smem.ft.ffn.reduce[4] + smem.ft.ffn.reduce[5])
                                  + (smem.ft.ffn.reduce[6] + smem.ft.ffn.reduce[7]))) / width + epsilon);
        float sq1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int idx = (k * 8 + wave_id) * 32 + lane;
            const float r = x[k] * inv0 * embed_norm[idx];
            x[k] = r;
            s->residual[0][idx] = r;
            sq1 = fmaf(r, r, sq1);
        }
        sq1 = wave_sum_dpp32(sq1);
        if (lane == 0) smem.ft.ffn.reduce[wave_id] = sq1;
        lds_sync();
        const float inv1 = rsqrtf((((smem.ft.ffn.reduce[0] + smem.ft.ffn.reduce[1])
                                  + (smem.ft.ffn.reduce[2] + smem.ft.ffn.reduce[3]))
                                 + ((smem.ft.ffn.reduce[4] + smem.ft.ffn.reduce[5])
                                  + (smem.ft.ffn.reduce[6] + smem.ft.ffn.reduce[7]))) / width + epsilon);
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int kb = k * 8 + wave_id;
            const int idx = kb * 32 + lane;
            inkling_quantize_wave_q8(x[k] * inv1 * attn0_norm[idx], s->input_q8[0][kb], lane);
        }
    }
    return inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(GridN));
}

__device__ __forceinline__ bool mega_want_ovl_gate(const Scratch * __restrict__ xs, int pos, bool is_local = false) {
    const uint32_t f = xs->xray_flags;
    return ((f & 16u) != 0u) || (((f & 4u) != 0u) && (is_local || pos <= 1024));
}

template<bool NtDense = true, bool ThreeStreams = false, int GridN = mega_run_grid, bool ShortOnly = false, bool DeferGate = false>
__device__ __forceinline__ bool mega_qkv_stage_168(
        const FusedQkvDesc * __restrict__ qd, Scratch * __restrict__ xs, int bid,
        MegaLocalRunShared<ShortOnly> & smem, int salt, bool xr = false, uint32_t * out_next_attn_gen = nullptr,
        bool apply_rms = false, float * out_gate_rms = nullptr, int pos_cur = 0) {
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int r_row = lane >> 1;
    const int hq = lane & 1;
    constexpr int blocks = width / 32; // 72
    const Projections & requests = qd->requests;
    const bool ovl_gate = DeferGate && mega_want_ovl_gate(xs, pos_cur, qd->k_dynamic == nullptr);
    const int total_tiles = readfirst_dec_i(
        ovl_gate ? (requests.tile16_blocks - (q_width / 16)) : requests.tile16_blocks);
    const int full_end = readfirst_dec_i((total_tiles / GridN) * GridN);
    const int rem_tiles = readfirst_dec_i(total_tiles - full_end);
    const bool use_qsplit = (GridN < 216) && (rem_tiles > 0 && rem_tiles * 4 <= GridN);
    const int loop_end = readfirst_dec_i(use_qsplit ? full_end : total_tiles);

    xray_start(xs, xr);
    if (apply_rms) {
        constexpr int n_st = ThreeStreams ? 3 : 1;
        if (wave_id < n_st) {
            const float flag = xs->rms[wave_id];
            if (flag > 0.0f) {
                if (lane == 0) smem.qkv.rms[wave_id] = flag;
            } else {
                const float * __restrict__ o_sq = &xs->dr_out_sq[0][0] + wave_id * 72;
                float p_sq = o_sq[lane] + o_sq[32 + lane];
                if (lane < 8) p_sq += o_sq[64 + lane];
                const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + epsilon);
                if (lane == 0) smem.qkv.rms[wave_id] = inv;
            }
        }
        lds_sync();
    }
    if (out_gate_rms) *out_gate_rms = apply_rms ? readfirst_dec_f(smem.qkv.rms[0]) : 1.0f;

    const int b_qkv = (GridN == 216) ? readfirst_dec_i(wgp_bal_bid_216(bid)) : bid;
    int pb = 0;
    #pragma nounroll
    for (int tile_id = b_qkv; tile_id < loop_end; tile_id += GridN, pb ^= 1) {
        int m_tile = tile_id;
        int op = 0;
        for (; op + 1 < requests.count; ++op) {
            const int tiles = (requests.op[op].rows + 15) >> 4;
            if (m_tile < tiles) break;
            m_tile -= tiles;
        }
        const Projection & p = requests.op[op];
        const int row = (m_tile << 4) + r_row;
        const Q8Tile16 * tiles = static_cast<const Q8Tile16 *>(p.weights) + size_t(m_tile) * blocks;
        float sum = dot_q8_tile16_range_pipelined<8, blocks, NtDense>(tiles, p.x_q8, blocks, wave_id, lane, r_row, hq);
        sum = wave_xor1_add_dec(sum);
        if (hq == 0) smem.qkv.partials[pb][wave_id][r_row] = sum;
        lds_sync();
        if (wave_id == 0 && hq == 0 && row < p.rows) {
            const float acc = ((smem.qkv.partials[pb][0][r_row] + smem.qkv.partials[pb][1][r_row])
                             + (smem.qkv.partials[pb][2][r_row] + smem.qkv.partials[pb][3][r_row]))
                            + ((smem.qkv.partials[pb][4][r_row] + smem.qkv.partials[pb][5][r_row])
                             + (smem.qkv.partials[pb][6][r_row] + smem.qkv.partials[pb][7][r_row]));
            const float rms_mul = apply_rms
                ? (ThreeStreams
                    ? ((p.x_q8 == xs->input_q8[0]) ? smem.qkv.rms[0]
                        : ((p.x_q8 == xs->input_q8[1]) ? smem.qkv.rms[1] : smem.qkv.rms[2]))
                    : smem.qkv.rms[0])
                : 1.0f;
            p.y[row] = acc * rms_mul;
        }
    }
    if constexpr (GridN < 216) {
        if (use_qsplit) {
            if (bid < rem_tiles * 4) {
                int m_tile = full_end + (bid >> 2);
                const int row_q = bid & 3;
                int op = 0;
                for (; op + 1 < requests.count; ++op) {
                    const int tiles = (requests.op[op].rows + 15) >> 4;
                    if (m_tile < tiles) break;
                    m_tile -= tiles;
                }
                const Projection & p = requests.op[op];
                const int k_sub = lane >> 3;      // 0..3
                const int l8 = lane & 7;          // 0..7
                const int r_sub = l8 >> 1;        // 0..3
                const int hq_sub = l8 & 1;        // 0..1
                const int r_eff = row_q * 4 + r_sub;
                const int ks = wave_id * 4 + k_sub;
                const Q8Tile16 * w0 = static_cast<const Q8Tile16 *>(p.weights) + size_t(m_tile) * blocks + wave_id * 4;
                const uint32_t v_off = uint32_t(k_sub) * uint32_t(sizeof(Q8Tile16)) + uint32_t(r_eff * 2 + hq_sub) * 16u;
                const uint32_t s_off = uint32_t(k_sub) * uint32_t(sizeof(Q8Tile16)) + 512u + uint32_t(r_eff) * 2u;
                const uint32_t xq_off = uint32_t(hq_sub) * 16u;
                uint4 vA, vB, vC{}; __half wsA, wsB, wsC{};
                load_q8_tile16_uni<NtDense>(w0,      v_off, s_off, vA, wsA);
                load_q8_tile16_uni<NtDense>(w0 + 32, v_off, s_off, vB, wsB);
                if (wave_id < 2) load_q8_tile16_uni<NtDense>(w0 + 64, v_off, s_off, vC, wsC);
                const Q8ActHalfVgpr xA = load_q8_act_half_vgpr(p.x_q8 + ks, xq_off);
                const Q8ActHalfVgpr xB = load_q8_act_half_vgpr(p.x_q8 + ks + 32, xq_off);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                float sum = eval_q8_half_dot(vA, wsA, xA.scale, xA.q.x, xA.q.y, xA.q.z, xA.q.w);
                sum += eval_q8_half_dot(vB, wsB, xB.scale, xB.q.x, xB.q.y, xB.q.z, xB.q.w);
                if (wave_id < 2) {
                    const Q8ActHalfVgpr xC = load_q8_act_half_vgpr(p.x_q8 + ks + 64, xq_off);
                    sum += eval_q8_half_dot(vC, wsC, xC.scale, xC.q.x, xC.q.y, xC.q.z, xC.q.w);
                }
                sum = wave_xor1_add_dec(sum);
                sum += __shfl_xor(sum, 8, 32);
                sum += __shfl_xor(sum, 16, 32);
                if (k_sub == 0 && hq_sub == 0) smem.qkv.partials[pb][wave_id][r_sub] = sum;
                lds_sync();
                if (wave_id == 0 && k_sub == 0 && hq_sub == 0) {
                    const int row = (m_tile << 4) + r_eff;
                    if (row < p.rows) {
                        const float acc = ((smem.qkv.partials[pb][0][r_sub] + smem.qkv.partials[pb][1][r_sub])
                                         + (smem.qkv.partials[pb][2][r_sub] + smem.qkv.partials[pb][3][r_sub]))
                                        + ((smem.qkv.partials[pb][4][r_sub] + smem.qkv.partials[pb][5][r_sub])
                                         + (smem.qkv.partials[pb][6][r_sub] + smem.qkv.partials[pb][7][r_sub]));
                        const float rms_mul = apply_rms
                            ? (ThreeStreams
                                ? ((p.x_q8 == xs->input_q8[0]) ? smem.qkv.rms[0]
                                    : ((p.x_q8 == xs->input_q8[1]) ? smem.qkv.rms[1] : smem.qkv.rms[2]))
                                : smem.qkv.rms[0])
                            : 1.0f;
                        p.y[row] = acc * rms_mul;
                    }
                }
            }
        }
    }

    if (out_next_attn_gen && threadIdx.x == 0) {
        *out_next_attn_gen = (inkling_load_gl2_u32(&xs->attn_bar[32]) + (1u << 16)) & 0xffff0000u;
    }
    xray_mark(xs, xr, 0);
    if (!inkling_grid_barrier(&qd->mega_bar[0], &qd->mega_bar[32], uint32_t(GridN))) return false;
    xray_mark(xs, xr, 1);
    return true;
}

template<bool NonTemporal = false>
__device__ __forceinline__ void attend_stripe_1head_q8_local(
        const uint32_t * __restrict__ s_q_i8_h,
        float q_sc_attn,
        const __half * __restrict__ s_k_sc, const __half * __restrict__ s_v_sc,
        const Half2 * __restrict__ s_qh0_h, const Half2 * __restrict__ s_qh1_h,
        const float * __restrict__ s_rval_h,
        const float * __restrict__ bias, float sink_val,
        Slot slot, int position, int kv_head, int lane, int start, int end, int stripe,
        const uint2 * __restrict__ s_k_cur, const uint2 * __restrict__ s_v_cur,
        float (&sums)[4], float & max_score, float & norm) {
    const int hist_end = readfirst_dec_i(min(end, position));
    const int rel_end = readfirst_dec_i(hist_end - start);
    constexpr float log2e = 1.4426950408889634f;
    if (rel_end > 0) {
        const int row_start = readfirst_dec_i(wrap_q8_row(start, slot.capacity));
        const int page_idx = readfirst_dec_i(uint32_t(row_start) >> 11);
        const int page_in_start = readfirst_dec_i(row_start & 2047);
        const char * const k_page = inkling_uniform_ptr(slot.k_pages[page_idx]);
        const char * const v_page = inkling_uniform_ptr(slot.v_pages[page_idx]);
        int rel_base = readfirst_dec_i(stripe * 2);
        if (rel_base < rel_end) {
            const int t_sub = lane >> 4;
            const int d_sub = lane & 15;
            const uint2 q_u2 = *reinterpret_cast<const uint2 *>(&s_q_i8_h[d_sub * 2]);
            const float q_sc_log2 = readfirst_dec_f(q_sc_attn * log2e);
            const float r_val = s_rval_h[d_sub];
            float l_sums[8]{};
            float l_max = -INFINITY;
            float l_norm = 0.0f;
            auto load_bias_u2 = [&](int r_base) -> float {
                const int dist = readfirst_dec_i(position - (start + r_base)) - t_sub;
                return (uint32_t(dist) < uint32_t(window))
                    ? inkling_gload(&bias[dist * rel_width + d_sub]) : 0.0f;
            };
            auto eval_u2_1h = [&](uint2 k_u2, uint2 v_u2, __half k_sc_h, __half v_sc_h, float b_val) {
                const float k_sc = __half2float(k_sc_h);
                const float v_sc = __half2float(v_sc_h);
                const float vf[8] = {
                    float(inkling_sbfe_i8<0>(v_u2.x)),  float(inkling_sbfe_i8<8>(v_u2.x)),
                    float(inkling_sbfe_i8<16>(v_u2.x)), float(inkling_sbfe_i8<24>(v_u2.x)),
                    float(inkling_sbfe_i8<0>(v_u2.y)),  float(inkling_sbfe_i8<8>(v_u2.y)),
                    float(inkling_sbfe_i8<16>(v_u2.y)), float(inkling_sbfe_i8<24>(v_u2.y))
                };
                int32_t acc = inkling_sudot4(k_u2.x, q_u2.x, 0);
                acc = inkling_sudot4(k_u2.y, q_u2.y, acc);
                const float idot = sub16_sum_dpp(float(acc));
                const float mask = __half2float(__float2half_rn(sub16_sum_dpp(r_val * b_val) - sink_val));
                const float score = fmaf(idot, k_sc * q_sc_log2, mask * log2e);
                const float ms = l_max;
                if (score > ms) {
                    const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - score);
                    l_norm = fmaf(l_norm, ow, 1.0f);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) l_sums[j] = fmaf(l_sums[j], ow, v_sc * vf[j]);
                    l_max = score;
                } else {
                    const float w = exp2f(score - ms);
                    const float wv = w * v_sc;
                    l_norm += w;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) l_sums[j] = fmaf(wv, vf[j], l_sums[j]);
                }
            };
            const uint2 * kp_u2 = reinterpret_cast<const uint2 *>(k_page);
            const uint2 * vp_u2 = reinterpret_cast<const uint2 *>(v_page);
            constexpr uint32_t step_u2 = uint32_t(16 * kv_heads * 16);
            uint32_t idx = uint32_t(((page_in_start + rel_base + t_sub) * kv_heads + kv_head) * 16 + d_sub);
            if (rel_base + 16 < rel_end) {
                uint2 kA = kv_page_load<NonTemporal>(kp_u2 + idx);
                uint2 vA = kv_page_load<NonTemporal>(vp_u2 + idx);
                float bA = load_bias_u2(rel_base);
                __half ksA = s_k_sc[rel_base + t_sub];
                __half vsA = s_v_sc[rel_base + t_sub];
                #pragma nounroll
                for (; rel_base + 16 < rel_end; ) {
                    const int next_rel = readfirst_dec_i(rel_base + 16);
                    idx += step_u2;
                    uint2 kB{}, vB{};
                    float bB = 0.0f;
                    __half ksB{}, vsB{};
                    if (next_rel + t_sub < rel_end) {
                        kB = kv_page_load<NonTemporal>(kp_u2 + idx);
                        vB = kv_page_load<NonTemporal>(vp_u2 + idx);
                        bB = load_bias_u2(next_rel);
                        ksB = s_k_sc[next_rel + t_sub];
                        vsB = s_v_sc[next_rel + t_sub];
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    eval_u2_1h(kA, vA, ksA, vsA, bA);
                    kA = kB; vA = vB; bA = bB; ksA = ksB; vsA = vsB;
                    rel_base = next_rel;
                }
                if (rel_base + t_sub < rel_end) {
                    eval_u2_1h(kA, vA, ksA, vsA, bA);
                }
            } else if (rel_base + t_sub < rel_end) {
                const uint2 k0 = kv_page_load<NonTemporal>(kp_u2 + idx);
                const uint2 v0 = kv_page_load<NonTemporal>(vp_u2 + idx);
                const float b0 = load_bias_u2(rel_base);
                eval_u2_1h(k0, v0, s_k_sc[rel_base + t_sub], s_v_sc[rel_base + t_sub], b0);
            }
            const int src = lane >> 1;
            const bool hi = (lane & 1) != 0;
            const float ms0 = l_max;
            const float ms1 = __shfl_xor(ms0, 16, 32);
            const float top2 = fmaxf(ms0, ms1);
            const float ow = (ms0 == -INFINITY) ? 0.0f : exp2f(ms0 - top2);
            const float ns = l_norm * ow;
            norm = ns + __shfl_xor(ns, 16, 32);
            max_score = top2;
            float merged[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float ss = l_sums[j] * ow;
                merged[j] = ss + __shfl_xor(ss, 16, 32);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float lv = __shfl(merged[k], src, 32);
                const float hv = __shfl(merged[4 + k], src, 32);
                sums[k] = hi ? hv : lv;
            }
        }
    }
    if (position >= start && position < end && stripe == 0) {
        const float b_cur0 = (lane < rel_width) ? bias[lane] : 0.0f;
        struct { Half2 h0, h1; } kh, vh;
        const uint2 k_raw = s_k_cur[lane];
        const uint2 v_raw = s_v_cur[lane];
        __builtin_memcpy(&kh, &k_raw, 8);
        __builtin_memcpy(&vh, &v_raw, 8);
        const float v0 = float(vh.h0[0]), v1 = float(vh.h0[1]);
        const float v2 = float(vh.h1[0]), v3 = float(vh.h1[1]);
        const Half2 q0 = s_qh0_h[lane];
        const Half2 q1 = s_qh1_h[lane];
        float dot = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
        dot = __builtin_amdgcn_fdot2(q0, kh.h0, dot, false);
        dot = __builtin_amdgcn_fdot2(q1, kh.h1, dot, false);
#endif
        const float rd = s_rval_h[lane] * b_cur0;
        const float mask = __half2float(__float2half_rn(wave_sum_dpp16(rd) - sink_val));
        const float score = (wave_sum_dpp32(dot) * scale_attn + mask) * log2e;
        const float ms = max_score;
        if (score > ms) {
            const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - score);
            norm = fmaf(norm, ow, 1.0f);
            sums[0] = fmaf(sums[0], ow, v0);
            sums[1] = fmaf(sums[1], ow, v1);
            sums[2] = fmaf(sums[2], ow, v2);
            sums[3] = fmaf(sums[3], ow, v3);
            max_score = score;
        } else {
            const float w = exp2f(score - ms);
            norm += w;
            sums[0] = fmaf(w, v0, sums[0]);
            sums[1] = fmaf(w, v1, sums[1]);
            sums[2] = fmaf(w, v2, sums[2]);
            sums[3] = fmaf(w, v3, sums[3]);
        }
    }
}

template<bool NonTemporal = false>
__device__ __forceinline__ void attend_stripe_1head_q4_local(
        const uint32_t * __restrict__ s_q_i8_h,
        float q_sc_attn,
        const Half2 * __restrict__ s_qh0_h, const Half2 * __restrict__ s_qh1_h,
        const float * __restrict__ s_rval_h,
        const float * __restrict__ bias, float sink_val,
        Slot slot, int position, int kv_head, int lane, int start, int end, int stripe,
        const uint2 * __restrict__ s_k_cur, const uint2 * __restrict__ s_v_cur,
        float (&sums)[4], float & max_score, float & norm) {
    const int hist_end = readfirst_dec_i(min(end, position));
    const int rel_end = readfirst_dec_i(hist_end - start);
    constexpr float log2e = 1.4426950408889634f;
    if (rel_end > 0) {
        const int row_start = readfirst_dec_i(wrap_q8_row(start, slot.capacity));
        const int page_idx = readfirst_dec_i(uint32_t(row_start) >> 11);
        const int page_in_start = readfirst_dec_i(row_start & 2047);
        const char * const k_page = inkling_uniform_ptr(slot.k_pages[page_idx]);
        const char * const v_page = inkling_uniform_ptr(slot.v_pages[page_idx]);
        const __half * __restrict__ ks_g = reinterpret_cast<const __half *>(k_page + kv_q4_sc_offset)
            + (size_t(kv_head) * 2048 + page_in_start) * 4;
        const __half * __restrict__ vs_g = reinterpret_cast<const __half *>(v_page + kv_q4_sc_offset)
            + (size_t(kv_head) * 2048 + page_in_start) * 4;
        int rel_base = readfirst_dec_i(stripe * 2);
        if (rel_base < rel_end) {
            const int t_sub = lane >> 4;
            const int d_sub = lane & 15;
            const int sc_g = d_sub >> 2;
            const uint2 q_u2 = *reinterpret_cast<const uint2 *>(&s_q_i8_h[d_sub * 2]);
            const float q_sc_log2 = readfirst_dec_f(q_sc_attn * log2e);
            const float r_val = s_rval_h[d_sub];
            float l_sums[8]{};
            float l_max = -INFINITY;
            float l_norm = 0.0f;
            const uint32_t * kp_u32 = reinterpret_cast<const uint32_t *>(k_page);
            const uint32_t * vp_u32 = reinterpret_cast<const uint32_t *>(v_page);
            constexpr uint32_t step_u32 = uint32_t(16 * kv_heads * 16);
            uint32_t idx = uint32_t(((page_in_start + rel_base + t_sub) * kv_heads + kv_head) * 16 + d_sub);
            auto eval_q4_1h = [&](uint32_t k_raw32, uint32_t v_raw32, __half k_sc_h, __half v_sc_h, float b_val) {
                const float k_sc = __half2float(k_sc_h);
                const float v_sc = __half2float(v_sc_h);
                const uint32_t k0 = unpack_q4_u16_to_i8x4(uint16_t(k_raw32 & 0xFFFFu));
                const uint32_t k1 = unpack_q4_u16_to_i8x4(uint16_t(k_raw32 >> 16));
                const uint32_t v0 = unpack_q4_u16_to_i8x4(uint16_t(v_raw32 & 0xFFFFu));
                const uint32_t v1 = unpack_q4_u16_to_i8x4(uint16_t(v_raw32 >> 16));
                const float vf[8] = {
                    float(inkling_sbfe_i8<0>(v0)),  float(inkling_sbfe_i8<8>(v0)),
                    float(inkling_sbfe_i8<16>(v0)), float(inkling_sbfe_i8<24>(v0)),
                    float(inkling_sbfe_i8<0>(v1)),  float(inkling_sbfe_i8<8>(v1)),
                    float(inkling_sbfe_i8<16>(v1)), float(inkling_sbfe_i8<24>(v1))
                };
                int32_t acc = inkling_sudot4(k0, q_u2.x, 0);
                acc = inkling_sudot4(k1, q_u2.y, acc);
                const float idot = sub16_sum_dpp(float(acc) * k_sc);
                const float mask = __half2float(__float2half_rn(sub16_sum_dpp(r_val * b_val) - sink_val));
                const float score = fmaf(idot, q_sc_log2, mask * log2e);
                const float ms = l_max;
                if (score > ms) {
                    const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - score);
                    l_norm = fmaf(l_norm, ow, 1.0f);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) l_sums[j] = fmaf(l_sums[j], ow, v_sc * vf[j]);
                    l_max = score;
                } else {
                    const float w = exp2f(score - ms);
                    const float wv = w * v_sc;
                    l_norm += w;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) l_sums[j] = fmaf(wv, vf[j], l_sums[j]);
                }
            };
            auto load_bias_q4 = [&](int r_base) -> float {
                const int dist = readfirst_dec_i(position - (start + r_base)) - t_sub;
                return (uint32_t(dist) < uint32_t(window))
                    ? inkling_gload(&bias[dist * rel_width + d_sub]) : 0.0f;
            };
            #pragma nounroll
            for (; rel_base < rel_end; rel_base += 16, idx += step_u32) {
                if (rel_base + t_sub < rel_end) {
                    const uint32_t k0 = kv_page_load<NonTemporal>(kp_u32 + idx);
                    const uint32_t v0 = kv_page_load<NonTemporal>(vp_u32 + idx);
                    const int sc_i = (rel_base + t_sub) * 4 + sc_g;
                    eval_q4_1h(k0, v0, inkling_gload(ks_g + sc_i), inkling_gload(vs_g + sc_i), load_bias_q4(rel_base));
                }
            }
            const int src = lane >> 1;
            const bool hi = (lane & 1) != 0;
            const float ms0 = l_max;
            const float ms1 = __shfl_xor(ms0, 16, 32);
            const float top2 = fmaxf(ms0, ms1);
            const float ow = (ms0 == -INFINITY) ? 0.0f : exp2f(ms0 - top2);
            const float ns = l_norm * ow;
            norm = ns + __shfl_xor(ns, 16, 32);
            max_score = top2;
            float merged[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float ss = l_sums[j] * ow;
                merged[j] = ss + __shfl_xor(ss, 16, 32);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float lv = __shfl(merged[k], src, 32);
                const float hv = __shfl(merged[4 + k], src, 32);
                sums[k] = hi ? hv : lv;
            }
        }
    }
    if (position >= start && position < end && stripe == 0) {
        const float b_cur0 = (lane < rel_width) ? bias[lane] : 0.0f;
        struct { Half2 h0, h1; } kh, vh;
        const uint2 k_raw = s_k_cur[lane];
        const uint2 v_raw = s_v_cur[lane];
        __builtin_memcpy(&kh, &k_raw, 8);
        __builtin_memcpy(&vh, &v_raw, 8);
        const float v0 = float(vh.h0[0]), v1 = float(vh.h0[1]);
        const float v2 = float(vh.h1[0]), v3 = float(vh.h1[1]);
        const Half2 q0 = s_qh0_h[lane];
        const Half2 q1 = s_qh1_h[lane];
        float dot = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
        dot = __builtin_amdgcn_fdot2(q0, kh.h0, dot, false);
        dot = __builtin_amdgcn_fdot2(q1, kh.h1, dot, false);
#endif
        const float rd = s_rval_h[lane] * b_cur0;
        const float mask = __half2float(__float2half_rn(wave_sum_dpp16(rd) - sink_val));
        const float score = (wave_sum_dpp32(dot) * scale_attn + mask) * log2e;
        const float ms = max_score;
        if (score > ms) {
            const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - score);
            norm = fmaf(norm, ow, 1.0f);
            sums[0] = fmaf(sums[0], ow, v0);
            sums[1] = fmaf(sums[1], ow, v1);
            sums[2] = fmaf(sums[2], ow, v2);
            sums[3] = fmaf(sums[3], ow, v3);
            max_score = score;
        } else {
            const float w = exp2f(score - ms);
            norm += w;
            sums[0] = fmaf(w, v0, sums[0]);
            sums[1] = fmaf(w, v1, sums[1]);
            sums[2] = fmaf(w, v2, sums[2]);
            sums[3] = fmaf(w, v3, sums[3]);
        }
    }
}

template<bool NtKv = false, bool ShortOnly = false, int GridN = mega_run_grid, bool NtDense = true, bool OverlapGate = false>
__device__ __forceinline__ bool mega_local_attn_stage_168(
        const FusedQkvDesc * __restrict__ qd, Scratch * __restrict__ xs,
        InputStep step, int bid, MegaLocalRunShared<ShortOnly> & smem, int salt,
        bool xr = false, int chunk_cfg = 0, uint32_t next_attn_gen = 0u, float gate_rms = 1.0f) {
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int position = readfirst_dec_i(step.position());
    const bool is_local = (qd->k_dynamic == nullptr);
    const int first_raw = readfirst_dec_i(is_local ? max(0, position - window + 1) : 0);
    const int count_toks = readfirst_dec_i(position - first_raw + 1);
    const int s_chk = readfirst_dec_i((chunk_cfg >> 8) & 0xFF);
    const int l_chk = readfirst_dec_i((chunk_cfg >> 16) & 0xFF);
    const Slot slot = qd->slot;
    const bool is_q4 = (slot.kv_kind == kv_kind_q4);
    const bool ovl_gate = OverlapGate && mega_want_ovl_gate(xs, position, is_local);

    auto run_gate_tiles = [&](int start_tile, int stride_blks) {
        constexpr int k_blocks = width / 32; // 72
        constexpr int gate_tiles = q_width / 16; // 192
        const int r_row = lane >> 1;
        const int hq = lane & 1;
        const Q8Tile16 * __restrict__ gw = qd->gate_w;
        const InklingQ8Act * __restrict__ xq = xs->input_q8[0];
        int pb = 0;
        #pragma nounroll
        for (int m_tile = start_tile; m_tile < gate_tiles; m_tile += stride_blks, pb ^= 1) {
            float sum = dot_q8_tile16_range_pipelined<8, k_blocks, NtDense>(
                gw + size_t(m_tile) * k_blocks, xq, k_blocks, wave_id, lane, r_row, hq);
            sum = wave_xor1_add_dec(sum);
            if (hq == 0) smem.qkv.partials[pb][wave_id][r_row] = sum;
            lds_sync();
            if (wave_id == 0 && hq == 0) {
                const float acc = ((smem.qkv.partials[pb][0][r_row] + smem.qkv.partials[pb][1][r_row])
                                 + (smem.qkv.partials[pb][2][r_row] + smem.qkv.partials[pb][3][r_row]))
                                + ((smem.qkv.partials[pb][4][r_row] + smem.qkv.partials[pb][5][r_row])
                                 + (smem.qkv.partials[pb][6][r_row] + smem.qkv.partials[pb][7][r_row]));
                xs->gate[(m_tile << 4) + r_row] = acc * gate_rms;
            }
        }
    };
    auto fuse_gate_12blk = [&]() -> bool {
        if (bid < 12) {
            constexpr float log2e = 1.4426950408889634f;
            const int kb = bid * 8 + wave_id;
            const int idx = kb * 32 + lane;
            const float av = inkling_gload(&xs->attention[idx]);
            const float gv = inkling_gload(&xs->gate[idx]);
            const float out_v = av / (1.0f + exp2f(-gv * log2e));
            inkling_quantize_wave_q8(out_v, qd->out_q8[kb], lane);
        }
        return inkling_prod_cons_barrier<true>(&xs->attn_bar[32], 12u, bid < 12, next_attn_gen);
    };

    // Ultra-fast 24-block (1 block per Q-head), ZERO-partial, ZERO-merge short-context Q8+Q4 path (local + global)!
    if (ShortOnly || (count_toks <= 128 && s_chk <= 16)) {
        bool wrote_attn = false;
        if (bid < q_heads) {
#if defined(__HIP_DEVICE_COMPILE__)
            if (ovl_gate) __builtin_amdgcn_s_setprio(3);
#endif
            const int head = bid;
            const int kv_head = readfirst_dec_i(bid / 3);
            const int g = readfirst_dec_i(bid - kv_head * 3);
            const int hist_cnt = readfirst_dec_i(max(0, position - first_raw));
            if (wave_id == 0) {
                prepare_k_head_wave_lowreg(qd->k, qd->k_conv, qd->k_dynamic, slot, position, kv_head, lane, nullptr,
                    smem.att1.prep.k_cur, g == 0, false);
            } else if (wave_id == 1) {
                prepare_q_rel_q8_wave(qd->q, qd->r, qd->q_scale, qd->r_scale, head, position, is_local, lane,
                    true, true, smem.att1.prep.qh0[0][lane], smem.att1.prep.qh1[0][lane], smem.att1.prep.rval[0][lane],
                    smem.att1.prep.q_i8[0][lane], smem.att1.prep.q_sc[0]);
            } else if (wave_id == 2) {
                prepare_v_head_wave_lowreg(qd->v, qd->v_conv, qd->v_dynamic, slot, position, kv_head, lane, nullptr,
                    smem.att1.prep.v_cur, g == 0, false);
            } else if (hist_cnt > 0 && !is_q4) {
                load_chunk_q8_scales(slot, kv_head, first_raw, hist_cnt, tid - 96, 256 - 96,
                    smem.att1.prep.k_sc, smem.att1.prep.v_sc, true);
            }
            lds_sync();
            xray_mark(xs, xr, 2);

            float sums[4]{};
            float max_score = -INFINITY;
            float norm = 0.0f;
            if (is_q4) {
                attend_stripe_1head_q4_local<NtKv>(
                    smem.att1.prep.q_i8[0], readfirst_dec_f(smem.att1.prep.q_sc[0]),
                    smem.att1.prep.qh0[0], smem.att1.prep.qh1[0], smem.att1.prep.rval[0],
                    qd->bias, readfirst_dec_f(qd->sink[head]),
                    slot, position, kv_head, lane, first_raw, position + 1, wave_id,
                    smem.att1.prep.k_cur, smem.att1.prep.v_cur, sums, max_score, norm);
            } else {
                attend_stripe_1head_q8_local<NtKv>(
                    smem.att1.prep.q_i8[0], readfirst_dec_f(smem.att1.prep.q_sc[0]),
                    smem.att1.prep.k_sc, smem.att1.prep.v_sc,
                    smem.att1.prep.qh0[0], smem.att1.prep.qh1[0], smem.att1.prep.rval[0],
                    qd->bias, readfirst_dec_f(qd->sink[head]),
                    slot, position, kv_head, lane, first_raw, position + 1, wave_id,
                    smem.att1.prep.k_cur, smem.att1.prep.v_cur, sums, max_score, norm);
            }
            xray_mark(xs, xr, 3);

            // Non-overlapping smem.att1.s_sum eliminates the intermediate lds_sync() and overlaps gate prefetch!
            *reinterpret_cast<float4 *>(&smem.att1.s_sum[wave_id][lane * 4]) =
                *reinterpret_cast<const float4 *>(&sums[0]);
            if (lane == 0) {
                smem.att1.s_max[wave_id] = max_score;
                smem.att1.s_norm[wave_id] = norm;
            }
            const int col = wave_id * 32 + lane;
            const float gate_v = (!ovl_gate && wave_id < 4) ? qd->gate[head * dim + col] : 0.0f;
            lds_sync();
            if (wave_id < 4) {
                float f_max = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) f_max = fmaxf(f_max, smem.att1.s_max[s]);
                float f_total = exp2f(-f_max);
                float f_val = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float sm = smem.att1.s_max[s];
                    if (sm > -INFINITY) {
                        const float w = exp2f(sm - f_max);
                        f_val = fmaf(smem.att1.s_sum[s][col], w, f_val);
                        f_total = fmaf(smem.att1.s_norm[s], w, f_total);
                    }
                }
                if (ovl_gate) {
                    xs->attention[head * dim + col] = f_val / f_total;
                } else {
                    const float out_v = f_val / (f_total * (1.0f + exp2f(-gate_v * 1.4426950408889634f)));
                    inkling_quantize_wave_q8(out_v, qd->out_q8[head * 4 + wave_id], lane);
                }
            }
            wrote_attn = true;
#if defined(__HIP_DEVICE_COMPILE__)
            if (ovl_gate) __builtin_amdgcn_s_setprio(0);
#endif
        } else if (ovl_gate) {
            run_gate_tiles(bid - q_heads, GridN - q_heads);
        }
        if (ovl_gate) {
            if (!inkling_grid_barrier(&xs->mega_bar[0], &xs->mega_bar[32], uint32_t(GridN))) return false;
            if (!fuse_gate_12blk()) return false;
        } else {
            if (!inkling_prod_cons_barrier<true>(&xs->attn_bar[32], uint32_t(q_heads), wrote_attn, next_attn_gen)) return false;
        }
        // Deferred race-free K/V conv history update hidden behind W_o on idle blocks 144..151!
        if (bid >= fused_row_tiles && bid < fused_row_tiles + kv_heads && wave_id < 2) {
            const int c4 = (bid - fused_row_tiles) * 32 + lane;
            const size_t cur_h = size_t(position % 3) * (kv_width / 4) + c4;
            if (wave_id == 0) {
                reinterpret_cast<float4 *>(slot.history)[cur_h] = reinterpret_cast<const float4 *>(qd->k)[c4];
            } else {
                reinterpret_cast<float4 *>(slot.history + 3 * kv_width)[cur_h] = reinterpret_cast<const float4 *>(qd->v)[c4];
            }
        }
        xray_mark(xs, xr, 4);
        return true;
    }
    if constexpr (ShortOnly) {
        return true;
    } else {

    // Keep active_chunks <= 8 at P=256 (chunk_sz=64 -> 5 chunks) and P=512 (chunk_sz=128 -> 5 chunks) for fast 1-pass merge!
    const int def_long = (count_toks <= 256) ? 32 : ((count_toks <= 512) ? 64 : 128);
    const int chunk_sz = readfirst_dec_i(
        is_q4
            ? ((count_toks <= 128) ? 128 : def_long)
            : ((count_toks <= 128) ? (s_chk ? s_chk : 128)
                : ((count_toks <= 256) ? (s_chk > 32 ? s_chk : 32)
                : (l_chk ? l_chk : def_long))));
    const int base = readfirst_dec_i(first_raw & ~(chunk_sz - 1));
    const int active_chunks = readfirst_dec_i((position - base + chunk_sz) / chunk_sz);
    const int attn_blks = readfirst_dec_i(active_chunks * kv_heads);
    const int gate_blks = readfirst_dec_i(GridN - attn_blks);
    bool wrote_attn = false;

    if (bid < attn_blks) {
#if defined(__HIP_DEVICE_COMPILE__)
        if (ovl_gate) __builtin_amdgcn_s_setprio(3);
#endif
        const int kv_head = readfirst_dec_i(bid & 7);
        const int chunk = readfirst_dec_i(bid >> 3);
        const int start = readfirst_dec_i(max(first_raw, base + chunk * chunk_sz));
        const int end = readfirst_dec_i(min(position + 1, base + (chunk + 1) * chunk_sz));
        const bool is_cur_chunk = (chunk == active_chunks - 1);
        const int hist_end = readfirst_dec_i(is_cur_chunk ? min(end, position) : end);
        const int hist_cnt = readfirst_dec_i(max(0, hist_end - start));

        if (is_cur_chunk) {
            if (wave_id == 0) {
                prepare_k_head_wave_lowreg(qd->k, qd->k_conv, qd->k_dynamic, slot, position, kv_head, lane, nullptr, smem.prep.k_cur);
            } else if (wave_id <= 3) {
                const int qg = wave_id - 1;
                prepare_q_rel_q8_wave(qd->q, qd->r, qd->q_scale, qd->r_scale, kv_head * 3 + qg, position, is_local, lane,
                    true, true, smem.prep.qh0[qg][lane], smem.prep.qh1[qg][lane], smem.prep.rval[qg][lane],
                    smem.prep.q_i8[qg][lane], smem.prep.q_sc[qg]);
            } else if (wave_id == 4) {
                prepare_v_head_wave_lowreg(qd->v, qd->v_conv, qd->v_dynamic, slot, position, kv_head, lane, nullptr, smem.prep.v_cur);
            } else if (hist_cnt > 0 && !is_q4) {
                load_chunk_q8_scales(slot, kv_head, start, hist_cnt, tid - 160, 256 - 160,
                    smem.prep.k_sc, smem.prep.v_sc, true);
            }
        } else {
            if (wave_id < 3) {
                const bool need_rel = (position - hist_end < window - 1);
                prepare_q_rel_q8_wave(qd->q, qd->r, qd->q_scale, qd->r_scale, kv_head * 3 + wave_id, position, is_local, lane,
                    true, false, smem.prep.qh0[wave_id][lane], smem.prep.qh1[wave_id][lane], smem.prep.rval[wave_id][lane],
                    smem.prep.q_i8[wave_id][lane], smem.prep.q_sc[wave_id], need_rel);
            } else if (hist_cnt > 0 && !is_q4) {
                load_chunk_q8_scales(slot, kv_head, start, hist_cnt, tid - 96, 256 - 96,
                    smem.prep.k_sc, smem.prep.v_sc, true);
            }
        }
        lds_sync();
        xray_mark(xs, xr, 2);

        float sums[3][4]{};
        float max_score[3] = {-INFINITY, -INFINITY, -INFINITY};
        float norm[3] = {0.0f, 0.0f, 0.0f};
        {
            const float sink_val[3] = {
                readfirst_dec_f(qd->sink[kv_head * 3 + 0]),
                readfirst_dec_f(qd->sink[kv_head * 3 + 1]),
                readfirst_dec_f(qd->sink[kv_head * 3 + 2])
            };
            const uint32_t q_i8[3] = {smem.prep.q_i8[0][lane], smem.prep.q_i8[1][lane], smem.prep.q_i8[2][lane]};
            const float q_sc_attn[3] = {
                readfirst_dec_f(smem.prep.q_sc[0]),
                readfirst_dec_f(smem.prep.q_sc[1]),
                readfirst_dec_f(smem.prep.q_sc[2])
            };
            if (is_q4) {
                attend_stripe_3head_q4<true, 8, NtKv, false>(q_i8, q_sc_attn, smem.prep.q_i8, nullptr, nullptr,
                    smem.prep.qh0, smem.prep.qh1, smem.prep.rval,
                    qd->bias, sink_val, slot, position, kv_head, lane,
                    start, end, wave_id, smem.prep.k_cur, smem.prep.v_cur, sums, max_score, norm, is_cur_chunk);
            } else {
                attend_stripe_3head_q8<true, 8, NtKv, false, false>(q_i8, q_sc_attn, smem.prep.q_i8, smem.prep.k_sc, smem.prep.v_sc,
                    smem.prep.qh0, smem.prep.qh1, smem.prep.rval,
                    qd->bias, sink_val, slot, position, kv_head, lane,
                    start, end, wave_id, smem.prep.k_cur, smem.prep.v_cur, sums, max_score, norm, is_cur_chunk);
            }
        }
        lds_sync();
        xray_mark(xs, xr, 3);

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            *reinterpret_cast<float4 *>(&smem.red3.s_sum[g][wave_id][lane * 4]) =
                *reinterpret_cast<const float4 *>(&sums[g][0]);
            if (lane == 0) {
                smem.red3.s_max[g][wave_id] = max_score[g];
                smem.red3.s_norm[g][wave_id] = norm[g];
            }
        }
        lds_sync();

        auto emit_head = [&](int g, int sub4) {
            const int col = sub4 * 32 + lane;
            const int head = kv_head * 3 + g;
            float maximum = smem.red3.s_max[g][0];
            #pragma unroll
            for (int s = 1; s < 8; ++s) maximum = fmaxf(maximum, smem.red3.s_max[g][s]);
            float total = 0.0f;
            float value = 0.0f;
            if (maximum > -INFINITY) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float sm = smem.red3.s_max[g][s];
                    if (sm > -INFINITY) {
                        const float w = exp2f(sm - maximum);
                        value = fmaf(smem.red3.s_sum[g][s][col], w, value);
                        total = fmaf(smem.red3.s_norm[g][s], w, total);
                    }
                }
            }
            if (active_chunks == 1) {
                const float f_max = fmaxf(0.0f, maximum);
                const float f_val = (maximum > -INFINITY) ? (value * exp2f(maximum - f_max)) : 0.0f;
                const float f_total = exp2f(-f_max) + ((maximum > -INFINITY) ? (total * exp2f(maximum - f_max)) : 0.0f);
                const int offset = head * dim + col;
                if (ovl_gate) {
                    xs->attention[offset] = f_val / f_total;
                } else {
                    const float out_v = f_val / (f_total * (1.0f + exp2f(-qd->gate[offset] * 1.4426950408889634f)));
                    inkling_quantize_wave_q8(out_v, qd->out_q8[head * 4 + sub4], lane);
                }
            } else {
                float * dst = qd->partial + (size_t(chunk) * q_heads + head) * partial_width;
                dst[col] = value;
                if (col == 0) {
                    dst[dim] = maximum;
                    dst[dim + 1] = total;
                }
            }
        };
        emit_head(wave_id >> 2, wave_id & 3);
        if (wave_id < 4) emit_head(2, wave_id);

        if (active_chunks == 1) {
            wrote_attn = true;
        } else if (inkling_last_block_arrive(&qd->done_attn[kv_head * 32], uint32_t(active_chunks))) {
            wrote_attn = true;
            // 8-wave parallel float4 chunk merge: all 3 heads loaded in ONE parallel VMEM burst (0 loop exp2f for <=8 chunks!)
            float4 m_val[3] = {
                float4{0.0f, 0.0f, 0.0f, 0.0f},
                float4{0.0f, 0.0f, 0.0f, 0.0f},
                float4{0.0f, 0.0f, 0.0f, 0.0f}
            };
            float m_max[3] = {-INFINITY, -INFINITY, -INFINITY};
            float m_norm[3] = {0.0f, 0.0f, 0.0f};
            if (wave_id < active_chunks) {
                float4 rc[3];
                float2 mr[3];
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const float * row = qd->partial + (size_t(wave_id) * q_heads + kv_head * 3 + g) * partial_width;
                    rc[g] = inkling_gload(&reinterpret_cast<const float4 *>(row)[lane]);
                    mr[g] = inkling_gload(reinterpret_cast<const float2 *>(row + dim));
                }
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    m_val[g] = rc[g];
                    m_max[g] = mr[g].x;
                    m_norm[g] = mr[g].y;
                }
                #pragma nounroll
                for (int c = wave_id + 8; c < active_chunks; c += 8) {
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        const float * row = qd->partial + (size_t(c) * q_heads + kv_head * 3 + g) * partial_width;
                        rc[g] = inkling_gload(&reinterpret_cast<const float4 *>(row)[lane]);
                        mr[g] = inkling_gload(reinterpret_cast<const float2 *>(row + dim));
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        const float sm = mr[g].x;
                        if (sm > -INFINITY) {
                            const float top = fmaxf(m_max[g], sm);
                            const float ow = (m_max[g] > -INFINITY) ? exp2f(m_max[g] - top) : 0.0f;
                            const float w = exp2f(sm - top);
                            m_val[g].x = fmaf(m_val[g].x, ow, rc[g].x * w);
                            m_val[g].y = fmaf(m_val[g].y, ow, rc[g].y * w);
                            m_val[g].z = fmaf(m_val[g].z, ow, rc[g].z * w);
                            m_val[g].w = fmaf(m_val[g].w, ow, rc[g].w * w);
                            m_norm[g] = fmaf(m_norm[g], ow, mr[g].y * w);
                            m_max[g] = top;
                        }
                    }
                }
            }
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                *reinterpret_cast<float4 *>(&smem.red3.s_sum[g][wave_id][lane * 4]) = m_val[g];
                if (lane == 0) {
                    smem.red3.s_max[g][wave_id] = m_max[g];
                    smem.red3.s_norm[g][wave_id] = m_norm[g];
                }
            }
            lds_sync();
            auto finish_head = [&](int g, int sub4) {
                const int head = kv_head * 3 + g;
                const int col = sub4 * 32 + lane;
                float f_max = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) f_max = fmaxf(f_max, smem.red3.s_max[g][s]);
                float f_total = exp2f(-f_max);
                float f_val = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float sm = smem.red3.s_max[g][s];
                    if (sm > -INFINITY) {
                        const float w = exp2f(sm - f_max);
                        f_val = fmaf(smem.red3.s_sum[g][s][col], w, f_val);
                        f_total = fmaf(smem.red3.s_norm[g][s], w, f_total);
                    }
                }
                const int offset = head * dim + col;
                if (ovl_gate) {
                    xs->attention[offset] = f_val / f_total;
                } else {
                    const float out_v = f_val / (f_total * (1.0f + exp2f(-qd->gate[offset] * 1.4426950408889634f)));
                    inkling_quantize_wave_q8(out_v, qd->out_q8[head * 4 + sub4], lane);
                }
            };
            finish_head(wave_id >> 2, wave_id & 3);
            if (wave_id < 4) finish_head(2, wave_id);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        if (ovl_gate) __builtin_amdgcn_s_setprio(0);
#endif
    } else if (ovl_gate && gate_blks >= 16) {
        run_gate_tiles(bid - attn_blks, gate_blks);
    }

    if (ovl_gate) {
        if (!inkling_grid_barrier(&xs->mega_bar[0], &xs->mega_bar[32], uint32_t(GridN))) return false;
        if (gate_blks < 16) {
            run_gate_tiles(bid, GridN);
            if (!inkling_grid_barrier(&xs->mega_bar[0], &xs->mega_bar[32], uint32_t(GridN))) return false;
        }
        if (!fuse_gate_12blk()) return false;
    } else {
        if (!inkling_prod_cons_barrier<true>(&xs->attn_bar[32], uint32_t(kv_heads), wrote_attn, next_attn_gen)) return false;
    }
    xray_mark(xs, xr, 4);
    return true;
    }
}

struct MegaRunArgs {
    int32_t lead_tail_il;
    int32_t il_start;
    int32_t count;
    int32_t pos;
    int32_t run_cnt;
    int32_t start_idx;
    float * aux_out;
};

__device__ __forceinline__ int mega_arg_i32(const volatile MegaRunArgs & a, int field) {
    const volatile int32_t * p = reinterpret_cast<const volatile int32_t *>(&a);
    return readfirst_dec_i(p[field]);
}

template<class GateQuant, bool NtMoe = true, bool NtWo = true, bool NtDense = true, bool NtKv = false, class DownQuant = GateQuant, bool ShortOnly = false, int GridN = mega_run_grid>
__global__ __launch_bounds__(256, 4) void mega_local_run_plain_decode(
        const FusedQkvDesc * __restrict__ qkv_tab,
        const FusedTailDesc * __restrict__ tail_tab,
        int lead_tail_il, int il_start, int count,
        InputStep step,
        const Step * __restrict__ host_step_src,
        float * __restrict__ aux_out) {
    alignas(16) __shared__ MegaLocalRunShared<ShortOnly> smem;
    __shared__ float s_res_out[16];
    __shared__ float s_res_next[16];
    __shared__ float s_res0[16];
    __shared__ int s_experts[fused_routes];
    __shared__ float s_coeffs[fused_routes];
    __shared__ float s_ue4m3_lut[128];
    __shared__ MegaRunArgs s_args;

    if ((count & (1 << 24)) != 0) {
        const int bid0 = readfirst_dec_i(int(blockIdx.x));
        Scratch * __restrict__ s0 = tail_tab[il_start].scratch;
        const bool xr0 = (bid0 == 0) && (threadIdx.x == 0) && ((s0->xray_flags & 1u) != 0u);
        const uint64_t et0 = xr0 ? inkling_realtime() : 0ull;
        if (!mega_embed_stage_168<GridN, ShortOnly>(s0, bid0, step, host_step_src, smem, 1)) return;
        if (xr0) s0->xray_ticks[30] += (inkling_realtime() - et0);
    }

    if constexpr (std::is_same_v<GateQuant, MegaNVFP4Tile16> || std::is_same_v<DownQuant, MegaNVFP4Tile16>) {
        if (threadIdx.x < 128) s_ue4m3_lut[threadIdx.x] = mega_ue4m3_to_f32(uint32_t(threadIdx.x));
    }
    if (threadIdx.x == 0) {
        s_args.lead_tail_il = lead_tail_il;
        s_args.il_start = il_start;
        s_args.count = count;
        s_args.pos = step.position();
        s_args.run_cnt = count & 0xFF;
        s_args.start_idx = (lead_tail_il >= 0) ? -1 : 0;
        s_args.aux_out = aux_out;
    }
    lds_sync();

    const int start_idx0 = mega_arg_i32(s_args, 5);
    #pragma nounroll
    for (int idx = start_idx0; idx < mega_arg_i32(s_args, 4); ++idx) {
        const int il = mega_stage_s(
            (idx < 0) ? mega_arg_i32(s_args, 0) : (mega_arg_i32(s_args, 1) + idx), idx);
        const bool is_nr_only = (idx < 0) && ((mega_arg_i32(s_args, 2) & (1 << 25)) != 0);
        if (is_nr_only) {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 16);
            const int il_s = mega_stage_s(il, 26);
            const FusedTailDesc * __restrict__ d = tail_tab + il_s;
            Scratch * __restrict__ xs = d->scratch;
            const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            xray_start(xs, xr);
            if (bid < fused_row_tiles && int(threadIdx.x) < 16) {
                s_res_out[int(threadIdx.x)] = xs->residual[0][bid * 16 + int(threadIdx.x)];
            }
            lds_sync();
            if (readfirst_dec_i(d->next_mode) >= 0) {
                if (!fused_next_read_coop144<-1, GridN>(xs, d->next_read, s_res_out, bid, smem.ft, 8, idx + 1 < mega_arg_i32(s_args, 4))) return;
            }
            xray_mark(xs, xr, 12);
            continue;
        }
        if (idx >= 0) {
            uint32_t next_attn_gen = 0u;
            float gate_rms = 1.0f;
            {
                const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 10);
                const int il_s = mega_stage_s(il, 20);
                const FusedQkvDesc * __restrict__ qd = qkv_tab + il_s;
                Scratch * __restrict__ xs = tail_tab[il_s].scratch;
                const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                if (!mega_qkv_stage_168<NtDense, true, GridN, ShortOnly, true>(qd, xs, bid, smem, 2, xr, &next_attn_gen, idx > mega_arg_i32(s_args, 5), &gate_rms, mega_arg_i32(s_args, 3))) return;
            }
            {
                const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 11);
                const int il_s = mega_stage_s(il, 21);
                const FusedQkvDesc * __restrict__ qd = qkv_tab + il_s;
                Scratch * __restrict__ xs = tail_tab[il_s].scratch;
                const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                const InputStep pos_step{{0, mega_arg_i32(s_args, 3)}, nullptr};
                if (!mega_local_attn_stage_168<NtKv, ShortOnly, GridN, NtDense, true>(qd, xs, pos_step, bid, smem, 3, xr, mega_arg_i32(s_args, 2), next_attn_gen, gate_rms)) return;
            }
        }
        {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 12);
            const int il_s = mega_stage_s(il, 22);
            const FusedTailDesc * __restrict__ d = tail_tab + il_s;
            Scratch * __restrict__ xs = d->scratch;
            const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            const InputStep pos_step{{0, mega_arg_i32(s_args, 3)}, nullptr};
            xray_start(xs, xr);
            fused_wo_stage<true, NtWo>(d, pos_step, bid, smem.ft, s_res_next, s_res0, 4);
            xray_mark(xs, xr, 5);
        }
        {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 13);
            const int il_s = mega_stage_s(il, 23);
            const FusedTailDesc * __restrict__ d = tail_tab + il_s;
            Scratch * __restrict__ xs = d->scratch;
            const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            if (!fused_ffn_read_router_stage<GridN>(d, bid, smem.ft, s_res_next, s_res0, s_experts, s_coeffs, 5, xr)) return;
        }
        {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 14);
            const int il_s = mega_stage_s(il, 24);
            const FusedTailDesc * __restrict__ d = tail_tab + il_s;
            Scratch * __restrict__ xs = d->scratch;
            const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            if (!fused_gate_up_stage<GateQuant, NtMoe, false, true, GridN>(d, bid, smem.ft, s_experts, s_ue4m3_lut, 6, xr, 9)) return;
        }
        {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 15);
            const int il_s = mega_stage_s(il, 25);
            const FusedTailDesc * __restrict__ d = tail_tab + il_s;
            Scratch * __restrict__ xs = d->scratch;
            const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            const InputStep pos_step{{0, mega_arg_i32(s_args, 3)}, nullptr};
            fused_down_stage<DownQuant, true, NtMoe>(d, pos_step, bid, smem.ft, s_experts, s_coeffs, s_ue4m3_lut, s_res_out, 7);
            const int rc = mega_arg_i32(s_args, 4);
            float * __restrict__ aux_p = static_cast<float * const volatile &>(s_args.aux_out);
            if (bid < fused_row_tiles && aux_p && ((rc == 18) ? (il_s == 4) : (idx == rc - 1))) {
                const int tid_a = int(threadIdx.x);
                if (tid_a < 16) aux_p[bid * 16 + tid_a] = s_res_out[tid_a];
            }
            xray_mark(xs, xr, 11);
        }
        {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 16);
            const int il_s = mega_stage_s(il, 26);
            const FusedTailDesc * __restrict__ d = tail_tab + il_s;
            Scratch * __restrict__ xs = d->scratch;
            const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            if (readfirst_dec_i(d->next_mode) >= 0) {
                if (!fused_next_read_coop144<-1, GridN>(xs, d->next_read, s_res_out, bid, smem.ft, 8, idx + 1 < mega_arg_i32(s_args, 4))) return;
            }
            xray_mark(xs, xr, 12);
        }
    }
}

template<class GateQuant, bool NtMoe = true, bool NtWo = true, bool NtDense = true, bool NtKv = false, class DownQuant = GateQuant, bool ShortOnly = false, int GridN = mega_run_grid>
__global__ __launch_bounds__(256, 4) void mega_local_run_loop_decode(
        const FusedQkvDesc * __restrict__ qkv_tab,
        const FusedTailDesc * __restrict__ tail_tab,
        int lead_tail_il, int il_start, int count,
        InputStep step,
        float * __restrict__ aux_out) {
    alignas(16) __shared__ MegaLocalRunShared<ShortOnly> smem;
    __shared__ float s_res_out[16];
    __shared__ float s_res_next[16];
    __shared__ float s_res0[16];
    __shared__ int s_experts[fused_routes];
    __shared__ float s_coeffs[fused_routes];
    __shared__ float s_ue4m3_lut[128];
    __shared__ MegaRunArgs s_args;

    if constexpr (std::is_same_v<GateQuant, MegaNVFP4Tile16> || std::is_same_v<DownQuant, MegaNVFP4Tile16>) {
        if (threadIdx.x < 128) s_ue4m3_lut[threadIdx.x] = mega_ue4m3_to_f32(uint32_t(threadIdx.x));
    }
    if (threadIdx.x == 0) {
        const bool fl = ((count & (1 << 24)) != 0);
        s_args.lead_tail_il = lead_tail_il;
        s_args.il_start = il_start;
        s_args.count = count;
        s_args.pos = step.position();
        s_args.run_cnt = fl ? 26 : (count & 0xFF);
        s_args.start_idx = (!fl && lead_tail_il >= 0) ? -1 : 0;
        s_args.aux_out = aux_out;
    }
    lds_sync();

    const int start_idx0 = mega_arg_i32(s_args, 5);
    #pragma nounroll
    for (int idx = start_idx0; idx < mega_arg_i32(s_args, 4); ++idx) {
        const bool do_full_loop = ((mega_arg_i32(s_args, 2) & (1 << 24)) != 0);
        const bool is_prep = do_full_loop && (idx == 0 || idx == 13);
        const int il = mega_stage_s(
            do_full_loop
                ? ((idx < 13) ? (23 + idx) : (22 + idx))
                : ((idx < 0) ? mega_arg_i32(s_args, 0) : (mega_arg_i32(s_args, 1) + idx)), idx);
        if (is_prep) {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 9);
            Scratch * __restrict__ xs = tail_tab[24].scratch;
            const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            const uint64_t t0 = xr ? inkling_realtime() : 0ull;
            if (!mega_prepare_pass_core_168<GridN, ShortOnly>(xs, bid, smem, 1, idx == 13)) return;
            if (bid < fused_row_tiles && int(threadIdx.x) < 16) {
                s_res_out[int(threadIdx.x)] = xs->residual[0][bid * 16 + int(threadIdx.x)];
            }
            lds_sync();
            if (xr) xs->xray_ticks[29] += (inkling_realtime() - t0);
        } else {
            if (idx >= 0) {
                uint32_t next_attn_gen = 0u;
                float gate_rms = 1.0f;
                {
                    const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 10);
                    const int il_s = mega_stage_s(il, 20);
                    const FusedQkvDesc * __restrict__ qd = qkv_tab + il_s;
                    Scratch * __restrict__ xs = tail_tab[il_s].scratch;
                    const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                    if (!mega_qkv_stage_168<NtDense, true, GridN, ShortOnly, true>(qd, xs, bid, smem, 2, xr, &next_attn_gen, idx > mega_arg_i32(s_args, 5), &gate_rms, mega_arg_i32(s_args, 3))) return;
                }
                {
                    const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 11);
                    const int il_s = mega_stage_s(il, 21);
                    const FusedQkvDesc * __restrict__ qd = qkv_tab + il_s;
                    Scratch * __restrict__ xs = tail_tab[il_s].scratch;
                    const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                    const InputStep pos_step{{0, mega_arg_i32(s_args, 3)}, nullptr};
                    if (!mega_local_attn_stage_168<NtKv, ShortOnly, GridN, NtDense, true>(qd, xs, pos_step, bid, smem, 3, xr, mega_arg_i32(s_args, 2), next_attn_gen, gate_rms)) return;
                }
            }
            {
                const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 12);
                const int il_s = mega_stage_s(il, 22);
                const FusedTailDesc * __restrict__ d = tail_tab + il_s;
                Scratch * __restrict__ xs = d->scratch;
                const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                const InputStep pos_step{{0, mega_arg_i32(s_args, 3)}, nullptr};
                xray_start(xs, xr);
                fused_wo_stage<true, NtWo>(d, pos_step, bid, smem.ft, s_res_next, s_res0, 4);
                xray_mark(xs, xr, 13);
            }
            {
                const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 13);
                const int il_s = mega_stage_s(il, 23);
                const FusedTailDesc * __restrict__ d = tail_tab + il_s;
                Scratch * __restrict__ xs = d->scratch;
                const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                if (!fused_loop_ffn_ctrl_router_stage<GridN>(d, bid, smem.ft, s_res_next, s_res0, s_experts, s_coeffs, 5, xr)) return;
            }
            {
                const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 14);
                const int il_s = mega_stage_s(il, 24);
                const FusedTailDesc * __restrict__ d = tail_tab + il_s;
                Scratch * __restrict__ xs = d->scratch;
                const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                if (!fused_gate_up_stage<GateQuant, NtMoe, false, true, GridN>(d, bid, smem.ft, s_experts, s_ue4m3_lut, 6, xr, 18)) return;
            }
            {
                const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 15);
                const int il_s = mega_stage_s(il, 25);
                const FusedTailDesc * __restrict__ d = tail_tab + il_s;
                Scratch * __restrict__ xs = d->scratch;
                const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
                const InputStep pos_step{{0, mega_arg_i32(s_args, 3)}, nullptr};
                fused_down_stage<DownQuant, true, NtMoe>(d, pos_step, bid, smem.ft, s_experts, s_coeffs, s_ue4m3_lut, s_res_out, 7);
                float * __restrict__ aux_p = static_cast<float * const volatile &>(s_args.aux_out);
                if (bid < fused_row_tiles && aux_p) {
                    const int tid_a = int(threadIdx.x);
                    if (tid_a < 16) {
                        if ((mega_arg_i32(s_args, 2) & (1 << 24)) != 0) {
                            if (il_s == 28) aux_p[width + bid * 16 + tid_a] = s_res_out[tid_a];
                            else if (il_s == 46) aux_p[2 * width + bid * 16 + tid_a] = s_res_out[tid_a];
                        } else if (idx == mega_arg_i32(s_args, 4) - 1) {
                            aux_p[bid * 16 + tid_a] = s_res_out[tid_a];
                        }
                    }
                }
                xray_mark(xs, xr, 20);
            }
        }
        {
            const int bid = mega_stage_s(readfirst_dec_i(int(blockIdx.x)), 16);
            const int il_s = mega_stage_s(il, 26);
            const FusedTailDesc * __restrict__ d = is_prep
                ? static_cast<const FusedTailDesc *>(tail_tab[24].scratch->prep_next_desc)
                : (tail_tab + il_s);
            Scratch * __restrict__ xs = d->scratch;
            const bool xr = (!is_prep) && (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            const bool xr_p = is_prep && (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
            const uint64_t pt0 = xr_p ? inkling_realtime() : 0ull;
            if (is_prep || readfirst_dec_i(d->next_mode) >= 2) {
                if (!fused_next_loop_attn_ctrl_stage<-1, GridN>(d, s_res_out, bid, smem.ft, 8, xr, idx + 1 < mega_arg_i32(s_args, 4))) return;
            }
            if (xr_p) xs->xray_ticks[33] += (inkling_realtime() - pt0);
        }
    }
}
