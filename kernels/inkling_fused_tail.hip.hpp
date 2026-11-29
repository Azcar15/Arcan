#pragma once

// Clean 168x256 (2 blocks/CU on 84 CUs, 2-deep prefetch) fused layer-tail kernels for gfx1100 decode.
// Included inside the anonymous namespace of inkling_decode.hip.cpp.

constexpr int fused_grid = 168;
constexpr int fused_row_tiles = 144;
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
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.z), xv.qlo.z, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.z >> 4), xv.qhi.z, acc_hi);
    acc_lo = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.w), xv.qlo.w, acc_lo);
    acc_hi = inkling_sudot4(mega_nvfp4_lookup_4(raw.v.w >> 4), xv.qhi.w, acc_hi);
    const float d_lo = mega_ue4m3_to_f32(raw.sc_pair & 0xFFu);
    const float d_hi = mega_ue4m3_to_f32(raw.sc_pair >> 8);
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
        const float * __restrict__ logits, const float * __restrict__ bias,
        int * __restrict__ s_experts, float * __restrict__ s_coeffs,
        inkling_expert_group * __restrict__ g_groups, float * __restrict__ g_coeffs,
        int lane, bool write_global) {
    float p0, p1, p2, p3, sc0, sc1, sc2, sc3;
    {
        constexpr float log2e = 1.4426950408889634f;
        const float v0 = 1.0f / (1.0f + exp2f(-logits[lane] * log2e));
        const float v1 = 1.0f / (1.0f + exp2f(-logits[lane + 32] * log2e));
        const float v2 = 1.0f / (1.0f + exp2f(-logits[lane + 64] * log2e));
        const float v3 = 1.0f / (1.0f + exp2f(-logits[lane + 96] * log2e));
        p0 = v0; sc0 = v0 + bias[lane];
        p1 = v1; sc1 = v1 + bias[lane + 32];
        p2 = v2; sc2 = v2 + bias[lane + 64];
        p3 = v3; sc3 = v3 + bias[lane + 96];
    }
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
        float * __restrict__ router_logits) {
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
            const uint4 * __restrict__ r_q4 = reinterpret_cast<const uint4 *>(d->router_q8_q + size_t(bid) * width);
            const __half * __restrict__ r_sc = d->router_q8_sc + size_t(bid) * (width / 32);
            const uint4 wq = inkling_gload(r_q4 + tid);
            const __half sc = inkling_gload(r_sc + (tid >> 1));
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
        router_logits[bid] = total * inv;
    }
}

__device__ __forceinline__ void fused_router_compute_logit_q8(
        const FusedTailDesc * __restrict__ d, int bid, int tid, int wave_id, int lane,
        const InklingQ8Act * __restrict__ x_q8, float inv, float * __restrict__ reduce,
        float * __restrict__ router_logits) {
    float acc = 0.0f;
    if (tid < 144) {
        const int kb = tid >> 1;
        const int hq = tid & 1;
        const uint4 * __restrict__ r_q4 = reinterpret_cast<const uint4 *>(d->router_q8_q + size_t(bid) * width);
        const __half * __restrict__ r_sc = d->router_q8_sc + size_t(bid) * (width / 32);
        const uint4 wq = inkling_gload(r_q4 + tid);
        const float wsc = __half2float(inkling_gload(r_sc + kb));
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
    }
    lds_sync();
    if (tid == 0) {
        const float total = ((reduce[0] + reduce[1]) + (reduce[2] + reduce[3])) + reduce[4];
        router_logits[bid] = total * inv;
    }
}

union FusedTailShared {
    struct { float partials[8][16]; } wo;
    struct {
        float reduce[8];
        float inv[5];
        float w[5];
        float rows[5][16];
    } ffn;
    struct {
        float reduce[8];
        float inv[5];
        float w[5];
        float rows[5][16];
        float gv[16];
        float fv[16];
    } lffn;
    struct {
        float reduce[8];
        float inv_x[3];
        float inv[5];
        float w[3][5];
        float rows[5][16];
        float gv[3][16];
        float fv[3][16];
    } lattn;
    struct { float partials[2][2][4][32]; } gu;
    struct { float partials[8][16]; } dn;
    struct {
        float inv[5];
        float sq[5];
        float gram[10];
        float w[3][5];
        float rows[5][16];
    } nr;
};

template<bool SaveToLds, bool NtWo = false>
__device__ __forceinline__ void fused_wo_stage(
        const FusedTailDesc * __restrict__ d, InputStep step, int bid,
        FusedTailShared & smem, float * __restrict__ s_res_next, float * __restrict__ s_res0,
        int salt) {
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int k_blocks = q_width / 32; // 96
    const Q8Tile16 * __restrict__ tiles = d->wo + size_t(bid) * k_blocks;
    Scratch * __restrict__ s = d->scratch;
    float sum = dot_q8_tile16_range_pipelined<8, k_blocks, NtWo>(tiles, s->attn_q8, k_blocks, wave_id, lane, r, hq);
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
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
        xray_mark(s, xr, 6);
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
                smem.ffn.rows[wave_id][lane] = v;
                qv = query[idx16];
            }
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * qv);
            if (lane == 0) {
                dr_sq[wave_id * 144 + bid] = sq;
                dr_dot[wave_id * 144 + bid] = dq;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
        xray_mark(s, xr, 6);

        if (bid < fused_row_tiles) {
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
                float a0 = 0.0f;
                if (lane < 16) {
                    a0 = (w0 * (smem.ffn.inv[0] * inv_tot)) * smem.ffn.rows[0][lane];
                    if (row_count > 1) a0 = fmaf(w1 * (smem.ffn.inv[1] * inv_tot), smem.ffn.rows[1][lane], a0);
                    if (row_count > 2) a0 = fmaf(w2 * (smem.ffn.inv[2] * inv_tot), smem.ffn.rows[2][lane], a0);
                    if (row_count > 3) a0 = fmaf(w3 * (smem.ffn.inv[3] * inv_tot), smem.ffn.rows[3][lane], a0);
                    if (row_count > 4) a0 = fmaf(w4 * (smem.ffn.inv[4] * inv_tot), smem.ffn.rows[4][lane], a0);
                    ag_f32[idx16] = a0 * gamma[idx16];
                }
                const float sq0 = wave_sum_dpp32(a0 * a0);
                if (lane == 0) dr_out_sq[bid] = sq0;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
        xray_mark(s, xr, 7);
    }

    if (bid < 137) {
        float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
        if (lane < 16) p_sq += dr_out_sq[128 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
        if (bid < fused_experts) {
            fused_router_compute_logit(d, bid, tid, wave_id, lane, ag_f32, inv, smem.ffn.reduce, s->router_logits);
        } else {
            const int kb = (bid - fused_experts) * 8 + wave_id;
            const int idx32 = kb * 32 + lane;
            const float val = ag_f32[idx32] * inv;
            inkling_quantize_wave_q8(val, s->input_q8[3][kb], lane);
        }
    }
    if (bid == 0 && tid == 0) s->mega_work[0] = 0u;
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    if (wave_id == 0) {
        fused_router_top8_lds(s->router_logits, d->router_bias, s_experts, s_coeffs, s->groups, s->weights, lane, bid == 0);
    }
    lds_sync();
    xray_mark(s, xr, 8);
    return true;
}

template<class TileQuant, bool NtMoe = false, bool DynamicGu = false>
__device__ __forceinline__ bool fused_gate_up_stage(
        const FusedTailDesc * __restrict__ d, int bid,
        FusedTailShared & smem, const int * __restrict__ s_experts, int salt,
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

    // Clean 168-block baseline (2-deep prefetch, 100% proven V<=66, Priv=0, zero local arrays).
    auto run_job = [&](int job, int buf) {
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
        const InklingQ8Act * __restrict__ xp = s->input_q8[3] + ks;
        float sum = 0.0f;
        if constexpr (!is_q8) {
            auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            auto xA = fused_load_act_vgpr(xp);
            wp += 4; xp += 4;
            auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            auto xB = fused_load_act_vgpr(xp);
            #pragma nounroll
            for (int it = 2; it < 18; ++it) {
                wp += 4; xp += 4;
                const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                const auto xC = fused_load_act_vgpr(xp);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += fused_eval_tile_vgpr(wA, xA);
                wA = wB; xA = xB;
                wB = wC; xB = xC;
#if defined(__HIP_DEVICE_COMPILE__)
                asm("" : "+v"(v_off), "+v"(s_off));
#endif
            }
            sum += fused_eval_tile_vgpr(wA, xA);
            sum += fused_eval_tile_vgpr(wB, xB);
        } else {
            auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            auto x_cur = fused_load_act_vgpr(xp);
            #pragma nounroll
            for (int it = 1; it < 18; ++it) {
                wp += 4; xp += 4;
                const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
                const auto x_nxt = fused_load_act_vgpr(xp);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += fused_eval_tile_vgpr(w_cur, x_cur);
                w_cur = w_nxt;
                x_cur = x_nxt;
#if defined(__HIP_DEVICE_COMPILE__)
                asm("" : "+v"(v_off), "+v"(s_off));
#endif
            }
            sum += fused_eval_tile_vgpr(w_cur, x_cur);
        }
        smem.gu.partials[buf][is_up][ks][lane] = sum;
        lds_sync();
        if (wave_id == 0) {
            const float g = (smem.gu.partials[buf][0][0][lane] + smem.gu.partials[buf][0][1][lane])
                          + (smem.gu.partials[buf][0][2][lane] + smem.gu.partials[buf][0][3][lane]);
            const float u = (smem.gu.partials[buf][1][0][lane] + smem.gu.partials[buf][1][1][lane])
                          + (smem.gu.partials[buf][1][2][lane] + smem.gu.partials[buf][1][3][lane]);
            if constexpr (std::is_same_v<TileQuant, MegaNVFP4Tile16>) {
                const float gs = d->gate_up_scale ? d->gate_up_scale[expert] : 1.0f;
                inkling_quantize_wave_q8(mega_situ(g * gs, u * gs), s->hidden_q8[ej][m_tile32], lane);
            } else {
                inkling_quantize_wave_q8(mega_situ(g, u), s->hidden_q8[ej][m_tile32], lane);
            }
        }
    };
    run_job(bid, 0);
    if (bid + fused_grid < 288) {
        run_job(bid + fused_grid, 1);
    }
    if (xr_slot >= 0) xray_mark(s, xr, xr_slot);
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    if (xr_slot >= 0) xray_mark(s, xr, xr_slot + 1);
    return true;
}

template<class TileQuant, bool WritePrelude, bool NtMoe = false>
__device__ __forceinline__ void fused_down_stage(
        const FusedTailDesc * __restrict__ d, InputStep step, int bid,
        FusedTailShared & smem, const int * __restrict__ s_experts, const float * __restrict__ s_coeffs,
        float * __restrict__ s_res_out, int salt) {
    const int tid = mega_stage_tid(salt);
    const int exp_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    const int expert = readfirst_dec_i(s_experts[exp_id]);
    const float coeff = (std::is_same_v<TileQuant, MegaNVFP4Tile16> && d->down_scale)
        ? (s_coeffs[exp_id] * d->down_scale[expert]) : s_coeffs[exp_id];
    constexpr int k_blocks = fused_intermediate / 32; // 36
    constexpr bool is_q8 = std::is_same_v<TileQuant, Q8Tile16>;
    constexpr bool is_q5k = std::is_same_v<TileQuant, MegaQ5KTile16>;
    constexpr uint32_t row_stride = is_q8 ? 32u : 16u;
    constexpr uint32_t sc_base = is_q8 ? 512u : 256u;
    constexpr uint32_t sc_stride = is_q5k ? 8u : 2u;
    const TileQuant * __restrict__ dn_base = static_cast<const TileQuant *>(d->down);
    Scratch * __restrict__ s = d->scratch;
    const TileQuant * __restrict__ wp = dn_base + (size_t(expert) * (width / 16) + bid) * k_blocks;
    const InklingQ8Act * __restrict__ xp = &s->hidden_q8[exp_id][0] + k_half;
    uint32_t v_off = uint32_t(k_half) * uint32_t(sizeof(TileQuant)) + uint32_t(r) * row_stride;
    uint32_t s_off = uint32_t(k_half) * uint32_t(sizeof(TileQuant)) + sc_base + uint32_t(r) * sc_stride;
    float sum = 0.0f;
    if constexpr (!is_q8) {
        auto wA = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
        auto xA = fused_load_act_vgpr(xp);
        wp += 2; xp += 2;
        auto wB = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
        auto xB = fused_load_act_vgpr(xp);
        #pragma nounroll
        for (int it = 2; it < 18; ++it) {
            wp += 2; xp += 2;
            const auto wC = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            const auto xC = fused_load_act_vgpr(xp);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += fused_eval_tile_vgpr(wA, xA);
            wA = wB; xA = xB;
            wB = wC; xB = xC;
#if defined(__HIP_DEVICE_COMPILE__)
            asm("" : "+v"(v_off), "+v"(s_off));
#endif
        }
        sum += fused_eval_tile_vgpr(wA, xA);
        sum += fused_eval_tile_vgpr(wB, xB);
    } else {
        auto w_cur = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
        auto x_cur = fused_load_act_vgpr(xp);
        #pragma nounroll
        for (int it = 1; it < 18; ++it) {
            wp += 2; xp += 2;
            const auto w_nxt = fused_load_tile_uni<NtMoe>(wp, v_off, s_off);
            const auto x_nxt = fused_load_act_vgpr(xp);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += fused_eval_tile_vgpr(w_cur, x_cur);
            w_cur = w_nxt;
            x_cur = x_nxt;
#if defined(__HIP_DEVICE_COMPILE__)
            asm("" : "+v"(v_off), "+v"(s_off));
#endif
        }
        sum += fused_eval_tile_vgpr(w_cur, x_cur);
    }
    sum += __shfl_xor(sum, 16, 32);
    if (k_half == 0) smem.dn.partials[exp_id][r] = sum * coeff;
    lds_sync();
    if (exp_id == 0 && k_half == 0) {
        const int row = bid * 16 + r;
        const int pos = readfirst_dec_i(step.position());
        const float moe_val =
            ((smem.dn.partials[0][r] + smem.dn.partials[1][r]) + (smem.dn.partials[2][r] + smem.dn.partials[3][r]))
          + ((smem.dn.partials[4][r] + smem.dn.partials[5][r]) + (smem.dn.partials[6][r] + smem.dn.partials[7][r]));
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

template<bool MultiQuery>
__device__ __forceinline__ bool fused_next_read_coop144(
        Scratch * __restrict__ s, const inkling_next_read * __restrict__ nr,
        const float * __restrict__ s_res_out, int m_tile, FusedTailShared & smem, int salt) {
    constexpr int q_count = MultiQuery ? 3 : 1;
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
    float * __restrict__ dr_gram = &s->dr_gram[0][0];
    float * __restrict__ dr_out_sq = &s->dr_out_sq[0][0];

    if (!query) {
        if (m_tile < fused_row_tiles && wave_id == 0) {
            const float v = (lane < 16) ? s_res_out[lane] : 0.0f;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[m_tile] = sq;
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
        if (m_tile < 72 && wave_id < eff_streams) {
            const int kb = m_tile;
            const int idx32 = kb * 32 + lane;
            const int st = wave_id;
            float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
            if (lane < 16) p_sq += dr_out_sq[128 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
            if (!gamma && out_rms && kb == 0 && lane == 0) out_rms[st] = inv;
            const float raw = s->residual[0][idx32];
            const float * g = gamma ? (gamma + (MultiQuery ? st * width : 0)) : nullptr;
            const float val = g ? (raw * inv * g[idx32]) : raw;
            if (out_f32) out_f32[size_t(st) * width + idx32] = val;
            if (out_f16) out_f16[size_t(st) * width + idx32] = static_cast<_Float16>(val);
            if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(st) * 72 + kb], lane);
        }
        return true;
    }

    // 1-Barrier Gram-matrix depth_read: eliminates dr_blend, dr_out_sq, and Barrier #6!
    if (m_tile < fused_row_tiles) {
        if (wave_id < row_count) {
            float v = 0.0f;
            float q0v = 0.0f, q1v = 0.0f, q2v = 0.0f;
            if (lane < 16) {
                if (wave_id == row_count - 1) {
                    v = s_res_out[lane];
                } else {
                    const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
                    v = px[idx16];
                }
                smem.nr.rows[wave_id][lane] = v;
                q0v = query[idx16];
                if constexpr (MultiQuery) {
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
            if constexpr (MultiQuery) {
                const float d1 = wave_sum_dpp32(v * q1v);
                const float d2 = wave_sum_dpp32(v * q2v);
                if (lane == 0) {
                    dr_dot[1 * 720 + wave_id * 144 + m_tile] = d1;
                    dr_dot[2 * 720 + wave_id * 144 + m_tile] = d2;
                }
            }
        }
        lds_sync();
        // 10 cross-terms (r < s) mapped across all 8 waves in parallel (1-2 pairs/wave):
        // 0:(0,1) 1:(0,2) 2:(0,3) 3:(0,4) 4:(1,2) 5:(1,3) 6:(1,4) 7:(2,3) 8:(2,4) 9:(3,4)
        auto emit_gram = [&](int pair_idx, int r, int sc) {
            if (sc < row_count) {
                const float p = (lane < 16) ? (smem.nr.rows[r][lane] * smem.nr.rows[sc][lane]) : 0.0f;
                const float dp = wave_sum_dpp32(p);
                if (lane == 0) dr_gram[pair_idx * 144 + m_tile] = dp;
            }
        };
        if (wave_id == 0)      { emit_gram(0, 0, 1); emit_gram(9, 3, 4); }
        else if (wave_id == 1) { emit_gram(1, 0, 2); emit_gram(8, 2, 4); }
        else if (wave_id == 2) { emit_gram(2, 0, 3); }
        else if (wave_id == 3) { emit_gram(3, 0, 4); }
        else if (wave_id == 4) { emit_gram(4, 1, 2); }
        else if (wave_id == 5) { emit_gram(5, 1, 3); }
        else if (wave_id == 6) { emit_gram(6, 1, 4); }
        else                   { emit_gram(7, 2, 3); }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;

    if (m_tile < 72) {
        auto red144 = [&](const float * __restrict__ row) -> float {
            float v = (row[lane] + row[32 + lane]) + (row[64 + lane] + row[96 + lane]);
            if (lane < 16) v += row[128 + lane];
            return wave_sum_dpp32(v);
        };
        if (wave_id < row_count) {
            const float sq_tot = red144(dr_sq + wave_id * 144);
            const float inv_r = rsqrtf(sq_tot / width + eps);
            if (lane == 0) {
                smem.nr.sq[wave_id] = sq_tot;
                smem.nr.inv[wave_id] = inv_r;
            }
            #pragma unroll
            for (int q = 0; q < q_count; ++q) {
                const float dq_r = red144(dr_dot + q * 720 + wave_id * 144);
                if (lane == 0) smem.nr.w[q][wave_id] = dq_r * inv_r / 48.0f;
            }
        }
        auto red_gram = [&](int pair_idx, int sc) {
            if (sc < row_count) {
                const float g = red144(dr_gram + pair_idx * 144);
                if (lane == 0) smem.nr.gram[pair_idx] = g;
            }
        };
        if (wave_id == 0)      { red_gram(0, 1); red_gram(9, 4); }
        else if (wave_id == 1) { red_gram(1, 2); red_gram(8, 4); }
        else if (wave_id == 2) { red_gram(2, 3); }
        else if (wave_id == 3) { red_gram(3, 4); }
        else if (wave_id == 4) { red_gram(4, 2); }
        else if (wave_id == 5) { red_gram(5, 3); }
        else if (wave_id == 6) { red_gram(6, 4); }
        else                   { red_gram(7, 3); }
        lds_sync();

        if (wave_id < eff_streams) {
            const int kb = m_tile;
            const int idx32 = kb * 32 + lane;
            const int st = wave_id;
            const int q = MultiQuery ? st : 0;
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
            const float c0 = w0 * (smem.nr.inv[0] * inv_tot);
            const float c1 = (row_count > 1) ? (w1 * (smem.nr.inv[1] * inv_tot)) : 0.0f;
            const float c2 = (row_count > 2) ? (w2 * (smem.nr.inv[2] * inv_tot)) : 0.0f;
            const float c3 = (row_count > 3) ? (w3 * (smem.nr.inv[3] * inv_tot)) : 0.0f;
            const float c4 = (row_count > 4) ? (w4 * (smem.nr.inv[4] * inv_tot)) : 0.0f;

            float out_sq = c0 * c0 * smem.nr.sq[0];
            if (row_count > 1) out_sq = fmaf(c1 * c1, smem.nr.sq[1], fmaf(2.0f * c0 * c1, smem.nr.gram[0], out_sq));
            if (row_count > 2) out_sq = fmaf(c2 * c2, smem.nr.sq[2], fmaf(2.0f * fmaf(c0, smem.nr.gram[1], c1 * smem.nr.gram[4]), c2, out_sq));
            if (row_count > 3) out_sq = fmaf(c3 * c3, smem.nr.sq[3], fmaf(2.0f * fmaf(c0, smem.nr.gram[2], fmaf(c1, smem.nr.gram[5], c2 * smem.nr.gram[7])), c3, out_sq));
            if (row_count > 4) out_sq = fmaf(c4 * c4, smem.nr.sq[4], fmaf(2.0f * fmaf(c0, smem.nr.gram[3], fmaf(c1, smem.nr.gram[6], fmaf(c2, smem.nr.gram[8], c3 * smem.nr.gram[9]))), c4, out_sq));
            const float inv = rsqrtf(fmaxf(0.0f, out_sq) / width + eps);
            if (!gamma && out_rms && kb == 0 && lane == 0) out_rms[st] = inv;

            float raw = c0 * ((row_count == 1) ? s->residual[0][idx32] : p0[idx32]);
            if (row_count > 1) raw = fmaf(c1, (row_count == 2) ? s->residual[0][idx32] : p1[idx32], raw);
            if (row_count > 2) raw = fmaf(c2, (row_count == 3) ? s->residual[0][idx32] : p2[idx32], raw);
            if (row_count > 3) raw = fmaf(c3, (row_count == 4) ? s->residual[0][idx32] : p3[idx32], raw);
            if (row_count > 4) raw = fmaf(c4, s->residual[0][idx32], raw);
            const float * g = gamma ? (gamma + (MultiQuery ? st * width : 0)) : nullptr;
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
    const int bid = readfirst_dec_i(int(blockIdx.x));
    Scratch * __restrict__ s = d->scratch;
    if (threadIdx.x < fused_routes) {
        s_experts[threadIdx.x] = s->groups[threadIdx.x].expert;
        s_coeffs[threadIdx.x] = s->weights[threadIdx.x];
    }
    lds_sync();
    if (!fused_gate_up_stage<GateQuant, NtMoe>(d, bid, smem, s_experts, 3)) return;
    if (bid < fused_row_tiles) {
        fused_down_stage<DownQuant, (NextMode >= 0), NtMoe>(d, step, bid, smem, s_experts, s_coeffs, s_res_out, 4);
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
    const int bid = readfirst_dec_i(int(blockIdx.x));
    Scratch * __restrict__ xs = d->scratch;
    const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
    xray_start(xs, xr);
    if (bid < fused_row_tiles) {
        fused_wo_stage<true, NtWo>(d, step, bid, smem, s_res_next, s_res0, 1);
    }
    xray_mark(xs, xr, 5);
    if (!fused_ffn_read_router_stage(d, bid, smem, s_res_next, s_res0, s_experts, s_coeffs, 2, xr)) return;
    if (!fused_gate_up_stage<GateQuant, NtMoe, false>(d, bid, smem, s_experts, 3, xr, 9)) return;
    if (bid < fused_row_tiles) {
        fused_down_stage<DownQuant, (NextMode >= 0), NtMoe>(d, step, bid, smem, s_experts, s_coeffs, s_res_out, 4);
    }
    xray_mark(xs, xr, 11);
    if constexpr (NextMode >= 0) {
        if (!fused_next_read_coop144<(NextMode == 1)>(xs, d->next_read, s_res_out, bid, smem, 5)) return;
    }
    xray_mark(xs, xr, 12);
}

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
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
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
                smem.lffn.rows[wave_id][lane] = v;
                qv = query[idx16];
            }
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * qv);
            if (lane == 0) {
                dr_sq[wave_id * 144 + bid] = sq;
                dr_dot[wave_id * 144 + bid] = dq;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;

        if (bid < fused_row_tiles) {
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
                float a0 = 0.0f;
                if (lane < 16) {
                    a0 = (w0 * (smem.lffn.inv[0] * inv_tot)) * smem.lffn.rows[0][lane];
                    if (row_count > 1) a0 = fmaf(w1 * (smem.lffn.inv[1] * inv_tot), smem.lffn.rows[1][lane], a0);
                    if (row_count > 2) a0 = fmaf(w2 * (smem.lffn.inv[2] * inv_tot), smem.lffn.rows[2][lane], a0);
                    if (row_count > 3) a0 = fmaf(w3 * (smem.lffn.inv[3] * inv_tot), smem.lffn.rows[3][lane], a0);
                    if (row_count > 4) a0 = fmaf(w4 * (smem.lffn.inv[4] * inv_tot), smem.lffn.rows[4][lane], a0);
                    s_res_next[lane] = a0;
                    x_blend_f32[idx16] = a0;
                }
                const float sq0 = wave_sum_dpp32(a0 * a0);
                if (lane == 0) dr_out_sq[bid] = sq0;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    }
    xray_mark(s, xr, 14);

    if (bid < 64) {
        float acc = 0.0f;
        if (tid < 144) {
            const uint4 * __restrict__ d_q4 = reinterpret_cast<const uint4 *>(
                d->ctrl_down_q8_q + (size_t(3) * 64 + bid) * width);
            const __half * __restrict__ d_sc = d->ctrl_down_q8_sc + (size_t(3) * 64 + bid) * (width / 32);
            const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(x_blend_f32);
            const uint4 wq = inkling_gload(d_q4 + tid);
            const __half sc = inkling_gload(d_sc + (tid >> 1));
            acc = dot_q8_u4_f4x4(wq, __half2float(sc),
                x4[tid * 4 + 0], x4[tid * 4 + 1], x4[tid * 4 + 2], x4[tid * 4 + 3], 0.0f);
        }
        if (wave_id < 5) {
            acc = wave_sum_dpp32(acc);
            if (lane == 0) smem.lffn.reduce[wave_id] = acc;
        }
        lds_sync();
        if (wave_id == 0) {
            float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
            if (lane < 16) p_sq += dr_out_sq[128 + lane];
            const float inv_x = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
            if (lane == 0) {
                const float total =
                    ((smem.lffn.reduce[0] + smem.lffn.reduce[1]) + (smem.lffn.reduce[2] + smem.lffn.reduce[3]))
                  + smem.lffn.reduce[4];
                const float val = fmaf(inv_x, total, d->ctrl_msg_partial[size_t(3) * 64 + bid]);
                s->rank_state[3][bid] = val;
            }
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    xray_mark(s, xr, 15);

    if (bid < fused_row_tiles) {
        {
            const int is_f = readfirst_dec_i(tid >> 7);
            const int tid128 = tid & 127;
            const int row16 = tid128 >> 3;
            const int sub = tid128 & 7;
            const int8_t * __restrict__ gf_q_base = is_f ? d->ctrl_forget_q8_q : d->ctrl_gain_q8_q;
            const __half * __restrict__ gf_sc_base = is_f ? d->ctrl_forget_q8_sc : d->ctrl_gain_q8_sc;
            const size_t row_off = size_t(3) * width + size_t(bid * 16 + row16);
            const uint2 wq = inkling_gload(reinterpret_cast<const uint2 *>(gf_q_base + row_off * 64) + sub);
            const __half ws = inkling_gload(gf_sc_base + row_off * 2 + (sub >> 2));
            const float4 * __restrict__ z4 = reinterpret_cast<const float4 *>(s->rank_state[3]);
            const float dot = wave_sum_dpp8_dec(
                dot_q8_u2_f4x2(wq, __half2float(ws), z4[sub * 2 + 0], z4[sub * 2 + 1], 0.0f));
            if (sub == 0) {
                if (is_f) smem.lffn.fv[row16] = dot;
                else smem.lffn.gv[row16] = dot;
            }
            lds_sync();
        }
        if (wave_id == 0) {
            float mv_reg = 0.0f;
            if (lane < 16) {
                const size_t i = size_t(3) * width + idx16;
                const float x = s_res_next[lane];
                const float m = float(d->ctrl_msg_f16[i]);
                mv_reg = fmaf(fast_tanh_dec(smem.lffn.gv[lane]), m, fmaf(-fast_tanh_dec(smem.lffn.fv[lane]), x, x));
                ag_f32[idx16] = mv_reg * d->ctrl_norm[i];
            }
            const float sq0 = wave_sum_dpp32(mv_reg * mv_reg);
            if (lane == 0) dr_out_sq[bid] = sq0;
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    xray_mark(s, xr, 16);

    if (bid < 137) {
        float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
        if (lane < 16) p_sq += dr_out_sq[128 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + d->epsilon);
        if (bid < fused_experts) {
            fused_router_compute_logit(d, bid, tid, wave_id, lane, ag_f32, inv, smem.lffn.reduce, s->router_logits);
        } else {
            const int kb = (bid - fused_experts) * 8 + wave_id;
            const int idx32 = kb * 32 + lane;
            const float val = ag_f32[idx32] * inv;
            inkling_quantize_wave_q8(val, s->input_q8[3][kb], lane);
        }
    }
    if (bid == 0 && tid == 0) s->mega_work[0] = 0u;
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    if (wave_id == 0) {
        fused_router_top8_lds(s->router_logits, d->router_bias, s_experts, s_coeffs, s->groups, s->weights, lane, bid == 0);
    }
    lds_sync();
    xray_mark(s, xr, 17);
    return true;
}

template<bool MultiQuery>
__device__ __forceinline__ bool fused_next_loop_attn_ctrl_stage(
        const FusedTailDesc * __restrict__ d, const float * __restrict__ s_res_out,
        int m_tile, FusedTailShared & smem, int salt, bool xr = false) {
    constexpr int q_count = MultiQuery ? 3 : 1;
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
            if (lane < 16) {
                #pragma unroll
                for (int q = 0; q < q_count; ++q) {
                    dr_blend[q * width + idx16] = v;
                }
            }
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) {
                #pragma unroll
                for (int q = 0; q < q_count; ++q) {
                    dr_out_sq[q * 144 + m_tile] = sq;
                }
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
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
                smem.lattn.rows[wave_id][lane] = v;
                q0v = query[idx16];
                if constexpr (MultiQuery) {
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
            if constexpr (MultiQuery) {
                const float d1 = wave_sum_dpp32(v * q1v);
                const float d2 = wave_sum_dpp32(v * q2v);
                if (lane == 0) {
                    dr_dot[1 * 720 + wave_id * 144 + m_tile] = d1;
                    dr_dot[2 * 720 + wave_id * 144 + m_tile] = d2;
                }
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;

        if (m_tile < fused_row_tiles) {
            if (wave_id < row_count) {
                const float * __restrict__ sq_row = dr_sq + wave_id * 144;
                float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
                if (lane < 16) sq_p += sq_row[128 + lane];
                const float inv = rsqrtf(wave_sum_dpp32(sq_p) / width + ctrl_eps);
                if (lane == 0) smem.lattn.inv[wave_id] = inv;
                #pragma unroll
                for (int q = 0; q < q_count; ++q) {
                    const float * __restrict__ dq_row = dr_dot + q * 720 + wave_id * 144;
                    float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                    if (lane < 16) dq_p += dq_row[128 + lane];
                    const float dq_r = wave_sum_dpp32(dq_p);
                    if (lane == 0) smem.lattn.w[q][wave_id] = dq_r * inv / 48.0f;
                }
            }
            lds_sync();
            if (wave_id < q_count) {
                const int q = wave_id;
                const float sw0 = smem.lattn.w[q][0];
                const float sw1 = (row_count > 1) ? smem.lattn.w[q][1] : -INFINITY;
                const float sw2 = (row_count > 2) ? smem.lattn.w[q][2] : -INFINITY;
                const float sw3 = (row_count > 3) ? smem.lattn.w[q][3] : -INFINITY;
                const float sw4 = (row_count > 4) ? smem.lattn.w[q][4] : -INFINITY;
                const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
                constexpr float log2e = 1.4426950408889634f;
                const float w0 = exp2f((sw0 - top) * log2e);
                const float w1 = (row_count > 1) ? exp2f((sw1 - top) * log2e) : 0.0f;
                const float w2 = (row_count > 2) ? exp2f((sw2 - top) * log2e) : 0.0f;
                const float w3 = (row_count > 3) ? exp2f((sw3 - top) * log2e) : 0.0f;
                const float w4 = (row_count > 4) ? exp2f((sw4 - top) * log2e) : 0.0f;
                const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
                float a = 0.0f;
                if (lane < 16) {
                    a = (w0 * (smem.lattn.inv[0] * inv_tot)) * smem.lattn.rows[0][lane];
                    if (row_count > 1) a = fmaf(w1 * (smem.lattn.inv[1] * inv_tot), smem.lattn.rows[1][lane], a);
                    if (row_count > 2) a = fmaf(w2 * (smem.lattn.inv[2] * inv_tot), smem.lattn.rows[2][lane], a);
                    if (row_count > 3) a = fmaf(w3 * (smem.lattn.inv[3] * inv_tot), smem.lattn.rows[3][lane], a);
                    if (row_count > 4) a = fmaf(w4 * (smem.lattn.inv[4] * inv_tot), smem.lattn.rows[4][lane], a);
                    dr_blend[q * width + idx16] = a;
                }
                const float sq_out = wave_sum_dpp32(a * a);
                if (lane == 0) dr_out_sq[q * 144 + m_tile] = sq_out;
            }
        }
        if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    }

    xray_mark(s, xr, 21);

    // 192 ctrl_down jobs spread across ALL 168 blocks (all 84 CUs active, 144-thread uint4 single-load!)
    {
        if (wave_id < q_count) {
            const float * __restrict__ o_sq = dr_out_sq + wave_id * 144;
            float p_sq = (o_sq[lane] + o_sq[32 + lane]) + (o_sq[64 + lane] + o_sq[96 + lane]);
            if (lane < 16) p_sq += o_sq[128 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
            if (lane == 0) smem.lattn.inv_x[wave_id] = inv;
        }
        lds_sync();
        auto run_cd = [&](int job) {
            const int st = readfirst_dec_i(job >> 6);
            const int r_idx = readfirst_dec_i(job & 63);
            const int q_idx = (MultiQuery && query) ? st : 0;
            float acc = 0.0f;
            if (tid < 144) {
                const uint4 * __restrict__ d_q4 = reinterpret_cast<const uint4 *>(
                    d->next_ctrl_down_q8_q + size_t(job) * width);
                const __half * __restrict__ d_sc = d->next_ctrl_down_q8_sc + size_t(job) * (width / 32);
                const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(dr_blend + size_t(q_idx) * width);
                const uint4 wq = inkling_gload(d_q4 + tid);
                const __half sc = inkling_gload(d_sc + (tid >> 1));
                acc = dot_q8_u4_f4x4(wq, __half2float(sc),
                    x4[tid * 4 + 0], x4[tid * 4 + 1], x4[tid * 4 + 2], x4[tid * 4 + 3], 0.0f);
            }
            if (wave_id < 5) {
                acc = wave_sum_dpp32(acc);
                if (lane == 0) smem.lattn.reduce[wave_id] = acc;
            }
            lds_sync();
            if (tid == 0) {
                const float total =
                    ((smem.lattn.reduce[0] + smem.lattn.reduce[1]) + (smem.lattn.reduce[2] + smem.lattn.reduce[3]))
                  + smem.lattn.reduce[4];
                s->rank_state[st][r_idx] = fmaf(smem.lattn.inv_x[q_idx], total, d->next_ctrl_msg_partial[job]);
            }
        };
        run_cd(m_tile);
        if (m_tile < 24) {
            lds_sync();
            run_cd(m_tile + fused_grid);
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;
    xray_mark(s, xr, 22);

    if (m_tile < fused_row_tiles) {
        {
            const int is_f = readfirst_dec_i(tid >> 7);
            const int tid128 = tid & 127;
            const int row16 = tid128 >> 3;
            const int sub = tid128 & 7;
            const int8_t * __restrict__ gf_q_base = is_f ? d->next_ctrl_forget_q8_q : d->next_ctrl_gain_q8_q;
            const __half * __restrict__ gf_sc_base = is_f ? d->next_ctrl_forget_q8_sc : d->next_ctrl_gain_q8_sc;
            const size_t r0 = size_t(m_tile * 16 + row16);
            const size_t r1 = size_t(width) + r0;
            const size_t r2 = size_t(2 * width) + r0;
            const uint2 wq0 = inkling_gload(reinterpret_cast<const uint2 *>(gf_q_base + r0 * 64) + sub);
            const __half ws0 = inkling_gload(gf_sc_base + r0 * 2 + (sub >> 2));
            const uint2 wq1 = inkling_gload(reinterpret_cast<const uint2 *>(gf_q_base + r1 * 64) + sub);
            const __half ws1 = inkling_gload(gf_sc_base + r1 * 2 + (sub >> 2));
            const uint2 wq2 = inkling_gload(reinterpret_cast<const uint2 *>(gf_q_base + r2 * 64) + sub);
            const __half ws2 = inkling_gload(gf_sc_base + r2 * 2 + (sub >> 2));
            const float4 * __restrict__ z0 = reinterpret_cast<const float4 *>(s->rank_state[0]);
            const float4 * __restrict__ z1 = reinterpret_cast<const float4 *>(s->rank_state[1]);
            const float4 * __restrict__ z2 = reinterpret_cast<const float4 *>(s->rank_state[2]);
            const float d0 = wave_sum_dpp8_dec(dot_q8_u2_f4x2(wq0, __half2float(ws0), z0[sub * 2 + 0], z0[sub * 2 + 1], 0.0f));
            const float d1 = wave_sum_dpp8_dec(dot_q8_u2_f4x2(wq1, __half2float(ws1), z1[sub * 2 + 0], z1[sub * 2 + 1], 0.0f));
            const float d2 = wave_sum_dpp8_dec(dot_q8_u2_f4x2(wq2, __half2float(ws2), z2[sub * 2 + 0], z2[sub * 2 + 1], 0.0f));
            if (sub == 0) {
                if (is_f) {
                    smem.lattn.fv[0][row16] = d0;
                    smem.lattn.fv[1][row16] = d1;
                    smem.lattn.fv[2][row16] = d2;
                } else {
                    smem.lattn.gv[0][row16] = d0;
                    smem.lattn.gv[1][row16] = d1;
                    smem.lattn.gv[2][row16] = d2;
                }
            }
            lds_sync();
        }
        if (wave_id < 3) {
            const int st = wave_id;
            const int q_idx = (MultiQuery && query) ? st : 0;
            float mv_reg = 0.0f;
            if (lane < 16) {
                const size_t off = size_t(st) * width + idx16;
                const float m = float(d->next_ctrl_msg_f16[off]);
                const float x = dr_blend[q_idx * width + idx16];
                mv_reg = fmaf(fast_tanh_dec(smem.lattn.gv[st][lane]), m, fmaf(-fast_tanh_dec(smem.lattn.fv[st][lane]), x, x));
                s->merged[st][idx16] = mv_reg;
            }
            const float sq_out = wave_sum_dpp32(mv_reg * mv_reg);
            if (lane == 0) dr_out_sq[st * 144 + m_tile] = sq_out;
        }
    }
    if (!inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(fused_grid))) return false;

    if (m_tile < 72 && wave_id < 3) {
        const int kb = m_tile;
        const int st = wave_id;
        const int idx32 = kb * 32 + lane;
        const float * __restrict__ o_sq = dr_out_sq + st * 144;
        float p_sq = (o_sq[lane] + o_sq[32 + lane]) + (o_sq[64 + lane] + o_sq[96 + lane]);
        if (lane < 16) p_sq += o_sq[128 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + d->epsilon);
        const size_t off = size_t(st) * width + idx32;
        const float val = s->merged[st][idx32] * inv * d->next_ctrl_norm[off];
        inkling_quantize_wave_q8(val, s->input_q8[st][kb], lane);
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
    const int bid = readfirst_dec_i(int(blockIdx.x));
    Scratch * __restrict__ xs = d->scratch;
    const bool xr = (bid == 0) && (threadIdx.x == 0) && ((xs->xray_flags & 1u) != 0u);
    xray_start(xs, xr);
    if (bid < fused_row_tiles) {
        fused_wo_stage<true, NtWo>(d, step, bid, smem, s_res_next, s_res0, 1);
    }
    xray_mark(xs, xr, 13);
    if (!fused_loop_ffn_ctrl_router_stage(d, bid, smem, s_res_next, s_res0, s_experts, s_coeffs, 2, xr)) return;
    if (!fused_gate_up_stage<GateQuant, NtMoe, false>(d, bid, smem, s_experts, 3, xr, 18)) return;
    if (bid < fused_row_tiles) {
        fused_down_stage<DownQuant, (NextMode >= 0), NtMoe>(d, step, bid, smem, s_experts, s_coeffs, s_res_out, 4);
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
                const uint4 wq = inkling_ntload(reinterpret_cast<const uint4 *>(down_msg_q8_q + r * width) + tid);
                const float wsc = __half2float(inkling_ntload(down_msg_q8_sc + r * k_blocks + kb));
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
