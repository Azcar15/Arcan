#pragma once

// Clean 144x256 zero-atomic fused layer-tail kernels for gfx1100 decode.
// Included inside the anonymous namespace of inkling_decode.hip.cpp.

constexpr int fused_grid = 144;
constexpr int fused_intermediate = 1152;
constexpr int fused_routes = 8;
constexpr int fused_experts = 128;

struct FusedTailDesc {
    const Q8Tile16 * wo;
    const void * gate_up;
    const void * down;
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

struct FusedQ8Raw {
    uint4 v0;
    uint4 v1;
    __half sc;
};

template<class TileQuant>
struct FusedTileRawSelector;

template<>
struct FusedTileRawSelector<MegaIQ4Tile16> {
    using type = FusedIQ4Raw;
};

template<>
struct FusedTileRawSelector<Q8Tile16> {
    using type = FusedQ8Raw;
};

__device__ __forceinline__ FusedIQ4Raw fused_load_tile_uni(
        const MegaIQ4Tile16 * __restrict__ p, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(p);
    return {
        *reinterpret_cast<const uint4 *>(base + v_off),
        *reinterpret_cast<const __half *>(base + s_off)
    };
}

__device__ __forceinline__ FusedQ8Raw fused_load_tile_uni(
        const Q8Tile16 * __restrict__ p, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(p);
    return {
        *reinterpret_cast<const uint4 *>(base + v_off),
        *reinterpret_cast<const uint4 *>(base + v_off + 16),
        *reinterpret_cast<const __half *>(base + s_off)
    };
}

__device__ __forceinline__ float fused_eval_tile(
        const FusedIQ4Raw & raw, const Q8ActUniform & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.x & 0x0f0f0f0fu), xb.q[0], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.x >> 4) & 0x0f0f0f0fu), xb.q[4], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.y & 0x0f0f0f0fu), xb.q[1], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.y >> 4) & 0x0f0f0f0fu), xb.q[5], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.z & 0x0f0f0f0fu), xb.q[2], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.z >> 4) & 0x0f0f0f0fu), xb.q[6], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(raw.v.w & 0x0f0f0f0fu), xb.q[3], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((raw.v.w >> 4) & 0x0f0f0f0fu), xb.q[7], acc);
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
        const float v0 = 1.0f / (1.0f + expf(-logits[lane]));
        const float v1 = 1.0f / (1.0f + expf(-logits[lane + 32]));
        const float v2 = 1.0f / (1.0f + expf(-logits[lane + 64]));
        const float v3 = 1.0f / (1.0f + expf(-logits[lane + 96]));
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

__device__ __forceinline__ float dot_q8_u2_f4x2(
        uint2 wq, float scale, float4 x0, float4 x1, float acc) {
    float s = float(static_cast<int8_t>(wq.x & 0xffu)) * x0.x;
    s = fmaf(float(static_cast<int8_t>((wq.x >> 8) & 0xffu)), x0.y, s);
    s = fmaf(float(static_cast<int8_t>((wq.x >> 16) & 0xffu)), x0.z, s);
    s = fmaf(float(static_cast<int8_t>((wq.x >> 24) & 0xffu)), x0.w, s);
    s = fmaf(float(static_cast<int8_t>(wq.y & 0xffu)), x1.x, s);
    s = fmaf(float(static_cast<int8_t>((wq.y >> 8) & 0xffu)), x1.y, s);
    s = fmaf(float(static_cast<int8_t>((wq.y >> 16) & 0xffu)), x1.z, s);
    s = fmaf(float(static_cast<int8_t>((wq.y >> 24) & 0xffu)), x1.w, s);
    return fmaf(s, scale, acc);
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
    struct { float partials[2][4][32]; } gu;
    struct { float partials[8][16]; } dn;
    struct {
        float inv[5];
        float w[3][5];
        float rows[5][16];
    } nr;
};

template<bool SaveToLds>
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
    float sum = dot_q8_tile16_1stage_uni<8, k_blocks>(tiles, s->attn_q8, wave_id, lane, r, hq);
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

__device__ __forceinline__ void fused_ffn_read_router_stage(
        const FusedTailDesc * __restrict__ d, int bid,
        FusedTailShared & smem, const float * __restrict__ s_res_next, const float * __restrict__ s_res0,
        int * __restrict__ s_experts, float * __restrict__ s_coeffs, int salt) {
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
        if (wave_id == 0) {
            const float v = (lane < 16) ? s_res_next[lane] : 0.0f;
            if (lane < 16) ag_f32[idx16] = v * gamma[idx16];
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[bid] = sq;
        }
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    } else {
        if (wave_id < row_count) {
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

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
            const float w0 = expf(sw0 - top);
            const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
            const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
            const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
            const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    }

    float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
    if (lane < 16) p_sq += dr_out_sq[128 + lane];
    const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);

    if (bid < 72 && wave_id == 0) {
        const int idx32 = bid * 32 + lane;
        const float val = ag_f32[idx32] * inv;
        inkling_quantize_wave_q8(val, s->input_q8[3][bid], lane);
    }
    if (bid < fused_experts) {
        const uint2 * __restrict__ r_q = reinterpret_cast<const uint2 *>(d->router_q8_q + size_t(bid) * width);
        const __half * __restrict__ r_sc = d->router_q8_sc + size_t(bid) * (width / 32);
        const float4 * __restrict__ ag4 = reinterpret_cast<const float4 *>(ag_f32);
        auto dot_col8 = [&](int col8, float acc) {
            const uint2 wq = r_q[col8];
            const float sc = __half2float(r_sc[col8 >> 2]);
            const float4 x0 = ag4[col8 * 2 + 0];
            const float4 x1 = ag4[col8 * 2 + 1];
            return dot_q8_u2_f4x2(wq, sc, x0, x1, acc);
        };
        float acc = dot_col8(tid, 0.0f);
        if (tid < 32) acc = dot_col8(tid + 256, acc);
        acc = wave_sum_dpp32(acc);
        if (lane == 0) smem.ffn.reduce[wave_id] = acc;
        lds_sync();
        if (tid == 0) {
            const float total =
                ((smem.ffn.reduce[0] + smem.ffn.reduce[1]) + (smem.ffn.reduce[2] + smem.ffn.reduce[3]))
              + ((smem.ffn.reduce[4] + smem.ffn.reduce[5]) + (smem.ffn.reduce[6] + smem.ffn.reduce[7]));
            s->router_logits[bid] = total * inv;
        }
    }
    inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    if (wave_id == 0) {
        fused_router_top8_lds(s->router_logits, d->router_bias, s_experts, s_coeffs, s->groups, s->weights, lane, bid == 0);
    }
    lds_sync();
}

template<class TileQuant>
__device__ __forceinline__ void fused_gate_up_stage(
        const FusedTailDesc * __restrict__ d, int bid,
        FusedTailShared & smem, const int * __restrict__ s_experts, int salt) {
    const int tid = mega_stage_tid(salt);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int is_up = readfirst_dec_i(wave_id >> 2);
    const int ks = readfirst_dec_i(wave_id & 3);
    const int lane = tid & 31;
    const int r = lane & 15;
    const int sub = lane >> 4;
    constexpr int k_blocks = width / 32; // 72
    constexpr size_t up_off = size_t(fused_intermediate / 16) * k_blocks;
    constexpr uint32_t row_stride = std::is_same_v<TileQuant, MegaIQ4Tile16> ? 16u : 32u;
    constexpr uint32_t sc_base = std::is_same_v<TileQuant, MegaIQ4Tile16> ? 256u : 512u;
    const TileQuant * __restrict__ gu_base = static_cast<const TileQuant *>(d->gate_up);
    Scratch * __restrict__ s = d->scratch;

    for (int job = bid; job < 288; job += 144) {
        const int m_tile32 = readfirst_dec_i(job >> 3);
        const int ej = readfirst_dec_i(job & 7);
        const int expert = readfirst_dec_i(s_experts[ej]);
        const TileQuant * __restrict__ rw =
            gu_base + (size_t(expert) * (2 * fused_intermediate / 16) + size_t(m_tile32) * 2) * k_blocks
            + (is_up ? up_off : 0);
        const uint32_t sub_bytes = sub ? uint32_t(k_blocks * sizeof(TileQuant)) : 0u;
        uint32_t v_off = sub_bytes + uint32_t(r) * row_stride;
        uint32_t s_off = sub_bytes + sc_base + uint32_t(r) * 2u;
        const TileQuant * __restrict__ wp = rw + ks;
        const InklingQ8Act * __restrict__ xp = s->input_q8[3] + ks;
        auto w_cur = fused_load_tile_uni(wp, v_off, s_off);
        Q8ActUniform x_cur = load_q8_act_uniform(xp[0]);
        float sum = 0.0f;
        #pragma nounroll
        for (int it = 1; it < 18; ++it) {
            wp += 4; xp += 4;
            const auto w_nxt = fused_load_tile_uni(wp, v_off, s_off);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" :: "s"(x_cur.q[0]), "s"(x_cur.scale));
#endif
            const Q8ActUniform x_nxt = load_q8_act_uniform(xp[0]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += fused_eval_tile(w_cur, x_cur);
            w_cur = w_nxt;
            x_cur = x_nxt;
#if defined(__HIP_DEVICE_COMPILE__)
            asm("" : "+v"(v_off), "+v"(s_off));
#endif
        }
        sum += fused_eval_tile(w_cur, x_cur);
        smem.gu.partials[is_up][ks][lane] = sum;
        lds_sync();
        if (wave_id == 0) {
            const float g = (smem.gu.partials[0][0][lane] + smem.gu.partials[0][1][lane])
                          + (smem.gu.partials[0][2][lane] + smem.gu.partials[0][3][lane]);
            const float u = (smem.gu.partials[1][0][lane] + smem.gu.partials[1][1][lane])
                          + (smem.gu.partials[1][2][lane] + smem.gu.partials[1][3][lane]);
            inkling_quantize_wave_q8(mega_situ(g, u), s->hidden_q8[ej][m_tile32], lane);
        }
        if (job + 144 < 288) lds_sync();
    }
    inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
}

template<class TileQuant, bool WritePrelude>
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
    const float coeff = s_coeffs[exp_id];
    constexpr int k_blocks = fused_intermediate / 32; // 36
    constexpr uint32_t row_stride = std::is_same_v<TileQuant, MegaIQ4Tile16> ? 16u : 32u;
    constexpr uint32_t sc_base = std::is_same_v<TileQuant, MegaIQ4Tile16> ? 256u : 512u;
    const TileQuant * __restrict__ dn_base = static_cast<const TileQuant *>(d->down);
    Scratch * __restrict__ s = d->scratch;
    const TileQuant * __restrict__ wp = dn_base + (size_t(expert) * (width / 16) + bid) * k_blocks;
    const InklingQ8Act * __restrict__ xp = &s->hidden_q8[exp_id][0];
    uint32_t v_off = uint32_t(k_half) * uint32_t(sizeof(TileQuant)) + uint32_t(r) * row_stride;
    uint32_t s_off = uint32_t(k_half) * uint32_t(sizeof(TileQuant)) + sc_base + uint32_t(r) * 2u;
    auto wA = fused_load_tile_uni(wp, v_off, s_off);
    Q8ActUniform x0 = load_q8_act_uniform(xp[0]);
    Q8ActUniform x1 = load_q8_act_uniform(xp[1]);
    float sum = 0.0f;
    #pragma nounroll
    for (int it = 1; it < 18; ++it) {
        wp += 2; xp += 2;
        const auto wB = fused_load_tile_uni(wp, v_off, s_off);
        const Q8ActUniform n0 = load_q8_act_uniform(xp[0]);
        const Q8ActUniform n1 = load_q8_act_uniform(xp[1]);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sum += fused_eval_tile_sel(wA, x0, x1, k_half);
        wA = wB;
        x0 = n0;
        x1 = n1;
#if defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(v_off), "+v"(s_off));
#endif
    }
    sum += fused_eval_tile_sel(wA, x0, x1, k_half);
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
__device__ __forceinline__ void fused_next_read_coop144(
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
    float * __restrict__ dr_out_sq = &s->dr_out_sq[0][0];
    float * __restrict__ dr_blend = &s->dr_blend[0][0];

    if (!query) {
        if (wave_id == 0) {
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    } else {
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

        if (wave_id < row_count) {
            const float * __restrict__ sq_row = dr_sq + wave_id * 144;
            float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
            if (lane < 16) sq_p += sq_row[128 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(sq_p) / width + eps);
            if (lane == 0) smem.nr.inv[wave_id] = inv;
            #pragma unroll
            for (int q = 0; q < q_count; ++q) {
                const float * __restrict__ dq_row = dr_dot + q * 720 + wave_id * 144;
                float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                if (lane < 16) dq_p += dq_row[128 + lane];
                const float dq_r = wave_sum_dpp32(dq_p);
                if (lane == 0) smem.nr.w[q][wave_id] = dq_r * inv / 48.0f;
            }
        }
        lds_sync();
        if (wave_id < q_count) {
            const int q = wave_id;
            const float sw0 = smem.nr.w[q][0];
            const float sw1 = (row_count > 1) ? smem.nr.w[q][1] : -INFINITY;
            const float sw2 = (row_count > 2) ? smem.nr.w[q][2] : -INFINITY;
            const float sw3 = (row_count > 3) ? smem.nr.w[q][3] : -INFINITY;
            const float sw4 = (row_count > 4) ? smem.nr.w[q][4] : -INFINITY;
            const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
            const float w0 = expf(sw0 - top);
            const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
            const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
            const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
            const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
            const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
            float a = 0.0f;
            if (lane < 16) {
                a = (w0 * (smem.nr.inv[0] * inv_tot)) * smem.nr.rows[0][lane];
                if (row_count > 1) a = fmaf(w1 * (smem.nr.inv[1] * inv_tot), smem.nr.rows[1][lane], a);
                if (row_count > 2) a = fmaf(w2 * (smem.nr.inv[2] * inv_tot), smem.nr.rows[2][lane], a);
                if (row_count > 3) a = fmaf(w3 * (smem.nr.inv[3] * inv_tot), smem.nr.rows[3][lane], a);
                if (row_count > 4) a = fmaf(w4 * (smem.nr.inv[4] * inv_tot), smem.nr.rows[4][lane], a);
                dr_blend[q * width + idx16] = a;
            }
            const float sq_out = wave_sum_dpp32(a * a);
            if (lane == 0) dr_out_sq[q * 144 + m_tile] = sq_out;
        }
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    }

    if (m_tile < 72 && wave_id < eff_streams) {
        const int kb = m_tile;
        const int idx32 = kb * 32 + lane;
        const int st = wave_id;
        const int q = (MultiQuery && query) ? st : 0;
        const float * __restrict__ o_sq = dr_out_sq + q * 144;
        float p_sq = (o_sq[lane] + o_sq[32 + lane]) + (o_sq[64 + lane] + o_sq[96 + lane]);
        if (lane < 16) p_sq += o_sq[128 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
        if (!gamma && out_rms && kb == 0 && lane == 0) {
            out_rms[st] = inv;
        }
        const float raw = dr_blend[q * width + idx32];
        const float * g = gamma ? (gamma + (MultiQuery ? st * width : 0)) : nullptr;
        const float val = g ? (raw * inv * g[idx32]) : raw;
        if (out_f32) out_f32[size_t(st) * width + idx32] = val;
        if (out_f16) out_f16[size_t(st) * width + idx32] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(st) * 72 + kb], lane);
    }
}

__global__ __launch_bounds__(256, 4) void gemv_o_144_post_conv_decode(
        const FusedTailDesc * __restrict__ d, InputStep step) {
    __shared__ FusedTailShared smem;
    const int bid = readfirst_dec_i(int(blockIdx.x));
    fused_wo_stage<false>(d, step, bid, smem, nullptr, nullptr, 1);
}

template<class TileQuant, int NextMode>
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
    fused_gate_up_stage<TileQuant>(d, bid, smem, s_experts, 3);
    fused_down_stage<TileQuant, (NextMode >= 0)>(d, step, bid, smem, s_experts, s_coeffs, s_res_out, 4);
    if constexpr (NextMode >= 0) {
        fused_next_read_coop144<(NextMode == 1)>(s, d->next_read, s_res_out, bid, smem, 5);
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(256, 4) void fused_o_ffn_moe_next_decode(
        const FusedTailDesc * __restrict__ d, InputStep step) {
    __shared__ FusedTailShared smem;
    __shared__ float s_res_out[16];
    __shared__ float s_res_next[16];
    __shared__ float s_res0[16];
    __shared__ int s_experts[fused_routes];
    __shared__ float s_coeffs[fused_routes];
    const int bid = readfirst_dec_i(int(blockIdx.x));
    fused_wo_stage<true>(d, step, bid, smem, s_res_next, s_res0, 1);
    fused_ffn_read_router_stage(d, bid, smem, s_res_next, s_res0, s_experts, s_coeffs, 2);
    fused_gate_up_stage<TileQuant>(d, bid, smem, s_experts, 3);
    fused_down_stage<TileQuant, (NextMode >= 0)>(d, step, bid, smem, s_experts, s_coeffs, s_res_out, 4);
    if constexpr (NextMode >= 0) {
        fused_next_read_coop144<(NextMode == 1)>(d->scratch, d->next_read, s_res_out, bid, smem, 5);
    }
}

__device__ __forceinline__ void fused_loop_ffn_ctrl_router_stage(
        const FusedTailDesc * __restrict__ d, int bid,
        FusedTailShared & smem, float * __restrict__ s_res_next, const float * __restrict__ s_res0,
        int * __restrict__ s_experts, float * __restrict__ s_coeffs, int salt) {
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
        if (wave_id == 0) {
            const float v = (lane < 16) ? s_res_next[lane] : 0.0f;
            if (lane < 16) x_blend_f32[idx16] = v;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[bid] = sq;
        }
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    } else {
        if (wave_id < row_count) {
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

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
            const float w0 = expf(sw0 - top);
            const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
            const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
            const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
            const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    }

    if (bid < 64) {
        const uint2 * __restrict__ d_q = reinterpret_cast<const uint2 *>(
            d->ctrl_down_q8_q + (size_t(3) * 64 + bid) * width);
        const __half * __restrict__ d_sc = d->ctrl_down_q8_sc + (size_t(3) * 64 + bid) * (width / 32);
        const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(x_blend_f32);
        auto dot_d8 = [&](int col8, float a) {
            return dot_q8_u2_f4x2(d_q[col8], __half2float(d_sc[col8 >> 2]), x4[col8 * 2 + 0], x4[col8 * 2 + 1], a);
        };
        float acc = dot_d8(tid, 0.0f);
        if (tid < 32) acc = dot_d8(tid + 256, acc);
        acc = wave_sum_dpp32(acc);
        if (lane == 0) smem.lffn.reduce[wave_id] = acc;
        lds_sync();
        if (wave_id == 0) {
            float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
            if (lane < 16) p_sq += dr_out_sq[128 + lane];
            const float inv_x = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
            if (lane == 0) {
                const float total =
                    ((smem.lffn.reduce[0] + smem.lffn.reduce[1]) + (smem.lffn.reduce[2] + smem.lffn.reduce[3]))
                  + ((smem.lffn.reduce[4] + smem.lffn.reduce[5]) + (smem.lffn.reduce[6] + smem.lffn.reduce[7]));
                const float val = fmaf(inv_x, total, d->ctrl_msg_partial[size_t(3) * 64 + bid]);
                s->rank_state[3][bid] = val;
            }
        }
    }
    inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

    {
        const int is_f = readfirst_dec_i(tid >> 7);
        const int tid128 = tid & 127;
        const int row16 = tid128 >> 3;
        const int sub = tid128 & 7;
        const int8_t * __restrict__ gf_q_base = is_f ? d->ctrl_forget_q8_q : d->ctrl_gain_q8_q;
        const __half * __restrict__ gf_sc_base = is_f ? d->ctrl_forget_q8_sc : d->ctrl_gain_q8_sc;
        const size_t row_off = size_t(3) * width + size_t(bid * 16 + row16);
        const uint2 wq = reinterpret_cast<const uint2 *>(gf_q_base + row_off * 64)[sub];
        const float wsc = __half2float(gf_sc_base[row_off * 2 + (sub >> 2)]);
        const float4 * __restrict__ z4 = reinterpret_cast<const float4 *>(s->rank_state[3]);
        const float dot = wave_sum_dpp8_dec(dot_q8_u2_f4x2(wq, wsc, z4[sub * 2 + 0], z4[sub * 2 + 1], 0.0f));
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
            mv_reg = fmaf(tanhf(smem.lffn.gv[lane]), m, fmaf(-tanhf(smem.lffn.fv[lane]), x, x));
            ag_f32[idx16] = mv_reg * d->ctrl_norm[i];
        }
        const float sq0 = wave_sum_dpp32(mv_reg * mv_reg);
        if (lane == 0) dr_out_sq[bid] = sq0;
    }
    inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

    float p_sq = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
    if (lane < 16) p_sq += dr_out_sq[128 + lane];
    const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + d->epsilon);

    if (bid < 72 && wave_id == 0) {
        const int idx32 = bid * 32 + lane;
        const float val = ag_f32[idx32] * inv;
        inkling_quantize_wave_q8(val, s->input_q8[3][bid], lane);
    }
    if (bid < fused_experts) {
        const uint2 * __restrict__ r_q = reinterpret_cast<const uint2 *>(d->router_q8_q + size_t(bid) * width);
        const __half * __restrict__ r_sc = d->router_q8_sc + size_t(bid) * (width / 32);
        const float4 * __restrict__ ag4 = reinterpret_cast<const float4 *>(ag_f32);
        auto dot_col8 = [&](int col8, float acc) {
            const uint2 wq = r_q[col8];
            const float sc = __half2float(r_sc[col8 >> 2]);
            const float4 x0 = ag4[col8 * 2 + 0];
            const float4 x1 = ag4[col8 * 2 + 1];
            return dot_q8_u2_f4x2(wq, sc, x0, x1, acc);
        };
        float acc = dot_col8(tid, 0.0f);
        if (tid < 32) acc = dot_col8(tid + 256, acc);
        acc = wave_sum_dpp32(acc);
        if (lane == 0) smem.lffn.reduce[wave_id] = acc;
        lds_sync();
        if (tid == 0) {
            const float total =
                ((smem.lffn.reduce[0] + smem.lffn.reduce[1]) + (smem.lffn.reduce[2] + smem.lffn.reduce[3]))
              + ((smem.lffn.reduce[4] + smem.lffn.reduce[5]) + (smem.lffn.reduce[6] + smem.lffn.reduce[7]));
            s->router_logits[bid] = total * inv;
        }
    }
    inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    if (wave_id == 0) {
        fused_router_top8_lds(s->router_logits, d->router_bias, s_experts, s_coeffs, s->groups, s->weights, lane, bid == 0);
    }
    lds_sync();
}

template<bool MultiQuery>
__device__ __forceinline__ void fused_next_loop_attn_ctrl_stage(
        const FusedTailDesc * __restrict__ d, const float * __restrict__ s_res_out,
        int m_tile, FusedTailShared & smem, int salt) {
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
        if (wave_id == 0) {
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    } else {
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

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
            const float w0 = expf(sw0 - top);
            const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
            const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
            const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
            const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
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
        inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);
    }

    if (wave_id < q_count) {
        const float * __restrict__ o_sq = dr_out_sq + wave_id * 144;
        float p_sq = (o_sq[lane] + o_sq[32 + lane]) + (o_sq[64 + lane] + o_sq[96 + lane]);
        if (lane < 16) p_sq += o_sq[128 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + ctrl_eps);
        if (lane == 0) smem.lattn.inv_x[wave_id] = inv;
    }
    lds_sync();

    if (m_tile < 96) {
        const int half = readfirst_dec_i(tid >> 7);
        const int tid128 = tid & 127;
        const int job = readfirst_dec_i(m_tile * 2 + half);
        const int st = readfirst_dec_i(job >> 6);
        const int r_idx = readfirst_dec_i(job & 63);
        const int q_idx = (MultiQuery && query) ? st : 0;
        const uint2 * __restrict__ d_q = reinterpret_cast<const uint2 *>(
            d->next_ctrl_down_q8_q + size_t(job) * width);
        const __half * __restrict__ d_sc = d->next_ctrl_down_q8_sc + size_t(job) * (width / 32);
        const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(dr_blend + size_t(q_idx) * width);
        auto dot_c8 = [&](int col8, float a) {
            return dot_q8_u2_f4x2(d_q[col8], __half2float(d_sc[col8 >> 2]), x4[col8 * 2 + 0], x4[col8 * 2 + 1], a);
        };
        float acc = dot_c8(tid128, 0.0f);
        acc = dot_c8(tid128 + 128, acc);
        if (tid128 < 32) acc = dot_c8(tid128 + 256, acc);
        acc = wave_sum_dpp32(acc);
        if (lane == 0) smem.lattn.reduce[wave_id] = acc;
        lds_sync();
        if (tid128 == 0) {
            const int wbase = half * 4;
            const float total = (smem.lattn.reduce[wbase + 0] + smem.lattn.reduce[wbase + 1])
                              + (smem.lattn.reduce[wbase + 2] + smem.lattn.reduce[wbase + 3]);
            s->rank_state[st][r_idx] = fmaf(smem.lattn.inv_x[q_idx], total, d->next_ctrl_msg_partial[job]);
        }
    }
    inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

    {
        const int is_f = readfirst_dec_i(tid >> 7);
        const int tid128 = tid & 127;
        const int row16 = tid128 >> 3;
        const int sub = tid128 & 7;
        const int8_t * __restrict__ gf_q_base = is_f ? d->next_ctrl_forget_q8_q : d->next_ctrl_gain_q8_q;
        const __half * __restrict__ gf_sc_base = is_f ? d->next_ctrl_forget_q8_sc : d->next_ctrl_gain_q8_sc;
        #pragma nounroll
        for (int st = 0; st < 3; ++st) {
            const size_t row_off = size_t(st) * width + size_t(m_tile * 16 + row16);
            const uint2 wq = reinterpret_cast<const uint2 *>(gf_q_base + row_off * 64)[sub];
            const float wsc = __half2float(gf_sc_base[row_off * 2 + (sub >> 2)]);
            const float4 * __restrict__ z4 = reinterpret_cast<const float4 *>(s->rank_state[st]);
            const float dot = wave_sum_dpp8_dec(dot_q8_u2_f4x2(wq, wsc, z4[sub * 2 + 0], z4[sub * 2 + 1], 0.0f));
            if (sub == 0) {
                if (is_f) smem.lattn.fv[st][row16] = dot;
                else smem.lattn.gv[st][row16] = dot;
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
            mv_reg = fmaf(tanhf(smem.lattn.gv[st][lane]), m, fmaf(-tanhf(smem.lattn.fv[st][lane]), x, x));
            s->merged[st][idx16] = mv_reg;
        }
        const float sq_out = wave_sum_dpp32(mv_reg * mv_reg);
        if (lane == 0) dr_out_sq[st * 144 + m_tile] = sq_out;
    }
    inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], 144u);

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
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(256, 4) void fused_loop_o_ffn_moe_next_decode(
        const FusedTailDesc * __restrict__ d, InputStep step) {
    __shared__ FusedTailShared smem;
    __shared__ float s_res_out[16];
    __shared__ float s_res_next[16];
    __shared__ float s_res0[16];
    __shared__ int s_experts[fused_routes];
    __shared__ float s_coeffs[fused_routes];
    const int bid = readfirst_dec_i(int(blockIdx.x));
    fused_wo_stage<true>(d, step, bid, smem, s_res_next, s_res0, 1);
    fused_loop_ffn_ctrl_router_stage(d, bid, smem, s_res_next, s_res0, s_experts, s_coeffs, 2);
    fused_gate_up_stage<TileQuant>(d, bid, smem, s_experts, 3);
    fused_down_stage<TileQuant, (NextMode >= 0)>(d, step, bid, smem, s_experts, s_coeffs, s_res_out, 4);
    if constexpr (NextMode == 0 || NextMode == 1) {
        fused_next_read_coop144<(NextMode == 1)>(d->scratch, d->next_read, s_res_out, bid, smem, 5);
    } else if constexpr (NextMode == 2 || NextMode == 3) {
        fused_next_loop_attn_ctrl_stage<(NextMode == 3)>(d, s_res_out, bid, smem, 5);
    }
}
