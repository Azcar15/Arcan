#pragma once

// Persistent 168-block decode megakernel for gfx1100 (42 WGPs x 4 blocks/WGP, 256 threads/block).
// Included inside the anonymous namespace of inkling_decode.hip.cpp after attend_decode_gqa_split.

constexpr int mega_grid = 168;
constexpr int mega_intermediate = 1152;
constexpr int mega_routes = 8;
constexpr int mega_experts = 128;
constexpr int mega_rank = 64;

struct alignas(16) MegaIQ4Tile16 {
    uint32_t packed[16][4];
    __half scales[16];
};
static_assert(sizeof(MegaIQ4Tile16) == 288);

struct alignas(16) MegaNVFP4Tile16 {
    uint32_t packed[16][4];
    uint16_t scales[16];
};
static_assert(sizeof(MegaNVFP4Tile16) == 288);

struct alignas(16) MegaQ5KTile16 {
    uint32_t packed[16][4];
    uint2 meta[16];
};
static_assert(sizeof(MegaQ5KTile16) == 384);

__device__ __forceinline__ uint32_t mega_q5k_unpack_4(uint32_t nibs, uint32_t qh4) {
    return (nibs & 0x0f0f0f0fu) | (((qh4 & 0xFu) * 0x02040810u) & 0x10101010u);
}

struct MegaUe4m3Lut128 {
    uint16_t v[128];
};
constexpr MegaUe4m3Lut128 make_mega_ue4m3_lut128() {
    MegaUe4m3Lut128 t{};
    constexpr uint16_t sub[8] = {0x0000u, 0x1400u, 0x1800u, 0x1A00u, 0x1C00u, 0x1D00u, 0x1E00u, 0x1F00u};
    for (uint32_t i = 0; i < 8; ++i) t.v[i] = sub[i];
    for (uint32_t i = 8; i < 127; ++i) t.v[i] = static_cast<uint16_t>((i + 0x38u) << 7);
    t.v[127] = 0x0000u;
    return t;
}
__device__ __constant__ MegaUe4m3Lut128 k_mega_ue4m3_f16_lut = make_mega_ue4m3_lut128();

__device__ __forceinline__ float mega_ue4m3_to_f32(uint32_t x) {
    const uint32_t u = x & 0x7Fu;
    const uint32_t norm = (u == 127u) ? 0u : ((u + 0x38u) << 7);
    const uint32_t sub = __builtin_amdgcn_perm(0x1F1E1D1Cu, 0x1A181400u, (u & 7u) << 8);
    const uint16_t h16 = static_cast<uint16_t>((u < 8u) ? sub : norm);
    _Float16 out;
    __builtin_memcpy(&out, &h16, 2);
    return float(out);
}

__device__ __forceinline__ uint32_t mega_nvfp4_lookup_4(uint32_t n4) {
    const uint32_t sel = n4 & 0x07070707u;
    const uint32_t r_pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel);
    const uint32_t r_neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel);
    const uint32_t mask = __builtin_amdgcn_perm(0xffffffffu, 0u, (n4 >> 1) & 0x04040404u);
    return (r_neg & mask) | (r_pos & ~mask);
}

__device__ __forceinline__ uint32_t mega_iq4_lookup_4(uint32_t n4) {
    const uint32_t sel = n4 & 0x07070707u;
    const uint32_t r_lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, sel);
    const uint32_t r_hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    const uint32_t mask = __builtin_amdgcn_perm(0xffffffffu, 0u, (n4 >> 1) & 0x04040404u);
    return (r_hi & mask) | (r_lo & ~mask);
}

__device__ __forceinline__ InklingQ8Act mega_load_q8_uniform(const InklingQ8Act & src) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint4 xlo = *reinterpret_cast<const uint4 *>(&src.q[0]);
    const uint4 xhi = *reinterpret_cast<const uint4 *>(&src.q[4]);
    InklingQ8Act xb;
    xb.q[0] = __builtin_amdgcn_readfirstlane(xlo.x);
    xb.q[1] = __builtin_amdgcn_readfirstlane(xlo.y);
    xb.q[2] = __builtin_amdgcn_readfirstlane(xlo.z);
    xb.q[3] = __builtin_amdgcn_readfirstlane(xlo.w);
    xb.q[4] = __builtin_amdgcn_readfirstlane(xhi.x);
    xb.q[5] = __builtin_amdgcn_readfirstlane(xhi.y);
    xb.q[6] = __builtin_amdgcn_readfirstlane(xhi.z);
    xb.q[7] = __builtin_amdgcn_readfirstlane(xhi.w);
    xb.scale = __uint_as_float(__builtin_amdgcn_readfirstlane(*reinterpret_cast<const uint32_t *>(&src.scale)));
    return xb;
#else
    return src;
#endif
}

__device__ __forceinline__ InklingQ8Act mega_load_q8_vec(const InklingQ8Act & src) {
    const uint4 xlo = *reinterpret_cast<const uint4 *>(&src.q[0]);
    const uint4 xhi = *reinterpret_cast<const uint4 *>(&src.q[4]);
    InklingQ8Act xb;
    xb.q[0] = xlo.x; xb.q[1] = xlo.y; xb.q[2] = xlo.z; xb.q[3] = xlo.w;
    xb.q[4] = xhi.x; xb.q[5] = xhi.y; xb.q[6] = xhi.z; xb.q[7] = xhi.w;
    xb.scale = src.scale;
    return xb;
}

__device__ __forceinline__ float mega_eval_iq4_q8(
        const uint4 & v, __half sc, const InklingQ8Act & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(mega_iq4_lookup_4(v.x & 0x0f0f0f0fu), xb.q[0], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((v.x >> 4) & 0x0f0f0f0fu), xb.q[4], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(v.y & 0x0f0f0f0fu), xb.q[1], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((v.y >> 4) & 0x0f0f0f0fu), xb.q[5], acc);
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    acc = inkling_sudot4(mega_iq4_lookup_4(v.z & 0x0f0f0f0fu), xb.q[2], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((v.z >> 4) & 0x0f0f0f0fu), xb.q[6], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4(v.w & 0x0f0f0f0fu), xb.q[3], acc);
    acc = inkling_sudot4(mega_iq4_lookup_4((v.w >> 4) & 0x0f0f0f0fu), xb.q[7], acc);
    return (__half2float(sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float mega_eval_q8_q8(
        const uint4 & v0, const uint4 & v1, __half sc, const InklingQ8Act & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(v0.x, xb.q[0], acc);
    acc = inkling_sudot4(v0.y, xb.q[1], acc);
    acc = inkling_sudot4(v0.z, xb.q[2], acc);
    acc = inkling_sudot4(v0.w, xb.q[3], acc);
    acc = inkling_sudot4(v1.x, xb.q[4], acc);
    acc = inkling_sudot4(v1.y, xb.q[5], acc);
    acc = inkling_sudot4(v1.z, xb.q[6], acc);
    acc = inkling_sudot4(v1.w, xb.q[7], acc);
    return (__half2float(sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float mega_situ(float gate, float up) {
    const float clamped_gate = 4.0f * tanhf(gate * 0.25f);
    const float clamped_up = 25.0f * tanhf(up * 0.04f);
    return (clamped_gate / (1.0f + exp2f(-gate * 1.4426950408889634f))) * clamped_up;
}

__device__ __forceinline__ float mega_fdot2_u4(uint4 a, uint4 b, float acc) {
    struct { Half2 h0, h1, h2, h3; } pa, pb;
    __builtin_memcpy(&pa, &a, 16);
    __builtin_memcpy(&pb, &b, 16);
#if defined(__HIP_DEVICE_COMPILE__)
    acc = __builtin_amdgcn_fdot2(pa.h0, pb.h0, acc, false);
    acc = __builtin_amdgcn_fdot2(pa.h1, pb.h1, acc, false);
    acc = __builtin_amdgcn_fdot2(pa.h2, pb.h2, acc, false);
    acc = __builtin_amdgcn_fdot2(pa.h3, pb.h3, acc, false);
#endif
    return acc;
}

__device__ __forceinline__ float mega_reduce72(const float * arr, int lane) {
    float p = arr[lane] + arr[32 + lane];
    if (lane < 8) p += arr[64 + lane];
    return wave_sum_dpp32(p);
}

__device__ __forceinline__ bool mega_bar(Scratch * s) {
    return inkling_grid_barrier(&s->mega_bar[0], &s->mega_bar[32], uint32_t(gridDim.x));
}

__device__ __forceinline__ int mega_stage_tid(int salt) {
    int t = int(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(t) : "s"(salt));
#else
    (void)salt;
#endif
    return t;
}

__device__ __forceinline__ int mega_stage_s(int val, int salt) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(val) : "s"(salt));
#else
    (void)salt;
#endif
    return val;
}

struct MegaShared {
    union {
        struct {
            uint2 k_cur[32];
            uint2 v_cur[32];
            Half2 qh0[3][32];
            Half2 qh1[3][32];
            float rval[3][32];
            float sum[3][2][dim];
            float max_s[3][2];
            float norm_s[3][2];
        } attn;
        struct {
            float partials[2][4][16];
        } qkv;
        struct {
            float partials[8][16];
        } o;
        struct {
            float inv[5];
            float w[3][5];
            float red[4][8];
            float out_inv[3];
        } dr;
        struct {
            float reduce[8];
            float mv[2][32];
        } ctrl;
        struct {
            float reduce[8];
            int experts[mega_routes];
            float coeffs[mega_routes];
            union {
                float gu[2][4][32];
                float dn[8][16];
            } p;
        } moe;
    };
};

__device__ __forceinline__ bool mega_embed(
        const MegaContext * ctx, MegaShared & smem, InputStep step, int salt) {
    Scratch * s = ctx->scratch;
    const int tid = mega_stage_tid(salt);
    const int bid = mega_stage_s(int(blockIdx.x), salt);
    if (bid == 0) {
        const Q8 * ew = static_cast<const Q8 *>(ctx->weights.embedding) + size_t(step.token()) * (width / 32);
        const float * gamma = ctx->weights.embedding_norm;
        const int wave_id = tid >> 5;
        const int lane = tid & 31;
        float sum = 0.0f;
        for (int i = tid; i < width; i += 256) {
            const Q8 & w = ew[i >> 5];
            const float x = __half2float(w.scale) * w.values[i & 31];
            sum = fmaf(x, x, sum);
            s->residual[0][i] = x;
        }
        sum = wave_sum_dpp32(sum);
        if (lane == 0) smem.ctrl.reduce[wave_id] = sum;
        __syncthreads();
        const float tot = ((smem.ctrl.reduce[0] + smem.ctrl.reduce[1]) + (smem.ctrl.reduce[2] + smem.ctrl.reduce[3]))
                        + ((smem.ctrl.reduce[4] + smem.ctrl.reduce[5]) + (smem.ctrl.reduce[6] + smem.ctrl.reduce[7]));
        const float inv = rsqrtf(tot / width + epsilon);
        for (int i = tid; i < width; i += 256) {
            s->residual[0][i] = s->residual[0][i] * inv * gamma[i];
        }
    }
    return mega_bar(s);
}

__device__ __forceinline__ void mega_compute_row_weights(
        Scratch * s, int q, int row_count, int lane,
        float inv0, float inv1, float inv2, float inv3, float inv4,
        float & w0, float & w1, float & w2, float & w3, float & w4) {
    const float s0 = mega_reduce72(s->dr_dot[q][0], lane) * inv0 / 48.0f;
    const float s1 = row_count > 1 ? mega_reduce72(s->dr_dot[q][1], lane) * inv1 / 48.0f : -INFINITY;
    const float s2 = row_count > 2 ? mega_reduce72(s->dr_dot[q][2], lane) * inv2 / 48.0f : -INFINITY;
    const float s3 = row_count > 3 ? mega_reduce72(s->dr_dot[q][3], lane) * inv3 / 48.0f : -INFINITY;
    const float s4 = row_count > 4 ? mega_reduce72(s->dr_dot[q][4], lane) * inv4 / 48.0f : -INFINITY;
    const float top = fmaxf(s0, fmaxf(fmaxf(s1, s2), fmaxf(s3, s4)));
    const float e0 = expf(s0 - top);
    const float e1 = row_count > 1 ? expf(s1 - top) : 0.0f;
    const float e2 = row_count > 2 ? expf(s2 - top) : 0.0f;
    const float e3 = row_count > 3 ? expf(s3 - top) : 0.0f;
    const float e4 = row_count > 4 ? expf(s4 - top) : 0.0f;
    const float inv_tot = 1.0f / (e0 + e1 + e2 + e3 + e4);
    w0 = e0 * inv0 * inv_tot;
    w1 = e1 * inv1 * inv_tot;
    w2 = e2 * inv2 * inv_tot;
    w3 = e3 * inv3 * inv_tot;
    w4 = e4 * inv4 * inv_tot;
}

template<bool MultiQuery>
__device__ __forceinline__ bool mega_depth_read(
        const MegaContext * ctx, MegaShared & smem, int retained, const float * cur,
        const float * query, const float * gamma, int out_streams,
        float * out_f32, _Float16 * out_f16, InklingQ8Act * out_q8,
        int salt) {
    Scratch * s = ctx->scratch;
    const int tid = mega_stage_tid(salt);
    const int bid = mega_stage_s(int(blockIdx.x), salt);
    if (bid == 0) {
        const int wave_id = tid >> 5;
        const int lane = tid & 31;
        const bool direct_pass2_out = (!gamma && !out_q8);
        const int row_count = retained + 1;
        const float * p0 = (retained >= 1) ? s->blocks[retained - 1] : cur;
        const float * p1 = (retained >= 2) ? s->blocks[retained - 2] : (retained == 1 ? cur : p0);
        const float * p2 = (retained >= 3) ? s->blocks[retained - 3] : (retained == 2 ? cur : p0);
        const float * p3 = (retained >= 4) ? s->blocks[retained - 4] : (retained == 3 ? cur : p0);
        const float * p4 = (retained == 4) ? cur : p0;

        if (!query) {
            float sq = 0.0f;
            for (int kb = wave_id; kb < (width / 32); kb += 8) {
                const int idx = kb * 32 + lane;
                const float v = p0[idx];
                sq = fmaf(v, v, sq);
                if (direct_pass2_out) {
                    const _Float16 hv = static_cast<_Float16>(v);
                    for (int si = 0; si < out_streams; ++si) {
                        if (out_f32) out_f32[size_t(si) * width + idx] = v;
                        if (out_f16) out_f16[size_t(si) * width + idx] = hv;
                    }
                }
            }
            sq = wave_sum_dpp32(sq);
            if (lane == 0) smem.dr.red[0][wave_id] = sq;
            __syncthreads();
            const float blk_sq = ((smem.dr.red[0][0] + smem.dr.red[0][1]) + (smem.dr.red[0][2] + smem.dr.red[0][3]))
                               + ((smem.dr.red[0][4] + smem.dr.red[0][5]) + (smem.dr.red[0][6] + smem.dr.red[0][7]));
            const float inv = rsqrtf(blk_sq / width + epsilon);
            if (direct_pass2_out) {
                if (tid == 0) {
                    s->rms[0] = inv;
                    if (!MultiQuery && out_streams == 3) {
                        s->rms[1] = inv;
                        s->rms[2] = inv;
                    }
                }
            } else {
                for (int kb = wave_id; kb < (width / 32); kb += 8) {
                    const int idx = kb * 32 + lane;
                    const float v = p0[idx];
                    for (int si = 0; si < out_streams; ++si) {
                        const float * g = gamma ? (gamma + (MultiQuery ? si * width : 0)) : nullptr;
                        const float val = g ? (v * inv * g[idx]) : v;
                        if (out_f32) out_f32[size_t(si) * width + idx] = val;
                        if (out_f16) out_f16[size_t(si) * width + idx] = static_cast<_Float16>(val);
                        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(si) * (width / 32) + kb], lane);
                    }
                }
            }
        } else {
            for (int r = 0; r < row_count; ++r) {
                const float * px = r == 0 ? p0 : (r == 1 ? p1 : (r == 2 ? p2 : (r == 3 ? p3 : p4)));
                float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                for (int kb = wave_id; kb < (width / 32); kb += 8) {
                    const int idx = kb * 32 + lane;
                    const float v = px[idx];
                    sq = fmaf(v, v, sq);
                    d0 = fmaf(v, query[idx], d0);
                    if constexpr (MultiQuery) {
                        d1 = fmaf(v, query[width + idx], d1);
                        d2 = fmaf(v, query[2 * width + idx], d2);
                    }
                }
                sq = wave_sum_dpp32(sq);
                d0 = wave_sum_dpp32(d0);
                if constexpr (MultiQuery) {
                    d1 = wave_sum_dpp32(d1);
                    d2 = wave_sum_dpp32(d2);
                }
                if (lane == 0) {
                    smem.dr.red[0][wave_id] = sq;
                    smem.dr.red[1][wave_id] = d0;
                    if constexpr (MultiQuery) {
                        smem.dr.red[2][wave_id] = d1;
                        smem.dr.red[3][wave_id] = d2;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    const float tsq = ((smem.dr.red[0][0] + smem.dr.red[0][1]) + (smem.dr.red[0][2] + smem.dr.red[0][3]))
                                    + ((smem.dr.red[0][4] + smem.dr.red[0][5]) + (smem.dr.red[0][6] + smem.dr.red[0][7]));
                    const float td0 = ((smem.dr.red[1][0] + smem.dr.red[1][1]) + (smem.dr.red[1][2] + smem.dr.red[1][3]))
                                    + ((smem.dr.red[1][4] + smem.dr.red[1][5]) + (smem.dr.red[1][6] + smem.dr.red[1][7]));
                    const float inv_r = rsqrtf(tsq / width + epsilon);
                    smem.dr.inv[r] = inv_r;
                    smem.dr.w[0][r] = td0 * inv_r / 48.0f;
                    if constexpr (MultiQuery) {
                        const float td1 = ((smem.dr.red[2][0] + smem.dr.red[2][1]) + (smem.dr.red[2][2] + smem.dr.red[2][3]))
                                        + ((smem.dr.red[2][4] + smem.dr.red[2][5]) + (smem.dr.red[2][6] + smem.dr.red[2][7]));
                        const float td2 = ((smem.dr.red[3][0] + smem.dr.red[3][1]) + (smem.dr.red[3][2] + smem.dr.red[3][3]))
                                        + ((smem.dr.red[3][4] + smem.dr.red[3][5]) + (smem.dr.red[3][6] + smem.dr.red[3][7]));
                        smem.dr.w[1][r] = td1 * inv_r / 48.0f;
                        smem.dr.w[2][r] = td2 * inv_r / 48.0f;
                    }
                }
                __syncthreads();
            }
            if (tid < (MultiQuery ? 3 : 1)) {
                const int q = tid;
                float top = -INFINITY;
                for (int r = 0; r < row_count; ++r) top = fmaxf(top, smem.dr.w[q][r]);
                float tot = 0.0f;
                for (int r = 0; r < row_count; ++r) {
                    const float e = expf(smem.dr.w[q][r] - top);
                    smem.dr.w[q][r] = e;
                    tot += e;
                }
                const float inv_tot = 1.0f / tot;
                for (int r = 0; r < row_count; ++r) {
                    smem.dr.w[q][r] *= smem.dr.inv[r] * inv_tot;
                }
            }
            __syncthreads();

            const float w00 = smem.dr.w[0][0], w01 = smem.dr.w[0][1], w02 = smem.dr.w[0][2], w03 = smem.dr.w[0][3], w04 = smem.dr.w[0][4];
            float w10 = 0.0f, w11 = 0.0f, w12 = 0.0f, w13 = 0.0f, w14 = 0.0f;
            float w20 = 0.0f, w21 = 0.0f, w22 = 0.0f, w23 = 0.0f, w24 = 0.0f;
            if constexpr (MultiQuery) {
                w10 = smem.dr.w[1][0]; w11 = smem.dr.w[1][1]; w12 = smem.dr.w[1][2]; w13 = smem.dr.w[1][3]; w14 = smem.dr.w[1][4];
                w20 = smem.dr.w[2][0]; w21 = smem.dr.w[2][1]; w22 = smem.dr.w[2][2]; w23 = smem.dr.w[2][3]; w24 = smem.dr.w[2][4];
            }

            float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
            for (int kb = wave_id; kb < (width / 32); kb += 8) {
                const int idx = kb * 32 + lane;
                const float x0 = p0[idx];
                float a0 = w00 * x0;
                float a1 = MultiQuery ? (w10 * x0) : 0.0f;
                float a2 = MultiQuery ? (w20 * x0) : 0.0f;
                if (row_count > 1) { const float xr = p1[idx]; a0 = fmaf(w01, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w11, xr, a1); a2 = fmaf(w21, xr, a2); } }
                if (row_count > 2) { const float xr = p2[idx]; a0 = fmaf(w02, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w12, xr, a1); a2 = fmaf(w22, xr, a2); } }
                if (row_count > 3) { const float xr = p3[idx]; a0 = fmaf(w03, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w13, xr, a1); a2 = fmaf(w23, xr, a2); } }
                if (row_count > 4) { const float xr = p4[idx]; a0 = fmaf(w04, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w14, xr, a1); a2 = fmaf(w24, xr, a2); } }
                sq0 = fmaf(a0, a0, sq0);
                if constexpr (MultiQuery) { sq1 = fmaf(a1, a1, sq1); sq2 = fmaf(a2, a2, sq2); }
                if (direct_pass2_out) {
                    if constexpr (MultiQuery) {
                        if (out_f32) {
                            out_f32[idx] = a0;
                            if (out_streams > 1) out_f32[width + idx] = a1;
                            if (out_streams > 2) out_f32[2 * width + idx] = a2;
                        }
                        if (out_f16) {
                            out_f16[idx] = static_cast<_Float16>(a0);
                            if (out_streams > 1) out_f16[width + idx] = static_cast<_Float16>(a1);
                            if (out_streams > 2) out_f16[2 * width + idx] = static_cast<_Float16>(a2);
                        }
                    } else {
                        const _Float16 h0 = static_cast<_Float16>(a0);
                        for (int si = 0; si < out_streams; ++si) {
                            if (out_f32) out_f32[size_t(si) * width + idx] = a0;
                            if (out_f16) out_f16[size_t(si) * width + idx] = h0;
                        }
                    }
                }
            }
            sq0 = wave_sum_dpp32(sq0);
            if constexpr (MultiQuery) { sq1 = wave_sum_dpp32(sq1); sq2 = wave_sum_dpp32(sq2); }
            if (lane == 0) {
                smem.dr.red[0][wave_id] = sq0;
                if constexpr (MultiQuery) { smem.dr.red[1][wave_id] = sq1; smem.dr.red[2][wave_id] = sq2; }
            }
            __syncthreads();
            if (tid < (MultiQuery ? 3 : 1)) {
                const int q = tid;
                const float tsq = ((smem.dr.red[q][0] + smem.dr.red[q][1]) + (smem.dr.red[q][2] + smem.dr.red[q][3]))
                                + ((smem.dr.red[q][4] + smem.dr.red[q][5]) + (smem.dr.red[q][6] + smem.dr.red[q][7]));
                const float oinv = rsqrtf(tsq / width + epsilon);
                smem.dr.out_inv[q] = oinv;
                if (direct_pass2_out) {
                    s->rms[q] = oinv;
                    if (!MultiQuery && out_streams == 3) {
                        s->rms[1] = oinv;
                        s->rms[2] = oinv;
                    }
                }
            }
            if (!direct_pass2_out) {
                __syncthreads();
                const float o0 = smem.dr.out_inv[0];
                const float o1 = MultiQuery ? smem.dr.out_inv[1] : o0;
                const float o2 = MultiQuery ? smem.dr.out_inv[2] : o0;
                for (int kb = wave_id; kb < (width / 32); kb += 8) {
                    const int idx = kb * 32 + lane;
                    const float x0 = p0[idx];
                    float a0 = w00 * x0;
                    float a1 = MultiQuery ? (w10 * x0) : 0.0f;
                    float a2 = MultiQuery ? (w20 * x0) : 0.0f;
                    if (row_count > 1) { const float xr = p1[idx]; a0 = fmaf(w01, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w11, xr, a1); a2 = fmaf(w21, xr, a2); } }
                    if (row_count > 2) { const float xr = p2[idx]; a0 = fmaf(w02, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w12, xr, a1); a2 = fmaf(w22, xr, a2); } }
                    if (row_count > 3) { const float xr = p3[idx]; a0 = fmaf(w03, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w13, xr, a1); a2 = fmaf(w23, xr, a2); } }
                    if (row_count > 4) { const float xr = p4[idx]; a0 = fmaf(w04, xr, a0); if constexpr (MultiQuery) { a1 = fmaf(w14, xr, a1); a2 = fmaf(w24, xr, a2); } }
                    for (int si = 0; si < out_streams; ++si) {
                        const float raw = (MultiQuery && si == 1) ? a1 : ((MultiQuery && si == 2) ? a2 : a0);
                        const float oinv = (MultiQuery && si == 1) ? o1 : ((MultiQuery && si == 2) ? o2 : o0);
                        const float * g = gamma ? (gamma + (MultiQuery ? si * width : 0)) : nullptr;
                        const float val = g ? (raw * oinv * g[idx]) : raw;
                        if (out_f32) out_f32[size_t(si) * width + idx] = val;
                        if (out_f16) out_f16[size_t(si) * width + idx] = static_cast<_Float16>(val);
                        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(si) * (width / 32) + kb], lane);
                    }
                }
            }
        }
    }
    return mega_bar(s);
}

template<int Stage>
__device__ __forceinline__ bool mega_loop_controls(
        const MegaContext * ctx, MegaShared & smem, int ip, int salt) {
    Scratch * s = ctx->scratch;
    const int tid = mega_stage_tid(salt);
    const int bid = mega_stage_s(int(blockIdx.x), salt);
    const int ip_s = mega_stage_s(ip, salt);
    const int core = ip_s - 6;
    const auto & w = ctx->weights.layers[ip_s];
    const _Float16 * down_f16 = reinterpret_cast<const _Float16 *>(ctx->weights.ctrl_down)
        + size_t(core) * 4 * mega_rank * 2 * width;
    const _Float16 * gain_f16 = reinterpret_cast<const _Float16 *>(w.ctrl_gain);
    const _Float16 * forget_f16 = reinterpret_cast<const _Float16 *>(w.ctrl_forget);
    const float * norm = w.ctrl_norm;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    if constexpr (Stage == 0) {
        // Phase 1: project_inputs (192 rows across 2x128T half-blocks)
        const int gdim = int(gridDim.x);
        const int half = tid >> 7;
        const int tid128 = tid & 127;
        const int lw = (tid >> 5) & 3;
        const int job = half * gdim + bid;
        int ch_out = 0, row_out = 0;
        if (job < 192) {
            const int ch = job >> 6;
            const int row = job & 63;
            ch_out = ch;
            row_out = row;
            const uint4 * w8 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(ch) * mega_rank + row) * 2 * width);
            const uint4 * x8 = reinterpret_cast<const uint4 *>(s->input_f16[ch]);
            float dot = mega_fdot2_u4(w8[tid128], x8[tid128], 0.0f);
            dot = mega_fdot2_u4(w8[tid128 + 128], x8[tid128 + 128], dot);
            if (tid128 < 32) dot = mega_fdot2_u4(w8[tid128 + 256], x8[tid128 + 256], dot);
            dot = wave_sum_dpp32(dot);
            if (lane == 0) smem.ctrl.reduce[half * 4 + lw] = dot;
        }
        __syncthreads();
        if (tid128 == 0 && job < 192) {
            const float total = (smem.ctrl.reduce[half * 4 + 0] + smem.ctrl.reduce[half * 4 + 1])
                              + (smem.ctrl.reduce[half * 4 + 2] + smem.ctrl.reduce[half * 4 + 3]);
            const float val = fmaf(s->rms[ch_out], total, s->msg_partial[core][ch_out][row_out]);
            s->rank_state_f16[ch_out][row_out] = static_cast<_Float16>(val);
        }
        if (!mega_bar(s)) return false;

        // Phase 2: merge (216 tiles across gdim blocks, 2 iters/block for gdim >= 108)
        const int row_in_blk = tid >> 3;
        const int sub = tid & 7;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int tile = bid + it * gdim;
            int ch = 0, kb = 0;
            if (tile < 216) {
                ch = tile >= 144 ? 2 : (tile >= 72 ? 1 : 0);
                kb = tile - ch * 72;
                const int row = kb * 32 + row_in_blk;
                const uint4 z = reinterpret_cast<const uint4 *>(s->rank_state_f16[ch])[sub];
                const uint4 g = reinterpret_cast<const uint4 *>(gain_f16 + (size_t(ch) * width + row) * mega_rank)[sub];
                const uint4 f = reinterpret_cast<const uint4 *>(forget_f16 + (size_t(ch) * width + row) * mega_rank)[sub];
                float gv = mega_fdot2_u4(g, z, 0.0f);
                float fv = mega_fdot2_u4(f, z, 0.0f);
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1) {
                    gv += __shfl_xor(gv, d, 32);
                    fv += __shfl_xor(fv, d, 32);
                }
                float sq = 0.0f;
                if (sub == 0) {
                    const float x = s->input[ch][row];
                    const float m = float(s->msg_f16[core][ch][row]);
                    const float mv = fmaf(tanhf(gv), m, fmaf(-tanhf(fv), x, x));
                    smem.ctrl.mv[it][row_in_blk] = mv;
                    sq = mv * mv;
                }
                sq = wave_sum_dpp32(sq);
                if (lane == 0) smem.ctrl.reduce[wave_id] = sq;
            }
            __syncthreads();
            if (tile < 216 && tid == 0) {
                const float blk_sq = ((smem.ctrl.reduce[0] + smem.ctrl.reduce[1]) + (smem.ctrl.reduce[2] + smem.ctrl.reduce[3]))
                                   + ((smem.ctrl.reduce[4] + smem.ctrl.reduce[5]) + (smem.ctrl.reduce[6] + smem.ctrl.reduce[7]));
                s->ctrl_sq[ch][kb] = blk_sq;
            }
            if (it == 0) __syncthreads();
        }
        if (!mega_bar(s)) return false;

        // Phase 3: parallel norm + Q8 directly from LDS smem.ctrl.mv
        if (wave_id < 2) {
            const int it = wave_id;
            const int tile = bid + it * gdim;
            if (tile < 216) {
                const int ch = tile >= 144 ? 2 : (tile >= 72 ? 1 : 0);
                const int kb = tile - ch * 72;
                const float inv = rsqrtf(mega_reduce72(s->ctrl_sq[ch], lane) / width + epsilon);
                const int idx = kb * 32 + lane;
                const float val = smem.ctrl.mv[it][lane] * inv * norm[size_t(ch) * width + idx];
                inkling_quantize_wave_q8(val, s->input_q8[ch][kb], lane);
            }
        }
        if (!mega_bar(s)) return false;
    } else {
        // Stage == 1: channel 3 only
        if (bid < 64) {
            const int row = bid;
            const uint4 * w8 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(3) * mega_rank + row) * 2 * width);
            const uint4 * x8 = reinterpret_cast<const uint4 *>(s->input_f16[3]);
            float dot = mega_fdot2_u4(w8[tid], x8[tid], 0.0f);
            if (tid < 32) dot = mega_fdot2_u4(w8[tid + 256], x8[tid + 256], dot);
            dot = wave_sum_dpp32(dot);
            if (lane == 0) smem.ctrl.reduce[wave_id] = dot;
            __syncthreads();
            if (tid == 0) {
                const float total = ((smem.ctrl.reduce[0] + smem.ctrl.reduce[1]) + (smem.ctrl.reduce[2] + smem.ctrl.reduce[3]))
                                  + ((smem.ctrl.reduce[4] + smem.ctrl.reduce[5]) + (smem.ctrl.reduce[6] + smem.ctrl.reduce[7]));
                const float val = fmaf(s->rms[0], total, s->msg_partial[core][3][row]);
                s->rank_state_f16[3][row] = static_cast<_Float16>(val);
            }
        }
        if (!mega_bar(s)) return false;

        if (bid < 72) {
            const int kb = bid;
            const int row_in_blk = tid >> 3;
            const int sub = tid & 7;
            const int row = kb * 32 + row_in_blk;
            const uint4 z = reinterpret_cast<const uint4 *>(s->rank_state_f16[3])[sub];
            const uint4 g = reinterpret_cast<const uint4 *>(gain_f16 + (size_t(3) * width + row) * mega_rank)[sub];
            const uint4 f = reinterpret_cast<const uint4 *>(forget_f16 + (size_t(3) * width + row) * mega_rank)[sub];
            float gv = mega_fdot2_u4(g, z, 0.0f);
            float fv = mega_fdot2_u4(f, z, 0.0f);
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                gv += __shfl_xor(gv, d, 32);
                fv += __shfl_xor(fv, d, 32);
            }
            float sq = 0.0f;
            if (sub == 0) {
                const float x = s->input[3][row];
                const float m = float(s->msg_f16[core][3][row]);
                const float mv = fmaf(tanhf(gv), m, fmaf(-tanhf(fv), x, x));
                smem.ctrl.mv[0][row_in_blk] = mv;
                sq = mv * mv;
            }
            sq = wave_sum_dpp32(sq);
            if (lane == 0) smem.ctrl.reduce[wave_id] = sq;
            __syncthreads();
            if (tid == 0) {
                const float blk_sq = ((smem.ctrl.reduce[0] + smem.ctrl.reduce[1]) + (smem.ctrl.reduce[2] + smem.ctrl.reduce[3]))
                                   + ((smem.ctrl.reduce[4] + smem.ctrl.reduce[5]) + (smem.ctrl.reduce[6] + smem.ctrl.reduce[7]));
                s->ctrl_sq[3][kb] = blk_sq;
            }
        }
        if (!mega_bar(s)) return false;

        if (bid < 72 && wave_id == 0) {
            const int kb = bid;
            const float inv = rsqrtf(mega_reduce72(s->ctrl_sq[3], lane) / width + epsilon);
            const int idx = kb * 32 + lane;
            const float val = smem.ctrl.mv[0][lane] * inv * norm[size_t(3) * width + idx];
            s->input_f16[3][idx] = static_cast<_Float16>(val);
            inkling_quantize_wave_q8(val, s->input_q8[3][kb], lane);
        }
        if (!mega_bar(s)) return false;
    }
    return true;
}

template<bool Looped>
__device__ __forceinline__ bool mega_qkv(
        const MegaContext * ctx, MegaShared & smem, int ip, bool local, int salt) {
    Scratch * s = ctx->scratch;
    const int tid = mega_stage_tid(salt);
    const int bid = mega_stage_s(int(blockIdx.x), salt);
    const int gdim = mega_stage_s(int(gridDim.x), salt);
    const int ip_s = mega_stage_s(ip, salt);
    const auto & w = ctx->weights.layers[ip_s];
    const int total_tiles = local ? 538 : 542;
#if defined(__HIP_DEVICE_COMPILE__)
    const int half = __builtin_amdgcn_readfirstlane(tid >> 7);
#else
    const int half = tid >> 7;
#endif
    const int lw = (tid >> 5) & 3;
    const int lane = tid & 31;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(lw);
#else
    const int ks = lw;
#endif
    const int r = lane >> 1;
    const int hq = lane & 1;
    const int kv_idx = (local && !Looped) ? 0 : 1;
    const int v_idx = (local && !Looped) ? 0 : 2;
    constexpr int blocks = width / 32;

    for (int base = bid * 2; base < total_tiles; base += gdim * 2) {
        const int m_tile = base + half;
        const Q8Tile16 * w_ptr = nullptr;
        const InklingQ8Act * x_ptr = nullptr;
        float * y_ptr = nullptr;
        int rows = 0, lt = 0;
        if (m_tile < total_tiles) {
            if (m_tile < 192) {
                w_ptr = static_cast<const Q8Tile16 *>(w.q);
                x_ptr = s->input_q8[0];
                y_ptr = s->q;
                rows = q_width;
                lt = m_tile;
            } else if (m_tile < 256) {
                w_ptr = static_cast<const Q8Tile16 *>(w.k);
                x_ptr = s->input_q8[kv_idx];
                y_ptr = s->k;
                rows = kv_width;
                lt = m_tile - 192;
            } else if (m_tile < 320) {
                w_ptr = static_cast<const Q8Tile16 *>(w.v);
                x_ptr = s->input_q8[v_idx];
                y_ptr = s->v;
                rows = kv_width;
                lt = m_tile - 256;
            } else if (m_tile < 344) {
                w_ptr = static_cast<const Q8Tile16 *>(w.rel);
                x_ptr = s->input_q8[0];
                y_ptr = s->r;
                rows = q_heads * rel_width;
                lt = m_tile - 320;
            } else if (m_tile < 346) {
                w_ptr = static_cast<const Q8Tile16 *>(w.sink);
                x_ptr = s->input_q8[0];
                y_ptr = s->sink;
                rows = q_heads;
                lt = m_tile - 344;
            } else if (m_tile < 538) {
                w_ptr = static_cast<const Q8Tile16 *>(w.gate);
                x_ptr = s->input_q8[0];
                y_ptr = s->gate;
                rows = q_width;
                lt = m_tile - 346;
            } else if (m_tile < 540) {
                w_ptr = static_cast<const Q8Tile16 *>(w.k_dyn);
                x_ptr = s->input_q8[kv_idx];
                y_ptr = s->k_taps;
                rows = kv_heads * 4;
                lt = m_tile - 538;
            } else {
                w_ptr = static_cast<const Q8Tile16 *>(w.v_dyn);
                x_ptr = s->input_q8[v_idx];
                y_ptr = s->v_taps;
                rows = kv_heads * 4;
                lt = m_tile - 540;
            }
            float sum = dot_q8_tile16_range_pipelined<4>(w_ptr + size_t(lt) * blocks, x_ptr, blocks, ks, lane, r, hq);
            sum += __shfl_xor(sum, 1, 32);
            if (hq == 0) smem.qkv.partials[half][ks][r] = sum;
        }
        __syncthreads();
        if (m_tile < total_tiles && lw == 0 && hq == 0) {
            const int row = (lt << 4) + r;
            if (row < rows) {
                y_ptr[row] = (smem.qkv.partials[half][0][r] + smem.qkv.partials[half][1][r])
                           + (smem.qkv.partials[half][2][r] + smem.qkv.partials[half][3][r]);
            }
        }
        if (base + gdim * 2 < total_tiles) __syncthreads();
    }
    return mega_bar(s);
}

__device__ __forceinline__ bool mega_attend(
        const MegaContext * ctx, MegaShared & smem, int ip, int il,
        InputStep step, int chunks, int chunk_size, bool local, UndoVisit * undo, int salt) {
    const int position = step.position();
    const int count = local ? min(position + 1, window) : position + 1;
    const int first = local ? max(0, position - window + 1) : 0;

    if (chunks <= 1) {
        {
            Scratch * s = ctx->scratch;
            const int tid = mega_stage_tid(salt * 16 + 2);
            const int bid = int(blockIdx.x);
            if (bid < kv_heads) {
                const auto & w = ctx->weights.layers[ip];
                const Slot & slot = ctx->slots.row[il];
                const int wave_id = tid >> 5;
                const int lane = tid & 31;
                if (wave_id == 0) {
                    const float * k_dyn = local ? nullptr : s->k_taps;
                    const float * v_dyn = local ? nullptr : s->v_taps;
                    prepare_kv_head_wave_lowreg(s->k, s->v, w.k_conv, w.v_conv, k_dyn, v_dyn, slot,
                        position, bid, lane, undo, smem.attn.k_cur, smem.attn.v_cur);
                } else if (wave_id <= 3) {
                    const int qg = wave_id - 1;
                    Half2 qh0_w, qh1_w;
                    float rv_w = 0.0f;
                    prepare_q_rel_wave(s->q, s->r, w.q_clip, w.rel_clip, bid * 3 + qg,
                        position, local, lane, qh0_w, qh1_w, rv_w);
                    smem.attn.qh0[qg][lane] = qh0_w;
                    smem.attn.qh1[qg][lane] = qh1_w;
                    smem.attn.rval[qg][lane] = rv_w;
                }
            }
        }
        __syncthreads();

        {
            Scratch * s = ctx->scratch;
            const int tid = mega_stage_tid(salt * 16 + 3);
            const int bid = int(blockIdx.x);
            if (bid < kv_heads && tid < 192) {
                const auto & w = ctx->weights.layers[ip];
                const Slot & slot = ctx->slots.row[il];
                const int wave_id = tid >> 5;
                const int lane = tid & 31;
                const int stripe = wave_id < 3 ? 0 : 1;
                const int g = wave_id < 3 ? wave_id : wave_id - 3;
                const Half2 qh0 = smem.attn.qh0[g][lane];
                const Half2 qh1 = smem.attn.qh1[g][lane];
                const float r_val = smem.attn.rval[g][lane];
                const float sink_val = s->sink[bid * 3 + g];
                float sums[4]{};
                float max_score = -INFINITY;
                float norm = 0.0f;
                attend_stripe_1head_f16<true>(qh0, qh1, r_val, w.rel_bias, sink_val, slot, position, bid,
                    lane, first + stripe, position + 1, smem.attn.k_cur, smem.attn.v_cur, sums, max_score, norm);
                smem.attn.sum[g][stripe][lane * 4 + 0] = sums[0];
                smem.attn.sum[g][stripe][lane * 4 + 1] = sums[1];
                smem.attn.sum[g][stripe][lane * 4 + 2] = sums[2];
                smem.attn.sum[g][stripe][lane * 4 + 3] = sums[3];
                if (lane == 0) {
                    smem.attn.max_s[g][stripe] = max_score;
                    smem.attn.norm_s[g][stripe] = norm;
                }
            }
        }
        __syncthreads();

        {
            Scratch * s = ctx->scratch;
            const int tid = mega_stage_tid(salt * 16 + 4);
            const int bid = int(blockIdx.x);
            if (bid < kv_heads && tid < 192) {
                const int wave_id = tid >> 5;
                const int lane = tid & 31;
                const int out_g = wave_id >> 1;
                const int half = wave_id & 1;
                const int head = bid * 3 + out_g;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int col = (half * 2 + sub) * 32 + lane;
                    float total = 1.0f;
                    float maximum = 0.0f;
                    float value = 0.0f;
                    #pragma unroll
                    for (int st = 0; st < 2; ++st) {
                        const float sm = smem.attn.max_s[out_g][st];
                        if (sm > -INFINITY) {
                            const float top = fmaxf(maximum, sm);
                            const float old_w = expf(maximum - top);
                            const float wv = expf(sm - top);
                            value = fmaf(value, old_w, smem.attn.sum[out_g][st][col] * wv);
                            total = fmaf(total, old_w, smem.attn.norm_s[out_g][st] * wv);
                            maximum = top;
                        }
                    }
                    const int offset = head * dim + col;
                    const float out_v = value / (total * (1.0f + expf(-s->gate[offset])));
                    inkling_quantize_wave_q8(out_v, s->attn_q8[head * 4 + half * 2 + sub], lane);
                }
            }
        }
        return mega_bar(ctx->scratch);
    }

    const int active_chunks = (count + chunk_size - 1) / chunk_size;
    const int total_jobs = kv_heads * active_chunks;
    const int gdim = int(gridDim.x);

    for (int job = int(blockIdx.x); job < total_jobs; job += gdim) {
        const int kv_head = job & 7;
        const int chunk = job >> 3;
        const bool is_cur_chunk = (chunk == active_chunks - 1);

        {
            Scratch * s = ctx->scratch;
            const int tid = mega_stage_tid(salt * 16 + 7);
            const auto & w = ctx->weights.layers[ip];
            const Slot & slot = ctx->slots.row[il];
            const int wave_id = tid >> 5;
            const int lane = tid & 31;
            if (is_cur_chunk) {
                if (wave_id == 0) {
                    const float * k_dyn = local ? nullptr : s->k_taps;
                    const float * v_dyn = local ? nullptr : s->v_taps;
                    prepare_kv_head_wave_lowreg(s->k, s->v, w.k_conv, w.v_conv, k_dyn, v_dyn, slot,
                        position, kv_head, lane, undo, smem.attn.k_cur, smem.attn.v_cur);
                } else if (wave_id <= 3) {
                    const int qg = wave_id - 1;
                    Half2 qh0_w, qh1_w;
                    float rv_w = 0.0f;
                    prepare_q_rel_wave(s->q, s->r, w.q_clip, w.rel_clip, kv_head * 3 + qg,
                        position, local, lane, qh0_w, qh1_w, rv_w);
                    smem.attn.qh0[qg][lane] = qh0_w;
                    smem.attn.qh1[qg][lane] = qh1_w;
                    smem.attn.rval[qg][lane] = rv_w;
                }
            } else if (wave_id < 3) {
                Half2 qh0_w, qh1_w;
                float rv_w = 0.0f;
                prepare_q_rel_wave(s->q, s->r, w.q_clip, w.rel_clip, kv_head * 3 + wave_id,
                    position, local, lane, qh0_w, qh1_w, rv_w);
                smem.attn.qh0[wave_id][lane] = qh0_w;
                smem.attn.qh1[wave_id][lane] = qh1_w;
                smem.attn.rval[wave_id][lane] = rv_w;
            }
        }
        __syncthreads();

        {
            Scratch * s = ctx->scratch;
            const int tid = mega_stage_tid(salt * 16 + 8);
            if (tid < 192) {
                const auto & w = ctx->weights.layers[ip];
                const Slot & slot = ctx->slots.row[il];
                const int start = first + chunk * chunk_size;
                const int end = min(position + 1, start + chunk_size);
                const int wave_id = tid >> 5;
                const int lane = tid & 31;
                const int stripe = wave_id < 3 ? 0 : 1;
                const int g = wave_id < 3 ? wave_id : wave_id - 3;
                const Half2 qh0 = smem.attn.qh0[g][lane];
                const Half2 qh1 = smem.attn.qh1[g][lane];
                const float r_val = smem.attn.rval[g][lane];
                const float sink_val = s->sink[kv_head * 3 + g];
                float sums[4]{};
                float max_score = -INFINITY;
                float norm = 0.0f;
                if (is_cur_chunk) {
                    attend_stripe_1head_f16<true>(qh0, qh1, r_val, w.rel_bias, sink_val, slot, position, kv_head,
                        lane, start + stripe, end, smem.attn.k_cur, smem.attn.v_cur, sums, max_score, norm);
                } else {
                    attend_stripe_1head_f16<false>(qh0, qh1, r_val, w.rel_bias, sink_val, slot, position, kv_head,
                        lane, start + stripe, end, smem.attn.k_cur, smem.attn.v_cur, sums, max_score, norm);
                }
                smem.attn.sum[g][stripe][lane * 4 + 0] = sums[0];
                smem.attn.sum[g][stripe][lane * 4 + 1] = sums[1];
                smem.attn.sum[g][stripe][lane * 4 + 2] = sums[2];
                smem.attn.sum[g][stripe][lane * 4 + 3] = sums[3];
                if (lane == 0) {
                    smem.attn.max_s[g][stripe] = max_score;
                    smem.attn.norm_s[g][stripe] = norm;
                }
            }
        }
        __syncthreads();

        {
            const int tid = mega_stage_tid(salt * 16 + 9);
            if (tid < 192) {
                const int wave_id = tid >> 5;
                const int lane = tid & 31;
                const int out_g = wave_id >> 1;
                const int half = wave_id & 1;
                const int head = kv_head * 3 + out_g;
                float * dst = ctx->partial + (size_t(chunk) * q_heads + head) * partial_width;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int col = (half * 2 + sub) * 32 + lane;
                    float maximum = -INFINITY;
                    float total = 0.0f;
                    float value = 0.0f;
                    #pragma unroll
                    for (int st = 0; st < 2; ++st) {
                        const float sm = smem.attn.max_s[out_g][st];
                        if (sm > -INFINITY) {
                            const float top = fmaxf(maximum, sm);
                            const float old_w = maximum == -INFINITY ? 0.0f : expf(maximum - top);
                            const float wv = expf(sm - top);
                            value = fmaf(value, old_w, smem.attn.sum[out_g][st][col] * wv);
                            total = fmaf(total, old_w, smem.attn.norm_s[out_g][st] * wv);
                            maximum = top;
                        }
                    }
                    dst[col] = value;
                    if (half == 0 && sub == 0 && lane == 0) {
                        dst[dim] = maximum;
                        dst[dim + 1] = total;
                    }
                }
            }
        }
        if (job + gdim < total_jobs) __syncthreads();
    }
    if (!mega_bar(ctx->scratch)) return false;

    {
        Scratch * s = ctx->scratch;
        const int tid = mega_stage_tid(salt * 16 + 10);
        const int bid = int(blockIdx.x);
        const int wave_id = tid >> 5;
        const int lane = tid & 31;
        if (bid < q_heads && wave_id < 4) {
            const int head = bid;
            const int col = wave_id * 32 + lane;
            float total = 1.0f;
            float maximum = 0.0f;
            float value = 0.0f;
            for (int c = 0; c < active_chunks; ++c) {
                const float * row = ctx->partial + (size_t(c) * q_heads + head) * partial_width;
                const float sm = row[dim];
                if (sm > -INFINITY) {
                    const float top = fmaxf(maximum, sm);
                    const float old_weight = expf(maximum - top);
                    const float weight = expf(sm - top);
                    value = fmaf(value, old_weight, row[col] * weight);
                    total = fmaf(total, old_weight, row[dim + 1] * weight);
                    maximum = top;
                }
            }
            const int offset = head * dim + col;
            const float out_v = value / (total * (1.0f + expf(-s->gate[offset])));
            inkling_quantize_wave_q8(out_v, s->attn_q8[head * 4 + wave_id], lane);
        }
    }
    return mega_bar(ctx->scratch);
}

__device__ __forceinline__ bool mega_o_post_conv(
        const MegaContext * ctx, MegaShared & smem, int ip, int il,
        InputStep step, bool new_block, int retained, UndoVisit * undo, int salt) {
    Scratch * s = ctx->scratch;
    const int tid = mega_stage_tid(salt);
    const int bid = mega_stage_s(int(blockIdx.x), salt);
    const int ip_s = mega_stage_s(ip, salt);
    const int il_s = mega_stage_s(il, salt);
    const auto & w = ctx->weights.layers[ip_s];
    const Slot & slot = ctx->slots.row[il_s];

    const int gdim = int(gridDim.x);
    for (int m_tile = bid; m_tile < (width / 16); m_tile += gdim) {
        const int wave_id = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
        const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
        const int ks = wave_id;
#endif
        const int lane = tid & 31;
        const int r = lane >> 1;
        const int hq = lane & 1;
        const int row = (m_tile << 4) + r;
        constexpr int k_blocks = q_width / 32; // 96
        const Q8Tile16 * tiles = static_cast<const Q8Tile16 *>(w.o) + size_t(m_tile) * k_blocks;
        float sum = dot_q8_tile16_range_pipelined<8>(tiles, s->attn_q8, k_blocks, ks, lane, r, hq);
        sum += __shfl_xor(sum, 1, 32);
        if (hq == 0) smem.o.partials[ks][r] = sum;
        __syncthreads();
        if (wave_id == 0 && hq == 0) {
            const float total = ((smem.o.partials[0][r] + smem.o.partials[1][r]) + (smem.o.partials[2][r] + smem.o.partials[3][r]))
                              + ((smem.o.partials[4][r] + smem.o.partials[5][r]) + (smem.o.partials[6][r] + smem.o.partials[7][r]));
            const int pos = step.position();
            const float res0 = s->residual[0][row];
            if (new_block) s->blocks[retained][row] = res0;
            float * attn_hist = slot.history + 6 * kv_width;
            const int cur_slot = pos % 3;
            if (undo && pos >= 3) {
                undo->attn_conv[row] = attn_hist[cur_slot * width + row];
            }
            const float r0 = 3 <= pos ? attn_hist[((pos - 3) % 3) * width + row] : 0.0f;
            const float r1 = 2 <= pos ? attn_hist[((pos - 2) % 3) * width + row] : 0.0f;
            const float r2 = 1 <= pos ? attn_hist[((pos - 1) % 3) * width + row] : 0.0f;
            attn_hist[cur_slot * width + row] = total;
            const float4 taps = reinterpret_cast<const float4 *>(w.attn_conv)[row];
            float csum = fmaf(r0, taps.x, 0.0f);
            csum = fmaf(r1, taps.y, csum);
            csum = fmaf(r2, taps.z, csum);
            csum = fmaf(total, taps.w, csum);
            const float cval = (csum + total) * 0.4472135954999579f;
            s->residual[1][row] = new_block ? cval : (cval + res0);
        }
        if (m_tile + gdim < (width / 16)) __syncthreads();
    }
    return mega_bar(s);
}

__device__ __forceinline__ bool mega_moe(
        const MegaContext * ctx, MegaShared & smem, int ip, int il,
        InputStep step, UndoVisit * undo, int salt) {
    // 1. Router logits (128 experts across gdim blocks)
    {
        Scratch * s = ctx->scratch;
        const int tid = mega_stage_tid(salt);
        const int bid = mega_stage_s(int(blockIdx.x), salt);
        const int gdim = mega_stage_s(int(gridDim.x), salt);
        const int ip_s = mega_stage_s(ip, salt);
        const auto & w = ctx->weights.layers[ip_s];
        const int wave_id = tid >> 5;
        const int lane = tid & 31;

        for (int e = bid; e < mega_experts; e += gdim) {
            const uint4 * w8 = reinterpret_cast<const uint4 *>(reinterpret_cast<const _Float16 *>(w.router) + size_t(e) * width);
            const uint4 * x8 = reinterpret_cast<const uint4 *>(s->input_f16[3]);
            float acc = mega_fdot2_u4(w8[tid], x8[tid], 0.0f);
            if (tid < 32) acc = mega_fdot2_u4(w8[tid + 256], x8[tid + 256], acc);
            acc = wave_sum_dpp32(acc);
            if (lane == 0) smem.moe.reduce[wave_id] = acc;
            __syncthreads();
            if (tid == 0) {
                s->router_logits[e] = ((smem.moe.reduce[0] + smem.moe.reduce[1]) + (smem.moe.reduce[2] + smem.moe.reduce[3]))
                                    + ((smem.moe.reduce[4] + smem.moe.reduce[5]) + (smem.moe.reduce[6] + smem.moe.reduce[7]));
            }
            if (e + gdim < mega_experts) __syncthreads();
        }
        if (!mega_bar(s)) return false;
    }

    // 2. Top-8 selection redundantly in wave 0 of all blocks into LDS (zero dynamic stack arrays!)
    {
        Scratch * s = ctx->scratch;
        const int tid = mega_stage_tid(salt + 1);
        const int ip_s = mega_stage_s(ip, salt + 1);
        const auto & w = ctx->weights.layers[ip_s];
        const int wave_id = tid >> 5;
        const int lane = tid & 31;

        if (wave_id == 0) {
            const float v0 = 1.0f / (1.0f + expf(-s->router_logits[lane + 0]));
            const float v1 = 1.0f / (1.0f + expf(-s->router_logits[lane + 32]));
            const float v2 = 1.0f / (1.0f + expf(-s->router_logits[lane + 64]));
            const float v3 = 1.0f / (1.0f + expf(-s->router_logits[lane + 96]));
            const float p0 = v0, p1 = v1, p2 = v2, p3 = v3;
            float sc0 = v0 + w.router_bias[lane + 0];
            float sc1 = v1 + w.router_bias[lane + 32];
            float sc2 = v2 + w.router_bias[lane + 64];
            float sc3 = v3 + w.router_bias[lane + 96];

            float total = 0.0f;
            for (int rank = 0; rank < mega_routes; ++rank) {
                float best_sc = sc0;
                int best_id = lane;
                if (sc1 > best_sc || (sc1 == best_sc && (lane + 32) < best_id)) { best_sc = sc1; best_id = lane + 32; }
                if (sc2 > best_sc || (sc2 == best_sc && (lane + 64) < best_id)) { best_sc = sc2; best_id = lane + 64; }
                if (sc3 > best_sc || (sc3 == best_sc && (lane + 96) < best_id)) { best_sc = sc3; best_id = lane + 96; }
                #pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1) {
                    const float other_sc = __shfl_xor(best_sc, delta, 32);
                    const int other_id = __shfl_xor(best_id, delta, 32);
                    if (other_sc > best_sc || (other_sc == best_sc && other_id < best_id)) {
                        best_sc = other_sc;
                        best_id = other_id;
                    }
                }
                const int win_lane = best_id & 31;
                const int win_k = best_id >> 5;
                const float win_p = __shfl(win_k == 0 ? p0 : (win_k == 1 ? p1 : (win_k == 2 ? p2 : p3)), win_lane, 32);
                if (lane == win_lane) {
                    if (win_k == 0) sc0 = -INFINITY;
                    else if (win_k == 1) sc1 = -INFINITY;
                    else if (win_k == 2) sc2 = -INFINITY;
                    else sc3 = -INFINITY;
                }
                if (lane == 0) {
                    smem.moe.experts[rank] = best_id;
                    smem.moe.coeffs[rank] = win_p;
                    total += win_p;
                }
            }
            if (lane == 0) {
                total += 1e-20f;
                #pragma unroll
                for (int rank = 0; rank < mega_routes; ++rank) {
                    smem.moe.coeffs[rank] = (smem.moe.coeffs[rank] / total) * 8.0f;
                }
            }
        }
        __syncthreads();
    }

    // 3. Gate+Up static grid-stride across 288 jobs with wave-uniform KB + 2-stage prefetch
    {
        Scratch * s = ctx->scratch;
        const int tid = mega_stage_tid(salt + 2);
        const int bid = mega_stage_s(int(blockIdx.x), salt + 2);
        const int gdim = mega_stage_s(int(gridDim.x), salt + 2);
        const int ip_s = mega_stage_s(ip, salt + 2);
        const auto & w = ctx->weights.layers[ip_s];
        const int wave_id = tid >> 5;
        const int lane = tid & 31;
        constexpr int gu_jobs = (mega_intermediate / 32) * mega_routes;
        constexpr int k_blocks = width / 32; // 72
        constexpr size_t up_offset = size_t(mega_intermediate / 16) * k_blocks;
        const int is_up = wave_id >> 2;
        const int ks = wave_id & 3;
        const int sub = lane >> 4;
        const int r = lane & 15;
        const bool is_iq4 = (w.expert_quant == 120);

        for (int job = bid; job < gu_jobs; job += gdim) {
            const int e_idx = job & 7;
            const int m_tile32 = job >> 3;
#if defined(__HIP_DEVICE_COMPILE__)
            const int expert = __builtin_amdgcn_readfirstlane(smem.moe.experts[e_idx]);
#else
            const int expert = smem.moe.experts[e_idx];
#endif
            const size_t tile_base = (size_t(expert) * (2 * mega_intermediate / 16) + size_t(m_tile32) * 2) * k_blocks
                + (is_up ? up_offset : 0) + (sub ? k_blocks : 0);

            float sum = 0.0f;
            if (is_iq4) {
                const MegaIQ4Tile16 * __restrict__ rw = static_cast<const MegaIQ4Tile16 *>(w.gate_up) + tile_base;
                uint4 vA = *reinterpret_cast<const uint4 *>(&rw[ks].packed[r][0]);
                __half sA = rw[ks].scales[r];
                InklingQ8Act xA = mega_load_q8_uniform(s->input_q8[3][ks]);
                int kb = ks;
                #pragma nounroll
                for (; kb + 8 < k_blocks; kb += 8) {
                    const uint4 vB = *reinterpret_cast<const uint4 *>(&rw[kb + 4].packed[r][0]);
                    const __half sB = rw[kb + 4].scales[r];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" :: "s"(xA.q[0]), "s"(xA.scale));
#endif
                    const InklingQ8Act xB = mega_load_q8_uniform(s->input_q8[3][kb + 4]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_iq4_q8(vA, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    vA = *reinterpret_cast<const uint4 *>(&rw[kb + 8].packed[r][0]);
                    sA = rw[kb + 8].scales[r];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" :: "s"(xB.q[0]), "s"(xB.scale));
#endif
                    xA = mega_load_q8_uniform(s->input_q8[3][kb + 8]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_iq4_q8(vB, sB, xB);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
                const uint4 vB = *reinterpret_cast<const uint4 *>(&rw[kb + 4].packed[r][0]);
                const __half sB = rw[kb + 4].scales[r];
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" :: "s"(xA.q[0]), "s"(xA.scale));
#endif
                const InklingQ8Act xB = mega_load_q8_uniform(s->input_q8[3][kb + 4]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sum));
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_iq4_q8(vA, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_iq4_q8(vB, sB, xB);
            } else {
                const Q8Tile16 * __restrict__ rw = static_cast<const Q8Tile16 *>(w.gate_up) + tile_base;
                uint4 vAa = *reinterpret_cast<const uint4 *>(&rw[ks].values[r][0]);
                uint4 vAb = *reinterpret_cast<const uint4 *>(&rw[ks].values[r][4]);
                __half sA = rw[ks].scales[r];
                InklingQ8Act xA = mega_load_q8_uniform(s->input_q8[3][ks]);
                int kb = ks;
                #pragma nounroll
                for (; kb + 8 < k_blocks; kb += 8) {
                    const uint4 vBa = *reinterpret_cast<const uint4 *>(&rw[kb + 4].values[r][0]);
                    const uint4 vBb = *reinterpret_cast<const uint4 *>(&rw[kb + 4].values[r][4]);
                    const __half sB = rw[kb + 4].scales[r];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" :: "s"(xA.q[0]), "s"(xA.scale));
#endif
                    const InklingQ8Act xB = mega_load_q8_uniform(s->input_q8[3][kb + 4]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_q8_q8(vAa, vAb, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    vAa = *reinterpret_cast<const uint4 *>(&rw[kb + 8].values[r][0]);
                    vAb = *reinterpret_cast<const uint4 *>(&rw[kb + 8].values[r][4]);
                    sA = rw[kb + 8].scales[r];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" :: "s"(xB.q[0]), "s"(xB.scale));
#endif
                    xA = mega_load_q8_uniform(s->input_q8[3][kb + 8]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_q8_q8(vBa, vBb, sB, xB);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
                const uint4 vBa = *reinterpret_cast<const uint4 *>(&rw[kb + 4].values[r][0]);
                const uint4 vBb = *reinterpret_cast<const uint4 *>(&rw[kb + 4].values[r][4]);
                const __half sB = rw[kb + 4].scales[r];
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" :: "s"(xA.q[0]), "s"(xA.scale));
#endif
                const InklingQ8Act xB = mega_load_q8_uniform(s->input_q8[3][kb + 4]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sum));
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_q8_q8(vAa, vAb, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_q8_q8(vBa, vBb, sB, xB);
            }
            smem.moe.p.gu[is_up][ks][sub * 16 + r] = sum;
            __syncthreads();
            if (tid < 32) {
                const float g = (smem.moe.p.gu[0][0][lane] + smem.moe.p.gu[0][1][lane])
                              + (smem.moe.p.gu[0][2][lane] + smem.moe.p.gu[0][3][lane]);
                const float u = (smem.moe.p.gu[1][0][lane] + smem.moe.p.gu[1][1][lane])
                              + (smem.moe.p.gu[1][2][lane] + smem.moe.p.gu[1][3][lane]);
                inkling_quantize_wave_q8(mega_situ(g, u), s->hidden_q8[e_idx][m_tile32], lane);
            }
            if (job + gdim < gu_jobs) __syncthreads();
        }
        if (!mega_bar(s)) return false;
    }

    // 4. Down + post_conv (144 tiles across gdim blocks, wave-uniform expert + 2-stage prefetch)
    {
        Scratch * s = ctx->scratch;
        const int tid = mega_stage_tid(salt + 3);
        const int bid = mega_stage_s(int(blockIdx.x), salt + 3);
        const int gdim = mega_stage_s(int(gridDim.x), salt + 3);
        const int ip_s = mega_stage_s(ip, salt + 3);
        const int il_s = mega_stage_s(il, salt + 3);
        const auto & w = ctx->weights.layers[ip_s];
        const Slot & slot = ctx->slots.row[il_s];
        const int wave_id = tid >> 5;
        const int lane = tid & 31;
        const int e_idx = wave_id;
        const int k_half = lane >> 4;
        const int r = lane & 15;
#if defined(__HIP_DEVICE_COMPILE__)
        const int expert = __builtin_amdgcn_readfirstlane(smem.moe.experts[e_idx]);
#else
        const int expert = smem.moe.experts[e_idx];
#endif
        const float coeff = smem.moe.coeffs[e_idx];
        constexpr int k_blocks = mega_intermediate / 32; // 36
        const InklingQ8Act * x_exp = s->hidden_q8[e_idx];
        const bool is_iq4 = (w.expert_quant == 120);

        for (int m_tile = bid; m_tile < (width / 16); m_tile += gdim) {
            const size_t tile_base = (size_t(expert) * (width / 16) + m_tile) * k_blocks;
            float sum = 0.0f;
            if (is_iq4) {
                const MegaIQ4Tile16 * __restrict__ rw = static_cast<const MegaIQ4Tile16 *>(w.down) + tile_base;
                uint4 vA = *reinterpret_cast<const uint4 *>(&rw[k_half].packed[r][0]);
                __half sA = rw[k_half].scales[r];
                InklingQ8Act xA = mega_load_q8_vec(x_exp[k_half]);
                int kb = k_half;
                #pragma nounroll
                for (; kb + 4 < k_blocks; kb += 4) {
                    const uint4 vB = *reinterpret_cast<const uint4 *>(&rw[kb + 2].packed[r][0]);
                    const __half sB = rw[kb + 2].scales[r];
                    const InklingQ8Act xB = mega_load_q8_vec(x_exp[kb + 2]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_iq4_q8(vA, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    vA = *reinterpret_cast<const uint4 *>(&rw[kb + 4].packed[r][0]);
                    sA = rw[kb + 4].scales[r];
                    xA = mega_load_q8_vec(x_exp[kb + 4]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_iq4_q8(vB, sB, xB);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
                const uint4 vB = *reinterpret_cast<const uint4 *>(&rw[kb + 2].packed[r][0]);
                const __half sB = rw[kb + 2].scales[r];
                const InklingQ8Act xB = mega_load_q8_vec(x_exp[kb + 2]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sum));
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_iq4_q8(vA, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_iq4_q8(vB, sB, xB);
            } else {
                const Q8Tile16 * __restrict__ rw = static_cast<const Q8Tile16 *>(w.down) + tile_base;
                uint4 vAa = *reinterpret_cast<const uint4 *>(&rw[k_half].values[r][0]);
                uint4 vAb = *reinterpret_cast<const uint4 *>(&rw[k_half].values[r][4]);
                __half sA = rw[k_half].scales[r];
                InklingQ8Act xA = mega_load_q8_vec(x_exp[k_half]);
                int kb = k_half;
                #pragma nounroll
                for (; kb + 4 < k_blocks; kb += 4) {
                    const uint4 vBa = *reinterpret_cast<const uint4 *>(&rw[kb + 2].values[r][0]);
                    const uint4 vBb = *reinterpret_cast<const uint4 *>(&rw[kb + 2].values[r][4]);
                    const __half sB = rw[kb + 2].scales[r];
                    const InklingQ8Act xB = mega_load_q8_vec(x_exp[kb + 2]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_q8_q8(vAa, vAb, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    vAa = *reinterpret_cast<const uint4 *>(&rw[kb + 4].values[r][0]);
                    vAb = *reinterpret_cast<const uint4 *>(&rw[kb + 4].values[r][4]);
                    sA = rw[kb + 4].scales[r];
                    xA = mega_load_q8_vec(x_exp[kb + 4]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    sum += mega_eval_q8_q8(vBa, vBb, sB, xB);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
                const uint4 vBa = *reinterpret_cast<const uint4 *>(&rw[kb + 2].values[r][0]);
                const uint4 vBb = *reinterpret_cast<const uint4 *>(&rw[kb + 2].values[r][4]);
                const __half sB = rw[kb + 2].scales[r];
                const InklingQ8Act xB = mega_load_q8_vec(x_exp[kb + 2]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sum));
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_q8_q8(vAa, vAb, sA, xA);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                sum += mega_eval_q8_q8(vBa, vBb, sB, xB);
            }
            sum += __shfl_xor(sum, 16, 32);
            if (k_half == 0) smem.moe.p.dn[e_idx][r] = sum * coeff;
            __syncthreads();
            if (tid < 16) {
                const int rr = tid;
                float moe_val = 0.0f;
                #pragma unroll
                for (int h = 0; h < 8; ++h) moe_val += smem.moe.p.dn[h][rr];
                const int row = m_tile * 16 + rr;
                const int pos = step.position();
                float * ffn_hist = slot.history + 6 * kv_width + 3 * width;
                if (undo && pos >= 3) {
                    undo->ffn_conv[row] = ffn_hist[(pos % 3) * width + row];
                }
                const float r0 = 3 <= pos ? ffn_hist[((pos - 3) % 3) * width + row] : 0.0f;
                const float r1 = 2 <= pos ? ffn_hist[((pos - 2) % 3) * width + row] : 0.0f;
                const float r2 = 1 <= pos ? ffn_hist[((pos - 1) % 3) * width + row] : 0.0f;
                ffn_hist[(pos % 3) * width + row] = moe_val;
                const float4 taps = reinterpret_cast<const float4 *>(w.ffn_conv)[row];
                float csum = fmaf(r0, taps.x, 0.0f);
                csum = fmaf(r1, taps.y, csum);
                csum = fmaf(r2, taps.z, csum);
                csum = fmaf(moe_val, taps.w, csum);
                s->residual[0][row] = (csum + moe_val) * 0.4472135954999579f + s->residual[1][row];
            }
            if (m_tile + gdim < (width / 16)) __syncthreads();
        }
        if (!mega_bar(s)) return false;
    }
    return true;
}

template<bool Looped>
__global__ __launch_bounds__(256) void megakernel_layers(
        const MegaContext * __restrict__ ctx, int ip_start, int ip_end, int il_start,
        int retained_init, InputStep step, int chunks, int chunk_size,
        UndoVisit * undo_base, uint32_t flags) {
    __shared__ MegaShared smem;

    if (flags & 1u) {
        if (!mega_embed(ctx, smem, step, 1)) return;
    }

    int retained = retained_init;
    for (int idx = 0; idx < (ip_end - ip_start); ++idx) {
        const int ip = ip_start + idx;
        const int il = il_start + idx;
        const int base_salt = idx * 16 + 16;
        const bool local = ctx->weights.layers[ip].windowed != 0;
        const bool has_attn_read_mq = (ctx->weights.layers[ip].attn_read != nullptr) && !local;
        UndoVisit * undo = undo_base ? (undo_base + il) : nullptr;

        {
            Scratch * s = ctx->scratch;
            const float * attn_read = ctx->weights.layers[ip].attn_read;
            const int streams = (Looped || !local) ? 3 : 1;
            const float * gamma = Looped ? nullptr : ctx->weights.layers[ip].attn_norm;
            float * out_f32 = Looped ? s->input[0] : nullptr;
            _Float16 * out_f16 = Looped ? s->input_f16[0] : nullptr;
            InklingQ8Act * out_q8 = Looped ? nullptr : s->input_q8[0];
            if (has_attn_read_mq) {
                if (!mega_depth_read<true>(ctx, smem, retained, s->residual[0], attn_read, gamma, streams,
                    out_f32, out_f16, out_q8, base_salt + 0)) return;
            } else {
                if (!mega_depth_read<false>(ctx, smem, retained, s->residual[0], attn_read, gamma, streams,
                    out_f32, out_f16, out_q8, base_salt + 1)) return;
            }
        }

        if constexpr (Looped) {
            if (!mega_loop_controls<0>(ctx, smem, ip, base_salt + 2)) return;
        }

        if (!mega_qkv<Looped>(ctx, smem, ip, local, base_salt + 3)) return;
        if (!mega_attend(ctx, smem, ip, il, step, chunks, chunk_size, local, undo, base_salt + 4)) return;

        const bool new_block = (ip % 6) == 0;
        if (!mega_o_post_conv(ctx, smem, ip, il, step, new_block, retained, undo, base_salt + 5)) return;
        retained += new_block ? 1 : 0;

        {
            Scratch * s = ctx->scratch;
            const float * ffn_read = ctx->weights.layers[ip].ffn_read;
            const float * gamma = Looped ? nullptr : ctx->weights.layers[ip].ffn_norm;
            float * out_f32 = Looped ? s->input[3] : nullptr;
            InklingQ8Act * out_q8 = Looped ? nullptr : s->input_q8[3];
            if (!mega_depth_read<false>(ctx, smem, retained, s->residual[1], ffn_read, gamma, 1,
                out_f32, s->input_f16[3], out_q8, base_salt + 6)) return;
        }

        if constexpr (Looped) {
            if (!mega_loop_controls<1>(ctx, smem, ip, base_salt + 7)) return;
        }

        if (!mega_moe(ctx, smem, ip, il, step, undo, base_salt + 8)) return;
    }

    if (flags & 2u) {
        Scratch * s = ctx->scratch;
        const int tid = mega_stage_tid(200);
        const int bid = mega_stage_s(int(blockIdx.x), 200);
        const int wave_id = tid >> 5;
        const int lane = tid & 31;
        if (bid < (width / 32) && wave_id == 0) {
            const int i = bid * 32 + lane;
            s->prelude[i] = s->residual[0][i];
        }
    }

    if (flags & 4u) {
        Scratch * s = ctx->scratch;
        if (!mega_depth_read<false>(ctx, smem, retained, s->residual[0],
            ctx->weights.head_read, ctx->weights.head_norm, 1,
            s->input[0], nullptr, s->input_q8[0], 201)) return;
    }
}
