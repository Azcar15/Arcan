#define INKLING_DFLASH2_BUILD_DLL
#include "inkling_dflash2.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#if defined(_WIN32)
extern "C" __declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(
    const char * lpName, char * lpBuffer, unsigned long nSize);
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {

constexpr int df_width = 2304;
constexpr int df_fc_in = 9216;
constexpr int df_layers = 5;
constexpr int df_q_heads = 32;
constexpr int df_kv_heads = 8;
constexpr int df_head_dim = 128;
constexpr int df_q_width = df_q_heads * df_head_dim;   // 4096
constexpr int df_kv_width = df_kv_heads * df_head_dim; // 1024
constexpr int df_mlp_inter = 6912;
constexpr int df_conv_group_size = 16;
constexpr int df_conv_groups = df_width / df_conv_group_size; // 144
constexpr int df_conv_taps = 2;
constexpr int df_conv_out = 2 * df_conv_taps * df_conv_groups; // 576
constexpr int df_window = 2048;
constexpr int df_max_block = INKLING_DFLASH2_MAX_BLOCK;   // 12
constexpr int df_max_pred = INKLING_DFLASH2_MAX_PRED;     // 11
constexpr int df_max_verify = INKLING_DFLASH2_MAX_VERIFY; // 16
constexpr int df_mask_token = 200056;
constexpr int df_sel_rank = 256;
constexpr int df_top_k = 16;
constexpr int df_head_blocks = 336;
constexpr int df_attn_splits = 21;
constexpr int df_partial_width = df_head_dim + 4; // 132 (16-byte aligned)
constexpr int df_max_ctx_chunk = 64;
constexpr int df_sample_blocks = 32;
constexpr int df_max_pen = 512;
constexpr float df_eps = 1e-6f;
constexpr float df_rope_theta = 10000.0f;
constexpr float df_softcap = 30.0f;

using DfHalf2 = _Float16 __attribute__((ext_vector_type(2)));
using DfHalfFrag = _Float16 __attribute__((ext_vector_type(16)));
using DfAccFrag = float __attribute__((ext_vector_type(8)));
using DfI8Frag = int __attribute__((ext_vector_type(4)));
using DfI32Acc = int __attribute__((ext_vector_type(8)));

struct alignas(16) DfStepParams {
    const float * d_aux_ptr;
    uint64_t rng_seed;
    int32_t anchor_token;
    int32_t draft_start_pos;
    int32_t ingest_start_pos;
    int32_t ctx_end;
    int32_t ctx_valid;
    float temperature;
    float top_p;
    int32_t accepted;
};

struct alignas(16) DfPenaltyBuf {
    int32_t pen_ids[df_max_pen];
    int32_t pen_counts[df_max_pen];
    int32_t draft_tokens[df_max_verify];
    uint16_t tree_masks[df_max_verify];
    int32_t is_tree;
    int32_t pad[3];
};

struct Q8 {
    __half scale;
    int8_t values[32];
};
static_assert(sizeof(Q8) == 34);

struct alignas(16) Q8Tile16 {
    uint32_t values[16][8];
    __half scales[16];
};
static_assert(sizeof(Q8Tile16) == 544);

// Shared Decoder shadow LM Head layouts (0 B extra VRAM: reuses Decoder's Q2HeadTile16 / Q4HeadTile16!)
struct alignas(16) DfQ2HeadTile16 {
    uint2  packed[16];  // 128 B: 16 rows x 32 2-bit codes q in {0,1,2,3} representing (2*q - 3)
    __half scales[16];  // 32 B
};
static_assert(sizeof(DfQ2HeadTile16) == 160);

struct alignas(16) DfQ4HeadTile16 {
    uint32_t packed[16][4]; // 256 B: 16 rows x 32 4-bit unsigned u = q + 8 (lo nibs [0..15], hi nibs [16..31])
    __half   scales[16];    // 32 B
};
static_assert(sizeof(DfQ4HeadTile16) == 288);

// Group-16 symmetric 4-bit tile (offset-8 unsigned nibbles [1..15], 320 B = 5.0 bits/weight!)
// Low nibble of byte k = w[k] + 8 (0..15), high nibble of byte k = w[16 + k] + 8 (16..31).
struct alignas(16) DfQ4Tile16 {
    uint32_t values[16][4]; // 256 B (16 B/row = 1 single global_load_b128 for all 32 weights!)
    __half2  scales[16];    // 64 B  ({scale_lo16, scale_hi16} per row)
};
static_assert(sizeof(DfQ4Tile16) == 320);

// Compact per-row Q8 codebook entry for CandidateSelector (260 B vs 512 B BF16 -> -102 MiB VRAM!)
struct alignas(4) DfQ8Row256 {
    uint32_t q[64]; // 256 int8 values
    __half   scale;
    uint16_t pad;
};
static_assert(sizeof(DfQ8Row256) == 260);

// 32-dim Q8 activation block with precomputed 16-elem sums for zero-cost Q4 offset-8 dot products!
// 16-byte aligned (48 B, matching InklingQ8Act) so every uint4 global_load_b128 is naturally 16-byte aligned.
struct alignas(16) DfQ8Act {
    uint32_t q[8];    // 32 B: q[0..3] = int8[0..15], q[4..7] = int8[16..31]
    float    scale;   // 4 B
    int16_t  sum_lo;  // 2 B: sum(int8[0..15])
    int16_t  sum_hi;  // 2 B: sum(int8[16..31])
    uint32_t pad[2];  // 8 B alignment padding -> 48 B total
};
static_assert(sizeof(DfQ8Act) == 48);

struct DfQ8ActHalf {
    uint4 q;
    float scale;
};

struct DfQ8ActUni {
    uint4   q0;
    uint4   q1;
    float   scale;
    int16_t sum_lo;
    int16_t sum_hi;
};

__device__ __forceinline__ void df_lds_sync() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float df_wave_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xf, 0xf, true));
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15))
         + __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 31));
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
#endif
}

__device__ __forceinline__ float df_wave_max(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
}

__device__ __forceinline__ float df_wave_xor1_add(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
#else
    return v + __shfl_xor(v, 1, 32);
#endif
}

__device__ __forceinline__ int32_t df_sdot4(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), acc, false);
#else
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        const int8_t av = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t bv = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        s += int32_t(av) * int32_t(bv);
    }
    return s;
#endif
}

__device__ __forceinline__ DfAccFrag df_wmma_f16(DfHalfFrag a, DfHalfFrag b, DfAccFrag acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#else
    return acc;
#endif
}

__device__ __forceinline__ DfI32Acc df_wmma_i8(DfI8Frag a, DfI8Frag b, DfI32Acc acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, acc, false);
#else
    return acc;
#endif
}

__device__ __forceinline__ void df_swap_halfwave_i8(
        const uint4 & mine, int half_wave, DfI8Frag & lo_out, DfI8Frag & hi_out) {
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

__device__ __forceinline__ float df_bf16_to_f32(uint16_t raw) {
    return __uint_as_float(uint32_t(raw) << 16);
}

__device__ __forceinline__ void df_quantize_wave_q8(float v, DfQ8Act & dst, int lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    const uint32_t b0 = uint32_t(qi) & 0xFFu;
    const uint32_t b1 = (__shfl_xor(qi, 1, 32) & 0xFFu) << 8;
    const uint32_t b2 = (__shfl_xor(qi, 2, 32) & 0xFFu) << 16;
    const uint32_t b3 = (__shfl_xor(qi, 3, 32) & 0xFFu) << 24;
    if ((lane & 3) == 0) {
        dst.q[lane >> 2] = b0 | b1 | b2 | b3;
    }
    // 16-lane sub-group sum for Q4 offset-8 correction (4 XOR shuffles!)
    int s16 = qi;
    s16 += __shfl_xor(s16, 1, 32);
    s16 += __shfl_xor(s16, 2, 32);
    s16 += __shfl_xor(s16, 4, 32);
    s16 += __shfl_xor(s16, 8, 32);
    if (lane == 0) {
        dst.scale = sc;
        dst.sum_lo = int16_t(s16);
    } else if (lane == 16) {
        dst.sum_hi = int16_t(s16);
    }
}

__device__ __forceinline__ uint4 df_ntload_u4(const uint4 * __restrict__ ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    using Vec4u = uint32_t __attribute__((ext_vector_type(4)));
    const Vec4u v = __builtin_nontemporal_load(
        (const Vec4u __attribute__((address_space(1))) *)(reinterpret_cast<const Vec4u *>(ptr)));
    uint4 out;
    __builtin_memcpy(&out, &v, 16);
    return out;
#else
    return *ptr;
#endif
}

template<class T>
__device__ __forceinline__ T df_gload(const T * p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *p;
#endif
}

__device__ __forceinline__ bool df_last_block_arrive(uint32_t * counter, uint32_t total) {
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev + 1u == total) {
            atomicExch(counter, 0u);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    return is_last != 0;
}

template<bool NonTemporal = false>
__device__ __forceinline__ void df_load_q8_tile16(
        const Q8Tile16 * __restrict__ tile, uint32_t v_off, uint32_t s_off,
        uint4 & v_out, __half & s_out) {
    const char * base = reinterpret_cast<const char *>(tile);
    if constexpr (NonTemporal) {
#if defined(__HIP_DEVICE_COMPILE__)
        using Vec4u = uint32_t __attribute__((ext_vector_type(4)));
        const Vec4u v = __builtin_nontemporal_load(
            (const Vec4u __attribute__((address_space(1))) *)(reinterpret_cast<const Vec4u *>(base + v_off)));
        __builtin_memcpy(&v_out, &v, 16);
        const uint16_t raw = __builtin_nontemporal_load(
            (const uint16_t __attribute__((address_space(1))) *)(reinterpret_cast<const uint16_t *>(base + s_off)));
        __builtin_memcpy(&s_out, &raw, 2);
#else
        v_out = *reinterpret_cast<const uint4 *>(base + v_off);
        s_out = *reinterpret_cast<const __half *>(base + s_off);
#endif
    } else {
        v_out = *reinterpret_cast<const uint4 *>(base + v_off);
        s_out = *reinterpret_cast<const __half *>(base + s_off);
    }
}

template<bool NonTemporal = false>
__device__ __forceinline__ void df_load_q4_tile16(
        const DfQ4Tile16 * __restrict__ tile, uint32_t v_off, uint32_t s_off,
        uint4 & v_out, __half2 & sc_out) {
    const char * base = reinterpret_cast<const char *>(tile);
    if constexpr (NonTemporal) {
#if defined(__HIP_DEVICE_COMPILE__)
        using Vec4u = uint32_t __attribute__((ext_vector_type(4)));
        const Vec4u v = __builtin_nontemporal_load(
            (const Vec4u __attribute__((address_space(1))) *)(reinterpret_cast<const Vec4u *>(base + v_off)));
        __builtin_memcpy(&v_out, &v, 16);
        const uint32_t raw_sc = __builtin_nontemporal_load(
            (const uint32_t __attribute__((address_space(1))) *)(reinterpret_cast<const uint32_t *>(base + s_off)));
        __builtin_memcpy(&sc_out, &raw_sc, 4);
#else
        v_out = *reinterpret_cast<const uint4 *>(base + v_off);
        sc_out = *reinterpret_cast<const __half2 *>(base + s_off);
#endif
    } else {
        v_out = *reinterpret_cast<const uint4 *>(base + v_off);
        sc_out = *reinterpret_cast<const __half2 *>(base + s_off);
    }
}

template<bool NonTemporal = true>
__device__ __forceinline__ void df_load_q2_head_tile16(
        const DfQ2HeadTile16 * __restrict__ tile, uint32_t v_off, uint32_t s_off,
        uint2 & v_out, __half & s_out) {
    const char * base = reinterpret_cast<const char *>(tile);
    if constexpr (NonTemporal) {
#if defined(__HIP_DEVICE_COMPILE__)
        using Vec2u = uint32_t __attribute__((ext_vector_type(2)));
        const Vec2u v = __builtin_nontemporal_load(
            (const Vec2u __attribute__((address_space(1))) *)(reinterpret_cast<const Vec2u *>(base + v_off)));
        __builtin_memcpy(&v_out, &v, 8);
        const uint16_t raw = __builtin_nontemporal_load(
            (const uint16_t __attribute__((address_space(1))) *)(reinterpret_cast<const uint16_t *>(base + s_off)));
        __builtin_memcpy(&s_out, &raw, 2);
#else
        v_out = *reinterpret_cast<const uint2 *>(base + v_off);
        s_out = *reinterpret_cast<const __half *>(base + s_off);
#endif
    } else {
        v_out = *reinterpret_cast<const uint2 *>(base + v_off);
        s_out = *reinterpret_cast<const __half *>(base + s_off);
    }
}

template<bool NonTemporal = true>
__device__ __forceinline__ void df_load_q4_head_tile16(
        const DfQ4HeadTile16 * __restrict__ tile, uint32_t v_off, uint32_t s_off,
        uint4 & v_out, __half & s_out) {
    const char * base = reinterpret_cast<const char *>(tile);
    if constexpr (NonTemporal) {
#if defined(__HIP_DEVICE_COMPILE__)
        using Vec4u = uint32_t __attribute__((ext_vector_type(4)));
        const Vec4u v = __builtin_nontemporal_load(
            (const Vec4u __attribute__((address_space(1))) *)(reinterpret_cast<const Vec4u *>(base + v_off)));
        __builtin_memcpy(&v_out, &v, 16);
        const uint16_t raw = __builtin_nontemporal_load(
            (const uint16_t __attribute__((address_space(1))) *)(reinterpret_cast<const uint16_t *>(base + s_off)));
        __builtin_memcpy(&s_out, &raw, 2);
#else
        v_out = *reinterpret_cast<const uint4 *>(base + v_off);
        s_out = *reinterpret_cast<const __half *>(base + s_off);
#endif
    } else {
        v_out = *reinterpret_cast<const uint4 *>(base + v_off);
        s_out = *reinterpret_cast<const __half *>(base + s_off);
    }
}

__device__ __forceinline__ DfQ8ActUni df_load_q8_act_uni(const DfQ8Act * __restrict__ xp) {
    const char * p = reinterpret_cast<const char *>(xp);
    DfQ8ActUni out;
    out.q0 = *reinterpret_cast<const uint4 *>(p);
    out.q1 = *reinterpret_cast<const uint4 *>(p + 16);
    out.scale = *reinterpret_cast<const float *>(p + 32);
    const uint32_t sums_u = *reinterpret_cast<const uint32_t *>(p + 36);
    out.sum_lo = static_cast<int16_t>(sums_u & 0xFFFFu);
    out.sum_hi = static_cast<int16_t>(sums_u >> 16);
    return out;
}

__device__ __forceinline__ DfQ8ActHalf df_load_q8_act_half_vgpr(const DfQ8Act * __restrict__ xp, uint32_t q_off) {
    // Force address into VGPR with empty asm so LLVM emits compiler-tracked global_load_b128 (V$, NOT s_load K$!)
    // with automatic vmcnt dependency tracking and zero risk of unwaited raw inline-asm loads!
    uintptr_t addr = reinterpret_cast<uintptr_t>(xp);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(addr));
#endif
    const char * p = reinterpret_cast<const char *>(addr);
    DfQ8ActHalf out;
    out.q = *reinterpret_cast<const uint4 *>(p + q_off);
    out.scale = *reinterpret_cast<const float *>(p + 32);
    return out;
}

__device__ __forceinline__ DfQ8ActUni df_load_q8_act_full_vgpr(const DfQ8Act * __restrict__ xp) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(xp);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(addr));
#endif
    const char * p = reinterpret_cast<const char *>(addr);
    DfQ8ActUni out;
    out.q0 = *reinterpret_cast<const uint4 *>(p);
    out.q1 = *reinterpret_cast<const uint4 *>(p + 16);
    out.scale = *reinterpret_cast<const float *>(p + 32);
    const uint32_t sums_u = *reinterpret_cast<const uint32_t *>(p + 36);
    out.sum_lo = static_cast<int16_t>(sums_u & 0xFFFFu);
    out.sum_hi = static_cast<int16_t>(sums_u >> 16);
    return out;
}

__device__ __forceinline__ float df_eval_q8_half_dot_f(
        const uint4 & v, float wsf, float xs, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
    int32_t acc = df_sdot4(v.x, x0, 0);
    acc = df_sdot4(v.y, x1, acc);
    acc = df_sdot4(v.z, x2, acc);
    acc = df_sdot4(v.w, x3, acc);
    return float(acc) * (wsf * xs);
}

struct DfUnpackedQ4 {
    uint32_t lo0, lo1, lo2, lo3;
    uint32_t hi0, hi1, hi2, hi3;
    float sc_lo, sc_hi;
};

__device__ __forceinline__ DfUnpackedQ4 df_unpack_q4(const uint4 & v, const __half2 & sc) {
    const float2 sf = __half22float2(sc);
    return {
        v.x & 0x0F0F0F0Fu, v.y & 0x0F0F0F0Fu, v.z & 0x0F0F0F0Fu, v.w & 0x0F0F0F0Fu,
        (v.x >> 4) & 0x0F0F0F0Fu, (v.y >> 4) & 0x0F0F0F0Fu, (v.z >> 4) & 0x0F0F0F0Fu, (v.w >> 4) & 0x0F0F0F0Fu,
        sf.x, sf.y
    };
}

__device__ __forceinline__ float df_eval_q4_dot(const DfUnpackedQ4 & u, const DfQ8ActUni & x) {
    int32_t a_lo = df_sdot4(u.lo0, x.q0.x, 0);
    int32_t a_hi = df_sdot4(u.hi0, x.q1.x, 0);
    a_lo = df_sdot4(u.lo1, x.q0.y, a_lo);
    a_hi = df_sdot4(u.hi1, x.q1.y, a_hi);
    a_lo = df_sdot4(u.lo2, x.q0.z, a_lo);
    a_hi = df_sdot4(u.hi2, x.q1.z, a_hi);
    a_lo = df_sdot4(u.lo3, x.q0.w, a_lo);
    a_hi = df_sdot4(u.hi3, x.q1.w, a_hi);
    return fmaf(float(a_lo - 8 * int(x.sum_lo)), u.sc_lo,
                float(a_hi - 8 * int(x.sum_hi)) * u.sc_hi) * x.scale;
}

// ---------------------------------------------------------------------------
// 1. Fast GPU Load-Time Quantizers & Repackers (Q8Tile16, DfQ4Tile16, DfQ8Row256)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_quantize_bf16_to_q8tile16_kernel(
        const uint16_t * __restrict__ src, Q8Tile16 * __restrict__ dst, int rows, int k_blocks) {
    const int kb = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cols = k_blocks * 32;
    Q8Tile16 & out = dst[size_t(m_tile) * k_blocks + kb];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = wave_id * 4 + j;
        const int row = m_tile * 16 + r;
        float f = 0.0f;
        if (row < rows) {
            f = df_bf16_to_f32(src[size_t(row) * cols + kb * 32 + lane]);
        }
        float amax = fabsf(f);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = __float2int_rn(f * inv);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        const uint32_t b0 = uint32_t(qi) & 0xFFu;
        const uint32_t b1 = (__shfl_xor(qi, 1, 32) & 0xFFu) << 8;
        const uint32_t b2 = (__shfl_xor(qi, 2, 32) & 0xFFu) << 16;
        const uint32_t b3 = (__shfl_xor(qi, 3, 32) & 0xFFu) << 24;
        if ((lane & 3) == 0) {
            out.values[r][lane >> 2] = b0 | b1 | b2 | b3;
        }
        if (lane == 0) {
            out.scales[r] = __float2half(sc);
        }
    }
}

__device__ __forceinline__ void df_pack_row32_to_q4tile16(
        float f, int lane, int r, DfQ4Tile16 & out) {
    // Group-16 symmetric quantization: lanes 0..15 = lo16, lanes 16..31 = hi16
    float amax = fabsf(f);
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    const float sc = amax * (1.0f / 7.0f);
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int qi = __float2int_rn(f * inv);
    qi = qi < -7 ? -7 : (qi > 7 ? 7 : qi);
    const uint32_t u4 = uint32_t(qi + 8); // [1..15]
    const uint32_t u4_hi = __shfl_xor(u4, 16, 32);
    const uint32_t byte_v = (u4 & 0xFu) | ((u4_hi & 0xFu) << 4);
    const uint32_t b0 = byte_v;
    const uint32_t b1 = __shfl_xor(byte_v, 1, 32) << 8;
    const uint32_t b2 = __shfl_xor(byte_v, 2, 32) << 16;
    const uint32_t b3 = __shfl_xor(byte_v, 3, 32) << 24;
    if (lane < 16 && (lane & 3) == 0) {
        out.values[r][lane >> 2] = b0 | b1 | b2 | b3;
    }
    const float sc_hi = __shfl_xor(sc, 16, 32);
    if (lane == 0) {
        out.scales[r] = __floats2half2_rn(sc, sc_hi);
    }
}

__global__ __launch_bounds__(128) void df_quantize_bf16_to_q4tile16_kernel(
        const uint16_t * __restrict__ src, DfQ4Tile16 * __restrict__ dst, int rows, int k_blocks) {
    const int kb = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cols = k_blocks * 32;
    DfQ4Tile16 & out = dst[size_t(m_tile) * k_blocks + kb];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = wave_id * 4 + j;
        const int row = m_tile * 16 + r;
        float f = 0.0f;
        if (row < rows) {
            f = df_bf16_to_f32(src[size_t(row) * cols + kb * 32 + lane]);
        }
        df_pack_row32_to_q4tile16(f, lane, r, out);
    }
}

__global__ __launch_bounds__(128) void df_repack_q8tile16_to_q4tile16_kernel(
        const Q8Tile16 * __restrict__ src, DfQ4Tile16 * __restrict__ dst, int rows, int k_blocks) {
    const int kb = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const Q8Tile16 & in = src[size_t(m_tile) * k_blocks + kb];
    DfQ4Tile16 & out = dst[size_t(m_tile) * k_blocks + kb];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = wave_id * 4 + j;
        const int row = m_tile * 16 + r;
        float f = 0.0f;
        if (row < rows) {
            const uint32_t word = in.values[r][lane >> 2];
            const int8_t qv = static_cast<int8_t>((word >> ((lane & 3) * 8)) & 0xFFu);
            f = float(qv) * __half2float(in.scales[r]);
        }
        df_pack_row32_to_q4tile16(f, lane, r, out);
    }
}

__global__ __launch_bounds__(256) void df_quantize_bf16_to_q8row256_kernel(
        const uint16_t * __restrict__ src, DfQ8Row256 * __restrict__ dst, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x; // 0..255
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const float v = df_bf16_to_f32(src[size_t(row) * df_sel_rank + tid]);
    float amax = df_wave_max(fabsf(v));
    __shared__ float s_max[8];
    if (lane == 0) s_max[wave_id] = amax;
    df_lds_sync();
    __shared__ float s_gmax;
    if (wave_id == 0) {
        float gm = (lane < 8) ? s_max[lane] : 0.0f;
        gm = df_wave_max(gm);
        if (lane == 0) s_gmax = gm;
    }
    df_lds_sync();
    const float gmax = s_gmax;
    const float sc = gmax * (1.0f / 127.0f);
    const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    const uint32_t b0 = uint32_t(qi) & 0xFFu;
    const uint32_t b1 = (__shfl_xor(qi, 1, 32) & 0xFFu) << 8;
    const uint32_t b2 = (__shfl_xor(qi, 2, 32) & 0xFFu) << 16;
    const uint32_t b3 = (__shfl_xor(qi, 3, 32) & 0xFFu) << 24;
    if ((tid & 3) == 0) {
        dst[row].q[tid >> 2] = b0 | b1 | b2 | b3;
    }
    if (tid == 0) {
        dst[row].scale = __float2half_rn(sc);
        dst[row].pad = 0u;
    }
}

// ---------------------------------------------------------------------------
// 2. Embedding + RMSNorm + Row Quantization + Grouped Dynamic Causal Conv
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void df_embed_block_kernel(
        const Q8 * __restrict__ emb, const float * __restrict__ emb_norm,
        const DfStepParams * __restrict__ step, int anchor_imm, float * __restrict__ dst) {
    const int anchor_token = step ? step->anchor_token : anchor_imm;
    const int t = blockIdx.x; // 0..7
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int raw_tok = (t == 0) ? anchor_token : df_mask_token;
    const int tok = (raw_tok >= 0 && raw_tok < 201024) ? raw_tok : 0;
    constexpr int k_blocks = df_width / 32; // 72
    const Q8 * __restrict__ row = emb + size_t(tok) * k_blocks;
    float * __restrict__ out = dst + size_t(t) * df_width;

    __shared__ float s_red[8];
    float sq = 0.0f;
    for (int kb = wave_id; kb < k_blocks; kb += 8) {
        const float v = __half2float(row[kb].scale) * float(row[kb].values[lane]);
        out[kb * 32 + lane] = v;
        sq = fmaf(v, v, sq);
    }
    sq = df_wave_sum(sq);
    if (lane == 0) s_red[wave_id] = sq;
    df_lds_sync();
    __shared__ float s_inv;
    if (wave_id == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = df_wave_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / float(df_width) + df_eps);
    }
    df_lds_sync();
    const float inv = s_inv;
    for (int i = tid; i < df_width; i += 256) {
        out[i] = out[i] * inv * emb_norm[i];
    }
}

__global__ __launch_bounds__(256) void df_quantize_rows_q8_kernel(
        const float * __restrict__ src_imm, const DfStepParams * __restrict__ step,
        DfQ8Act * __restrict__ dst, int rows, int cols) {
    const int eff_rows = step ? step->accepted : rows;
    const int row = blockIdx.y;
    const int k_blocks = cols >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x * 8 + wave_id;
    if (row >= eff_rows || kb >= k_blocks) return;
    const float * __restrict__ src = step ? step->d_aux_ptr : src_imm;
    const float v = src[size_t(row) * cols + kb * 32 + lane];
    df_quantize_wave_q8(v, dst[size_t(row) * k_blocks + kb], lane);
}

template<bool WriteF32, bool WriteQ8>
__global__ __launch_bounds__(256) void df_rmsnorm_kernel(
        const float * __restrict__ src, const float * __restrict__ gamma,
        float * __restrict__ dst_f32, DfQ8Act * __restrict__ dst_q8, int dim,
        const DfStepParams * __restrict__ step = nullptr) {
    const int row = blockIdx.x;
    if (step && row >= step->accepted) return;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int k_blocks = dim >> 5;
    const float * __restrict__ in = src + size_t(row) * dim;

    __shared__ float s_red[8];
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = in[i];
        sq = fmaf(v, v, sq);
    }
    sq = df_wave_sum(sq);
    if (lane == 0) s_red[wave_id] = sq;
    df_lds_sync();
    __shared__ float s_inv;
    if (wave_id == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = df_wave_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / float(dim) + df_eps);
    }
    df_lds_sync();
    const float inv = s_inv;

    for (int kb = wave_id; kb < k_blocks; kb += 8) {
        const int i = kb * 32 + lane;
        const float y = in[i] * inv * gamma[i];
        if constexpr (WriteF32) dst_f32[size_t(row) * dim + i] = y;
        if constexpr (WriteQ8) df_quantize_wave_q8(y, dst_q8[size_t(row) * k_blocks + kb], lane);
    }
}

template<bool IsFinish>
__global__ __launch_bounds__(256) void df_grouped_conv_kernel(
        const float * __restrict__ x, const float * __restrict__ dyn,
        const float * __restrict__ base_kernel,
        float * __restrict__ res_inout, DfQ8Act * __restrict__ dst_q8) {
    // Grid: dim3(9, BlockSize) -> 72..108 blocks (9x CU utilization, 1 kb/wave, 0 serial loop!)
    const int t = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int k_blocks = df_width / 32; // 72
    const int kb = blockIdx.x * 8 + wave_id;
    if (kb >= k_blocks) return;
    const float * __restrict__ base0 = base_kernel + (IsFinish ? (2 * df_width) : 0);
    const float * __restrict__ base1 = base0 + df_width;
    const float * __restrict__ dyn_t = dyn + size_t(t) * df_conv_out + (IsFinish ? (2 * df_conv_groups) : 0);
    const float * __restrict__ x_cur = x + size_t(t) * df_width;
    const float * __restrict__ x_prev = (t > 0) ? (x + size_t(t - 1) * df_width) : nullptr;

    const int i = kb * 32 + lane;
    const int grp = i >> 4;
    const float c0 = base0[i] + dyn_t[grp];
    float y = c0 * x_cur[i];
    if (t > 0) {
        const float c1 = base1[i] + dyn_t[df_conv_groups + grp];
        y = fmaf(c1, x_prev[i], y);
    }
    if constexpr (IsFinish) {
        res_inout[size_t(t) * df_width + i] += y;
    } else {
        df_quantize_wave_q8(y, dst_q8[size_t(t) * k_blocks + kb], lane);
    }
}

// Fused grouped_conv(finish) + residual + RMSNorm + Q8 quantize (-10 launches/barriers & -10 sc->h VRAM roundtrips!)
template<bool WriteF32, bool SkipRow0>
__global__ __launch_bounds__(256) void df_grouped_conv_finish_rmsnorm_kernel(
        const float * __restrict__ x, const float * __restrict__ dyn,
        const float * __restrict__ base_kernel, float * __restrict__ res_inout,
        const float * __restrict__ gamma, float * __restrict__ dst_f32,
        DfQ8Act * __restrict__ dst_q8) {
    const int t = blockIdx.x;
    if constexpr (SkipRow0) {
        if (t == 0) return;
    }
    const int out_row = SkipRow0 ? (t - 1) : t;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int k_blocks = df_width / 32; // 72 (9 chunks per wave!)
    const float * __restrict__ base0 = base_kernel + 2 * df_width;
    const float * __restrict__ base1 = base0 + df_width;
    const float * __restrict__ dyn_t = dyn + size_t(t) * df_conv_out + 2 * df_conv_groups;
    const float * __restrict__ x_cur = x + size_t(t) * df_width;
    const float * __restrict__ x_prev = (t > 0) ? (x + size_t(t - 1) * df_width) : nullptr;
    float * __restrict__ h_row = res_inout + size_t(t) * df_width;

    __shared__ float s_red[8];
    __shared__ float s_inv;
    float h_vals[9];
    float sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        const int kb = wave_id + r * 8;
        const int i = kb * 32 + lane;
        const int grp = i >> 4;
        const float c0 = base0[i] + dyn_t[grp];
        float y = c0 * x_cur[i];
        if (t > 0) {
            const float c1 = base1[i] + dyn_t[df_conv_groups + grp];
            y = fmaf(c1, x_prev[i], y);
        }
        const float hv = h_row[i] + y;
        if constexpr (!SkipRow0) {
            h_row[i] = hv;
        }
        h_vals[r] = hv;
        sq = fmaf(hv, hv, sq);
    }
    sq = df_wave_sum(sq);
    if (lane == 0) s_red[wave_id] = sq;
    df_lds_sync();
    if (wave_id == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = df_wave_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / float(df_width) + df_eps);
    }
    df_lds_sync();
    const float inv = s_inv;

    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        const int kb = wave_id + r * 8;
        const int i = kb * 32 + lane;
        const float y = h_vals[r] * inv * gamma[i];
        if constexpr (WriteF32) dst_f32[size_t(out_row) * df_width + i] = y;
        df_quantize_wave_q8(y, dst_q8[size_t(out_row) * k_blocks + kb], lane);
    }
}

// ---------------------------------------------------------------------------
// 3. Fast Multi-Token Q8Tile16 & DfQ4Tile16 Dense GEMM + Fused SwiGLU MLP
// ---------------------------------------------------------------------------
struct DfProjOp {
    const void * weights;
    const DfQ8Act * xq;
    float * y;
    int in_blocks;
    int rows;
    int m_tile_start;
    int m_tile_count;
};

struct DfProjBatch {
    DfProjOp op[10];
    int count;
    int total_m_tiles;
    void add(const void * w, const DfQ8Act * xq, float * y, int in_dim, int rows) {
        const int mt = (rows + 15) >> 4;
        op[count++] = {w, xq, y, in_dim >> 5, rows, total_m_tiles, mt};
        total_m_tiles += mt;
    }
};

template<int B, bool ExactB = true>
__global__ __launch_bounds__(128) void df_gemm_q8_tile16_kernel(
        DfProjBatch batch, int actual_b, const DfStepParams * __restrict__ step = nullptr, int row_off = 0) {
    const int eff_b = ExactB ? B : (step ? max(0, min(B, step->accepted - row_off)) : actual_b);
    if constexpr (!ExactB) {
        if (eff_b <= 0) return;
    }
    const int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count && bid >= batch.op[op_idx].m_tile_start + batch.op[op_idx].m_tile_count) {
        ++op_idx;
    }
    const DfProjOp & o = batch.op[op_idx];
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
    const Q8Tile16 * __restrict__ tiles = static_cast<const Q8Tile16 *>(o.weights) + size_t(m_tile) * k_blocks;
    const uint32_t v_off = uint32_t(lane) * 16u;
    const uint32_t s_off = 512u + uint32_t(r) * 2u;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    uint4 v_cur;
    __half ws_cur;
    df_load_q8_tile16<false>(tiles + ks, v_off, s_off, v_cur, ws_cur);
    for (int kb = ks; kb < k_blocks; kb += 4) {
        uint4 v_nxt;
        __half ws_nxt;
        const int next_kb = kb + 4;
        if (next_kb < k_blocks) {
            df_load_q8_tile16<false>(tiles + next_kb, v_off, s_off, v_nxt, ws_nxt);
        }
        const float wsf = __half2float(ws_cur);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (ExactB || t < eff_b) {
                const DfQ8ActUni xu = df_load_q8_act_uni(o.xq + size_t(t) * k_blocks + kb);
                const uint4 xh = hq ? xu.q1 : xu.q0;
                acc[t] += df_eval_q8_half_dot_f(v_cur, wsf, xu.scale, xh.x, xh.y, xh.z, xh.w);
            }
        }
        v_cur = v_nxt;
        ws_cur = ws_nxt;
    }

    __shared__ float partials[B][4][16];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float s = df_wave_xor1_add(acc[t]);
        if (hq == 0) partials[t][ks][r] = s;
    }
    df_lds_sync();
    if (wave_id == 0 && hq == 0 && row < o.rows) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (ExactB || t < eff_b) {
                o.y[size_t(t) * o.rows + row] =
                    (partials[t][0][r] + partials[t][1][r]) + (partials[t][2][r] + partials[t][3][r]);
            }
        }
    }
}

// 8-way K-split DfQ4Tile16 multi-token GEMM (256 threads = 8 waves, 32 rows/block, 100% wave-uniform K$ activation broadcast!)
template<int B, bool ExactB = true>
__global__ __launch_bounds__(256) void df_gemm_q4_tile16_kernel(
        DfProjBatch batch, int actual_b, const DfStepParams * __restrict__ step = nullptr, int row_off = 0) {
    const int eff_b = ExactB ? B : (step ? max(0, min(B, step->accepted - row_off)) : actual_b);
    if constexpr (!ExactB) {
        if (eff_b <= 0) return;
    }
    const int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count && bid >= batch.op[op_idx].m_tile_start + batch.op[op_idx].m_tile_count) {
        ++op_idx;
    }
    const DfProjOp & o = batch.op[op_idx];
    const int m_tile32 = bid - o.m_tile_start;
    const int wave_id = threadIdx.x >> 5; // 0..7
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31; // 0..31
    const int sub = lane >> 4;         // 0..1 (2 adjacent DfQ4Tile16 tiles = 32 rows!)
    const int r = lane & 15;           // 0..15
    const int m_tile = m_tile32 * 2 + sub;
    const int row = (m_tile << 4) + r;
    const bool tile_valid = ((m_tile << 4) < o.rows);
    const int k_blocks = o.in_blocks;
    const DfQ4Tile16 * __restrict__ tiles = static_cast<const DfQ4Tile16 *>(o.weights)
        + size_t(tile_valid ? m_tile : (m_tile32 * 2)) * k_blocks;
    const uint32_t v_off = uint32_t(r) * 16u;
    const uint32_t s_off = 256u + uint32_t(r) * 4u;

    float acc[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    if (ks < k_blocks) {
        uint4 v_cur;
        __half2 sc_cur;
        df_load_q4_tile16<false>(tiles + ks, v_off, s_off, v_cur, sc_cur);
        for (int kb = ks; kb < k_blocks; kb += 8) {
            uint4 v_nxt;
            __half2 sc_nxt;
            const int next_kb = kb + 8;
            if (next_kb < k_blocks) {
                df_load_q4_tile16<false>(tiles + next_kb, v_off, s_off, v_nxt, sc_nxt);
            }
            const DfUnpackedQ4 u = df_unpack_q4(v_cur, sc_cur);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                if (ExactB || t < eff_b) {
                    const DfQ8ActUni xv = df_load_q8_act_uni(o.xq + size_t(t) * k_blocks + kb);
                    acc[t] += df_eval_q4_dot(u, xv);
                }
            }
            v_cur = v_nxt;
            sc_cur = sc_nxt;
        }
    }

    __shared__ float partials[B][8][32];
    #pragma unroll
    for (int t = 0; t < B; ++t) partials[t][ks][lane] = acc[t];
    df_lds_sync();
    if (wave_id == 0 && row < o.rows) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            if (ExactB || t < eff_b) {
                const float s0 = (partials[t][0][lane] + partials[t][1][lane]) + (partials[t][2][lane] + partials[t][3][lane]);
                const float s1 = (partials[t][4][lane] + partials[t][5][lane]) + (partials[t][6][lane] + partials[t][7][lane]);
                o.y[size_t(t) * o.rows + row] = s0 + s1;
            }
        }
    }
}

template<int BlockSize>
__global__ __launch_bounds__(256) void df_mlp_gate_up_swiglu_q8_kernel(
        const Q8Tile16 * __restrict__ gate_w, const Q8Tile16 * __restrict__ up_w,
        const DfQ8Act * __restrict__ xq, DfQ8Act * __restrict__ hidden_q8) {
    const int m_tile32 = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int is_up = wave_id >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id & 3);
#else
    const int ks = wave_id & 3;
#endif
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 4;
    const int r = lane & 15;
    constexpr int k_blocks = df_width / 32; // 72
    const Q8Tile16 * __restrict__ base = (is_up ? up_w : gate_w)
        + size_t(m_tile32 * 2 + sub) * k_blocks;

    float acc[BlockSize]{};
    const uint32_t v_off0 = uint32_t(r) * 32u;
    const uint32_t v_off1 = v_off0 + 16u;
    const uint32_t s_off = 512u + uint32_t(r) * 2u;

    const char * tp0 = reinterpret_cast<const char *>(base + ks);
    uint4 w0_cur = *reinterpret_cast<const uint4 *>(tp0 + v_off0);
    uint4 w1_cur = *reinterpret_cast<const uint4 *>(tp0 + v_off1);
    __half ws_cur = *reinterpret_cast<const __half *>(tp0 + s_off);
    for (int kb = ks; kb < k_blocks; kb += 4) {
        uint4 w0_nxt, w1_nxt;
        __half ws_nxt;
        const int next_kb = kb + 4;
        if (next_kb < k_blocks) {
            const char * tpn = reinterpret_cast<const char *>(base + next_kb);
            w0_nxt = *reinterpret_cast<const uint4 *>(tpn + v_off0);
            w1_nxt = *reinterpret_cast<const uint4 *>(tpn + v_off1);
            ws_nxt = *reinterpret_cast<const __half *>(tpn + s_off);
        }
        const float wsf = __half2float(ws_cur);
        #pragma unroll
        for (int t = 0; t < BlockSize; ++t) {
            const DfQ8ActUni xv = df_load_q8_act_uni(xq + size_t(t) * k_blocks + kb);
            int32_t a = df_sdot4(w0_cur.x, xv.q0.x, 0);
            a = df_sdot4(w0_cur.y, xv.q0.y, a);
            a = df_sdot4(w0_cur.z, xv.q0.z, a);
            a = df_sdot4(w0_cur.w, xv.q0.w, a);
            a = df_sdot4(w1_cur.x, xv.q1.x, a);
            a = df_sdot4(w1_cur.y, xv.q1.y, a);
            a = df_sdot4(w1_cur.z, xv.q1.z, a);
            a = df_sdot4(w1_cur.w, xv.q1.w, a);
            acc[t] = fmaf(float(a), wsf * xv.scale, acc[t]);
        }
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        ws_cur = ws_nxt;
    }

    __shared__ float partials[BlockSize][2][4][32];
    #pragma unroll
    for (int t = 0; t < BlockSize; ++t) partials[t][is_up][ks][lane] = acc[t];
    df_lds_sync();

    #pragma unroll
    for (int t = wave_id; t < BlockSize; t += 8) {
        const float gv = (partials[t][0][0][lane] + partials[t][0][1][lane])
                       + (partials[t][0][2][lane] + partials[t][0][3][lane]);
        const float uv = (partials[t][1][0][lane] + partials[t][1][1][lane])
                       + (partials[t][1][2][lane] + partials[t][1][3][lane]);
        const float g_clamped = fminf(fmaxf(gv, -80.0f), 80.0f);
        const float silu_g = gv / (1.0f + __expf(-g_clamped));
        df_quantize_wave_q8(silu_g * uv, hidden_q8[size_t(t) * (df_mlp_inter / 32) + m_tile32], lane);
    }
}

template<int BlockSize>
__global__ __launch_bounds__(256) void df_mlp_gate_up_swiglu_q4_kernel(
        const DfQ4Tile16 * __restrict__ gate_w, const DfQ4Tile16 * __restrict__ up_w,
        const DfQ8Act * __restrict__ xq, DfQ8Act * __restrict__ hidden_q8) {
    const int m_tile32 = blockIdx.x; // 0..215 (32 rows = 2 DfQ4Tile16s per block!)
    const int wave_id = threadIdx.x >> 5;
    const int is_up = wave_id >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id & 3);
#else
    const int ks = wave_id & 3;
#endif
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 4;
    const int r = lane & 15;
    constexpr int k_blocks = df_width / 32; // 72
    const DfQ4Tile16 * __restrict__ base = (is_up ? up_w : gate_w)
        + size_t(m_tile32 * 2 + sub) * k_blocks;

    float acc[BlockSize]{};
    const uint32_t v_off = uint32_t(r) * 16u;
    const uint32_t s_off = 256u + uint32_t(r) * 4u;

    uint4 v_cur;
    __half2 sc_cur;
    df_load_q4_tile16<false>(base + ks, v_off, s_off, v_cur, sc_cur);
    for (int kb = ks; kb < k_blocks; kb += 4) {
        uint4 v_nxt;
        __half2 sc_nxt;
        const int next_kb = kb + 4;
        if (next_kb < k_blocks) {
            df_load_q4_tile16<false>(base + next_kb, v_off, s_off, v_nxt, sc_nxt);
        }
        const DfUnpackedQ4 u = df_unpack_q4(v_cur, sc_cur);
        #pragma unroll
        for (int t = 0; t < BlockSize; ++t) {
            const DfQ8ActUni xv = df_load_q8_act_uni(xq + size_t(t) * k_blocks + kb);
            acc[t] += df_eval_q4_dot(u, xv);
        }
        v_cur = v_nxt;
        sc_cur = sc_nxt;
    }

    __shared__ float partials[BlockSize][2][4][32];
    #pragma unroll
    for (int t = 0; t < BlockSize; ++t) partials[t][is_up][ks][lane] = acc[t];
    df_lds_sync();

    #pragma unroll
    for (int t = wave_id; t < BlockSize; t += 8) {
        const float gv = (partials[t][0][0][lane] + partials[t][0][1][lane])
                       + (partials[t][0][2][lane] + partials[t][0][3][lane]);
        const float uv = (partials[t][1][0][lane] + partials[t][1][1][lane])
                       + (partials[t][1][2][lane] + partials[t][1][3][lane]);
        const float g_clamped = fminf(fmaxf(gv, -80.0f), 80.0f);
        const float silu_g = gv / (1.0f + __expf(-g_clamped));
        df_quantize_wave_q8(silu_g * uv, hidden_q8[size_t(t) * (df_mlp_inter / 32) + m_tile32], lane);
    }
}

// Native RDNA3 INT8 WMMA Q8Tile16 multi-token GEMM (B <= 16, KWaves in {4, 8}, dynamic dev_step ingest, Priv=0!)
template<int B, bool ExactB = true, int KWaves = 4>
__global__ __launch_bounds__(KWaves * 32) void df_gemm_q8_tile16_wmma_kernel(
        DfProjBatch batch, int actual_b = B, const DfStepParams * __restrict__ step = nullptr, int row_off = 0) {
    const int eff_b = ExactB ? B : (step ? max(0, min(B, step->accepted - row_off)) : actual_b);
    if constexpr (!ExactB) {
        if (eff_b <= 0) return;
    }
    const int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count && bid >= batch.op[op_idx].m_tile_start + batch.op[op_idx].m_tile_count) {
        ++op_idx;
    }
    const DfProjOp & o = batch.op[op_idx];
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
    const Q8Tile16 * __restrict__ tiles = static_cast<const Q8Tile16 *>(o.weights) + size_t(m_tile) * k_blocks;
    const uint32_t v_off = uint32_t(a_lane) * 32u + uint32_t(half_wave) * 16u;
    const uint32_t s_off = 512u + uint32_t(a_lane) * 2u;

    constexpr int n_pairs = (B + 1) / 2;
    float acc[n_pairs]{};

    if (ks < k_blocks) {
        uint4 wA, wB;
        __half wsA, wsB;
        df_load_q8_tile16<true>(tiles + ks, v_off, s_off, wA, wsA);
        const bool has_b = (ks + KWaves < k_blocks);
        if (has_b) df_load_q8_tile16<true>(tiles + ks + KWaves, v_off, s_off, wB, wsB);
        for (int kb = ks; kb < k_blocks; kb += KWaves) {
            uint4 wC;
            __half wsC;
            const int kb2 = kb + 2 * KWaves;
            if (kb2 < k_blocks) {
                df_load_q8_tile16<true>(tiles + kb2, v_off, s_off, wC, wsC);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            DfI8Frag b_lo, b_hi;
            df_swap_halfwave_i8(wA, half_wave, b_lo, b_hi);
            const float sw = __half2float(wsA);

            uint4 x_mine{0u, 0u, 0u, 0u};
            float xs_mine = 0.0f;
            if (a_lane < eff_b) {
                const DfQ8Act * __restrict__ xp = o.xq + size_t(a_lane) * k_blocks + kb;
                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                xs_mine = xp->scale;
            }
            DfI8Frag a_lo, a_hi;
            df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
            DfI32Acc iacc{};
            iacc = df_wmma_i8(a_lo, b_lo, iacc);
            iacc = df_wmma_i8(a_hi, b_hi, iacc);
            #pragma unroll
            for (int i = 0; i < n_pairs; ++i) {
                const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                acc[i] = fmaf(float(iacc[i]) * sw, sa, acc[i]);
            }
            wA = wB; wsA = wsB;
            wB = wC; wsB = wsC;
        }
    }

    __shared__ float partials[KWaves][n_pairs * 2][17];
    #pragma unroll
    for (int i = 0; i < n_pairs; ++i) {
        partials[ks][2 * i + half_wave][a_lane] = acc[i];
    }
    df_lds_sync();

    const int r_out = (m_tile << 4) + a_lane;
    if (r_out < o.rows) {
        if constexpr (KWaves == 8) {
            const int tl = wave_id * 2 + half_wave;
            if (tl < eff_b) {
                const float s0 = (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                               + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                const float s1 = (partials[4][tl][a_lane] + partials[5][tl][a_lane])
                               + (partials[6][tl][a_lane] + partials[7][tl][a_lane]);
                o.y[size_t(tl) * o.rows + r_out] = s0 + s1;
            }
        } else {
            const int tl0 = wave_id * 2 + half_wave;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int tl = tl0 + p * 8;
                if (tl < eff_b) {
                    o.y[size_t(tl) * o.rows + r_out] =
                        (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                      + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                }
            }
        }
    }
}

// 2-M-Tile (32 rows/block) RDNA3 INT8 WMMA Q8Tile16 GEMM (halves xq reads, eliminates 144->72 tail wave on o_proj/down_proj/fc!)
template<int B, bool ExactB = true, int KWaves = 8>
__global__ __launch_bounds__(KWaves * 32, 32 / KWaves) void df_gemm_q8_tile16_wmma_m32_kernel(
        DfProjBatch batch, int actual_b = B, const DfStepParams * __restrict__ step = nullptr, int row_off = 0) {
    const int eff_b = ExactB ? B : (step ? max(0, min(B, step->accepted - row_off)) : actual_b);
    if constexpr (!ExactB) {
        if (eff_b <= 0) return;
    }
    int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count) {
        const int pairs = (batch.op[op_idx].m_tile_count + 1) >> 1;
        if (bid < pairs) break;
        bid -= pairs;
        ++op_idx;
    }
    const DfProjOp & o = batch.op[op_idx];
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
    const Q8Tile16 * __restrict__ tiles0 = static_cast<const Q8Tile16 *>(o.weights) + size_t(m0) * k_blocks;
    const Q8Tile16 * __restrict__ tiles1 = static_cast<const Q8Tile16 *>(o.weights) + size_t(has_m1 ? m1 : m0) * k_blocks;
    const uint32_t v_off = uint32_t(a_lane) * 32u + uint32_t(half_wave) * 16u;
    const uint32_t s_off = 512u + uint32_t(a_lane) * 2u;

    constexpr int n_pairs = (B + 1) / 2;
    float acc0[n_pairs]{};
    float acc1[n_pairs]{};

    if (ks < k_blocks) {
        uint4 w0_cur, w1_cur;
        __half ws0_cur, ws1_cur;
        df_load_q8_tile16<true>(tiles0 + ks, v_off, s_off, w0_cur, ws0_cur);
        if (has_m1) df_load_q8_tile16<true>(tiles1 + ks, v_off, s_off, w1_cur, ws1_cur);

        for (int kb = ks; kb < k_blocks; kb += KWaves) {
            uint4 w0_nxt, w1_nxt;
            __half ws0_nxt, ws1_nxt;
            const int next_kb = kb + KWaves;
            if (next_kb < k_blocks) {
                df_load_q8_tile16<true>(tiles0 + next_kb, v_off, s_off, w0_nxt, ws0_nxt);
                if (has_m1) df_load_q8_tile16<true>(tiles1 + next_kb, v_off, s_off, w1_nxt, ws1_nxt);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            uint4 x_mine{0u, 0u, 0u, 0u};
            float xs_mine = 0.0f;
            if (a_lane < eff_b) {
                const DfQ8Act * __restrict__ xp = o.xq + size_t(a_lane) * k_blocks + kb;
                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                xs_mine = xp->scale;
            }
            DfI8Frag a_lo, a_hi;
            df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

            {
                DfI8Frag b0_lo, b0_hi;
                df_swap_halfwave_i8(w0_cur, half_wave, b0_lo, b0_hi);
                const float sw0 = __half2float(ws0_cur);
                DfI32Acc iacc0{};
                iacc0 = df_wmma_i8(a_lo, b0_lo, iacc0);
                iacc0 = df_wmma_i8(a_hi, b0_hi, iacc0);
                #pragma unroll
                for (int i = 0; i < n_pairs; ++i) {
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
                DfI8Frag b1_lo, b1_hi;
                df_swap_halfwave_i8(w1_cur, half_wave, b1_lo, b1_hi);
                const float sw1 = __half2float(ws1_cur);
                DfI32Acc iacc1{};
                iacc1 = df_wmma_i8(a_lo, b1_lo, iacc1);
                iacc1 = df_wmma_i8(a_hi, b1_hi, iacc1);
                #pragma unroll
                for (int i = 0; i < n_pairs; ++i) {
                    const float sa = __shfl(xs_m1, 2 * i + half_wave, 32);
                    acc1[i] = fmaf(float(iacc1[i]) * sw1, sa, acc1[i]);
                }
                w1_cur = w1_nxt; ws1_cur = ws1_nxt;
            }
        }
    }

    __shared__ float partials[KWaves][n_pairs * 2][17];
    auto emit_tile = [&](int m_t, const float (&ac)[n_pairs]) {
        #pragma unroll
        for (int i = 0; i < n_pairs; ++i) partials[ks][2 * i + half_wave][a_lane] = ac[i];
        df_lds_sync();
        const int r_out = (m_t << 4) + a_lane;
        if (r_out < o.rows) {
            if constexpr (KWaves == 8) {
                const int tl = wave_id * 2 + half_wave;
                if (tl < eff_b) {
                    const float s0 = (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                                   + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                    const float s1 = (partials[4][tl][a_lane] + partials[5][tl][a_lane])
                                   + (partials[6][tl][a_lane] + partials[7][tl][a_lane]);
                    o.y[size_t(tl) * o.rows + r_out] = s0 + s1;
                }
            } else {
                const int tl0 = wave_id * 2 + half_wave;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int tl = tl0 + p * 8;
                    if (tl < eff_b) {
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
        df_lds_sync();
        emit_tile(m1, acc1);
    }
}

// Native RDNA3 INT8 WMMA Fused Gate+Up+SwiGLU+Q8Quant Q8Tile16 MLP (BlockSize <= 16, dual-tile shared xq, Priv=0!)
template<int BlockSize>
__global__ __launch_bounds__(256) void df_mlp_gate_up_swiglu_q8_wmma_kernel(
        const Q8Tile16 * __restrict__ gate_w, const Q8Tile16 * __restrict__ up_w,
        const DfQ8Act * __restrict__ xq, DfQ8Act * __restrict__ hidden_q8) {
    const int m_tile32 = blockIdx.x; // 0..215 (32 rows = 2 sub-tiles of 16 processed together!)
    const int wave_id = threadIdx.x >> 5;
    const int is_up = wave_id >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id & 3);
#else
    const int ks = wave_id & 3;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    constexpr int k_blocks = df_width / 32; // 72
    constexpr int n_pairs = (BlockSize + 1) / 2;
    const uint32_t v_off = uint32_t(a_lane) * 32u + uint32_t(half_wave) * 16u;
    const uint32_t s_off = 512u + uint32_t(a_lane) * 2u;

    __shared__ float partials[2][4][n_pairs * 2][17];
    __shared__ float s_gu[2][BlockSize][32];

    const Q8Tile16 * __restrict__ base0 = (is_up ? up_w : gate_w) + size_t(m_tile32 * 2) * k_blocks;
    const Q8Tile16 * __restrict__ base1 = base0 + k_blocks;
    float acc0[n_pairs]{};
    float acc1[n_pairs]{};

    uint4 w0_cur, w1_cur;
    __half ws0_cur, ws1_cur;
    df_load_q8_tile16<true>(base0 + ks, v_off, s_off, w0_cur, ws0_cur);
    df_load_q8_tile16<true>(base1 + ks, v_off, s_off, w1_cur, ws1_cur);
    for (int kb = ks; kb < k_blocks; kb += 4) {
        uint4 w0_nxt, w1_nxt;
        __half ws0_nxt, ws1_nxt;
        const int next_kb = kb + 4;
        if (next_kb < k_blocks) {
            df_load_q8_tile16<true>(base0 + next_kb, v_off, s_off, w0_nxt, ws0_nxt);
            df_load_q8_tile16<true>(base1 + next_kb, v_off, s_off, w1_nxt, ws1_nxt);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        uint4 x_mine{0u, 0u, 0u, 0u};
        float xs_mine = 0.0f;
        if (a_lane < BlockSize) {
            const DfQ8Act * __restrict__ xp = xq + size_t(a_lane) * k_blocks + kb;
            x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
            xs_mine = xp->scale;
        }
        DfI8Frag a_lo, a_hi;
        df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

        {
            DfI8Frag b0_lo, b0_hi;
            df_swap_halfwave_i8(w0_cur, half_wave, b0_lo, b0_hi);
            const float sw0 = __half2float(ws0_cur);
            DfI32Acc iacc0{};
            iacc0 = df_wmma_i8(a_lo, b0_lo, iacc0);
            iacc0 = df_wmma_i8(a_hi, b0_hi, iacc0);
            #pragma unroll
            for (int i = 0; i < n_pairs; ++i) {
                const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                acc0[i] = fmaf(float(iacc0[i]) * sw0, sa, acc0[i]);
            }
        }
        {
            float xs_m1 = xs_mine;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(xs_m1));
#endif
            DfI8Frag b1_lo, b1_hi;
            df_swap_halfwave_i8(w1_cur, half_wave, b1_lo, b1_hi);
            const float sw1 = __half2float(ws1_cur);
            DfI32Acc iacc1{};
            iacc1 = df_wmma_i8(a_lo, b1_lo, iacc1);
            iacc1 = df_wmma_i8(a_hi, b1_hi, iacc1);
            #pragma unroll
            for (int i = 0; i < n_pairs; ++i) {
                const float sa = __shfl(xs_m1, 2 * i + half_wave, 32);
                acc1[i] = fmaf(float(iacc1[i]) * sw1, sa, acc1[i]);
            }
        }
        w0_cur = w0_nxt; ws0_cur = ws0_nxt;
        w1_cur = w1_nxt; ws1_cur = ws1_nxt;
    }

    #pragma unroll
    for (int i = 0; i < n_pairs; ++i) partials[is_up][ks][2 * i + half_wave][a_lane] = acc0[i];
    df_lds_sync();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int tl = ks * 2 + half_wave + p * 8;
        if (tl < BlockSize) {
            s_gu[is_up][tl][a_lane] =
                (partials[is_up][0][tl][a_lane] + partials[is_up][1][tl][a_lane])
              + (partials[is_up][2][tl][a_lane] + partials[is_up][3][tl][a_lane]);
        }
    }
    df_lds_sync();
    #pragma unroll
    for (int i = 0; i < n_pairs; ++i) partials[is_up][ks][2 * i + half_wave][a_lane] = acc1[i];
    df_lds_sync();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int tl = ks * 2 + half_wave + p * 8;
        if (tl < BlockSize) {
            s_gu[is_up][tl][16 + a_lane] =
                (partials[is_up][0][tl][a_lane] + partials[is_up][1][tl][a_lane])
              + (partials[is_up][2][tl][a_lane] + partials[is_up][3][tl][a_lane]);
        }
    }
    df_lds_sync();

    #pragma unroll
    for (int t = wave_id; t < BlockSize; t += 8) {
        const float gv = s_gu[0][t][lane];
        const float uv = s_gu[1][t][lane];
        const float g_clamped = fminf(fmaxf(gv, -80.0f), 80.0f);
        const float silu_g = gv / (1.0f + __expf(-g_clamped));
        df_quantize_wave_q8(silu_g * uv, hidden_q8[size_t(t) * (df_mlp_inter / 32) + m_tile32], lane);
    }
}

// Native RDNA3 INT8 WMMA DfQ4Tile16 multi-token GEMM (B <= 16, KWaves in {4, 8}, dynamic dev_step ingest, Occ=16, Priv=0!)
template<int B, bool ExactB = true, int KWaves = 4>
__global__ __launch_bounds__(KWaves * 32) void df_gemm_q4_tile16_wmma_kernel(
        DfProjBatch batch, int actual_b = B, const DfStepParams * __restrict__ step = nullptr, int row_off = 0) {
    const int eff_b = ExactB ? B : (step ? max(0, min(B, step->accepted - row_off)) : actual_b);
    if constexpr (!ExactB) {
        if (eff_b <= 0) return;
    }
    const int bid = blockIdx.x;
    int op_idx = 0;
    while (op_idx + 1 < batch.count && bid >= batch.op[op_idx].m_tile_start + batch.op[op_idx].m_tile_count) {
        ++op_idx;
    }
    const DfProjOp & o = batch.op[op_idx];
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
    const uint32_t sh = half_wave ? 4u : 0u;
    const int k_blocks = o.in_blocks;
    const DfQ4Tile16 * __restrict__ tiles = static_cast<const DfQ4Tile16 *>(o.weights) + size_t(m_tile) * k_blocks;
    const uint32_t v_off = uint32_t(a_lane) * 16u;
    const uint32_t s_off = 256u + uint32_t(a_lane) * 4u;

    constexpr int n_pairs = (B + 1) / 2;
    float acc[n_pairs]{};

    if (ks < k_blocks) {
        uint4 vA, vB;
        __half2 scA, scB;
        df_load_q4_tile16<true>(tiles + ks, v_off, s_off, vA, scA);
        if (ks + KWaves < k_blocks) df_load_q4_tile16<true>(tiles + ks + KWaves, v_off, s_off, vB, scB);
        for (int kb = ks; kb < k_blocks; kb += KWaves) {
            uint4 vC;
            __half2 scC;
            const int kb2 = kb + 2 * KWaves;
            if (kb2 < k_blocks) {
                df_load_q4_tile16<true>(tiles + kb2, v_off, s_off, vC, scC);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const uint4 u_mine{
                (vA.x >> sh) & 0x0F0F0F0Fu,
                (vA.y >> sh) & 0x0F0F0F0Fu,
                (vA.z >> sh) & 0x0F0F0F0Fu,
                (vA.w >> sh) & 0x0F0F0F0Fu
            };
            DfI8Frag b_lo, b_hi;
            df_swap_halfwave_i8(u_mine, half_wave, b_lo, b_hi);
            const float2 sf = __half22float2(scA);

            uint4 x_mine{0u, 0u, 0u, 0u};
            float xs_mine = 0.0f;
            int slo_mine = 0, shi_mine = 0;
            if (a_lane < eff_b) {
                const DfQ8Act * __restrict__ xp = o.xq + size_t(a_lane) * k_blocks + kb;
                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                xs_mine = xp->scale;
                slo_mine = int(xp->sum_lo);
                shi_mine = int(xp->sum_hi);
            }
            DfI8Frag a_lo, a_hi;
            df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
            DfI32Acc ilo{}, ihi{};
            ilo = df_wmma_i8(a_lo, b_lo, ilo);
            ihi = df_wmma_i8(a_hi, b_hi, ihi);
            #pragma unroll
            for (int i = 0; i < n_pairs; ++i) {
                const int tl = 2 * i + half_wave;
                const float sa = __shfl(xs_mine, tl, 32);
                const int slo = __shfl(slo_mine, tl, 32);
                const int shi = __shfl(shi_mine, tl, 32);
                const float dv = fmaf(float(ilo[i] - 8 * slo), sf.x, float(ihi[i] - 8 * shi) * sf.y);
                acc[i] = fmaf(dv, sa, acc[i]);
            }
            vA = vB; scA = scB;
            vB = vC; scB = scC;
        }
    }

    __shared__ float partials[KWaves][n_pairs * 2][17];
    #pragma unroll
    for (int i = 0; i < n_pairs; ++i) {
        partials[ks][2 * i + half_wave][a_lane] = acc[i];
    }
    df_lds_sync();

    const int r_out = (m_tile << 4) + a_lane;
    if (r_out < o.rows) {
        if constexpr (KWaves == 8) {
            const int tl = wave_id * 2 + half_wave;
            if (tl < eff_b) {
                const float s0 = (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                               + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                const float s1 = (partials[4][tl][a_lane] + partials[5][tl][a_lane])
                               + (partials[6][tl][a_lane] + partials[7][tl][a_lane]);
                o.y[size_t(tl) * o.rows + r_out] = s0 + s1;
            }
        } else {
            const int tl0 = wave_id * 2 + half_wave;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int tl = tl0 + p * 8;
                if (tl < eff_b) {
                    o.y[size_t(tl) * o.rows + r_out] =
                        (partials[0][tl][a_lane] + partials[1][tl][a_lane])
                      + (partials[2][tl][a_lane] + partials[3][tl][a_lane]);
                }
            }
        }
    }
}

// Native RDNA3 INT8 WMMA Fused Gate+Up+SwiGLU+Q8Quant DfQ4Tile16 MLP (BlockSize <= 16, Occ=16, Priv=0!)
template<int BlockSize>
__global__ __launch_bounds__(256) void df_mlp_gate_up_swiglu_q4_wmma_kernel(
        const DfQ4Tile16 * __restrict__ gate_w, const DfQ4Tile16 * __restrict__ up_w,
        const DfQ8Act * __restrict__ xq, DfQ8Act * __restrict__ hidden_q8) {
    const int m_tile32 = blockIdx.x; // 0..215 (32 rows = 2 sub-tiles of 16)
    const int wave_id = threadIdx.x >> 5;
    const int is_up = wave_id >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id & 3);
#else
    const int ks = wave_id & 3;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const uint32_t sh = half_wave ? 4u : 0u;
    constexpr int k_blocks = df_width / 32; // 72
    constexpr int n_pairs = (BlockSize + 1) / 2;
    const uint32_t v_off = uint32_t(a_lane) * 16u;
    const uint32_t s_off = 256u + uint32_t(a_lane) * 4u;

    __shared__ float partials[2][4][n_pairs * 2][17];
    __shared__ float s_gu[2][BlockSize][32];

    for (int sub_w = 0; sub_w < 2; ++sub_w) {
        const DfQ4Tile16 * __restrict__ base = (is_up ? up_w : gate_w)
            + size_t(m_tile32 * 2 + sub_w) * k_blocks;
        float acc[n_pairs]{};

        uint4 vA, vB;
        __half2 scA, scB;
        df_load_q4_tile16<true>(base + ks, v_off, s_off, vA, scA);
        df_load_q4_tile16<true>(base + ks + 4, v_off, s_off, vB, scB);
        for (int kb = ks; kb < k_blocks; kb += 4) {
            uint4 vC;
            __half2 scC;
            const int kb2 = kb + 8;
            if (kb2 < k_blocks) {
                df_load_q4_tile16<true>(base + kb2, v_off, s_off, vC, scC);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const uint4 u_mine{
                (vA.x >> sh) & 0x0F0F0F0Fu,
                (vA.y >> sh) & 0x0F0F0F0Fu,
                (vA.z >> sh) & 0x0F0F0F0Fu,
                (vA.w >> sh) & 0x0F0F0F0Fu
            };
            DfI8Frag b_lo, b_hi;
            df_swap_halfwave_i8(u_mine, half_wave, b_lo, b_hi);
            const float2 sf = __half22float2(scA);

            uint4 x_mine{0u, 0u, 0u, 0u};
            float xs_mine = 0.0f;
            int slo_mine = 0, shi_mine = 0;
            if (a_lane < BlockSize) {
                const DfQ8Act * __restrict__ xp = xq + size_t(a_lane) * k_blocks + kb;
                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                xs_mine = xp->scale;
                slo_mine = int(xp->sum_lo);
                shi_mine = int(xp->sum_hi);
            }
            DfI8Frag a_lo, a_hi;
            df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
            DfI32Acc ilo{}, ihi{};
            ilo = df_wmma_i8(a_lo, b_lo, ilo);
            ihi = df_wmma_i8(a_hi, b_hi, ihi);
            #pragma unroll
            for (int i = 0; i < n_pairs; ++i) {
                const int tl = 2 * i + half_wave;
                const float sa = __shfl(xs_mine, tl, 32);
                const int slo = __shfl(slo_mine, tl, 32);
                const int shi = __shfl(shi_mine, tl, 32);
                const float dv = fmaf(float(ilo[i] - 8 * slo), sf.x, float(ihi[i] - 8 * shi) * sf.y);
                acc[i] = fmaf(dv, sa, acc[i]);
            }
            vA = vB; scA = scB;
            vB = vC; scB = scC;
        }

        #pragma unroll
        for (int i = 0; i < n_pairs; ++i) {
            partials[is_up][ks][2 * i + half_wave][a_lane] = acc[i];
        }
        df_lds_sync();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tl = ks * 2 + half_wave + p * 8;
            if (tl < BlockSize) {
                s_gu[is_up][tl][sub_w * 16 + a_lane] =
                    (partials[is_up][0][tl][a_lane] + partials[is_up][1][tl][a_lane])
                  + (partials[is_up][2][tl][a_lane] + partials[is_up][3][tl][a_lane]);
            }
        }
        df_lds_sync();
    }

    #pragma unroll
    for (int t = wave_id; t < BlockSize; t += 8) {
        const float gv = s_gu[0][t][lane];
        const float uv = s_gu[1][t][lane];
        const float g_clamped = fminf(fmaxf(gv, -80.0f), 80.0f);
        const float silu_g = gv / (1.0f + __expf(-g_clamped));
        df_quantize_wave_q8(silu_g * uv, hidden_q8[size_t(t) * (df_mlp_inter / 32) + m_tile32], lane);
    }
}

// ---------------------------------------------------------------------------
// 4. QK RMSNorm + NeoX RoPE (theta=10000) + Ring KV Commit + WMMA Split-K SWA
// ---------------------------------------------------------------------------
__constant__ static const float kDfRopeInvFreq[64] = {
    1.0f, 0.865964353f, 0.749894202f, 0.649381638f,
    0.562341332f, 0.486967534f, 0.421696514f, 0.365174115f,
    0.316227764f, 0.273841977f, 0.237137377f, 0.2053525f,
    0.177827939f, 0.153992653f, 0.133352146f, 0.115478195f,
    0.100000001f, 0.0865964293f, 0.0749894232f, 0.0649381652f,
    0.0562341325f, 0.0486967526f, 0.0421696492f, 0.0365174115f,
    0.0316227749f, 0.0273841955f, 0.0237137377f, 0.0205352511f,
    0.0177827943f, 0.0153992651f, 0.013335214f, 0.0115478197f,
    0.00999999978f, 0.00865964312f, 0.00749894232f, 0.00649381615f,
    0.00562341325f, 0.00486967526f, 0.00421696482f, 0.00365174119f,
    0.00316227763f, 0.00273841969f, 0.00237137382f, 0.00205352507f,
    0.00177827943f, 0.00153992651f, 0.00133352145f, 0.00115478202f,
    0.00100000005f, 0.000865964335f, 0.000749894185f, 0.000649381604f,
    0.000562341302f, 0.000486967532f, 0.000421696517f, 0.000365174114f,
    0.000316227757f, 0.000273841957f, 0.00023713737f, 0.00020535251f,
    0.00017782794f, 0.00015399266f, 0.00013335215f, 0.0001154782f,
};

__device__ __forceinline__ void df_rope_pair(float & lo, float & hi, int pos, int pair_idx) {
    const float inv_freq = kDfRopeInvFreq[pair_idx];
    const float ang = float(pos) * inv_freq;
    float s, c;
    __sincosf(ang, &s, &c);
    const float nlo = lo * c - hi * s;
    const float nhi = hi * c + lo * s;
    lo = nlo;
    hi = nhi;
}

__global__ __launch_bounds__(64) void df_commit_ctx_kv_ring_kernel(
        const float * __restrict__ k_in, const float * __restrict__ v_in,
        const float * __restrict__ k_norm, const DfStepParams * __restrict__ step, int start_pos_imm,
        __half * __restrict__ ring_k, __half * __restrict__ ring_v) {
    const int t = blockIdx.y;
    if (step && t >= step->accepted) return;
    const int start_pos = step ? step->ingest_start_pos : start_pos_imm;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = start_pos + t;
    const int slot = pos & (df_window - 1);

    const float * __restrict__ kr = k_in + size_t(t) * df_kv_width + h * df_head_dim;
    const float * __restrict__ vr = v_in + size_t(t) * df_kv_width + h * df_head_dim;

    float lo = kr[tid];
    float hi = kr[tid + 64];
    float sq = fmaf(lo, lo, hi * hi);
    __shared__ float s_red[2];
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    sq = df_wave_sum(sq);
    if (lane == 0) s_red[wave_id] = sq;
    df_lds_sync();
    const float inv = rsqrtf((s_red[0] + s_red[1]) * (1.0f / float(df_head_dim)) + df_eps);

    lo = lo * inv * k_norm[tid];
    hi = hi * inv * k_norm[tid + 64];
    df_rope_pair(lo, hi, pos, tid);

    __half * __restrict__ kd = ring_k + (size_t(slot) * df_kv_heads + h) * df_head_dim;
    __half * __restrict__ vd = ring_v + (size_t(slot) * df_kv_heads + h) * df_head_dim;
    kd[tid] = __float2half_rn(lo);
    kd[tid + 64] = __float2half_rn(hi);
    vd[tid] = __float2half_rn(vr[tid]);
    vd[tid + 64] = __float2half_rn(vr[tid + 64]);
}

struct DfCommitAll5Args {
    const float * k_norm[df_layers];
    __half * ring_k[df_layers];
    __half * ring_v[df_layers];
};

__global__ __launch_bounds__(64) void df_commit_ctx_kv_ring_all5_kernel(
        const float * __restrict__ k_in, const float * __restrict__ v_in,
        DfCommitAll5Args args, int stride_m, const DfStepParams * __restrict__ step, int start_pos_imm) {
    const int t = blockIdx.y;
    if (step && t >= step->accepted) return;
    const int li = blockIdx.z;
    const int start_pos = step ? step->ingest_start_pos : start_pos_imm;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = start_pos + t;
    const int slot = pos & (df_window - 1);

    const size_t row_off = (size_t(li) * stride_m + t) * df_kv_width + h * df_head_dim;
    const float * __restrict__ kr = k_in + row_off;
    const float * __restrict__ vr = v_in + row_off;
    const float * __restrict__ kn = args.k_norm[li];

    float lo = kr[tid];
    float hi = kr[tid + 64];
    float sq = fmaf(lo, lo, hi * hi);
    __shared__ float s_red[2];
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    sq = df_wave_sum(sq);
    if (lane == 0) s_red[wave_id] = sq;
    df_lds_sync();
    const float inv = rsqrtf((s_red[0] + s_red[1]) * (1.0f / float(df_head_dim)) + df_eps);

    lo = lo * inv * kn[tid];
    hi = hi * inv * kn[tid + 64];
    df_rope_pair(lo, hi, pos, tid);

    __half * __restrict__ kd = args.ring_k[li] + (size_t(slot) * df_kv_heads + h) * df_head_dim;
    __half * __restrict__ vd = args.ring_v[li] + (size_t(slot) * df_kv_heads + h) * df_head_dim;
    kd[tid] = __float2half_rn(lo);
    kd[tid + 64] = __float2half_rn(hi);
    vd[tid] = __float2half_rn(vr[tid]);
    vd[tid + 64] = __float2half_rn(vr[tid + 64]);
}

__global__ __launch_bounds__(64) void df_qknorm_rope_block_kernel(
        float * __restrict__ q_io, const float * __restrict__ k_in, const float * __restrict__ v_in,
        const float * __restrict__ q_norm, const float * __restrict__ k_norm,
        const DfStepParams * __restrict__ step, int start_pos_imm,
        __half * __restrict__ blk_k, __half * __restrict__ blk_v) {
    const int start_pos = step ? step->draft_start_pos : start_pos_imm;
    const int bid = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int pos = start_pos + t;
    __shared__ float s_red[2];

    if (bid < df_q_heads) {
        float * __restrict__ qr = q_io + size_t(t) * df_q_width + bid * df_head_dim;
        float lo = qr[tid];
        float hi = qr[tid + 64];
        float sq = df_wave_sum(fmaf(lo, lo, hi * hi));
        if (lane == 0) s_red[wave_id] = sq;
        df_lds_sync();
        const float inv = rsqrtf((s_red[0] + s_red[1]) * (1.0f / float(df_head_dim)) + df_eps);
        lo = lo * inv * q_norm[tid];
        hi = hi * inv * q_norm[tid + 64];
        df_rope_pair(lo, hi, pos, tid);
        qr[tid] = lo;
        qr[tid + 64] = hi;
    } else {
        const int h = bid - df_q_heads;
        const float * __restrict__ kr = k_in + size_t(t) * df_kv_width + h * df_head_dim;
        const float * __restrict__ vr = v_in + size_t(t) * df_kv_width + h * df_head_dim;
        float lo = kr[tid];
        float hi = kr[tid + 64];
        float sq = df_wave_sum(fmaf(lo, lo, hi * hi));
        if (lane == 0) s_red[wave_id] = sq;
        df_lds_sync();
        const float inv = rsqrtf((s_red[0] + s_red[1]) * (1.0f / float(df_head_dim)) + df_eps);
        lo = lo * inv * k_norm[tid];
        hi = hi * inv * k_norm[tid + 64];
        df_rope_pair(lo, hi, pos, tid);
        __half * __restrict__ kd = blk_k + (size_t(t) * df_kv_heads + h) * df_head_dim;
        __half * __restrict__ vd = blk_v + (size_t(t) * df_kv_heads + h) * df_head_dim;
        kd[tid] = __float2half_rn(lo);
        kd[tid + 64] = __float2half_rn(hi);
        vd[tid] = __float2half_rn(vr[tid]);
        vd[tid + 64] = __float2half_rn(vr[tid + 64]);
    }
}

__device__ __forceinline__ DfHalfFrag df_load_k_swz128(const _Float16 (*ks)[128], int row, int dm) {
    const int swz = row & 7;
    const int c0 = (dm * 2) ^ swz;
    const int c1 = (dm * 2 + 1) ^ swz;
    const uint4 lo = *reinterpret_cast<const uint4 *>(&ks[row][c0 * 8]);
    const uint4 hi = *reinterpret_cast<const uint4 *>(&ks[row][c1 * 8]);
    DfHalfFrag f;
    __builtin_memcpy(&f, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&f) + 16, &hi, 16);
    return f;
}

__device__ __forceinline__ DfHalfFrag df_load_v_swz32(const _Float16 (*vs_t)[32], int row, int sub_off) {
    const int swz = ((row >> 3) ^ (row >> 1)) & 3;
    const int c8 = sub_off >> 3;
    const uint4 lo = *reinterpret_cast<const uint4 *>(&vs_t[row][(c8 ^ swz) * 8]);
    const uint4 hi = *reinterpret_cast<const uint4 *>(&vs_t[row][((c8 + 1) ^ swz) * 8]);
    DfHalfFrag f;
    __builtin_memcpy(&f, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&f) + 16, &hi, 16);
    return f;
}

// GQA-4 x B={8,12} Native RDNA3 FP16 WMMA Split-K Bidirectional Sliding-Window Attention!
// 1 block = 1 KV head x 1 split = ALL 4 GQA heads x B tokens = 32 (B=8, 2 waves) or 48 (B=12, 3 waves) queries (100% lane util!)
// Grid: dim3(df_kv_heads, df_attn_splits) = dim3(8, 16) = 128 blocks, Block: 64 (B=8) or 96 (B=12) threads.
template<int BlockSize>
__global__ __launch_bounds__(BlockSize == 16 ? 128 : (BlockSize == 12 ? 96 : 64)) void df_attend_sliding_wmma_f16_kernel(
        const float * __restrict__ q_all,
        const __half * __restrict__ ring_k, const __half * __restrict__ ring_v,
        const __half * __restrict__ blk_k, const __half * __restrict__ blk_v,
        const DfStepParams * __restrict__ step, int ctx_end_imm, int ctx_valid_imm, int start_pos_imm,
        int blk_mask_mode, float * __restrict__ attn_partial) {
    constexpr int kThreads = (BlockSize == 16) ? 128 : ((BlockSize == 12) ? 96 : 64);
    constexpr int kQRows = 4 * BlockSize;      // 32, 48, or 64
    constexpr int kRowStride = kThreads >> 4;  // 4, 6, or 8
    auto df_rfl = [](int v) -> int {
#if defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_readfirstlane(v);
#else
        return v;
#endif
    };
    const int ctx_end = df_rfl(step ? step->ctx_end : ctx_end_imm);
    const int ctx_valid = df_rfl(step ? step->ctx_valid : ctx_valid_imm);
    const int start_pos = df_rfl(step ? step->draft_start_pos : start_pos_imm);
    const int kv_head = blockIdx.x;    // 0..7
    const int split_id = blockIdx.y;   // 0..15
    const int tid = threadIdx.x;       // 0..63 or 0..95
    const int wave_id = df_rfl(tid >> 5);      // 0..1 or 0..2
    const int lane = tid & 31;
    const int a_lane = lane & 15;      // 0..15
    const int half_wave = lane >> 4;   // 0..1
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f; // (1/sqrt(128)) * log2(e)

    const int q_row = wave_id * 16 + a_lane; // 0..31 (B=8) or 0..47 (B=12)
    const int g = q_row / BlockSize;         // 0..3
    const int t = q_row % BlockSize;         // 0..BlockSize-1
    const int head = kv_head * 4 + g;        // 0..31
    const int q_pos = start_pos + t;
    const int min_vis_t = max(ctx_end - ctx_valid, q_pos - df_window + 1);

    const int ring_first = df_rfl(max(ctx_end - ctx_valid, start_pos - df_window + 1));
    const int ring_len = df_rfl(max(0, ctx_end - ring_first));
    const int chunk = df_rfl((ring_len + df_attn_splits - 1) / df_attn_splits);
    const int k_start = df_rfl(ring_first + split_id * chunk);
    const int k_end = df_rfl(min(ctx_end, k_start + chunk));
    const bool do_self = (split_id == df_attn_splits - 1);

    // Union LDS: Qs (8-16 KB) reused for Ks+Vs_T (16 KB exact!) -> 4 blk/WGP (2x occupancy!), 0 Qs LDS reads in KV loop!
    union DfAttnWmmaSmem {
        alignas(16) _Float16 Qs[kQRows][128];
        struct {
            alignas(16) _Float16 Ks[32][128];   // 8,192 B
            alignas(16) _Float16 Vs_T[128][32]; // 8,192 B
        } kv;
    };
    alignas(16) __shared__ DfAttnWmmaSmem smem; // Exact 16,384 B -> 4 blk/WGP, Priv=0!

    // Cooperative load of all kQRows Q rows (4 GQA heads x BlockSize tokens) -> swizzled FP16 Qs -> q_frag[8] in regs
    const int c16 = tid & 15;       // 0..15 (8 dims/chunk = 128 dims)
    const int r_base = tid >> 4;    // 0..3 (B=8), 0..5 (B=12), or 0..7 (B=16)
    #pragma nounroll
    for (int u = 0; u < 8; ++u) {
        const int qr = r_base + u * kRowStride;
        const int qg = qr / BlockSize;
        const int qt = qr % BlockSize;
        const float * qp = q_all + size_t(qt) * df_q_width + (kv_head * 4 + qg) * df_head_dim + c16 * 8;
        const float4 f0 = *reinterpret_cast<const float4 *>(qp);
        const float4 f1 = *reinterpret_cast<const float4 *>(qp + 4);
        _Float16 h8[8] = {
            static_cast<_Float16>(f0.x), static_cast<_Float16>(f0.y),
            static_cast<_Float16>(f0.z), static_cast<_Float16>(f0.w),
            static_cast<_Float16>(f1.x), static_cast<_Float16>(f1.y),
            static_cast<_Float16>(f1.z), static_cast<_Float16>(f1.w)
        };
        uint4 hu;
        __builtin_memcpy(&hu, h8, 16);
        *reinterpret_cast<uint4 *>(&smem.Qs[qr][(c16 ^ (qr & 7)) * 8]) = hu;
    }
    df_lds_sync();
    DfHalfFrag q_frag[8];
    #pragma unroll
    for (int dm = 0; dm < 8; ++dm) {
        q_frag[dm] = df_load_k_swz128(smem.Qs, q_row, dm);
    }
    df_lds_sync();

    float max_score2 = -INFINITY;
    float norm = 0.0f;
    DfAccFrag O[8]{};

    auto apply_sub16_pv = [&](const float sf[8], float m_half, int v_sub_off) {
        const float m_tile = fmaxf(m_half, __shfl_xor(m_half, 16, 32));
        if (!__any(m_tile > -INFINITY)) return;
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
        DfHalfFrag p_frag;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w0 = (has_valid && sf[2 * k] > -INFINITY) ? exp2f(sf[2 * k] - revised) : 0.0f;
            const float w1 = (has_valid && sf[2 * k + 1] > -INFINITY) ? exp2f(sf[2 * k + 1] - revised) : 0.0f;
            l_half += w0 + w1;
            const DfHalf2 my_h{static_cast<_Float16>(w0), static_cast<_Float16>(w1)};
            uint32_t my_u; __builtin_memcpy(&my_u, &my_h, 4);
            const uint32_t pat_u = __shfl_xor(my_u, 16, 32);
            DfHalf2 pat_h; __builtin_memcpy(&pat_h, &pat_u, 4);
            const DfHalf2 a0 = half_wave ? pat_h : my_h;
            const DfHalf2 a1 = half_wave ? my_h : pat_h;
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
            O[dm] = df_wmma_f16(df_load_v_swz32(smem.kv.Vs_T, dm * 16 + a_lane, v_sub_off), p_frag, O[dm]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    };

    constexpr int kVStride = kRowStride * 2; // 8 (B=8), 12 (B=12), or 16 (B=16)
    #pragma nounroll
    for (int tile_pos = k_start; tile_pos < k_end; tile_pos = df_rfl(tile_pos + 32)) {
        const int tile_cnt = df_rfl(min(32, k_end - tile_pos));
        uint32_t tid_l = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid_l));
#endif
        const int c16_l = int(tid_l) & 15;
        const int r_base_l = int(tid_l) >> 4;
        const int r2_base_l = r_base_l * 2;
        // ALL kThreads participate in loading K and V (100% wave util on B=8/12/16!)
        #pragma nounroll
        for (int kr = r_base_l; kr < 32; kr += kRowStride) {
            uint4 kv{0u, 0u, 0u, 0u};
            if (kr < tile_cnt) {
                const int slot = (tile_pos + kr) & (df_window - 1);
                kv = df_ntload_u4(reinterpret_cast<const uint4 *>(
                    ring_k + (size_t(slot) * df_kv_heads + kv_head) * df_head_dim + c16_l * 8));
            }
            *reinterpret_cast<uint4 *>(&smem.kv.Ks[kr][(c16_l ^ (kr & 7)) * 8]) = kv;
        }
        #pragma nounroll
        for (int r0 = r2_base_l; r0 < 32; r0 += kVStride) {
            _Float16 v0h[8]{}, v1h[8]{};
            if (r0 < tile_cnt) {
                const int s0 = (tile_pos + r0) & (df_window - 1);
                const uint4 vu0 = df_ntload_u4(reinterpret_cast<const uint4 *>(
                    ring_v + (size_t(s0) * df_kv_heads + kv_head) * df_head_dim + c16_l * 8));
                __builtin_memcpy(v0h, &vu0, 16);
            }
            if (r0 + 1 < tile_cnt) {
                const int s1 = (tile_pos + r0 + 1) & (df_window - 1);
                const uint4 vu1 = df_ntload_u4(reinterpret_cast<const uint4 *>(
                    ring_v + (size_t(s1) * df_kv_heads + kv_head) * df_head_dim + c16_l * 8));
                __builtin_memcpy(v1h, &vu1, 16);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = c16_l * 8 + j;
                const int swz = ((d >> 3) ^ (d >> 1)) & 3;
                const int vc = (((r0 >> 3) ^ swz) * 8) + (r0 & 7);
                const DfHalf2 p2{v0h[j], v1h[j]};
                __builtin_memcpy(&smem.kv.Vs_T[d][vc], &p2, 4);
            }
        }
        df_lds_sync();

        #pragma nounroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sub_off = sub * 16;
            if (sub_off >= tile_cnt) break;
            DfAccFrag sacc{};
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
                sacc = df_wmma_f16(
                    df_load_k_swz128(smem.kv.Ks, sub_off + a_lane, dm),
                    q_frag[dm], sacc);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
            float sf[8];
            float m_half = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k0 = sub_off + 2 * i + half_wave;
                const bool valid = (k0 < tile_cnt) && (tile_pos + k0 >= min_vis_t);
                sf[i] = valid ? (sacc[i] * scale_log2) : -INFINITY;
                m_half = fmaxf(m_half, sf[i]);
            }
            apply_sub16_pv(sf, m_half, sub_off);
        }
        df_lds_sync();
    }

    // Bidirectional BlockSize-token block self-attention (BlockSize <= 16 -> 1 single 16-key WMMA pass!)
    if (do_self) {
        uint32_t tid_s = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid_s));
#endif
        const int c16_s = int(tid_s) & 15;
        const int r_base_s = int(tid_s) >> 4;
        const int r2_base_s = r_base_s * 2;
        #pragma nounroll
        for (int kr = r_base_s; kr < 16; kr += kRowStride) {
            uint4 kv{0u, 0u, 0u, 0u};
            if (kr < BlockSize) {
                kv = *reinterpret_cast<const uint4 *>(
                    blk_k + (size_t(kr) * df_kv_heads + kv_head) * df_head_dim + c16_s * 8);
            }
            *reinterpret_cast<uint4 *>(&smem.kv.Ks[kr][(c16_s ^ (kr & 7)) * 8]) = kv;
        }
        #pragma nounroll
        for (int r0 = r2_base_s; r0 < 16; r0 += kVStride) {
            _Float16 v0h[8]{}, v1h[8]{};
            if (r0 < BlockSize) {
                const uint4 vu0 = *reinterpret_cast<const uint4 *>(
                    blk_v + (size_t(r0) * df_kv_heads + kv_head) * df_head_dim + c16_s * 8);
                __builtin_memcpy(v0h, &vu0, 16);
            }
            if (r0 + 1 < BlockSize) {
                const uint4 vu1 = *reinterpret_cast<const uint4 *>(
                    blk_v + (size_t(r0 + 1) * df_kv_heads + kv_head) * df_head_dim + c16_s * 8);
                __builtin_memcpy(v1h, &vu1, 16);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = c16_s * 8 + j;
                const int swz = ((d >> 3) ^ (d >> 1)) & 3;
                const int vc = (((r0 >> 3) ^ swz) * 8) + (r0 & 7);
                const DfHalf2 p2{v0h[j], v1h[j]};
                __builtin_memcpy(&smem.kv.Vs_T[d][vc], &p2, 4);
            }
        }
        df_lds_sync();

        DfAccFrag sacc{};
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            sacc = df_wmma_f16(
                df_load_k_swz128(smem.kv.Ks, a_lane, dm),
                q_frag[dm], sacc);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        float sf[8];
        float m_half = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k0 = 2 * i + half_wave;
            bool vis = (k0 < BlockSize);
            if constexpr (BlockSize > 8) {
                if (blk_mask_mode == 1) {
                    // Tokens 0..7 match exact B=8 training mask; tail tokens 8..B-1 attend causally [0..t]
                    vis = vis && ((t < 8) ? (k0 < 8) : (k0 <= t));
                } else if (blk_mask_mode == 2) {
                    // Tokens 0..7 match exact B=8; tail tokens attend sliding 8-token window [t-7..t]
                    vis = vis && ((t < 8) ? (k0 < 8) : (k0 <= t && k0 >= t - 7));
                } else if (blk_mask_mode == 3) {
                    // Tokens 0..7 match exact B=8; tail tokens attend full [0..B-1]
                    vis = vis && ((t < 8) ? (k0 < 8) : true);
                } else if (blk_mask_mode == 4) {
                    // Tokens 0..7 match exact B=8; tail tokens attend anchor 0 + causal 7-token tail [t-6..t] (8 keys!)
                    vis = vis && ((t < 8) ? (k0 < 8) : (k0 == 0 || (k0 <= t && k0 >= t - 6)));
                } else if (blk_mask_mode == 5) {
                    // Tokens 0..7 match exact B=8; tail tokens attend anchor 0 + bidirectional 7-token tail [B-7..B-1] (8 keys!)
                    vis = vis && ((t < 8) ? (k0 < 8) : (k0 == 0 || k0 >= BlockSize - 7));
                } else if (blk_mask_mode == 6) {
                    // Tokens 0..7 match exact B=8; tail tokens attend bidirectional 8-token tail [B-8..B-1] (8 keys!)
                    vis = vis && ((t < 8) ? (k0 < 8) : (k0 >= BlockSize - 8));
                } else if (blk_mask_mode == 7) {
                    // Smooth bidirectional 8-token sliding window across ALL tokens (exact training width = 8!)
                    const int w0 = max(0, min(BlockSize - 8, t - 4));
                    vis = vis && (k0 >= w0 && k0 < w0 + 8);
                } else if (blk_mask_mode == 8) {
                    // Anchor-pinned smooth bidirectional 8-token window (always sees real anchor 0 + 7 centered tokens!)
                    const int w0 = max(1, min(BlockSize - 7, t - 3));
                    vis = vis && (k0 == 0 || (k0 >= w0 && k0 < w0 + 7));
                } else if (blk_mask_mode == 9) {
                    // Smooth bidirectional 8-token sliding window centered at t-3 (slightly more lookahead!)
                    const int w0 = max(0, min(BlockSize - 8, t - 3));
                    vis = vis && (k0 >= w0 && k0 < w0 + 8);
                } else if (blk_mask_mode == 10) {
                    // Smooth bidirectional 10-token window (wider context without full-block dilution)
                    const int w0 = max(0, min(BlockSize - 10, t - 5));
                    vis = vis && (k0 >= w0 && k0 < w0 + 10);
                } else if (blk_mask_mode == 11) {
                    // Smooth bidirectional 9-token window
                    const int w0 = max(0, min(BlockSize - 9, t - 4));
                    vis = vis && (k0 >= w0 && k0 < w0 + 9);
                } else if (blk_mask_mode == 12) {
                    // Smooth bidirectional 11-token window
                    const int w0 = max(0, min(BlockSize - 11, t - 5));
                    vis = vis && (k0 >= w0 && k0 < w0 + 11);
                } else if (blk_mask_mode == 13) {
                    // Anchor-pinned smooth bidirectional 10-token window (always sees anchor 0 + 9 centered tokens!)
                    const int w0 = max(1, min(BlockSize - 9, t - 4));
                    vis = vis && (k0 == 0 || (k0 >= w0 && k0 < w0 + 9));
                } else if (blk_mask_mode == 14) {
                    // Early tokens 0..7 see [0..9]; tail tokens 8..B-1 see full [0..B-1]
                    vis = vis && ((t < 8) ? (k0 < min(BlockSize, 10)) : true);
                } else if (blk_mask_mode == 15) {
                    // Anchor-pinned smooth bidirectional 12-token window (anchor 0 + 11 centered tokens)
                    const int w0 = max(1, min(BlockSize - 11, t - 5));
                    vis = vis && (k0 == 0 || (k0 >= w0 && k0 < w0 + 11));
                } else if (blk_mask_mode == 16) {
                    // Anchor-pinned smooth bidirectional 14-token window (anchor 0 + 13 centered tokens)
                    const int w0 = max(1, min(BlockSize - 13, t - 6));
                    vis = vis && (k0 == 0 || (k0 >= w0 && k0 < w0 + 13));
                } else if (blk_mask_mode == 17) {
                    // Anchor-pinned causal + 2 lookahead window [t-7..t+2]
                    vis = vis && (k0 == 0 || (k0 <= min(BlockSize - 1, t + 2) && k0 >= max(1, t - 7)));
                } else if (blk_mask_mode == 18) {
                    // Per-BlockSize optimal: smooth 11-tok bidir on B=12; anchor-pinned 10-tok bidir on B=16
                    if constexpr (BlockSize <= 12) {
                        const int w0 = max(0, min(BlockSize - 11, t - 5));
                        vis = vis && (k0 >= w0 && k0 < w0 + 11);
                    } else {
                        const int w0 = max(1, min(BlockSize - 9, t - 4));
                        vis = vis && (k0 == 0 || (k0 >= w0 && k0 < w0 + 9));
                    }
                }
            }
            sf[i] = vis ? (sacc[i] * scale_log2) : -INFINITY;
            m_half = fmaxf(m_half, sf[i]);
        }
        apply_sub16_pv(sf, m_half, 0);
    }

    float * dst = attn_partial + (size_t(t * df_q_heads + head) * df_attn_splits + split_id) * df_partial_width;
    #pragma unroll
    for (int dm = 0; dm < 8; ++dm) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[dm * 16 + 2 * i + half_wave] = O[dm][i];
        }
    }
    if (half_wave == 0) {
        dst[df_head_dim] = max_score2;
        dst[df_head_dim + 1] = norm;
    }
}

// Merge 16 WMMA attention splits and quantize directly into DfQ8Act for o_proj!
// Grid: dim3(32, 8), Block: 128 (4 waves = 4 Q8 blocks of 32 dims)
__global__ __launch_bounds__(128) void df_attend_merge_q8_kernel(
        const float * __restrict__ attn_partial, DfQ8Act * __restrict__ attn_q8) {
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int col = threadIdx.x; // 0..127
    const int sub4 = col >> 5;
    const int lane = col & 31;
    const float * base = attn_partial + size_t(t * df_q_heads + head) * df_attn_splits * df_partial_width;

    float gm = -INFINITY;
    #pragma unroll
    for (int s = 0; s < df_attn_splits; ++s) {
        gm = fmaxf(gm, base[size_t(s) * df_partial_width + df_head_dim]);
    }
    float gn = 0.0f;
    float gv = 0.0f;
    if (gm > -INFINITY) {
        #pragma unroll
        for (int s = 0; s < df_attn_splits; ++s) {
            const float sm = base[size_t(s) * df_partial_width + df_head_dim];
            if (sm > -INFINITY) {
                const float w = exp2f(sm - gm);
                gv = fmaf(base[size_t(s) * df_partial_width + col], w, gv);
                gn = fmaf(base[size_t(s) * df_partial_width + df_head_dim + 1], w, gn);
            }
        }
    }
    const float y = (gn > 0.0f) ? (gv / gn) : 0.0f;
    df_quantize_wave_q8(y, attn_q8[size_t(t) * (df_q_width / 32) + head * 4 + sub4], lane);
}

// Legacy reference non-WMMA sliding-window attention (A/B fallback via INKLING_DFLASH2_WMMA_ATTN=0)
template<int BlockSize>
__global__ __launch_bounds__(128) void df_attend_sliding_f16_kernel(
        const float * __restrict__ q_all,
        const __half * __restrict__ ring_k, const __half * __restrict__ ring_v,
        const __half * __restrict__ blk_k, const __half * __restrict__ blk_v,
        const DfStepParams * __restrict__ step, int ctx_end_imm, int ctx_valid_imm, int start_pos_imm,
        DfQ8Act * __restrict__ attn_q8) {
    const int ctx_end = step ? step->ctx_end : ctx_end_imm;
    const int ctx_valid = step ? step->ctx_valid : ctx_valid_imm;
    const int start_pos = step ? step->draft_start_pos : start_pos_imm;
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int kv_head = head >> 2;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

    const float4 qv = *reinterpret_cast<const float4 *>(q_all + size_t(t) * df_q_width + head * df_head_dim + lane * 4);
    const int q_pos = start_pos + t;
    const int min_vis_pos = max(ctx_end - ctx_valid, q_pos - df_window + 1);
    const int n_ring = max(0, ctx_end - min_vis_pos);

    float max_sc = -INFINITY;
    float norm = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    auto accum_kv = [&](const __half * kp, const __half * vp) {
        const uint2 ku = *reinterpret_cast<const uint2 *>(kp + lane * 4);
        const uint2 vu = *reinterpret_cast<const uint2 *>(vp + lane * 4);
        struct { __half2 a, b; } kh, vh;
        __builtin_memcpy(&kh, &ku, 8);
        __builtin_memcpy(&vh, &vu, 8);
        const float2 k0 = __half22float2(kh.a), k1 = __half22float2(kh.b);
        const float2 v0 = __half22float2(vh.a), v1 = __half22float2(vh.b);
        const float d = df_wave_sum(fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y))));
        const float sc = d * scale_log2;
        if (sc > max_sc) {
            const float ow = (max_sc == -INFINITY) ? 0.0f : exp2f(max_sc - sc);
            norm = fmaf(norm, ow, 1.0f);
            o0 = fmaf(o0, ow, v0.x);
            o1 = fmaf(o1, ow, v0.y);
            o2 = fmaf(o2, ow, v1.x);
            o3 = fmaf(o3, ow, v1.y);
            max_sc = sc;
        } else {
            const float w = exp2f(sc - max_sc);
            norm += w;
            o0 = fmaf(w, v0.x, o0);
            o1 = fmaf(w, v0.y, o1);
            o2 = fmaf(w, v1.x, o2);
            o3 = fmaf(w, v1.y, o3);
        }
    };

    for (int idx = wave_id; idx < n_ring; idx += 4) {
        const int k_pos = min_vis_pos + idx;
        const int slot = k_pos & (df_window - 1);
        const size_t off = (size_t(slot) * df_kv_heads + kv_head) * df_head_dim;
        accum_kv(ring_k + off, ring_v + off);
    }
    for (int j = wave_id; j < BlockSize; j += 4) {
        const size_t off = (size_t(j) * df_kv_heads + kv_head) * df_head_dim;
        accum_kv(blk_k + off, blk_v + off);
    }

    __shared__ float s_m[4];
    __shared__ float s_n[4];
    __shared__ float s_o[4][df_head_dim];
    if (lane == 0) {
        s_m[wave_id] = max_sc;
        s_n[wave_id] = norm;
    }
    *reinterpret_cast<float4 *>(&s_o[wave_id][lane * 4]) = float4{o0, o1, o2, o3};
    df_lds_sync();

    const int d = wave_id * 32 + lane;
    const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float tot_n = 0.0f;
    float tot_v = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_m[w] > -INFINITY) {
            const float ew = exp2f(s_m[w] - gm);
            tot_n = fmaf(s_n[w], ew, tot_n);
            tot_v = fmaf(s_o[w][d], ew, tot_v);
        }
    }
    const float y = (tot_n > 0.0f) ? (tot_v / tot_n) : 0.0f;
    df_quantize_wave_q8(y, attn_q8[size_t(t) * (df_q_width / 32) + head * 4 + wave_id], lane);
}

// ---------------------------------------------------------------------------
// 5. Shared Target LM Head Exact Top-16 (Q8Tile16 AND Fast DfQ4Tile16!)
// ---------------------------------------------------------------------------
template<int PredCount>
__global__ __launch_bounds__(128) void df_lm_head_top16_stage1_kernel(
        const Q8Tile16 * __restrict__ head_w, const DfQ8Act * __restrict__ pred_q8,
        int valid_vocab, float * __restrict__ blk_vals, int32_t * __restrict__ blk_ids) {
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int blocks = df_width / 32; // 72
    const int m_tiles = (valid_vocab + 15) / 16;
    const int t0 = (m_tiles * int(blockIdx.x)) / df_head_blocks;
    const int t1 = (m_tiles * (int(blockIdx.x) + 1)) / df_head_blocks;
    const uint32_t v_off = uint32_t(lane) * 16u;
    const uint32_t s_off = 512u + uint32_t(r) * 2u;

    __shared__ float partials[PredCount][4][16];
    __shared__ float top_v[PredCount][df_top_k];
    __shared__ int32_t top_i[PredCount][df_top_k];
    __shared__ float min_v[PredCount];
    __shared__ int32_t min_pos[PredCount];

    for (int idx = threadIdx.x; idx < PredCount * df_top_k; idx += 128) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        top_v[p][c] = -INFINITY;
        top_i[p][c] = 0;
    }
    if (threadIdx.x < PredCount) {
        min_v[threadIdx.x] = -INFINITY;
        min_pos[threadIdx.x] = 0;
    }
    df_lds_sync();

    for (int m_tile = t0; m_tile < t1; ++m_tile) {
        const Q8Tile16 * __restrict__ tiles = head_w + size_t(m_tile) * blocks;
        float acc[PredCount]{};

        uint4 v_cur;
        __half ws_cur;
        df_load_q8_tile16<true>(tiles + ks, v_off, s_off, v_cur, ws_cur);
        for (int kb = ks; kb < blocks; kb += 4) {
            uint4 v_nxt;
            __half ws_nxt;
            const int next_kb = kb + 4;
            if (next_kb < blocks) {
                df_load_q8_tile16<true>(tiles + next_kb, v_off, s_off, v_nxt, ws_nxt);
            }
            const float wsf = __half2float(ws_cur);
            const DfQ8Act * __restrict__ pp = pred_q8 + kb;
            #pragma unroll
            for (int p = 0; p < PredCount; ++p) {
                const DfQ8ActUni xu = df_load_q8_act_uni(pp + size_t(p) * blocks);
                const uint4 xh = hq ? xu.q1 : xu.q0;
                acc[p] += df_eval_q8_half_dot_f(v_cur, wsf, xu.scale, xh.x, xh.y, xh.z, xh.w);
            }
            v_cur = v_nxt;
            ws_cur = ws_nxt;
        }
        #pragma unroll
        for (int p = 0; p < PredCount; ++p) {
            const float s = df_wave_xor1_add(acc[p]);
            if (hq == 0) partials[p][ks][r] = s;
        }
        df_lds_sync();

        {
            const int row = (m_tile << 4) + lane;
            const bool valid_row = (lane < 16) && (row < valid_vocab);
            for (int p = wave_id; p < PredCount; p += 4) {
                const float val = valid_row
                    ? ((partials[p][0][lane] + partials[p][1][lane]) + (partials[p][2][lane] + partials[p][3][lane]))
                    : -INFINITY;
                const bool beats = valid_row && (val > min_v[p]);
                uint64_t mask = __ballot(beats) & 0xFFFFull;
                while (mask) {
                    const int win_r = __ffsll(static_cast<long long>(mask)) - 1;
                    mask &= (mask - 1ull);
                    const float wv = __shfl(val, win_r, 32);
                    const int wi = (m_tile << 4) + win_r;
                    if (lane == 0) {
                        if (wv > min_v[p]) {
                            const int mp = min_pos[p];
                            top_v[p][mp] = wv;
                            top_i[p][mp] = wi;
                            float nm = top_v[p][0];
                            int np = 0;
                            #pragma unroll
                            for (int c = 1; c < df_top_k; ++c) {
                                if (top_v[p][c] < nm) { nm = top_v[p][c]; np = c; }
                            }
                            min_v[p] = nm;
                            min_pos[p] = np;
                        }
                    }
                }
            }
        }
        df_lds_sync();
    }

    for (int idx = threadIdx.x; idx < PredCount * df_top_k; idx += 128) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        const size_t dst_idx = (size_t(p) * df_head_blocks + blockIdx.x) * df_top_k + c;
        blk_vals[dst_idx] = top_v[p][c];
        blk_ids[dst_idx] = top_i[p][c];
    }
}

// Native RDNA3 INT8 WMMA Q8Tile16 Target LM Head Top-16 for PredCount <= 16 (7, 11, or 15!)
// Only 8 accumulator VGPRs regardless of PredCount, reads 755 MB head ONCE at ~1.05ms flat!
// 8-K-wave (256t) RDNA3 INT8 WMMA Q8Tile16 LM head (72/8 = 9 iters/tile, 2-deep 128-bit ntload, double-buffered partials!)
template<int PredCount>
__global__ __launch_bounds__(256) void df_lm_head_top16_stage1_wmma_kernel(
        const Q8Tile16 * __restrict__ head_w, const DfQ8Act * __restrict__ pred_q8,
        int valid_vocab, float * __restrict__ blk_vals, int32_t * __restrict__ blk_ids) {
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    constexpr int blocks = df_width / 32; // 72 (72 / 8 = 9 iters!)
    const int m_tiles = (valid_vocab + 15) / 16;
    const int t0 = (m_tiles * int(blockIdx.x)) / df_head_blocks;
    const int t1 = (m_tiles * (int(blockIdx.x) + 1)) / df_head_blocks;
    const uint32_t v_off = uint32_t(a_lane) * 32u + uint32_t(half_wave) * 16u;
    const uint32_t s_off = 512u + uint32_t(a_lane) * 2u;

    constexpr int n_pairs = (PredCount + 1) / 2;
    __shared__ float partials[2][8][n_pairs * 2][17];
    __shared__ float top_v[PredCount][df_top_k];
    __shared__ int32_t top_i[PredCount][df_top_k];
    __shared__ float min_v[PredCount];
    __shared__ int32_t min_pos[PredCount];

    for (int idx = threadIdx.x; idx < PredCount * df_top_k; idx += 256) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        top_v[p][c] = -INFINITY;
        top_i[p][c] = 0;
    }
    if (threadIdx.x < PredCount) {
        min_v[threadIdx.x] = -INFINITY;
        min_pos[threadIdx.x] = 0;
    }
    df_lds_sync();

    int cur_b = 0;
    for (int m_tile = t0; m_tile < t1; ++m_tile) {
        const Q8Tile16 * __restrict__ tiles = head_w + size_t(m_tile) * blocks;
        float acc[n_pairs]{};

        uint4 wA, wB;
        __half wsA, wsB;
        df_load_q8_tile16<true>(tiles + ks, v_off, s_off, wA, wsA);
        df_load_q8_tile16<true>(tiles + ks + 8, v_off, s_off, wB, wsB);

        for (int kb = ks; kb < blocks; kb += 8) {
            uint4 wC;
            __half wsC;
            const int kb2 = kb + 16;
            if (kb2 < blocks) {
                df_load_q8_tile16<true>(tiles + kb2, v_off, s_off, wC, wsC);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            DfI8Frag b_lo, b_hi;
            df_swap_halfwave_i8(wA, half_wave, b_lo, b_hi);
            const float sw = __half2float(wsA);

            uint4 x_mine{0u, 0u, 0u, 0u};
            float xs_mine = 0.0f;
            if (a_lane < PredCount) {
                const DfQ8Act * __restrict__ xp = pred_q8 + size_t(a_lane) * blocks + kb;
                x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                xs_mine = xp->scale;
            }
            DfI8Frag a_lo, a_hi;
            df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);
            DfI32Acc iacc{};
            iacc = df_wmma_i8(a_lo, b_lo, iacc);
            iacc = df_wmma_i8(a_hi, b_hi, iacc);
            #pragma unroll
            for (int i = 0; i < n_pairs; ++i) {
                const float sa = __shfl(xs_mine, 2 * i + half_wave, 32);
                acc[i] = fmaf(float(iacc[i]) * sw, sa, acc[i]);
            }
            wA = wB; wsA = wsB;
            wB = wC; wsB = wsC;
        }

        #pragma unroll
        for (int i = 0; i < n_pairs; ++i) {
            partials[cur_b][ks][2 * i + half_wave][a_lane] = acc[i];
        }
        df_lds_sync();

        {
            const int row = (m_tile << 4) + lane;
            const bool valid_row = (lane < 16) && (row < valid_vocab);
            for (int p = wave_id; p < PredCount; p += 8) {
                float val = -INFINITY;
                if (valid_row) {
                    const float s0 = (partials[cur_b][0][p][lane] + partials[cur_b][1][p][lane])
                                   + (partials[cur_b][2][p][lane] + partials[cur_b][3][p][lane]);
                    const float s1 = (partials[cur_b][4][p][lane] + partials[cur_b][5][p][lane])
                                   + (partials[cur_b][6][p][lane] + partials[cur_b][7][p][lane]);
                    val = s0 + s1;
                }
                const bool beats = valid_row && (val > min_v[p]);
                uint64_t mask = __ballot(beats) & 0xFFFFull;
                while (mask) {
                    const int win_r = __ffsll(static_cast<long long>(mask)) - 1;
                    mask &= (mask - 1ull);
                    const float wv = __shfl(val, win_r, 32);
                    const int wi = (m_tile << 4) + win_r;
                    if (lane == 0) {
                        if (wv > min_v[p]) {
                            const int mp = min_pos[p];
                            top_v[p][mp] = wv;
                            top_i[p][mp] = wi;
                            float nm = top_v[p][0];
                            int np = 0;
                            #pragma unroll
                            for (int c = 1; c < df_top_k; ++c) {
                                if (top_v[p][c] < nm) { nm = top_v[p][c]; np = c; }
                            }
                            min_v[p] = nm;
                            min_pos[p] = np;
                        }
                    }
                }
            }
        }
        cur_b ^= 1;
    }
    df_lds_sync();

    for (int idx = threadIdx.x; idx < PredCount * df_top_k; idx += 256) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        const size_t dst_idx = (size_t(p) * df_head_blocks + blockIdx.x) * df_top_k + c;
        blk_vals[dst_idx] = top_v[p][c];
        blk_ids[dst_idx] = top_i[p][c];
    }
}

// Fast 8-way K-split DfQ4Tile16 LM head (256 threads = 8 waves, 32 vocab rows/iter, 2-deep 128-bit ntload, double-buffered partials!)
template<int PredCount>
__global__ __launch_bounds__(256) void df_lm_head_top16_stage1_q4_kernel(
        const DfQ4Tile16 * __restrict__ head_w, const DfQ8Act * __restrict__ pred_q8,
        int valid_vocab, float * __restrict__ blk_vals, int32_t * __restrict__ blk_ids) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = tid & 31;
    const int sub = lane >> 4; // 0..1 (2 tiles = 32 vocab rows/iter!)
    const int r = lane & 15;   // 0..15
    constexpr int blocks = df_width / 32; // 72 (72 / 8 = 9 iters!)
    const int m_tiles32 = (valid_vocab + 31) / 32;
    const int t0 = (m_tiles32 * int(blockIdx.x)) / df_head_blocks;
    const int t1 = (m_tiles32 * (int(blockIdx.x) + 1)) / df_head_blocks;
    const uint32_t v_off = uint32_t(r) * 16u;
    const uint32_t s_off = 256u + uint32_t(r) * 4u;

    __shared__ float partials[PredCount][8][32];
    __shared__ float top_v[PredCount][df_top_k];
    __shared__ int32_t top_i[PredCount][df_top_k];
    __shared__ float min_v[PredCount];
    __shared__ int32_t min_pos[PredCount];

    for (int idx = tid; idx < PredCount * df_top_k; idx += 256) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        top_v[p][c] = -INFINITY;
        top_i[p][c] = 0;
    }
    if (tid < PredCount) {
        min_v[tid] = -INFINITY;
        min_pos[tid] = 0;
    }
    df_lds_sync();

    for (int m32 = t0; m32 < t1; ++m32) {
        const int m_tile = m32 * 2 + sub;
        const bool tile_valid = ((m_tile << 4) < valid_vocab);
        const DfQ4Tile16 * __restrict__ tiles = head_w + size_t(tile_valid ? m_tile : (m32 * 2)) * blocks;
        float acc[PredCount]{};

        uint4 vA, vB;
        __half2 scA, scB;
        df_load_q4_tile16<true>(tiles + ks, v_off, s_off, vA, scA);
        df_load_q4_tile16<true>(tiles + ks + 8, v_off, s_off, vB, scB);
        for (int kb = ks; kb < blocks; kb += 8) {
            uint4 vC;
            __half2 scC;
            const int kb2 = kb + 16;
            if (kb2 < blocks) {
                df_load_q4_tile16<true>(tiles + kb2, v_off, s_off, vC, scC);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const DfUnpackedQ4 u = df_unpack_q4(vA, scA);
            #pragma unroll
            for (int p = 0; p < PredCount; ++p) {
                const DfQ8ActUni xu = df_load_q8_act_uni(pred_q8 + size_t(p) * blocks + kb);
                acc[p] += df_eval_q4_dot(u, xu);
            }
            vA = vB; scA = scB;
            vB = vC; scB = scC;
        }
        #pragma unroll
        for (int p = 0; p < PredCount; ++p) partials[p][ks][lane] = acc[p];
        df_lds_sync();

        {
            const int row = (m32 << 5) + lane;
            const bool valid_row = (row < valid_vocab);
            for (int p = wave_id; p < PredCount; p += 8) {
                float val = -INFINITY;
                if (valid_row) {
                    const float s0 = (partials[p][0][lane] + partials[p][1][lane]) + (partials[p][2][lane] + partials[p][3][lane]);
                    const float s1 = (partials[p][4][lane] + partials[p][5][lane]) + (partials[p][6][lane] + partials[p][7][lane]);
                    val = s0 + s1;
                }
                const bool beats = valid_row && (val > min_v[p]);
                uint32_t mask = static_cast<uint32_t>(__ballot(beats));
                while (mask) {
                    const int win_r = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    const float wv = __shfl(val, win_r, 32);
                    const int wi = (m32 << 5) + win_r;
                    if (lane == 0) {
                        if (wv > min_v[p]) {
                            const int mp = min_pos[p];
                            top_v[p][mp] = wv;
                            top_i[p][mp] = wi;
                            float nm = top_v[p][0];
                            int np = 0;
                            #pragma unroll
                            for (int c = 1; c < df_top_k; ++c) {
                                if (top_v[p][c] < nm) { nm = top_v[p][c]; np = c; }
                            }
                            min_v[p] = nm;
                            min_pos[p] = np;
                        }
                    }
                }
            }
        }
        df_lds_sync();
    }

    for (int idx = tid; idx < PredCount * df_top_k; idx += 256) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        const size_t dst_idx = (size_t(p) * df_head_blocks + blockIdx.x) * df_top_k + c;
        blk_vals[dst_idx] = top_v[p][c];
        blk_ids[dst_idx] = top_i[p][c];
    }
}

__global__ __launch_bounds__(256) void df_lm_head_top16_merge_kernel(
        const float * __restrict__ blk_vals, const int32_t * __restrict__ blk_ids,
        float * __restrict__ out_vals, int32_t * __restrict__ out_ids) {
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int total_n = df_head_blocks * df_top_k;
    constexpr int per_t = (total_n + 255) / 256;
    const float * __restrict__ vp = blk_vals + size_t(p) * total_n;
    const int32_t * __restrict__ ip = blk_ids + size_t(p) * total_n;

    float lv[per_t];
    int32_t li[per_t];
    #pragma unroll
    for (int j = 0; j < per_t; ++j) {
        const int idx = tid + j * 256;
        if (idx < total_n) {
            lv[j] = vp[idx];
            li[j] = ip[idx];
        } else {
            lv[j] = -INFINITY;
            li[j] = 0x7fffffff;
        }
    }

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_id;

    for (int k = 0; k < df_top_k; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < per_t; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor(bv, d, 32);
            const int32_t oi = __shfl_xor(bi, d, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wave_id] = bv; s_wi[wave_id] = bi; }
        df_lds_sync();
        if (wave_id == 0) {
            float gv = (lane < 8) ? s_wv[lane] : -INFINITY;
            int32_t gi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                const float ov = __shfl_xor(gv, d, 32);
                const int32_t oi = __shfl_xor(gi, d, 32);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                out_vals[p * df_top_k + k] = gv;
                out_ids[p * df_top_k + k] = gi;
                s_win_id = gi;
            }
        }
        df_lds_sync();
        const int32_t chosen = s_win_id;
        #pragma unroll
        for (int j = 0; j < per_t; ++j) {
            if (li[j] == chosen) { lv[j] = -INFINITY; li[j] = 0x7fffffff; }
        }
    }
}

// Fast 8-K-wave (256t) ZERO-DUPLICATE ntload 2-M-tile (32 rows/iter!) INT8-WMMA shared Decoder shadow LM Head
// (Q2HeadTile16 = 144 MiB or Q4HeadTile16 = 259 MiB, 0 B extra VRAM!).
// half_wave=0 loads tile m0 while half_wave=1 loads tile m1 -> 0 redundant ntload bytes, 2x fewer act loads & barriers!
template<int PredCount, int ShadowBits>
__global__ __launch_bounds__(256, (ShadowBits == 2 && PredCount <= 11) ? 8 : 4) void df_lm_head_top16_stage1_shadow_wmma_kernel(
        const void * __restrict__ head_shadow, const DfQ8Act * __restrict__ pred_q8,
        int valid_vocab, float * __restrict__ blk_vals, int32_t * __restrict__ blk_ids) {
    static_assert(ShadowBits == 2 || ShadowBits == 4);
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    constexpr int blocks = df_width / 32; // 72 (72 / 8 = 9 iters!)
    const int m_tiles = (valid_vocab + 15) / 16;
    const int m_pairs = (m_tiles + 1) >> 1;

    constexpr int n_pairs = (PredCount + 1) / 2;
    __shared__ float partials[8][n_pairs * 2][33];
    __shared__ float top_v[PredCount][df_top_k];
    __shared__ int32_t top_i[PredCount][df_top_k];
    __shared__ float min_v[PredCount];
    __shared__ int32_t min_pos[PredCount];

    for (int idx = threadIdx.x; idx < PredCount * df_top_k; idx += 256) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        top_v[p][c] = -INFINITY;
        top_i[p][c] = -1;
    }
    if (threadIdx.x < PredCount) {
        min_v[threadIdx.x] = -INFINITY;
        min_pos[threadIdx.x] = 0;
    }
    df_lds_sync();

    for (int mp = int(blockIdx.x); mp < m_pairs; mp += df_head_blocks) {
        const int m0 = mp * 2;
        const int m1 = m0 + 1;
        const bool has_m1 = (m1 < m_tiles);
        const int my_m = (half_wave == 0 || !has_m1) ? m0 : m1;
        float acc0[n_pairs]{};
        float acc1[n_pairs]{};

        if constexpr (ShadowBits == 2) {
            const DfQ2HeadTile16 * __restrict__ tiles =
                static_cast<const DfQ2HeadTile16 *>(head_shadow) + size_t(my_m) * blocks;
            const uint32_t v_off = uint32_t(a_lane) * 8u;
            const uint32_t s_off = 128u + uint32_t(a_lane) * 2u;
            uint2 wA;
            __half wsA;
            df_load_q2_head_tile16<true>(tiles + ks, v_off, s_off, wA, wsA);

            for (int kb = ks; kb < blocks; kb += 8) {
                uint2 wB{};
                __half wsB{};
                if (kb + 8 < blocks) {
                    df_load_q2_head_tile16<true>(tiles + kb + 8, v_off, s_off, wB, wsB);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                // Load activation ONCE and reuse across both m0 and m1!
                uint4 x_mine{0u, 0u, 0u, 0u};
                float xs_mine = 0.0f;
                int32_t xsum3_mine = 0;
                if (a_lane < PredCount) {
                    const DfQ8Act * __restrict__ xp = pred_q8 + size_t(a_lane) * blocks + kb;
                    x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                    xs_mine = xp->scale;
                    xsum3_mine = (int32_t(xp->sum_lo) + int32_t(xp->sum_hi)) * 3;
                }
                DfI8Frag a_lo, a_hi;
                df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

                // Zero-duplicate cross-halfwave weight exchange (3 shuffles!)
                const uint2 w_oth{__shfl_xor(wA.x, 16, 32), __shfl_xor(wA.y, 16, 32)};
                const float sw_m = __half2float(wsA);
                const float sw_o = __shfl_xor(sw_m, 16, 32);

                {
                    const uint2 w0 = half_wave ? w_oth : wA;
                    const float sw0 = half_wave ? sw_o : sw_m;
                    DfI32Acc iacc{};
                    {
                        const uint4 bu_lo{
                            w0.x & 0x03030303u, (w0.x >> 2) & 0x03030303u,
                            (w0.x >> 4) & 0x03030303u, (w0.x >> 6) & 0x03030303u
                        };
                        DfI8Frag b_lo;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        iacc = df_wmma_i8(a_lo, b_lo, iacc);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    {
                        const uint4 bu_hi{
                            w0.y & 0x03030303u, (w0.y >> 2) & 0x03030303u,
                            (w0.y >> 4) & 0x03030303u, (w0.y >> 6) & 0x03030303u
                        };
                        DfI8Frag b_hi;
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        iacc = df_wmma_i8(a_hi, b_hi, iacc);
                    }
                    #pragma unroll
                    for (int i = 0; i < n_pairs; ++i) {
                        const int tok_lane = 2 * i + half_wave;
                        const float sa = __shfl(xs_mine, tok_lane, 32);
                        const int32_t s3 = __shfl(xsum3_mine, tok_lane, 32);
                        acc0[i] = fmaf(float((iacc[i] << 1) - s3) * sw0, sa, acc0[i]);
                    }
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                if (has_m1) {
                    const uint2 w1 = half_wave ? wA : w_oth;
                    const float sw1 = half_wave ? sw_m : sw_o;
                    DfI32Acc iacc{};
                    {
                        const uint4 bu_lo{
                            w1.x & 0x03030303u, (w1.x >> 2) & 0x03030303u,
                            (w1.x >> 4) & 0x03030303u, (w1.x >> 6) & 0x03030303u
                        };
                        DfI8Frag b_lo;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        iacc = df_wmma_i8(a_lo, b_lo, iacc);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    {
                        const uint4 bu_hi{
                            w1.y & 0x03030303u, (w1.y >> 2) & 0x03030303u,
                            (w1.y >> 4) & 0x03030303u, (w1.y >> 6) & 0x03030303u
                        };
                        DfI8Frag b_hi;
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        iacc = df_wmma_i8(a_hi, b_hi, iacc);
                    }
                    #pragma unroll
                    for (int i = 0; i < n_pairs; ++i) {
                        const int tok_lane = 2 * i + half_wave;
                        const float sa = __shfl(xs_mine, tok_lane, 32);
                        const int32_t s3 = __shfl(xsum3_mine, tok_lane, 32);
                        acc1[i] = fmaf(float((iacc[i] << 1) - s3) * sw1, sa, acc1[i]);
                    }
                }
                wA = wB; wsA = wsB;
            }
        } else {
            const DfQ4HeadTile16 * __restrict__ tiles =
                static_cast<const DfQ4HeadTile16 *>(head_shadow) + size_t(my_m) * blocks;
            const uint32_t v_off = uint32_t(a_lane) * 16u;
            const uint32_t s_off = 256u + uint32_t(a_lane) * 2u;
            uint4 wA;
            __half wsA;
            df_load_q4_head_tile16<true>(tiles + ks, v_off, s_off, wA, wsA);

            for (int kb = ks; kb < blocks; kb += 8) {
                uint4 wB{};
                __half wsB{};
                if (kb + 8 < blocks) {
                    df_load_q4_head_tile16<true>(tiles + kb + 8, v_off, s_off, wB, wsB);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                uint4 x_mine{0u, 0u, 0u, 0u};
                float xs_mine = 0.0f;
                int32_t xsum8_mine = 0;
                if (a_lane < PredCount) {
                    const DfQ8Act * __restrict__ xp = pred_q8 + size_t(a_lane) * blocks + kb;
                    x_mine = *reinterpret_cast<const uint4 *>(&xp->q[half_wave * 4]);
                    xs_mine = xp->scale;
                    xsum8_mine = (int32_t(xp->sum_lo) + int32_t(xp->sum_hi)) << 3;
                }
                DfI8Frag a_lo, a_hi;
                df_swap_halfwave_i8(x_mine, half_wave, a_lo, a_hi);

                const uint4 w_oth{
                    __shfl_xor(wA.x, 16, 32), __shfl_xor(wA.y, 16, 32),
                    __shfl_xor(wA.z, 16, 32), __shfl_xor(wA.w, 16, 32)
                };
                const float sw_m = __half2float(wsA);
                const float sw_o = __shfl_xor(sw_m, 16, 32);
                const uint4 w0 = half_wave ? w_oth : wA;
                const float sw0 = half_wave ? sw_o : sw_m;
                const uint4 w1 = half_wave ? wA : w_oth;
                const float sw1 = half_wave ? sw_m : sw_o;

                {
                    DfI32Acc iacc{};
                    {
                        const uint4 bu_lo{
                            w0.x & 0x0f0f0f0fu, w0.y & 0x0f0f0f0fu,
                            w0.z & 0x0f0f0f0fu, w0.w & 0x0f0f0f0fu
                        };
                        DfI8Frag b_lo;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        iacc = df_wmma_i8(a_lo, b_lo, iacc);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    {
                        const uint4 bu_hi{
                            (w0.x >> 4) & 0x0f0f0f0fu, (w0.y >> 4) & 0x0f0f0f0fu,
                            (w0.z >> 4) & 0x0f0f0f0fu, (w0.w >> 4) & 0x0f0f0f0fu
                        };
                        DfI8Frag b_hi;
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        iacc = df_wmma_i8(a_hi, b_hi, iacc);
                    }
                    #pragma unroll
                    for (int i = 0; i < n_pairs; ++i) {
                        const int tok_lane = 2 * i + half_wave;
                        const float sa = __shfl(xs_mine, tok_lane, 32);
                        const int32_t s8 = __shfl(xsum8_mine, tok_lane, 32);
                        acc0[i] = fmaf(float(iacc[i] - s8) * sw0, sa, acc0[i]);
                    }
                }
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                if (has_m1) {
                    DfI32Acc iacc{};
                    {
                        const uint4 bu_lo{
                            w1.x & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu,
                            w1.z & 0x0f0f0f0fu, w1.w & 0x0f0f0f0fu
                        };
                        DfI8Frag b_lo;
                        __builtin_memcpy(&b_lo, &bu_lo, 16);
                        iacc = df_wmma_i8(a_lo, b_lo, iacc);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    {
                        const uint4 bu_hi{
                            (w1.x >> 4) & 0x0f0f0f0fu, (w1.y >> 4) & 0x0f0f0f0fu,
                            (w1.z >> 4) & 0x0f0f0f0fu, (w1.w >> 4) & 0x0f0f0f0fu
                        };
                        DfI8Frag b_hi;
                        __builtin_memcpy(&b_hi, &bu_hi, 16);
                        iacc = df_wmma_i8(a_hi, b_hi, iacc);
                    }
                    #pragma unroll
                    for (int i = 0; i < n_pairs; ++i) {
                        const int tok_lane = 2 * i + half_wave;
                        const float sa = __shfl(xs_mine, tok_lane, 32);
                        const int32_t s8 = __shfl(xsum8_mine, tok_lane, 32);
                        acc1[i] = fmaf(float(iacc[i] - s8) * sw1, sa, acc1[i]);
                    }
                }
                wA = wB; wsA = wsB;
            }
        }

        #pragma unroll
        for (int i = 0; i < n_pairs; ++i) {
            partials[ks][2 * i + half_wave][a_lane] = acc0[i];
            partials[ks][2 * i + half_wave][16 + a_lane] = acc1[i];
        }
        df_lds_sync();

        {
            const int row = (mp << 5) + lane;
            const bool valid_row = (row < valid_vocab);
            for (int p = wave_id; p < PredCount; p += 8) {
                float val = -INFINITY;
                if (valid_row) {
                    const float s0 = (partials[0][p][lane] + partials[1][p][lane])
                                   + (partials[2][p][lane] + partials[3][p][lane]);
                    const float s1 = (partials[4][p][lane] + partials[5][p][lane])
                                   + (partials[6][p][lane] + partials[7][p][lane]);
                    val = s0 + s1;
                }
                const bool beats = valid_row && (val > min_v[p]);
                uint32_t mask = static_cast<uint32_t>(__ballot(beats));
                while (mask) {
                    const int win_r = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    const float wv = __shfl(val, win_r, 32);
                    const int wi = (mp << 5) + win_r;
                    if (lane == 0) {
                        if (wv > min_v[p]) {
                            const int mp_i = min_pos[p];
                            top_v[p][mp_i] = wv;
                            top_i[p][mp_i] = wi;
                            float nm = top_v[p][0];
                            int np = 0;
                            #pragma unroll
                            for (int c = 1; c < df_top_k; ++c) {
                                if (top_v[p][c] < nm) { nm = top_v[p][c]; np = c; }
                            }
                            min_v[p] = nm;
                            min_pos[p] = np;
                        }
                    }
                }
            }
        }
        df_lds_sync();
    }
    df_lds_sync();

    for (int idx = threadIdx.x; idx < PredCount * df_top_k; idx += 256) {
        const int p = idx / df_top_k;
        const int c = idx % df_top_k;
        const size_t dst_idx = (size_t(p) * df_head_blocks + blockIdx.x) * df_top_k + c;
        blk_vals[dst_idx] = top_v[p][c];
        blk_ids[dst_idx] = top_i[p][c];
    }
}

__device__ __forceinline__ void df_load_q8_row32_nt(
        const Q8Tile16 & tw, int r_row, uint4 & v0, uint4 & v1, __half & sc) {
    v0 = df_ntload_u4(reinterpret_cast<const uint4 *>(&tw.values[r_row][0]));
    v1 = df_ntload_u4(reinterpret_cast<const uint4 *>(&tw.values[r_row][4]));
#if defined(__HIP_DEVICE_COMPILE__)
    const uint16_t raw = __builtin_nontemporal_load(
        (const uint16_t __attribute__((address_space(1))) *)(reinterpret_cast<const uint16_t *>(&tw.scales[r_row])));
    __builtin_memcpy(&sc, &raw, 2);
#else
    sc = tw.scales[r_row];
#endif
}

// Stage-2 merge + exact Q8Tile16 ntload rescore of top-64 Stage-1 shadow candidates -> exact Q8 top-16 logits/IDs!
// Preserves calibrated UBTree/CandidateSelector probabilities at <0.015 ms overhead.
__global__ __launch_bounds__(256) void df_lm_head_top16_merge_rerank_kernel(
        const float * __restrict__ blk_vals, const int32_t * __restrict__ blk_ids,
        const Q8Tile16 * __restrict__ head_q8, const DfQ8Act * __restrict__ pred_q8,
        int valid_vocab, float * __restrict__ out_vals, int32_t * __restrict__ out_ids) {
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int blocks = df_width / 32; // 72
    constexpr int total_n = df_head_blocks * df_top_k;
    constexpr int per_t = (total_n + 255) / 256;
    constexpr uint32_t kMaxCand = 64u;

    alignas(16) __shared__ uint4 s_xlo[blocks];
    alignas(16) __shared__ uint4 s_xhi[blocks];
    __shared__ float s_xsc[blocks];
    __shared__ float s_wmax[8];
    __shared__ float s_wmin[8];
    __shared__ uint32_t s_wcnt[8];
    __shared__ float s_bcast_f[2];
    __shared__ uint32_t s_bcast_u;
    __shared__ uint32_t s_cnt;
    __shared__ int32_t s_cand[kMaxCand];
    __shared__ float s_exact[kMaxCand];

    if (tid < blocks) {
        const DfQ8Act * __restrict__ xp = pred_q8 + size_t(p) * blocks + tid;
        s_xlo[tid] = *reinterpret_cast<const uint4 *>(&xp->q[0]);
        s_xhi[tid] = *reinterpret_cast<const uint4 *>(&xp->q[4]);
        s_xsc[tid] = xp->scale;
    }

    const float * __restrict__ vp = blk_vals + size_t(p) * total_n;
    const int32_t * __restrict__ ip = blk_ids + size_t(p) * total_n;
    float lv[per_t];
    int32_t li[per_t];
    float lmax = -INFINITY;
    float lmin = INFINITY;
    #pragma unroll
    for (int j = 0; j < per_t; ++j) {
        const int idx = tid + j * 256;
        if (idx < total_n) {
            const float v = vp[idx];
            const int32_t id = ip[idx];
            if (isfinite(v) && id >= 0 && id < valid_vocab) {
                lv[j] = v;
                li[j] = id;
                if (v > lmax) lmax = v;
                if (v < lmin) lmin = v;
            } else {
                lv[j] = -INFINITY;
                li[j] = -1;
            }
        } else {
            lv[j] = -INFINITY;
            li[j] = -1;
        }
    }

    lmax = df_wave_max(lmax);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) lmin = fminf(lmin, __shfl_xor(lmin, d, 32));
    if (lane == 0) { s_wmax[wave_id] = lmax; s_wmin[wave_id] = lmin; }
    df_lds_sync();
    if (wave_id == 0) {
        float gm = (lane < 8) ? s_wmax[lane] : -INFINITY;
        float gn = (lane < 8) ? s_wmin[lane] : INFINITY;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            gm = fmaxf(gm, __shfl_xor(gm, d, 32));
            gn = fminf(gn, __shfl_xor(gn, d, 32));
        }
        if (lane == 0) {
            s_bcast_f[0] = gn;
            s_bcast_f[1] = gm;
            s_cnt = 0u;
        }
    }
    df_lds_sync();

    float lo = s_bcast_f[0];
    float hi = s_bcast_f[1];
    if (isfinite(lo) && isfinite(hi) && hi > lo) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const float mid = 0.5f * (lo + hi);
            uint32_t c = 0u;
            #pragma unroll
            for (int j = 0; j < per_t; ++j) {
                if (li[j] >= 0 && lv[j] >= mid) ++c;
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) c += __shfl_xor(c, d, 32);
            if (lane == 0) s_wcnt[wave_id] = c;
            df_lds_sync();
            if (wave_id == 0) {
                uint32_t tot = (lane < 8) ? s_wcnt[lane] : 0u;
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1) tot += __shfl_xor(tot, d, 32);
                if (lane == 0) s_bcast_u = tot;
            }
            df_lds_sync();
            if (s_bcast_u > kMaxCand) lo = mid;
            else hi = mid;
        }
    }

    // Pass 1: collect all >= hi (guaranteed <= kMaxCand)
    #pragma unroll
    for (int j = 0; j < per_t; ++j) {
        if (li[j] >= 0 && lv[j] >= hi) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < kMaxCand) s_cand[pos] = li[j];
        }
    }
    df_lds_sync();
    // Pass 2: top up from [lo, hi) up to kMaxCand so we always have >= 16 candidates
    if (s_cnt < kMaxCand) {
        #pragma unroll
        for (int j = 0; j < per_t; ++j) {
            if (li[j] >= 0 && lv[j] >= lo && lv[j] < hi) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kMaxCand) s_cand[pos] = li[j];
            }
        }
    }
    df_lds_sync();

    const int n_cand = int(s_cnt < kMaxCand ? s_cnt : kMaxCand);
    // Exact Q8Tile16 ntload rescore of all n_cand candidates across 8 waves!
    auto dot32 = [](uint4 v0, uint4 v1, __half ws, uint4 xlo, uint4 xhi, float xsc) -> float {
        const float sc = __half2float(ws) * xsc;
        int32_t a0 = df_sdot4(v0.x, xlo.x, 0);
        a0 = df_sdot4(v0.y, xlo.y, a0);
        a0 = df_sdot4(v0.z, xlo.z, a0);
        a0 = df_sdot4(v0.w, xlo.w, a0);
        int32_t a1 = df_sdot4(v1.x, xhi.x, 0);
        a1 = df_sdot4(v1.y, xhi.y, a1);
        a1 = df_sdot4(v1.z, xhi.z, a1);
        a1 = df_sdot4(v1.w, xhi.w, a1);
        return float(a0 + a1) * sc;
    };
    for (int c = wave_id; c < n_cand; c += 8) {
        const int row = s_cand[c];
        const int m_tile = row >> 4;
        const int r_row = row & 15;
        const Q8Tile16 * __restrict__ tw_base = head_q8 + size_t(m_tile) * blocks;
        uint4 v0a, v1a, v0b, v1b, v0c{}, v1c{};
        __half sa, sb, sc_h{};
        df_load_q8_row32_nt(tw_base[lane], r_row, v0a, v1a, sa);
        df_load_q8_row32_nt(tw_base[lane + 32], r_row, v0b, v1b, sb);
        if (lane < 8) {
            df_load_q8_row32_nt(tw_base[lane + 64], r_row, v0c, v1c, sc_h);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        float sum = dot32(v0a, v1a, sa, s_xlo[lane], s_xhi[lane], s_xsc[lane])
                  + dot32(v0b, v1b, sb, s_xlo[lane + 32], s_xhi[lane + 32], s_xsc[lane + 32]);
        if (lane < 8) {
            sum += dot32(v0c, v1c, sc_h, s_xlo[lane + 64], s_xhi[lane + 64], s_xsc[lane + 64]);
        }
        sum = df_wave_sum(sum);
        if (lane == 0) s_exact[c] = sum;
    }
    df_lds_sync();

    // Wave 0 extracts exact top-16 sorted (2 candidates per lane -> 0 barriers!)
    if (wave_id == 0) {
        float ev0 = (lane < n_cand) ? s_exact[lane] : -INFINITY;
        int32_t ei0 = (lane < n_cand) ? s_cand[lane] : 0x7fffffff;
        float ev1 = (lane + 32 < n_cand) ? s_exact[lane + 32] : -INFINITY;
        int32_t ei1 = (lane + 32 < n_cand) ? s_cand[lane + 32] : 0x7fffffff;
        for (int k = 0; k < df_top_k; ++k) {
            float bv = ev0;
            int32_t bi = ei0;
            if (ev1 > bv || (ev1 == bv && ei1 < bi)) { bv = ev1; bi = ei1; }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_xor(bv, d, 32);
                const int32_t oi = __shfl_xor(bi, d, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                out_vals[p * df_top_k + k] = bv;
                out_ids[p * df_top_k + k] = (bi == 0x7fffffff) ? 0 : bi;
            }
            if (ei0 == bi) { ev0 = -INFINITY; ei0 = 0x7fffffff; }
            if (ei1 == bi) { ev1 = -INFINITY; ei1 = 0x7fffffff; }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. On-GPU CandidateSelector (BF16 or Q8Row256, greedy + top_p-aligned stochastic!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float df_uniform_from_seed(uint64_t seed, uint64_t step) {
    uint64_t z = seed + (step + 1ull) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return float(z >> 40) * (1.0f / 16777216.0f);
}

template<bool CbQ8>
__global__ __launch_bounds__(256) void df_candidate_selector_kernel(
        const float * __restrict__ h_proj,
        const void * __restrict__ pred_cb_raw,
        const void * __restrict__ succ_cb_raw,
        const float * __restrict__ unary_vals,
        const int32_t * __restrict__ cand_ids,
        const DfStepParams * __restrict__ step,
        int anchor_imm, float temp_imm, float top_p_imm, uint64_t seed_imm, int pred_count,
        int viterbi_mode, inkling_dflash2_draft_out * __restrict__ out) {
    const int anchor_token = step ? step->anchor_token : anchor_imm;
    const float temperature = step ? step->temperature : temp_imm;
    const float top_p = step ? step->top_p : top_p_imm;
    const uint64_t rng_seed = step ? step->rng_seed : seed_imm;
    const int tid = threadIdx.x;
    const int cand = tid >> 4; // 0..15
    const int sub = tid & 15;  // 0..15 (16 dims/thread)

    __shared__ float s_ctx[df_sel_rank];
    __shared__ float s_hp[df_sel_rank];
    __shared__ float s_scores[df_top_k];
    __shared__ int32_t s_prev;
    __shared__ float s_dp[2][df_top_k];
    __shared__ float s_best_prob[df_max_pred][df_top_k];
    __shared__ uint8_t s_bp[df_max_pred][df_top_k];
    __shared__ int32_t s_cids[df_max_pred][df_top_k];
    __shared__ float s_ep[df_top_k];
    __shared__ uint8_t s_chosen[df_max_pred];

    if (tid == 0) {
        s_prev = anchor_token;
        out->pred_count = pred_count;
    }
    if (viterbi_mode > 0 && temperature <= 0.0f) {
        for (int idx = tid; idx < pred_count * df_top_k; idx += 256) {
            const int p = idx / df_top_k;
            const int c = idx % df_top_k;
            const int raw_cid = cand_ids[idx];
            const int cid = (raw_cid >= 0 && raw_cid < 201024) ? raw_cid : 0;
            s_cids[p][c] = cid;
            out->cand_ids[p][c] = cid;
        }
        df_lds_sync();

        auto load_pred_elem = [&](int prev_tok) -> float {
            const int prev = (prev_tok >= 0 && prev_tok < 201024) ? prev_tok : 0;
            if constexpr (CbQ8) {
                const DfQ8Row256 & prow = static_cast<const DfQ8Row256 *>(pred_cb_raw)[prev];
                const uint32_t word = prow.q[tid >> 2];
                const int8_t qv = static_cast<int8_t>((word >> ((tid & 3) * 8)) & 0xFFu);
                return float(qv) * __half2float(prow.scale);
            } else {
                const uint16_t * pred_cb = static_cast<const uint16_t *>(pred_cb_raw);
                return df_bf16_to_f32(pred_cb[size_t(prev) * df_sel_rank + tid]);
            }
        };

        auto eval_cand_scores = [&](int pos, const uint4 & sw4_a, const uint4 & sw4_b, float ssc_q8) {
            float dot = 0.0f;
            if constexpr (CbQ8) {
                const uint32_t ws[4] = {sw4_a.x, sw4_a.y, sw4_a.z, sw4_a.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d0 = sub * 16 + j * 4;
                    const uint32_t ww = ws[j];
                    dot = fmaf(s_ctx[d0 + 0], float(static_cast<int8_t>(ww & 0xFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 1], float(static_cast<int8_t>((ww >> 8) & 0xFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 2], float(static_cast<int8_t>((ww >> 16) & 0xFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 3], float(static_cast<int8_t>(ww >> 24)), dot);
                }
                dot *= ssc_q8;
            } else {
                const uint32_t w8[8] = {sw4_a.x, sw4_a.y, sw4_a.z, sw4_a.w, sw4_b.x, sw4_b.y, sw4_b.z, sw4_b.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d0 = sub * 16 + j * 2;
                    const uint32_t ww = w8[j];
                    dot = fmaf(s_ctx[d0 + 0], df_bf16_to_f32(uint16_t(ww & 0xFFFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 1], df_bf16_to_f32(uint16_t(ww >> 16)), dot);
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            if (sub == 0) {
                const float raw = unary_vals[pos * df_top_k + cand] + dot;
                s_scores[cand] = df_softcap * tanhf(raw * (1.0f / df_softcap));
            }
        };

        auto load_succ_tile = [&](int cid_cur, uint4 & sw4_a, uint4 & sw4_b, float & ssc_q8) {
            if constexpr (CbQ8) {
                const DfQ8Row256 & srow = static_cast<const DfQ8Row256 *>(succ_cb_raw)[cid_cur];
                ssc_q8 = __half2float(srow.scale);
                sw4_a = *reinterpret_cast<const uint4 *>(&srow.q[sub * 4]);
                sw4_b = uint4{0u, 0u, 0u, 0u};
            } else {
                const uint16_t * __restrict__ srow = static_cast<const uint16_t *>(succ_cb_raw) + size_t(cid_cur) * df_sel_rank + sub * 16;
                sw4_a = *reinterpret_cast<const uint4 *>(srow);
                sw4_b = *reinterpret_cast<const uint4 *>(srow + 8);
                ssc_q8 = 1.0f;
            }
        };

        if (viterbi_mode == 3 || viterbi_mode == 4) {
            // Exact Backward Bellman DP directly maximizing Expected Accepted Length E[tau]:
            //   V_{pos}(u) = max_v P(v | u) * (1 + V_{pos+1}(v)), V_P(u) = 0
            // Mode 4: Confidence-gated sharpened Bellman DP (beta=1.35): if pos=0 greedy prob >= 0.60,
            // skips Bellman completely (zero overhead on confident code/json/reasoning; boosts uncertain prose!).
            const bool gated = (viterbi_mode == 4);
            const float bell_beta = gated ? 1.35f : 1.0f;
            if (gated) {
                s_hp[tid] = h_proj[tid];
                const int cid0 = s_cids[0][cand];
                uint4 sw4_0a, sw4_0b;
                float ssc_0;
                load_succ_tile(cid0, sw4_0a, sw4_0b, ssc_0);
                s_ctx[tid] = load_pred_elem(anchor_token) * s_hp[tid];
                df_lds_sync();
                eval_cand_scores(0, sw4_0a, sw4_0b, ssc_0);
                df_lds_sync();
                __shared__ int s_skip_bell;
                if (tid == 0) {
                    float m0 = s_scores[0];
                    for (int c = 1; c < df_top_k; ++c) m0 = fmaxf(m0, s_scores[c]);
                    float s0 = 0.0f;
                    for (int c = 0; c < df_top_k; ++c) s0 += expf(s_scores[c] - m0);
                    const float p0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
                    s_skip_bell = (p0 >= 0.60f) ? 1 : 0;
                }
                df_lds_sync();
                if (s_skip_bell) goto greedy_fallback_path;
            }
            if (tid < df_top_k) s_dp[0][tid] = 0.0f;
            df_lds_sync();
            int cur_buf = 0;
            #pragma nounroll
            for (int pos = pred_count - 1; pos >= 0; --pos) {
                const int nxt_buf = cur_buf ^ 1;
                s_hp[tid] = h_proj[size_t(pos) * df_sel_rank + tid];
                const int cid_cur = s_cids[pos][cand];
                uint4 sw4_a, sw4_b;
                float ssc_q8;
                load_succ_tile(cid_cur, sw4_a, sw4_b, ssc_q8);
                df_lds_sync();
                const int n_prev = (pos == 0) ? 1 : df_top_k;
                #pragma nounroll
                for (int pu = 0; pu < n_prev; ++pu) {
                    const int prev_tok = (pos == 0) ? anchor_token : s_cids[pos - 1][pu];
                    s_ctx[tid] = load_pred_elem(prev_tok) * s_hp[tid];
                    df_lds_sync();
                    eval_cand_scores(pos, sw4_a, sw4_b, ssc_q8);
                    df_lds_sync();
                    if (tid == 0) {
                        float ms = s_scores[0];
                        for (int c = 1; c < df_top_k; ++c) ms = fmaxf(ms, s_scores[c]);
                        float se = 0.0f;
                        for (int c = 0; c < df_top_k; ++c) { s_ep[c] = expf((s_scores[c] - ms) * bell_beta); se += s_ep[c]; }
                        const float inv_se = (se > 0.0f) ? (1.0f / se) : (1.0f / float(df_top_k));
                        float best_val = -1.0f;
                        int best_v = 0;
                        float best_p = 0.0f;
                        for (int v = 0; v < df_top_k; ++v) {
                            const float pv = s_ep[v] * inv_se;
                            const float val = pv * (1.0f + s_dp[cur_buf][v]);
                            if (val > best_val) { best_val = val; best_v = v; best_p = pv; }
                        }
                        s_dp[nxt_buf][pu] = best_val;
                        s_bp[pos][pu] = static_cast<uint8_t>(best_v);
                        // Store calibrated T=1 confidence for Bayes block sizing
                        float s1 = 0.0f;
                        for (int c = 0; c < df_top_k; ++c) s1 += expf(s_scores[c] - ms);
                        s_best_prob[pos][pu] = (s1 > 0.0f) ? (expf(s_scores[best_v] - ms) / s1) : best_p;
                    }
                    df_lds_sync();
                }
                cur_buf = nxt_buf;
            }
            if (tid == 0) {
                int u = 0;
                for (int pos = 0; pos < pred_count; ++pos) {
                    const int v = int(s_bp[pos][u]);
                    out->draft_tokens[pos] = s_cids[pos][v];
                    out->conf[pos] = s_best_prob[pos][u];
                    for (int c = 0; c < df_top_k; ++c) out->q_probs[pos][c] = (c == v) ? 1.0f : 0.0f;
                    u = v;
                }
            }
            return;
        }

        // Forward Exact 16-state Viterbi DP: mode 1 = log_softmax joint prob, mode 2 = raw score sum
        int cur_buf = 0;
        #pragma nounroll
        for (int pos = 0; pos < pred_count; ++pos) {
            const int nxt_buf = cur_buf ^ 1;
            s_hp[tid] = h_proj[size_t(pos) * df_sel_rank + tid];
            const int cid_cur = s_cids[pos][cand];
            uint4 sw4_a, sw4_b;
            float ssc_q8;
            load_succ_tile(cid_cur, sw4_a, sw4_b, ssc_q8);
            df_lds_sync();
            const int n_prev = (pos == 0) ? 1 : df_top_k;
            #pragma nounroll
            for (int pu = 0; pu < n_prev; ++pu) {
                const int prev_tok = (pos == 0) ? anchor_token : s_cids[pos - 1][pu];
                s_ctx[tid] = load_pred_elem(prev_tok) * s_hp[tid];
                df_lds_sync();
                eval_cand_scores(pos, sw4_a, sw4_b, ssc_q8);
                df_lds_sync();
                if (tid == 0) {
                    float ms = s_scores[0];
                    for (int c = 1; c < df_top_k; ++c) ms = fmaxf(ms, s_scores[c]);
                    float se = 0.0f;
                    for (int c = 0; c < df_top_k; ++c) { s_ep[c] = expf(s_scores[c] - ms); se += s_ep[c]; }
                    const float lse = ms + logf(fmaxf(se, 1e-30f));
                    const float inv_se = (se > 0.0f) ? (1.0f / se) : (1.0f / float(df_top_k));
                    const float prev_dp = (pos == 0) ? 0.0f : s_dp[cur_buf][pu];
                    for (int v = 0; v < df_top_k; ++v) {
                        const float edge = (viterbi_mode == 2) ? s_scores[v] : (s_scores[v] - lse);
                        const float cand_dp = prev_dp + edge;
                        if (pu == 0 || cand_dp > s_dp[nxt_buf][v]) {
                            s_dp[nxt_buf][v] = cand_dp;
                            s_bp[pos][v] = static_cast<uint8_t>(pu);
                            s_best_prob[pos][v] = s_ep[v] * inv_se;
                        }
                    }
                }
                df_lds_sync();
            }
            cur_buf = nxt_buf;
        }
        if (tid == 0) {
            int best_v = 0;
            float bv = s_dp[cur_buf][0];
            for (int c = 1; c < df_top_k; ++c) {
                if (s_dp[cur_buf][c] > bv) { bv = s_dp[cur_buf][c]; best_v = c; }
            }
            int v = best_v;
            for (int pos = pred_count - 1; pos >= 0; --pos) {
                s_chosen[pos] = static_cast<uint8_t>(v);
                v = int(s_bp[pos][v]);
            }
            for (int pos = 0; pos < pred_count; ++pos) {
                const int cv = int(s_chosen[pos]);
                out->draft_tokens[pos] = s_cids[pos][cv];
                out->conf[pos] = s_best_prob[pos][cv];
                for (int c = 0; c < df_top_k; ++c) out->q_probs[pos][c] = (c == cv) ? 1.0f : 0.0f;
            }
        }
        return;
    }
greedy_fallback_path:
    df_lds_sync();

    for (int pos = 0; pos < pred_count; ++pos) {
        const int raw_prev = s_prev;
        const int prev = (raw_prev >= 0 && raw_prev < 201024) ? raw_prev : 0;
        float pv = 0.0f;
        if constexpr (CbQ8) {
            const DfQ8Row256 & prow = static_cast<const DfQ8Row256 *>(pred_cb_raw)[prev];
            const uint32_t word = prow.q[tid >> 2];
            const int8_t qv = static_cast<int8_t>((word >> ((tid & 3) * 8)) & 0xFFu);
            pv = float(qv) * __half2float(prow.scale);
        } else {
            const uint16_t * pred_cb = static_cast<const uint16_t *>(pred_cb_raw);
            pv = df_bf16_to_f32(pred_cb[size_t(prev) * df_sel_rank + tid]);
        }
        s_ctx[tid] = pv * h_proj[size_t(pos) * df_sel_rank + tid];
        df_lds_sync();

        const int raw_cid = cand_ids[pos * df_top_k + cand];
        const int cid = (raw_cid >= 0 && raw_cid < 201024) ? raw_cid : 0;
        float dot = 0.0f;
        if constexpr (CbQ8) {
            const DfQ8Row256 & srow = static_cast<const DfQ8Row256 *>(succ_cb_raw)[cid];
            const float ssc = __half2float(srow.scale);
            const uint4 w4 = *reinterpret_cast<const uint4 *>(&srow.q[sub * 4]);
            const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d0 = sub * 16 + j * 4;
                const uint32_t ww = ws[j];
                dot = fmaf(s_ctx[d0 + 0], float(static_cast<int8_t>(ww & 0xFFu)), dot);
                dot = fmaf(s_ctx[d0 + 1], float(static_cast<int8_t>((ww >> 8) & 0xFFu)), dot);
                dot = fmaf(s_ctx[d0 + 2], float(static_cast<int8_t>((ww >> 16) & 0xFFu)), dot);
                dot = fmaf(s_ctx[d0 + 3], float(static_cast<int8_t>(ww >> 24)), dot);
            }
            dot *= ssc;
        } else {
            const uint16_t * __restrict__ srow = static_cast<const uint16_t *>(succ_cb_raw) + size_t(cid) * df_sel_rank + sub * 16;
            const uint4 wa = *reinterpret_cast<const uint4 *>(srow);
            const uint4 wb = *reinterpret_cast<const uint4 *>(srow + 8);
            const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d0 = sub * 16 + j * 2;
                const uint32_t ww = w8[j];
                dot = fmaf(s_ctx[d0 + 0], df_bf16_to_f32(uint16_t(ww & 0xFFFFu)), dot);
                dot = fmaf(s_ctx[d0 + 1], df_bf16_to_f32(uint16_t(ww >> 16)), dot);
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (sub == 0) {
            const float raw = unary_vals[pos * df_top_k + cand] + dot;
            s_scores[cand] = df_softcap * tanhf(raw * (1.0f / df_softcap));
            out->cand_ids[pos][cand] = cid;
        }
        df_lds_sync();

        if (tid == 0) {
            int best = 0;
            if (temperature <= 0.0f) {
                float bv = s_scores[0];
                for (int c = 1; c < df_top_k; ++c) {
                    if (s_scores[c] > bv) { bv = s_scores[c]; best = c; }
                }
                for (int c = 0; c < df_top_k; ++c) out->q_probs[pos][c] = (c == best) ? 1.0f : 0.0f;
            } else {
                const float inv_t = 1.0f / temperature;
                float ms = s_scores[0] * inv_t;
                for (int c = 1; c < df_top_k; ++c) ms = fmaxf(ms, s_scores[c] * inv_t);
                float probs[df_top_k];
                float sum_p = 0.0f;
                for (int c = 0; c < df_top_k; ++c) {
                    probs[c] = expf(s_scores[c] * inv_t - ms);
                    sum_p += probs[c];
                }
                const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / float(df_top_k));
                for (int c = 0; c < df_top_k; ++c) probs[c] *= inv_sum;

                // Optional top_p nucleus alignment (100% lossless — boosts Leviathan sum(min(p, q))!)
                if (top_p > 0.0f && top_p < 1.0f) {
                    int order[df_top_k];
                    for (int c = 0; c < df_top_k; ++c) order[c] = c;
                    for (int i = 1; i < df_top_k; ++i) {
                        const int key = order[i];
                        const float kp = probs[key];
                        int j = i - 1;
                        while (j >= 0 && probs[order[j]] < kp) {
                            order[j + 1] = order[j];
                            --j;
                        }
                        order[j + 1] = key;
                    }
                    float kept_cdf = 0.0f;
                    int cut = df_top_k;
                    for (int i = 0; i < df_top_k; ++i) {
                        kept_cdf += probs[order[i]];
                        if (kept_cdf >= top_p) { cut = i + 1; break; }
                    }
                    for (int i = cut; i < df_top_k; ++i) probs[order[i]] = 0.0f;
                    const float inv_k = (kept_cdf > 0.0f) ? (1.0f / kept_cdf) : 1.0f;
                    for (int i = 0; i < cut; ++i) probs[order[i]] *= inv_k;
                }

                const float u = df_uniform_from_seed(rng_seed, uint64_t(pos));
                float cdf = 0.0f;
                best = df_top_k - 1;
                bool picked = false;
                for (int c = 0; c < df_top_k; ++c) {
                    const float pr = probs[c];
                    out->q_probs[pos][c] = pr;
                    if (pr > 0.0f) {
                        cdf += pr;
                        if (!picked && u < cdf) { best = c; picked = true; }
                    }
                }
                if (!picked) {
                    for (int c = 0; c < df_top_k; ++c) {
                        if (probs[c] > 0.0f) { best = c; break; }
                    }
                }
            }
            // Calibrated T=1 softmax confidence over top-16 candidates (always populated, even at T=0!)
            float m1 = s_scores[0];
            for (int c = 1; c < df_top_k; ++c) m1 = fmaxf(m1, s_scores[c]);
            float s1 = 0.0f;
            for (int c = 0; c < df_top_k; ++c) s1 += expf(s_scores[c] - m1);
            out->conf[pos] = (s1 > 0.0f) ? (expf(s_scores[best] - m1) / s1) : (1.0f / float(df_top_k));

            const int raw_chosen = cand_ids[pos * df_top_k + best];
            const int chosen_tok = (raw_chosen >= 0 && raw_chosen < 201024) ? raw_chosen : 0;
            out->draft_tokens[pos] = chosen_tok;
            s_prev = chosen_tok;
        }
        df_lds_sync();
    }
}

// ---------------------------------------------------------------------------
// 6b. On-GPU UBTree Parallel Tree Builder with Depth Calibration (BF16 or Q8Row256)
// ---------------------------------------------------------------------------
template<bool CbQ8>
__global__ __launch_bounds__(256) void df_ubtree_builder_kernel(
        const float * __restrict__ h_proj,
        const void * __restrict__ pred_cb_raw,
        const void * __restrict__ succ_cb_raw,
        const float * __restrict__ unary_vals,
        const int32_t * __restrict__ cand_ids,
        const DfStepParams * __restrict__ step,
        int anchor_imm, int pred_count,
        float lam_decay, float cal_temp, int max_branch,
        inkling_dflash2_tree_out * __restrict__ out) {
    const int anchor_token = step ? step->anchor_token : anchor_imm;
    const int tid = threadIdx.x;
    const int cand = tid >> 4; // 0..15
    const int sub = tid & 15;  // 0..15
    const float inv_cal = (cal_temp > 1e-4f) ? (1.0f / cal_temp) : 1.0f;
    const int eff_branch = (max_branch < 1) ? 1 : ((max_branch > df_top_k) ? df_top_k : max_branch);

    __shared__ float    s_ctx[df_sel_rank];
    __shared__ float    s_scores[df_top_k];
    __shared__ float    s_probs[df_top_k];
    __shared__ int32_t  s_cids[df_top_k];
    __shared__ int32_t  s_node_tok[df_max_block];
    __shared__ int8_t   s_node_par[df_max_block];
    __shared__ int8_t   s_node_dep[df_max_block];
    __shared__ uint16_t s_node_mask[df_max_block];
    __shared__ float    s_est_tau[df_max_block];
    __shared__ float    s_pool_p[128];
    __shared__ int32_t  s_pool_tok[128];
    __shared__ int8_t   s_pool_par[128];
    __shared__ int8_t   s_pool_dep[128];
    __shared__ float    s_wbest_p[4];
    __shared__ int32_t  s_wbest_i[4];
    __shared__ int32_t  s_pool_n;
    __shared__ int32_t  s_n_nodes;
    __shared__ int32_t  s_cur_idx;
    __shared__ int32_t  s_cur_tok;
    __shared__ int32_t  s_cur_pos;
    __shared__ float    s_cur_prob;
    __shared__ float    s_root_top1;

    if (tid == 0) {
        s_node_tok[0] = anchor_token;
        s_node_par[0] = -1;
        s_node_dep[0] = 0;
        s_node_mask[0] = 1u;
        s_est_tau[0] = 1.0f;
        s_pool_n = 0;
        s_n_nodes = 1;
        s_cur_idx = 0;
        s_cur_tok = anchor_token;
        s_cur_pos = 0;
        s_cur_prob = 1.0f;
        s_root_top1 = 0.0f;
    }
    df_lds_sync();

    const int budget = pred_count + 1; // 8, 12, or 16
    #pragma nounroll
    for (int step_i = 0; step_i < pred_count; ++step_i) {
        const int cur_idx = s_cur_idx;
        const int pos = s_cur_pos;
        if (cur_idx >= 0 && pos < pred_count) {
            const int raw_prev = s_cur_tok;
            const int prev = (raw_prev >= 0 && raw_prev < 201024) ? raw_prev : 0;
            float pv = 0.0f;
            if constexpr (CbQ8) {
                const DfQ8Row256 & prow = static_cast<const DfQ8Row256 *>(pred_cb_raw)[prev];
                const uint32_t word = prow.q[tid >> 2];
                const int8_t qv = static_cast<int8_t>((word >> ((tid & 3) * 8)) & 0xFFu);
                pv = float(qv) * __half2float(prow.scale);
            } else {
                const uint16_t * pred_cb = static_cast<const uint16_t *>(pred_cb_raw);
                pv = df_bf16_to_f32(pred_cb[size_t(prev) * df_sel_rank + tid]);
            }
            s_ctx[tid] = pv * h_proj[size_t(pos) * df_sel_rank + tid];
            df_lds_sync();

            const int raw_cid = cand_ids[pos * df_top_k + cand];
            const int cid = (raw_cid >= 0 && raw_cid < 201024) ? raw_cid : 0;
            float dot = 0.0f;
            if constexpr (CbQ8) {
                const DfQ8Row256 & srow = static_cast<const DfQ8Row256 *>(succ_cb_raw)[cid];
                const float ssc = __half2float(srow.scale);
                const uint4 w4 = *reinterpret_cast<const uint4 *>(&srow.q[sub * 4]);
                const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d0 = sub * 16 + j * 4;
                    const uint32_t ww = ws[j];
                    dot = fmaf(s_ctx[d0 + 0], float(static_cast<int8_t>(ww & 0xFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 1], float(static_cast<int8_t>((ww >> 8) & 0xFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 2], float(static_cast<int8_t>((ww >> 16) & 0xFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 3], float(static_cast<int8_t>(ww >> 24)), dot);
                }
                dot *= ssc;
            } else {
                const uint16_t * __restrict__ srow = static_cast<const uint16_t *>(succ_cb_raw) + size_t(cid) * df_sel_rank + sub * 16;
                const uint4 wa = *reinterpret_cast<const uint4 *>(srow);
                const uint4 wb = *reinterpret_cast<const uint4 *>(srow + 8);
                const uint32_t w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d0 = sub * 16 + j * 2;
                    const uint32_t ww = w8[j];
                    dot = fmaf(s_ctx[d0 + 0], df_bf16_to_f32(uint16_t(ww & 0xFFFFu)), dot);
                    dot = fmaf(s_ctx[d0 + 1], df_bf16_to_f32(uint16_t(ww >> 16)), dot);
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            if (sub == 0) {
                float lam = 1.0f;
                for (int d = 0; d < pos; ++d) lam *= lam_decay;
                const float raw = unary_vals[pos * df_top_k + cand] + lam * dot;
                s_scores[cand] = df_softcap * tanhf(raw * (1.0f / df_softcap));
                s_cids[cand] = cid;
            }
            df_lds_sync();

            if (tid < df_top_k) {
                const float sc_raw = s_scores[tid];
                if (step_i == 0) {
                    float m1 = sc_raw;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) m1 = fmaxf(m1, __shfl_xor(m1, d, 16));
                    float sum1 = expf(sc_raw - m1);
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) sum1 += __shfl_xor(sum1, d, 16);
                    if (tid == 0) {
                        s_root_top1 = (sum1 > 0.0f) ? (1.0f / sum1) : (1.0f / float(df_top_k));
                    }
                }
                const float sc_cal = sc_raw * inv_cal;
                float ms = sc_cal;
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) ms = fmaxf(ms, __shfl_xor(ms, d, 16));
                const float e = expf(sc_cal - ms);
                float se = e;
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) se += __shfl_xor(se, d, 16);
                const float inv_se = (se > 0.0f) ? (1.0f / se) : (1.0f / float(df_top_k));
                float p_mine = e * inv_se;
                const int32_t cid_mine = s_cids[tid];

                // Deduplicate identical candidate IDs within the 16 candidates (keep highest probability / lowest idx).
                // cur_idx is newly expanded so no existing s_node has parent == cur_idx.
                bool is_dup = false;
                #pragma unroll
                for (int k = 0; k < df_top_k; ++k) {
                    const int32_t ok = __shfl(cid_mine, k, 16);
                    const float op = __shfl(p_mine, k, 16);
                    if (k != tid && ok == cid_mine && (op > p_mine || (op == p_mine && k < tid))) {
                        is_dup = true;
                    }
                }
                if (is_dup) p_mine = -1.0f;

                // Parallel top-eff_branch extraction via 16-lane warp reduce (0 serial loops!)
                const float pr_par = s_cur_prob;
                for (int b = 0; b < eff_branch; ++b) {
                    float bv = p_mine;
                    int bc = tid;
                    #pragma unroll
                    for (int d = 8; d > 0; d >>= 1) {
                        const float ov = __shfl_xor(bv, d, 16);
                        const int oc = __shfl_xor(bc, d, 16);
                        if (ov > bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
                    }
                    if (bv < 1e-4f) break;
                    if (tid == 0) {
                        const int pn = s_pool_n;
                        if (pn < 128) {
                            s_pool_p[pn] = pr_par * bv;
                            s_pool_tok[pn] = s_cids[bc];
                            s_pool_par[pn] = static_cast<int8_t>(cur_idx);
                            s_pool_dep[pn] = static_cast<int8_t>(pos + 1);
                            s_pool_n = pn + 1;
                        }
                    }
                    if (tid == bc) p_mine = -1.0f;
                }
            }
            df_lds_sync();
        }

        // Parallel argmax over s_pool[0..pn-1] across 128 threads (4 waves) -> 0 serial O(128*16) scans!
        const int pn = s_pool_n;
        if (tid < 128) {
            float bp = (tid < pn) ? s_pool_p[tid] : -1.0f;
            int bi = (tid < pn) ? tid : 128;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = __shfl_xor(bp, d, 32);
                const int oi = __shfl_xor(bi, d, 32);
                if (ov > bp || (ov == bp && oi < bi)) { bp = ov; bi = oi; }
            }
            if ((tid & 31) == 0) {
                const int w = tid >> 5;
                s_wbest_p[w] = bp;
                s_wbest_i[w] = bi;
            }
        }
        df_lds_sync();

        if (tid == 0) {
            int picked = -1;
            float best_p = -1.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float wp = s_wbest_p[w];
                const int wi = s_wbest_i[w];
                if (wi < pn && (wp > best_p || (wp == best_p && wi < picked))) {
                    best_p = wp;
                    picked = wi;
                }
            }
            const int nn = s_n_nodes;
            if (picked >= 0 && nn < budget) {
                const int par = int(s_pool_par[picked]);
                const int dep = int(s_pool_dep[picked]);
                const int tok = s_pool_tok[picked];
                s_pool_p[picked] = -1.0f;
                s_node_tok[nn] = tok;
                s_node_par[nn] = static_cast<int8_t>(par);
                s_node_dep[nn] = static_cast<int8_t>(dep);
                s_node_mask[nn] = static_cast<uint16_t>(s_node_mask[par] | (uint16_t(1u) << nn));
                s_est_tau[nn] = s_est_tau[nn - 1] + best_p;
                s_n_nodes = nn + 1;
                s_cur_idx = nn;
                s_cur_tok = tok;
                s_cur_pos = dep;
                s_cur_prob = best_p;
            } else {
                s_cur_idx = -1;
            }
        }
        df_lds_sync();
        if (s_cur_idx < 0) break;
    }

    if (tid == 0) {
        const int nn = s_n_nodes;
        out->node_count = nn;
        out->root_top1_conf = s_root_top1;
        for (int i = 0; i < nn; ++i) {
            out->tokens[i] = s_node_tok[i];
            out->parent[i] = s_node_par[i];
            out->depth[i] = s_node_dep[i];
            out->mask[i] = s_node_mask[i];
            out->est_tau[i] = s_est_tau[i];
        }
        for (int i = nn; i < df_max_block; ++i) {
            out->tokens[i] = 0;
            out->parent[i] = -1;
            out->depth[i] = 0;
            out->mask[i] = 0;
            out->est_tau[i] = s_est_tau[nn - 1];
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Zero-Overhead GPU Sampling Prep for T > 0 Lossless Rejection Sampling
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void df_apply_penalties_kernel(
        float * __restrict__ logits, int vocab_size,
        const DfPenaltyBuf * __restrict__ pbuf, int pen_len,
        float repeat_penalty, float presence_penalty, float frequency_penalty) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float * __restrict__ lrow = logits + size_t(row) * vocab_size;
    auto apply_one = [&](int tok, int cnt) {
        if (tok < 0 || tok >= vocab_size || cnt <= 0) return;
        float v = lrow[tok];
        if (repeat_penalty != 1.0f) {
            v = (v < 0.0f) ? (v * repeat_penalty) : (v / repeat_penalty);
        }
        if (presence_penalty != 0.0f || frequency_penalty != 0.0f) {
            v -= presence_penalty + frequency_penalty * float(cnt);
        }
        lrow[tok] = v;
    };
    const bool is_tree = (pbuf->is_tree != 0);
    const uint32_t anc_mask = is_tree ? (uint32_t(pbuf->tree_masks[row]) & ~1u) : 0u;
    for (int i = tid; i < pen_len; i += 256) {
        const int id = pbuf->pen_ids[i];
        int cnt = pbuf->pen_counts[i];
        if (is_tree) {
            uint32_t m = anc_mask;
            while (m) {
                const int j = __ffs(m) - 1;
                m &= (m - 1u);
                if (pbuf->draft_tokens[j] == id) ++cnt;
            }
        } else {
            for (int j = 0; j < row; ++j) {
                if (pbuf->draft_tokens[j] == id) ++cnt;
            }
        }
        apply_one(id, cnt);
    }
    if (is_tree) {
        if (tid >= 1 && tid < 16 && ((anc_mask >> tid) & 1u)) {
            const int id = pbuf->draft_tokens[tid];
            bool seen_before = false;
            uint32_t prev_m = anc_mask & ((1u << tid) - 1u);
            while (prev_m) {
                const int j = __ffs(prev_m) - 1;
                prev_m &= (prev_m - 1u);
                if (pbuf->draft_tokens[j] == id) { seen_before = true; break; }
            }
            if (!seen_before) {
                bool in_base = false;
                for (int i = 0; i < pen_len; ++i) {
                    if (pbuf->pen_ids[i] == id) { in_base = true; break; }
                }
                if (!in_base) {
                    int cnt = 1;
                    uint32_t next_m = anc_mask & ~((1u << (tid + 1)) - 1u);
                    while (next_m) {
                        const int j = __ffs(next_m) - 1;
                        next_m &= (next_m - 1u);
                        if (pbuf->draft_tokens[j] == id) ++cnt;
                    }
                    apply_one(id, cnt);
                }
            }
        }
    } else if (tid < row) {
        const int id = pbuf->draft_tokens[tid];
        bool seen_before = false;
        for (int j = 0; j < tid; ++j) {
            if (pbuf->draft_tokens[j] == id) { seen_before = true; break; }
        }
        if (!seen_before) {
            bool in_base = false;
            for (int i = 0; i < pen_len; ++i) {
                if (pbuf->pen_ids[i] == id) { in_base = true; break; }
            }
            if (!in_base) {
                int cnt = 1;
                for (int j = tid + 1; j < row; ++j) {
                    if (pbuf->draft_tokens[j] == id) ++cnt;
                }
                apply_one(id, cnt);
            }
        }
    }
}

// Single-launch vectorized float4 max + nonfinite + last-block row reduce (eliminates reduce_max launch + 4x fewer loads!)
__global__ __launch_bounds__(256) void df_sample_prep_max_fused_kernel(
        const float * __restrict__ logits, int vocab_size,
        float * __restrict__ blk_max, int32_t * __restrict__ blk_bad,
        uint32_t * __restrict__ row_done,
        const inkling_dflash2_draft_out * __restrict__ draft_out,
        inkling_dflash2_sample_out * __restrict__ out) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int v0 = ((vocab_size * b) / df_sample_blocks) & ~3;
    const int v1 = (b + 1 == df_sample_blocks) ? vocab_size : (((vocab_size * (b + 1)) / df_sample_blocks) & ~3);
    const int v1_4 = v1 & ~3;
    const float * __restrict__ lrow = logits + size_t(row) * vocab_size;

    float mx = -INFINITY;
    int bad = 0;
    for (int i = v0 + tid * 4; i < v1_4; i += 1024) {
        float4 v4;
        __builtin_memcpy(&v4, lrow + i, 16);
        if (!isfinite(v4.x) || !isfinite(v4.y) || !isfinite(v4.z) || !isfinite(v4.w)) {
            bad = 1;
        } else {
            mx = fmaxf(mx, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
        }
    }
    if (b + 1 == df_sample_blocks) {
        const int rem = v1_4 + tid;
        if (rem < v1) {
            const float v = lrow[rem];
            if (!isfinite(v)) bad = 1;
            else mx = fmaxf(mx, v);
        }
    }
    mx = df_wave_max(mx);
    bad = (__ballot(bad != 0) != 0) ? 1 : 0;

    __shared__ float s_m[8];
    __shared__ int s_b[8];
    if (lane == 0) { s_m[wave_id] = mx; s_b[wave_id] = bad; }
    df_lds_sync();
    if (wave_id == 0) {
        float gm = (lane < 8) ? s_m[lane] : -INFINITY;
        int gb = (lane < 8) ? s_b[lane] : 0;
        gm = df_wave_max(gm);
        gb = (__ballot(gb != 0) != 0) ? 1 : 0;
        if (lane == 0) {
            blk_max[row * df_sample_blocks + b] = gm;
            blk_bad[row * df_sample_blocks + b] = gb;
        }
    }
    if (df_last_block_arrive(&row_done[row], uint32_t(df_sample_blocks))) {
        if (wave_id == 0) {
            float rmx = df_gload(&blk_max[row * df_sample_blocks + lane]);
            int rbad = df_gload(&blk_bad[row * df_sample_blocks + lane]);
            rmx = df_wave_max(rmx);
            rbad = (__ballot(rbad != 0) != 0) ? 1 : 0;
            if (lane == 0) {
                out->rows[row].max_logit = rmx;
                out->rows[row].sum_exp = 0.0f;
                out->rows[row].collect_count = 0;
                out->rows[row].nonfinite = rbad;
            }
            if (lane < df_top_k) {
                const int pc = draft_out ? draft_out->pred_count : 0;
                if (row < pc && draft_out) {
                    const int cid = draft_out->cand_ids[row][lane];
                    out->rows[row].cand_logits[lane] = (cid >= 0 && cid < vocab_size)
                        ? lrow[cid] : -INFINITY;
                } else {
                    out->rows[row].cand_logits[lane] = -INFINITY;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void df_sample_prep_collect_kernel(
        const float * __restrict__ logits, int vocab_size, float inv_temp,
        inkling_dflash2_sample_out * __restrict__ out) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int v0 = ((vocab_size * b) / df_sample_blocks) & ~3;
    const int v1 = (b + 1 == df_sample_blocks) ? vocab_size : (((vocab_size * (b + 1)) / df_sample_blocks) & ~3);
    const int v1_4 = v1 & ~3;
    const float * __restrict__ lrow = logits + size_t(row) * vocab_size;
    inkling_dflash2_sample_row & dst = out->rows[row];
    const float rmax = dst.max_logit;
    constexpr float log2e = 1.4426950408889634f;
    const float inv_t_log2 = inv_temp * log2e;
    constexpr float log2_under = -80.0f * log2e;
    constexpr float log2_thresh = -12.0f * log2e;

    float s_exp = 0.0f;
    auto proc = [&](int idx, float v) {
        const float d2 = (v - rmax) * inv_t_log2;
        if (d2 > log2_under) {
            s_exp += exp2f(d2);
            if (d2 >= log2_thresh) {
                const int slot = atomicAdd(&dst.collect_count, 1);
                if (slot < INKLING_DFLASH2_COLLECT_CAP) {
                    dst.collect_ids[slot] = idx;
                    dst.collect_vals[slot] = v;
                }
            }
        }
    };
    for (int i = v0 + tid * 4; i < v1_4; i += 1024) {
        float4 v4;
        __builtin_memcpy(&v4, lrow + i, 16);
        proc(i + 0, v4.x);
        proc(i + 1, v4.y);
        proc(i + 2, v4.z);
        proc(i + 3, v4.w);
    }
    if (b + 1 == df_sample_blocks) {
        const int rem = v1_4 + tid;
        if (rem < v1) proc(rem, lrow[rem]);
    }
    s_exp = df_wave_sum(s_exp);
    __shared__ float s_red[8];
    if (lane == 0) s_red[wave_id] = s_exp;
    df_lds_sync();
    if (wave_id == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = df_wave_sum(tot);
        if (lane == 0) atomicAdd(&dst.sum_exp, tot);
    }
}

struct DfScratch {
    alignas(16) DfStepParams dev_step;
    alignas(16) float h[df_max_block * df_width];
    alignas(16) float h_norm[df_max_block * df_width];
    alignas(16) float tmp_h[df_max_block * df_width];
    alignas(16) float conv_dyn[df_max_block * df_conv_out];
    alignas(16) float q_buf[df_max_block * df_q_width];
    alignas(16) float k_buf[(df_max_ctx_chunk > (df_layers * 16) ? df_max_ctx_chunk : (df_layers * 16)) * df_kv_width];
    alignas(16) float v_buf[(df_max_ctx_chunk > (df_layers * 16) ? df_max_ctx_chunk : (df_layers * 16)) * df_kv_width];
    alignas(16) __half blk_k[df_max_block * df_kv_width];
    alignas(16) __half blk_v[df_max_block * df_kv_width];
    alignas(16) float attn_partial[df_max_block * df_q_heads * df_attn_splits * df_partial_width];
    alignas(16) float ctx_h[df_max_ctx_chunk * df_width];
    alignas(16) DfQ8Act q8_in[df_max_ctx_chunk * (df_fc_in / 32)];
    alignas(16) DfQ8Act mlp_q8[df_max_block * (df_mlp_inter / 32)];
    alignas(16) float h_proj[df_max_pred * df_sel_rank];
    alignas(16) float blk_top_v[df_max_pred * df_head_blocks * df_top_k];
    alignas(16) int32_t blk_top_i[df_max_pred * df_head_blocks * df_top_k];
    alignas(16) float top_v[df_max_pred * df_top_k];
    alignas(16) int32_t top_i[df_max_pred * df_top_k];
    alignas(16) float sample_blk_max[df_max_verify * df_sample_blocks];
    alignas(16) int32_t sample_blk_bad[df_max_verify * df_sample_blocks];
    alignas(16) uint32_t sample_row_done[df_max_verify];
    alignas(16) inkling_dflash2_draft_out dev_draft_out;
    alignas(16) inkling_dflash2_tree_out dev_tree_out;
    alignas(16) inkling_dflash2_sample_out dev_sample;
    alignas(16) DfPenaltyBuf dev_pen;
};

static bool env_flag_default(const char * name, bool def_val) {
#if defined(_WIN32)
    char buf[16]{};
    const unsigned long n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n > 0 && n < sizeof(buf) && buf[0]) return buf[0] != '0';
    return def_val;
#else
    const char * v = std::getenv(name);
    if (v && v[0]) return v[0] != '0';
    return def_val;
#endif
}

static int env_int_default(const char * name, int def_val) {
#if defined(_WIN32)
    char buf[16]{};
    const unsigned long n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n > 0 && n < sizeof(buf) && buf[0]) return std::atoi(buf);
    return def_val;
#else
    const char * v = std::getenv(name);
    if (v && v[0]) return std::atoi(v);
    return def_val;
#endif
}

static float env_float_default(const char * name, float def_val) {
#if defined(_WIN32)
    char buf[32]{};
    const unsigned long n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n > 0 && n < sizeof(buf) && buf[0]) return static_cast<float>(std::atof(buf));
    return def_val;
#else
    const char * v = std::getenv(name);
    if (v && v[0]) return static_cast<float>(std::atof(v));
    return def_val;
#endif
}

} // namespace

struct inkling_dflash2_session {
    inkling_dflash2_weights w{};
    hipStream_t stream = nullptr;
    void * session_slab = nullptr; // 1 single VRAM slab holding sc + ring_k[0..4] + ring_v[0..4]!
    DfScratch * sc = nullptr;
    __half * ring_k[df_layers]{};
    __half * ring_v[df_layers]{};
    inkling_dflash2_draft_out * h_out = nullptr;
    inkling_dflash2_tree_out * h_tree_out = nullptr;
    DfStepParams * h_step = nullptr;
    inkling_dflash2_sample_out * h_sample = nullptr;
    DfPenaltyBuf * h_pen = nullptr;
    hipGraphExec_t draft_graphs[3]{}; // [0] = B=8, [1] = B=12, [2] = B=16
    hipGraphExec_t tree_graphs[3]{};  // [0] = B=8, [1] = B=12, [2] = B=16
    int ctx_end = 0;
    int ctx_valid = 0;
    float top_p = 1.0f;
    bool use_graph = true;
    bool use_wmma_attn = true;
    bool use_wmma_head = true;
    bool use_wmma_q4 = true;
    bool use_wmma_q8 = true;
    bool use_m32 = true;
    bool do_profile = false;
    int blk_mask_mode = 12;
    int gemm_kwaves = 0;
    int viterbi_mode = 0;
    float ubtree_lam_decay = 0.75f;
    float ubtree_cal_temp = 1.5f;
    int ubtree_max_branch = 8;

    ~inkling_dflash2_session() {
        if (stream) static_cast<void>(hipStreamSynchronize(stream));
        for (int i = 0; i < 3; ++i) {
            if (draft_graphs[i]) static_cast<void>(hipGraphExecDestroy(draft_graphs[i]));
            if (tree_graphs[i]) static_cast<void>(hipGraphExecDestroy(tree_graphs[i]));
        }
        if (session_slab) static_cast<void>(hipFree(session_slab));
        if (h_out) static_cast<void>(hipHostFree(h_out));
        if (h_tree_out) static_cast<void>(hipHostFree(h_tree_out));
        if (h_step) static_cast<void>(hipHostFree(h_step));
        if (h_sample) static_cast<void>(hipHostFree(h_sample));
        if (h_pen) static_cast<void>(hipHostFree(h_pen));
    }

    int init(const inkling_dflash2_weights & weights, hipStream_t st) {
        w = weights;
        stream = st;
        use_wmma_attn = env_flag_default("INKLING_DFLASH2_WMMA_ATTN", true);
        use_wmma_head = env_flag_default("INKLING_DFLASH2_WMMA_HEAD", true);
        use_wmma_q4 = env_flag_default("INKLING_DFLASH2_WMMA_Q4", true);
        use_wmma_q8 = env_flag_default("INKLING_DFLASH2_WMMA_Q8", true);
        use_m32 = env_flag_default("INKLING_DFLASH2_M32", true);
        do_profile = env_flag_default("INKLING_DFLASH2_PROFILE", false);
        blk_mask_mode = env_int_default("INKLING_DFLASH2_BLK_MASK", 12);
        gemm_kwaves = env_int_default("INKLING_DFLASH2_GEMM_KWAVES", 0);
        viterbi_mode = env_int_default("INKLING_DFLASH2_VITERBI", 4);
        ubtree_lam_decay = env_float_default("INKLING_UBTREE_LAM_DECAY", 0.85f);
        ubtree_cal_temp = env_float_default("INKLING_UBTREE_CAL_TEMP", 1.25f);
        ubtree_max_branch = env_int_default("INKLING_UBTREE_MAX_BRANCH", 8);

        auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
        const size_t ring_bytes = size_t(df_window) * df_kv_width * sizeof(__half);
        size_t off = 0;
        const size_t sc_off = off; off = align256(off + sizeof(DfScratch));
        size_t rk_off[df_layers], rv_off[df_layers];
        for (int i = 0; i < df_layers; ++i) {
            rk_off[i] = off; off = align256(off + ring_bytes);
            rv_off[i] = off; off = align256(off + ring_bytes);
        }
        if (const auto err = hipMalloc(&session_slab, off); err != hipSuccess) return err;
        char * base = static_cast<char *>(session_slab);
        sc = reinterpret_cast<DfScratch *>(base + sc_off);
        for (int i = 0; i < df_layers; ++i) {
            ring_k[i] = reinterpret_cast<__half *>(base + rk_off[i]);
            ring_v[i] = reinterpret_cast<__half *>(base + rv_off[i]);
        }
        if (const auto err = hipHostMalloc(reinterpret_cast<void **>(&h_out), sizeof(inkling_dflash2_draft_out), 0);
                err != hipSuccess) return err;
        if (const auto err = hipHostMalloc(reinterpret_cast<void **>(&h_tree_out), sizeof(inkling_dflash2_tree_out), 0);
                err != hipSuccess) return err;
        if (const auto err = hipHostMalloc(reinterpret_cast<void **>(&h_step), sizeof(DfStepParams), 0);
                err != hipSuccess) return err;
        if (const auto err = hipHostMalloc(reinterpret_cast<void **>(&h_sample), sizeof(inkling_dflash2_sample_out), 0);
                err != hipSuccess) return err;
        if (const auto err = hipHostMalloc(reinterpret_cast<void **>(&h_pen), sizeof(DfPenaltyBuf), 0);
                err != hipSuccess) return err;
        if (const auto err = hipMemset(sc->sample_row_done, 0, sizeof(sc->sample_row_done));
                err != hipSuccess) return err;
        if (const auto err = hipMemset(&sc->dev_draft_out, 0, sizeof(inkling_dflash2_draft_out));
                err != hipSuccess) return err;
        return hipSuccess;
    }

    bool non_mlp_is_q4() const {
        return (w.weight_quant == 1);
    }

    bool mlp_is_q4(int li) const {
        return (w.weight_quant == 1) || (w.weight_quant == 3) || (w.weight_quant == 2 && li >= 1 && li <= 3);
    }

    template<int B>
    int launch_proj_q(DfProjBatch batch, int actual_b, bool is_q4, const DfStepParams * dev_step = nullptr, int row_off = 0) {
        const bool exact = (!dev_step) && (actual_b == B);
        if (is_q4) {
            if (use_wmma_q4) {
                const bool use_kw8 = (gemm_kwaves == 8) || (gemm_kwaves == 0 && batch.total_m_tiles <= 256);
                if (use_kw8) {
                    if (exact) {
                        df_gemm_q4_tile16_wmma_kernel<B, true, 8><<<batch.total_m_tiles, 256, 0, stream>>>(batch, B, nullptr, 0);
                    } else {
                        df_gemm_q4_tile16_wmma_kernel<B, false, 8><<<batch.total_m_tiles, 256, 0, stream>>>(batch, actual_b, dev_step, row_off);
                    }
                } else {
                    if (exact) {
                        df_gemm_q4_tile16_wmma_kernel<B, true, 4><<<batch.total_m_tiles, 128, 0, stream>>>(batch, B, nullptr, 0);
                    } else {
                        df_gemm_q4_tile16_wmma_kernel<B, false, 4><<<batch.total_m_tiles, 128, 0, stream>>>(batch, actual_b, dev_step, row_off);
                    }
                }
                return hipGetLastError();
            }
            int off = 0;
            for (int i = 0; i < batch.count; ++i) {
                const int mt32 = (batch.op[i].rows + 31) >> 5;
                batch.op[i].m_tile_start = off;
                batch.op[i].m_tile_count = mt32;
                off += mt32;
            }
            batch.total_m_tiles = off;
            if (exact) {
                df_gemm_q4_tile16_kernel<B, true><<<batch.total_m_tiles, 256, 0, stream>>>(batch, B, nullptr, 0);
            } else {
                df_gemm_q4_tile16_kernel<B, false><<<batch.total_m_tiles, 256, 0, stream>>>(batch, actual_b, dev_step, row_off);
            }
        } else {
            if (use_wmma_q8) {
                if (use_m32 && batch.total_m_tiles >= 144) {
                    int pairs = 0;
                    for (int i = 0; i < batch.count; ++i) pairs += (batch.op[i].m_tile_count + 1) >> 1;
                    const bool use_kw8 = (gemm_kwaves == 8) || (gemm_kwaves == 0 && pairs <= 128);
                    if (use_kw8) {
                        if (exact) {
                            df_gemm_q8_tile16_wmma_m32_kernel<B, true, 8><<<pairs, 256, 0, stream>>>(batch, B, nullptr, 0);
                        } else {
                            df_gemm_q8_tile16_wmma_m32_kernel<B, false, 8><<<pairs, 256, 0, stream>>>(batch, actual_b, dev_step, row_off);
                        }
                    } else {
                        if (exact) {
                            df_gemm_q8_tile16_wmma_m32_kernel<B, true, 4><<<pairs, 128, 0, stream>>>(batch, B, nullptr, 0);
                        } else {
                            df_gemm_q8_tile16_wmma_m32_kernel<B, false, 4><<<pairs, 128, 0, stream>>>(batch, actual_b, dev_step, row_off);
                        }
                    }
                    return hipGetLastError();
                }
                const bool use_kw8 = (gemm_kwaves == 8) || (gemm_kwaves == 0 && batch.total_m_tiles <= 256);
                if (use_kw8) {
                    if (exact) {
                        df_gemm_q8_tile16_wmma_kernel<B, true, 8><<<batch.total_m_tiles, 256, 0, stream>>>(batch, B, nullptr, 0);
                    } else {
                        df_gemm_q8_tile16_wmma_kernel<B, false, 8><<<batch.total_m_tiles, 256, 0, stream>>>(batch, actual_b, dev_step, row_off);
                    }
                } else {
                    if (exact) {
                        df_gemm_q8_tile16_wmma_kernel<B, true, 4><<<batch.total_m_tiles, 128, 0, stream>>>(batch, B, nullptr, 0);
                    } else {
                        df_gemm_q8_tile16_wmma_kernel<B, false, 4><<<batch.total_m_tiles, 128, 0, stream>>>(batch, actual_b, dev_step, row_off);
                    }
                }
                return hipGetLastError();
            }
            if (exact) {
                df_gemm_q8_tile16_kernel<B, true><<<batch.total_m_tiles, 128, 0, stream>>>(batch, B, nullptr, 0);
            } else {
                df_gemm_q8_tile16_kernel<B, false><<<batch.total_m_tiles, 128, 0, stream>>>(batch, actual_b, dev_step, row_off);
            }
        }
        return hipGetLastError();
    }

    template<int B>
    int launch_proj(DfProjBatch batch, int actual_b, const DfStepParams * dev_step = nullptr, int row_off = 0) {
        return launch_proj_q<B>(batch, actual_b, non_mlp_is_q4(), dev_step, row_off);
    }

    int ingest_chunk(const float * d_aux_chunk, int m, int pos0, const DfStepParams * dev_step = nullptr) {
        df_quantize_rows_q8_kernel<<<dim3(((df_fc_in / 32) + 7) / 8, m), 256, 0, stream>>>(
            d_aux_chunk, dev_step, sc->q8_in, m, df_fc_in);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;

        const bool is_q4 = non_mlp_is_q4();
        const bool fast_wmma = is_q4 ? use_wmma_q4 : use_wmma_q8;
        if (fast_wmma) {
            for (int off = 0; off < m; off += 16) {
                const int b = std::min(16, m - off);
                DfProjBatch fb{};
                fb.add(w.fc, sc->q8_in + size_t(off) * (df_fc_in / 32), sc->ctx_h + size_t(off) * df_width, df_fc_in, df_width);
                if (const int e = launch_proj_q<16>(fb, b, is_q4, dev_step, off); e != hipSuccess) return e;
            }
        } else {
            for (int off = 0; off < m; off += 8) {
                const int b = std::min(8, m - off);
                DfProjBatch fb{};
                fb.add(w.fc, sc->q8_in + size_t(off) * (df_fc_in / 32), sc->ctx_h + size_t(off) * df_width, df_fc_in, df_width);
                if (const int e = launch_proj_q<8>(fb, b, is_q4, dev_step, off); e != hipSuccess) return e;
            }
        }

        df_rmsnorm_kernel<false, true><<<m, 256, 0, stream>>>(
            sc->ctx_h, w.hidden_norm, nullptr, sc->q8_in, df_width, dev_step);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;

        if (m <= 16 && fast_wmma) {
            // Single-launch batched K+V projection across all 5 layers (reads q8_in ONCE from L2, -8 barriers!)
            DfProjBatch kvb{};
            DfCommitAll5Args cargs{};
            for (int li = 0; li < df_layers; ++li) {
                const auto & lw = w.layers[li];
                kvb.add(lw.k_proj, sc->q8_in, sc->k_buf + size_t(li) * m * df_kv_width, df_width, df_kv_width);
                kvb.add(lw.v_proj, sc->q8_in, sc->v_buf + size_t(li) * m * df_kv_width, df_width, df_kv_width);
                cargs.k_norm[li] = lw.k_norm;
                cargs.ring_k[li] = ring_k[li];
                cargs.ring_v[li] = ring_v[li];
            }
            if (const int e = launch_proj_q<16>(kvb, m, is_q4, dev_step, 0); e != hipSuccess) return e;
            df_commit_ctx_kv_ring_all5_kernel<<<dim3(df_kv_heads, m, df_layers), 64, 0, stream>>>(
                sc->k_buf, sc->v_buf, cargs, m, dev_step, pos0);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;
            return hipSuccess;
        }

        for (int li = 0; li < df_layers; ++li) {
            const auto & lw = w.layers[li];
            if (fast_wmma) {
                for (int off = 0; off < m; off += 16) {
                    const int b = std::min(16, m - off);
                    const DfQ8Act * xq = sc->q8_in + size_t(off) * (df_width / 32);
                    DfProjBatch kvb{};
                    kvb.add(lw.k_proj, xq, sc->k_buf + size_t(off) * df_kv_width, df_width, df_kv_width);
                    kvb.add(lw.v_proj, xq, sc->v_buf + size_t(off) * df_kv_width, df_width, df_kv_width);
                    if (const int e = launch_proj_q<16>(kvb, b, is_q4, dev_step, off); e != hipSuccess) return e;
                }
            } else {
                for (int off = 0; off < m; off += 8) {
                    const int b = std::min(8, m - off);
                    const DfQ8Act * xq = sc->q8_in + size_t(off) * (df_width / 32);
                    DfProjBatch kvb{};
                    kvb.add(lw.k_proj, xq, sc->k_buf + size_t(off) * df_kv_width, df_width, df_kv_width);
                    kvb.add(lw.v_proj, xq, sc->v_buf + size_t(off) * df_kv_width, df_width, df_kv_width);
                    if (const int e = launch_proj_q<8>(kvb, b, is_q4, dev_step, off); e != hipSuccess) return e;
                }
            }
            df_commit_ctx_kv_ring_kernel<<<dim3(df_kv_heads, m), 64, 0, stream>>>(
                sc->k_buf, sc->v_buf, lw.k_norm, dev_step, pos0, ring_k[li], ring_v[li]);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        }
        return hipSuccess;
    }

    int ingest(const float * d_aux, int count, int start_pos) {
        if (count <= 0) return hipSuccess;
        if (!d_aux || start_pos < 0) return hipErrorInvalidValue;
        int skip = 0;
        if (count > df_window) {
            skip = count - df_window;
            d_aux += size_t(skip) * df_fc_in;
            start_pos += skip;
            count = df_window;
        }
        for (int off = 0; off < count; off += df_max_ctx_chunk) {
            const int m = std::min(df_max_ctx_chunk, count - off);
            if (const int err = ingest_chunk(d_aux + size_t(off) * df_fc_in, m, start_pos + off, nullptr); err != hipSuccess) {
                return err;
            }
        }
        if (ctx_valid == 0 || start_pos != ctx_end) {
            ctx_valid = std::min(df_window, count);
        } else {
            ctx_valid = std::min(df_window, ctx_valid + count);
        }
        ctx_end = start_pos + count;
        return hipSuccess;
    }

    template<int BlockSize, bool BuildTree = false>
    int enqueue_draft_body(bool dynamic_ingest, const DfStepParams * dev_step,
                           int anchor_imm, int start_pos_imm, float temp_imm, float top_p_imm, uint64_t seed_imm,
                           int ctx_end_imm, int ctx_valid_imm, bool prof = false) {
        constexpr int PredCount = BlockSize - 1;
        constexpr int WmmaThreads = (BlockSize == 16) ? 128 : ((BlockSize == 12) ? 96 : 64);
        hipEvent_t ev[64]{};
        int tags[64]{};
        int cnt = 0;
        auto mark = [&](int tg) {
            if (prof && cnt < 64) {
                if (!ev[cnt]) static_cast<void>(hipEventCreate(&ev[cnt]));
                tags[cnt] = tg;
                static_cast<void>(hipEventRecord(ev[cnt], stream));
                ++cnt;
            }
        };

        mark(0); // ingest
        if (dev_step && dynamic_ingest) {
            if (const int err = ingest_chunk(nullptr, 16, 0, dev_step); err != hipSuccess) return err;
        }

        mark(1); // embed + misc
        df_embed_block_kernel<<<BlockSize, 256, 0, stream>>>(
            static_cast<const Q8 *>(w.target_embedding), w.target_embedding_norm, dev_step, anchor_imm, sc->h);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        df_rmsnorm_kernel<true, true><<<BlockSize, 256, 0, stream>>>(
            sc->h, w.layers[0].input_layernorm, sc->h_norm, sc->q8_in, df_width);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;

        for (int li = 0; li < df_layers; ++li) {
            const auto & lw = w.layers[li];

            mark(2); // attn_gemm
            DfProjBatch acp{};
            acp.add(lw.attn_conv_proj, sc->q8_in, sc->conv_dyn, df_width, df_conv_out);
            if (const int e = launch_proj<BlockSize>(acp, BlockSize); e != hipSuccess) return e;

            df_grouped_conv_kernel<false><<<dim3(9, BlockSize), 256, 0, stream>>>(
                sc->h_norm, sc->conv_dyn, lw.attn_conv_base, nullptr, sc->q8_in);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;

            DfProjBatch qkv{};
            qkv.add(lw.q_proj, sc->q8_in, sc->q_buf, df_width, df_q_width);
            qkv.add(lw.k_proj, sc->q8_in, sc->k_buf, df_width, df_kv_width);
            qkv.add(lw.v_proj, sc->q8_in, sc->v_buf, df_width, df_kv_width);
            if (const int e = launch_proj<BlockSize>(qkv, BlockSize); e != hipSuccess) return e;

            mark(3); // attn_scan
            df_qknorm_rope_block_kernel<<<dim3(df_q_heads + df_kv_heads, BlockSize), 64, 0, stream>>>(
                sc->q_buf, sc->k_buf, sc->v_buf, lw.q_norm, lw.k_norm, dev_step, start_pos_imm, sc->blk_k, sc->blk_v);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;

            if (use_wmma_attn) {
                df_attend_sliding_wmma_f16_kernel<BlockSize><<<dim3(df_kv_heads, df_attn_splits), WmmaThreads, 0, stream>>>(
                    sc->q_buf, ring_k[li], ring_v[li], sc->blk_k, sc->blk_v,
                    dev_step, ctx_end_imm, ctx_valid_imm, start_pos_imm, blk_mask_mode, sc->attn_partial);
                if (const auto e = hipGetLastError(); e != hipSuccess) return e;
                df_attend_merge_q8_kernel<<<dim3(df_q_heads, BlockSize), 128, 0, stream>>>(
                    sc->attn_partial, sc->q8_in);
                if (const auto e = hipGetLastError(); e != hipSuccess) return e;
            } else {
                df_attend_sliding_f16_kernel<BlockSize><<<dim3(df_q_heads, BlockSize), 128, 0, stream>>>(
                    sc->q_buf, ring_k[li], ring_v[li], sc->blk_k, sc->blk_v,
                    dev_step, ctx_end_imm, ctx_valid_imm, start_pos_imm, sc->q8_in);
                if (const auto e = hipGetLastError(); e != hipSuccess) return e;
            }

            mark(2); // attn_gemm (o_proj + fused finish conv & post-attn rmsnorm)
            DfProjBatch op{};
            op.add(lw.o_proj, sc->q8_in, sc->tmp_h, df_q_width, df_width);
            if (const int e = launch_proj<BlockSize>(op, BlockSize); e != hipSuccess) return e;

            df_grouped_conv_finish_rmsnorm_kernel<true, false><<<BlockSize, 256, 0, stream>>>(
                sc->tmp_h, sc->conv_dyn, lw.attn_conv_base, sc->h,
                lw.post_attention_layernorm, sc->h_norm, sc->q8_in);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;

            mark(4); // mlp
            DfProjBatch mcp{};
            mcp.add(lw.mlp_conv_proj, sc->q8_in, sc->conv_dyn, df_width, df_conv_out);
            if (const int e = launch_proj<BlockSize>(mcp, BlockSize); e != hipSuccess) return e;

            df_grouped_conv_kernel<false><<<dim3(9, BlockSize), 256, 0, stream>>>(
                sc->h_norm, sc->conv_dyn, lw.mlp_conv_base, nullptr, sc->q8_in);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;

            const bool use_q4_mlp = mlp_is_q4(li);
            if (use_q4_mlp) {
                if (use_wmma_q4) {
                    df_mlp_gate_up_swiglu_q4_wmma_kernel<BlockSize><<<df_mlp_inter / 32, 256, 0, stream>>>(
                        static_cast<const DfQ4Tile16 *>(lw.gate_proj), static_cast<const DfQ4Tile16 *>(lw.up_proj),
                        sc->q8_in, sc->mlp_q8);
                } else {
                    df_mlp_gate_up_swiglu_q4_kernel<BlockSize><<<df_mlp_inter / 32, 256, 0, stream>>>(
                        static_cast<const DfQ4Tile16 *>(lw.gate_proj), static_cast<const DfQ4Tile16 *>(lw.up_proj),
                        sc->q8_in, sc->mlp_q8);
                }
            } else {
                if (use_wmma_q8) {
                    df_mlp_gate_up_swiglu_q8_wmma_kernel<BlockSize><<<df_mlp_inter / 32, 256, 0, stream>>>(
                        static_cast<const Q8Tile16 *>(lw.gate_proj), static_cast<const Q8Tile16 *>(lw.up_proj),
                        sc->q8_in, sc->mlp_q8);
                } else {
                    df_mlp_gate_up_swiglu_q8_kernel<BlockSize><<<df_mlp_inter / 32, 256, 0, stream>>>(
                        static_cast<const Q8Tile16 *>(lw.gate_proj), static_cast<const Q8Tile16 *>(lw.up_proj),
                        sc->q8_in, sc->mlp_q8);
                }
            }
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;

            DfProjBatch dp{};
            dp.add(lw.down_proj, sc->mlp_q8, sc->tmp_h, df_mlp_inter, df_width);
            if (const int e = launch_proj_q<BlockSize>(dp, BlockSize, use_q4_mlp); e != hipSuccess) return e;

            if (li + 1 < df_layers) {
                df_grouped_conv_finish_rmsnorm_kernel<true, false><<<BlockSize, 256, 0, stream>>>(
                    sc->tmp_h, sc->conv_dyn, lw.mlp_conv_base, sc->h,
                    w.layers[li + 1].input_layernorm, sc->h_norm, sc->q8_in);
            } else {
                df_grouped_conv_finish_rmsnorm_kernel<false, true><<<BlockSize, 256, 0, stream>>>(
                    sc->tmp_h, sc->conv_dyn, lw.mlp_conv_base, sc->h,
                    w.norm, nullptr, sc->q8_in);
            }
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        }

        mark(5); // lm_head
        DfProjBatch hp{};
        hp.add(w.selector_hidden_proj, sc->q8_in, sc->h_proj, df_width, df_sel_rank);
        if (const int e = launch_proj<PredCount>(hp, PredCount); e != hipSuccess) return e;

        const bool use_shadow_q2 = (w.target_head_q4 != nullptr) && (w.target_head_bits == 2);
        const bool use_shadow_q4 = (w.target_head_q4 != nullptr) && (w.target_head_bits == 4);
        if (use_shadow_q2) {
            df_lm_head_top16_stage1_shadow_wmma_kernel<PredCount, 2><<<df_head_blocks, 256, 0, stream>>>(
                w.target_head_q4, sc->q8_in, w.valid_vocab_size,
                sc->blk_top_v, sc->blk_top_i);
        } else if (use_shadow_q4) {
            df_lm_head_top16_stage1_shadow_wmma_kernel<PredCount, 4><<<df_head_blocks, 256, 0, stream>>>(
                w.target_head_q4, sc->q8_in, w.valid_vocab_size,
                sc->blk_top_v, sc->blk_top_i);
        } else if (w.target_head_q4 && w.target_head_bits != 8) {
            df_lm_head_top16_stage1_q4_kernel<PredCount><<<df_head_blocks, 256, 0, stream>>>(
                static_cast<const DfQ4Tile16 *>(w.target_head_q4), sc->q8_in, w.valid_vocab_size,
                sc->blk_top_v, sc->blk_top_i);
        } else if (use_wmma_head) {
            df_lm_head_top16_stage1_wmma_kernel<PredCount><<<df_head_blocks, 256, 0, stream>>>(
                static_cast<const Q8Tile16 *>(w.target_head), sc->q8_in, w.valid_vocab_size,
                sc->blk_top_v, sc->blk_top_i);
        } else {
            df_lm_head_top16_stage1_kernel<PredCount><<<df_head_blocks, 128, 0, stream>>>(
                static_cast<const Q8Tile16 *>(w.target_head), sc->q8_in, w.valid_vocab_size,
                sc->blk_top_v, sc->blk_top_i);
        }
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;

        if (use_shadow_q2 || use_shadow_q4) {
            df_lm_head_top16_merge_rerank_kernel<<<PredCount, 256, 0, stream>>>(
                sc->blk_top_v, sc->blk_top_i, static_cast<const Q8Tile16 *>(w.target_head),
                sc->q8_in, w.valid_vocab_size, sc->top_v, sc->top_i);
        } else {
            df_lm_head_top16_merge_kernel<<<PredCount, 256, 0, stream>>>(
                sc->blk_top_v, sc->blk_top_i, sc->top_v, sc->top_i);
        }
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;

        mark(6); // selector / ubtree builder
        if constexpr (BuildTree) {
            if (w.cb_quant == 1) {
                df_ubtree_builder_kernel<true><<<1, 256, 0, stream>>>(
                    sc->h_proj, w.selector_pred_cb, w.selector_succ_cb,
                    sc->top_v, sc->top_i, dev_step, anchor_imm, PredCount,
                    ubtree_lam_decay, ubtree_cal_temp, ubtree_max_branch, &sc->dev_tree_out);
            } else {
                df_ubtree_builder_kernel<false><<<1, 256, 0, stream>>>(
                    sc->h_proj, w.selector_pred_cb, w.selector_succ_cb,
                    sc->top_v, sc->top_i, dev_step, anchor_imm, PredCount,
                    ubtree_lam_decay, ubtree_cal_temp, ubtree_max_branch, &sc->dev_tree_out);
            }
        } else {
            if (w.cb_quant == 1) {
                df_candidate_selector_kernel<true><<<1, 256, 0, stream>>>(
                    sc->h_proj, w.selector_pred_cb, w.selector_succ_cb,
                    sc->top_v, sc->top_i, dev_step, anchor_imm, temp_imm, top_p_imm, seed_imm, PredCount, viterbi_mode, &sc->dev_draft_out);
            } else {
                df_candidate_selector_kernel<false><<<1, 256, 0, stream>>>(
                    sc->h_proj, w.selector_pred_cb, w.selector_succ_cb,
                    sc->top_v, sc->top_i, dev_step, anchor_imm, temp_imm, top_p_imm, seed_imm, PredCount, viterbi_mode, &sc->dev_draft_out);
            }
        }
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        mark(7); // end

        if (prof && cnt >= 2) {
            static_cast<void>(hipStreamSynchronize(stream));
            static constexpr const char * kN[7] = {"ingest", "embed", "attn_gemm", "attn_scan", "mlp", "lm_head", "selector"};
            double s[7]{};
            for (int i = 0; i + 1 < cnt; ++i) {
                float ms = 0.0f;
                static_cast<void>(hipEventElapsedTime(&ms, ev[i], ev[i + 1]));
                if (tags[i] >= 0 && tags[i] < 7) s[tags[i]] += double(ms);
            }
            float tot = 0.0f;
            static_cast<void>(hipEventElapsedTime(&tot, ev[0], ev[cnt - 1]));
            std::fprintf(stderr, "DFLASH2_PROFILE B=%d ctx_valid=%d wq=%d q4h=%d wmma=%d tot=%.3fms |",
                BlockSize, ctx_valid_imm, w.weight_quant, w.target_head_q4 ? 1 : 0, use_wmma_attn ? 1 : 0, double(tot));
            for (int i = 0; i < 7; ++i) std::fprintf(stderr, " %s=%.3f", kN[i], s[i]);
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
            for (int i = 0; i < cnt; ++i) if (ev[i]) static_cast<void>(hipEventDestroy(ev[i]));
        }
        return hipSuccess;
    }

    int run_step_and_draft(const float * d_aux, int accepted, int ingest_start_pos,
                           int anchor_token, int draft_start_pos, int block_size,
                           float temperature, uint64_t rng_seed,
                           inkling_dflash2_draft_out * host_out) {
        if (!host_out) return hipErrorInvalidValue;
        if (block_size != 8 && block_size != 12 && block_size != 16) return hipErrorInvalidValue;
        if (accepted < 0 || accepted > df_max_verify) return hipErrorInvalidValue;
        if (accepted > 0 && (!d_aux || ingest_start_pos < 0)) return hipErrorInvalidValue;

        if (accepted > 0) {
            if (ctx_valid == 0 || ingest_start_pos != ctx_end) {
                ctx_valid = std::min(df_window, accepted);
            } else {
                ctx_valid = std::min(df_window, ctx_valid + accepted);
            }
            ctx_end = ingest_start_pos + accepted;
        }

        const int g_slot = (block_size == 16) ? 2 : ((block_size == 12) ? 1 : 0);
        if (use_graph && !do_profile) {
            // Graphed dynamic ingest handles accepted <= 16 in a single WMMA pass; if >16 (rare SAM), ingest directly first!
            int graph_acc = accepted;
            if (accepted > 16) {
                for (int off = 0; off < accepted; off += 16) {
                    const int m = std::min(16, accepted - off);
                    if (const int err = ingest_chunk(d_aux + size_t(off) * df_fc_in, m, ingest_start_pos + off, nullptr); err != hipSuccess) {
                        return err;
                    }
                }
                graph_acc = 0;
            }
            h_step->d_aux_ptr = d_aux;
            h_step->rng_seed = rng_seed;
            h_step->anchor_token = anchor_token;
            h_step->draft_start_pos = draft_start_pos;
            h_step->ingest_start_pos = ingest_start_pos;
            h_step->ctx_end = ctx_end;
            h_step->ctx_valid = ctx_valid;
            h_step->temperature = temperature;
            h_step->top_p = top_p;
            h_step->accepted = graph_acc;

            hipGraphExec_t & g = draft_graphs[g_slot];
            if (!g) {
                if (const auto e = hipStreamSynchronize(stream); e != hipSuccess) return e;
#if defined(_WIN32)
                size_t free_b = 0, tot_b = 0;
                if (g_slot > 0 && hipMemGetInfo(&free_b, &tot_b) == hipSuccess &&
                        free_b < size_t(4755) * 1024u * 1024u) {
                    const int evict_slot = (g_slot == 2) ? 1 : 2;
                    if (draft_graphs[evict_slot]) {
                        static_cast<void>(hipGraphExecDestroy(draft_graphs[evict_slot]));
                        draft_graphs[evict_slot] = nullptr;
                    }
                }
#endif
                if (const auto e = hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed); e != hipSuccess) return e;
                const int body_err = (block_size == 16)
                    ? enqueue_draft_body<16>(true, &sc->dev_step, 0, 0, 0.0f, 1.0f, 0ull, 0, 0, false)
                    : (block_size == 12)
                    ? enqueue_draft_body<12>(true, &sc->dev_step, 0, 0, 0.0f, 1.0f, 0ull, 0, 0, false)
                    : enqueue_draft_body<8>(true, &sc->dev_step, 0, 0, 0.0f, 1.0f, 0ull, 0, 0, false);
                hipGraph_t raw = nullptr;
                const auto end_err = hipStreamEndCapture(stream, &raw);
                if (body_err != hipSuccess || end_err != hipSuccess || !raw) {
                    if (raw) static_cast<void>(hipGraphDestroy(raw));
                    return body_err != hipSuccess ? body_err : end_err;
                }
                const auto inst_err = hipGraphInstantiate(&g, raw, nullptr, nullptr, 0);
                static_cast<void>(hipGraphDestroy(raw));
                if (inst_err != hipSuccess) {
                    g = nullptr;
                    if (inst_err == hipErrorOutOfMemory) {
                        use_graph = false;
                        goto direct_draft_path;
                    }
                    return inst_err;
                }
            }
            if (const auto e = hipMemcpyAsync(&sc->dev_step, h_step, sizeof(DfStepParams),
                    hipMemcpyHostToDevice, stream); e != hipSuccess) return e;
            if (const auto e = hipGraphLaunch(g, stream); e != hipSuccess) return e;
        } else {
        direct_draft_path:
            if (accepted > 0) {
                if (const int err = ingest_chunk(d_aux, accepted, ingest_start_pos, nullptr); err != hipSuccess) return err;
            }
            const int body_err = (block_size == 16)
                ? enqueue_draft_body<16>(false, nullptr, anchor_token, draft_start_pos,
                    temperature, top_p, rng_seed, ctx_end, ctx_valid, do_profile)
                : (block_size == 12)
                ? enqueue_draft_body<12>(false, nullptr, anchor_token, draft_start_pos,
                    temperature, top_p, rng_seed, ctx_end, ctx_valid, do_profile)
                : enqueue_draft_body<8>(false, nullptr, anchor_token, draft_start_pos,
                    temperature, top_p, rng_seed, ctx_end, ctx_valid, do_profile);
            if (body_err != hipSuccess) return body_err;
        }
        if (const auto e = hipMemcpyAsync(h_out, &sc->dev_draft_out, sizeof(inkling_dflash2_draft_out),
                hipMemcpyDeviceToHost, stream); e != hipSuccess) return e;
        if (const auto e = hipStreamSynchronize(stream); e != hipSuccess) return e;
        *host_out = *h_out;
        return hipSuccess;
    }

    int run_step_and_draft_tree(const float * d_aux, int accepted, int ingest_start_pos,
                                int anchor_token, int draft_start_pos, int block_size,
                                inkling_dflash2_tree_out * host_out) {
        if (!host_out) return hipErrorInvalidValue;
        if (block_size != 8 && block_size != 12 && block_size != 16) return hipErrorInvalidValue;
        if (accepted < 0 || accepted > df_max_verify) return hipErrorInvalidValue;
        if (accepted > 0 && (!d_aux || ingest_start_pos < 0)) return hipErrorInvalidValue;

        if (accepted > 0) {
            if (ctx_valid == 0 || ingest_start_pos != ctx_end) {
                ctx_valid = std::min(df_window, accepted);
            } else {
                ctx_valid = std::min(df_window, ctx_valid + accepted);
            }
            ctx_end = ingest_start_pos + accepted;
        }

        const int g_slot = (block_size == 16) ? 2 : ((block_size == 12) ? 1 : 0);
        if (use_graph && !do_profile) {
            int graph_acc = accepted;
            if (accepted > 16) {
                for (int off = 0; off < accepted; off += 16) {
                    const int m = std::min(16, accepted - off);
                    if (const int err = ingest_chunk(d_aux + size_t(off) * df_fc_in, m, ingest_start_pos + off, nullptr); err != hipSuccess) {
                        return err;
                    }
                }
                graph_acc = 0;
            }
            h_step->d_aux_ptr = d_aux;
            h_step->rng_seed = 0ull;
            h_step->anchor_token = anchor_token;
            h_step->draft_start_pos = draft_start_pos;
            h_step->ingest_start_pos = ingest_start_pos;
            h_step->ctx_end = ctx_end;
            h_step->ctx_valid = ctx_valid;
            h_step->temperature = 0.0f;
            h_step->top_p = 1.0f;
            h_step->accepted = graph_acc;

            hipGraphExec_t & g = tree_graphs[g_slot];
            if (!g) {
                if (const auto e = hipStreamSynchronize(stream); e != hipSuccess) return e;
#if defined(_WIN32)
                size_t free_b = 0, tot_b = 0;
                if (g_slot > 0 && hipMemGetInfo(&free_b, &tot_b) == hipSuccess &&
                        free_b < size_t(4755) * 1024u * 1024u) {
                    const int evict_slot = (g_slot == 2) ? 1 : 2;
                    if (tree_graphs[evict_slot]) {
                        static_cast<void>(hipGraphExecDestroy(tree_graphs[evict_slot]));
                        tree_graphs[evict_slot] = nullptr;
                    }
                }
#endif
                if (const auto e = hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed); e != hipSuccess) return e;
                const int body_err = (block_size == 16)
                    ? enqueue_draft_body<16, true>(true, &sc->dev_step, 0, 0, 0.0f, 1.0f, 0ull, 0, 0, false)
                    : (block_size == 12)
                    ? enqueue_draft_body<12, true>(true, &sc->dev_step, 0, 0, 0.0f, 1.0f, 0ull, 0, 0, false)
                    : enqueue_draft_body<8, true>(true, &sc->dev_step, 0, 0, 0.0f, 1.0f, 0ull, 0, 0, false);
                hipGraph_t raw = nullptr;
                const auto end_err = hipStreamEndCapture(stream, &raw);
                if (body_err != hipSuccess || end_err != hipSuccess || !raw) {
                    if (raw) static_cast<void>(hipGraphDestroy(raw));
                    return body_err != hipSuccess ? body_err : end_err;
                }
                const auto inst_err = hipGraphInstantiate(&g, raw, nullptr, nullptr, 0);
                static_cast<void>(hipGraphDestroy(raw));
                if (inst_err != hipSuccess) {
                    g = nullptr;
                    if (inst_err == hipErrorOutOfMemory) {
                        use_graph = false;
                        goto direct_tree_path;
                    }
                    return inst_err;
                }
            }
            if (const auto e = hipMemcpyAsync(&sc->dev_step, h_step, sizeof(DfStepParams),
                    hipMemcpyHostToDevice, stream); e != hipSuccess) return e;
            if (const auto e = hipGraphLaunch(g, stream); e != hipSuccess) return e;
        } else {
        direct_tree_path:
            if (accepted > 0) {
                if (const int err = ingest_chunk(d_aux, accepted, ingest_start_pos, nullptr); err != hipSuccess) return err;
            }
            const int body_err = (block_size == 16)
                ? enqueue_draft_body<16, true>(false, nullptr, anchor_token, draft_start_pos,
                    0.0f, 1.0f, 0ull, ctx_end, ctx_valid, do_profile)
                : (block_size == 12)
                ? enqueue_draft_body<12, true>(false, nullptr, anchor_token, draft_start_pos,
                    0.0f, 1.0f, 0ull, ctx_end, ctx_valid, do_profile)
                : enqueue_draft_body<8, true>(false, nullptr, anchor_token, draft_start_pos,
                    0.0f, 1.0f, 0ull, ctx_end, ctx_valid, do_profile);
            if (body_err != hipSuccess) return body_err;
        }
        if (const auto e = hipMemcpyAsync(h_tree_out, &sc->dev_tree_out, sizeof(inkling_dflash2_tree_out),
                hipMemcpyDeviceToHost, stream); e != hipSuccess) return e;
        if (const auto e = hipStreamSynchronize(stream); e != hipSuccess) return e;
        *host_out = *h_tree_out;
        return hipSuccess;
    }

    int prep_verify_sample_impl(float * d_logits8, int count, int vocab_size, float temperature,
                                const int32_t * draft_tokens_host, const uint16_t * tree_masks_host,
                                const int32_t * pen_ids_host, const int32_t * pen_counts_host, int pen_len,
                                float repeat_penalty, float presence_penalty, float frequency_penalty,
                                const inkling_dflash2_sample_out ** out_ptr) {
        if (!d_logits8 || !out_ptr || count < 1 || count > df_max_verify || vocab_size < 1) {
            return hipErrorInvalidValue;
        }
        const bool has_pen = (repeat_penalty != 1.0f) || (presence_penalty != 0.0f) || (frequency_penalty != 0.0f);
        if (has_pen && (pen_len > 0 || (draft_tokens_host && count > 1))) {
            const int n_pen = std::min(pen_len, df_max_pen);
            for (int i = 0; i < n_pen; ++i) {
                h_pen->pen_ids[i] = pen_ids_host[i];
                h_pen->pen_counts[i] = pen_counts_host[i];
            }
            for (int i = 0; i < count; ++i) {
                h_pen->draft_tokens[i] = draft_tokens_host ? draft_tokens_host[i] : -1;
                h_pen->tree_masks[i] = tree_masks_host ? tree_masks_host[i] : 0u;
            }
            h_pen->is_tree = (tree_masks_host != nullptr) ? 1 : 0;
            if (const auto e = hipMemcpyAsync(&sc->dev_pen, h_pen, sizeof(DfPenaltyBuf),
                    hipMemcpyHostToDevice, stream); e != hipSuccess) return e;
            df_apply_penalties_kernel<<<count, 256, 0, stream>>>(
                d_logits8, vocab_size, &sc->dev_pen, n_pen, repeat_penalty, presence_penalty, frequency_penalty);
            if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        }
        const float inv_temp = 1.0f / std::max(temperature, 1e-6f);
        df_sample_prep_max_fused_kernel<<<dim3(df_sample_blocks, count), 256, 0, stream>>>(
            d_logits8, vocab_size, sc->sample_blk_max, sc->sample_blk_bad, sc->sample_row_done, &sc->dev_draft_out, &sc->dev_sample);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        df_sample_prep_collect_kernel<<<dim3(df_sample_blocks, count), 256, 0, stream>>>(
            d_logits8, vocab_size, inv_temp, &sc->dev_sample);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
        if (const auto e = hipMemcpyAsync(h_sample, &sc->dev_sample, size_t(count) * sizeof(inkling_dflash2_sample_row),
                hipMemcpyDeviceToHost, stream); e != hipSuccess) return e;
        if (const auto e = hipStreamSynchronize(stream); e != hipSuccess) return e;
        *out_ptr = h_sample;
        return hipSuccess;
    }

    int prep_verify_sample(float * d_logits8, int count, int vocab_size, float temperature,
                           const int32_t * draft_tokens_host,
                           const int32_t * pen_ids_host, const int32_t * pen_counts_host, int pen_len,
                           float repeat_penalty, float presence_penalty, float frequency_penalty,
                           const inkling_dflash2_sample_out ** out_ptr) {
        return prep_verify_sample_impl(
            d_logits8, count, vocab_size, temperature, draft_tokens_host, nullptr,
            pen_ids_host, pen_counts_host, pen_len, repeat_penalty, presence_penalty, frequency_penalty, out_ptr);
    }

    int prep_verify_sample_tree(float * d_logits8, int count, int vocab_size, float temperature,
                                const int32_t * tree_tokens_host, const uint16_t * tree_masks_host,
                                const int32_t * pen_ids_host, const int32_t * pen_counts_host, int pen_len,
                                float repeat_penalty, float presence_penalty, float frequency_penalty,
                                const inkling_dflash2_sample_out ** out_ptr) {
        return prep_verify_sample_impl(
            d_logits8, count, vocab_size, temperature, tree_tokens_host, tree_masks_host,
            pen_ids_host, pen_counts_host, pen_len, repeat_penalty, presence_penalty, frequency_penalty, out_ptr);
    }
};

extern "C" {

int inkling_dflash2_quantize_bf16_to_q8tile16(
        const void * src_bf16, void * dst_q8tile16, int rows, int cols, void * stream_ptr) {
    if (!src_bf16 || !dst_q8tile16 || rows < 1 || cols < 32 || (cols % 32) != 0) return hipErrorInvalidValue;
    const int k_blocks = cols / 32;
    const int m_tiles = (rows + 15) / 16;
    df_quantize_bf16_to_q8tile16_kernel<<<dim3(k_blocks, m_tiles), 128, 0, static_cast<hipStream_t>(stream_ptr)>>>(
        static_cast<const uint16_t *>(src_bf16), static_cast<Q8Tile16 *>(dst_q8tile16), rows, k_blocks);
    return hipGetLastError();
}

int inkling_dflash2_quantize_bf16_to_q4tile16(
        const void * src_bf16, void * dst_q4tile16, int rows, int cols, void * stream_ptr) {
    if (!src_bf16 || !dst_q4tile16 || rows < 1 || cols < 32 || (cols % 32) != 0) return hipErrorInvalidValue;
    const int k_blocks = cols / 32;
    const int m_tiles = (rows + 15) / 16;
    df_quantize_bf16_to_q4tile16_kernel<<<dim3(k_blocks, m_tiles), 128, 0, static_cast<hipStream_t>(stream_ptr)>>>(
        static_cast<const uint16_t *>(src_bf16), static_cast<DfQ4Tile16 *>(dst_q4tile16), rows, k_blocks);
    return hipGetLastError();
}

int inkling_dflash2_repack_q8tile16_to_q4tile16(
        const void * src_q8tile16, void * dst_q4tile16, int rows, int cols, void * stream_ptr) {
    if (!src_q8tile16 || !dst_q4tile16 || rows < 1 || cols < 32 || (cols % 32) != 0) return hipErrorInvalidValue;
    const int k_blocks = cols / 32;
    const int m_tiles = (rows + 15) / 16;
    df_repack_q8tile16_to_q4tile16_kernel<<<dim3(k_blocks, m_tiles), 128, 0, static_cast<hipStream_t>(stream_ptr)>>>(
        static_cast<const Q8Tile16 *>(src_q8tile16), static_cast<DfQ4Tile16 *>(dst_q4tile16), rows, k_blocks);
    return hipGetLastError();
}

int inkling_dflash2_quantize_bf16_to_q8row256(
        const void * src_bf16, void * dst_q8row256, int rows, void * stream_ptr) {
    if (!src_bf16 || !dst_q8row256 || rows < 1) return hipErrorInvalidValue;
    df_quantize_bf16_to_q8row256_kernel<<<rows, 256, 0, static_cast<hipStream_t>(stream_ptr)>>>(
        static_cast<const uint16_t *>(src_bf16), static_cast<DfQ8Row256 *>(dst_q8row256), rows);
    return hipGetLastError();
}

int inkling_dflash2_create(
        const inkling_dflash2_weights * weights, void * stream_ptr, inkling_dflash2_session ** out) {
    if (!weights || !out) return hipErrorInvalidValue;
    auto * s = new (std::nothrow) inkling_dflash2_session();
    if (!s) return hipErrorOutOfMemory;
    const int err = s->init(*weights, static_cast<hipStream_t>(stream_ptr));
    if (err != hipSuccess) {
        delete s;
        return err;
    }
    *out = s;
    return hipSuccess;
}

int inkling_dflash2_destroy(inkling_dflash2_session * session) {
    delete session;
    return hipSuccess;
}

int inkling_dflash2_reset(inkling_dflash2_session * session) {
    if (!session) return hipErrorInvalidValue;
    session->ctx_end = 0;
    session->ctx_valid = 0;
    return hipSuccess;
}

int inkling_dflash2_snapshot_size(const inkling_dflash2_session * session, uint64_t * out_bytes) {
    if (!session || !out_bytes) return hipErrorInvalidValue;
    const uint64_t plane_bytes = uint64_t(df_window) * uint64_t(df_kv_width) * sizeof(__half);
    *out_bytes = uint64_t(df_layers) * 2u * plane_bytes;
    return hipSuccess;
}

int inkling_dflash2_save_state(
        inkling_dflash2_session * session, void * host_dst, uint64_t dst_bytes,
        int * out_ctx_end, int * out_ctx_valid) {
    if (!session || !host_dst || !out_ctx_end || !out_ctx_valid) return hipErrorInvalidValue;
    const size_t plane_bytes = size_t(df_window) * size_t(df_kv_width) * sizeof(__half);
    const uint64_t need = uint64_t(df_layers) * 2u * uint64_t(plane_bytes);
    if (dst_bytes < need) return hipErrorInvalidValue;
    if (session->stream) {
        if (const auto err = hipStreamSynchronize(session->stream); err != hipSuccess) return err;
    }
    char * dst = static_cast<char *>(host_dst);
    for (int i = 0; i < df_layers; ++i) {
        if (const auto err = hipMemcpy(dst, session->ring_k[i], plane_bytes, hipMemcpyDeviceToHost); err != hipSuccess) return err;
        dst += plane_bytes;
        if (const auto err = hipMemcpy(dst, session->ring_v[i], plane_bytes, hipMemcpyDeviceToHost); err != hipSuccess) return err;
        dst += plane_bytes;
    }
    *out_ctx_end = session->ctx_end;
    *out_ctx_valid = session->ctx_valid;
    return hipSuccess;
}

int inkling_dflash2_restore_state(
        inkling_dflash2_session * session, const void * host_src, uint64_t src_bytes,
        int ctx_end, int ctx_valid) {
    if (!session || !host_src || ctx_end < 0 || ctx_valid < 0 || ctx_valid > df_window) {
        return hipErrorInvalidValue;
    }
    const size_t plane_bytes = size_t(df_window) * size_t(df_kv_width) * sizeof(__half);
    const uint64_t need = uint64_t(df_layers) * 2u * uint64_t(plane_bytes);
    if (src_bytes < need) return hipErrorInvalidValue;
    if (session->stream) {
        if (const auto err = hipStreamSynchronize(session->stream); err != hipSuccess) return err;
    }
    const char * src = static_cast<const char *>(host_src);
    for (int i = 0; i < df_layers; ++i) {
        if (const auto err = hipMemcpy(session->ring_k[i], src, plane_bytes, hipMemcpyHostToDevice); err != hipSuccess) return err;
        src += plane_bytes;
        if (const auto err = hipMemcpy(session->ring_v[i], src, plane_bytes, hipMemcpyHostToDevice); err != hipSuccess) return err;
        src += plane_bytes;
    }
    session->ctx_end = ctx_end;
    session->ctx_valid = ctx_valid;
    return hipSuccess;
}

int inkling_dflash2_enable_graph(inkling_dflash2_session * session, int enabled) {
    if (!session) return hipErrorInvalidValue;
    session->use_graph = (enabled != 0);
    return hipSuccess;
}

int inkling_dflash2_set_top_p(inkling_dflash2_session * session, float top_p) {
    if (!session) return hipErrorInvalidValue;
    session->top_p = top_p;
    return hipSuccess;
}

int inkling_dflash2_ingest_ctx(
        inkling_dflash2_session * session, const float * d_aux_features, int count, int start_pos) {
    if (!session) return hipErrorInvalidValue;
    return session->ingest(d_aux_features, count, start_pos);
}

int inkling_dflash2_draft(
        inkling_dflash2_session * session, int anchor_token, int start_pos,
        float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out) {
    if (!session) return hipErrorInvalidValue;
    return session->run_step_and_draft(nullptr, 0, 0, anchor_token, start_pos, 8, temperature, rng_seed, host_out);
}

int inkling_dflash2_draft_ex(
        inkling_dflash2_session * session, int anchor_token, int start_pos, int block_size,
        float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out) {
    if (!session) return hipErrorInvalidValue;
    return session->run_step_and_draft(nullptr, 0, 0, anchor_token, start_pos, block_size, temperature, rng_seed, host_out);
}

int inkling_dflash2_step_and_draft(
        inkling_dflash2_session * session, const float * d_aux_features, int accepted,
        int ingest_start_pos, int anchor_token, int draft_start_pos,
        float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out) {
    if (!session) return hipErrorInvalidValue;
    return session->run_step_and_draft(
        d_aux_features, accepted, ingest_start_pos, anchor_token, draft_start_pos, 8, temperature, rng_seed, host_out);
}

int inkling_dflash2_step_and_draft_ex(
        inkling_dflash2_session * session, const float * d_aux_features, int accepted,
        int ingest_start_pos, int anchor_token, int draft_start_pos, int block_size,
        float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out) {
    if (!session) return hipErrorInvalidValue;
    return session->run_step_and_draft(
        d_aux_features, accepted, ingest_start_pos, anchor_token, draft_start_pos, block_size, temperature, rng_seed, host_out);
}

int inkling_dflash2_draft_tree(
        inkling_dflash2_session * session, int anchor_token, int start_pos, int block_size,
        inkling_dflash2_tree_out * host_out) {
    if (!session) return hipErrorInvalidValue;
    return session->run_step_and_draft_tree(nullptr, 0, 0, anchor_token, start_pos, block_size, host_out);
}

int inkling_dflash2_step_and_draft_tree(
        inkling_dflash2_session * session, const float * d_aux_features, int accepted,
        int ingest_start_pos, int anchor_token, int draft_start_pos, int block_size,
        inkling_dflash2_tree_out * host_out) {
    if (!session) return hipErrorInvalidValue;
    return session->run_step_and_draft_tree(
        d_aux_features, accepted, ingest_start_pos, anchor_token, draft_start_pos, block_size, host_out);
}

int inkling_dflash2_prep_verify_sample(
        inkling_dflash2_session * session, float * d_logits8, int count, int vocab_size,
        float temperature, const int32_t * draft_tokens_host,
        const int32_t * pen_ids_host, const int32_t * pen_counts_host, int pen_len,
        float repeat_penalty, float presence_penalty, float frequency_penalty,
        const inkling_dflash2_sample_out ** out_ptr) {
    if (!session) return hipErrorInvalidValue;
    return session->prep_verify_sample(
        d_logits8, count, vocab_size, temperature, draft_tokens_host,
        pen_ids_host, pen_counts_host, pen_len, repeat_penalty, presence_penalty, frequency_penalty, out_ptr);
}

int inkling_dflash2_prep_verify_sample_tree(
        inkling_dflash2_session * session, float * d_logits8, int count, int vocab_size,
        float temperature, const int32_t * tree_tokens_host, const uint16_t * tree_masks_host,
        const int32_t * pen_ids_host, const int32_t * pen_counts_host, int pen_len,
        float repeat_penalty, float presence_penalty, float frequency_penalty,
        const inkling_dflash2_sample_out ** out_ptr) {
    if (!session) return hipErrorInvalidValue;
    return session->prep_verify_sample_tree(
        d_logits8, count, vocab_size, temperature, tree_tokens_host, tree_masks_host,
        pen_ids_host, pen_counts_host, pen_len, repeat_penalty, presence_penalty, frequency_penalty, out_ptr);
}

} // extern "C"
