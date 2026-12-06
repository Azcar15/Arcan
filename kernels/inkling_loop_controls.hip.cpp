#define INKLING_CONTROLS_BUILD_DLL
#include "inkling_loop_controls.h"

#include <hip/hip_runtime.h>
#include "inkling_wmma.hip.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr int width = 2304;
constexpr int rank = 64;
constexpr int streams = 4;
constexpr int wave = 32;
constexpr int block = 128;
constexpr int waves = block / wave;
constexpr float control_eps = 1e-6f;
using Half2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float fast_tanh_lc(float x) {
    const float e = __expf(-2.0f * fabsf(x));
    return copysignf((1.0f - e) / (1.0f + e), x);
}

__device__ __forceinline__ void store_half4(_Float16 * dst, float4 v) {
    struct { Half2 a, b; } h{
        Half2{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)},
        Half2{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)}
    };
    __builtin_memcpy(dst, &h, 8);
}

__device__ __forceinline__ float fdot2_u4(uint4 a, uint4 b, float acc) {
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

__device__ float wave_sum(float sum) {
    #pragma unroll
    for (int delta = wave / 2; delta > 0; delta /= 2) {
        sum += __shfl_down(sum, delta, wave);
    }
    return sum;
}

__device__ __forceinline__ int readfirst_lc_i(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ float wave_sum_dpp32(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xf, 0xf, true));
    const int iv = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_readlane(iv, 15))
         + __int_as_float(__builtin_amdgcn_readlane(iv, 31));
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
#endif
}

__device__ __forceinline__ float wave_sum_dpp8_lc(float v) {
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

// Every wave writes one partial. The second barrier makes this reusable for
// the two message scores and the magnitude of their weighted sum.
__device__ float block_sum(float sum, float * scratch) {
    const int lane = threadIdx.x % wave;
    const int wave_id = threadIdx.x / wave;
    sum = wave_sum(sum);
    if (lane == 0) {
        scratch[wave_id] = sum;
    }
    __syncthreads();
    const float total = (scratch[0] + scratch[1]) + (scratch[2] + scratch[3]);
    __syncthreads();
    return total;
}

__device__ __forceinline__ void lds_sync() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float block_sum_dpp(float sum, float * scratch) {
    const int lane = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    sum = wave_sum_dpp32(sum);
    if (lane == 0) {
        scratch[wave_id] = sum;
    }
    lds_sync();
    const float total = (scratch[0] + scratch[1]) + (scratch[2] + scratch[3]);
    lds_sync();
    return total;
}

__device__ float inverse_rms(float sum, float eps) {
    return rsqrtf(sum / width + eps);
}

__global__ __launch_bounds__(block) void normalize_bank(const float * input, float * output) {
    const size_t base = size_t(blockIdx.x) * width;
    const auto * in4 = reinterpret_cast<const float4 *>(input + base);
    auto * out4 = reinterpret_cast<float4 *>(output + base);
    __shared__ float scratch[waves];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width / 4; i += block) {
        const float4 x = in4[i];
        sum += dot_f4(x, x);
    }
    const float inv = inverse_rms(block_sum(sum, scratch), control_eps);
    for (int i = threadIdx.x; i < width / 4; i += block) {
        const float4 x = in4[i];
        out4[i] = float4{x.x * inv, x.y * inv, x.z * inv, x.w * inv};
    }
}

__global__ __launch_bounds__(block) void normalize_bank_f16(
        const float * input, float * output, _Float16 * output_f16) {
    const size_t base = size_t(blockIdx.x) * width;
    const auto * in4 = reinterpret_cast<const float4 *>(input + base);
    auto * out4 = reinterpret_cast<float4 *>(output + base);
    auto * out_h4 = reinterpret_cast<uint2 *>(output_f16 + base);
    __shared__ float scratch[waves];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width / 4; i += block) {
        const float4 x = in4[i];
        sum += dot_f4(x, x);
    }
    const float inv = inverse_rms(block_sum(sum, scratch), control_eps);
    for (int i = threadIdx.x; i < width / 4; i += block) {
        const float4 x = in4[i];
        const float4 y{x.x * inv, x.y * inv, x.z * inv, x.w * inv};
        out4[i] = y;
        struct { Half2 a, b; } h{
            Half2{static_cast<_Float16>(y.x), static_cast<_Float16>(y.y)},
            Half2{static_cast<_Float16>(y.z), static_cast<_Float16>(y.w)}
        };
        uint2 u;
        __builtin_memcpy(&u, &h, 8);
        out_h4[i] = u;
    }
}

__global__ __launch_bounds__(block) void make_messages(int tokens, const float * bank,
        const float * query, float * messages, float * scales) {
    const int job = blockIdx.x;
    const int token = job % tokens;
    query += size_t(job / tokens) * width;
    const float * a = bank + size_t(token) * 2 * width;
    const float * b = a + width;
    __shared__ float scratch[waves];

    float sa = 0.0f;
    float sb = 0.0f;
    for (int i = threadIdx.x; i < width; i += block) {
        sa = fmaf(query[i], a[i], sa);
        sb = fmaf(query[i], b[i], sb);
    }
    sa = block_sum(sa, scratch) / 48.0f;
    sb = block_sum(sb, scratch) / 48.0f;
    const float maximum = fmaxf(sa, sb);
    const float ea = expf(sa - maximum);
    const float eb = expf(sb - maximum);
    const float wa = ea / (ea + eb);
    const float wb = eb / (ea + eb);
    float squares = 0.0f;
    for (int i = threadIdx.x; i < width; i += block) {
        const float value = fmaf(wa, a[i], wb * b[i]);
        messages[size_t(job) * width + i] = value;
        squares = fmaf(value, value, squares);
    }
    const float scale = inverse_rms(block_sum(squares, scratch), control_eps);
    if (threadIdx.x == 0) {
        scales[job] = scale;
    }
}

__device__ float dot_half(const float * weights, const float * input, int lane) {
    float value = 0.0f;
    for (int i = lane; i < width; i += wave) {
        value = fmaf(weights[i], input[i], value);
    }
    return wave_sum(value);
}

__global__ __launch_bounds__(block) void project_messages(int tokens, const float * down,
        const float * messages, const float * scales, float * partial) {
    const int job = blockIdx.y;
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const float * weights = down + ((job / tokens * rank + row) * 2 + 1) * width;
    const float value = dot_half(weights, messages + job * width, lane);
    if (lane == 0) {
        partial[job * rank + row] = scales[job] * value;
    }
}

template<bool prefetched>
__global__ __launch_bounds__(block) void project_inputs(int tokens, int offset, const float * down,
        const float * input, const float * messages,
        const float * message_scales, const float * partial, float * projected) {
    // Match the F32 multiplication stored by project_messages on the direct path.
    #pragma clang fp contract(off)
    const int job = offset + blockIdx.y;
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const float * weights = down + (job / tokens * rank + row) * 2 * width;
    const float * input_row = input + job * width;
    // Reuse the input loads for RMS rather than dispatching a second reduction.
    float dot = 0.0f;
    float squares = 0.0f;
    for (int i = lane; i < width; i += wave) {
        const float x = input_row[i];
        dot = fmaf(weights[i], x, dot);
        squares = fmaf(x, x, squares);
    }
    dot = wave_sum(dot);
    squares = wave_sum(squares);
    float m;
    if constexpr (prefetched) {
        m = partial[job * rank + row];
    } else {
        m = message_scales[job] * dot_half(weights + width, messages + job * width, lane);
    }
    if (lane == 0) {
        projected[job * rank + row] = fmaf(inverse_rms(squares, control_eps), dot, m);
    }
}

__global__ __launch_bounds__(block) void merge_inputs(int tokens, int offset, const float * input,
        const float * messages, const float * projected, const float * gain, const float * forget,
        float * merged) {
    const int job = offset + blockIdx.y;
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const int base = (job / tokens * width + row) * rank + lane;
    const float * z = projected + job * rank;
    const float g = wave_sum(fmaf(gain[base + wave], z[lane + wave], gain[base] * z[lane]));
    const float f = wave_sum(fmaf(forget[base + wave], z[lane + wave], forget[base] * z[lane]));
    if (lane == 0) {
        const int i = job * width + row;
        const float x = input[i];
        merged[i] = x - tanhf(f) * x + tanhf(g) * messages[i];
    }
}

__device__ __forceinline__ uint2 pack_f4_to_h4_lc(float4 v) {
    struct { _Float16 a, b, c, d; } p{
        static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
        static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)
    };
    uint2 u;
    __builtin_memcpy(&u, &p, 8);
    return u;
}

__device__ __forceinline__ uint2 pack_f4_scale_to_h4_lc(float4 v, float s) {
    struct { _Float16 a, b, c, d; } p{
        static_cast<_Float16>(v.x * s), static_cast<_Float16>(v.y * s),
        static_cast<_Float16>(v.z * s), static_cast<_Float16>(v.w * s)
    };
    uint2 u;
    __builtin_memcpy(&u, &p, 8);
    return u;
}

__device__ __forceinline__ float4 unpack_h4_to_f4_lc(uint2 u) {
    struct { Half2 a, b; } p;
    __builtin_memcpy(&p, &u, 8);
    return float4{float(p.a[0]), float(p.a[1]), float(p.b[0]), float(p.b[1])};
}

__device__ __forceinline__ float block_sum_dpp_192(float sum, float * scratch) {
    const int lane = threadIdx.x & 31;
    const int wave_id = threadIdx.x >> 5;
    sum = wave_sum_dpp32(sum);
    if (lane == 0) {
        scratch[wave_id] = sum;
    }
    lds_sync();
    const float total = ((scratch[0] + scratch[1]) + (scratch[2] + scratch[3]))
                      + (scratch[4] + scratch[5]);
    lds_sync();
    return total;
}

__global__ __launch_bounds__(192) void norm_output(int tokens, int offset, float eps,
        const float * merged, const float * norm, float * output, _Float16 * out_f16 = nullptr) {
    constexpr int T = 192;
    const size_t job = size_t(offset) + blockIdx.x;
    const int tid = threadIdx.x;
    const auto * y4 = reinterpret_cast<const float4 *>(merged + job * width);
    const auto * g4 = reinterpret_cast<const float4 *>(norm + (job / tokens) * width);
    auto * out4 = output ? reinterpret_cast<float4 *>(output + job * width) : nullptr;
    auto * out16 = out_f16 ? reinterpret_cast<uint2 *>(out_f16 + size_t(blockIdx.x) * width) : nullptr;
    __shared__ float scratch[6];
    float4 y_buf[3];
    float squares = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * T;
        const float4 y = y4[i];
        y_buf[k] = y;
        squares += dot_f4(y, y);
    }
    const float inv = inverse_rms(block_sum_dpp_192(squares, scratch), eps);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * T;
        const float4 y = y_buf[k];
        const float4 g = g4[i];
        const float4 out_val{y.x * inv * g.x, y.y * inv * g.y, y.z * inv * g.z, y.w * inv * g.w};
        if (out4) out4[i] = out_val;
        if (out16) out16[i] = pack_f4_to_h4_lc(out_val);
    }
}

__global__ __launch_bounds__(192) void norm_output_f16_in(int tokens, int offset, float eps,
        const _Float16 * merged_f16, const float * norm, float * output, _Float16 * out_f16 = nullptr) {
    constexpr int T = 192;
    const size_t job = size_t(offset) + blockIdx.x;
    const int tid = threadIdx.x;
    const auto * y2 = reinterpret_cast<const uint2 *>(merged_f16 + job * width);
    const auto * g4 = reinterpret_cast<const float4 *>(norm + (job / tokens) * width);
    auto * out4 = output ? reinterpret_cast<float4 *>(output + job * width) : nullptr;
    auto * out16 = out_f16 ? reinterpret_cast<uint2 *>(out_f16 + size_t(blockIdx.x) * width) : nullptr;
    __shared__ float scratch[6];
    float4 y_buf[3];
    float squares = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * T;
        const float4 y = unpack_h4_to_f4_lc(y2[i]);
        y_buf[k] = y;
        squares += dot_f4(y, y);
    }
    const float inv = inverse_rms(block_sum_dpp_192(squares, scratch), eps);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * T;
        const float4 y = y_buf[k];
        const float4 g = g4[i];
        const float4 out_val{y.x * inv * g.x, y.y * inv * g.y, y.z * inv * g.z, y.w * inv * g.w};
        if (out4) out4[i] = out_val;
        if (out16) out16[i] = pack_f4_to_h4_lc(out_val);
    }
}

__global__ __launch_bounds__(192) void norm_output_f16_from_sq(int tokens, int offset, float eps,
        const _Float16 * merged_f16, const float * tile_sq, const float * norm, _Float16 * out_f16) {
    constexpr int T = 192;
    const size_t job = size_t(offset) + blockIdx.x;
    const int tid = threadIdx.x;
    const auto * y2 = reinterpret_cast<const uint2 *>(merged_f16 + job * width);
    const auto * g4 = reinterpret_cast<const float4 *>(norm + (job / tokens) * width);
    auto * out16 = reinterpret_cast<uint2 *>(out_f16 + size_t(blockIdx.x) * width);
    __shared__ float s_inv;
    if (tid < 32) {
        const float * sqp = tile_sq + job * (width / 64);
        float sq = sqp[tid];
        if (tid < 4) sq += sqp[32 + tid];
        const float tot = wave_sum_dpp32(sq);
        if (tid == 0) s_inv = inverse_rms(tot, eps);
    }
    lds_sync();
    const float inv = s_inv;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * T;
        const float4 y = unpack_h4_to_f4_lc(y2[i]);
        const float4 g = g4[i];
        out16[i] = pack_f4_to_h4_lc(float4{y.x * inv * g.x, y.y * inv * g.y, y.z * inv * g.z, y.w * inv * g.w});
    }
}

template<bool message_only, int tile>
__global__ __launch_bounds__(block) void project_shared(int tokens, int stream_start, const float * down,
        const float * input, const float * scales, const float * partial, float * result) {
    #pragma clang fp contract(off)
    const int stream_id = stream_start + blockIdx.y;
    const int first = blockIdx.z * tile;
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const float * weights = down + ((size_t(stream_id) * rank + row) * 2 + int(message_only)) * width;
    float dots[tile]{}, squares[tile]{};
    for (int i = lane; i < width; i += wave) {
        const float w = weights[i];
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            if (first + t < tokens) {
                const size_t job = size_t(stream_id) * tokens + first + t;
                const float x = input[job * width + i];
                dots[t] = fmaf(w, x, dots[t]);
                if constexpr (!message_only) squares[t] = fmaf(x, x, squares[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (first + t < tokens) {
            const size_t job = size_t(stream_id) * tokens + first + t;
            const float dot = wave_sum(dots[t]);
            float square = 0.0f;
            if constexpr (!message_only) square = wave_sum(squares[t]);
            if (!lane) {
                result[job * rank + row] = message_only ? scales[job] * dot
                    : fmaf(inverse_rms(square, control_eps), dot, partial[job * rank + row]);
            }
        }
    }
}

template<int tile, class W = float>
__global__ __launch_bounds__(block) void project_shared_normed(int tokens, int stream_start, const W * down,
        const float * input, const float * inv_rms, const float * partial, float * result) {
    #pragma clang fp contract(off)
    const int stream_id = stream_start + blockIdx.y;
    const int first = blockIdx.z * tile;
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const W * weights = down + (size_t(stream_id) * rank + row) * 2 * width;
    float dots[tile]{};
    for (int i = lane; i < width; i += wave) {
        const float w = float(weights[i]);
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            if (first + t < tokens) {
                const size_t job = size_t(stream_id) * tokens + first + t;
                dots[t] = fmaf(w, input[job * width + i], dots[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (first + t < tokens) {
            const size_t job = size_t(stream_id) * tokens + first + t;
            const float dot = wave_sum(dots[t]);
            if (!lane) {
                result[job * rank + row] = fmaf(inv_rms[job], dot, partial[job * rank + row]);
            }
        }
    }
}

__global__ __launch_bounds__(block) void merge_shared(int tokens, int stream_start, const float * input,
        const float * messages, const float * projected, const float * gain, const float * forget, float * merged) {
    constexpr int tile = 64;
    const int stream_id = stream_start + blockIdx.y;
    const int first = blockIdx.z * tile;
    const int limit = tokens < first + tile ? tokens : first + tile;
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const size_t base = (size_t(stream_id) * width + row) * rank + lane;
    const float g0 = gain[base], g1 = gain[base + wave];
    const float f0 = forget[base], f1 = forget[base + wave];
    for (int t = first; t < limit; ++t) {
        const size_t job = size_t(stream_id) * tokens + t;
        const float * z = projected + job * rank;
        const float g = wave_sum(fmaf(g1, z[lane + wave], g0 * z[lane]));
        const float f = wave_sum(fmaf(f1, z[lane + wave], f0 * z[lane]));
        if (!lane) {
            const size_t i = job * width + row;
            const float x = input[i];
            merged[i] = x - tanhf(f) * x + tanhf(g) * messages[i];
        }
    }
}

bool valid_tokens(int tokens) {
    return tokens >= 1 && tokens <= 4096;
}

__global__ __launch_bounds__(block) void input_norms(const float * input, int offset, float * scale) {
    const size_t job = size_t(offset) + blockIdx.x;
    __shared__ float shared[waves];
    float square = 0;
    for (int i = threadIdx.x; i < width; i += block) {
        const float x = input[job * width + i];
        square = fmaf(x, x, square);
    }
    const float reciprocal = inverse_rms(block_sum(square, shared), control_eps);
    if (!threadIdx.x) scale[job] = reciprocal;
}

__global__ __launch_bounds__(block) void make_msg_coeff_wide(int tokens, const float * bank_norm,
        const float * query, float * msg_coeff, float * msg_scale) {
    const int t = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.y * streams + wave_id;
    const auto * a4 = reinterpret_cast<const float4 *>(bank_norm + size_t(t) * 2 * width);
    const auto * b4 = a4 + width / 4;
    const auto * q4 = reinterpret_cast<const float4 *>(query + size_t(s) * width);
    float sa = 0.0f, sb = 0.0f, aa = 0.0f, ab = 0.0f, bb = 0.0f;
    for (int i = lane; i < width / 4; i += wave) {
        const float4 av = a4[i];
        const float4 bv = b4[i];
        const float4 qv = q4[i];
        sa += dot_f4(qv, av);
        sb += dot_f4(qv, bv);
        aa += dot_f4(av, av);
        ab += dot_f4(av, bv);
        bb += dot_f4(bv, bv);
    }
    sa = wave_sum_dpp32(sa);
    sb = wave_sum_dpp32(sb);
    aa = wave_sum_dpp32(aa);
    ab = wave_sum_dpp32(ab);
    bb = wave_sum_dpp32(bb);
    if (lane == 0) {
        const float s0 = sa / 48.0f;
        const float s1 = sb / 48.0f;
        const float maximum = fmaxf(s0, s1);
        const float ea = expf(s0 - maximum);
        const float eb = expf(s1 - maximum);
        const float wa = ea / (ea + eb);
        const float wb = eb / (ea + eb);
        const float squares = fmaxf(0.0f, wa * wa * aa + 2.0f * wa * wb * ab + wb * wb * bb);
        const size_t job = size_t(s) * tokens + t;
        msg_coeff[job * 2 + 0] = wa;
        msg_coeff[job * 2 + 1] = wb;
        msg_scale[job] = inverse_rms(squares, control_eps);
    }
}

// Double-buffered swizzled M=64, N=128 message projection (tokens >= 128):
// 4x fewer down reads, 2x fewer barriers (72 vs 144), 4x higher WMMA density (8 WMMAs/wave), L2-shared bank_norm across all 48 streams!
template<class W>
__global__ __launch_bounds__(256) void project_messages_wide_wmma_m64_n128(int tokens,
        const float * __restrict__ bank_norm, const float * __restrict__ msg_coeff,
        const float * __restrict__ msg_scale, const W * __restrict__ down,
        float * __restrict__ msg_partial) {
    const int s = blockIdx.x;
    const int first = blockIdx.y * 128;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int wave_m = wave_id >> 1; // 0..3
    const int wave_n = wave_id & 1;  // 0..1
    const int lane = tid & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[2][128][32]; // 16,384 B
    alignas(16) __shared__ _Float16 Bs[2][64][32];  //  8,192 B
    __shared__ float coeff_s[128][2];               //  1,024 B -> 25,600 B total (5 blk/WGP!)

    if (tid < 128) {
        const int t = first + tid;
        if (t < tokens) {
            const size_t job = size_t(s) * tokens + t;
            coeff_s[tid][0] = msg_coeff[job * 2 + 0];
            coeff_s[tid][1] = msg_coeff[job * 2 + 1];
        } else {
            coeff_s[tid][0] = 0.0f;
            coeff_s[tid][1] = 0.0f;
        }
    }
    lds_sync();

    const int a_r0 = tid >> 3; // 0..31
    const int a_c4 = tid & 7;  // 0..7
    const int a_col = (((a_c4 >> 1) ^ ((a_r0 >> 1) & 3)) << 3) | ((a_c4 & 1) << 2);
    float wa[4], wb[4];
    const float * a_base[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int r = a_r0 + g * 32;
        const int t = first + r;
        wa[g] = coeff_s[r][0];
        wb[g] = coeff_s[r][1];
        a_base[g] = (t < tokens) ? (bank_norm + size_t(t) * 2 * width + a_c4 * 4) : nullptr;
    }

    const int b_r = tid >> 2;  // 0..63
    const int b_c8 = tid & 3;  // 0..3
    const W * const b_base_h = down + ((size_t(s) * rank + b_r) * 2 + 1) * width + b_c8 * 8;
    const int b_col_h = (b_c8 ^ ((b_r >> 1) & 3)) * 8;
    const int bf_r0 = tid >> 3;
    const int bf_r1 = bf_r0 + 32;
    const int bf_c4 = tid & 7;
    const W * const bf_base0 = down + ((size_t(s) * rank + bf_r0) * 2 + 1) * width + bf_c4 * 4;
    const W * const bf_base1 = down + ((size_t(s) * rank + bf_r1) * 2 + 1) * width + bf_c4 * 4;
    const int bf_col0 = (((bf_c4 >> 1) ^ ((bf_r0 >> 1) & 3)) << 3) | ((bf_c4 & 1) << 2);
    const int bf_col1 = (((bf_c4 >> 1) ^ ((bf_r1 >> 1) & 3)) << 3) | ((bf_c4 & 1) << 2);

    auto load_blend_h4 = [&](int g, int k0) -> uint2 {
        if (!a_base[g]) return uint2{0u, 0u};
        const float * p = a_base[g] + k0;
        const float4 av = *reinterpret_cast<const float4 *>(p);
        const float4 bv = *reinterpret_cast<const float4 *>(p + width);
        float x0 = fmaf(wa[g], av.x, wb[g] * bv.x);
        float x1 = fmaf(wa[g], av.y, wb[g] * bv.y);
        float x2 = fmaf(wa[g], av.z, wb[g] * bv.z);
        float x3 = fmaf(wa[g], av.w, wb[g] * bv.w);
#if defined(__HIP_DEVICE_COMPILE__)
        // Prevent v_fma_mixlo_f16 single-rounding fusion so FP16 output is bit-exact with project_messages_wide_wmma.
        asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));
#endif
        return pack_f4_to_h4_lc(float4{x0, x1, x2, x3});
    };

    // Prologue: load k0 = 0 into buf 0
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        *reinterpret_cast<uint2 *>(&As[0][a_r0 + g * 32][a_col]) = load_blend_h4(g, 0);
    }
    if constexpr (std::is_same_v<W, _Float16>) {
        *reinterpret_cast<uint4 *>(&Bs[0][b_r][b_col_h]) = *reinterpret_cast<const uint4 *>(b_base_h);
    } else {
        *reinterpret_cast<uint2 *>(&Bs[0][bf_r0][bf_col0]) = pack_f4_to_h4_lc(*reinterpret_cast<const float4 *>(bf_base0));
        *reinterpret_cast<uint2 *>(&Bs[0][bf_r1][bf_col1]) = pack_f4_to_h4_lc(*reinterpret_cast<const float4 *>(bf_base1));
    }
    lds_sync();

    InklingAccumulator acc[4]{};
    auto compute_kk = [&](int buf, int kk) {
        const auto b_frag = inkling_load_frag_swz32(Bs[buf], wave_m * 16 + a_lane, kk);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const auto a_frag = inkling_load_frag_swz32(As[buf], (wave_n * 4 + nt) * 16 + a_lane, kk);
            acc[nt] = inkling_wmma_mma(a_frag, b_frag, acc[nt]);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    };

    int buf = 0;
    #pragma nounroll
    for (int k0 = 0; k0 + 32 < width; k0 += 32) {
        const int k_next = k0 + 32;
        const int nxt = buf ^ 1;
        uint2 m0{}, m1{}, m2{}, m3{};
        if constexpr (std::is_same_v<W, _Float16>) {
            const uint4 b_nxt = *reinterpret_cast<const uint4 *>(b_base_h + k_next);
            m0 = load_blend_h4(0, k_next);
            m1 = load_blend_h4(1, k_next);
            compute_kk(buf, 0);
            m2 = load_blend_h4(2, k_next);
            m3 = load_blend_h4(3, k_next);
            compute_kk(buf, 16);
            *reinterpret_cast<uint4 *>(&Bs[nxt][b_r][b_col_h]) = b_nxt;
        } else {
            const float4 bf0 = *reinterpret_cast<const float4 *>(bf_base0 + k_next);
            const float4 bf1 = *reinterpret_cast<const float4 *>(bf_base1 + k_next);
            m0 = load_blend_h4(0, k_next);
            m1 = load_blend_h4(1, k_next);
            compute_kk(buf, 0);
            m2 = load_blend_h4(2, k_next);
            m3 = load_blend_h4(3, k_next);
            compute_kk(buf, 16);
            *reinterpret_cast<uint2 *>(&Bs[nxt][bf_r0][bf_col0]) = pack_f4_to_h4_lc(bf0);
            *reinterpret_cast<uint2 *>(&Bs[nxt][bf_r1][bf_col1]) = pack_f4_to_h4_lc(bf1);
        }
        *reinterpret_cast<uint2 *>(&As[nxt][a_r0 +  0][a_col]) = m0;
        *reinterpret_cast<uint2 *>(&As[nxt][a_r0 + 32][a_col]) = m1;
        *reinterpret_cast<uint2 *>(&As[nxt][a_r0 + 64][a_col]) = m2;
        *reinterpret_cast<uint2 *>(&As[nxt][a_r0 + 96][a_col]) = m3;
        lds_sync();
        buf = nxt;
    }
    compute_kk(buf, 0);
    compute_kk(buf, 16);

    const int row = wave_m * 16 + a_lane;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = first + (wave_n * 4 + nt) * 16 + 2 * i + half_wave;
            if (t < tokens) {
                const size_t job = size_t(s) * tokens + t;
                msg_partial[job * rank + row] = msg_scale[job] * acc[nt][i];
            }
        }
    }
}

template<class W, bool SmallB = false>
__global__ __launch_bounds__(block) void project_messages_wide_wmma(int tokens, const float * bank_norm,
        const float * msg_coeff, const float * msg_scale, const W * down, float * msg_partial) {
    constexpr int NRows = SmallB ? 16 : 32;
    constexpr int NTiles = SmallB ? 1 : 2;
    const int s = blockIdx.x;
    const int first = blockIdx.y * NRows;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[NRows][40];
    alignas(16) __shared__ _Float16 Bs[64][40];
    __shared__ float coeff_s[NRows][2];

    if (threadIdx.x < NRows) {
        const int t = first + threadIdx.x;
        if (t < tokens) {
            const size_t job = size_t(s) * tokens + t;
            coeff_s[threadIdx.x][0] = msg_coeff[job * 2 + 0];
            coeff_s[threadIdx.x][1] = msg_coeff[job * 2 + 1];
        } else {
            coeff_s[threadIdx.x][0] = 0.0f;
            coeff_s[threadIdx.x][1] = 0.0f;
        }
    }
    __syncthreads();

    InklingAccumulator acc[NTiles]{};
    for (int k0 = 0; k0 < width; k0 += 32) {
        for (int idx = threadIdx.x; idx < NRows * 8; idx += block) {
            const int r = idx >> 3;
            const int c4 = idx & 7;
            const int t = first + r;
            float4 mv{0.0f, 0.0f, 0.0f, 0.0f};
            if (t < tokens) {
                const float wa = coeff_s[r][0];
                const float wb = coeff_s[r][1];
                const float * bbase = bank_norm + size_t(t) * 2 * width + k0 + c4 * 4;
                const float4 av = *reinterpret_cast<const float4 *>(bbase);
                const float4 bv = *reinterpret_cast<const float4 *>(bbase + width);
                mv = float4{
                    fmaf(wa, av.x, wb * bv.x),
                    fmaf(wa, av.y, wb * bv.y),
                    fmaf(wa, av.z, wb * bv.z),
                    fmaf(wa, av.w, wb * bv.w)
                };
            }
            store_half4(&As[r][c4 * 4], mv);
        }
        for (int idx = threadIdx.x; idx < 64 * 8; idx += block) {
            const int r = idx >> 3;
            const int c4 = idx & 7;
            const W * src = down + ((size_t(s) * rank + r) * 2 + 1) * width + k0 + c4 * 4;
            if constexpr (std::is_same_v<W, _Float16>) {
                *reinterpret_cast<uint2 *>(&Bs[r][c4 * 4]) = *reinterpret_cast<const uint2 *>(src);
            } else {
                store_half4(&Bs[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto b_frag = inkling_load_frag(&Bs[wave_id * 16 + a_lane][kk]);
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                const auto a_frag = inkling_load_frag(&As[nt * 16 + a_lane][kk]);
                acc[nt] = inkling_wmma_mma(a_frag, b_frag, acc[nt]);
            }
        }
        __syncthreads();
    }

    const int row = wave_id * 16 + a_lane;
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = first + nt * 16 + 2 * i + half_wave;
            if (t < tokens) {
                const size_t job = size_t(s) * tokens + t;
                msg_partial[job * rank + row] = msg_scale[job] * acc[nt][i];
            }
        }
    }
}

template<class W>
__global__ __launch_bounds__(block) void project_messages_wide_fp32(int tokens, const float * bank_norm,
        const float * msg_coeff, const float * msg_scale, const W * down, float * msg_partial) {
    #pragma clang fp contract(off)
    constexpr int tile = 8;
    const int s = blockIdx.y;
    const int first = blockIdx.z * tile;
    const int count = min(tile, tokens - first);
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const W * weights = down + ((size_t(s) * rank + row) * 2 + 1) * width;
    float wa[tile]{}, wb[tile]{}, dots[tile]{};
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (t < count) {
            const size_t job = size_t(s) * tokens + first + t;
            wa[t] = msg_coeff[job * 2 + 0];
            wb[t] = msg_coeff[job * 2 + 1];
        }
    }
    for (int i = lane; i < width; i += wave) {
        const float w = float(weights[i]);
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            if (t < count) {
                const float * bbase = bank_norm + size_t(first + t) * 2 * width + i;
                dots[t] = fmaf(w, fmaf(wa[t], bbase[0], wb[t] * bbase[width]), dots[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (t < count) {
            const size_t job = size_t(s) * tokens + first + t;
            const float dot = wave_sum(dots[t]);
            if (!lane) msg_partial[job * rank + row] = msg_scale[job] * dot;
        }
    }
}

template<class W>
__global__ __launch_bounds__(64) void project_inputs_wide_wmma(int tokens, int start, const float * input,
        const float * inv_rms, const float * msg_partial, const W * down, float * projected) {
    const int m0 = blockIdx.x * 16;
    const int s = start + blockIdx.y;
    const int first = blockIdx.z * 32;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[32][40];
    alignas(16) __shared__ _Float16 Bs[16][40];

    InklingAccumulator acc{};
    for (int k0 = 0; k0 < width; k0 += 32) {
        for (int idx = threadIdx.x; idx < 32 * 8; idx += 64) {
            const int r = idx >> 3;
            const int c4 = idx & 7;
            const int t = first + r;
            const float4 iv = t < tokens
                ? *reinterpret_cast<const float4 *>(input + (size_t(s) * tokens + t) * width + k0 + c4 * 4)
                : float4{0.0f, 0.0f, 0.0f, 0.0f};
            store_half4(&As[r][c4 * 4], iv);
        }
        for (int idx = threadIdx.x; idx < 16 * 8; idx += 64) {
            const int r = idx >> 3;
            const int c4 = idx & 7;
            const W * src = down + (size_t(s) * rank + m0 + r) * 2 * width + k0 + c4 * 4;
            if constexpr (std::is_same_v<W, _Float16>) {
                *reinterpret_cast<uint2 *>(&Bs[r][c4 * 4]) = *reinterpret_cast<const uint2 *>(src);
            } else {
                store_half4(&Bs[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a_frag = inkling_load_frag(&As[wave_id * 16 + a_lane][kk]);
            const auto b_frag = inkling_load_frag(&Bs[a_lane][kk]);
            acc = inkling_wmma_mma(a_frag, b_frag, acc);
        }
        __syncthreads();
    }

    const int row = m0 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = first + wave_id * 16 + 2 * i + half_wave;
        if (t < tokens) {
            const size_t job = size_t(s) * tokens + t;
            projected[job * rank + row] = fmaf(inv_rms[job], acc[i], msg_partial[job * rank + row]);
        }
    }
}

template<class W, int N_TILE>
__global__ __launch_bounds__(128) void project_inputs_wide_wmma_m64(int tokens, int start, const float * input,
        const float * inv_rms, const float * msg_partial, const W * down, float * projected) {
    constexpr int NT = N_TILE / 16;
    const int s = start + blockIdx.y;
    const int first = blockIdx.z * N_TILE;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[N_TILE][40];
    alignas(16) __shared__ _Float16 Bs[64][40];

    InklingAccumulator acc[NT]{};
    for (int k0 = 0; k0 < width; k0 += 32) {
        for (int idx = threadIdx.x; idx < N_TILE * 8; idx += 128) {
            const int r = idx >> 3;
            const int c4 = idx & 7;
            const int t = first + r;
            const float4 iv = t < tokens
                ? *reinterpret_cast<const float4 *>(input + (size_t(s) * tokens + t) * width + k0 + c4 * 4)
                : float4{0.0f, 0.0f, 0.0f, 0.0f};
            store_half4(&As[r][c4 * 4], iv);
        }
        if constexpr (std::is_same_v<W, _Float16>) {
            for (int idx = threadIdx.x; idx < 64 * 4; idx += 128) {
                const int r = idx >> 2;
                const int c8 = idx & 3;
                const W * src = down + (size_t(s) * rank + r) * 2 * width + k0 + c8 * 8;
                *reinterpret_cast<uint4 *>(&Bs[r][c8 * 8]) = *reinterpret_cast<const uint4 *>(src);
            }
        } else {
            for (int idx = threadIdx.x; idx < 64 * 8; idx += 128) {
                const int r = idx >> 3;
                const int c4 = idx & 7;
                const W * src = down + (size_t(s) * rank + r) * 2 * width + k0 + c4 * 4;
                store_half4(&Bs[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
            }
        }
        lds_sync();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto b_frag = inkling_load_frag(&Bs[wave_id * 16 + a_lane][kk]);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const auto a_frag = inkling_load_frag(&As[nt * 16 + a_lane][kk]);
                acc[nt] = inkling_wmma_mma(a_frag, b_frag, acc[nt]);
            }
        }
        lds_sync();
    }

    const int row = wave_id * 16 + a_lane;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = first + nt * 16 + 2 * i + half_wave;
            if (t < tokens) {
                const size_t job = size_t(s) * tokens + t;
                projected[job * rank + row] = fmaf(inv_rms[job], acc[nt][i], msg_partial[job * rank + row]);
            }
        }
    }
}

template<class W, bool SharedIn = false, bool InputF16 = false>
__global__ __launch_bounds__(256) void project_inputs_wide_wmma_m64_n64(int tokens, int start,
        const float * __restrict__ input, const float * __restrict__ inv_rms,
        const float * __restrict__ msg_partial, const W * __restrict__ down,
        float * __restrict__ projected) {
    const int s = start + (SharedIn ? blockIdx.x : blockIdx.y);
    const int first = blockIdx.z * 64;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[2][64][32];
    alignas(16) __shared__ _Float16 Bs[2][64][32];

    const size_t in_s_off = SharedIn ? size_t(0) : size_t(s) * tokens;

    const int a_c4 = threadIdx.x & 7;
    const int a_r0 = threadIdx.x >> 3;
    const int a_r1 = a_r0 + 32;
    const int t0 = first + a_r0;
    const int t1 = first + a_r1;
    const float * const a_base0 = (!InputF16 && t0 < tokens)
        ? (input + (in_s_off + t0) * width + a_c4 * 4) : nullptr;
    const float * const a_base1 = (!InputF16 && t1 < tokens)
        ? (input + (in_s_off + t1) * width + a_c4 * 4) : nullptr;
    const int a_col_off0 = (((a_c4 >> 1) ^ ((a_r0 >> 1) & 3)) << 3) | ((a_c4 & 1) << 2);
    const int a_col_off1 = (((a_c4 >> 1) ^ ((a_r1 >> 1) & 3)) << 3) | ((a_c4 & 1) << 2);

    const int ah_r = threadIdx.x >> 2;
    const int ah_c8 = threadIdx.x & 3;
    const int th = first + ah_r;
    const _Float16 * const a_base_h = (InputF16 && th < tokens)
        ? (reinterpret_cast<const _Float16 *>(input) + (in_s_off + th) * width + ah_c8 * 8) : nullptr;
    const int a_col_off_h = (ah_c8 ^ ((ah_r >> 1) & 3)) * 8;

    const int b_r = threadIdx.x >> 2;
    const int b_c8 = threadIdx.x & 3;
    const W * const b_base_h = down + (size_t(s) * rank + b_r) * 2 * width + b_c8 * 8;
    const int b_col_off_h = (b_c8 ^ ((b_r >> 1) & 3)) * 8;

    const int bf_r0 = threadIdx.x >> 3;
    const int bf_r1 = bf_r0 + 32;
    const int bf_c4 = threadIdx.x & 7;
    const W * const bf_base0 = down + (size_t(s) * rank + bf_r0) * 2 * width + bf_c4 * 4;
    const W * const bf_base1 = down + (size_t(s) * rank + bf_r1) * 2 * width + bf_c4 * 4;
    const int bf_col_off0 = (((bf_c4 >> 1) ^ ((bf_r0 >> 1) & 3)) << 3) | ((bf_c4 & 1) << 2);
    const int bf_col_off1 = (((bf_c4 >> 1) ^ ((bf_r1 >> 1) & 3)) << 3) | ((bf_c4 & 1) << 2);

    auto load_a_step = [&](int k0, float4 & a0, float4 & a1, uint4 & ah) {
        if constexpr (InputF16) {
            ah = a_base_h ? *reinterpret_cast<const uint4 *>(a_base_h + k0) : uint4{0u, 0u, 0u, 0u};
        } else {
            a0 = a_base0 ? *reinterpret_cast<const float4 *>(a_base0 + k0) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            a1 = a_base1 ? *reinterpret_cast<const float4 *>(a_base1 + k0) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    };
    auto store_a_step = [&](int buf, const float4 & a0, const float4 & a1, const uint4 & ah) {
        if constexpr (InputF16) {
            *reinterpret_cast<uint4 *>(&As[buf][ah_r][a_col_off_h]) = ah;
        } else {
            *reinterpret_cast<uint2 *>(&As[buf][a_r0][a_col_off0]) = pack_f4_to_h4_lc(a0);
            *reinterpret_cast<uint2 *>(&As[buf][a_r1][a_col_off1]) = pack_f4_to_h4_lc(a1);
        }
    };

    float4 a_cur0{}, a_cur1{};
    uint4 a_curh{};
    load_a_step(0, a_cur0, a_cur1, a_curh);
    store_a_step(0, a_cur0, a_cur1, a_curh);
    if constexpr (std::is_same_v<W, _Float16>) {
        const uint4 b0 = *reinterpret_cast<const uint4 *>(b_base_h);
        *reinterpret_cast<uint4 *>(&Bs[0][b_r][b_col_off_h]) = b0;
    } else {
        const float4 bf0 = *reinterpret_cast<const float4 *>(bf_base0);
        const float4 bf1 = *reinterpret_cast<const float4 *>(bf_base1);
        *reinterpret_cast<uint2 *>(&Bs[0][bf_r0][bf_col_off0]) = pack_f4_to_h4_lc(bf0);
        *reinterpret_cast<uint2 *>(&Bs[0][bf_r1][bf_col_off1]) = pack_f4_to_h4_lc(bf1);
    }
    lds_sync();

    InklingAccumulator acc[2]{};
    auto compute_k32 = [&](int buf) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto b_frag = inkling_load_frag_swz32(Bs[buf], wave_m * 16 + a_lane, kk);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const auto a_frag = inkling_load_frag_swz32(As[buf], (wave_n * 2 + nt) * 16 + a_lane, kk);
                acc[nt] = inkling_wmma_mma(a_frag, b_frag, acc[nt]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    };

    int buf = 0;
    #pragma nounroll
    for (int k0 = 0; k0 + 32 < width; k0 += 32) {
        const int k_next = k0 + 32;
        const int nxt = buf ^ 1;
        float4 a_nxt0{}, a_nxt1{};
        uint4 a_nxth{};
        load_a_step(k_next, a_nxt0, a_nxt1, a_nxth);
        if constexpr (std::is_same_v<W, _Float16>) {
            const uint4 b_nxt = *reinterpret_cast<const uint4 *>(b_base_h + k_next);
            compute_k32(buf);
            store_a_step(nxt, a_nxt0, a_nxt1, a_nxth);
            *reinterpret_cast<uint4 *>(&Bs[nxt][b_r][b_col_off_h]) = b_nxt;
        } else {
            const float4 bf_nxt0 = *reinterpret_cast<const float4 *>(bf_base0 + k_next);
            const float4 bf_nxt1 = *reinterpret_cast<const float4 *>(bf_base1 + k_next);
            compute_k32(buf);
            store_a_step(nxt, a_nxt0, a_nxt1, a_nxth);
            *reinterpret_cast<uint2 *>(&Bs[nxt][bf_r0][bf_col_off0]) = pack_f4_to_h4_lc(bf_nxt0);
            *reinterpret_cast<uint2 *>(&Bs[nxt][bf_r1][bf_col_off1]) = pack_f4_to_h4_lc(bf_nxt1);
        }
        lds_sync();
        buf = nxt;
    }
    compute_k32(buf);

    const int row = wave_m * 16 + a_lane;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = first + (wave_n * 2 + nt) * 16 + 2 * i + half_wave;
            if (t < tokens) {
                const size_t job = size_t(s) * tokens + t;
                projected[job * rank + row] = fmaf(inv_rms[job], acc[nt][i], msg_partial[job * rank + row]);
            }
        }
    }
}

template<class W, bool InputF16 = false>
__global__ __launch_bounds__(128) void project_inputs_wide_wmma_m32_n32(int tokens, int start,
        const float * __restrict__ input, const float * __restrict__ inv_rms,
        const float * __restrict__ msg_partial, const W * __restrict__ down,
        float * __restrict__ projected) {
    const int m0 = blockIdx.x * 32;
    const int s = start + blockIdx.y;
    const int first = blockIdx.z * 32;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[2][32][32];
    alignas(16) __shared__ _Float16 Bs[2][32][32];

    const int a_c4 = threadIdx.x & 7;
    const int a_r0 = threadIdx.x >> 3;
    const int a_r1 = a_r0 + 16;
    const int t0 = first + a_r0;
    const int t1 = first + a_r1;
    const float * const a_base0 = (!InputF16 && t0 < tokens)
        ? (input + (size_t(s) * tokens + t0) * width + a_c4 * 4) : nullptr;
    const float * const a_base1 = (!InputF16 && t1 < tokens)
        ? (input + (size_t(s) * tokens + t1) * width + a_c4 * 4) : nullptr;
    const int a_col_off0 = (((a_c4 >> 1) ^ ((a_r0 >> 1) & 3)) << 3) | ((a_c4 & 1) << 2);
    const int a_col_off1 = (((a_c4 >> 1) ^ ((a_r1 >> 1) & 3)) << 3) | ((a_c4 & 1) << 2);

    const int ah_r = threadIdx.x >> 2;
    const int ah_c8 = threadIdx.x & 3;
    const int th = first + ah_r;
    const _Float16 * const a_base_h = (InputF16 && th < tokens)
        ? (reinterpret_cast<const _Float16 *>(input) + (size_t(s) * tokens + th) * width + ah_c8 * 8) : nullptr;
    const int a_col_off_h = (ah_c8 ^ ((ah_r >> 1) & 3)) * 8;

    const int b_r = threadIdx.x >> 2;
    const int b_c8 = threadIdx.x & 3;
    const W * const b_base_h = down + (size_t(s) * rank + m0 + b_r) * 2 * width + b_c8 * 8;
    const int b_col_off_h = (b_c8 ^ ((b_r >> 1) & 3)) * 8;

    const int bf_r0 = threadIdx.x >> 3;
    const int bf_r1 = bf_r0 + 16;
    const int bf_c4 = threadIdx.x & 7;
    const W * const bf_base0 = down + (size_t(s) * rank + m0 + bf_r0) * 2 * width + bf_c4 * 4;
    const W * const bf_base1 = down + (size_t(s) * rank + m0 + bf_r1) * 2 * width + bf_c4 * 4;
    const int bf_col_off0 = (((bf_c4 >> 1) ^ ((bf_r0 >> 1) & 3)) << 3) | ((bf_c4 & 1) << 2);
    const int bf_col_off1 = (((bf_c4 >> 1) ^ ((bf_r1 >> 1) & 3)) << 3) | ((bf_c4 & 1) << 2);

    auto load_a_step = [&](int k0, float4 & a0, float4 & a1, uint4 & ah) {
        if constexpr (InputF16) {
            ah = a_base_h ? *reinterpret_cast<const uint4 *>(a_base_h + k0) : uint4{0u, 0u, 0u, 0u};
        } else {
            a0 = a_base0 ? *reinterpret_cast<const float4 *>(a_base0 + k0) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            a1 = a_base1 ? *reinterpret_cast<const float4 *>(a_base1 + k0) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    };
    auto store_a_step = [&](int buf, const float4 & a0, const float4 & a1, const uint4 & ah) {
        if constexpr (InputF16) {
            *reinterpret_cast<uint4 *>(&As[buf][ah_r][a_col_off_h]) = ah;
        } else {
            *reinterpret_cast<uint2 *>(&As[buf][a_r0][a_col_off0]) = pack_f4_to_h4_lc(a0);
            *reinterpret_cast<uint2 *>(&As[buf][a_r1][a_col_off1]) = pack_f4_to_h4_lc(a1);
        }
    };

    {
        float4 a0{}, a1{};
        uint4 ah{};
        load_a_step(0, a0, a1, ah);
        store_a_step(0, a0, a1, ah);
        if constexpr (std::is_same_v<W, _Float16>) {
            const uint4 b0 = *reinterpret_cast<const uint4 *>(b_base_h);
            *reinterpret_cast<uint4 *>(&Bs[0][b_r][b_col_off_h]) = b0;
        } else {
            const float4 bf0 = *reinterpret_cast<const float4 *>(bf_base0);
            const float4 bf1 = *reinterpret_cast<const float4 *>(bf_base1);
            *reinterpret_cast<uint2 *>(&Bs[0][bf_r0][bf_col_off0]) = pack_f4_to_h4_lc(bf0);
            *reinterpret_cast<uint2 *>(&Bs[0][bf_r1][bf_col_off1]) = pack_f4_to_h4_lc(bf1);
        }
    }
    lds_sync();

    InklingAccumulator acc{};
    auto compute_k32 = [&](int buf) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto b_frag = inkling_load_frag_swz32(Bs[buf], wave_m * 16 + a_lane, kk);
            const auto a_frag = inkling_load_frag_swz32(As[buf], wave_n * 16 + a_lane, kk);
            acc = inkling_wmma_mma(a_frag, b_frag, acc);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    };

    int buf = 0;
    #pragma nounroll
    for (int k0 = 0; k0 + 32 < width; k0 += 32) {
        const int k_next = k0 + 32;
        const int nxt = buf ^ 1;
        float4 a_nxt0{}, a_nxt1{};
        uint4 a_nxth{};
        load_a_step(k_next, a_nxt0, a_nxt1, a_nxth);
        if constexpr (std::is_same_v<W, _Float16>) {
            const uint4 b_nxt = *reinterpret_cast<const uint4 *>(b_base_h + k_next);
            compute_k32(buf);
            store_a_step(nxt, a_nxt0, a_nxt1, a_nxth);
            *reinterpret_cast<uint4 *>(&Bs[nxt][b_r][b_col_off_h]) = b_nxt;
        } else {
            const float4 bf_nxt0 = *reinterpret_cast<const float4 *>(bf_base0 + k_next);
            const float4 bf_nxt1 = *reinterpret_cast<const float4 *>(bf_base1 + k_next);
            compute_k32(buf);
            store_a_step(nxt, a_nxt0, a_nxt1, a_nxth);
            *reinterpret_cast<uint2 *>(&Bs[nxt][bf_r0][bf_col_off0]) = pack_f4_to_h4_lc(bf_nxt0);
            *reinterpret_cast<uint2 *>(&Bs[nxt][bf_r1][bf_col_off1]) = pack_f4_to_h4_lc(bf_nxt1);
        }
        lds_sync();
        buf = nxt;
    }
    compute_k32(buf);

    const int row = m0 + wave_m * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = first + wave_n * 16 + 2 * i + half_wave;
        if (t < tokens) {
            const size_t job = size_t(s) * tokens + t;
            projected[job * rank + row] = fmaf(inv_rms[job], acc[i], msg_partial[job * rank + row]);
        }
    }
}

__device__ __forceinline__ InklingHalfFragment load_frag_swz64(
        const _Float16 (*buf)[64], int row, int kk) {
    const int c8 = kk >> 3;
    const int swz = row & 7;
    const uint4 lo = *reinterpret_cast<const uint4 *>(&buf[row][(c8 ^ swz) * 8]);
    const uint4 hi = *reinterpret_cast<const uint4 *>(&buf[row][((c8 + 1) ^ swz) * 8]);
    InklingHalfFragment frag;
    __builtin_memcpy(&frag, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&frag) + 16, &hi, 16);
    return frag;
}

template<class W, bool MergedF16 = false, bool TileSqOut = false, bool SharedIn = false, bool InputF16 = false>
__global__ __launch_bounds__(128) void merge_wide_wmma_n64(int tokens, int start, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * projected,
        const W * gain, const W * forget, float * merged, float * tile_sq = nullptr) {
    const int m0 = blockIdx.x * 64;
    const int s = start + blockIdx.y;
    const int first = blockIdx.z * 64;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ union {
        struct {
            alignas(16) _Float16 Zs[64][64];
            alignas(16) _Float16 Ws[64][64];
        } wmma; // 16,384 B -> 0 bank conflicts!
        struct {
            alignas(16) float G_t[32][68];
            alignas(16) float F_t[32][68];
        } epi; // 17,408 B -> 6 blocks/WGP (same as before), 2 flushes (4 barriers instead of 8!)
    } smem;
    __shared__ float coeff_s[64][2];

    if (threadIdx.x < 64) {
        const int t = first + threadIdx.x;
        if (t < tokens) {
            const size_t job = size_t(s) * tokens + t;
            coeff_s[threadIdx.x][0] = msg_coeff[job * 2 + 0];
            coeff_s[threadIdx.x][1] = msg_coeff[job * 2 + 1];
        } else {
            coeff_s[threadIdx.x][0] = 0.0f;
            coeff_s[threadIdx.x][1] = 0.0f;
        }
    }
    for (int idx = threadIdx.x; idx < 64 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c4 = idx & 15;
        const int t = first + r;
        const float4 zv = t < tokens
            ? *reinterpret_cast<const float4 *>(projected + (size_t(s) * tokens + t) * rank + c4 * 4)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        const int col = (((c4 >> 1) ^ (r & 7)) << 3) | ((c4 & 1) << 2);
        store_half4(&smem.wmma.Zs[r][col], zv);
    }
    auto load_w = [&](const W * src_base) {
        if constexpr (std::is_same_v<W, _Float16>) {
            for (int idx = threadIdx.x; idx < 64 * 8; idx += 128) {
                const int r = idx >> 3;
                const int c8 = idx & 7;
                const W * src = src_base + (size_t(s) * width + m0 + r) * rank + c8 * 8;
                *reinterpret_cast<uint4 *>(&smem.wmma.Ws[r][(c8 ^ (r & 7)) * 8]) = *reinterpret_cast<const uint4 *>(src);
            }
        } else {
            for (int idx = threadIdx.x; idx < 64 * 16; idx += 128) {
                const int r = idx >> 4;
                const int c4 = idx & 15;
                const W * src = src_base + (size_t(s) * width + m0 + r) * rank + c4 * 4;
                const int col = (((c4 >> 1) ^ (r & 7)) << 3) | ((c4 & 1) << 2);
                store_half4(&smem.wmma.Ws[r][col], *reinterpret_cast<const float4 *>(src));
            }
        }
    };
    load_w(gain);
    lds_sync();

    InklingAccumulator g[4]{};
    const int r_local = wave_id * 16 + a_lane;
    #pragma unroll
    for (int kk = 0; kk < rank; kk += 16) {
        const auto bg = load_frag_swz64(smem.wmma.Ws, r_local, kk);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            g[nt] = inkling_wmma_mma(load_frag_swz64(smem.wmma.Zs, nt * 16 + a_lane, kk), bg, g[nt]);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    lds_sync();
    load_w(forget);
    lds_sync();

    InklingAccumulator f[4]{};
    #pragma unroll
    for (int kk = 0; kk < rank; kk += 16) {
        const auto bf = load_frag_swz64(smem.wmma.Ws, r_local, kk);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            f[nt] = inkling_wmma_mma(load_frag_swz64(smem.wmma.Zs, nt * 16 + a_lane, kk), bf, f[nt]);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    }

    const int c4 = threadIdx.x & 15;
    const int tok_g = threadIdx.x >> 4;
    const int row4 = (m0 >> 2) + c4;
    auto flush_half = [&](int tl_off,
            const InklingAccumulator & g0, const InklingAccumulator & f0,
            const InklingAccumulator & g1, const InklingAccumulator & f1) {
        lds_sync();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t0 = 2 * i + half_wave;
            smem.epi.G_t[t0][r_local] = g0[i];
            smem.epi.F_t[t0][r_local] = f0[i];
            smem.epi.G_t[16 + t0][r_local] = g1[i];
            smem.epi.F_t[16 + t0][r_local] = f1[i];
        }
        lds_sync();
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int tl_local = tok_g + rep * 8;
            const int tl = tl_off + tl_local;
            const int t = first + tl;
            if (t < tokens) {
                const size_t job = size_t(s) * tokens + t;
                const size_t in_job = SharedIn ? size_t(t) : job;
                float4 xv, b0, b1;
                if constexpr (InputF16) {
                    const _Float16 * in16 = reinterpret_cast<const _Float16 *>(input);
                    const _Float16 * bn16 = reinterpret_cast<const _Float16 *>(bank_norm);
                    xv = unpack_h4_to_f4_lc(reinterpret_cast<const uint2 *>(in16 + in_job * width)[row4]);
                    b0 = unpack_h4_to_f4_lc(reinterpret_cast<const uint2 *>(bn16 + size_t(t) * 2 * width)[row4]);
                    b1 = unpack_h4_to_f4_lc(reinterpret_cast<const uint2 *>(bn16 + (size_t(t) * 2 + 1) * width)[row4]);
                } else {
                    xv = reinterpret_cast<const float4 *>(input + in_job * width)[row4];
                    b0 = reinterpret_cast<const float4 *>(bank_norm + size_t(t) * 2 * width)[row4];
                    b1 = reinterpret_cast<const float4 *>(bank_norm + (size_t(t) * 2 + 1) * width)[row4];
                }
                const float4 gv = *reinterpret_cast<const float4 *>(&smem.epi.G_t[tl_local][c4 * 4]);
                const float4 fv = *reinterpret_cast<const float4 *>(&smem.epi.F_t[tl_local][c4 * 4]);
                const float c0 = coeff_s[tl][0];
                const float c1 = coeff_s[tl][1];
                const float4 out_v{
                    fmaf(fast_tanh_lc(gv.x), fmaf(c0, b0.x, c1 * b1.x), fmaf(-fast_tanh_lc(fv.x), xv.x, xv.x)),
                    fmaf(fast_tanh_lc(gv.y), fmaf(c0, b0.y, c1 * b1.y), fmaf(-fast_tanh_lc(fv.y), xv.y, xv.y)),
                    fmaf(fast_tanh_lc(gv.z), fmaf(c0, b0.z, c1 * b1.z), fmaf(-fast_tanh_lc(fv.z), xv.z, xv.z)),
                    fmaf(fast_tanh_lc(gv.w), fmaf(c0, b0.w, c1 * b1.w), fmaf(-fast_tanh_lc(fv.w), xv.w, xv.w))
                };
                if constexpr (MergedF16) {
                    reinterpret_cast<uint2 *>(reinterpret_cast<_Float16 *>(merged) + job * width)[row4] = pack_f4_to_h4_lc(out_v);
                } else {
                    reinterpret_cast<float4 *>(merged + job * width)[row4] = out_v;
                }
                if constexpr (TileSqOut) {
                    float sq16 = dot_f4(out_v, out_v);
                    sq16 += __shfl_xor(sq16, 1, 32);
                    sq16 += __shfl_xor(sq16, 2, 32);
                    sq16 += __shfl_xor(sq16, 4, 32);
                    sq16 += __shfl_xor(sq16, 8, 32);
                    if (c4 == 0) {
                        tile_sq[job * (width / 64) + blockIdx.x] = sq16;
                    }
                }
            }
        }
    };
    flush_half(0, g[0], f[0], g[1], f[1]);
    flush_half(32, g[2], f[2], g[3], f[3]);
}

// 3-channel shared-input FP16 merge (stage=0, SharedIn=true): reads input_f16 and bank_norm_f16 ONCE for Q, K, V!
__global__ __launch_bounds__(128) void merge_wide_3ch_f16(int tokens,
        const _Float16 * __restrict__ input_f16, const _Float16 * __restrict__ bank_f16,
        const float * __restrict__ msg_coeff, const float * __restrict__ projected,
        const _Float16 * __restrict__ gain, const _Float16 * __restrict__ forget,
        _Float16 * __restrict__ merged, float * __restrict__ tile_sq) {
    const int m0 = blockIdx.x * 64;
    const int first32 = blockIdx.y * 32;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    struct Half2P { _Float16 g, f; };
    alignas(16) __shared__ union {
        struct {
            alignas(16) _Float16 Zs[32][64];
            alignas(16) _Float16 Ws[64][64];
        } wmma; // 12,288 B -> 9 blocks/WGP (+12.5% occ vs 8!) & 0 bank conflicts!
        Half2P GF[3][16][68]; // 13,056 B
    } smem;
    __shared__ float coeff_s[3][32][2];

    if (threadIdx.x < 96) {
        const int s = threadIdx.x >> 5;
        const int tl = threadIdx.x & 31;
        const int t = first32 + tl;
        if (t < tokens) {
            const size_t j = size_t(s) * tokens + t;
            coeff_s[s][tl][0] = msg_coeff[j * 2 + 0];
            coeff_s[s][tl][1] = msg_coeff[j * 2 + 1];
        } else {
            coeff_s[s][tl][0] = 0.0f;
            coeff_s[s][tl][1] = 0.0f;
        }
    }

    const int r_local = wave_id * 16 + a_lane;
    InklingAccumulator g[3][2]{}, f[3][2]{};
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        for (int idx = threadIdx.x; idx < 32 * 16; idx += 128) {
            const int r = idx >> 4;
            const int c4 = idx & 15;
            const int t = first32 + r;
            const float4 zv = (t < tokens)
                ? *reinterpret_cast<const float4 *>(projected + (size_t(s) * tokens + t) * rank + c4 * 4)
                : float4{0.0f, 0.0f, 0.0f, 0.0f};
            const int col = (((c4 >> 1) ^ (r & 7)) << 3) | ((c4 & 1) << 2);
            *reinterpret_cast<uint2 *>(&smem.wmma.Zs[r][col]) = pack_f4_to_h4_lc(zv);
        }
        for (int idx = threadIdx.x; idx < 64 * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int col = (c8 ^ (r & 7)) * 8;
            *reinterpret_cast<uint4 *>(&smem.wmma.Ws[r][col]) =
                *reinterpret_cast<const uint4 *>(gain + (size_t(s) * width + m0 + r) * rank + c8 * 8);
        }
        lds_sync();
        #pragma unroll
        for (int kk = 0; kk < rank; kk += 16) {
            const auto bg = load_frag_swz64(smem.wmma.Ws, r_local, kk);
            g[s][0] = inkling_wmma_mma(load_frag_swz64(smem.wmma.Zs, a_lane, kk), bg, g[s][0]);
            g[s][1] = inkling_wmma_mma(load_frag_swz64(smem.wmma.Zs, 16 + a_lane, kk), bg, g[s][1]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        lds_sync();
        for (int idx = threadIdx.x; idx < 64 * 8; idx += 128) {
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int col = (c8 ^ (r & 7)) * 8;
            *reinterpret_cast<uint4 *>(&smem.wmma.Ws[r][col]) =
                *reinterpret_cast<const uint4 *>(forget + (size_t(s) * width + m0 + r) * rank + c8 * 8);
        }
        lds_sync();
        #pragma unroll
        for (int kk = 0; kk < rank; kk += 16) {
            const auto bf = load_frag_swz64(smem.wmma.Ws, r_local, kk);
            f[s][0] = inkling_wmma_mma(load_frag_swz64(smem.wmma.Zs, a_lane, kk), bf, f[s][0]);
            f[s][1] = inkling_wmma_mma(load_frag_swz64(smem.wmma.Zs, 16 + a_lane, kk), bf, f[s][1]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        lds_sync();
    }

    const int c4 = threadIdx.x & 15;
    const int tok_g = threadIdx.x >> 4;
    const int row4 = (m0 >> 2) + c4;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (h > 0) lds_sync();
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t0 = 2 * i + half_wave;
                smem.GF[s][t0][r_local] = Half2P{
                    static_cast<_Float16>(fast_tanh_lc(g[s][h][i])),
                    static_cast<_Float16>(fast_tanh_lc(f[s][h][i]))
                };
            }
        }
        lds_sync();
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int tll = tok_g + rep * 8;
            const int tl = h * 16 + tll;
            const int t = first32 + tl;
            if (t < tokens) {
                const float4 xv = unpack_h4_to_f4_lc(reinterpret_cast<const uint2 *>(input_f16 + size_t(t) * width)[row4]);
                const float4 b0 = unpack_h4_to_f4_lc(reinterpret_cast<const uint2 *>(bank_f16 + size_t(t) * 2 * width)[row4]);
                const float4 b1 = unpack_h4_to_f4_lc(reinterpret_cast<const uint2 *>(bank_f16 + (size_t(t) * 2 + 1) * width)[row4]);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const float c0 = coeff_s[s][tl][0];
                    const float c1 = coeff_s[s][tl][1];
                    const Half2P * gp = &smem.GF[s][tll][c4 * 4];
                    const float4 ov{
                        fmaf(float(gp[0].g), fmaf(c0, b0.x, c1 * b1.x), fmaf(-float(gp[0].f), xv.x, xv.x)),
                        fmaf(float(gp[1].g), fmaf(c0, b0.y, c1 * b1.y), fmaf(-float(gp[1].f), xv.y, xv.y)),
                        fmaf(float(gp[2].g), fmaf(c0, b0.z, c1 * b1.z), fmaf(-float(gp[2].f), xv.z, xv.z)),
                        fmaf(float(gp[3].g), fmaf(c0, b0.w, c1 * b1.w), fmaf(-float(gp[3].f), xv.w, xv.w))
                    };
                    const size_t job = size_t(s) * tokens + t;
                    reinterpret_cast<uint2 *>(merged + job * width)[row4] = pack_f4_to_h4_lc(ov);
                    float sq16 = dot_f4(ov, ov);
                    sq16 += __shfl_xor(sq16, 1, 32);
                    sq16 += __shfl_xor(sq16, 2, 32);
                    sq16 += __shfl_xor(sq16, 4, 32);
                    sq16 += __shfl_xor(sq16, 8, 32);
                    if (c4 == 0) tile_sq[job * (width / 64) + blockIdx.x] = sq16;
                }
            }
        }
    }
}

template<class W>
__global__ __launch_bounds__(block) void merge_wide_wmma(int tokens, int start, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * projected,
        const W * gain, const W * forget, float * merged) {
    const int m0 = blockIdx.x * 64;
    const int s = start + blockIdx.y;
    const int first = blockIdx.z * 32;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 Zs[32][72];
    alignas(16) __shared__ _Float16 Ws[64][72];
    __shared__ float coeff_s[32][2];

    if (threadIdx.x < 32) {
        const int t = first + threadIdx.x;
        if (t < tokens) {
            const size_t job = size_t(s) * tokens + t;
            coeff_s[threadIdx.x][0] = msg_coeff[job * 2 + 0];
            coeff_s[threadIdx.x][1] = msg_coeff[job * 2 + 1];
        } else {
            coeff_s[threadIdx.x][0] = 0.0f;
            coeff_s[threadIdx.x][1] = 0.0f;
        }
    }
    for (int idx = threadIdx.x; idx < 32 * 16; idx += block) {
        const int r = idx >> 4;
        const int c4 = idx & 15;
        const int t = first + r;
        const float4 zv = t < tokens
            ? *reinterpret_cast<const float4 *>(projected + (size_t(s) * tokens + t) * rank + c4 * 4)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        store_half4(&Zs[r][c4 * 4], zv);
    }
    for (int idx = threadIdx.x; idx < 64 * 16; idx += block) {
        const int r = idx >> 4;
        const int c4 = idx & 15;
        const W * src = gain + (size_t(s) * width + m0 + r) * rank + c4 * 4;
        if constexpr (std::is_same_v<W, _Float16>) {
            *reinterpret_cast<uint2 *>(&Ws[r][c4 * 4]) = *reinterpret_cast<const uint2 *>(src);
        } else {
            store_half4(&Ws[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
        }
    }
    __syncthreads();

    InklingAccumulator g[2]{};
    #pragma unroll
    for (int kk = 0; kk < rank; kk += 16) {
        const auto b_frag = inkling_load_frag(&Ws[wave_id * 16 + a_lane][kk]);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            g[nt] = inkling_wmma_mma(inkling_load_frag(&Zs[nt * 16 + a_lane][kk]), b_frag, g[nt]);
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < 64 * 16; idx += block) {
        const int r = idx >> 4;
        const int c4 = idx & 15;
        const W * src = forget + (size_t(s) * width + m0 + r) * rank + c4 * 4;
        if constexpr (std::is_same_v<W, _Float16>) {
            *reinterpret_cast<uint2 *>(&Ws[r][c4 * 4]) = *reinterpret_cast<const uint2 *>(src);
        } else {
            store_half4(&Ws[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
        }
    }
    __syncthreads();

    InklingAccumulator f[2]{};
    #pragma unroll
    for (int kk = 0; kk < rank; kk += 16) {
        const auto b_frag = inkling_load_frag(&Ws[wave_id * 16 + a_lane][kk]);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            f[nt] = inkling_wmma_mma(inkling_load_frag(&Zs[nt * 16 + a_lane][kk]), b_frag, f[nt]);
        }
    }

    const int row = m0 + wave_id * 16 + a_lane;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tl = nt * 16 + 2 * i + half_wave;
            const int t = first + tl;
            if (t < tokens) {
                const size_t job = size_t(s) * tokens + t;
                const float x = input[job * width + row];
                const float * bbase = bank_norm + size_t(t) * 2 * width + row;
                const float m = fmaf(coeff_s[tl][0], bbase[0], coeff_s[tl][1] * bbase[width]);
                merged[job * width + row] = fmaf(tanhf(g[nt][i]), m, fmaf(-tanhf(f[nt][i]), x, x));
            }
        }
    }
}

template<class W>
__global__ __launch_bounds__(block) void merge_wide_fp32(int tokens, int stream_start, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * projected,
        const W * gain, const W * forget, float * merged) {
    constexpr int tile = 64;
    const int stream_id = stream_start + blockIdx.y;
    const int first = blockIdx.z * tile;
    const int limit = tokens < first + tile ? tokens : first + tile;
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const size_t base = (size_t(stream_id) * width + row) * rank + lane;
    const float g0 = float(gain[base]), g1 = float(gain[base + wave]);
    const float f0 = float(forget[base]), f1 = float(forget[base + wave]);
    for (int t = first; t < limit; ++t) {
        const size_t job = size_t(stream_id) * tokens + t;
        const float * z = projected + job * rank;
        const float g = wave_sum(fmaf(g1, z[lane + wave], g0 * z[lane]));
        const float f = wave_sum(fmaf(f1, z[lane + wave], f0 * z[lane]));
        if (!lane) {
            const size_t i = job * width + row;
            const float x = input[i];
            const float * bbase = bank_norm + size_t(t) * 2 * width + row;
            const float m = fmaf(msg_coeff[job * 2 + 0], bbase[0], msg_coeff[job * 2 + 1] * bbase[width]);
            merged[i] = x - tanhf(f) * x + tanhf(g) * m;
        }
    }
}

__global__ __launch_bounds__(256) void make_msg_coeff_decode_f16(
        const float * __restrict__ bank_norm, const float * __restrict__ query,
        float * __restrict__ msg_coeff, float * __restrict__ msg_scale, _Float16 * __restrict__ msg_f16) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = threadIdx.x;
    const int s = blockIdx.x;
    const auto * a4 = reinterpret_cast<const float4 *>(bank_norm);
    const auto * b4 = a4 + width / 4;
    const auto * q4 = reinterpret_cast<const float4 *>(query + size_t(s) * width);

    const float4 av0 = a4[t], bv0 = b4[t], qv0 = q4[t];
    const float4 av1 = a4[t + 256], bv1 = b4[t + 256], qv1 = q4[t + 256];
    float sa = dot_f4(qv0, av0) + dot_f4(qv1, av1);
    float sb = dot_f4(qv0, bv0) + dot_f4(qv1, bv1);
    float aa = dot_f4(av0, av0) + dot_f4(av1, av1);
    float ab = dot_f4(av0, bv0) + dot_f4(av1, bv1);
    float bb = dot_f4(bv0, bv0) + dot_f4(bv1, bv1);
    float4 av2{}, bv2{};
    if (t < 64) {
        av2 = a4[t + 512];
        bv2 = b4[t + 512];
        const float4 qv2 = q4[t + 512];
        sa += dot_f4(qv2, av2);
        sb += dot_f4(qv2, bv2);
        aa += dot_f4(av2, av2);
        ab += dot_f4(av2, bv2);
        bb += dot_f4(bv2, bv2);
    }
    sa = wave_sum_dpp32(sa);
    sb = wave_sum_dpp32(sb);
    aa = wave_sum_dpp32(aa);
    ab = wave_sum_dpp32(ab);
    bb = wave_sum_dpp32(bb);

    __shared__ float s_part[5][8];
    __shared__ float s_w[2];
    if (lane == 0) {
        s_part[0][wave_id] = sa;
        s_part[1][wave_id] = sb;
        s_part[2][wave_id] = aa;
        s_part[3][wave_id] = ab;
        s_part[4][wave_id] = bb;
    }
    lds_sync();
    if (threadIdx.x == 0) {
        const auto sum8 = [](const float * p) {
            return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        };
        const float t_sa = sum8(s_part[0]);
        const float t_sb = sum8(s_part[1]);
        const float t_aa = sum8(s_part[2]);
        const float t_ab = sum8(s_part[3]);
        const float t_bb = sum8(s_part[4]);
        const float s0 = t_sa / 48.0f;
        const float s1 = t_sb / 48.0f;
        const float maximum = fmaxf(s0, s1);
        const float ea = expf(s0 - maximum);
        const float eb = expf(s1 - maximum);
        const float wa = ea / (ea + eb);
        const float wb = eb / (ea + eb);
        const float squares = fmaxf(0.0f, wa * wa * t_aa + 2.0f * wa * wb * t_ab + wb * wb * t_bb);
        msg_coeff[s * 2 + 0] = wa;
        msg_coeff[s * 2 + 1] = wb;
        msg_scale[s] = inverse_rms(squares, control_eps);
        s_w[0] = wa;
        s_w[1] = wb;
    }
    lds_sync();
    const float wa = s_w[0];
    const float wb = s_w[1];
    _Float16 * m_dst = msg_f16 + size_t(s) * width;
    store_half4(m_dst + t * 4, float4{
        fmaf(wa, av0.x, wb * bv0.x), fmaf(wa, av0.y, wb * bv0.y),
        fmaf(wa, av0.z, wb * bv0.z), fmaf(wa, av0.w, wb * bv0.w)
    });
    store_half4(m_dst + (t + 256) * 4, float4{
        fmaf(wa, av1.x, wb * bv1.x), fmaf(wa, av1.y, wb * bv1.y),
        fmaf(wa, av1.z, wb * bv1.z), fmaf(wa, av1.w, wb * bv1.w)
    });
    if (t < 64) {
        store_half4(m_dst + (t + 512) * 4, float4{
            fmaf(wa, av2.x, wb * bv2.x), fmaf(wa, av2.y, wb * bv2.y),
            fmaf(wa, av2.z, wb * bv2.z), fmaf(wa, av2.w, wb * bv2.w)
        });
    }
}

__global__ __launch_bounds__(288) void project_messages_decode_f16(
        const _Float16 * __restrict__ msg_f16, const _Float16 * __restrict__ down_f16,
        const float * __restrict__ msg_scale, float * __restrict__ msg_partial) {
    const int s = blockIdx.y;
    const int row0 = blockIdx.x * 4;
    const int t = threadIdx.x;
    const int wave_id = t >> 5;
    const int lane = t & 31;
    const uint4 * m8 = reinterpret_cast<const uint4 *>(msg_f16 + size_t(s) * width);
    const uint4 mv = m8[t];
    const _Float16 * d_base = down_f16 + ((size_t(s) * rank + row0) * 2 + 1) * width;
    const uint4 w0 = reinterpret_cast<const uint4 *>(d_base + 0 * 2 * width)[t];
    const uint4 w1 = reinterpret_cast<const uint4 *>(d_base + 1 * 2 * width)[t];
    const uint4 w2 = reinterpret_cast<const uint4 *>(d_base + 2 * 2 * width)[t];
    const uint4 w3 = reinterpret_cast<const uint4 *>(d_base + 3 * 2 * width)[t];

    const float d0 = wave_sum_dpp32(fdot2_u4(w0, mv, 0.0f));
    const float d1 = wave_sum_dpp32(fdot2_u4(w1, mv, 0.0f));
    const float d2 = wave_sum_dpp32(fdot2_u4(w2, mv, 0.0f));
    const float d3 = wave_sum_dpp32(fdot2_u4(w3, mv, 0.0f));

    __shared__ float s_dots[4][9];
    if (lane == 0) {
        s_dots[0][wave_id] = d0;
        s_dots[1][wave_id] = d1;
        s_dots[2][wave_id] = d2;
        s_dots[3][wave_id] = d3;
    }
    lds_sync();
    if (t < 4) {
        const float * p = s_dots[t];
        const float sum = ((p[0] + p[1]) + (p[2] + p[3]))
                        + ((p[4] + p[5]) + (p[6] + p[7]))
                        + p[8];
        msg_partial[s * rank + row0 + t] = msg_scale[s] * sum;
    }
}

__global__ __launch_bounds__(96) void project_inputs_decode_f16(
        int start, const _Float16 * __restrict__ input_f16, const float * __restrict__ inv_rms,
        const float * __restrict__ msg_partial, const _Float16 * __restrict__ down_f16,
        float * __restrict__ projected, _Float16 * __restrict__ projected_f16) {
    const int row = blockIdx.x;
    const int s = start + blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint4 * w8 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row) * 2 * width);
    const uint4 * x8 = reinterpret_cast<const uint4 *>(input_f16 + size_t(s) * width);

    float dot = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx = threadIdx.x + it * 96;
        dot = fdot2_u4(w8[idx], x8[idx], dot);
    }
    dot = wave_sum_dpp32(dot);
    __shared__ float wave_dots[3];
    if (lane == 0) wave_dots[wave_id] = dot;
    lds_sync();
    if (threadIdx.x == 0) {
        const float total = (wave_dots[0] + wave_dots[1]) + wave_dots[2];
        const size_t job = size_t(s) * rank + row;
        const float val = fmaf(inv_rms[s], total, msg_partial[job]);
        if (projected) projected[job] = val;
        projected_f16[job] = static_cast<_Float16>(val);
    }
}

__device__ __forceinline__ void merge_decode_f16_tile(
        int s, const float * __restrict__ input, const _Float16 * __restrict__ msg_f16,
        const _Float16 * __restrict__ projected_f16, const _Float16 * __restrict__ gain_f16,
        const _Float16 * __restrict__ forget_f16, float * __restrict__ merged,
        float * __restrict__ block_sq) {
    const int row_in_blk = threadIdx.x >> 3;
    const int sub = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + row_in_blk;

    const uint4 z = reinterpret_cast<const uint4 *>(projected_f16 + size_t(s) * rank)[sub];
    const uint4 g = reinterpret_cast<const uint4 *>(gain_f16 + (size_t(s) * width + row) * rank)[sub];
    const uint4 f = reinterpret_cast<const uint4 *>(forget_f16 + (size_t(s) * width + row) * rank)[sub];
    float gv = fdot2_u4(g, z, 0.0f);
    float fv = fdot2_u4(f, z, 0.0f);
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
        gv += __shfl_xor(gv, d, 32);
        fv += __shfl_xor(fv, d, 32);
    }
    float sq = 0.0f;
    if (sub == 0) {
        const size_t i = size_t(s) * width + row;
        const float x = input[i];
        const float m = float(msg_f16[i]);
        const float mv = fmaf(tanhf(gv), m, fmaf(-tanhf(fv), x, x));
        merged[i] = mv;
        sq = mv * mv;
    }
    sq = wave_sum_dpp32(sq);
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_blk_sq[8];
    if (lane == 0) s_blk_sq[wave_id] = sq;
    lds_sync();
    if (threadIdx.x == 0) {
        const float blk_sq = ((s_blk_sq[0] + s_blk_sq[1]) + (s_blk_sq[2] + s_blk_sq[3]))
                           + ((s_blk_sq[4] + s_blk_sq[5]) + (s_blk_sq[6] + s_blk_sq[7]));
        block_sq[size_t(s) * (width / 32) + blockIdx.x] = blk_sq;
    }
}

__device__ __forceinline__ void norm_output_channel_q8_from_sq(
        int s, float eps, const float * __restrict__ block_sq, const float * __restrict__ merged,
        const float * __restrict__ norm, float * __restrict__ out_f32,
        _Float16 * __restrict__ out_f16, InklingQ8Act * __restrict__ out_q8) {
    constexpr int n_blocks = width / 32;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_inv;
    if (wave_id == 0) {
        const float * sqp = block_sq + size_t(s) * n_blocks;
        float partial = sqp[lane] + sqp[32 + lane];
        if (lane < n_blocks - 64) partial += sqp[64 + lane];
        const float total = wave_sum_dpp32(partial);
        if (lane == 0) s_inv = inverse_rms(total, eps);
    }
    lds_sync();
    const float inv = s_inv;
    constexpr int iters = (width / 32) / 8;
    #pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int kb = wave_id + it * 8;
        const int idx = kb * 32 + lane;
        const size_t off = size_t(s) * width + idx;
        const float val = merged[off] * inv * norm[off];
        if (out_f32) out_f32[off] = val;
        if (out_f16) out_f16[off] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(s) * (width / 32) + kb], lane);
    }
}

__global__ __launch_bounds__(256) void merge_decode_f16(
        int start, const float * __restrict__ input, const _Float16 * __restrict__ msg_f16,
        const _Float16 * __restrict__ projected_f16, const _Float16 * __restrict__ gain_f16,
        const _Float16 * __restrict__ forget_f16, float * __restrict__ merged, float * __restrict__ block_sq) {
    merge_decode_f16_tile(start + blockIdx.y, input, msg_f16, projected_f16, gain_f16, forget_f16, merged, block_sq);
}

__global__ __launch_bounds__(256) void norm_output_decode_q8(
        int start, float eps, const float * __restrict__ block_sq, const float * __restrict__ merged,
        const float * __restrict__ norm, float * __restrict__ out_f32,
        _Float16 * __restrict__ out_f16, InklingQ8Act * __restrict__ out_q8) {
    norm_output_channel_q8_from_sq(start + blockIdx.x, eps, block_sq, merged, norm, out_f32, out_f16, out_q8);
}

__global__ __launch_bounds__(256) void norm_output_verify_q8(int tokens, int offset, float eps,
        const float * __restrict__ merged, const float * __restrict__ norm,
        float * __restrict__ output_f32, InklingQ8Act * __restrict__ out_q8) {
    const size_t job = size_t(offset) + blockIdx.x;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const float * __restrict__ y = merged + job * width;
    const float * __restrict__ g = norm + (job / tokens) * width;
    float * __restrict__ out32 = output_f32 ? (output_f32 + job * width) : nullptr;
    InklingQ8Act * __restrict__ oq = out_q8 + size_t(blockIdx.x) * (width / 32);

    float buf[9];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int kb = wave_id + k * 8;
        const float v = y[kb * 32 + lane];
        buf[k] = v;
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_red[8];
    sq = wave_sum_dpp32(sq);
    if (lane == 0) s_red[wave_id] = sq;
    lds_sync();
    __shared__ float s_inv;
    if (wave_id == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = wave_sum_dpp32(tot);
        if (lane == 0) s_inv = inverse_rms(tot, eps);
    }
    lds_sync();
    const float inv = s_inv;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int kb = wave_id + k * 8;
        const int i = kb * 32 + lane;
        const float val = buf[k] * inv * g[i];
        if (out32) out32[i] = val;
        inkling_quantize_wave_q8(val, oq[kb], lane);
    }
}

__global__ __launch_bounds__(256) void merge_and_norm_decode_f16(
        int start, float eps, const float * __restrict__ input, const _Float16 * __restrict__ msg_f16,
        const _Float16 * __restrict__ projected_f16, const _Float16 * __restrict__ gain_f16,
        const _Float16 * __restrict__ forget_f16, const float * __restrict__ norm,
        float * __restrict__ merged, float * __restrict__ block_sq, float * __restrict__ out_f32,
        _Float16 * __restrict__ out_f16, InklingQ8Act * __restrict__ out_q8,
        uint32_t * __restrict__ done_counters) {
    const int s = start + blockIdx.y;
    merge_decode_f16_tile(s, input, msg_f16, projected_f16, gain_f16, forget_f16, merged, block_sq);
    if (!inkling_last_block_arrive(&done_counters[s * 32], width / 32)) return;
    norm_output_channel_q8_from_sq(s, eps, block_sq, merged, norm, out_f32, out_f16, out_q8);
}

template<int Stage>
__global__ __launch_bounds__(256) void loop_apply_fused_256(
        float eps, const float * __restrict__ input, const _Float16 * __restrict__ input_f16,
        const float * __restrict__ inv_rms, const _Float16 * __restrict__ msg_f16,
        const float * __restrict__ msg_partial, const _Float16 * __restrict__ down_f16,
        const _Float16 * __restrict__ gain_f16, const _Float16 * __restrict__ forget_f16,
        const float * __restrict__ norm, float * __restrict__ projected,
        _Float16 * __restrict__ projected_f16, float * __restrict__ merged,
        float * __restrict__ block_sq, float * __restrict__ out_f32,
        _Float16 * __restrict__ out_f16, InklingQ8Act * __restrict__ out_q8,
        uint32_t * __restrict__ done_counters) {
    constexpr int start = Stage ? 3 : 0;
    constexpr int grid_blocks = Stage ? 72 : 108;
    constexpr int tiles_per_block = Stage ? 1 : 2;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_reduce[8];
    __shared__ float s_mv[tiles_per_block][32];

    if constexpr (Stage == 0) {
        const int half = threadIdx.x >> 7;
        const int tid128 = threadIdx.x & 127;
        const int lw = (threadIdx.x >> 5) & 3;
        const int job = half * 108 + blockIdx.x;
        if (job < 192) {
            const int s = job >> 6;
            const int row = job & 63;
            const uint4 * w8 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row) * 2 * width);
            const uint4 * x8 = reinterpret_cast<const uint4 *>(input_f16 + size_t(s) * width);
            float dot = fdot2_u4(w8[tid128], x8[tid128], 0.0f);
            dot = fdot2_u4(w8[tid128 + 128], x8[tid128 + 128], dot);
            if (tid128 < 32) dot = fdot2_u4(w8[tid128 + 256], x8[tid128 + 256], dot);
            dot = wave_sum_dpp32(dot);
            if (lane == 0) s_reduce[half * 4 + lw] = dot;
        }
        lds_sync();
        if (tid128 == 0 && job < 192) {
            const float total = (s_reduce[half * 4 + 0] + s_reduce[half * 4 + 1])
                              + (s_reduce[half * 4 + 2] + s_reduce[half * 4 + 3]);
            const float val = fmaf(inv_rms[job >> 6], total, msg_partial[job]);
            if (projected) projected[job] = val;
            projected_f16[job] = static_cast<_Float16>(val);
        }
    } else {
        if (blockIdx.x < 64) {
            const int row = blockIdx.x;
            constexpr int s = 3;
            const uint4 * w8 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row) * 2 * width);
            const uint4 * x8 = reinterpret_cast<const uint4 *>(input_f16 + size_t(s) * width);
            float dot = fdot2_u4(w8[threadIdx.x], x8[threadIdx.x], 0.0f);
            if (threadIdx.x < 32) dot = fdot2_u4(w8[threadIdx.x + 256], x8[threadIdx.x + 256], dot);
            dot = wave_sum_dpp32(dot);
            if (lane == 0) s_reduce[wave_id] = dot;
            lds_sync();
            if (threadIdx.x == 0) {
                const float total = ((s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]))
                                  + ((s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]));
                const size_t out_idx = size_t(3) * rank + row;
                const float val = fmaf(inv_rms[3], total, msg_partial[out_idx]);
                if (projected) projected[out_idx] = val;
                projected_f16[out_idx] = static_cast<_Float16>(val);
            }
        }
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    const int row_in_blk = threadIdx.x >> 3;
    const int sub = threadIdx.x & 7;
    #pragma unroll
    for (int it = 0; it < tiles_per_block; ++it) {
        const int tile = blockIdx.x + it * grid_blocks;
        const int ch = (Stage == 0) ? (tile >= 144 ? 2 : (tile >= 72 ? 1 : 0)) : 0;
        const int kb = tile - ch * 72;
        const int s = start + ch;
        const int row = kb * 32 + row_in_blk;

        const uint4 z = reinterpret_cast<const uint4 *>(projected_f16 + size_t(s) * rank)[sub];
        const uint4 g = reinterpret_cast<const uint4 *>(gain_f16 + (size_t(s) * width + row) * rank)[sub];
        const uint4 f = reinterpret_cast<const uint4 *>(forget_f16 + (size_t(s) * width + row) * rank)[sub];
        const float gv = wave_sum_dpp8_lc(fdot2_u4(g, z, 0.0f));
        const float fv = wave_sum_dpp8_lc(fdot2_u4(f, z, 0.0f));
        float sq = 0.0f;
        if (sub == 0) {
            const size_t i = size_t(s) * width + row;
            const float x = input[i];
            const float m = float(msg_f16[i]);
            const float mv = fmaf(tanhf(gv), m, fmaf(-tanhf(fv), x, x));
            s_mv[it][row_in_blk] = mv;
            sq = mv * mv;
        }
        sq = wave_sum_dpp32(sq);
        if (lane == 0) s_reduce[wave_id] = sq;
        lds_sync();
        if (threadIdx.x == 0) {
            const float blk_sq = ((s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]))
                               + ((s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]));
            block_sq[size_t(s) * 72 + kb] = blk_sq;
        }
        if constexpr (tiles_per_block > 1) {
            if (it == 0) lds_sync();
        }
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    if (wave_id < tiles_per_block) {
        const int it = wave_id;
        const int tile = blockIdx.x + it * grid_blocks;
        const int ch = (Stage == 0) ? (tile >= 144 ? 2 : (tile >= 72 ? 1 : 0)) : 0;
        const int kb = tile - ch * 72;
        const int s = start + ch;
        const float * sqp = block_sq + size_t(s) * 72;
        float partial = sqp[lane] + sqp[32 + lane];
        if (lane < 8) partial += sqp[64 + lane];
        const float inv = inverse_rms(wave_sum_dpp32(partial), eps);
        const int idx = kb * 32 + lane;
        const size_t off = size_t(s) * width + idx;
        const float val = s_mv[it][lane] * inv * norm[off];
        if (out_f32) out_f32[off] = val;
        if (out_f16) out_f16[off] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(s) * 72 + kb], lane);
    }
}

// pack_f4_to_h4_lc moved above norm_output

struct ExpertGroupLc {
    int32_t expert;
    int32_t count;
    int32_t jobs[4];
};

__device__ __forceinline__ void router_top8_wave_lc(
        const float * __restrict__ logits, const float * __restrict__ bias,
        ExpertGroupLc * __restrict__ groups, float * __restrict__ coefficients, int lane) {
    constexpr int routes_lc = 8;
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
    float sel_p[routes_lc];
    float total = 0.0f;
    #pragma nounroll
    for (int r = 0; r < routes_lc; ++r) {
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
            groups[r] = ExpertGroupLc{best_id, 1, {r, 0, 0, 0}};
            sel_p[r] = win_p;
            total += win_p;
        }
    }
    if (lane == 0) {
        const float scale = 8.0f / (total + 1e-20f);
        #pragma unroll
        for (int r = 0; r < routes_lc; ++r) {
            coefficients[r] = sel_p[r] * scale;
        }
    }
}

__device__ __forceinline__ void router_phase_72_256_prefetched(
        const _Float16 * __restrict__ x_f16,
        uint4 rw0, uint4 rw1, uint4 rw2, int expert,
        const float * __restrict__ router_bias,
        float * __restrict__ router_logits,
        ExpertGroupLc * __restrict__ groups,
        float * __restrict__ coefficients,
        uint32_t * __restrict__ done_router,
        float * __restrict__ s_reduce) {
    const int kb = blockIdx.x;
    const int wave_id = readfirst_lc_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int tid128 = threadIdx.x & 127;
    if (expert < 128) {
        const uint4 * x8 = reinterpret_cast<const uint4 *>(x_f16);
        float acc = fdot2_u4(rw0, x8[tid128], 0.0f);
        acc = fdot2_u4(rw1, x8[tid128 + 128], acc);
        if (tid128 < 32) acc = fdot2_u4(rw2, x8[tid128 + 256], acc);
        acc = wave_sum_dpp32(acc);
        if (lane == 0) s_reduce[wave_id] = acc;
    }
    lds_sync();
    if (threadIdx.x == 0 && kb < 128) {
        router_logits[kb] = (s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]);
    }
    if (threadIdx.x == 128 && (kb + 72) < 128) {
        router_logits[kb + 72] = (s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]);
    }
    if (!inkling_last_block_arrive(done_router, 72)) return;
    if (threadIdx.x < 32) {
        router_top8_wave_lc(router_logits, router_bias, groups, coefficients, threadIdx.x);
    }
}

__device__ __forceinline__ void router_phase_72_256(
        const _Float16 * __restrict__ x_f16,
        const _Float16 * __restrict__ router_f16,
        const float * __restrict__ router_bias,
        float * __restrict__ router_logits,
        ExpertGroupLc * __restrict__ groups,
        float * __restrict__ coefficients,
        uint32_t * __restrict__ done_router,
        float * __restrict__ s_reduce) {
    const int kb = blockIdx.x;
    const int wave_id = readfirst_lc_i(threadIdx.x >> 5);
    const int half = readfirst_lc_i(wave_id >> 2);
    const int tid128 = threadIdx.x & 127;
    const int expert = half * 72 + kb;
    uint4 rw0{}, rw1{}, rw2{};
    if (expert < 128) {
        const uint4 * w8 = reinterpret_cast<const uint4 *>(router_f16 + size_t(expert) * width);
        rw0 = w8[tid128];
        rw1 = w8[tid128 + 128];
        if (tid128 < 32) rw2 = w8[tid128 + 256];
    }
    router_phase_72_256_prefetched(
        x_f16, rw0, rw1, rw2, expert, router_bias, router_logits, groups, coefficients, done_router, s_reduce);
}

__global__ __launch_bounds__(576) void loop_ffn_read_apply_fused_256(
        const float * __restrict__ r0p, const float * __restrict__ r1p,
        const float * __restrict__ r2p, const float * __restrict__ r3p,
        const float * __restrict__ r4p, int row_count, const float * __restrict__ query,
        float eps, const _Float16 * __restrict__ msg_f16,
        const float * __restrict__ msg_partial, const _Float16 * __restrict__ down_f16,
        const _Float16 * __restrict__ gain_f16, const _Float16 * __restrict__ forget_f16,
        const float * __restrict__ norm, float * __restrict__ projected,
        _Float16 * __restrict__ projected_f16, float * __restrict__ merged,
        float * __restrict__ block_sq, float * __restrict__ out_f32,
        _Float16 * __restrict__ out_f16, InklingQ8Act * __restrict__ out_q8,
        uint32_t * __restrict__ done_counters,
        const _Float16 * __restrict__ router_f16 = nullptr,
        const float * __restrict__ router_bias = nullptr,
        float * __restrict__ router_logits = nullptr,
        ExpertGroupLc * __restrict__ groups = nullptr,
        float * __restrict__ coefficients = nullptr,
        uint32_t * __restrict__ done_router = nullptr) {
    constexpr int s = 3;
    constexpr int grid_blocks = 72;
    const int kb = readfirst_lc_i(blockIdx.x);
    const int wave_id = readfirst_lc_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx = kb * 32 + lane;

    __shared__ float s_reduce[18];
    __shared__ float s_inv[5];
    __shared__ float s_w[5];
    __shared__ float s_dr_sq[5][18];
    __shared__ float s_dr_dot[5][18];
    __shared__ float s_f32_blk[32];
    __shared__ float s_gv[32];
    __shared__ float s_fv[32];

    float * __restrict__ x_blend_f32 = merged;
    _Float16 * __restrict__ x_blend_f16 = reinterpret_cast<_Float16 *>(merged + 2304);
    float * __restrict__ d_inv_rms = merged + 3456;
    float * __restrict__ ag_f32 = merged + 3584;

    const float * __restrict__ p0 = r0p;
    const float * __restrict__ p1 = row_count > 1 ? r1p : p0;
    const float * __restrict__ p2 = row_count > 2 ? r2p : p0;
    const float * __restrict__ p3 = row_count > 3 ? r3p : p0;
    const float * __restrict__ p4 = row_count > 4 ? r4p : p0;

    uint4 dw0{};
    if (kb < 64 && threadIdx.x < 288) {
        dw0 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + kb) * 2 * width)[threadIdx.x];
    }
    const int row_in_blk = threadIdx.x >> 3;
    const int sub = threadIdx.x & 7;
    const int row = kb * 32 + row_in_blk;
    uint4 g{}, f{};
    if (wave_id < 8) {
        g = reinterpret_cast<const uint4 *>(gain_f16 + (size_t(s) * width + row) * rank)[sub];
        f = reinterpret_cast<const uint4 *>(forget_f16 + (size_t(s) * width + row) * rank)[sub];
    }
    const int r_half = readfirst_lc_i(wave_id >= 9 ? 1 : 0);
    const int r_lw = readfirst_lc_i(wave_id - r_half * 9);
    const int r_col8 = r_lw * 32 + lane;
    const int r_expert = r_half * 72 + kb;
    uint4 rw0{};
    if (router_f16 && r_expert < 128) {
        rw0 = reinterpret_cast<const uint4 *>(router_f16 + size_t(r_expert) * width)[r_col8];
    }

    if (kb == 0) {
        const int t = threadIdx.x;
        if (!query) {
            const float4 v0 = reinterpret_cast<const float4 *>(p0)[t];
            reinterpret_cast<float4 *>(x_blend_f32)[t] = v0;
            reinterpret_cast<uint2 *>(x_blend_f16)[t] = pack_f4_to_h4_lc(v0);
            const float sq = wave_sum_dpp32(dot_f4(v0, v0));
            if (lane == 0) s_reduce[wave_id] = sq;
            lds_sync();
            if (t == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) tot += s_reduce[w];
                *d_inv_rms = inverse_rms(tot, control_eps);
            }
        } else {
            const float4 q4 = reinterpret_cast<const float4 *>(query)[t];
            auto dr_acc = [&](float4 vr, int r) {
                const float sq = wave_sum_dpp32(dot_f4(vr, vr));
                const float dq = wave_sum_dpp32(dot_f4(vr, q4));
                if (lane == 0) {
                    s_dr_sq[r][wave_id] = sq;
                    s_dr_dot[r][wave_id] = dq;
                }
            };
            const float4 v0 = reinterpret_cast<const float4 *>(p0)[t];
            dr_acc(v0, 0);
            float4 v1{}, v2{}, v3{}, v4{};
            if (row_count > 1) { v1 = reinterpret_cast<const float4 *>(p1)[t]; dr_acc(v1, 1); }
            if (row_count > 2) { v2 = reinterpret_cast<const float4 *>(p2)[t]; dr_acc(v2, 2); }
            if (row_count > 3) { v3 = reinterpret_cast<const float4 *>(p3)[t]; dr_acc(v3, 3); }
            if (row_count > 4) { v4 = reinterpret_cast<const float4 *>(p4)[t]; dr_acc(v4, 4); }
            lds_sync();

            if (t < row_count) {
                float sq_r = 0.0f, dq_r = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) {
                    sq_r += s_dr_sq[t][w];
                    dq_r += s_dr_dot[t][w];
                }
                const float inv = inverse_rms(sq_r, control_eps);
                s_inv[t] = inv;
                s_w[t] = dq_r * inv / 48.0f;
            }
            lds_sync();
            if (t == 0) {
                const float sw0 = s_w[0];
                const float sw1 = (row_count > 1) ? s_w[1] : -INFINITY;
                const float sw2 = (row_count > 2) ? s_w[2] : -INFINITY;
                const float sw3 = (row_count > 3) ? s_w[3] : -INFINITY;
                const float sw4 = (row_count > 4) ? s_w[4] : -INFINITY;
                const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
                const float w0 = expf(sw0 - top);
                const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
                const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
                const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
                const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
                const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
                s_w[0] = w0 * (s_inv[0] * inv_tot);
                if (row_count > 1) s_w[1] = w1 * (s_inv[1] * inv_tot);
                if (row_count > 2) s_w[2] = w2 * (s_inv[2] * inv_tot);
                if (row_count > 3) s_w[3] = w3 * (s_inv[3] * inv_tot);
                if (row_count > 4) s_w[4] = w4 * (s_inv[4] * inv_tot);
            }
            lds_sync();
            const float w0 = s_w[0];
            float4 a{w0 * v0.x, w0 * v0.y, w0 * v0.z, w0 * v0.w};
            auto add_w = [&](float w, float4 vr) {
                a.x = fmaf(w, vr.x, a.x);
                a.y = fmaf(w, vr.y, a.y);
                a.z = fmaf(w, vr.z, a.z);
                a.w = fmaf(w, vr.w, a.w);
            };
            if (row_count > 1) add_w(s_w[1], v1);
            if (row_count > 2) add_w(s_w[2], v2);
            if (row_count > 3) add_w(s_w[3], v3);
            if (row_count > 4) add_w(s_w[4], v4);
            reinterpret_cast<float4 *>(x_blend_f32)[t] = a;
            reinterpret_cast<uint2 *>(x_blend_f16)[t] = pack_f4_to_h4_lc(a);
            const float sq_out = wave_sum_dpp32(dot_f4(a, a));
            if (lane == 0) s_reduce[wave_id] = sq_out;
            lds_sync();
            if (t == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) tot += s_reduce[w];
                *d_inv_rms = inverse_rms(tot, control_eps);
            }
        }
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    if (kb < 64) {
        if (wave_id < 9) {
            const uint4 * x8 = reinterpret_cast<const uint4 *>(x_blend_f16);
            const float dot = wave_sum_dpp32(fdot2_u4(dw0, x8[threadIdx.x], 0.0f));
            if (lane == 0) s_reduce[wave_id] = dot;
        }
        lds_sync();
        if (threadIdx.x == 0) {
            const float total = ((s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]))
                              + ((s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]))
                              + s_reduce[8];
            const size_t out_idx = size_t(s) * rank + kb;
            const float val = fmaf(*d_inv_rms, total, msg_partial[out_idx]);
            if (projected) projected[out_idx] = val;
            projected_f16[out_idx] = static_cast<_Float16>(val);
        }
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    if (wave_id < 8) {
        const uint4 z = reinterpret_cast<const uint4 *>(projected_f16 + size_t(s) * rank)[sub];
        const float gv = wave_sum_dpp8_lc(fdot2_u4(g, z, 0.0f));
        const float fv = wave_sum_dpp8_lc(fdot2_u4(f, z, 0.0f));
        if (sub == 0) {
            s_gv[row_in_blk] = gv;
            s_fv[row_in_blk] = fv;
        }
    }
    lds_sync();

    if (wave_id == 0) {
        const size_t i = size_t(s) * width + idx;
        const float x = x_blend_f32[idx];
        const float m = float(msg_f16[i]);
        const float mv_reg = fmaf(tanhf(s_gv[lane]), m, fmaf(-tanhf(s_fv[lane]), x, x));
        const float a_gamma = mv_reg * norm[i];
        s_f32_blk[lane] = a_gamma;
        if (router_f16) ag_f32[idx] = a_gamma;
        const float blk_sq = wave_sum_dpp32(mv_reg * mv_reg);
        if (lane == 0) block_sq[size_t(s) * 72 + kb] = blk_sq;
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    const float * sqp = block_sq + size_t(s) * 72;
    float partial = sqp[lane] + sqp[32 + lane];
    if (lane < 8) partial += sqp[64 + lane];
    const float inv = inverse_rms(wave_sum_dpp32(partial), eps);

    if (wave_id == 0) {
        const size_t off = size_t(s) * width + idx;
        const float val = s_f32_blk[lane] * inv;
        if (out_f32) out_f32[off] = val;
        if (out_f16) out_f16[off] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(s) * 72 + kb], lane);
    }

    if (router_f16) {
        if (r_expert < 128) {
            const float4 * __restrict__ ag4 = reinterpret_cast<const float4 *>(ag_f32);
            const float4 x0 = ag4[r_col8 * 2 + 0];
            const float4 x1 = ag4[r_col8 * 2 + 1];
            struct { uint2 lo, hi; } xh{
                pack_f4_scale_to_h4_lc(x0, inv),
                pack_f4_scale_to_h4_lc(x1, inv)
            };
            uint4 xu;
            __builtin_memcpy(&xu, &xh, 16);
            const float acc = wave_sum_dpp32(fdot2_u4(rw0, xu, 0.0f));
            if (lane == 0) s_reduce[wave_id] = acc;
        }
        lds_sync();
        if (threadIdx.x == 0 && kb < 128) {
            router_logits[kb] = ((s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]))
                              + ((s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]))
                              + s_reduce[8];
        }
        if (threadIdx.x == 288 && (kb + 72) < 128) {
            router_logits[kb + 72] = ((s_reduce[9] + s_reduce[10]) + (s_reduce[11] + s_reduce[12]))
                                   + ((s_reduce[13] + s_reduce[14]) + (s_reduce[15] + s_reduce[16]))
                                   + s_reduce[17];
        }
        if (!inkling_last_block_arrive(done_router, 72)) return;
        if (threadIdx.x < 32) {
            router_top8_wave_lc(router_logits, router_bias, groups, coefficients, threadIdx.x);
        }
    }
}

__global__ __launch_bounds__(256) void ffn_read_and_router_top8_decode_f16(
        const float * __restrict__ r0p, const float * __restrict__ r1p,
        const float * __restrict__ r2p, const float * __restrict__ r3p,
        const float * __restrict__ r4p, int row_count,
        const float * __restrict__ query, const float * __restrict__ norm,
        float eps, float * __restrict__ scratch_merged,
        float * __restrict__ out_f32, _Float16 * __restrict__ out_f16,
        InklingQ8Act * __restrict__ out_q8,
        const _Float16 * __restrict__ router_f16, const float * __restrict__ router_bias,
        float * __restrict__ router_logits, ExpertGroupLc * __restrict__ groups,
        float * __restrict__ coefficients, uint32_t * __restrict__ done_router,
        uint32_t * __restrict__ done_counters) {
    constexpr int grid_blocks = 72;
    const int kb = blockIdx.x;
    const int wave_id = readfirst_lc_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx = kb * 32 + lane;

    __shared__ float s_reduce[8];
    __shared__ float s_inv[5];
    __shared__ float s_w[5];
    __shared__ float s_rows[5][32];
    __shared__ float s_f32_blk[32];

    float * __restrict__ dr_sq = scratch_merged;
    float * __restrict__ dr_dot = scratch_merged + 360;
    float * __restrict__ dr_out_sq = scratch_merged + 720;

    const float * __restrict__ p0 = r0p;
    const float * __restrict__ p1 = row_count > 1 ? r1p : p0;
    const float * __restrict__ p2 = row_count > 2 ? r2p : p0;
    const float * __restrict__ p3 = row_count > 3 ? r3p : p0;
    const float * __restrict__ p4 = row_count > 4 ? r4p : p0;

    if (!query) {
        if (wave_id == 0) {
            const float v = p0[idx];
            s_f32_blk[lane] = v;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[kb] = sq;
        }
        inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));
    } else {
        if (wave_id < row_count) {
            const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
            const float v = px[idx];
            const float q = query[idx];
            s_rows[wave_id][lane] = v;
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * q);
            if (lane == 0) {
                dr_sq[wave_id * 72 + kb] = sq;
                dr_dot[wave_id * 72 + kb] = dq;
            }
        }
        inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

        if (wave_id < row_count) {
            const float * __restrict__ sq_row = dr_sq + wave_id * 72;
            const float * __restrict__ dq_row = dr_dot + wave_id * 72;
            float sq_p = sq_row[lane] + sq_row[32 + lane];
            float dq_p = dq_row[lane] + dq_row[32 + lane];
            if (lane < 8) {
                sq_p += sq_row[64 + lane];
                dq_p += dq_row[64 + lane];
            }
            const float sq_r = wave_sum_dpp32(sq_p);
            const float dq_r = wave_sum_dpp32(dq_p);
            if (lane == 0) {
                const float inv = inverse_rms(sq_r, eps);
                s_inv[wave_id] = inv;
                s_w[wave_id] = dq_r * inv / 48.0f;
            }
        }
        lds_sync();
        if (wave_id == 0) {
            const float sw0 = s_w[0];
            const float sw1 = (row_count > 1) ? s_w[1] : -INFINITY;
            const float sw2 = (row_count > 2) ? s_w[2] : -INFINITY;
            const float sw3 = (row_count > 3) ? s_w[3] : -INFINITY;
            const float sw4 = (row_count > 4) ? s_w[4] : -INFINITY;
            const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
            const float w0 = expf(sw0 - top);
            const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
            const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
            const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
            const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
            const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
            float a0 = (w0 * (s_inv[0] * inv_tot)) * s_rows[0][lane];
            if (row_count > 1) a0 = fmaf(w1 * (s_inv[1] * inv_tot), s_rows[1][lane], a0);
            if (row_count > 2) a0 = fmaf(w2 * (s_inv[2] * inv_tot), s_rows[2][lane], a0);
            if (row_count > 3) a0 = fmaf(w3 * (s_inv[3] * inv_tot), s_rows[3][lane], a0);
            if (row_count > 4) a0 = fmaf(w4 * (s_inv[4] * inv_tot), s_rows[4][lane], a0);
            s_f32_blk[lane] = a0;
            const float sq0 = wave_sum_dpp32(a0 * a0);
            if (lane == 0) dr_out_sq[kb] = sq0;
        }
        inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));
    }

    if (wave_id == 0) {
        float partial = dr_out_sq[lane] + dr_out_sq[32 + lane];
        if (lane < 8) partial += dr_out_sq[64 + lane];
        const float inv = inverse_rms(wave_sum_dpp32(partial), eps);
        const float val = s_f32_blk[lane] * inv * norm[idx];
        if (out_f32) out_f32[idx] = val;
        if (out_f16) out_f16[idx] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[kb], lane);
    }

    if (router_f16) {
        inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));
        router_phase_72_256(out_f16, router_f16, router_bias,
            router_logits, groups, coefficients, done_router, s_reduce);
    }
}

template<bool MultiQuery>
__global__ __launch_bounds__(864) void loop_attn_read_apply_fused_256(
        const float * __restrict__ r0p, const float * __restrict__ r1p,
        const float * __restrict__ r2p, const float * __restrict__ r3p,
        const float * __restrict__ r4p, int row_count, const float * __restrict__ query,
        float eps, float * __restrict__ input, _Float16 * __restrict__ input_f16,
        const _Float16 * __restrict__ msg_f16, const float * __restrict__ msg_partial,
        const _Float16 * __restrict__ down_f16, const _Float16 * __restrict__ gain_f16,
        const _Float16 * __restrict__ forget_f16, const float * __restrict__ norm,
        float * __restrict__ projected, _Float16 * __restrict__ projected_f16,
        float * __restrict__ merged, float * __restrict__ block_sq,
        float * __restrict__ out_f32, _Float16 * __restrict__ out_f16,
        InklingQ8Act * __restrict__ out_q8, uint32_t * __restrict__ done_counters) {
    constexpr int grid_blocks = 72;
    constexpr int q_count = MultiQuery ? 3 : 1;
    const int kb = readfirst_lc_i(blockIdx.x);
    const int wave_id = readfirst_lc_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx = kb * 32 + lane;
    const int s_down = readfirst_lc_i(int(uint32_t(wave_id) / 9u));
    const int lw_down = readfirst_lc_i(int(uint32_t(wave_id) % 9u));
    const int col8_down = lw_down * 32 + lane;

    __shared__ float s_reduce[27];
    __shared__ float s_inv[5];
    __shared__ float s_w[q_count][5];
    __shared__ float s_dr_sq[5][18];
    __shared__ float s_dr_dot[q_count][5][18];
    __shared__ float s_gv[3][32];
    __shared__ float s_fv[3][32];

    float * __restrict__ d_inv_rms = merged;

    const float * __restrict__ p0 = r0p;
    const float * __restrict__ p1 = row_count > 1 ? r1p : p0;
    const float * __restrict__ p2 = row_count > 2 ? r2p : p0;
    const float * __restrict__ p3 = row_count > 3 ? r3p : p0;
    const float * __restrict__ p4 = row_count > 4 ? r4p : p0;

    uint4 dw0{};
    if (kb < 64) {
        dw0 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s_down) * rank + kb) * 2 * width)[col8_down];
    }
    const int s_gf = readfirst_lc_i(wave_id >> 3);
    const int tid256 = threadIdx.x & 255;
    const int row32 = tid256 >> 3;
    const int sub = tid256 & 7;
    const int row0 = kb * 32 + row32;
    uint4 g0{}, f0{};
    if (wave_id < 24) {
        const size_t base0 = (size_t(s_gf) * width + row0) * rank;
        g0 = reinterpret_cast<const uint4 *>(gain_f16 + base0)[sub];
        f0 = reinterpret_cast<const uint4 *>(forget_f16 + base0)[sub];
    }

    if (kb == 0) {
        const int t = threadIdx.x;
        if (!query) {
            if (t < 576) {
                const float4 v0 = reinterpret_cast<const float4 *>(p0)[t];
                reinterpret_cast<float4 *>(input)[t] = v0;
                reinterpret_cast<uint2 *>(input_f16)[t] = pack_f4_to_h4_lc(v0);
                const float sq = wave_sum_dpp32(dot_f4(v0, v0));
                if (lane == 0) s_reduce[wave_id] = sq;
            }
            lds_sync();
            if (t == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) tot += s_reduce[w];
                d_inv_rms[0] = inverse_rms(tot, control_eps);
            }
        } else {
            float4 v0{}, v1{}, v2{}, v3{}, v4{};
            if (t < 576) {
                const float4 q0 = reinterpret_cast<const float4 *>(query)[t];
                float4 q1{}, q2{};
                if constexpr (MultiQuery) {
                    q1 = reinterpret_cast<const float4 *>(query + width)[t];
                    q2 = reinterpret_cast<const float4 *>(query + 2 * width)[t];
                }
                auto dr_acc = [&](float4 vr, int r) {
                    const float sq = wave_sum_dpp32(dot_f4(vr, vr));
                    const float d0 = wave_sum_dpp32(dot_f4(vr, q0));
                    if (lane == 0) {
                        s_dr_sq[r][wave_id] = sq;
                        s_dr_dot[0][r][wave_id] = d0;
                    }
                    if constexpr (MultiQuery) {
                        const float d1 = wave_sum_dpp32(dot_f4(vr, q1));
                        const float d2 = wave_sum_dpp32(dot_f4(vr, q2));
                        if (lane == 0) {
                            s_dr_dot[1][r][wave_id] = d1;
                            s_dr_dot[2][r][wave_id] = d2;
                        }
                    }
                };
                v0 = reinterpret_cast<const float4 *>(p0)[t];
                dr_acc(v0, 0);
                if (row_count > 1) { v1 = reinterpret_cast<const float4 *>(p1)[t]; dr_acc(v1, 1); }
                if (row_count > 2) { v2 = reinterpret_cast<const float4 *>(p2)[t]; dr_acc(v2, 2); }
                if (row_count > 3) { v3 = reinterpret_cast<const float4 *>(p3)[t]; dr_acc(v3, 3); }
                if (row_count > 4) { v4 = reinterpret_cast<const float4 *>(p4)[t]; dr_acc(v4, 4); }
            }
            lds_sync();
            if (t < row_count) {
                float sq_r = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) sq_r += s_dr_sq[t][w];
                const float inv = inverse_rms(sq_r, control_eps);
                s_inv[t] = inv;
                #pragma unroll
                for (int q = 0; q < q_count; ++q) {
                    float dq_r = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 18; ++w) dq_r += s_dr_dot[q][t][w];
                    s_w[q][t] = dq_r * inv / 48.0f;
                }
            }
            lds_sync();
            if (t < q_count) {
                const int q = t;
                float top = s_w[q][0];
                for (int r = 1; r < row_count; ++r) top = fmaxf(top, s_w[q][r]);
                float e[5]{};
                float tot = 0.0f;
                for (int r = 0; r < row_count; ++r) {
                    e[r] = expf(s_w[q][r] - top);
                    tot += e[r];
                }
                const float inv_tot = 1.0f / tot;
                for (int r = 0; r < row_count; ++r) {
                    s_w[q][r] = e[r] * (s_inv[r] * inv_tot);
                }
            }
            lds_sync();
            if (t < 576) {
                #pragma unroll
                for (int q = 0; q < q_count; ++q) {
                    const float w0 = s_w[q][0];
                    float4 a{w0 * v0.x, w0 * v0.y, w0 * v0.z, w0 * v0.w};
                    auto add_w = [&](float w, float4 vr) {
                        a.x = fmaf(w, vr.x, a.x);
                        a.y = fmaf(w, vr.y, a.y);
                        a.z = fmaf(w, vr.z, a.z);
                        a.w = fmaf(w, vr.w, a.w);
                    };
                    if (row_count > 1) add_w(s_w[q][1], v1);
                    if (row_count > 2) add_w(s_w[q][2], v2);
                    if (row_count > 3) add_w(s_w[q][3], v3);
                    if (row_count > 4) add_w(s_w[q][4], v4);
                    reinterpret_cast<float4 *>(input + size_t(q) * width)[t] = a;
                    reinterpret_cast<uint2 *>(input_f16 + size_t(q) * width)[t] = pack_f4_to_h4_lc(a);
                    const float sq_out = wave_sum_dpp32(dot_f4(a, a));
                    if (lane == 0) s_dr_sq[q][wave_id] = sq_out;
                }
            }
            lds_sync();
            if (t < q_count) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 18; ++w) tot += s_dr_sq[t][w];
                d_inv_rms[t] = inverse_rms(tot, control_eps);
            }
        }
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    if (kb < 64) {
        const int row = kb;
        const int job = s_down * 64 + row;
        const int q_idx = (MultiQuery && query) ? s_down : 0;
        const uint4 * x8 = reinterpret_cast<const uint4 *>(input_f16 + size_t(q_idx) * width);
        const float dot = wave_sum_dpp32(fdot2_u4(dw0, x8[col8_down], 0.0f));
        if (lane == 0) s_reduce[wave_id] = dot;
        lds_sync();
        if (lw_down == 0 && lane == 0) {
            const float * p = &s_reduce[s_down * 9];
            const float total = ((p[0] + p[1]) + (p[2] + p[3]))
                              + ((p[4] + p[5]) + (p[6] + p[7]))
                              + p[8];
            const float val = fmaf(d_inv_rms[q_idx], total, msg_partial[job]);
            if (projected) projected[job] = val;
            projected_f16[job] = static_cast<_Float16>(val);
        }
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    if (wave_id < 24) {
        const uint4 z = reinterpret_cast<const uint4 *>(projected_f16 + size_t(s_gf) * rank)[sub];
        const float gv0 = wave_sum_dpp8_lc(fdot2_u4(g0, z, 0.0f));
        const float fv0 = wave_sum_dpp8_lc(fdot2_u4(f0, z, 0.0f));
        if (sub == 0) {
            s_gv[s_gf][row32] = gv0;
            s_fv[s_gf][row32] = fv0;
        }
    }
    lds_sync();

    float mv_reg = 0.0f;
    if (wave_id < 3) {
        const int sw = wave_id;
        const size_t off = size_t(sw) * width + idx;
        const float m = float(msg_f16[off]);
        const int q_idx = (MultiQuery && query) ? sw : 0;
        const float x = input[size_t(q_idx) * width + idx];
        mv_reg = fmaf(tanhf(s_gv[sw][lane]), m, fmaf(-tanhf(s_fv[sw][lane]), x, x));
        const float blk_sq = wave_sum_dpp32(mv_reg * mv_reg);
        if (lane == 0) block_sq[size_t(sw) * 72 + kb] = blk_sq;
    }

    inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks));

    if (wave_id < 3) {
        const int sw = wave_id;
        const float * sqp = block_sq + size_t(sw) * 72;
        float partial = sqp[lane] + sqp[32 + lane];
        if (lane < 8) partial += sqp[64 + lane];
        const float inv = inverse_rms(wave_sum_dpp32(partial), eps);
        const size_t off = size_t(sw) * width + idx;
        const float val = mv_reg * inv * norm[off];
        if (out_f32) out_f32[off] = val;
        if (out_f16) out_f16[off] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(sw) * 72 + kb], lane);
    }
}

template<class W>
static int prepare_wide_impl(int tokens, int layers, int use_wmma, const float * bank_norm,
        const float * query, const W * down, float * msg_coeff, float * msg_scale,
        float * msg_partial, void * stream_ptr) {
    if (!valid_tokens(tokens) || layers < 1 || layers > 12 || !bank_norm || !query ||
            !msg_coeff || !msg_scale || (msg_partial && !down)) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    make_msg_coeff_wide<<<dim3(tokens, layers), block, 0, stream>>>(
        tokens, bank_norm, query, msg_coeff, msg_scale);
    if (const int error = hipGetLastError()) return error;
    if (msg_partial) {
        if (use_wmma && tokens >= 4) {
            if (tokens <= 16) {
                project_messages_wide_wmma<W, true><<<dim3(layers * streams, 1), block, 0, stream>>>(
                    tokens, bank_norm, msg_coeff, msg_scale, down, msg_partial);
            } else if (tokens >= 128) {
                project_messages_wide_wmma_m64_n128<W><<<dim3(layers * streams, (tokens + 127) / 128), 256, 0, stream>>>(
                    tokens, bank_norm, msg_coeff, msg_scale, down, msg_partial);
            } else {
                project_messages_wide_wmma<W, false><<<dim3(layers * streams, (tokens + 31) / 32), block, 0, stream>>>(
                    tokens, bank_norm, msg_coeff, msg_scale, down, msg_partial);
            }
        } else {
            project_messages_wide_fp32<W><<<dim3(rank / waves, layers * streams, (tokens + 7) / 8), block, 0, stream>>>(
                tokens, bank_norm, msg_coeff, msg_scale, down, msg_partial);
        }
    }
    return hipGetLastError();
}

template<int MaxB = 8>
__global__ __launch_bounds__(96) void project_inputs_batch_f16(
        int tokens, int start, const float * __restrict__ input,
        const float * __restrict__ inv_rms, const float * __restrict__ msg_partial,
        const _Float16 * __restrict__ down_f16, float * __restrict__ projected) {
    const int row = blockIdx.x;
    const int s = start + blockIdx.y;
    const int t_base = int(blockIdx.z) * MaxB;
    const int t_rem = tokens - t_base;
    const int t_cnt = (t_rem < MaxB) ? t_rem : MaxB;
    if (t_cnt <= 0) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const uint4 * w4 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row) * 2 * width);
    float acc[MaxB]{};
    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int idx = tid + iter * 96;
        const uint4 wv = w4[idx];
        #pragma unroll
        for (int t = 0; t < MaxB; ++t) {
            if (t < t_cnt) {
                const float4 * xp = reinterpret_cast<const float4 *>(input + (size_t(s) * tokens + (t_base + t)) * width);
                const float4 x0 = xp[idx * 2 + 0];
                const float4 x1 = xp[idx * 2 + 1];
                struct { uint2 lo, hi; } xh{pack_f4_to_h4_lc(x0), pack_f4_to_h4_lc(x1)};
                uint4 xv;
                __builtin_memcpy(&xv, &xh, 16);
                acc[t] = fdot2_u4(wv, xv, acc[t]);
            }
        }
    }
    __shared__ float ws[MaxB][3];
    #pragma unroll
    for (int t = 0; t < MaxB; ++t) {
        if (t < t_cnt) {
            const float v = wave_sum_dpp32(acc[t]);
            if (lane == 0) ws[t][wave_id] = v;
        }
    }
    lds_sync();
    if (tid < t_cnt) {
        const size_t job = size_t(s) * tokens + (t_base + tid);
        const float sum = (ws[tid][0] + ws[tid][1]) + ws[tid][2];
        projected[job * rank + row] = fmaf(inv_rms[job], sum, msg_partial[job * rank + row]);
    }
}

template<int MaxB = 8>
__global__ __launch_bounds__(256) void merge_batch_f16(
        int tokens, int start, const float * __restrict__ input,
        const float * __restrict__ bank_norm, const float * __restrict__ msg_coeff,
        const float * __restrict__ projected, const _Float16 * __restrict__ gain_f16,
        const _Float16 * __restrict__ forget_f16, float * __restrict__ merged) {
    const int kb = blockIdx.x;
    const int s = start + blockIdx.y;
    const int tid = threadIdx.x;
    const int row_in_blk = tid >> 3;
    const int sub = tid & 7;
    const int row = kb * 32 + row_in_blk;

    alignas(16) __shared__ _Float16 zs[MaxB][rank];
    __shared__ float cs[MaxB][2];

    for (int idx = tid; idx < tokens * rank; idx += 256) {
        const int t = idx / rank;
        const int c = idx % rank;
        const size_t job = size_t(s) * tokens + t;
        zs[t][c] = static_cast<_Float16>(projected[job * rank + c]);
    }
    if (tid < tokens * 2) {
        const int t = tid >> 1;
        const int k = tid & 1;
        const size_t job = size_t(s) * tokens + t;
        cs[t][k] = msg_coeff[job * 2 + k];
    }
    lds_sync();

    const uint4 g = reinterpret_cast<const uint4 *>(gain_f16 + (size_t(s) * width + row) * rank)[sub];
    const uint4 f = reinterpret_cast<const uint4 *>(forget_f16 + (size_t(s) * width + row) * rank)[sub];

    #pragma unroll
    for (int t = 0; t < MaxB; ++t) {
        if (t < tokens) {
            const uint4 z = reinterpret_cast<const uint4 *>(zs[t])[sub];
            float gv = fdot2_u4(g, z, 0.0f);
            float fv = fdot2_u4(f, z, 0.0f);
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) {
                gv += __shfl_xor(gv, d, 32);
                fv += __shfl_xor(fv, d, 32);
            }
            if (sub == 0) {
                const size_t job = size_t(s) * tokens + t;
                const size_t i = job * width + row;
                const float x = input[i];
                const float * bbase = bank_norm + size_t(t) * 2 * width + row;
                const float m = fmaf(cs[t][0], bbase[0], cs[t][1] * bbase[width]);
                merged[i] = fmaf(tanhf(gv), m, fmaf(-tanhf(fv), x, x));
            }
        }
    }
}

template<class W>
static int apply_wide_impl(int tokens, int stage, int use_wmma, float eps, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * msg_partial,
        const W * down, const W * gain, const W * forget, const float * norm,
        const float * inv_rms, float * projected, float * merged, float * output,
        _Float16 * out_f16, void * stream_ptr) {
    if (!valid_tokens(tokens) || (stage != 0 && stage != 1) || !(eps > 0.0f) || !input ||
            !bank_norm || !msg_coeff || !msg_partial || !down || !gain || !forget || !norm ||
            !inv_rms || !projected || !merged || (!output && !out_f16)) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const int start = stage ? 3 : 0;
    const int channels = stage ? 1 : 3;
    const int jobs = tokens * channels;
    if constexpr (std::is_same_v<W, _Float16>) {
        if (tokens <= 8) {
            project_inputs_batch_f16<<<dim3(rank, channels), 96, 0, stream>>>(
                tokens, start, input, inv_rms, msg_partial, down, projected);
            if (const int error = hipGetLastError()) return error;
            merge_batch_f16<<<dim3(width / 32, channels), 256, 0, stream>>>(
                tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
            if (const int error = hipGetLastError()) return error;
            norm_output<<<jobs, 192, 0, stream>>>(tokens, start * tokens, eps, merged, norm, output, out_f16);
            return hipGetLastError();
        }
    }
    const bool wmma_active = (use_wmma & 1) && tokens > 4;
    const bool shared_in = ((use_wmma & 2) != 0) && (stage == 0) && wmma_active && (tokens >= 128);
    const bool in_f16 = ((use_wmma & 4) != 0) && wmma_active && (tokens >= 128) && !output && out_f16;
    static const int lc_m32_s1 = []() {
    #if defined(_WIN32)
        char buf[16]{};
        size_t len = 0;
        return (getenv_s(&len, buf, sizeof(buf), "INKLING_LC_M32_S1") == 0 && buf[0]) ? std::atoi(buf) : 1;
    #else
        const char * env = std::getenv("INKLING_LC_M32_S1");
        return (env && env[0]) ? std::atoi(env) : 1;
    #endif
    }();
    if (wmma_active) {
        if (tokens >= 128) {
            if (shared_in && in_f16) {
                project_inputs_wide_wmma_m64_n64<W, true, true><<<dim3(channels, 1, (tokens + 63) / 64), 256, 0, stream>>>(
                    tokens, start, input, inv_rms, msg_partial, down, projected);
            } else if (shared_in) {
                project_inputs_wide_wmma_m64_n64<W, true, false><<<dim3(channels, 1, (tokens + 63) / 64), 256, 0, stream>>>(
                    tokens, start, input, inv_rms, msg_partial, down, projected);
            } else if (stage == 1 && lc_m32_s1 > 0) {
                if (in_f16) {
                    project_inputs_wide_wmma_m32_n32<W, true><<<dim3(rank / 32, channels, (tokens + 31) / 32), 128, 0, stream>>>(
                        tokens, start, input, inv_rms, msg_partial, down, projected);
                } else {
                    project_inputs_wide_wmma_m32_n32<W, false><<<dim3(rank / 32, channels, (tokens + 31) / 32), 128, 0, stream>>>(
                        tokens, start, input, inv_rms, msg_partial, down, projected);
                }
            } else if (in_f16) {
                project_inputs_wide_wmma_m64_n64<W, false, true><<<dim3(1, channels, (tokens + 63) / 64), 256, 0, stream>>>(
                    tokens, start, input, inv_rms, msg_partial, down, projected);
            } else {
                project_inputs_wide_wmma_m64_n64<W, false, false><<<dim3(1, channels, (tokens + 63) / 64), 256, 0, stream>>>(
                    tokens, start, input, inv_rms, msg_partial, down, projected);
            }
        } else if (tokens >= 64) {
            project_inputs_wide_wmma_m32_n32<W><<<dim3(rank / 32, channels, (tokens + 31) / 32), 128, 0, stream>>>(
                tokens, start, input, inv_rms, msg_partial, down, projected);
        } else if (channels * ((tokens + 31) / 32) >= 48) {
            project_inputs_wide_wmma_m64<W, 32><<<dim3(1, channels, (tokens + 31) / 32), 128, 0, stream>>>(
                tokens, start, input, inv_rms, msg_partial, down, projected);
        } else {
            project_inputs_wide_wmma_m64<W, 16><<<dim3(1, channels, (tokens + 15) / 16), 128, 0, stream>>>(
                tokens, start, input, inv_rms, msg_partial, down, projected);
        }
    } else {
        project_shared_normed<16, W><<<dim3(rank / waves, channels, (tokens + 15) / 16), block, 0, stream>>>(
            tokens, start, down, input, inv_rms, msg_partial, projected);
    }
    if (const int error = hipGetLastError()) return error;
    static const int lc_merged_f16 = []() {
    #if defined(_WIN32)
        char buf[16]{};
        size_t len = 0;
        return (getenv_s(&len, buf, sizeof(buf), "INKLING_LC_MERGED_F16") == 0 && buf[0]) ? std::atoi(buf) : 2;
    #else
        const char * env = std::getenv("INKLING_LC_MERGED_F16");
        return (env && env[0]) ? std::atoi(env) : 2;
    #endif
    }();
    const bool use_merged_f16 = wmma_active && tokens >= 64 && lc_merged_f16 > 0 && !output && out_f16;
    if (use_merged_f16) {
        if (lc_merged_f16 >= 2) {
            float * tile_sq = merged + size_t(start + channels) * size_t(tokens) * (width / 2);
            if constexpr (std::is_same_v<W, _Float16>) {
                if (shared_in && in_f16 && stage == 0) {
                    merge_wide_3ch_f16<<<dim3(width / 64, (tokens + 31) / 32), 128, 0, stream>>>(
                        tokens, reinterpret_cast<const _Float16 *>(input),
                        reinterpret_cast<const _Float16 *>(bank_norm), msg_coeff, projected,
                        gain, forget, reinterpret_cast<_Float16 *>(merged), tile_sq);
                    if (const int error = hipGetLastError()) return error;
                    norm_output_f16_from_sq<<<jobs, 192, 0, stream>>>(
                        tokens, start * tokens, eps, reinterpret_cast<const _Float16 *>(merged), tile_sq, norm, out_f16);
                    return hipGetLastError();
                }
            }
            if (shared_in && in_f16) {
                merge_wide_wmma_n64<W, true, true, true, true><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                    tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged, tile_sq);
            } else if (shared_in) {
                merge_wide_wmma_n64<W, true, true, true, false><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                    tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged, tile_sq);
            } else if (in_f16) {
                merge_wide_wmma_n64<W, true, true, false, true><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                    tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged, tile_sq);
            } else {
                merge_wide_wmma_n64<W, true, true, false, false><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                    tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged, tile_sq);
            }
            if (const int error = hipGetLastError()) return error;
            norm_output_f16_from_sq<<<jobs, 192, 0, stream>>>(
                tokens, start * tokens, eps, reinterpret_cast<const _Float16 *>(merged), tile_sq, norm, out_f16);
            return hipGetLastError();
        }
        if (shared_in && in_f16) {
            merge_wide_wmma_n64<W, true, false, true, true><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
        } else if (shared_in) {
            merge_wide_wmma_n64<W, true, false, true, false><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
        } else if (in_f16) {
            merge_wide_wmma_n64<W, true, false, false, true><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
        } else {
            merge_wide_wmma_n64<W, true, false, false, false><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
        }
        if (const int error = hipGetLastError()) return error;
        norm_output_f16_in<<<jobs, 192, 0, stream>>>(
            tokens, start * tokens, eps, reinterpret_cast<const _Float16 *>(merged), norm, output, out_f16);
        return hipGetLastError();
    }
    if (wmma_active && tokens >= 64) {
        if (shared_in) {
            merge_wide_wmma_n64<W, false, false, true><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
        } else {
            merge_wide_wmma_n64<W, false, false, false><<<dim3(width / 64, channels, (tokens + 63) / 64), 128, 0, stream>>>(
                tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
        }
    } else if (wmma_active) {
        merge_wide_wmma<W><<<dim3(width / 64, channels, (tokens + 31) / 32), block, 0, stream>>>(
            tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
    } else {
        merge_wide_fp32<W><<<dim3(width / waves, channels, (tokens + 63) / 64), block, 0, stream>>>(
            tokens, start, input, bank_norm, msg_coeff, projected, gain, forget, merged);
    }
    if (const int error = hipGetLastError()) return error;
    norm_output<<<jobs, 192, 0, stream>>>(tokens, start * tokens, eps, merged, norm, output, out_f16);
    return hipGetLastError();
}

} // namespace

int inkling_loop_normalize_bank(int tokens, const float * bank, float * normalized, void * stream) {
    if (!valid_tokens(tokens) || !bank || !normalized) {
        return hipErrorInvalidValue;
    }
    normalize_bank<<<tokens * 2, block, 0, static_cast<hipStream_t>(stream)>>>(bank, normalized);
    return hipGetLastError();
}

int inkling_loop_normalize_bank_f16(int tokens, const float * bank, float * normalized,
        void * normalized_f16, void * stream) {
    if (!valid_tokens(tokens) || !bank || !normalized || !normalized_f16) {
        return hipErrorInvalidValue;
    }
    normalize_bank_f16<<<tokens * 2, block, 0, static_cast<hipStream_t>(stream)>>>(
        bank, normalized, static_cast<_Float16 *>(normalized_f16));
    return hipGetLastError();
}

int inkling_loop_prepare(int tokens, int layers, const float * normalized, const float * query,
        const float * down, float * message, float * scale, float * partial, void * stream_ptr) {
    if (!valid_tokens(tokens) || layers < 1 || layers > 12 || !normalized || !query ||
            !message || !scale || (partial && !down)) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const int jobs = tokens * layers * streams;
    make_messages<<<jobs, block, 0, stream>>>(tokens, normalized, query, message, scale);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return err;
    }
    if (partial) {
        if (tokens <= 4) {
            project_messages<<<dim3(rank / waves, jobs), block, 0, stream>>>(tokens, down, message, scale, partial);
        } else {
            project_shared<true, 16><<<dim3(rank / waves, layers * streams, (tokens + 15) / 16), block, 0, stream>>>(
                tokens, 0, down, message, scale, nullptr, partial);
        }
    }
    return hipGetLastError();
}

int inkling_loop_apply(int tokens, int stage, float eps, const float * input, const float * message,
        const float * message_scale, const float * partial, const float * down, const float * gain,
        const float * forget, const float * norm, float * projected, float * merged,
        float * output, void * stream_ptr) {
    if (!valid_tokens(tokens) || (stage != 0 && stage != 1) || !(eps > 0.0f) || !input ||
            !message || (!partial && !message_scale) || !down || !gain || !forget || !norm ||
            !projected || !merged || !output) {
        return hipErrorInvalidValue;
    }
    const int offset = stage == 0 ? 0 : 3 * tokens;
    const int jobs = stage == 0 ? 3 * tokens : tokens;
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const dim3 grid(rank / waves, jobs);
    const int first_stream = offset / tokens;
    const int nstreams = jobs / tokens;
    const bool shared_weights = partial && tokens > 4;
    if (shared_weights) {
        project_shared<false, 8><<<dim3(rank / waves, nstreams, (tokens + 7) / 8), block, 0, stream>>>(
            tokens, first_stream, down, input, nullptr, partial, projected);
    } else if (partial) {
        project_inputs<true><<<grid, block, 0, stream>>>(tokens, offset, down, input,
                message, message_scale, partial, projected);
    } else {
        project_inputs<false><<<grid, block, 0, stream>>>(tokens, offset, down, input,
                message, message_scale, partial, projected);
    }
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return err;
    }
    if (shared_weights) {
        merge_shared<<<dim3(width / waves, nstreams, (tokens + 63) / 64), block, 0, stream>>>(
            tokens, first_stream, input, message, projected, gain, forget, merged);
    } else {
        merge_inputs<<<dim3(width / waves, jobs), block, 0, stream>>>(tokens, offset, input, message,
                projected, gain, forget, merged);
    }
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return err;
    }
    norm_output<<<jobs, 192, 0, stream>>>(tokens, offset, eps, merged, norm, output);
    return hipGetLastError();
}

int inkling_loop_apply_matrix(int tokens, int stage, float eps, const float * input, const float * message,
        const float * partial, const float * down, const float * gain, const float * forget, const float * norm,
        float * projected, float * merged, float * inv_rms, float * output, void * stream_ptr) {
    if (!valid_tokens(tokens) || (stage != 0 && stage != 1) || !(eps > 0.0f) || !input || !message || !partial ||
            !down || !gain || !forget || !norm || !projected || !merged || !inv_rms || !output) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const int start = stage ? 3 : 0;
    const int channels = stage ? 1 : 3;
    const int jobs = tokens * channels;
    input_norms<<<jobs, block, 0, stream>>>(input, start * tokens, inv_rms);
    if (const int error = hipGetLastError()) return error;
    project_shared_normed<16><<<dim3(rank / waves, channels, (tokens + 15) / 16), block, 0, stream>>>(
        tokens, start, down, input, inv_rms, partial, projected);
    if (const int error = hipGetLastError()) return error;
    merge_shared<<<dim3(width / waves, channels, (tokens + 63) / 64), block, 0, stream>>>(
        tokens, start, input, message, projected, gain, forget, merged);
    if (const int error = hipGetLastError()) return error;
    norm_output<<<jobs, 192, 0, stream>>>(tokens, start * tokens, eps, merged, norm, output);
    return hipGetLastError();
}

int inkling_loop_prepare_wide(int tokens, int layers, int use_wmma, const float * bank_norm,
        const float * query, const float * down, float * msg_coeff, float * msg_scale,
        float * msg_partial, void * stream_ptr) {
    return prepare_wide_impl<float>(tokens, layers, use_wmma, bank_norm, query, down,
        msg_coeff, msg_scale, msg_partial, stream_ptr);
}

int inkling_loop_apply_wide(int tokens, int stage, int use_wmma, float eps, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * msg_partial,
        const float * down, const float * gain, const float * forget, const float * norm,
        const float * inv_rms, float * projected, float * merged, float * output, void * stream_ptr) {
    return apply_wide_impl<float>(tokens, stage, use_wmma, eps, input, bank_norm, msg_coeff,
        msg_partial, down, gain, forget, norm, inv_rms, projected, merged, output, nullptr, stream_ptr);
}

int inkling_loop_prepare_wide_f16(int tokens, int layers, int use_wmma, const float * bank_norm,
        const float * query, const void * down_f16, float * msg_coeff, float * msg_scale,
        float * msg_partial, void * stream_ptr) {
    return prepare_wide_impl<_Float16>(tokens, layers, use_wmma, bank_norm, query,
        static_cast<const _Float16 *>(down_f16), msg_coeff, msg_scale, msg_partial, stream_ptr);
}

int inkling_loop_apply_wide_f16_ex(int tokens, int stage, int use_wmma, float eps, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * msg_partial,
        const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
        const float * inv_rms, float * projected, float * merged, float * output, void * out_f16,
        void * stream_ptr) {
    return apply_wide_impl<_Float16>(tokens, stage, use_wmma, eps, input, bank_norm, msg_coeff,
        msg_partial, static_cast<const _Float16 *>(down_f16), static_cast<const _Float16 *>(gain_f16),
        static_cast<const _Float16 *>(forget_f16), norm, inv_rms, projected, merged, output,
        static_cast<_Float16 *>(out_f16), stream_ptr);
}

int inkling_loop_apply_wide_f16(int tokens, int stage, int use_wmma, float eps, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * msg_partial,
        const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
        const float * inv_rms, float * projected, float * merged, float * output, void * stream_ptr) {
    return inkling_loop_apply_wide_f16_ex(tokens, stage, use_wmma, eps, input, bank_norm, msg_coeff,
        msg_partial, down_f16, gain_f16, forget_f16, norm, inv_rms, projected, merged, output,
        nullptr, stream_ptr);
}

__global__ __launch_bounds__(288) void project_inputs_verify_f16(
        int tokens, int start, const float * __restrict__ input,
        const float * __restrict__ inv_rms, const float * __restrict__ msg_partial,
        const _Float16 * __restrict__ down_f16, float * __restrict__ projected) {
    // 288 threads = 9 waves x 8 dims = 2304 exact -> 1 single uint4 weight load, parallel grid.z=ceil(B/16), 0 spills!
    const int row = blockIdx.x;
    const int s = start + blockIdx.y;
    const int t_base = int(blockIdx.z) * 16;
    const int t_cnt = min(16, tokens - t_base);
    if (t_cnt <= 0) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const uint4 * w4 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row) * 2 * width);
    const uint4 wv = w4[tid];
    __shared__ float ws[16][9];
    for (int t = 0; t < t_cnt; ++t) {
        const float4 * xp = reinterpret_cast<const float4 *>(input + (size_t(s) * tokens + (t_base + t)) * width);
        const float4 x0 = xp[tid * 2 + 0];
        const float4 x1 = xp[tid * 2 + 1];
        struct { uint2 lo, hi; } xh{pack_f4_to_h4_lc(x0), pack_f4_to_h4_lc(x1)};
        uint4 xv;
        __builtin_memcpy(&xv, &xh, 16);
        const float v = wave_sum_dpp32(fdot2_u4(wv, xv, 0.0f));
        if (lane == 0) ws[t][wave_id] = v;
    }
    lds_sync();
    if (wave_id == 0 && lane < t_cnt) {
        const size_t job = size_t(s) * tokens + (t_base + lane);
        const float s0 = (ws[lane][0] + ws[lane][1]) + (ws[lane][2] + ws[lane][3]);
        const float s1 = (ws[lane][4] + ws[lane][5]) + (ws[lane][6] + ws[lane][7]);
        projected[job * rank + row] = fmaf(inv_rms[job], (s0 + s1) + ws[lane][8], msg_partial[job * rank + row]);
    }
}

__global__ __launch_bounds__(256) void merge_verify_sq_f16(
        int tokens, int start, const float * __restrict__ input,
        const float * __restrict__ bank_norm, const float * __restrict__ msg_coeff,
        const float * __restrict__ projected, const _Float16 * __restrict__ gain_f16,
        const _Float16 * __restrict__ forget_f16, float * __restrict__ merged,
        float * __restrict__ block_sq) {
    const int kb = blockIdx.x;
    const int ch = blockIdx.y;
    const int s = start + ch;
    const int t0 = int(blockIdx.z) * 16;
    const int t_cnt = min(16, tokens - t0);
    if (t_cnt <= 0) return;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row_in_blk = tid >> 3;
    const int sub = tid & 7;
    const int row = kb * 32 + row_in_blk;

    alignas(16) __shared__ _Float16 zs[16][rank];
    __shared__ float cs[16][2];
    __shared__ float s_sq[16][33];

    for (int idx = tid; idx < t_cnt * rank; idx += 256) {
        const int t = idx / rank;
        const int c = idx % rank;
        const size_t job = size_t(s) * tokens + (t0 + t);
        zs[t][c] = static_cast<_Float16>(projected[job * rank + c]);
    }
    if (tid < t_cnt * 2) {
        const int t = tid >> 1;
        const int k = tid & 1;
        const size_t job = size_t(s) * tokens + (t0 + t);
        cs[t][k] = msg_coeff[job * 2 + k];
    }
    lds_sync();

    const uint4 g = reinterpret_cast<const uint4 *>(gain_f16 + (size_t(s) * width + row) * rank)[sub];
    const uint4 f = reinterpret_cast<const uint4 *>(forget_f16 + (size_t(s) * width + row) * rank)[sub];

    for (int t = 0; t < t_cnt; ++t) {
        const uint4 z = reinterpret_cast<const uint4 *>(zs[t])[sub];
        float gv = fdot2_u4(g, z, 0.0f);
        float fv = fdot2_u4(f, z, 0.0f);
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            gv += __shfl_xor(gv, d, 32);
            fv += __shfl_xor(fv, d, 32);
        }
        if (sub == 0) {
            const int tok = t0 + t;
            const size_t job = size_t(s) * tokens + tok;
            const size_t i = job * width + row;
            const float x = input[i];
            const float * bbase = bank_norm + size_t(tok) * 2 * width + row;
            const float m = fmaf(cs[t][0], bbase[0], cs[t][1] * bbase[width]);
            const float y = fmaf(fast_tanh_lc(gv), m, fmaf(-fast_tanh_lc(fv), x, x));
            merged[i] = y;
            s_sq[t][row_in_blk] = y * y;
        }
    }
    lds_sync();
    for (int t = wave_id; t < t_cnt; t += 8) {
        const float bsq = wave_sum_dpp32(s_sq[t][lane]);
        if (lane == 0) {
            const size_t loc_job = size_t(ch) * tokens + (t0 + t);
            block_sq[loc_job * (width / 32) + kb] = bsq;
        }
    }
}

__global__ __launch_bounds__(256) void merge_verify_sq_q8(
        int tokens, int start, const float * __restrict__ input,
        const float * __restrict__ bank_norm, const float * __restrict__ msg_coeff,
        const float * __restrict__ projected,
        const int8_t * __restrict__ gain_q8_q, const _Float16 * __restrict__ gain_q8_sc,
        const int8_t * __restrict__ forget_q8_q, const _Float16 * __restrict__ forget_q8_sc,
        float * __restrict__ merged, float * __restrict__ block_sq) {
    const int kb = blockIdx.x;
    const int ch = blockIdx.y;
    const int s = start + ch;
    const int t0 = int(blockIdx.z) * 16;
    const int t_cnt = min(16, tokens - t0);
    if (t_cnt <= 0) return;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row_in_blk = tid >> 3;
    const int sub = tid & 7;
    const int blk32 = sub >> 2;
    const int row = kb * 32 + row_in_blk;

    alignas(16) __shared__ InklingQ8Act s_zq[16][2];
    __shared__ float cs[16][2];
    __shared__ float s_sq[16][33];

    for (int qblk = wave_id; qblk < t_cnt * 2; qblk += 8) {
        const int t = qblk >> 1;
        const int b = qblk & 1;
        const size_t job = size_t(s) * tokens + (t0 + t);
        const float v = projected[job * rank + b * 32 + lane];
        inkling_quantize_wave_q8(v, s_zq[t][b], lane);
    }
    if (tid < t_cnt * 2) {
        const int t = tid >> 1;
        const int k = tid & 1;
        const size_t job = size_t(s) * tokens + (t0 + t);
        cs[t][k] = msg_coeff[job * 2 + k];
    }
    lds_sync();

    const size_t ridx = size_t(s) * width + row;
    const uint2 g = reinterpret_cast<const uint2 *>(gain_q8_q + ridx * rank)[sub];
    const uint2 f = reinterpret_cast<const uint2 *>(forget_q8_q + ridx * rank)[sub];
    const float gsc = float(gain_q8_sc[ridx * 2 + blk32]);
    const float fsc = float(forget_q8_sc[ridx * 2 + blk32]);
    const int q_off = (sub & 3) * 2;

    for (int t = 0; t < t_cnt; ++t) {
        const uint2 z = *reinterpret_cast<const uint2 *>(&s_zq[t][blk32].q[q_off]);
        const float zsc = s_zq[t][blk32].scale;
        const int32_t gd = inkling_sudot4(g.y, z.y, inkling_sudot4(g.x, z.x, 0));
        const int32_t fd = inkling_sudot4(f.y, z.y, inkling_sudot4(f.x, z.x, 0));
        float gv = float(gd) * (gsc * zsc);
        float fv = float(fd) * (fsc * zsc);
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            gv += __shfl_xor(gv, d, 32);
            fv += __shfl_xor(fv, d, 32);
        }
        if (sub == 0) {
            const int tok = t0 + t;
            const size_t job = size_t(s) * tokens + tok;
            const size_t i = job * width + row;
            const float x = input[i];
            const float * bbase = bank_norm + size_t(tok) * 2 * width + row;
            const float m = fmaf(cs[t][0], bbase[0], cs[t][1] * bbase[width]);
            const float y = fmaf(fast_tanh_lc(gv), m, fmaf(-fast_tanh_lc(fv), x, x));
            merged[i] = y;
            s_sq[t][row_in_blk] = y * y;
        }
    }
    lds_sync();
    for (int t = wave_id; t < t_cnt; t += 8) {
        const float bsq = wave_sum_dpp32(s_sq[t][lane]);
        if (lane == 0) {
            const size_t loc_job = size_t(ch) * tokens + (t0 + t);
            block_sq[loc_job * (width / 32) + kb] = bsq;
        }
    }
}

__global__ __launch_bounds__(256) void norm_output_verify_q8_from_sq(
        int tokens, int offset, float eps, const float * __restrict__ merged,
        const float * __restrict__ block_sq, const float * __restrict__ norm,
        float * __restrict__ output_f32, InklingQ8Act * __restrict__ out_q8) {
    // Grid: dim3(9, jobs) -> 9x more blocks on 84 CUs, single pass over merged, zero spills!
    const int chunk = blockIdx.x;
    const int loc_job = blockIdx.y;
    const size_t job = size_t(offset) + loc_job;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_inv;
    if (wave_id == 0) {
        const float * bsq = block_sq + size_t(loc_job) * (width / 32);
        float s = bsq[lane] + bsq[lane + 32] + (lane < 8 ? bsq[lane + 64] : 0.0f);
        s = wave_sum_dpp32(s);
        if (lane == 0) s_inv = inverse_rms(s, eps);
    }
    lds_sync();
    const float inv = s_inv;
    const int kb = chunk * 8 + wave_id;
    const int i = kb * 32 + lane;
    const float * __restrict__ y = merged + job * width;
    const float * __restrict__ g = norm + (job / tokens) * width;
    float * __restrict__ out32 = output_f32 ? (output_f32 + job * width) : nullptr;
    InklingQ8Act * __restrict__ oq = out_q8 + size_t(loc_job) * (width / 32);
    const float val = y[i] * inv * g[i];
    if (out32) out32[i] = val;
    inkling_quantize_wave_q8(val, oq[kb], lane);
}

int inkling_loop_apply_verify_q8(int tokens, int stage, float eps, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * msg_partial,
        const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
        const float * inv_rms, float * projected, float * merged, float * block_sq,
        float * output_f32, void * out_q8, void * stream_ptr) {
    if (tokens < 1 || tokens > 64 || (stage != 0 && stage != 1) || !(eps > 0.0f) || !input ||
            !bank_norm || !msg_coeff || !msg_partial || !down_f16 || !gain_f16 || !forget_f16 ||
            !norm || !inv_rms || !projected || !merged || !out_q8) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const int start = stage ? 3 : 0;
    const int channels = stage ? 1 : 3;
    const int jobs = tokens * channels;
    const int t_chunks = (tokens + 15) / 16;
    project_inputs_verify_f16<<<dim3(rank, channels, t_chunks), 288, 0, stream>>>(
        tokens, start, input, inv_rms, msg_partial, static_cast<const _Float16 *>(down_f16), projected);
    if (const int error = hipGetLastError()) return error;
    if (block_sq) {
        merge_verify_sq_f16<<<dim3(width / 32, channels, t_chunks), 256, 0, stream>>>(
            tokens, start, input, bank_norm, msg_coeff, projected,
            static_cast<const _Float16 *>(gain_f16), static_cast<const _Float16 *>(forget_f16),
            merged, block_sq);
        if (const int error = hipGetLastError()) return error;
        norm_output_verify_q8_from_sq<<<dim3(9, jobs), 256, 0, stream>>>(
            tokens, start * tokens, eps, merged, block_sq, norm, output_f32, static_cast<InklingQ8Act *>(out_q8));
        return hipGetLastError();
    }
    if (tokens <= 8) {
        merge_batch_f16<8><<<dim3(width / 32, channels), 256, 0, stream>>>(
            tokens, start, input, bank_norm, msg_coeff, projected,
            static_cast<const _Float16 *>(gain_f16), static_cast<const _Float16 *>(forget_f16), merged);
    } else if (tokens <= 16) {
        merge_batch_f16<16><<<dim3(width / 32, channels), 256, 0, stream>>>(
            tokens, start, input, bank_norm, msg_coeff, projected,
            static_cast<const _Float16 *>(gain_f16), static_cast<const _Float16 *>(forget_f16), merged);
    } else {
        merge_batch_f16<32><<<dim3(width / 32, channels), 256, 0, stream>>>(
            tokens, start, input, bank_norm, msg_coeff, projected,
            static_cast<const _Float16 *>(gain_f16), static_cast<const _Float16 *>(forget_f16), merged);
    }
    if (const int error = hipGetLastError()) return error;
    norm_output_verify_q8<<<jobs, 256, 0, stream>>>(
        tokens, start * tokens, eps, merged, norm, output_f32, static_cast<InklingQ8Act *>(out_q8));
    return hipGetLastError();
}

// Single-launch cooperative verify loop control (B <= 16): fuses project + merge_q8 + norm_q8
// Stage 0: 108 blocks x 256t (fits <=168 resident blks on 84-CU RX 7900 XT! 96x2-row shared-input proj + 108x2-tile shared-zq/bsq merge+norm!)
// Stage 1:  72 blocks x 256t (64x1-row proj + 72x1-tile merge+norm)
// Eliminates ALL 192 launches/barriers + ~32 MB merged VRAM round-trips per Verify (0 spills, ~5.9 KB LDS!)
template<int Stage>
__global__ __launch_bounds__(256) void loop_apply_verify_q8_fused(
        int tokens, float eps, const float * __restrict__ input,
        const float * __restrict__ bank_norm, const float * __restrict__ msg_coeff,
        const float * __restrict__ msg_partial, const _Float16 * __restrict__ down_f16,
        const int8_t * __restrict__ gain_q8_q, const _Float16 * __restrict__ gain_q8_sc,
        const int8_t * __restrict__ forget_q8_q, const _Float16 * __restrict__ forget_q8_sc,
        const float * __restrict__ norm, const float * __restrict__ inv_rms,
        float * __restrict__ projected, float * __restrict__ block_sq,
        float * __restrict__ output_f32, InklingQ8Act * __restrict__ out_q8,
        uint32_t * __restrict__ done_counters) {
    constexpr int start = Stage ? 3 : 0;
    constexpr int grid_blocks = Stage ? 72 : 108;
    constexpr int tiles_per_block = Stage ? 1 : 2;
    constexpr int proj_blocks = Stage ? 64 : 96;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    union LoopFusedSmem {
        float proj_red[tiles_per_block][16][9];
        float mv[tiles_per_block][16][33];
    };
    __shared__ LoopFusedSmem smem;
    alignas(16) __shared__ InklingQ8Act s_zq[16][2];
    __shared__ float cs[16][2];

    // Phase 1: Project input -> projected[s, t, row] (Stage 0 shares input load across 2 rows/block!)
    // Keeps exact 9-wave reduction order (waves 0..7 + wave 0 tail slot [8]) for bit-exact parity with project_inputs_verify_f16.
    if (int(blockIdx.x) < proj_blocks) {
        if constexpr (Stage == 0) {
            const int s = int(blockIdx.x) >> 5;
            const int row0 = (int(blockIdx.x) & 31) * 2;
            const int row1 = row0 + 1;
            const uint4 * w8_0 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row0) * 2 * width);
            const uint4 * w8_1 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row1) * 2 * width);
            const uint4 w0a = w8_0[tid];
            const uint4 w0b = w8_1[tid];
            const uint4 w1a = (tid < 32) ? w8_0[tid + 256] : uint4{0u, 0u, 0u, 0u};
            const uint4 w1b = (tid < 32) ? w8_1[tid + 256] : uint4{0u, 0u, 0u, 0u};
            for (int t = 0; t < tokens; ++t) {
                const float4 * xp = reinterpret_cast<const float4 *>(input + (size_t(s) * tokens + t) * width);
                uint4 xv0;
                {
                    struct { uint2 lo, hi; } xh{pack_f4_to_h4_lc(xp[tid * 2 + 0]), pack_f4_to_h4_lc(xp[tid * 2 + 1])};
                    __builtin_memcpy(&xv0, &xh, 16);
                }
                float d0 = wave_sum_dpp32(fdot2_u4(w0a, xv0, 0.0f));
                float d1 = wave_sum_dpp32(fdot2_u4(w0b, xv0, 0.0f));
                if (lane == 0) {
                    smem.proj_red[0][t][wave_id] = d0;
                    smem.proj_red[1][t][wave_id] = d1;
                }
                if (wave_id == 0) {
                    struct { uint2 lo, hi; } xh{pack_f4_to_h4_lc(xp[(tid + 256) * 2 + 0]), pack_f4_to_h4_lc(xp[(tid + 256) * 2 + 1])};
                    uint4 xv1;
                    __builtin_memcpy(&xv1, &xh, 16);
                    const float d0_8 = wave_sum_dpp32(fdot2_u4(w1a, xv1, 0.0f));
                    const float d1_8 = wave_sum_dpp32(fdot2_u4(w1b, xv1, 0.0f));
                    if (lane == 0) {
                        smem.proj_red[0][t][8] = d0_8;
                        smem.proj_red[1][t][8] = d1_8;
                    }
                }
            }
            lds_sync();
            if (wave_id == 0 && lane < tokens) {
                const size_t job = size_t(s) * tokens + lane;
                const float ir = inv_rms[job];
                const float s0_0 = (smem.proj_red[0][lane][0] + smem.proj_red[0][lane][1]) + (smem.proj_red[0][lane][2] + smem.proj_red[0][lane][3]);
                const float s0_1 = (smem.proj_red[0][lane][4] + smem.proj_red[0][lane][5]) + (smem.proj_red[0][lane][6] + smem.proj_red[0][lane][7]);
                const float s1_0 = (smem.proj_red[1][lane][0] + smem.proj_red[1][lane][1]) + (smem.proj_red[1][lane][2] + smem.proj_red[1][lane][3]);
                const float s1_1 = (smem.proj_red[1][lane][4] + smem.proj_red[1][lane][5]) + (smem.proj_red[1][lane][6] + smem.proj_red[1][lane][7]);
                projected[job * rank + row0] = fmaf(ir, (s0_0 + s0_1) + smem.proj_red[0][lane][8], msg_partial[job * rank + row0]);
                projected[job * rank + row1] = fmaf(ir, (s1_0 + s1_1) + smem.proj_red[1][lane][8], msg_partial[job * rank + row1]);
            }
        } else {
            const int s = 3;
            const int row = int(blockIdx.x);
            const uint4 * w8 = reinterpret_cast<const uint4 *>(down_f16 + (size_t(s) * rank + row) * 2 * width);
            const uint4 w0 = w8[tid];
            const uint4 w1 = (tid < 32) ? w8[tid + 256] : uint4{0u, 0u, 0u, 0u};
            for (int t = 0; t < tokens; ++t) {
                const float4 * xp = reinterpret_cast<const float4 *>(input + (size_t(s) * tokens + t) * width);
                uint4 xv0;
                {
                    struct { uint2 lo, hi; } xh{pack_f4_to_h4_lc(xp[tid * 2 + 0]), pack_f4_to_h4_lc(xp[tid * 2 + 1])};
                    __builtin_memcpy(&xv0, &xh, 16);
                }
                const float dot = wave_sum_dpp32(fdot2_u4(w0, xv0, 0.0f));
                if (lane == 0) smem.proj_red[0][t][wave_id] = dot;
                if (wave_id == 0) {
                    struct { uint2 lo, hi; } xh{pack_f4_to_h4_lc(xp[(tid + 256) * 2 + 0]), pack_f4_to_h4_lc(xp[(tid + 256) * 2 + 1])};
                    uint4 xv1;
                    __builtin_memcpy(&xv1, &xh, 16);
                    const float dot8 = wave_sum_dpp32(fdot2_u4(w1, xv1, 0.0f));
                    if (lane == 0) smem.proj_red[0][t][8] = dot8;
                }
            }
            lds_sync();
            if (wave_id == 0 && lane < tokens) {
                const size_t job = size_t(s) * tokens + lane;
                const float s0 = (smem.proj_red[0][lane][0] + smem.proj_red[0][lane][1]) + (smem.proj_red[0][lane][2] + smem.proj_red[0][lane][3]);
                const float s1 = (smem.proj_red[0][lane][4] + smem.proj_red[0][lane][5]) + (smem.proj_red[0][lane][6] + smem.proj_red[0][lane][7]);
                projected[job * rank + row] = fmaf(inv_rms[job], (s0 + s1) + smem.proj_red[0][lane][8], msg_partial[job * rank + row]);
            }
        }
    }

    if (!inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks))) return;

    // Phase 2: Merge with Q8 gain/forget -> keep merged in smem.mv LDS (ZERO global merged write!) + write block_sq
    const int blk = int(blockIdx.x);
    const int ch = (Stage == 0) ? (blk >= 72 ? 2 : (blk >= 36 ? 1 : 0)) : 0;
    const int kb0 = (Stage == 0) ? ((blk - ch * 36) * 2) : blk;
    const int s = start + ch;
    const int row_in_blk = tid >> 3;
    const int sub = tid & 7;
    const int blk32 = sub >> 2;
    const int q_off = (sub & 3) * 2;

    for (int qblk = wave_id; qblk < tokens * 2; qblk += 8) {
        const int t = qblk >> 1;
        const int b = qblk & 1;
        const size_t job = size_t(s) * tokens + t;
        const float v = inkling_gload(&projected[job * rank + b * 32 + lane]);
        inkling_quantize_wave_q8(v, s_zq[t][b], lane);
    }
    if (tid < tokens * 2) {
        const int t = tid >> 1;
        const int k = tid & 1;
        const size_t job = size_t(s) * tokens + t;
        cs[t][k] = msg_coeff[job * 2 + k];
    }
    lds_sync();

    #pragma unroll
    for (int ti = 0; ti < tiles_per_block; ++ti) {
        const int kb = kb0 + ti;
        const int row = kb * 32 + row_in_blk;
        const size_t ridx = size_t(s) * width + row;
        const uint2 g = reinterpret_cast<const uint2 *>(gain_q8_q + ridx * rank)[sub];
        const uint2 f = reinterpret_cast<const uint2 *>(forget_q8_q + ridx * rank)[sub];
        const float gsc = float(gain_q8_sc[ridx * 2 + blk32]);
        const float fsc = float(forget_q8_sc[ridx * 2 + blk32]);

        for (int t = 0; t < tokens; ++t) {
            const uint2 z = *reinterpret_cast<const uint2 *>(&s_zq[t][blk32].q[q_off]);
            const float zsc = s_zq[t][blk32].scale;
            const int32_t gd = inkling_sudot4(g.y, z.y, inkling_sudot4(g.x, z.x, 0));
            const int32_t fd = inkling_sudot4(f.y, z.y, inkling_sudot4(f.x, z.x, 0));
            const float gv = wave_sum_dpp8_lc(float(gd) * (gsc * zsc));
            const float fv = wave_sum_dpp8_lc(float(fd) * (fsc * zsc));
            if (sub == 0) {
                const size_t job = size_t(s) * tokens + t;
                const size_t i = job * width + row;
                const float x = input[i];
                const float * bbase = bank_norm + size_t(t) * 2 * width + row;
                const float m = fmaf(cs[t][0], bbase[0], cs[t][1] * bbase[width]);
                const float y = fmaf(fast_tanh_lc(gv), m, fmaf(-fast_tanh_lc(fv), x, x));
                smem.mv[ti][t][row_in_blk] = y;
            }
        }
    }
    lds_sync();
    #pragma unroll
    for (int ti = 0; ti < tiles_per_block; ++ti) {
        const int kb = kb0 + ti;
        for (int t = wave_id; t < tokens; t += 8) {
            const float yv = smem.mv[ti][t][lane];
            const float bsq = wave_sum_dpp32(yv * yv);
            if (lane == 0) {
                const size_t loc_job = size_t(ch) * tokens + t;
                block_sq[loc_job * (width / 32) + kb] = bsq;
            }
        }
    }

    if (!inkling_grid_barrier(&done_counters[0], &done_counters[32], uint32_t(grid_blocks))) return;

    // Phase 3: RMSNorm + Q8 quantize directly from smem.mv in LDS (0 merged VRAM reads, shared inv across both tiles!)
    for (int t = wave_id; t < tokens; t += 8) {
        const size_t loc_job = size_t(ch) * tokens + t;
        const float * bsq = block_sq + loc_job * (width / 32);
        float sq = inkling_gload(&bsq[lane]) + inkling_gload(&bsq[lane + 32]);
        if (lane < 8) sq += inkling_gload(&bsq[lane + 64]);
        const float inv = inverse_rms(wave_sum_dpp32(sq), eps);
        #pragma unroll
        for (int ti = 0; ti < tiles_per_block; ++ti) {
            const int kb = kb0 + ti;
            const int i = kb * 32 + lane;
            const float gw = norm[size_t(s) * width + i];
            const float val = smem.mv[ti][t][lane] * inv * gw;
            if (output_f32) output_f32[(size_t(s) * tokens + t) * width + i] = val;
            inkling_quantize_wave_q8(val, out_q8[loc_job * (width / 32) + kb], lane);
        }
    }
}

static int max_resident_fused_verify_ctrl(int stage) {
    static int cached[8][2]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev][stage ? 1 : 0];
    if (res > 0) return res;
    int mps = 0;
    int b = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    const hipError_t occ = stage
        ? hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, loop_apply_verify_q8_fused<1>, 256, 0)
        : hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, loop_apply_verify_q8_fused<0>, 256, 0);
    if (occ != hipSuccess) return 0;
    res = mps * b;
    return res;
}

int inkling_loop_apply_verify_q8_w(int tokens, int stage, float eps, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * msg_partial,
        const void * down_f16, const int8_t * gain_q8_q, const void * gain_q8_sc,
        const int8_t * forget_q8_q, const void * forget_q8_sc, const float * norm,
        const float * inv_rms, float * projected, float * merged, float * block_sq,
        float * output_f32, void * out_q8, void * stream_ptr) {
    if (tokens < 1 || tokens > 64 || (stage != 0 && stage != 1) || !(eps > 0.0f) || !input ||
            !bank_norm || !msg_coeff || !msg_partial || !down_f16 || !gain_q8_q || !gain_q8_sc ||
            !forget_q8_q || !forget_q8_sc || !norm || !inv_rms || !projected || !merged || !block_sq || !out_q8) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const int start = stage ? 3 : 0;
    const int channels = stage ? 1 : 3;
    const int jobs = tokens * channels;
    const int t_chunks = (tokens + 15) / 16;
    project_inputs_verify_f16<<<dim3(rank, channels, t_chunks), 288, 0, stream>>>(
        tokens, start, input, inv_rms, msg_partial, static_cast<const _Float16 *>(down_f16), projected);
    if (const int error = hipGetLastError()) return error;
    merge_verify_sq_q8<<<dim3(width / 32, channels, t_chunks), 256, 0, stream>>>(
        tokens, start, input, bank_norm, msg_coeff, projected,
        gain_q8_q, static_cast<const _Float16 *>(gain_q8_sc),
        forget_q8_q, static_cast<const _Float16 *>(forget_q8_sc),
        merged, block_sq);
    if (const int error = hipGetLastError()) return error;
    norm_output_verify_q8_from_sq<<<dim3(9, jobs), 256, 0, stream>>>(
        tokens, start * tokens, eps, merged, block_sq, norm, output_f32, static_cast<InklingQ8Act *>(out_q8));
    return hipGetLastError();
}

int inkling_loop_apply_verify_q8_w_fused(int tokens, int stage, float eps, const float * input,
        const float * bank_norm, const float * msg_coeff, const float * msg_partial,
        const void * down_f16, const int8_t * gain_q8_q, const void * gain_q8_sc,
        const int8_t * forget_q8_q, const void * forget_q8_sc, const float * norm,
        const float * inv_rms, float * projected, float * merged, float * block_sq,
        float * output_f32, void * out_q8, uint32_t * done_counters, void * stream_ptr) {
    if (done_counters && tokens >= 1 && tokens <= 16 && (stage == 0 || stage == 1) && eps > 0.0f &&
            input && bank_norm && msg_coeff && msg_partial && down_f16 && gain_q8_q && gain_q8_sc &&
            forget_q8_q && forget_q8_sc && norm && inv_rms && projected && block_sq && out_q8 &&
            (stage ? 72 : 108) <= max_resident_fused_verify_ctrl(stage)) {
        const auto stream = static_cast<hipStream_t>(stream_ptr);
        if (stage) {
            loop_apply_verify_q8_fused<1><<<72, 256, 0, stream>>>(
                tokens, eps, input, bank_norm, msg_coeff, msg_partial,
                static_cast<const _Float16 *>(down_f16),
                gain_q8_q, static_cast<const _Float16 *>(gain_q8_sc),
                forget_q8_q, static_cast<const _Float16 *>(forget_q8_sc),
                norm, inv_rms, projected, block_sq, output_f32,
                static_cast<InklingQ8Act *>(out_q8), done_counters);
        } else {
            loop_apply_verify_q8_fused<0><<<108, 256, 0, stream>>>(
                tokens, eps, input, bank_norm, msg_coeff, msg_partial,
                static_cast<const _Float16 *>(down_f16),
                gain_q8_q, static_cast<const _Float16 *>(gain_q8_sc),
                forget_q8_q, static_cast<const _Float16 *>(forget_q8_sc),
                norm, inv_rms, projected, block_sq, output_f32,
                static_cast<InklingQ8Act *>(out_q8), done_counters);
        }
        return hipGetLastError();
    }
    return inkling_loop_apply_verify_q8_w(tokens, stage, eps, input, bank_norm, msg_coeff, msg_partial,
        down_f16, gain_q8_q, gain_q8_sc, forget_q8_q, forget_q8_sc, norm, inv_rms,
        projected, merged, block_sq, output_f32, out_q8, stream_ptr);
}

int inkling_loop_prepare_decode_f16(int layers, const float * bank_norm, const void *,
        const float * query, const void * down_f16, float * msg_coeff, float * msg_scale,
        void * msg_f16, float * msg_partial, void * stream_ptr) {
    if (layers < 1 || layers > 12 || !bank_norm || !query || !down_f16 ||
            !msg_coeff || !msg_scale || !msg_f16 || !msg_partial) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    auto * m16 = static_cast<_Float16 *>(msg_f16);
    make_msg_coeff_decode_f16<<<layers * streams, 256, 0, stream>>>(
        bank_norm, query, msg_coeff, msg_scale, m16);
    if (const int error = hipGetLastError()) return error;
    project_messages_decode_f16<<<dim3(rank / 4, layers * streams), 288, 0, stream>>>(
        m16, static_cast<const _Float16 *>(down_f16), msg_scale, msg_partial);
    return hipGetLastError();
}

static int max_resident_fused_ctrl(int stage) {
    static int cached[8][2]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev][stage ? 1 : 0];
    if (res > 0) return res;
    int mps = 0;
    int b = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    const hipError_t occ = stage
        ? hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, loop_apply_fused_256<1>, 256, 0)
        : hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, loop_apply_fused_256<0>, 256, 0);
    if (occ != hipSuccess) return 0;
    res = mps * b;
    return res;
}

int inkling_loop_apply_decode_f16(int stage, float eps, const float * input, const void * input_f16,
        const float * inv_rms, const void * msg_f16, const float * msg_partial,
        const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
        float * projected, void * projected_f16, float * merged, float * block_sq,
        float * out_f32, void * out_f16, void * out_q8,
        uint32_t * done_counters, void * stream_ptr) {
    if ((stage != 0 && stage != 1) || !(eps > 0.0f) || !input || !input_f16 || !inv_rms || !msg_f16 ||
            !msg_partial || !down_f16 || !gain_f16 || !forget_f16 || !norm || !projected_f16 ||
            !merged || !block_sq || (!out_f32 && !out_f16 && !out_q8)) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    const int start = stage ? 3 : 0;
    const int channels = stage ? 1 : 3;
    auto * proj_f16 = static_cast<_Float16 *>(projected_f16);
    const auto * m16 = static_cast<const _Float16 *>(msg_f16);
    if (done_counters && (stage ? 72 : 108) <= max_resident_fused_ctrl(stage)) {
        if (stage) {
            loop_apply_fused_256<1><<<72, 256, 0, stream>>>(
                eps, input, static_cast<const _Float16 *>(input_f16), inv_rms, m16, msg_partial,
                static_cast<const _Float16 *>(down_f16), static_cast<const _Float16 *>(gain_f16),
                static_cast<const _Float16 *>(forget_f16), norm, projected, proj_f16, merged,
                block_sq, out_f32, static_cast<_Float16 *>(out_f16),
                static_cast<InklingQ8Act *>(out_q8), done_counters);
        } else {
            loop_apply_fused_256<0><<<108, 256, 0, stream>>>(
                eps, input, static_cast<const _Float16 *>(input_f16), inv_rms, m16, msg_partial,
                static_cast<const _Float16 *>(down_f16), static_cast<const _Float16 *>(gain_f16),
                static_cast<const _Float16 *>(forget_f16), norm, projected, proj_f16, merged,
                block_sq, out_f32, static_cast<_Float16 *>(out_f16),
                static_cast<InklingQ8Act *>(out_q8), done_counters);
        }
        return hipGetLastError();
    }
    project_inputs_decode_f16<<<dim3(rank, channels), 96, 0, stream>>>(
        start, static_cast<const _Float16 *>(input_f16), inv_rms, msg_partial,
        static_cast<const _Float16 *>(down_f16), projected, proj_f16);
    if (const int error = hipGetLastError()) return error;
    if (done_counters) {
        merge_and_norm_decode_f16<<<dim3(width / 32, channels), 256, 0, stream>>>(
            start, eps, input, m16, proj_f16,
            static_cast<const _Float16 *>(gain_f16), static_cast<const _Float16 *>(forget_f16),
            norm, merged, block_sq, out_f32, static_cast<_Float16 *>(out_f16),
            static_cast<InklingQ8Act *>(out_q8), done_counters);
    } else {
        merge_decode_f16<<<dim3(width / 32, channels), 256, 0, stream>>>(
            start, input, m16, proj_f16,
            static_cast<const _Float16 *>(gain_f16), static_cast<const _Float16 *>(forget_f16),
            merged, block_sq);
        if (const int error = hipGetLastError()) return error;
        norm_output_decode_q8<<<channels, 256, 0, stream>>>(
            start, eps, block_sq, merged, norm, out_f32, static_cast<_Float16 *>(out_f16),
            static_cast<InklingQ8Act *>(out_q8));
    }
    return hipGetLastError();
}

static int max_resident_ffn_read_ctrl() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0, b = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, loop_ffn_read_apply_fused_256, 576, 0) != hipSuccess) return 0;
    res = (mps * 2) * b;
    return res;
}

int inkling_loop_ffn_read_apply_decode_f16(
        const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
        int row_count, const float * ffn_read, float eps,
        const void * msg_f16, const float * msg_partial,
        const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
        float * projected, void * projected_f16, float * merged, float * block_sq,
        float * out_f32, void * out_f16, void * out_q8,
        uint32_t * done_counters, void * stream_ptr) {
    return inkling_loop_ffn_read_apply_router_decode_f16(
        r0, r1, r2, r3, r4, row_count, ffn_read, eps,
        msg_f16, msg_partial, down_f16, gain_f16, forget_f16, norm,
        projected, projected_f16, merged, block_sq, out_f32, out_f16, out_q8,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, done_counters, stream_ptr);
}

int inkling_loop_ffn_read_apply_router_decode_f16(
        const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
        int row_count, const float * ffn_read, float eps,
        const void * msg_f16, const float * msg_partial,
        const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
        float * projected, void * projected_f16, float * merged, float * block_sq,
        float * out_f32, void * out_f16, void * out_q8,
        const void * router_f16, const float * router_bias, float * router_logits,
        void * groups, float * coefficients, uint32_t * done_router,
        uint32_t * done_counters, void * stream_ptr) {
    if (!r0 || row_count < 1 || row_count > 5 || !(eps > 0.0f) || !msg_f16 || !msg_partial ||
            !down_f16 || !gain_f16 || !forget_f16 || !norm || !projected_f16 || !merged ||
            !block_sq || (!out_f32 && !out_f16 && !out_q8) || !done_counters ||
            (router_f16 && (!out_f16 || !router_bias || !router_logits || !groups || !coefficients || !done_router))) {
        return hipErrorInvalidValue;
    }
    if (72 > max_resident_ffn_read_ctrl()) return hipErrorNotSupported;
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    loop_ffn_read_apply_fused_256<<<72, 576, 0, stream>>>(
        r0, r1, r2, r3, r4, row_count, ffn_read, eps,
        static_cast<const _Float16 *>(msg_f16), msg_partial,
        static_cast<const _Float16 *>(down_f16), static_cast<const _Float16 *>(gain_f16),
        static_cast<const _Float16 *>(forget_f16), norm, projected,
        static_cast<_Float16 *>(projected_f16), merged, block_sq, out_f32,
        static_cast<_Float16 *>(out_f16), static_cast<InklingQ8Act *>(out_q8), done_counters,
        static_cast<const _Float16 *>(router_f16), router_bias, router_logits,
        static_cast<ExpertGroupLc *>(groups), coefficients, done_router);
    return hipGetLastError();
}

static int max_resident_ffn_read_router() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0, b = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, ffn_read_and_router_top8_decode_f16, 256, 0) != hipSuccess) return 0;
    res = (mps * 2) * b;
    return res;
}

int inkling_ffn_read_router_decode_f16(
        const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
        int row_count, const float * ffn_read, const float * ffn_norm, float eps,
        float * scratch_merged, float * out_f32, void * out_f16, void * out_q8,
        const void * router_f16, const float * router_bias, float * router_logits,
        void * groups, float * coefficients, uint32_t * done_router,
        uint32_t * done_counters, void * stream_ptr) {
    if (!r0 || row_count < 1 || row_count > 5 || !ffn_norm || !(eps > 0.0f) || !scratch_merged ||
            (!out_f32 && !out_f16 && !out_q8) || !done_counters ||
            (router_f16 && (!out_f16 || !router_bias || !router_logits || !groups || !coefficients || !done_router))) {
        return hipErrorInvalidValue;
    }
    if (72 > max_resident_ffn_read_router()) return hipErrorNotSupported;
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    ffn_read_and_router_top8_decode_f16<<<72, 256, 0, stream>>>(
        r0, r1, r2, r3, r4, row_count, ffn_read, ffn_norm, eps, scratch_merged,
        out_f32, static_cast<_Float16 *>(out_f16), static_cast<InklingQ8Act *>(out_q8),
        static_cast<const _Float16 *>(router_f16), router_bias, router_logits,
        static_cast<ExpertGroupLc *>(groups), coefficients, done_router, done_counters);
    return hipGetLastError();
}

static int max_resident_attn_read_ctrl(int mq) {
    static int cached[8][2]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev][mq ? 1 : 0];
    if (res > 0) return res;
    int mps = 0, b = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    const hipError_t occ = mq
        ? hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, loop_attn_read_apply_fused_256<true>, 864, 0)
        : hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, loop_attn_read_apply_fused_256<false>, 864, 0);
    if (occ != hipSuccess) return 0;
    res = (mps * 2) * b;
    return res;
}

int inkling_loop_attn_read_apply_decode_f16(
        const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
        int row_count, int multi_query, const float * attn_read, float eps,
        float * input_scratch, void * input_f16_scratch,
        const void * msg_f16, const float * msg_partial,
        const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
        float * projected, void * projected_f16, float * merged, float * block_sq,
        float * out_f32, void * out_f16, void * out_q8,
        uint32_t * done_counters, void * stream_ptr) {
    if (!r0 || row_count < 1 || row_count > 5 || !(eps > 0.0f) || !input_scratch || !input_f16_scratch ||
            !msg_f16 || !msg_partial || !down_f16 || !gain_f16 || !forget_f16 || !norm || !projected_f16 ||
            !merged || !block_sq || (!out_f32 && !out_f16 && !out_q8) || !done_counters) {
        return hipErrorInvalidValue;
    }
    const int mq = (multi_query && attn_read) ? 1 : 0;
    if (72 > max_resident_attn_read_ctrl(mq)) return hipErrorNotSupported;
    const auto stream = static_cast<hipStream_t>(stream_ptr);
    if (mq) {
        loop_attn_read_apply_fused_256<true><<<72, 864, 0, stream>>>(
            r0, r1, r2, r3, r4, row_count, attn_read, eps,
            input_scratch, static_cast<_Float16 *>(input_f16_scratch),
            static_cast<const _Float16 *>(msg_f16), msg_partial,
            static_cast<const _Float16 *>(down_f16), static_cast<const _Float16 *>(gain_f16),
            static_cast<const _Float16 *>(forget_f16), norm, projected,
            static_cast<_Float16 *>(projected_f16), merged, block_sq, out_f32,
            static_cast<_Float16 *>(out_f16), static_cast<InklingQ8Act *>(out_q8), done_counters);
    } else {
        loop_attn_read_apply_fused_256<false><<<72, 864, 0, stream>>>(
            r0, r1, r2, r3, r4, row_count, attn_read, eps,
            input_scratch, static_cast<_Float16 *>(input_f16_scratch),
            static_cast<const _Float16 *>(msg_f16), msg_partial,
            static_cast<const _Float16 *>(down_f16), static_cast<const _Float16 *>(gain_f16),
            static_cast<const _Float16 *>(forget_f16), norm, projected,
            static_cast<_Float16 *>(projected_f16), merged, block_sq, out_f32,
            static_cast<_Float16 *>(out_f16), static_cast<InklingQ8Act *>(out_q8), done_counters);
    }
    return hipGetLastError();
}
