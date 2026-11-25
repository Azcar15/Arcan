#define INKLING_DECODE_BUILD_DLL
#include "inkling_decode.h"
#include "inkling_experts.h"
#include "inkling_loop_controls.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "inkling_wmma.hip.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>

namespace {

constexpr int width = 2304;
constexpr int dim = 128;
constexpr int q_heads = 24;
constexpr int kv_heads = 8;
constexpr int q_width = q_heads * dim;
constexpr int kv_width = kv_heads * dim;
constexpr int rel_width = 16;
constexpr int window = 1024;
constexpr int vocabulary = 200058;
constexpr int visits = 48;
constexpr int draft_width = 8;
constexpr int wave = 32;
constexpr int block = 128;
constexpr int waves = block / wave;
constexpr int cache_chunk = 64;
constexpr int decode_chunk_short = 64;
constexpr int decode_chunk_long = 128;
constexpr int decode_chunk_vlong = 256;
constexpr int decode_chunk_xlong = 512;
constexpr int decode_chunk_xxlong = 1024;
constexpr int decode_chunk_threshold = 512;
constexpr int decode_chunk_vlong_threshold = 8192;
constexpr int decode_chunk_xlong_threshold = 32768;
constexpr int decode_chunk_xxlong_threshold = 65536;
constexpr int graph_levels = 16; // levels 0 (single<=64), 1..2 (chunk64), 3..6 (chunk128), 7..8 (chunk256), 9 (chunk512), 10..14 (chunk1024).

struct DecodeAttendPlan {
    int chunks;
    int chunk_size;
    int graph_level;
    int graph_chunks;
};

__host__ inline DecodeAttendPlan plan_decode_attend(int pos) {
    if (pos < decode_chunk_short) {
        return {1, decode_chunk_short, 0, 1};
    }
    if (pos < decode_chunk_threshold) {
        const int c = (pos + decode_chunk_short) / decode_chunk_short;
        int level = 1;
        while ((1 << (level + 1)) < c) ++level; // 1->4, 2->8
        return {c, decode_chunk_short, level, 1 << (level + 1)};
    }
    if (pos < 1008) {
        const int c = (pos + decode_chunk_long) / decode_chunk_long;
        return {c, decode_chunk_long, 3, 8};
    }
    if (pos < decode_chunk_vlong_threshold) {
        const int c = (pos + decode_chunk_long) / decode_chunk_long;
        int level = 4;
        while ((1 << level) < c) ++level; // 4->16, 5->32, 6->64
        return {c, decode_chunk_long, level, 1 << level};
    }
    if (pos < decode_chunk_xlong_threshold) {
        const int c = (pos + decode_chunk_vlong) / decode_chunk_vlong;
        int level = 7;
        while ((1 << (level - 1)) < c) ++level; // 7->64, 8->128
        return {c, decode_chunk_vlong, level, 1 << (level - 1)};
    }
    if (pos < decode_chunk_xxlong_threshold) {
        const int c = (pos + decode_chunk_xlong) / decode_chunk_xlong;
        return {c, decode_chunk_xlong, 9, 128};
    }
    const int c = (pos + decode_chunk_xxlong) / decode_chunk_xxlong;
    int level = 10;
    while ((1 << (level - 3)) < c) ++level; // 10->128, 11->256, 12->512, 13->1024, 14->2048
    return {c, decode_chunk_xxlong, level, 1 << (level - 3)};
}

constexpr int prefill_width = 4;
constexpr int wide_width = 2048;
constexpr int argmax_blocks = 504;
constexpr int partial_width = dim + 2;
constexpr float epsilon = 1e-6f;
constexpr float scale_attn = 0.08838834764831845f;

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

using Half2 = _Float16 __attribute__((ext_vector_type(2)));

struct Q8TileRaw {
    uint4 v0, v1;
    __half sc;
};

__device__ __forceinline__ Q8TileRaw load_q8_tile_raw(const Q8Tile16 & tile, int r) {
    return {
        *reinterpret_cast<const uint4 *>(&tile.values[r][0]),
        *reinterpret_cast<const uint4 *>(&tile.values[r][4]),
        tile.scales[r]
    };
}

__device__ __forceinline__ void decode_q8_tile_raw(
        const Q8TileRaw & raw, InklingHalfFragment & a0, InklingHalfFragment & a1) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    inkling_i8x4_to_frag(raw.v0.x, sc2, a0, 0);
    inkling_i8x4_to_frag(raw.v0.y, sc2, a0, 4);
    inkling_i8x4_to_frag(raw.v0.z, sc2, a0, 8);
    inkling_i8x4_to_frag(raw.v0.w, sc2, a0, 12);
    inkling_i8x4_to_frag(raw.v1.x, sc2, a1, 0);
    inkling_i8x4_to_frag(raw.v1.y, sc2, a1, 4);
    inkling_i8x4_to_frag(raw.v1.z, sc2, a1, 8);
    inkling_i8x4_to_frag(raw.v1.w, sc2, a1, 12);
}

struct Q8TileHalfRaw {
    uint4 v;
    __half sc;
};

__device__ __forceinline__ Q8TileHalfRaw load_q8_tile_half(const Q8Tile16 & tile, int r, int half_wave) {
    return {
        *reinterpret_cast<const uint4 *>(&tile.values[r][half_wave * 4]),
        tile.scales[r]
    };
}

__device__ __forceinline__ InklingHalfFragment decode_q8_tile_half(const Q8TileHalfRaw & raw) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    InklingHalfFragment out;
    inkling_i8x4_to_frag(raw.v.x, sc2, out, 0);
    inkling_i8x4_to_frag(raw.v.y, sc2, out, 4);
    inkling_i8x4_to_frag(raw.v.z, sc2, out, 8);
    inkling_i8x4_to_frag(raw.v.w, sc2, out, 12);
    return out;
}

__device__ __forceinline__ void lds_sync() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__global__ __launch_bounds__(128) void convert_rows_f32_to_f16(
        const float * src, _Float16 * dst, int cols) {
    inkling_convert_rows_f32_to_f16_device(src, dst, cols);
}

__global__ __launch_bounds__(128) void repack_q8_dense_tiles(
        const Q8 * src, Q8Tile16 * dst, int rows, int k_blocks) {
    const int r = threadIdx.x;
    const int kb = blockIdx.x * 8 + threadIdx.y;
    if (kb >= k_blocks) return;
    const int m_tile = blockIdx.y;
    const int row = m_tile * 16 + r;
    Q8Tile16 & out = dst[size_t(m_tile) * k_blocks + kb];
    if (row < rows) {
        const Q8 & s = src[size_t(row) * k_blocks + kb];
        out.scales[r] = s.scale;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int8_t * p = &s.values[4 * w];
            out.values[r][w] = uint32_t(uint8_t(p[0]))
                | (uint32_t(uint8_t(p[1])) << 8)
                | (uint32_t(uint8_t(p[2])) << 16)
                | (uint32_t(uint8_t(p[3])) << 24);
        }
    } else {
        out.scales[r] = __float2half(0.0f);
        #pragma unroll
        for (int w = 0; w < 8; ++w) out.values[r][w] = 0;
    }
}

struct ReadRows {
    const float * row[5];
    int count;
};

struct Projection {
    const void * weights;
    const float * x;
    float * y;
    int in;
    int rows;
    int y_stride;
    const _Float16 * x_f16;
    const InklingQ8Act * x_q8;
};
struct Projections {
    Projection op[8];
    int count = 0;
    int blocks = 0;
    int tile16_blocks = 0;

    void add(const void * weights, const float * x, float * y, int in, int rows, int y_stride = 0,
            const _Float16 * x_f16 = nullptr, const InklingQ8Act * x_q8 = nullptr) {
        op[count++] = {weights, x, y, in, rows, y_stride ? y_stride : rows, x_f16, x_q8};
        blocks += (rows + waves - 1) / waves;
        tile16_blocks += (rows + 15) / 16;
    }
};

struct MultiProjection {
    Projections rows[prefill_width];
};

struct Slot {
    __half * k;
    __half * v;
    float * history;
    int capacity;
};

struct Slots {
    Slot row[visits];
};

struct UndoVisit {
    __half key[kv_width], value[kv_width];
    float k_conv[kv_width], v_conv[kv_width], attn_conv[width], ffn_conv[width];
};

struct Step {
    int token;
    int position;
};

struct InputStep {
    Step immediate;
    const Step * device;

    __device__ int token() const { return device ? device->token : immediate.token; }
    __device__ int position() const { return device ? device->position : immediate.position; }
};

struct CapturedStep {
    hipGraphExec_t graph = nullptr;
    float * logits = nullptr;
};

struct CapturedArgmax {
    hipGraphExec_t graph = nullptr;
    int32_t * out_token = nullptr;
    float * logits = nullptr;
};


constexpr int history_width = (2 * kv_width + 2 * width) * 3;

struct Scratch {
    Step graph_input;
    alignas(16) float residual[2][width];
    float prelude[width];
    float blocks[4][width];
    float input[4][width];
    float bank[2][width];
    float bank_norm[2][width];
    float msg_coeff[12][4][2];
    float msg_scale[12][4];
    float msg_partial[12][4][64];
    float rms[4];
    float rank_state[4][64];
    float merged[4][width];
    float q[q_width], k[kv_width], v[kv_width], gate[q_width];
    float r[q_heads * rel_width], sink[q_heads];
    float k_taps[kv_heads * 4], v_taps[kv_heads * 4];
    float attention[q_width];
    float attn_out[width], moe_out[width];
    float router_logits[128], weights[8];
    inkling_expert_group groups[8];
    float hidden[8 * 1152], contributions[8 * width];
    alignas(16) _Float16 bank_norm_f16[2][width];
    alignas(16) _Float16 msg_f16[12][4][width];
    alignas(16) _Float16 rank_state_f16[4][64];
    alignas(16) _Float16 input_f16[4][width];
    InklingQ8Act input_q8[4][width / 32];
    InklingQ8Act attn_q8[q_width / 32];
    InklingQ8Act hidden_q8[8][1152 / 32];
    float ctrl_sq[4][144];
    uint32_t done_o[32];
    uint32_t done_o_tile[72 * 32];
    float o_partials[8 * width];
    uint32_t done_down[32];
    uint32_t done_down_tile[72 * 32];
    uint32_t done_router[32];
    uint32_t done_ctrl[4 * 32];
    uint32_t done_attn[kv_heads * 32];
    float dr_sq[5][width / 16];
    float dr_dot[3][5][width / 16];
    float dr_gram[10][width / 16];
    float dr_out_sq[3][width / 16];
    float dr_blend[5][width];
    uint32_t mega_bar[2 * 32]; // [0] = arrive, [32] = sense (cacheline-separated)
    uint32_t mega_work[32];    // [0] = dynamic work-stealing counter
    float argmax_val[argmax_blocks];
    int32_t argmax_idx[argmax_blocks];
};

struct MegaContext {
    inkling_weights weights;
    Slots slots;
    Scratch * scratch;
    float * partial;
};

struct PrefillScratch {
    Scratch tokens[prefill_width];
    float inputs[prefill_width][width], outputs[prefill_width][width];
    float router[prefill_width][128], coefficients[prefill_width * 8];
    inkling_expert_group groups[prefill_width * 8];
    float hidden[prefill_width * 8 * 1152], contributions[prefill_width * 8 * width];
};

struct WideScratch {
    int32_t token_ids[wide_width];
    float residual[2][wide_width][width];
    float prelude[wide_width][width];
    float blocks[4][wide_width][width];
    float input[4 * wide_width][width];
    float bank[wide_width][2][width], bank_norm[wide_width][2][width];
    float msg_coeff[12 * 4 * wide_width][2];
    float msg_scale[12 * 4 * wide_width], msg_partial[12 * 4 * wide_width][64];
    float projected[4 * wide_width][64], merged[4 * wide_width][width], rms[4 * wide_width];
    float q[wide_width][q_width], k[wide_width][kv_width], v[wide_width][kv_width], gate[wide_width][q_width];
    float r[wide_width][q_heads * rel_width], sink[wide_width][q_heads];
    float k_taps[wide_width][kv_heads * 4], v_taps[wide_width][kv_heads * 4];
    float attention[wide_width][q_width], attn_out[wide_width][width];
    __half key[wide_width][kv_width], value[wide_width][kv_width];
    float outputs[wide_width][width], router[wide_width][128], coefficients[wide_width * 8];
    int ids[wide_width * 8], list[128 * wide_width], sizes[128];
    inkling_expert_group groups[4224];
    inkling_expert_tile wmma_tiles[1024];
    float hidden[wide_width * 8 * 1152], contributions[wide_width * 8 * width];
    alignas(16) _Float16 act_f16[3 * wide_width * width];
    InklingQ8Act head_q8[width / 32];
};

__device__ float wave_sum(float value) {
    #pragma unroll
    for (int delta = wave / 2; delta > 0; delta /= 2) {
        value += __shfl_down(value, delta, wave);
    }
    return value;
}

__device__ float block_sum(float value, float * shared) {
    value = wave_sum(value);
    if (threadIdx.x % wave == 0) {
        shared[threadIdx.x / wave] = value;
    }
    __syncthreads();
    const float result = (shared[0] + shared[1]) + (shared[2] + shared[3]);
    __syncthreads();
    return result;
}

__global__ void graph_input(Step * output, Step value) {
    *output = value;
}

__device__ void embed_row(const Q8 * weights, int token, const float * gamma, float * y) {
    weights += size_t(token) * (width / wave);
    __shared__ float shared[waves];
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += block) {
        const Q8 & w = weights[i / wave];
        const float x = __half2float(w.scale) * w.values[i % wave];
        sum = fmaf(x, x, sum);
        y[i] = x;
    }
    const float inv = rsqrtf(block_sum(sum, shared) / width + epsilon);
    for (int i = threadIdx.x; i < width; i += block) {
        y[i] = y[i] * inv * gamma[i];
    }
}

__global__ __launch_bounds__(block) void embed(const Q8 * weights, InputStep step, const float * gamma, float * y) {
    embed_row(weights, step.token(), gamma, y);
}

__global__ __launch_bounds__(block) void embed_wide(const Q8 * weights, const int32_t * ids,
        const float * gamma, WideScratch * scratch) {
    const int t = blockIdx.x;
    embed_row(weights, ids[t], gamma, scratch->residual[0][t]);
}

__device__ __host__ ReadRows retained_rows(const Scratch & s, int retained, const float * current) {
    ReadRows rows{};
    rows.count = retained + 1;
    for (int i = 0; i < retained; ++i) rows.row[i] = s.blocks[retained - 1 - i];
    rows.row[retained] = current;
    return rows;
}

__device__ __host__ ReadRows wide_retained_rows(const WideScratch * wide, int t, int retained,
        const float * current) {
    ReadRows rows{};
    rows.count = retained + 1;
    for (int i = 0; i < retained; ++i) rows.row[i] = wide->blocks[retained - 1 - i][t];
    rows.row[retained] = current;
    return rows;
}

// The learned query and value read operate on the same normalized rows.
// The current row is last; the remaining entries are the retained block ends.
__device__ void depth_read_row(ReadRows rows, const float * query, int query_rows,
        const float * gamma, float * destination, int output) {
    query += (query_rows == 1 ? 0 : output) * width;
    destination += output * width;
    __shared__ float shared[waves];
    float scores[5], inverse[5];
    float top = -INFINITY;
    for (int row = 0; row < rows.count; ++row) {
        const float * x = rows.row[row];
        float square = 0.0f;
        float dot = 0.0f;
        for (int i = threadIdx.x; i < width; i += block) {
            const float v = x[i];
            square = fmaf(v, v, square);
            dot = fmaf(v, query[i], dot);
        }
        inverse[row] = rsqrtf(block_sum(square, shared) / width + epsilon);
        scores[row] = block_sum(dot, shared) * inverse[row] / 48.0f;
        top = fmaxf(top, scores[row]);
    }
    float total = 0.0f;
    for (int row = 0; row < rows.count; ++row) {
        scores[row] = expf(scores[row] - top);
        total += scores[row];
    }
    for (int row = 0; row < rows.count; ++row) {
        scores[row] *= inverse[row] / total;
    }
    const float * g = gamma ? gamma + (query_rows == 1 ? 0 : output) * width : nullptr;
    float square = 0.0f;
    for (int i = threadIdx.x; i < width; i += block) {
        float value = 0.0f;
        for (int row = 0; row < rows.count; ++row) {
            value = fmaf(scores[row], rows.row[row][i], value);
        }
        destination[i] = value;
        square = fmaf(value, value, square);
    }
    if (g) {
        const float inv = rsqrtf(block_sum(square, shared) / width + epsilon);
        for (int i = threadIdx.x; i < width; i += block) {
            destination[i] = destination[i] * inv * g[i];
        }
    }
}

__global__ __launch_bounds__(block) void depth_read(ReadRows rows, const float * query, int query_rows,
        const float * gamma, float * destination) {
    depth_read_row(rows, query, query_rows, gamma, destination, blockIdx.x);
}

__device__ __forceinline__ float convolve_rows(const float * rows, const float * weights, const float * dynamic, int channel);
__device__ __forceinline__ float convolve(float current, const float * weights, float * history,
        const float * dynamic, int channels, int channel, int position);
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

__device__ __forceinline__ float wave_sum_dpp16(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xf, 0xf, true));
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 15));
#else
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) v += __shfl_xor(v, d, 32);
    return __shfl(v, 0, 32);
#endif
}

__device__ __forceinline__ float wave_sum_all(float value) {
    return wave_sum_dpp32(value);
}
__device__ __forceinline__ float conv4_ch(float r0, float r1, float r2, float r3, float4 taps,
        bool has_dyn, float4 dt);

template<class RowArray>
__device__ __forceinline__ void depth_read_softmax_and_blend(
        const RowArray & row_ptrs, int row_count, const float * query, int query_rows,
        float * out_buf, float * inv_rms_out) {
    __shared__ float shared[waves];
    __shared__ float s_inv[5];
    __shared__ float s_w[3][5];
    const int q_count = query_rows > 1 ? 3 : 1;

    for (int r = 0; r < row_count; ++r) {
        const float4 * x4 = reinterpret_cast<const float4 *>(row_ptrs[r]);
        const float4 * q0 = reinterpret_cast<const float4 *>(query);
        const float4 * q1 = q_count > 1 ? reinterpret_cast<const float4 *>(query + width) : nullptr;
        const float4 * q2 = q_count > 1 ? reinterpret_cast<const float4 *>(query + 2 * width) : nullptr;
        float square = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (int i4 = threadIdx.x; i4 < width / 4; i4 += block) {
            const float4 v = x4[i4];
            square = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, square))));
            const float4 k0 = q0[i4];
            d0 = fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, fmaf(v.w, k0.w, d0))));
            if (q_count > 1) {
                const float4 k1 = q1[i4];
                const float4 k2 = q2[i4];
                d1 = fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, fmaf(v.w, k1.w, d1))));
                d2 = fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, fmaf(v.w, k2.w, d2))));
            }
        }
        const float inv = rsqrtf(block_sum(square, shared) / width + epsilon);
        const float s0 = block_sum(d0, shared) * inv / 48.0f;
        float s1 = 0.0f, s2 = 0.0f;
        if (q_count > 1) {
            s1 = block_sum(d1, shared) * inv / 48.0f;
            s2 = block_sum(d2, shared) * inv / 48.0f;
        }
        if (threadIdx.x == 0) {
            s_inv[r] = inv;
            s_w[0][r] = s0;
            if (q_count > 1) {
                s_w[1][r] = s1;
                s_w[2][r] = s2;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 0; q < q_count; ++q) {
            float top = -INFINITY;
            for (int r = 0; r < row_count; ++r) top = fmaxf(top, s_w[q][r]);
            float total = 0.0f;
            for (int r = 0; r < row_count; ++r) {
                s_w[q][r] = expf(s_w[q][r] - top);
                total += s_w[q][r];
            }
            for (int r = 0; r < row_count; ++r) s_w[q][r] *= s_inv[r] / total;
        }
    }
    __syncthreads();

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
    for (int i4 = threadIdx.x; i4 < width / 4; i4 += block) {
        float4 v0{0.0f, 0.0f, 0.0f, 0.0f}, v1{0.0f, 0.0f, 0.0f, 0.0f}, v2{0.0f, 0.0f, 0.0f, 0.0f};
        for (int r = 0; r < row_count; ++r) {
            const float4 xr = reinterpret_cast<const float4 *>(row_ptrs[r])[i4];
            const float w0 = s_w[0][r];
            v0.x = fmaf(w0, xr.x, v0.x);
            v0.y = fmaf(w0, xr.y, v0.y);
            v0.z = fmaf(w0, xr.z, v0.z);
            v0.w = fmaf(w0, xr.w, v0.w);
            if (q_count > 1) {
                const float w1 = s_w[1][r];
                const float w2 = s_w[2][r];
                v1.x = fmaf(w1, xr.x, v1.x);
                v1.y = fmaf(w1, xr.y, v1.y);
                v1.z = fmaf(w1, xr.z, v1.z);
                v1.w = fmaf(w1, xr.w, v1.w);
                v2.x = fmaf(w2, xr.x, v2.x);
                v2.y = fmaf(w2, xr.y, v2.y);
                v2.z = fmaf(w2, xr.z, v2.z);
                v2.w = fmaf(w2, xr.w, v2.w);
            }
        }
        sq0 = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, sq0))));
        reinterpret_cast<float4 *>(out_buf)[i4] = v0;
        if (q_count > 1) {
            sq1 = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq1))));
            sq2 = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, sq2))));
            reinterpret_cast<float4 *>(out_buf + width)[i4] = v1;
            reinterpret_cast<float4 *>(out_buf + 2 * width)[i4] = v2;
        }
    }
    inv_rms_out[0] = rsqrtf(block_sum(sq0, shared) / width + epsilon);
    if (q_count > 1) {
        inv_rms_out[1] = rsqrtf(block_sum(sq1, shared) / width + epsilon);
        inv_rms_out[2] = rsqrtf(block_sum(sq2, shared) / width + epsilon);
    }
}

__device__ __forceinline__ float block_sum_256(float value, float * shared) {
    value = wave_sum(value);
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) shared[wave_id] = value;
    __syncthreads();
    const float result = ((shared[0] + shared[1]) + (shared[2] + shared[3]))
        + ((shared[4] + shared[5]) + (shared[6] + shared[7]));
    __syncthreads();
    return result;
}

template<int Threads>
__device__ __forceinline__ float sum_waves_t(const float * arr) {
    if constexpr (Threads == 128) {
        return (arr[0] + arr[1]) + (arr[2] + arr[3]);
    } else {
        return ((arr[0] + arr[1]) + (arr[2] + arr[3]))
             + ((arr[4] + arr[5]) + (arr[6] + arr[7]));
    }
}

__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_barrier();
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint2 pack_f4_to_h4(float4 v) {
    struct { _Float16 a, b, c, d; } p{
        static_cast<_Float16>(v.x), static_cast<_Float16>(v.y),
        static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)
    };
    uint2 u;
    __builtin_memcpy(&u, &p, 8);
    return u;
}

template<bool MultiQuery, int Threads, int FixedStreams = 0>
__device__ __forceinline__ void depth_read_decode_body(
        const ReadRows & rows, const float * __restrict__ query, const float * __restrict__ gamma,
        int out_streams, float * __restrict__ out_f32, _Float16 * __restrict__ out_f16,
        InklingQ8Act * __restrict__ out_q8, float * __restrict__ out_rms) {
    constexpr int n_waves = Threads >> 5;
    constexpr int iters = (width / 32) / n_waves;
    constexpr int K4 = (width / 4 + Threads - 1) / Threads;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int eff_streams = FixedStreams > 0 ? FixedStreams : out_streams;

    __shared__ float s_inv[5];
    __shared__ float s_w[MultiQuery ? 3 : 1][5];
    __shared__ float sh_sq[5][n_waves];
    __shared__ float sh_d[MultiQuery ? 3 : 1][5][n_waves];
    __shared__ float sh_out_sq[MultiQuery ? 3 : 1][n_waves];
    __shared__ float s_blend[MultiQuery ? 1 : width];

    const int row_count = rows.count;
    const float * __restrict__ p0 = rows.row[0];
    const float * __restrict__ p1 = row_count > 1 ? rows.row[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? rows.row[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? rows.row[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? rows.row[4] : p0;
    const bool direct_pass2_out = (!gamma && !out_q8);

    float inv_q[MultiQuery ? 3 : 1]{};

    if (!query) {
        const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(p0);
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i4 = threadIdx.x + k * Threads;
            if (i4 < width / 4) {
                const float4 v = x4[i4];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
                if (direct_pass2_out) {
                    if (out_f32) {
                        for (int s = 0; s < eff_streams; ++s) {
                            reinterpret_cast<float4 *>(out_f32 + size_t(s) * width)[i4] = v;
                        }
                    }
                    if (out_f16) {
                        const uint2 h4 = pack_f4_to_h4(v);
                        for (int s = 0; s < eff_streams; ++s) {
                            reinterpret_cast<uint2 *>(out_f16 + size_t(s) * width)[i4] = h4;
                        }
                    }
                }
            }
        }
        sq = wave_sum_dpp32(sq);
        if (lane == 0) sh_out_sq[0][wave_id] = sq;
        lds_barrier();
        const float tot = sum_waves_t<Threads>(sh_out_sq[0]);
        inv_q[0] = rsqrtf(tot / width + epsilon);
        if (!gamma && out_rms && threadIdx.x == 0) {
            for (int s = 0; s < eff_streams; ++s) {
                out_rms[s] = inv_q[0];
            }
        }
        if (direct_pass2_out) return;
    } else {
        const float4 * __restrict__ q0_4 = reinterpret_cast<const float4 *>(query);
        const float4 * __restrict__ q1_4 = MultiQuery ? reinterpret_cast<const float4 *>(query + width) : nullptr;
        const float4 * __restrict__ q2_4 = MultiQuery ? reinterpret_cast<const float4 *>(query + 2 * width) : nullptr;
        float4 x_buf[5][K4]{};
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            if (r < row_count) {
                const float * __restrict__ px = (r == 0) ? p0 : (r == 1) ? p1 : (r == 2) ? p2 : (r == 3) ? p3 : p4;
                const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(px);
                float square = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                #pragma unroll
                for (int k = 0; k < K4; ++k) {
                    const int i4 = threadIdx.x + k * Threads;
                    if (i4 < width / 4) {
                        const float4 v = x4[i4];
                        x_buf[r][k] = v;
                        const float4 k0 = q0_4[i4];
                        square = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, square))));
                        d0 = fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, fmaf(v.w, k0.w, d0))));
                        if constexpr (MultiQuery) {
                            const float4 k1 = q1_4[i4];
                            const float4 k2 = q2_4[i4];
                            d1 = fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, fmaf(v.w, k1.w, d1))));
                            d2 = fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, fmaf(v.w, k2.w, d2))));
                        }
                    }
                }
                square = wave_sum_dpp32(square);
                d0 = wave_sum_dpp32(d0);
                if constexpr (MultiQuery) {
                    d1 = wave_sum_dpp32(d1);
                    d2 = wave_sum_dpp32(d2);
                }
                if (lane == 0) {
                    sh_sq[r][wave_id] = square;
                    sh_d[0][r][wave_id] = d0;
                    if constexpr (MultiQuery) {
                        sh_d[1][r][wave_id] = d1;
                        sh_d[2][r][wave_id] = d2;
                    }
                }
            }
        }
        lds_barrier();
        if (threadIdx.x == 0) {
            constexpr int q_count = MultiQuery ? 3 : 1;
            for (int r = 0; r < row_count; ++r) {
                const float sq_r = sum_waves_t<Threads>(sh_sq[r]);
                const float inv = rsqrtf(sq_r / width + epsilon);
                s_inv[r] = inv;
                #pragma unroll
                for (int q = 0; q < q_count; ++q) {
                    const float dq = sum_waves_t<Threads>(sh_d[q][r]);
                    s_w[q][r] = dq * inv / 48.0f;
                }
            }
            for (int q = 0; q < q_count; ++q) {
                float top = -INFINITY;
                for (int r = 0; r < row_count; ++r) top = fmaxf(top, s_w[q][r]);
                float total = 0.0f;
                for (int r = 0; r < row_count; ++r) {
                    s_w[q][r] = expf(s_w[q][r] - top);
                    total += s_w[q][r];
                }
                for (int r = 0; r < row_count; ++r) s_w[q][r] *= s_inv[r] / total;
            }
        }
        lds_barrier();

        const float w00 = s_w[0][0];
        const float w01 = row_count > 1 ? s_w[0][1] : 0.0f;
        const float w02 = row_count > 2 ? s_w[0][2] : 0.0f;
        const float w03 = row_count > 3 ? s_w[0][3] : 0.0f;
        const float w04 = row_count > 4 ? s_w[0][4] : 0.0f;
        float w10 = 0.0f, w11 = 0.0f, w12 = 0.0f, w13 = 0.0f, w14 = 0.0f;
        float w20 = 0.0f, w21 = 0.0f, w22 = 0.0f, w23 = 0.0f, w24 = 0.0f;
        if constexpr (MultiQuery) {
            w10 = s_w[1][0]; w11 = row_count > 1 ? s_w[1][1] : 0.0f;
            w12 = row_count > 2 ? s_w[1][2] : 0.0f; w13 = row_count > 3 ? s_w[1][3] : 0.0f;
            w14 = row_count > 4 ? s_w[1][4] : 0.0f;
            w20 = s_w[2][0]; w21 = row_count > 1 ? s_w[2][1] : 0.0f;
            w22 = row_count > 2 ? s_w[2][2] : 0.0f; w23 = row_count > 3 ? s_w[2][3] : 0.0f;
            w24 = row_count > 4 ? s_w[2][4] : 0.0f;
        }

        float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i4 = threadIdx.x + k * Threads;
            if (i4 < width / 4) {
                const float4 r0 = x_buf[0][k];
                float4 a0{w00 * r0.x, w00 * r0.y, w00 * r0.z, w00 * r0.w};
                float4 a1{w10 * r0.x, w10 * r0.y, w10 * r0.z, w10 * r0.w};
                float4 a2{w20 * r0.x, w20 * r0.y, w20 * r0.z, w20 * r0.w};
                if (row_count > 1) {
                    const float4 r1 = x_buf[1][k];
                    a0 = {fmaf(w01, r1.x, a0.x), fmaf(w01, r1.y, a0.y), fmaf(w01, r1.z, a0.z), fmaf(w01, r1.w, a0.w)};
                    if constexpr (MultiQuery) {
                        a1 = {fmaf(w11, r1.x, a1.x), fmaf(w11, r1.y, a1.y), fmaf(w11, r1.z, a1.z), fmaf(w11, r1.w, a1.w)};
                        a2 = {fmaf(w21, r1.x, a2.x), fmaf(w21, r1.y, a2.y), fmaf(w21, r1.z, a2.z), fmaf(w21, r1.w, a2.w)};
                    }
                }
                if (row_count > 2) {
                    const float4 r2 = x_buf[2][k];
                    a0 = {fmaf(w02, r2.x, a0.x), fmaf(w02, r2.y, a0.y), fmaf(w02, r2.z, a0.z), fmaf(w02, r2.w, a0.w)};
                    if constexpr (MultiQuery) {
                        a1 = {fmaf(w12, r2.x, a1.x), fmaf(w12, r2.y, a1.y), fmaf(w12, r2.z, a1.z), fmaf(w12, r2.w, a1.w)};
                        a2 = {fmaf(w22, r2.x, a2.x), fmaf(w22, r2.y, a2.y), fmaf(w22, r2.z, a2.z), fmaf(w22, r2.w, a2.w)};
                    }
                }
                if (row_count > 3) {
                    const float4 r3 = x_buf[3][k];
                    a0 = {fmaf(w03, r3.x, a0.x), fmaf(w03, r3.y, a0.y), fmaf(w03, r3.z, a0.z), fmaf(w03, r3.w, a0.w)};
                    if constexpr (MultiQuery) {
                        a1 = {fmaf(w13, r3.x, a1.x), fmaf(w13, r3.y, a1.y), fmaf(w13, r3.z, a1.z), fmaf(w13, r3.w, a1.w)};
                        a2 = {fmaf(w23, r3.x, a2.x), fmaf(w23, r3.y, a2.y), fmaf(w23, r3.z, a2.z), fmaf(w23, r3.w, a2.w)};
                    }
                }
                if (row_count > 4) {
                    const float4 r4 = x_buf[4][k];
                    a0 = {fmaf(w04, r4.x, a0.x), fmaf(w04, r4.y, a0.y), fmaf(w04, r4.z, a0.z), fmaf(w04, r4.w, a0.w)};
                    if constexpr (MultiQuery) {
                        a1 = {fmaf(w14, r4.x, a1.x), fmaf(w14, r4.y, a1.y), fmaf(w14, r4.z, a1.z), fmaf(w14, r4.w, a1.w)};
                        a2 = {fmaf(w24, r4.x, a2.x), fmaf(w24, r4.y, a2.y), fmaf(w24, r4.z, a2.z), fmaf(w24, r4.w, a2.w)};
                    }
                }
                sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
                if constexpr (!MultiQuery) {
                    if (direct_pass2_out) {
                        if (out_f32) {
                            for (int s = 0; s < eff_streams; ++s) {
                                reinterpret_cast<float4 *>(out_f32 + size_t(s) * width)[i4] = a0;
                            }
                        }
                        if (out_f16) {
                            const uint2 h4 = pack_f4_to_h4(a0);
                            for (int s = 0; s < eff_streams; ++s) {
                                reinterpret_cast<uint2 *>(out_f16 + size_t(s) * width)[i4] = h4;
                            }
                        }
                    } else {
                        reinterpret_cast<float4 *>(s_blend)[i4] = a0;
                    }
                } else {
                    if (out_f32) {
                        reinterpret_cast<float4 *>(out_f32)[i4] = a0;
                        if (eff_streams > 1) reinterpret_cast<float4 *>(out_f32 + width)[i4] = a1;
                        if (eff_streams > 2) reinterpret_cast<float4 *>(out_f32 + 2 * width)[i4] = a2;
                    }
                    if (direct_pass2_out && out_f16) {
                        reinterpret_cast<uint2 *>(out_f16)[i4] = pack_f4_to_h4(a0);
                        if (eff_streams > 1) reinterpret_cast<uint2 *>(out_f16 + width)[i4] = pack_f4_to_h4(a1);
                        if (eff_streams > 2) reinterpret_cast<uint2 *>(out_f16 + 2 * width)[i4] = pack_f4_to_h4(a2);
                    }
                }
                if constexpr (MultiQuery) {
                    sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
                    sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
                }
            }
        }
        sq0 = wave_sum_dpp32(sq0);
        if constexpr (MultiQuery) {
            sq1 = wave_sum_dpp32(sq1);
            sq2 = wave_sum_dpp32(sq2);
        }
        if (lane == 0) {
            sh_out_sq[0][wave_id] = sq0;
            if constexpr (MultiQuery) {
                sh_out_sq[1][wave_id] = sq1;
                sh_out_sq[2][wave_id] = sq2;
            }
        }
        if (direct_pass2_out || !MultiQuery) {
            lds_barrier();
        } else {
            __syncthreads();
        }
        constexpr int q_count = MultiQuery ? 3 : 1;
        #pragma unroll
        for (int q = 0; q < q_count; ++q) {
            const float tot = sum_waves_t<Threads>(sh_out_sq[q]);
            inv_q[q] = rsqrtf(tot / width + epsilon);
        }
        if (!gamma && out_rms && threadIdx.x == 0) {
            for (int s = 0; s < eff_streams; ++s) {
                out_rms[s] = inv_q[MultiQuery ? s : 0];
            }
        }
        if (direct_pass2_out) return;
    }

    #pragma nounroll
    for (int it = 0; it < iters; ++it) {
        const int kb = wave_id + it * n_waves;
        const int idx = kb * 32 + lane;
        for (int s = 0; s < eff_streams; ++s) {
            float raw;
            if (!query) {
                raw = p0[idx];
            } else if constexpr (!MultiQuery) {
                raw = s_blend[idx];
            } else if (out_f32) {
                raw = out_f32[size_t(s) * width + idx];
            } else {
                const int q = MultiQuery ? s : 0;
                raw = s_w[q][0] * p0[idx];
                if (row_count > 1) raw = fmaf(s_w[q][1], p1[idx], raw);
                if (row_count > 2) raw = fmaf(s_w[q][2], p2[idx], raw);
                if (row_count > 3) raw = fmaf(s_w[q][3], p3[idx], raw);
                if (row_count > 4) raw = fmaf(s_w[q][4], p4[idx], raw);
            }
            const float inv = inv_q[MultiQuery ? s : 0];
            const float * g = gamma ? (gamma + (MultiQuery ? s * width : 0)) : nullptr;
            const float val = g ? (raw * inv * g[idx]) : raw;
            if (out_f32 && (!MultiQuery || !query || g)) out_f32[size_t(s) * width + idx] = val;
            if (out_f16) out_f16[size_t(s) * width + idx] = static_cast<_Float16>(val);
            if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(s) * (width / 32) + kb], lane);
        }
    }
}

template<bool MultiQuery>
__global__ __launch_bounds__(256) void depth_read_decode_256(
        ReadRows rows, const float * __restrict__ query, const float * __restrict__ gamma,
        int out_streams, float * __restrict__ out_f32, _Float16 * __restrict__ out_f16,
        InklingQ8Act * __restrict__ out_q8, float * __restrict__ out_rms) {
    depth_read_decode_body<MultiQuery, 256>(rows, query, gamma, out_streams, out_f32, out_f16, out_q8, out_rms);
}

__device__ __forceinline__ void attn_tail_and_ffn_read_device(
        ReadRows rows, bool new_block, const float * current_res0, float * block_dst,
        const float * attn_out, const float * attn_conv, float * attn_history,
        float * residual_next, float * undo_attn_conv, int position,
        const float * ffn_read, const float * ffn_norm,
        float * out_f32, _Float16 * out_f16, InklingQ8Act * out_q8, float * out_rms) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int i = threadIdx.x; i < width; i += block) {
        const float res0 = current_res0[i];
        if (new_block) block_dst[i] = res0;
        if (undo_attn_conv && position >= 3) {
            undo_attn_conv[i] = attn_history[(position % 3) * width + i];
        }
        const float cval = convolve(attn_out[i], attn_conv, attn_history, nullptr, width, i, position);
        residual_next[i] = new_block ? cval : (cval + res0);
    }
    __threadfence_block();
    __syncthreads();

    float inv = 0.0f;
    float * ffn_dst = out_f32 + 3 * width;
    depth_read_softmax_and_blend(rows.row, rows.count, ffn_read, 1, ffn_dst, &inv);
    __threadfence_block();
    __syncthreads();

    if (!ffn_norm && out_rms && threadIdx.x == 0) {
        out_rms[3] = inv;
    }
    for (int kb = wave_id; kb < width / 32; kb += 4) {
        const int idx = kb * 32 + lane;
        const float raw = ffn_dst[idx];
        const float val = ffn_norm ? (raw * inv * ffn_norm[idx]) : raw;
        if (ffn_norm) ffn_dst[idx] = val;
        if (out_f16) out_f16[3 * width + idx] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[3 * (width / 32) + kb], lane);
    }
}

__global__ __launch_bounds__(block) void attn_tail_and_ffn_read_decode(
        ReadRows rows, bool new_block, const float * current_res0, float * block_dst,
        const float * attn_out, const float * attn_conv, float * attn_history,
        float * residual_next, float * undo_attn_conv, InputStep step,
        const float * ffn_read, const float * ffn_norm,
        float * out_f32, _Float16 * out_f16, InklingQ8Act * out_q8, float * out_rms) {
    attn_tail_and_ffn_read_device(rows, new_block, current_res0, block_dst, attn_out, attn_conv,
        attn_history, residual_next, undo_attn_conv, step.position(), ffn_read, ffn_norm,
        out_f32, out_f16, out_q8, out_rms);
}

__global__ __launch_bounds__(256) void prepare_pass_bank_decode(
        const float * row0, const float * row1, const float * prelude,
        float * residual0, float * bank_norm, _Float16 * bank_norm_f16) {
    const int idx_b = blockIdx.x;
    const float4 * src = reinterpret_cast<const float4 *>(idx_b ? row1 : row0);
    const float4 * pre = idx_b ? reinterpret_cast<const float4 *>(prelude) : nullptr;
    float4 * res = idx_b ? reinterpret_cast<float4 *>(residual0) : nullptr;
    float4 * bn = reinterpret_cast<float4 *>(bank_norm + size_t(idx_b) * width);
    uint2 * bn16 = reinterpret_cast<uint2 *>(bank_norm_f16 + size_t(idx_b) * width);

    __shared__ float shared[8];
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = threadIdx.x;
    const float4 x0 = src[t];
    const float4 x1 = src[t + 256];
    float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, fmaf(x0.w, x0.w, 0.0f))));
    sq = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, sq))));
    float4 x2{};
    if (t < 64) {
        x2 = src[t + 512];
        sq = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x2.z, x2.z, fmaf(x2.w, x2.w, sq))));
    }
    sq = wave_sum_dpp32(sq);
    if (lane == 0) shared[wave_id] = sq;
    lds_sync();
    const float sum_sq = ((shared[0] + shared[1]) + (shared[2] + shared[3]))
                       + ((shared[4] + shared[5]) + (shared[6] + shared[7]));
    const float inv = rsqrtf(sum_sq / width + epsilon);
    auto store_one = [&](int i4, const float4 & x) {
        const float4 n{x.x * inv, x.y * inv, x.z * inv, x.w * inv};
        bn[i4] = n;
        struct { Half2 a, b; } h{
            Half2{static_cast<_Float16>(n.x), static_cast<_Float16>(n.y)},
            Half2{static_cast<_Float16>(n.z), static_cast<_Float16>(n.w)}
        };
        __builtin_memcpy(&bn16[i4], &h, 8);
        if (idx_b) res[i4] = pre[i4];
    };
    store_one(t, x0);
    store_one(t + 256, x1);
    if (t < 64) store_one(t + 512, x2);
}

__device__ void normalize_row(const float * input, const float * gamma, float * output) {
    __shared__ float shared[waves];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += block) {
        sum = fmaf(input[i], input[i], sum);
    }
    const float inv = rsqrtf(block_sum(sum, shared) / width + epsilon);
    for (int i = threadIdx.x; i < width; i += block) {
        output[i] = input[i] * inv * gamma[i];
    }
}

__global__ __launch_bounds__(block) void normalize(const float * input, const float * gamma, float * output) {
    normalize_row(input, gamma, output);
}

__device__ __forceinline__ float sum_sq_f4(float4 v) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
}

__device__ __forceinline__ float block_sum_dpp(float value, float * shared) {
    value = wave_sum_dpp32(value);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = value;
    lds_sync();
    const float result = (shared[0] + shared[1]) + (shared[2] + shared[3]);
    lds_sync();
    return result;
}

__device__ __forceinline__ float block_sum_dpp_256(float value, float * shared) {
    value = wave_sum_dpp32(value);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = value;
    lds_sync();
    const float result = ((shared[0] + shared[1]) + (shared[2] + shared[3]))
                       + ((shared[4] + shared[5]) + (shared[6] + shared[7]));
    lds_sync();
    return result;
}

__global__ __launch_bounds__(256) void depth_wide_fused(WideScratch * wide, const float * query,
        int query_rows, const float * gamma, int retained, int tokens, int streams, bool ffn,
        _Float16 * out_f16 = nullptr, bool skip_f32_out = false) {
    constexpr int T = 256;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const float * current = wide->residual[ffn ? 1 : 0][t];
    const int dst_base = ffn && !gamma ? 3 : 0;
    __shared__ float shared[8];

    if (!query) {
        const auto * x4 = reinterpret_cast<const float4 *>(current);
        float4 x_buf[3]{};
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            if (i4 < width / 4) {
                const float4 xv = x4[i4];
                x_buf[k] = xv;
                sum += sum_sq_f4(xv);
            }
        }
        const float inv = rsqrtf(block_sum_dpp_256(sum, shared) / width + epsilon);
        const bool skip_f32 = (gamma && out_f16 && skip_f32_out);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            if (i4 < width / 4) {
                const float4 x = x_buf[k];
                if (gamma) {
                    for (int s = 0; s < streams; ++s) {
                        const float4 g = reinterpret_cast<const float4 *>(
                            gamma + (query_rows > 1 ? s * width : 0))[i4];
                        const float4 nv{x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w};
                        if (!skip_f32) {
                            reinterpret_cast<float4 *>(wide->input[(dst_base + s) * tokens + t])[i4] = nv;
                        }
                        if (out_f16) {
                            reinterpret_cast<uint2 *>(out_f16 + size_t(s * tokens + t) * width)[i4] = pack_f4_to_h4(nv);
                        }
                    }
                } else {
                    for (int s = 0; s < streams; ++s) {
                        reinterpret_cast<float4 *>(wide->input[(dst_base + s) * tokens + t])[i4] = x;
                    }
                }
            }
        }
        if (!gamma && tid == 0) {
            for (int s = 0; s < streams; ++s) wide->rms[(dst_base + s) * tokens + t] = inv;
        }
        return;
    }

    const int row_count = retained + 1;
    const int q_count = query_rows > 1 ? 3 : 1;
    __shared__ float sh_sq[5][8];
    __shared__ float sh_d[3][5][8];
    __shared__ float s_w[3][5];

    const auto * q0 = reinterpret_cast<const float4 *>(query);
    const auto * q1 = q_count > 1 ? reinterpret_cast<const float4 *>(query + width) : nullptr;
    const auto * q2 = q_count > 1 ? reinterpret_cast<const float4 *>(query + 2 * width) : nullptr;

    float4 x_buf[5][3];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        if (r < row_count) {
            const auto * x4 = reinterpret_cast<const float4 *>(
                r < retained ? wide->blocks[retained - 1 - r][t] : current);
            float square = 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i4 = tid + k * T;
                if (i4 < width / 4) {
                    const float4 v = x4[i4];
                    x_buf[r][k] = v;
                    square += sum_sq_f4(v);
                    const float4 k0 = q0[i4];
                    d0 += fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, v.w * k0.w)));
                    if (q_count > 1) {
                        const float4 k1 = q1[i4];
                        const float4 k2 = q2[i4];
                        d1 += fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, v.w * k1.w)));
                        d2 += fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, v.w * k2.w)));
                    }
                }
            }
            square = wave_sum_dpp32(square);
            d0 = wave_sum_dpp32(d0);
            if (q_count > 1) {
                d1 = wave_sum_dpp32(d1);
                d2 = wave_sum_dpp32(d2);
            }
            if (lane == 0) {
                sh_sq[r][wave_id] = square;
                sh_d[0][r][wave_id] = d0;
                if (q_count > 1) {
                    sh_d[1][r][wave_id] = d1;
                    sh_d[2][r][wave_id] = d2;
                }
            }
        }
    }
    lds_sync();

    if (tid == 0) {
        float s_inv[5];
        for (int r = 0; r < row_count; ++r) {
            const float sq_sum = ((sh_sq[r][0] + sh_sq[r][1]) + (sh_sq[r][2] + sh_sq[r][3]))
                               + ((sh_sq[r][4] + sh_sq[r][5]) + (sh_sq[r][6] + sh_sq[r][7]));
            const float inv = rsqrtf(sq_sum / width + epsilon);
            s_inv[r] = inv;
            for (int q = 0; q < q_count; ++q) {
                const float d_sum = ((sh_d[q][r][0] + sh_d[q][r][1]) + (sh_d[q][r][2] + sh_d[q][r][3]))
                                  + ((sh_d[q][r][4] + sh_d[q][r][5]) + (sh_d[q][r][6] + sh_d[q][r][7]));
                s_w[q][r] = d_sum * inv / 48.0f;
            }
        }
        for (int q = 0; q < q_count; ++q) {
            float top = -INFINITY;
            for (int r = 0; r < row_count; ++r) top = fmaxf(top, s_w[q][r]);
            float total = 0.0f;
            for (int r = 0; r < row_count; ++r) {
                s_w[q][r] = expf(s_w[q][r] - top);
                total += s_w[q][r];
            }
            for (int r = 0; r < row_count; ++r) s_w[q][r] *= s_inv[r] / total;
            for (int r = row_count; r < 5; ++r) s_w[q][r] = 0.0f;
        }
    }
    lds_sync();

    const bool skip_f32 = (gamma && out_f16 && skip_f32_out);
    if (q_count == 1) {
        float4 v0_buf[3]{};
        float sq0 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            if (i4 < width / 4) {
                float4 v0{0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int r = 0; r < 5; ++r) {
                    if (r < row_count) {
                        const float4 xr = x_buf[r][k];
                        const float w0 = s_w[0][r];
                        v0.x = fmaf(w0, xr.x, v0.x);
                        v0.y = fmaf(w0, xr.y, v0.y);
                        v0.z = fmaf(w0, xr.z, v0.z);
                        v0.w = fmaf(w0, xr.w, v0.w);
                    }
                }
                v0_buf[k] = v0;
                sq0 += sum_sq_f4(v0);
                if (!gamma) {
                    for (int s = 0; s < streams; ++s) {
                        reinterpret_cast<float4 *>(wide->input[(dst_base + s) * tokens + t])[i4] = v0;
                    }
                }
            }
        }
        const float inv0 = rsqrtf(block_sum_dpp_256(sq0, shared) / width + epsilon);
        if (!gamma) {
            if (tid == 0) {
                for (int s = 0; s < streams; ++s) wide->rms[(dst_base + s) * tokens + t] = inv0;
            }
            return;
        }
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            if (i4 < width / 4) {
                const float4 v = v0_buf[k];
                const float4 g = reinterpret_cast<const float4 *>(gamma)[i4];
                const float4 nv{v.x * inv0 * g.x, v.y * inv0 * g.y, v.z * inv0 * g.z, v.w * inv0 * g.w};
                if (!skip_f32) {
                    reinterpret_cast<float4 *>(wide->input[dst_base * tokens + t])[i4] = nv;
                }
                if (out_f16) {
                    const uint2 h4 = pack_f4_to_h4(nv);
                    for (int s = 0; s < streams; ++s) {
                        reinterpret_cast<uint2 *>(out_f16 + size_t(s * tokens + t) * width)[i4] = h4;
                    }
                }
            }
        }
        return;
    }

    float4 v0_buf[3]{}, v1_buf[3]{}, v2_buf[3]{};
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i4 = tid + k * T;
        if (i4 < width / 4) {
            float4 v0{0.0f, 0.0f, 0.0f, 0.0f};
            float4 v1{0.0f, 0.0f, 0.0f, 0.0f};
            float4 v2{0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                if (r < row_count) {
                    const float4 xr = x_buf[r][k];
                    const float w0 = s_w[0][r];
                    const float w1 = s_w[1][r];
                    const float w2 = s_w[2][r];
                    v0.x = fmaf(w0, xr.x, v0.x);
                    v0.y = fmaf(w0, xr.y, v0.y);
                    v0.z = fmaf(w0, xr.z, v0.z);
                    v0.w = fmaf(w0, xr.w, v0.w);
                    v1.x = fmaf(w1, xr.x, v1.x);
                    v1.y = fmaf(w1, xr.y, v1.y);
                    v1.z = fmaf(w1, xr.z, v1.z);
                    v1.w = fmaf(w1, xr.w, v1.w);
                    v2.x = fmaf(w2, xr.x, v2.x);
                    v2.y = fmaf(w2, xr.y, v2.y);
                    v2.z = fmaf(w2, xr.z, v2.z);
                    v2.w = fmaf(w2, xr.w, v2.w);
                }
            }
            v0_buf[k] = v0;
            v1_buf[k] = v1;
            v2_buf[k] = v2;
            sq0 += sum_sq_f4(v0);
            sq1 += sum_sq_f4(v1);
            sq2 += sum_sq_f4(v2);
            if (!gamma) {
                reinterpret_cast<float4 *>(wide->input[0 * tokens + t])[i4] = v0;
                reinterpret_cast<float4 *>(wide->input[1 * tokens + t])[i4] = v1;
                reinterpret_cast<float4 *>(wide->input[2 * tokens + t])[i4] = v2;
            }
        }
    }
    sq0 = wave_sum_dpp32(sq0);
    sq1 = wave_sum_dpp32(sq1);
    sq2 = wave_sum_dpp32(sq2);
    if (lane == 0) {
        sh_sq[0][wave_id] = sq0;
        sh_sq[1][wave_id] = sq1;
        sh_sq[2][wave_id] = sq2;
    }
    lds_sync();
    const float inv0 = rsqrtf((((sh_sq[0][0] + sh_sq[0][1]) + (sh_sq[0][2] + sh_sq[0][3]))
                             + ((sh_sq[0][4] + sh_sq[0][5]) + (sh_sq[0][6] + sh_sq[0][7]))) / width + epsilon);
    const float inv1 = rsqrtf((((sh_sq[1][0] + sh_sq[1][1]) + (sh_sq[1][2] + sh_sq[1][3]))
                             + ((sh_sq[1][4] + sh_sq[1][5]) + (sh_sq[1][6] + sh_sq[1][7]))) / width + epsilon);
    const float inv2 = rsqrtf((((sh_sq[2][0] + sh_sq[2][1]) + (sh_sq[2][2] + sh_sq[2][3]))
                             + ((sh_sq[2][4] + sh_sq[2][5]) + (sh_sq[2][6] + sh_sq[2][7]))) / width + epsilon);
    if (!gamma) {
        if (tid == 0) {
            wide->rms[0 * tokens + t] = inv0;
            wide->rms[1 * tokens + t] = inv1;
            wide->rms[2 * tokens + t] = inv2;
        }
        return;
    }
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i4 = tid + k * T;
        if (i4 < width / 4) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const float inv_s = s == 0 ? inv0 : (s == 1 ? inv1 : inv2);
                const float4 v = s == 0 ? v0_buf[k] : (s == 1 ? v1_buf[k] : v2_buf[k]);
                const float4 g = reinterpret_cast<const float4 *>(gamma + s * width)[i4];
                const float4 nv{v.x * inv_s * g.x, v.y * inv_s * g.y, v.z * inv_s * g.z, v.w * inv_s * g.w};
                if (!skip_f32) {
                    reinterpret_cast<float4 *>(wide->input[s * tokens + t])[i4] = nv;
                }
                if (out_f16) {
                    reinterpret_cast<uint2 *>(out_f16 + size_t(s * tokens + t) * width)[i4] = pack_f4_to_h4(nv);
                }
            }
        }
    }
}

__device__ __forceinline__ float block_sum_dpp_192_dec(float value, float * shared) {
    value = wave_sum_dpp32(value);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = value;
    lds_sync();
    const float result = ((shared[0] + shared[1]) + (shared[2] + shared[3]))
                       + (shared[4] + shared[5]);
    lds_sync();
    return result;
}

template<bool MultiQuery, bool HasGamma>
__global__ __launch_bounds__(192) void depth_wide_fused_t(WideScratch * __restrict__ wide,
        const float * __restrict__ query, int query_rows, const float * __restrict__ gamma,
        int retained, int tokens, int streams, bool ffn,
        _Float16 * __restrict__ out_f16 = nullptr, bool skip_f32_out = false) {
    constexpr int T = 192;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave_id = tid >> 5;
    const float * __restrict__ current = wide->residual[ffn ? 1 : 0][t];
    const int dst_base = (ffn && !HasGamma) ? 3 : 0;
    __shared__ float shared[6];

    if (!query) {
        const auto * x4 = reinterpret_cast<const float4 *>(current);
        float4 x_buf[3];
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            const float4 xv = x4[i4];
            x_buf[k] = xv;
            sum += sum_sq_f4(xv);
        }
        const float inv = rsqrtf(block_sum_dpp_192_dec(sum, shared) / width + epsilon);
        const bool skip_f32 = (HasGamma && out_f16 && skip_f32_out);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            const float4 x = x_buf[k];
            if constexpr (HasGamma) {
                for (int s = 0; s < streams; ++s) {
                    const float4 g = reinterpret_cast<const float4 *>(
                        gamma + (query_rows > 1 ? s * width : 0))[i4];
                    const float4 nv{x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w};
                    if (!skip_f32) {
                        reinterpret_cast<float4 *>(wide->input[(dst_base + s) * tokens + t])[i4] = nv;
                    }
                    if (out_f16) {
                        reinterpret_cast<uint2 *>(out_f16 + size_t(s * tokens + t) * width)[i4] = pack_f4_to_h4(nv);
                    }
                }
            } else {
                for (int s = 0; s < streams; ++s) {
                    reinterpret_cast<float4 *>(wide->input[(dst_base + s) * tokens + t])[i4] = x;
                }
            }
        }
        if constexpr (!HasGamma) {
            if (tid == 0) {
                for (int s = 0; s < streams; ++s) wide->rms[(dst_base + s) * tokens + t] = inv;
            }
        }
        return;
    }

    const int row_count = retained + 1;
    __shared__ float sh_sq[5][6];
    __shared__ float sh_d[MultiQuery ? 3 : 1][5][6];
    __shared__ float s_w[MultiQuery ? 3 : 1][5];

    const auto * q0 = reinterpret_cast<const float4 *>(query);
    const auto * q1 = MultiQuery ? reinterpret_cast<const float4 *>(query + width) : nullptr;
    const auto * q2 = MultiQuery ? reinterpret_cast<const float4 *>(query + 2 * width) : nullptr;

    float4 x_buf[5][3];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        if (r < row_count) {
            const auto * x4 = reinterpret_cast<const float4 *>(
                r < retained ? wide->blocks[retained - 1 - r][t] : current);
            float square = 0.0f;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i4 = tid + k * T;
                const float4 v = x4[i4];
                x_buf[r][k] = v;
                square += sum_sq_f4(v);
                const float4 k0 = q0[i4];
                d0 += fmaf(v.x, k0.x, fmaf(v.y, k0.y, fmaf(v.z, k0.z, v.w * k0.w)));
                if constexpr (MultiQuery) {
                    const float4 k1 = q1[i4];
                    const float4 k2 = q2[i4];
                    d1 += fmaf(v.x, k1.x, fmaf(v.y, k1.y, fmaf(v.z, k1.z, v.w * k1.w)));
                    d2 += fmaf(v.x, k2.x, fmaf(v.y, k2.y, fmaf(v.z, k2.z, v.w * k2.w)));
                }
            }
            square = wave_sum_dpp32(square);
            d0 = wave_sum_dpp32(d0);
            if constexpr (MultiQuery) {
                d1 = wave_sum_dpp32(d1);
                d2 = wave_sum_dpp32(d2);
            }
            if (lane == 0) {
                sh_sq[r][wave_id] = square;
                sh_d[0][r][wave_id] = d0;
                if constexpr (MultiQuery) {
                    sh_d[1][r][wave_id] = d1;
                    sh_d[2][r][wave_id] = d2;
                }
            }
        }
    }
    lds_sync();

    if (tid == 0) {
        constexpr int q_count = MultiQuery ? 3 : 1;
        float s_inv[5];
        for (int r = 0; r < row_count; ++r) {
            const float sq_sum = ((sh_sq[r][0] + sh_sq[r][1]) + (sh_sq[r][2] + sh_sq[r][3]))
                               + (sh_sq[r][4] + sh_sq[r][5]);
            const float inv = rsqrtf(sq_sum / width + epsilon);
            s_inv[r] = inv;
            #pragma unroll
            for (int q = 0; q < q_count; ++q) {
                const float d_sum = ((sh_d[q][r][0] + sh_d[q][r][1]) + (sh_d[q][r][2] + sh_d[q][r][3]))
                                  + (sh_d[q][r][4] + sh_d[q][r][5]);
                s_w[q][r] = d_sum * inv / 48.0f;
            }
        }
        #pragma unroll
        for (int q = 0; q < q_count; ++q) {
            float top = -INFINITY;
            for (int r = 0; r < row_count; ++r) top = fmaxf(top, s_w[q][r]);
            float total = 0.0f;
            for (int r = 0; r < row_count; ++r) {
                s_w[q][r] = expf(s_w[q][r] - top);
                total += s_w[q][r];
            }
            for (int r = 0; r < row_count; ++r) s_w[q][r] *= s_inv[r] / total;
            for (int r = row_count; r < 5; ++r) s_w[q][r] = 0.0f;
        }
    }
    lds_sync();

    const bool skip_f32 = (HasGamma && out_f16 && skip_f32_out);
    if constexpr (!MultiQuery) {
        float4 v0_buf[HasGamma ? 3 : 1]{};
        float sq0 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            float4 v0{0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                if (r < row_count) {
                    const float4 xr = x_buf[r][k];
                    const float w0 = s_w[0][r];
                    v0.x = fmaf(w0, xr.x, v0.x);
                    v0.y = fmaf(w0, xr.y, v0.y);
                    v0.z = fmaf(w0, xr.z, v0.z);
                    v0.w = fmaf(w0, xr.w, v0.w);
                }
            }
            if constexpr (HasGamma) {
                v0_buf[k] = v0;
            } else {
                for (int s = 0; s < streams; ++s) {
                    reinterpret_cast<float4 *>(wide->input[(dst_base + s) * tokens + t])[i4] = v0;
                }
            }
            sq0 += sum_sq_f4(v0);
        }
        const float inv0 = rsqrtf(block_sum_dpp_192_dec(sq0, shared) / width + epsilon);
        if constexpr (!HasGamma) {
            if (tid == 0) {
                for (int s = 0; s < streams; ++s) wide->rms[(dst_base + s) * tokens + t] = inv0;
            }
            return;
        } else {
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i4 = tid + k * T;
                const float4 v = v0_buf[k];
                const float4 g = reinterpret_cast<const float4 *>(gamma)[i4];
                const float4 nv{v.x * inv0 * g.x, v.y * inv0 * g.y, v.z * inv0 * g.z, v.w * inv0 * g.w};
                if (!skip_f32) {
                    reinterpret_cast<float4 *>(wide->input[dst_base * tokens + t])[i4] = nv;
                }
                if (out_f16) {
                    const uint2 h4 = pack_f4_to_h4(nv);
                    for (int s = 0; s < streams; ++s) {
                        reinterpret_cast<uint2 *>(out_f16 + size_t(s * tokens + t) * width)[i4] = h4;
                    }
                }
            }
        }
    } else {
        float4 v0_buf[HasGamma ? 3 : 1]{};
        float4 v1_buf[HasGamma ? 3 : 1]{};
        float4 v2_buf[HasGamma ? 3 : 1]{};
        float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int i4 = tid + k * T;
            float4 v0{0.0f, 0.0f, 0.0f, 0.0f};
            float4 v1{0.0f, 0.0f, 0.0f, 0.0f};
            float4 v2{0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                if (r < row_count) {
                    const float4 xr = x_buf[r][k];
                    const float w0 = s_w[0][r];
                    const float w1 = s_w[1][r];
                    const float w2 = s_w[2][r];
                    v0.x = fmaf(w0, xr.x, v0.x);
                    v0.y = fmaf(w0, xr.y, v0.y);
                    v0.z = fmaf(w0, xr.z, v0.z);
                    v0.w = fmaf(w0, xr.w, v0.w);
                    v1.x = fmaf(w1, xr.x, v1.x);
                    v1.y = fmaf(w1, xr.y, v1.y);
                    v1.z = fmaf(w1, xr.z, v1.z);
                    v1.w = fmaf(w1, xr.w, v1.w);
                    v2.x = fmaf(w2, xr.x, v2.x);
                    v2.y = fmaf(w2, xr.y, v2.y);
                    v2.z = fmaf(w2, xr.z, v2.z);
                    v2.w = fmaf(w2, xr.w, v2.w);
                }
            }
            if constexpr (HasGamma) {
                v0_buf[k] = v0;
                v1_buf[k] = v1;
                v2_buf[k] = v2;
            } else {
                reinterpret_cast<float4 *>(wide->input[0 * tokens + t])[i4] = v0;
                reinterpret_cast<float4 *>(wide->input[1 * tokens + t])[i4] = v1;
                reinterpret_cast<float4 *>(wide->input[2 * tokens + t])[i4] = v2;
            }
            sq0 += sum_sq_f4(v0);
            sq1 += sum_sq_f4(v1);
            sq2 += sum_sq_f4(v2);
        }
        sq0 = wave_sum_dpp32(sq0);
        sq1 = wave_sum_dpp32(sq1);
        sq2 = wave_sum_dpp32(sq2);
        if (lane == 0) {
            sh_sq[0][wave_id] = sq0;
            sh_sq[1][wave_id] = sq1;
            sh_sq[2][wave_id] = sq2;
        }
        lds_sync();
        const float inv0 = rsqrtf((((sh_sq[0][0] + sh_sq[0][1]) + (sh_sq[0][2] + sh_sq[0][3]))
                                 + (sh_sq[0][4] + sh_sq[0][5])) / width + epsilon);
        const float inv1 = rsqrtf((((sh_sq[1][0] + sh_sq[1][1]) + (sh_sq[1][2] + sh_sq[1][3]))
                                 + (sh_sq[1][4] + sh_sq[1][5])) / width + epsilon);
        const float inv2 = rsqrtf((((sh_sq[2][0] + sh_sq[2][1]) + (sh_sq[2][2] + sh_sq[2][3]))
                                 + (sh_sq[2][4] + sh_sq[2][5])) / width + epsilon);
        if constexpr (!HasGamma) {
            if (tid == 0) {
                wide->rms[0 * tokens + t] = inv0;
                wide->rms[1 * tokens + t] = inv1;
                wide->rms[2 * tokens + t] = inv2;
            }
            return;
        } else {
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i4 = tid + k * T;
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const float inv_s = s == 0 ? inv0 : (s == 1 ? inv1 : inv2);
                    const float4 v = s == 0 ? v0_buf[k] : (s == 1 ? v1_buf[k] : v2_buf[k]);
                    const float4 g = reinterpret_cast<const float4 *>(gamma + s * width)[i4];
                    const float4 nv{v.x * inv_s * g.x, v.y * inv_s * g.y, v.z * inv_s * g.z, v.w * inv_s * g.w};
                    if (!skip_f32) {
                        reinterpret_cast<float4 *>(wide->input[s * tokens + t])[i4] = nv;
                    }
                    if (out_f16) {
                        reinterpret_cast<uint2 *>(out_f16 + size_t(s * tokens + t) * width)[i4] = pack_f4_to_h4(nv);
                    }
                }
            }
        }
    }
}

inline void launch_depth_wide_fused(int tokens, WideScratch * wide, const float * query,
        int query_rows, const float * gamma, int retained, int streams, bool ffn,
        _Float16 * out_f16, bool skip_f32_out, hipStream_t stream) {
    const bool mq = query_rows > 1;
    const bool hg = gamma != nullptr;
    if (mq && hg) {
        depth_wide_fused_t<true, true><<<tokens, 192, 0, stream>>>(
            wide, query, query_rows, gamma, retained, tokens, streams, ffn, out_f16, skip_f32_out);
    } else if (mq) {
        depth_wide_fused_t<true, false><<<tokens, 192, 0, stream>>>(
            wide, query, query_rows, gamma, retained, tokens, streams, ffn, out_f16, skip_f32_out);
    } else if (hg) {
        depth_wide_fused_t<false, true><<<tokens, 192, 0, stream>>>(
            wide, query, query_rows, gamma, retained, tokens, streams, ffn, out_f16, skip_f32_out);
    } else {
        depth_wide_fused_t<false, false><<<tokens, 192, 0, stream>>>(
            wide, query, query_rows, gamma, retained, tokens, streams, ffn, out_f16, skip_f32_out);
    }
}

template<int N_TILE>
__global__ __launch_bounds__(128) void gemm_q8_wmma(Projections ops, int count) {
    constexpr int K_TILE = 32;
    constexpr int LDS_STRIDE = 40;
    constexpr int NN = N_TILE / 32;
    int task = blockIdx.x;
    int op = 0;
    for (; op + 1 < ops.count; ++op) {
        const int groups = (ops.op[op].rows + 31) / 32;
        if (task < groups) break;
        task -= groups;
    }
    const Projection & p = ops.op[op];
    const int m_base = task * 32;
    const int n_base = blockIdx.y * N_TILE;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int k_blocks = p.in / K_TILE;

    alignas(16) __shared__ _Float16 As[32][LDS_STRIDE];
    alignas(16) __shared__ _Float16 Bs[N_TILE][LDS_STRIDE];

    InklingAccumulator acc[NN]{};

    for (int kb = 0; kb < k_blocks; ++kb) {
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            __half sc[4]{};
            int8_t qv[4]{};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int row = m_base + blk * 16 + wave_id + u * 4;
                if (row < p.rows) {
                    const Q8 & q = static_cast<const Q8 *>(p.weights)[size_t(row) * k_blocks + kb];
                    sc[u] = q.scale;
                    qv[u] = q.values[lane];
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                As[blk * 16 + wave_id + u * 4][lane] =
                    static_cast<_Float16>(__half2float(sc[u]) * qv[u]);
            }
        }
        #pragma unroll
        for (int blk = 0; blk < N_TILE / 16; ++blk) {
            float xv[4]{};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = n_base + blk * 16 + wave_id + u * 4;
                if (tok < count) xv[u] = p.x[size_t(tok) * p.in + kb * K_TILE + lane];
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                Bs[blk * 16 + wave_id + u * 4][lane] = static_cast<_Float16>(xv[u]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < K_TILE; ks += 16) {
            const auto a = inkling_load_frag(&As[wave_m * 16 + a_lane][ks]);
            #pragma unroll
            for (int in = 0; in < NN; ++in) {
                const auto b = inkling_load_frag(&Bs[wave_n * (NN * 16) + in * 16 + a_lane][ks]);
                acc[in] = inkling_wmma_mma(a, b, acc[in]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int tok = n_base + wave_n * (NN * 16) + in * 16 + a_lane;
        if (tok < count) {
            float * y = p.y + size_t(tok) * p.y_stride;
            const int r_base = m_base + wave_m * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r_base + 2 * i + half_wave;
                if (r < p.rows) y[r] = acc[in][i];
            }
        }
    }
}

template<int N_TILE>
__global__ __launch_bounds__(128) void gemm_q8_repacked_wmma(Projections ops, int count) {
    constexpr int K_TILE = 32;
    constexpr int NN = N_TILE / 32;
    constexpr int B_ITERS = N_TILE / 16;
    int task = blockIdx.x;
    int op = 0;
    for (; op + 1 < ops.count; ++op) {
        const int groups = (ops.op[op].rows + 31) / 32;
        if (task < groups) break;
        task -= groups;
    }
    const Projection & p = ops.op[op];
    const int n_base = blockIdx.y * N_TILE;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int m_tile = task * 2 + wave_m;
    const int m_tiles = (p.rows + 15) / 16;
    const int k_blocks = p.in / K_TILE;

    const int g = threadIdx.x >> 3;
    const int c4 = threadIdx.x & 7;

    alignas(16) __shared__ _Float16 Bs[2][N_TILE][40];

    auto load_b = [&](int kb, float4 (&xb)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int tok = n_base + b * 16 + g;
            xb[b] = tok < count
                ? *reinterpret_cast<const float4 *>(&p.x[size_t(tok) * p.in + kb * K_TILE + c4 * 4])
                : float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    };
    auto store_b = [&](int buf, const float4 (&xb)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const Half2 h0{static_cast<_Float16>(xb[b].x), static_cast<_Float16>(xb[b].y)};
            const Half2 h1{static_cast<_Float16>(xb[b].z), static_cast<_Float16>(xb[b].w)};
            struct { Half2 a, b; } pair{h0, h1};
            __builtin_memcpy(&Bs[buf][b * 16 + g][c4 * 4], &pair, 8);
        }
    };

    const bool valid_m = m_tile < m_tiles;
    const Q8Tile16 * a_tiles = static_cast<const Q8Tile16 *>(p.weights) + size_t(m_tile) * k_blocks;

    {
        float4 xb0[B_ITERS];
        load_b(0, xb0);
        store_b(0, xb0);
    }
    Q8TileRaw cur_a{};
    if (valid_m) cur_a = load_q8_tile_raw(a_tiles[0], a_lane);
    __syncthreads();

    InklingAccumulator acc[NN]{};

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const bool has_next = kb + 1 < k_blocks;

        float4 xb[B_ITERS];
        if (has_next) load_b(kb + 1, xb);
        Q8TileRaw next_a{};
        if (has_next && valid_m) next_a = load_q8_tile_raw(a_tiles[kb + 1], a_lane);

        if (valid_m) {
            InklingHalfFragment a0, a1;
            decode_q8_tile_raw(cur_a, a0, a1);
            #pragma unroll
            for (int in = 0; in < NN; ++in) {
                const int c_base = (in * 2 + wave_n) * 16;
                if (n_base + c_base < count) {
                    const auto b0 = inkling_load_frag(&Bs[cur][c_base + a_lane][0]);
                    const auto b1 = inkling_load_frag(&Bs[cur][c_base + a_lane][16]);
                    acc[in] = inkling_wmma_mma(a0, b0, acc[in]);
                    acc[in] = inkling_wmma_mma(a1, b1, acc[in]);
                }
            }
        }

        cur_a = next_a;
        if (has_next) {
            store_b(nxt, xb);
            __syncthreads();
        }
    }

    if (!valid_m) return;
    const int r_base = m_tile * 16;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int tok = n_base + (in * 2 + wave_n) * 16 + a_lane;
        if (tok < count) {
            float * y = p.y + size_t(tok) * p.y_stride;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r_base + 2 * i + half_wave;
                if (r < p.rows) y[r] = acc[in][i];
            }
        }
    }
}

template<int M_TILE, int N_TILE>
__global__ __launch_bounds__(128) void gemm_q8_repacked_wmma_f16(Projections ops, int count) {
    constexpr int K_TILE = 32;
    constexpr int BM = M_TILE / 32;
    constexpr int NN = N_TILE / 32;
    constexpr int B_ITERS = N_TILE / 32;
    int task = blockIdx.x;
    int op = 0;
    for (; op + 1 < ops.count; ++op) {
        const int groups = (ops.op[op].rows + M_TILE - 1) / M_TILE;
        if (task < groups) break;
        task -= groups;
    }
    const Projection & p = ops.op[op];
    const int n_base = blockIdx.y * N_TILE;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int m_tile_base = task * (M_TILE / 16) + wave_m * BM;
    const int m_tiles = (p.rows + 15) / 16;
    const int k_blocks = p.in / K_TILE;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 As[2][N_TILE][40];

    auto load_a = [&](int kb, uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int tok = n_base + b * 32 + tok_g;
            x[b] = tok < count
                ? *reinterpret_cast<const uint4 *>(&p.x_f16[size_t(tok) * p.in + kb * K_TILE + c8 * 8])
                : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            *reinterpret_cast<uint4 *>(&As[buf][b * 32 + tok_g][c8 * 8]) = x[b];
        }
    };

    bool valid_m[BM];
    const Q8Tile16 * a_tiles[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        const int raw_mt = m_tile_base + bm;
        valid_m[bm] = raw_mt < m_tiles;
        const int mt = raw_mt < m_tiles ? raw_mt : m_tiles - 1;
        a_tiles[bm] = static_cast<const Q8Tile16 *>(p.weights) + size_t(mt) * k_blocks;
    }

    {
        uint4 x0[B_ITERS];
        load_a(0, x0);
        store_a(0, x0);
    }
    Q8TileRaw cur_a[BM]{};
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        cur_a[bm] = load_q8_tile_raw(a_tiles[bm][0], a_lane);
    }
    __syncthreads();

    InklingAccumulator acc[BM][NN]{};

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const bool has_next = kb + 1 < k_blocks;

        uint4 x_nxt[B_ITERS]{};
        Q8TileRaw next_a[BM]{};
        if (has_next) {
            load_a(kb + 1, x_nxt);
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                next_a[bm] = load_q8_tile_raw(a_tiles[bm][kb + 1], a_lane);
            }
        }

        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            InklingHalfFragment b0, b1;
            decode_q8_tile_raw(cur_a[bm], b0, b1);
            cur_a[bm] = next_a[bm];
            #pragma unroll
            for (int in = 0; in < NN; ++in) {
                const int c_base = (in * 2 + wave_n) * 16;
                const auto a0 = inkling_load_frag(&As[cur][c_base + a_lane][0]);
                const auto a1 = inkling_load_frag(&As[cur][c_base + a_lane][16]);
                acc[bm][in] = inkling_wmma_mma(a0, b0, acc[bm][in]);
                acc[bm][in] = inkling_wmma_mma(a1, b1, acc[bm][in]);
            }
        }

        if (has_next) {
            store_a(nxt, x_nxt);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        if (!valid_m[bm]) continue;
        const int r = (m_tile_base + bm) * 16 + a_lane;
        if (r >= p.rows) continue;
        #pragma unroll
        for (int in = 0; in < NN; ++in) {
            const int c_base = (in * 2 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = n_base + c_base + 2 * i + half_wave;
                if (tok < count) {
                    p.y[size_t(tok) * p.y_stride + r] = acc[bm][in][i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 8) void gemm_q8_repacked_wmma_f16_256(Projections ops, int count) {
    constexpr int K_TILE = 32;
    constexpr int M_TILE = 128;
    constexpr int N_TILE = 128;
    constexpr int BM = 2;
    constexpr int NN = 4;
    constexpr int B_ITERS = 2;
    int task = blockIdx.x;
    int op = 0;
    for (; op + 1 < ops.count; ++op) {
        const int groups = (ops.op[op].rows + M_TILE - 1) / M_TILE;
        if (task < groups) break;
        task -= groups;
    }
    const Projection & p = ops.op[op];
    const int n_base = blockIdx.y * N_TILE;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int m_tile_base = task * 8 + wave_m * BM;
    const int m_tiles = (p.rows + 15) / 16;
    const int k_blocks = p.in / K_TILE;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 As[2][N_TILE][40];

    auto load_a = [&](int kb, uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int tok = n_base + b * 64 + tok_g;
            x[b] = tok < count
                ? *reinterpret_cast<const uint4 *>(&p.x_f16[size_t(tok) * p.in + kb * K_TILE + c8 * 8])
                : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            *reinterpret_cast<uint4 *>(&As[buf][b * 64 + tok_g][c8 * 8]) = x[b];
        }
    };

    bool valid_m[BM];
    const Q8Tile16 * a_tiles[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        const int raw_mt = m_tile_base + bm;
        valid_m[bm] = raw_mt < m_tiles;
        const int mt = raw_mt < m_tiles ? raw_mt : m_tiles - 1;
        a_tiles[bm] = static_cast<const Q8Tile16 *>(p.weights) + size_t(mt) * k_blocks;
    }

    {
        uint4 x0[B_ITERS];
        load_a(0, x0);
        store_a(0, x0);
    }
    Q8TileRaw cur_a[BM]{};
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        cur_a[bm] = load_q8_tile_raw(a_tiles[bm][0], a_lane);
    }
    __syncthreads();

    InklingAccumulator acc[BM][NN]{};

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const bool has_next = kb + 1 < k_blocks;

        uint4 x_nxt[B_ITERS]{};
        Q8TileRaw next_a[BM]{};
        if (has_next) {
            load_a(kb + 1, x_nxt);
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                next_a[bm] = load_q8_tile_raw(a_tiles[bm][kb + 1], a_lane);
            }
        }

        #pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            InklingHalfFragment b0, b1;
            decode_q8_tile_raw(cur_a[bm], b0, b1);
            cur_a[bm] = next_a[bm];
            #pragma unroll
            for (int in = 0; in < NN; ++in) {
                const int c_base = (in * 2 + wave_n) * 16;
                const auto a0 = inkling_load_frag(&As[cur][c_base + a_lane][0]);
                const auto a1 = inkling_load_frag(&As[cur][c_base + a_lane][16]);
                acc[bm][in] = inkling_wmma_mma(a0, b0, acc[bm][in]);
                acc[bm][in] = inkling_wmma_mma(a1, b1, acc[bm][in]);
            }
        }

        if (has_next) {
            store_a(nxt, x_nxt);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        if (!valid_m[bm]) continue;
        const int r = (m_tile_base + bm) * 16 + a_lane;
        if (r >= p.rows) continue;
        #pragma unroll
        for (int in = 0; in < NN; ++in) {
            const int c_base = (in * 2 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = n_base + c_base + 2 * i + half_wave;
                if (tok < count) {
                    p.y[size_t(tok) * p.y_stride + r] = acc[bm][in][i];
                }
            }
        }
    }
}

template<int N_TILE = 128>
__global__ __launch_bounds__(256, N_TILE == 256 ? 4 : 8) void gemm_q8_repacked_wmma_f16_coop(Projections ops, int count) {
    constexpr int K_TILE = 32;
    constexpr int M_TILE = 128;
    constexpr int BM = 4;
    constexpr int NN = N_TILE / 64;
    int task = blockIdx.x;
    int op = 0;
    for (; op + 1 < ops.count; ++op) {
        const int groups = (ops.op[op].rows + M_TILE - 1) / M_TILE;
        if (task < groups) break;
        task -= groups;
    }
    const Projection & p = ops.op[op];
    const _Float16 * const x_f16 = p.x_f16;
    const void * const weights = p.weights;
    float * const y_ptr = p.y;
#if defined(__HIP_DEVICE_COMPILE__)
    const int p_in = __builtin_amdgcn_readfirstlane(p.in);
    const int p_rows = __builtin_amdgcn_readfirstlane(p.rows);
    const int p_y_stride = __builtin_amdgcn_readfirstlane(p.y_stride);
#else
    const int p_in = p.in;
    const int p_rows = p.rows;
    const int p_y_stride = p.y_stride;
#endif
    const int n_base = blockIdx.y * N_TILE;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int m_tile_base = task * 8 + wave_m * BM;
    const int m_tiles = (p_rows + 15) / 16;
    const int k_blocks = p_in / K_TILE;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[4][2][16][32];
    alignas(16) __shared__ _Float16 As[N_TILE][32];

    const int tok0 = (n_base + tok_g < count) ? (n_base + tok_g) : 0;
    const int tok1 = (n_base + 64 + tok_g < count) ? (n_base + 64 + tok_g) : 0;
    const int tok2 = (NN > 2 && n_base + 128 + tok_g < count) ? (n_base + 128 + tok_g) : 0;
    const int tok3 = (NN > 2 && n_base + 192 + tok_g < count) ? (n_base + 192 + tok_g) : 0;
    const _Float16 * const x_row0 = x_f16 + size_t(tok0) * p_in + c8 * 8;
    const _Float16 * const x_row1 = x_f16 + size_t(tok1) * p_in + c8 * 8;
    const _Float16 * const x_row2 = x_f16 + size_t(tok2) * p_in + c8 * 8;
    const _Float16 * const x_row3 = x_f16 + size_t(tok3) * p_in + c8 * 8;
    const int a_col = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1, uint4 & x2, uint4 & x3) {
        const size_t k_off = size_t(kb) * K_TILE;
        x0 = *reinterpret_cast<const uint4 *>(x_row0 + k_off);
        x1 = *reinterpret_cast<const uint4 *>(x_row1 + k_off);
        if constexpr (NN > 2) {
            x2 = *reinterpret_cast<const uint4 *>(x_row2 + k_off);
            x3 = *reinterpret_cast<const uint4 *>(x_row3 + k_off);
        }
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1, const uint4 & x2, const uint4 & x3) {
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col]) = x0;
        *reinterpret_cast<uint4 *>(&As[64 + tok_g][a_col]) = x1;
        if constexpr (NN > 2) {
            *reinterpret_cast<uint4 *>(&As[128 + tok_g][a_col]) = x2;
            *reinterpret_cast<uint4 *>(&As[192 + tok_g][a_col]) = x3;
        }
    };
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col0 = ((half_wave * 2) ^ b_swz) * 8;
    const int b_col1 = ((half_wave * 2 + 1) ^ b_swz) * 8;
    auto store_b = [&](const InklingHalfFragment & frag) {
        static_assert(sizeof(InklingHalfFragment) == 32, "InklingHalfFragment must be 32 bytes");
        const char * fptr = reinterpret_cast<const char *>(&frag);
        __builtin_memcpy(&Bs[wave_n][wave_m][a_lane][b_col0], fptr, 16);
        __builtin_memcpy(&Bs[wave_n][wave_m][a_lane][b_col1], fptr + 16, 16);
    };

    const int raw_coop_mt = task * 8 + wave_id;
    const int coop_mt_clamped = raw_coop_mt < m_tiles ? raw_coop_mt : m_tiles - 1;
#if defined(__HIP_DEVICE_COMPILE__)
    const int coop_mt = __builtin_amdgcn_readfirstlane(coop_mt_clamped);
#else
    const int coop_mt = coop_mt_clamped;
#endif
    const Q8Tile16 * const b_tiles = static_cast<const Q8Tile16 *>(weights) + size_t(coop_mt) * k_blocks;

    if (k_blocks > 0) {
        uint4 x0{}, x1{}, x2{}, x3{};
        load_a(0, x0, x1, x2, x3);
        const Q8TileHalfRaw raw0 = load_q8_tile_half(b_tiles[0], a_lane, half_wave);
        store_a(x0, x1, x2, x3);
        store_b(decode_q8_tile_half(raw0));
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    const int row_a1 = (4 + wave_n) * 16 + a_lane;
    const int row_a2 = (8 + wave_n) * 16 + a_lane;
    const int row_a3 = (12 + wave_n) * 16 + a_lane;
    InklingAccumulator acc[BM][NN]{};

    auto compute_tile = [&]() {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a0 = inkling_load_frag_swz32(As, row_a0, kk);
            const auto a1 = inkling_load_frag_swz32(As, row_a1, kk);
            InklingHalfFragment a2{}, a3{};
            if constexpr (NN > 2) {
                a2 = inkling_load_frag_swz32(As, row_a2, kk);
                a3 = inkling_load_frag_swz32(As, row_a3, kk);
            }
            const auto b0 = inkling_load_frag_swz32(Bs[0][wave_m], a_lane, kk);
            const auto b1 = inkling_load_frag_swz32(Bs[1][wave_m], a_lane, kk);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            acc[0][0] = inkling_wmma_mma(a0, b0, acc[0][0]);
            acc[0][1] = inkling_wmma_mma(a1, b0, acc[0][1]);
            if constexpr (NN > 2) {
                acc[0][2] = inkling_wmma_mma(a2, b0, acc[0][2]);
                acc[0][3] = inkling_wmma_mma(a3, b0, acc[0][3]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const auto b2 = inkling_load_frag_swz32(Bs[2][wave_m], a_lane, kk);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            acc[1][0] = inkling_wmma_mma(a0, b1, acc[1][0]);
            acc[1][1] = inkling_wmma_mma(a1, b1, acc[1][1]);
            if constexpr (NN > 2) {
                acc[1][2] = inkling_wmma_mma(a2, b1, acc[1][2]);
                acc[1][3] = inkling_wmma_mma(a3, b1, acc[1][3]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            const auto b3 = inkling_load_frag_swz32(Bs[3][wave_m], a_lane, kk);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            acc[2][0] = inkling_wmma_mma(a0, b2, acc[2][0]);
            acc[2][1] = inkling_wmma_mma(a1, b2, acc[2][1]);
            if constexpr (NN > 2) {
                acc[2][2] = inkling_wmma_mma(a2, b2, acc[2][2]);
                acc[2][3] = inkling_wmma_mma(a3, b2, acc[2][3]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            acc[3][0] = inkling_wmma_mma(a0, b3, acc[3][0]);
            acc[3][1] = inkling_wmma_mma(a1, b3, acc[3][1]);
            if constexpr (NN > 2) {
                acc[3][2] = inkling_wmma_mma(a2, b3, acc[3][2]);
                acc[3][3] = inkling_wmma_mma(a3, b3, acc[3][3]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    };

    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        uint4 x_nxt0{}, x_nxt1{}, x_nxt2{}, x_nxt3{};
        load_a(kb + 1, x_nxt0, x_nxt1, x_nxt2, x_nxt3);
        const Q8TileHalfRaw raw_nxt = load_q8_tile_half(b_tiles[kb + 1], a_lane, half_wave);

        compute_tile();

        const InklingHalfFragment b_nxt = decode_q8_tile_half(raw_nxt);
        lds_sync();
        store_a(x_nxt0, x_nxt1, x_nxt2, x_nxt3);
        store_b(b_nxt);
        lds_sync();
    }
    if (k_blocks > 0) {
        compute_tile();
    }

    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        const int raw_mt = m_tile_base + bm;
        if (raw_mt >= m_tiles) continue;
        const int r = raw_mt * 16 + a_lane;
        if (r >= p_rows) continue;
        #pragma unroll
        for (int in = 0; in < NN; ++in) {
            const int c_base = (in * 4 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = n_base + c_base + 2 * i + half_wave;
                if (tok < count) {
                    y_ptr[size_t(tok) * p_y_stride + r] = acc[bm][in][i];
                }
            }
        }
    }
}

__device__ __forceinline__ void decode_q8_quarter(uint2 v, __half sc, _Float16 (&out)[8]) {
    const _Float16 h = static_cast<_Float16>(sc);
    const Half2 sc2{h, h};
    auto dec4 = [&](uint32_t raw, int off) {
        const uint32_t u = raw ^ 0x80808080u;
        const uint32_t b01 = __builtin_amdgcn_perm(0x00006464u, u, 0x04010400u);
        const uint32_t b23 = __builtin_amdgcn_perm(0x00006464u, u, 0x04030402u);
        Half2 h01, h23;
        __builtin_memcpy(&h01, &b01, 4);
        __builtin_memcpy(&h23, &b23, 4);
        constexpr Half2 neg_bias{static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
        h01 = (h01 + neg_bias) * sc2;
        h23 = (h23 + neg_bias) * sc2;
        out[off + 0] = h01[0];
        out[off + 1] = h01[1];
        out[off + 2] = h23[0];
        out[off + 3] = h23[1];
    };
    dec4(v.x, 0);
    dec4(v.y, 4);
}

__global__ __launch_bounds__(256, 8) void gemm_q8_repacked_wmma_f16_coop_64x128(Projections ops, int count) {
    constexpr int K_TILE = 32;
    constexpr int M_TILE = 64;
    constexpr int N_TILE = 128;
    constexpr int BM = 2;
    constexpr int NN = 2;
    constexpr int B_ITERS = 2;
    int task = blockIdx.x;
    int op = 0;
    for (; op + 1 < ops.count; ++op) {
        const int groups = (ops.op[op].rows + M_TILE - 1) / M_TILE;
        if (task < groups) break;
        task -= groups;
    }
    const Projection & p = ops.op[op];
    const _Float16 * const x_f16 = p.x_f16;
    const void * const weights = p.weights;
    float * const y_ptr = p.y;
#if defined(__HIP_DEVICE_COMPILE__)
    const int p_in = __builtin_amdgcn_readfirstlane(p.in);
    const int p_rows = __builtin_amdgcn_readfirstlane(p.rows);
    const int p_y_stride = __builtin_amdgcn_readfirstlane(p.y_stride);
#else
    const int p_in = p.in;
    const int p_rows = p.rows;
    const int p_y_stride = p.y_stride;
#endif
    const int n_base = blockIdx.y * N_TILE;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int m_tile_base = task * 4 + wave_m * BM;
    const int m_tiles = (p_rows + 15) / 16;
    const int k_blocks = p_in / K_TILE;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 As[N_TILE][40];
    alignas(16) __shared__ _Float16 Bs[4][16][40];

    const int tok0 = (n_base + tok_g < count) ? (n_base + tok_g) : 0;
    const int tok1 = (n_base + 64 + tok_g < count) ? (n_base + 64 + tok_g) : 0;
    const _Float16 * const x_row0 = x_f16 + size_t(tok0) * p_in + c8 * 8;
    const _Float16 * const x_row1 = x_f16 + size_t(tok1) * p_in + c8 * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1) {
        const size_t k_off = size_t(kb) * K_TILE;
        x0 = *reinterpret_cast<const uint4 *>(x_row0 + k_off);
        x1 = *reinterpret_cast<const uint4 *>(x_row1 + k_off);
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1) {
        *reinterpret_cast<uint4 *>(&As[tok_g][c8 * 8]) = x0;
        *reinterpret_cast<uint4 *>(&As[64 + tok_g][c8 * 8]) = x1;
    };

    const int coop_k8 = wave_m * 2 + half_wave;
    auto store_b = [&](const _Float16 (&h8)[8]) {
        __builtin_memcpy(&Bs[wave_n][a_lane][coop_k8 * 8], h8, 16);
    };

    const int raw_coop_mt = task * 4 + wave_n;
    const int coop_mt_clamped = raw_coop_mt < m_tiles ? raw_coop_mt : m_tiles - 1;
#if defined(__HIP_DEVICE_COMPILE__)
    const int coop_mt = __builtin_amdgcn_readfirstlane(coop_mt_clamped);
#else
    const int coop_mt = coop_mt_clamped;
#endif
    const Q8Tile16 * const b_tiles = static_cast<const Q8Tile16 *>(weights) + size_t(coop_mt) * k_blocks;
    auto load_b8 = [&](int kb, uint2 & v, __half & sc) {
        const Q8Tile16 & tw = b_tiles[kb];
        v = *reinterpret_cast<const uint2 *>(&tw.values[a_lane][coop_k8 * 2]);
        sc = tw.scales[a_lane];
    };

    if (k_blocks > 0) {
        uint4 x0, x1;
        uint2 v0;
        __half sc0;
        load_a(0, x0, x1);
        load_b8(0, v0, sc0);
        store_a(x0, x1);
        _Float16 h8[8];
        decode_q8_quarter(v0, sc0, h8);
        store_b(h8);
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    const int row_a1 = (4 + wave_n) * 16 + a_lane;
    InklingAccumulator acc[BM][NN]{};

    auto compute_tile = [&]() {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a0 = inkling_load_frag(&As[row_a0][kk]);
            const auto a1 = inkling_load_frag(&As[row_a1][kk]);
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                const auto b = inkling_load_frag(&Bs[wave_m * 2 + bm][a_lane][kk]);
                acc[bm][0] = inkling_wmma_mma(a0, b, acc[bm][0]);
                acc[bm][1] = inkling_wmma_mma(a1, b, acc[bm][1]);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
    };

    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        uint4 x_nxt0, x_nxt1;
        uint2 v_nxt;
        __half sc_nxt;
        load_a(kb + 1, x_nxt0, x_nxt1);
        load_b8(kb + 1, v_nxt, sc_nxt);

        compute_tile();

        _Float16 h8_nxt[8];
        decode_q8_quarter(v_nxt, sc_nxt, h8_nxt);
        lds_sync();
        store_a(x_nxt0, x_nxt1);
        store_b(h8_nxt);
        lds_sync();
    }
    if (k_blocks > 0) {
        compute_tile();
    }

    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        const int raw_mt = m_tile_base + bm;
        if (raw_mt >= m_tiles) continue;
        const int r = raw_mt * 16 + a_lane;
        if (r >= p_rows) continue;
        #pragma unroll
        for (int in = 0; in < NN; ++in) {
            const int c_base = (in * 4 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = n_base + c_base + 2 * i + half_wave;
                if (tok < count) {
                    y_ptr[size_t(tok) * p_y_stride + r] = acc[bm][in][i];
                }
            }
        }
    }
}

template<bool Repacked>
__global__ __launch_bounds__(block) void gemv_wide(Projections ops, int count) {
    constexpr int tile = 8;
    int task = blockIdx.x;
    int op = 0;
    for (; op + 1 < ops.count; ++op) {
        const int groups = (ops.op[op].rows + waves - 1) / waves;
        if (task < groups) break;
        task -= groups;
    }
    const Projection & p = ops.op[op];
    const int lane = threadIdx.x % wave;
    const int row = task * waves + threadIdx.x / wave;
    if (row >= p.rows) return;
    const int first = blockIdx.y * tile;
    const int tokens = min(tile, count - first);
    const int blocks = p.in / wave;
    const auto * raw_w = Repacked ? nullptr : static_cast<const Q8 *>(p.weights) + size_t(row) * blocks;
    const auto * tile_w = Repacked ? static_cast<const Q8Tile16 *>(p.weights) + size_t(row >> 4) * blocks : nullptr;
    const int tile_r = row & 15;
    const float * x[tile]{};
    float sums[tile]{};
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (t < tokens) x[t] = p.x + size_t(first + t) * p.in;
    }
    auto weight_at = [&](int kb) -> float {
        if constexpr (Repacked) {
            const Q8Tile16 & tw = tile_w[kb];
            return __half2float(tw.scales[tile_r]) * reinterpret_cast<const int8_t *>(tw.values[tile_r])[lane];
        } else {
            return __half2float(raw_w[kb].scale) * raw_w[kb].values[lane];
        }
    };
    if (tokens == tile) {
        for (int i = 0; i < blocks; ++i) {
            const float weight = weight_at(i);
            #pragma unroll
            for (int t = 0; t < tile; ++t) {
                sums[t] = fmaf(weight, x[t][i * wave + lane], sums[t]);
            }
        }
    } else {
        for (int i = 0; i < blocks; ++i) {
            const float weight = weight_at(i);
            #pragma unroll
            for (int t = 0; t < tile; ++t) {
                if (t < tokens) sums[t] = fmaf(weight, x[t][i * wave + lane], sums[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (t < tokens) {
            const float value = wave_sum(sums[t]);
            if (!lane) {
                p.y[size_t(first + t) * p.y_stride + row] = value;
            }
        }
    }
}

__device__ float q8_dot(const Q8 * weights, const float * x, int blocks, int lane) {
    float sum = 0.0f;
    for (int i = 0; i < blocks; ++i) {
        sum = fmaf(__half2float(weights[i].scale) * weights[i].values[lane], x[i * wave + lane], sum);
    }
    return wave_sum(sum);
}

__device__ float q8_tile16_dot(const Q8Tile16 * tiles, int r, const float * x, int blocks, int lane) {
    float sum = 0.0f;
    for (int i = 0; i < blocks; ++i) {
        const Q8Tile16 & tw = tiles[i];
        sum = fmaf(__half2float(tw.scales[r]) * reinterpret_cast<const int8_t *>(tw.values[r])[lane],
            x[i * wave + lane], sum);
    }
    return wave_sum(sum);
}

template<bool Repacked>
__global__ __launch_bounds__(block) void gemv_batch(Projections requests) {
    int job = blockIdx.x;
    int op = 0;
    for (; op + 1 < requests.count; ++op) {
        const int groups = (requests.op[op].rows + waves - 1) / waves;
        if (job < groups) {
            break;
        }
        job -= groups;
    }
    const Projection & p = requests.op[op];
    const int row = job * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    if (row < p.rows) {
        const int columns = p.in / wave;
        const float sum = Repacked
            ? q8_tile16_dot(static_cast<const Q8Tile16 *>(p.weights) + size_t(row >> 4) * columns,
                row & 15, p.x, columns, lane)
            : q8_dot(static_cast<const Q8 *>(p.weights) + size_t(row) * columns, p.x, columns, lane);
        if (lane == 0) {
            p.y[row] = sum;
        }
    }
}

template<int count, bool Repacked>
__global__ __launch_bounds__(block) void gemv_shared(MultiProjection requests) {
    const auto & layout = requests.rows[0];
    int job = blockIdx.x;
    int op = 0;
    for (; op + 1 < layout.count; ++op) {
        const int groups = (layout.op[op].rows + waves - 1) / waves;
        if (job < groups) break;
        job -= groups;
    }
    const auto & p = layout.op[op];
    const int row = job * waves + threadIdx.x / wave;
    if (row >= p.rows) return;
    const int lane = threadIdx.x % wave;
    const int columns = p.in / wave;
    const auto * raw_w = Repacked ? nullptr : static_cast<const Q8 *>(p.weights) + size_t(row) * columns;
    const auto * tile_w = Repacked ? static_cast<const Q8Tile16 *>(p.weights) + size_t(row >> 4) * columns : nullptr;
    const int tile_r = row & 15;
    const float * input[count];
    float sums[count]{};
    #pragma unroll
    for (int t = 0; t < count; ++t) input[t] = requests.rows[t].op[op].x;
    for (int i = 0; i < columns; ++i) {
        float w;
        if constexpr (Repacked) {
            const Q8Tile16 & tw = tile_w[i];
            w = __half2float(tw.scales[tile_r]) * reinterpret_cast<const int8_t *>(tw.values[tile_r])[lane];
        } else {
            w = __half2float(raw_w[i].scale) * raw_w[i].values[lane];
        }
        #pragma unroll
        for (int t = 0; t < count; ++t) sums[t] = fmaf(w, input[t][i * wave + lane], sums[t]);
    }
    #pragma unroll
    for (int t = 0; t < count; ++t) {
        const float result = wave_sum(sums[t]);
        if (lane == 0) requests.rows[t].op[op].y[row] = result;
    }
}

__device__ __forceinline__ float fma_i8x4(uint32_t u, float4 x, float acc) {
    acc = fmaf(float(static_cast<int8_t>(u)), x.x, acc);
    acc = fmaf(float(static_cast<int8_t>(u >> 8)), x.y, acc);
    acc = fmaf(float(static_cast<int8_t>(u >> 16)), x.z, acc);
    return fmaf(float(static_cast<int8_t>(u >> 24)), x.w, acc);
}

__device__ __forceinline__ float dot_q8_raw_unscaled(uint4 v0, uint4 v1, const float * x_block) {
    const float4 * xp = reinterpret_cast<const float4 *>(x_block);
    float acc = 0.0f;
    acc = fma_i8x4(v0.x, xp[0], acc);
    acc = fma_i8x4(v0.y, xp[1], acc);
    acc = fma_i8x4(v0.z, xp[2], acc);
    acc = fma_i8x4(v0.w, xp[3], acc);
    acc = fma_i8x4(v1.x, xp[4], acc);
    acc = fma_i8x4(v1.y, xp[5], acc);
    acc = fma_i8x4(v1.z, xp[6], acc);
    return fma_i8x4(v1.w, xp[7], acc);
}

__global__ __launch_bounds__(block) void gemv_batch_tile16(Projections requests) {
    int m_tile = blockIdx.x;
    int op = 0;
    for (; op + 1 < requests.count; ++op) {
        const int tiles = (requests.op[op].rows + 15) >> 4;
        if (m_tile < tiles) break;
        m_tile -= tiles;
    }
    const Projection & p = requests.op[op];
    const int hw = threadIdx.x >> 4;
    const int r = threadIdx.x & 15;
    const int row = (m_tile << 4) + r;
    const int blocks = p.in >> 5;
    const Q8Tile16 * tiles = static_cast<const Q8Tile16 *>(p.weights) + size_t(m_tile) * blocks;
    float sum = 0.0f;
    if (row < p.rows) {
        for (int kb = hw; kb < blocks; kb += 8) {
            const Q8Tile16 & tw = tiles[kb];
            const uint4 v0 = *reinterpret_cast<const uint4 *>(&tw.values[r][0]);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(&tw.values[r][4]);
            sum = fmaf(__half2float(tw.scales[r]), dot_q8_raw_unscaled(v0, v1, p.x + kb * 32), sum);
        }
    }
    __shared__ float partials[8][16];
    partials[hw][r] = sum;
    __syncthreads();
    if (hw == 0 && row < p.rows) {
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 8; ++h) total += partials[h][r];
        p.y[row] = total;
    }
}

__device__ __forceinline__ void load_q8_act_half(
        const InklingQ8Act & xb, int hq,
        uint32_t & x0, uint32_t & x1, uint32_t & x2, uint32_t & x3, float & scale) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint4 xlo = *reinterpret_cast<const uint4 *>(&xb.q[0]);
    const uint4 xhi = *reinterpret_cast<const uint4 *>(&xb.q[4]);
    const uint32_t q0 = __builtin_amdgcn_readfirstlane(xlo.x);
    const uint32_t q1 = __builtin_amdgcn_readfirstlane(xlo.y);
    const uint32_t q2 = __builtin_amdgcn_readfirstlane(xlo.z);
    const uint32_t q3 = __builtin_amdgcn_readfirstlane(xlo.w);
    const uint32_t q4 = __builtin_amdgcn_readfirstlane(xhi.x);
    const uint32_t q5 = __builtin_amdgcn_readfirstlane(xhi.y);
    const uint32_t q6 = __builtin_amdgcn_readfirstlane(xhi.z);
    const uint32_t q7 = __builtin_amdgcn_readfirstlane(xhi.w);
    x0 = hq ? q4 : q0;
    x1 = hq ? q5 : q1;
    x2 = hq ? q6 : q2;
    x3 = hq ? q7 : q3;
    const uint32_t sc_u = __builtin_amdgcn_readfirstlane(*reinterpret_cast<const uint32_t *>(&xb.scale));
    scale = __uint_as_float(sc_u);
#else
    x0 = hq ? xb.q[4] : xb.q[0];
    x1 = hq ? xb.q[5] : xb.q[1];
    x2 = hq ? xb.q[6] : xb.q[2];
    x3 = hq ? xb.q[7] : xb.q[3];
    scale = xb.scale;
#endif
}

__device__ __forceinline__ float eval_q8_half_dot(
        const uint4 & v, __half wscale, float xscale,
        uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
    int32_t acc = inkling_sudot4(v.x, x0, 0);
    acc = inkling_sudot4(v.y, x1, acc);
    acc = inkling_sudot4(v.z, x2, acc);
    acc = inkling_sudot4(v.w, x3, acc);
    return (__half2float(wscale) * xscale) * float(acc);
}

struct Q8ActUniform {
    uint32_t q[8];
    float scale;
};

__device__ __forceinline__ Q8ActUniform load_q8_act_uniform(const InklingQ8Act & xb) {
    Q8ActUniform a;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint4 xlo = *reinterpret_cast<const uint4 *>(&xb.q[0]);
    const uint4 xhi = *reinterpret_cast<const uint4 *>(&xb.q[4]);
    a.q[0] = __builtin_amdgcn_readfirstlane(xlo.x);
    a.q[1] = __builtin_amdgcn_readfirstlane(xlo.y);
    a.q[2] = __builtin_amdgcn_readfirstlane(xlo.z);
    a.q[3] = __builtin_amdgcn_readfirstlane(xlo.w);
    a.q[4] = __builtin_amdgcn_readfirstlane(xhi.x);
    a.q[5] = __builtin_amdgcn_readfirstlane(xhi.y);
    a.q[6] = __builtin_amdgcn_readfirstlane(xhi.z);
    a.q[7] = __builtin_amdgcn_readfirstlane(xhi.w);
    a.scale = __uint_as_float(__builtin_amdgcn_readfirstlane(*reinterpret_cast<const uint32_t *>(&xb.scale)));
#else
    for (int i = 0; i < 8; ++i) a.q[i] = xb.q[i];
    a.scale = xb.scale;
#endif
    return a;
}

__device__ __forceinline__ float eval_q8_half_dot_u(
        const uint4 & v, __half wscale, const Q8ActUniform & xb, int hq) {
    const uint32_t x0 = hq ? xb.q[4] : xb.q[0];
    const uint32_t x1 = hq ? xb.q[5] : xb.q[1];
    const uint32_t x2 = hq ? xb.q[6] : xb.q[2];
    const uint32_t x3 = hq ? xb.q[7] : xb.q[3];
    return eval_q8_half_dot(v, wscale, xb.scale, x0, x1, x2, x3);
}

__device__ __forceinline__ float dot_q8_tile16_half(
        const Q8Tile16 & tw, int lane, int r, int hq, const InklingQ8Act & xb) {
    const uint4 v = reinterpret_cast<const uint4 *>(&tw.values[0][0])[lane];
    uint32_t x0, x1, x2, x3;
    float xscale;
    load_q8_act_half(xb, hq, x0, x1, x2, x3, xscale);
    return eval_q8_half_dot(v, tw.scales[r], xscale, x0, x1, x2, x3);
}

__device__ __forceinline__ float dot_q8_tile16_range(
        const Q8Tile16 * __restrict__ tiles, const InklingQ8Act * __restrict__ xq,
        int blocks, int ks, int lane, int r, int hq) {
    float sum = 0.0f;
    int kb = ks;
    for (; kb + 4 < blocks; kb += 8) {
        const Q8Tile16 & tw0 = tiles[kb];
        const Q8Tile16 & tw1 = tiles[kb + 4];
        const uint4 v0 = reinterpret_cast<const uint4 *>(&tw0.values[0][0])[lane];
        const uint4 v1 = reinterpret_cast<const uint4 *>(&tw1.values[0][0])[lane];
        const __half ws0 = tw0.scales[r];
        const __half ws1 = tw1.scales[r];
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        float xs0, xs1;
        load_q8_act_half(xq[kb], hq, a0, a1, a2, a3, xs0);
        load_q8_act_half(xq[kb + 4], hq, b0, b1, b2, b3, xs1);
        sum += eval_q8_half_dot(v0, ws0, xs0, a0, a1, a2, a3);
        sum += eval_q8_half_dot(v1, ws1, xs1, b0, b1, b2, b3);
    }
    if (kb < blocks) {
        sum += dot_q8_tile16_half(tiles[kb], lane, r, hq, xq[kb]);
    }
    return sum;
}

__device__ __forceinline__ void load_q8_tile16_uni(
        const Q8Tile16 * __restrict__ w_ptr, uint32_t v_off, uint32_t s_off,
        uint4 & v_out, __half & ws_out) {
    const char * base = reinterpret_cast<const char *>(w_ptr);
    v_out = *reinterpret_cast<const uint4 *>(base + v_off);
    ws_out = *reinterpret_cast<const __half *>(base + s_off);
}

template<int KSplit, int FixedBlocks = 0>
__device__ __forceinline__ float dot_q8_tile16_range_pipelined(
        const Q8Tile16 * __restrict__ tiles, const InklingQ8Act * __restrict__ xq,
        int blocks, int ks, int lane, int r, int hq) {
    if constexpr (FixedBlocks > 0) {
        static_assert(FixedBlocks % KSplit == 0);
        constexpr int Tiles = FixedBlocks / KSplit;
        static_assert(Tiles >= 3);
        constexpr uint32_t step_bytes = uint32_t(KSplit * sizeof(Q8Tile16));
        uint32_t v_off0 = uint32_t(lane) * 16u;
        uint32_t s_off0 = 512u + uint32_t(r) * 2u;
        uint32_t v_off1 = v_off0 + step_bytes;
        uint32_t s_off1 = s_off0 + step_bytes;
        const Q8Tile16 * __restrict__ w_ptr = tiles + ks;
        const InklingQ8Act * __restrict__ x_ptr = xq + ks;
        uint4 vA;
        __half wsA;
        load_q8_tile16_uni(w_ptr, v_off0, s_off0, vA, wsA);
        Q8ActUniform xA = load_q8_act_uniform(x_ptr[0]);
        w_ptr += KSplit;
        x_ptr += KSplit;
        float sum = 0.0f;
        int kb = ks;
        #pragma nounroll
        for (; kb + 2 * KSplit < FixedBlocks; kb += 2 * KSplit, w_ptr += 2 * KSplit, x_ptr += 2 * KSplit) {
            uint4 vB;
            __half wsB;
            load_q8_tile16_uni(w_ptr, v_off0, s_off0, vB, wsB);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" :: "s"(xA.q[0]), "s"(xA.scale));
#endif
            const Q8ActUniform xB = load_q8_act_uniform(x_ptr[0]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += eval_q8_half_dot_u(vA, wsA, xA, hq);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            load_q8_tile16_uni(w_ptr, v_off1, s_off1, vA, wsA);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" :: "s"(xB.q[0]), "s"(xB.scale));
#endif
            xA = load_q8_act_uniform(x_ptr[KSplit]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += eval_q8_half_dot_u(vB, wsB, xB, hq);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            asm("" : "+v"(v_off0), "+v"(s_off0), "+v"(v_off1), "+v"(s_off1));
#endif
        }
        if constexpr ((Tiles & 1) == 0) {
            uint4 vB;
            __half wsB;
            load_q8_tile16_uni(w_ptr, v_off0, s_off0, vB, wsB);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" :: "s"(xA.q[0]), "s"(xA.scale));
#endif
            const Q8ActUniform xB = load_q8_act_uniform(x_ptr[0]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += eval_q8_half_dot_u(vA, wsA, xA, hq);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            return sum + eval_q8_half_dot_u(vB, wsB, xB, hq);
        } else {
            return sum + eval_q8_half_dot_u(vA, wsA, xA, hq);
        }
    } else {
        if (ks >= blocks) return 0.0f;
        int kb = ks;
        const Q8Tile16 & tw0 = tiles[kb];
        uint4 v_cur = reinterpret_cast<const uint4 *>(&tw0.values[0][0])[lane];
        __half ws_cur = tw0.scales[r];
        Q8ActUniform x_cur = load_q8_act_uniform(xq[kb]);
        float sum = 0.0f;
        #pragma nounroll
        for (; kb + KSplit < blocks; kb += KSplit) {
            const int kb_next = kb + KSplit;
            const Q8Tile16 & twn = tiles[kb_next];
            const uint4 v_nxt = reinterpret_cast<const uint4 *>(&twn.values[0][0])[lane];
            const __half ws_nxt = twn.scales[r];
            const Q8ActUniform x_nxt = load_q8_act_uniform(xq[kb_next]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            sum += eval_q8_half_dot_u(v_cur, ws_cur, x_cur, hq);
            v_cur = v_nxt;
            ws_cur = ws_nxt;
            x_cur = x_nxt;
        }
        return sum + eval_q8_half_dot_u(v_cur, ws_cur, x_cur, hq);
    }
}

template<int KSplit, int FixedBlocks>
__device__ __forceinline__ float dot_q8_tile16_1stage_uni(
        const Q8Tile16 * __restrict__ tiles, const InklingQ8Act * __restrict__ xq,
        int ks, int lane, int r, int hq) {
    static_assert(FixedBlocks % KSplit == 0);
    constexpr int Tiles = FixedBlocks / KSplit;
    static_assert(Tiles >= 2);
    uint32_t v_off = uint32_t(lane) * 16u;
    uint32_t s_off = 512u + uint32_t(r) * 2u;
    const Q8Tile16 * __restrict__ w_ptr = tiles + ks;
    const InklingQ8Act * __restrict__ x_ptr = xq + ks;
    uint4 v_cur;
    __half ws_cur;
    load_q8_tile16_uni(w_ptr, v_off, s_off, v_cur, ws_cur);
    Q8ActUniform x_cur = load_q8_act_uniform(x_ptr[0]);
    float sum = 0.0f;
    #pragma nounroll
    for (int it = 1; it < Tiles; ++it) {
        w_ptr += KSplit;
        x_ptr += KSplit;
        uint4 v_nxt;
        __half ws_nxt;
        load_q8_tile16_uni(w_ptr, v_off, s_off, v_nxt, ws_nxt);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" :: "s"(x_cur.q[0]), "s"(x_cur.scale));
#endif
        const Q8ActUniform x_nxt = load_q8_act_uniform(x_ptr[0]);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        sum += eval_q8_half_dot_u(v_cur, ws_cur, x_cur, hq);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
        asm("" : "+v"(v_off), "+v"(s_off));
#endif
        v_cur = v_nxt;
        ws_cur = ws_nxt;
        x_cur = x_nxt;
    }
    return sum + eval_q8_half_dot_u(v_cur, ws_cur, x_cur, hq);
}

__device__ __forceinline__ float wave_xor1_add_dec(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true));
#else
    return v + __shfl_xor(v, 1, 32);
#endif
}

template<int KSplit>
__device__ __forceinline__ void gemv_q8_tile16_op(
        const Q8Tile16 * __restrict__ weights, const InklingQ8Act * __restrict__ xq,
        float * __restrict__ y, int in, int rows, int m_tile) {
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
    constexpr int blocks = width / 32;
    const Q8Tile16 * tiles = weights + size_t(m_tile) * blocks;
    float sum = dot_q8_tile16_1stage_uni<KSplit, blocks>(tiles, xq, ks, lane, r, hq);
    sum = wave_xor1_add_dec(sum);
    __shared__ float partials[KSplit][16];
    if (hq == 0) partials[ks][r] = sum;
    lds_sync();
    if (wave_id == 0 && hq == 0 && row < rows) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < KSplit; ++s) acc += partials[s][r];
        y[row] = acc;
    }
}

template<int KSplit>
__global__ __launch_bounds__(KSplit * 32) void gemv_batch_tile16_q8(Projections requests) {
    int m_tile = blockIdx.x;
    int op = 0;
    for (; op + 1 < requests.count; ++op) {
        const int tiles = (requests.op[op].rows + 15) >> 4;
        if (m_tile < tiles) break;
        m_tile -= tiles;
    }
    const Projection & p = requests.op[op];
    gemv_q8_tile16_op<KSplit>(static_cast<const Q8Tile16 *>(p.weights), p.x_q8, p.y, p.in, p.rows, m_tile);
}

struct FfnReadDesc {
    const float * rows[5];
    int32_t row_count;
    float epsilon;
    const float * query;
    const float * gamma;
    float * scratch_f32;
    _Float16 * out_f16;
    InklingQ8Act * out_q8;
    const _Float16 * router_f16;
    const float * router_bias;
    float * router_logits;
    inkling_expert_group * groups;
    float * coefficients;
    uint32_t * done_router;
    uint32_t * done_counter;
    uint32_t * done_sense;
};

__device__ __forceinline__ float fdot2_u4_dec(uint4 a, uint4 b, float acc) {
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

__device__ __forceinline__ void router_top8_wave_dec(
        const float * __restrict__ logits, const float * __restrict__ bias,
        inkling_expert_group * __restrict__ groups, float * __restrict__ coefficients, int lane) {
    constexpr int routes_dec = 8;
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
    float sel_p[routes_dec];
    float total = 0.0f;
    #pragma nounroll
    for (int r = 0; r < routes_dec; ++r) {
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
            groups[r] = inkling_expert_group{best_id, 1, {r, 0, 0, 0}};
            sel_p[r] = win_p;
            total += win_p;
        }
    }
    if (lane == 0) {
        const float scale = 8.0f / (total + 1e-20f);
        #pragma unroll
        for (int r = 0; r < routes_dec; ++r) {
            coefficients[r] = sel_p[r] * scale;
        }
    }
}

__device__ __forceinline__ int readfirst_dec_i(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ float readfirst_dec_f(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
#else
    return v;
#endif
}

__device__ __forceinline__ uint2 pack_f4_scale_to_h4_dec(float4 v, float s) {
    struct { _Float16 a, b, c, d; } p{
        static_cast<_Float16>(v.x * s), static_cast<_Float16>(v.y * s),
        static_cast<_Float16>(v.z * s), static_cast<_Float16>(v.w * s)
    };
    uint2 u;
    __builtin_memcpy(&u, &p, 8);
    return u;
}

__device__ __forceinline__ void ffn_read_and_router_coop72_128_dev(
        const FfnReadDesc * __restrict__ fd, bool do_router, bool new_block,
        const float * __restrict__ s_res_next, const float * __restrict__ s_res0) {
    const int kb = readfirst_dec_i(blockIdx.x);
    uint32_t * __restrict__ arrive = fd->done_counter;
    uint32_t * __restrict__ sense = fd->done_sense;

    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx = kb * 32 + lane;
    const int row_count = fd->row_count;
    const float * __restrict__ p0 = fd->rows[0];
    const float * __restrict__ p1 = row_count > 1 ? fd->rows[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? fd->rows[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? fd->rows[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? fd->rows[4] : p0;
    const float * __restrict__ query = fd->query;
    const float * __restrict__ gamma = fd->gamma;
    const float eps = fd->epsilon;
    _Float16 * __restrict__ out_f16 = fd->out_f16;
    InklingQ8Act * __restrict__ out_q8 = fd->out_q8;

    float * __restrict__ dr_sq = fd->scratch_f32;
    float * __restrict__ dr_dot = dr_sq + 360;
    float * __restrict__ dr_out_sq = dr_dot + 360;
    float * __restrict__ ag_f32 = fd->scratch_f32 + 1024;

    float q_val = 0.0f, ext_v = 0.0f;
    if (query && wave_id < row_count) {
        q_val = query[idx];
        if (wave_id != row_count - 1 && !(new_block && wave_id == 0)) {
            const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
            ext_v = px[idx];
        }
    }
    float g_val = 1.0f;
    if (wave_id == 0) {
        g_val = gamma[idx];
    }

    const int r_half = readfirst_dec_i(wave_id >> 1);
    const int tid64 = threadIdx.x & 63;
    const int r_expert = r_half * 72 + kb;
    uint4 rw0{}, rw1{}, rw2{}, rw3{}, rw4{};
    if (do_router && fd->router_f16 && r_expert < 128) {
        const uint4 * __restrict__ r_ptr = reinterpret_cast<const uint4 *>(fd->router_f16 + size_t(r_expert) * width);
        rw0 = r_ptr[tid64 + 0];
        rw1 = r_ptr[tid64 + 64];
        rw2 = r_ptr[tid64 + 128];
        rw3 = r_ptr[tid64 + 192];
        if (tid64 < 32) rw4 = r_ptr[tid64 + 256];
    }

    lds_sync();

    __shared__ float s_reduce[4];
    __shared__ float s_inv[5];
    __shared__ float s_w[5];
    __shared__ float s_rows[5][32];
    __shared__ float s_f32_blk[32];

    if (!query) {
        if (wave_id == 0) {
            const float v = s_res_next[lane];
            const float ag = v * g_val;
            s_f32_blk[lane] = ag;
            if (do_router && fd->router_f16) ag_f32[idx] = ag;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[kb] = sq;
        }
        inkling_grid_barrier(arrive, sense, 72u);
    } else {
        for (int r = wave_id; r < row_count; r += 4) {
            float v;
            if (r == row_count - 1) {
                v = s_res_next[lane];
            } else if (new_block && r == 0) {
                v = s_res0[lane];
            } else {
                v = ext_v;
            }
            s_rows[r][lane] = v;
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * q_val);
            if (lane == 0) {
                dr_sq[r * 72 + kb] = sq;
                dr_dot[r * 72 + kb] = dq;
            }
        }
        inkling_grid_barrier(arrive, sense, 72u);

        for (int r = wave_id; r < row_count; r += 4) {
            const float * __restrict__ sq_row = dr_sq + r * 72;
            const float * __restrict__ dq_row = dr_dot + r * 72;
            float sq_p = sq_row[lane] + sq_row[32 + lane];
            float dq_p = dq_row[lane] + dq_row[32 + lane];
            if (lane < 8) {
                sq_p += sq_row[64 + lane];
                dq_p += dq_row[64 + lane];
            }
            const float sq_r = wave_sum_dpp32(sq_p);
            const float dq_r = wave_sum_dpp32(dq_p);
            if (lane == 0) {
                const float inv = rsqrtf(sq_r / width + eps);
                s_inv[r] = inv;
                s_w[r] = dq_r * inv / 48.0f;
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
            const float ag = a0 * g_val;
            s_f32_blk[lane] = ag;
            if (do_router && fd->router_f16) ag_f32[idx] = ag;
            const float sq0 = wave_sum_dpp32(a0 * a0);
            if (lane == 0) dr_out_sq[kb] = sq0;
        }
        inkling_grid_barrier(arrive, sense, 72u);
    }

    float partial = dr_out_sq[lane] + dr_out_sq[32 + lane];
    if (lane < 8) partial += dr_out_sq[64 + lane];
    const float inv = rsqrtf(wave_sum_dpp32(partial) / width + eps);
    if (wave_id == 0) {
        const float val = s_f32_blk[lane] * inv;
        out_f16[idx] = static_cast<_Float16>(val);
        inkling_quantize_wave_q8(val, out_q8[kb], lane);
    }

    if (do_router && fd->router_f16) {
        float * __restrict__ router_logits = fd->router_logits;
        if (r_expert < 128) {
            const float4 * __restrict__ ag4 = reinterpret_cast<const float4 *>(ag_f32);
            auto accum_chunk = [&](int col8, uint4 rw, float acc) {
                const float4 x0 = ag4[col8 * 2 + 0];
                const float4 x1 = ag4[col8 * 2 + 1];
                struct { uint2 lo, hi; } xh{
                    pack_f4_scale_to_h4_dec(x0, inv),
                    pack_f4_scale_to_h4_dec(x1, inv)
                };
                uint4 xu;
                __builtin_memcpy(&xu, &xh, 16);
                return fdot2_u4_dec(rw, xu, acc);
            };
            float acc = accum_chunk(tid64 + 0, rw0, 0.0f);
            acc = accum_chunk(tid64 + 64, rw1, acc);
            acc = accum_chunk(tid64 + 128, rw2, acc);
            acc = accum_chunk(tid64 + 192, rw3, acc);
            if (tid64 < 32) acc = accum_chunk(tid64 + 256, rw4, acc);
            acc = wave_sum_dpp32(acc);
            if (lane == 0) s_reduce[wave_id] = acc;
        }
        lds_sync();
        if (threadIdx.x == 0 && kb < 128) {
            router_logits[kb] = s_reduce[0] + s_reduce[1];
        }
        if (threadIdx.x == 64 && (kb + 72) < 128) {
            router_logits[kb + 72] = s_reduce[2] + s_reduce[3];
        }
        if (!inkling_last_block_arrive(fd->done_router, 72)) return;
        if (threadIdx.x < 32) {
            router_top8_wave_dec(router_logits, fd->router_bias, fd->groups, fd->coefficients, threadIdx.x);
        }
    }
}

template<bool FuseFfnRead = false>
__global__ __launch_bounds__(128, 8) void gemv_o_split8_post_conv_decode(
        const Q8Tile16 * __restrict__ o_weights, const InklingQ8Act * __restrict__ attn_q8,
        bool new_block, const float * __restrict__ current_res0, float * __restrict__ block_dst,
        const float * __restrict__ attn_conv, float * __restrict__ attn_history,
        float * __restrict__ residual_next, float * __restrict__ undo_attn_conv, InputStep step,
        float * __restrict__ o_partials, uint32_t * __restrict__ done_o_tile,
        const FfnReadDesc * __restrict__ d_ffn_read = nullptr, bool do_router = true) {
    const int kb = readfirst_dec_i(blockIdx.x);
    const int k_split = readfirst_dec_i(blockIdx.y);
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int sub = readfirst_dec_i(wave_id >> 1);
    const int ks_in = readfirst_dec_i(wave_id & 1);
    const int ks = k_split * 2 + ks_in;
    const int m_tile = kb * 2 + sub;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int k_blocks = q_width / 32;
    const Q8Tile16 * __restrict__ tiles = o_weights + size_t(m_tile) * k_blocks;
    float sum = dot_q8_tile16_1stage_uni<16, k_blocks>(tiles, attn_q8, ks, lane, r, hq);
    sum = wave_xor1_add_dec(sum);
    __shared__ float partials[2][2][16];
    if (hq == 0) partials[sub][ks_in][r] = sum;
    lds_sync();
    if (wave_id == 0) {
        const int w_sub = lane >> 4;
        const int w_r = lane & 15;
        o_partials[size_t(k_split) * width + kb * 32 + lane] =
            partials[w_sub][0][w_r] + partials[w_sub][1][w_r];
    }
    if (!inkling_last_block_arrive(&done_o_tile[kb * 32], 8u)) return;

    __shared__ float s_res_next[32];
    __shared__ float s_res0[32];
    if (wave_id == 0) {
        const int row = kb * 32 + lane;
        const int pos = readfirst_dec_i(step.position());
        const float p0 = o_partials[0 * width + row];
        const float p1 = o_partials[1 * width + row];
        const float p2 = o_partials[2 * width + row];
        const float p3 = o_partials[3 * width + row];
        const float p4 = o_partials[4 * width + row];
        const float p5 = o_partials[5 * width + row];
        const float p6 = o_partials[6 * width + row];
        const float p7 = o_partials[7 * width + row];
        const float res0 = current_res0[row];
        const int cur_slot = pos % 3;
        float old_hist = 0.0f;
        if (undo_attn_conv && pos >= 3) {
            old_hist = attn_history[cur_slot * width + row];
        }
        const float r0 = 3 <= pos ? attn_history[((pos - 3) % 3) * width + row] : 0.0f;
        const float r1 = 2 <= pos ? attn_history[((pos - 2) % 3) * width + row] : 0.0f;
        const float r2 = 1 <= pos ? attn_history[((pos - 1) % 3) * width + row] : 0.0f;
        const float4 taps = reinterpret_cast<const float4 *>(attn_conv)[row];
        const float total = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        if (new_block) block_dst[row] = res0;
        if (undo_attn_conv && pos >= 3) {
            undo_attn_conv[row] = old_hist;
        }
        attn_history[cur_slot * width + row] = total;
        float csum = fmaf(r0, taps.x, 0.0f);
        csum = fmaf(r1, taps.y, csum);
        csum = fmaf(r2, taps.z, csum);
        csum = fmaf(total, taps.w, csum);
        const float cval = (csum + total) * 0.4472135954999579f;
        const float res_next = new_block ? cval : (cval + res0);
        residual_next[row] = res_next;
        if constexpr (FuseFfnRead) {
            s_res_next[lane] = res_next;
            s_res0[lane] = res0;
        }
    }
    if constexpr (FuseFfnRead) {
        ffn_read_and_router_coop72_128_dev(d_ffn_read, do_router, new_block, s_res_next, s_res0);
    }
}

__device__ __forceinline__ void ffn_read_and_router_coop72_dev(
        const FfnReadDesc * __restrict__ fd, bool do_router, bool new_block,
        const float * __restrict__ s_res_next, const float * __restrict__ s_res0) {
    const int kb = blockIdx.x;
    uint32_t * __restrict__ arrive = fd->done_counter;
    uint32_t * __restrict__ sense = fd->done_sense;

    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx = kb * 32 + lane;
    const int row_count = fd->row_count;
    const float * __restrict__ p0 = fd->rows[0];
    const float * __restrict__ p1 = row_count > 1 ? fd->rows[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? fd->rows[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? fd->rows[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? fd->rows[4] : p0;
    const float * __restrict__ query = fd->query;
    const float * __restrict__ gamma = fd->gamma;
    const float eps = fd->epsilon;
    _Float16 * __restrict__ out_f16 = fd->out_f16;
    InklingQ8Act * __restrict__ out_q8 = fd->out_q8;

    float * __restrict__ dr_sq = fd->scratch_f32;
    float * __restrict__ dr_dot = dr_sq + 360;
    float * __restrict__ dr_out_sq = dr_dot + 360;

    float q_val = 0.0f, ext_v = 0.0f;
    if (query && wave_id < row_count) {
        q_val = query[idx];
        if (wave_id != row_count - 1 && !(new_block && wave_id == 0)) {
            const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
            ext_v = px[idx];
        }
    }
    const int r_half = readfirst_dec_i(wave_id >= 9 ? 1 : 0);
    const int r_lw = readfirst_dec_i(wave_id - r_half * 9);
    const int r_col8 = r_lw * 32 + lane;
    const int r_expert = r_half * 72 + kb;
    uint4 rw{};
    if (do_router && fd->router_f16 && wave_id < 18 && r_expert < 128) {
        rw = reinterpret_cast<const uint4 *>(fd->router_f16 + size_t(r_expert) * width)[r_col8];
    }

    lds_sync();

    __shared__ float s_reduce[18];
    __shared__ float s_inv[5];
    __shared__ float s_w[5];
    __shared__ float s_rows[5][32];
    __shared__ float s_f32_blk[32];

    if (!query) {
        if (wave_id == 0) {
            const float v = s_res_next[lane];
            s_f32_blk[lane] = v;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[kb] = sq;
        }
        inkling_grid_barrier(arrive, sense, 72u);
    } else {
        if (wave_id < row_count) {
            float v;
            if (wave_id == row_count - 1) {
                v = s_res_next[lane];
            } else if (new_block && wave_id == 0) {
                v = s_res0[lane];
            } else {
                v = ext_v;
            }
            s_rows[wave_id][lane] = v;
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * q_val);
            if (lane == 0) {
                dr_sq[wave_id * 72 + kb] = sq;
                dr_dot[wave_id * 72 + kb] = dq;
            }
        }
        inkling_grid_barrier(arrive, sense, 72u);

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
                const float inv = rsqrtf(sq_r / width + eps);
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
        inkling_grid_barrier(arrive, sense, 72u);
    }

    if (wave_id == 0) {
        float partial = dr_out_sq[lane] + dr_out_sq[32 + lane];
        if (lane < 8) partial += dr_out_sq[64 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(partial) / width + eps);
        const float val = s_f32_blk[lane] * inv * gamma[idx];
        out_f16[idx] = static_cast<_Float16>(val);
        inkling_quantize_wave_q8(val, out_q8[kb], lane);
    }

    if (do_router && fd->router_f16) {
        float * __restrict__ router_logits = fd->router_logits;
        inkling_grid_barrier(arrive, sense, 72u);
        if (wave_id < 18 && r_expert < 128) {
            const uint4 * x8 = reinterpret_cast<const uint4 *>(out_f16);
            const float acc = wave_sum_dpp32(fdot2_u4_dec(rw, x8[r_col8], 0.0f));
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
        if (!inkling_last_block_arrive(fd->done_router, 72)) return;
        if (threadIdx.x < 32) {
            router_top8_wave_dec(router_logits, fd->router_bias, fd->groups, fd->coefficients, threadIdx.x);
        }
    }
}

template<int KSplit, bool FuseFfnRead = false>
__global__ __launch_bounds__(2 * KSplit * 32) void gemv_o_post_conv_decode(
        const Q8Tile16 * __restrict__ o_weights, const InklingQ8Act * __restrict__ attn_q8,
        bool new_block, const float * __restrict__ current_res0, float * __restrict__ block_dst,
        const float * __restrict__ attn_conv, float * __restrict__ attn_history,
        float * __restrict__ residual_next, float * __restrict__ undo_attn_conv, InputStep step,
        const FfnReadDesc * __restrict__ d_ffn_read = nullptr, bool do_router = true) {
    const int kb = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int sub = readfirst_dec_i(int(uint32_t(wave_id) / uint32_t(KSplit)));
    const int ks = readfirst_dec_i(int(uint32_t(wave_id) % uint32_t(KSplit)));
    const int m_tile = kb * 2 + sub;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int k_blocks = q_width / 32;
    const Q8Tile16 * tiles = o_weights + size_t(m_tile) * k_blocks;
    float sum = dot_q8_tile16_range_pipelined<KSplit, k_blocks>(tiles, attn_q8, k_blocks, ks, lane, r, hq);
    sum = wave_xor1_add_dec(sum);
    __shared__ float partials[2][KSplit][16];
    if (hq == 0) partials[sub][ks][r] = sum;

    const int row = kb * 32 + lane;
    int pos = 0;
    float res0 = 0.0f, old_hist = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    float4 taps{};
    if (wave_id == 0) {
        pos = readfirst_dec_i(step.position());
        res0 = current_res0[row];
        if (undo_attn_conv && pos >= 3) {
            old_hist = attn_history[(pos % 3) * width + row];
        }
        r0 = 3 <= pos ? attn_history[((pos - 3) % 3) * width + row] : 0.0f;
        r1 = 2 <= pos ? attn_history[((pos - 2) % 3) * width + row] : 0.0f;
        r2 = 1 <= pos ? attn_history[((pos - 1) % 3) * width + row] : 0.0f;
        taps = reinterpret_cast<const float4 *>(attn_conv)[row];
    }

    lds_sync();
    if (wave_id == 0) {
        const int w_sub = lane >> 4;
        const int w_r = lane & 15;
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < KSplit / 2; ++s) total += partials[w_sub][s][w_r];
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(total));
        __builtin_amdgcn_sched_barrier(0);
#endif
        #pragma unroll
        for (int s = KSplit / 2; s < KSplit; ++s) total += partials[w_sub][s][w_r];
        if (new_block) block_dst[row] = res0;
        const int cur_slot = pos % 3;
        if (undo_attn_conv && pos >= 3) {
            undo_attn_conv[row] = old_hist;
        }
        attn_history[cur_slot * width + row] = total;
        float csum = fmaf(r0, taps.x, 0.0f);
        csum = fmaf(r1, taps.y, csum);
        csum = fmaf(r2, taps.z, csum);
        csum = fmaf(total, taps.w, csum);
        const float cval = (csum + total) * 0.4472135954999579f;
        const float res_next = new_block ? cval : (cval + res0);
        residual_next[row] = res_next;
        if constexpr (FuseFfnRead) {
            (&partials[0][0][0])[lane] = res_next;
            (&partials[0][2][0])[lane] = res0;
        }
    }
    if constexpr (FuseFfnRead) {
        ffn_read_and_router_coop72_dev(d_ffn_read, do_router, new_block, &partials[0][0][0], &partials[0][2][0]);
    }
}

template<bool FuseFfnRead = false>
__global__ __launch_bounds__(256, 8) void gemv_o_splitk4_post_conv_decode(
        const Q8Tile16 * __restrict__ o_weights, const InklingQ8Act * __restrict__ attn_q8,
        bool new_block, const float * __restrict__ current_res0, float * __restrict__ block_dst,
        const float * __restrict__ attn_conv, float * __restrict__ attn_history,
        float * __restrict__ residual_next, float * __restrict__ undo_attn_conv, InputStep step,
        float * __restrict__ o_partials, uint32_t * __restrict__ done_o_tile,
        const FfnReadDesc * __restrict__ d_ffn_read = nullptr, bool do_router = true) {
    const int kb = blockIdx.x;
    const int k_split = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int sub = readfirst_dec_i(wave_id >> 2);
    const int ks = readfirst_dec_i(wave_id & 3);
    const int m_tile = kb * 2 + sub;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int k_blocks = q_width / 32;
    const Q8Tile16 * tiles = o_weights + size_t(m_tile) * k_blocks;
    float sum = dot_q8_tile16_range_pipelined<16>(tiles, attn_q8, k_blocks, k_split * 4 + ks, lane, r, hq);
    sum = wave_xor1_add_dec(sum);
    __shared__ float partials[2][4][16];
    if (hq == 0) partials[sub][ks][r] = sum;
    lds_sync();
    if (wave_id == 0) {
        const int w_sub = lane >> 4;
        const int w_r = lane & 15;
        const float partial_val = (partials[w_sub][0][w_r] + partials[w_sub][1][w_r])
                                + (partials[w_sub][2][w_r] + partials[w_sub][3][w_r]);
        o_partials[size_t(k_split) * width + kb * 32 + lane] = partial_val;
    }
    if (!inkling_last_block_arrive(&done_o_tile[kb * 32], 4u)) return;
    if (wave_id == 0) {
        const int row = kb * 32 + lane;
        const float total = (o_partials[0 * width + row] + o_partials[1 * width + row])
                          + (o_partials[2 * width + row] + o_partials[3 * width + row]);
        const int pos = step.position();
        const float res0 = current_res0[row];
        if (new_block) block_dst[row] = res0;
        const int cur_slot = pos % 3;
        if (undo_attn_conv && pos >= 3) {
            undo_attn_conv[row] = attn_history[cur_slot * width + row];
        }
        const float r0 = 3 <= pos ? attn_history[((pos - 3) % 3) * width + row] : 0.0f;
        const float r1 = 2 <= pos ? attn_history[((pos - 2) % 3) * width + row] : 0.0f;
        const float r2 = 1 <= pos ? attn_history[((pos - 1) % 3) * width + row] : 0.0f;
        attn_history[cur_slot * width + row] = total;
        const float4 taps = reinterpret_cast<const float4 *>(attn_conv)[row];
        float csum = fmaf(r0, taps.x, 0.0f);
        csum = fmaf(r1, taps.y, csum);
        csum = fmaf(r2, taps.z, csum);
        csum = fmaf(total, taps.w, csum);
        const float cval = (csum + total) * 0.4472135954999579f;
        const float res_next = new_block ? cval : (cval + res0);
        residual_next[row] = res_next;
        if constexpr (FuseFfnRead) {
            (&partials[0][0][0])[lane] = res_next;
            (&partials[0][2][0])[lane] = res0;
        }
    }
    if constexpr (FuseFfnRead) {
        ffn_read_and_router_coop72_dev(d_ffn_read, do_router, new_block, &partials[0][0][0], &partials[0][2][0]);
    }
}

__device__ __forceinline__ void ffn_read_and_router_coop144_dev(
        const FfnReadDesc * __restrict__ fd, bool do_router, bool new_block,
        const float * __restrict__ s_res_next, const float * __restrict__ s_res0) {
    const int m_tile = blockIdx.x;
    uint32_t * __restrict__ arrive = fd->done_counter;
    uint32_t * __restrict__ sense = fd->done_sense;

    lds_sync();

    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx16 = m_tile * 16 + lane;
    const int row_count = fd->row_count;
    const float * __restrict__ p0 = fd->rows[0];
    const float * __restrict__ p1 = row_count > 1 ? fd->rows[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? fd->rows[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? fd->rows[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? fd->rows[4] : p0;
    const float * __restrict__ query = fd->query;
    const float * __restrict__ gamma = fd->gamma;
    const float eps = fd->epsilon;
    _Float16 * __restrict__ out_f16 = fd->out_f16;
    InklingQ8Act * __restrict__ out_q8 = fd->out_q8;

    float * __restrict__ dr_sq = fd->scratch_f32;
    float * __restrict__ dr_dot = dr_sq + 720;
    float * __restrict__ dr_out_sq = dr_dot + 720;
    float * __restrict__ dr_blend = dr_out_sq + 144;

    __shared__ float s_reduce[18];
    __shared__ float s_inv[5];
    __shared__ float s_w[5];
    __shared__ float s_rows[5][16];

    if (!query) {
        if (wave_id == 0) {
            const float v = (lane < 16) ? s_res_next[lane] : 0.0f;
            if (lane < 16) dr_blend[idx16] = v;
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) dr_out_sq[m_tile] = sq;
        }
        inkling_grid_barrier(arrive, sense, 144u);
    } else {
        if (wave_id < row_count) {
            float v = 0.0f;
            float qv = 0.0f;
            if (lane < 16) {
                if (wave_id == row_count - 1) {
                    v = s_res_next[lane];
                } else if (new_block && wave_id == 0) {
                    v = s_res0[lane];
                } else {
                    const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
                    v = px[idx16];
                }
                s_rows[wave_id][lane] = v;
                qv = query[idx16];
            }
            const float sq = wave_sum_dpp32(v * v);
            const float dq = wave_sum_dpp32(v * qv);
            if (lane == 0) {
                dr_sq[wave_id * 144 + m_tile] = sq;
                dr_dot[wave_id * 144 + m_tile] = dq;
            }
        }
        inkling_grid_barrier(arrive, sense, 144u);

        if (wave_id < row_count) {
            const float * __restrict__ sq_row = dr_sq + wave_id * 144;
            const float * __restrict__ dq_row = dr_dot + wave_id * 144;
            float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
            float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
            if (lane < 16) {
                sq_p += sq_row[128 + lane];
                dq_p += dq_row[128 + lane];
            }
            const float sq_r = wave_sum_dpp32(sq_p);
            const float dq_r = wave_sum_dpp32(dq_p);
            if (lane == 0) {
                const float inv = rsqrtf(sq_r / width + eps);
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
            float a0 = 0.0f;
            if (lane < 16) {
                a0 = (w0 * (s_inv[0] * inv_tot)) * s_rows[0][lane];
                if (row_count > 1) a0 = fmaf(w1 * (s_inv[1] * inv_tot), s_rows[1][lane], a0);
                if (row_count > 2) a0 = fmaf(w2 * (s_inv[2] * inv_tot), s_rows[2][lane], a0);
                if (row_count > 3) a0 = fmaf(w3 * (s_inv[3] * inv_tot), s_rows[3][lane], a0);
                if (row_count > 4) a0 = fmaf(w4 * (s_inv[4] * inv_tot), s_rows[4][lane], a0);
                dr_blend[idx16] = a0;
            }
            const float sq0 = wave_sum_dpp32(a0 * a0);
            if (lane == 0) dr_out_sq[m_tile] = sq0;
        }
        inkling_grid_barrier(arrive, sense, 144u);
    }

    if (m_tile < 72 && wave_id == 0) {
        const int kb = m_tile;
        const int idx32 = kb * 32 + lane;
        float partial = (dr_out_sq[lane] + dr_out_sq[32 + lane]) + (dr_out_sq[64 + lane] + dr_out_sq[96 + lane]);
        if (lane < 16) partial += dr_out_sq[128 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(partial) / width + eps);
        const float val = dr_blend[idx32] * inv * gamma[idx32];
        out_f16[idx32] = static_cast<_Float16>(val);
        inkling_quantize_wave_q8(val, out_q8[kb], lane);
    }

    if (do_router && fd->router_f16) {
        const _Float16 * __restrict__ router_f16 = fd->router_f16;
        float * __restrict__ router_logits = fd->router_logits;
        uint4 rw{};
        if (m_tile < 128 && threadIdx.x < 288) {
            rw = reinterpret_cast<const uint4 *>(router_f16 + size_t(m_tile) * width)[threadIdx.x];
        }
        inkling_grid_barrier(arrive, sense, 144u);
        if (m_tile < 128) {
            if (wave_id < 9) {
                const uint4 * x8 = reinterpret_cast<const uint4 *>(out_f16);
                const float acc = wave_sum_dpp32(fdot2_u4_dec(rw, x8[threadIdx.x], 0.0f));
                if (lane == 0) s_reduce[wave_id] = acc;
            }
            lds_sync();
            if (threadIdx.x == 0) {
                router_logits[m_tile] =
                    ((s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]))
                  + ((s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]))
                  + s_reduce[8];
            }
            if (!inkling_last_block_arrive(fd->done_router, 128)) return;
            if (threadIdx.x < 32) {
                router_top8_wave_dec(router_logits, fd->router_bias, fd->groups, fd->coefficients, threadIdx.x);
            }
        }
    }
}

template<int KSplit, bool FuseFfnRead = false>
__global__ __launch_bounds__(KSplit * 32, 2) void gemv_o_post_conv_decode_144(
        const Q8Tile16 * __restrict__ o_weights, const InklingQ8Act * __restrict__ attn_q8,
        bool new_block, const float * __restrict__ current_res0, float * __restrict__ block_dst,
        const float * __restrict__ attn_conv, float * __restrict__ attn_history,
        float * __restrict__ residual_next, float * __restrict__ undo_attn_conv, InputStep step,
        const FfnReadDesc * __restrict__ d_ffn_read = nullptr, bool do_router = true) {
    const int m_tile = blockIdx.x;
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int ks = wave_id;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int k_blocks = q_width / 32;
    const Q8Tile16 * tiles = o_weights + size_t(m_tile) * k_blocks;
    float sum = dot_q8_tile16_range_pipelined<KSplit, k_blocks>(tiles, attn_q8, k_blocks, ks, lane, r, hq);
    sum = wave_xor1_add_dec(sum);
    __shared__ float partials[KSplit][16];
    if (hq == 0) partials[ks][r] = sum;
    lds_sync();
    if (wave_id == 0 && hq == 0) {
        const int row = m_tile * 16 + r;
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < KSplit; ++s) total += partials[s][r];
        const int pos = step.position();
        const float res0 = current_res0[row];
        if (new_block) block_dst[row] = res0;
        const int cur_slot = pos % 3;
        if (undo_attn_conv && pos >= 3) {
            undo_attn_conv[row] = attn_history[cur_slot * width + row];
        }
        const float r0 = 3 <= pos ? attn_history[((pos - 3) % 3) * width + row] : 0.0f;
        const float r1 = 2 <= pos ? attn_history[((pos - 2) % 3) * width + row] : 0.0f;
        const float r2 = 1 <= pos ? attn_history[((pos - 1) % 3) * width + row] : 0.0f;
        attn_history[cur_slot * width + row] = total;
        const float4 taps = reinterpret_cast<const float4 *>(attn_conv)[row];
        float csum = fmaf(r0, taps.x, 0.0f);
        csum = fmaf(r1, taps.y, csum);
        csum = fmaf(r2, taps.z, csum);
        csum = fmaf(total, taps.w, csum);
        const float cval = (csum + total) * 0.4472135954999579f;
        const float res_next = new_block ? cval : (cval + res0);
        residual_next[row] = res_next;
        if constexpr (FuseFfnRead) {
            partials[0][r] = res_next;
            partials[1][r] = res0;
        }
    }
    if constexpr (FuseFfnRead) {
        ffn_read_and_router_coop144_dev(d_ffn_read, do_router, new_block, &partials[0][0], &partials[1][0]);
    }
}

template<int count>
__global__ __launch_bounds__(block) void gemv_shared_tile16(MultiProjection requests) {
    const auto & layout = requests.rows[0];
    int m_tile = blockIdx.x;
    int op = 0;
    for (; op + 1 < layout.count; ++op) {
        const int tiles = (layout.op[op].rows + 15) >> 4;
        if (m_tile < tiles) break;
        m_tile -= tiles;
    }
    const auto & p = layout.op[op];
    const int hw = threadIdx.x >> 4;
    const int r = threadIdx.x & 15;
    const int row = (m_tile << 4) + r;
    const int blocks = p.in >> 5;
    const Q8Tile16 * tiles = static_cast<const Q8Tile16 *>(p.weights) + size_t(m_tile) * blocks;
    const float * xs[count];
    float sums[count]{};
    #pragma unroll
    for (int t = 0; t < count; ++t) xs[t] = requests.rows[t].op[op].x;
    if (row < p.rows) {
        for (int kb = hw; kb < blocks; kb += 8) {
            const Q8Tile16 & tw = tiles[kb];
            const uint4 v0 = *reinterpret_cast<const uint4 *>(&tw.values[r][0]);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(&tw.values[r][4]);
            const float sc = __half2float(tw.scales[r]);
            #pragma unroll
            for (int t = 0; t < count; ++t) {
                sums[t] = fmaf(sc, dot_q8_raw_unscaled(v0, v1, xs[t] + kb * 32), sums[t]);
            }
        }
    }
    __shared__ float partials[count][8][16];
    #pragma unroll
    for (int t = 0; t < count; ++t) partials[t][hw][r] = sums[t];
    __syncthreads();
    if (hw < count && row < p.rows) {
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 8; ++h) total += partials[hw][h][r];
        requests.rows[hw].op[op].y[row] = total;
    }
}

__global__ __launch_bounds__(block) void pack_ffn(ReadRows rows, float * output) {
    const int i = blockIdx.x * block + threadIdx.x;
    const int token = blockIdx.y;
    output[token * width + i] = rows.row[token][i];
}

__global__ __launch_bounds__(block) void lm_head(const Q8 * weights, const float * input, float * logits) {
    const int row = blockIdx.x * waves + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    if (row < vocabulary) {
        const float sum = q8_dot(weights + size_t(row) * (width / wave), input, width / wave, lane);
        if (lane == 0) {
            logits[row] = 30.0f * tanhf(sum / 30.0f);
        }
    }
}

__global__ __launch_bounds__(block) void lm_head_tile16_q8(
        const Q8Tile16 * __restrict__ weights, const InklingQ8Act * __restrict__ xq,
        float * __restrict__ logits) {
    const int m_tile = blockIdx.x;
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
    constexpr int blocks = width / 32;
    const Q8Tile16 * tiles = weights + size_t(m_tile) * blocks;
    float sum = dot_q8_tile16_range_pipelined<4, blocks>(tiles, xq, blocks, ks, lane, r, hq);
    sum = wave_xor1_add_dec(sum);
    __shared__ float partials[4][16];
    if (hq == 0) partials[ks][r] = sum;
    lds_sync();
    if (wave_id == 0 && hq == 0 && row < vocabulary) {
        const float total = (partials[0][r] + partials[1][r]) + (partials[2][r] + partials[3][r]);
        logits[row] = 30.0f * tanhf(total / 30.0f);
    }
}

template<bool WriteLogits, int KSplit = 4>
__global__ __launch_bounds__(KSplit * 32) void lm_head_tile16_q8_argmax(
        const Q8Tile16 * __restrict__ weights, const InklingQ8Act * __restrict__ xq,
        float * __restrict__ logits, float * __restrict__ out_val, int32_t * __restrict__ out_idx,
        int32_t * __restrict__ out_token = nullptr, uint32_t * __restrict__ done_counter = nullptr) {
    const int wave_id = threadIdx.x >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    const int ks = __builtin_amdgcn_readfirstlane(wave_id);
#else
    const int ks = wave_id;
#endif
    const int lane = threadIdx.x & 31;
    const int r = lane >> 1;
    const int hq = lane & 1;
    constexpr int blocks = width / 32;
    constexpr int m_tiles = (vocabulary + 15) / 16;
    __shared__ float partials[2][KSplit][16];

    const int t0 = (m_tiles * int(blockIdx.x)) / argmax_blocks;
    const int t1 = (m_tiles * (int(blockIdx.x) + 1)) / argmax_blocks;

    float best_val = -INFINITY;
    int32_t best_idx = 0x7fffffff;
    bool any_bad = false;

    for (int m_tile = t0; m_tile < t1; ++m_tile) {
        const int buf = (m_tile - t0) & 1;
        const Q8Tile16 * tiles = weights + size_t(m_tile) * blocks;
        float sum = dot_q8_tile16_range_pipelined<KSplit, blocks>(tiles, xq, blocks, ks, lane, r, hq);
        sum = wave_xor1_add_dec(sum);
        if (hq == 0) partials[buf][ks][r] = sum;
        lds_sync();
        if (wave_id == 0 && hq == 0) {
            const int row = (m_tile << 4) + r;
            if (row < vocabulary) {
                float total = 0.0f;
                if constexpr (KSplit == 4) {
                    total = (partials[buf][0][r] + partials[buf][1][r]) + (partials[buf][2][r] + partials[buf][3][r]);
                } else {
                    #pragma unroll
                    for (int s = 0; s < KSplit; ++s) total += partials[buf][s][r];
                }
                const float val = WriteLogits ? (30.0f * tanhf(total / 30.0f)) : total;
                if constexpr (WriteLogits) logits[row] = val;
                if (!isfinite(val)) {
                    any_bad = true;
                } else if (val > best_val || (val == best_val && row < best_idx)) {
                    best_val = val;
                    best_idx = row;
                }
            }
        }
    }

    if (wave_id == 0) {
        int bad_i = any_bad ? 1 : 0;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            bad_i |= __shfl_xor(bad_i, d, 32);
            const float ov = __shfl_xor(best_val, d, 32);
            const int32_t oi = __shfl_xor(best_idx, d, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            out_val[blockIdx.x] = bad_i ? NAN : best_val;
            out_idx[blockIdx.x] = bad_i ? -1 : best_idx;
        }
    }

    if (out_token && done_counter && inkling_last_block_arrive(done_counter, argmax_blocks)) {
        constexpr int Threads = KSplit * 32;
        constexpr int n_waves = KSplit;
        float r_val = -INFINITY;
        int32_t r_idx = 0;
        bool r_bad = false;
        bool r_has = false;
        for (int i = threadIdx.x; i < argmax_blocks; i += Threads) {
            const int32_t idx = out_idx[i];
            const float val = out_val[i];
            if (idx < 0 || !isfinite(val)) {
                r_bad = true;
            } else if (!r_has || val > r_val || (val == r_val && idx < r_idx)) {
                r_val = val;
                r_idx = idx;
                r_has = true;
            }
        }
        int bad_i = r_bad ? 1 : 0;
        int has_i = r_has ? 1 : 0;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            bad_i |= __shfl_xor(bad_i, d, 32);
            const float ov = __shfl_xor(r_val, d, 32);
            const int32_t oi = __shfl_xor(r_idx, d, 32);
            const int oh = __shfl_xor(has_i, d, 32);
            if (oh && (!has_i || ov > r_val || (ov == r_val && oi < r_idx))) {
                r_val = ov;
                r_idx = oi;
                has_i = 1;
            }
        }
        __shared__ float s_val[n_waves];
        __shared__ int32_t s_idx[n_waves];
        __shared__ int s_bad[n_waves];
        __shared__ int s_has[n_waves];
        if (lane == 0) {
            s_val[wave_id] = r_val;
            s_idx[wave_id] = r_idx;
            s_bad[wave_id] = bad_i;
            s_has[wave_id] = has_i;
        }
        lds_sync();
        if (threadIdx.x == 0) {
            float bv = s_val[0];
            int32_t bi = s_idx[0];
            int bad = s_bad[0];
            int has = s_has[0];
            #pragma unroll
            for (int w = 1; w < n_waves; ++w) {
                bad |= s_bad[w];
                if (s_has[w] && (!has || s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi))) {
                    bv = s_val[w];
                    bi = s_idx[w];
                    has = 1;
                }
            }
            *out_token = (bad || !has) ? -1 : bi;
        }
    }
}

__global__ __launch_bounds__(32) void quantize_rows_f16_to_q8(
        const _Float16 * __restrict__ src, InklingQ8Act * __restrict__ dst, int cols) {
    const int kb = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_blocks = cols >> 5;
    const float v = float(src[size_t(row) * cols + kb * 32 + lane]);
    inkling_quantize_wave_q8(v, dst[size_t(row) * k_blocks + kb], lane);
}

__global__ __launch_bounds__(32) void quantize_rows_f32_to_q8(
        const float * __restrict__ src, InklingQ8Act * __restrict__ dst, int cols) {
    const int kb = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_blocks = cols >> 5;
    const float v = src[size_t(row) * cols + kb * 32 + lane];
    inkling_quantize_wave_q8(v, dst[size_t(row) * k_blocks + kb], lane);
}

__global__ __launch_bounds__(block) void lm_head_raw_argmax(
        const Q8 * weights, const float * input, float * logits,
        float * out_val, int32_t * out_idx) {
    const int wave_id = threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    float best_val = -INFINITY;
    int32_t best_idx = 0;
    bool any_bad = false;

    for (int row = blockIdx.x * waves + wave_id; row < vocabulary; row += argmax_blocks * waves) {
        const float sum = q8_dot(weights + size_t(row) * (width / wave), input, width / wave, lane);
        if (lane == 0) {
            const float sc = 30.0f * tanhf(sum / 30.0f);
            if (logits) logits[row] = sc;
            if (!isfinite(sc)) {
                any_bad = true;
            } else if (sc > best_val || (sc == best_val && row < best_idx)) {
                best_val = sc;
                best_idx = row;
            }
        }
    }
    __shared__ float s_val[waves];
    __shared__ int32_t s_idx[waves];
    __shared__ int s_bad[waves];
    if (lane == 0) {
        s_val[wave_id] = best_val;
        s_idx[wave_id] = best_idx;
        s_bad[wave_id] = any_bad ? 1 : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        int bad = s_bad[0];
        #pragma unroll
        for (int w = 1; w < waves; ++w) {
            bad |= s_bad[w];
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        out_val[blockIdx.x] = bad ? NAN : bv;
        out_idx[blockIdx.x] = bad ? -1 : bi;
    }
}

__global__ __launch_bounds__(256) void reduce_argmax_blocks(
        const float * vals, const int32_t * idxs, int count, int32_t * out_token) {
    float best_val = -INFINITY;
    int32_t best_idx = 0;
    bool any_bad = false;
    bool has_any = false;
    for (int i = threadIdx.x; i < count; i += 256) {
        const int32_t idx = idxs[i];
        const float val = vals[i];
        if (idx < 0 || !isfinite(val)) {
            any_bad = true;
        } else if (!has_any || val > best_val || (val == best_val && idx < best_idx)) {
            best_val = val;
            best_idx = idx;
            has_any = true;
        }
    }
    int bad_i = any_bad ? 1 : 0;
    int has_i = has_any ? 1 : 0;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        bad_i |= __shfl_xor(bad_i, d, 32);
        const float ov = __shfl_xor(best_val, d, 32);
        const int32_t oi = __shfl_xor(best_idx, d, 32);
        const int oh = __shfl_xor(has_i, d, 32);
        if (oh && (!has_i || ov > best_val || (ov == best_val && oi < best_idx))) {
            best_val = ov;
            best_idx = oi;
            has_i = 1;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ int s_bad[8];
    __shared__ int s_has[8];
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_val[wave_id] = best_val;
        s_idx[wave_id] = best_idx;
        s_bad[wave_id] = bad_i;
        s_has[wave_id] = has_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        int bad = s_bad[0];
        int has = s_has[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            bad |= s_bad[w];
            if (s_has[w] && (!has || s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi))) {
                bv = s_val[w];
                bi = s_idx[w];
                has = 1;
            }
        }
        *out_token = (bad || !has) ? -1 : bi;
    }
}

// The ring stores the original projection. Static taps run oldest to newest;
// the input-dependent taps are laid out newest to oldest, once per KV head.
__device__ float convolve_rows(const float * rows, const float * weights, const float * dynamic, int channel) {
    const float * taps = weights + channel * 4;
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        sum = fmaf(rows[i], taps[i], sum);
    }
    if (dynamic) {
        const float * dt = dynamic + channel / dim * 4;
        for (int lag = 0; lag < 4; ++lag) {
            sum += dt[lag] * rows[3 - lag];
        }
    }
    return (sum + rows[3]) * (dynamic ? 1.0f / 3.0f : 0.4472135954999579f);
}

__device__ __forceinline__ float convolve(float current, const float * weights, float * history,
        const float * dynamic, int channels, int channel, int position) {
    const float r0 = 3 <= position ? history[(position - 3) % 3 * channels + channel] : 0.0f;
    const float r1 = 2 <= position ? history[(position - 2) % 3 * channels + channel] : 0.0f;
    const float r2 = 1 <= position ? history[(position - 1) % 3 * channels + channel] : 0.0f;
    history[position % 3 * channels + channel] = current;
    const float * taps = weights + channel * 4;
    float sum = fmaf(r0, taps[0], 0.0f);
    sum = fmaf(r1, taps[1], sum);
    sum = fmaf(r2, taps[2], sum);
    sum = fmaf(current, taps[3], sum);
    if (dynamic) {
        const float * dt = dynamic + channel / dim * 4;
        sum += dt[0] * current;
        sum += dt[1] * r2;
        sum += dt[2] * r1;
        sum += dt[3] * r0;
    }
    return (sum + current) * (dynamic ? 1.0f / 3.0f : 0.4472135954999579f);
}

__global__ __launch_bounds__(block) void prepare_kv(const float * k, const float * v,
        const float * k_conv, const float * v_conv, const float * k_dynamic, const float * v_dynamic,
        Slot slot, InputStep step, UndoVisit * undo) {
    const int position = step.position();
    const int channel = blockIdx.x * dim + threadIdx.x;
    __shared__ float shared[waves];
    const size_t index = size_t(position % slot.capacity) * kv_width + channel;
    if (undo) {
        if (position >= slot.capacity) {
            undo->key[channel] = slot.k[index];
            undo->value[channel] = slot.v[index];
        }
        if (position >= 3) {
            const int history_index = position % 3 * kv_width + channel;
            undo->k_conv[channel] = slot.history[history_index];
            undo->v_conv[channel] = slot.history[3 * kv_width + history_index];
        }
    }
    const float key = convolve(k[channel], k_conv, slot.history, k_dynamic, kv_width, channel, position);
    const float val = convolve(v[channel], v_conv, slot.history + 3 * kv_width,
        v_dynamic, kv_width, channel, position);
    const float k_sum = block_sum(key * key, shared);
    const float v_sum = block_sum(val * val, shared);
    const float clip = fminf(1.0f, 22.627416610717773f / (sqrtf(k_sum) + epsilon));
    const float inv = rsqrtf(v_sum / dim + epsilon);
    slot.k[index] = __float2half_rn(key * clip);
    slot.v[index] = __float2half_rn(val * inv);
}

__device__ void prepare_query_row(float * q, float * rel, const float * q_scale,
        const float * r_scale, int position, bool local) {
    const float tau = local || position < 8192 ? 1.0f : 1.0f + 0.1f * logf((position + 1) / 8192.0f);
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const float value = q[head * dim + lane] * q_scale[head * dim + lane];
    float r = 0.0f;
    if (lane < rel_width) {
        r = rel[head * rel_width + lane] * r_scale[head * rel_width + lane];
    }
    __shared__ float shared[waves];
    const float qs = block_sum(value * value, shared);
    const float rs = block_sum(r * r, shared);
    q[head * dim + lane] = value * fminf(1.0f, 22.627416610717773f / (sqrtf(qs) + epsilon)) * tau;
    if (lane < rel_width) {
        rel[head * rel_width + lane] = r * fminf(1.0f, 8.0f / (sqrtf(rs) + epsilon)) * tau;
    }
}

__global__ __launch_bounds__(block) void prepare_queries(float * q, float * rel, const float * q_scale,
        const float * r_scale, InputStep step, bool local) {
    prepare_query_row(q, rel, q_scale, r_scale, step.position(), local);
}

__device__ __forceinline__ float conv4_ch(float r0, float r1, float r2, float r3, float4 taps,
        bool has_dyn = false, float4 dt = float4{0.0f, 0.0f, 0.0f, 0.0f}) {
    float sum = 0.0f;
    sum = fmaf(r0, taps.x, sum);
    sum = fmaf(r1, taps.y, sum);
    sum = fmaf(r2, taps.z, sum);
    sum = fmaf(r3, taps.w, sum);
    if (has_dyn) {
        sum += dt.x * r3;
        sum += dt.y * r2;
        sum += dt.z * r1;
        sum += dt.w * r0;
    }
    return (sum + r3) * (has_dyn ? 1.0f / 3.0f : 0.4472135954999579f);
}

__global__ __launch_bounds__(128) void prepare_wide_kv(WideScratch * scratch, Slot slot,
        const float * k_conv, const float * v_conv, bool local, int position) {
    const int kv_head = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int c4 = kv_head * 32 + lane;
    const int c0 = c4 * 4;

    float4 kr[4]{}, vr[4]{};
    #pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
        const int source = t - lag;
        const int absolute = position + source;
        if (source >= 0) {
            kr[3 - lag] = reinterpret_cast<const float4 *>(scratch->k[source])[c4];
            vr[3 - lag] = reinterpret_cast<const float4 *>(scratch->v[source])[c4];
        } else if (absolute >= 0) {
            const size_t h = size_t(absolute % 3) * (kv_width / 4) + c4;
            kr[3 - lag] = reinterpret_cast<const float4 *>(slot.history)[h];
            vr[3 - lag] = reinterpret_cast<const float4 *>(slot.history + 3 * kv_width)[h];
        }
    }

    const float4 k_dt = !local
        ? *reinterpret_cast<const float4 *>(scratch->k_taps[t] + kv_head * 4)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 v_dt = !local
        ? *reinterpret_cast<const float4 *>(scratch->v_taps[t] + kv_head * 4)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};

    const float4 * kt = reinterpret_cast<const float4 *>(k_conv) + c0;
    const float4 * vt = reinterpret_cast<const float4 *>(v_conv) + c0;
    const float k0 = conv4_ch(kr[0].x, kr[1].x, kr[2].x, kr[3].x, kt[0], !local, k_dt);
    const float k1 = conv4_ch(kr[0].y, kr[1].y, kr[2].y, kr[3].y, kt[1], !local, k_dt);
    const float k2 = conv4_ch(kr[0].z, kr[1].z, kr[2].z, kr[3].z, kt[2], !local, k_dt);
    const float k3 = conv4_ch(kr[0].w, kr[1].w, kr[2].w, kr[3].w, kt[3], !local, k_dt);
    const float v0 = conv4_ch(vr[0].x, vr[1].x, vr[2].x, vr[3].x, vt[0], !local, v_dt);
    const float v1 = conv4_ch(vr[0].y, vr[1].y, vr[2].y, vr[3].y, vt[1], !local, v_dt);
    const float v2 = conv4_ch(vr[0].z, vr[1].z, vr[2].z, vr[3].z, vt[2], !local, v_dt);
    const float v3 = conv4_ch(vr[0].w, vr[1].w, vr[2].w, vr[3].w, vt[3], !local, v_dt);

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
}

__global__ __launch_bounds__(128) void prepare_wide_queries(WideScratch * scratch, const float * q_clip,
        const float * r_clip, int position, bool local) {
    const int head = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int pos = position + t;
    const float tau = local || pos < 8192 ? 1.0f : 1.0f + 0.1f * logf((pos + 1) / 8192.0f);

    float4 * qp = reinterpret_cast<float4 *>(scratch->q[t] + head * dim);
    const float4 * qsp = reinterpret_cast<const float4 *>(q_clip + head * dim);
    const float4 qv = qp[lane];
    const float4 qsv = qsp[lane];
    const float4 v{qv.x * qsv.x, qv.y * qsv.y, qv.z * qsv.z, qv.w * qsv.w};
    const float qs = wave_sum_all(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
    const float q_sc = fminf(1.0f, 22.627416610717773f / (sqrtf(qs) + epsilon)) * tau;
    qp[lane] = float4{v.x * q_sc, v.y * q_sc, v.z * q_sc, v.w * q_sc};

    const float r = lane < rel_width
        ? scratch->r[t][head * rel_width + lane] * r_clip[head * rel_width + lane]
        : 0.0f;
    const float rs = wave_sum_all(r * r);
    if (lane < rel_width) {
        scratch->r[t][head * rel_width + lane] =
            r * fminf(1.0f, 8.0f / (sqrtf(rs) + epsilon)) * tau;
    }
}

constexpr int kv_q8_page_tokens = 2048;
constexpr size_t kv_q8_page_bytes = size_t(kv_q8_page_tokens) * kv_width * sizeof(__half);
constexpr size_t kv_q8_sc_offset = size_t(kv_q8_page_tokens) * kv_width;
constexpr size_t kv_q8_f16_offset = kv_q8_sc_offset + size_t(kv_heads) * kv_q8_page_tokens * sizeof(__half);
constexpr int kv_q8_f16_rows = int((kv_q8_page_bytes - kv_q8_f16_offset) / (size_t(kv_width) * sizeof(__half)));
static_assert(kv_q8_page_bytes == (1u << 22));
static_assert(kv_q8_f16_offset % 16 == 0 && kv_q8_f16_rows == 1008);

__device__ __forceinline__ bool use_q8_kv_slot(const Slot & slot) {
    return slot.capacity >= kv_q8_page_tokens && (slot.capacity & (kv_q8_page_tokens - 1)) == 0;
}

__device__ __forceinline__ Slot resolve_f16_slot(const Slot & slot) {
    if (!use_q8_kv_slot(slot)) return slot;
    Slot out = slot;
    constexpr size_t half_off = kv_q8_f16_offset / sizeof(__half);
    out.k = slot.k + half_off;
    out.v = slot.v + half_off;
    return out;
}

__device__ __forceinline__ float wave_max_dpp32(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x114, 0xf, 0xf, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x118, 0xf, 0xf, true)));
    const int iv = __float_as_int(v);
    return fmaxf(__int_as_float(__builtin_amdgcn_readlane(iv, 15)),
                 __int_as_float(__builtin_amdgcn_readlane(iv, 31)));
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
#endif
}

__device__ __forceinline__ uint32_t inkling_pack_i8x4(float v0, float v1, float v2, float v3, float inv_sc) {
    auto q1 = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv_sc);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        return uint32_t(uint8_t(int8_t(q)));
    };
    return q1(v0) | (q1(v1) << 8) | (q1(v2) << 16) | (q1(v3) << 24);
}

__device__ __forceinline__ void quantize_kv_head_wave_q8(
        float f0, float f1, float f2, float f3, uint32_t & q8_out, __half & sc_out) {
    const float amax = wave_max_dpp32(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    const __half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
    const float sc_f = __half2float(sc_h);
    const float inv_sc = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
    q8_out = inkling_pack_i8x4(f0, f1, f2, f3, inv_sc);
    sc_out = sc_h;
}

__device__ __forceinline__ void store_kv_page_q8(
        __half * base, int row_i, int kv_head, int lane,
        uint2 f16_u2, uint32_t q8_u32, __half sc, bool write_f16) {
    char * const page = reinterpret_cast<char *>(base) + (size_t(uint32_t(row_i) >> 11) << 22);
    const int in_page = row_i & 2047;
    reinterpret_cast<uint32_t *>(page)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane] = q8_u32;
    if (lane == 0) {
        reinterpret_cast<__half *>(page + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page] = sc;
    }
    if (write_f16) {
        reinterpret_cast<uint2 *>(page + kv_q8_f16_offset)[(size_t(row_i) * kv_heads + kv_head) * 32 + lane] = f16_u2;
    }
}

__device__ __forceinline__ uint4 load_slot_kv_u4(
        const __half * base, int row_i, int kv_head, int c8, bool q8_slot, int position) {
    if (!q8_slot) {
        return *reinterpret_cast<const uint4 *>(base + (size_t(row_i) * kv_heads + kv_head) * dim + c8 * 8);
    }
    if (position <= kv_q8_f16_rows && row_i < kv_q8_f16_rows) {
        const char * const page0 = reinterpret_cast<const char *>(base);
        return *reinterpret_cast<const uint4 *>(
            page0 + kv_q8_f16_offset + ((size_t(row_i) * kv_heads + kv_head) * dim + c8 * 8) * sizeof(__half));
    }
    const char * const page = reinterpret_cast<const char *>(base) + (size_t(uint32_t(row_i) >> 11) << 22);
    const int in_page = row_i & 2047;
    const uint2 u8 = *reinterpret_cast<const uint2 *>(page + (size_t(in_page) * kv_heads + kv_head) * dim + c8 * 8);
    const __half sc = reinterpret_cast<const __half *>(page + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page];
    const _Float16 hsc = static_cast<_Float16>(sc);
    return inkling_u8x8_to_u4(u8.x ^ 0x80808080u, u8.y ^ 0x80808080u, InklingHalf2{hsc, hsc});
}

__device__ __forceinline__ __half load_slot_kv_half(
        const __half * base, int row_i, int kv_head, int col, bool q8_slot, int position) {
    if (!q8_slot) {
        return base[(size_t(row_i) * kv_heads + kv_head) * dim + col];
    }
    if (position <= kv_q8_f16_rows && row_i < kv_q8_f16_rows) {
        const char * const page0 = reinterpret_cast<const char *>(base);
        return reinterpret_cast<const __half *>(page0 + kv_q8_f16_offset)[(size_t(row_i) * kv_heads + kv_head) * dim + col];
    }
    const char * const page = reinterpret_cast<const char *>(base) + (size_t(uint32_t(row_i) >> 11) << 22);
    const int in_page = row_i & 2047;
    const int8_t qv = reinterpret_cast<const int8_t *>(page)[(size_t(in_page) * kv_heads + kv_head) * dim + col];
    const __half sc = reinterpret_cast<const __half *>(page + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page];
    return __float2half_rn(float(qv) * __half2float(sc));
}

__device__ __forceinline__ void prepare_k_head_wave_lowreg(
        const float * __restrict__ k, const float * __restrict__ k_conv,
        const float * __restrict__ k_dynamic, Slot slot, int position,
        int kv_head, int lane, UndoVisit * undo, uint2 * __restrict__ s_k_cur) {
    const int c4 = kv_head * 32 + lane;
    const int c0 = c4 * 4;
    const bool q8_slot = use_q8_kv_slot(slot);
    const int row_i = q8_slot ? (position & (slot.capacity - 1)) : (position % slot.capacity);
    const size_t index4 = size_t(row_i) * (kv_width / 4) + c4;
    const size_t cur_h = size_t(position % 3) * (kv_width / 4) + c4;
    const bool has_dyn = k_dynamic != nullptr;

    if (undo) {
        if (position >= slot.capacity) {
            if (q8_slot) {
                const char * const page = reinterpret_cast<const char *>(slot.k) + (size_t(uint32_t(row_i) >> 11) << 22);
                const int in_page = row_i & 2047;
                reinterpret_cast<uint32_t *>(undo->key)[c4] =
                    reinterpret_cast<const uint32_t *>(page)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
                if (lane == 0) {
                    undo->key[512 + kv_head] =
                        reinterpret_cast<const __half *>(page + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page];
                }
            } else {
                __builtin_memcpy(undo->key + c0, reinterpret_cast<const uint2 *>(slot.k) + index4, 8);
            }
        }
        if (position >= 3) {
            reinterpret_cast<float4 *>(undo->k_conv)[c4] = reinterpret_cast<const float4 *>(slot.history)[cur_h];
        }
    }
    const float4 kr0 = 3 <= position
        ? reinterpret_cast<const float4 *>(slot.history)[size_t((position - 3) % 3) * (kv_width / 4) + c4]
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 kr1 = 2 <= position
        ? reinterpret_cast<const float4 *>(slot.history)[size_t((position - 2) % 3) * (kv_width / 4) + c4]
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 kr2 = 1 <= position
        ? reinterpret_cast<const float4 *>(slot.history)[size_t((position - 1) % 3) * (kv_width / 4) + c4]
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 kr3 = reinterpret_cast<const float4 *>(k)[c4];
    reinterpret_cast<float4 *>(slot.history)[cur_h] = kr3;

    const float4 k_dt = has_dyn
        ? *reinterpret_cast<const float4 *>(k_dynamic + kv_head * 4)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 * kt = reinterpret_cast<const float4 *>(k_conv) + c0;
    const float k0 = conv4_ch(kr0.x, kr1.x, kr2.x, kr3.x, kt[0], has_dyn, k_dt);
    const float k1 = conv4_ch(kr0.y, kr1.y, kr2.y, kr3.y, kt[1], has_dyn, k_dt);
    const float k2 = conv4_ch(kr0.z, kr1.z, kr2.z, kr3.z, kt[2], has_dyn, k_dt);
    const float k3 = conv4_ch(kr0.w, kr1.w, kr2.w, kr3.w, kt[3], has_dyn, k_dt);
    const float ks = wave_sum_dpp32(fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3))));
    const float k_sc = fminf(1.0f, 22.627416610717773f / (sqrtf(ks) + epsilon));
    const float qk0 = k0 * k_sc, qk1 = k1 * k_sc, qk2 = k2 * k_sc, qk3 = k3 * k_sc;
    struct { __half2 a, b; } kh{__floats2half2_rn(qk0, qk1), __floats2half2_rn(qk2, qk3)};
    uint2 ku;
    __builtin_memcpy(&ku, &kh, 8);
    if (q8_slot) {
        uint32_t k_q8;
        __half k_qsc;
        quantize_kv_head_wave_q8(qk0, qk1, qk2, qk3, k_q8, k_qsc);
        store_kv_page_q8(slot.k, row_i, kv_head, lane, ku, k_q8, k_qsc, position < kv_q8_f16_rows);
    } else {
        reinterpret_cast<uint2 *>(slot.k)[index4] = ku;
    }
    s_k_cur[lane] = ku;
}

__device__ __forceinline__ void prepare_v_head_wave_lowreg(
        const float * __restrict__ v, const float * __restrict__ v_conv,
        const float * __restrict__ v_dynamic, Slot slot, int position,
        int kv_head, int lane, UndoVisit * undo, uint2 * __restrict__ s_v_cur) {
    const int c4 = kv_head * 32 + lane;
    const int c0 = c4 * 4;
    const bool q8_slot = use_q8_kv_slot(slot);
    const int row_i = q8_slot ? (position & (slot.capacity - 1)) : (position % slot.capacity);
    const size_t index4 = size_t(row_i) * (kv_width / 4) + c4;
    const size_t cur_h = size_t(position % 3) * (kv_width / 4) + c4;
    const bool has_dyn = v_dynamic != nullptr;
    float * v_hist = slot.history + 3 * kv_width;
    if (undo) {
        if (position >= slot.capacity) {
            if (q8_slot) {
                const char * const page = reinterpret_cast<const char *>(slot.v) + (size_t(uint32_t(row_i) >> 11) << 22);
                const int in_page = row_i & 2047;
                reinterpret_cast<uint32_t *>(undo->value)[c4] =
                    reinterpret_cast<const uint32_t *>(page)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
                if (lane == 0) {
                    undo->value[512 + kv_head] =
                        reinterpret_cast<const __half *>(page + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page];
                }
            } else {
                __builtin_memcpy(undo->value + c0, reinterpret_cast<const uint2 *>(slot.v) + index4, 8);
            }
        }
        if (position >= 3) {
            reinterpret_cast<float4 *>(undo->v_conv)[c4] = reinterpret_cast<const float4 *>(v_hist)[cur_h];
        }
    }
    const float4 vr0 = 3 <= position
        ? reinterpret_cast<const float4 *>(v_hist)[size_t((position - 3) % 3) * (kv_width / 4) + c4]
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 vr1 = 2 <= position
        ? reinterpret_cast<const float4 *>(v_hist)[size_t((position - 2) % 3) * (kv_width / 4) + c4]
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 vr2 = 1 <= position
        ? reinterpret_cast<const float4 *>(v_hist)[size_t((position - 1) % 3) * (kv_width / 4) + c4]
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 vr3 = reinterpret_cast<const float4 *>(v)[c4];
    reinterpret_cast<float4 *>(v_hist)[cur_h] = vr3;

    const float4 v_dt = has_dyn
        ? *reinterpret_cast<const float4 *>(v_dynamic + kv_head * 4)
        : float4{0.0f, 0.0f, 0.0f, 0.0f};
    const float4 * vt = reinterpret_cast<const float4 *>(v_conv) + c0;
    const float v0 = conv4_ch(vr0.x, vr1.x, vr2.x, vr3.x, vt[0], has_dyn, v_dt);
    const float v1 = conv4_ch(vr0.y, vr1.y, vr2.y, vr3.y, vt[1], has_dyn, v_dt);
    const float v2 = conv4_ch(vr0.z, vr1.z, vr2.z, vr3.z, vt[2], has_dyn, v_dt);
    const float v3 = conv4_ch(vr0.w, vr1.w, vr2.w, vr3.w, vt[3], has_dyn, v_dt);
    const float vs = wave_sum_dpp32(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
    const float v_sc = rsqrtf(vs / dim + epsilon);
    const float qv0 = v0 * v_sc, qv1 = v1 * v_sc, qv2 = v2 * v_sc, qv3 = v3 * v_sc;
    struct { __half2 a, b; } vh{__floats2half2_rn(qv0, qv1), __floats2half2_rn(qv2, qv3)};
    uint2 vu;
    __builtin_memcpy(&vu, &vh, 8);
    if (q8_slot) {
        uint32_t v_q8;
        __half v_qsc;
        quantize_kv_head_wave_q8(qv0, qv1, qv2, qv3, v_q8, v_qsc);
        store_kv_page_q8(slot.v, row_i, kv_head, lane, vu, v_q8, v_qsc, position < kv_q8_f16_rows);
    } else {
        reinterpret_cast<uint2 *>(slot.v)[index4] = vu;
    }
    s_v_cur[lane] = vu;
}

__device__ __forceinline__ void prepare_kv_head_wave_lowreg(
        const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ k_conv, const float * __restrict__ v_conv,
        const float * __restrict__ k_dynamic, const float * __restrict__ v_dynamic,
        Slot slot, int position, int kv_head, int lane, UndoVisit * undo,
        uint2 * __restrict__ s_k_cur, uint2 * __restrict__ s_v_cur) {
    prepare_k_head_wave_lowreg(k, k_conv, k_dynamic, slot, position, kv_head, lane, undo, s_k_cur);
    prepare_v_head_wave_lowreg(v, v_conv, v_dynamic, slot, position, kv_head, lane, undo, s_v_cur);
}

// Four independent waves per group, each reducing a stripe of the chunk
// with online softmax. A following kernel combines the stripes and the sink.
__device__ void attend_row(const float * q, const float * r, const float * bias,
        const float * sink, Slot slot, int position, bool local, float * partial,
        const __half * pending_k, const __half * pending_v, int pending_start) {
    const int head = blockIdx.x;
    const int kv_head = head / (q_heads / kv_heads);
    const int chunk = blockIdx.y;
    const int lane = threadIdx.x % wave;
    const int stripe = threadIdx.x / wave;
    const int first = local ? max(0, position - window + 1) : 0;
    const int start = first + chunk * cache_chunk;
    if (start > position) return;
    const int end = min(position + 1, start + cache_chunk);
    q += head * dim;
    r += head * rel_width;
    float q_vec[4], sums[4] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_vec[i] = q[lane + i * wave];
    }
    float max_score = -INFINITY;
    float norm = 0.0f;
    for (int pos = start + stripe; pos < end; pos += waves) {
        const bool pending = pending_k && pos >= pending_start;
        const int row = pending ? pos - pending_start : pos % slot.capacity;
        const auto * keys = pending ? pending_k : slot.k;
        const auto * values = pending ? pending_v : slot.v;
        const size_t index = size_t(row) * kv_width + kv_head * dim + lane;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(q_vec[i], __half2float(keys[index + i * wave]), dot);
        }
        const int distance = position - pos;
        const float rd = distance < window && lane < rel_width
            ? r[lane] * bias[distance * rel_width + lane] : 0.0f;
        const float mask = __half2float(__float2half_rn(__shfl(wave_sum(rd), 0, wave) - sink[head]));
        const float score = __shfl(wave_sum(dot), 0, wave) * scale_attn + mask;
        const float revised = fmaxf(max_score, score);
        const float old_weight = expf(max_score - revised);
        const float weight = expf(score - revised);
        norm = fmaf(norm, old_weight, weight);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sums[i] = fmaf(sums[i], old_weight, weight * __half2float(values[index + i * wave]));
        }
        max_score = revised;
    }
    float * dst = partial + ((chunk * q_heads + head) * waves + stripe) * partial_width;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[lane + i * wave] = sums[i];
    }
    if (lane == 0) {
        dst[dim] = max_score;
        dst[dim + 1] = norm;
    }
}

__global__ __launch_bounds__(block) void attend(const float * q, const float * r, const float * bias,
        const float * sink, Slot slot, InputStep step, bool local, float * partial) {
    attend_row(q, r, bias, sink, slot, step.position(), local, partial, nullptr, nullptr, 0);
}

__device__ __forceinline__ uint2 decode_q8_u32_to_u2(uint32_t q8_u32, __half sc) {
    const _Float16 h = static_cast<_Float16>(sc);
    const Half2 sc2{h, h};
    const uint32_t u = q8_u32 ^ 0x80808080u;
    const uint32_t b01 = __builtin_amdgcn_perm(0x00006464u, u, 0x04010400u);
    const uint32_t b23 = __builtin_amdgcn_perm(0x00006464u, u, 0x04030402u);
    Half2 h01, h23;
    __builtin_memcpy(&h01, &b01, 4);
    __builtin_memcpy(&h23, &b23, 4);
    constexpr Half2 neg_bias{static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    struct { Half2 a, b; } packed{(h01 + neg_bias) * sc2, (h23 + neg_bias) * sc2};
    uint2 out;
    __builtin_memcpy(&out, &packed, 8);
    return out;
}

__device__ __forceinline__ void prepare_q_rel_wave(
        const float * q, const float * r, const float * q_scale, const float * r_scale,
        int head, int position, bool local, int lane,
        Half2 & qh0, Half2 & qh1, float & r_val,
        float4 * qf_out = nullptr) {
    const float tau = local || position < 8192 ? 1.0f : 1.0f + 0.1f * logf((position + 1) / 8192.0f);
    const float4 qv = reinterpret_cast<const float4 *>(q + head * dim)[lane];
    const float4 qsv = reinterpret_cast<const float4 *>(q_scale + head * dim)[lane];
    const float4 val{qv.x * qsv.x, qv.y * qsv.y, qv.z * qsv.z, qv.w * qsv.w};
    const float qs = wave_sum_dpp32(fmaf(val.x, val.x, fmaf(val.y, val.y, fmaf(val.z, val.z, val.w * val.w))));
    const float q_sc = fminf(1.0f, 22.627416610717773f / (sqrtf(qs) + epsilon)) * tau;
    const float4 qf{val.x * q_sc, val.y * q_sc, val.z * q_sc, val.w * q_sc};
    if (qf_out) *qf_out = qf;
    qh0 = Half2{static_cast<_Float16>(qf.x), static_cast<_Float16>(qf.y)};
    qh1 = Half2{static_cast<_Float16>(qf.z), static_cast<_Float16>(qf.w)};

    const float rv = lane < rel_width ? r[head * rel_width + lane] * r_scale[head * rel_width + lane] : 0.0f;
    const float rs = wave_sum_dpp16(rv * rv);
    r_val = lane < rel_width ? (rv * fminf(1.0f, 8.0f / (sqrtf(rs) + epsilon)) * tau) : 0.0f;
}

__device__ __forceinline__ void prepare_q_rel_q8_wave(
        const float * q, const float * r, const float * q_scale, const float * r_scale,
        int head, int position, bool local, int lane,
        bool use_q8, bool need_f16_q,
        Half2 & qh0_dst, Half2 & qh1_dst, float & rval_dst,
        uint32_t & qi8_dst, float & qsc_dst) {
    float4 qf{};
    Half2 qh0_w, qh1_w;
    float rv_w = 0.0f;
    prepare_q_rel_wave(q, r, q_scale, r_scale, head, position, local, lane, qh0_w, qh1_w, rv_w,
        use_q8 ? &qf : nullptr);
    if (need_f16_q) {
        qh0_dst = qh0_w;
        qh1_dst = qh1_w;
    }
    rval_dst = rv_w;
    if (use_q8) {
        const float amax = wave_max_dpp32(fmaxf(fmaxf(fabsf(qf.x), fabsf(qf.y)), fmaxf(fabsf(qf.z), fabsf(qf.w))));
        const float q_sc = amax * (1.0f / 127.0f);
        const float inv_q = amax > 0.0f ? (127.0f / amax) : 0.0f;
        qi8_dst = inkling_pack_i8x4(qf.x, qf.y, qf.z, qf.w, inv_q);
        if (lane == 0) qsc_dst = q_sc * scale_attn;
    }
}

__device__ __forceinline__ void load_chunk_q8_scales(
        const Slot & slot, int kv_head, int start, int hist_cnt, int tid, int nthreads,
        __half * __restrict__ s_k_sc, __half * __restrict__ s_v_sc) {
    const int row_start = start & (slot.capacity - 1);
    const size_t page_byte_off = size_t(uint32_t(row_start) >> 11) << 22;
    const int page_in_start = row_start & 2047;
    const __half * __restrict__ k_src = reinterpret_cast<const __half *>(
        reinterpret_cast<const char *>(slot.k) + page_byte_off + kv_q8_sc_offset)
        + size_t(kv_head) * kv_q8_page_tokens + page_in_start;
    const __half * __restrict__ v_src = reinterpret_cast<const __half *>(
        reinterpret_cast<const char *>(slot.v) + page_byte_off + kv_q8_sc_offset)
        + size_t(kv_head) * kv_q8_page_tokens + page_in_start;
    for (int i = tid; i < hist_cnt; i += nthreads) {
        s_k_sc[i] = k_src[i];
        s_v_sc[i] = v_src[i];
    }
}

template<bool HasCur = true, int Stride = 2>
__device__ __forceinline__ void attend_stripe_1head_f16(
        Half2 qh0, Half2 qh1, float r_val,
        const float * __restrict__ bias, float sink_val,
        Slot slot, int position, int kv_head, int lane, int start, int end,
        const uint2 * __restrict__ s_k_cur, const uint2 * __restrict__ s_v_cur,
        float (&sums)[4], float & max_score, float & norm, bool has_cur = HasCur) {
    if (start >= end) return;
    const int hist_end = readfirst_dec_i(has_cur ? min(end, position) : end);
    const bool q8_slot = use_q8_kv_slot(slot);
    const bool use_q8_decode = q8_slot && (position >= kv_q8_f16_rows);
    const Slot eff_slot = (q8_slot && !use_q8_decode) ? resolve_f16_slot(slot) : slot;
    const int cap = readfirst_dec_i(eff_slot.capacity);
    const int cap_mask = readfirst_dec_i(cap - 1);
    const bool no_wrap = (hist_end <= cap);
    auto load_kv_hist = [&](int p, uint2 & k4, uint2 & v4, float & b_val) {
        const int sp = readfirst_dec_i(p);
        const int row_i = no_wrap ? sp : (sp & cap_mask);
        if (use_q8_decode) {
            const size_t page_byte_off = size_t(uint32_t(row_i) >> 11) << 22;
            const int in_page = row_i & 2047;
            const char * const kp = reinterpret_cast<const char *>(eff_slot.k) + page_byte_off;
            const char * const vp = reinterpret_cast<const char *>(eff_slot.v) + page_byte_off;
            const size_t q8_idx = (size_t(in_page) * kv_heads + kv_head) * 32 + lane;
            const uint32_t kq = reinterpret_cast<const uint32_t *>(kp)[q8_idx];
            const uint32_t vq = reinterpret_cast<const uint32_t *>(vp)[q8_idx];
            const __half ksc = reinterpret_cast<const __half *>(kp + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page];
            const __half vsc = reinterpret_cast<const __half *>(vp + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page];
            k4 = decode_q8_u32_to_u2(kq, ksc);
            v4 = decode_q8_u32_to_u2(vq, vsc);
        } else {
            const size_t kv_base4 = (size_t(uint32_t(row_i)) * size_t(kv_heads) + size_t(kv_head)) * 32 + size_t(lane);
            k4 = reinterpret_cast<const uint2 *>(eff_slot.k)[kv_base4];
            v4 = reinterpret_cast<const uint2 *>(eff_slot.v)[kv_base4];
        }
        const int distance = readfirst_dec_i(position - sp);
        b_val = (distance < window && lane < rel_width)
            ? bias[distance * rel_width + lane] : 0.0f;
    };
    auto eval_kv = [&](uint2 k_raw, uint2 v_raw, float b_val) {
        struct { Half2 h0, h1; } kh, vh;
        __builtin_memcpy(&kh, &k_raw, 8);
        __builtin_memcpy(&vh, &v_raw, 8);
        float dot = 0.0f;
        #if defined(__HIP_DEVICE_COMPILE__)
        dot = __builtin_amdgcn_fdot2(qh0, kh.h0, dot, false);
        dot = __builtin_amdgcn_fdot2(qh1, kh.h1, dot, false);
        #endif
        const float rd = r_val * b_val;
        const float mask = __half2float(__float2half_rn(wave_sum_dpp16(rd) - sink_val));
        const float score = wave_sum_dpp32(dot) * scale_attn + mask;
        const float revised = fmaxf(max_score, score);
        const float old_weight = max_score == -INFINITY ? 0.0f : __expf(max_score - revised);
        const float weight = __expf(score - revised);
        norm = fmaf(norm, old_weight, weight);
        sums[0] = fmaf(sums[0], old_weight, weight * float(vh.h0[0]));
        sums[1] = fmaf(sums[1], old_weight, weight * float(vh.h0[1]));
        sums[2] = fmaf(sums[2], old_weight, weight * float(vh.h1[0]));
        sums[3] = fmaf(sums[3], old_weight, weight * float(vh.h1[1]));
        max_score = revised;
    };
    if (start < hist_end) {
        int pos = readfirst_dec_i(start);
        uint2 k_cur, v_cur;
        float b_cur;
        load_kv_hist(pos, k_cur, v_cur, b_cur);
        #pragma nounroll
        for (; pos + Stride < hist_end; pos = readfirst_dec_i(pos + Stride)) {
            uint2 k_nxt, v_nxt;
            float b_nxt;
            load_kv_hist(readfirst_dec_i(pos + Stride), k_nxt, v_nxt, b_nxt);
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            #endif
            eval_kv(k_cur, v_cur, b_cur);
            k_cur = k_nxt;
            v_cur = v_nxt;
            b_cur = b_nxt;
        }
        eval_kv(k_cur, v_cur, b_cur);
    }
    if (has_cur && position >= start && position < end && ((position - start) & (Stride - 1)) == 0) {
        const float b_cur0 = (lane < rel_width) ? bias[lane] : 0.0f;
        eval_kv(s_k_cur[lane], s_v_cur[lane], b_cur0);
    }
}

template<bool HasCur = true, int Stride = 8>
__device__ __forceinline__ void attend_stripe_3head_f16(
        const Half2 (&qh0)[3], const Half2 (&qh1)[3], const float (&r_val)[3],
        const float * __restrict__ bias, const float (&sink_val)[3],
        Slot slot, int position, int kv_head, int lane, int start, int end,
        const uint2 * __restrict__ s_k_cur, const uint2 * __restrict__ s_v_cur,
        float (&sums)[3][4], float (&max_score)[3], float (&norm)[3], bool has_cur = HasCur) {
    if (start >= end) return;
    const int hist_end = readfirst_dec_i(has_cur ? min(end, position) : end);
    const int cap = readfirst_dec_i(slot.capacity);
    const int cap_mask = readfirst_dec_i(cap - 1);
    const bool no_wrap = (hist_end <= cap);
    auto load_kv_hist = [&](int p, uint2 & k4, uint2 & v4, float & b_val) {
        const int sp = readfirst_dec_i(p);
        const int row_i = no_wrap ? sp : (sp & cap_mask);
        const size_t kv_base4 = (size_t(uint32_t(row_i)) * size_t(kv_heads) + size_t(kv_head)) * 32 + size_t(lane);
        k4 = reinterpret_cast<const uint2 *>(slot.k)[kv_base4];
        v4 = reinterpret_cast<const uint2 *>(slot.v)[kv_base4];
        const int distance = readfirst_dec_i(position - sp);
        b_val = (distance < window && lane < rel_width)
            ? bias[distance * rel_width + lane] : 0.0f;
    };
    auto eval_kv = [&](uint2 k_raw, uint2 v_raw, float b_val) {
        struct { Half2 h0, h1; } kh, vh;
        __builtin_memcpy(&kh, &k_raw, 8);
        __builtin_memcpy(&vh, &v_raw, 8);
        const float v0 = float(vh.h0[0]);
        const float v1 = float(vh.h0[1]);
        const float v2 = float(vh.h1[0]);
        const float v3 = float(vh.h1[1]);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = 0.0f;
            #if defined(__HIP_DEVICE_COMPILE__)
            dot = __builtin_amdgcn_fdot2(qh0[g], kh.h0, dot, false);
            dot = __builtin_amdgcn_fdot2(qh1[g], kh.h1, dot, false);
            #endif
            const float rd = r_val[g] * b_val;
            const float mask = __half2float(__float2half_rn(wave_sum_dpp16(rd) - sink_val[g]));
            const float score = wave_sum_dpp32(dot) * scale_attn + mask;
            const float ms = max_score[g];
            const float revised = fmaxf(ms, score);
            const float old_weight = ms == -INFINITY ? 0.0f : __expf(ms - revised);
            const float weight = __expf(score - revised);
            norm[g] = fmaf(norm[g], old_weight, weight);
            sums[g][0] = fmaf(sums[g][0], old_weight, weight * v0);
            sums[g][1] = fmaf(sums[g][1], old_weight, weight * v1);
            sums[g][2] = fmaf(sums[g][2], old_weight, weight * v2);
            sums[g][3] = fmaf(sums[g][3], old_weight, weight * v3);
            max_score[g] = revised;
        }
    };
    if (start < hist_end) {
        const bool all_far = (position - hist_end >= window - 1);
        auto load_kv_hist_coords = [&](int p, uint2 & k4, uint2 & v4) {
            const int sp = readfirst_dec_i(p);
            const int row_i = no_wrap ? sp : (sp & cap_mask);
            const size_t kv_base4 = (size_t(uint32_t(row_i)) * size_t(kv_heads) + size_t(kv_head)) * 32 + size_t(lane);
            k4 = reinterpret_cast<const uint2 *>(slot.k)[kv_base4];
            v4 = reinterpret_cast<const uint2 *>(slot.v)[kv_base4];
        };
        if (all_far) {
            const float far_mask[3] = {
                __half2float(__float2half_rn(0.0f - sink_val[0])),
                __half2float(__float2half_rn(0.0f - sink_val[1])),
                __half2float(__float2half_rn(0.0f - sink_val[2]))
            };
            auto eval_kv_far = [&](uint2 k_raw, uint2 v_raw) {
                struct { Half2 h0, h1; } kh, vh;
                __builtin_memcpy(&kh, &k_raw, 8);
                __builtin_memcpy(&vh, &v_raw, 8);
                const float v0 = float(vh.h0[0]);
                const float v1 = float(vh.h0[1]);
                const float v2 = float(vh.h1[0]);
                const float v3 = float(vh.h1[1]);
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float dot = 0.0f;
                    #if defined(__HIP_DEVICE_COMPILE__)
                    dot = __builtin_amdgcn_fdot2(qh0[g], kh.h0, dot, false);
                    dot = __builtin_amdgcn_fdot2(qh1[g], kh.h1, dot, false);
                    #endif
                    const float score = wave_sum_dpp32(dot) * scale_attn + far_mask[g];
                    const float ms = max_score[g];
                    const float revised = fmaxf(ms, score);
                    const float old_weight = ms == -INFINITY ? 0.0f : __expf(ms - revised);
                    const float weight = __expf(score - revised);
                    norm[g] = fmaf(norm[g], old_weight, weight);
                    sums[g][0] = fmaf(sums[g][0], old_weight, weight * v0);
                    sums[g][1] = fmaf(sums[g][1], old_weight, weight * v1);
                    sums[g][2] = fmaf(sums[g][2], old_weight, weight * v2);
                    sums[g][3] = fmaf(sums[g][3], old_weight, weight * v3);
                    max_score[g] = revised;
                }
            };
            int pos = readfirst_dec_i(start);
            uint2 k_cur, v_cur;
            load_kv_hist_coords(pos, k_cur, v_cur);
            #pragma nounroll
            for (; pos + Stride < hist_end; pos = readfirst_dec_i(pos + Stride)) {
                uint2 k_nxt, v_nxt;
                load_kv_hist_coords(readfirst_dec_i(pos + Stride), k_nxt, v_nxt);
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                eval_kv_far(k_cur, v_cur);
                k_cur = k_nxt;
                v_cur = v_nxt;
            }
            eval_kv_far(k_cur, v_cur);
        } else {
            int pos = readfirst_dec_i(start);
            uint2 k_cur, v_cur;
            float b_cur;
            load_kv_hist(pos, k_cur, v_cur, b_cur);
            #pragma nounroll
            for (; pos + Stride < hist_end; pos = readfirst_dec_i(pos + Stride)) {
                uint2 k_nxt, v_nxt;
                float b_nxt;
                load_kv_hist(readfirst_dec_i(pos + Stride), k_nxt, v_nxt, b_nxt);
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                eval_kv(k_cur, v_cur, b_cur);
                k_cur = k_nxt;
                v_cur = v_nxt;
                b_cur = b_nxt;
            }
            eval_kv(k_cur, v_cur, b_cur);
        }
    }
    if (has_cur && position >= start && position < end && ((position - start) & (Stride - 1)) == 0) {
        const float b_cur0 = (lane < rel_width) ? bias[lane] : 0.0f;
        eval_kv(s_k_cur[lane], s_v_cur[lane], b_cur0);
    }
}

template<bool HasCur = true, int Stride = 8>
__device__ __forceinline__ void attend_stripe_3head_q8(
        const uint32_t (&q_i8)[3], const float (&q_sc_attn)[3],
        const __half * __restrict__ s_k_sc, const __half * __restrict__ s_v_sc,
        const Half2 (* __restrict__ s_qh0)[32], const Half2 (* __restrict__ s_qh1)[32],
        const float (* __restrict__ s_rval)[32],
        const float * __restrict__ bias, const float (&sink_val)[3],
        Slot slot, int position, int kv_head, int lane, int start, int end, int stripe,
        const uint2 * __restrict__ s_k_cur, const uint2 * __restrict__ s_v_cur,
        float (&sums)[3][4], float (&max_score)[3], float (&norm)[3], bool has_cur) {
    if (start >= end) return;
    const int hist_end = readfirst_dec_i(has_cur ? min(end, position) : end);
    const int rel_end = readfirst_dec_i(hist_end - start);
    int rel = readfirst_dec_i(stripe);
    if (rel < rel_end) {
        const int row_start = readfirst_dec_i(start & (slot.capacity - 1));
        const size_t page_byte_off = size_t(uint32_t(row_start) >> 11) << 22;
        const int page_in_start = readfirst_dec_i(row_start & 2047);
        const char * __restrict__ k_page = reinterpret_cast<const char *>(slot.k) + page_byte_off;
        const char * __restrict__ v_page = reinterpret_cast<const char *>(slot.v) + page_byte_off;
        constexpr uint32_t step_bytes = uint32_t(Stride * kv_heads * dim);
        uint32_t kv_off = uint32_t(((page_in_start + rel) * kv_heads + kv_head) * 32 + lane) * 4u;
        const bool all_far = (position - hist_end >= window - 1);
        if (all_far) {
            const float far_mask[3] = {
                __half2float(__float2half_rn(0.0f - sink_val[0])),
                __half2float(__float2half_rn(0.0f - sink_val[1])),
                __half2float(__float2half_rn(0.0f - sink_val[2]))
            };
            auto eval_q8_far = [&](uint32_t k_raw, uint32_t v_raw, __half k_sc_h, __half v_sc_h) {
                const float k_sc = __half2float(k_sc_h);
                const float v_sc = __half2float(v_sc_h);
                const float v0 = float(static_cast<int8_t>(v_raw));
                const float v1 = float(static_cast<int8_t>(v_raw >> 8));
                const float v2 = float(static_cast<int8_t>(v_raw >> 16));
                const float v3 = float(static_cast<int8_t>(v_raw >> 24));
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const float idot = wave_sum_dpp32(float(inkling_sudot4(k_raw, q_i8[g], 0)));
                    const float score = fmaf(idot, k_sc * q_sc_attn[g], far_mask[g]);
                    const float ms = max_score[g];
                    const float revised = fmaxf(ms, score);
                    const float old_weight = ms == -INFINITY ? 0.0f : __expf(ms - revised);
                    const float weight = __expf(score - revised);
                    const float wv = weight * v_sc;
                    norm[g] = fmaf(norm[g], old_weight, weight);
                    sums[g][0] = fmaf(sums[g][0], old_weight, wv * v0);
                    sums[g][1] = fmaf(sums[g][1], old_weight, wv * v1);
                    sums[g][2] = fmaf(sums[g][2], old_weight, wv * v2);
                    sums[g][3] = fmaf(sums[g][3], old_weight, wv * v3);
                    max_score[g] = revised;
                }
            };
            uint32_t kv_off0 = kv_off;
            uint32_t kv_off1 = kv_off0 + step_bytes;
            uint32_t kA = *reinterpret_cast<const uint32_t *>(k_page + kv_off0);
            uint32_t vA = *reinterpret_cast<const uint32_t *>(v_page + kv_off0);
            __half kscA = s_k_sc[rel];
            __half vscA = s_v_sc[rel];
            kv_off0 += step_bytes;
            kv_off1 += step_bytes;
            #pragma nounroll
            for (; rel + 2 * Stride < rel_end; rel = readfirst_dec_i(rel + 2 * Stride)) {
                const uint32_t kB = *reinterpret_cast<const uint32_t *>(k_page + kv_off0);
                const uint32_t vB = *reinterpret_cast<const uint32_t *>(v_page + kv_off0);
                const __half kscB = s_k_sc[rel + Stride];
                const __half vscB = s_v_sc[rel + Stride];
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                eval_q8_far(kA, vA, kscA, vscA);
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                kA = *reinterpret_cast<const uint32_t *>(k_page + kv_off1);
                vA = *reinterpret_cast<const uint32_t *>(v_page + kv_off1);
                kscA = s_k_sc[rel + 2 * Stride];
                vscA = s_v_sc[rel + 2 * Stride];
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                eval_q8_far(kB, vB, kscB, vscB);
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                kv_off0 += 2u * step_bytes;
                kv_off1 += 2u * step_bytes;
                #if defined(__HIP_DEVICE_COMPILE__)
                asm("" : "+v"(kv_off0), "+v"(kv_off1));
                #endif
            }
            if (rel + Stride < rel_end) {
                const uint32_t kB = *reinterpret_cast<const uint32_t *>(k_page + kv_off0);
                const uint32_t vB = *reinterpret_cast<const uint32_t *>(v_page + kv_off0);
                const __half kscB = s_k_sc[rel + Stride];
                const __half vscB = s_v_sc[rel + Stride];
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                eval_q8_far(kA, vA, kscA, vscA);
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                eval_q8_far(kB, vB, kscB, vscB);
            } else {
                eval_q8_far(kA, vA, kscA, vscA);
            }
        } else {
            const float r_val[3] = {s_rval[0][lane], s_rval[1][lane], s_rval[2][lane]};
            auto load_bias_rel = [&](int r_idx) -> float {
                const int distance = readfirst_dec_i(position - (start + r_idx));
                return (distance < window && lane < rel_width)
                    ? bias[distance * rel_width + lane] : 0.0f;
            };
            auto eval_q8_near = [&](uint32_t k_raw, uint32_t v_raw, __half k_sc_h, __half v_sc_h, float b_val) {
                const float k_sc = __half2float(k_sc_h);
                const float v_sc = __half2float(v_sc_h);
                const float v0 = float(static_cast<int8_t>(v_raw));
                const float v1 = float(static_cast<int8_t>(v_raw >> 8));
                const float v2 = float(static_cast<int8_t>(v_raw >> 16));
                const float v3 = float(static_cast<int8_t>(v_raw >> 24));
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const float idot = wave_sum_dpp32(float(inkling_sudot4(k_raw, q_i8[g], 0)));
                    const float rd = r_val[g] * b_val;
                    const float mask = __half2float(__float2half_rn(wave_sum_dpp16(rd) - sink_val[g]));
                    const float score = fmaf(idot, k_sc * q_sc_attn[g], mask);
                    const float ms = max_score[g];
                    const float revised = fmaxf(ms, score);
                    const float old_weight = ms == -INFINITY ? 0.0f : __expf(ms - revised);
                    const float weight = __expf(score - revised);
                    const float wv = weight * v_sc;
                    norm[g] = fmaf(norm[g], old_weight, weight);
                    sums[g][0] = fmaf(sums[g][0], old_weight, wv * v0);
                    sums[g][1] = fmaf(sums[g][1], old_weight, wv * v1);
                    sums[g][2] = fmaf(sums[g][2], old_weight, wv * v2);
                    sums[g][3] = fmaf(sums[g][3], old_weight, wv * v3);
                    max_score[g] = revised;
                }
            };
            uint32_t k_cur = *reinterpret_cast<const uint32_t *>(k_page + kv_off);
            uint32_t v_cur = *reinterpret_cast<const uint32_t *>(v_page + kv_off);
            __half ksc_cur = s_k_sc[rel];
            __half vsc_cur = s_v_sc[rel];
            float b_cur = load_bias_rel(rel);
            kv_off += step_bytes;
            #pragma nounroll
            for (; rel + Stride < rel_end; rel = readfirst_dec_i(rel + Stride), kv_off += step_bytes) {
                const uint32_t k_nxt = *reinterpret_cast<const uint32_t *>(k_page + kv_off);
                const uint32_t v_nxt = *reinterpret_cast<const uint32_t *>(v_page + kv_off);
                const __half ksc_nxt = s_k_sc[rel + Stride];
                const __half vsc_nxt = s_v_sc[rel + Stride];
                const float b_nxt = load_bias_rel(rel + Stride);
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                eval_q8_near(k_cur, v_cur, ksc_cur, vsc_cur, b_cur);
                k_cur = k_nxt;
                v_cur = v_nxt;
                ksc_cur = ksc_nxt;
                vsc_cur = vsc_nxt;
                b_cur = b_nxt;
                #if defined(__HIP_DEVICE_COMPILE__)
                asm("" : "+v"(kv_off));
                #endif
            }
            eval_q8_near(k_cur, v_cur, ksc_cur, vsc_cur, b_cur);
        }
    }
    if (has_cur && position >= start && position < end && stripe == 0) {
        const float b_cur0 = (lane < rel_width) ? bias[lane] : 0.0f;
        struct { Half2 h0, h1; } kh, vh;
        const uint2 k_raw = s_k_cur[lane];
        const uint2 v_raw = s_v_cur[lane];
        __builtin_memcpy(&kh, &k_raw, 8);
        __builtin_memcpy(&vh, &v_raw, 8);
        const float v0 = float(vh.h0[0]);
        const float v1 = float(vh.h0[1]);
        const float v2 = float(vh.h1[0]);
        const float v3 = float(vh.h1[1]);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            const Half2 q0 = s_qh0[g][lane];
            const Half2 q1 = s_qh1[g][lane];
            float dot = 0.0f;
            #if defined(__HIP_DEVICE_COMPILE__)
            dot = __builtin_amdgcn_fdot2(q0, kh.h0, dot, false);
            dot = __builtin_amdgcn_fdot2(q1, kh.h1, dot, false);
            #endif
            const float rd = s_rval[g][lane] * b_cur0;
            const float mask = __half2float(__float2half_rn(wave_sum_dpp16(rd) - sink_val[g]));
            const float score = wave_sum_dpp32(dot) * scale_attn + mask;
            const float ms = max_score[g];
            const float revised = fmaxf(ms, score);
            const float old_weight = ms == -INFINITY ? 0.0f : __expf(ms - revised);
            const float weight = __expf(score - revised);
            norm[g] = fmaf(norm[g], old_weight, weight);
            sums[g][0] = fmaf(sums[g][0], old_weight, weight * v0);
            sums[g][1] = fmaf(sums[g][1], old_weight, weight * v1);
            sums[g][2] = fmaf(sums[g][2], old_weight, weight * v2);
            sums[g][3] = fmaf(sums[g][3], old_weight, weight * v3);
            max_score[g] = revised;
        }
    }
}

__global__ __launch_bounds__(384) void attend_decode_gqa_single(
        const float * __restrict__ q, const float * __restrict__ r,
        const float * __restrict__ q_scale, const float * __restrict__ r_scale,
        const float * __restrict__ bias, const float * __restrict__ sink,
        const float * __restrict__ gate, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ k_conv, const float * __restrict__ v_conv,
        const float * __restrict__ k_dynamic, const float * __restrict__ v_dynamic,
        Slot slot, InputStep step, bool local, bool need_prepare_kv,
        UndoVisit * undo, float * __restrict__ output, InklingQ8Act * __restrict__ out_q8) {
    const int kv_head = blockIdx.x;
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int position = readfirst_dec_i(step.position());
    const int first = readfirst_dec_i(local ? max(0, position - window + 1) : 0);

    __shared__ uint2 s_k_cur[32], s_v_cur[32];
    __shared__ Half2 s_qh0[3][32], s_qh1[3][32];
    __shared__ float s_rval[3][32];

    if (need_prepare_kv) {
        if (wave_id == 0) {
            prepare_k_head_wave_lowreg(k, k_conv, k_dynamic, slot, position, kv_head, lane, undo, s_k_cur);
        } else if (wave_id <= 3) {
            const int qg = wave_id - 1;
            Half2 qh0_w, qh1_w;
            float rv_w = 0.0f;
            prepare_q_rel_wave(q, r, q_scale, r_scale, kv_head * 3 + qg, position, local, lane, qh0_w, qh1_w, rv_w);
            s_qh0[qg][lane] = qh0_w;
            s_qh1[qg][lane] = qh1_w;
            s_rval[qg][lane] = rv_w;
        } else if (wave_id == 4) {
            prepare_v_head_wave_lowreg(v, v_conv, v_dynamic, slot, position, kv_head, lane, undo, s_v_cur);
        }
    } else if (wave_id < 3) {
        Half2 qh0_w, qh1_w;
        float rv_w = 0.0f;
        prepare_q_rel_wave(q, r, q_scale, r_scale, kv_head * 3 + wave_id, position, local, lane, qh0_w, qh1_w, rv_w);
        s_qh0[wave_id][lane] = qh0_w;
        s_qh1[wave_id][lane] = qh1_w;
        s_rval[wave_id][lane] = rv_w;
    }
    lds_sync();

    __shared__ float s_sum[3][8][dim];
    __shared__ float s_max[3][8], s_norm[3][8];
    if (wave_id < 8) {
        const int stripe = wave_id;
        const Half2 qh0[3] = {s_qh0[0][lane], s_qh0[1][lane], s_qh0[2][lane]};
        const Half2 qh1[3] = {s_qh1[0][lane], s_qh1[1][lane], s_qh1[2][lane]};
        const float r_val[3] = {s_rval[0][lane], s_rval[1][lane], s_rval[2][lane]};
        const float sink_val[3] = {
            readfirst_dec_f(sink[kv_head * 3 + 0]),
            readfirst_dec_f(sink[kv_head * 3 + 1]),
            readfirst_dec_f(sink[kv_head * 3 + 2])
        };
        float sums[3][4]{};
        float max_score[3] = {-INFINITY, -INFINITY, -INFINITY};
        float norm[3] = {0.0f, 0.0f, 0.0f};
        const Slot eff_slot = resolve_f16_slot(slot);

        attend_stripe_3head_f16<true, 8>(qh0, qh1, r_val, bias, sink_val, eff_slot, position, kv_head, lane,
            readfirst_dec_i(first + stripe), readfirst_dec_i(position + 1), s_k_cur, s_v_cur, sums, max_score, norm, need_prepare_kv);

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_sum[g][stripe][lane * 4 + i] = sums[g][i];
            if (lane == 0) {
                s_max[g][stripe] = max_score[g];
                s_norm[g][stripe] = norm[g];
            }
        }
    }
    lds_sync();

    const int out_g = readfirst_dec_i(wave_id >> 2);
    const int sub4 = readfirst_dec_i(wave_id & 3);
    const int head = readfirst_dec_i(kv_head * 3 + out_g);
    const int col = sub4 * 32 + lane;
    float total = 1.0f;
    float maximum = 0.0f;
    float value = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const float sm = s_max[out_g][s];
        const float sc = s_sum[out_g][s][col];
        const float sn = s_norm[out_g][s];
        if (sm > -INFINITY) {
            const float top = fmaxf(maximum, sm);
            const float old_w = expf(maximum - top);
            const float w = expf(sm - top);
            value = fmaf(value, old_w, sc * w);
            total = fmaf(total, old_w, sn * w);
            maximum = top;
        }
    }
    const int offset = head * dim + col;
    const float out_v = value / (total * (1.0f + expf(-gate[offset])));
    if (output) output[offset] = out_v;
    if (out_q8) inkling_quantize_wave_q8(out_v, out_q8[head * 4 + sub4], lane);
}

template<int ChunkSize, bool UseQ8>
struct AttendPrepSmem {
    uint2 k_cur[32], v_cur[32];
    Half2 qh0[3][32], qh1[3][32];
    float rval[3][32];
};

template<int ChunkSize>
struct AttendPrepSmem<ChunkSize, true> {
    uint2 k_cur[32], v_cur[32];
    Half2 qh0[3][32], qh1[3][32];
    float rval[3][32];
    uint32_t q_i8[3][32];
    float q_sc[3];
    __half k_sc[ChunkSize];
    __half v_sc[ChunkSize];
};

template<int ChunkSize, bool UseQ8 = false>
__global__ __launch_bounds__(256, 4) void attend_decode_gqa_split(
        const float * __restrict__ q, const float * __restrict__ r,
        const float * __restrict__ q_scale, const float * __restrict__ r_scale,
        const float * __restrict__ bias, const float * __restrict__ sink,
        const float * __restrict__ gate, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ k_conv, const float * __restrict__ v_conv,
        const float * __restrict__ k_dynamic, const float * __restrict__ v_dynamic,
        Slot slot, InputStep step, bool local, bool need_prepare_kv,
        UndoVisit * undo, float * __restrict__ partial, float * __restrict__ output,
        InklingQ8Act * __restrict__ out_q8, uint32_t * __restrict__ done_attn) {
    const int kv_head = blockIdx.x;
    const int chunk = blockIdx.y;
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int position = readfirst_dec_i(step.position());
    const int first_raw = readfirst_dec_i(local ? max(0, position - window + 1) : 0);
    const int base = (UseQ8 && local) ? readfirst_dec_i(first_raw & ~(ChunkSize - 1)) : first_raw;
    const int active_chunks = readfirst_dec_i((position - base + ChunkSize) / ChunkSize);
    if (chunk >= active_chunks) return;

    const int start = readfirst_dec_i(max(first_raw, base + chunk * ChunkSize));
    const int end = readfirst_dec_i(min(position + 1, base + (chunk + 1) * ChunkSize));
    const bool is_cur_chunk = need_prepare_kv && (chunk == active_chunks - 1);

    alignas(16) __shared__ union {
        AttendPrepSmem<ChunkSize, UseQ8> prep;
        struct {
            alignas(16) float s_sum[3][8][132];
            float s_max[3][8];
            float s_norm[3][8];
        } red;
    } smem;

    if constexpr (UseQ8) {
        const int hist_end = readfirst_dec_i(is_cur_chunk ? min(end, position) : end);
        const int hist_cnt = readfirst_dec_i(max(0, hist_end - start));
        if (is_cur_chunk) {
            if (wave_id == 0) {
                prepare_k_head_wave_lowreg(k, k_conv, k_dynamic, slot, position, kv_head, lane, undo, smem.prep.k_cur);
            } else if (wave_id <= 3) {
                const int qg = wave_id - 1;
                prepare_q_rel_q8_wave(q, r, q_scale, r_scale, kv_head * 3 + qg, position, local, lane,
                    true, true, smem.prep.qh0[qg][lane], smem.prep.qh1[qg][lane], smem.prep.rval[qg][lane],
                    smem.prep.q_i8[qg][lane], smem.prep.q_sc[qg]);
            } else if (wave_id == 4) {
                prepare_v_head_wave_lowreg(v, v_conv, v_dynamic, slot, position, kv_head, lane, undo, smem.prep.v_cur);
            } else if (hist_cnt > 0) {
                load_chunk_q8_scales(slot, kv_head, start, hist_cnt, threadIdx.x - 160, 256 - 160,
                    smem.prep.k_sc, smem.prep.v_sc);
            }
        } else {
            if (wave_id < 3) {
                prepare_q_rel_q8_wave(q, r, q_scale, r_scale, kv_head * 3 + wave_id, position, local, lane,
                    true, false, smem.prep.qh0[wave_id][lane], smem.prep.qh1[wave_id][lane], smem.prep.rval[wave_id][lane],
                    smem.prep.q_i8[wave_id][lane], smem.prep.q_sc[wave_id]);
            } else if (hist_cnt > 0) {
                load_chunk_q8_scales(slot, kv_head, start, hist_cnt, threadIdx.x - 96, 256 - 96,
                    smem.prep.k_sc, smem.prep.v_sc);
            }
        }
    } else {
        if (is_cur_chunk) {
            if (wave_id == 0) {
                prepare_k_head_wave_lowreg(k, k_conv, k_dynamic, slot, position, kv_head, lane, undo, smem.prep.k_cur);
            } else if (wave_id <= 3) {
                const int qg = wave_id - 1;
                Half2 qh0_w, qh1_w;
                float rv_w = 0.0f;
                prepare_q_rel_wave(q, r, q_scale, r_scale, kv_head * 3 + qg, position, local, lane, qh0_w, qh1_w, rv_w);
                smem.prep.qh0[qg][lane] = qh0_w;
                smem.prep.qh1[qg][lane] = qh1_w;
                smem.prep.rval[qg][lane] = rv_w;
            } else if (wave_id == 4) {
                prepare_v_head_wave_lowreg(v, v_conv, v_dynamic, slot, position, kv_head, lane, undo, smem.prep.v_cur);
            }
        } else if (wave_id < 3) {
            Half2 qh0_w, qh1_w;
            float rv_w = 0.0f;
            prepare_q_rel_wave(q, r, q_scale, r_scale, kv_head * 3 + wave_id, position, local, lane, qh0_w, qh1_w, rv_w);
            smem.prep.qh0[wave_id][lane] = qh0_w;
            smem.prep.qh1[wave_id][lane] = qh1_w;
            smem.prep.rval[wave_id][lane] = rv_w;
        }
    }
    lds_sync();

    const float sink_val[3] = {
        readfirst_dec_f(sink[kv_head * 3 + 0]),
        readfirst_dec_f(sink[kv_head * 3 + 1]),
        readfirst_dec_f(sink[kv_head * 3 + 2])
    };
    float sums[3][4]{};
    float max_score[3] = {-INFINITY, -INFINITY, -INFINITY};
    float norm[3] = {0.0f, 0.0f, 0.0f};

    if constexpr (UseQ8) {
        const uint32_t q_i8[3] = {smem.prep.q_i8[0][lane], smem.prep.q_i8[1][lane], smem.prep.q_i8[2][lane]};
        const float q_sc_attn[3] = {
            readfirst_dec_f(smem.prep.q_sc[0]),
            readfirst_dec_f(smem.prep.q_sc[1]),
            readfirst_dec_f(smem.prep.q_sc[2])
        };
        attend_stripe_3head_q8<true, 8>(q_i8, q_sc_attn, smem.prep.k_sc, smem.prep.v_sc,
            smem.prep.qh0, smem.prep.qh1, smem.prep.rval,
            bias, sink_val, slot, position, kv_head, lane,
            start, end, wave_id, smem.prep.k_cur, smem.prep.v_cur, sums, max_score, norm, is_cur_chunk);
    } else {
        const Half2 qh0[3] = {smem.prep.qh0[0][lane], smem.prep.qh0[1][lane], smem.prep.qh0[2][lane]};
        const Half2 qh1[3] = {smem.prep.qh1[0][lane], smem.prep.qh1[1][lane], smem.prep.qh1[2][lane]};
        const float r_val[3] = {smem.prep.rval[0][lane], smem.prep.rval[1][lane], smem.prep.rval[2][lane]};
        const Slot eff_slot = resolve_f16_slot(slot);
        attend_stripe_3head_f16<true, 8>(qh0, qh1, r_val, bias, sink_val, eff_slot, position, kv_head, lane,
            readfirst_dec_i(start + wave_id), end, smem.prep.k_cur, smem.prep.v_cur, sums, max_score, norm, is_cur_chunk);
    }

    lds_sync();
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        *reinterpret_cast<float4 *>(&smem.red.s_sum[g][wave_id][lane * 4]) =
            *reinterpret_cast<const float4 *>(&sums[g][0]);
        if (lane == 0) {
            smem.red.s_max[g][wave_id] = max_score[g];
            smem.red.s_norm[g][wave_id] = norm[g];
        }
    }
    lds_sync();

    for (int idx = threadIdx.x; idx < 3 * dim; idx += 256) {
        const int g = idx >> 7;
        const int col = idx & 127;
        const int head = kv_head * 3 + g;
        float * dst = partial + (size_t(chunk) * q_heads + head) * partial_width;
        float maximum = smem.red.s_max[g][0];
        float total = smem.red.s_norm[g][0];
        float value = smem.red.s_sum[g][0][col];
        #pragma unroll
        for (int s = 1; s < 8; ++s) {
            const float sm = smem.red.s_max[g][s];
            const float sc = smem.red.s_sum[g][s][col];
            const float sn = smem.red.s_norm[g][s];
            if (sm > -INFINITY) {
                const float top = fmaxf(maximum, sm);
                const float old_w = maximum == -INFINITY ? 0.0f : expf(maximum - top);
                const float w = expf(sm - top);
                value = fmaf(value, old_w, sc * w);
                total = fmaf(total, old_w, sn * w);
                maximum = top;
            }
        }
        dst[col] = value;
        if (col == 0) {
            dst[dim] = maximum;
            dst[dim + 1] = total;
        }
    }

    if (!inkling_last_block_arrive(&done_attn[kv_head * 32], active_chunks)) return;

    float4 val4[3]{};
    float maximum[3] = {-INFINITY, -INFINITY, -INFINITY};
    float total[3] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int head = readfirst_dec_i(kv_head * 3 + g);
        auto load_partial_chunk4 = [&](int c, float4 & rc, float & sm, float & rn) {
            const float * row = partial + (size_t(c) * q_heads + head) * partial_width;
            rc = reinterpret_cast<const float4 *>(row)[lane];
            const float2 mr = *reinterpret_cast<const float2 *>(row + dim);
            sm = mr.x;
            rn = mr.y;
        };
        auto accum_partial_chunk4 = [&](float4 rc, float sm, float rn) {
            if (sm > -INFINITY) {
                const float top = fmaxf(maximum[g], sm);
                const float old_weight = maximum[g] > -INFINITY ? expf(maximum[g] - top) : 0.0f;
                const float weight = expf(sm - top);
                val4[g].x = fmaf(val4[g].x, old_weight, rc.x * weight);
                val4[g].y = fmaf(val4[g].y, old_weight, rc.y * weight);
                val4[g].z = fmaf(val4[g].z, old_weight, rc.z * weight);
                val4[g].w = fmaf(val4[g].w, old_weight, rc.w * weight);
                total[g] = fmaf(total[g], old_weight, rn * weight);
                maximum[g] = top;
            }
        };
        if (wave_id < active_chunks) {
            float4 rc_cur;
            float sm_cur, rn_cur;
            load_partial_chunk4(wave_id, rc_cur, sm_cur, rn_cur);
            val4[g] = rc_cur;
            maximum[g] = sm_cur;
            total[g] = rn_cur;
            int c = wave_id + 8;
            if (c < active_chunks) {
                load_partial_chunk4(c, rc_cur, sm_cur, rn_cur);
                #pragma nounroll
                for (; c + 8 < active_chunks; c += 8) {
                    float4 rc_nxt;
                    float sm_nxt, rn_nxt;
                    load_partial_chunk4(c + 8, rc_nxt, sm_nxt, rn_nxt);
                    #if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
                    #endif
                    accum_partial_chunk4(rc_cur, sm_cur, rn_cur);
                    rc_cur = rc_nxt;
                    sm_cur = sm_nxt;
                    rn_cur = rn_nxt;
                }
                accum_partial_chunk4(rc_cur, sm_cur, rn_cur);
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        *reinterpret_cast<float4 *>(&smem.red.s_sum[g][wave_id][lane * 4]) = val4[g];
        if (lane == 0) {
            smem.red.s_max[g][wave_id] = maximum[g];
            smem.red.s_norm[g][wave_id] = total[g];
        }
    }
    lds_sync();

    for (int q_sub = wave_id; q_sub < 12; q_sub += 8) {
        const int g = q_sub >> 2;
        const int sub4 = q_sub & 3;
        const int head = readfirst_dec_i(kv_head * 3 + g);
        const int col = sub4 * 32 + lane;
        float f_total = 1.0f;
        float f_max = 0.0f;
        float f_val = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float sm = smem.red.s_max[g][s];
            const float sc = smem.red.s_sum[g][s][col];
            const float sn = smem.red.s_norm[g][s];
            if (sm > -INFINITY) {
                const float top = fmaxf(f_max, sm);
                const float old_w = expf(f_max - top);
                const float w = expf(sm - top);
                f_val = fmaf(f_val, old_w, sc * w);
                f_total = fmaf(f_total, old_w, sn * w);
                f_max = top;
            }
        }
        const int offset = head * dim + col;
        const float out_v = f_val / (f_total * (1.0f + expf(-gate[offset])));
        if (output) output[offset] = out_v;
        if (out_q8) inkling_quantize_wave_q8(out_v, out_q8[head * 4 + sub4], lane);
    }
}

template<int ChunkSize, bool UseQ8 = false>
__global__ __launch_bounds__(384) void attend_decode_gqa_split_384(
        const float * __restrict__ q, const float * __restrict__ r,
        const float * __restrict__ q_scale, const float * __restrict__ r_scale,
        const float * __restrict__ bias, const float * __restrict__ sink,
        const float * __restrict__ gate, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ k_conv, const float * __restrict__ v_conv,
        const float * __restrict__ k_dynamic, const float * __restrict__ v_dynamic,
        Slot slot, InputStep step, bool local, bool need_prepare_kv,
        UndoVisit * undo, float * __restrict__ partial, float * __restrict__ output,
        InklingQ8Act * __restrict__ out_q8, uint32_t * __restrict__ done_attn) {
    const int kv_head = blockIdx.x;
    const int chunk = blockIdx.y;
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int position = readfirst_dec_i(step.position());
    const int first_raw = readfirst_dec_i(local ? max(0, position - window + 1) : 0);
    const int base = (UseQ8 && local) ? readfirst_dec_i(first_raw & ~(ChunkSize - 1)) : first_raw;
    const int active_chunks = readfirst_dec_i((position - base + ChunkSize) / ChunkSize);
    if (chunk >= active_chunks) return;

    const int start = readfirst_dec_i(max(first_raw, base + chunk * ChunkSize));
    const int end = readfirst_dec_i(min(position + 1, base + (chunk + 1) * ChunkSize));
    const bool is_cur_chunk = need_prepare_kv && (chunk == active_chunks - 1);

    alignas(16) __shared__ union {
        AttendPrepSmem<ChunkSize, UseQ8> prep;
        struct {
            alignas(16) float s_sum[3][8][132];
            float s_max[3][8];
            float s_norm[3][8];
        } red;
    } smem;

    if constexpr (UseQ8) {
        const int hist_end = readfirst_dec_i(is_cur_chunk ? min(end, position) : end);
        const int hist_cnt = readfirst_dec_i(max(0, hist_end - start));
        if (is_cur_chunk) {
            if (wave_id == 0) {
                prepare_k_head_wave_lowreg(k, k_conv, k_dynamic, slot, position, kv_head, lane, undo, smem.prep.k_cur);
            } else if (wave_id <= 3) {
                const int qg = wave_id - 1;
                prepare_q_rel_q8_wave(q, r, q_scale, r_scale, kv_head * 3 + qg, position, local, lane,
                    true, true, smem.prep.qh0[qg][lane], smem.prep.qh1[qg][lane], smem.prep.rval[qg][lane],
                    smem.prep.q_i8[qg][lane], smem.prep.q_sc[qg]);
            } else if (wave_id == 4) {
                prepare_v_head_wave_lowreg(v, v_conv, v_dynamic, slot, position, kv_head, lane, undo, smem.prep.v_cur);
            } else if (hist_cnt > 0) {
                load_chunk_q8_scales(slot, kv_head, start, hist_cnt, threadIdx.x - 160, 384 - 160,
                    smem.prep.k_sc, smem.prep.v_sc);
            }
        } else {
            if (wave_id < 3) {
                prepare_q_rel_q8_wave(q, r, q_scale, r_scale, kv_head * 3 + wave_id, position, local, lane,
                    true, false, smem.prep.qh0[wave_id][lane], smem.prep.qh1[wave_id][lane], smem.prep.rval[wave_id][lane],
                    smem.prep.q_i8[wave_id][lane], smem.prep.q_sc[wave_id]);
            } else if (hist_cnt > 0) {
                load_chunk_q8_scales(slot, kv_head, start, hist_cnt, threadIdx.x - 96, 384 - 96,
                    smem.prep.k_sc, smem.prep.v_sc);
            }
        }
    } else {
        if (is_cur_chunk) {
            if (wave_id == 0) {
                prepare_k_head_wave_lowreg(k, k_conv, k_dynamic, slot, position, kv_head, lane, undo, smem.prep.k_cur);
            } else if (wave_id <= 3) {
                const int qg = wave_id - 1;
                Half2 qh0_w, qh1_w;
                float rv_w = 0.0f;
                prepare_q_rel_wave(q, r, q_scale, r_scale, kv_head * 3 + qg, position, local, lane, qh0_w, qh1_w, rv_w);
                smem.prep.qh0[qg][lane] = qh0_w;
                smem.prep.qh1[qg][lane] = qh1_w;
                smem.prep.rval[qg][lane] = rv_w;
            } else if (wave_id == 4) {
                prepare_v_head_wave_lowreg(v, v_conv, v_dynamic, slot, position, kv_head, lane, undo, smem.prep.v_cur);
            }
        } else if (wave_id < 3) {
            Half2 qh0_w, qh1_w;
            float rv_w = 0.0f;
            prepare_q_rel_wave(q, r, q_scale, r_scale, kv_head * 3 + wave_id, position, local, lane, qh0_w, qh1_w, rv_w);
            smem.prep.qh0[wave_id][lane] = qh0_w;
            smem.prep.qh1[wave_id][lane] = qh1_w;
            smem.prep.rval[wave_id][lane] = rv_w;
        }
    }
    lds_sync();

    float sums[3][4]{};
    float max_score[3] = {-INFINITY, -INFINITY, -INFINITY};
    float norm[3] = {0.0f, 0.0f, 0.0f};
    if (wave_id < 8) {
        const float sink_val[3] = {
            readfirst_dec_f(sink[kv_head * 3 + 0]),
            readfirst_dec_f(sink[kv_head * 3 + 1]),
            readfirst_dec_f(sink[kv_head * 3 + 2])
        };
        if constexpr (UseQ8) {
            const uint32_t q_i8[3] = {smem.prep.q_i8[0][lane], smem.prep.q_i8[1][lane], smem.prep.q_i8[2][lane]};
            const float q_sc_attn[3] = {
                readfirst_dec_f(smem.prep.q_sc[0]),
                readfirst_dec_f(smem.prep.q_sc[1]),
                readfirst_dec_f(smem.prep.q_sc[2])
            };
            attend_stripe_3head_q8<true, 8>(q_i8, q_sc_attn, smem.prep.k_sc, smem.prep.v_sc,
                smem.prep.qh0, smem.prep.qh1, smem.prep.rval,
                bias, sink_val, slot, position, kv_head, lane,
                start, end, wave_id, smem.prep.k_cur, smem.prep.v_cur, sums, max_score, norm, is_cur_chunk);
        } else {
            const Half2 qh0[3] = {smem.prep.qh0[0][lane], smem.prep.qh0[1][lane], smem.prep.qh0[2][lane]};
            const Half2 qh1[3] = {smem.prep.qh1[0][lane], smem.prep.qh1[1][lane], smem.prep.qh1[2][lane]};
            const float r_val[3] = {smem.prep.rval[0][lane], smem.prep.rval[1][lane], smem.prep.rval[2][lane]};
            const Slot eff_slot = resolve_f16_slot(slot);
            attend_stripe_3head_f16<true, 8>(qh0, qh1, r_val, bias, sink_val, eff_slot, position, kv_head, lane,
                readfirst_dec_i(start + wave_id), end, smem.prep.k_cur, smem.prep.v_cur, sums, max_score, norm, is_cur_chunk);
        }
    }
    lds_sync();
    if (wave_id < 8) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            *reinterpret_cast<float4 *>(&smem.red.s_sum[g][wave_id][lane * 4]) =
                *reinterpret_cast<const float4 *>(&sums[g][0]);
            if (lane == 0) {
                smem.red.s_max[g][wave_id] = max_score[g];
                smem.red.s_norm[g][wave_id] = norm[g];
            }
        }
    }
    lds_sync();

    {
        const int idx = threadIdx.x;
        const int g = idx >> 7;
        const int col = idx & 127;
        const int head = kv_head * 3 + g;
        float * dst = partial + (size_t(chunk) * q_heads + head) * partial_width;
        float maximum = smem.red.s_max[g][0];
        float total = smem.red.s_norm[g][0];
        float value = smem.red.s_sum[g][0][col];
        #pragma unroll
        for (int s = 1; s < 8; ++s) {
            const float sm = smem.red.s_max[g][s];
            const float sc = smem.red.s_sum[g][s][col];
            const float sn = smem.red.s_norm[g][s];
            if (sm > -INFINITY) {
                const float top = fmaxf(maximum, sm);
                const float old_w = maximum == -INFINITY ? 0.0f : expf(maximum - top);
                const float w = expf(sm - top);
                value = fmaf(value, old_w, sc * w);
                total = fmaf(total, old_w, sn * w);
                maximum = top;
            }
        }
        dst[col] = value;
        if (col == 0) {
            dst[dim] = maximum;
            dst[dim + 1] = total;
        }
    }

    if (!inkling_last_block_arrive(&done_attn[kv_head * 32], active_chunks)) return;

    const int out_g = readfirst_dec_i(wave_id >> 2);
    const int sub4 = readfirst_dec_i(wave_id & 3);
    const int head = readfirst_dec_i(kv_head * 3 + out_g);
    float4 val4{0.0f, 0.0f, 0.0f, 0.0f};
    float maximum = -INFINITY;
    float total = 0.0f;
    auto load_partial_chunk4 = [&](int c, float4 & rc, float & sm, float & rn) {
        const float * row = partial + (size_t(c) * q_heads + head) * partial_width;
        rc = reinterpret_cast<const float4 *>(row)[lane];
        const float2 mr = *reinterpret_cast<const float2 *>(row + dim);
        sm = mr.x;
        rn = mr.y;
    };
    auto accum_partial_chunk4 = [&](float4 rc, float sm, float rn) {
        if (sm > -INFINITY) {
            const float top = fmaxf(maximum, sm);
            const float old_weight = maximum > -INFINITY ? expf(maximum - top) : 0.0f;
            const float weight = expf(sm - top);
            val4.x = fmaf(val4.x, old_weight, rc.x * weight);
            val4.y = fmaf(val4.y, old_weight, rc.y * weight);
            val4.z = fmaf(val4.z, old_weight, rc.z * weight);
            val4.w = fmaf(val4.w, old_weight, rc.w * weight);
            total = fmaf(total, old_weight, rn * weight);
            maximum = top;
        }
    };
    if (sub4 < active_chunks) {
        float4 rc_cur;
        float sm_cur, rn_cur;
        load_partial_chunk4(sub4, rc_cur, sm_cur, rn_cur);
        val4 = rc_cur;
        maximum = sm_cur;
        total = rn_cur;
        int c = sub4 + 4;
        if (c < active_chunks) {
            load_partial_chunk4(c, rc_cur, sm_cur, rn_cur);
            #pragma nounroll
            for (; c + 4 < active_chunks; c += 4) {
                float4 rc_nxt;
                float sm_nxt, rn_nxt;
                load_partial_chunk4(c + 4, rc_nxt, sm_nxt, rn_nxt);
                #if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
                #endif
                accum_partial_chunk4(rc_cur, sm_cur, rn_cur);
                rc_cur = rc_nxt;
                sm_cur = sm_nxt;
                rn_cur = rn_nxt;
            }
            accum_partial_chunk4(rc_cur, sm_cur, rn_cur);
        }
    }
    *reinterpret_cast<float4 *>(&smem.red.s_sum[out_g][sub4][lane * 4]) = val4;
    if (lane == 0) {
        smem.red.s_max[out_g][sub4] = maximum;
        smem.red.s_norm[out_g][sub4] = total;
    }
    lds_sync();

    const int col = sub4 * 32 + lane;
    float f_total = 1.0f;
    float f_max = 0.0f;
    float f_val = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float sm = smem.red.s_max[out_g][s];
        const float sc = smem.red.s_sum[out_g][s][col];
        const float sn = smem.red.s_norm[out_g][s];
        if (sm > -INFINITY) {
            const float top = fmaxf(f_max, sm);
            const float old_w = expf(f_max - top);
            const float w = expf(sm - top);
            f_val = fmaf(f_val, old_w, sc * w);
            f_total = fmaf(f_total, old_w, sn * w);
            f_max = top;
        }
    }
    const int offset = head * dim + col;
    const float out_v = f_val / (f_total * (1.0f + expf(-gate[offset])));
    if (output) output[offset] = out_v;
    if (out_q8) inkling_quantize_wave_q8(out_v, out_q8[head * 4 + sub4], lane);
}

#include "inkling_megakernel.hip.hpp"

__global__ __launch_bounds__(32) void repack_f16_rows_to_q8(
        const _Float16 * __restrict__ src, int rows, int cols, int src_stride,
        int8_t * __restrict__ dst_q, __half * __restrict__ dst_sc) {
    const int blk = blockIdx.x;
    const int bpr = cols >> 5;
    const int row = blk / bpr;
    const int kb = blk - row * bpr;
    const int lane = threadIdx.x;
    if (row >= rows) return;
    const float v = float(src[size_t(row) * src_stride + size_t(kb) * 32 + lane]);
    const float amax = wave_max_dpp32(fabsf(v));
    const float sc = amax * (1.0f / 127.0f);
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_sc);
    q = max(-127, min(127, q));
    dst_q[size_t(row) * cols + size_t(kb) * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) dst_sc[size_t(row) * bpr + kb] = __float2half(sc);
}

#include "inkling_fused_tail.hip.hpp"

template<int TPW>
__global__ __launch_bounds__(block) void attend_wide_fused(WideScratch * wide, const float * bias,
        Slot slot, int position, int count, bool local) {
    const int head = blockIdx.x;
    const int kv_head = head / (q_heads / kv_heads);
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int block_t_start = blockIdx.y * (4 * TPW);

    int t_idx[TPW], q_pos[TPW];
    float q_vec[TPW][4]{};
    float r_val[TPW]{};
    float sink_val[TPW]{};
    float max_score[TPW];
    float norm[TPW]{};
    float sums[TPW][4]{};

    #pragma unroll
    for (int k = 0; k < TPW; ++k) {
        t_idx[k] = block_t_start + wave_id * TPW + k;
        q_pos[k] = position + t_idx[k];
        max_score[k] = -INFINITY;
        if (t_idx[k] < count) {
            const float * q = wide->q[t_idx[k]] + head * dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) q_vec[k][i] = q[lane + i * wave];
            if (lane < rel_width) r_val[k] = wide->r[t_idx[k]][head * rel_width + lane];
            sink_val[k] = wide->sink[t_idx[k]][head];
        }
    }

    const int min_pos = local ? max(0, position + block_t_start - window + 1) : 0;
    const int max_pos = position + min(count - 1, block_t_start + 4 * TPW - 1);

    __shared__ __half Ks[16][dim];
    __shared__ __half Vs[16][dim];
    const bool q8_slot = use_q8_kv_slot(slot);

    for (int tile_start = min_pos; tile_start <= max_pos; tile_start += 16) {
        const int tile_len = min(16, max_pos - tile_start + 1);
        for (int r = wave_id; r < tile_len; r += 4) {
            const int pos = tile_start + r;
            const bool pending = pos >= position;
            const int row = pending ? pos - position : (q8_slot ? (pos & (slot.capacity - 1)) : (pos % slot.capacity));
            if (pending) {
                const __half * k_src = wide->key[0] + size_t(row) * kv_width + kv_head * dim;
                const __half * v_src = wide->value[0] + size_t(row) * kv_width + kv_head * dim;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    Ks[r][lane + i * wave] = k_src[lane + i * wave];
                    Vs[r][lane + i * wave] = v_src[lane + i * wave];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int col = lane + i * wave;
                    Ks[r][col] = load_slot_kv_half(slot.k, row, kv_head, col, q8_slot, position);
                    Vs[r][col] = load_slot_kv_half(slot.v, row, kv_head, col, q8_slot, position);
                }
            }
        }
        __syncthreads();

        for (int j = 0; j < tile_len; ++j) {
            const int pos = tile_start + j;
            float kv_k[4], kv_v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv_k[i] = __half2float(Ks[j][lane + i * wave]);
                kv_v[i] = __half2float(Vs[j][lane + i * wave]);
            }
            #pragma unroll
            for (int k = 0; k < TPW; ++k) {
                if (t_idx[k] < count && pos <= q_pos[k] && (!local || pos >= q_pos[k] - window + 1)) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dot = fmaf(q_vec[k][i], kv_k[i], dot);
                    const int distance = q_pos[k] - pos;
                    const float rd = distance < window && lane < rel_width
                        ? r_val[k] * bias[distance * rel_width + lane] : 0.0f;
                    const float mask = __half2float(__float2half_rn(__shfl(wave_sum(rd), 0, wave) - sink_val[k]));
                    const float score = __shfl(wave_sum(dot), 0, wave) * scale_attn + mask;
                    const float revised = fmaxf(max_score[k], score);
                    const float old_weight = expf(max_score[k] - revised);
                    const float weight = expf(score - revised);
                    norm[k] = fmaf(norm[k], old_weight, weight);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sums[k][i] = fmaf(sums[k][i], old_weight, weight * kv_v[i]);
                    }
                    max_score[k] = revised;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < TPW; ++k) {
        const int t = t_idx[k];
        if (t < count) {
            const float top = fmaxf(0.0f, max_score[k]);
            const float sink_w = expf(-top);
            const float data_w = expf(max_score[k] - top);
            const float total = fmaf(norm[k], data_w, sink_w);
            const float * g = wide->gate[t] + head * dim;
            float * out = wide->attention[t] + head * dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane + i * wave;
                out[col] = (sums[k][i] * data_w) / (total * (1.0f + expf(-g[col])));
            }
        }
    }
}

template<int Br>
__global__ __launch_bounds__((Br / 16) * 32) void attend_wide_wmma(WideScratch * wide, const float * bias,
        Slot slot, int position, int count, bool local, _Float16 * out_f16) {
    constexpr int WAVES = Br / 16;
    constexpr int THREADS = WAVES * 32;
    const int head = blockIdx.x;
    const int kv_head = head / (q_heads / kv_heads);
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int block_t_start = (gridDim.y - 1 - blockIdx.y) * Br;
    const int block_t_end = min(count - 1, block_t_start + Br - 1);
    const int wave_t_start = block_t_start + wave_id * 16;
    const bool wave_has_queries = wave_t_start < count;
    const int q_idx = wave_t_start + a_lane;
    const int q_pos = position + q_idx;
    const int wave_max_q = position + min(count - 1, wave_t_start + 15);
    const int wave_min_pos = local ? max(0, position + wave_t_start - window + 1) : 0;

    alignas(16) __shared__ _Float16 Qs[Br][136];
    alignas(16) __shared__ _Float16 Ks[16][136];
    alignas(16) __shared__ _Float16 Vs_T[dim][20];
    alignas(16) __shared__ _Float16 Bias_s[Br + 16][20];

    for (int idx = threadIdx.x; idx < Br * 32; idx += THREADS) {
        const int r = idx >> 5;
        const int c4 = idx & 31;
        const int t = block_t_start + r;
        const float4 qv = t < count
            ? *reinterpret_cast<const float4 *>(wide->q[t] + head * dim + c4 * 4)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        struct { Half2 a, b; } h{
            Half2{static_cast<_Float16>(qv.x), static_cast<_Float16>(qv.y)},
            Half2{static_cast<_Float16>(qv.z), static_cast<_Float16>(qv.w)}
        };
        __builtin_memcpy(&Qs[r][c4 * 4], &h, 8);
    }

    const float sink_val = q_idx < count ? wide->sink[q_idx][head] : 0.0f;
    lds_sync();

    Half2 rr2[8]{};
    if (q_idx < count) {
        const float4 * rptr = reinterpret_cast<const float4 *>(wide->r[q_idx] + head * rel_width);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 rv = rptr[k];
            rr2[2 * k + 0] = Half2{static_cast<_Float16>(rv.x), static_cast<_Float16>(rv.y)};
            rr2[2 * k + 1] = Half2{static_cast<_Float16>(rv.z), static_cast<_Float16>(rv.w)};
        }
    }

    float max_score = -INFINITY;
    float norm = 0.0f;
    InklingAccumulator O[8]{};

    const int min_pos = local ? max(0, position + block_t_start - window + 1) : 0;
    const int max_pos = position + block_t_end;
    const bool q8_slot = use_q8_kv_slot(slot);

    for (int tile_start = min_pos; tile_start <= max_pos; tile_start += 16) {
        const int tile_len = min(16, max_pos - tile_start + 1);
        for (int idx = threadIdx.x; idx < 16 * 16; idx += THREADS) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            uint4 kv{0, 0, 0, 0};
            uint4 vv{0, 0, 0, 0};
            if (r < tile_len) {
                const int pos = tile_start + r;
                const bool pending = pos >= position;
                if (pending) {
                    const size_t offset = size_t(pos - position) * kv_width + kv_head * dim + c8 * 8;
                    kv = *reinterpret_cast<const uint4 *>(wide->key[0] + offset);
                    vv = *reinterpret_cast<const uint4 *>(wide->value[0] + offset);
                } else {
                    const int src_row = q8_slot ? (pos & (slot.capacity - 1)) : (pos % slot.capacity);
                    kv = load_slot_kv_u4(slot.k, src_row, kv_head, c8, q8_slot, position);
                    vv = load_slot_kv_u4(slot.v, src_row, kv_head, c8, q8_slot, position);
                }
            }
            __builtin_memcpy(&Ks[r][c8 * 8], &kv, 16);
            _Float16 vh[8];
            __builtin_memcpy(vh, &vv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) Vs_T[c8 * 8 + j][r] = vh[j];
        }

        const int b_start = max(0, (position + block_t_start) - (tile_start + tile_len - 1));
        const int b_end = min(window - 1, (position + block_t_end) - tile_start);
        const int b_count = b_end - b_start + 1;
        if (b_count > 0) {
            for (int idx = threadIdx.x; idx < b_count * 4; idx += THREADS) {
                const int row = idx >> 2;
                const int c4 = idx & 3;
                const float4 bv = *reinterpret_cast<const float4 *>(&bias[(b_start + row) * rel_width + c4 * 4]);
                struct { Half2 a, b; } h{
                    Half2{static_cast<_Float16>(bv.x), static_cast<_Float16>(bv.y)},
                    Half2{static_cast<_Float16>(bv.z), static_cast<_Float16>(bv.w)}
                };
                __builtin_memcpy(&Bias_s[row][c4 * 4], &h, 8);
            }
        }
        lds_sync();

        if (wave_has_queries && tile_start <= wave_max_q && (!local || tile_start + tile_len - 1 >= wave_min_pos)) {
            InklingAccumulator s_acc{};
            #pragma unroll
            for (int d = 0; d < dim; d += 16) {
                const auto k_frag = inkling_load_frag(&Ks[a_lane][d]);
                const auto q_frag = inkling_load_frag(&Qs[wave_id * 16 + a_lane][d]);
                s_acc = inkling_wmma_mma(k_frag, q_frag, s_acc);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            float score[8];
            float m_half = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = 2 * i + half_wave;
                const int pos = tile_start + j;
                if (j < tile_len && q_idx < count && pos <= q_pos && (!local || pos >= q_pos - window + 1)) {
                    const int distance = q_pos - pos;
                    float rd = 0.0f;
                    if (distance < window) {
                        const _Float16 * br = Bias_s[distance - b_start];
                        Half2 br2[8];
                        __builtin_memcpy(&br2[0], &br[0], 16);
                        __builtin_memcpy(&br2[4], &br[8], 16);
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            #if defined(__HIP_DEVICE_COMPILE__)
                            rd = __builtin_amdgcn_fdot2(rr2[m], br2[m], rd, false);
                            #else
                            rd = fmaf(float(rr2[m][0]), float(br2[m][0]), rd);
                            rd = fmaf(float(rr2[m][1]), float(br2[m][1]), rd);
                            #endif
                        }
                    }
                    const float mask = __half2float(__float2half_rn(rd - sink_val));
                    score[i] = s_acc[i] * scale_attn + mask;
                    m_half = fmaxf(m_half, score[i]);
                } else {
                    score[i] = -INFINITY;
                }
            }

            const float m_tile = fmaxf(m_half, __shfl_xor(m_half, 16, 32));
            if (__any(m_tile > -INFINITY)) {
                const bool has_valid = m_tile > -INFINITY;
                const float revised = has_valid ? fmaxf(max_score, m_tile) : max_score;
                const float old_weight = has_valid
                    ? (max_score == -INFINITY ? 0.0f : __expf(max_score - revised))
                    : 1.0f;
                float w_val[8];
                float l_half = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w_val[i] = (has_valid && score[i] > -INFINITY) ? __expf(score[i] - revised) : 0.0f;
                    l_half += w_val[i];
                }
                const float l_tile = l_half + __shfl_xor(l_half, 16, 32);
                if (has_valid) {
                    norm = fmaf(norm, old_weight, l_tile);
                    max_score = revised;
                }
                if (old_weight != 1.0f) {
                    #pragma unroll
                    for (int dm = 0; dm < 8; ++dm) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) O[dm][i] *= old_weight;
                    }
                }
                InklingHalfFragment p_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor(w_val[i], 16, 32);
                    p_frag[2 * i + 0] = static_cast<_Float16>(half_wave ? partner : w_val[i]);
                    p_frag[2 * i + 1] = static_cast<_Float16>(half_wave ? w_val[i] : partner);
                }
                #pragma unroll
                for (int dm = 0; dm < 8; ++dm) {
                    const auto v_frag = inkling_load_frag(&Vs_T[dm * 16 + a_lane][0]);
                    O[dm] = inkling_wmma_mma(v_frag, p_frag, O[dm]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
        lds_sync();
    }

    if (q_idx < count) {
        const float top = fmaxf(0.0f, max_score);
        const float sink_w = expf(-top);
        const float data_w = max_score == -INFINITY ? 0.0f : expf(max_score - top);
        const float total = fmaf(norm, data_w, sink_w);
        const float scale_out = data_w / total;
        const float * g = wide->gate[q_idx] + head * dim;
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = dm * 16 + 2 * i + half_wave;
                const float y = (O[dm][i] * scale_out) / (1.0f + __expf(-g[d]));
                if (out_f16) out_f16[size_t(q_idx) * q_width + head * dim + d] = static_cast<_Float16>(y);
                else wide->attention[q_idx][head * dim + d] = y;
            }
        }
    }
}

__global__ __launch_bounds__(96) void attend_wide_wmma_gqa(WideScratch * wide, const float * bias,
        Slot slot, int position, int count, bool local, _Float16 * out_f16) {
    constexpr int THREADS = 96;
    const int kv_head = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int head = kv_head * (q_heads / kv_heads) + wave_id;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int block_t_start = (gridDim.y - 1 - blockIdx.y) * 16;
    const int block_t_end = min(count - 1, block_t_start + 15);
    const int q_idx = block_t_start + a_lane;
    const int q_pos = position + q_idx;

    alignas(16) __shared__ _Float16 Qs[3][16][136];
    alignas(16) __shared__ _Float16 Ks[16][136];
    alignas(16) __shared__ _Float16 Vs_T[dim][24];
    alignas(16) __shared__ _Float16 Bias_s[32][16];

    for (int idx = lane; idx < 16 * 32; idx += 32) {
        const int r = idx >> 5;
        const int c4 = idx & 31;
        const int t = block_t_start + r;
        const float4 qv = t < count
            ? *reinterpret_cast<const float4 *>(wide->q[t] + head * dim + c4 * 4)
            : float4{0.0f, 0.0f, 0.0f, 0.0f};
        struct { Half2 a, b; } h{
            Half2{static_cast<_Float16>(qv.x), static_cast<_Float16>(qv.y)},
            Half2{static_cast<_Float16>(qv.z), static_cast<_Float16>(qv.w)}
        };
        __builtin_memcpy(&Qs[wave_id][r][c4 * 4], &h, 8);
    }

    const float sink_val = q_idx < count ? wide->sink[q_idx][head] : 0.0f;
    __syncthreads();

    Half2 rr2[8]{};
    if (q_idx < count) {
        const float4 * rptr = reinterpret_cast<const float4 *>(wide->r[q_idx] + head * rel_width);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 rv = rptr[k];
            rr2[2 * k + 0] = Half2{static_cast<_Float16>(rv.x), static_cast<_Float16>(rv.y)};
            rr2[2 * k + 1] = Half2{static_cast<_Float16>(rv.z), static_cast<_Float16>(rv.w)};
        }
    }

    float max_score = -INFINITY;
    float norm = 0.0f;
    InklingAccumulator O[8]{};

    const int min_pos = local ? max(0, position + block_t_start - window + 1) : 0;
    const int max_pos = position + block_t_end;
    const bool q8_slot = use_q8_kv_slot(slot);

    for (int tile_start = min_pos; tile_start <= max_pos; tile_start += 16) {
        const int tile_len = min(16, max_pos - tile_start + 1);
        for (int idx = threadIdx.x; idx < 16 * 16; idx += THREADS) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            uint4 kv{0, 0, 0, 0};
            uint4 vv{0, 0, 0, 0};
            if (r < tile_len) {
                const int pos = tile_start + r;
                const bool pending = pos >= position;
                if (pending) {
                    const size_t offset = size_t(pos - position) * kv_width + kv_head * dim + c8 * 8;
                    kv = *reinterpret_cast<const uint4 *>(wide->key[0] + offset);
                    vv = *reinterpret_cast<const uint4 *>(wide->value[0] + offset);
                } else {
                    const int src_row = q8_slot ? (pos & (slot.capacity - 1)) : (pos % slot.capacity);
                    kv = load_slot_kv_u4(slot.k, src_row, kv_head, c8, q8_slot, position);
                    vv = load_slot_kv_u4(slot.v, src_row, kv_head, c8, q8_slot, position);
                }
            }
            __builtin_memcpy(&Ks[r][c8 * 8], &kv, 16);
            _Float16 vh[8];
            __builtin_memcpy(vh, &vv, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) Vs_T[c8 * 8 + j][r] = vh[j];
        }

        const int b_start = max(0, (position + block_t_start) - (tile_start + tile_len - 1));
        const int b_end = min(window - 1, (position + block_t_end) - tile_start);
        const int b_count = b_end - b_start + 1;
        if (b_count > 0) {
            for (int idx = threadIdx.x; idx < b_count * 4; idx += THREADS) {
                const int row = idx >> 2;
                const int c4 = idx & 3;
                const float4 bv = *reinterpret_cast<const float4 *>(&bias[(b_start + row) * rel_width + c4 * 4]);
                struct { Half2 a, b; } h{
                    Half2{static_cast<_Float16>(bv.x), static_cast<_Float16>(bv.y)},
                    Half2{static_cast<_Float16>(bv.z), static_cast<_Float16>(bv.w)}
                };
                __builtin_memcpy(&Bias_s[row][c4 * 4], &h, 8);
            }
        }
        __syncthreads();

        {
            InklingAccumulator s_acc{};
            #pragma unroll
            for (int d = 0; d < dim; d += 16) {
                const auto k_frag = inkling_load_frag(&Ks[a_lane][d]);
                const auto q_frag = inkling_load_frag(&Qs[wave_id][a_lane][d]);
                s_acc = inkling_wmma_mma(k_frag, q_frag, s_acc);
            }

            float score[8];
            float m_half = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = 2 * i + half_wave;
                const int pos = tile_start + j;
                if (j < tile_len && q_idx < count && pos <= q_pos && (!local || pos >= q_pos - window + 1)) {
                    const int distance = q_pos - pos;
                    float rd = 0.0f;
                    if (distance < window) {
                        const _Float16 * br = Bias_s[distance - b_start];
                        Half2 br2[8];
                        __builtin_memcpy(&br2[0], &br[0], 16);
                        __builtin_memcpy(&br2[4], &br[8], 16);
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            #if defined(__HIP_DEVICE_COMPILE__)
                            rd = __builtin_amdgcn_fdot2(rr2[m], br2[m], rd, false);
                            #else
                            rd = fmaf(float(rr2[m][0]), float(br2[m][0]), rd);
                            rd = fmaf(float(rr2[m][1]), float(br2[m][1]), rd);
                            #endif
                        }
                    }
                    const float mask = __half2float(__float2half_rn(rd - sink_val));
                    score[i] = s_acc[i] * scale_attn + mask;
                    m_half = fmaxf(m_half, score[i]);
                } else {
                    score[i] = -INFINITY;
                }
            }

            const float m_tile = fmaxf(m_half, __shfl_xor(m_half, 16, 32));
            if (__any(m_tile > -INFINITY)) {
                const bool has_valid = m_tile > -INFINITY;
                const float revised = has_valid ? fmaxf(max_score, m_tile) : max_score;
                const float old_weight = has_valid
                    ? (max_score == -INFINITY ? 0.0f : __expf(max_score - revised))
                    : 1.0f;
                float w_val[8];
                float l_half = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w_val[i] = (has_valid && score[i] > -INFINITY) ? __expf(score[i] - revised) : 0.0f;
                    l_half += w_val[i];
                }
                const float l_tile = l_half + __shfl_xor(l_half, 16, 32);
                if (has_valid) {
                    norm = fmaf(norm, old_weight, l_tile);
                    max_score = revised;
                }
                if (old_weight != 1.0f) {
                    #pragma unroll
                    for (int dm = 0; dm < 8; ++dm) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) O[dm][i] *= old_weight;
                    }
                }
                InklingHalfFragment p_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor(w_val[i], 16, 32);
                    p_frag[2 * i + 0] = static_cast<_Float16>(half_wave ? partner : w_val[i]);
                    p_frag[2 * i + 1] = static_cast<_Float16>(half_wave ? w_val[i] : partner);
                }
                #pragma unroll
                for (int dm = 0; dm < 8; ++dm) {
                    const auto v_frag = inkling_load_frag(&Vs_T[dm * 16 + a_lane][0]);
                    O[dm] = inkling_wmma_mma(v_frag, p_frag, O[dm]);
                }
            }
        }
        __syncthreads();
    }

    if (q_idx < count) {
        const float top = fmaxf(0.0f, max_score);
        const float sink_w = expf(-top);
        const float data_w = max_score == -INFINITY ? 0.0f : expf(max_score - top);
        const float total = fmaf(norm, data_w, sink_w);
        const float scale_out = data_w / total;
        const float * g = wide->gate[q_idx] + head * dim;
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = dm * 16 + 2 * i + half_wave;
                const float y = (O[dm][i] * scale_out) / (1.0f + __expf(-g[d]));
                if (out_f16) out_f16[size_t(q_idx) * q_width + head * dim + d] = static_cast<_Float16>(y);
                else wide->attention[q_idx][head * dim + d] = y;
            }
        }
    }
}

__device__ __forceinline__ InklingHalfFragment load_frag_swz128(
        const _Float16 (*buf)[128], int row, int d) {
    const int c8 = d >> 3;
    const int swz = row & 7;
    const uint4 lo = *reinterpret_cast<const uint4 *>(&buf[row][(c8 ^ swz) * 8]);
    const uint4 hi = *reinterpret_cast<const uint4 *>(&buf[row][((c8 + 1) ^ swz) * 8]);
    InklingHalfFragment frag;
    __builtin_memcpy(&frag, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&frag) + 16, &hi, 16);
    return frag;
}

__global__ __launch_bounds__(96) void attend_wide_wmma_gqa_bc32(WideScratch * wide, const float * bias,
        Slot slot, int position, int count, bool local, _Float16 * out_f16) {
    constexpr int THREADS = 96;
    const int kv_head = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int head = kv_head * (q_heads / kv_heads) + wave_id;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int block_t_start = (gridDim.y - 1 - blockIdx.y) * 16;
    const int block_t_end = min(count - 1, block_t_start + 15);
    const int q_idx = block_t_start + a_lane;
    const int q_pos = position + q_idx;

    alignas(16) __shared__ _Float16 Qs[3][16][128];
    alignas(16) __shared__ _Float16 Ks[32][128];
    alignas(16) __shared__ _Float16 Vs_T[dim][40];
    alignas(16) __shared__ _Float16 Bias_s[48][16];

    for (int idx = lane; idx < 16 * 16; idx += 32) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int t = block_t_start + r;
        uint4 qpack{0u, 0u, 0u, 0u};
        if (t < count) {
            const float * qp = wide->q[t] + head * dim + c8 * 8;
            const float4 q0 = *reinterpret_cast<const float4 *>(qp);
            const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4);
            struct { Half2 a, b, c, d; } h{
                Half2{static_cast<_Float16>(q0.x), static_cast<_Float16>(q0.y)},
                Half2{static_cast<_Float16>(q0.z), static_cast<_Float16>(q0.w)},
                Half2{static_cast<_Float16>(q1.x), static_cast<_Float16>(q1.y)},
                Half2{static_cast<_Float16>(q1.z), static_cast<_Float16>(q1.w)}
            };
            __builtin_memcpy(&qpack, &h, 16);
        }
        *reinterpret_cast<uint4 *>(&Qs[wave_id][r][(c8 ^ (r & 7)) * 8]) = qpack;
    }

    const float sink_val = q_idx < count ? wide->sink[q_idx][head] : 0.0f;
    lds_sync();

    Half2 rr2[8]{};
    if (q_idx < count) {
        const float4 * rptr = reinterpret_cast<const float4 *>(wide->r[q_idx] + head * rel_width);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 rv = rptr[k];
            rr2[2 * k + 0] = Half2{static_cast<_Float16>(rv.x), static_cast<_Float16>(rv.y)};
            rr2[2 * k + 1] = Half2{static_cast<_Float16>(rv.z), static_cast<_Float16>(rv.w)};
        }
    }

    float max_score = -INFINITY;
    float norm = 0.0f;
    InklingAccumulator O[8]{};

    const int min_pos = local ? max(0, position + block_t_start - window + 1) : 0;
    const int max_pos = position + block_t_end;
    const bool q8_slot = use_q8_kv_slot(slot);

    for (int tile_start = min_pos; tile_start <= max_pos; tile_start += 32) {
        const int tile_len = min(32, max_pos - tile_start + 1);
        for (int idx = threadIdx.x; idx < 16 * 16; idx += THREADS) {
            const int r0 = (idx >> 4) * 2;
            const int r1 = r0 + 1;
            const int c8 = idx & 15;
            uint4 kv0{0u, 0u, 0u, 0u}, vv0{0u, 0u, 0u, 0u};
            uint4 kv1{0u, 0u, 0u, 0u}, vv1{0u, 0u, 0u, 0u};
            if (r0 < tile_len) {
                const int pos0 = tile_start + r0;
                const bool pend0 = pos0 >= position;
                if (pend0) {
                    const size_t off0 = size_t(pos0 - position) * kv_width + kv_head * dim + c8 * 8;
                    kv0 = *reinterpret_cast<const uint4 *>(wide->key[0] + off0);
                    vv0 = *reinterpret_cast<const uint4 *>(wide->value[0] + off0);
                } else {
                    const int sr0 = q8_slot ? (pos0 & (slot.capacity - 1)) : (pos0 % slot.capacity);
                    kv0 = load_slot_kv_u4(slot.k, sr0, kv_head, c8, q8_slot, position);
                    vv0 = load_slot_kv_u4(slot.v, sr0, kv_head, c8, q8_slot, position);
                }
            }
            if (r1 < tile_len) {
                const int pos1 = tile_start + r1;
                const bool pend1 = pos1 >= position;
                if (pend1) {
                    const size_t off1 = size_t(pos1 - position) * kv_width + kv_head * dim + c8 * 8;
                    kv1 = *reinterpret_cast<const uint4 *>(wide->key[0] + off1);
                    vv1 = *reinterpret_cast<const uint4 *>(wide->value[0] + off1);
                } else {
                    const int sr1 = q8_slot ? (pos1 & (slot.capacity - 1)) : (pos1 % slot.capacity);
                    kv1 = load_slot_kv_u4(slot.k, sr1, kv_head, c8, q8_slot, position);
                    vv1 = load_slot_kv_u4(slot.v, sr1, kv_head, c8, q8_slot, position);
                }
            }
            *reinterpret_cast<uint4 *>(&Ks[r0][(c8 ^ (r0 & 7)) * 8]) = kv0;
            *reinterpret_cast<uint4 *>(&Ks[r1][(c8 ^ (r1 & 7)) * 8]) = kv1;
            _Float16 v0h[8], v1h[8];
            __builtin_memcpy(v0h, &vv0, 16);
            __builtin_memcpy(v1h, &vv1, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const Half2 pv{v0h[j], v1h[j]};
                __builtin_memcpy(&Vs_T[c8 * 8 + j][r0], &pv, 4);
            }
        }

        const int b_start = max(0, (position + block_t_start) - (tile_start + tile_len - 1));
        const int b_end = min(window - 1, (position + block_t_end) - tile_start);
        const int b_count = b_end - b_start + 1;
        if (b_count > 0) {
            for (int idx = threadIdx.x; idx < b_count * 4; idx += THREADS) {
                const int row = idx >> 2;
                const int c4 = idx & 3;
                const float4 bv = *reinterpret_cast<const float4 *>(&bias[(b_start + row) * rel_width + c4 * 4]);
                struct { Half2 a, b; } h{
                    Half2{static_cast<_Float16>(bv.x), static_cast<_Float16>(bv.y)},
                    Half2{static_cast<_Float16>(bv.z), static_cast<_Float16>(bv.w)}
                };
                __builtin_memcpy(&Bias_s[row][c4 * 4], &h, 8);
            }
        }
        lds_sync();

        #pragma nounroll
        for (int sub = 0; sub < tile_len; sub += 16) {
            const int sub_len = min(16, tile_len - sub);
            InklingAccumulator s_acc{};
            #pragma unroll
            for (int d = 0; d < dim; d += 16) {
                const auto q_frag = load_frag_swz128(Qs[wave_id], a_lane, d);
                const auto k_frag = load_frag_swz128(Ks, sub + a_lane, d);
                s_acc = inkling_wmma_mma(k_frag, q_frag, s_acc);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            float score[8];
            float m_half = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = 2 * i + half_wave;
                const int pos = tile_start + sub + j;
                if (j < sub_len && q_idx < count && pos <= q_pos && (!local || pos >= q_pos - window + 1)) {
                    const int distance = q_pos - pos;
                    float rd = 0.0f;
                    if (distance < window) {
                        const _Float16 * br = Bias_s[distance - b_start];
                        Half2 br2[8];
                        __builtin_memcpy(&br2[0], &br[0], 16);
                        __builtin_memcpy(&br2[4], &br[8], 16);
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            #if defined(__HIP_DEVICE_COMPILE__)
                            rd = __builtin_amdgcn_fdot2(rr2[m], br2[m], rd, false);
                            #else
                            rd = fmaf(float(rr2[m][0]), float(br2[m][0]), rd);
                            rd = fmaf(float(rr2[m][1]), float(br2[m][1]), rd);
                            #endif
                        }
                    }
                    const float mask = __half2float(__float2half_rn(rd - sink_val));
                    score[i] = s_acc[i] * scale_attn + mask;
                    m_half = fmaxf(m_half, score[i]);
                } else {
                    score[i] = -INFINITY;
                }
            }

            const float m_tile = fmaxf(m_half, __shfl_xor(m_half, 16, 32));
            if (__any(m_tile > -INFINITY)) {
                const bool has_valid = m_tile > -INFINITY;
                const float revised = has_valid ? fmaxf(max_score, m_tile) : max_score;
                const float old_weight = has_valid
                    ? (max_score == -INFINITY ? 0.0f : __expf(max_score - revised))
                    : 1.0f;
                float w_val[8];
                float l_half = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    w_val[i] = (has_valid && score[i] > -INFINITY) ? __expf(score[i] - revised) : 0.0f;
                    l_half += w_val[i];
                }
                const float l_tile = l_half + __shfl_xor(l_half, 16, 32);
                if (has_valid) {
                    norm = fmaf(norm, old_weight, l_tile);
                    max_score = revised;
                }
                if (old_weight != 1.0f) {
                    #pragma unroll
                    for (int dm = 0; dm < 8; ++dm) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) O[dm][i] *= old_weight;
                    }
                }
                InklingHalfFragment p_frag;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float partner = __shfl_xor(w_val[i], 16, 32);
                    p_frag[2 * i + 0] = static_cast<_Float16>(half_wave ? partner : w_val[i]);
                    p_frag[2 * i + 1] = static_cast<_Float16>(half_wave ? w_val[i] : partner);
                }
                #pragma unroll
                for (int dm = 0; dm < 8; ++dm) {
                    const auto v_frag = inkling_load_frag(&Vs_T[dm * 16 + a_lane][sub]);
                    O[dm] = inkling_wmma_mma(v_frag, p_frag, O[dm]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
        lds_sync();
    }

    if (q_idx < count) {
        const float top = fmaxf(0.0f, max_score);
        const float sink_w = expf(-top);
        const float data_w = max_score == -INFINITY ? 0.0f : expf(max_score - top);
        const float total = fmaf(norm, data_w, sink_w);
        const float scale_out = data_w / total;
        const float * g = wide->gate[q_idx] + head * dim;
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = dm * 16 + 2 * i + half_wave;
                const float y = (O[dm][i] * scale_out) / (1.0f + __expf(-g[d]));
                if (out_f16) out_f16[size_t(q_idx) * q_width + head * dim + d] = static_cast<_Float16>(y);
                else wide->attention[q_idx][head * dim + d] = y;
            }
        }
    }
}

__global__ __launch_bounds__(384, 1) void attend_wide_wmma_gqa_br64(WideScratch * wide, const float * bias,
        Slot slot, int position, int count, bool local, _Float16 * out_f16) {
    const int kv_head = blockIdx.x;
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int q_local = readfirst_dec_i(wave_id >> 2);
    const int q_tile = readfirst_dec_i(wave_id & 3);
    const int head = readfirst_dec_i(kv_head * (q_heads / kv_heads) + q_local);
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int block_t_start = readfirst_dec_i((gridDim.y - 1 - blockIdx.y) * 64);
    const int block_t_end = readfirst_dec_i(min(count - 1, block_t_start + 63));
    const int wave_t_start = readfirst_dec_i(block_t_start + q_tile * 16);
    const int wave_t_end = readfirst_dec_i(min(count - 1, wave_t_start + 15));
    const bool wave_has_queries = wave_t_start < count;
    const int wave_min_pos = readfirst_dec_i(local ? max(0, position + wave_t_start - window + 1) : 0);
    const int wave_max_q = readfirst_dec_i(position + wave_t_end);
    const int q_idx = wave_t_start + a_lane;
    const int q_pos = position + q_idx;

    alignas(16) __shared__ union {
        alignas(16) _Float16 Q_stage[3][16][136];
        struct {
            alignas(16) _Float16 Ks[16][136];
            alignas(16) _Float16 Vs_T[dim][24];
            alignas(16) _Float16 Bias_s[80][24];
        } step;
    } smem;

    const float sink_val = q_idx < count ? wide->sink[q_idx][head] : 0.0f;

    InklingHalfFragment q_frag[8];
    #pragma unroll
    for (int qt = 0; qt < 4; ++qt) {
        if (q_tile == qt) {
            for (int idx = lane; idx < 16 * 16; idx += 32) {
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const int t = wave_t_start + r;
                uint4 qpack{0u, 0u, 0u, 0u};
                if (t < count) {
                    const float * qp = wide->q[t] + head * dim + c8 * 8;
                    const float4 q0 = *reinterpret_cast<const float4 *>(qp);
                    const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4);
                    struct { Half2 a, b, c, d; } h{
                        Half2{static_cast<_Float16>(q0.x), static_cast<_Float16>(q0.y)},
                        Half2{static_cast<_Float16>(q0.z), static_cast<_Float16>(q0.w)},
                        Half2{static_cast<_Float16>(q1.x), static_cast<_Float16>(q1.y)},
                        Half2{static_cast<_Float16>(q1.z), static_cast<_Float16>(q1.w)}
                    };
                    __builtin_memcpy(&qpack, &h, 16);
                }
                *reinterpret_cast<uint4 *>(&smem.Q_stage[q_local][r][c8 * 8]) = qpack;
            }
        }
        lds_sync();
        if (q_tile == qt) {
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
                q_frag[dm] = inkling_load_frag(&smem.Q_stage[q_local][a_lane][dm * 16]);
            }
        }
        lds_sync();
    }

    float max_score = -INFINITY;
    float norm = 0.0f;
    InklingAccumulator O[8]{};

    const int min_pos = readfirst_dec_i(local ? max(0, position + block_t_start - window + 1) : 0);
    const int max_pos = readfirst_dec_i(position + block_t_end);
    const int cap = readfirst_dec_i(slot.capacity);
    const int cap_mask = readfirst_dec_i(cap - 1);
    const bool pow2_cap = (cap & cap_mask) == 0;
    const bool no_wrap = (position <= cap);
    const bool q8_slot = use_q8_kv_slot(slot);
    auto wrap_hist = [&](int pos) -> int {
        if (no_wrap) return pos;
        if (pow2_cap) return pos & cap_mask;
        int r = pos;
        while (r >= cap) r -= cap;
        return r;
    };

    for (int tile_start = min_pos; tile_start <= max_pos; tile_start = readfirst_dec_i(tile_start + 16)) {
        const int tile_len = readfirst_dec_i(min(16, max_pos - tile_start + 1));
        const int b_start = readfirst_dec_i(max(0, (position + block_t_start) - (tile_start + tile_len - 1)));
        const int b_end = readfirst_dec_i(min(window - 1, (position + block_t_end) - tile_start));
        const int b_count = readfirst_dec_i(b_end - b_start + 1);

        if (threadIdx.x < 128) {
            const int r0 = (threadIdx.x >> 4) * 2;
            const int r1 = r0 + 1;
            const int c8 = threadIdx.x & 15;
            uint4 kv0{0u, 0u, 0u, 0u}, kv1{0u, 0u, 0u, 0u};
            if (r0 < tile_len) {
                const int pos0 = tile_start + r0;
                const bool pend0 = pos0 >= position;
                if (pend0) {
                    const size_t off0 = size_t(pos0 - position) * kv_width + kv_head * dim + c8 * 8;
                    kv0 = *reinterpret_cast<const uint4 *>(wide->key[0] + off0);
                } else {
                    kv0 = load_slot_kv_u4(slot.k, wrap_hist(pos0), kv_head, c8, q8_slot, position);
                }
            }
            if (r1 < tile_len) {
                const int pos1 = tile_start + r1;
                const bool pend1 = pos1 >= position;
                if (pend1) {
                    const size_t off1 = size_t(pos1 - position) * kv_width + kv_head * dim + c8 * 8;
                    kv1 = *reinterpret_cast<const uint4 *>(wide->key[0] + off1);
                } else {
                    kv1 = load_slot_kv_u4(slot.k, wrap_hist(pos1), kv_head, c8, q8_slot, position);
                }
            }
            *reinterpret_cast<uint4 *>(&smem.step.Ks[r0][c8 * 8]) = kv0;
            *reinterpret_cast<uint4 *>(&smem.step.Ks[r1][c8 * 8]) = kv1;
        } else if (threadIdx.x < 256) {
            const int idx = threadIdx.x - 128;
            const int r0 = (idx >> 4) * 2;
            const int r1 = r0 + 1;
            const int c8 = idx & 15;
            uint4 vv0{0u, 0u, 0u, 0u}, vv1{0u, 0u, 0u, 0u};
            if (r0 < tile_len) {
                const int pos0 = tile_start + r0;
                const bool pend0 = pos0 >= position;
                if (pend0) {
                    const size_t off0 = size_t(pos0 - position) * kv_width + kv_head * dim + c8 * 8;
                    vv0 = *reinterpret_cast<const uint4 *>(wide->value[0] + off0);
                } else {
                    vv0 = load_slot_kv_u4(slot.v, wrap_hist(pos0), kv_head, c8, q8_slot, position);
                }
            }
            if (r1 < tile_len) {
                const int pos1 = tile_start + r1;
                const bool pend1 = pos1 >= position;
                if (pend1) {
                    const size_t off1 = size_t(pos1 - position) * kv_width + kv_head * dim + c8 * 8;
                    vv1 = *reinterpret_cast<const uint4 *>(wide->value[0] + off1);
                } else {
                    vv1 = load_slot_kv_u4(slot.v, wrap_hist(pos1), kv_head, c8, q8_slot, position);
                }
            }
            _Float16 v0h[8], v1h[8];
            __builtin_memcpy(v0h, &vv0, 16);
            __builtin_memcpy(v1h, &vv1, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const Half2 pv{v0h[j], v1h[j]};
                __builtin_memcpy(&smem.step.Vs_T[c8 * 8 + j][r0], &pv, 4);
            }
        } else if (b_count > 0) {
            for (int idx = threadIdx.x - 256; idx < b_count * 4; idx += 128) {
                const int row = idx >> 2;
                const int c4 = idx & 3;
                const float4 bv = *reinterpret_cast<const float4 *>(&bias[(b_start + row) * rel_width + c4 * 4]);
                struct { Half2 a, b; } h{
                    Half2{static_cast<_Float16>(bv.x), static_cast<_Float16>(bv.y)},
                    Half2{static_cast<_Float16>(bv.z), static_cast<_Float16>(bv.w)}
                };
                __builtin_memcpy(&smem.step.Bias_s[row][c4 * 4], &h, 8);
            }
        }
        lds_sync();

        if (wave_has_queries && tile_start <= wave_max_q && (!local || tile_start + tile_len - 1 >= wave_min_pos)) {
            const bool full_valid = (tile_len == 16)
                && (wave_t_start + 15 < count)
                && (tile_start + 15 <= position + wave_t_start)
                && (!local || tile_start >= position + wave_t_start + 15 - window + 1);
            const bool full_far = full_valid && !local && ((position + wave_t_start) - (tile_start + 15) >= window);
            const bool wave_any_near = (position + wave_t_start) - (tile_start + tile_len - 1) < window;

            InklingAccumulator s_acc{};
            #pragma unroll
            for (int dm = 0; dm < 8; ++dm) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
                const auto k_frag = inkling_load_frag(&smem.step.Ks[a_lane][dm * 16]);
                s_acc = inkling_wmma_mma(k_frag, q_frag[dm], s_acc);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            float m_half = -INFINITY;
            if (full_far) {
                const float far_mask = __half2float(__float2half_rn(0.0f - sink_val));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float sc = s_acc[i] * scale_attn + far_mask;
                    s_acc[i] = sc;
                    m_half = fmaxf(m_half, sc);
                }
            } else {
                Half2 rr2[8]{};
                if (wave_any_near && q_idx < count) {
                    const float4 * rptr = reinterpret_cast<const float4 *>(wide->r[q_idx] + head * rel_width);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float4 rv = rptr[k];
                        rr2[2 * k + 0] = Half2{static_cast<_Float16>(rv.x), static_cast<_Float16>(rv.y)};
                        rr2[2 * k + 1] = Half2{static_cast<_Float16>(rv.z), static_cast<_Float16>(rv.w)};
                    }
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int j = 2 * i + half_wave;
                    const int pos = tile_start + j;
                    if (j < tile_len && q_idx < count && pos <= q_pos && (!local || pos >= q_pos - window + 1)) {
                        const int distance = q_pos - pos;
                        float rd = 0.0f;
                        if (wave_any_near && distance < window) {
                            const _Float16 * br = smem.step.Bias_s[distance - b_start];
                            Half2 br2[8];
                            __builtin_memcpy(&br2[0], &br[0], 16);
                            __builtin_memcpy(&br2[4], &br[8], 16);
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                #if defined(__HIP_DEVICE_COMPILE__)
                                rd = __builtin_amdgcn_fdot2(rr2[m], br2[m], rd, false);
                                #else
                                rd = fmaf(float(rr2[m][0]), float(br2[m][0]), rd);
                                rd = fmaf(float(rr2[m][1]), float(br2[m][1]), rd);
                                #endif
                            }
                        }
                        const float mask = __half2float(__float2half_rn(rd - sink_val));
                        const float sc = s_acc[i] * scale_attn + mask;
                        s_acc[i] = sc;
                        m_half = fmaxf(m_half, sc);
                    } else {
                        s_acc[i] = -INFINITY;
                    }
                }
            }

            const float m_tile = fmaxf(m_half, __shfl_xor(m_half, 16, 32));
            if (full_valid || __any(m_tile > -INFINITY)) {
                const bool has_valid = full_valid || (m_tile > -INFINITY);
                const float revised = has_valid ? fmaxf(max_score, m_tile) : max_score;
                const float old_weight = has_valid
                    ? (max_score == -INFINITY ? 0.0f : __expf(max_score - revised))
                    : 1.0f;
                float l_half = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float w = (has_valid && (full_valid || s_acc[i] > -INFINITY)) ? __expf(s_acc[i] - revised) : 0.0f;
                    s_acc[i] = w;
                    l_half += w;
                }
                const float l_tile = l_half + __shfl_xor(l_half, 16, 32);
                if (has_valid) {
                    norm = fmaf(norm, old_weight, l_tile);
                    max_score = revised;
                }
                if (old_weight != 1.0f) {
                    #pragma unroll
                    for (int dm = 0; dm < 8; ++dm) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) O[dm][i] *= old_weight;
                    }
                }
                InklingHalfFragment p_frag;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const Half2 my_h{static_cast<_Float16>(s_acc[2 * k]), static_cast<_Float16>(s_acc[2 * k + 1])};
                    uint32_t my_u;
                    __builtin_memcpy(&my_u, &my_h, 4);
                    const uint32_t pat_u = __shfl_xor(my_u, 16, 32);
                    Half2 pat_h;
                    __builtin_memcpy(&pat_h, &pat_u, 4);
                    const Half2 h0 = half_wave ? pat_h : my_h;
                    const Half2 h1 = half_wave ? my_h : pat_h;
                    p_frag[4 * k + 0] = h0[0];
                    p_frag[4 * k + 1] = h1[0];
                    p_frag[4 * k + 2] = h0[1];
                    p_frag[4 * k + 3] = h1[1];
                }
                #pragma unroll
                for (int dm = 0; dm < 8; ++dm) {
                    const auto v_frag = inkling_load_frag(&smem.step.Vs_T[dm * 16 + a_lane][0]);
                    O[dm] = inkling_wmma_mma(v_frag, p_frag, O[dm]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
        lds_sync();
    }

    if (q_idx < count) {
        const float top = fmaxf(0.0f, max_score);
        const float sink_w = expf(-top);
        const float data_w = max_score == -INFINITY ? 0.0f : expf(max_score - top);
        const float total = fmaf(norm, data_w, sink_w);
        const float scale_out = data_w / total;
        const float * g = wide->gate[q_idx] + head * dim;
        #pragma unroll
        for (int dm = 0; dm < 8; ++dm) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = dm * 16 + 2 * i + half_wave;
                const float y = (O[dm][i] * scale_out) / (1.0f + __expf(-g[d]));
                if (out_f16) out_f16[size_t(q_idx) * q_width + head * dim + d] = static_cast<_Float16>(y);
                else wide->attention[q_idx][head * dim + d] = y;
            }
        }
    }
}

__device__ void merge_attention_row(const float * partial, const float * gate,
        int position, bool local, float * output) {
    const int count = local ? min(position + 1, window) : position + 1;
    const int chunks = (count + cache_chunk - 1) / cache_chunk;
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    float total = 1.0f;
    float maximum = 0.0f;
    float value = 0.0f;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const float * row = partial + (chunk * q_heads + head) * waves * partial_width;
        for (int s = 0; s < waves; ++s, row += partial_width) {
            const float top = fmaxf(maximum, row[dim]);
            const float old_weight = expf(maximum - top);
            const float weight = expf(row[dim] - top);
            value = fmaf(value, old_weight, row[lane] * weight);
            total = fmaf(total, old_weight, row[dim + 1] * weight);
            maximum = top;
        }
    }
    const int offset = head * dim + lane;
    output[offset] = value / (total * (1.0f + expf(-gate[offset])));
}

__global__ __launch_bounds__(block) void merge_attention(const float * partial, const float * gate,
        InputStep step, bool local, float * output) {
    merge_attention_row(partial, gate, step.position(), local, output);
}

__device__ __forceinline__ void commit_wide_kv_token_q8(
        const WideScratch * scratch, Slot slot, int t, int pos, int tid) {
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row_i = pos & (slot.capacity - 1);
    const bool write_f16 = (pos < kv_q8_f16_rows);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int kv_head = wave_id * 2 + h;
        const int idx4 = kv_head * 32 + lane;
        const uint2 ku = reinterpret_cast<const uint2 *>(scratch->key[t])[idx4];
        const uint2 vu = reinterpret_cast<const uint2 *>(scratch->value[t])[idx4];
        struct { __half2 a, b; } kh, vh;
        __builtin_memcpy(&kh, &ku, 8);
        __builtin_memcpy(&vh, &vu, 8);
        const float2 kf0 = __half22float2(kh.a), kf1 = __half22float2(kh.b);
        const float2 vf0 = __half22float2(vh.a), vf1 = __half22float2(vh.b);
        uint32_t k_q8, v_q8;
        __half k_qsc, v_qsc;
        quantize_kv_head_wave_q8(kf0.x, kf0.y, kf1.x, kf1.y, k_q8, k_qsc);
        quantize_kv_head_wave_q8(vf0.x, vf0.y, vf1.x, vf1.y, v_q8, v_qsc);
        store_kv_page_q8(slot.k, row_i, kv_head, lane, ku, k_q8, k_qsc, write_f16);
        store_kv_page_q8(slot.v, row_i, kv_head, lane, vu, v_q8, v_qsc, write_f16);
    }
}

__global__ __launch_bounds__(block) void commit_wide_kv(WideScratch * scratch, Slot slot, int position, int count) {
    const int t = blockIdx.x;
    const int pos = position + t;
    const int c8 = threadIdx.x;
    if (t >= count - slot.capacity) {
        if (use_q8_kv_slot(slot)) {
            commit_wide_kv_token_q8(scratch, slot, t, pos, c8);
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

__global__ __launch_bounds__(block) void post_conv(const float * input, const float * weights,
        float * state, InputStep step, const float * residual, float * output, float * undo) {
    const int position = step.position();
    const int i = blockIdx.x * block + threadIdx.x;
    if (undo && position >= 3) {
        undo[i] = state[position % 3 * width + i];
    }
    const float value = convolve(input[i], weights, state, nullptr, width, i, position);
    output[i] = residual ? value + residual[i] : value;
}

__global__ __launch_bounds__(block) void restore_rows(Slots slots, int position, const UndoVisit * entries) {
    const int i = blockIdx.x * block + threadIdx.x;
    const int il = blockIdx.y;
    const Slot & slot = slots.row[il];
    const UndoVisit & undo = entries[il];
    if (position >= slot.capacity) {
        if (use_q8_kv_slot(slot)) {
            const int row_i = position & (slot.capacity - 1);
            const size_t page_byte_off = size_t(uint32_t(row_i) >> 11) << 22;
            const int in_page = row_i & 2047;
            char * const kp = reinterpret_cast<char *>(slot.k) + page_byte_off;
            char * const vp = reinterpret_cast<char *>(slot.v) + page_byte_off;
            if (i < 512) {
                reinterpret_cast<__half *>(kp)[size_t(in_page) * 512 + i] = undo.key[i];
                reinterpret_cast<__half *>(vp)[size_t(in_page) * 512 + i] = undo.value[i];
            } else if (i < 520) {
                const int kv_head = i - 512;
                reinterpret_cast<__half *>(kp + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page] = undo.key[i];
                reinterpret_cast<__half *>(vp + kv_q8_sc_offset)[size_t(kv_head) * 2048 + in_page] = undo.value[i];
            }
        } else if (i < kv_width) {
            const size_t cache = size_t(position % slot.capacity) * kv_width + i;
            slot.k[cache] = undo.key[i];
            slot.v[cache] = undo.value[i];
        }
    }
    if (position >= 3) {
        const int row = position % 3;
        if (i < kv_width) {
            slot.history[row * kv_width + i] = undo.k_conv[i];
            slot.history[(3 + row) * kv_width + i] = undo.v_conv[i];
        }
        slot.history[6 * kv_width + row * width + i] = undo.attn_conv[i];
        slot.history[6 * kv_width + (3 + row) * width + i] = undo.ffn_conv[i];
    }
}

__global__ __launch_bounds__(block) void save_rows(const float * first, const float * second, float * output) {
    const int i = blockIdx.x * block + threadIdx.x;
    output[i] = first[i];
    if (second) {
        output[width + i] = second[i];
    }
}

__global__ __launch_bounds__(block) void wide_pass_rows(WideScratch * scratch, bool core) {
    const int col4 = blockIdx.x * block + threadIdx.x;
    if (col4 >= width / 4) return;
    const int t = blockIdx.y;
    if (core) {
        reinterpret_cast<float4 *>(scratch->bank[t][0])[col4] =
            reinterpret_cast<const float4 *>(scratch->blocks[2][t])[col4];
        const float4 cur = reinterpret_cast<const float4 *>(scratch->residual[0][t])[col4];
        reinterpret_cast<float4 *>(scratch->bank[t][1])[col4] = cur;
        reinterpret_cast<float4 *>(scratch->residual[0][t])[col4] =
            reinterpret_cast<const float4 *>(scratch->prelude[t])[col4];
    } else {
        reinterpret_cast<float4 *>(scratch->prelude[t])[col4] =
            reinterpret_cast<const float4 *>(scratch->residual[0][t])[col4];
    }
}

template<bool ffn>
__global__ __launch_bounds__(block) void wide_post_conv(WideScratch * scratch, const float * history,
        const float * weights, int position, int block_row) {
    const int c4 = blockIdx.x * block + threadIdx.x;
    if (c4 >= width / 4) return;
    const int t = blockIdx.y;
    float4 r[4]{};
    #pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
        const int source = t - lag;
        const int absolute = position + source;
        if (source >= 0) {
            r[3 - lag] = reinterpret_cast<const float4 *>(
                ffn ? scratch->outputs[source] : scratch->attn_out[source])[c4];
        } else if (absolute >= 0) {
            r[3 - lag] = reinterpret_cast<const float4 *>(history + size_t(absolute % 3) * width)[c4];
        }
    }
    const float4 * tp = reinterpret_cast<const float4 *>(weights) + c4 * 4;
    const float4 y{
        conv4_ch(r[0].x, r[1].x, r[2].x, r[3].x, tp[0]),
        conv4_ch(r[0].y, r[1].y, r[2].y, r[3].y, tp[1]),
        conv4_ch(r[0].z, r[1].z, r[2].z, r[3].z, tp[2]),
        conv4_ch(r[0].w, r[1].w, r[2].w, r[3].w, tp[3])
    };
    if constexpr (ffn) {
        const float4 res1 = reinterpret_cast<const float4 *>(scratch->residual[1][t])[c4];
        reinterpret_cast<float4 *>(scratch->residual[0][t])[c4] =
            float4{y.x + res1.x, y.y + res1.y, y.z + res1.z, y.w + res1.w};
    } else {
        const float4 res0 = reinterpret_cast<const float4 *>(scratch->residual[0][t])[c4];
        if (block_row >= 0) reinterpret_cast<float4 *>(scratch->blocks[block_row][t])[c4] = res0;
        reinterpret_cast<float4 *>(scratch->residual[1][t])[c4] =
            block_row >= 0 ? y : float4{y.x + res0.x, y.y + res0.y, y.z + res0.z, y.w + res0.w};
    }
}

template<bool ffn>
__global__ __launch_bounds__(block) void commit_wide_conv_history(const WideScratch * scratch,
        float * history, int position, int count) {
    const int col4 = blockIdx.x * block + threadIdx.x;
    if (col4 >= width / 4) return;
    const int keep = count < 3 ? count : 3;
    const int t = count - keep + blockIdx.y;
    const int pos = position + t;
    reinterpret_cast<float4 *>(history + (pos % 3) * width)[col4] =
        reinterpret_cast<const float4 *>(ffn ? scratch->outputs[t] : scratch->attn_out[t])[col4];
}

int last_error() {
    return int(hipGetLastError());
}

#define RETURN_ON_ERROR(expr) do { const int status = int(expr); if (status) return status; } while (false)

enum Phase {
    visit_start, inputs_ready, qkv_ready, cache_ready, scan_ready, attn_out_ready,
    ffn_ready, routed, gate_ready, down_ready, moe_ready, visit_end, phase_count
};

struct StepMarkers {
    hipEvent_t visit[visits][phase_count]{};
    hipEvent_t head[2]{}, total[2]{};

    int create() {
        for (auto & events : visit) {
            for (auto & event : events) RETURN_ON_ERROR(hipEventCreate(&event));
        }
        for (auto & event : head) RETURN_ON_ERROR(hipEventCreate(&event));
        for (auto & event : total) RETURN_ON_ERROR(hipEventCreate(&event));
        return hipSuccess;
    }

    ~StepMarkers() {
        for (auto & events : visit) {
            for (auto event : events) if (event) static_cast<void>(hipEventDestroy(event));
        }
        for (auto event : head) if (event) static_cast<void>(hipEventDestroy(event));
        for (auto event : total) if (event) static_cast<void>(hipEventDestroy(event));
    }

    int read(inkling_phase_timings & out, bool prompt) const {
        out = {};
        RETURN_ON_ERROR(hipEventElapsedTime(&out.total_ms, total[0], total[1]));
        RETURN_ON_ERROR(hipEventElapsedTime(&out.head_ms, head[0], head[1]));
        float * stages[] = {&out.attn_inputs_ms, &out.qkv_ms, &out.kv_setup_ms, &out.kv_scan_ms,
            &out.attn_output_ms, &out.ffn_inputs_ms, &out.router_ms, &out.gate_up_ms,
            &out.down_ms, &out.combine_ms, &out.ffn_tail_ms};
        static_assert(sizeof(stages) / sizeof(stages[0]) == phase_count - 1);
        for (const auto & events : visit) {
            for (int i = 0; i < phase_count - 1; ++i) {
                if (prompt && i == qkv_ready) continue;
                const int first = prompt && i == cache_ready ? qkv_ready : i;
                float elapsed = 0;
                RETURN_ON_ERROR(hipEventElapsedTime(&elapsed, events[first], events[i + 1]));
                *stages[i] += elapsed;
            }
        }
        return hipSuccess;
    }
};


static int g_dec_skip_mask = 0;

static int max_resident_o_decode_128() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0, b_t = 0, b_f = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_t, gemv_o_split8_post_conv_decode<true>, 128, 0) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_f, gemv_o_split8_post_conv_decode<false>, 128, 0) != hipSuccess) return 0;
    res = (mps * 2) * std::min(b_t, b_f);
    return res;
}

static int max_resident_o_decode_144() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0, b_t = 0, b_f = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_t, gemv_o_post_conv_decode_144<16, true>, 512, 0) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_f, gemv_o_post_conv_decode_144<16, false>, 512, 0) != hipSuccess) return 0;
    res = (mps * 2) * std::min(b_t, b_f);
    return res;
}

static int max_resident_fused_tail() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    int min_b = 1024;
    auto check_occ = [&](auto kernel) {
        int b = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, kernel, 256, 0) != hipSuccess) {
            min_b = 0;
            return;
        }
        if (b < min_b) min_b = b;
    };
    check_occ(gemv_o_144_post_conv_decode);
    check_occ(fused_moe_gu_down_next_decode<MegaIQ4Tile16, -1>);
    check_occ(fused_moe_gu_down_next_decode<MegaIQ4Tile16, 0>);
    check_occ(fused_moe_gu_down_next_decode<MegaIQ4Tile16, 1>);
    check_occ(fused_moe_gu_down_next_decode<Q8Tile16, -1>);
    check_occ(fused_moe_gu_down_next_decode<Q8Tile16, 0>);
    check_occ(fused_moe_gu_down_next_decode<Q8Tile16, 1>);
    check_occ(fused_o_ffn_moe_next_decode<MegaIQ4Tile16, -1>);
    check_occ(fused_o_ffn_moe_next_decode<MegaIQ4Tile16, 0>);
    check_occ(fused_o_ffn_moe_next_decode<MegaIQ4Tile16, 1>);
    check_occ(fused_o_ffn_moe_next_decode<Q8Tile16, -1>);
    check_occ(fused_o_ffn_moe_next_decode<Q8Tile16, 0>);
    check_occ(fused_o_ffn_moe_next_decode<Q8Tile16, 1>);
    res = (min_b < 2) ? 0 : (mps * 2) * min_b;
    return res;
}

static int max_resident_fused_loop_tail() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    int min_b = 1024;
    auto check_occ = [&](auto kernel) {
        int b = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, kernel, 256, 0) != hipSuccess) {
            min_b = 0;
            return;
        }
        if (b < min_b) min_b = b;
    };
    check_occ(fused_loop_o_ffn_moe_next_decode<MegaIQ4Tile16, -1>);
    check_occ(fused_loop_o_ffn_moe_next_decode<MegaIQ4Tile16, 0>);
    check_occ(fused_loop_o_ffn_moe_next_decode<MegaIQ4Tile16, 1>);
    check_occ(fused_loop_o_ffn_moe_next_decode<MegaIQ4Tile16, 2>);
    check_occ(fused_loop_o_ffn_moe_next_decode<MegaIQ4Tile16, 3>);
    check_occ(fused_loop_o_ffn_moe_next_decode<Q8Tile16, -1>);
    check_occ(fused_loop_o_ffn_moe_next_decode<Q8Tile16, 0>);
    check_occ(fused_loop_o_ffn_moe_next_decode<Q8Tile16, 1>);
    check_occ(fused_loop_o_ffn_moe_next_decode<Q8Tile16, 2>);
    check_occ(fused_loop_o_ffn_moe_next_decode<Q8Tile16, 3>);
    res = (min_b < 2) ? 0 : (mps * 2) * min_b;
    return res;
}

} // namespace

extern "C" INKLING_DECODE_EXPORT void inkling_decode_set_skip_mask(int mask) {
    g_dec_skip_mask = mask;
    inkling_experts_set_skip_mask(mask);
}

struct inkling_session {
    inkling_weights weights;
    Slots slots{};
    int context;
    int position = 0;
    int draft_start = -1;
    bool failed = false;
    bool use_graph = false;
    bool prefill_matrix = true;
    bool use_mega = false;
    int mega_blocks = 0;
    hipStream_t stream;
    MegaContext * d_mega = nullptr;
    Scratch * scratch = nullptr;
    PrefillScratch * prefill = nullptr;
    WideScratch * wide = nullptr;
    UndoVisit * undo_rows = nullptr;
    __half * cache = nullptr;
    float * history = nullptr;
    float * partial = nullptr;
    CapturedStep graphs[2][graph_levels];
    CapturedArgmax argmax_graphs[graph_levels];
    int8_t * router_q8_q = nullptr;
    __half * router_q8_sc = nullptr;
    enum ProfTag {
        ProfEmbed = 0,
        ProfDepth0,
        ProfQkv,
        ProfAttnLocal,
        ProfAttnGlobal,
        ProfTailPlain,
        ProfLoopWo,
        ProfLoopFfnCtrl,
        ProfLoopMoe,
        ProfLoopAttnCtrl,
        ProfPrepPass,
        ProfHead,
        ProfTagCount
    };
    static constexpr int kProfMaxEvents = 384;

    inkling_next_read * next_read_table = nullptr;
    FfnReadDesc * ffn_read_table = nullptr;
    FusedTailDesc * fused_tail_table = nullptr;
    void * ctrl_router_q8_buf = nullptr;
    int8_t next_mode_table[2][visits]{};
    bool fuse_loop_attn_read = true;
    bool use_fused_tail = false;
    bool use_fused_loop_tail = false;
    bool use_qkv_ks4 = false;
    bool profile_kernels = false;
    bool prof_active = false;
    int prof_count = 0;
    hipEvent_t * prof_events = nullptr;
    int prof_tags[kProfMaxEvents]{};

    void prof_begin_step() {
        if (!profile_kernels) return;
        if (!prof_events) {
            prof_events = new (std::nothrow) hipEvent_t[2 * kProfMaxEvents]{};
            if (!prof_events) {
                profile_kernels = false;
                return;
            }
            for (int i = 0; i < 2 * kProfMaxEvents; ++i) {
                if (hipEventCreate(&prof_events[i]) != hipSuccess) {
                    profile_kernels = false;
                    return;
                }
            }
        }
        prof_count = 0;
        prof_active = true;
    }

    void prof_start(int tag) {
        if (prof_active && prof_count < kProfMaxEvents) {
            prof_tags[prof_count] = tag;
            static_cast<void>(hipEventRecord(prof_events[2 * prof_count], stream));
        }
    }

    void prof_stop() {
        if (prof_active && prof_count < kProfMaxEvents) {
            static_cast<void>(hipEventRecord(prof_events[2 * prof_count + 1], stream));
            ++prof_count;
        }
    }

    void prof_finish_step() {
        if (!prof_active) return;
        prof_active = false;
        if (prof_count <= 0) return;
        static_cast<void>(hipStreamSynchronize(stream));
        static constexpr const char * kNames[ProfTagCount] = {
            "embed", "depth0", "qkv", "attn_local", "attn_global",
            "tail_plain", "loop_wo", "loop_ffn_ctrl", "loop_moe",
            "loop_attn_ctrl", "prep_pass", "head"
        };
        double sum[ProfTagCount]{};
        int cnt[ProfTagCount]{};
        double gap_sum = 0.0;
        for (int i = 0; i < prof_count; ++i) {
            float ms = 0.0f;
            static_cast<void>(hipEventElapsedTime(&ms, prof_events[2 * i], prof_events[2 * i + 1]));
            const int t = prof_tags[i];
            if (t >= 0 && t < ProfTagCount) {
                sum[t] += double(ms);
                ++cnt[t];
            }
            if (i + 1 < prof_count) {
                float gms = 0.0f;
                static_cast<void>(hipEventElapsedTime(&gms, prof_events[2 * i + 1], prof_events[2 * i + 2]));
                gap_sum += double(gms);
            }
        }
        float wall_ms = 0.0f;
        static_cast<void>(hipEventElapsedTime(&wall_ms, prof_events[0], prof_events[2 * prof_count - 1]));
        std::fprintf(stderr, "KERNEL_PROFILE_JSON:{\"pos\":%d,\"dispatches\":%d,\"wall_ms\":%.4f,\"gap_sum_ms\":%.4f,\"gaps\":%d,\"tags\":{",
            position, prof_count, double(wall_ms), gap_sum, prof_count - 1);
        for (int t = 0; t < ProfTagCount; ++t) {
            std::fprintf(stderr, "%s\"%s\":{\"ms\":%.4f,\"n\":%d}", t ? "," : "", kNames[t], sum[t], cnt[t]);
        }
        std::fprintf(stderr, "}}\n");
        std::fflush(stderr);
    }

    int ensure_wide() {
        if (wide) return hipSuccess;
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&wide), sizeof(WideScratch)));
        return hipMemset(wide, 0, sizeof(WideScratch));
    }

    int ensure_undo_rows() {
        if (undo_rows) return hipSuccess;
        return hipMalloc(reinterpret_cast<void **>(&undo_rows),
            size_t(draft_width) * visits * sizeof(UndoVisit));
    }

    ~inkling_session() {
        if (prof_events) {
            for (int i = 0; i < 2 * kProfMaxEvents; ++i) {
                if (prof_events[i]) static_cast<void>(hipEventDestroy(prof_events[i]));
            }
            delete[] prof_events;
        }
        for (auto & mode : graphs) {
            for (auto & entry : mode) {
                if (entry.graph) static_cast<void>(hipGraphExecDestroy(entry.graph));
            }
        }
        for (auto & entry : argmax_graphs) {
            if (entry.graph) static_cast<void>(hipGraphExecDestroy(entry.graph));
        }
        if (ctrl_router_q8_buf) static_cast<void>(hipFree(ctrl_router_q8_buf));
        if (fused_tail_table) static_cast<void>(hipFree(fused_tail_table));
        if (ffn_read_table) static_cast<void>(hipFree(ffn_read_table));
        if (next_read_table) static_cast<void>(hipFree(next_read_table));
        if (partial) static_cast<void>(hipFree(partial));
        if (wide) static_cast<void>(hipFree(wide));
        if (undo_rows) static_cast<void>(hipFree(undo_rows));
        if (history) static_cast<void>(hipFree(history));
        if (cache) static_cast<void>(hipFree(cache));
        if (prefill) static_cast<void>(hipFree(prefill));
        if (d_mega) static_cast<void>(hipFree(d_mega));
        if (scratch) static_cast<void>(hipFree(scratch));
    }

    int allocate() {
#if defined(_WIN32)
        char lq8_buf[8]{};
        size_t lq8_len = 0;
        const bool allow_local_q8 = (getenv_s(&lq8_len, lq8_buf, sizeof(lq8_buf), "INKLING_LOCAL_Q8") == 0) && lq8_buf[0] == '1';
#else
        const char * lq8_env = std::getenv("INKLING_LOCAL_Q8");
        const bool allow_local_q8 = lq8_env && lq8_env[0] == '1';
#endif
        const int local_cap = (allow_local_q8 && context >= kv_q8_page_tokens) ? kv_q8_page_tokens : std::min(context, window);
        size_t kv_elements = 0;
        for (int il = 0; il < visits; ++il) {
            const int ip = il < 24 ? il : 6 + (il - 24) % 12;
            slots.row[il].capacity = weights.layers[ip].windowed ? local_cap : context;
            kv_elements += size_t(slots.row[il].capacity) * 2 * kv_width;
        }
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&cache), kv_elements * sizeof(__half)));
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&history), size_t(visits) * history_width * sizeof(float)));
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&scratch), sizeof(Scratch)));
        RETURN_ON_ERROR(hipMemset(scratch, 0, sizeof(Scratch)));
        RETURN_ON_ERROR(inkling_experts_ensure_decode_scratch());
        const size_t chunks = std::max<size_t>(
            16,
            size_t((context + cache_chunk - 1) / cache_chunk) * waves);
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&partial), chunks * q_heads * partial_width * sizeof(float)));
        __half * ptr = cache;
        for (int il = 0; il < visits; ++il) {
            auto & slot = slots.row[il];
            slot.k = ptr;
            slot.v = ptr + size_t(slot.capacity) * kv_width;
            ptr = slot.v + size_t(slot.capacity) * kv_width;
            slot.history = history + size_t(il) * history_width;
        }
        RETURN_ON_ERROR(init_next_read_table());
#if defined(_WIN32)
        char ena_buf[8]{};
        size_t ena_len = 0;
        const bool enable_mega = (getenv_s(&ena_len, ena_buf, sizeof(ena_buf), "INKLING_ENABLE_MEGAKERNEL") == 0) && ena_buf[0] == '1';
        char dis_buf[8]{};
        size_t dis_len = 0;
        const bool disabled = (getenv_s(&dis_len, dis_buf, sizeof(dis_buf), "INKLING_DISABLE_MEGAKERNEL") == 0) && dis_buf[0] == '1';
        char req_buf[8]{};
        size_t req_len = 0;
        const bool require_mega = (getenv_s(&req_len, req_buf, sizeof(req_buf), "INKLING_REQUIRE_MEGAKERNEL") == 0) && req_buf[0] == '1';
#else
        const char * ena = std::getenv("INKLING_ENABLE_MEGAKERNEL");
        const bool enable_mega = ena && ena[0] == '1';
        const char * dis = std::getenv("INKLING_DISABLE_MEGAKERNEL");
        const bool disabled = dis && dis[0] == '1';
        const char * req = std::getenv("INKLING_REQUIRE_MEGAKERNEL");
        const bool require_mega = req && req[0] == '1';
#endif
        bool eligible = (enable_mega || require_mega) && !disabled && weights.repacked_dense && weights.f16_router && weights.f16_controls;
        for (int ip = 0; ip < 24 && eligible; ++ip) {
            const int q = weights.layers[ip].expert_quant;
            if (q != 120 && q != 108) eligible = false;
        }
        if (eligible) {
            int dev = 0, mps = 0, b0 = 0, b1 = 0;
            if (hipGetDevice(&dev) == hipSuccess
                    && hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess
                    && hipOccupancyMaxActiveBlocksPerMultiprocessor(&b0, megakernel_layers<false>, 256, 0) == hipSuccess
                    && hipOccupancyMaxActiveBlocksPerMultiprocessor(&b1, megakernel_layers<true>, 256, 0) == hipSuccess) {
                const int max_grid = mps * std::min(b0, b1);
                if (max_grid >= 108) {
                    mega_blocks = std::min(mega_grid, max_grid);
                    RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&d_mega), sizeof(MegaContext)));
                    const MegaContext h_mega{weights, slots, scratch, partial};
                    RETURN_ON_ERROR(hipMemcpy(d_mega, &h_mega, sizeof(MegaContext), hipMemcpyHostToDevice));
                    use_mega = true;
                }
            }
        }
        if (require_mega && !use_mega) return hipErrorNotSupported;
        // At position 0 every readable cache row is written before its first use.
        return hipSuccess;
    }

    ReadRows read_rows(const Scratch & s, int retained, const float * current) const {
        return retained_rows(s, retained, current);
    }

    int control(Scratch & s, int ip, int stage, bool need_f32 = false) {
        const auto & w = weights.layers[ip];
        const int core = ip - 6;
        if (weights.f16_controls) {
            const auto * down = reinterpret_cast<const _Float16 *>(weights.ctrl_down)
                + size_t(core) * 4 * 64 * 2 * width;
            float * out_f32 = (need_f32 || !weights.repacked_dense) ? s.input[0] : nullptr;
            _Float16 * out_f16 = (stage == 1 || need_f32) ? s.input_f16[0] : nullptr;
            InklingQ8Act * out_q8 = weights.repacked_dense ? s.input_q8[0] : nullptr;
            return inkling_loop_apply_decode_f16(stage, epsilon, s.input[0], s.input_f16[0], s.rms,
                s.msg_f16[core][0], s.msg_partial[core][0],
                down, w.ctrl_gain, w.ctrl_forget, w.ctrl_norm,
                need_f32 ? s.rank_state[0] : nullptr, s.rank_state_f16[0], s.merged[0], s.ctrl_sq[0],
                out_f32, out_f16, out_q8, s.done_ctrl, stream);
        }
        const auto * down = weights.ctrl_down + size_t(core) * 4 * 64 * 2 * width;
        return inkling_loop_apply_wide(1, stage, 0, epsilon, s.input[0], s.bank_norm[0],
            s.msg_coeff[core][0], s.msg_partial[core][0], down, w.ctrl_gain, w.ctrl_forget,
            w.ctrl_norm, s.rms, s.rank_state[0], s.merged[0], s.input[0], stream);
    }

    int attention_inputs(Scratch & s, int ip, bool looped, int retained, Projections & p,
            bool need_f32 = false, bool skip_attn_read = false) {
        const auto & w = weights.layers[ip];
        const bool local = w.windowed;
        const float * current = s.residual[0];
        const int streams = (looped || !local) ? 3 : 1;
        InklingQ8Act * q8_dst = (!looped && weights.repacked_dense) ? s.input_q8[0] : nullptr;
        const ReadRows rows = read_rows(s, retained, current);
        const float * gamma = looped ? nullptr : w.attn_norm;
        if (looped && fuse_loop_attn_read && weights.f16_controls && weights.repacked_dense && !need_f32) {
            if (!skip_attn_read && !(g_dec_skip_mask & 8)) {
                const int core = ip - 6;
                const auto * down = reinterpret_cast<const _Float16 *>(weights.ctrl_down)
                    + size_t(core) * 4 * 64 * 2 * width;
                const int mq = (w.attn_read && !local) ? 1 : 0;
                prof_start(ProfLoopAttnCtrl);
                const int rc = inkling_loop_attn_read_apply_decode_f16(
                    rows.row[0], rows.count > 1 ? rows.row[1] : rows.row[0],
                    rows.count > 2 ? rows.row[2] : rows.row[0],
                    rows.count > 3 ? rows.row[3] : rows.row[0],
                    rows.count > 4 ? rows.row[4] : rows.row[0],
                    rows.count, mq, w.attn_read, epsilon,
                    s.input[0], s.input_f16[0],
                    s.msg_f16[core][0], s.msg_partial[core][0],
                    down, w.ctrl_gain, w.ctrl_forget, w.ctrl_norm,
                    nullptr, s.rank_state_f16[0], s.merged[0], s.ctrl_sq[0],
                    nullptr, nullptr, s.input_q8[0], s.done_ctrl, stream);
                prof_stop();
                RETURN_ON_ERROR(rc);
            }
        } else {
            if (!skip_attn_read && !(g_dec_skip_mask & 128)) {
                prof_start(looped ? ProfLoopAttnCtrl : ProfDepth0);
                if (w.attn_read && !local) {
                    depth_read_decode_256<true><<<1, 256, 0, stream>>>(
                        rows, w.attn_read, gamma, streams, s.input[0],
                        looped ? s.input_f16[0] : nullptr, q8_dst, looped ? s.rms : nullptr);
                } else {
                    depth_read_decode_256<false><<<1, 256, 0, stream>>>(
                        rows, w.attn_read, gamma, streams, s.input[0],
                        looped ? s.input_f16[0] : nullptr, q8_dst, looped ? s.rms : nullptr);
                }
                prof_stop();
                RETURN_ON_ERROR(last_error());
            }
            if (looped && !(g_dec_skip_mask & 8)) {
                prof_start(ProfLoopAttnCtrl);
                const int rc = control(s, ip, 0, need_f32);
                prof_stop();
                RETURN_ON_ERROR(rc);
            }
        }
        const int kv_idx = (local && !looped) ? 0 : 1;
        const int v_idx = (local && !looped) ? 0 : 2;
        const float * k_input = s.input[kv_idx];
        const float * v_input = s.input[v_idx];
        const InklingQ8Act * q_q8 = s.input_q8[0];
        const InklingQ8Act * k_q8 = s.input_q8[kv_idx];
        const InklingQ8Act * v_q8 = s.input_q8[v_idx];
        p.add(w.q, s.input[0], s.q, width, q_width, 0, nullptr, q_q8);
        p.add(w.k, k_input, s.k, width, kv_width, 0, nullptr, k_q8);
        p.add(w.v, v_input, s.v, width, kv_width, 0, nullptr, v_q8);
        p.add(w.rel, s.input[0], s.r, width, q_heads * rel_width, 0, nullptr, q_q8);
        p.add(w.sink, s.input[0], s.sink, width, q_heads, 0, nullptr, q_q8);
        p.add(w.gate, s.input[0], s.gate, width, q_width, 0, nullptr, q_q8);
        if (!local) {
            p.add(w.k_dyn, k_input, s.k_taps, width, kv_heads * 4, 0, nullptr, k_q8);
            p.add(w.v_dyn, v_input, s.v_taps, width, kv_heads * 4, 0, nullptr, v_q8);
        }
        return hipSuccess;
    }

    int mark(StepMarkers * profile, int il, Phase phase) {
        return profile ? hipEventRecord(profile->visit[il][phase], stream) : hipSuccess;
    }

    static int get_local_chunk_cfg() {
        static const int cfg = []() {
#if defined(_WIN32)
            char env[16]{};
            size_t len = 0;
            if (getenv_s(&len, env, sizeof(env), "INKLING_LOCAL_CHUNK") == 0 && env[0] && std::atoi(env) == 64) {
                return decode_chunk_short;
            }
#else
            const char * env = std::getenv("INKLING_LOCAL_CHUNK");
            if (env && std::atoi(env) == 64) return decode_chunk_short;
#endif
            return decode_chunk_long;
        }();
        return cfg;
    }

    int attention(Scratch & s, int il, int ip, InputStep step, int global_chunks, int chunk_size,
            UndoVisit * undo, bool kv_prepared = false, StepMarkers * profile = nullptr,
            bool need_f32_out = true) {
        const int local_chunk_cfg = get_local_chunk_cfg();
        const auto & w = weights.layers[ip];
        const Slot & slot = slots.row[il];
        const bool local = w.windowed;
        RETURN_ON_ERROR(mark(profile, il, cache_ready));
        const int host_pos = step.device ? this->position : step.immediate.position;
        const bool use_q8 = (slot.capacity >= kv_q8_page_tokens && (slot.capacity & (kv_q8_page_tokens - 1)) == 0)
            && (host_pos >= kv_q8_f16_rows);
        const int eff_chunk_size = local ? std::min(chunk_size, local_chunk_cfg) : chunk_size;
        const int scale = chunk_size / eff_chunk_size;
        const int local_max_chunks = (window / eff_chunk_size) + (use_q8 ? 1 : 0);
        const int chunks = local ? std::min(global_chunks * scale + (use_q8 ? 1 : 0), local_max_chunks) : global_chunks;
        float * out_f32 = need_f32_out ? s.attention : nullptr;
        InklingQ8Act * attn_q8_dst = weights.repacked_dense ? s.attn_q8 : nullptr;
        const float * k_dyn = local ? nullptr : s.k_taps;
        const float * v_dyn = local ? nullptr : s.v_taps;
        const bool use_split_384 = local || (chunks <= 16);
        auto launch_split = [&](auto chunk_tag) {
            constexpr int CS = decltype(chunk_tag)::value;
            if (use_split_384) {
                if (use_q8) {
                    attend_decode_gqa_split_384<CS, true><<<dim3(kv_heads, chunks), 384, 0, stream>>>(
                        s.q, s.r, w.q_clip, w.rel_clip, w.rel_bias, s.sink, s.gate, s.k, s.v,
                        w.k_conv, w.v_conv, k_dyn, v_dyn, slot, step, local, !kv_prepared, undo,
                        partial, out_f32, attn_q8_dst, s.done_attn);
                } else {
                    attend_decode_gqa_split_384<CS, false><<<dim3(kv_heads, chunks), 384, 0, stream>>>(
                        s.q, s.r, w.q_clip, w.rel_clip, w.rel_bias, s.sink, s.gate, s.k, s.v,
                        w.k_conv, w.v_conv, k_dyn, v_dyn, slot, step, local, !kv_prepared, undo,
                        partial, out_f32, attn_q8_dst, s.done_attn);
                }
            } else {
                if (use_q8) {
                    attend_decode_gqa_split<CS, true><<<dim3(kv_heads, chunks), 256, 0, stream>>>(
                        s.q, s.r, w.q_clip, w.rel_clip, w.rel_bias, s.sink, s.gate, s.k, s.v,
                        w.k_conv, w.v_conv, k_dyn, v_dyn, slot, step, local, !kv_prepared, undo,
                        partial, out_f32, attn_q8_dst, s.done_attn);
                } else {
                    attend_decode_gqa_split<CS, false><<<dim3(kv_heads, chunks), 256, 0, stream>>>(
                        s.q, s.r, w.q_clip, w.rel_clip, w.rel_bias, s.sink, s.gate, s.k, s.v,
                        w.k_conv, w.v_conv, k_dyn, v_dyn, slot, step, local, !kv_prepared, undo,
                        partial, out_f32, attn_q8_dst, s.done_attn);
                }
            }
        };
        if (chunks <= 1) {
            attend_decode_gqa_single<<<kv_heads, 384, 0, stream>>>(
                s.q, s.r, w.q_clip, w.rel_clip, w.rel_bias, s.sink, s.gate, s.k, s.v,
                w.k_conv, w.v_conv, k_dyn, v_dyn, slot, step, local, !kv_prepared, undo,
                out_f32, attn_q8_dst);
        } else if (eff_chunk_size == decode_chunk_short) {
            launch_split(std::integral_constant<int, decode_chunk_short>{});
        } else if (eff_chunk_size == decode_chunk_long) {
            launch_split(std::integral_constant<int, decode_chunk_long>{});
        } else if (eff_chunk_size == decode_chunk_vlong) {
            launch_split(std::integral_constant<int, decode_chunk_vlong>{});
        } else if (eff_chunk_size == decode_chunk_xlong) {
            launch_split(std::integral_constant<int, decode_chunk_xlong>{});
        } else {
            launch_split(std::integral_constant<int, decode_chunk_xxlong>{});
        }
        return last_error();
    }

    int ffn_inputs(Scratch & s, int il, int ip, bool looped, int retained, InputStep step, UndoVisit * undo) {
        const auto & w = weights.layers[ip];
        const Slot & slot = slots.row[il];
        float * current = s.residual[0];
        float * next = s.residual[1];
        const bool new_block = ip % 6 == 0;
        const int retained_after = retained + (new_block ? 1 : 0);
        const ReadRows rows = read_rows(s, retained_after, next);
        float * block_dst = new_block ? s.blocks[retained] : nullptr;
        attn_tail_and_ffn_read_decode<<<1, block, 0, stream>>>(
            rows, new_block, current, block_dst,
            s.attn_out, w.attn_conv, slot.history + 6 * kv_width, next,
            undo ? undo->attn_conv : nullptr, step,
            w.ffn_read, looped ? nullptr : w.ffn_norm,
            s.input[0], s.input_f16[0], (!looped && weights.repacked_dense) ? s.input_q8[0] : nullptr, s.rms);
        RETURN_ON_ERROR(last_error());
        if (looped) RETURN_ON_ERROR(control(s, ip, 1, true));
        return hipSuccess;
    }

    int finish_layer(Scratch & s, int il, int ip, InputStep step, const float * moe, UndoVisit * undo,
                     float * trace) {
        const Slot & slot = slots.row[il];
        post_conv<<<width / block, block, 0, stream>>>(moe, weights.layers[ip].ffn_conv,
            slot.history + 6 * kv_width + 3 * width, step, s.residual[1], s.residual[0],
            undo ? undo->ffn_conv : nullptr);
        RETURN_ON_ERROR(last_error());
        if (trace) {
            RETURN_ON_ERROR(hipMemcpyAsync(trace + size_t(il) * width, s.residual[0],
                width * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        return hipSuccess;
    }

    int launch_shared(int count, MultiProjection p) {
        const int groups = p.rows[0].blocks;
        if (weights.repacked_dense) {
            const int tiles = p.rows[0].tile16_blocks;
            switch (count) {
                case 2: gemv_shared_tile16<2><<<tiles, block, 0, stream>>>(p); break;
                case 3: gemv_shared_tile16<3><<<tiles, block, 0, stream>>>(p); break;
                case 4: gemv_shared_tile16<4><<<tiles, block, 0, stream>>>(p); break;
                default: return hipErrorInvalidValue;
            }
        } else {
            switch (count) {
                case 2: gemv_shared<2, false><<<groups, block, 0, stream>>>(p); break;
                case 3: gemv_shared<3, false><<<groups, block, 0, stream>>>(p); break;
                case 4: gemv_shared<4, false><<<groups, block, 0, stream>>>(p); break;
                default: return hipErrorInvalidValue;
            }
        }
        return last_error();
    }

    inkling_moe_markers mark_moe(StepMarkers * profile, int il) {
        if (!profile) return {};
        auto & visit = profile->visit[il];
        return {visit[routed], visit[gate_ready], visit[down_ready]};
    }

    int launch_gemv(const Projections & p) {
        if (weights.repacked_dense) {
            if (p.op[0].x_q8) {
                if (use_qkv_ks4) {
                    gemv_batch_tile16_q8<4><<<p.tile16_blocks, 128, 0, stream>>>(p);
                } else {
                    gemv_batch_tile16_q8<8><<<p.tile16_blocks, 256, 0, stream>>>(p);
                }
            } else {
                gemv_batch_tile16<<<p.tile16_blocks, block, 0, stream>>>(p);
            }
        } else {
            gemv_batch<false><<<p.blocks, block, 0, stream>>>(p);
        }
        return last_error();
    }

    void fill_next_read(Scratch & s, int next_ip, bool next_looped, int retained_after,
            bool is_head, bool is_ip5, inkling_next_read & nr) const {
        nr = {};
        const ReadRows n_rows = read_rows(s, retained_after, s.residual[0]);
        for (int i = 0; i < n_rows.count; ++i) nr.rows[i] = n_rows.row[i];
        nr.row_count = n_rows.count;
        nr.epsilon = epsilon;
        nr.done_counter = s.done_down;
        nr.down_partials = s.dr_sq[0];
        nr.done_tile = s.done_down_tile;
        if (is_head) {
            nr.multi_query = 0;
            nr.out_streams = 1;
            nr.query = weights.head_read;
            nr.gamma = weights.head_norm;
            nr.out_f32 = nullptr;
            nr.out_f16 = nullptr;
            nr.out_q8 = s.input_q8[0];
            nr.out_rms = nullptr;
            return;
        }
        const auto & nw = weights.layers[next_ip];
        const bool n_local = nw.windowed;
        nr.multi_query = (nw.attn_read && !n_local) ? 1 : 0;
        nr.out_streams = (next_looped || !n_local) ? 3 : 1;
        nr.query = nw.attn_read;
        nr.gamma = next_looped ? nullptr : nw.attn_norm;
        if (next_looped) {
            nr.out_f32 = s.input[0];
            nr.out_f16 = s.input_f16[0];
            nr.out_q8 = nullptr;
            nr.out_rms = s.rms;
        } else {
            nr.out_f32 = weights.repacked_dense ? nullptr : s.input[0];
            nr.out_f16 = nullptr;
            nr.out_q8 = s.input_q8[0];
            nr.out_rms = nullptr;
        }
        nr.prelude_copy = is_ip5 ? s.prelude : nullptr;
    }

    void populate_next_read(Scratch & s, int ip, int retained_after, bool want_head_q8,
            inkling_next_read & nr, bool & has_next) const {
        nr = {};
        has_next = false;
        if (ip == 23) {
            if (!want_head_q8 || !weights.repacked_head) return;
            fill_next_read(s, 23, false, retained_after, true, false, nr);
            has_next = true;
            return;
        }
        fill_next_read(s, ip + 1, false, retained_after, false, ip == 5, nr);
        has_next = true;
    }

    int layer(int il, int ip, bool looped, int & retained, float * trace, InputStep step,
            int global_chunks, int chunk_size, StepMarkers * profile, bool skip_attn_read = false,
            bool want_head_q8 = false, bool * fused_next_out = nullptr, bool use_dev_next = true) {
        const auto & w = weights.layers[ip];
        auto & s = *scratch;
        UndoVisit * undo = draft_start >= 0 ? undo_rows + (position - draft_start) * visits + il : nullptr;
        RETURN_ON_ERROR(mark(profile, il, visit_start));
        const int wh = want_head_q8 ? 1 : 0;
        const bool fused_ok = use_fused_tail && !trace && !profile && !undo && use_dev_next
            && fused_tail_table
            && ((g_dec_skip_mask & ~(1 | 2 | 8 | 256 | 1024 | 2048)) == 0)
            && (w.expert_quant == 120 || w.expert_quant == 108);
        if (fused_next_out) *fused_next_out = false;
        Projections p{};
        RETURN_ON_ERROR(attention_inputs(s, ip, looped, retained, p, !weights.repacked_dense,
            skip_attn_read));
        RETURN_ON_ERROR(mark(profile, il, inputs_ready));
        bool router_fused = false;
        if (weights.repacked_dense) {
            if (!(g_dec_skip_mask & 1)) {
                prof_start(ProfQkv);
                const int rc = launch_gemv(p);
                prof_stop();
                RETURN_ON_ERROR(rc);
            }
            RETURN_ON_ERROR(mark(profile, il, qkv_ready));
            if (!(g_dec_skip_mask & 2)) {
                prof_start(w.windowed ? ProfAttnLocal : ProfAttnGlobal);
                const int rc = attention(s, il, ip, step, global_chunks, chunk_size, undo, false, profile, false);
                prof_stop();
                RETURN_ON_ERROR(rc);
            }
            RETURN_ON_ERROR(mark(profile, il, scan_ready));
            if (fused_ok) {
                const int nm = next_mode_table[wh][il];
                const FusedTailDesc * d_ft = fused_tail_table + wh * visits + il;
                auto launch_plain = [&](auto tag) {
                    using T = decltype(tag);
                    if (nm == 1) {
                        fused_o_ffn_moe_next_decode<T, 1><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                    } else if (nm == 0) {
                        fused_o_ffn_moe_next_decode<T, 0><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                    } else {
                        fused_o_ffn_moe_next_decode<T, -1><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                    }
                };
                auto launch_moe = [&](auto tag) {
                    using T = decltype(tag);
                    if (nm == 1) {
                        fused_moe_gu_down_next_decode<T, 1><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                    } else if (nm == 0) {
                        fused_moe_gu_down_next_decode<T, 0><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                    } else {
                        fused_moe_gu_down_next_decode<T, -1><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                    }
                };
                if (!looped) {
                    if (!(g_dec_skip_mask & 1024)) {
                        prof_start(ProfTailPlain);
                        if (w.expert_quant == 120) launch_plain(MegaIQ4Tile16{});
                        else launch_plain(Q8Tile16{});
                        prof_stop();
                        RETURN_ON_ERROR(last_error());
                    }
                    retained += ip % 6 == 0;
                    if (fused_next_out) *fused_next_out = (nm >= 0);
                    return hipSuccess;
                }
                if (use_fused_loop_tail) {
                    auto launch_loop = [&](auto tag) {
                        using T = decltype(tag);
                        if (nm == 3) {
                            fused_loop_o_ffn_moe_next_decode<T, 3><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                        } else if (nm == 2) {
                            fused_loop_o_ffn_moe_next_decode<T, 2><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                        } else if (nm == 1) {
                            fused_loop_o_ffn_moe_next_decode<T, 1><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                        } else if (nm == 0) {
                            fused_loop_o_ffn_moe_next_decode<T, 0><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                        } else {
                            fused_loop_o_ffn_moe_next_decode<T, -1><<<fused_grid, 256, 0, stream>>>(d_ft, step);
                        }
                    };
                    if (!(g_dec_skip_mask & 2048)) {
                        prof_start(ProfLoopMoe);
                        if (w.expert_quant == 120) launch_loop(MegaIQ4Tile16{});
                        else launch_loop(Q8Tile16{});
                        prof_stop();
                        RETURN_ON_ERROR(last_error());
                    }
                    retained += ip % 6 == 0;
                    if (fused_next_out) *fused_next_out = (nm >= 0);
                    return hipSuccess;
                }
                const bool new_block = ip % 6 == 0;
                const int retained_after = retained + (new_block ? 1 : 0);
                if (!(g_dec_skip_mask & 2048)) {
                    prof_start(ProfLoopWo);
                    gemv_o_144_post_conv_decode<<<fused_grid, 256, 0, stream>>>(d_ft, step);
                    prof_stop();
                    RETURN_ON_ERROR(last_error());
                    const ReadRows fr = read_rows(s, retained_after, s.residual[1]);
                    const int core = ip - 6;
                    const auto * down = reinterpret_cast<const _Float16 *>(weights.ctrl_down)
                        + size_t(core) * 4 * 64 * 2 * width;
                    const void * r_f16 = (g_dec_skip_mask & 16) ? nullptr : w.router;
                    prof_start(ProfLoopFfnCtrl);
                    const int rc_ctrl = inkling_loop_ffn_read_apply_router_decode_f16(
                        fr.row[0], fr.count > 1 ? fr.row[1] : fr.row[0],
                        fr.count > 2 ? fr.row[2] : fr.row[0],
                        fr.count > 3 ? fr.row[3] : fr.row[0],
                        fr.count > 4 ? fr.row[4] : fr.row[0],
                        fr.count, w.ffn_read, epsilon,
                        s.msg_f16[core][0], s.msg_partial[core][0],
                        down, w.ctrl_gain, w.ctrl_forget, w.ctrl_norm,
                        nullptr, s.rank_state_f16[0], s.merged[0], s.ctrl_sq[0],
                        nullptr, s.input_f16[0], s.input_q8[0],
                        r_f16, w.router_bias, s.router_logits, s.groups, s.weights, s.done_router,
                        s.done_ctrl, stream);
                    prof_stop();
                    RETURN_ON_ERROR(rc_ctrl);
                    prof_start(ProfLoopMoe);
                    if (w.expert_quant == 120) launch_moe(MegaIQ4Tile16{});
                    else launch_moe(Q8Tile16{});
                    prof_stop();
                    RETURN_ON_ERROR(last_error());
                }
                retained = retained_after;
                if (fused_next_out) *fused_next_out = (nm >= 0);
                return hipSuccess;
            }
            float * current = s.residual[0];
            float * next = s.residual[1];
            const bool new_block = ip % 6 == 0;
            const int retained_after = retained + (new_block ? 1 : 0);
            const ReadRows rows = read_rows(s, retained_after, next);
            float * block_dst = new_block ? s.blocks[retained] : nullptr;
            const bool fuse_ffn_o = !looped && weights.f16_controls && w.expert_quant >= 100
                && weights.f16_router && ffn_read_table != nullptr && !(g_dec_skip_mask & 512);
            if (fuse_ffn_o) {
                const bool do_r = !(g_dec_skip_mask & 16);
                router_fused = true;
                if (!(g_dec_skip_mask & 4)) {
                    if (72 <= max_resident_o_decode_128()) {
                        gemv_o_split8_post_conv_decode<true><<<dim3(width / 32, 8), 128, 0, stream>>>(
                            static_cast<const Q8Tile16 *>(w.o), s.attn_q8,
                            new_block, current, block_dst,
                            w.attn_conv, slots.row[il].history + 6 * kv_width, next,
                            undo ? undo->attn_conv : nullptr, step,
                            s.o_partials, s.done_o_tile,
                            ffn_read_table + il, do_r);
                    } else {
                        gemv_o_post_conv_decode<16, true><<<width / 32, 1024, 0, stream>>>(
                            static_cast<const Q8Tile16 *>(w.o), s.attn_q8,
                            new_block, current, block_dst,
                            w.attn_conv, slots.row[il].history + 6 * kv_width, next,
                            undo ? undo->attn_conv : nullptr, step,
                            ffn_read_table + il, do_r);
                    }
                    RETURN_ON_ERROR(last_error());
                }
                RETURN_ON_ERROR(mark(profile, il, attn_out_ready));
            } else {
                if (!(g_dec_skip_mask & 4)) {
                    gemv_o_split8_post_conv_decode<false><<<dim3(width / 32, 8), 128, 0, stream>>>(
                        static_cast<const Q8Tile16 *>(w.o), s.attn_q8,
                        new_block, current, block_dst,
                        w.attn_conv, slots.row[il].history + 6 * kv_width, next,
                        undo ? undo->attn_conv : nullptr, step,
                        s.o_partials, s.done_o_tile,
                        nullptr, false);
                    RETURN_ON_ERROR(last_error());
                }
                RETURN_ON_ERROR(mark(profile, il, attn_out_ready));
                if (looped && weights.f16_controls && w.expert_quant >= 100 && weights.f16_router) {
                    router_fused = true;
                    if (!(g_dec_skip_mask & 8)) {
                        const int core = ip - 6;
                        const auto * down = reinterpret_cast<const _Float16 *>(weights.ctrl_down)
                            + size_t(core) * 4 * 64 * 2 * width;
                        const void * r_f16 = (g_dec_skip_mask & 16) ? nullptr : w.router;
                        RETURN_ON_ERROR(inkling_loop_ffn_read_apply_router_decode_f16(
                            rows.row[0], rows.count > 1 ? rows.row[1] : rows.row[0],
                            rows.count > 2 ? rows.row[2] : rows.row[0],
                            rows.count > 3 ? rows.row[3] : rows.row[0],
                            rows.count > 4 ? rows.row[4] : rows.row[0],
                            rows.count, w.ffn_read, epsilon,
                            s.msg_f16[core][0], s.msg_partial[core][0],
                            down, w.ctrl_gain, w.ctrl_forget, w.ctrl_norm,
                            nullptr, s.rank_state_f16[0], s.merged[0], s.ctrl_sq[0],
                            nullptr, s.input_f16[0], s.input_q8[0],
                            r_f16, w.router_bias, s.router_logits, s.groups, s.weights, s.done_router,
                            s.done_ctrl, stream));
                    }
                } else if (!(g_dec_skip_mask & 512)) {
                    float * ffn_out_f32 = (looped || !weights.f16_router || w.expert_quant < 100) ? s.input[3] : nullptr;
                    depth_read_decode_256<false><<<1, 256, 0, stream>>>(
                        rows, w.ffn_read, looped ? nullptr : w.ffn_norm, 1,
                        ffn_out_f32, s.input_f16[3],
                        !looped ? s.input_q8[3] : nullptr, looped ? (s.rms + 3) : nullptr);
                    RETURN_ON_ERROR(last_error());
                    if (looped && !(g_dec_skip_mask & 8)) RETURN_ON_ERROR(control(s, ip, 1, false));
                }
            }
        } else {
            RETURN_ON_ERROR(launch_gemv(p));
            RETURN_ON_ERROR(mark(profile, il, qkv_ready));
            RETURN_ON_ERROR(attention(s, il, ip, step, global_chunks, chunk_size, undo, false, profile));
            RETURN_ON_ERROR(mark(profile, il, scan_ready));
            Projections o{};
            o.add(w.o, s.attention, s.attn_out, q_width, width, 0, nullptr, nullptr);
            RETURN_ON_ERROR(launch_gemv(o));
            RETURN_ON_ERROR(mark(profile, il, attn_out_ready));
            RETURN_ON_ERROR(ffn_inputs(s, il, ip, looped, retained, step, undo));
        }
        retained += ip % 6 == 0;
        RETURN_ON_ERROR(mark(profile, il, ffn_ready));
        const auto moe = mark_moe(profile, il);
        bool fused_next = false;
        if (weights.repacked_dense && weights.f16_router && w.expert_quant >= 100) {
            if (use_dev_next && next_read_table) {
                const int wh = want_head_q8 ? 1 : 0;
                const int raw_nm = next_mode_table[wh][il];
                const int nm = (raw_nm <= 1) ? raw_nm : -1;
                fused_next = (nm >= 0);
                RETURN_ON_ERROR(inkling_moe_decode_q8_dev(w.expert_quant, w.gate_up, w.down,
                    s.input_f16[3], s.input_q8[3], router_fused ? nullptr : w.router,
                    w.router_bias, s.router_logits,
                    s.groups, s.hidden_q8, s.weights, w.ffn_conv,
                    slots.row[il].history + 6 * kv_width + 3 * width, s.residual[1], s.residual[0],
                    undo ? undo->ffn_conv : nullptr, step.device ? &step.device->position : nullptr,
                    step.immediate.position, s.done_router,
                    fused_next ? (next_read_table + wh * visits + il) : nullptr, nm,
                    profile ? &moe : nullptr, stream));
            } else {
                inkling_next_read nr{};
                const bool before_prepare = (il == 17 || il == 35);
                if (!before_prepare) {
                    if (ip == 23 || ip < 6 || ip >= 18 || il == 47 || !looped) {
                        const int next_ip = (il == 47) ? 18 : ((ip == 23) ? 23 : (ip + 1));
                        const bool next_looped = (il < 47) && looped;
                        populate_next_read(s, ip, retained, want_head_q8, nr, fused_next);
                        if (fused_next && ip != 23) {
                            fill_next_read(s, next_ip, next_looped, retained, false, ip == 5, nr);
                        }
                    } else {
                        fill_next_read(s, ip + 1, true, retained, false, false, nr);
                        fused_next = true;
                    }
                }
                if (!fused_next) nr.done_counter = nullptr;
                nr.down_partials = nullptr;
                nr.done_tile = nullptr;
                RETURN_ON_ERROR(inkling_moe_decode_q8_ex(w.expert_quant, w.gate_up, w.down,
                    s.input_f16[3], s.input_q8[3], w.router, w.router_bias, s.router_logits,
                    s.groups, s.hidden_q8, s.weights, w.ffn_conv,
                    slots.row[il].history + 6 * kv_width + 3 * width, s.residual[1], s.residual[0],
                    undo ? undo->ffn_conv : nullptr, step.device ? &step.device->position : nullptr,
                    step.immediate.position, s.done_router, &nr,
                    profile ? &moe : nullptr, stream));
            }
            RETURN_ON_ERROR(mark(profile, il, moe_ready));
            if (trace) {
                RETURN_ON_ERROR(hipMemcpyAsync(trace + size_t(il) * width, s.residual[0],
                    width * sizeof(float), hipMemcpyDeviceToDevice, stream));
            }
        } else {
            RETURN_ON_ERROR(inkling_moe_forward_profiled_ex(w.expert_quant, 1, w.gate_up, w.down, s.input[3],
                w.router, weights.f16_router, w.router_bias, s.router_logits, s.groups, s.hidden, s.contributions,
                s.weights, s.moe_out, profile ? &moe : nullptr, stream));
            RETURN_ON_ERROR(mark(profile, il, moe_ready));
            RETURN_ON_ERROR(finish_layer(s, il, ip, step, s.moe_out, undo, trace));
        }
        if (fused_next_out) *fused_next_out = fused_next;
        return mark(profile, il, visit_end);
    }

    int prefill_layer(int il, int ip, bool looped, int & retained, const InputStep * steps, int count,
            float * trace, StepMarkers * profile) {
        const auto & w = weights.layers[ip];
        auto & batch = *prefill;
        RETURN_ON_ERROR(mark(profile, il, visit_start));
        MultiProjection input{};
        for (int t = 0; t < count; ++t) {
            RETURN_ON_ERROR(attention_inputs(batch.tokens[t], ip, looped, retained, input.rows[t], true));
        }
        RETURN_ON_ERROR(mark(profile, il, inputs_ready));
        RETURN_ON_ERROR(launch_shared(count, input));
        RETURN_ON_ERROR(mark(profile, il, qkv_ready));
        MultiProjection output{};
        // Each token sees the KV rows written by the preceding tokens in this visit.
        for (int t = 0; t < count; ++t) {
            auto & s = batch.tokens[t];
            const DecodeAttendPlan ap = plan_decode_attend(steps[t].immediate.position);
            RETURN_ON_ERROR(attention(s, il, ip, steps[t], ap.chunks, ap.chunk_size, nullptr, false));
            output.rows[t].add(w.o, s.attention, s.attn_out, q_width, width);
        }
        RETURN_ON_ERROR(mark(profile, il, scan_ready));
        RETURN_ON_ERROR(launch_shared(count, output));
        RETURN_ON_ERROR(mark(profile, il, attn_out_ready));
        ReadRows reads{};
        for (int t = 0; t < count; ++t) {
            auto & s = batch.tokens[t];
            RETURN_ON_ERROR(ffn_inputs(s, il, ip, looped, retained, steps[t], nullptr));
            reads.row[t] = s.input[3];
        }
        retained += ip % 6 == 0;
        pack_ffn<<<dim3(width / block, count), block, 0, stream>>>(reads, batch.inputs[0]);
        RETURN_ON_ERROR(last_error());
        RETURN_ON_ERROR(mark(profile, il, ffn_ready));
        const auto moe = mark_moe(profile, il);
        RETURN_ON_ERROR(inkling_moe_forward_profiled_ex(w.expert_quant, count, w.gate_up, w.down, batch.inputs[0],
            w.router, weights.f16_router, w.router_bias, batch.router[0], batch.groups, batch.hidden,
            batch.contributions, batch.coefficients, batch.outputs[0], profile ? &moe : nullptr, stream));
        RETURN_ON_ERROR(mark(profile, il, moe_ready));
        for (int t = 0; t < count; ++t) {
            RETURN_ON_ERROR(finish_layer(batch.tokens[t], il, ip, steps[t], batch.outputs[t], nullptr,
                trace ? trace + size_t(t) * visits * width : nullptr));
        }
        RETURN_ON_ERROR(mark(profile, il, visit_end));
        // Bound submission depth on Windows. A four-position group contains
        // several times as many operations as the single-token path.
        if ((ip + 1) % 6 == 0) RETURN_ON_ERROR(hipStreamSynchronize(stream));
        return hipSuccess;
    }

    int initialize_token(Scratch & s, InputStep step) {
        prof_start(ProfEmbed);
        embed<<<1, block, 0, stream>>>(static_cast<const Q8 *>(weights.embedding), step, weights.embedding_norm,
            s.residual[0]);
        prof_stop();
        return last_error();
    }

    int retain_prelude(Scratch & s) {
        return hipMemcpyAsync(s.prelude, s.residual[0], width * sizeof(float), hipMemcpyDeviceToDevice, stream);
    }

    int prepare_pass(Scratch & s) {
        if (g_dec_skip_mask & 8) return hipSuccess;
        prof_start(ProfPrepPass);
        prepare_pass_bank_decode<<<2, 256, 0, stream>>>(
            s.blocks[2], s.residual[0], s.prelude, s.residual[0], s.bank_norm[0], s.bank_norm_f16[0]);
        prof_stop();
        RETURN_ON_ERROR(last_error());
        if (weights.f16_controls) {
            prof_start(ProfPrepPass);
            const int rc = inkling_loop_prepare_decode_f16(12, s.bank_norm[0], s.bank_norm_f16[0],
                weights.ctrl_query, weights.ctrl_down, s.msg_coeff[0][0], s.msg_scale[0],
                s.msg_f16[0][0], s.msg_partial[0][0], stream);
            prof_stop();
            return rc;
        }
        prof_start(ProfPrepPass);
        const int rc = inkling_loop_prepare_wide(1, 12, 0, s.bank_norm[0], weights.ctrl_query,
            weights.ctrl_down, s.msg_coeff[0][0], s.msg_scale[0], s.msg_partial[0][0], stream);
        prof_stop();
        return rc;
    }

    int write_logits(Scratch & s, int retained, float * logits, bool skip_head_read = false) {
        if (weights.repacked_head) {
            if (!skip_head_read) {
                depth_read_decode_256<false><<<1, 256, 0, stream>>>(read_rows(s, retained, s.residual[0]),
                    weights.head_read, weights.head_norm, 1, s.input[0], nullptr, s.input_q8[0], nullptr);
                RETURN_ON_ERROR(last_error());
            }
            lm_head_tile16_q8<<<(vocabulary + 15) / 16, block, 0, stream>>>(
                static_cast<const Q8Tile16 *>(weights.head), s.input_q8[0], logits);
        } else {
            depth_read<<<1, block, 0, stream>>>(read_rows(s, retained, s.residual[0]), weights.head_read, 1,
                weights.head_norm, s.input[0]);
            RETURN_ON_ERROR(last_error());
            lm_head<<<(vocabulary + waves - 1) / waves, block, 0, stream>>>(
                static_cast<const Q8 *>(weights.head), s.input[0], logits);
        }
        return last_error();
    }

    int write_logits_argmax(Scratch & s, int retained, int32_t * out_token, float * logits, bool skip_head_read = false) {
        if (g_dec_skip_mask & 256) return hipSuccess;
        if (weights.repacked_head) {
            if (!skip_head_read && !(g_dec_skip_mask & 128)) {
                prof_start(ProfHead);
                depth_read_decode_256<false><<<1, 256, 0, stream>>>(read_rows(s, retained, s.residual[0]),
                    weights.head_read, weights.head_norm, 1, s.input[0], nullptr, s.input_q8[0], nullptr);
                prof_stop();
                RETURN_ON_ERROR(last_error());
            }
            prof_start(ProfHead);
            if (logits) {
                lm_head_tile16_q8_argmax<true, 4><<<argmax_blocks, 128, 0, stream>>>(
                    static_cast<const Q8Tile16 *>(weights.head), s.input_q8[0], logits,
                    s.argmax_val, s.argmax_idx, out_token, s.done_o);
            } else {
                lm_head_tile16_q8_argmax<false, 4><<<argmax_blocks, 128, 0, stream>>>(
                    static_cast<const Q8Tile16 *>(weights.head), s.input_q8[0], nullptr,
                    s.argmax_val, s.argmax_idx, out_token, s.done_o);
            }
            prof_stop();
            return last_error();
        } else {
            depth_read<<<1, block, 0, stream>>>(read_rows(s, retained, s.residual[0]), weights.head_read, 1,
                weights.head_norm, s.input[0]);
            RETURN_ON_ERROR(last_error());
            lm_head_raw_argmax<<<argmax_blocks, block, 0, stream>>>(
                static_cast<const Q8 *>(weights.head), s.input[0], logits,
                s.argmax_val, s.argmax_idx);
            RETURN_ON_ERROR(last_error());
            reduce_argmax_blocks<<<1, 256, 0, stream>>>(s.argmax_val, s.argmax_idx, argmax_blocks, out_token);
            return last_error();
        }
    }

    // Both execution widths share the physical-layer/slot schedule.
    template<class Layer, class Prepare>
    int traverse(Layer run_layer, Prepare run_prepare, int max_passes = 3) {
        int retained = 0;
        for (int ip = 0; ip < 6; ++ip) RETURN_ON_ERROR(run_layer(ip, ip, false, retained));
        RETURN_ON_ERROR(run_prepare(false));
        for (int pass = 0; pass < max_passes; ++pass) {
            if (pass > 0) {
                RETURN_ON_ERROR(run_prepare(true));
                retained = 1;
            }
            for (int ip = 6; ip < 18; ++ip) {
                const int il = pass == 0 ? ip : 24 + (pass - 1) * 12 + (ip - 6);
                RETURN_ON_ERROR(run_layer(il, ip, pass > 0, retained));
            }
        }
        for (int ip = 18; ip < 24; ++ip) RETURN_ON_ERROR(run_layer(ip, ip, false, retained));
        return hipSuccess;
    }

    int init_next_read_table() {
#if defined(_WIN32)
        char fla_buf[8]{};
        size_t fla_len = 0;
        fuse_loop_attn_read = !((getenv_s(&fla_len, fla_buf, sizeof(fla_buf), "INKLING_FUSE_LOOP_ATTN_READ") == 0) && fla_buf[0] == '0')
            && weights.repacked_dense && weights.f16_controls;
        char ft_buf[8]{};
        size_t ft_len = 0;
        const bool enable_fused_tail = !((getenv_s(&ft_len, ft_buf, sizeof(ft_buf), "INKLING_FUSED_TAIL") == 0) && ft_buf[0] == '0');
        char flt_buf[8]{};
        size_t flt_len = 0;
        const bool enable_fused_loop_tail = !((getenv_s(&flt_len, flt_buf, sizeof(flt_buf), "INKLING_FUSE_LOOP_TAIL") == 0) && flt_buf[0] == '0');
        char fnl_buf[8]{};
        size_t fnl_len = 0;
        const bool enable_fused_next_loop_attn = !((getenv_s(&fnl_len, fnl_buf, sizeof(fnl_buf), "INKLING_FUSE_NEXT_LOOP_ATTN") == 0) && fnl_buf[0] == '0');
        char tk_buf[16]{};
        size_t tk_len = 0;
        const bool topk_ok = !((getenv_s(&tk_len, tk_buf, sizeof(tk_buf), "INKLING_PROBE_TOPK") == 0) && tk_buf[0] && std::atoi(tk_buf) != 8);
        char prof_buf[8]{};
        size_t prof_len = 0;
        profile_kernels = (getenv_s(&prof_len, prof_buf, sizeof(prof_buf), "INKLING_PROFILE_KERNELS") == 0) && prof_buf[0] == '1';
        char ks4_buf[8]{};
        size_t ks4_len = 0;
        use_qkv_ks4 = (getenv_s(&ks4_len, ks4_buf, sizeof(ks4_buf), "INKLING_QKV_KS4") == 0) && ks4_buf[0] == '1';
#else
        const char * fla = std::getenv("INKLING_FUSE_LOOP_ATTN_READ");
        fuse_loop_attn_read = !(fla && fla[0] == '0') && weights.repacked_dense && weights.f16_controls;
        const char * ft = std::getenv("INKLING_FUSED_TAIL");
        const bool enable_fused_tail = !(ft && ft[0] == '0');
        const char * flt = std::getenv("INKLING_FUSE_LOOP_TAIL");
        const bool enable_fused_loop_tail = !(flt && flt[0] == '0');
        const char * fnl = std::getenv("INKLING_FUSE_NEXT_LOOP_ATTN");
        const bool enable_fused_next_loop_attn = !(fnl && fnl[0] == '0');
        const char * tk = std::getenv("INKLING_PROBE_TOPK");
        const bool topk_ok = !(tk && tk[0] && std::atoi(tk) != 8);
        const char * pk = std::getenv("INKLING_PROFILE_KERNELS");
        profile_kernels = pk && pk[0] == '1';
        const char * ks4 = std::getenv("INKLING_QKV_KS4");
        use_qkv_ks4 = ks4 && ks4[0] == '1';
#endif
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&next_read_table), 2 * visits * sizeof(inkling_next_read)));
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&ffn_read_table), visits * sizeof(FfnReadDesc)));
        RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&fused_tail_table), 2 * visits * sizeof(FusedTailDesc)));
        router_q8_q = nullptr;
        router_q8_sc = nullptr;
        int8_t * ctrl_down_q8_q = nullptr;
        __half * ctrl_down_q8_sc = nullptr;
        int8_t * ctrl_gain_q8_q = nullptr;
        __half * ctrl_gain_q8_sc = nullptr;
        int8_t * ctrl_forget_q8_q = nullptr;
        __half * ctrl_forget_q8_sc = nullptr;
        if (weights.f16_router && weights.f16_controls) {
            constexpr size_t bpr_w = width / 32;
            constexpr size_t bpr_64 = 64 / 32;
            constexpr size_t router_q_bytes = size_t(24) * 128 * width;
            constexpr size_t router_sc_bytes = size_t(24) * 128 * bpr_w * sizeof(__half);
            constexpr size_t down_q_bytes = size_t(12) * 4 * 64 * width;
            constexpr size_t down_sc_bytes = size_t(12) * 4 * 64 * bpr_w * sizeof(__half);
            constexpr size_t gf_q_bytes = size_t(12) * 4 * width * 64;
            constexpr size_t gf_sc_bytes = size_t(12) * 4 * width * bpr_64 * sizeof(__half);
            constexpr size_t total_q8_bytes = router_q_bytes + router_sc_bytes
                + down_q_bytes + down_sc_bytes + (gf_q_bytes + gf_sc_bytes) * 2;
            RETURN_ON_ERROR(hipMalloc(&ctrl_router_q8_buf, total_q8_bytes));
            char * bp = static_cast<char *>(ctrl_router_q8_buf);
            router_q8_q = reinterpret_cast<int8_t *>(bp); bp += router_q_bytes;
            router_q8_sc = reinterpret_cast<__half *>(bp); bp += router_sc_bytes;
            ctrl_down_q8_q = reinterpret_cast<int8_t *>(bp); bp += down_q_bytes;
            ctrl_down_q8_sc = reinterpret_cast<__half *>(bp); bp += down_sc_bytes;
            ctrl_gain_q8_q = reinterpret_cast<int8_t *>(bp); bp += gf_q_bytes;
            ctrl_gain_q8_sc = reinterpret_cast<__half *>(bp); bp += gf_sc_bytes;
            ctrl_forget_q8_q = reinterpret_cast<int8_t *>(bp); bp += gf_q_bytes;
            ctrl_forget_q8_sc = reinterpret_cast<__half *>(bp);

            for (int l = 0; l < 24; ++l) {
                repack_f16_rows_to_q8<<<128 * int(bpr_w), 32, 0, stream>>>(
                    reinterpret_cast<const _Float16 *>(weights.layers[l].router),
                    128, width, width,
                    router_q8_q + size_t(l) * 128 * width,
                    router_q8_sc + size_t(l) * 128 * bpr_w);
            }
            repack_f16_rows_to_q8<<<3072 * int(bpr_w), 32, 0, stream>>>(
                reinterpret_cast<const _Float16 *>(weights.ctrl_down),
                3072, width, 2 * width,
                ctrl_down_q8_q, ctrl_down_q8_sc);
            for (int c = 0; c < 12; ++c) {
                const auto & cw = weights.layers[6 + c];
                repack_f16_rows_to_q8<<<4 * width * int(bpr_64), 32, 0, stream>>>(
                    reinterpret_cast<const _Float16 *>(cw.ctrl_gain),
                    4 * width, 64, 64,
                    ctrl_gain_q8_q + size_t(c) * 4 * width * 64,
                    ctrl_gain_q8_sc + size_t(c) * 4 * width * bpr_64);
                repack_f16_rows_to_q8<<<4 * width * int(bpr_64), 32, 0, stream>>>(
                    reinterpret_cast<const _Float16 *>(cw.ctrl_forget),
                    4 * width, 64, 64,
                    ctrl_forget_q8_q + size_t(c) * 4 * width * 64,
                    ctrl_forget_q8_sc + size_t(c) * 4 * width * bpr_64);
            }
            RETURN_ON_ERROR(last_error());
        }
        inkling_next_read h_nr[2][visits]{};
        FfnReadDesc h_ffn[visits]{};
        FusedTailDesc h_ft[2][visits]{};
        for (int wh = 0; wh < 2; ++wh) {
            const bool want_head = (wh == 1);
            for (int il = 0; il < visits; ++il) {
                next_mode_table[wh][il] = -1;
                h_nr[wh][il].down_partials = scratch->dr_sq[0];
                h_nr[wh][il].done_tile = scratch->done_down_tile;
            }
            RETURN_ON_ERROR(traverse(
                [&](int il, int ip, bool looped, int & retained) {
                    const int retained_after = retained + ((ip % 6 == 0) ? 1 : 0);
                    const ReadRows fr = read_rows(*scratch, retained_after, scratch->residual[1]);
                    {
                        FusedTailDesc & ftd = h_ft[wh][il];
                        const auto & lw = weights.layers[ip];
                        const bool nb = (ip % 6 == 0);
                        ftd.wo = static_cast<const Q8Tile16 *>(lw.o);
                        ftd.gate_up = lw.gate_up;
                        ftd.down = lw.down;
                        ftd.attn_conv = lw.attn_conv;
                        ftd.attn_hist = slots.row[il].history + 6 * kv_width;
                        ftd.ffn_conv = lw.ffn_conv;
                        ftd.ffn_hist = slots.row[il].history + 6 * kv_width + 3 * width;
                        ftd.block_dst = nb ? scratch->blocks[retained] : nullptr;
                        ftd.new_block = nb ? 1 : 0;
                        ftd.ffn_row_count = fr.count;
                        for (int i = 0; i < fr.count; ++i) ftd.ffn_rows[i] = fr.row[i];
                        ftd.ffn_query = lw.ffn_read;
                        ftd.ffn_gamma = lw.ffn_norm;
                        if (router_q8_q) {
                            ftd.router_q8_q = router_q8_q + size_t(ip) * 128 * width;
                            ftd.router_q8_sc = router_q8_sc + size_t(ip) * 128 * (width / 32);
                        }
                        ftd.router_bias = lw.router_bias;
                        ftd.next_read = nullptr;
                        ftd.scratch = scratch;
                        ftd.epsilon = epsilon;
                        if (looped && weights.f16_controls && ctrl_down_q8_q) {
                            const int core = ip - 6;
                            ftd.ctrl_msg_f16 = scratch->msg_f16[core][0];
                            ftd.ctrl_msg_partial = scratch->msg_partial[core][0];
                            ftd.ctrl_down_q8_q = ctrl_down_q8_q + size_t(core) * 4 * 64 * width;
                            ftd.ctrl_down_q8_sc = ctrl_down_q8_sc + size_t(core) * 4 * 64 * (width / 32);
                            ftd.ctrl_gain_q8_q = ctrl_gain_q8_q + size_t(core) * 4 * width * 64;
                            ftd.ctrl_gain_q8_sc = ctrl_gain_q8_sc + size_t(core) * 4 * width * 2;
                            ftd.ctrl_forget_q8_q = ctrl_forget_q8_q + size_t(core) * 4 * width * 64;
                            ftd.ctrl_forget_q8_sc = ctrl_forget_q8_sc + size_t(core) * 4 * width * 2;
                            ftd.ctrl_norm = lw.ctrl_norm;
                        }
                    }
                    if (wh == 0 && !looped) {
                        for (int i = 0; i < fr.count; ++i) h_ffn[il].rows[i] = fr.row[i];
                        h_ffn[il].row_count = fr.count;
                        h_ffn[il].epsilon = epsilon;
                        h_ffn[il].query = weights.layers[ip].ffn_read;
                        h_ffn[il].gamma = weights.layers[ip].ffn_norm;
                        h_ffn[il].scratch_f32 = scratch->merged[0];
                        h_ffn[il].out_f16 = scratch->input_f16[3];
                        h_ffn[il].out_q8 = scratch->input_q8[3];
                        h_ffn[il].router_f16 = reinterpret_cast<const _Float16 *>(weights.layers[ip].router);
                        h_ffn[il].router_bias = weights.layers[ip].router_bias;
                        h_ffn[il].router_logits = scratch->router_logits;
                        h_ffn[il].groups = scratch->groups;
                        h_ffn[il].coefficients = scratch->weights;
                        h_ffn[il].done_router = scratch->done_router;
                        h_ffn[il].done_counter = scratch->done_o;
                        h_ffn[il].done_sense = scratch->done_down_tile + 32;
                    }
                    retained = retained_after;
                    if (il == 17 || il == 35) return int(hipSuccess);
                    if (ip == 23) {
                        if (want_head && weights.repacked_head) {
                            fill_next_read(*scratch, 23, false, retained, true, false, h_nr[wh][il]);
                            next_mode_table[wh][il] = 0;
                            h_ft[wh][il].next_read = next_read_table + wh * visits + il;
                        }
                        return int(hipSuccess);
                    }
                    const int next_ip = (il == 47) ? 18 : (ip + 1);
                    const bool next_looped = (il < 47) && looped;
                    if (next_looped && fuse_loop_attn_read) {
                        if (enable_fused_loop_tail && enable_fused_next_loop_attn && weights.f16_controls && ctrl_down_q8_q) {
                            fill_next_read(*scratch, next_ip, true, retained, false, false, h_nr[wh][il]);
                            const int next_core = next_ip - 6;
                            const auto & nlw = weights.layers[next_ip];
                            h_ft[wh][il].next_ctrl_msg_f16 = scratch->msg_f16[next_core][0];
                            h_ft[wh][il].next_ctrl_msg_partial = scratch->msg_partial[next_core][0];
                            h_ft[wh][il].next_ctrl_down_q8_q = ctrl_down_q8_q + size_t(next_core) * 4 * 64 * width;
                            h_ft[wh][il].next_ctrl_down_q8_sc = ctrl_down_q8_sc + size_t(next_core) * 4 * 64 * (width / 32);
                            h_ft[wh][il].next_ctrl_gain_q8_q = ctrl_gain_q8_q + size_t(next_core) * 4 * width * 64;
                            h_ft[wh][il].next_ctrl_gain_q8_sc = ctrl_gain_q8_sc + size_t(next_core) * 4 * width * 2;
                            h_ft[wh][il].next_ctrl_forget_q8_q = ctrl_forget_q8_q + size_t(next_core) * 4 * width * 64;
                            h_ft[wh][il].next_ctrl_forget_q8_sc = ctrl_forget_q8_sc + size_t(next_core) * 4 * width * 2;
                            h_ft[wh][il].next_ctrl_norm = nlw.ctrl_norm;
                            next_mode_table[wh][il] = int8_t(2 + h_nr[wh][il].multi_query);
                            h_ft[wh][il].next_read = next_read_table + wh * visits + il;
                        }
                        return int(hipSuccess);
                    }
                    fill_next_read(*scratch, next_ip, next_looped, retained, false, ip == 5, h_nr[wh][il]);
                    next_mode_table[wh][il] = int8_t(h_nr[wh][il].multi_query);
                    h_ft[wh][il].next_read = next_read_table + wh * visits + il;
                    return int(hipSuccess);
                },
                [&](bool) { return int(hipSuccess); },
                3));
        }
        use_fused_tail = enable_fused_tail && topk_ok
            && weights.repacked_dense && weights.f16_controls && weights.f16_router && ctrl_router_q8_buf
            && (fused_grid < max_resident_fused_tail());
        use_fused_loop_tail = use_fused_tail && enable_fused_loop_tail
            && (fused_grid < max_resident_fused_loop_tail());
        if (!use_fused_loop_tail) {
            for (int wh = 0; wh < 2; ++wh) {
                for (int il = 0; il < visits; ++il) {
                    if (next_mode_table[wh][il] >= 2) {
                        next_mode_table[wh][il] = -1;
                        h_ft[wh][il].next_read = nullptr;
                    }
                }
            }
        }
        RETURN_ON_ERROR(hipMemcpy(fused_tail_table, h_ft, sizeof(h_ft), hipMemcpyHostToDevice));
        RETURN_ON_ERROR(hipMemcpy(ffn_read_table, h_ffn, sizeof(h_ffn), hipMemcpyHostToDevice));
        return int(hipMemcpy(next_read_table, h_nr, sizeof(h_nr), hipMemcpyHostToDevice));
    }

    int forward_core(InputStep step, int chunks, int chunk_size, bool want_head_q8, bool & skip_head_read,
            float * trace, StepMarkers * profile = nullptr) {
        auto & s = *scratch;
        static const int probe_passes = []() {
#if defined(_WIN32)
            char env[16]{};
            size_t len = 0;
            if (getenv_s(&len, env, sizeof(env), "INKLING_PROBE_PASSES") != 0 || !env[0]) return 3;
#else
            const char * env = std::getenv("INKLING_PROBE_PASSES");
            if (!env || !*env) return 3;
#endif
            const int v = std::atoi(env);
            return (v >= 1 && v <= 3) ? v : 3;
        }();
        if (use_mega && !trace && !profile && probe_passes == 3) {
            UndoVisit * undo_base = draft_start >= 0 ? undo_rows + (position - draft_start) * visits : nullptr;
            const bool do_head = want_head_q8 && weights.repacked_head;
            megakernel_layers<false><<<mega_blocks, 256, 0, stream>>>(
                d_mega, 0, 6, 0, 0, step, chunks, chunk_size, undo_base, 1u | 2u);
            RETURN_ON_ERROR(last_error());
            megakernel_layers<false><<<mega_blocks, 256, 0, stream>>>(
                d_mega, 6, 18, 6, 1, step, chunks, chunk_size, undo_base, 0u);
            RETURN_ON_ERROR(last_error());
            RETURN_ON_ERROR(prepare_pass(s));
            megakernel_layers<true><<<mega_blocks, 256, 0, stream>>>(
                d_mega, 6, 18, 24, 1, step, chunks, chunk_size, undo_base, 0u);
            RETURN_ON_ERROR(last_error());
            RETURN_ON_ERROR(prepare_pass(s));
            megakernel_layers<true><<<mega_blocks, 256, 0, stream>>>(
                d_mega, 6, 18, 36, 1, step, chunks, chunk_size, undo_base, 0u);
            RETURN_ON_ERROR(last_error());
            megakernel_layers<false><<<mega_blocks, 256, 0, stream>>>(
                d_mega, 18, 24, 18, 3, step, chunks, chunk_size, undo_base, do_head ? 4u : 0u);
            RETURN_ON_ERROR(last_error());
            skip_head_read = do_head;
            return hipSuccess;
        }
        RETURN_ON_ERROR(initialize_token(s, step));
        bool prev_fused = false;
        const int status = traverse(
            [&](int il, int ip, bool looped, int & retained) {
                const bool skip_attn = prev_fused;
                return layer(il, ip, looped, retained, trace, step, chunks, chunk_size, profile,
                    skip_attn, want_head_q8, &prev_fused, probe_passes == 3);
            },
            [&](bool core) {
                if (core) {
                    prev_fused = false;
                    return prepare_pass(s);
                }
                return prev_fused ? int(hipSuccess) : retain_prelude(s);
            },
            probe_passes
        );
        skip_head_read = prev_fused;
        return status;
    }

    int forward(InputStep step, int chunks, int chunk_size, float * logits, float * trace,
            StepMarkers * profile = nullptr) {
        bool skip_head_read = false;
        RETURN_ON_ERROR(forward_core(step, chunks, chunk_size, logits != nullptr, skip_head_read, trace, profile));
        if (profile) RETURN_ON_ERROR(hipEventRecord(profile->head[0], stream));
        if (logits) RETURN_ON_ERROR(write_logits(*scratch, 4, logits, skip_head_read));
        if (profile) RETURN_ON_ERROR(hipEventRecord(profile->head[1], stream));
        return hipSuccess;
    }

    int forward_argmax(InputStep step, int chunks, int chunk_size, int32_t * out_token, float * logits) {
        bool skip_head_read = false;
        RETURN_ON_ERROR(forward_core(step, chunks, chunk_size, true, skip_head_read, nullptr, nullptr));
        return write_logits_argmax(*scratch, 4, out_token, logits, skip_head_read);
    }

    int forward_prefill(const int32_t * tokens, int count, float * logits, bool all, float * trace,
            StepMarkers * profile = nullptr) {
        if (!prefill) {
            RETURN_ON_ERROR(hipMalloc(reinterpret_cast<void **>(&prefill), sizeof(PrefillScratch)));
            RETURN_ON_ERROR(hipMemset(prefill, 0, sizeof(PrefillScratch)));
        }
        auto & batch = *prefill;
        InputStep steps[prefill_width]{};
        for (int t = 0; t < count; ++t) {
            steps[t] = {{tokens[t], position + t}, nullptr};
            RETURN_ON_ERROR(initialize_token(batch.tokens[t], steps[t]));
        }
        RETURN_ON_ERROR(traverse(
            [&](int il, int ip, bool looped, int & retained) {
                return prefill_layer(il, ip, looped, retained, steps, count, trace, profile);
            },
            [&](bool core) {
                for (int t = 0; t < count; ++t) {
                    auto & s = batch.tokens[t];
                    RETURN_ON_ERROR(core ? prepare_pass(s) : retain_prelude(s));
                }
                return int(hipSuccess);
            }
        ));
        if (profile) RETURN_ON_ERROR(hipEventRecord(profile->head[0], stream));
        if (logits) {
            for (int t = all ? 0 : count - 1; t < count; ++t) {
                RETURN_ON_ERROR(write_logits(batch.tokens[t], 4, logits + (all ? size_t(t) * vocabulary : 0)));
            }
        }
        if (profile) RETURN_ON_ERROR(hipEventRecord(profile->head[1], stream));
        return hipSuccess;
    }


    int launch_wide(Projections p, int count) {
        if (!prefill_matrix) {
            if (weights.repacked_dense) {
                gemv_wide<true><<<dim3(p.blocks, (count + 7) / 8), block, 0, stream>>>(p, count);
            } else {
                gemv_wide<false><<<dim3(p.blocks, (count + 7) / 8), block, 0, stream>>>(p, count);
            }
            return last_error();
        }
        if (weights.repacked_dense && p.op[0].x_f16) {
            if (count <= 128) {
                int groups = 0;
                for (int i = 0; i < p.count; ++i) groups += (p.op[i].rows + 31) / 32;
                gemm_q8_repacked_wmma_f16<32, 64><<<dim3(groups, (count + 63) / 64), block, 0, stream>>>(p, count);
            } else if (count < 256) {
                int groups = 0;
                for (int i = 0; i < p.count; ++i) groups += (p.op[i].rows + 63) / 64;
                gemm_q8_repacked_wmma_f16<64, 64><<<dim3(groups, (count + 63) / 64), block, 0, stream>>>(p, count);
            } else {
                int groups128 = 0;
                for (int i = 0; i < p.count; ++i) groups128 += (p.op[i].rows + 127) / 128;
                const int n_tiles128 = (count + 127) / 128;
                const int n_tiles256 = (count + 255) / 256;
                if (count >= 512 && groups128 * n_tiles256 >= 210) {
                    gemm_q8_repacked_wmma_f16_coop<256><<<dim3(groups128, n_tiles256), 256, 0, stream>>>(p, count);
                } else if (groups128 * n_tiles128 <= 168) {
                    int groups64 = 0;
                    for (int i = 0; i < p.count; ++i) groups64 += (p.op[i].rows + 63) / 64;
                    gemm_q8_repacked_wmma_f16_coop_64x128<<<dim3(groups64, n_tiles128), 256, 0, stream>>>(p, count);
                } else {
                    gemm_q8_repacked_wmma_f16_coop<128><<<dim3(groups128, n_tiles128), 256, 0, stream>>>(p, count);
                }
            }
            return last_error();
        }
        int groups = 0;
        for (int i = 0; i < p.count; ++i) groups += (p.op[i].rows + 31) / 32;
        if (weights.repacked_dense) {
            if (count <= 256) {
                gemm_q8_repacked_wmma<64><<<dim3(groups, (count + 63) / 64), block, 0, stream>>>(p, count);
            } else {
                gemm_q8_repacked_wmma<128><<<dim3(groups, (count + 127) / 128), block, 0, stream>>>(p, count);
            }
        } else {
            if (count <= 32) {
                gemm_q8_wmma<32><<<dim3(groups, (count + 31) / 32), block, 0, stream>>>(p, count);
            } else {
                gemm_q8_wmma<64><<<dim3(groups, (count + 63) / 64), block, 0, stream>>>(p, count);
            }
        }
        return last_error();
    }

    int wide_control(int count, int ip, int stage, _Float16 * out_f16 = nullptr, bool skip_f32_out = false) {
        const int core = ip - 6;
        const int index = core * 4 * count;
        const auto & w = weights.layers[ip];
        if (weights.f16_controls) {
            const auto * down = reinterpret_cast<const _Float16 *>(weights.ctrl_down) + size_t(core) * 4 * 64 * 2 * width;
            float * out_ptr = (out_f16 && skip_f32_out) ? nullptr : wide->input[0];
            return inkling_loop_apply_wide_f16_ex(count, stage, prefill_matrix ? 1 : 0, epsilon,
                wide->input[0], wide->bank_norm[0][0], wide->msg_coeff[index], wide->msg_partial[index],
                down, w.ctrl_gain, w.ctrl_forget, w.ctrl_norm, wide->rms, wide->projected[0],
                wide->merged[0], out_ptr, out_f16, stream);
        }
        const auto * down = weights.ctrl_down + size_t(core) * 4 * 64 * 2 * width;
        return inkling_loop_apply_wide(count, stage, prefill_matrix ? 1 : 0, epsilon,
            wide->input[0], wide->bank_norm[0][0], wide->msg_coeff[index], wide->msg_partial[index],
            down, w.ctrl_gain, w.ctrl_forget, w.ctrl_norm, wide->rms, wide->projected[0],
            wide->merged[0], wide->input[0], stream);
    }

    int wide_layer(int il, int ip, bool looped, int & retained, int count, float * trace, StepMarkers * profile) {
        const auto & w = weights.layers[ip];
        const Slot & slot = slots.row[il];
        const bool local = w.windowed;
        const int streams = local && !looped ? 1 : 3;
        const bool use_f16 = prefill_matrix && weights.repacked_dense;
        const bool skip_f32 = use_f16 && (count > 32) && (!looped || weights.f16_controls);
        RETURN_ON_ERROR(mark(profile, il, visit_start));
        launch_depth_wide_fused(count, wide, w.attn_read, local ? 1 : 3,
            looped ? nullptr : w.attn_norm, retained, streams, false,
            (!looped && use_f16) ? wide->act_f16 : nullptr, skip_f32, stream);
        RETURN_ON_ERROR(last_error());
        if (looped) RETURN_ON_ERROR(wide_control(count, ip, 0, use_f16 ? wide->act_f16 : nullptr, skip_f32));
        RETURN_ON_ERROR(mark(profile, il, inputs_ready));
        float * q = wide->input[0], * k = wide->input[streams == 1 ? 0 : count],
              * v = wide->input[streams == 1 ? 0 : 2 * count];
        if (use_f16 && looped && !weights.f16_controls) {
            convert_rows_f32_to_f16<<<dim3(4, streams * count), 128, 0, stream>>>(
                wide->input[0], wide->act_f16, width);
            RETURN_ON_ERROR(last_error());
        }
        const _Float16 * q_f16 = use_f16 ? wide->act_f16 : nullptr;
        const _Float16 * k_f16 = use_f16 ? wide->act_f16 + (streams == 1 ? 0 : size_t(count) * width) : nullptr;
        const _Float16 * v_f16 = use_f16 ? wide->act_f16 + (streams == 1 ? 0 : size_t(2 * count) * width) : nullptr;
        Projections input{};
        input.add(w.q, q, wide->q[0], width, q_width, 0, q_f16);
        input.add(w.k, k, wide->k[0], width, kv_width, 0, k_f16);
        input.add(w.v, v, wide->v[0], width, kv_width, 0, v_f16);
        input.add(w.rel, q, wide->r[0], width, q_heads * rel_width, 0, q_f16);
        input.add(w.sink, q, wide->sink[0], width, q_heads, 0, q_f16);
        input.add(w.gate, q, wide->gate[0], width, q_width, 0, q_f16);
        if (!local) {
            input.add(w.k_dyn, k, wide->k_taps[0], width, kv_heads * 4, 0, k_f16);
            input.add(w.v_dyn, v, wide->v_taps[0], width, kv_heads * 4, 0, v_f16);
        }
        RETURN_ON_ERROR(launch_wide(input, count));
        RETURN_ON_ERROR(mark(profile, il, qkv_ready));
        prepare_wide_kv<<<dim3(kv_heads / 4, count), block, 0, stream>>>(wide, slot, w.k_conv, w.v_conv,
            local, position);
        RETURN_ON_ERROR(last_error());
        prepare_wide_queries<<<dim3(q_heads / 4, count), block, 0, stream>>>(wide, w.q_clip, w.rel_clip, position, local);
        RETURN_ON_ERROR(last_error());
        if (prefill_matrix) {
            if (count >= 256) {
                attend_wide_wmma_gqa_br64<<<dim3(kv_heads, (count + 63) / 64), 384, 0, stream>>>(
                    wide, w.rel_bias, slot, position, count, local, use_f16 ? wide->act_f16 : nullptr);
            } else {
                attend_wide_wmma<32><<<dim3(q_heads, (count + 31) / 32), 64, 0, stream>>>(
                    wide, w.rel_bias, slot, position, count, local, use_f16 ? wide->act_f16 : nullptr);
            }
        } else if (count <= 16) {
            attend_wide_fused<1><<<dim3(q_heads, (count + 3) / 4), block, 0, stream>>>(
                wide, w.rel_bias, slot, position, count, local);
        } else {
            attend_wide_fused<2><<<dim3(q_heads, (count + 7) / 8), block, 0, stream>>>(
                wide, w.rel_bias, slot, position, count, local);
        }
        RETURN_ON_ERROR(last_error());
        // Commit only after every query has consumed the old KV rows. This also protects the SWA ring at wrap.
        commit_wide_kv<<<count, block, 0, stream>>>(wide, slot, position, count);
        RETURN_ON_ERROR(last_error());
        RETURN_ON_ERROR(mark(profile, il, scan_ready));
        Projections output{};
        output.add(w.o, wide->attention[0], wide->attn_out[0], q_width, width, 0,
            use_f16 ? wide->act_f16 : nullptr);
        RETURN_ON_ERROR(launch_wide(output, count));
        RETURN_ON_ERROR(mark(profile, il, attn_out_ready));
        const int block_row = ip % 6 == 0 ? retained++ : -1;
        constexpr int wide_col4_blocks = (width / 4 + block - 1) / block;
        wide_post_conv<false><<<dim3(wide_col4_blocks, count), block, 0, stream>>>(
            wide, slot.history + 6 * kv_width, w.attn_conv, position, block_row);
        RETURN_ON_ERROR(last_error());
        commit_wide_conv_history<false><<<dim3(wide_col4_blocks, std::min(count, 3)), block, 0, stream>>>(
            wide, slot.history + 6 * kv_width, position, count);
        RETURN_ON_ERROR(last_error());
        const bool skip_f32_ffn = skip_f32 && (w.expert_quant >= 100);
        launch_depth_wide_fused(count, wide, w.ffn_read, 1,
            looped ? nullptr : w.ffn_norm, retained, 1, true,
            (!looped && use_f16) ? wide->act_f16 : nullptr, skip_f32_ffn, stream);
        RETURN_ON_ERROR(last_error());
        if (looped) RETURN_ON_ERROR(wide_control(count, ip, 1, use_f16 ? wide->act_f16 : nullptr, skip_f32_ffn));
        RETURN_ON_ERROR(mark(profile, il, ffn_ready));
        const float * ffn = wide->input[looped ? 3 * count : 0];
        const auto moe = mark_moe(profile, il);
        RETURN_ON_ERROR(inkling_moe_wide_f16_ex(w.expert_quant, count, w.gate_up, w.down, ffn,
            use_f16 ? wide->act_f16 : nullptr, (use_f16 && (!looped || weights.f16_controls)) ? 1 : 0,
            w.router, weights.f16_router, w.router_bias, wide->router[0], wide->ids, wide->list,
            wide->sizes, wide->hidden, wide->contributions, wide->coefficients, wide->outputs[0],
            wide->groups, prefill_matrix ? wide->wmma_tiles : nullptr, profile ? &moe : nullptr, stream));
        RETURN_ON_ERROR(mark(profile, il, moe_ready));
        wide_post_conv<true><<<dim3(wide_col4_blocks, count), block, 0, stream>>>(
            wide, slot.history + 6 * kv_width + 3 * width, w.ffn_conv, position, -1);
        RETURN_ON_ERROR(last_error());
        commit_wide_conv_history<true><<<dim3(wide_col4_blocks, std::min(count, 3)), block, 0, stream>>>(
            wide, slot.history + 6 * kv_width + 3 * width, position, count);
        RETURN_ON_ERROR(last_error());
        if (trace) {
            for (int t = 0; t < count; ++t) {
                RETURN_ON_ERROR(hipMemcpyAsync(trace + (size_t(t) * visits + il) * width,
                    wide->residual[0][t], width * sizeof(float), hipMemcpyDeviceToDevice, stream));
            }
        }
        RETURN_ON_ERROR(mark(profile, il, visit_end));
        if (!prefill_matrix || (ip + 1) % 2 == 0) RETURN_ON_ERROR(hipStreamSynchronize(stream));
        return hipSuccess;
    }

    int write_wide_logits(int t, int retained, float * logits) {
        if (weights.repacked_head) {
            depth_read_decode_256<false><<<1, 256, 0, stream>>>(
                wide_retained_rows(wide, t, retained, wide->residual[0][t]),
                weights.head_read, weights.head_norm, 1, wide->input[0], nullptr, wide->head_q8, nullptr);
            RETURN_ON_ERROR(last_error());
            lm_head_tile16_q8<<<(vocabulary + 15) / 16, block, 0, stream>>>(
                static_cast<const Q8Tile16 *>(weights.head), wide->head_q8, logits);
        } else {
            depth_read<<<1, block, 0, stream>>>(
                wide_retained_rows(wide, t, retained, wide->residual[0][t]),
                weights.head_read, 1, weights.head_norm, wide->input[0]);
            RETURN_ON_ERROR(last_error());
            lm_head<<<(vocabulary + waves - 1) / waves, block, 0, stream>>>(
                static_cast<const Q8 *>(weights.head), wide->input[0], logits);
        }
        return last_error();
    }

    int forward_wide(const int32_t * ids, int count, float * logits, bool all, float * trace,
            StepMarkers * profile = nullptr) {
        RETURN_ON_ERROR(ensure_wide());
        RETURN_ON_ERROR(hipMemcpyAsync(wide->token_ids, ids, size_t(count) * sizeof(int32_t),
            hipMemcpyHostToDevice, stream));
        embed_wide<<<count, block, 0, stream>>>(static_cast<const Q8 *>(weights.embedding), wide->token_ids,
            weights.embedding_norm, wide);
        RETURN_ON_ERROR(last_error());
        RETURN_ON_ERROR(traverse(
            [&](int il, int ip, bool looped, int & retained) {
                return wide_layer(il, ip, looped, retained, count, trace, profile);
            },
            [&](bool core) {
                constexpr int wide_col4_blocks = (width / 4 + block - 1) / block;
                wide_pass_rows<<<dim3(wide_col4_blocks, count), block, 0, stream>>>(wide, core);
                RETURN_ON_ERROR(last_error());
                if (!core) return int(hipSuccess);
                RETURN_ON_ERROR(inkling_loop_normalize_bank(count, wide->bank[0][0], wide->bank_norm[0][0], stream));
                if (weights.f16_controls) {
                    return inkling_loop_prepare_wide_f16(count, 12, prefill_matrix ? 1 : 0,
                        wide->bank_norm[0][0], weights.ctrl_query, weights.ctrl_down,
                        wide->msg_coeff[0], wide->msg_scale, wide->msg_partial[0], stream);
                }
                return inkling_loop_prepare_wide(count, 12, prefill_matrix ? 1 : 0,
                    wide->bank_norm[0][0], weights.ctrl_query, weights.ctrl_down,
                    wide->msg_coeff[0], wide->msg_scale, wide->msg_partial[0], stream);
            }
        ));
        if (profile) RETURN_ON_ERROR(hipEventRecord(profile->head[0], stream));
        if (logits) {
            for (int t = all ? 0 : count - 1; t < count; ++t) {
                RETURN_ON_ERROR(write_wide_logits(t, 4, logits + (all ? size_t(t) * vocabulary : 0)));
                if (all && (t + 1) % 8 == 0) RETURN_ON_ERROR(hipStreamSynchronize(stream));
            }
        }
        if (profile) RETURN_ON_ERROR(hipEventRecord(profile->head[1], stream));
        return hipSuccess;
    }

    template<class Fn>
    int capture_graph_step(hipGraphExec_t & graph_exec, Fn && record_fn) {
        RETURN_ON_ERROR(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        const int submitted = record_fn();
        hipGraph_t captured = nullptr;
        const auto ended = hipStreamEndCapture(stream, &captured);
        if (submitted || ended != hipSuccess) {
            if (captured) static_cast<void>(hipGraphDestroy(captured));
            return submitted ? submitted : ended;
        }
        const auto compiled = hipGraphInstantiate(&graph_exec, captured, nullptr, nullptr, 0);
        const auto destroyed = hipGraphDestroy(captured);
        RETURN_ON_ERROR(compiled);
        return destroyed;
    }

    int submit(int token, float * logits, float * trace) {
        const Step step{token, position};
        const DecodeAttendPlan ap = plan_decode_attend(position);
        if (!use_graph || trace || draft_start >= 0) {
            return forward({step, nullptr}, ap.chunks, ap.chunk_size, logits, trace);
        }
        CapturedStep & entry = graphs[logits != nullptr][ap.graph_level];
        if (entry.graph && entry.logits != logits) {
            return forward({step, nullptr}, ap.chunks, ap.chunk_size, logits, trace);
        }
        if (!entry.graph) {
            RETURN_ON_ERROR(capture_graph_step(entry.graph, [&]() {
                return forward({{}, &scratch->graph_input}, ap.graph_chunks, ap.chunk_size, logits, nullptr);
            }));
            entry.logits = logits;
        }
        graph_input<<<1, 1, 0, stream>>>(&scratch->graph_input, step);
        RETURN_ON_ERROR(last_error());
        return hipGraphLaunch(entry.graph, stream);
    }

    int submit_argmax(int token, int32_t * out_token, float * logits) {
        const Step step{token, position};
        const DecodeAttendPlan ap = plan_decode_attend(position);
        if (!use_graph || draft_start >= 0 || profile_kernels) {
            prof_begin_step();
            const int rc = forward_argmax({step, nullptr}, ap.chunks, ap.chunk_size, out_token, logits);
            prof_finish_step();
            return rc;
        }
        CapturedArgmax & entry = argmax_graphs[ap.graph_level];
        if (entry.graph && (entry.out_token != out_token || entry.logits != logits)) {
            return forward_argmax({step, nullptr}, ap.chunks, ap.chunk_size, out_token, logits);
        }
        if (!entry.graph) {
            RETURN_ON_ERROR(capture_graph_step(entry.graph, [&]() {
                return forward_argmax({{}, &scratch->graph_input}, ap.graph_chunks, ap.chunk_size, out_token, logits);
            }));
            entry.out_token = out_token;
            entry.logits = logits;
        }
        graph_input<<<1, 1, 0, stream>>>(&scratch->graph_input, step);
        RETURN_ON_ERROR(last_error());
        return hipGraphLaunch(entry.graph, stream);
    }
};

int inkling_session_create(const inkling_weights * weights, int context, void * stream, inkling_session ** out) {
    if (!out) return hipErrorInvalidValue;
    *out = nullptr;
    if (!weights || context < 1 || context > 1048576) return hipErrorInvalidValue;
    auto * session = new (std::nothrow) inkling_session{};
    if (!session) return hipErrorOutOfMemory;
    session->weights = *weights;
    session->context = context;
    session->stream = static_cast<hipStream_t>(stream);
    const int error = session->allocate();
    if (error) {
        delete session;
        return error;
    }
    *out = session;
    return hipSuccess;
}

int inkling_session_reset(inkling_session * session) {
    if (!session) return hipErrorInvalidValue;
    const auto error = hipStreamSynchronize(session->stream);
    if (error != hipSuccess) return error;
    if (session->scratch) RETURN_ON_ERROR(hipMemset(session->scratch, 0, sizeof(Scratch)));
    if (session->prefill) RETURN_ON_ERROR(hipMemset(session->prefill, 0, sizeof(PrefillScratch)));
    session->position = 0;
    session->draft_start = -1;
    session->failed = false;
    return hipSuccess;
}

int inkling_session_destroy(inkling_session * session) {
    if (!session) return hipSuccess;
    const auto error = hipStreamSynchronize(session->stream);
    delete session;
    return error;
}

int inkling_session_enable_graph(inkling_session * session, int enabled) {
    if (!session || (enabled != 0 && enabled != 1)) return hipErrorInvalidValue;
    session->use_graph = enabled != 0;
    return hipSuccess;
}

int inkling_session_enable_prefill_matrix(inkling_session * session, int enabled) {
    if (!session || (enabled != 0 && enabled != 1)) return hipErrorInvalidValue;
    session->prefill_matrix = enabled != 0;
    return hipSuccess;
}

int inkling_session_step(inkling_session * session, int token, float * logits, float * trace) {
    if (!session || session->failed || token < 0 || token >= vocabulary ||
            session->position >= session->context || (session->draft_start >= 0 &&
            session->position - session->draft_start >= draft_width)) return hipErrorInvalidValue;
    const int status = session->submit(token, logits, trace);
    if (status) {
        session->failed = true;
        return status;
    }
    ++session->position;
    return hipSuccess;
}

int inkling_session_step_argmax(inkling_session * session, int token, int32_t * out_token, float * logits) {
    if (!session || !out_token || session->failed || token < 0 || token >= vocabulary ||
            session->position >= session->context || (session->draft_start >= 0 &&
            session->position - session->draft_start >= draft_width)) return hipErrorInvalidValue;
    const int status = session->submit_argmax(token, out_token, logits);
    if (status) {
        session->failed = true;
        return status;
    }
    ++session->position;
    return hipSuccess;
}

int inkling_session_prefill(inkling_session * session, const int32_t * tokens, int count,
        float * logits, int all_logits, float * trace) {
    if (!session || !tokens || session->failed || session->draft_start >= 0 || count < 1 ||
            count > wide_width || count > session->context - session->position ||
            (all_logits != 0 && all_logits != 1)) return hipErrorInvalidValue;
    for (int t = 0; t < count; ++t) {
        if (tokens[t] < 0 || tokens[t] >= vocabulary) return hipErrorInvalidValue;
    }
    if (count == 1) return inkling_session_step(session, tokens[0], logits, trace);
    if (!session->prefill_matrix && count > 32) {
        for (int off = 0; off < count; off += 32) {
            const int chunk = std::min(32, count - off);
            const bool need_logits = all_logits != 0 || (off + chunk == count);
            float * chunk_logits = (logits && need_logits)
                ? (logits + (all_logits ? size_t(off) * vocabulary : 0))
                : nullptr;
            float * chunk_trace = trace ? (trace + size_t(off) * visits * width) : nullptr;
            const int status = chunk == 1
                ? session->submit(tokens[off], chunk_logits, chunk_trace)
                : (chunk <= prefill_width
                    ? session->forward_prefill(tokens + off, chunk, chunk_logits, all_logits != 0, chunk_trace)
                    : session->forward_wide(tokens + off, chunk, chunk_logits, all_logits != 0, chunk_trace));
            if (status) {
                session->failed = true;
                return status;
            }
            session->position += chunk;
        }
        return hipSuccess;
    }
    const int status = count <= prefill_width
        ? session->forward_prefill(tokens, count, logits, all_logits != 0, trace)
        : session->forward_wide(tokens, count, logits, all_logits != 0, trace);
    if (status) {
        session->failed = true;
        return status;
    }
    session->position += count;
    return hipSuccess;
}

int inkling_session_profile_phases(inkling_session * session, const int32_t * tokens, int count,
        float * logits, inkling_phase_timings * timings) {
    if (!session || !tokens || !timings || session->failed || session->draft_start >= 0 ||
            count < 1 || count > wide_width || count > session->context - session->position ||
            (!session->prefill_matrix && count > 64)) return hipErrorInvalidValue;
    for (int t = 0; t < count; ++t) {
        if (tokens[t] < 0 || tokens[t] >= vocabulary) return hipErrorInvalidValue;
    }
    StepMarkers markers;
    RETURN_ON_ERROR(markers.create());
    RETURN_ON_ERROR(hipEventRecord(markers.total[0], session->stream));
    const Step step{tokens[0], session->position};
    const DecodeAttendPlan ap = plan_decode_attend(session->position);
    int submitted;
    if (count == 1) {
        submitted = session->forward({step, nullptr}, ap.chunks, ap.chunk_size, logits, nullptr, &markers);
    } else if (count <= prefill_width) {
        submitted = session->forward_prefill(tokens, count, logits, false, nullptr, &markers);
    } else {
        submitted = session->forward_wide(tokens, count, logits, false, nullptr, &markers);
    }
    const auto ended = hipEventRecord(markers.total[1], session->stream);
    const auto sync = hipStreamSynchronize(session->stream);
    if (submitted || ended != hipSuccess || sync != hipSuccess) {
        session->failed = true;
        return submitted ? submitted : ended != hipSuccess ? ended : sync;
    }
    session->position += count;
    return markers.read(*timings, count > 1);
}

int inkling_session_profile_step(inkling_session * session, int token, float * logits,
        inkling_step_timings * timings) {
    if (!timings) return hipErrorInvalidValue;
    inkling_phase_timings split{};
    const int32_t id = token;
    RETURN_ON_ERROR(inkling_session_profile_phases(session, &id, 1, logits, &split));
    *timings = {split.total_ms,
        split.attn_inputs_ms + split.qkv_ms + split.kv_setup_ms + split.kv_scan_ms + split.attn_output_ms,
        split.ffn_inputs_ms, split.router_ms + split.gate_up_ms + split.down_ms + split.combine_ms,
        split.ffn_tail_ms, split.head_ms};
    return hipSuccess;
}

int inkling_session_begin_draft(inkling_session * session) {
    if (!session || session->failed || session->draft_start >= 0 || session->position >= session->context) {
        return hipErrorInvalidValue;
    }
    RETURN_ON_ERROR(session->ensure_undo_rows());
    session->draft_start = session->position;
    return hipSuccess;
}

int inkling_session_settle_draft(inkling_session * session, int accepted) {
    if (!session || session->failed || session->draft_start < 0 || accepted < 0 ||
            accepted > session->position - session->draft_start) return hipErrorInvalidValue;
    const int target = session->draft_start + accepted;
    for (int position = session->position - 1; position >= target; --position) {
        restore_rows<<<dim3(width / block, visits), block, 0, session->stream>>>(session->slots, position,
            session->undo_rows + (position - session->draft_start) * visits);
        if (const int error = last_error(); error != hipSuccess) {
            session->failed = true;
            return error;
        }
    }
    session->position = target;
    session->draft_start = -1;
    return hipSuccess;
}

int inkling_repack_q8(const void * src, void * dst, int rows, int cols, void * opaque_stream) {
    if (!src || !dst || rows < 1 || cols < 32 || (cols % 32) != 0) return hipErrorInvalidValue;
    const int k_blocks = cols / 32;
    const int m_tiles = (rows + 15) / 16;
    const dim3 grid((k_blocks + 7) / 8, m_tiles);
    const dim3 blk(16, 8);
    repack_q8_dense_tiles<<<grid, blk, 0, static_cast<hipStream_t>(opaque_stream)>>>(
        static_cast<const Q8 *>(src), static_cast<Q8Tile16 *>(dst), rows, k_blocks);
    return last_error();
}

