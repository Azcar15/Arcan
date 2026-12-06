#ifndef INKLING_PHOTON_HIP_HPP
#define INKLING_PHOTON_HIP_HPP

// PHOTON Design B (B=4/8) global KV compression & Q8 near/far decode kernels for Arcan.
// Included inside inkling_decode.hip.cpp after inkling_verify.hip.hpp.
// Zero overhead and zero register/ABI impact on vanilla (non-PHOTON) execution.

namespace {

__device__ __forceinline__ float4 photon_load_ring_f4(
        const Slot & slot, int is_v, int raw_pos, int feat4) {
    const int row_i = wrap_q8_row(raw_pos, slot.capacity);
    const char * const page = (is_v ? slot.v_pages : slot.k_pages)[uint32_t(row_i) >> 11];
    const int in_page = row_i & 2047;
    const int kv_head = feat4 >> 5;
    const int lane4 = feat4 & 31;
    if (slot.kv_kind == kv_kind_q4) {
        const uint16_t raw16 = reinterpret_cast<const uint16_t *>(page)[
            (size_t(in_page) * kv_heads + kv_head) * 32 + lane4];
        const uint32_t i8x4 = unpack_q4_u16_to_i8x4(raw16);
        const float sc = __half2float(reinterpret_cast<const __half *>(page + kv_q4_sc_offset)[
            (size_t(kv_head) * 2048 + in_page) * 4 + (lane4 >> 3)]);
        return float4{
            float(int8_t(i8x4 & 0xFFu)) * sc,
            float(int8_t((i8x4 >> 8) & 0xFFu)) * sc,
            float(int8_t((i8x4 >> 16) & 0xFFu)) * sc,
            float(int8_t((i8x4 >> 24) & 0xFFu)) * sc
        };
    } else {
        const uint32_t raw32 = reinterpret_cast<const uint32_t *>(page)[
            (size_t(in_page) * kv_heads + kv_head) * 32 + lane4];
        const int p_toks = kv_q8_slot_page_tokens(slot.capacity);
        const float sc = __half2float(reinterpret_cast<const __half *>(
            page + size_t(p_toks) * kv_width)[size_t(kv_head) * p_toks + in_page]);
        return float4{
            float(int8_t(raw32 & 0xFFu)) * sc,
            float(int8_t((raw32 >> 8) & 0xFFu)) * sc,
            float(int8_t((raw32 >> 16) & 0xFFu)) * sc,
            float(int8_t((raw32 >> 24) & 0xFFu)) * sc
        };
    }
}

__device__ __forceinline__ void photon_norm_and_store_head(
        int is_v, int kv_head, int chunk_idx, int kv_kind, const PhotonFarSlot & photon,
        float f0, float f1, float f2, float f3, int lane) {
    const float sq = wave_sum_dpp32(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
    const float sc = is_v
        ? rsqrtf(sq / float(dim) + epsilon)
        : fminf(1.0f, 22.627416610717773f / (sqrtf(sq) + epsilon));
    f0 *= sc;
    f1 *= sc;
    f2 *= sc;
    f3 *= sc;
    char * const * dst_pages = is_v ? photon.v_pages : photon.k_pages;
    if (kv_kind == kv_kind_q4) {
        uint16_t q4;
        __half qsc;
        quantize_kv_head_wave_q4(f0, f1, f2, f3, q4, qsc);
        store_kv_page_q4(dst_pages, chunk_idx, kv_head, lane, q4, qsc);
    } else {
        uint32_t q8;
        __half qsc;
        quantize_kv_head_wave_q8(f0, f1, f2, f3, q8, qsc);
        store_kv_page_q8(dst_pages, chunk_idx, kv_head, lane, q8, qsc, photon.far_capacity);
    }
}

__device__ __forceinline__ void photon_compress_one_chunk_from_ring(
        const Slot & slot, const PhotonFarSlot & photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_proj, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_proj, const float * __restrict__ v_bias,
        int chunk_idx) {
    const int is_v = readfirst_dec_i(int(blockIdx.x) >> 3);
    const int kv_head = readfirst_dec_i(int(blockIdx.x) & 7);
    const int tid = int(threadIdx.x);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int B = readfirst_dec_i(photon.chunk_size);
    const int in_dim = readfirst_dec_i(B * kv_width);

    const float * __restrict__ norm_w = is_v ? v_norm : k_norm;
    const _Float16 * __restrict__ proj_w = is_v ? v_proj : k_proj;
    const float * __restrict__ bias = is_v ? v_bias : k_bias;

    alignas(16) __shared__ _Float16 x_norm[8192];
    alignas(16) __shared__ float wave_sq[8];
    alignas(16) __shared__ float s_out[128];

    // Stage 1: Load B tokens from near_ring, compute PHOTONRMSNorm(B*1024, eps=1e-6) into LDS.
    // Re-read the tiny (<= 4 KB) ring slice from L1 on the normalize pass to avoid spilling v_buf[8].
    float local_sq = 0.0f;
    const int raw_base = readfirst_dec_i(chunk_idx << photon.chunk_shift);
    for (int bt = 0; bt < B; ++bt) {
        const float4 xv = photon_load_ring_f4(slot, is_v, raw_base + bt, tid);
        local_sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, local_sq))));
    }
    const float wsq = wave_sum_dpp32(local_sq);
    if (lane == 0) wave_sq[wave_id] = wsq;
    lds_sync();
    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot_sq += wave_sq[w];
    const float rms_inv = rsqrtf(tot_sq / float(in_dim) + epsilon);

    for (int bt = 0; bt < B; ++bt) {
        const float4 nw = reinterpret_cast<const float4 *>(norm_w)[bt * 256 + tid];
        const float4 xv = photon_load_ring_f4(slot, is_v, raw_base + bt, tid);
        const Half2 h0{
            static_cast<_Float16>(xv.x * rms_inv * nw.x),
            static_cast<_Float16>(xv.y * rms_inv * nw.y)
        };
        const Half2 h1{
            static_cast<_Float16>(xv.z * rms_inv * nw.z),
            static_cast<_Float16>(xv.w * rms_inv * nw.w)
        };
        struct { Half2 a, b; } hp{h0, h1};
        uint2 u2;
        __builtin_memcpy(&u2, &hp, 8);
        *reinterpret_cast<uint2 *>(&x_norm[bt * kv_width + tid * 4]) = u2;
    }
    lds_sync();

    // Stage 2: FP16 GEMV for 128 output rows of kv_head (16 rows/wave x 8 waves).
    for (int r = 0; r < 16; ++r) {
        const int out_r = kv_head * dim + wave_id * 16 + r;
        const _Float16 * __restrict__ w_row = proj_w + size_t(out_r) * in_dim;
        float acc = 0.0f;
        for (int k = lane * 8; k < in_dim; k += 256) {
            const uint4 wu = inkling_ntload(reinterpret_cast<const uint4 *>(w_row + k));
            const uint4 xu = *reinterpret_cast<const uint4 *>(&x_norm[k]);
            Half2 wh[4], xh[4];
            __builtin_memcpy(wh, &wu, 16);
            __builtin_memcpy(xh, &xu, 16);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(float(wh[j][0]), float(xh[j][0]),
                      fmaf(float(wh[j][1]), float(xh[j][1]), acc));
            }
        }
        acc = wave_sum_dpp32(acc);
        if (lane == 0) s_out[wave_id * 16 + r] = acc + bias[out_r];
    }
    lds_sync();

    // Stage 3: Apply native K L2-clip / V RMSNorm, quantize Q4/Q8, store into far_pages[chunk_idx].
    if (wave_id == 0) {
        const float4 fv = *reinterpret_cast<const float4 *>(&s_out[lane * 4]);
        photon_norm_and_store_head(is_v, kv_head, chunk_idx, slot.kv_kind, photon,
            fv.x, fv.y, fv.z, fv.w, lane);
    }
}

// HIP Graph-safe B=1 decode compressor: returns immediately on 3 of 4 (or 7 of 8) tokens.
__global__ __launch_bounds__(256, 2) void photon_compress_decode_step(
        Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_proj, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_proj, const float * __restrict__ v_bias,
        InputStep step) {
    const int pos = readfirst_dec_i(step.position());
    if (((pos + 1) & (photon.chunk_size - 1)) != 0) return;
    const int chunk_idx = readfirst_dec_i(pos >> photon.chunk_shift);
    if (chunk_idx >= photon.far_capacity) return;
    photon_compress_one_chunk_from_ring(slot, photon, k_norm, k_proj, k_bias, v_norm, v_proj, v_bias, chunk_idx);
}

// Host-range ring compressor (for settle_draft / settle_draft_tree). Grid: (16, num_chunks).
__global__ __launch_bounds__(256, 2) void photon_compress_ring_range(
        Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_proj, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_proj, const float * __restrict__ v_bias,
        int first_chunk, int num_chunks) {
    const int bi = int(blockIdx.y);
    if (bi >= num_chunks) return;
    const int chunk_idx = readfirst_dec_i(first_chunk + bi);
    if (chunk_idx >= photon.far_capacity) return;
    photon_compress_one_chunk_from_ring(slot, photon, k_norm, k_proj, k_bias, v_norm, v_proj, v_bias, chunk_idx);
}

// HIP Graph-safe committed verify compressor (no-op inside draft; compresses committed chunks when draft_start < 0).
__global__ __launch_bounds__(256, 2) void photon_compress_verify_committed(
        Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_proj, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_proj, const float * __restrict__ v_bias,
        const VerifyStep * __restrict__ dev_step, int pos_imm, int draft_start_imm, int count) {
    const int dstart = readfirst_dec_i(dev_step ? dev_step->draft_start : draft_start_imm);
    if (dstart >= 0) return;
    const int base_pos = readfirst_dec_i(dev_step ? dev_step->position : pos_imm);
    const int c_first = readfirst_dec_i(base_pos >> photon.chunk_shift);
    const int c_end = readfirst_dec_i((base_pos + count) >> photon.chunk_shift);
    const int chunk_idx = readfirst_dec_i(c_first + int(blockIdx.y));
    if (chunk_idx >= c_end || chunk_idx >= photon.far_capacity) return;
    photon_compress_one_chunk_from_ring(slot, photon, k_norm, k_proj, k_bias, v_norm, v_proj, v_bias, chunk_idx);
}

// Fast 16-chunk K-tiled RDNA3 FP16->FP32 WMMA prefill compressor (runs BEFORE global attention in wide_layer).
// Reads raw_pos < position from near_ring and raw_pos >= position from exact FP16 WideScratch->key/value.
// Grid: dim3(16, (num_chunks + 15) / 16), Block: 256 (8 waves).
__global__ __launch_bounds__(256, 2) void photon_compress_wide_wmma(
        const WideScratch * __restrict__ wide, Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_proj, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_proj, const float * __restrict__ v_bias,
        int position, int first_chunk, int num_chunks) {
    const int is_v = readfirst_dec_i(int(blockIdx.x) >> 3);
    const int kv_head = readfirst_dec_i(int(blockIdx.x) & 7);
    const int c0 = readfirst_dec_i(first_chunk + int(blockIdx.y) * 16);
    const int tc = readfirst_dec_i(min(16, first_chunk + num_chunks - c0));
    if (tc <= 0) return;

    const int tid = int(threadIdx.x);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int B = readfirst_dec_i(photon.chunk_size);
    const int in_dim = readfirst_dec_i(B * kv_width);

    const float * __restrict__ norm_w = is_v ? v_norm : k_norm;
    const _Float16 * __restrict__ proj_w = is_v ? v_proj : k_proj;
    const float * __restrict__ bias = is_v ? v_bias : k_bias;
    const __half * __restrict__ wide_kv = reinterpret_cast<const __half *>(is_v ? wide->value : wide->key);

    auto load_f4 = [&](int raw_pos, int feat4) -> float4 {
        if (raw_pos >= position) {
            const uint2 u2 = inkling_gload(
                reinterpret_cast<const uint2 *>(wide_kv + size_t(raw_pos - position) * kv_width) + feat4);
            struct { __half2 a, b; } hh;
            __builtin_memcpy(&hh, &u2, 8);
            const float2 f0 = __half22float2(hh.a);
            const float2 f1 = __half22float2(hh.b);
            return float4{f0.x, f0.y, f1.x, f1.y};
        }
        return photon_load_ring_f4(slot, is_v, raw_pos, feat4);
    };

    alignas(16) __shared__ struct {
        float rms_inv[16];
        union {
            struct {
                alignas(16) _Float16 W_s[128][64];
                alignas(16) _Float16 X_s[16][64];
            } gemm;
            alignas(16) float out_s[16][128];
        } u;
    } smem;

    // Pass 1: Compute exact RMS inverse for each of the tc chunks (2 chunks per wave).
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int ct = wave_id + u * 8;
        if (ct < tc) {
            const int raw_base = (c0 + ct) << photon.chunk_shift;
            float sq = 0.0f;
            for (int bt = 0; bt < B; ++bt) {
                for (int feat4 = lane; feat4 < 256; feat4 += 32) {
                    const float4 xv = load_f4(raw_base + bt, feat4);
                    sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
                }
            }
            sq = wave_sum_dpp32(sq);
            if (lane == 0) smem.rms_inv[ct] = rsqrtf(sq / float(in_dim) + epsilon);
        } else if (lane == 0) {
            smem.rms_inv[ct] = 0.0f;
        }
    }
    lds_sync();

    // Pass 2: K-tiled 128 x in_dim x 16 FP16->FP32 WMMA GEMM (k_tile = 64).
    InklingAccumulator acc{};
    const int ct_x = tid >> 4;
    const int k4_x = tid & 15;
    const int w_col8 = tid & 7;
    const int w_r0 = tid >> 3;

    #pragma nounroll
    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        // Load X_s[16][64] (1 float4 per thread)
        uint2 xpack{0u, 0u};
        if (ct_x < tc) {
            const int elem = k0 + k4_x * 4;
            const int bt = elem >> 10;
            const int feat4 = (elem & 1023) >> 2;
            const int raw_pos = ((c0 + ct_x) << photon.chunk_shift) + bt;
            const float4 xv = load_f4(raw_pos, feat4);
            const float4 nw = reinterpret_cast<const float4 *>(norm_w)[elem >> 2];
            const float inv = smem.rms_inv[ct_x];
            struct { Half2 a, b; } hp{
                Half2{static_cast<_Float16>(xv.x * inv * nw.x), static_cast<_Float16>(xv.y * inv * nw.y)},
                Half2{static_cast<_Float16>(xv.z * inv * nw.z), static_cast<_Float16>(xv.w * inv * nw.w)}
            };
            __builtin_memcpy(&xpack, &hp, 8);
        }
        *reinterpret_cast<uint2 *>(&smem.u.gemm.X_s[ct_x][k4_x * 4]) = xpack;

        // Load W_s[128][64] (4 uint4 per thread, 100% coalesced)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int wr = w_r0 + s * 32;
            *reinterpret_cast<uint4 *>(&smem.u.gemm.W_s[wr][w_col8 * 8]) =
                inkling_gload(reinterpret_cast<const uint4 *>(
                    proj_w + size_t(kv_head * dim + wr) * in_dim + k0 + w_col8 * 8));
        }
        lds_sync();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const InklingHalfFragment wf = inkling_load_frag(&smem.u.gemm.W_s[wave_id * 16 + a_lane][kk]);
            const InklingHalfFragment xf = inkling_load_frag(&smem.u.gemm.X_s[a_lane][kk]);
            acc = inkling_wmma_mma(wf, xf, acc);
        }
        lds_sync();
    }

    // Pass 3: Add bias -> LDS out_s[16][128] -> per-head K L2-clip / V RMSNorm + quantize + store.
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = wave_id * 16 + 2 * i + half_wave;
        smem.u.out_s[a_lane][d] = acc[i] + bias[kv_head * dim + d];
    }
    lds_sync();

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int ct = wave_id + u * 8;
        if (ct < tc && (c0 + ct) < photon.far_capacity) {
            const float4 fv = *reinterpret_cast<const float4 *>(&smem.u.out_s[ct][lane * 4]);
            photon_norm_and_store_head(is_v, kv_head, c0 + ct, slot.kv_kind, photon,
                fv.x, fv.y, fv.z, fv.w, lane);
        }
    }
}

// =============================================================================
// Bit-Exact Block-Diagonal PHOTON Fast Path (off_max == 0, Priv=0, 32 B LDS)
// =============================================================================
// Each block processes ALL 8 KV heads (wave_id = kv_head, lane = 0..31 -> 4 features/thread)
// for either K (blockIdx.x == 0) or V (blockIdx.x == 1). k_diag / v_diag layout: _Float16[B][1024].
__device__ __forceinline__ void photon_compress_one_chunk_from_ring_diag(
        const Slot & slot, const PhotonFarSlot & photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_diag, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_diag, const float * __restrict__ v_bias,
        int chunk_idx) {
    const int is_v = readfirst_dec_i(int(blockIdx.x));
    const int tid = int(threadIdx.x);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int B = readfirst_dec_i(photon.chunk_size);
    const int in_dim = readfirst_dec_i(B * kv_width);
    const int raw_base = readfirst_dec_i(chunk_idx << photon.chunk_shift);

    const float * __restrict__ norm_w = is_v ? v_norm : k_norm;
    const _Float16 * __restrict__ diag_w = is_v ? v_diag : k_diag;
    const float * __restrict__ bias = is_v ? v_bias : k_bias;

    alignas(16) __shared__ float wave_sq[8];
    float local_sq = 0.0f;
    for (int bt = 0; bt < B; ++bt) {
        const float4 xv = photon_load_ring_f4(slot, is_v, raw_base + bt, tid);
        local_sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, local_sq))));
    }
    const float wsq = wave_sum_dpp32(local_sq);
    if (lane == 0) wave_sq[wave_id] = wsq;
    lds_sync();
    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot_sq += wave_sq[w];
    const float rms_inv = rsqrtf(tot_sq / float(in_dim) + epsilon);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int bt = 0; bt < B; ++bt) {
        const float4 xv = photon_load_ring_f4(slot, is_v, raw_base + bt, tid);
        const float4 nw = inkling_gload(reinterpret_cast<const float4 *>(norm_w) + bt * 256 + tid);
        const uint2 dw_u = inkling_gload(reinterpret_cast<const uint2 *>(diag_w) + bt * 256 + tid);
        struct { Half2 a, b; } wh;
        __builtin_memcpy(&wh, &dw_u, 8);
        const _Float16 xh0 = static_cast<_Float16>(xv.x * rms_inv * nw.x);
        const _Float16 xh1 = static_cast<_Float16>(xv.y * rms_inv * nw.y);
        const _Float16 xh2 = static_cast<_Float16>(xv.z * rms_inv * nw.z);
        const _Float16 xh3 = static_cast<_Float16>(xv.w * rms_inv * nw.w);
        f0 = fmaf(float(wh.a[0]), float(xh0), f0);
        f1 = fmaf(float(wh.a[1]), float(xh1), f1);
        f2 = fmaf(float(wh.b[0]), float(xh2), f2);
        f3 = fmaf(float(wh.b[1]), float(xh3), f3);
    }
    const float4 bv = inkling_gload(reinterpret_cast<const float4 *>(bias) + tid);
    f0 += bv.x;
    f1 += bv.y;
    f2 += bv.z;
    f3 += bv.w;

    photon_norm_and_store_head(is_v, wave_id, chunk_idx, slot.kv_kind, photon, f0, f1, f2, f3, lane);
}

// HIP Graph-safe diagonal B=1 decode compressor. Grid: (2, 1), Block: 256.
__global__ __launch_bounds__(256, 4) void photon_compress_decode_step_diag(
        Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_diag, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_diag, const float * __restrict__ v_bias,
        InputStep step) {
    const int pos = readfirst_dec_i(step.position());
    if (((pos + 1) & (photon.chunk_size - 1)) != 0) return;
    const int chunk_idx = readfirst_dec_i(pos >> photon.chunk_shift);
    if (chunk_idx >= photon.far_capacity) return;
    photon_compress_one_chunk_from_ring_diag(slot, photon, k_norm, k_diag, k_bias, v_norm, v_diag, v_bias, chunk_idx);
}

// Diagonal host-range ring compressor (for settle_draft / settle_draft_tree). Grid: (2, num_chunks).
__global__ __launch_bounds__(256, 4) void photon_compress_ring_range_diag(
        Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_diag, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_diag, const float * __restrict__ v_bias,
        int first_chunk, int num_chunks) {
    const int bi = int(blockIdx.y);
    if (bi >= num_chunks) return;
    const int chunk_idx = readfirst_dec_i(first_chunk + bi);
    if (chunk_idx >= photon.far_capacity) return;
    photon_compress_one_chunk_from_ring_diag(slot, photon, k_norm, k_diag, k_bias, v_norm, v_diag, v_bias, chunk_idx);
}

// Diagonal HIP Graph-safe committed verify compressor. Grid: (2, max_new_chunks).
__global__ __launch_bounds__(256, 4) void photon_compress_verify_committed_diag(
        Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_diag, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_diag, const float * __restrict__ v_bias,
        const VerifyStep * __restrict__ dev_step, int pos_imm, int draft_start_imm, int count) {
    const int dstart = readfirst_dec_i(dev_step ? dev_step->draft_start : draft_start_imm);
    if (dstart >= 0) return;
    const int base_pos = readfirst_dec_i(dev_step ? dev_step->position : pos_imm);
    const int c_first = readfirst_dec_i(base_pos >> photon.chunk_shift);
    const int c_end = readfirst_dec_i((base_pos + count) >> photon.chunk_shift);
    const int chunk_idx = readfirst_dec_i(c_first + int(blockIdx.y));
    if (chunk_idx >= c_end || chunk_idx >= photon.far_capacity) return;
    photon_compress_one_chunk_from_ring_diag(slot, photon, k_norm, k_diag, k_bias, v_norm, v_diag, v_bias, chunk_idx);
}

// Diagonal prefill compressor (runs BEFORE global attention in wide_layer). Grid: (2, num_chunks), Block: 256.
__global__ __launch_bounds__(256, 4) void photon_compress_wide_diag(
        const WideScratch * __restrict__ wide, Slot slot, PhotonFarSlot photon,
        const float * __restrict__ k_norm, const _Float16 * __restrict__ k_diag, const float * __restrict__ k_bias,
        const float * __restrict__ v_norm, const _Float16 * __restrict__ v_diag, const float * __restrict__ v_bias,
        int position, int first_chunk, int num_chunks) {
    const int is_v = readfirst_dec_i(int(blockIdx.x));
    const int bi = readfirst_dec_i(int(blockIdx.y));
    if (bi >= num_chunks) return;
    const int chunk_idx = readfirst_dec_i(first_chunk + bi);
    if (chunk_idx >= photon.far_capacity) return;

    const int tid = int(threadIdx.x);
    const int wave_id = readfirst_dec_i(tid >> 5);
    const int lane = tid & 31;
    const int B = readfirst_dec_i(photon.chunk_size);
    const int in_dim = readfirst_dec_i(B * kv_width);
    const int raw_base = readfirst_dec_i(chunk_idx << photon.chunk_shift);

    const float * __restrict__ norm_w = is_v ? v_norm : k_norm;
    const _Float16 * __restrict__ diag_w = is_v ? v_diag : k_diag;
    const float * __restrict__ bias = is_v ? v_bias : k_bias;
    const __half * __restrict__ wide_kv = reinterpret_cast<const __half *>(is_v ? wide->value : wide->key);

    auto load_f4 = [&](int raw_pos, int feat4) -> float4 {
        if (raw_pos >= position) {
            const uint2 u2 = inkling_gload(
                reinterpret_cast<const uint2 *>(wide_kv + size_t(raw_pos - position) * kv_width) + feat4);
            struct { __half2 a, b; } hh;
            __builtin_memcpy(&hh, &u2, 8);
            const float2 f0 = __half22float2(hh.a);
            const float2 f1 = __half22float2(hh.b);
            return float4{f0.x, f0.y, f1.x, f1.y};
        }
        return photon_load_ring_f4(slot, is_v, raw_pos, feat4);
    };

    __shared__ float s_rms_inv;
    if (wave_id == 0) {
        float sq = 0.0f;
        for (int bt = 0; bt < B; ++bt) {
            for (int feat4 = lane; feat4 < 256; feat4 += 32) {
                const float4 xv = load_f4(raw_base + bt, feat4);
                sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
            }
        }
        sq = wave_sum_dpp32(sq);
        if (lane == 0) s_rms_inv = rsqrtf(sq / float(in_dim) + epsilon);
    }
    lds_sync();
    const float rms_inv = s_rms_inv;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int bt = 0; bt < B; ++bt) {
        const float4 xv = load_f4(raw_base + bt, tid);
        const float4 nw = inkling_gload(reinterpret_cast<const float4 *>(norm_w) + bt * 256 + tid);
        const uint2 dw_u = inkling_gload(reinterpret_cast<const uint2 *>(diag_w) + bt * 256 + tid);
        struct { Half2 a, b; } wh;
        __builtin_memcpy(&wh, &dw_u, 8);
        const _Float16 xh0 = static_cast<_Float16>(xv.x * rms_inv * nw.x);
        const _Float16 xh1 = static_cast<_Float16>(xv.y * rms_inv * nw.y);
        const _Float16 xh2 = static_cast<_Float16>(xv.z * rms_inv * nw.z);
        const _Float16 xh3 = static_cast<_Float16>(xv.w * rms_inv * nw.w);
        f0 = fmaf(float(wh.a[0]), float(xh0), f0);
        f1 = fmaf(float(wh.a[1]), float(xh1), f1);
        f2 = fmaf(float(wh.b[0]), float(xh2), f2);
        f3 = fmaf(float(wh.b[1]), float(xh3), f3);
    }
    const float4 bv = inkling_gload(reinterpret_cast<const float4 *>(bias) + tid);
    f0 += bv.x;
    f1 += bv.y;
    f2 += bv.z;
    f3 += bv.w;

    photon_norm_and_store_head(is_v, wave_id, chunk_idx, slot.kv_kind, photon, f0, f1, f2, f3, lane);
}

// =============================================================================
// PHOTON Q8 Global Decode Near-Split8 + Far + Fused Merge (when --kv-type q8)
// =============================================================================
__global__ __launch_bounds__(256, 4) void attend_decode_photon_q8_near_split8(
        const float * __restrict__ q, const float * __restrict__ r,
        const float * __restrict__ q_scale, const float * __restrict__ r_scale,
        const float * __restrict__ bias, const float * __restrict__ sink,
        const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ k_conv, const float * __restrict__ v_conv,
        const float * __restrict__ k_dynamic, const float * __restrict__ v_dynamic,
        Slot slot, InputStep step, bool need_prepare_kv,
        UndoVisit * undo, int partial_base, float * __restrict__ partial) {
    const int kv_head = blockIdx.x;
    const int c = blockIdx.y;
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int position = readfirst_dec_i(step.position());
    const int far_raw = readfirst_dec_i(max(0, position - window + 1));
    const int near_start = readfirst_dec_i(far_raw & ~255);
    const int total_near = readfirst_dec_i(position + 1 - near_start);
    const int c_start = readfirst_dec_i(near_start + (total_near * c) / 8);
    const int c_end = readfirst_dec_i(near_start + (total_near * (c + 1)) / 8);
    const bool is_cur_chunk = need_prepare_kv && (position >= c_start) && (position < c_end);

    if (c_start >= c_end) {
        if (threadIdx.x < dim) {
            const int col = threadIdx.x;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int head = kv_head * 3 + g;
                float * dst = partial + (size_t(partial_base + c) * q_heads + head) * partial_width;
                dst[col] = 0.0f;
                if (col == 0) {
                    dst[dim] = -INFINITY;
                    dst[dim + 1] = 0.0f;
                }
            }
        }
        return;
    }

    alignas(16) __shared__ union {
        struct {
            alignas(16) uint32_t q_i8[3][32];
            float q_sc[3];
            alignas(16) Half2 qh0[3][32];
            alignas(16) Half2 qh1[3][32];
            alignas(16) float rval[3][32];
            alignas(16) uint2 k_cur[32];
            alignas(16) uint2 v_cur[32];
        } prep;
        struct {
            alignas(16) float s_sum[8][132];
            float s_max[8];
            float s_norm[8];
        } red1;
    } smem;

    if (wave_id < 3) {
        prepare_q_rel_q8_wave(q, r, q_scale, r_scale, kv_head * 3 + wave_id, position, false, lane,
            true, is_cur_chunk, smem.prep.qh0[wave_id][lane], smem.prep.qh1[wave_id][lane], smem.prep.rval[wave_id][lane],
            smem.prep.q_i8[wave_id][lane], smem.prep.q_sc[wave_id], true);
    } else if (is_cur_chunk) {
        if (wave_id == 3) {
            prepare_k_head_wave_lowreg(k, k_conv, k_dynamic, slot, position, kv_head, lane, undo, smem.prep.k_cur);
        } else if (wave_id == 4) {
            prepare_v_head_wave_lowreg(v, v_conv, v_dynamic, slot, position, kv_head, lane, undo, smem.prep.v_cur);
        }
    }
    lds_sync();

    const float sink_val[3] = {
        readfirst_dec_f(sink[kv_head * 3 + 0]),
        readfirst_dec_f(sink[kv_head * 3 + 1]),
        readfirst_dec_f(sink[kv_head * 3 + 2])
    };
    const uint32_t q_i8[3] = {smem.prep.q_i8[0][lane], smem.prep.q_i8[1][lane], smem.prep.q_i8[2][lane]};
    const float q_sc_attn[3] = {
        readfirst_dec_f(smem.prep.q_sc[0]),
        readfirst_dec_f(smem.prep.q_sc[1]),
        readfirst_dec_f(smem.prep.q_sc[2])
    };
    float sums[3][4]{};
    float max_score[3] = {-INFINITY, -INFINITY, -INFINITY};
    float norm[3] = {0.0f, 0.0f, 0.0f};

    constexpr float log2e = 1.4426950408889634f;
    const float r_val[3] = {
        (lane < rel_width) ? smem.prep.rval[0][lane] : 0.0f,
        (lane < rel_width) ? smem.prep.rval[1][lane] : 0.0f,
        (lane < rel_width) ? smem.prep.rval[2][lane] : 0.0f
    };
    const int p_toks = kv_q8_slot_page_tokens(slot.capacity);
    const size_t sc_off = size_t(p_toks) * kv_width;
    const int hist_end = readfirst_dec_i(is_cur_chunk ? min(c_end, position) : c_end);

    for (int p = c_start + wave_id; p < hist_end; p += 8) {
        const int row_i = wrap_q8_row(p, slot.capacity);
        const int page_idx = uint32_t(row_i) >> 11;
        const int in_page = row_i & 2047;
        const char * const kp = slot.k_pages[page_idx];
        const char * const vp = slot.v_pages[page_idx];
        const uint32_t k_u = reinterpret_cast<const uint32_t *>(kp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
        const uint32_t v_u = reinterpret_cast<const uint32_t *>(vp)[(size_t(in_page) * kv_heads + kv_head) * 32 + lane];
        const float k_sc = __half2float(reinterpret_cast<const __half *>(kp + sc_off)[size_t(kv_head) * p_toks + in_page]);
        const float v_sc = __half2float(reinterpret_cast<const __half *>(vp + sc_off)[size_t(kv_head) * p_toks + in_page]);
        const float v0 = float(int8_t(v_u & 0xFFu));
        const float v1 = float(int8_t((v_u >> 8) & 0xFFu));
        const float v2 = float(int8_t((v_u >> 16) & 0xFFu));
        const float v3 = float(int8_t((v_u >> 24) & 0xFFu));
        const int dist = position - p;
        const bool in_win = (dist < window);
        const float b_val = (in_win && lane < rel_width) ? bias[dist * rel_width + lane] : 0.0f;
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            const float rd = in_win ? wave_sum_dpp32(r_val[g] * b_val) : 0.0f;
            const float mask_log2 = __half2float(__float2half_rn(rd - sink_val[g])) * log2e;
            const float dot = wave_sum_dpp32(float(inkling_sudot4(k_u, q_i8[g], 0))) * k_sc;
            const float sc = fmaf(dot, q_sc_attn[g] * log2e, mask_log2);
            const float ms = max_score[g];
            if (sc > ms) {
                const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - sc);
                norm[g] = fmaf(norm[g], ow, 1.0f);
                sums[g][0] = fmaf(sums[g][0], ow, v_sc * v0);
                sums[g][1] = fmaf(sums[g][1], ow, v_sc * v1);
                sums[g][2] = fmaf(sums[g][2], ow, v_sc * v2);
                sums[g][3] = fmaf(sums[g][3], ow, v_sc * v3);
                max_score[g] = sc;
            } else {
                const float w = exp2f(sc - ms);
                const float wv = w * v_sc;
                norm[g] += w;
                sums[g][0] = fmaf(wv, v0, sums[g][0]);
                sums[g][1] = fmaf(wv, v1, sums[g][1]);
                sums[g][2] = fmaf(wv, v2, sums[g][2]);
                sums[g][3] = fmaf(wv, v3, sums[g][3]);
            }
        }
    }
    if (is_cur_chunk && wave_id == 0) {
        const uint2 ku = smem.prep.k_cur[lane];
        const uint2 vu = smem.prep.v_cur[lane];
        struct { __half2 a, b; } kh, vh;
        __builtin_memcpy(&kh, &ku, 8);
        __builtin_memcpy(&vh, &vu, 8);
        const float2 kf0 = __half22float2(kh.a), kf1 = __half22float2(kh.b);
        const float2 vf0 = __half22float2(vh.a), vf1 = __half22float2(vh.b);
        const float b_val = (lane < rel_width) ? bias[lane] : 0.0f;
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            const Half2 q0 = smem.prep.qh0[g][lane];
            const Half2 q1 = smem.prep.qh1[g][lane];
            const float qk = fmaf(float(q0[0]), kf0.x, fmaf(float(q0[1]), kf0.y,
                             fmaf(float(q1[0]), kf1.x, float(q1[1]) * kf1.y)));
            const float dot = wave_sum_dpp32(qk) * scale_attn;
            const float rd = wave_sum_dpp32(r_val[g] * b_val);
            const float sc = fmaf(dot, log2e, __half2float(__float2half_rn(rd - sink_val[g])) * log2e);
            const float ms = max_score[g];
            if (sc > ms) {
                const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - sc);
                norm[g] = fmaf(norm[g], ow, 1.0f);
                sums[g][0] = fmaf(sums[g][0], ow, vf0.x);
                sums[g][1] = fmaf(sums[g][1], ow, vf0.y);
                sums[g][2] = fmaf(sums[g][2], ow, vf1.x);
                sums[g][3] = fmaf(sums[g][3], ow, vf1.y);
                max_score[g] = sc;
            } else {
                const float w = exp2f(sc - ms);
                norm[g] += w;
                sums[g][0] = fmaf(w, vf0.x, sums[g][0]);
                sums[g][1] = fmaf(w, vf0.y, sums[g][1]);
                sums[g][2] = fmaf(w, vf1.x, sums[g][2]);
                sums[g][3] = fmaf(w, vf1.y, sums[g][3]);
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        lds_sync();
        *reinterpret_cast<float4 *>(&smem.red1.s_sum[wave_id][lane * 4]) =
            *reinterpret_cast<const float4 *>(&sums[g][0]);
        if (lane == 0) {
            smem.red1.s_max[wave_id] = max_score[g];
            smem.red1.s_norm[wave_id] = norm[g];
        }
        lds_sync();
        if (threadIdx.x < dim) {
            const int col = threadIdx.x;
            const int head = kv_head * 3 + g;
            float * dst = partial + (size_t(partial_base + c) * q_heads + head) * partial_width;
            float maximum = smem.red1.s_max[0];
            #pragma unroll
            for (int s = 1; s < 8; ++s) maximum = fmaxf(maximum, smem.red1.s_max[s]);
            float total = 0.0f;
            float value = 0.0f;
            if (maximum > -INFINITY) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float sm = smem.red1.s_max[s];
                    if (sm > -INFINITY) {
                        const float w = exp2f(sm - maximum);
                        value = fmaf(smem.red1.s_sum[s][col], w, value);
                        total = fmaf(smem.red1.s_norm[s], w, total);
                    }
                }
            }
            dst[col] = value;
            if (col == 0) {
                dst[dim] = maximum;
                dst[dim + 1] = total;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void attend_decode_photon_q8_far(
        const float * __restrict__ q, const float * __restrict__ r,
        const float * __restrict__ q_scale, const float * __restrict__ r_scale,
        const float * __restrict__ sink,
        PhotonFarSlot photon, InputStep step, int n_splits, float * __restrict__ partial,
        const float * __restrict__ gate, float * __restrict__ output,
        InklingQ8Act * __restrict__ out_q8, uint32_t * __restrict__ done_attn) {
    const int kv_head = blockIdx.x; // 0..7
    const int split_id = blockIdx.y; // 0..n_splits-1
    const int wave_id = readfirst_dec_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int position = readfirst_dec_i(step.position());
    const int far_raw = readfirst_dec_i(max(0, position - window + 1));
    const int far_end_raw = readfirst_dec_i(far_raw & ~255);
    const int far_slots = readfirst_dec_i(far_end_raw >> photon.chunk_shift);
    constexpr float log2e = 1.4426950408889634f;

    alignas(16) __shared__ union {
        struct {
            alignas(16) uint32_t q_i8[3][32];
            float q_sc[3];
        } prep;
        struct {
            alignas(16) float s_sum[8][132];
            float s_max[8];
            float s_norm[8];
        } red1;
    } smem;

    if (far_slots <= 0) {
        if (threadIdx.x < dim) {
            const int col = threadIdx.x;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int head = kv_head * 3 + g;
                float * dst = partial + (size_t(split_id) * q_heads + head) * partial_width;
                dst[col] = 0.0f;
                if (col == 0) {
                    dst[dim] = -INFINITY;
                    dst[dim + 1] = 0.0f;
                }
            }
        }
    } else {
        if (wave_id < 3) {
            Half2 d_qh0{}, d_qh1{};
            float d_rv = 0.0f;
            prepare_q_rel_q8_wave(q, r, q_scale, r_scale, kv_head * 3 + wave_id, position, false, lane,
                true, false, d_qh0, d_qh1, d_rv,
                smem.prep.q_i8[wave_id][lane], smem.prep.q_sc[wave_id], false);
        }
        lds_sync();

        const uint32_t q_i8[3] = {smem.prep.q_i8[0][lane], smem.prep.q_i8[1][lane], smem.prep.q_i8[2][lane]};
        float q_sc_log2[3], far_mask_log2[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int head = kv_head * 3 + g;
            q_sc_log2[g] = readfirst_dec_f(smem.prep.q_sc[g]) * log2e;
            const float cb = photon.coarse_bias ? photon.coarse_bias[head] : 0.0f;
            far_mask_log2[g] = (cb - readfirst_dec_f(sink[head])) * log2e;
        }

        float sums[3][4]{};
        float max_score[3] = {-INFINITY, -INFINITY, -INFINITY};
        float norm[3] = {0.0f, 0.0f, 0.0f};

        const int total_tiles = (far_slots + 31) >> 5;
        const int t0 = (split_id * total_tiles) / n_splits;
        const int t1 = ((split_id + 1) * total_tiles) / n_splits;
        const int s_begin = t0 * 32;
        const int s_end = min(far_slots, t1 * 32);
        const int p_toks = kv_q8_slot_page_tokens(photon.far_capacity);
        const size_t sc_off = size_t(p_toks) * kv_width;

        for (int idx = s_begin + wave_id; idx < s_end; idx += 8) {
            const int page_idx = idx >> 11;
            const int in_page = idx & 2047;
            const char * const kp = photon.k_pages[page_idx];
            const char * const vp = photon.v_pages[page_idx];
            const uint32_t k_u = inkling_ntload(
                reinterpret_cast<const uint32_t *>(kp) + (size_t(in_page) * kv_heads + kv_head) * 32 + lane);
            const uint32_t v_u = inkling_ntload(
                reinterpret_cast<const uint32_t *>(vp) + (size_t(in_page) * kv_heads + kv_head) * 32 + lane);
            const float k_sc = __half2float(reinterpret_cast<const __half *>(kp + sc_off)[size_t(kv_head) * p_toks + in_page]);
            const float v_sc = __half2float(reinterpret_cast<const __half *>(vp + sc_off)[size_t(kv_head) * p_toks + in_page]);
            const float v0 = float(int8_t(v_u & 0xFFu));
            const float v1 = float(int8_t((v_u >> 8) & 0xFFu));
            const float v2 = float(int8_t((v_u >> 16) & 0xFFu));
            const float v3 = float(int8_t((v_u >> 24) & 0xFFu));
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int32_t d4 = inkling_sudot4(k_u, q_i8[g], 0);
                const float dot = wave_sum_dpp32(float(d4)) * k_sc;
                const float sc = fmaf(dot, q_sc_log2[g], far_mask_log2[g]);
                const float ms = max_score[g];
                if (sc > ms) {
                    const float ow = (ms == -INFINITY) ? 0.0f : exp2f(ms - sc);
                    norm[g] = fmaf(norm[g], ow, 1.0f);
                    sums[g][0] = fmaf(sums[g][0], ow, v_sc * v0);
                    sums[g][1] = fmaf(sums[g][1], ow, v_sc * v1);
                    sums[g][2] = fmaf(sums[g][2], ow, v_sc * v2);
                    sums[g][3] = fmaf(sums[g][3], ow, v_sc * v3);
                    max_score[g] = sc;
                } else {
                    const float w = exp2f(sc - ms);
                    const float wv = w * v_sc;
                    norm[g] += w;
                    sums[g][0] = fmaf(wv, v0, sums[g][0]);
                    sums[g][1] = fmaf(wv, v1, sums[g][1]);
                    sums[g][2] = fmaf(wv, v2, sums[g][2]);
                    sums[g][3] = fmaf(wv, v3, sums[g][3]);
                }
            }
        }

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            lds_sync();
            *reinterpret_cast<float4 *>(&smem.red1.s_sum[wave_id][lane * 4]) =
                *reinterpret_cast<const float4 *>(&sums[g][0]);
            if (lane == 0) {
                smem.red1.s_max[wave_id] = max_score[g];
                smem.red1.s_norm[wave_id] = norm[g];
            }
            lds_sync();
            if (threadIdx.x < dim) {
                const int col = threadIdx.x;
                const int head = kv_head * 3 + g;
                float * dst = partial + (size_t(split_id) * q_heads + head) * partial_width;
                float maximum = smem.red1.s_max[0];
                #pragma unroll
                for (int s = 1; s < 8; ++s) maximum = fmaxf(maximum, smem.red1.s_max[s]);
                float total = 0.0f;
                float value = 0.0f;
                if (maximum > -INFINITY) {
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        const float sm = smem.red1.s_max[s];
                        if (sm > -INFINITY) {
                            const float w = exp2f(sm - maximum);
                            value = fmaf(smem.red1.s_sum[s][col], w, value);
                            total = fmaf(smem.red1.s_norm[s], w, total);
                        }
                    }
                }
                dst[col] = value;
                if (col == 0) {
                    dst[dim] = maximum;
                    dst[dim + 1] = total;
                }
            }
        }
    }

    // Fused merge of all (n_splits far + 8 near) partials for the 3 Q heads of kv_head.
    if (done_attn && inkling_last_block_arrive(&done_attn[kv_head * 32], n_splits)) {
        const int total_partials = n_splits + 8;
        if (threadIdx.x < dim) {
            const int col = threadIdx.x;
            const int sub4 = col >> 5;
            const int q_lane = col & 31;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int head = kv_head * 3 + g;
                float f_max = 0.0f;
                for (int c = 0; c < total_partials; ++c) {
                    const float * row = partial + (size_t(c) * q_heads + head) * partial_width;
                    f_max = fmaxf(f_max, row[dim]);
                }
                float f_total = exp2f(-f_max);
                float f_val = 0.0f;
                for (int c = 0; c < total_partials; ++c) {
                    const float * row = partial + (size_t(c) * q_heads + head) * partial_width;
                    const float sm = row[dim];
                    if (sm > -INFINITY) {
                        const float w = exp2f(sm - f_max);
                        f_val = fmaf(row[col], w, f_val);
                        f_total = fmaf(row[dim + 1], w, f_total);
                    }
                }
                const int offset = head * dim + col;
                const float out_v = f_val / (f_total * (1.0f + exp2f(-gate[offset] * log2e)));
                if (output) output[offset] = out_v;
                if (out_q8) inkling_quantize_wave_q8(out_v, out_q8[head * 4 + sub4], q_lane);
            }
        }
    }
}

} // namespace

#endif
