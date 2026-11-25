#ifndef INKLING_WMMA_HIP_HPP
#define INKLING_WMMA_HIP_HPP

// gfx1100 wave32. Each lane in the two half waves supplies the same A row
// and B column. The FP32 accumulator stores alternating output rows.
using InklingHalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using InklingAccumulator = float __attribute__((ext_vector_type(8)));

template<class A, class B>
__device__ __forceinline__ InklingAccumulator inkling_wmma_dot(int columns, A weight, B input) {
    InklingAccumulator accumulator{};
    for (int base = 0; base < columns; base += 16) {
        InklingHalfFragment a, b;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            a[j] = static_cast<_Float16>(weight(base + j));
            b[j] = static_cast<_Float16>(input(base + j));
        }
        #if defined(__HIP_DEVICE_COMPILE__)
        accumulator = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, accumulator);
        #endif
    }
    return accumulator;
}

struct InklingAccumulatorPair {
    InklingAccumulator first{}, second{};
};

// A loaders produce one already-unpacked 16-value fragment. Share the B
// fragment when projecting gate/up or gain/forget together.
template<bool pair, class A, class G, class B>
__device__ __forceinline__ InklingAccumulatorPair inkling_wmma_fragments(int columns,
        A weight, G second_weight, B input) {
    InklingAccumulatorPair result;
    for (int base = 0; base < columns; base += 16) {
        const auto first = weight(base);
        InklingHalfFragment b;
        #pragma unroll
        for (int i = 0; i < 16; ++i) b[i] = static_cast<_Float16>(input(base + i));
        #if defined(__HIP_DEVICE_COMPILE__)
        result.first = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(first, b, result.first);
        if constexpr (pair) {
            result.second = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(second_weight(base), b, result.second);
        }
        #endif
    }
    return result;
}

__device__ __forceinline__ InklingHalfFragment inkling_f32_fragment(const float * x) {
    InklingHalfFragment result;
    #pragma unroll
    for (int i = 0; i < 16; ++i) result[i] = static_cast<_Float16>(x[i]);
    return result;
}

__device__ __forceinline__ InklingHalfFragment inkling_load_frag(const _Float16 * ptr) {
    InklingHalfFragment frag;
    __builtin_memcpy(&frag, ptr, sizeof(frag));
    return frag;
}

__device__ __forceinline__ InklingHalfFragment inkling_load_frag_swz32(
        const _Float16 (*buf)[32], int row, int kk) {
    const int c8 = kk >> 3;
    const int swz = (row >> 1) & 3;
    const uint4 lo = *reinterpret_cast<const uint4 *>(&buf[row][(c8 ^ swz) * 8]);
    const uint4 hi = *reinterpret_cast<const uint4 *>(&buf[row][((c8 + 1) ^ swz) * 8]);
    InklingHalfFragment frag;
    __builtin_memcpy(&frag, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&frag) + 16, &hi, 16);
    return frag;
}

template<int ByteOffset = 0>
__device__ __forceinline__ InklingHalfFragment inkling_load_frag_lds_off(
        const _Float16 * ptr0, const _Float16 * ptr1) {
    uint4 lo, hi;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t a0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr0));
    const uint32_t a1 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr1));
    asm volatile("ds_load_b128 %0, %1 offset:%2" : "=v"(lo) : "v"(a0), "i"(ByteOffset) : "memory");
    asm volatile("ds_load_b128 %0, %1 offset:%2" : "=v"(hi) : "v"(a1), "i"(ByteOffset) : "memory");
#else
    lo = *reinterpret_cast<const uint4 *>(reinterpret_cast<const char *>(ptr0) + ByteOffset);
    hi = *reinterpret_cast<const uint4 *>(reinterpret_cast<const char *>(ptr1) + ByteOffset);
#endif
    InklingHalfFragment frag;
    __builtin_memcpy(&frag, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char *>(&frag) + 16, &hi, 16);
    return frag;
}

__device__ __forceinline__ InklingAccumulator inkling_wmma_mma(
        InklingHalfFragment a, InklingHalfFragment b, InklingAccumulator acc) {
    #if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    #else
    return acc;
    #endif
}

using InklingHalf2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void inkling_u8x4_to_frag(
        uint32_t u, InklingHalf2 sc2, InklingHalfFragment & frag, int offset) {
    const uint32_t b01 = __builtin_amdgcn_perm(0x00006464u, u, 0x04010400u);
    const uint32_t b23 = __builtin_amdgcn_perm(0x00006464u, u, 0x04030402u);
    InklingHalf2 h01, h23;
    __builtin_memcpy(&h01, &b01, 4);
    __builtin_memcpy(&h23, &b23, 4);
    constexpr InklingHalf2 neg_bias{static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    h01 = (h01 + neg_bias) * sc2;
    h23 = (h23 + neg_bias) * sc2;
    frag[offset + 0] = h01[0];
    frag[offset + 1] = h01[1];
    frag[offset + 2] = h23[0];
    frag[offset + 3] = h23[1];
}

__device__ __forceinline__ void inkling_i8x4_to_frag(
        uint32_t raw, InklingHalf2 sc2, InklingHalfFragment & frag, int offset) {
    inkling_u8x4_to_frag(raw ^ 0x80808080u, sc2, frag, offset);
}

__device__ __forceinline__ uint4 inkling_u8x8_to_u4(
        uint32_t u0, uint32_t u1, InklingHalf2 sc2) {
    constexpr InklingHalf2 neg_bias{static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    const uint32_t a01 = __builtin_amdgcn_perm(0x00006464u, u0, 0x04010400u);
    const uint32_t a23 = __builtin_amdgcn_perm(0x00006464u, u0, 0x04030402u);
    const uint32_t b01 = __builtin_amdgcn_perm(0x00006464u, u1, 0x04010400u);
    const uint32_t b23 = __builtin_amdgcn_perm(0x00006464u, u1, 0x04030402u);
    InklingHalf2 h0, h1, h2, h3;
    __builtin_memcpy(&h0, &a01, 4);
    __builtin_memcpy(&h1, &a23, 4);
    __builtin_memcpy(&h2, &b01, 4);
    __builtin_memcpy(&h3, &b23, 4);
    struct { InklingHalf2 p0, p1, p2, p3; } packed{
        (h0 + neg_bias) * sc2, (h1 + neg_bias) * sc2,
        (h2 + neg_bias) * sc2, (h3 + neg_bias) * sc2
    };
    uint4 out;
    __builtin_memcpy(&out, &packed, 16);
    return out;
}

__device__ __forceinline__ void inkling_convert_rows_f32_to_f16_device(
        const float * src, _Float16 * dst, int cols) {
    const int row = blockIdx.y;
    const float4 * rsrc = reinterpret_cast<const float4 *>(src + size_t(row) * cols);
    uint4 * rdst = reinterpret_cast<uint4 *>(dst + size_t(row) * cols);
    const int vecs = cols >> 3;
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < vecs; i8 += gridDim.x * blockDim.x) {
        const float4 a = rsrc[2 * i8 + 0];
        const float4 b = rsrc[2 * i8 + 1];
        struct {
            InklingHalf2 h0, h1, h2, h3;
        } packed{
            InklingHalf2{static_cast<_Float16>(a.x), static_cast<_Float16>(a.y)},
            InklingHalf2{static_cast<_Float16>(a.z), static_cast<_Float16>(a.w)},
            InklingHalf2{static_cast<_Float16>(b.x), static_cast<_Float16>(b.y)},
            InklingHalf2{static_cast<_Float16>(b.z), static_cast<_Float16>(b.w)}
        };
        uint4 u;
        __builtin_memcpy(&u, &packed, 16);
        rdst[i8] = u;
    }
}

struct alignas(16) InklingQ8Act {
    uint32_t q[8];
    float scale;
    float pad[3];
};
static_assert(sizeof(InklingQ8Act) == 48);

__device__ __forceinline__ int32_t inkling_sudot4(uint32_t a, uint32_t b, int32_t acc) {
    #if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
    #else
    return acc;
    #endif
}

__device__ __forceinline__ void inkling_quantize_wave_q8(float v, InklingQ8Act & dst, int lane) {
    float amax = fabsf(v);
#if defined(__HIP_DEVICE_COMPILE__)
    amax = fmaxf(amax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0xb1, 0xf, 0xf, true)));
    amax = fmaxf(amax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0x4e, 0xf, 0xf, true)));
    amax = fmaxf(amax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0x114, 0xf, 0xf, true)));
    amax = fmaxf(amax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0x118, 0xf, 0xf, true)));
    const int ia = __float_as_int(amax);
    amax = fmaxf(__int_as_float(__builtin_amdgcn_readlane(ia, 15)),
                 __int_as_float(__builtin_amdgcn_readlane(ia, 31)));
#else
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
#endif
    const float sc = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int qv = __float2int_rn(v * inv);
    qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
    const uint32_t b0 = uint32_t(uint8_t(int8_t(qv)));
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t b1 = uint32_t(__builtin_amdgcn_mov_dpp(int(b0), 0xb1, 0xf, 0xf, true));
    const uint32_t b2 = uint32_t(__builtin_amdgcn_mov_dpp(int(b0), 0x4e, 0xf, 0xf, true));
    const uint32_t b3 = uint32_t(__builtin_amdgcn_mov_dpp(int(b0), 0x1b, 0xf, 0xf, true));
#else
    const uint32_t b1 = __shfl_down(b0, 1, 32);
    const uint32_t b2 = __shfl_down(b0, 2, 32);
    const uint32_t b3 = __shfl_down(b0, 3, 32);
#endif
    const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if ((lane & 3) == 0) dst.q[lane >> 2] = packed;
    if (lane == 0) dst.scale = sc;
}

__device__ __forceinline__ bool inkling_last_block_arrive(uint32_t * counter, uint32_t total_blocks) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
    __shared__ uint32_t is_last;
    if (threadIdx.x == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(
            counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool last = (prev + 1u == total_blocks);
        if (last) {
            #if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory");
            #endif
            __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        is_last = last ? 1u : 0u;
    }
    __syncthreads();
    return is_last != 0u;
}

__device__ __forceinline__ uint32_t inkling_load_gl2_u32(const uint32_t * ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t v;
    const uint32_t z = 0;
    asm volatile(
        "global_load_b32 %0, %1, %2 glc dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=v"(v) : "v"(z), "s"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void inkling_grid_barrier(
        uint32_t * arrive, uint32_t * sense, uint32_t expected) {
    (void)arrive;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0x0\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
    if (threadIdx.x == 0) {
        const uint32_t old = __hip_atomic_fetch_add(
            sense, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t nxt = (old + (1u << 16)) & 0xffff0000u;
        if ((old & 0xffffu) + 1u == expected) {
            __hip_atomic_store(sense, nxt, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while ((inkling_load_gl2_u32(sense) & 0xffff0000u) != nxt) {
            }
        }
        #if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory");
        #endif
    }
    __syncthreads();
}

#endif
