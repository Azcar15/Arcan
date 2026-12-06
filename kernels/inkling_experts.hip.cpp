#define INKLING_BUILD_DLL
#include "inkling_experts.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "inkling_wmma.hip.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr int width = 2304;
constexpr int intermediate = 1152;
constexpr int routes = 8;
constexpr int expert_count = 128;
constexpr int rows_per_block = 4;

using ExpertGroup = inkling_expert_group;
using ExpertTile = inkling_expert_tile;
static_assert(sizeof(ExpertGroup) == 6 * sizeof(int));
static_assert(sizeof(ExpertTile) == 3 * sizeof(int));

struct IQ4NL {
    __half scale;
    uint8_t packed[16];
};
struct Q8 {
    __half scale;
    int8_t values[32];
};
struct alignas(16) Q8Tile16 {
    uint32_t values[16][8];
    __half scales[16];
};
struct alignas(16) IQ4Tile16 {
    uint32_t packed[16][4];
    __half scales[16];
};
struct NVFP4 {
    uint8_t d[4];
    uint8_t qs[32];
};
struct alignas(16) NVFP4Tile16 {
    uint32_t packed[16][4];
    uint16_t scales[16]; // low byte = UE4M3 d_lo (k=0..15), high byte = UE4M3 d_hi (k=16..31)
};
struct Q5K {
    __half d;
    __half dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct alignas(16) Q5KTile16 {
    uint32_t packed[16][4];
    uint2 meta[16]; // .x = 32-bit qh mask (bit l = 5th bit of weight l), .y = Half2{d1, -m1}
};
static_assert(sizeof(IQ4NL) == 18 && sizeof(Q8) == 34 && sizeof(NVFP4) == 36 && sizeof(Q5K) == 176);
static_assert(sizeof(Q8Tile16) == 544 && sizeof(IQ4Tile16) == 288 && sizeof(NVFP4Tile16) == 288 && sizeof(Q5KTile16) == 384);

using Half2 = _Float16 __attribute__((ext_vector_type(2)));

template<class Quant>
struct QuantTraits {
    static constexpr bool repacked = false;
};
template<>
struct QuantTraits<Q8Tile16> {
    static constexpr bool repacked = true;
};
template<>
struct QuantTraits<IQ4Tile16> {
    static constexpr bool repacked = true;
};
template<>
struct QuantTraits<NVFP4Tile16> {
    static constexpr bool repacked = true;
};
template<>
struct QuantTraits<Q5KTile16> {
    static constexpr bool repacked = true;
};

__device__ __forceinline__ uint32_t q5k_unpack_4(uint32_t nibs, uint32_t qh4) {
    return (nibs & 0x0f0f0f0fu) | (((qh4 & 0xFu) * 0x02040810u) & 0x10101010u);
}

struct Ue4m3Lut128 {
    uint16_t v[128];
};
constexpr Ue4m3Lut128 make_ue4m3_lut128_ps(int shift) {
    Ue4m3Lut128 t{};
    constexpr uint16_t sub[8] = {0x0000u, 0x1400u, 0x1800u, 0x1A00u, 0x1C00u, 0x1D00u, 0x1E00u, 0x1F00u};
    auto shift_f16 = [&](uint16_t raw) -> uint16_t {
        if (raw == 0u || shift <= 0) return raw;
        const int exp = int((raw >> 10) & 31u);
        const int ne = exp - shift;
        if (ne > 0) return static_cast<uint16_t>((ne << 10) | (raw & 0x3FFu));
        const int rsh = 1 - ne;
        return (rsh < 11) ? static_cast<uint16_t>((0x400u | (raw & 0x3FFu)) >> rsh) : 0u;
    };
    for (uint32_t i = 0; i < 8; ++i) t.v[i] = shift_f16(sub[i]);
    for (uint32_t i = 8; i < 127; ++i) t.v[i] = shift_f16(static_cast<uint16_t>((i + 0x38u) << 7));
    t.v[127] = 0x0000u;
    return t;
}
__device__ __constant__ Ue4m3Lut128 k_ue4m3_f16_lut = make_ue4m3_lut128_ps(0);
__device__ __constant__ Ue4m3Lut128 k_ue4m3_f16_lut_ps5 = make_ue4m3_lut128_ps(5);

// Direct FP16 high-byte lookup for NVFP4 (E2M1 x 2): {0,1,2,3,4,6,8,12} all have FP16 low byte == 0x00
// and high bytes {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A}, sign bit in bit 3 -> 0x80 via << 4.
__device__ __forceinline__ uint2 nvfp4_4_to_f16x4(uint32_t n4, Half2 sc2) {
    const uint32_t hi4 = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, n4 & 0x07070707u)
                       | ((n4 & 0x08080808u) << 4);
    const uint32_t p01 = __builtin_amdgcn_perm(hi4, 0u, 0x050c040cu);
    const uint32_t p23 = __builtin_amdgcn_perm(hi4, 0u, 0x070c060cu);
    Half2 h01, h23;
    __builtin_memcpy(&h01, &p01, 4);
    __builtin_memcpy(&h23, &p23, 4);
    h01 = h01 * sc2;
    h23 = h23 * sc2;
    uint2 out;
    __builtin_memcpy(&out.x, &h01, 4);
    __builtin_memcpy(&out.y, &h23, 4);
    return out;
}

template<int SHIFT_EXP>
__device__ __forceinline__ _Float16 ue4m3_lut_f16(uint32_t x) {
    const uint16_t h16 = (SHIFT_EXP == 5)
        ? k_ue4m3_f16_lut_ps5.v[x & 0x7Fu]
        : k_ue4m3_f16_lut.v[x & 0x7Fu];
    _Float16 out;
    __builtin_memcpy(&out, &h16, 2);
    if constexpr (SHIFT_EXP > 0 && SHIFT_EXP != 5) {
        return out * static_cast<_Float16>(1.0f / float(1 << SHIFT_EXP));
    }
    return out;
}

__device__ __forceinline__ _Float16 ue4m3_to_f16(uint32_t x) {
    const uint32_t u = x & 0x7Fu;
    const uint32_t norm = (u == 127u) ? 0u : ((u + 0x38u) << 7);
    const uint32_t sub = __builtin_amdgcn_perm(0x1F1E1D1Cu, 0x1A181400u, (u & 7u) << 8);
    const uint16_t h16 = static_cast<uint16_t>((u < 8u) ? sub : norm);
    _Float16 out;
    __builtin_memcpy(&out, &h16, 2);
    return out;
}

template<int SHIFT_EXP>
__device__ __forceinline__ _Float16 ue4m3_to_f16_ps(uint32_t x) {
    const _Float16 out = ue4m3_to_f16(x);
    if constexpr (SHIFT_EXP > 0) return out * static_cast<_Float16>(1.0f / float(1 << SHIFT_EXP));
    return out;
}

__device__ __forceinline__ float ue4m3_to_f32(uint32_t x) {
    return float(ue4m3_to_f16(x));
}

__device__ __forceinline__ int nvfp4_lookup_register(unsigned code) {
    const uint32_t lo = (code & 8) ? 0xfdfeff00u : 0x03020100u;
    const uint32_t hi = (code & 8) ? 0xf4f8fafcu : 0x0c080604u;
    return int(int8_t(__builtin_amdgcn_perm(hi, lo, code & 7)));
}

__device__ __forceinline__ uint32_t nvfp4_lookup_4(uint32_t n4) {
    const uint32_t sel = n4 & 0x07070707u;
    const uint32_t r_pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel);
    const uint32_t r_neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel);
    const uint32_t mask = __builtin_amdgcn_perm(0xffffffffu, 0u, (n4 >> 1) & 0x04040404u);
    return (r_neg & mask) | (r_pos & ~mask);
}

__device__ __forceinline__ uint32_t nvfp4_lookup_4_u8(uint32_t n4) {
    const uint32_t sel = n4 & 0x07070707u;
    const uint32_t r_pos = __builtin_amdgcn_perm(0x8c888684u, 0x83828180u, sel);
    const uint32_t r_neg = __builtin_amdgcn_perm(0x74787a7cu, 0x7d7e7f80u, sel);
    const uint32_t mask = __builtin_amdgcn_perm(0xffffffffu, 0u, (n4 >> 1) & 0x04040404u);
    return (r_neg & mask) | (r_pos & ~mask);
}

__device__ __forceinline__ int iq4_lookup_register(unsigned code) {
    const uint32_t lo = (code & 8) ? 0x26190d01u : 0xbfad9881u;
    const uint32_t hi = (code & 8) ? 0x71594535u : 0xf6eaddcfu;
    return int(int8_t(__builtin_amdgcn_perm(hi, lo, code & 7)));
}

__device__ __forceinline__ uint32_t iq4_lookup_4(uint32_t n4) {
    const uint32_t sel = n4 & 0x07070707u;
    const uint32_t r_lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, sel);
    const uint32_t r_hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    const uint32_t mask = __builtin_amdgcn_perm(0xffffffffu, 0u, (n4 >> 1) & 0x04040404u);
    return (r_hi & mask) | (r_lo & ~mask);
}

__device__ __forceinline__ uint32_t iq4_lookup_4_u8(uint32_t n4) {
    const uint32_t sel = n4 & 0x07070707u;
    const uint32_t r_lo = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, sel);
    const uint32_t r_hi = __builtin_amdgcn_perm(0xf1d9c5b5u, 0xa6998d81u, sel);
    const uint32_t mask = __builtin_amdgcn_perm(0xffffffffu, 0u, (n4 >> 1) & 0x04040404u);
    return (r_hi & mask) | (r_lo & ~mask);
}

__device__ __forceinline__ float decode_weight(const IQ4NL & block, int lane) {
    const uint8_t packed = block.packed[lane & 15];
    const int code = (packed >> ((lane >> 4) * 4)) & 15;
    return __half2float(block.scale) * iq4_lookup_register(code);
}

__device__ __forceinline__ float decode_weight(const Q8 & block, int lane) {
    return __half2float(block.scale) * block.values[lane];
}

__device__ __forceinline__ float decode_tile_weight(const IQ4NL & block, int, int lane) {
    return decode_weight(block, lane);
}

__device__ __forceinline__ float decode_tile_weight(const Q8 & block, int, int lane) {
    return decode_weight(block, lane);
}

__device__ __forceinline__ float decode_tile_weight(const Q8Tile16 & tile, int r, int lane) {
    return __half2float(tile.scales[r]) * reinterpret_cast<const int8_t *>(tile.values[r])[lane];
}

__device__ __forceinline__ float decode_tile_weight(const IQ4Tile16 & tile, int r, int lane) {
    const uint8_t packed = reinterpret_cast<const uint8_t *>(tile.packed[r])[lane & 15];
    const int code = (packed >> ((lane >> 4) * 4)) & 15;
    return __half2float(tile.scales[r]) * iq4_lookup_register(code);
}

struct Q8TileRaw {
    uint4 v0, v1;
    __half sc;
};
struct IQ4TileRaw {
    uint4 v;
    __half sc;
};

template<class TileQuant> struct TileRawSelector;
template<> struct TileRawSelector<Q8Tile16> { using type = Q8TileRaw; };
template<> struct TileRawSelector<IQ4Tile16> { using type = IQ4TileRaw; };

__device__ __forceinline__ Q8TileRaw load_tile_raw(const Q8Tile16 & tile, int r) {
    return {
        *reinterpret_cast<const uint4 *>(&tile.values[r][0]),
        *reinterpret_cast<const uint4 *>(&tile.values[r][4]),
        tile.scales[r]
    };
}

__device__ __forceinline__ IQ4TileRaw load_tile_raw(const IQ4Tile16 & tile, int r) {
    return {
        *reinterpret_cast<const uint4 *>(&tile.packed[r][0]),
        tile.scales[r]
    };
}

__device__ __forceinline__ void decode_tile_raw(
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

__device__ __forceinline__ void decode_tile_raw(
        const IQ4TileRaw & raw, InklingHalfFragment & a0, InklingHalfFragment & a1) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    inkling_u8x4_to_frag(iq4_lookup_4_u8(raw.v.x & 0x0f0f0f0fu), sc2, a0, 0);
    inkling_u8x4_to_frag(iq4_lookup_4_u8(raw.v.y & 0x0f0f0f0fu), sc2, a0, 4);
    inkling_u8x4_to_frag(iq4_lookup_4_u8(raw.v.z & 0x0f0f0f0fu), sc2, a0, 8);
    inkling_u8x4_to_frag(iq4_lookup_4_u8(raw.v.w & 0x0f0f0f0fu), sc2, a0, 12);
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.x >> 4) & 0x0f0f0f0fu), sc2, a1, 0);
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.y >> 4) & 0x0f0f0f0fu), sc2, a1, 4);
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.z >> 4) & 0x0f0f0f0fu), sc2, a1, 8);
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.w >> 4) & 0x0f0f0f0fu), sc2, a1, 12);
}

struct Q8TileHalfRaw {
    uint4 v;
    __half sc;
};

template<class TileQuant> struct TileHalfRawSelector;
template<> struct TileHalfRawSelector<Q8Tile16> { using type = Q8TileHalfRaw; };
template<> struct TileHalfRawSelector<IQ4Tile16> { using type = IQ4TileRaw; };

__device__ __forceinline__ Q8TileHalfRaw load_tile_half(const Q8Tile16 & tile, int r, int half_wave) {
    return {
        *reinterpret_cast<const uint4 *>(&tile.values[r][half_wave * 4]),
        tile.scales[r]
    };
}

__device__ __forceinline__ IQ4TileRaw load_tile_half(const IQ4Tile16 & tile, int r, int /*half_wave*/) {
    return load_tile_raw(tile, r);
}

__device__ __forceinline__ InklingHalfFragment decode_tile_half(
        const Q8TileHalfRaw & raw, int /*half_wave*/) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    InklingHalfFragment out;
    inkling_i8x4_to_frag(raw.v.x, sc2, out, 0);
    inkling_i8x4_to_frag(raw.v.y, sc2, out, 4);
    inkling_i8x4_to_frag(raw.v.z, sc2, out, 8);
    inkling_i8x4_to_frag(raw.v.w, sc2, out, 12);
    return out;
}

__device__ __forceinline__ InklingHalfFragment decode_tile_half(
        const IQ4TileRaw & raw, int half_wave) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    const uint32_t sh = static_cast<uint32_t>(half_wave) << 2;
    InklingHalfFragment out;
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.x >> sh) & 0x0f0f0f0fu), sc2, out, 0);
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.y >> sh) & 0x0f0f0f0fu), sc2, out, 4);
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.z >> sh) & 0x0f0f0f0fu), sc2, out, 8);
    inkling_u8x4_to_frag(iq4_lookup_4_u8((raw.v.w >> sh) & 0x0f0f0f0fu), sc2, out, 12);
    return out;
}

struct IQ4TileCoopRaw {
    uint2 p2;
    __half sc;
};
struct NVFP4TileCoopRaw {
    uint2 p2;
    uint16_t sc_pair;
};
struct Q5KTileCoopRaw {
    uint2 p2;
    uint32_t qh_pair;
    uint32_t dm;
};

template<class TileQuant> struct TileCoopRawSelector;
template<> struct TileCoopRawSelector<Q8Tile16> { using type = Q8TileHalfRaw; };
template<> struct TileCoopRawSelector<IQ4Tile16> { using type = IQ4TileCoopRaw; };
template<> struct TileCoopRawSelector<NVFP4Tile16> { using type = NVFP4TileCoopRaw; };
template<> struct TileCoopRawSelector<Q5KTile16> { using type = Q5KTileCoopRaw; };

__device__ __forceinline__ IQ4TileCoopRaw load_coop_b(
        const IQ4Tile16 & tile, int r, int half_wave) {
    return {
        inkling_ntload(reinterpret_cast<const uint2 *>(&tile.packed[r][half_wave * 2])),
        inkling_ntload(&tile.scales[r])
    };
}

__device__ __forceinline__ NVFP4TileCoopRaw load_coop_b(
        const NVFP4Tile16 & tile, int r, int half_wave) {
    return {
        inkling_ntload(reinterpret_cast<const uint2 *>(&tile.packed[r][half_wave * 2])),
        inkling_ntload(&tile.scales[r])
    };
}

__device__ __forceinline__ Q5KTileCoopRaw load_coop_b(
        const Q5KTile16 & tile, int r, int half_wave) {
    const uint2 m = inkling_ntload(&tile.meta[r]);
    const uint32_t sh = static_cast<uint32_t>(half_wave) * 8u;
    const uint32_t qh_pair = ((m.x >> sh) & 0xFFu) | (((m.x >> (16u + sh)) & 0xFFu) << 8);
    return {
        inkling_ntload(reinterpret_cast<const uint2 *>(&tile.packed[r][half_wave * 2])),
        qh_pair,
        m.y
    };
}

__device__ __forceinline__ Q8TileHalfRaw load_coop_b(
        const Q8Tile16 & tile, int r, int half_wave) {
    return {
        inkling_ntload(reinterpret_cast<const uint4 *>(&tile.values[r][half_wave * 4])),
        inkling_ntload(&tile.scales[r])
    };
}

__device__ __forceinline__ int coop_b_c8_lo(const IQ4TileCoopRaw &, int half_wave) {
    return half_wave;
}

__device__ __forceinline__ int coop_b_c8_hi(const IQ4TileCoopRaw &, int half_wave) {
    return 2 + half_wave;
}

__device__ __forceinline__ int coop_b_c8_lo(const NVFP4TileCoopRaw &, int half_wave) {
    return half_wave;
}

__device__ __forceinline__ int coop_b_c8_hi(const NVFP4TileCoopRaw &, int half_wave) {
    return 2 + half_wave;
}

__device__ __forceinline__ int coop_b_c8_lo(const Q5KTileCoopRaw &, int half_wave) {
    return half_wave;
}

__device__ __forceinline__ int coop_b_c8_hi(const Q5KTileCoopRaw &, int half_wave) {
    return 2 + half_wave;
}

__device__ __forceinline__ int coop_b_c8_lo(const Q8TileHalfRaw &, int half_wave) {
    return half_wave * 2;
}

__device__ __forceinline__ int coop_b_c8_hi(const Q8TileHalfRaw &, int half_wave) {
    return half_wave * 2 + 1;
}

__device__ __forceinline__ uint4 unpack_coop_b_lo(const IQ4TileCoopRaw & raw) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    return inkling_u8x8_to_u4(
        iq4_lookup_4_u8(raw.p2.x),
        iq4_lookup_4_u8(raw.p2.y), sc2);
}

__device__ __forceinline__ uint4 unpack_coop_b_hi(const IQ4TileCoopRaw & raw) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    return inkling_u8x8_to_u4(
        iq4_lookup_4_u8(raw.p2.x >> 4),
        iq4_lookup_4_u8(raw.p2.y >> 4), sc2);
}

__device__ __forceinline__ uint4 unpack_coop_b_lo(const NVFP4TileCoopRaw & raw) {
    const _Float16 h = ue4m3_to_f16(raw.sc_pair & 0xFFu);
    const Half2 sc2{h, h};
    const uint2 a = nvfp4_4_to_f16x4(raw.p2.x, sc2);
    const uint2 b = nvfp4_4_to_f16x4(raw.p2.y, sc2);
    return uint4{a.x, a.y, b.x, b.y};
}

__device__ __forceinline__ uint4 unpack_coop_b_hi(const NVFP4TileCoopRaw & raw) {
    const _Float16 h = ue4m3_to_f16(raw.sc_pair >> 8);
    const Half2 sc2{h, h};
    const uint2 a = nvfp4_4_to_f16x4(raw.p2.x >> 4, sc2);
    const uint2 b = nvfp4_4_to_f16x4(raw.p2.y >> 4, sc2);
    return uint4{a.x, a.y, b.x, b.y};
}

__device__ __forceinline__ uint4 unpack_coop_b_lo(const Q5KTileCoopRaw & raw) {
    Half2 dm_v;
    __builtin_memcpy(&dm_v, &raw.dm, 4);
    const Half2 d2{dm_v[0], dm_v[0]};
    const Half2 neg_m2{dm_v[1], dm_v[1]};
    return inkling_q5x8_to_u4(
        q5k_unpack_4(raw.p2.x, raw.qh_pair),
        q5k_unpack_4(raw.p2.y, raw.qh_pair >> 4), d2, neg_m2);
}

__device__ __forceinline__ uint4 unpack_coop_b_hi(const Q5KTileCoopRaw & raw) {
    Half2 dm_v;
    __builtin_memcpy(&dm_v, &raw.dm, 4);
    const Half2 d2{dm_v[0], dm_v[0]};
    const Half2 neg_m2{dm_v[1], dm_v[1]};
    return inkling_q5x8_to_u4(
        q5k_unpack_4(raw.p2.x >> 4, raw.qh_pair >> 8),
        q5k_unpack_4(raw.p2.y >> 4, raw.qh_pair >> 12), d2, neg_m2);
}

__device__ __forceinline__ uint4 unpack_coop_b_lo(const Q8TileHalfRaw & raw) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    return inkling_u8x8_to_u4(raw.v.x ^ 0x80808080u, raw.v.y ^ 0x80808080u, sc2);
}

__device__ __forceinline__ uint4 unpack_coop_b_hi(const Q8TileHalfRaw & raw) {
    const _Float16 h = static_cast<_Float16>(raw.sc);
    const Half2 sc2{h, h};
    return inkling_u8x8_to_u4(raw.v.z ^ 0x80808080u, raw.v.w ^ 0x80808080u, sc2);
}

template<int SHIFT_EXP>
__device__ __forceinline__ uint4 unpack_coop_b_lo_ps(const NVFP4TileCoopRaw & raw) {
    const _Float16 h = ue4m3_lut_f16<SHIFT_EXP>(raw.sc_pair & 0xFFu);
    const Half2 sc2{h, h};
    const uint2 a = nvfp4_4_to_f16x4(raw.p2.x, sc2);
    const uint2 b = nvfp4_4_to_f16x4(raw.p2.y, sc2);
    return uint4{a.x, a.y, b.x, b.y};
}

template<int SHIFT_EXP>
__device__ __forceinline__ uint4 unpack_coop_b_hi_ps(const NVFP4TileCoopRaw & raw) {
    const _Float16 h = ue4m3_lut_f16<SHIFT_EXP>(raw.sc_pair >> 8);
    const Half2 sc2{h, h};
    const uint2 a = nvfp4_4_to_f16x4(raw.p2.x >> 4, sc2);
    const uint2 b = nvfp4_4_to_f16x4(raw.p2.y >> 4, sc2);
    return uint4{a.x, a.y, b.x, b.y};
}

template<int SHIFT_EXP, class Raw>
__device__ __forceinline__ uint4 unpack_coop_b_lo_ps(const Raw & raw) {
    return unpack_coop_b_lo(raw);
}

template<int SHIFT_EXP, class Raw>
__device__ __forceinline__ uint4 unpack_coop_b_hi_ps(const Raw & raw) {
    return unpack_coop_b_hi(raw);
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

__device__ __forceinline__ float fma_i8x4(uint32_t u, float4 x, float acc) {
    acc = fmaf(float(static_cast<int8_t>(u)), x.x, acc);
    acc = fmaf(float(static_cast<int8_t>(u >> 8)), x.y, acc);
    acc = fmaf(float(static_cast<int8_t>(u >> 16)), x.z, acc);
    return fmaf(float(static_cast<int8_t>(u >> 24)), x.w, acc);
}

__device__ __forceinline__ float dot_tile_raw(const Q8TileRaw & raw, const float4 * xp) {
    float acc = 0.0f;
    acc = fma_i8x4(raw.v0.x, xp[0], acc);
    acc = fma_i8x4(raw.v0.y, xp[1], acc);
    acc = fma_i8x4(raw.v0.z, xp[2], acc);
    acc = fma_i8x4(raw.v0.w, xp[3], acc);
    acc = fma_i8x4(raw.v1.x, xp[4], acc);
    acc = fma_i8x4(raw.v1.y, xp[5], acc);
    acc = fma_i8x4(raw.v1.z, xp[6], acc);
    acc = fma_i8x4(raw.v1.w, xp[7], acc);
    return __half2float(raw.sc) * acc;
}

__device__ __forceinline__ float dot_tile_raw(const IQ4TileRaw & raw, const float4 * xp) {
    float acc = 0.0f;
    acc = fma_i8x4(iq4_lookup_4(raw.v.x & 0x0f0f0f0fu), xp[0], acc);
    acc = fma_i8x4(iq4_lookup_4(raw.v.y & 0x0f0f0f0fu), xp[1], acc);
    acc = fma_i8x4(iq4_lookup_4(raw.v.z & 0x0f0f0f0fu), xp[2], acc);
    acc = fma_i8x4(iq4_lookup_4(raw.v.w & 0x0f0f0f0fu), xp[3], acc);
    acc = fma_i8x4(iq4_lookup_4((raw.v.x >> 4) & 0x0f0f0f0fu), xp[4], acc);
    acc = fma_i8x4(iq4_lookup_4((raw.v.y >> 4) & 0x0f0f0f0fu), xp[5], acc);
    acc = fma_i8x4(iq4_lookup_4((raw.v.z >> 4) & 0x0f0f0f0fu), xp[6], acc);
    acc = fma_i8x4(iq4_lookup_4((raw.v.w >> 4) & 0x0f0f0f0fu), xp[7], acc);
    return __half2float(raw.sc) * acc;
}

__device__ __forceinline__ float dot_tile_q8(const Q8TileRaw & raw, const InklingQ8Act & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(raw.v0.x, xb.q[0], acc);
    acc = inkling_sudot4(raw.v0.y, xb.q[1], acc);
    acc = inkling_sudot4(raw.v0.z, xb.q[2], acc);
    acc = inkling_sudot4(raw.v0.w, xb.q[3], acc);
    acc = inkling_sudot4(raw.v1.x, xb.q[4], acc);
    acc = inkling_sudot4(raw.v1.y, xb.q[5], acc);
    acc = inkling_sudot4(raw.v1.z, xb.q[6], acc);
    acc = inkling_sudot4(raw.v1.w, xb.q[7], acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float dot_tile_q8(const IQ4TileRaw & raw, const InklingQ8Act & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(iq4_lookup_4(raw.v.x & 0x0f0f0f0fu), xb.q[0], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.y & 0x0f0f0f0fu), xb.q[1], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.z & 0x0f0f0f0fu), xb.q[2], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.w & 0x0f0f0f0fu), xb.q[3], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.x >> 4) & 0x0f0f0f0fu), xb.q[4], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.y >> 4) & 0x0f0f0f0fu), xb.q[5], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.z >> 4) & 0x0f0f0f0fu), xb.q[6], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.w >> 4) & 0x0f0f0f0fu), xb.q[7], acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ int readfirst_i(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ float readfirst_f(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(v)));
#else
    return v;
#endif
}

__device__ __forceinline__ void sched_barrier0() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

struct ActUniform {
    uint32_t q[8];
    float scale;
};

__device__ __forceinline__ ActUniform load_act_uniform(const InklingQ8Act & xb) {
    ActUniform a;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t * p = reinterpret_cast<const uint32_t *>(&xb);
    a.q[0] = __builtin_amdgcn_readfirstlane(p[0]);
    a.q[1] = __builtin_amdgcn_readfirstlane(p[1]);
    a.q[2] = __builtin_amdgcn_readfirstlane(p[2]);
    a.q[3] = __builtin_amdgcn_readfirstlane(p[3]);
    a.q[4] = __builtin_amdgcn_readfirstlane(p[4]);
    a.q[5] = __builtin_amdgcn_readfirstlane(p[5]);
    a.q[6] = __builtin_amdgcn_readfirstlane(p[6]);
    a.q[7] = __builtin_amdgcn_readfirstlane(p[7]);
    a.scale = __int_as_float(__builtin_amdgcn_readfirstlane(p[8]));
#else
    for (int i = 0; i < 8; ++i) a.q[i] = xb.q[i];
    a.scale = xb.scale;
#endif
    return a;
}

__device__ __forceinline__ float dot_tile_u(const Q8TileRaw & raw, const ActUniform & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(raw.v0.x, xb.q[0], acc);
    acc = inkling_sudot4(raw.v0.y, xb.q[1], acc);
    acc = inkling_sudot4(raw.v0.z, xb.q[2], acc);
    acc = inkling_sudot4(raw.v0.w, xb.q[3], acc);
    acc = inkling_sudot4(raw.v1.x, xb.q[4], acc);
    acc = inkling_sudot4(raw.v1.y, xb.q[5], acc);
    acc = inkling_sudot4(raw.v1.z, xb.q[6], acc);
    acc = inkling_sudot4(raw.v1.w, xb.q[7], acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float dot_tile_u(const IQ4TileRaw & raw, const ActUniform & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(iq4_lookup_4(raw.v.x & 0x0f0f0f0fu), xb.q[0], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.y & 0x0f0f0f0fu), xb.q[1], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.z & 0x0f0f0f0fu), xb.q[2], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.w & 0x0f0f0f0fu), xb.q[3], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.x >> 4) & 0x0f0f0f0fu), xb.q[4], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.y >> 4) & 0x0f0f0f0fu), xb.q[5], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.z >> 4) & 0x0f0f0f0fu), xb.q[6], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.w >> 4) & 0x0f0f0f0fu), xb.q[7], acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float dot_tile_u_sel(
        const Q8TileRaw & raw, const ActUniform & x0, const ActUniform & x1, int sel) {
    int32_t acc = 0;
    acc = inkling_sudot4(raw.v0.x, sel ? x1.q[0] : x0.q[0], acc);
    acc = inkling_sudot4(raw.v0.y, sel ? x1.q[1] : x0.q[1], acc);
    acc = inkling_sudot4(raw.v0.z, sel ? x1.q[2] : x0.q[2], acc);
    acc = inkling_sudot4(raw.v0.w, sel ? x1.q[3] : x0.q[3], acc);
    acc = inkling_sudot4(raw.v1.x, sel ? x1.q[4] : x0.q[4], acc);
    acc = inkling_sudot4(raw.v1.y, sel ? x1.q[5] : x0.q[5], acc);
    acc = inkling_sudot4(raw.v1.z, sel ? x1.q[6] : x0.q[6], acc);
    acc = inkling_sudot4(raw.v1.w, sel ? x1.q[7] : x0.q[7], acc);
    return (__half2float(raw.sc) * (sel ? x1.scale : x0.scale)) * float(acc);
}

__device__ __forceinline__ float dot_tile_u_sel(
        const IQ4TileRaw & raw, const ActUniform & x0, const ActUniform & x1, int sel) {
    int32_t acc = 0;
    acc = inkling_sudot4(iq4_lookup_4(raw.v.x & 0x0f0f0f0fu), sel ? x1.q[0] : x0.q[0], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.y & 0x0f0f0f0fu), sel ? x1.q[1] : x0.q[1], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.z & 0x0f0f0f0fu), sel ? x1.q[2] : x0.q[2], acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.w & 0x0f0f0f0fu), sel ? x1.q[3] : x0.q[3], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.x >> 4) & 0x0f0f0f0fu), sel ? x1.q[4] : x0.q[4], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.y >> 4) & 0x0f0f0f0fu), sel ? x1.q[5] : x0.q[5], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.z >> 4) & 0x0f0f0f0fu), sel ? x1.q[6] : x0.q[6], acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.w >> 4) & 0x0f0f0f0fu), sel ? x1.q[7] : x0.q[7], acc);
    return (__half2float(raw.sc) * (sel ? x1.scale : x0.scale)) * float(acc);
}

__global__ __launch_bounds__(128) void repack_q8_expert_tiles(
        const Q8 * src, Q8Tile16 * dst, int rows, int k_blocks, int m_tiles) {
    const int r = threadIdx.x;
    const int kb = blockIdx.x * 8 + threadIdx.y;
    if (kb >= k_blocks) return;
    const int m_tile = blockIdx.y;
    const int expert = blockIdx.z;
    const int row = m_tile * 16 + r;
    Q8Tile16 & out = dst[(size_t(expert) * m_tiles + m_tile) * k_blocks + kb];
    if (row < rows) {
        const Q8 & s = src[(size_t(expert) * rows + row) * k_blocks + kb];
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

__global__ __launch_bounds__(128) void repack_iq4_expert_tiles(
        const IQ4NL * src, IQ4Tile16 * dst, int rows, int k_blocks, int m_tiles) {
    const int r = threadIdx.x;
    const int kb = blockIdx.x * 8 + threadIdx.y;
    if (kb >= k_blocks) return;
    const int m_tile = blockIdx.y;
    const int expert = blockIdx.z;
    const int row = m_tile * 16 + r;
    IQ4Tile16 & out = dst[(size_t(expert) * m_tiles + m_tile) * k_blocks + kb];
    if (row < rows) {
        const IQ4NL & s = src[(size_t(expert) * rows + row) * k_blocks + kb];
        out.scales[r] = s.scale;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint8_t * p = &s.packed[4 * w];
            out.packed[r][w] = uint32_t(p[0])
                | (uint32_t(p[1]) << 8)
                | (uint32_t(p[2]) << 16)
                | (uint32_t(p[3]) << 24);
        }
    } else {
        out.scales[r] = __float2half(0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) out.packed[r][w] = 0;
    }
}

__global__ __launch_bounds__(128) void repack_nvfp4_expert_tiles(
        const NVFP4 * src, NVFP4Tile16 * dst, int rows, int k_blocks, int m_tiles) {
    const int r = threadIdx.x;
    const int kb = blockIdx.x * 8 + threadIdx.y;
    if (kb >= k_blocks) return;
    const int m_tile = blockIdx.y;
    const int expert = blockIdx.z;
    const int row = m_tile * 16 + r;
    NVFP4Tile16 & out = dst[(size_t(expert) * m_tiles + m_tile) * k_blocks + kb];
    if (row < rows) {
        const int nv_blocks = k_blocks >> 1;
        const int nv_b = kb >> 1;
        const int half_b = kb & 1;
        const NVFP4 & s = src[(size_t(expert) * rows + row) * nv_blocks + nv_b];
        const int s0 = half_b * 2;
        const int s1 = s0 + 1;
        out.scales[r] = uint16_t(s.d[s0]) | (uint16_t(s.d[s1]) << 8);
        const uint8_t * q0 = &s.qs[s0 * 8];
        const uint8_t * q1 = &s.qs[s1 * 8];
        uint8_t p[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j]     = (q0[j] & 0x0Fu) | ((q1[j] & 0x0Fu) << 4);
            p[j + 8] = (q0[j] >> 4)    | (q1[j] & 0xF0u);
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            out.packed[r][w] = uint32_t(p[4 * w + 0])
                | (uint32_t(p[4 * w + 1]) << 8)
                | (uint32_t(p[4 * w + 2]) << 16)
                | (uint32_t(p[4 * w + 3]) << 24);
        }
    } else {
        out.scales[r] = 0u;
        #pragma unroll
        for (int w = 0; w < 4; ++w) out.packed[r][w] = 0u;
    }
}

__global__ __launch_bounds__(128) void repack_q5k_expert_tiles(
        const Q5K * src, Q5KTile16 * dst, int rows, int k_blocks, int m_tiles) {
    const int r = threadIdx.x;
    const int kb = blockIdx.x * 8 + threadIdx.y;
    if (kb >= k_blocks) return;
    const int m_tile = blockIdx.y;
    const int expert = blockIdx.z;
    const int row = m_tile * 16 + r;
    Q5KTile16 & out = dst[(size_t(expert) * m_tiles + m_tile) * k_blocks + kb];
    if (row < rows) {
        const int sb_count = k_blocks >> 3;
        const int sb = kb >> 3;
        const int sub = kb & 7;
        const Q5K & blk = src[(size_t(expert) * rows + row) * sb_count + sb];
        uint8_t sc, m;
        if (sub < 4) {
            sc = blk.scales[sub] & 63u;
            m  = blk.scales[sub + 4] & 63u;
        } else {
            sc = (blk.scales[sub + 4] & 0x0Fu) | ((blk.scales[sub - 4] >> 6) << 4);
            m  = (blk.scales[sub + 4] >> 4)    | ((blk.scales[sub] >> 6) << 4);
        }
        const float d1 = __half2float(blk.d) * float(sc);
        const float m1 = __half2float(blk.dmin) * float(m);
        const int j_pair = sub >> 1;
        const int is_hi = sub & 1;
        const uint8_t u_bit = uint8_t(1u << sub);
        const uint8_t * ql = &blk.qs[j_pair * 32];
        uint8_t p[16];
        uint32_t qh_word = 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q4_lo = is_hi ? (ql[j] >> 4) : (ql[j] & 0x0Fu);
            const uint8_t q4_hi = is_hi ? (ql[j + 16] >> 4) : (ql[j + 16] & 0x0Fu);
            p[j] = uint8_t(q4_lo | (q4_hi << 4));
            if (blk.qh[j] & u_bit) qh_word |= (1u << j);
            if (blk.qh[j + 16] & u_bit) qh_word |= (1u << (j + 16));
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            out.packed[r][w] = uint32_t(p[4 * w + 0])
                | (uint32_t(p[4 * w + 1]) << 8)
                | (uint32_t(p[4 * w + 2]) << 16)
                | (uint32_t(p[4 * w + 3]) << 24);
        }
        const Half2 dm_v{static_cast<_Float16>(d1), static_cast<_Float16>(-m1)};
        uint32_t dm_word;
        __builtin_memcpy(&dm_word, &dm_v, 4);
        out.meta[r] = make_uint2(qh_word, dm_word);
    } else {
        #pragma unroll
        for (int w = 0; w < 4; ++w) out.packed[r][w] = 0u;
        out.meta[r] = make_uint2(0u, 0u);
    }
}

__device__ __forceinline__ void load_raw(const IQ4NL & q, int lane, __half & sc, uint8_t & raw) {
    sc = q.scale;
    raw = q.packed[lane & 15];
}

__device__ __forceinline__ void load_raw(const Q8 & q, int lane, __half & sc, uint8_t & raw) {
    sc = q.scale;
    raw = static_cast<uint8_t>(q.values[lane]);
}

__device__ __forceinline__ float decode_raw_iq4(__half sc, uint8_t raw, int lane) {
    const int code = (raw >> ((lane >> 4) * 4)) & 15;
    return __half2float(sc) * iq4_lookup_register(code);
}

__device__ __forceinline__ float decode_raw_q8(__half sc, uint8_t raw) {
    return __half2float(sc) * static_cast<int8_t>(raw);
}

__device__ float sum_wave(float value) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) {
        value += __shfl_down(value, delta, 32);
    }
    return value;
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

__device__ float situ(float gate, float up) {
    const float clamped_gate = 4.0f * tanhf(gate * 0.25f);
    const float clamped_up = 25.0f * tanhf(up / 25.0f);
    return (clamped_gate / (1.0f + expf(-gate))) * clamped_up;
}

__device__ __forceinline__ float fast_tanh(float x) {
    const float e = __expf(-2.0f * fabsf(x));
    return copysignf((1.0f - e) / (1.0f + e), x);
}

__device__ __forceinline__ float fast_situ(float gate, float up) {
    const float clamped_gate = 4.0f * fast_tanh(gate * 0.25f);
    const float clamped_up = 25.0f * fast_tanh(up * 0.04f);
    return (clamped_gate / (1.0f + __expf(-gate))) * clamped_up;
}

template<class Quant, int count, bool gate_up>
__device__ __forceinline__ void project_group(const Quant * weights, const float * input,
        float * output, const ExpertGroup & group, int row, int lane, int job_count) {
    constexpr int columns = gate_up ? width : intermediate;
    constexpr int rows = gate_up ? intermediate : width;
    constexpr int matrix_rows = gate_up ? intermediate * 2 : width;
    constexpr int row_blocks = columns / 32;
    const int m_tile = row >> 4;
    const int r = row & 15;
    const Quant * row_weights = weights + (QuantTraits<Quant>::repacked
        ? (size_t(group.expert) * (matrix_rows / 16) + m_tile) * row_blocks
        : (size_t(group.expert) * matrix_rows + row) * row_blocks);
    constexpr size_t up_offset = QuantTraits<Quant>::repacked
        ? size_t(intermediate / 16) * row_blocks
        : size_t(intermediate) * row_blocks;
    const float * job_input[count];
    float first[count] = {};
    float second[count] = {};
    #pragma unroll
    for (int index = 0; index < count; ++index) {
        const int job = group.jobs[index];
        if (job < 0 || job >= job_count) {
            return;
        }
        const int input_row = gate_up ? job / routes : job;
        job_input[index] = input + size_t(input_row) * columns;
    }

    for (int block = 0; block < row_blocks; ++block) {
        const float w = decode_tile_weight(row_weights[block], r, lane);
        float up = 0;
        if constexpr (gate_up) {
            up = decode_tile_weight(row_weights[block + up_offset], r, lane);
        }
        #pragma unroll
        for (int index = 0; index < count; ++index) {
            const float x = job_input[index][block * 32 + lane];
            first[index] = fmaf(w, x, first[index]);
            if constexpr (gate_up) {
                second[index] = fmaf(up, x, second[index]);
            }
        }
    }

    #pragma unroll
    for (int index = 0; index < count; ++index) {
        const float sum = sum_wave(first[index]);
        float value = sum;
        if constexpr (gate_up) {
            value = situ(sum, sum_wave(second[index]));
        }
        if (lane == 0) {
            output[size_t(group.jobs[index]) * rows + row] = value;
        }
    }
}

template<class Quant, int capacity, bool gate_up>
__global__ void expert_project(const Quant * weights, const float * input, float * output,
        const ExpertGroup * groups, int job_count) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * rows_per_block + (threadIdx.x >> 5);
    const ExpertGroup group = groups[blockIdx.y];
    if (group.expert < 0 || group.expert >= expert_count) {
        return;
    }
    if (group.count == 1) {
        project_group<Quant, 1, gate_up>(weights, input, output, group, row, lane, job_count);
    }
    if constexpr (capacity == 4) {
        switch (group.count) {
            case 2:
                project_group<Quant, 2, gate_up>(weights, input, output, group, row, lane, job_count);
                break;
            case 3:
                project_group<Quant, 3, gate_up>(weights, input, output, group, row, lane, job_count);
                break;
            case 4:
                project_group<Quant, 4, gate_up>(weights, input, output, group, row, lane, job_count);
                break;
        }
    }
}

template<class TileQuant, int count, bool gate_up, int Slots>
__device__ __forceinline__ void project_tile16_group(const TileQuant * weights, const float * input,
        float * output, const ExpertGroup & group, int m_tile, int hw, int r, int job_count,
        float (&partials)[Slots][8][16]) {
    constexpr int columns = gate_up ? width : intermediate;
    constexpr int rows = gate_up ? intermediate : width;
    constexpr int matrix_rows = gate_up ? intermediate * 2 : width;
    constexpr int row_blocks = columns / 32;
    const TileQuant * row_weights = weights + (size_t(group.expert) * (matrix_rows / 16) + m_tile) * row_blocks;
    constexpr size_t up_offset = size_t(intermediate / 16) * row_blocks;

    const float * job_input[count]{};
    float first[count]{};
    float second[count]{};
    #pragma unroll
    for (int index = 0; index < count; ++index) {
        const int job = group.jobs[index];
        if (job >= 0 && job < job_count) {
            const int input_row = gate_up ? job / routes : job;
            job_input[index] = input + size_t(input_row) * columns;
        }
    }

    for (int kb = hw; kb < row_blocks; kb += 8) {
        const auto raw_g = load_tile_raw(row_weights[kb], r);
        typename TileRawSelector<TileQuant>::type raw_u;
        if constexpr (gate_up) {
            raw_u = load_tile_raw(row_weights[kb + up_offset], r);
        }
        #pragma unroll
        for (int index = 0; index < count; ++index) {
            if (job_input[index]) {
                const float4 * xp = reinterpret_cast<const float4 *>(job_input[index] + kb * 32);
                first[index] += dot_tile_raw(raw_g, xp);
                if constexpr (gate_up) {
                    second[index] += dot_tile_raw(raw_u, xp);
                }
            }
        }
    }

    #pragma unroll
    for (int index = 0; index < count; ++index) {
        if constexpr (gate_up) {
            partials[index * 2 + 0][hw][r] = first[index];
            partials[index * 2 + 1][hw][r] = second[index];
        } else {
            partials[index][hw][r] = first[index];
        }
    }
    __syncthreads();
    if (hw < count) {
        const int job = group.jobs[hw];
        if (job >= 0 && job < job_count) {
            float g = 0.0f;
            float u = 0.0f;
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                if constexpr (gate_up) {
                    g += partials[hw * 2 + 0][h][r];
                    u += partials[hw * 2 + 1][h][r];
                } else {
                    g += partials[hw][h][r];
                }
            }
            const int row = m_tile * 16 + r;
            output[size_t(job) * rows + row] = gate_up ? situ(g, u) : g;
        }
    }
}

template<class TileQuant, int capacity, bool gate_up>
__global__ __launch_bounds__(128) void expert_project_tile16(const TileQuant * weights, const float * input,
        float * output, const ExpertGroup * groups, int job_count) {
    constexpr int Slots = capacity * (gate_up ? 2 : 1);
    __shared__ float partials[Slots][8][16];
    const ExpertGroup group = groups[blockIdx.y];
    if (group.expert < 0 || group.expert >= expert_count || group.count <= 0) {
        return;
    }
    const int m_tile = blockIdx.x;
    const int hw = threadIdx.x >> 4;
    const int r = threadIdx.x & 15;
    if (group.count == 1) {
        project_tile16_group<TileQuant, 1, gate_up>(
            weights, input, output, group, m_tile, hw, r, job_count, partials);
        return;
    }
    if constexpr (capacity == 4) {
        switch (group.count) {
            case 2:
                project_tile16_group<TileQuant, 2, gate_up>(
                    weights, input, output, group, m_tile, hw, r, job_count, partials);
                break;
            case 3:
                project_tile16_group<TileQuant, 3, gate_up>(
                    weights, input, output, group, m_tile, hw, r, job_count, partials);
                break;
            case 4:
                project_tile16_group<TileQuant, 4, gate_up>(
                    weights, input, output, group, m_tile, hw, r, job_count, partials);
                break;
        }
    }
}

__global__ __launch_bounds__(128) void reduce_routes(const float * outputs, const float * coefficients, float * output) {
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    if (col4 >= width / 4) {
        return;
    }
    const int first_job = token * routes;
    float4 sum{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int route = 0; route < routes; ++route) {
        const int job = first_job + route;
        const float c = coefficients[job];
        const float4 o = reinterpret_cast<const float4 *>(outputs + size_t(job) * width)[col4];
        sum.x = fmaf(c, o.x, sum.x);
        sum.y = fmaf(c, o.y, sum.y);
        sum.z = fmaf(c, o.z, sum.z);
        sum.w = fmaf(c, o.w, sum.w);
    }
    reinterpret_cast<float4 *>(output + size_t(token) * width)[col4] = sum;
}

__global__ __launch_bounds__(288) void reduce_routes_f16(
        const _Float16 * outputs, const float * coefficients, float * output) {
    const int col8 = threadIdx.x;
    const int token = blockIdx.x;
    const int first_job = token * routes;
    __shared__ float sc[routes];
    if (threadIdx.x < routes) {
        sc[threadIdx.x] = coefficients[first_job + threadIdx.x];
    }
    lds_sync();
    float4 sum0{0.0f, 0.0f, 0.0f, 0.0f};
    float4 sum1{0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int route = 0; route < routes; ++route) {
        const int job = first_job + route;
        const float c = sc[route];
#if defined(__HIP_DEVICE_COMPILE__)
        using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
        const U32x4 raw = __builtin_nontemporal_load(reinterpret_cast<const U32x4 *>(outputs + size_t(job) * width) + col8);
#else
        const uint4 raw = reinterpret_cast<const uint4 *>(outputs + size_t(job) * width)[col8];
#endif
        struct { Half2 h0, h1, h2, h3; } p;
        __builtin_memcpy(&p, &raw, 16);
        sum0.x = fmaf(c, float(p.h0[0]), sum0.x);
        sum0.y = fmaf(c, float(p.h0[1]), sum0.y);
        sum0.z = fmaf(c, float(p.h1[0]), sum0.z);
        sum0.w = fmaf(c, float(p.h1[1]), sum0.w);
        sum1.x = fmaf(c, float(p.h2[0]), sum1.x);
        sum1.y = fmaf(c, float(p.h2[1]), sum1.y);
        sum1.z = fmaf(c, float(p.h3[0]), sum1.z);
        sum1.w = fmaf(c, float(p.h3[1]), sum1.w);
    }
    float4 * dst = reinterpret_cast<float4 *>(output + size_t(token) * width) + col8 * 2;
    dst[0] = sum0;
    dst[1] = sum1;
}

__device__ __forceinline__ void store_half4(_Float16 * dst, float4 v) {
    struct { Half2 a, b; } h{
        Half2{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)},
        Half2{static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)}
    };
    __builtin_memcpy(dst, &h, 8);
}

template<class W = float>
__global__ __launch_bounds__(64) void router_logits_wmma(
        const W * weights, const float * input, int tokens, float * logits) {
    const int m0 = blockIdx.x * 32;
    const int first = blockIdx.y * 16;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[16][40];
    alignas(16) __shared__ _Float16 Bs[32][40];

    InklingAccumulator acc{};
    for (int k0 = 0; k0 < width; k0 += 32) {
        for (int idx = threadIdx.x; idx < 16 * 8; idx += 64) {
            const int r = idx >> 3;
            const int c4 = idx & 7;
            const int t = first + r;
            const float4 iv = t < tokens
                ? *reinterpret_cast<const float4 *>(input + size_t(t) * width + k0 + c4 * 4)
                : float4{0.0f, 0.0f, 0.0f, 0.0f};
            store_half4(&As[r][c4 * 4], iv);
        }
        if constexpr (std::is_same_v<W, _Float16>) {
            for (int idx = threadIdx.x; idx < 32 * 4; idx += 64) {
                const int r = idx >> 2;
                const int c8 = idx & 3;
                const W * src = weights + size_t(m0 + r) * width + k0 + c8 * 8;
                *reinterpret_cast<uint4 *>(&Bs[r][c8 * 8]) = *reinterpret_cast<const uint4 *>(src);
            }
        } else {
            for (int idx = threadIdx.x; idx < 32 * 8; idx += 64) {
                const int r = idx >> 3;
                const int c4 = idx & 7;
                const W * src = weights + size_t(m0 + r) * width + k0 + c4 * 4;
                store_half4(&Bs[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
            }
        }
        lds_sync();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a_frag = inkling_load_frag(&As[a_lane][kk]);
            const auto b_frag = inkling_load_frag(&Bs[wave_id * 16 + a_lane][kk]);
            acc = inkling_wmma_mma(a_frag, b_frag, acc);
        }
        lds_sync();
    }

    const int expert = m0 + wave_id * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = first + 2 * i + half_wave;
        if (t < tokens) {
            logits[size_t(t) * expert_count + expert] = acc[i];
        }
    }
}

template<class W = float>
__global__ __launch_bounds__(64) void router_logits_wmma_f16(
        const W * weights, const _Float16 * input_f16, int tokens, float * logits) {
    const int m0 = blockIdx.x * 32;
    const int first = blockIdx.y * 16;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[16][40];
    alignas(16) __shared__ _Float16 Bs[32][40];

    InklingAccumulator acc{};
    for (int k0 = 0; k0 < width; k0 += 32) {
        {
            const int r = threadIdx.x >> 2;
            const int c8 = threadIdx.x & 3;
            const int t = first + r;
            const uint4 iv = t < tokens
                ? *reinterpret_cast<const uint4 *>(input_f16 + size_t(t) * width + k0 + c8 * 8)
                : uint4{0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4 *>(&As[r][c8 * 8]) = iv;
        }
        if constexpr (std::is_same_v<W, _Float16>) {
            for (int idx = threadIdx.x; idx < 32 * 4; idx += 64) {
                const int r = idx >> 2;
                const int c8 = idx & 3;
                const W * src = weights + size_t(m0 + r) * width + k0 + c8 * 8;
                *reinterpret_cast<uint4 *>(&Bs[r][c8 * 8]) = *reinterpret_cast<const uint4 *>(src);
            }
        } else {
            for (int idx = threadIdx.x; idx < 32 * 8; idx += 64) {
                const int r = idx >> 3;
                const int c4 = idx & 7;
                const W * src = weights + size_t(m0 + r) * width + k0 + c4 * 4;
                store_half4(&Bs[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
            }
        }
        lds_sync();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a_frag = inkling_load_frag(&As[a_lane][kk]);
            const auto b_frag = inkling_load_frag(&Bs[wave_id * 16 + a_lane][kk]);
            acc = inkling_wmma_mma(a_frag, b_frag, acc);
        }
        lds_sync();
    }

    const int expert = m0 + wave_id * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = first + 2 * i + half_wave;
        if (t < tokens) {
            logits[size_t(t) * expert_count + expert] = acc[i];
        }
    }
}

template<class W = float>
__global__ __launch_bounds__(128) void router_logits_wmma_f16_64x64(
        const W * __restrict__ weights, const _Float16 * __restrict__ input_f16,
        int tokens, float * __restrict__ logits) {
    const int m0 = blockIdx.x * 64;
    const int first = blockIdx.y * 64;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[64][40];
    alignas(16) __shared__ _Float16 Bs[64][40];

    InklingAccumulator acc[2][2]{};
    for (int k0 = 0; k0 < width; k0 += 32) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = threadIdx.x + u * 128;
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int t = first + r;
            const uint4 iv = t < tokens
                ? *reinterpret_cast<const uint4 *>(input_f16 + size_t(t) * width + k0 + c8 * 8)
                : uint4{0u, 0u, 0u, 0u};
            *reinterpret_cast<uint4 *>(&As[r][c8 * 8]) = iv;
        }
        if constexpr (std::is_same_v<W, _Float16>) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int idx = threadIdx.x + u * 128;
                const int r = idx >> 2;
                const int c8 = idx & 3;
                const W * src = weights + size_t(m0 + r) * width + k0 + c8 * 8;
                *reinterpret_cast<uint4 *>(&Bs[r][c8 * 8]) = *reinterpret_cast<const uint4 *>(src);
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < 64 * 8; idx += 128) {
                const int r = idx >> 3;
                const int c4 = idx & 7;
                const W * src = weights + size_t(m0 + r) * width + k0 + c4 * 4;
                store_half4(&Bs[r][c4 * 4], *reinterpret_cast<const float4 *>(src));
            }
        }
        lds_sync();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto af0 = inkling_load_frag(&As[wave_n * 32 + 0 * 16 + a_lane][kk]);
            const auto af1 = inkling_load_frag(&As[wave_n * 32 + 1 * 16 + a_lane][kk]);
            const auto bf0 = inkling_load_frag(&Bs[wave_m * 32 + 0 * 16 + a_lane][kk]);
            const auto bf1 = inkling_load_frag(&Bs[wave_m * 32 + 1 * 16 + a_lane][kk]);
            acc[0][0] = inkling_wmma_mma(af0, bf0, acc[0][0]);
            acc[0][1] = inkling_wmma_mma(af1, bf0, acc[0][1]);
            acc[1][0] = inkling_wmma_mma(af0, bf1, acc[1][0]);
            acc[1][1] = inkling_wmma_mma(af1, bf1, acc[1][1]);
        }
        lds_sync();
    }

    #pragma unroll
    for (int bm = 0; bm < 2; ++bm) {
        const int expert = m0 + wave_m * 32 + bm * 16 + a_lane;
        #pragma unroll
        for (int bn = 0; bn < 2; ++bn) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = first + wave_n * 32 + bn * 16 + 2 * i + half_wave;
                if (t < tokens) {
                    logits[size_t(t) * expert_count + expert] = acc[bm][bn][i];
                }
            }
        }
    }
}

__global__ __launch_bounds__(128) void router_logits_wmma_f16_32x32(
        const _Float16 * __restrict__ weights, const _Float16 * __restrict__ input_f16,
        int tokens, float * __restrict__ logits, int * __restrict__ sizes) {
    if (sizes && blockIdx.x == 0 && blockIdx.y == 0) {
        sizes[threadIdx.x] = 0;
    }
    const int m0 = blockIdx.x * 32;
    const int first = blockIdx.y * 32;
    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;

    alignas(16) __shared__ _Float16 As[32][32];
    alignas(16) __shared__ _Float16 Bs[32][32];

    const int r = threadIdx.x >> 2;
    const int c8 = threadIdx.x & 3;
    const int col = (c8 ^ ((r >> 1) & 3)) * 8;
    const int t = first + r;
    const _Float16 * const a_src = (t < tokens) ? (input_f16 + size_t(t) * width + c8 * 8) : nullptr;
    const _Float16 * const b_src = weights + size_t(m0 + r) * width + c8 * 8;

    auto load_step = [&](int k0, uint4 & a_val, uint4 & b_val) {
        a_val = a_src ? *reinterpret_cast<const uint4 *>(a_src + k0) : uint4{0u, 0u, 0u, 0u};
        b_val = *reinterpret_cast<const uint4 *>(b_src + k0);
    };
    auto store_step = [&](const uint4 & a_val, const uint4 & b_val) {
        *reinterpret_cast<uint4 *>(&As[r][col]) = a_val;
        *reinterpret_cast<uint4 *>(&Bs[r][col]) = b_val;
    };

    {
        uint4 a0{}, b0{};
        load_step(0, a0, b0);
        store_step(a0, b0);
    }
    lds_sync();

    InklingAccumulator acc{};
    auto compute_k32 = [&]() {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a_frag = inkling_load_frag_swz32(As, wave_n * 16 + a_lane, kk);
            const auto b_frag = inkling_load_frag_swz32(Bs, wave_m * 16 + a_lane, kk);
            acc = inkling_wmma_mma(a_frag, b_frag, acc);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    };

    #pragma nounroll
    for (int k0 = 0; k0 + 32 < width; k0 += 32) {
        uint4 a_nxt{}, b_nxt{};
        load_step(k0 + 32, a_nxt, b_nxt);
        compute_k32();
        lds_sync();
        store_step(a_nxt, b_nxt);
        lds_sync();
    }
    compute_k32();

    const int expert = m0 + wave_m * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok = first + wave_n * 16 + 2 * i + half_wave;
        if (tok < tokens) {
            logits[size_t(tok) * expert_count + expert] = acc[i];
        }
    }
}

template<class W = float>
__global__ void router_logits(const W * weights, const float * input, float * logits) {
    const int token = blockIdx.y;
    const int expert = blockIdx.x * rows_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const W * row = weights + size_t(expert) * width;
    const float * x = input + size_t(token) * width;
    float sum = 0;
    for (int col = lane; col < width; col += 32) {
        sum = fmaf(float(row[col]), x[col], sum);
    }
    sum = sum_wave(sum);
    if (lane == 0) {
        logits[token * expert_count + expert] = sum;
    }
}

template<class W = float>
__global__ __launch_bounds__(128) void router_logits_wide(
        const W * weights, const float * input, int tokens, float * logits) {
    constexpr int tile = 8;
    const int first = blockIdx.y * tile;
    const int count = min(tile, tokens - first);
    const int expert = blockIdx.x * rows_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const W * row = weights + size_t(expert) * width;
    const float * x[tile]{};
    float sums[tile]{};
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (t < count) x[t] = input + size_t(first + t) * width;
    }
    for (int col = lane; col < width; col += 32) {
        const float w = float(row[col]);
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            if (t < count) sums[t] = fmaf(w, x[t][col], sums[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (t < count) {
            const float sum = sum_wave(sums[t]);
            if (lane == 0) {
                logits[size_t(first + t) * expert_count + expert] = sum;
            }
        }
    }
}

__device__ __forceinline__ float fdot2_u4_exp(uint4 wv, uint4 xv, float acc) {
    struct { Half2 h0, h1, h2, h3; } pw, px;
    __builtin_memcpy(&pw, &wv, 16);
    __builtin_memcpy(&px, &xv, 16);
#if defined(__HIP_DEVICE_COMPILE__)
    acc = __builtin_amdgcn_fdot2(pw.h0, px.h0, acc, false);
    acc = __builtin_amdgcn_fdot2(pw.h1, px.h1, acc, false);
    acc = __builtin_amdgcn_fdot2(pw.h2, px.h2, acc, false);
    acc = __builtin_amdgcn_fdot2(pw.h3, px.h3, acc, false);
#else
    acc += float(pw.h0[0]) * float(px.h0[0]) + float(pw.h0[1]) * float(px.h0[1]);
    acc += float(pw.h1[0]) * float(px.h1[0]) + float(pw.h1[1]) * float(px.h1[1]);
    acc += float(pw.h2[0]) * float(px.h2[0]) + float(pw.h2[1]) * float(px.h2[1]);
    acc += float(pw.h3[0]) * float(px.h3[0]) + float(pw.h3[1]) * float(px.h3[1]);
#endif
    return acc;
}

__device__ __forceinline__ float router_logits_decode_wave(
        const _Float16 * router_f16, const _Float16 * input_f16, int expert) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint4 * w8 = reinterpret_cast<const uint4 *>(router_f16 + size_t(expert) * width);
    const uint4 * x8 = reinterpret_cast<const uint4 *>(input_f16);
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i8 = threadIdx.x + it * 96;
        acc = fdot2_u4_exp(w8[i8], x8[i8], acc);
    }
    acc = wave_sum_dpp32(acc);
    __shared__ float ws[3];
    if (lane == 0) ws[wave_id] = acc;
    lds_sync();
    return (ws[0] + ws[1]) + ws[2];
}

__device__ __forceinline__ void router_top8_wave(
        const float * logits, const float * bias, ExpertGroup * groups, float * coefficients, int lane) {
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
    float sel_p[routes];
    float total = 0.0f;
    #pragma nounroll
    for (int rank = 0; rank < routes; ++rank) {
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
        const float win_p = __shfl(p_k, win_lane, 32);
        if (lane == win_lane) {
            if (win_k == 0) sc0 = -INFINITY;
            else if (win_k == 1) sc1 = -INFINITY;
            else if (win_k == 2) sc2 = -INFINITY;
            else sc3 = -INFINITY;
        }
        if (lane == 0) {
            groups[rank] = ExpertGroup{best_id, 1, {rank, 0, 0, 0}};
            sel_p[rank] = win_p;
            total += win_p;
        }
    }
    if (lane == 0) {
        const float scale = 8.0f / (total + 1e-20f);
        #pragma unroll
        for (int rank = 0; rank < routes; ++rank) {
            coefficients[rank] = sel_p[rank] * scale;
        }
    }
}

__global__ __launch_bounds__(96) void router_logits_decode_f16(
        const _Float16 * router_f16, const _Float16 * input_f16, float * logits) {
    const int expert = blockIdx.x;
    const float total = router_logits_decode_wave(router_f16, input_f16, expert);
    if (threadIdx.x == 0) logits[expert] = total;
}

__global__ __launch_bounds__(32) void router_top8_decode(
        const float * logits, const float * bias, ExpertGroup * groups, float * coefficients) {
    router_top8_wave(logits, bias, groups, coefficients, threadIdx.x);
}

__global__ __launch_bounds__(96) void router_logits_and_top8_decode_f16(
        const _Float16 * router_f16, const _Float16 * input_f16, const float * bias,
        float * logits, ExpertGroup * groups, float * coefficients, uint32_t * done_router) {
    const int expert = blockIdx.x;
    const float total = router_logits_decode_wave(router_f16, input_f16, expert);
    if (threadIdx.x == 0) logits[expert] = total;
    if (!inkling_last_block_arrive(done_router, expert_count)) return;
    if (threadIdx.x < 32) {
        router_top8_wave(logits, bias, groups, coefficients, threadIdx.x);
    }
}

__device__ __forceinline__ void router_topk_wave(
        const float * logits, const float * bias, ExpertGroup * groups, float * coefficients, int lane, int topk) {
    float p[4], sc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e = lane + k * 32;
        const float v = 1.0f / (1.0f + expf(-logits[e]));
        p[k] = v;
        sc[k] = v + bias[e];
    }
    float sel_p[routes]{};
    float total = 0.0f;
    for (int rank = 0; rank < topk; ++rank) {
        float best_sc = sc[0];
        int best_id = lane;
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            const int e = lane + k * 32;
            if (sc[k] > best_sc || (sc[k] == best_sc && e < best_id)) {
                best_sc = sc[k];
                best_id = e;
            }
        }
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
        const float win_p = __shfl(p[win_k], win_lane, 32);
        if (lane == win_lane) sc[win_k] = -INFINITY;
        if (lane == 0) {
            groups[rank] = ExpertGroup{best_id, 1, {rank, 0, 0, 0}};
            sel_p[rank] = win_p;
            total += win_p;
        }
    }
    if (lane == 0) {
        total += 1e-20f;
        for (int rank = 0; rank < routes; ++rank) {
            if (rank < topk) {
                coefficients[rank] = (sel_p[rank] / total) * 8.0f;
            } else {
                groups[rank] = ExpertGroup{-1, 0, {0, 0, 0, 0}};
                coefficients[rank] = 0.0f;
            }
        }
    }
}

__global__ __launch_bounds__(32) void router_topk_decode(
        const float * logits, const float * bias, ExpertGroup * groups, float * coefficients, int topk) {
    router_topk_wave(logits, bias, groups, coefficients, threadIdx.x, topk);
}

__global__ __launch_bounds__(96) void router_logits_and_topk_decode_f16(
        const _Float16 * router_f16, const _Float16 * input_f16, const float * bias,
        float * logits, ExpertGroup * groups, float * coefficients, uint32_t * done_router, int topk) {
    const int expert = blockIdx.x;
    const float total = router_logits_decode_wave(router_f16, input_f16, expert);
    if (threadIdx.x == 0) logits[expert] = total;
    if (!inkling_last_block_arrive(done_router, expert_count)) return;
    if (threadIdx.x < 32) {
        router_topk_wave(logits, bias, groups, coefficients, threadIdx.x, topk);
    }
}

__device__ __forceinline__ IQ4TileRaw load_tile_raw_uni(
        const IQ4Tile16 * __restrict__ uni_base, int kb_offset, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(uni_base + kb_offset);
    return {
        *reinterpret_cast<const uint4 *>(base + v_off),
        *reinterpret_cast<const __half *>(base + s_off)
    };
}

__device__ __forceinline__ Q8TileRaw load_tile_raw_uni(
        const Q8Tile16 * __restrict__ uni_base, int kb_offset, uint32_t v_off, uint32_t s_off) {
    const char * base = reinterpret_cast<const char *>(uni_base + kb_offset);
    return {
        *reinterpret_cast<const uint4 *>(base + v_off),
        *reinterpret_cast<const uint4 *>(base + v_off + 16),
        *reinterpret_cast<const __half *>(base + s_off)
    };
}

template<class TileQuant, int KSplit, int KBlocks = 9 * KSplit>
__device__ __forceinline__ float dot_9tiles_pipelined(
        const TileQuant * __restrict__ uni_weights, const InklingQ8Act * __restrict__ x_base,
        int ks, int r, int sub) {
    static_assert(KBlocks % KSplit == 0);
    constexpr int Tiles = KBlocks / KSplit;
    static_assert((Tiles & 1) == 1 && Tiles >= 3);
    using Raw = typename TileRawSelector<TileQuant>::type;
    const uint32_t sub_bytes = sub ? uint32_t(KBlocks * sizeof(TileQuant)) : 0u;
    constexpr uint32_t row_stride = std::is_same_v<TileQuant, IQ4Tile16> ? 16u : 32u;
    constexpr uint32_t sc_base = std::is_same_v<TileQuant, IQ4Tile16> ? 256u : 512u;
    constexpr uint32_t step_bytes = uint32_t(KSplit * sizeof(TileQuant));
    uint32_t v_off0 = sub_bytes + uint32_t(r) * row_stride;
    uint32_t s_off0 = sub_bytes + sc_base + uint32_t(r) * 2u;
    uint32_t v_off1 = v_off0 + step_bytes;
    uint32_t s_off1 = s_off0 + step_bytes;
    const TileQuant * __restrict__ w_ptr = uni_weights + ks;
    const InklingQ8Act * __restrict__ x_ptr = x_base + ks;
    Raw wA = load_tile_raw_uni(w_ptr, 0, v_off0, s_off0);
    ActUniform xA = load_act_uniform(x_ptr[0]);
    w_ptr += KSplit;
    x_ptr += KSplit;
    float sum = 0.0f;
    #pragma nounroll
    for (int pair = 0; pair < (Tiles - 1) / 2; ++pair) {
        const Raw wB = load_tile_raw_uni(w_ptr, 0, v_off0, s_off0);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" :: "s"(xA.q[0]), "s"(xA.scale));
#endif
        const ActUniform xB = load_act_uniform(x_ptr[0]);
        sched_barrier0();
        sum += dot_tile_u(wA, xA);
        sched_barrier0();
        wA = load_tile_raw_uni(w_ptr, 0, v_off1, s_off1);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" :: "s"(xB.q[0]), "s"(xB.scale));
#endif
        xA = load_act_uniform(x_ptr[KSplit]);
        sched_barrier0();
        sum += dot_tile_u(wB, xB);
        sched_barrier0();
        w_ptr += 2 * KSplit;
        x_ptr += 2 * KSplit;
#if defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(v_off0), "+v"(s_off0), "+v"(v_off1), "+v"(s_off1));
#endif
    }
    return sum + dot_tile_u(wA, xA);
}

struct ActVec {
    uint4 lo, hi;
    float scale;
};

__device__ __forceinline__ ActVec load_act_lds(const InklingQ8Act & src) {
    return {
        *reinterpret_cast<const uint4 *>(&src.q[0]),
        *reinterpret_cast<const uint4 *>(&src.q[4]),
        src.scale
    };
}

__device__ __forceinline__ float dot_tile_vec(const Q8TileRaw & raw, const ActVec & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(raw.v0.x, xb.lo.x, acc);
    acc = inkling_sudot4(raw.v0.y, xb.lo.y, acc);
    acc = inkling_sudot4(raw.v0.z, xb.lo.z, acc);
    acc = inkling_sudot4(raw.v0.w, xb.lo.w, acc);
    acc = inkling_sudot4(raw.v1.x, xb.hi.x, acc);
    acc = inkling_sudot4(raw.v1.y, xb.hi.y, acc);
    acc = inkling_sudot4(raw.v1.z, xb.hi.z, acc);
    acc = inkling_sudot4(raw.v1.w, xb.hi.w, acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

__device__ __forceinline__ float dot_tile_vec(const IQ4TileRaw & raw, const ActVec & xb) {
    int32_t acc = 0;
    acc = inkling_sudot4(iq4_lookup_4(raw.v.x & 0x0f0f0f0fu), xb.lo.x, acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.y & 0x0f0f0f0fu), xb.lo.y, acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.z & 0x0f0f0f0fu), xb.lo.z, acc);
    acc = inkling_sudot4(iq4_lookup_4(raw.v.w & 0x0f0f0f0fu), xb.lo.w, acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.x >> 4) & 0x0f0f0f0fu), xb.hi.x, acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.y >> 4) & 0x0f0f0f0fu), xb.hi.y, acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.z >> 4) & 0x0f0f0f0fu), xb.hi.z, acc);
    acc = inkling_sudot4(iq4_lookup_4((raw.v.w >> 4) & 0x0f0f0f0fu), xb.hi.w, acc);
    return (__half2float(raw.sc) * xb.scale) * float(acc);
}

template<class TileQuant, int KBlocks>
__device__ __forceinline__ float dot_2x_lds_pipelined(
        const TileQuant * __restrict__ row_weights, const InklingQ8Act * __restrict__ s_xq,
        int kb_start, int r, int k_half,
        typename TileRawSelector<TileQuant>::type wA,
        uint32_t v_off0, uint32_t s_off0, uint32_t v_off1, uint32_t s_off1) {
    constexpr int Iters = KBlocks / 4;
    static_assert(KBlocks % 4 == 0 && Iters >= 3);
    using Raw = typename TileRawSelector<TileQuant>::type;
    const TileQuant * __restrict__ w_ptr = row_weights + kb_start + 4;
    int kb_idx = kb_start + k_half;
    float sum = 0.0f;
    #pragma nounroll
    for (int pair = 0; pair < (Iters - 1) / 2; ++pair) {
        const Raw wB = load_tile_raw_uni(w_ptr, 0, v_off0, s_off0);
        const ActVec xA = load_act_lds(s_xq[kb_idx]);
        sched_barrier0();
        sum += dot_tile_vec(wA, xA);
        sched_barrier0();
        wA = load_tile_raw_uni(w_ptr, 0, v_off1, s_off1);
        const ActVec xB = load_act_lds(s_xq[kb_idx + 4]);
        sched_barrier0();
        sum += dot_tile_vec(wB, xB);
        sched_barrier0();
        w_ptr += 8;
        kb_idx += 8;
#if defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(v_off0), "+v"(s_off0), "+v"(v_off1), "+v"(s_off1));
#endif
    }
    if constexpr ((Iters & 1) == 0) {
        const Raw wB = load_tile_raw_uni(w_ptr, 0, v_off0, s_off0);
        const ActVec xA = load_act_lds(s_xq[kb_idx]);
        sched_barrier0();
        sum += dot_tile_vec(wA, xA);
        sched_barrier0();
        const ActVec xB = load_act_lds(s_xq[kb_idx + 4]);
        return sum + dot_tile_vec(wB, xB);
    } else {
        const ActVec xA = load_act_lds(s_xq[kb_idx]);
        return sum + dot_tile_vec(wA, xA);
    }
}

template<class TileQuant>
__global__ __launch_bounds__(128, 8) void expert_gate_up_decode_q8_576(
        const TileQuant * __restrict__ gate_up, const InklingQ8Act * __restrict__ input_q8,
        const ExpertGroup * __restrict__ groups, InklingQ8Act * __restrict__ hidden_q8,
        float * __restrict__ gu_scratch, uint32_t * __restrict__ done_gu) {
    const int m_tile16 = readfirst_i(blockIdx.x);
    const int job = readfirst_i(blockIdx.y);
    const int expert = readfirst_i(groups[job].expert);
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int is_up = readfirst_i(wave_id >> 1);
    const int ks = readfirst_i(wave_id & 1);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    constexpr int k_blocks = width / 32;
    constexpr size_t up_offset = size_t(intermediate / 16) * k_blocks;
    constexpr uint32_t row_stride = std::is_same_v<TileQuant, IQ4Tile16> ? 16u : 32u;
    constexpr uint32_t sc_base = std::is_same_v<TileQuant, IQ4Tile16> ? 256u : 512u;
    constexpr uint32_t tile_bytes = uint32_t(sizeof(TileQuant));
    constexpr uint32_t step_bytes = 4u * tile_bytes;

    __shared__ InklingQ8Act s_xq[k_blocks];
    {
        const uint4 * __restrict__ src4 = reinterpret_cast<const uint4 *>(input_q8);
        uint4 * __restrict__ dst4 = reinterpret_cast<uint4 *>(s_xq);
        dst4[threadIdx.x] = src4[threadIdx.x];
        if (threadIdx.x < 88) dst4[threadIdx.x + 128] = src4[threadIdx.x + 128];
    }

    const TileQuant * __restrict__ row_weights =
        gate_up + (size_t(expert) * (2 * intermediate / 16) + m_tile16) * k_blocks
        + (is_up ? up_offset : 0);
    const uint32_t v_off0 = uint32_t(k_half) * tile_bytes + uint32_t(r) * row_stride;
    const uint32_t s_off0 = uint32_t(k_half) * tile_bytes + sc_base + uint32_t(r) * 2u;
    const uint32_t v_off1 = v_off0 + step_bytes;
    const uint32_t s_off1 = s_off0 + step_bytes;
    const int kb_start = ks * 2;
    const auto wA = load_tile_raw_uni(row_weights + kb_start, 0, v_off0, s_off0);

    lds_sync();

    float sum = dot_2x_lds_pipelined<TileQuant, k_blocks>(
        row_weights, s_xq, kb_start, r, k_half, wA, v_off0, s_off0, v_off1, s_off1);
    sum += __shfl_xor(sum, 16, 32);

    __shared__ float partials[2][2][16];
    if (k_half == 0) partials[is_up][ks][r] = sum;
    lds_sync();

    if (wave_id == 0 && k_half == 0) {
        const float g = partials[0][0][r] + partials[0][1][r];
        const float u = partials[1][0][r] + partials[1][1][r];
        gu_scratch[size_t(job) * intermediate + size_t(m_tile16) * 16 + r] = situ(g, u);
    }

    const int m_tile32 = readfirst_i(m_tile16 >> 1);
    if (!inkling_last_block_arrive(&done_gu[(size_t(job) * (intermediate / 32) + m_tile32) * 32], 2u)) return;
    if (wave_id == 0) {
        const float val = gu_scratch[size_t(job) * intermediate + size_t(m_tile32) * 32 + lane];
        inkling_quantize_wave_q8(val, hidden_q8[size_t(job) * (intermediate / 32) + m_tile32], lane);
    }
}

template<class TileQuant, int KSplit>
__global__ __launch_bounds__(2 * KSplit * 32) void expert_gate_up_decode_q8(
        const TileQuant * __restrict__ gate_up, const InklingQ8Act * __restrict__ input_q8,
        const ExpertGroup * __restrict__ groups, InklingQ8Act * __restrict__ hidden_q8) {
    const int m_tile32 = readfirst_i(blockIdx.x);
    const int job = readfirst_i(blockIdx.y);
    const int expert = readfirst_i(groups[job].expert);
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int sub = lane >> 4;
    const int is_up = readfirst_i(uint32_t(wave_id) / uint32_t(KSplit));
    const int ks = readfirst_i(uint32_t(wave_id) % uint32_t(KSplit));
    constexpr int k_blocks = width / 32;
    static_assert(k_blocks % KSplit == 0);
    constexpr size_t up_offset = size_t(intermediate / 16) * k_blocks;
    const TileQuant * __restrict__ row_weights =
        gate_up + (size_t(expert) * (2 * intermediate / 16) + size_t(m_tile32) * 2) * k_blocks
        + (is_up ? up_offset : 0);

    const float sum = dot_9tiles_pipelined<TileQuant, KSplit, k_blocks>(row_weights, input_q8, ks, r, sub);
    __shared__ float partials[2][KSplit][32];
    partials[is_up][ks][lane] = sum;
    lds_sync();
    if (wave_id == 0) {
        float g = 0.0f, u = 0.0f;
        #pragma unroll
        for (int s = 0; s < KSplit; ++s) {
            g += partials[0][s][lane];
            u += partials[1][s][lane];
        }
        inkling_quantize_wave_q8(situ(g, u), hidden_q8[size_t(job) * (intermediate / 32) + m_tile32], lane);
    }
}

template<int Threads>
__device__ __forceinline__ float sum_waves_n(const float * arr) {
    if constexpr (Threads == 128) {
        return (arr[0] + arr[1]) + (arr[2] + arr[3]);
    } else if constexpr (Threads == 256) {
        return ((arr[0] + arr[1]) + (arr[2] + arr[3]))
             + ((arr[4] + arr[5]) + (arr[6] + arr[7]));
    } else {
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < (Threads >> 5); ++i) s += arr[i];
        return s;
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

template<bool MultiQuery, int Threads>
__device__ __forceinline__ void expert_next_depth_read_fields(
        const float * __restrict__ p0, const float * __restrict__ p1,
        const float * __restrict__ p2, const float * __restrict__ p3,
        const float * __restrict__ p4, int row_count, int eff_streams,
        const float * __restrict__ query, const float * __restrict__ gamma, float eps,
        float * __restrict__ out_f32, _Float16 * __restrict__ out_f16,
        InklingQ8Act * __restrict__ out_q8, float * __restrict__ out_rms) {
    constexpr int n_waves = Threads >> 5;
    constexpr int K4 = (width / 4 + Threads - 1) / Threads;
    constexpr int ITERS = (width / 32 + n_waves - 1) / n_waves;
    constexpr int q_count = MultiQuery ? 3 : 1;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_inv[5];
    __shared__ float s_w[q_count][5];
    __shared__ float sh_sq[5][n_waves];
    __shared__ float sh_d[q_count][5][n_waves];
    __shared__ float sh_out_sq[q_count][n_waves];

    float inv_q[q_count]{};
    float a_reg[q_count][ITERS]{};
    const bool direct_pass2_out = (!gamma && !out_q8);

    if (!query) {
        if (direct_pass2_out) {
            const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(p0);
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < K4; ++k) {
                const int i4 = threadIdx.x + k * Threads;
                if (i4 < width / 4) {
                    const float4 v = x4[i4];
                    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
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
            sq = wave_sum_dpp32(sq);
            if (lane == 0) sh_out_sq[0][wave_id] = sq;
            lds_sync();
            inv_q[0] = rsqrtf(sum_waves_n<Threads>(sh_out_sq[0]) / width + eps);
            if (!gamma && out_rms && threadIdx.x == 0) {
                for (int s = 0; s < eff_streams; ++s) {
                    out_rms[s] = inv_q[0];
                }
            }
            return;
        }
        float sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int kb = wave_id + it * n_waves;
            if (kb < width / 32) {
                const float v = p0[kb * 32 + lane];
                a_reg[0][it] = v;
                if constexpr (MultiQuery) {
                    a_reg[1][it] = v;
                    a_reg[2][it] = v;
                }
                sq = fmaf(v, v, sq);
            }
        }
        sq = wave_sum_dpp32(sq);
        if (lane == 0) sh_out_sq[0][wave_id] = sq;
        lds_sync();
        inv_q[0] = rsqrtf(sum_waves_n<Threads>(sh_out_sq[0]) / width + eps);
        if constexpr (MultiQuery) {
            inv_q[1] = inv_q[0];
            inv_q[2] = inv_q[0];
        }
    } else {
        const float4 * __restrict__ q0_4 = reinterpret_cast<const float4 *>(query);
        const float4 * __restrict__ q1_4 = MultiQuery ? reinterpret_cast<const float4 *>(query + width) : nullptr;
        const float4 * __restrict__ q2_4 = MultiQuery ? reinterpret_cast<const float4 *>(query + 2 * width) : nullptr;
        for (int r = 0; r < row_count; ++r) {
            const float * __restrict__ px = (r == 0) ? p0 : (r == 1) ? p1 : (r == 2) ? p2 : (r == 3) ? p3 : p4;
            const float4 * __restrict__ x4 = reinterpret_cast<const float4 *>(px);
            float square = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < K4; ++k) {
                const int i4 = threadIdx.x + k * Threads;
                if (i4 < width / 4) {
                    const float4 v = x4[i4];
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
        lds_sync();
        if (threadIdx.x == 0) {
            for (int r = 0; r < row_count; ++r) {
                const float inv = rsqrtf(sum_waves_n<Threads>(sh_sq[r]) / width + eps);
                s_inv[r] = inv;
                #pragma unroll
                for (int q = 0; q < q_count; ++q) {
                    s_w[q][r] = sum_waves_n<Threads>(sh_d[q][r]) * inv / 48.0f;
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
        lds_sync();

        const float w00 = s_w[0][0];
        const float w01 = row_count > 1 ? s_w[0][1] : 0.0f;
        const float w02 = row_count > 2 ? s_w[0][2] : 0.0f;
        const float w03 = row_count > 3 ? s_w[0][3] : 0.0f;
        const float w04 = row_count > 4 ? s_w[0][4] : 0.0f;

        if (direct_pass2_out) {
            const float4 * __restrict__ x0_4 = reinterpret_cast<const float4 *>(p0);
            const float4 * __restrict__ x1_4 = reinterpret_cast<const float4 *>(p1);
            const float4 * __restrict__ x2_4 = reinterpret_cast<const float4 *>(p2);
            const float4 * __restrict__ x3_4 = reinterpret_cast<const float4 *>(p3);
            const float4 * __restrict__ x4_4 = reinterpret_cast<const float4 *>(p4);
            if constexpr (!MultiQuery) {
                float sq0 = 0.0f;
                #pragma unroll
                for (int k = 0; k < K4; ++k) {
                    const int i4 = threadIdx.x + k * Threads;
                    if (i4 < width / 4) {
                        const float4 r0 = x0_4[i4];
                        float4 a0{w00 * r0.x, w00 * r0.y, w00 * r0.z, w00 * r0.w};
                        if (row_count > 1) {
                            const float4 r1 = x1_4[i4];
                            a0 = {fmaf(w01, r1.x, a0.x), fmaf(w01, r1.y, a0.y), fmaf(w01, r1.z, a0.z), fmaf(w01, r1.w, a0.w)};
                        }
                        if (row_count > 2) {
                            const float4 r2 = x2_4[i4];
                            a0 = {fmaf(w02, r2.x, a0.x), fmaf(w02, r2.y, a0.y), fmaf(w02, r2.z, a0.z), fmaf(w02, r2.w, a0.w)};
                        }
                        if (row_count > 3) {
                            const float4 r3 = x3_4[i4];
                            a0 = {fmaf(w03, r3.x, a0.x), fmaf(w03, r3.y, a0.y), fmaf(w03, r3.z, a0.z), fmaf(w03, r3.w, a0.w)};
                        }
                        if (row_count > 4) {
                            const float4 r4 = x4_4[i4];
                            a0 = {fmaf(w04, r4.x, a0.x), fmaf(w04, r4.y, a0.y), fmaf(w04, r4.z, a0.z), fmaf(w04, r4.w, a0.w)};
                        }
                        sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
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
                    }
                }
                sq0 = wave_sum_dpp32(sq0);
                if (lane == 0) sh_out_sq[0][wave_id] = sq0;
                lds_sync();
                inv_q[0] = rsqrtf(sum_waves_n<Threads>(sh_out_sq[0]) / width + eps);
                if (!gamma && out_rms && threadIdx.x == 0) {
                    for (int s = 0; s < eff_streams; ++s) out_rms[s] = inv_q[0];
                }
                return;
            } else {
                const float w10 = s_w[1][0];
                const float w11 = row_count > 1 ? s_w[1][1] : 0.0f;
                const float w12 = row_count > 2 ? s_w[1][2] : 0.0f;
                const float w13 = row_count > 3 ? s_w[1][3] : 0.0f;
                const float w14 = row_count > 4 ? s_w[1][4] : 0.0f;
                const float w20 = s_w[2][0];
                const float w21 = row_count > 1 ? s_w[2][1] : 0.0f;
                const float w22 = row_count > 2 ? s_w[2][2] : 0.0f;
                const float w23 = row_count > 3 ? s_w[2][3] : 0.0f;
                const float w24 = row_count > 4 ? s_w[2][4] : 0.0f;
                float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
                #pragma unroll
                for (int k = 0; k < K4; ++k) {
                    const int i4 = threadIdx.x + k * Threads;
                    if (i4 < width / 4) {
                        const float4 r0 = x0_4[i4];
                        float4 a0{w00 * r0.x, w00 * r0.y, w00 * r0.z, w00 * r0.w};
                        float4 a1{w10 * r0.x, w10 * r0.y, w10 * r0.z, w10 * r0.w};
                        float4 a2{w20 * r0.x, w20 * r0.y, w20 * r0.z, w20 * r0.w};
                        if (row_count > 1) {
                            const float4 r1 = x1_4[i4];
                            a0 = {fmaf(w01, r1.x, a0.x), fmaf(w01, r1.y, a0.y), fmaf(w01, r1.z, a0.z), fmaf(w01, r1.w, a0.w)};
                            a1 = {fmaf(w11, r1.x, a1.x), fmaf(w11, r1.y, a1.y), fmaf(w11, r1.z, a1.z), fmaf(w11, r1.w, a1.w)};
                            a2 = {fmaf(w21, r1.x, a2.x), fmaf(w21, r1.y, a2.y), fmaf(w21, r1.z, a2.z), fmaf(w21, r1.w, a2.w)};
                        }
                        if (row_count > 2) {
                            const float4 r2 = x2_4[i4];
                            a0 = {fmaf(w02, r2.x, a0.x), fmaf(w02, r2.y, a0.y), fmaf(w02, r2.z, a0.z), fmaf(w02, r2.w, a0.w)};
                            a1 = {fmaf(w12, r2.x, a1.x), fmaf(w12, r2.y, a1.y), fmaf(w12, r2.z, a1.z), fmaf(w12, r2.w, a1.w)};
                            a2 = {fmaf(w22, r2.x, a2.x), fmaf(w22, r2.y, a2.y), fmaf(w22, r2.z, a2.z), fmaf(w22, r2.w, a2.w)};
                        }
                        if (row_count > 3) {
                            const float4 r3 = x3_4[i4];
                            a0 = {fmaf(w03, r3.x, a0.x), fmaf(w03, r3.y, a0.y), fmaf(w03, r3.z, a0.z), fmaf(w03, r3.w, a0.w)};
                            a1 = {fmaf(w13, r3.x, a1.x), fmaf(w13, r3.y, a1.y), fmaf(w13, r3.z, a1.z), fmaf(w13, r3.w, a1.w)};
                            a2 = {fmaf(w23, r3.x, a2.x), fmaf(w23, r3.y, a2.y), fmaf(w23, r3.z, a2.z), fmaf(w23, r3.w, a2.w)};
                        }
                        if (row_count > 4) {
                            const float4 r4 = x4_4[i4];
                            a0 = {fmaf(w04, r4.x, a0.x), fmaf(w04, r4.y, a0.y), fmaf(w04, r4.z, a0.z), fmaf(w04, r4.w, a0.w)};
                            a1 = {fmaf(w14, r4.x, a1.x), fmaf(w14, r4.y, a1.y), fmaf(w14, r4.z, a1.z), fmaf(w14, r4.w, a1.w)};
                            a2 = {fmaf(w24, r4.x, a2.x), fmaf(w24, r4.y, a2.y), fmaf(w24, r4.z, a2.z), fmaf(w24, r4.w, a2.w)};
                        }
                        sq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, sq0))));
                        sq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, sq1))));
                        sq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, sq2))));
                        if (out_f32) {
                            reinterpret_cast<float4 *>(out_f32)[i4] = a0;
                            if (eff_streams > 1) reinterpret_cast<float4 *>(out_f32 + width)[i4] = a1;
                            if (eff_streams > 2) reinterpret_cast<float4 *>(out_f32 + 2 * width)[i4] = a2;
                        }
                        if (out_f16) {
                            reinterpret_cast<uint2 *>(out_f16)[i4] = pack_f4_to_h4(a0);
                            if (eff_streams > 1) reinterpret_cast<uint2 *>(out_f16 + width)[i4] = pack_f4_to_h4(a1);
                            if (eff_streams > 2) reinterpret_cast<uint2 *>(out_f16 + 2 * width)[i4] = pack_f4_to_h4(a2);
                        }
                    }
                }
                sq0 = wave_sum_dpp32(sq0);
                sq1 = wave_sum_dpp32(sq1);
                sq2 = wave_sum_dpp32(sq2);
                if (lane == 0) {
                    sh_out_sq[0][wave_id] = sq0;
                    sh_out_sq[1][wave_id] = sq1;
                    sh_out_sq[2][wave_id] = sq2;
                }
                lds_sync();
                #pragma unroll
                for (int q = 0; q < 3; ++q) {
                    inv_q[q] = rsqrtf(sum_waves_n<Threads>(sh_out_sq[q]) / width + eps);
                }
                if (!gamma && out_rms && threadIdx.x == 0) {
                    for (int s = 0; s < eff_streams; ++s) out_rms[s] = inv_q[s];
                }
                return;
            }
        }

        if constexpr (!MultiQuery) {
            float sq0 = 0.0f;
            #pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int kb = wave_id + it * n_waves;
                if (kb < width / 32) {
                    const int idx = kb * 32 + lane;
                    float a0 = w00 * p0[idx];
                    if (row_count > 1) a0 = fmaf(w01, p1[idx], a0);
                    if (row_count > 2) a0 = fmaf(w02, p2[idx], a0);
                    if (row_count > 3) a0 = fmaf(w03, p3[idx], a0);
                    if (row_count > 4) a0 = fmaf(w04, p4[idx], a0);
                    a_reg[0][it] = a0;
                    sq0 = fmaf(a0, a0, sq0);
                }
            }
            sq0 = wave_sum_dpp32(sq0);
            if (lane == 0) sh_out_sq[0][wave_id] = sq0;
            lds_sync();
            inv_q[0] = rsqrtf(sum_waves_n<Threads>(sh_out_sq[0]) / width + eps);
        } else {
            const float w10 = s_w[1][0];
            const float w11 = row_count > 1 ? s_w[1][1] : 0.0f;
            const float w12 = row_count > 2 ? s_w[1][2] : 0.0f;
            const float w13 = row_count > 3 ? s_w[1][3] : 0.0f;
            const float w14 = row_count > 4 ? s_w[1][4] : 0.0f;
            const float w20 = s_w[2][0];
            const float w21 = row_count > 1 ? s_w[2][1] : 0.0f;
            const float w22 = row_count > 2 ? s_w[2][2] : 0.0f;
            const float w23 = row_count > 3 ? s_w[2][3] : 0.0f;
            const float w24 = row_count > 4 ? s_w[2][4] : 0.0f;
            float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
            #pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                const int kb = wave_id + it * n_waves;
                if (kb < width / 32) {
                    const int idx = kb * 32 + lane;
                    const float r0 = p0[idx];
                    float a0 = w00 * r0;
                    float a1 = w10 * r0;
                    float a2 = w20 * r0;
                    if (row_count > 1) {
                        const float r1 = p1[idx];
                        a0 = fmaf(w01, r1, a0);
                        a1 = fmaf(w11, r1, a1);
                        a2 = fmaf(w21, r1, a2);
                    }
                    if (row_count > 2) {
                        const float r2 = p2[idx];
                        a0 = fmaf(w02, r2, a0);
                        a1 = fmaf(w12, r2, a1);
                        a2 = fmaf(w22, r2, a2);
                    }
                    if (row_count > 3) {
                        const float r3 = p3[idx];
                        a0 = fmaf(w03, r3, a0);
                        a1 = fmaf(w13, r3, a1);
                        a2 = fmaf(w23, r3, a2);
                    }
                    if (row_count > 4) {
                        const float r4 = p4[idx];
                        a0 = fmaf(w04, r4, a0);
                        a1 = fmaf(w14, r4, a1);
                        a2 = fmaf(w24, r4, a2);
                    }
                    a_reg[0][it] = a0;
                    a_reg[1][it] = a1;
                    a_reg[2][it] = a2;
                    sq0 = fmaf(a0, a0, sq0);
                    sq1 = fmaf(a1, a1, sq1);
                    sq2 = fmaf(a2, a2, sq2);
                }
            }
            sq0 = wave_sum_dpp32(sq0);
            sq1 = wave_sum_dpp32(sq1);
            sq2 = wave_sum_dpp32(sq2);
            if (lane == 0) {
                sh_out_sq[0][wave_id] = sq0;
                sh_out_sq[1][wave_id] = sq1;
                sh_out_sq[2][wave_id] = sq2;
            }
            lds_sync();
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                inv_q[q] = rsqrtf(sum_waves_n<Threads>(sh_out_sq[q]) / width + eps);
            }
        }
    }

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int kb = wave_id + it * n_waves;
        if (kb < width / 32) {
            const int idx = kb * 32 + lane;
            for (int s = 0; s < eff_streams; ++s) {
                const float raw = (MultiQuery && s == 1) ? a_reg[1][it]
                                : ((MultiQuery && s == 2) ? a_reg[2][it] : a_reg[0][it]);
                const float inv = (MultiQuery && s == 1) ? inv_q[1]
                                : ((MultiQuery && s == 2) ? inv_q[2] : inv_q[0]);
                const float * g = gamma ? (gamma + (MultiQuery ? s * width : 0)) : nullptr;
                const float val = g ? (raw * inv * g[idx]) : raw;
                if (out_f32) out_f32[size_t(s) * width + idx] = val;
                if (out_f16) out_f16[size_t(s) * width + idx] = static_cast<_Float16>(val);
                if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(s) * (width / 32) + kb], lane);
            }
        }
    }
}

template<bool MultiQuery, int Threads>
__device__ __forceinline__ void expert_next_depth_read_body(const inkling_next_read & nr) {
    const int row_count = nr.row_count;
    const float * __restrict__ p0 = nr.rows[0];
    const float * __restrict__ p1 = row_count > 1 ? nr.rows[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? nr.rows[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? nr.rows[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? nr.rows[4] : p0;
    expert_next_depth_read_fields<MultiQuery, Threads>(
        p0, p1, p2, p3, p4, row_count, nr.out_streams, nr.query, nr.gamma, nr.epsilon,
        nr.out_f32, static_cast<_Float16 *>(nr.out_f16), static_cast<InklingQ8Act *>(nr.out_q8), nr.out_rms);
}

template<bool MultiQuery, int Threads>
__device__ __forceinline__ void expert_next_depth_read_dev(const inkling_next_read * __restrict__ nr_ptr) {
    const int row_count = nr_ptr->row_count;
    const float * __restrict__ p0 = nr_ptr->rows[0];
    const float * __restrict__ p1 = row_count > 1 ? nr_ptr->rows[1] : p0;
    const float * __restrict__ p2 = row_count > 2 ? nr_ptr->rows[2] : p0;
    const float * __restrict__ p3 = row_count > 3 ? nr_ptr->rows[3] : p0;
    const float * __restrict__ p4 = row_count > 4 ? nr_ptr->rows[4] : p0;
    expert_next_depth_read_fields<MultiQuery, Threads>(
        p0, p1, p2, p3, p4, row_count, nr_ptr->out_streams, nr_ptr->query, nr_ptr->gamma, nr_ptr->epsilon,
        nr_ptr->out_f32, static_cast<_Float16 *>(nr_ptr->out_f16),
        static_cast<InklingQ8Act *>(nr_ptr->out_q8), nr_ptr->out_rms);
}

__device__ __forceinline__ float apply_ffn_conv_residual(
        float moe_val, int row, const float * __restrict__ ffn_conv,
        float * __restrict__ ffn_history, const float * __restrict__ residual_in,
        float * __restrict__ residual_out, float * __restrict__ undo_ffn_conv,
        int pos, float * __restrict__ prelude_copy) {
    if (undo_ffn_conv && pos >= 3) {
        undo_ffn_conv[row] = ffn_history[(pos % 3) * width + row];
    }
    const float r0 = 3 <= pos ? ffn_history[((pos - 3) % 3) * width + row] : 0.0f;
    const float r1 = 2 <= pos ? ffn_history[((pos - 2) % 3) * width + row] : 0.0f;
    const float r2 = 1 <= pos ? ffn_history[((pos - 1) % 3) * width + row] : 0.0f;
    ffn_history[(pos % 3) * width + row] = moe_val;
    const float4 taps = reinterpret_cast<const float4 *>(ffn_conv)[row];
    float csum = fmaf(r0, taps.x, 0.0f);
    csum = fmaf(r1, taps.y, csum);
    csum = fmaf(r2, taps.z, csum);
    csum = fmaf(moe_val, taps.w, csum);
    const float res_out = (csum + moe_val) * 0.4472135954999579f + residual_in[row];
    residual_out[row] = res_out;
    if (prelude_copy) prelude_copy[row] = res_out;
    return res_out;
}

template<class TileQuant, int Stride, int KBlocks = intermediate / 32>
__device__ __forceinline__ float down_dot_2x_peeled(
        const TileQuant * __restrict__ row_weights, const InklingQ8Act * __restrict__ x_exp,
        int kb_start, int r, int k_half) {
    static_assert(KBlocks % Stride == 0);
    using Raw = typename TileRawSelector<TileQuant>::type;
    int kb0 = kb_start;
    Raw w_cur = load_tile_raw(row_weights[kb0 + k_half], r);
    ActUniform x0_cur = load_act_uniform(x_exp[kb0]);
    ActUniform x1_cur = load_act_uniform(x_exp[kb0 + 1]);
    float sum = 0.0f;
    #pragma nounroll
    for (; kb0 + Stride < KBlocks; kb0 += Stride) {
        const int kb_next = kb0 + Stride;
        const Raw w_nxt = load_tile_raw(row_weights[kb_next + k_half], r);
        const ActUniform x0_nxt = load_act_uniform(x_exp[kb_next]);
        const ActUniform x1_nxt = load_act_uniform(x_exp[kb_next + 1]);
        sched_barrier0();
        sum += dot_tile_u_sel(w_cur, x0_cur, x1_cur, k_half);
        w_cur = w_nxt;
        x0_cur = x0_nxt;
        x1_cur = x1_nxt;
    }
    return sum + dot_tile_u_sel(w_cur, x0_cur, x1_cur, k_half);
}

template<class TileQuant>
__global__ __launch_bounds__(256, 8) void expert_gate_up_decode_q8_256(
        const TileQuant * __restrict__ gate_up, const InklingQ8Act * __restrict__ input_q8,
        const ExpertGroup * __restrict__ groups, InklingQ8Act * __restrict__ hidden_q8) {
    const int m_tile32 = blockIdx.x;
    const int job = blockIdx.y;
    const int expert = readfirst_i(groups[job].expert);
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int is_up = readfirst_i(wave_id >> 2);
    const int sub_m = readfirst_i((wave_id >> 1) & 1);
    const int ks = readfirst_i(wave_id & 1);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    const int m_tile16 = m_tile32 * 2 + sub_m;
    constexpr int k_blocks = width / 32;
    constexpr size_t up_offset = size_t(intermediate / 16) * k_blocks;
    const TileQuant * row_weights = gate_up
        + (size_t(expert) * (2 * intermediate / 16) + m_tile16) * k_blocks
        + (is_up ? up_offset : 0);

    float sum = down_dot_2x_peeled<TileQuant, 4, k_blocks>(row_weights, input_q8, ks * 2, r, k_half);
    sum += __shfl_xor(sum, 16, 32);

    __shared__ float partials[2][2][32];
    if (k_half == 0) partials[is_up][ks][sub_m * 16 + r] = sum;
    lds_sync();
    if (wave_id == 0) {
        const float g = partials[0][0][lane] + partials[0][1][lane];
        const float u = partials[1][0][lane] + partials[1][1][lane];
        inkling_quantize_wave_q8(situ(g, u), hidden_q8[size_t(job) * (intermediate / 32) + m_tile32], lane);
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(256) void expert_down_reduce_conv_decode(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        inkling_next_read next_read) {
    const int m_tile = blockIdx.x;
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    const int expert = readfirst_i(groups[wave_id].expert);
    const float coeff = coefficients[wave_id];
    constexpr int k_blocks = intermediate / 32;
    const TileQuant * row_weights = down + (size_t(expert) * (width / 16) + m_tile) * k_blocks;
    const InklingQ8Act * x_exp = hidden_q8 + size_t(wave_id) * k_blocks;

    float sum = down_dot_2x_peeled<TileQuant, 2>(row_weights, x_exp, 0, r, k_half);
    sum += __shfl_xor(sum, 16, 32);
    __shared__ float partials[8][16];
    if (k_half == 0) partials[wave_id][r] = sum * coeff;
    lds_sync();
    if (wave_id == 0 && k_half == 0) {
        float moe_val = 0.0f;
        #pragma unroll
        for (int h = 0; h < 8; ++h) moe_val += partials[h][r];
        const int row = m_tile * 16 + r;
        const int pos = pos_ptr ? *pos_ptr : pos_immediate;
        float * prelude_dst = NextMode >= 0 ? next_read.prelude_copy : nullptr;
        apply_ffn_conv_residual(moe_val, row, ffn_conv, ffn_history, residual_in,
            residual_out, undo_ffn_conv, pos, prelude_dst);
    }
    if constexpr (NextMode >= 0) {
        if (inkling_last_block_arrive(next_read.done_counter, width / 16)) {
            expert_next_depth_read_body<NextMode == 1, 256>(next_read);
        }
    }
}

template<bool MultiQuery, int NumWaves = 32>
__device__ __forceinline__ void expert_next_depth_read_coop72_dev(
        const inkling_next_read * __restrict__ nr, const float * __restrict__ s_res_out) {
    constexpr int q_count = MultiQuery ? 3 : 1;
    const int kb = blockIdx.x;
    uint32_t * __restrict__ arrive = nr->done_counter;
    uint32_t * __restrict__ sense = nr->done_sense ? nr->done_sense : nr->done_tile;

    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx = kb * 32 + lane;
    const int row_count = nr->row_count;
    const int eff_streams = nr->out_streams;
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

    float * __restrict__ dr_sq = nr->down_partials;
    float * __restrict__ dr_dot = dr_sq + 360;
    float * __restrict__ dr_out_sq = dr_dot + q_count * 360;

    float q0_val = 0.0f, q1_val = 0.0f, q2_val = 0.0f, ext_v = 0.0f;
    if (query && wave_id < row_count) {
        q0_val = query[idx];
        if constexpr (MultiQuery) {
            q1_val = query[width + idx];
            q2_val = query[2 * width + idx];
        }
        if (wave_id != row_count - 1) {
            const float * __restrict__ px = (wave_id == 0) ? p0 : (wave_id == 1) ? p1 : (wave_id == 2) ? p2 : (wave_id == 3) ? p3 : p4;
            ext_v = px[idx];
        }
    }
    float g_val = 1.0f;
    if (gamma && wave_id < eff_streams) {
        g_val = gamma[size_t(MultiQuery ? wave_id : 0) * width + idx];
    }

    lds_sync();

    __shared__ float s_inv[5];
    __shared__ float s_w[q_count][5];
    __shared__ float s_rows[5][32];
    __shared__ float s_blend[q_count][32];

    if (!query) {
        if (wave_id == 0) {
            const float v = s_res_out[lane];
            s_blend[0][lane] = v;
            if constexpr (MultiQuery) {
                s_blend[1][lane] = v;
                s_blend[2][lane] = v;
            }
            const float sq = wave_sum_dpp32(v * v);
            if (lane == 0) {
                dr_out_sq[kb] = sq;
                if constexpr (MultiQuery) {
                    dr_out_sq[72 + kb] = sq;
                    dr_out_sq[144 + kb] = sq;
                }
            }
        }
        if (!inkling_grid_barrier(arrive, sense, 72u)) return;
    } else {
        for (int r = wave_id; r < row_count; r += NumWaves) {
            float v;
            if (r == row_count - 1) {
                v = s_res_out[lane];
            } else {
                v = ext_v;
            }
            s_rows[r][lane] = v;
            const float sq = wave_sum_dpp32(v * v);
            const float d0 = wave_sum_dpp32(v * q0_val);
            if (lane == 0) {
                dr_sq[r * 72 + kb] = sq;
                dr_dot[0 * 360 + r * 72 + kb] = d0;
            }
            if constexpr (MultiQuery) {
                const float d1 = wave_sum_dpp32(v * q1_val);
                const float d2 = wave_sum_dpp32(v * q2_val);
                if (lane == 0) {
                    dr_dot[1 * 360 + r * 72 + kb] = d1;
                    dr_dot[2 * 360 + r * 72 + kb] = d2;
                }
            }
        }
        if (!inkling_grid_barrier(arrive, sense, 72u)) return;

        for (int r = wave_id; r < row_count; r += NumWaves) {
            const float * __restrict__ sq_row = dr_sq + r * 72;
            float sq_p = sq_row[lane] + sq_row[32 + lane];
            if (lane < 8) sq_p += sq_row[64 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(sq_p) / width + eps);
            if (lane == 0) s_inv[r] = inv;
            #pragma unroll
            for (int q = 0; q < q_count; ++q) {
                const float * __restrict__ dq_row = dr_dot + q * 360 + r * 72;
                float dq_p = dq_row[lane] + dq_row[32 + lane];
                if (lane < 8) dq_p += dq_row[64 + lane];
                const float dq_r = wave_sum_dpp32(dq_p);
                if (lane == 0) s_w[q][r] = dq_r * inv / 48.0f;
            }
        }
        lds_sync();
        if (wave_id < q_count) {
            const int q = wave_id;
            const float sw0 = s_w[q][0];
            const float sw1 = (row_count > 1) ? s_w[q][1] : -INFINITY;
            const float sw2 = (row_count > 2) ? s_w[q][2] : -INFINITY;
            const float sw3 = (row_count > 3) ? s_w[q][3] : -INFINITY;
            const float sw4 = (row_count > 4) ? s_w[q][4] : -INFINITY;
            const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
            const float w0 = expf(sw0 - top);
            const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
            const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
            const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
            const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
            const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
            float a = (w0 * (s_inv[0] * inv_tot)) * s_rows[0][lane];
            if (row_count > 1) a = fmaf(w1 * (s_inv[1] * inv_tot), s_rows[1][lane], a);
            if (row_count > 2) a = fmaf(w2 * (s_inv[2] * inv_tot), s_rows[2][lane], a);
            if (row_count > 3) a = fmaf(w3 * (s_inv[3] * inv_tot), s_rows[3][lane], a);
            if (row_count > 4) a = fmaf(w4 * (s_inv[4] * inv_tot), s_rows[4][lane], a);
            s_blend[q][lane] = a;
            const float sq_out = wave_sum_dpp32(a * a);
            if (lane == 0) dr_out_sq[q * 72 + kb] = sq_out;
        }
        if (!inkling_grid_barrier(arrive, sense, 72u)) return;
    }

    if (wave_id < eff_streams) {
        const int s = wave_id;
        const int q = (MultiQuery && query) ? s : 0;
        const float * __restrict__ o_sq = dr_out_sq + q * 72;
        float p_sq = o_sq[lane] + o_sq[32 + lane];
        if (lane < 8) p_sq += o_sq[64 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
        if (!gamma && out_rms && kb == 0 && lane == 0) {
            out_rms[s] = inv;
        }
        const float raw = s_blend[q][lane];
        const float val = gamma ? (raw * inv * g_val) : raw;
        if (out_f32) out_f32[size_t(s) * width + idx] = val;
        if (out_f16) out_f16[size_t(s) * width + idx] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(s) * 72 + kb], lane);
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(128, 8) void expert_down_split8_conv_decode_dev(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        const inkling_next_read * __restrict__ d_next_read,
        float * __restrict__ down_partials, uint32_t * __restrict__ done_down_tile) {
    const int kb = readfirst_i(blockIdx.x);
    const int exp_id = readfirst_i(blockIdx.y);
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int sub_m = readfirst_i(wave_id >> 1);
    const int ks = readfirst_i(wave_id & 1);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    const int expert = readfirst_i(groups[exp_id].expert);
    const float coeff = coefficients[exp_id];
    constexpr int k_blocks = intermediate / 32;
    constexpr uint32_t row_stride = std::is_same_v<TileQuant, IQ4Tile16> ? 16u : 32u;
    constexpr uint32_t sc_base = std::is_same_v<TileQuant, IQ4Tile16> ? 256u : 512u;
    constexpr uint32_t tile_bytes = uint32_t(sizeof(TileQuant));
    constexpr uint32_t step_bytes = 4u * tile_bytes;

    __shared__ InklingQ8Act s_xq[k_blocks];
    if (threadIdx.x < 108) {
        const uint4 * __restrict__ src4 = reinterpret_cast<const uint4 *>(hidden_q8 + size_t(exp_id) * k_blocks);
        reinterpret_cast<uint4 *>(s_xq)[threadIdx.x] = src4[threadIdx.x];
    }

    const TileQuant * __restrict__ row_weights =
        down + (size_t(expert) * (width / 16) + size_t(kb) * 2 + sub_m) * k_blocks;
    const uint32_t v_off0 = uint32_t(k_half) * tile_bytes + uint32_t(r) * row_stride;
    const uint32_t s_off0 = uint32_t(k_half) * tile_bytes + sc_base + uint32_t(r) * 2u;
    const uint32_t v_off1 = v_off0 + step_bytes;
    const uint32_t s_off1 = s_off0 + step_bytes;
    const int kb_start = ks * 2;
    const auto wA = load_tile_raw_uni(row_weights + kb_start, 0, v_off0, s_off0);

    lds_sync();

    float sum = dot_2x_lds_pipelined<TileQuant, k_blocks>(
        row_weights, s_xq, kb_start, r, k_half, wA, v_off0, s_off0, v_off1, s_off1);
    sum += __shfl_xor(sum, 16, 32);

    __shared__ float partials[2][2][16];
    if (k_half == 0) partials[sub_m][ks][r] = sum;
    lds_sync();

    if (wave_id == 0) {
        const int w_sub = lane >> 4;
        const int w_r = lane & 15;
        down_partials[size_t(exp_id) * width + size_t(kb) * 32 + lane] =
            (partials[w_sub][0][w_r] + partials[w_sub][1][w_r]) * coeff;
    }

    if (!inkling_last_block_arrive(&done_down_tile[kb * 32], 8u)) return;

    __shared__ float s_res_out[32];
    if (wave_id == 0) {
        const int row = kb * 32 + lane;
        const int pos = readfirst_i(pos_ptr ? *pos_ptr : pos_immediate);
        const float p0 = down_partials[0 * width + row];
        const float p1 = down_partials[1 * width + row];
        const float p2 = down_partials[2 * width + row];
        const float p3 = down_partials[3 * width + row];
        const float p4 = down_partials[4 * width + row];
        const float p5 = down_partials[5 * width + row];
        const float p6 = down_partials[6 * width + row];
        const float p7 = down_partials[7 * width + row];
        float old_hist = 0.0f;
        if (undo_ffn_conv && pos >= 3) {
            old_hist = ffn_history[(pos % 3) * width + row];
        }
        const float r0 = 3 <= pos ? ffn_history[((pos - 3) % 3) * width + row] : 0.0f;
        const float r1 = 2 <= pos ? ffn_history[((pos - 2) % 3) * width + row] : 0.0f;
        const float r2 = 1 <= pos ? ffn_history[((pos - 1) % 3) * width + row] : 0.0f;
        const float4 taps = reinterpret_cast<const float4 *>(ffn_conv)[row];
        const float res_in = residual_in[row];
        const float moe_val = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        if (undo_ffn_conv && pos >= 3) {
            undo_ffn_conv[row] = old_hist;
        }
        ffn_history[(pos % 3) * width + row] = moe_val;
        float csum = fmaf(r0, taps.x, 0.0f);
        csum = fmaf(r1, taps.y, csum);
        csum = fmaf(r2, taps.z, csum);
        csum = fmaf(moe_val, taps.w, csum);
        const float res_out = (csum + moe_val) * 0.4472135954999579f + res_in;
        residual_out[row] = res_out;
        if constexpr (NextMode >= 0) {
            float * prelude_dst = d_next_read->prelude_copy;
            if (prelude_dst) prelude_dst[row] = res_out;
            s_res_out[lane] = res_out;
        }
    }
    if constexpr (NextMode >= 0) {
        expert_next_depth_read_coop72_dev<NextMode == 1, 4>(d_next_read, s_res_out);
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(1024) void expert_down_reduce_conv_decode_dev_512(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        const inkling_next_read * __restrict__ d_next_read) {
    const int kb = readfirst_i(blockIdx.x);
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int ks = readfirst_i(wave_id >> 3);
    const int exp_id = readfirst_i(wave_id & 7);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int sub = lane >> 4;
    const int expert = readfirst_i(groups[exp_id].expert);
    const float coeff = coefficients[exp_id];
    constexpr int k_blocks = intermediate / 32;
    const TileQuant * __restrict__ row_weights =
        down + (size_t(expert) * (width / 16) + size_t(kb) * 2) * k_blocks;
    const InklingQ8Act * __restrict__ x_exp = hidden_q8 + size_t(exp_id) * k_blocks;

    const float sum = dot_9tiles_pipelined<TileQuant, 4>(row_weights, x_exp, ks, r, sub);

    __shared__ float partials[4][8][32];
    partials[ks][exp_id][lane] = sum * coeff;

    const int row = kb * 32 + lane;
    int pos = 0;
    float old_hist = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, res_in = 0.0f;
    float4 taps{};
    if (wave_id == 0) {
        pos = readfirst_i(pos_ptr ? *pos_ptr : pos_immediate);
        if (undo_ffn_conv && pos >= 3) {
            old_hist = ffn_history[(pos % 3) * width + row];
        }
        r0 = 3 <= pos ? ffn_history[((pos - 3) % 3) * width + row] : 0.0f;
        r1 = 2 <= pos ? ffn_history[((pos - 2) % 3) * width + row] : 0.0f;
        r2 = 1 <= pos ? ffn_history[((pos - 1) % 3) * width + row] : 0.0f;
        taps = reinterpret_cast<const float4 *>(ffn_conv)[row];
        res_in = residual_in[row];
    }

    lds_sync();
    if (wave_id == 0) {
        float moe_val = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            moe_val += (partials[0][h][lane] + partials[2][h][lane])
                     + (partials[1][h][lane] + partials[3][h][lane]);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(moe_val));
#endif
        sched_barrier0();
        #pragma unroll
        for (int h = 4; h < 8; ++h) {
            moe_val += (partials[0][h][lane] + partials[2][h][lane])
                     + (partials[1][h][lane] + partials[3][h][lane]);
        }
        if (undo_ffn_conv && pos >= 3) {
            undo_ffn_conv[row] = old_hist;
        }
        ffn_history[(pos % 3) * width + row] = moe_val;
        float csum = fmaf(r0, taps.x, 0.0f);
        csum = fmaf(r1, taps.y, csum);
        csum = fmaf(r2, taps.z, csum);
        csum = fmaf(moe_val, taps.w, csum);
        const float res_out = (csum + moe_val) * 0.4472135954999579f + res_in;
        residual_out[row] = res_out;
        if constexpr (NextMode >= 0) {
            float * prelude_dst = d_next_read->prelude_copy;
            if (prelude_dst) prelude_dst[row] = res_out;
            partials[0][0][lane] = res_out;
        }
    }
    if constexpr (NextMode >= 0) {
        expert_next_depth_read_coop72_dev<NextMode == 1>(d_next_read, &partials[0][0][0]);
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(256, 8) void expert_down_splitk4_reduce_conv_decode_dev(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        const inkling_next_read * __restrict__ d_next_read) {
    const int kb = blockIdx.x;
    const int ks = blockIdx.y;
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int exp_id = wave_id;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int sub = lane >> 4;
    const int m_tile16 = kb * 2 + sub;
    const int expert = readfirst_i(groups[exp_id].expert);
    const float coeff = coefficients[exp_id];
    constexpr int k_blocks = intermediate / 32;
    const TileQuant * row_weights = down + (size_t(expert) * (width / 16) + m_tile16) * k_blocks;
    const InklingQ8Act * x_exp = hidden_q8 + size_t(exp_id) * k_blocks;

    using Raw = typename TileRawSelector<TileQuant>::type;
    int kb_in = ks;
    Raw w_cur = load_tile_raw(row_weights[kb_in], r);
    ActUniform x_cur = load_act_uniform(x_exp[kb_in]);
    float sum = 0.0f;
    #pragma nounroll
    for (; kb_in + 4 < k_blocks; kb_in += 4) {
        const Raw w_nxt = load_tile_raw(row_weights[kb_in + 4], r);
        const ActUniform x_nxt = load_act_uniform(x_exp[kb_in + 4]);
        sched_barrier0();
        sum += dot_tile_u(w_cur, x_cur);
        w_cur = w_nxt;
        x_cur = x_nxt;
    }
    sum += dot_tile_u(w_cur, x_cur);

    __shared__ float partials[8][32];
    partials[exp_id][lane] = sum * coeff;
    lds_sync();
    float * __restrict__ split_partials = d_next_read->down_partials + 2048;
    if (wave_id == 0) {
        const float partial_val =
            ((partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]))
          + ((partials[4][lane] + partials[5][lane]) + (partials[6][lane] + partials[7][lane]));
        split_partials[size_t(ks) * width + kb * 32 + lane] = partial_val;
    }
    if (!inkling_last_block_arrive(&d_next_read->done_tile[kb * 32 + 16], 4u)) return;
    if (wave_id == 0) {
        const int row = kb * 32 + lane;
        const float moe_val =
            (split_partials[0 * width + row] + split_partials[1 * width + row])
          + (split_partials[2 * width + row] + split_partials[3 * width + row]);
        const int pos = pos_ptr ? *pos_ptr : pos_immediate;
        float * prelude_dst = NextMode >= 0 ? d_next_read->prelude_copy : nullptr;
        const float res_out = apply_ffn_conv_residual(moe_val, row, ffn_conv, ffn_history, residual_in,
            residual_out, undo_ffn_conv, pos, prelude_dst);
        if constexpr (NextMode >= 0) {
            partials[0][lane] = res_out;
        }
    }
    if constexpr (NextMode >= 0) {
        expert_next_depth_read_coop72_dev<NextMode == 1>(d_next_read, &partials[0][0]);
    }
}

template<bool MultiQuery>
__device__ __forceinline__ void expert_next_depth_read_coop144_dev(
        const inkling_next_read * __restrict__ nr, const float * __restrict__ s_res_out) {
    constexpr int q_count = MultiQuery ? 3 : 1;
    const int m_tile = blockIdx.x;
    uint32_t * __restrict__ arrive = nr->done_counter;
    uint32_t * __restrict__ sense = nr->done_sense ? nr->done_sense : nr->done_tile;

    lds_sync();

    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int idx16 = m_tile * 16 + lane;
    const int row_count = nr->row_count;
    const int eff_streams = nr->out_streams;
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

    float * __restrict__ dr_sq = nr->down_partials;
    float * __restrict__ dr_dot = dr_sq + 720;
    float * __restrict__ dr_out_sq = dr_dot + q_count * 720;
    float * __restrict__ dr_blend = dr_out_sq + q_count * 144;

    __shared__ float s_inv[5];
    __shared__ float s_w[q_count][5];
    __shared__ float s_rows[5][16];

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
        if (!inkling_grid_barrier(arrive, sense, 144u)) return;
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
                s_rows[wave_id][lane] = v;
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
        if (!inkling_grid_barrier(arrive, sense, 144u)) return;

        if (wave_id < row_count) {
            const float * __restrict__ sq_row = dr_sq + wave_id * 144;
            float sq_p = (sq_row[lane] + sq_row[32 + lane]) + (sq_row[64 + lane] + sq_row[96 + lane]);
            if (lane < 16) sq_p += sq_row[128 + lane];
            const float inv = rsqrtf(wave_sum_dpp32(sq_p) / width + eps);
            if (lane == 0) s_inv[wave_id] = inv;
            #pragma unroll
            for (int q = 0; q < q_count; ++q) {
                const float * __restrict__ dq_row = dr_dot + q * 720 + wave_id * 144;
                float dq_p = (dq_row[lane] + dq_row[32 + lane]) + (dq_row[64 + lane] + dq_row[96 + lane]);
                if (lane < 16) dq_p += dq_row[128 + lane];
                const float dq_r = wave_sum_dpp32(dq_p);
                if (lane == 0) s_w[q][wave_id] = dq_r * inv / 48.0f;
            }
        }
        lds_sync();
        if (wave_id < q_count) {
            const int q = wave_id;
            const float sw0 = s_w[q][0];
            const float sw1 = (row_count > 1) ? s_w[q][1] : -INFINITY;
            const float sw2 = (row_count > 2) ? s_w[q][2] : -INFINITY;
            const float sw3 = (row_count > 3) ? s_w[q][3] : -INFINITY;
            const float sw4 = (row_count > 4) ? s_w[q][4] : -INFINITY;
            const float top = fmaxf(fmaxf(sw0, sw1), fmaxf(sw2, fmaxf(sw3, sw4)));
            const float w0 = expf(sw0 - top);
            const float w1 = (row_count > 1) ? expf(sw1 - top) : 0.0f;
            const float w2 = (row_count > 2) ? expf(sw2 - top) : 0.0f;
            const float w3 = (row_count > 3) ? expf(sw3 - top) : 0.0f;
            const float w4 = (row_count > 4) ? expf(sw4 - top) : 0.0f;
            const float inv_tot = 1.0f / ((w0 + w1) + (w2 + w3) + w4);
            float a = 0.0f;
            if (lane < 16) {
                a = (w0 * (s_inv[0] * inv_tot)) * s_rows[0][lane];
                if (row_count > 1) a = fmaf(w1 * (s_inv[1] * inv_tot), s_rows[1][lane], a);
                if (row_count > 2) a = fmaf(w2 * (s_inv[2] * inv_tot), s_rows[2][lane], a);
                if (row_count > 3) a = fmaf(w3 * (s_inv[3] * inv_tot), s_rows[3][lane], a);
                if (row_count > 4) a = fmaf(w4 * (s_inv[4] * inv_tot), s_rows[4][lane], a);
                dr_blend[q * width + idx16] = a;
            }
            const float sq_out = wave_sum_dpp32(a * a);
            if (lane == 0) dr_out_sq[q * 144 + m_tile] = sq_out;
        }
        if (!inkling_grid_barrier(arrive, sense, 144u)) return;
    }

    if (m_tile < 72 && wave_id < eff_streams) {
        const int kb = m_tile;
        const int idx32 = kb * 32 + lane;
        const int s = wave_id;
        const int q = (MultiQuery && query) ? s : 0;
        const float * __restrict__ o_sq = dr_out_sq + q * 144;
        float p_sq = (o_sq[lane] + o_sq[32 + lane]) + (o_sq[64 + lane] + o_sq[96 + lane]);
        if (lane < 16) p_sq += o_sq[128 + lane];
        const float inv = rsqrtf(wave_sum_dpp32(p_sq) / width + eps);
        if (!gamma && out_rms && kb == 0 && lane == 0) {
            out_rms[s] = inv;
        }
        const float raw = dr_blend[q * width + idx32];
        const float * g = gamma ? (gamma + (MultiQuery ? s * width : 0)) : nullptr;
        const float val = g ? (raw * inv * g[idx32]) : raw;
        if (out_f32) out_f32[size_t(s) * width + idx32] = val;
        if (out_f16) out_f16[size_t(s) * width + idx32] = static_cast<_Float16>(val);
        if (out_q8) inkling_quantize_wave_q8(val, out_q8[size_t(s) * 72 + kb], lane);
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(512, 2) void expert_down_reduce_conv_decode_dev_144(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        const inkling_next_read * __restrict__ d_next_read) {
    const int m_tile = blockIdx.x;
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int ks = wave_id >> 3;
    const int exp_id = wave_id & 7;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    const int expert = readfirst_i(groups[exp_id].expert);
    const float coeff = coefficients[exp_id];
    constexpr int k_blocks = intermediate / 32;
    const TileQuant * row_weights = down + (size_t(expert) * (width / 16) + m_tile) * k_blocks;
    const InklingQ8Act * x_exp = hidden_q8 + size_t(exp_id) * k_blocks;

    float sum = down_dot_2x_peeled<TileQuant, 4>(row_weights, x_exp, ks * 2, r, k_half);
    sum += __shfl_xor(sum, 16, 32);

    __shared__ float partials[2][8][16];
    if (k_half == 0) partials[ks][exp_id][r] = sum * coeff;
    lds_sync();
    if (wave_id == 0 && k_half == 0) {
        const float moe_val =
            ((partials[0][0][r] + partials[0][1][r]) + (partials[0][2][r] + partials[0][3][r]))
          + ((partials[0][4][r] + partials[0][5][r]) + (partials[0][6][r] + partials[0][7][r]))
          + ((partials[1][0][r] + partials[1][1][r]) + (partials[1][2][r] + partials[1][3][r]))
          + ((partials[1][4][r] + partials[1][5][r]) + (partials[1][6][r] + partials[1][7][r]));
        const int row = m_tile * 16 + r;
        const int pos = pos_ptr ? *pos_ptr : pos_immediate;
        float * prelude_dst = NextMode >= 0 ? d_next_read->prelude_copy : nullptr;
        const float res_out = apply_ffn_conv_residual(moe_val, row, ffn_conv, ffn_history, residual_in,
            residual_out, undo_ffn_conv, pos, prelude_dst);
        if constexpr (NextMode >= 0) {
            partials[0][0][r] = res_out;
        }
    }
    if constexpr (NextMode >= 0) {
        expert_next_depth_read_coop144_dev<NextMode == 1>(d_next_read, &partials[0][0][0]);
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(256) void expert_down_reduce_conv_decode_topk(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        inkling_next_read next_read, int topk) {
    const int m_tile = blockIdx.x;
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    __shared__ float partials[8][16];

    if (wave_id < topk) {
        const int expert = readfirst_i(groups[wave_id].expert);
        const float coeff = coefficients[wave_id];
        constexpr int k_blocks = intermediate / 32;
        const TileQuant * row_weights = down + (size_t(expert) * (width / 16) + m_tile) * k_blocks;
        const InklingQ8Act * x_exp = hidden_q8 + size_t(wave_id) * k_blocks;
        float sum = down_dot_2x_peeled<TileQuant, 2>(row_weights, x_exp, 0, r, k_half);
        sum += __shfl_xor(sum, 16, 32);
        if (k_half == 0) partials[wave_id][r] = sum * coeff;
    } else if (k_half == 0) {
        partials[wave_id][r] = 0.0f;
    }
    lds_sync();
    if (wave_id == 0 && k_half == 0) {
        float moe_val = 0.0f;
        #pragma unroll
        for (int h = 0; h < 8; ++h) moe_val += partials[h][r];
        const int row = m_tile * 16 + r;
        const int pos = pos_ptr ? *pos_ptr : pos_immediate;
        float * prelude_dst = NextMode >= 0 ? next_read.prelude_copy : nullptr;
        apply_ffn_conv_residual(moe_val, row, ffn_conv, ffn_history, residual_in,
            residual_out, undo_ffn_conv, pos, prelude_dst);
    }
    if constexpr (NextMode >= 0) {
        if (inkling_last_block_arrive(next_read.done_counter, width / 16)) {
            expert_next_depth_read_body<NextMode == 1, 256>(next_read);
        }
    }
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(256) void expert_down_splitk_conv_decode(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        inkling_next_read next_read) {
    const int pair = blockIdx.x;
    const int k_split = blockIdx.y;
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int sub = lane >> 4;
    const int expert = readfirst_i(groups[wave_id].expert);
    const float coeff = coefficients[wave_id];
    constexpr int k_blocks = intermediate / 32;
    static_assert(k_blocks % 4 == 0);
    const TileQuant * row_weights = down + (size_t(expert) * (width / 16) + pair * 2 + sub) * k_blocks;
    const InklingQ8Act * x_exp = hidden_q8 + size_t(wave_id) * k_blocks;

    using Raw = typename TileRawSelector<TileQuant>::type;
    int kb = k_split;
    Raw w_cur = load_tile_raw(row_weights[kb], r);
    ActUniform x_cur = load_act_uniform(x_exp[kb]);
    float sum = 0.0f;
    #pragma nounroll
    for (; kb + 4 < k_blocks; kb += 4) {
        const Raw w_nxt = load_tile_raw(row_weights[kb + 4], r);
        const ActUniform x_nxt = load_act_uniform(x_exp[kb + 4]);
        sched_barrier0();
        sum += dot_tile_u(w_cur, x_cur);
        w_cur = w_nxt;
        x_cur = x_nxt;
    }
    sum += dot_tile_u(w_cur, x_cur);
    __shared__ float partials[8][32];
    partials[wave_id][lane] = sum * coeff;
    lds_sync();
    if (wave_id == 0) {
        const float partial_val =
            ((partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]))
          + ((partials[4][lane] + partials[5][lane]) + (partials[6][lane] + partials[7][lane]));
        next_read.down_partials[size_t(k_split) * width + pair * 32 + lane] = partial_val;
    }
    if (!inkling_last_block_arrive(&next_read.done_tile[pair * 32], 4u)) return;
    if (wave_id == 0) {
        const int row = pair * 32 + lane;
        const float moe_val =
            (next_read.down_partials[0 * width + row] + next_read.down_partials[1 * width + row])
          + (next_read.down_partials[2 * width + row] + next_read.down_partials[3 * width + row]);
        const int pos = pos_ptr ? *pos_ptr : pos_immediate;
        float * prelude_dst = NextMode >= 0 ? next_read.prelude_copy : nullptr;
        apply_ffn_conv_residual(moe_val, row, ffn_conv, ffn_history, residual_in,
            residual_out, undo_ffn_conv, pos, prelude_dst);
    }
    if constexpr (NextMode >= 0) {
        if (inkling_last_block_arrive(next_read.done_counter, width / 32)) {
            expert_next_depth_read_body<NextMode == 1, 256>(next_read);
        }
    }
}

__global__ void router_groups(const float * logits, const float * bias, int tokens,
        ExpertGroup * groups, float * coefficients) {
    __shared__ float probabilities[4][expert_count];
    __shared__ int chosen[4][routes];
    __shared__ int group_for_expert[expert_count];
    const int expert = threadIdx.x;
    group_for_expert[expert] = -1;
    for (int token = 0; token < tokens; ++token) {
        probabilities[token][expert] = 1.0f / (1.0f + expf(-logits[token * expert_count + expert]));
    }
    __syncthreads();
    if (expert < tokens) {
        const int token = expert;
        float total = 0;
        for (int rank = 0; rank < routes; ++rank) {
            float best = -INFINITY;
            int best_id = 0;
            for (int candidate = 0; candidate < expert_count; ++candidate) {
                const float score = probabilities[token][candidate] + bias[candidate];
                if (score > best) {
                    best = score;
                    best_id = candidate;
                }
            }
            chosen[token][rank] = best_id;
            const float probability = probabilities[token][best_id];
            probabilities[token][best_id] = -INFINITY;
            coefficients[token * routes + rank] = probability;
            total += probability;
        }
        total += 1e-20f;
        for (int rank = 0; rank < routes; ++rank) {
            const int job = token * routes + rank;
            coefficients[job] = (coefficients[job] / total) * 8.0f;
        }
    }
    __syncthreads();
    if (expert == 0) {
        int size = 0;
        for (int token = 0; token < tokens; ++token) {
            for (int rank = 0; rank < routes; ++rank) {
                const int id = chosen[token][rank];
                int index = group_for_expert[id];
                if (index < 0) {
                    index = size++;
                    group_for_expert[id] = index;
                    groups[index] = ExpertGroup{id, 0, {}};
                }
                auto & group = groups[index];
                group.jobs[group.count++] = token * routes + rank;
            }
        }
        for (int index = size; index < tokens * routes; ++index) {
            groups[index] = ExpertGroup{-1, 0, {}};
        }
    }
}

__global__ __launch_bounds__(128) void router_wide(
        const float * logits, const float * bias, int tokens, int * ids, float * coefficients) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 4 + wave_id;
    if (token >= tokens) return;

    float p[4], sc[4];
    const float * tok_logits = logits + size_t(token) * expert_count;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e = lane + k * 32;
        const float v = 1.0f / (1.0f + expf(-tok_logits[e]));
        p[k] = v;
        sc[k] = v + bias[e];
    }

    float sel_p[routes];
    float total = 0.0f;
    for (int rank = 0; rank < routes; ++rank) {
        float best_sc = sc[0];
        int best_id = lane;
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            const int e = lane + k * 32;
            if (sc[k] > best_sc || (sc[k] == best_sc && e < best_id)) {
                best_sc = sc[k];
                best_id = e;
            }
        }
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
        const float win_p = __shfl(p[win_k], win_lane, 32);
        if (lane == win_lane) sc[win_k] = -INFINITY;
        if (lane == 0) {
            ids[size_t(token) * routes + rank] = best_id;
            sel_p[rank] = win_p;
            total += win_p;
        }
    }
    if (lane == 0) {
        total += 1e-20f;
        #pragma unroll
        for (int rank = 0; rank < routes; ++rank) {
            coefficients[size_t(token) * routes + rank] = (sel_p[rank] / total) * 8.0f;
        }
    }
}

__global__ __launch_bounds__(128) void router_wide_scatter(
        const float * logits, const float * bias, int tokens,
        int * ids, float * coefficients, int * jobs, int * sizes) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.x * 4 + wave_id;
    if (token >= tokens) return;

    float p[4], sc[4];
    const float * tok_logits = logits + size_t(token) * expert_count;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e = lane + k * 32;
        const float v = 1.0f / (1.0f + expf(-tok_logits[e]));
        p[k] = v;
        sc[k] = v + bias[e];
    }

    float sel_p[routes];
    float total = 0.0f;
    for (int rank = 0; rank < routes; ++rank) {
        float best_sc = sc[0];
        int best_id = lane;
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            const int e = lane + k * 32;
            if (sc[k] > best_sc || (sc[k] == best_sc && e < best_id)) {
                best_sc = sc[k];
                best_id = e;
            }
        }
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
        const float win_p = __shfl(p[win_k], win_lane, 32);
        if (lane == win_lane) sc[win_k] = -INFINITY;
        if (lane == 0) {
            ids[size_t(token) * routes + rank] = best_id;
            sel_p[rank] = win_p;
            total += win_p;
            const int pos = atomicAdd(&sizes[best_id], 1);
            jobs[size_t(best_id) * tokens + pos] = token * routes + rank;
        }
    }
    if (lane == 0) {
        total += 1e-20f;
        #pragma unroll
        for (int rank = 0; rank < routes; ++rank) {
            coefficients[size_t(token) * routes + rank] = (sel_p[rank] / total) * 8.0f;
        }
    }
}

__global__ __launch_bounds__(256) void pack_expert_jobs(const int * routes_by_job, int tokens, int * jobs, int * sizes) {
    const int expert = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ int wave_counts[8];
    __shared__ int wave_offsets[8];
    int running_size = 0;

    for (int base = 0; base < tokens; base += 256) {
        const int t = base + threadIdx.x;
        int job = -1;
        if (t < tokens) {
            const auto * rp = reinterpret_cast<const int4 *>(routes_by_job + size_t(t) * routes);
            const int4 r0 = rp[0];
            const int4 r1 = rp[1];
            const int job_base = t * routes;
            if (r0.x == expert) job = job_base + 0;
            else if (r0.y == expert) job = job_base + 1;
            else if (r0.z == expert) job = job_base + 2;
            else if (r0.w == expert) job = job_base + 3;
            else if (r1.x == expert) job = job_base + 4;
            else if (r1.y == expert) job = job_base + 5;
            else if (r1.z == expert) job = job_base + 6;
            else if (r1.w == expert) job = job_base + 7;
        }
        const uint64_t mask = __ballot(job >= 0);
        const int wave_total = __popcll(mask);
        const int in_wave = __popcll(mask & ((1ULL << lane) - 1ULL));
        if (lane == 0) wave_counts[wave_id] = wave_total;
        lds_sync();
        if (threadIdx.x == 0) {
            int acc = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                wave_offsets[w] = acc;
                acc += wave_counts[w];
            }
            wave_counts[0] = acc;
        }
        lds_sync();
        if (job >= 0) {
            jobs[size_t(expert) * tokens + running_size + wave_offsets[wave_id] + in_wave] = job;
        }
        running_size += wave_counts[0];
        lds_sync();
    }
    if (threadIdx.x == 0) {
        sizes[expert] = running_size;
    }
}

__global__ __launch_bounds__(128) void zero_expert_sizes(int * sizes) {
    sizes[threadIdx.x] = 0;
}

__global__ __launch_bounds__(256) void scatter_expert_jobs(
        const int * __restrict__ routes_by_job, int tokens,
        int * __restrict__ jobs, int * __restrict__ sizes) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j < tokens * routes) {
        const int expert = routes_by_job[j];
        const int pos = atomicAdd(&sizes[expert], 1);
        jobs[size_t(expert) * tokens + pos] = j;
    }
}

// Compact the lists into groups of four for the exact, coalesced SIMD path.
// The first unused entry in every possible output slot is marked inactive.
__global__ void make_simd_groups(int tokens, const int * jobs, const int * sizes,
        ExpertGroup * groups, int capacity) {
    const int expert = threadIdx.x;
    __shared__ int prefix[128];
    const int count = sizes[expert];
    prefix[expert] = (count + 3) / 4;
    __syncthreads();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int previous = expert >= offset ? prefix[expert - offset] : 0;
        __syncthreads();
        prefix[expert] += previous;
        __syncthreads();
    }
    int slot = expert ? prefix[expert - 1] : 0;
    for (int start = 0; start < count; start += 4) {
        ExpertGroup group{expert, min(count - start, 4), {}};
        for (int i = 0; i < group.count; ++i) group.jobs[i] = jobs[size_t(expert) * tokens + start + i];
        groups[slot++] = group;
    }
    for (int i = prefix[127] + expert; i < capacity; i += 128) groups[i] = {-1, 0, {}};
}

__global__ __launch_bounds__(128) void build_expert_work(int tokens, const int * jobs, const int * sizes,
        ExpertGroup * simd_groups, int simd_cap, ExpertTile * wmma_tiles, int wmma_cap,
        int min_wmma_jobs, int tile_n) {
    const int expert = threadIdx.x;
    __shared__ int simd_prefix[128];
    __shared__ int wmma_prefix[128];
    const int count = sizes[expert];
    const int is_simd = (count >= 1 && count < min_wmma_jobs) ? 1 : 0;
    const int n_wmma = (count >= min_wmma_jobs) ? (count + tile_n - 1) / tile_n : 0;
    simd_prefix[expert] = is_simd;
    wmma_prefix[expert] = n_wmma;
    __syncthreads();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev_s = expert >= offset ? simd_prefix[expert - offset] : 0;
        const int prev_w = expert >= offset ? wmma_prefix[expert - offset] : 0;
        __syncthreads();
        simd_prefix[expert] += prev_s;
        wmma_prefix[expert] += prev_w;
        __syncthreads();
    }
    if (is_simd) {
        const int slot = expert ? simd_prefix[expert - 1] : 0;
        ExpertGroup group{expert, count, {}};
        for (int i = 0; i < count; ++i) group.jobs[i] = jobs[size_t(expert) * tokens + i];
        simd_groups[slot] = group;
    }
    if (n_wmma > 0) {
        int slot = expert ? wmma_prefix[expert - 1] : 0;
        for (int k = 0; k < n_wmma; ++k) {
            const int first_job = k * tile_n;
            wmma_tiles[slot++] = ExpertTile{expert, first_job, min(count - first_job, tile_n)};
        }
    }
    for (int i = simd_prefix[127] + expert; i < simd_cap; i += 128) {
        simd_groups[i] = ExpertGroup{-1, 0, {}};
    }
    for (int i = wmma_prefix[127] + expert; i < wmma_cap; i += 128) {
        wmma_tiles[i] = ExpertTile{-1, 0, 0};
    }
}

__global__ __launch_bounds__(128) void build_expert_work_dual(int tokens, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles128, int cap128, ExpertTile * tiles64, int cap64) {
    const int expert = threadIdx.x;
    __shared__ int p128[128];
    __shared__ int p64[128];
    const int count = sizes[expert];
    const int n128 = (count >= 65) ? ((count + 63) / 128) : 0;
    const int rem = count - n128 * 128;
    const int n64 = rem > 0 ? 1 : 0;
    p128[expert] = n128;
    p64[expert] = n64;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev128 = expert >= offset ? p128[expert - offset] : 0;
        const int prev64 = expert >= offset ? p64[expert - offset] : 0;
        lds_sync();
        p128[expert] += prev128;
        p64[expert] += prev64;
        lds_sync();
    }
    if (n128 > 0) {
        int slot = expert ? p128[expert - 1] : 0;
        for (int k = 0; k < n128; ++k) {
            const int first_job = k * 128;
            tiles128[slot++] = ExpertTile{expert, first_job, min(count - first_job, 128)};
        }
    }
    if (n64 > 0) {
        const int slot = expert ? p64[expert - 1] : 0;
        tiles64[slot] = ExpertTile{expert, n128 * 128, rem};
    }
    for (int i = p128[127] + expert; i < cap128; i += 128) {
        tiles128[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p64[127] + expert; i < cap64; i += 128) {
        tiles64[i] = ExpertTile{-1, 0, 0};
    }
}

__global__ __launch_bounds__(128) void build_expert_work_tri(int tokens, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles128, int cap128, ExpertTile * tiles64, int cap64,
        ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p128[128];
    __shared__ int p64[128];
    __shared__ int p32[128];
    const int count = sizes[expert];
    const int n128 = (count >= 65) ? ((count + 63) / 128) : 0;
    const int rem = count - n128 * 128;
    const int n64 = (rem > 32) ? 1 : 0;
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    p128[expert] = n128;
    p64[expert] = n64;
    p32[expert] = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev128 = expert >= offset ? p128[expert - offset] : 0;
        const int prev64 = expert >= offset ? p64[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p128[expert] += prev128;
        p64[expert] += prev64;
        p32[expert] += prev32;
        lds_sync();
    }
    if (n128 > 0) {
        int slot = expert ? p128[expert - 1] : 0;
        for (int k = 0; k < n128; ++k) {
            const int first_job = k * 128;
            tiles128[slot++] = ExpertTile{expert, first_job, min(count - first_job, 128)};
        }
    }
    if (n64 > 0) {
        const int slot = expert ? p64[expert - 1] : 0;
        tiles64[slot] = ExpertTile{expert, n128 * 128, rem};
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        tiles32[slot] = ExpertTile{expert, n128 * 128, rem};
    }
    for (int i = p128[127] + expert; i < cap128; i += 128) {
        tiles128[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p64[127] + expert; i < cap64; i += 128) {
        tiles64[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
}

__global__ __launch_bounds__(128) void build_expert_work_duo16(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles128, int cap128,
        ExpertTile * tiles32, int cap32, ExpertTile * tiles16, int cap16) {
    const int expert = threadIdx.x;
    __shared__ int p128[128];
    __shared__ int p32[128];
    __shared__ int p16[128];
    const int count = sizes[expert];
    const int n128_full = count / 128;
    const int rem = count - n128_full * 128;
    const int n128 = n128_full + ((rem > 32) ? 1 : 0);
    const int n32 = (rem > 16 && rem <= 32) ? 1 : 0;
    const int n16 = (rem > 0 && rem <= 16) ? 1 : 0;
    p128[expert] = n128;
    p32[expert] = n32;
    p16[expert] = n16;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev128 = expert >= offset ? p128[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        const int prev16 = expert >= offset ? p16[expert - offset] : 0;
        lds_sync();
        p128[expert] += prev128;
        p32[expert] += prev32;
        p16[expert] += prev16;
        lds_sync();
    }
    const int total128 = p128[127];
    if (n128 > 0) {
        int slot = expert ? p128[expert - 1] : 0;
        for (int k = 0; k < n128; ++k) {
            const int first_job = k * 128;
            tiles128[slot++] = ExpertTile{expert, first_job, min(count - first_job, 128)};
        }
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        tiles32[slot] = ExpertTile{expert, n128_full * 128, rem};
    }
    if (n16 > 0) {
        const int slot = expert ? p16[expert - 1] : 0;
        tiles16[slot] = ExpertTile{expert, n128_full * 128, rem};
    }
    for (int i = total128 + expert; i < cap128; i += 128) {
        tiles128[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p16[127] + expert; i < cap16; i += 128) {
        tiles16[i] = ExpertTile{-1, 0, 0};
    }
}

__global__ __launch_bounds__(128) void build_expert_work_dyn192(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles192, int cap192, ExpertTile * tiles32, int cap32,
        uint32_t * dyn_meta) {
    const int expert = threadIdx.x;
    __shared__ int p_full[128];
    __shared__ int p_big[128];
    __shared__ int p_med[128];
    __shared__ int p_sml[128];
    __shared__ int p_32[128];
    __shared__ int p_sz[128];
    const int count = sizes[expert];
    const int n_full = count / 192;
    const int rem = count - n_full * 192;
    const int n_big = (rem > 128) ? 1 : 0;
    const int n_med = (rem > 64 && rem <= 128) ? 1 : 0;
    const int n_sml = (rem > 32 && rem <= 64) ? 1 : 0;
    const int n_32  = (rem > 0 && rem <= 32) ? 1 : 0;
    p_full[expert] = n_full;
    p_big[expert]  = n_big;
    p_med[expert]  = n_med;
    p_sml[expert]  = n_sml;
    p_32[expert]   = n_32;
    p_sz[expert]   = count;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int a = expert >= offset ? p_full[expert - offset] : 0;
        const int b = expert >= offset ? p_big[expert - offset] : 0;
        const int c = expert >= offset ? p_med[expert - offset] : 0;
        const int d = expert >= offset ? p_sml[expert - offset] : 0;
        const int e = expert >= offset ? p_32[expert - offset] : 0;
        const int f = expert >= offset ? p_sz[expert - offset] : 0;
        lds_sync();
        p_full[expert] += a;
        p_big[expert]  += b;
        p_med[expert]  += c;
        p_sml[expert]  += d;
        p_32[expert]   += e;
        p_sz[expert]   += f;
        lds_sync();
    }
    dyn_meta[4 + expert] = uint32_t(expert ? p_sz[expert - 1] : 0);
    const int off_big = p_full[127];
    const int off_med = off_big + p_big[127];
    const int off_sml = off_med + p_med[127];
    const int total192 = off_sml + p_sml[127];
    const int total32 = p_32[127];
    if (n_full > 0) {
        int slot = expert ? p_full[expert - 1] : 0;
        for (int k = 0; k < n_full; ++k) {
            tiles192[slot++] = ExpertTile{expert, k * 192, 192};
        }
    }
    if (n_big > 0) {
        const int slot = off_big + (expert ? p_big[expert - 1] : 0);
        tiles192[slot] = ExpertTile{expert, n_full * 192, rem};
    }
    if (n_med > 0) {
        const int slot = off_med + (expert ? p_med[expert - 1] : 0);
        tiles192[slot] = ExpertTile{expert, n_full * 192, rem};
    }
    if (n_sml > 0) {
        const int slot = off_sml + (expert ? p_sml[expert - 1] : 0);
        tiles192[slot] = ExpertTile{expert, n_full * 192, rem};
    }
    if (n_32 > 0) {
        const int slot = expert ? p_32[expert - 1] : 0;
        tiles32[slot] = ExpertTile{expert, n_full * 192, rem};
    }
    for (int i = total192 + expert; i < cap192; i += 128) {
        tiles192[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = total32 + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
    if (expert == 0) {
        dyn_meta[0] = uint32_t(min(total192, cap192));
        dyn_meta[1] = uint32_t(min(total32, cap32));
        dyn_meta[2] = 0u;
        dyn_meta[3] = 0u;
    }
}

__global__ __launch_bounds__(128) void build_expert_work_lpt256(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles256, int cap256, ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p_full[128];
    __shared__ int p_b3[128];
    __shared__ int p_b2[128];
    __shared__ int p_b1[128];
    __shared__ int p_b0[128];
    __shared__ int p_32[128];
    const int count = sizes[expert];
    const int n_full = count / 256;
    const int rem = count - n_full * 256;
    const int n_b3 = (rem > 192) ? 1 : 0;
    const int n_b2 = (rem > 128 && rem <= 192) ? 1 : 0;
    const int n_b1 = (rem > 64 && rem <= 128) ? 1 : 0;
    const int n_b0 = (rem > 32 && rem <= 64) ? 1 : 0;
    const int n_32 = (rem > 0 && rem <= 32) ? 1 : 0;
    p_full[expert] = n_full;
    p_b3[expert]   = n_b3;
    p_b2[expert]   = n_b2;
    p_b1[expert]   = n_b1;
    p_b0[expert]   = n_b0;
    p_32[expert]   = n_32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int a = expert >= offset ? p_full[expert - offset] : 0;
        const int b = expert >= offset ? p_b3[expert - offset] : 0;
        const int c = expert >= offset ? p_b2[expert - offset] : 0;
        const int d = expert >= offset ? p_b1[expert - offset] : 0;
        const int e = expert >= offset ? p_b0[expert - offset] : 0;
        const int f = expert >= offset ? p_32[expert - offset] : 0;
        lds_sync();
        p_full[expert] += a;
        p_b3[expert]   += b;
        p_b2[expert]   += c;
        p_b1[expert]   += d;
        p_b0[expert]   += e;
        p_32[expert]   += f;
        lds_sync();
    }
    const int off_b3 = p_full[127];
    const int off_b2 = off_b3 + p_b3[127];
    const int off_b1 = off_b2 + p_b2[127];
    const int off_b0 = off_b1 + p_b1[127];
    const int total256 = off_b0 + p_b0[127];
    const int total32 = p_32[127];
    if (n_full > 0) {
        int slot = expert ? p_full[expert - 1] : 0;
        for (int k = 0; k < n_full; ++k) {
            tiles256[slot++] = ExpertTile{expert, k * 256, 256};
        }
    }
    if (n_b3 > 0) tiles256[off_b3 + (expert ? p_b3[expert - 1] : 0)] = ExpertTile{expert, n_full * 256, rem};
    if (n_b2 > 0) tiles256[off_b2 + (expert ? p_b2[expert - 1] : 0)] = ExpertTile{expert, n_full * 256, rem};
    if (n_b1 > 0) tiles256[off_b1 + (expert ? p_b1[expert - 1] : 0)] = ExpertTile{expert, n_full * 256, rem};
    if (n_b0 > 0) tiles256[off_b0 + (expert ? p_b0[expert - 1] : 0)] = ExpertTile{expert, n_full * 256, rem};
    if (n_32 > 0) tiles32[expert ? p_32[expert - 1] : 0] = ExpertTile{expert, n_full * 256, rem};
    for (int i = total256 + expert; i < cap256; i += 128) tiles256[i] = ExpertTile{-1, 0, 0};
    for (int i = total32 + expert; i < cap32; i += 128) tiles32[i] = ExpertTile{-1, 0, 0};
}

__global__ __launch_bounds__(128) void build_expert_work_quad256(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles256, int cap256, ExpertTile * tiles192, int cap192,
        ExpertTile * tiles128, int cap128, ExpertTile * tiles64, int cap64,
        ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p256[128], p192[128], p128[128], p64[128], p32[128];
    const int count = sizes[expert];
    const int n_full = count / 256;
    const int r0 = count - n_full * 256;
    const int n256 = n_full + ((r0 > 192) ? 1 : 0);
    const int rem = (r0 > 192) ? 0 : r0;
    const int n192 = (rem > 128) ? 1 : 0;
    const int n128 = (rem > 64 && rem <= 128) ? 1 : 0;
    const int n64  = (rem > 32 && rem <= 64) ? 1 : 0;
    const int n32  = (rem > 0 && rem <= 32) ? 1 : 0;
    p256[expert] = n256;
    p192[expert] = n192;
    p128[expert] = n128;
    p64[expert]  = n64;
    p32[expert]  = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int a = expert >= offset ? p256[expert - offset] : 0;
        const int b = expert >= offset ? p192[expert - offset] : 0;
        const int c = expert >= offset ? p128[expert - offset] : 0;
        const int d = expert >= offset ? p64[expert - offset] : 0;
        const int e = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p256[expert] += a;
        p192[expert] += b;
        p128[expert] += c;
        p64[expert]  += d;
        p32[expert]  += e;
        lds_sync();
    }
    const int total256 = p256[127];
    const int total192 = p192[127];
    const int total128 = p128[127];
    const int total64  = p64[127];
    const int total32  = p32[127];
    if (n256 > 0) {
        int slot = expert ? p256[expert - 1] : 0;
        for (int k = 0; k < n_full; ++k) {
            tiles256[slot++] = ExpertTile{expert, k * 256, 256};
        }
        if (r0 > 192) {
            tiles256[slot++] = ExpertTile{expert, n_full * 256, r0};
        }
    }
    const int tail_first = n_full * 256;
    if (n192 > 0) tiles192[expert ? p192[expert - 1] : 0] = ExpertTile{expert, tail_first, rem};
    if (n128 > 0) tiles128[expert ? p128[expert - 1] : 0] = ExpertTile{expert, tail_first, rem};
    if (n64  > 0) tiles64[expert ? p64[expert - 1] : 0]   = ExpertTile{expert, tail_first, rem};
    if (n32  > 0) tiles32[expert ? p32[expert - 1] : 0]   = ExpertTile{expert, tail_first, rem};
    for (int i = total256 + expert; i < cap256; i += 128) tiles256[i] = ExpertTile{-1, 0, 0};
    for (int i = total192 + expert; i < cap192; i += 128) tiles192[i] = ExpertTile{-1, 0, 0};
    for (int i = total128 + expert; i < cap128; i += 128) tiles128[i] = ExpertTile{-1, 0, 0};
    for (int i = total64  + expert; i < cap64;  i += 128) tiles64[i]  = ExpertTile{-1, 0, 0};
    for (int i = total32  + expert; i < cap32;  i += 128) tiles32[i]  = ExpertTile{-1, 0, 0};
}

__global__ __launch_bounds__(128) void build_expert_work_duo192(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles192, int cap192, ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p192[128];
    __shared__ int p32[128];
    const int count = sizes[expert];
    const int n192_full = count / 192;
    const int rem = count - n192_full * 192;
    const int n192 = n192_full + ((rem > 32) ? 1 : 0);
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    p192[expert] = n192;
    p32[expert] = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev192 = expert >= offset ? p192[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p192[expert] += prev192;
        p32[expert] += prev32;
        lds_sync();
    }
    const int total192 = p192[127];
    if (n192 > 0) {
        int slot = expert ? p192[expert - 1] : 0;
        for (int k = 0; k < n192; ++k) {
            const int first_job = k * 192;
            tiles192[slot++] = ExpertTile{expert, first_job, min(count - first_job, 192)};
        }
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        tiles32[slot] = ExpertTile{expert, n192_full * 192, rem};
    }
    for (int i = total192 + expert; i < cap192; i += 128) {
        tiles192[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
}

__global__ __launch_bounds__(128) void build_expert_work_duo(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles128, int cap128, ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p128[128];
    __shared__ int p32[128];
    const int count = sizes[expert];
    const int n128_full = count / 128;
    const int rem = count - n128_full * 128;
    const int n128 = n128_full + ((rem > 32) ? 1 : 0);
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    p128[expert] = n128;
    p32[expert] = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev128 = expert >= offset ? p128[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p128[expert] += prev128;
        p32[expert] += prev32;
        lds_sync();
    }
    const int total128 = p128[127];
    if (n128 > 0) {
        int slot = expert ? p128[expert - 1] : 0;
        for (int k = 0; k < n128; ++k) {
            const int first_job = k * 128;
            tiles128[slot++] = ExpertTile{expert, first_job, min(count - first_job, 128)};
        }
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        tiles32[slot] = ExpertTile{expert, n128_full * 128, rem};
    }
    for (int i = total128 + expert; i < cap128; i += 128) {
        tiles128[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
}


__global__ __launch_bounds__(128) void build_expert_work_tri_192(int tokens, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles192, int cap192, ExpertTile * tiles128, int cap128,
        ExpertTile * tiles64, int cap64, ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p192[128];
    __shared__ int p128[128];
    __shared__ int p64[128];
    __shared__ int p32[128];
    const int count = sizes[expert];
    const int n192 = (count >= 129) ? ((count + 63) / 192) : 0;
    const int rem = count - n192 * 192;
    const int n128 = (rem > 64) ? 1 : 0;
    const int n64 = (rem > 32 && rem <= 64) ? 1 : 0;
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    p192[expert] = n192;
    p128[expert] = n128;
    p64[expert] = n64;
    p32[expert] = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev192 = expert >= offset ? p192[expert - offset] : 0;
        const int prev128 = expert >= offset ? p128[expert - offset] : 0;
        const int prev64 = expert >= offset ? p64[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p192[expert] += prev192;
        p128[expert] += prev128;
        p64[expert] += prev64;
        p32[expert] += prev32;
        lds_sync();
    }
    if (n192 > 0) {
        int slot = expert ? p192[expert - 1] : 0;
        for (int k = 0; k < n192; ++k) {
            const int first_job = k * 192;
            tiles192[slot++] = ExpertTile{expert, first_job, min(count - first_job, 192)};
        }
    }
    if (n128 > 0) {
        const int slot = expert ? p128[expert - 1] : 0;
        tiles128[slot] = ExpertTile{expert, n192 * 192, rem};
    }
    if (n64 > 0) {
        const int slot = expert ? p64[expert - 1] : 0;
        tiles64[slot] = ExpertTile{expert, n192 * 192, rem};
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        tiles32[slot] = ExpertTile{expert, n192 * 192, rem};
    }
    for (int i = p192[127] + expert; i < cap192; i += 128) {
        tiles192[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p128[127] + expert; i < cap128; i += 128) {
        tiles128[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p64[127] + expert; i < cap64; i += 128) {
        tiles64[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
}


__global__ __launch_bounds__(128) void build_expert_work_quad(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles128, int cap128, ExpertTile * tiles96, int cap96,
        ExpertTile * tiles64, int cap64, ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p128[128];
    __shared__ int p96[128];
    __shared__ int p64[128];
    __shared__ int p32[128];
    const int count = sizes[expert];
    const int n128_full = count / 128;
    const int rem = count - n128_full * 128;
    const int n128 = n128_full + ((rem > 96) ? 1 : 0);
    const int n96 = (rem > 64 && rem <= 96) ? 1 : 0;
    const int n64 = (rem > 32 && rem <= 64) ? 1 : 0;
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    p128[expert] = n128;
    p96[expert] = n96;
    p64[expert] = n64;
    p32[expert] = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev128 = expert >= offset ? p128[expert - offset] : 0;
        const int prev96 = expert >= offset ? p96[expert - offset] : 0;
        const int prev64 = expert >= offset ? p64[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p128[expert] += prev128;
        p96[expert] += prev96;
        p64[expert] += prev64;
        p32[expert] += prev32;
        lds_sync();
    }
    const int total128 = p128[127];
    if (n128 > 0) {
        int slot = expert ? p128[expert - 1] : 0;
        for (int k = 0; k < n128; ++k) {
            const int first_job = k * 128;
            if (slot < cap128) tiles128[slot] = ExpertTile{expert, first_job, min(count - first_job, 128)};
            ++slot;
        }
    }
    if (n96 > 0) {
        const int slot = expert ? p96[expert - 1] : 0;
        if (slot < cap96) tiles96[slot] = ExpertTile{expert, n128_full * 128, rem};
    }
    if (n64 > 0) {
        const int slot = expert ? p64[expert - 1] : 0;
        if (slot < cap64) tiles64[slot] = ExpertTile{expert, n128_full * 128, rem};
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        if (slot < cap32) tiles32[slot] = ExpertTile{expert, n128_full * 128, rem};
    }
    for (int i = total128 + expert; i < cap128; i += 128) {
        tiles128[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p96[127] + expert; i < cap96; i += 128) {
        tiles96[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p64[127] + expert; i < cap64; i += 128) {
        tiles64[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
}


__global__ __launch_bounds__(128) void build_expert_work_64_32(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles64, int cap64, ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p64[128];
    __shared__ int p32[128];
    const int count = sizes[expert];
    const int n64_full = count / 64;
    const int rem = count - n64_full * 64;
    const int n64 = n64_full + ((rem > 32) ? 1 : 0);
    const int n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    p64[expert] = n64;
    p32[expert] = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev64 = expert >= offset ? p64[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p64[expert] += prev64;
        p32[expert] += prev32;
        lds_sync();
    }
    if (n64 > 0) {
        int slot = expert ? p64[expert - 1] : 0;
        for (int k = 0; k < n64; ++k) {
            const int first_job = k * 64;
            if (slot < cap64) tiles64[slot] = ExpertTile{expert, first_job, min(count - first_job, 64)};
            ++slot;
        }
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        if (slot < cap32) tiles32[slot] = ExpertTile{expert, n64_full * 64, rem};
    }
    for (int i = p64[127] + expert; i < cap64; i += 128) {
        tiles64[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
}


__global__ __launch_bounds__(128) void build_expert_work_tri_split96(int /*tokens*/, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles128, int cap128, ExpertTile * tiles64, int cap64,
        ExpertTile * tiles32, int cap32) {
    const int expert = threadIdx.x;
    __shared__ int p128[128];
    __shared__ int p64[128];
    __shared__ int p32[128];
    const int count = sizes[expert];
    const int n128_full = count / 128;
    const int rem = count - n128_full * 128;
    const int n128 = n128_full + ((rem > 96) ? 1 : 0);
    const int n64 = (rem > 32 && rem <= 96) ? 1 : 0;
    const int n32 = ((rem > 0 && rem <= 32) || (rem > 64 && rem <= 96)) ? 1 : 0;
    p128[expert] = n128;
    p64[expert] = n64;
    p32[expert] = n32;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        const int prev128 = expert >= offset ? p128[expert - offset] : 0;
        const int prev64 = expert >= offset ? p64[expert - offset] : 0;
        const int prev32 = expert >= offset ? p32[expert - offset] : 0;
        lds_sync();
        p128[expert] += prev128;
        p64[expert] += prev64;
        p32[expert] += prev32;
        lds_sync();
    }
    if (n128 > 0) {
        int slot = expert ? p128[expert - 1] : 0;
        for (int k = 0; k < n128; ++k) {
            const int first_job = k * 128;
            if (slot < cap128) tiles128[slot] = ExpertTile{expert, first_job, min(count - first_job, 128)};
            ++slot;
        }
    }
    if (n64 > 0) {
        const int slot = expert ? p64[expert - 1] : 0;
        if (slot < cap64) tiles64[slot] = ExpertTile{expert, n128_full * 128, min(rem, 64)};
    }
    if (n32 > 0) {
        const int slot = expert ? p32[expert - 1] : 0;
        const int first_job = n128_full * 128 + ((rem > 64) ? 64 : 0);
        const int len = (rem > 64) ? (rem - 64) : rem;
        if (slot < cap32) tiles32[slot] = ExpertTile{expert, first_job, len};
    }
    for (int i = p128[127] + expert; i < cap128; i += 128) {
        tiles128[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p64[127] + expert; i < cap64; i += 128) {
        tiles64[i] = ExpertTile{-1, 0, 0};
    }
    for (int i = p32[127] + expert; i < cap32; i += 128) {
        tiles32[i] = ExpertTile{-1, 0, 0};
    }
}


__global__ __launch_bounds__(128) void build_expert_work_unified(int tokens, const int * /*jobs*/,
        const int * sizes, ExpertTile * tiles, int cap) {
    const int expert = threadIdx.x;
    __shared__ int p[4][128];
    const int count = sizes[expert];
    const int n_tiles = count > 0 ? (count + 127) / 128 : 0;
    const int b = (count > 128) ? 0 : (count > 64 ? 1 : (count > 32 ? 2 : (count > 0 ? 3 : 4)));
    #pragma unroll
    for (int k = 0; k < 4; ++k) p[k][expert] = (b == k) ? n_tiles : 0;
    lds_sync();
    for (int offset = 1; offset < 128; offset *= 2) {
        int prev[4]{};
        if (expert >= offset) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) prev[k] = p[k][expert - offset];
        }
        lds_sync();
        #pragma unroll
        for (int k = 0; k < 4; ++k) p[k][expert] += prev[k];
        lds_sync();
    }
    const int base0 = 0;
    const int base1 = p[0][127];
    const int base2 = base1 + p[1][127];
    const int base3 = base2 + p[2][127];
    const int total = base3 + p[3][127];
    if (n_tiles > 0) {
        const int base = (b == 0) ? base0 : ((b == 1) ? base1 : ((b == 2) ? base2 : base3));
        int slot = base + (expert ? p[b][expert - 1] : 0);
        for (int k = 0; k < n_tiles; ++k) {
            const int first_job = k * 128;
            if (slot < cap) tiles[slot] = ExpertTile{expert, first_job, min(count - first_job, 128)};
            ++slot;
        }
    }
    for (int i = total + expert; i < cap; i += 128) {
        tiles[i] = ExpertTile{-1, 0, 0};
    }
}

template<class TileQuant, bool gate, int N_TILE>
__global__ __launch_bounds__(128) void expert_wmma_repacked(
        const TileQuant * bank, const float * input, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, float * output) {
    constexpr int rows = gate ? intermediate : width;
    constexpr int cols = gate ? width : intermediate;
    constexpr int matrix_rows = gate ? 2 * intermediate : width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int NN = N_TILE / 16;
    constexpr int B_ITERS = N_TILE / 16;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    if (tile.expert < 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int m_tile = blockIdx.x * 4 + wave_id;

    const int g = threadIdx.x >> 3;
    const int c4 = threadIdx.x & 7;

    __shared__ int tile_jobs[N_TILE];
    __shared__ int tile_in_rows[N_TILE];
    alignas(16) __shared__ _Float16 Bs[2][N_TILE][40];

    if (threadIdx.x < N_TILE) {
        const int job = threadIdx.x < tile.count
            ? expert_jobs[size_t(tile.expert) * tokens + tile.first_job + threadIdx.x] : -1;
        tile_jobs[threadIdx.x] = job;
        tile_in_rows[threadIdx.x] = job >= 0 ? (gate ? job / routes : job) : -1;
    }
    __syncthreads();

    int b_in_row[B_ITERS];
    #pragma unroll
    for (int b = 0; b < B_ITERS; ++b) {
        b_in_row[b] = tile_in_rows[b * 16 + g];
    }

    auto load_b = [&](int kb, float4 (&xb)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int r = b_in_row[b];
            xb[b] = r >= 0
                ? *reinterpret_cast<const float4 *>(&input[size_t(r) * cols + kb * 32 + c4 * 4])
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

    const TileQuant * gate_tiles = bank + (size_t(tile.expert) * m_tiles_total + m_tile) * k_blocks;
    const TileQuant * up_tiles = gate ? (gate_tiles + up_tile_offset) : nullptr;
    using Raw = typename TileRawSelector<TileQuant>::type;

    {
        float4 xb0[B_ITERS];
        load_b(0, xb0);
        store_b(0, xb0);
    }
    Raw cur_g = load_tile_raw(gate_tiles[0], a_lane);
    __syncthreads();

    InklingAccumulator acc[NN]{};
    InklingAccumulator up[NN]{};

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const bool has_next = kb + 1 < k_blocks;

        float4 xb[B_ITERS];
        if (has_next) load_b(kb + 1, xb);

        Raw cur_u{};
        if constexpr (gate) {
            cur_u = load_tile_raw(up_tiles[kb], a_lane);
        } else if (has_next) {
            cur_u = load_tile_raw(gate_tiles[kb + 1], a_lane);
        }

        {
            InklingHalfFragment a0, a1;
            decode_tile_raw(cur_g, a0, a1);
            #pragma unroll
            for (int in = 0; in < NN; ++in) {
                const int c_base = in * 16;
                if (c_base < tile.count) {
                    const auto b0 = inkling_load_frag(&Bs[cur][c_base + a_lane][0]);
                    const auto b1 = inkling_load_frag(&Bs[cur][c_base + a_lane][16]);
                    acc[in] = inkling_wmma_mma(a0, b0, acc[in]);
                    acc[in] = inkling_wmma_mma(a1, b1, acc[in]);
                }
            }
        }

        if constexpr (gate) {
            Raw next_g{};
            if (has_next) next_g = load_tile_raw(gate_tiles[kb + 1], a_lane);
            InklingHalfFragment u0, u1;
            decode_tile_raw(cur_u, u0, u1);
            #pragma unroll
            for (int in = 0; in < NN; ++in) {
                const int c_base = in * 16;
                if (c_base < tile.count) {
                    const auto b0 = inkling_load_frag(&Bs[cur][c_base + a_lane][0]);
                    const auto b1 = inkling_load_frag(&Bs[cur][c_base + a_lane][16]);
                    up[in] = inkling_wmma_mma(u0, b0, up[in]);
                    up[in] = inkling_wmma_mma(u1, b1, up[in]);
                }
            }
            cur_g = next_g;
        } else {
            cur_g = cur_u;
        }

        if (has_next) {
            store_b(nxt, xb);
            __syncthreads();
        }
    }

    const int row_base = m_tile * 16;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = in * 16;
        if (c_base < tile.count) {
            const int tok = c_base + a_lane;
            if (tok < tile.count) {
                const int j = tile_jobs[tok];
                if (j >= 0) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = row_base + 2 * i + half_wave;
                        output[size_t(j) * rows + row] = gate ? situ(acc[in][i], up[in][i]) : acc[in][i];
                    }
                }
            }
        }
    }
}

template<int NN, bool FullTile>
__device__ __forceinline__ void wmma_f16_k32_step(
        const _Float16 (*As)[40], int count, int a_lane,
        InklingHalfFragment b0, InklingHalfFragment b1,
        InklingAccumulator (&acc)[NN]) {
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = in * 16;
        if constexpr (!FullTile) {
            if (c_base >= count) continue;
        }
        const auto a0 = inkling_load_frag(&As[c_base + a_lane][0]);
        const auto a1 = inkling_load_frag(&As[c_base + a_lane][16]);
        acc[in] = inkling_wmma_mma(a0, b0, acc[in]);
        acc[in] = inkling_wmma_mma(a1, b1, acc[in]);
    }
}

template<class TileQuant, int N_TILE>
__global__ __launch_bounds__(128, 8) void expert_wmma_repacked_f16_gate(
        const TileQuant * bank, const _Float16 * input_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * hidden_f16) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int NN = N_TILE / 16;
    constexpr int B_ITERS = N_TILE / 32;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    if (tile.expert < 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int m_tile = blockIdx.x * 4 + wave_id;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[N_TILE];
    __shared__ int tile_in_rows[N_TILE];
    alignas(16) __shared__ _Float16 As[2][N_TILE][40];

    if (threadIdx.x < N_TILE) {
        const int job = threadIdx.x < tile.count
            ? expert_jobs[size_t(tile.expert) * tokens + tile.first_job + threadIdx.x] : -1;
        tile_jobs[threadIdx.x] = job;
        tile_in_rows[threadIdx.x] = job >= 0 ? job / routes : -1;
    }
    __syncthreads();

    int in_row[B_ITERS];
    #pragma unroll
    for (int b = 0; b < B_ITERS; ++b) {
        in_row[b] = tile_in_rows[b * 32 + tok_g];
    }
    auto load_a = [&](int kb, uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int r = in_row[b];
            x[b] = r >= 0
                ? *reinterpret_cast<const uint4 *>(&input_f16[size_t(r) * cols + kb * 32 + c8 * 8])
                : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            *reinterpret_cast<uint4 *>(&As[buf][b * 32 + tok_g][c8 * 8]) = x[b];
        }
    };

    const TileQuant * gate_tiles = bank + (size_t(tile.expert) * m_tiles_total + m_tile) * k_blocks;
    const TileQuant * up_tiles = gate_tiles + up_tile_offset;
    using Raw = typename TileRawSelector<TileQuant>::type;

    {
        uint4 x0[B_ITERS];
        load_a(0, x0);
        store_a(0, x0);
    }
    Raw cur_g = load_tile_raw(gate_tiles[0], a_lane);
    __syncthreads();

    InklingAccumulator acc[NN]{};
    InklingAccumulator up[NN]{};

    auto run_k = [&](auto full_tag) {
        constexpr bool FullTile = decltype(full_tag)::value;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            const bool has_next = kb + 1 < k_blocks;

            uint4 x_nxt[B_ITERS]{};
            if (has_next) load_a(kb + 1, x_nxt);
            const Raw cur_u = load_tile_raw(up_tiles[kb], a_lane);
            {
                InklingHalfFragment bg0, bg1;
                decode_tile_raw(cur_g, bg0, bg1);
                wmma_f16_k32_step<NN, FullTile>(As[cur], tile.count, a_lane, bg0, bg1, acc);
            }
            Raw next_g{};
            if (has_next) next_g = load_tile_raw(gate_tiles[kb + 1], a_lane);
            {
                InklingHalfFragment bu0, bu1;
                decode_tile_raw(cur_u, bu0, bu1);
                wmma_f16_k32_step<NN, FullTile>(As[cur], tile.count, a_lane, bu0, bu1, up);
            }
            cur_g = next_g;

            if (has_next) {
                store_a(nxt, x_nxt);
                __syncthreads();
            }
        }
    };
    if (tile.count > (NN - 1) * 16) run_k(std::true_type{});
    else run_k(std::false_type{});

    const int row = m_tile * 16 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = in * 16;
        if (c_base < tile.count) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                if (tok < tile.count) {
                    const int j = tile_jobs[tok];
                    if (j >= 0) {
                        hidden_f16[size_t(j) * intermediate + row] =
                            static_cast<_Float16>(fast_situ(acc[in][i], up[in][i]));
                    }
                }
            }
        }
    }
}

template<class TileQuant, int N_TILE>
__global__ __launch_bounds__(128, 8) void expert_wmma_repacked_f16_down(
        const TileQuant * bank, const _Float16 * hidden_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * output_f16) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;
    constexpr int NN = N_TILE / 16;
    constexpr int B_ITERS = N_TILE / 32;

    const ExpertTile tile = tiles[blockIdx.y];
    if (tile.expert < 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int m_tile0 = blockIdx.x * 8 + wave_id * 2;
    const int m_tile1 = m_tile0 + 1;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[N_TILE];
    alignas(16) __shared__ _Float16 As[2][N_TILE][40];

    if (threadIdx.x < N_TILE) {
        tile_jobs[threadIdx.x] = threadIdx.x < tile.count
            ? expert_jobs[size_t(tile.expert) * tokens + tile.first_job + threadIdx.x] : -1;
    }
    __syncthreads();

    int b_job[B_ITERS];
    #pragma unroll
    for (int b = 0; b < B_ITERS; ++b) {
        b_job[b] = tile_jobs[b * 32 + tok_g];
    }
    auto load_a = [&](int kb, uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int j = b_job[b];
            x[b] = j >= 0
                ? *reinterpret_cast<const uint4 *>(&hidden_f16[size_t(j) * cols + kb * 32 + c8 * 8])
                : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            *reinterpret_cast<uint4 *>(&As[buf][b * 32 + tok_g][c8 * 8]) = x[b];
        }
    };

    const TileQuant * down_tiles0 = bank + (size_t(tile.expert) * m_tiles_total + m_tile0) * k_blocks;
    const TileQuant * down_tiles1 = down_tiles0 + k_blocks;
    using Raw = typename TileRawSelector<TileQuant>::type;

    {
        uint4 x0[B_ITERS];
        load_a(0, x0);
        store_a(0, x0);
    }
    Raw cur0 = load_tile_raw(down_tiles0[0], a_lane);
    __syncthreads();

    InklingAccumulator acc0[NN]{};
    InklingAccumulator acc1[NN]{};

    auto run_k = [&](auto full_tag) {
        constexpr bool FullTile = decltype(full_tag)::value;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            const bool has_next = kb + 1 < k_blocks;

            uint4 x_nxt[B_ITERS]{};
            if (has_next) load_a(kb + 1, x_nxt);
            const Raw cur1 = load_tile_raw(down_tiles1[kb], a_lane);
            {
                InklingHalfFragment b0, b1;
                decode_tile_raw(cur0, b0, b1);
                wmma_f16_k32_step<NN, FullTile>(As[cur], tile.count, a_lane, b0, b1, acc0);
            }
            Raw next0{};
            if (has_next) next0 = load_tile_raw(down_tiles0[kb + 1], a_lane);
            {
                InklingHalfFragment b0, b1;
                decode_tile_raw(cur1, b0, b1);
                wmma_f16_k32_step<NN, FullTile>(As[cur], tile.count, a_lane, b0, b1, acc1);
            }
            cur0 = next0;

            if (has_next) {
                store_a(nxt, x_nxt);
                __syncthreads();
            }
        }
    };
    if (tile.count > (NN - 1) * 16) run_k(std::true_type{});
    else run_k(std::false_type{});

    const int row0 = m_tile0 * 16 + a_lane;
    const int row1 = m_tile1 * 16 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = in * 16;
        if (c_base < tile.count) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                if (tok < tile.count) {
                    const int j = tile_jobs[tok];
                    if (j >= 0) {
                        output_f16[size_t(j) * rows + row0] = static_cast<_Float16>(acc0[in][i]);
                        output_f16[size_t(j) * rows + row1] = static_cast<_Float16>(acc1[in][i]);
                    }
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 8) void expert_wmma_repacked_f16_gate128(
        const TileQuant * bank, const _Float16 * input_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * hidden_f16) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int NN = 4;
    constexpr int B_ITERS = 2;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    if (tile.expert < 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int m_tile = blockIdx.x * 4 + wave_m;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[128];
    __shared__ int tile_in_rows[128];
    alignas(16) __shared__ _Float16 As[2][128][40];

    if (threadIdx.x < 128) {
        const int job = threadIdx.x < tile.count
            ? expert_jobs[size_t(tile.expert) * tokens + tile.first_job + threadIdx.x] : -1;
        tile_jobs[threadIdx.x] = job;
        tile_in_rows[threadIdx.x] = job >= 0 ? job / routes : -1;
    }
    __syncthreads();

    int in_row[B_ITERS];
    #pragma unroll
    for (int b = 0; b < B_ITERS; ++b) {
        in_row[b] = tile_in_rows[b * 64 + tok_g];
    }
    auto load_a = [&](int kb, uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int r = in_row[b];
            x[b] = r >= 0
                ? *reinterpret_cast<const uint4 *>(&input_f16[size_t(r) * cols + kb * 32 + c8 * 8])
                : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            *reinterpret_cast<uint4 *>(&As[buf][b * 64 + tok_g][c8 * 8]) = x[b];
        }
    };

    const TileQuant * gate_tiles = bank + (size_t(tile.expert) * m_tiles_total + m_tile) * k_blocks;
    const TileQuant * up_tiles = gate_tiles + up_tile_offset;
    using Raw = typename TileRawSelector<TileQuant>::type;

    {
        uint4 x0[B_ITERS];
        load_a(0, x0);
        store_a(0, x0);
    }
    Raw cur_g = load_tile_raw(gate_tiles[0], a_lane);
    __syncthreads();

    const int rem_count = tile.count - wave_n * 64;
    InklingAccumulator acc[NN]{};
    InklingAccumulator up[NN]{};

    auto run_k = [&](auto full_tag) {
        constexpr bool FullTile = decltype(full_tag)::value;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            const bool has_next = kb + 1 < k_blocks;
            const auto As_wave = As[cur] + wave_n * 64;

            uint4 x_nxt[B_ITERS]{};
            if (has_next) load_a(kb + 1, x_nxt);
            const Raw cur_u = load_tile_raw(up_tiles[kb], a_lane);
            {
                InklingHalfFragment bg0, bg1;
                decode_tile_raw(cur_g, bg0, bg1);
                wmma_f16_k32_step<NN, FullTile>(As_wave, rem_count, a_lane, bg0, bg1, acc);
            }
            Raw next_g{};
            if (has_next) next_g = load_tile_raw(gate_tiles[kb + 1], a_lane);
            {
                InklingHalfFragment bu0, bu1;
                decode_tile_raw(cur_u, bu0, bu1);
                wmma_f16_k32_step<NN, FullTile>(As_wave, rem_count, a_lane, bu0, bu1, up);
            }
            cur_g = next_g;

            if (has_next) {
                store_a(nxt, x_nxt);
                __syncthreads();
            }
        }
    };
    if (tile.count > 112) run_k(std::true_type{});
    else run_k(std::false_type{});

    const int row = m_tile * 16 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = in * 16;
        if (c_base < rem_count) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = wave_n * 64 + c_base + 2 * i + half_wave;
                if (tok < tile.count) {
                    const int j = tile_jobs[tok];
                    if (j >= 0) {
                        hidden_f16[size_t(j) * intermediate + row] =
                            static_cast<_Float16>(fast_situ(acc[in][i], up[in][i]));
                    }
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 8) void expert_wmma_repacked_f16_down128(
        const TileQuant * bank, const _Float16 * hidden_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * output_f16) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;
    constexpr int NN = 4;
    constexpr int B_ITERS = 2;

    const ExpertTile tile = tiles[blockIdx.y];
    if (tile.expert < 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int m_tile0 = blockIdx.x * 8 + wave_m * 2;
    const int m_tile1 = m_tile0 + 1;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[128];
    alignas(16) __shared__ _Float16 As[2][128][40];

    if (threadIdx.x < 128) {
        tile_jobs[threadIdx.x] = threadIdx.x < tile.count
            ? expert_jobs[size_t(tile.expert) * tokens + tile.first_job + threadIdx.x] : -1;
    }
    __syncthreads();

    int b_job[B_ITERS];
    #pragma unroll
    for (int b = 0; b < B_ITERS; ++b) {
        b_job[b] = tile_jobs[b * 64 + tok_g];
    }
    auto load_a = [&](int kb, uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            const int j = b_job[b];
            x[b] = j >= 0
                ? *reinterpret_cast<const uint4 *>(&hidden_f16[size_t(j) * cols + kb * 32 + c8 * 8])
                : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[B_ITERS]) {
        #pragma unroll
        for (int b = 0; b < B_ITERS; ++b) {
            *reinterpret_cast<uint4 *>(&As[buf][b * 64 + tok_g][c8 * 8]) = x[b];
        }
    };

    const TileQuant * down_tiles0 = bank + (size_t(tile.expert) * m_tiles_total + m_tile0) * k_blocks;
    const TileQuant * down_tiles1 = down_tiles0 + k_blocks;
    using Raw = typename TileRawSelector<TileQuant>::type;

    {
        uint4 x0[B_ITERS];
        load_a(0, x0);
        store_a(0, x0);
    }
    Raw cur0 = load_tile_raw(down_tiles0[0], a_lane);
    __syncthreads();

    const int rem_count = tile.count - wave_n * 64;
    InklingAccumulator acc0[NN]{};
    InklingAccumulator acc1[NN]{};

    auto run_k = [&](auto full_tag) {
        constexpr bool FullTile = decltype(full_tag)::value;
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            const bool has_next = kb + 1 < k_blocks;
            const auto As_wave = As[cur] + wave_n * 64;

            uint4 x_nxt[B_ITERS]{};
            if (has_next) load_a(kb + 1, x_nxt);
            const Raw cur1 = load_tile_raw(down_tiles1[kb], a_lane);
            {
                InklingHalfFragment b0, b1;
                decode_tile_raw(cur0, b0, b1);
                wmma_f16_k32_step<NN, FullTile>(As_wave, rem_count, a_lane, b0, b1, acc0);
            }
            Raw next0{};
            if (has_next) next0 = load_tile_raw(down_tiles0[kb + 1], a_lane);
            {
                InklingHalfFragment b0, b1;
                decode_tile_raw(cur1, b0, b1);
                wmma_f16_k32_step<NN, FullTile>(As_wave, rem_count, a_lane, b0, b1, acc1);
            }
            cur0 = next0;

            if (has_next) {
                store_a(nxt, x_nxt);
                __syncthreads();
            }
        }
    };
    if (tile.count > 112) run_k(std::true_type{});
    else run_k(std::false_type{});

    const int row0 = m_tile0 * 16 + a_lane;
    const int row1 = m_tile1 * 16 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = in * 16;
        if (c_base < rem_count) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = wave_n * 64 + c_base + 2 * i + half_wave;
                if (tok < tile.count) {
                    const int j = tile_jobs[tok];
                    if (j >= 0) {
                        output_f16[size_t(j) * rows + row0] = static_cast<_Float16>(acc0[in][i]);
                        output_f16[size_t(j) * rows + row1] = static_cast<_Float16>(acc1[in][i]);
                    }
                }
            }
        }
    }
}

template<class TileQuant, int N_TILE, bool ContigHidden = false>
__global__ __launch_bounds__(256, N_TILE == 192 ? 4 : 8) void expert_wmma_repacked_f16_gate_coop(
        const TileQuant * bank, const _Float16 * input_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * hidden_f16,
        const float * exp_scale = nullptr, const uint32_t * exp_off = nullptr) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int BM = 2;
    constexpr int NN = N_TILE / 64;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    constexpr int DB = (N_TILE <= 128) ? 2 : 1;
    alignas(16) __shared__ _Float16 Bs[DB][128][32];
    alignas(16) __shared__ _Float16 As[DB][N_TILE][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0][0]);
    if (threadIdx.x < N_TILE) {
        const int job = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        s_idx[threadIdx.x] = (job >= 0) ? (job / routes) : -1;
    }
    lds_sync();

    const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
    const int raw_r1 = (NN > 1 && 64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
    const int raw_r2 = (NN > 2 && 128 + tok_g < tile_count) ? s_idx[128 + tok_g] : -1;
    const int safe_r0 = (raw_r0 >= 0) ? raw_r0 : 0;
    const int safe_r1 = (raw_r1 >= 0) ? raw_r1 : 0;
    const int safe_r2 = (raw_r2 >= 0) ? raw_r2 : 0;
    const _Float16 * const a_ptr0 = input_f16 + size_t(safe_r0) * cols + c8 * 8;
    const _Float16 * const a_ptr1 = input_f16 + size_t(safe_r1) * cols + c8 * 8;
    const _Float16 * const a_ptr2 = input_f16 + size_t(safe_r2) * cols + c8 * 8;
    const bool valid_r0 = (raw_r0 >= 0);
    const bool valid_r1 = (raw_r1 >= 0);
    const bool valid_r2 = (raw_r2 >= 0);
    const bool has_half1 = (NN > 1) && (tile_count > 64);
    const bool has_half2 = (NN > 2) && (tile_count > 128);
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1, uint4 & x2) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if constexpr (NN > 1) {
            if (has_half1) {
                x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
            }
        }
        if constexpr (NN > 2) {
            if (has_half2) {
                x2 = valid_r2 ? *reinterpret_cast<const uint4 *>(a_ptr2 + k_off) : uint4{0u, 0u, 0u, 0u};
            }
        }
    };
    auto store_a = [&](int buf, const uint4 & x0, const uint4 & x1, const uint4 & x2) {
        *reinterpret_cast<uint4 *>(&As[buf][tok_g][a_col0]) = x0;
        if constexpr (NN > 1) {
            if (has_half1) *reinterpret_cast<uint4 *>(&As[buf][64 + tok_g][a_col0]) = x1;
        }
        if constexpr (NN > 2) {
            if (has_half2) *reinterpret_cast<uint4 *>(&As[buf][128 + tok_g][a_col0]) = x2;
        }
    };

    const int coop_bm = wave_n >> 1;
    const int coop_is_up = wave_n & 1;
    const int coop_mt = blockIdx.x * 4 + wave_m * 2 + coop_bm;
    const TileQuant * const b_tiles = bank
        + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks
        + (readfirst_i(coop_is_up) ? up_tile_offset : 0);
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](int buf, const uint4 & b_lo, const uint4 & b_hi) {
        const int row_bs = wave_m * 64 + wave_n * 16 + a_lane;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_hi]) = b_hi;
    };

    {
        uint4 x0{}, x1{}, x2{};
        load_a(0, x0, x1, x2);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(0, x0, x1, x2);
        store_b(0, unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    int row_b0 = wave_m * 64 + a_lane;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(row_b0));
#endif
    const bool do_n0 = (wave_n * 16 < tile_count);
    const bool do_n1 = (NN > 1) && ((4 + wave_n) * 16 < tile_count);
    const bool do_n2 = (NN > 2) && ((8 + wave_n) * 16 < tile_count);
    InklingAccumulator acc_g[BM][NN]{};
    InklingAccumulator acc_u[BM][NN]{};

    auto compute_kk = [&](int buf, int kk, auto has_n1_tag, auto has_n2_tag) {
        constexpr bool HasN1 = decltype(has_n1_tag)::value;
        constexpr bool HasN2 = decltype(has_n2_tag)::value;
        const auto a0 = inkling_load_frag_swz32(As[buf], row_a0, kk);
        InklingHalfFragment a1{}, a2{};
        if constexpr (NN > 1) { if constexpr (HasN1) a1 = inkling_load_frag_swz32(As[buf], row_a0 + 64, kk); }
        if constexpr (NN > 2) { if constexpr (HasN2) a2 = inkling_load_frag_swz32(As[buf], row_a0 + 128, kk); }
        const auto bg0 = inkling_load_frag_swz32(Bs[buf], row_b0, kk);
        const auto bu0 = inkling_load_frag_swz32(Bs[buf], row_b0 + 16, kk);
        acc_g[0][0] = inkling_wmma_mma(a0, bg0, acc_g[0][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc_g[0][1] = inkling_wmma_mma(a1, bg0, acc_g[0][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc_g[0][2] = inkling_wmma_mma(a2, bg0, acc_g[0][2]); }
        sched_barrier0();
        const auto bg1 = inkling_load_frag_swz32(Bs[buf], row_b0 + 32, kk);
        acc_u[0][0] = inkling_wmma_mma(a0, bu0, acc_u[0][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc_u[0][1] = inkling_wmma_mma(a1, bu0, acc_u[0][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc_u[0][2] = inkling_wmma_mma(a2, bu0, acc_u[0][2]); }
        sched_barrier0();
        const auto bu1 = inkling_load_frag_swz32(Bs[buf], row_b0 + 48, kk);
        acc_g[1][0] = inkling_wmma_mma(a0, bg1, acc_g[1][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc_g[1][1] = inkling_wmma_mma(a1, bg1, acc_g[1][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc_g[1][2] = inkling_wmma_mma(a2, bg1, acc_g[1][2]); }
        acc_u[1][0] = inkling_wmma_mma(a0, bu1, acc_u[1][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc_u[1][1] = inkling_wmma_mma(a1, bu1, acc_u[1][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc_u[1][2] = inkling_wmma_mma(a2, bu1, acc_u[1][2]); }
        sched_barrier0();
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 x_nxt0{}, x_nxt1{}, x_nxt2{};
        CoopRaw raw_nxt{};
        if (has_next) {
            load_a(kb + 1, x_nxt0, x_nxt1, x_nxt2);
            raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        }
        if constexpr (NN == 3) {
            if (do_n2) compute_kk(buf, 0, std::true_type{}, std::true_type{});
            else if (do_n1) compute_kk(buf, 0, std::true_type{}, std::false_type{});
            else if (do_n0) compute_kk(buf, 0, std::false_type{}, std::false_type{});
        } else if constexpr (NN == 2) {
            if (do_n1) compute_kk(buf, 0, std::true_type{}, std::false_type{});
            else if (do_n0) compute_kk(buf, 0, std::false_type{}, std::false_type{});
        } else {
            if (do_n0) compute_kk(buf, 0, std::false_type{}, std::false_type{});
        }
        if constexpr (DB == 2) {
            if (has_next) {
                const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
                const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
                const int nxt = buf ^ 1;
                store_a(nxt, x_nxt0, x_nxt1, x_nxt2);
                store_b(nxt, b_lo, b_hi);
            }
            if constexpr (NN == 3) {
                if (do_n2) compute_kk(buf, 16, std::true_type{}, std::true_type{});
                else if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else if constexpr (NN == 2) {
                if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else {
                if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            }
            if (!has_next) break;
            lds_sync();
            buf ^= 1;
        } else {
            if constexpr (NN == 3) {
                if (do_n2) compute_kk(buf, 16, std::true_type{}, std::true_type{});
                else if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else if constexpr (NN == 2) {
                if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else {
                if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            }
            if (!has_next) break;
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            lds_sync();
            store_a(0, x_nxt0, x_nxt1, x_nxt2);
            store_b(0, b_lo, b_hi);
            lds_sync();
        }
    }

    int * s_jobs = reinterpret_cast<int *>(&As[0][0][0]);
    int slot_base = 0;
    if constexpr (ContigHidden) {
        slot_base = readfirst_i(int(exp_off[tile_expert])) + tile_first;
    } else {
        lds_sync();
        if (threadIdx.x < N_TILE) {
            s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
                ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        }
        lds_sync();
    }

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = blockIdx.x * 64 + wave_m * 32 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        if ((in == 0 && do_n0) || (NN > 1 && in == 1 && do_n1) || (NN > 2 && in == 2 && do_n2)) {
            const int c_base = (in * 4 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                const int j = (tok < tile_count) ? (ContigHidden ? (slot_base + tok) : s_jobs[tok]) : -1;
                if (j >= 0) {
                    #pragma unroll
                    for (int bm = 0; bm < BM; ++bm) {
                        const int row = row_base + bm * 16;
                        if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                            hidden_f16[size_t(j) * intermediate + row] =
                                static_cast<_Float16>(fast_situ(acc_g[bm][in][i] * es, acc_u[bm][in][i] * es));
                        } else {
                            hidden_f16[size_t(j) * intermediate + row] =
                                static_cast<_Float16>(fast_situ(acc_g[bm][in][i], acc_u[bm][in][i]));
                        }
                    }
                }
            }
        }
    }
}

template<class TileQuant, int N_TILE, bool ContigHidden = false>
__global__ __launch_bounds__(256, N_TILE == 192 ? 4 : 8) void expert_wmma_repacked_f16_down_coop(
        const TileQuant * bank, const _Float16 * hidden_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * output_f16,
        const float * exp_scale = nullptr, const uint32_t * exp_off = nullptr) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;
    constexpr int BM = 4;
    constexpr int NN = N_TILE / 64;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    constexpr int DB = (N_TILE <= 128) ? 2 : 1;
    alignas(16) __shared__ _Float16 Bs[DB][128][32];
    alignas(16) __shared__ _Float16 As[DB][N_TILE][32];

    const _Float16 * a_ptr0 = nullptr;
    const _Float16 * a_ptr1 = nullptr;
    const _Float16 * a_ptr2 = nullptr;
    bool valid_r0 = false, valid_r1 = false, valid_r2 = false;
    if constexpr (ContigHidden) {
        const int slot_base = readfirst_i(int(exp_off[tile_expert])) + tile_first;
        valid_r0 = (tok_g < tile_count);
        valid_r1 = (NN > 1) && (64 + tok_g < tile_count);
        valid_r2 = (NN > 2) && (128 + tok_g < tile_count);
        a_ptr0 = hidden_f16 + size_t(slot_base + tok_g) * cols + c8 * 8;
    } else {
        int * s_idx = reinterpret_cast<int *>(&As[0][0][0]);
        if (threadIdx.x < N_TILE) {
            s_idx[threadIdx.x] = (threadIdx.x < tile_count)
                ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        }
        lds_sync();
        const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
        const int raw_r1 = (NN > 1 && 64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
        const int raw_r2 = (NN > 2 && 128 + tok_g < tile_count) ? s_idx[128 + tok_g] : -1;
        valid_r0 = (raw_r0 >= 0);
        valid_r1 = (raw_r1 >= 0);
        valid_r2 = (raw_r2 >= 0);
        a_ptr0 = hidden_f16 + size_t(valid_r0 ? raw_r0 : 0) * cols + c8 * 8;
        a_ptr1 = hidden_f16 + size_t(valid_r1 ? raw_r1 : 0) * cols + c8 * 8;
        a_ptr2 = hidden_f16 + size_t(valid_r2 ? raw_r2 : 0) * cols + c8 * 8;
        lds_sync();
    }
    const bool has_half1 = (NN > 1) && (tile_count > 64);
    const bool has_half2 = (NN > 2) && (tile_count > 128);

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1, uint4 & x2) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if constexpr (NN > 1) {
            if (has_half1) {
                const _Float16 * p1 = ContigHidden ? (a_ptr0 + size_t(64) * cols) : a_ptr1;
                x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(p1 + k_off) : uint4{0u, 0u, 0u, 0u};
            }
        }
        if constexpr (NN > 2) {
            if (has_half2) {
                const _Float16 * p2 = ContigHidden ? (a_ptr0 + size_t(128) * cols) : a_ptr2;
                x2 = valid_r2 ? *reinterpret_cast<const uint4 *>(p2 + k_off) : uint4{0u, 0u, 0u, 0u};
            }
        }
    };
    auto store_a = [&](int buf, const uint4 & x0, const uint4 & x1, const uint4 & x2) {
        *reinterpret_cast<uint4 *>(&As[buf][tok_g][a_col0]) = x0;
        if constexpr (NN > 1) {
            if (has_half1) *reinterpret_cast<uint4 *>(&As[buf][64 + tok_g][a_col0]) = x1;
        }
        if constexpr (NN > 2) {
            if (has_half2) *reinterpret_cast<uint4 *>(&As[buf][128 + tok_g][a_col0]) = x2;
        }
    };

    const int coop_mt = blockIdx.x * 8 + wave_id;
    const TileQuant * const b_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](int buf, const uint4 & b_lo, const uint4 & b_hi) {
        const int row_bs = wave_m * 64 + wave_n * 16 + a_lane;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_hi]) = b_hi;
    };

    {
        uint4 x0{}, x1{}, x2{};
        load_a(0, x0, x1, x2);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(0, x0, x1, x2);
        store_b(0, unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    int row_b0 = wave_m * 64 + a_lane;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(row_b0));
#endif
    const bool do_n0 = (wave_n * 16 < tile_count);
    const bool do_n1 = (NN > 1) && ((4 + wave_n) * 16 < tile_count);
    const bool do_n2 = (NN > 2) && ((8 + wave_n) * 16 < tile_count);
    InklingAccumulator acc[BM][NN]{};

    auto compute_kk = [&](int buf, int kk, auto has_n1_tag, auto has_n2_tag) {
        constexpr bool HasN1 = decltype(has_n1_tag)::value;
        constexpr bool HasN2 = decltype(has_n2_tag)::value;
        const auto a0 = inkling_load_frag_swz32(As[buf], row_a0, kk);
        InklingHalfFragment a1{}, a2{};
        if constexpr (NN > 1) { if constexpr (HasN1) a1 = inkling_load_frag_swz32(As[buf], row_a0 + 64, kk); }
        if constexpr (NN > 2) { if constexpr (HasN2) a2 = inkling_load_frag_swz32(As[buf], row_a0 + 128, kk); }
        const auto b0 = inkling_load_frag_swz32(Bs[buf], row_b0, kk);
        const auto b1 = inkling_load_frag_swz32(Bs[buf], row_b0 + 16, kk);
        acc[0][0] = inkling_wmma_mma(a0, b0, acc[0][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc[0][1] = inkling_wmma_mma(a1, b0, acc[0][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc[0][2] = inkling_wmma_mma(a2, b0, acc[0][2]); }
        sched_barrier0();
        const auto b2 = inkling_load_frag_swz32(Bs[buf], row_b0 + 32, kk);
        acc[1][0] = inkling_wmma_mma(a0, b1, acc[1][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc[1][1] = inkling_wmma_mma(a1, b1, acc[1][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc[1][2] = inkling_wmma_mma(a2, b1, acc[1][2]); }
        sched_barrier0();
        const auto b3 = inkling_load_frag_swz32(Bs[buf], row_b0 + 48, kk);
        acc[2][0] = inkling_wmma_mma(a0, b2, acc[2][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc[2][1] = inkling_wmma_mma(a1, b2, acc[2][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc[2][2] = inkling_wmma_mma(a2, b2, acc[2][2]); }
        acc[3][0] = inkling_wmma_mma(a0, b3, acc[3][0]);
        if constexpr (NN > 1) { if constexpr (HasN1) acc[3][1] = inkling_wmma_mma(a1, b3, acc[3][1]); }
        if constexpr (NN > 2) { if constexpr (HasN2) acc[3][2] = inkling_wmma_mma(a2, b3, acc[3][2]); }
        sched_barrier0();
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 x_nxt0{}, x_nxt1{}, x_nxt2{};
        CoopRaw raw_nxt{};
        if (has_next) {
            load_a(kb + 1, x_nxt0, x_nxt1, x_nxt2);
            raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        }
        if constexpr (NN == 3) {
            if (do_n2) compute_kk(buf, 0, std::true_type{}, std::true_type{});
            else if (do_n1) compute_kk(buf, 0, std::true_type{}, std::false_type{});
            else if (do_n0) compute_kk(buf, 0, std::false_type{}, std::false_type{});
        } else if constexpr (NN == 2) {
            if (do_n1) compute_kk(buf, 0, std::true_type{}, std::false_type{});
            else if (do_n0) compute_kk(buf, 0, std::false_type{}, std::false_type{});
        } else {
            if (do_n0) compute_kk(buf, 0, std::false_type{}, std::false_type{});
        }
        if constexpr (DB == 2) {
            if (has_next) {
                const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
                const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
                const int nxt = buf ^ 1;
                store_a(nxt, x_nxt0, x_nxt1, x_nxt2);
                store_b(nxt, b_lo, b_hi);
            }
            if constexpr (NN == 3) {
                if (do_n2) compute_kk(buf, 16, std::true_type{}, std::true_type{});
                else if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else if constexpr (NN == 2) {
                if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else {
                if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            }
            if (!has_next) break;
            lds_sync();
            buf ^= 1;
        } else {
            if constexpr (NN == 3) {
                if (do_n2) compute_kk(buf, 16, std::true_type{}, std::true_type{});
                else if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else if constexpr (NN == 2) {
                if (do_n1) compute_kk(buf, 16, std::true_type{}, std::false_type{});
                else if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            } else {
                if (do_n0) compute_kk(buf, 16, std::false_type{}, std::false_type{});
            }
            if (!has_next) break;
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            lds_sync();
            store_a(0, x_nxt0, x_nxt1, x_nxt2);
            store_b(0, b_lo, b_hi);
            lds_sync();
        }
    }

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0][0]);
    if (threadIdx.x < N_TILE) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = blockIdx.x * 128 + wave_m * 64 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        if ((in == 0 && do_n0) || (NN > 1 && in == 1 && do_n1) || (NN > 2 && in == 2 && do_n2)) {
            const int c_base = (in * 4 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                const int j = (tok < tile_count) ? s_jobs[tok] : -1;
                if (j >= 0) {
                    #pragma unroll
                    for (int bm = 0; bm < BM; ++bm) {
                        const int row = row_base + bm * 16;
                        if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                            output_f16[size_t(j) * rows + row] = static_cast<_Float16>(acc[bm][in][i] * es);
                        } else {
                            output_f16[size_t(j) * rows + row] = static_cast<_Float16>(acc[bm][in][i]);
                        }
                    }
                }
            }
        }
    }
}

template<class TileQuant, bool OpselF16>
__global__ __launch_bounds__(256, OpselF16 ? 4 : 2) void expert_wmma_repacked_f16_gate_coop256(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ input_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        _Float16 * __restrict__ hidden_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int N_TILE = 256;
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int BM = 2;
    constexpr int NN = 4;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;
    constexpr int SHIFT = (OpselF16 && std::is_same_v<TileQuant, NVFP4Tile16>) ? 5 : 0;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[128][32];
    alignas(16) __shared__ _Float16 As[N_TILE][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < N_TILE) {
        const int job = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        s_idx[threadIdx.x] = (job >= 0) ? (job / routes) : -1;
    }
    lds_sync();

    const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
    const int raw_r1 = (64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
    const int raw_r2 = (128 + tok_g < tile_count) ? s_idx[128 + tok_g] : -1;
    const int raw_r3 = (192 + tok_g < tile_count) ? s_idx[192 + tok_g] : -1;
    const _Float16 * const a_ptr0 = input_f16 + size_t(raw_r0 >= 0 ? raw_r0 : 0) * cols + c8 * 8;
    const _Float16 * const a_ptr1 = input_f16 + size_t(raw_r1 >= 0 ? raw_r1 : 0) * cols + c8 * 8;
    const _Float16 * const a_ptr2 = input_f16 + size_t(raw_r2 >= 0 ? raw_r2 : 0) * cols + c8 * 8;
    const _Float16 * const a_ptr3 = input_f16 + size_t(raw_r3 >= 0 ? raw_r3 : 0) * cols + c8 * 8;
    const bool valid_r0 = (raw_r0 >= 0);
    const bool valid_r1 = (raw_r1 >= 0);
    const bool valid_r2 = (raw_r2 >= 0);
    const bool valid_r3 = (raw_r3 >= 0);
    const bool has_h1 = (tile_count > 64);
    const bool has_h2 = (tile_count > 128);
    const bool has_h3 = (tile_count > 192);
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1, uint4 & x2, uint4 & x3) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_h1) x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_h2) x2 = valid_r2 ? *reinterpret_cast<const uint4 *>(a_ptr2 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_h3) x3 = valid_r3 ? *reinterpret_cast<const uint4 *>(a_ptr3 + k_off) : uint4{0u, 0u, 0u, 0u};
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1, const uint4 & x2, const uint4 & x3) {
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
        if (has_h1) *reinterpret_cast<uint4 *>(&As[64 + tok_g][a_col0]) = x1;
        if (has_h2) *reinterpret_cast<uint4 *>(&As[128 + tok_g][a_col0]) = x2;
        if (has_h3) *reinterpret_cast<uint4 *>(&As[192 + tok_g][a_col0]) = x3;
    };

    const int coop_bm = wave_n >> 1;
    const int coop_is_up = wave_n & 1;
    const int coop_mt = blockIdx.x * 4 + wave_m * 2 + coop_bm;
    const TileQuant * const b_tiles = bank
        + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks
        + (readfirst_i(coop_is_up) ? up_tile_offset : 0);
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const uint4 & b_lo, const uint4 & b_hi) {
        const int row_bs = wave_m * 64 + wave_n * 16 + a_lane;
        *reinterpret_cast<uint4 *>(&Bs[row_bs][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[row_bs][b_col_hi]) = b_hi;
    };

    {
        uint4 x0{}, x1{}, x2{}, x3{};
        load_a(0, x0, x1, x2, x3);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(x0, x1, x2, x3);
        store_b(unpack_coop_b_lo_ps<SHIFT>(raw0), unpack_coop_b_hi_ps<SHIFT>(raw0));
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    int row_b0 = wave_m * 64 + a_lane;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(row_b0));
#endif
    const bool do_n0 = (wave_n * 16 < tile_count);
    const bool do_n1 = ((4 + wave_n) * 16 < tile_count);
    const bool do_n2 = ((8 + wave_n) * 16 < tile_count);
    const bool do_n3 = ((12 + wave_n) * 16 < tile_count);
    using Half16 = _Float16 __attribute__((ext_vector_type(16)));
    Half16 acc_pk[OpselF16 ? BM : 1][OpselF16 ? NN : 1]{};
    InklingAccumulator acc_g[OpselF16 ? 1 : BM][OpselF16 ? 1 : NN]{};
    InklingAccumulator acc_u[OpselF16 ? 1 : BM][OpselF16 ? 1 : NN]{};

    auto compute_kk = [&](int kk, auto has_n1_tag, auto has_n2_tag, auto has_n3_tag) {
        constexpr bool HasN1 = decltype(has_n1_tag)::value;
        constexpr bool HasN2 = decltype(has_n2_tag)::value;
        constexpr bool HasN3 = decltype(has_n3_tag)::value;
        const auto a0 = inkling_load_frag_swz32(As, row_a0, kk);
        InklingHalfFragment a1{}, a2{}, a3{};
        if constexpr (HasN1) a1 = inkling_load_frag_swz32(As, row_a0 + 64, kk);
        if constexpr (HasN2) a2 = inkling_load_frag_swz32(As, row_a0 + 128, kk);
        if constexpr (HasN3) a3 = inkling_load_frag_swz32(As, row_a0 + 192, kk);
        const auto bg0 = inkling_load_frag_swz32(Bs, row_b0, kk);
        const auto bu0 = inkling_load_frag_swz32(Bs, row_b0 + 16, kk);
        sched_barrier0();
        if constexpr (OpselF16) {
#if defined(__HIP_DEVICE_COMPILE__)
            acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bg0, acc_pk[0][0], false);
            if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bg0, acc_pk[0][1], false);
            if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bg0, acc_pk[0][2], false);
            if constexpr (HasN3) acc_pk[0][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, bg0, acc_pk[0][3], false);
            sched_barrier0();
            const auto bg1 = inkling_load_frag_swz32(Bs, row_b0 + 32, kk);
            sched_barrier0();
            acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bg1, acc_pk[1][0], false);
            if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bg1, acc_pk[1][1], false);
            if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bg1, acc_pk[1][2], false);
            if constexpr (HasN3) acc_pk[1][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, bg1, acc_pk[1][3], false);
            sched_barrier0();
            const auto bu1 = inkling_load_frag_swz32(Bs, row_b0 + 48, kk);
            sched_barrier0();
            acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bu0, acc_pk[0][0], true);
            if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bu0, acc_pk[0][1], true);
            if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bu0, acc_pk[0][2], true);
            if constexpr (HasN3) acc_pk[0][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, bu0, acc_pk[0][3], true);
            sched_barrier0();
            acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bu1, acc_pk[1][0], true);
            if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bu1, acc_pk[1][1], true);
            if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bu1, acc_pk[1][2], true);
            if constexpr (HasN3) acc_pk[1][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, bu1, acc_pk[1][3], true);
            sched_barrier0();
#endif
        } else {
            acc_g[0][0] = inkling_wmma_mma(a0, bg0, acc_g[0][0]);
            if constexpr (HasN1) acc_g[0][1] = inkling_wmma_mma(a1, bg0, acc_g[0][1]);
            if constexpr (HasN2) acc_g[0][2] = inkling_wmma_mma(a2, bg0, acc_g[0][2]);
            if constexpr (HasN3) acc_g[0][3] = inkling_wmma_mma(a3, bg0, acc_g[0][3]);
            sched_barrier0();
            const auto bg1 = inkling_load_frag_swz32(Bs, row_b0 + 32, kk);
            sched_barrier0();
            acc_u[0][0] = inkling_wmma_mma(a0, bu0, acc_u[0][0]);
            if constexpr (HasN1) acc_u[0][1] = inkling_wmma_mma(a1, bu0, acc_u[0][1]);
            if constexpr (HasN2) acc_u[0][2] = inkling_wmma_mma(a2, bu0, acc_u[0][2]);
            if constexpr (HasN3) acc_u[0][3] = inkling_wmma_mma(a3, bu0, acc_u[0][3]);
            sched_barrier0();
            const auto bu1 = inkling_load_frag_swz32(Bs, row_b0 + 48, kk);
            sched_barrier0();
            acc_g[1][0] = inkling_wmma_mma(a0, bg1, acc_g[1][0]);
            if constexpr (HasN1) acc_g[1][1] = inkling_wmma_mma(a1, bg1, acc_g[1][1]);
            if constexpr (HasN2) acc_g[1][2] = inkling_wmma_mma(a2, bg1, acc_g[1][2]);
            if constexpr (HasN3) acc_g[1][3] = inkling_wmma_mma(a3, bg1, acc_g[1][3]);
            sched_barrier0();
            acc_u[1][0] = inkling_wmma_mma(a0, bu1, acc_u[1][0]);
            if constexpr (HasN1) acc_u[1][1] = inkling_wmma_mma(a1, bu1, acc_u[1][1]);
            if constexpr (HasN2) acc_u[1][2] = inkling_wmma_mma(a2, bu1, acc_u[1][2]);
            if constexpr (HasN3) acc_u[1][3] = inkling_wmma_mma(a3, bu1, acc_u[1][3]);
            sched_barrier0();
        }
    };

    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 x0{}, x1{}, x2{}, x3{};
        CoopRaw raw_nxt{};
        if (has_next) {
            load_a(kb + 1, x0, x1, x2, x3);
            raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        }
        if (do_n3) {
            compute_kk(0, std::true_type{}, std::true_type{}, std::true_type{});
            compute_kk(16, std::true_type{}, std::true_type{}, std::true_type{});
        } else if (do_n2) {
            compute_kk(0, std::true_type{}, std::true_type{}, std::false_type{});
            compute_kk(16, std::true_type{}, std::true_type{}, std::false_type{});
        } else if (do_n1) {
            compute_kk(0, std::true_type{}, std::false_type{}, std::false_type{});
            compute_kk(16, std::true_type{}, std::false_type{}, std::false_type{});
        } else if (do_n0) {
            compute_kk(0, std::false_type{}, std::false_type{}, std::false_type{});
            compute_kk(16, std::false_type{}, std::false_type{}, std::false_type{});
        }
        if (!has_next) break;
        const uint4 b_lo = unpack_coop_b_lo_ps<SHIFT>(raw_nxt);
        const uint4 b_hi = unpack_coop_b_hi_ps<SHIFT>(raw_nxt);
        lds_sync();
        store_a(x0, x1, x2, x3);
        store_b(b_lo, b_hi);
        lds_sync();
    }

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < N_TILE) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale)
        ? (exp_scale[tile_expert] * float(1 << SHIFT)) : 1.0f;
    const int row_base = blockIdx.x * 64 + wave_m * 32 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        if ((in == 0 && do_n0) || (in == 1 && do_n1) || (in == 2 && do_n2) || (in == 3 && do_n3)) {
            const int c_base = (in * 4 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                const int j = (tok < tile_count) ? s_jobs[tok] : -1;
                if (j >= 0) {
                    #pragma unroll
                    for (int bm = 0; bm < BM; ++bm) {
                        const int row = row_base + bm * 16;
                        const float gv = OpselF16 ? float(acc_pk[bm][in][2 * i])     : acc_g[bm][in][i];
                        const float uv = OpselF16 ? float(acc_pk[bm][in][2 * i + 1]) : acc_u[bm][in][i];
                        if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                            hidden_f16[size_t(j) * intermediate + row] =
                                static_cast<_Float16>(fast_situ(gv * es, uv * es));
                        } else {
                            hidden_f16[size_t(j) * intermediate + row] =
                                static_cast<_Float16>(fast_situ(gv, uv));
                        }
                    }
                }
            }
        }
    }
}

template<class TileQuant, bool OpselF16>
__global__ __launch_bounds__(256, OpselF16 ? 4 : 2) void expert_wmma_repacked_f16_down_coop256(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ hidden_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        _Float16 * __restrict__ output_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int N_TILE = 256;
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;
    constexpr int BM = 4;
    constexpr int NN = 4;
    constexpr int SHIFT = (OpselF16 && std::is_same_v<TileQuant, NVFP4Tile16>) ? 5 : 0;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[128][32];
    alignas(16) __shared__ _Float16 As[N_TILE][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < N_TILE) {
        s_idx[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
    const int raw_r1 = (64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
    const int raw_r2 = (128 + tok_g < tile_count) ? s_idx[128 + tok_g] : -1;
    const int raw_r3 = (192 + tok_g < tile_count) ? s_idx[192 + tok_g] : -1;
    const _Float16 * const a_ptr0 = hidden_f16 + size_t(raw_r0 >= 0 ? raw_r0 : 0) * cols + c8 * 8;
    const _Float16 * const a_ptr1 = hidden_f16 + size_t(raw_r1 >= 0 ? raw_r1 : 0) * cols + c8 * 8;
    const _Float16 * const a_ptr2 = hidden_f16 + size_t(raw_r2 >= 0 ? raw_r2 : 0) * cols + c8 * 8;
    const _Float16 * const a_ptr3 = hidden_f16 + size_t(raw_r3 >= 0 ? raw_r3 : 0) * cols + c8 * 8;
    const bool valid_r0 = (raw_r0 >= 0);
    const bool valid_r1 = (raw_r1 >= 0);
    const bool valid_r2 = (raw_r2 >= 0);
    const bool valid_r3 = (raw_r3 >= 0);
    const bool has_h1 = (tile_count > 64);
    const bool has_h2 = (tile_count > 128);
    const bool has_h3 = (tile_count > 192);
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1, uint4 & x2, uint4 & x3) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_h1) x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_h2) x2 = valid_r2 ? *reinterpret_cast<const uint4 *>(a_ptr2 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_h3) x3 = valid_r3 ? *reinterpret_cast<const uint4 *>(a_ptr3 + k_off) : uint4{0u, 0u, 0u, 0u};
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1, const uint4 & x2, const uint4 & x3) {
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
        if (has_h1) *reinterpret_cast<uint4 *>(&As[64 + tok_g][a_col0]) = x1;
        if (has_h2) *reinterpret_cast<uint4 *>(&As[128 + tok_g][a_col0]) = x2;
        if (has_h3) *reinterpret_cast<uint4 *>(&As[192 + tok_g][a_col0]) = x3;
    };

    const int coop_mt = blockIdx.x * 8 + wave_id;
    const TileQuant * const b_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const uint4 & b_lo, const uint4 & b_hi) {
        const int row_bs = wave_m * 64 + wave_n * 16 + a_lane;
        *reinterpret_cast<uint4 *>(&Bs[row_bs][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[row_bs][b_col_hi]) = b_hi;
    };

    {
        uint4 x0{}, x1{}, x2{}, x3{};
        load_a(0, x0, x1, x2, x3);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(x0, x1, x2, x3);
        store_b(unpack_coop_b_lo_ps<SHIFT>(raw0), unpack_coop_b_hi_ps<SHIFT>(raw0));
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    int row_b0 = wave_m * 64 + a_lane;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(row_b0));
#endif
    const bool do_n0 = (wave_n * 16 < tile_count);
    const bool do_n1 = ((4 + wave_n) * 16 < tile_count);
    const bool do_n2 = ((8 + wave_n) * 16 < tile_count);
    const bool do_n3 = ((12 + wave_n) * 16 < tile_count);
    using Half16 = _Float16 __attribute__((ext_vector_type(16)));
    Half16 acc_pk[OpselF16 ? 2 : 1][OpselF16 ? NN : 1]{};
    InklingAccumulator acc[OpselF16 ? 1 : BM][OpselF16 ? 1 : NN]{};

    auto compute_kk = [&](int kk, auto has_n1_tag, auto has_n2_tag, auto has_n3_tag) {
        constexpr bool HasN1 = decltype(has_n1_tag)::value;
        constexpr bool HasN2 = decltype(has_n2_tag)::value;
        constexpr bool HasN3 = decltype(has_n3_tag)::value;
        const auto a0 = inkling_load_frag_swz32(As, row_a0, kk);
        InklingHalfFragment a1{}, a2{}, a3{};
        if constexpr (HasN1) a1 = inkling_load_frag_swz32(As, row_a0 + 64, kk);
        if constexpr (HasN2) a2 = inkling_load_frag_swz32(As, row_a0 + 128, kk);
        if constexpr (HasN3) a3 = inkling_load_frag_swz32(As, row_a0 + 192, kk);
        const auto b0 = inkling_load_frag_swz32(Bs, row_b0, kk);
        const auto b1 = inkling_load_frag_swz32(Bs, row_b0 + 16, kk);
        sched_barrier0();
        if constexpr (OpselF16) {
#if defined(__HIP_DEVICE_COMPILE__)
            acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b0, acc_pk[0][0], false);
            if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b0, acc_pk[0][1], false);
            if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b0, acc_pk[0][2], false);
            if constexpr (HasN3) acc_pk[0][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, b0, acc_pk[0][3], false);
            sched_barrier0();
            const auto b2 = inkling_load_frag_swz32(Bs, row_b0 + 32, kk);
            sched_barrier0();
            acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b2, acc_pk[1][0], false);
            if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b2, acc_pk[1][1], false);
            if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b2, acc_pk[1][2], false);
            if constexpr (HasN3) acc_pk[1][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, b2, acc_pk[1][3], false);
            sched_barrier0();
            const auto b3 = inkling_load_frag_swz32(Bs, row_b0 + 48, kk);
            sched_barrier0();
            acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b1, acc_pk[0][0], true);
            if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b1, acc_pk[0][1], true);
            if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b1, acc_pk[0][2], true);
            if constexpr (HasN3) acc_pk[0][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, b1, acc_pk[0][3], true);
            sched_barrier0();
            acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b3, acc_pk[1][0], true);
            if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b3, acc_pk[1][1], true);
            if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b3, acc_pk[1][2], true);
            if constexpr (HasN3) acc_pk[1][3] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a3, b3, acc_pk[1][3], true);
            sched_barrier0();
#endif
        } else {
            acc[0][0] = inkling_wmma_mma(a0, b0, acc[0][0]);
            if constexpr (HasN1) acc[0][1] = inkling_wmma_mma(a1, b0, acc[0][1]);
            if constexpr (HasN2) acc[0][2] = inkling_wmma_mma(a2, b0, acc[0][2]);
            if constexpr (HasN3) acc[0][3] = inkling_wmma_mma(a3, b0, acc[0][3]);
            sched_barrier0();
            const auto b2 = inkling_load_frag_swz32(Bs, row_b0 + 32, kk);
            sched_barrier0();
            acc[1][0] = inkling_wmma_mma(a0, b1, acc[1][0]);
            if constexpr (HasN1) acc[1][1] = inkling_wmma_mma(a1, b1, acc[1][1]);
            if constexpr (HasN2) acc[1][2] = inkling_wmma_mma(a2, b1, acc[1][2]);
            if constexpr (HasN3) acc[1][3] = inkling_wmma_mma(a3, b1, acc[1][3]);
            sched_barrier0();
            const auto b3 = inkling_load_frag_swz32(Bs, row_b0 + 48, kk);
            sched_barrier0();
            acc[2][0] = inkling_wmma_mma(a0, b2, acc[2][0]);
            if constexpr (HasN1) acc[2][1] = inkling_wmma_mma(a1, b2, acc[2][1]);
            if constexpr (HasN2) acc[2][2] = inkling_wmma_mma(a2, b2, acc[2][2]);
            if constexpr (HasN3) acc[2][3] = inkling_wmma_mma(a3, b2, acc[2][3]);
            sched_barrier0();
            acc[3][0] = inkling_wmma_mma(a0, b3, acc[3][0]);
            if constexpr (HasN1) acc[3][1] = inkling_wmma_mma(a1, b3, acc[3][1]);
            if constexpr (HasN2) acc[3][2] = inkling_wmma_mma(a2, b3, acc[3][2]);
            if constexpr (HasN3) acc[3][3] = inkling_wmma_mma(a3, b3, acc[3][3]);
            sched_barrier0();
        }
    };

    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 x0{}, x1{}, x2{}, x3{};
        CoopRaw raw_nxt{};
        if (has_next) {
            load_a(kb + 1, x0, x1, x2, x3);
            raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        }
        if (do_n3) {
            compute_kk(0, std::true_type{}, std::true_type{}, std::true_type{});
            compute_kk(16, std::true_type{}, std::true_type{}, std::true_type{});
        } else if (do_n2) {
            compute_kk(0, std::true_type{}, std::true_type{}, std::false_type{});
            compute_kk(16, std::true_type{}, std::true_type{}, std::false_type{});
        } else if (do_n1) {
            compute_kk(0, std::true_type{}, std::false_type{}, std::false_type{});
            compute_kk(16, std::true_type{}, std::false_type{}, std::false_type{});
        } else if (do_n0) {
            compute_kk(0, std::false_type{}, std::false_type{}, std::false_type{});
            compute_kk(16, std::false_type{}, std::false_type{}, std::false_type{});
        }
        if (!has_next) break;
        const uint4 b_lo = unpack_coop_b_lo_ps<SHIFT>(raw_nxt);
        const uint4 b_hi = unpack_coop_b_hi_ps<SHIFT>(raw_nxt);
        lds_sync();
        store_a(x0, x1, x2, x3);
        store_b(b_lo, b_hi);
        lds_sync();
    }

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < N_TILE) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale)
        ? (exp_scale[tile_expert] * float(1 << SHIFT)) : 1.0f;
    const int row_base = blockIdx.x * 128 + wave_m * 64 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        if ((in == 0 && do_n0) || (in == 1 && do_n1) || (in == 2 && do_n2) || (in == 3 && do_n3)) {
            const int c_base = (in * 4 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                const int j = (tok < tile_count) ? s_jobs[tok] : -1;
                if (j >= 0) {
                    #pragma unroll
                    for (int bm = 0; bm < BM; ++bm) {
                        const int row = row_base + bm * 16;
                        const float val = OpselF16
                            ? float(acc_pk[bm >> 1][in][2 * i + (bm & 1)])
                            : acc[bm][in][i];
                        if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                            output_f16[size_t(j) * rows + row] = static_cast<_Float16>(val * es);
                        } else {
                            output_f16[size_t(j) * rows + row] = static_cast<_Float16>(val);
                        }
                    }
                }
            }
        }
    }
}

template<class TileQuant, int N_TILE>
__global__ __launch_bounds__(256, N_TILE == 128 ? 4 : 3) void expert_wmma_repacked_f16_gate_coop_clean(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ input_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        _Float16 * __restrict__ hidden_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int BM = 2;
    constexpr int NN = N_TILE / 64;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;
    constexpr int DB = (N_TILE == 256) ? 1 : 2;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[DB][128][32];
    alignas(16) __shared__ _Float16 As[DB][N_TILE][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0][0]);
    if (threadIdx.x < N_TILE) {
        const int job = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        s_idx[threadIdx.x] = (job >= 0) ? (job / routes) : -1;
    }
    lds_sync();

    uint32_t a_byte_off[NN];
    #pragma unroll
    for (int n = 0; n < NN; ++n) {
        const int r = (n * 64 + tok_g < tile_count) ? s_idx[n * 64 + tok_g] : -1;
        a_byte_off[n] = (uint32_t(r >= 0 ? r : 0) * uint32_t(cols) + uint32_t(c8 * 8)) * 2u;
    }
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 (&x)[NN]) {
        const char * const base = reinterpret_cast<const char *>(input_f16 + size_t(kb) * 32);
        #pragma unroll
        for (int n = 0; n < NN; ++n) {
            x[n] = *reinterpret_cast<const uint4 *>(base + a_byte_off[n]);
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[NN]) {
        #pragma unroll
        for (int n = 0; n < NN; ++n) {
            *reinterpret_cast<uint4 *>(&As[buf][n * 64 + tok_g][a_col0]) = x[n];
        }
    };

    const int coop_bm = wave_n >> 1;
    const int coop_is_up = wave_n & 1;
    const int coop_mt = blockIdx.x * 4 + wave_m * 2 + coop_bm;
    const TileQuant * const b_tiles = bank
        + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks
        + (readfirst_i(coop_is_up) ? up_tile_offset : 0);
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](int buf, const uint4 & b_lo, const uint4 & b_hi) {
        const int row_bs = wave_m * 64 + wave_n * 16 + a_lane;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_hi]) = b_hi;
    };

    {
        uint4 x0[NN];
        load_a(0, x0);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(0, x0);
        store_b(0, unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
    }
    lds_sync();

    int ra0 = wave_n * 16 + a_lane;
    int row_b0 = wave_m * 64 + a_lane;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(ra0), "+v"(row_b0));
#endif
    InklingAccumulator acc_g[BM][NN]{};
    InklingAccumulator acc_u[BM][NN]{};

    auto compute_kk = [&](int buf, int kk) {
        InklingHalfFragment a[NN];
        #pragma unroll
        for (int n = 0; n < NN; ++n) a[n] = inkling_load_frag_swz32(As[buf], ra0 + n * 64, kk);
        const auto bg0 = inkling_load_frag_swz32(Bs[buf], row_b0, kk);
        const auto bu0 = inkling_load_frag_swz32(Bs[buf], row_b0 + 16, kk);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc_g[0][n] = inkling_wmma_mma(a[n], bg0, acc_g[0][n]);
        sched_barrier0();
        const auto bg1 = inkling_load_frag_swz32(Bs[buf], row_b0 + 32, kk);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc_u[0][n] = inkling_wmma_mma(a[n], bu0, acc_u[0][n]);
        sched_barrier0();
        const auto bu1 = inkling_load_frag_swz32(Bs[buf], row_b0 + 48, kk);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc_g[1][n] = inkling_wmma_mma(a[n], bg1, acc_g[1][n]);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc_u[1][n] = inkling_wmma_mma(a[n], bu1, acc_u[1][n]);
        sched_barrier0();
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        uint4 xn[NN];
        load_a(kb + 1, xn);
        const CoopRaw raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        sched_barrier0();
        if constexpr (DB == 2) {
            compute_kk(buf, 0);
            const int nxt = buf ^ 1;
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            store_a(nxt, xn);
            store_b(nxt, b_lo, b_hi);
            sched_barrier0();
            compute_kk(buf, 16);
            lds_sync();
            buf = nxt;
        } else {
            compute_kk(0, 0);
            compute_kk(0, 16);
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            lds_sync();
            store_a(0, xn);
            store_b(0, b_lo, b_hi);
            lds_sync();
        }
    }
    compute_kk(buf, 0);
    compute_kk(buf, 16);

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0][0]);
    if (threadIdx.x < N_TILE) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = blockIdx.x * 64 + wave_m * 32 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = (in * 4 + wave_n) * 16;
        #pragma nounroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c_base + 2 * i + half_wave;
            const int j = s_jobs[tok];
            if (j >= 0) {
                #pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    const int row = row_base + bm * 16;
                    if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                        hidden_f16[size_t(j) * intermediate + row] =
                            static_cast<_Float16>(fast_situ(acc_g[bm][in][i] * es, acc_u[bm][in][i] * es));
                    } else {
                        hidden_f16[size_t(j) * intermediate + row] =
                            static_cast<_Float16>(fast_situ(acc_g[bm][in][i], acc_u[bm][in][i]));
                    }
                }
            }
        }
    }
}

template<class TileQuant, int N_TILE>
__global__ __launch_bounds__(256, N_TILE == 128 ? 4 : 3) void expert_wmma_repacked_f16_down_coop_clean(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ hidden_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        _Float16 * __restrict__ output_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;
    constexpr int BM = 4;
    constexpr int NN = N_TILE / 64;
    constexpr int DB = (N_TILE == 256) ? 1 : 2;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 2;
    const int wave_n = wave_id & 3;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[DB][128][32];
    alignas(16) __shared__ _Float16 As[DB][N_TILE][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0][0]);
    if (threadIdx.x < N_TILE) {
        s_idx[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    uint32_t a_byte_off[NN];
    #pragma unroll
    for (int n = 0; n < NN; ++n) {
        const int r = (n * 64 + tok_g < tile_count) ? s_idx[n * 64 + tok_g] : -1;
        a_byte_off[n] = (uint32_t(r >= 0 ? r : 0) * uint32_t(cols) + uint32_t(c8 * 8)) * 2u;
    }
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 (&x)[NN]) {
        const char * const base = reinterpret_cast<const char *>(hidden_f16 + size_t(kb) * 32);
        #pragma unroll
        for (int n = 0; n < NN; ++n) {
            x[n] = *reinterpret_cast<const uint4 *>(base + a_byte_off[n]);
        }
    };
    auto store_a = [&](int buf, const uint4 (&x)[NN]) {
        #pragma unroll
        for (int n = 0; n < NN; ++n) {
            *reinterpret_cast<uint4 *>(&As[buf][n * 64 + tok_g][a_col0]) = x[n];
        }
    };

    const int coop_mt = blockIdx.x * 8 + wave_id;
    const TileQuant * const b_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](int buf, const uint4 & b_lo, const uint4 & b_hi) {
        const int row_bs = wave_m * 64 + wave_n * 16 + a_lane;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[buf][row_bs][b_col_hi]) = b_hi;
    };

    {
        uint4 x0[NN];
        load_a(0, x0);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(0, x0);
        store_b(0, unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
    }
    lds_sync();

    int ra0 = wave_n * 16 + a_lane;
    int row_b0 = wave_m * 64 + a_lane;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(ra0), "+v"(row_b0));
#endif
    InklingAccumulator acc[BM][NN]{};

    auto compute_kk = [&](int buf, int kk) {
        InklingHalfFragment a[NN];
        #pragma unroll
        for (int n = 0; n < NN; ++n) a[n] = inkling_load_frag_swz32(As[buf], ra0 + n * 64, kk);
        const auto b0 = inkling_load_frag_swz32(Bs[buf], row_b0, kk);
        const auto b1 = inkling_load_frag_swz32(Bs[buf], row_b0 + 16, kk);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc[0][n] = inkling_wmma_mma(a[n], b0, acc[0][n]);
        sched_barrier0();
        const auto b2 = inkling_load_frag_swz32(Bs[buf], row_b0 + 32, kk);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc[1][n] = inkling_wmma_mma(a[n], b1, acc[1][n]);
        sched_barrier0();
        const auto b3 = inkling_load_frag_swz32(Bs[buf], row_b0 + 48, kk);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc[2][n] = inkling_wmma_mma(a[n], b2, acc[2][n]);
        sched_barrier0();
        #pragma unroll
        for (int n = 0; n < NN; ++n) acc[3][n] = inkling_wmma_mma(a[n], b3, acc[3][n]);
        sched_barrier0();
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        uint4 xn[NN];
        load_a(kb + 1, xn);
        const CoopRaw raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        sched_barrier0();
        if constexpr (DB == 2) {
            compute_kk(buf, 0);
            const int nxt = buf ^ 1;
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            store_a(nxt, xn);
            store_b(nxt, b_lo, b_hi);
            sched_barrier0();
            compute_kk(buf, 16);
            lds_sync();
            buf = nxt;
        } else {
            compute_kk(0, 0);
            compute_kk(0, 16);
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            lds_sync();
            store_a(0, xn);
            store_b(0, b_lo, b_hi);
            lds_sync();
        }
    }
    compute_kk(buf, 0);
    compute_kk(buf, 16);

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0][0]);
    if (threadIdx.x < N_TILE) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = blockIdx.x * 128 + wave_m * 64 + a_lane;
    #pragma unroll
    for (int in = 0; in < NN; ++in) {
        const int c_base = (in * 4 + wave_n) * 16;
        #pragma nounroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c_base + 2 * i + half_wave;
            const int j = s_jobs[tok];
            if (j >= 0) {
                #pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    const int row = row_base + bm * 16;
                    if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                        output_f16[size_t(j) * rows + row] = static_cast<_Float16>(acc[bm][in][i] * es);
                    } else {
                        output_f16[size_t(j) * rows + row] = static_cast<_Float16>(acc[bm][in][i]);
                    }
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 4) void expert_wmma_repacked_f16_gate_m128_n64(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ input_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        _Float16 * __restrict__ hidden_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;
    static_assert(intermediate % 128 == 0);

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[4][4][16][32];
    alignas(16) __shared__ _Float16 As[64][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 64) {
        const int job = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        s_idx[threadIdx.x] = (job >= 0) ? (job / routes) : -1;
    }
    lds_sync();
    const int r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
    const _Float16 * const ap0 = input_f16 + size_t(r0 >= 0 ? r0 : 0) * cols + c8 * 8;
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    const int coop_mt = blockIdx.x * 8 + wave_m * 2 + wave_n;
    const TileQuant * const bg_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    const TileQuant * const bu_tiles = bg_tiles + up_tile_offset;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const CoopRaw & rg, const CoopRaw & ru) {
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 0][wave_m][a_lane][b_col_lo]) = unpack_coop_b_lo(rg);
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 0][wave_m][a_lane][b_col_hi]) = unpack_coop_b_hi(rg);
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 1][wave_m][a_lane][b_col_lo]) = unpack_coop_b_lo(ru);
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 1][wave_m][a_lane][b_col_hi]) = unpack_coop_b_hi(ru);
    };

    {
        const uint4 x0 = (r0 >= 0) ? *reinterpret_cast<const uint4 *>(ap0) : uint4{0u, 0u, 0u, 0u};
        const CoopRaw rg0 = load_coop_b(bg_tiles[0], a_lane, half_wave);
        const CoopRaw ru0 = load_coop_b(bu_tiles[0], a_lane, half_wave);
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
        store_b(rg0, ru0);
    }
    lds_sync();

    const int ra0 = wave_n * 16 + a_lane;
    const int ra1 = (2 + wave_n) * 16 + a_lane;
    InklingAccumulator ag[2][2]{};
    InklingAccumulator au[2][2]{};

    auto compute_kk = [&](int kk) {
        const auto a0 = inkling_load_frag_swz32(As, ra0, kk);
        const auto a1 = inkling_load_frag_swz32(As, ra1, kk);
        const auto bg0 = inkling_load_frag_swz32(Bs[0][wave_m], a_lane, kk);
        const auto bu0 = inkling_load_frag_swz32(Bs[1][wave_m], a_lane, kk);
        sched_barrier0();
        ag[0][0] = inkling_wmma_mma(a0, bg0, ag[0][0]);
        ag[0][1] = inkling_wmma_mma(a1, bg0, ag[0][1]);
        sched_barrier0();
        const auto bg1 = inkling_load_frag_swz32(Bs[2][wave_m], a_lane, kk);
        sched_barrier0();
        au[0][0] = inkling_wmma_mma(a0, bu0, au[0][0]);
        au[0][1] = inkling_wmma_mma(a1, bu0, au[0][1]);
        sched_barrier0();
        const auto bu1 = inkling_load_frag_swz32(Bs[3][wave_m], a_lane, kk);
        sched_barrier0();
        ag[1][0] = inkling_wmma_mma(a0, bg1, ag[1][0]);
        ag[1][1] = inkling_wmma_mma(a1, bg1, ag[1][1]);
        sched_barrier0();
        au[1][0] = inkling_wmma_mma(a0, bu1, au[1][0]);
        au[1][1] = inkling_wmma_mma(a1, bu1, au[1][1]);
        sched_barrier0();
    };

    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 xn{};
        CoopRaw rgn{}, run{};
        if (has_next) {
            xn = (r0 >= 0) ? *reinterpret_cast<const uint4 *>(ap0 + size_t(kb + 1) * 32) : uint4{0u, 0u, 0u, 0u};
            rgn = load_coop_b(bg_tiles[kb + 1], a_lane, half_wave);
            run = load_coop_b(bu_tiles[kb + 1], a_lane, half_wave);
        }
        compute_kk(0);
        compute_kk(16);
        if (!has_next) break;
        lds_sync();
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = xn;
        store_b(rgn, run);
        lds_sync();
    }

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 64) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = blockIdx.x * 128 + wave_m * 32 + a_lane;
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int c_base = (in * 2 + wave_n) * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c_base + 2 * i + half_wave;
            const int j = (tok < tile_count) ? s_jobs[tok] : -1;
            if (j >= 0) {
                #pragma unroll
                for (int bm = 0; bm < 2; ++bm) {
                    const int row = row_base + bm * 16;
                    if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                        hidden_f16[size_t(j) * intermediate + row] =
                            static_cast<_Float16>(fast_situ(ag[bm][in][i] * es, au[bm][in][i] * es));
                    } else {
                        hidden_f16[size_t(j) * intermediate + row] =
                            static_cast<_Float16>(fast_situ(ag[bm][in][i], au[bm][in][i]));
                    }
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 4) void expert_wmma_repacked_f16_down_m256_n64(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ hidden_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        _Float16 * __restrict__ output_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;
    static_assert(width % 256 == 0);

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[4][4][16][32];
    alignas(16) __shared__ _Float16 As[64][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 64) {
        s_idx[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();
    const int r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
    const _Float16 * const ap0 = hidden_f16 + size_t(r0 >= 0 ? r0 : 0) * cols + c8 * 8;
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    const int mt0 = blockIdx.x * 16 + wave_m * 4 + wave_n * 2;
    const TileQuant * const bt0 = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(mt0)) * k_blocks;
    const TileQuant * const bt1 = bt0 + k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const CoopRaw & r0b, const CoopRaw & r1b) {
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 0][wave_m][a_lane][b_col_lo]) = unpack_coop_b_lo(r0b);
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 0][wave_m][a_lane][b_col_hi]) = unpack_coop_b_hi(r0b);
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 1][wave_m][a_lane][b_col_lo]) = unpack_coop_b_lo(r1b);
        *reinterpret_cast<uint4 *>(&Bs[wave_n * 2 + 1][wave_m][a_lane][b_col_hi]) = unpack_coop_b_hi(r1b);
    };

    {
        const uint4 x0 = (r0 >= 0) ? *reinterpret_cast<const uint4 *>(ap0) : uint4{0u, 0u, 0u, 0u};
        const CoopRaw rb0 = load_coop_b(bt0[0], a_lane, half_wave);
        const CoopRaw rb1 = load_coop_b(bt1[0], a_lane, half_wave);
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
        store_b(rb0, rb1);
    }
    lds_sync();

    const int ra0 = wave_n * 16 + a_lane;
    const int ra1 = (2 + wave_n) * 16 + a_lane;
    InklingAccumulator acc[4][2]{};

    auto compute_kk = [&](int kk) {
        const auto a0 = inkling_load_frag_swz32(As, ra0, kk);
        const auto a1 = inkling_load_frag_swz32(As, ra1, kk);
        const auto b0 = inkling_load_frag_swz32(Bs[0][wave_m], a_lane, kk);
        const auto b1 = inkling_load_frag_swz32(Bs[1][wave_m], a_lane, kk);
        sched_barrier0();
        acc[0][0] = inkling_wmma_mma(a0, b0, acc[0][0]);
        acc[0][1] = inkling_wmma_mma(a1, b0, acc[0][1]);
        sched_barrier0();
        const auto b2 = inkling_load_frag_swz32(Bs[2][wave_m], a_lane, kk);
        sched_barrier0();
        acc[1][0] = inkling_wmma_mma(a0, b1, acc[1][0]);
        acc[1][1] = inkling_wmma_mma(a1, b1, acc[1][1]);
        sched_barrier0();
        const auto b3 = inkling_load_frag_swz32(Bs[3][wave_m], a_lane, kk);
        sched_barrier0();
        acc[2][0] = inkling_wmma_mma(a0, b2, acc[2][0]);
        acc[2][1] = inkling_wmma_mma(a1, b2, acc[2][1]);
        sched_barrier0();
        acc[3][0] = inkling_wmma_mma(a0, b3, acc[3][0]);
        acc[3][1] = inkling_wmma_mma(a1, b3, acc[3][1]);
        sched_barrier0();
    };

    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 xn{};
        CoopRaw rb0{}, rb1{};
        if (has_next) {
            xn = (r0 >= 0) ? *reinterpret_cast<const uint4 *>(ap0 + size_t(kb + 1) * 32) : uint4{0u, 0u, 0u, 0u};
            rb0 = load_coop_b(bt0[kb + 1], a_lane, half_wave);
            rb1 = load_coop_b(bt1[kb + 1], a_lane, half_wave);
        }
        compute_kk(0);
        compute_kk(16);
        if (!has_next) break;
        lds_sync();
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = xn;
        store_b(rb0, rb1);
        lds_sync();
    }

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 64) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = blockIdx.x * 256 + wave_m * 64 + a_lane;
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
        const int c_base = (in * 2 + wave_n) * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c_base + 2 * i + half_wave;
            const int j = (tok < tile_count) ? s_jobs[tok] : -1;
            if (j >= 0) {
                #pragma unroll
                for (int bm = 0; bm < 4; ++bm) {
                    const int row = row_base + bm * 16;
                    if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                        output_f16[size_t(j) * rows + row] = static_cast<_Float16>(acc[bm][in][i] * es);
                    } else {
                        output_f16[size_t(j) * rows + row] = static_cast<_Float16>(acc[bm][in][i]);
                    }
                }
            }
        }
    }
}

template<class TileQuant, bool OpselF16 = false>
__global__ __launch_bounds__(256, OpselF16 ? 6 : 4) void expert_wmma_repacked_f16_gate_dyn192(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ input_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        uint32_t * __restrict__ dyn_meta,
        _Float16 * __restrict__ hidden_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int N_TILE = 192;
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int BM = 2;
    constexpr int NN = 3;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;
    constexpr int m_blocks = intermediate / 64; // 18

    const int total_tiles = readfirst_i(int(dyn_meta[0]));
    const int total_work = readfirst_i(total_tiles * m_blocks);
    if (total_work <= 0) return;

    alignas(16) __shared__ _Float16 Bs[2][4][16][32];
    alignas(16) __shared__ _Float16 As[N_TILE][32];
    __shared__ int s_work_id;

    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;

    while (true) {
        if (threadIdx.x == 0) {
            s_work_id = int(__hip_atomic_fetch_add(&dyn_meta[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        }
        lds_sync();
        const int wid = readfirst_i(s_work_id);
        if (wid >= total_work) break;
        const int by = readfirst_i(wid / m_blocks);
        const int bx = readfirst_i(wid - by * m_blocks);

        const int wave_id = readfirst_i(threadIdx.x >> 5);
        const int wave_m = readfirst_i(wave_id >> 2);
        const int wave_n = readfirst_i(wave_id & 3);
        const int lane = threadIdx.x & 31;
        const int a_lane = lane & 15;
        const int half_wave = lane >> 4;
        const int c8 = threadIdx.x & 3;
        const int tok_g = threadIdx.x >> 2;
        const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
        const int a_col1 = (c8 ^ (((64 + tok_g) >> 1) & 3)) * 8;
        const int a_col2 = (c8 ^ (((128 + tok_g) >> 1) & 3)) * 8;
        const int b_swz = (a_lane >> 1) & 3;
        const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
        const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
        const int row_a0 = wave_n * 16 + a_lane;
        const int row_a1 = (4 + wave_n) * 16 + a_lane;
        const int row_a2 = (8 + wave_n) * 16 + a_lane;
        const int coop_bm = readfirst_i(wave_n >> 1);
        const int coop_is_up = readfirst_i(wave_n & 1);

        const ExpertTile tile = tiles[by];
        const int tile_expert = readfirst_i(tile.expert);
        if (tile_expert < 0) continue;
        const int tile_count = readfirst_i(tile.count);
        const int tile_first = readfirst_i(tile.first_job);

        int * s_idx = reinterpret_cast<int *>(&As[0][0]);
        if (threadIdx.x < N_TILE) {
            const int job = (threadIdx.x < tile_count)
                ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
            s_idx[threadIdx.x] = (job >= 0) ? (job / routes) : -1;
        }
        lds_sync();

        const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
        const int raw_r1 = (64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
        const int raw_r2 = (128 + tok_g < tile_count) ? s_idx[128 + tok_g] : -1;
        const _Float16 * const a_ptr0 = input_f16 + size_t(raw_r0 >= 0 ? raw_r0 : 0) * cols + c8 * 8;
        const _Float16 * const a_ptr1 = input_f16 + size_t(raw_r1 >= 0 ? raw_r1 : 0) * cols + c8 * 8;
        const _Float16 * const a_ptr2 = input_f16 + size_t(raw_r2 >= 0 ? raw_r2 : 0) * cols + c8 * 8;
        const bool valid_r0 = (raw_r0 >= 0);
        const bool valid_r1 = (raw_r1 >= 0);
        const bool valid_r2 = (raw_r2 >= 0);
        const bool has_half1 = (tile_count > 64);
        const bool has_half2 = (tile_count > 128);
        lds_sync();

        auto load_a = [&](int kb, uint4 & x0, uint4 & x1, uint4 & x2) {
            const size_t k_off = size_t(kb) * 32;
            x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
            if (has_half1) x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
            if (has_half2) x2 = valid_r2 ? *reinterpret_cast<const uint4 *>(a_ptr2 + k_off) : uint4{0u, 0u, 0u, 0u};
        };
        auto store_a = [&](const uint4 & x0, const uint4 & x1, const uint4 & x2) {
            *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
            if (has_half1) *reinterpret_cast<uint4 *>(&As[64 + tok_g][a_col1]) = x1;
            if (has_half2) *reinterpret_cast<uint4 *>(&As[128 + tok_g][a_col2]) = x2;
        };
        const int coop_mt = bx * 4 + wave_m * 2 + coop_bm;
        const TileQuant * const b_tiles = bank
            + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks
            + (readfirst_i(coop_is_up) ? up_tile_offset : 0);
        auto store_b = [&](const uint4 & b_lo, const uint4 & b_hi) {
            *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_lo]) = b_lo;
            *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_hi]) = b_hi;
        };
        {
            uint4 x0{}, x1{}, x2{};
            load_a(0, x0, x1, x2);
            const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
            store_a(x0, x1, x2);
            store_b(unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
        }
        lds_sync();

        const bool do_n0 = (wave_n * 16 < tile_count);
        const bool do_n1 = ((4 + wave_n) * 16 < tile_count);
        const bool do_n2 = ((8 + wave_n) * 16 < tile_count);
        using Half16 = _Float16 __attribute__((ext_vector_type(16)));
        Half16 acc_pk[OpselF16 ? BM : 1][OpselF16 ? NN : 1]{};
        InklingAccumulator acc_g[OpselF16 ? 1 : BM][OpselF16 ? 1 : NN]{};
        InklingAccumulator acc_u[OpselF16 ? 1 : BM][OpselF16 ? 1 : NN]{};

        auto compute_kk = [&](int kk, auto has_n1_tag, auto has_n2_tag) {
            constexpr bool HasN1 = decltype(has_n1_tag)::value;
            constexpr bool HasN2 = decltype(has_n2_tag)::value;
            const auto a0 = inkling_load_frag_swz32(As, row_a0, kk);
            InklingHalfFragment a1{}, a2{};
            if constexpr (HasN1) a1 = inkling_load_frag_swz32(As, row_a1, kk);
            if constexpr (HasN2) a2 = inkling_load_frag_swz32(As, row_a2, kk);
            const auto bg0 = inkling_load_frag_swz32(Bs[wave_m][0], a_lane, kk);
            const auto bu0 = inkling_load_frag_swz32(Bs[wave_m][1], a_lane, kk);
            sched_barrier0();
            if constexpr (OpselF16) {
#if defined(__HIP_DEVICE_COMPILE__)
                acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bg0, acc_pk[0][0], false);
                if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bg0, acc_pk[0][1], false);
                if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bg0, acc_pk[0][2], false);
                sched_barrier0();
                const auto bg1 = inkling_load_frag_swz32(Bs[wave_m][2], a_lane, kk);
                sched_barrier0();
                acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bg1, acc_pk[1][0], false);
                if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bg1, acc_pk[1][1], false);
                if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bg1, acc_pk[1][2], false);
                sched_barrier0();
                const auto bu1 = inkling_load_frag_swz32(Bs[wave_m][3], a_lane, kk);
                sched_barrier0();
                acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bu0, acc_pk[0][0], true);
                if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bu0, acc_pk[0][1], true);
                if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bu0, acc_pk[0][2], true);
                sched_barrier0();
                acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, bu1, acc_pk[1][0], true);
                if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, bu1, acc_pk[1][1], true);
                if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, bu1, acc_pk[1][2], true);
                sched_barrier0();
#endif
            } else {
                acc_g[0][0] = inkling_wmma_mma(a0, bg0, acc_g[0][0]);
                if constexpr (HasN1) acc_g[0][1] = inkling_wmma_mma(a1, bg0, acc_g[0][1]);
                if constexpr (HasN2) acc_g[0][2] = inkling_wmma_mma(a2, bg0, acc_g[0][2]);
                sched_barrier0();
                const auto bg1 = inkling_load_frag_swz32(Bs[wave_m][2], a_lane, kk);
                sched_barrier0();
                acc_u[0][0] = inkling_wmma_mma(a0, bu0, acc_u[0][0]);
                if constexpr (HasN1) acc_u[0][1] = inkling_wmma_mma(a1, bu0, acc_u[0][1]);
                if constexpr (HasN2) acc_u[0][2] = inkling_wmma_mma(a2, bu0, acc_u[0][2]);
                sched_barrier0();
                const auto bu1 = inkling_load_frag_swz32(Bs[wave_m][3], a_lane, kk);
                sched_barrier0();
                acc_g[1][0] = inkling_wmma_mma(a0, bg1, acc_g[1][0]);
                if constexpr (HasN1) acc_g[1][1] = inkling_wmma_mma(a1, bg1, acc_g[1][1]);
                if constexpr (HasN2) acc_g[1][2] = inkling_wmma_mma(a2, bg1, acc_g[1][2]);
                sched_barrier0();
                acc_u[1][0] = inkling_wmma_mma(a0, bu1, acc_u[1][0]);
                if constexpr (HasN1) acc_u[1][1] = inkling_wmma_mma(a1, bu1, acc_u[1][1]);
                if constexpr (HasN2) acc_u[1][2] = inkling_wmma_mma(a2, bu1, acc_u[1][2]);
                sched_barrier0();
            }
        };

        #pragma nounroll
        for (int kb = 0; ; ++kb) {
            const bool has_next = (kb + 1 < k_blocks);
            uint4 x_nxt0{}, x_nxt1{}, x_nxt2{};
            CoopRaw raw_nxt{};
            if (has_next) {
                load_a(kb + 1, x_nxt0, x_nxt1, x_nxt2);
                raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
            }
            if (do_n2) {
                compute_kk(0, std::true_type{}, std::true_type{});
                compute_kk(16, std::true_type{}, std::true_type{});
            } else if (do_n1) {
                compute_kk(0, std::true_type{}, std::false_type{});
                compute_kk(16, std::true_type{}, std::false_type{});
            } else if (do_n0) {
                compute_kk(0, std::false_type{}, std::false_type{});
                compute_kk(16, std::false_type{}, std::false_type{});
            }
            if (!has_next) break;
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            lds_sync();
            store_a(x_nxt0, x_nxt1, x_nxt2);
            store_b(b_lo, b_hi);
            lds_sync();
        }

        lds_sync();
        int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
        if (threadIdx.x < N_TILE) {
            s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
                ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        }
        lds_sync();

        const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
        const int row_base = bx * 64 + wave_m * 32 + a_lane;
        #pragma unroll
        for (int in = 0; in < NN; ++in) {
            if ((in == 0 && do_n0) || (in == 1 && do_n1) || (in == 2 && do_n2)) {
                const int c_base = (in * 4 + wave_n) * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok = c_base + 2 * i + half_wave;
                    const int j = (tok < tile_count) ? s_jobs[tok] : -1;
                    if (j >= 0) {
                        #pragma unroll
                        for (int bm = 0; bm < BM; ++bm) {
                            const int row = row_base + bm * 16;
                            const float gv = OpselF16 ? float(acc_pk[bm][in][2 * i]) : acc_g[bm][in][i];
                            const float uv = OpselF16 ? float(acc_pk[bm][in][2 * i + 1]) : acc_u[bm][in][i];
                            if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                                hidden_f16[size_t(j) * intermediate + row] = static_cast<_Float16>(fast_situ(gv * es, uv * es));
                            } else {
                                hidden_f16[size_t(j) * intermediate + row] = static_cast<_Float16>(fast_situ(gv, uv));
                            }
                        }
                    }
                }
            }
        }
        lds_sync();
    }
}

template<class TileQuant, bool OpselF16 = false>
__global__ __launch_bounds__(256, OpselF16 ? 6 : 4) void expert_wmma_repacked_f16_down_dyn192(
        const TileQuant * __restrict__ bank, const _Float16 * __restrict__ hidden_f16, int tokens,
        const int * __restrict__ expert_jobs, const ExpertTile * __restrict__ tiles,
        uint32_t * __restrict__ dyn_meta,
        _Float16 * __restrict__ output_f16, const float * __restrict__ exp_scale = nullptr) {
    constexpr int N_TILE = 192;
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = rows / 16;
    constexpr int BM = 4;
    constexpr int NN = 3;
    constexpr int m_blocks = rows / 128; // 18

    const int total_tiles = readfirst_i(int(dyn_meta[0]));
    const int total_work = readfirst_i(total_tiles * m_blocks);
    if (total_work <= 0) return;

    alignas(16) __shared__ _Float16 Bs[2][4][16][32];
    alignas(16) __shared__ _Float16 As[N_TILE][32];
    __shared__ int s_work_id;

    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;

    while (true) {
        if (threadIdx.x == 0) {
            s_work_id = int(__hip_atomic_fetch_add(&dyn_meta[3], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        }
        lds_sync();
        const int wid = readfirst_i(s_work_id);
        if (wid >= total_work) break;
        const int by = readfirst_i(wid / m_blocks);
        const int bx = readfirst_i(wid - by * m_blocks);

        const int wave_id = readfirst_i(threadIdx.x >> 5);
        const int wave_m = readfirst_i(wave_id >> 2);
        const int wave_n = readfirst_i(wave_id & 3);
        const int lane = threadIdx.x & 31;
        const int a_lane = lane & 15;
        const int half_wave = lane >> 4;
        const int c8 = threadIdx.x & 3;
        const int tok_g = threadIdx.x >> 2;
        const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
        const int a_col1 = (c8 ^ (((64 + tok_g) >> 1) & 3)) * 8;
        const int a_col2 = (c8 ^ (((128 + tok_g) >> 1) & 3)) * 8;
        const int b_swz = (a_lane >> 1) & 3;
        const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
        const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
        const int row_a0 = wave_n * 16 + a_lane;
        const int row_a1 = (4 + wave_n) * 16 + a_lane;
        const int row_a2 = (8 + wave_n) * 16 + a_lane;

        const ExpertTile tile = tiles[by];
        const int tile_expert = readfirst_i(tile.expert);
        if (tile_expert < 0) continue;
        const int tile_count = readfirst_i(tile.count);
        const int tile_first = readfirst_i(tile.first_job);

        int * s_idx = reinterpret_cast<int *>(&As[0][0]);
        if (threadIdx.x < N_TILE) {
            s_idx[threadIdx.x] = (threadIdx.x < tile_count)
                ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        }
        lds_sync();

        const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
        const int raw_r1 = (64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
        const int raw_r2 = (128 + tok_g < tile_count) ? s_idx[128 + tok_g] : -1;
        const _Float16 * const a_ptr0 = hidden_f16 + size_t(raw_r0 >= 0 ? raw_r0 : 0) * cols + c8 * 8;
        const _Float16 * const a_ptr1 = hidden_f16 + size_t(raw_r1 >= 0 ? raw_r1 : 0) * cols + c8 * 8;
        const _Float16 * const a_ptr2 = hidden_f16 + size_t(raw_r2 >= 0 ? raw_r2 : 0) * cols + c8 * 8;
        const bool valid_r0 = (raw_r0 >= 0);
        const bool valid_r1 = (raw_r1 >= 0);
        const bool valid_r2 = (raw_r2 >= 0);
        const bool has_half1 = (tile_count > 64);
        const bool has_half2 = (tile_count > 128);
        lds_sync();

        auto load_a = [&](int kb, uint4 & x0, uint4 & x1, uint4 & x2) {
            const size_t k_off = size_t(kb) * 32;
            x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
            if (has_half1) x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
            if (has_half2) x2 = valid_r2 ? *reinterpret_cast<const uint4 *>(a_ptr2 + k_off) : uint4{0u, 0u, 0u, 0u};
        };
        auto store_a = [&](const uint4 & x0, const uint4 & x1, const uint4 & x2) {
            *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
            if (has_half1) *reinterpret_cast<uint4 *>(&As[64 + tok_g][a_col1]) = x1;
            if (has_half2) *reinterpret_cast<uint4 *>(&As[128 + tok_g][a_col2]) = x2;
        };
        const int coop_mt = bx * 8 + wave_id;
        const TileQuant * const b_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
        auto store_b = [&](const uint4 & b_lo, const uint4 & b_hi) {
            *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_lo]) = b_lo;
            *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_hi]) = b_hi;
        };
        {
            uint4 x0{}, x1{}, x2{};
            load_a(0, x0, x1, x2);
            const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
            store_a(x0, x1, x2);
            store_b(unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
        }
        lds_sync();

        const bool do_n0 = (wave_n * 16 < tile_count);
        const bool do_n1 = ((4 + wave_n) * 16 < tile_count);
        const bool do_n2 = ((8 + wave_n) * 16 < tile_count);
        using Half16 = _Float16 __attribute__((ext_vector_type(16)));
        Half16 acc_pk[OpselF16 ? 2 : 1][OpselF16 ? NN : 1]{};
        InklingAccumulator acc[OpselF16 ? 1 : BM][OpselF16 ? 1 : NN]{};

        auto compute_kk = [&](int kk, auto has_n1_tag, auto has_n2_tag) {
            constexpr bool HasN1 = decltype(has_n1_tag)::value;
            constexpr bool HasN2 = decltype(has_n2_tag)::value;
            const auto a0 = inkling_load_frag_swz32(As, row_a0, kk);
            InklingHalfFragment a1{}, a2{};
            if constexpr (HasN1) a1 = inkling_load_frag_swz32(As, row_a1, kk);
            if constexpr (HasN2) a2 = inkling_load_frag_swz32(As, row_a2, kk);
            const auto b0 = inkling_load_frag_swz32(Bs[wave_m][0], a_lane, kk);
            const auto b1 = inkling_load_frag_swz32(Bs[wave_m][1], a_lane, kk);
            sched_barrier0();
            if constexpr (OpselF16) {
#if defined(__HIP_DEVICE_COMPILE__)
                acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b0, acc_pk[0][0], false);
                if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b0, acc_pk[0][1], false);
                if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b0, acc_pk[0][2], false);
                sched_barrier0();
                const auto b2 = inkling_load_frag_swz32(Bs[wave_m][2], a_lane, kk);
                sched_barrier0();
                acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b2, acc_pk[1][0], false);
                if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b2, acc_pk[1][1], false);
                if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b2, acc_pk[1][2], false);
                sched_barrier0();
                const auto b3 = inkling_load_frag_swz32(Bs[wave_m][3], a_lane, kk);
                sched_barrier0();
                acc_pk[0][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b1, acc_pk[0][0], true);
                if constexpr (HasN1) acc_pk[0][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b1, acc_pk[0][1], true);
                if constexpr (HasN2) acc_pk[0][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b1, acc_pk[0][2], true);
                sched_barrier0();
                acc_pk[1][0] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a0, b3, acc_pk[1][0], true);
                if constexpr (HasN1) acc_pk[1][1] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a1, b3, acc_pk[1][1], true);
                if constexpr (HasN2) acc_pk[1][2] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a2, b3, acc_pk[1][2], true);
                sched_barrier0();
#endif
            } else {
                acc[0][0] = inkling_wmma_mma(a0, b0, acc[0][0]);
                if constexpr (HasN1) acc[0][1] = inkling_wmma_mma(a1, b0, acc[0][1]);
                if constexpr (HasN2) acc[0][2] = inkling_wmma_mma(a2, b0, acc[0][2]);
                sched_barrier0();
                const auto b2 = inkling_load_frag_swz32(Bs[wave_m][2], a_lane, kk);
                sched_barrier0();
                acc[1][0] = inkling_wmma_mma(a0, b1, acc[1][0]);
                if constexpr (HasN1) acc[1][1] = inkling_wmma_mma(a1, b1, acc[1][1]);
                if constexpr (HasN2) acc[1][2] = inkling_wmma_mma(a2, b1, acc[1][2]);
                sched_barrier0();
                const auto b3 = inkling_load_frag_swz32(Bs[wave_m][3], a_lane, kk);
                sched_barrier0();
                acc[2][0] = inkling_wmma_mma(a0, b2, acc[2][0]);
                if constexpr (HasN1) acc[2][1] = inkling_wmma_mma(a1, b2, acc[2][1]);
                if constexpr (HasN2) acc[2][2] = inkling_wmma_mma(a2, b2, acc[2][2]);
                sched_barrier0();
                acc[3][0] = inkling_wmma_mma(a0, b3, acc[3][0]);
                if constexpr (HasN1) acc[3][1] = inkling_wmma_mma(a1, b3, acc[3][1]);
                if constexpr (HasN2) acc[3][2] = inkling_wmma_mma(a2, b3, acc[3][2]);
                sched_barrier0();
            }
        };

        #pragma nounroll
        for (int kb = 0; ; ++kb) {
            const bool has_next = (kb + 1 < k_blocks);
            uint4 x_nxt0{}, x_nxt1{}, x_nxt2{};
            CoopRaw raw_nxt{};
            if (has_next) {
                load_a(kb + 1, x_nxt0, x_nxt1, x_nxt2);
                raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
            }
            if (do_n2) {
                compute_kk(0, std::true_type{}, std::true_type{});
                compute_kk(16, std::true_type{}, std::true_type{});
            } else if (do_n1) {
                compute_kk(0, std::true_type{}, std::false_type{});
                compute_kk(16, std::true_type{}, std::false_type{});
            } else if (do_n0) {
                compute_kk(0, std::false_type{}, std::false_type{});
                compute_kk(16, std::false_type{}, std::false_type{});
            }
            if (!has_next) break;
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            lds_sync();
            store_a(x_nxt0, x_nxt1, x_nxt2);
            store_b(b_lo, b_hi);
            lds_sync();
        }

        lds_sync();
        int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
        if (threadIdx.x < N_TILE) {
            s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
                ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        }
        lds_sync();

        const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
        const int row_base = bx * 128 + wave_m * 64 + a_lane;
        #pragma unroll
        for (int in = 0; in < NN; ++in) {
            if ((in == 0 && do_n0) || (in == 1 && do_n1) || (in == 2 && do_n2)) {
                const int c_base = (in * 4 + wave_n) * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok = c_base + 2 * i + half_wave;
                    const int j = (tok < tile_count) ? s_jobs[tok] : -1;
                    if (j >= 0) {
                        #pragma unroll
                        for (int bm = 0; bm < BM; ++bm) {
                            const int row = row_base + bm * 16;
                            const float val = OpselF16
                                ? float(acc_pk[bm >> 1][in][2 * i + (bm & 1)])
                                : acc[bm][in][i];
                            if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                                output_f16[size_t(j) * rows + row] = static_cast<_Float16>(val * es);
                            } else {
                                output_f16[size_t(j) * rows + row] = static_cast<_Float16>(val);
                            }
                        }
                    }
                }
            }
        }
        lds_sync();
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 2) void expert_wmma_repacked_f16_gate_m128_coop(
        const TileQuant * bank, const _Float16 * input_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * hidden_f16) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int BM = 2;
    constexpr int NN = 4;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);
    if (tile_count <= 0) return;
    const int n_steps = readfirst_i((tile_count + 31) >> 5);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[4][4][16][32];
    alignas(16) __shared__ _Float16 As[128][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 128) {
        const int job = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        s_idx[threadIdx.x] = (job >= 0) ? (job / routes) : -1;
    }
    lds_sync();

    const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
    const int raw_r1 = (64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
    const int safe_r0 = (raw_r0 >= 0) ? raw_r0 : 0;
    const int safe_r1 = (raw_r1 >= 0) ? raw_r1 : 0;
    const _Float16 * const a_ptr0 = input_f16 + size_t(safe_r0) * cols + c8 * 8;
    const _Float16 * const a_ptr1 = input_f16 + size_t(safe_r1) * cols + c8 * 8;
    const bool valid_r0 = (raw_r0 >= 0);
    const bool valid_r1 = (raw_r1 >= 0);
    const bool has_half1 = (tile_count > 64);
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    const int a_col1 = (c8 ^ (((64 + tok_g) >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_half1) {
            x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1) {
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
        if (has_half1) *reinterpret_cast<uint4 *>(&As[64 + tok_g][a_col1]) = x1;
    };

    const int coop_mt = blockIdx.x * 8 + wave_m * 2 + wave_n;
    const TileQuant * const g_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    const TileQuant * const u_tiles = g_tiles + up_tile_offset;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b_pair = [&](const uint4 & g_lo, const uint4 & g_hi, const uint4 & u_lo, const uint4 & u_hi) {
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n * 2 + 0][a_lane][b_col_lo]) = g_lo;
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n * 2 + 0][a_lane][b_col_hi]) = g_hi;
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n * 2 + 1][a_lane][b_col_lo]) = u_lo;
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n * 2 + 1][a_lane][b_col_hi]) = u_hi;
    };

    {
        uint4 x0{}, x1{};
        load_a(0, x0, x1);
        const CoopRaw rg0 = load_coop_b(g_tiles[0], a_lane, half_wave);
        const CoopRaw ru0 = load_coop_b(u_tiles[0], a_lane, half_wave);
        store_a(x0, x1);
        store_b_pair(unpack_coop_b_lo(rg0), unpack_coop_b_hi(rg0),
                     unpack_coop_b_lo(ru0), unpack_coop_b_hi(ru0));
    }
    lds_sync();

    const int row_a[NN] = {
        (0 * 2 + wave_n) * 16 + a_lane,
        (1 * 2 + wave_n) * 16 + a_lane,
        (2 * 2 + wave_n) * 16 + a_lane,
        (3 * 2 + wave_n) * 16 + a_lane
    };
    InklingAccumulator acc_g[BM][NN]{};
    InklingAccumulator acc_u[BM][NN]{};

    auto compute_kk = [&](int kk, auto steps_tag) {
        constexpr int NS = decltype(steps_tag)::value;
        InklingHalfFragment a[NS];
        #pragma unroll
        for (int in = 0; in < NS; ++in) a[in] = inkling_load_frag_swz32(As, row_a[in], kk);
        const auto bg0 = inkling_load_frag_swz32(Bs[wave_m][0], a_lane, kk);
        const auto bu0 = inkling_load_frag_swz32(Bs[wave_m][1], a_lane, kk);
        sched_barrier0();
        #pragma unroll
        for (int in = 0; in < NS; ++in) acc_g[0][in] = inkling_wmma_mma(a[in], bg0, acc_g[0][in]);
        sched_barrier0();
        const auto bg1 = inkling_load_frag_swz32(Bs[wave_m][2], a_lane, kk);
        sched_barrier0();
        #pragma unroll
        for (int in = 0; in < NS; ++in) acc_u[0][in] = inkling_wmma_mma(a[in], bu0, acc_u[0][in]);
        sched_barrier0();
        const auto bu1 = inkling_load_frag_swz32(Bs[wave_m][3], a_lane, kk);
        sched_barrier0();
        #pragma unroll
        for (int in = 0; in < NS; ++in) acc_g[1][in] = inkling_wmma_mma(a[in], bg1, acc_g[1][in]);
        sched_barrier0();
        #pragma unroll
        for (int in = 0; in < NS; ++in) acc_u[1][in] = inkling_wmma_mma(a[in], bu1, acc_u[1][in]);
        sched_barrier0();
    };

    auto run_k_loop = [&](auto steps_tag) {
        #pragma nounroll
        for (int kb = 0; ; ++kb) {
            const bool has_next = (kb + 1 < k_blocks);
            uint4 x_nxt0{}, x_nxt1{};
            CoopRaw rg_nxt{}, ru_nxt{};
            if (has_next) {
                load_a(kb + 1, x_nxt0, x_nxt1);
                rg_nxt = load_coop_b(g_tiles[kb + 1], a_lane, half_wave);
                ru_nxt = load_coop_b(u_tiles[kb + 1], a_lane, half_wave);
            }
            compute_kk(0, steps_tag);
            compute_kk(16, steps_tag);
            if (!has_next) break;
            const uint4 g_lo = unpack_coop_b_lo(rg_nxt);
            const uint4 g_hi = unpack_coop_b_hi(rg_nxt);
            const uint4 u_lo = unpack_coop_b_lo(ru_nxt);
            const uint4 u_hi = unpack_coop_b_hi(ru_nxt);
            lds_sync();
            store_a(x_nxt0, x_nxt1);
            store_b_pair(g_lo, g_hi, u_lo, u_hi);
            lds_sync();
        }
    };

    if (n_steps == 4) run_k_loop(std::integral_constant<int, 4>{});
    else if (n_steps == 3) run_k_loop(std::integral_constant<int, 3>{});
    else if (n_steps == 2) run_k_loop(std::integral_constant<int, 2>{});
    else run_k_loop(std::integral_constant<int, 1>{});

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 128) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int row_base = blockIdx.x * 128 + wave_m * 32 + a_lane;
    for (int in = 0; in < n_steps; ++in) {
        const int c_base = (in * 2 + wave_n) * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c_base + 2 * i + half_wave;
            const int j = (tok < tile_count) ? s_jobs[tok] : -1;
            if (j >= 0) {
                #pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    const int row = row_base + bm * 16;
                    hidden_f16[size_t(j) * intermediate + row] =
                        static_cast<_Float16>(fast_situ(acc_g[bm][in][i], acc_u[bm][in][i]));
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 3) void expert_wmma_repacked_f16_down_w4x2_coop(
        const TileQuant * bank, const _Float16 * hidden_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * output_f16) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;
    constexpr int BM = 2;
    constexpr int NN = 4;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);
    if (tile_count <= 0) return;
    const int n_steps = readfirst_i((tile_count + 31) >> 5);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[4][2][16][32];
    alignas(16) __shared__ _Float16 As[128][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 128) {
        s_idx[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int raw_r0 = (tok_g < tile_count) ? s_idx[tok_g] : -1;
    const int raw_r1 = (64 + tok_g < tile_count) ? s_idx[64 + tok_g] : -1;
    const int safe_r0 = (raw_r0 >= 0) ? raw_r0 : 0;
    const int safe_r1 = (raw_r1 >= 0) ? raw_r1 : 0;
    const _Float16 * const a_ptr0 = hidden_f16 + size_t(safe_r0) * cols + c8 * 8;
    const _Float16 * const a_ptr1 = hidden_f16 + size_t(safe_r1) * cols + c8 * 8;
    const bool valid_r0 = (raw_r0 >= 0);
    const bool valid_r1 = (raw_r1 >= 0);
    const bool has_half1 = (tile_count > 64);
    lds_sync();

    const int a_col0 = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    const int a_col1 = (c8 ^ (((64 + tok_g) >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_half1) {
            x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1) {
        *reinterpret_cast<uint4 *>(&As[tok_g][a_col0]) = x0;
        if (has_half1) *reinterpret_cast<uint4 *>(&As[64 + tok_g][a_col1]) = x1;
    };

    const int coop_mt = blockIdx.x * 8 + wave_m * 2 + wave_n;
    const TileQuant * const b_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const uint4 & b_lo, const uint4 & b_hi) {
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_hi]) = b_hi;
    };

    {
        uint4 x0{}, x1{};
        load_a(0, x0, x1);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(x0, x1);
        store_b(unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
    }
    lds_sync();

    const int row_a[NN] = {
        (0 * 2 + wave_n) * 16 + a_lane,
        (1 * 2 + wave_n) * 16 + a_lane,
        (2 * 2 + wave_n) * 16 + a_lane,
        (3 * 2 + wave_n) * 16 + a_lane
    };
    InklingAccumulator acc[BM][NN]{};

    auto compute_kk = [&](int kk, auto steps_tag) {
        constexpr int NS = decltype(steps_tag)::value;
        InklingHalfFragment a[NS];
        #pragma unroll
        for (int in = 0; in < NS; ++in) a[in] = inkling_load_frag_swz32(As, row_a[in], kk);
        const auto b0 = inkling_load_frag_swz32(Bs[wave_m][0], a_lane, kk);
        const auto b1 = inkling_load_frag_swz32(Bs[wave_m][1], a_lane, kk);
        sched_barrier0();
        #pragma unroll
        for (int in = 0; in < NS; ++in) acc[0][in] = inkling_wmma_mma(a[in], b0, acc[0][in]);
        sched_barrier0();
        #pragma unroll
        for (int in = 0; in < NS; ++in) acc[1][in] = inkling_wmma_mma(a[in], b1, acc[1][in]);
        sched_barrier0();
    };

    auto run_k_loop = [&](auto steps_tag) {
        #pragma nounroll
        for (int kb = 0; ; ++kb) {
            const bool has_next = (kb + 1 < k_blocks);
            uint4 x_nxt0{}, x_nxt1{};
            CoopRaw raw_nxt{};
            if (has_next) {
                load_a(kb + 1, x_nxt0, x_nxt1);
                raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
            }
            compute_kk(0, steps_tag);
            compute_kk(16, steps_tag);
            if (!has_next) break;
            const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
            const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
            lds_sync();
            store_a(x_nxt0, x_nxt1);
            store_b(b_lo, b_hi);
            lds_sync();
        }
    };

    if (n_steps == 4) run_k_loop(std::integral_constant<int, 4>{});
    else if (n_steps == 3) run_k_loop(std::integral_constant<int, 3>{});
    else if (n_steps == 2) run_k_loop(std::integral_constant<int, 2>{});
    else run_k_loop(std::integral_constant<int, 1>{});

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 128) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int row_base = blockIdx.x * 128 + wave_m * 32 + a_lane;
    for (int in = 0; in < n_steps; ++in) {
        const int c_base = (in * 2 + wave_n) * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c_base + 2 * i + half_wave;
            const int j = (tok < tile_count) ? s_jobs[tok] : -1;
            if (j >= 0) {
                #pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    const int row = row_base + bm * 16;
                    output_f16[size_t(j) * rows + row] = static_cast<_Float16>(acc[bm][in][i]);
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 8) void expert_wmma_repacked_f16_gate_coop96(
        const TileQuant * bank, const _Float16 * input_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * hidden_f16) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok0 = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[4][2][16][32];
    alignas(16) __shared__ _Float16 As[96][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 96) {
        const int job = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        s_idx[threadIdx.x] = (job >= 0) ? (job / routes) : -1;
    }
    lds_sync();

    const int raw_r0 = (tok0 < tile_count) ? s_idx[tok0] : -1;
    const int raw_r1 = (tok0 < 32 && 64 + tok0 < tile_count) ? s_idx[64 + tok0] : -1;
    const int safe_r0 = (raw_r0 >= 0) ? raw_r0 : 0;
    const int safe_r1 = (raw_r1 >= 0) ? raw_r1 : 0;
    const _Float16 * const a_ptr0 = input_f16 + size_t(safe_r0) * cols + c8 * 8;
    const _Float16 * const a_ptr1 = input_f16 + size_t(safe_r1) * cols + c8 * 8;
    const bool valid_r0 = (raw_r0 >= 0);
    const bool valid_r1 = (raw_r1 >= 0);
    const bool has_top32 = (tile_count > 64);
    lds_sync();

    const int a_col0 = (c8 ^ ((tok0 >> 1) & 3)) * 8;
    const int a_col1 = (c8 ^ (((64 + tok0) >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_top32 && tok0 < 32) {
            x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1) {
        *reinterpret_cast<uint4 *>(&As[tok0][a_col0]) = x0;
        if (has_top32 && tok0 < 32) {
            *reinterpret_cast<uint4 *>(&As[64 + tok0][a_col1]) = x1;
        }
    };

    const int coop_mt = blockIdx.x * 4 + wave_m;
    const TileQuant * const b_tiles = bank
        + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks
        + (readfirst_i(wave_n) ? up_tile_offset : 0);
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const uint4 & b_lo, const uint4 & b_hi) {
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_hi]) = b_hi;
    };

    {
        uint4 x0{}, x1{};
        load_a(0, x0, x1);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(x0, x1);
        store_b(unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    const int row_a1 = (2 + wave_n) * 16 + a_lane;
    const int row_a2 = (4 + wave_n) * 16 + a_lane;
    const bool do_n0 = (wave_n * 16 < tile_count);
    const bool do_n1 = ((2 + wave_n) * 16 < tile_count);
    const bool do_n2 = ((4 + wave_n) * 16 < tile_count);
    InklingAccumulator acc_g[3]{};
    InklingAccumulator acc_u[3]{};

    auto compute_kk = [&](int kk, auto has_n1_tag, auto has_n2_tag) {
        constexpr bool HasN1 = decltype(has_n1_tag)::value;
        constexpr bool HasN2 = decltype(has_n2_tag)::value;
        const auto a0 = inkling_load_frag_swz32(As, row_a0, kk);
        InklingHalfFragment a1{}, a2{};
        if constexpr (HasN1) a1 = inkling_load_frag_swz32(As, row_a1, kk);
        if constexpr (HasN2) a2 = inkling_load_frag_swz32(As, row_a2, kk);
        const auto bg = inkling_load_frag_swz32(Bs[wave_m][0], a_lane, kk);
        const auto bu = inkling_load_frag_swz32(Bs[wave_m][1], a_lane, kk);
        sched_barrier0();
        acc_g[0] = inkling_wmma_mma(a0, bg, acc_g[0]);
        if constexpr (HasN1) acc_g[1] = inkling_wmma_mma(a1, bg, acc_g[1]);
        if constexpr (HasN2) acc_g[2] = inkling_wmma_mma(a2, bg, acc_g[2]);
        sched_barrier0();
        acc_u[0] = inkling_wmma_mma(a0, bu, acc_u[0]);
        if constexpr (HasN1) acc_u[1] = inkling_wmma_mma(a1, bu, acc_u[1]);
        if constexpr (HasN2) acc_u[2] = inkling_wmma_mma(a2, bu, acc_u[2]);
        sched_barrier0();
    };

    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 x_nxt0{}, x_nxt1{};
        CoopRaw raw_nxt{};
        if (has_next) {
            load_a(kb + 1, x_nxt0, x_nxt1);
            raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        }
        if (do_n2) compute_kk(0, std::true_type{}, std::true_type{});
        else if (do_n1) compute_kk(0, std::true_type{}, std::false_type{});
        else if (do_n0) compute_kk(0, std::false_type{}, std::false_type{});
        if (do_n2) compute_kk(16, std::true_type{}, std::true_type{});
        else if (do_n1) compute_kk(16, std::true_type{}, std::false_type{});
        else if (do_n0) compute_kk(16, std::false_type{}, std::false_type{});
        if (!has_next) break;
        const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
        const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
        lds_sync();
        store_a(x_nxt0, x_nxt1);
        store_b(b_lo, b_hi);
        lds_sync();
    }

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 96) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int row = (blockIdx.x * 4 + wave_m) * 16 + a_lane;
    #pragma unroll
    for (int in = 0; in < 3; ++in) {
        if ((in == 0 && do_n0) || (in == 1 && do_n1) || (in == 2 && do_n2)) {
            const int c_base = (in * 2 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                const int j = (tok < tile_count) ? s_jobs[tok] : -1;
                if (j >= 0) {
                    hidden_f16[size_t(j) * intermediate + row] =
                        static_cast<_Float16>(fast_situ(acc_g[in][i], acc_u[in][i]));
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(256, 8) void expert_wmma_repacked_f16_down_coop96(
        const TileQuant * bank, const _Float16 * hidden_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * output_f16) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok0 = threadIdx.x >> 2;

    alignas(16) __shared__ _Float16 Bs[4][2][16][32];
    alignas(16) __shared__ _Float16 As[96][32];

    int * s_idx = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 96) {
        s_idx[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int raw_r0 = (tok0 < tile_count) ? s_idx[tok0] : -1;
    const int raw_r1 = (tok0 < 32 && 64 + tok0 < tile_count) ? s_idx[64 + tok0] : -1;
    const int safe_r0 = (raw_r0 >= 0) ? raw_r0 : 0;
    const int safe_r1 = (raw_r1 >= 0) ? raw_r1 : 0;
    const _Float16 * const a_ptr0 = hidden_f16 + size_t(safe_r0) * cols + c8 * 8;
    const _Float16 * const a_ptr1 = hidden_f16 + size_t(safe_r1) * cols + c8 * 8;
    const bool valid_r0 = (raw_r0 >= 0);
    const bool valid_r1 = (raw_r1 >= 0);
    const bool has_top32 = (tile_count > 64);
    lds_sync();

    const int a_col0 = (c8 ^ ((tok0 >> 1) & 3)) * 8;
    const int a_col1 = (c8 ^ (((64 + tok0) >> 1) & 3)) * 8;
    auto load_a = [&](int kb, uint4 & x0, uint4 & x1) {
        const size_t k_off = size_t(kb) * 32;
        x0 = valid_r0 ? *reinterpret_cast<const uint4 *>(a_ptr0 + k_off) : uint4{0u, 0u, 0u, 0u};
        if (has_top32 && tok0 < 32) {
            x1 = valid_r1 ? *reinterpret_cast<const uint4 *>(a_ptr1 + k_off) : uint4{0u, 0u, 0u, 0u};
        }
    };
    auto store_a = [&](const uint4 & x0, const uint4 & x1) {
        *reinterpret_cast<uint4 *>(&As[tok0][a_col0]) = x0;
        if (has_top32 && tok0 < 32) {
            *reinterpret_cast<uint4 *>(&As[64 + tok0][a_col1]) = x1;
        }
    };

    const int coop_mt = blockIdx.x * 8 + wave_id;
    const TileQuant * const b_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const uint4 & b_lo, const uint4 & b_hi) {
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_lo]) = b_lo;
        *reinterpret_cast<uint4 *>(&Bs[wave_m][wave_n][a_lane][b_col_hi]) = b_hi;
    };

    {
        uint4 x0{}, x1{};
        load_a(0, x0, x1);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(x0, x1);
        store_b(unpack_coop_b_lo(raw0), unpack_coop_b_hi(raw0));
    }
    lds_sync();

    const int row_a0 = wave_n * 16 + a_lane;
    const int row_a1 = (2 + wave_n) * 16 + a_lane;
    const int row_a2 = (4 + wave_n) * 16 + a_lane;
    const bool do_n0 = (wave_n * 16 < tile_count);
    const bool do_n1 = ((2 + wave_n) * 16 < tile_count);
    const bool do_n2 = ((4 + wave_n) * 16 < tile_count);
    InklingAccumulator acc[2][3]{};

    auto compute_kk = [&](int kk, auto has_n1_tag, auto has_n2_tag) {
        constexpr bool HasN1 = decltype(has_n1_tag)::value;
        constexpr bool HasN2 = decltype(has_n2_tag)::value;
        const auto a0 = inkling_load_frag_swz32(As, row_a0, kk);
        InklingHalfFragment a1{}, a2{};
        if constexpr (HasN1) a1 = inkling_load_frag_swz32(As, row_a1, kk);
        if constexpr (HasN2) a2 = inkling_load_frag_swz32(As, row_a2, kk);
        const auto b0 = inkling_load_frag_swz32(Bs[wave_m][0], a_lane, kk);
        const auto b1 = inkling_load_frag_swz32(Bs[wave_m][1], a_lane, kk);
        sched_barrier0();
        acc[0][0] = inkling_wmma_mma(a0, b0, acc[0][0]);
        if constexpr (HasN1) acc[0][1] = inkling_wmma_mma(a1, b0, acc[0][1]);
        if constexpr (HasN2) acc[0][2] = inkling_wmma_mma(a2, b0, acc[0][2]);
        sched_barrier0();
        acc[1][0] = inkling_wmma_mma(a0, b1, acc[1][0]);
        if constexpr (HasN1) acc[1][1] = inkling_wmma_mma(a1, b1, acc[1][1]);
        if constexpr (HasN2) acc[1][2] = inkling_wmma_mma(a2, b1, acc[1][2]);
        sched_barrier0();
    };

    #pragma nounroll
    for (int kb = 0; ; ++kb) {
        const bool has_next = (kb + 1 < k_blocks);
        uint4 x_nxt0{}, x_nxt1{};
        CoopRaw raw_nxt{};
        if (has_next) {
            load_a(kb + 1, x_nxt0, x_nxt1);
            raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        }
        if (do_n2) compute_kk(0, std::true_type{}, std::true_type{});
        else if (do_n1) compute_kk(0, std::true_type{}, std::false_type{});
        else if (do_n0) compute_kk(0, std::false_type{}, std::false_type{});
        if (do_n2) compute_kk(16, std::true_type{}, std::true_type{});
        else if (do_n1) compute_kk(16, std::true_type{}, std::false_type{});
        else if (do_n0) compute_kk(16, std::false_type{}, std::false_type{});
        if (!has_next) break;
        const uint4 b_lo = unpack_coop_b_lo(raw_nxt);
        const uint4 b_hi = unpack_coop_b_hi(raw_nxt);
        lds_sync();
        store_a(x_nxt0, x_nxt1);
        store_b(b_lo, b_hi);
        lds_sync();
    }

    lds_sync();
    int * s_jobs = reinterpret_cast<int *>(&As[0][0]);
    if (threadIdx.x < 96) {
        s_jobs[threadIdx.x] = (threadIdx.x < tile_count)
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int row_base = (blockIdx.x * 8 + wave_m * 2) * 16 + a_lane;
    #pragma unroll
    for (int in = 0; in < 3; ++in) {
        if ((in == 0 && do_n0) || (in == 1 && do_n1) || (in == 2 && do_n2)) {
            const int c_base = (in * 2 + wave_n) * 16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok = c_base + 2 * i + half_wave;
                const int j = (tok < tile_count) ? s_jobs[tok] : -1;
                if (j >= 0) {
                    #pragma unroll
                    for (int bm = 0; bm < 2; ++bm) {
                        output_f16[size_t(j) * rows + row_base + bm * 16] = static_cast<_Float16>(acc[bm][in][i]);
                    }
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(128, 8) void expert_wmma_repacked_f16_gate_coop32(
        const TileQuant * bank, const _Float16 * input_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * hidden_f16,
        const float * exp_scale = nullptr, const uint32_t * exp_off = nullptr) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[32];
    __shared__ int tile_in_rows[32];
    alignas(16) __shared__ _Float16 As[2][32][32];
    alignas(16) __shared__ _Float16 Bs[2][2][2][16][32];

    if (threadIdx.x < 32) {
        const int job = threadIdx.x < tile_count
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        tile_jobs[threadIdx.x] = job;
        tile_in_rows[threadIdx.x] = job >= 0 ? job / routes : -1;
    }
    lds_sync();

    const int raw_row = tile_in_rows[tok_g];
    const bool valid_a = (raw_row >= 0);
    const _Float16 * const a_ptr = input_f16 + size_t(valid_a ? raw_row : 0) * cols + c8 * 8;
    const int a_col = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb) {
        return valid_a ? *reinterpret_cast<const uint4 *>(a_ptr + size_t(kb) * 32) : uint4{0u, 0u, 0u, 0u};
    };
    auto store_a = [&](int buf, uint4 x) {
        *reinterpret_cast<uint4 *>(&As[buf][tok_g][a_col]) = x;
    };

    const int coop_mt = blockIdx.x * 2 + wave_m;
    const TileQuant * const b_tiles = bank
        + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks
        + (readfirst_i(wave_n) ? up_tile_offset : 0);
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](int buf, const CoopRaw & raw) {
        *reinterpret_cast<uint4 *>(&Bs[buf][wave_m][wave_n][a_lane][b_col_lo]) = unpack_coop_b_lo(raw);
        *reinterpret_cast<uint4 *>(&Bs[buf][wave_m][wave_n][a_lane][b_col_hi]) = unpack_coop_b_hi(raw);
    };

    {
        const uint4 x0 = load_a(0);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(0, x0);
        store_b(0, raw0);
    }
    lds_sync();

    const int c_base0 = wave_n * 16;
    const bool active_n = (wave_n == 0) || (tile_count > 16);
    InklingAccumulator acc_g{};
    InklingAccumulator acc_u{};

    auto compute_tile = [&](int buf) {
        if (!active_n) return;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a0 = inkling_load_frag_swz32(As[buf], c_base0 + a_lane, kk);
            const auto bg = inkling_load_frag_swz32(Bs[buf][wave_m][0], a_lane, kk);
            const auto bu = inkling_load_frag_swz32(Bs[buf][wave_m][1], a_lane, kk);
            acc_g = inkling_wmma_mma(a0, bg, acc_g);
            acc_u = inkling_wmma_mma(a0, bu, acc_u);
        }
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        const uint4 x_nxt = load_a(kb + 1);
        const CoopRaw raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        compute_tile(buf);
        const int nxt = buf ^ 1;
        store_a(nxt, x_nxt);
        store_b(nxt, raw_nxt);
        lds_sync();
        buf = nxt;
    }
    compute_tile(buf);

    if (!active_n) return;
    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int slot_base = exp_off ? (readfirst_i(int(exp_off[tile_expert])) + tile_first) : 0;
    const int row = (blockIdx.x * 2 + wave_m) * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok = c_base0 + 2 * i + half_wave;
        const int j = (tok < tile_count) ? (exp_off ? (slot_base + tok) : tile_jobs[tok]) : -1;
        if (j >= 0) {
            if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                hidden_f16[size_t(j) * intermediate + row] =
                    static_cast<_Float16>(fast_situ(acc_g[i] * es, acc_u[i] * es));
            } else {
                hidden_f16[size_t(j) * intermediate + row] =
                    static_cast<_Float16>(fast_situ(acc_g[i], acc_u[i]));
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(128, 8) void expert_wmma_repacked_f16_down_coop32(
        const TileQuant * bank, const _Float16 * hidden_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * output_f16,
        const float * exp_scale = nullptr, const uint32_t * exp_off = nullptr) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int wave_m = wave_id >> 1;
    const int wave_n = wave_id & 1;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[32];
    alignas(16) __shared__ _Float16 As[2][32][32];
    alignas(16) __shared__ _Float16 Bs[2][2][2][16][32];

    if (threadIdx.x < 32) {
        tile_jobs[threadIdx.x] = threadIdx.x < tile_count
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const int slot_base = exp_off ? (readfirst_i(int(exp_off[tile_expert])) + tile_first) : 0;
    const int raw_job = exp_off ? ((tok_g < tile_count) ? (slot_base + tok_g) : -1) : tile_jobs[tok_g];
    const bool valid_a = (raw_job >= 0);
    const _Float16 * const a_ptr = hidden_f16 + size_t(valid_a ? raw_job : 0) * cols + c8 * 8;
    const int a_col = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb) {
        return valid_a ? *reinterpret_cast<const uint4 *>(a_ptr + size_t(kb) * 32) : uint4{0u, 0u, 0u, 0u};
    };
    auto store_a = [&](int buf, uint4 x) {
        *reinterpret_cast<uint4 *>(&As[buf][tok_g][a_col]) = x;
    };

    const int coop_mt = blockIdx.x * 4 + wave_id;
    const TileQuant * const b_tiles = bank + (size_t(tile_expert) * m_tiles_total + readfirst_i(coop_mt)) * k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](int buf, const CoopRaw & raw) {
        *reinterpret_cast<uint4 *>(&Bs[buf][wave_m][wave_n][a_lane][b_col_lo]) = unpack_coop_b_lo(raw);
        *reinterpret_cast<uint4 *>(&Bs[buf][wave_m][wave_n][a_lane][b_col_hi]) = unpack_coop_b_hi(raw);
    };

    {
        const uint4 x0 = load_a(0);
        const CoopRaw raw0 = load_coop_b(b_tiles[0], a_lane, half_wave);
        store_a(0, x0);
        store_b(0, raw0);
    }
    lds_sync();

    const int c_base0 = wave_n * 16;
    const bool active_n = (wave_n == 0) || (tile_count > 16);
    InklingAccumulator acc[2]{};

    auto compute_tile = [&](int buf) {
        if (!active_n) return;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a0 = inkling_load_frag_swz32(As[buf], c_base0 + a_lane, kk);
            const auto b0 = inkling_load_frag_swz32(Bs[buf][wave_m][0], a_lane, kk);
            const auto b1 = inkling_load_frag_swz32(Bs[buf][wave_m][1], a_lane, kk);
            acc[0] = inkling_wmma_mma(a0, b0, acc[0]);
            acc[1] = inkling_wmma_mma(a0, b1, acc[1]);
        }
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        const uint4 x_nxt = load_a(kb + 1);
        const CoopRaw raw_nxt = load_coop_b(b_tiles[kb + 1], a_lane, half_wave);
        compute_tile(buf);
        const int nxt = buf ^ 1;
        store_a(nxt, x_nxt);
        store_b(nxt, raw_nxt);
        lds_sync();
        buf = nxt;
    }
    compute_tile(buf);

    if (!active_n) return;
    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = (blockIdx.x * 4 + wave_m * 2) * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok = c_base0 + 2 * i + half_wave;
        const int j = (tok < tile_count) ? tile_jobs[tok] : -1;
        if (j >= 0) {
            #pragma unroll
            for (int bm = 0; bm < 2; ++bm) {
                if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                    output_f16[size_t(j) * rows + row_base + bm * 16] = static_cast<_Float16>(acc[bm][i] * es);
                } else {
                    output_f16[size_t(j) * rows + row_base + bm * 16] = static_cast<_Float16>(acc[bm][i]);
                }
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(128, 6) void expert_wmma_repacked_f16_gate_coop16(
        const TileQuant * bank, const _Float16 * input_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * hidden_f16,
        const float * exp_scale = nullptr) {
    constexpr int cols = width;
    constexpr int matrix_rows = 2 * intermediate;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = matrix_rows / 16;
    constexpr int up_tile_offset = (intermediate / 16) * k_blocks;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[16];
    __shared__ int tile_in_rows[16];
    alignas(16) __shared__ _Float16 As[2][16][32];
    alignas(16) __shared__ _Float16 Bs[4][2][16][32];

    if (threadIdx.x < 16) {
        const int job = threadIdx.x < tile_count
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
        tile_jobs[threadIdx.x] = job;
        tile_in_rows[threadIdx.x] = job >= 0 ? job / routes : -1;
    }
    lds_sync();

    const bool is_a_loader = (threadIdx.x < 64);
    const int raw_row = is_a_loader ? tile_in_rows[tok_g] : -1;
    const bool valid_a = (raw_row >= 0);
    const _Float16 * const a_ptr = input_f16 + size_t(valid_a ? raw_row : 0) * cols + c8 * 8;
    const int a_col = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb) {
        return valid_a ? *reinterpret_cast<const uint4 *>(a_ptr + size_t(kb) * 32) : uint4{0u, 0u, 0u, 0u};
    };
    auto store_a = [&](int buf, uint4 x) {
        if (is_a_loader) *reinterpret_cast<uint4 *>(&As[buf][tok_g][a_col]) = x;
    };

    const int coop_mt = readfirst_i(blockIdx.x * 4 + wave_id);
    const TileQuant * const g_tiles = bank
        + (size_t(tile_expert) * m_tiles_total + coop_mt) * k_blocks;
    const TileQuant * const u_tiles = g_tiles + up_tile_offset;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const CoopRaw & rg, const CoopRaw & ru) {
        *reinterpret_cast<uint4 *>(&Bs[wave_id][0][a_lane][b_col_lo]) = unpack_coop_b_lo(rg);
        *reinterpret_cast<uint4 *>(&Bs[wave_id][0][a_lane][b_col_hi]) = unpack_coop_b_hi(rg);
        *reinterpret_cast<uint4 *>(&Bs[wave_id][1][a_lane][b_col_lo]) = unpack_coop_b_lo(ru);
        *reinterpret_cast<uint4 *>(&Bs[wave_id][1][a_lane][b_col_hi]) = unpack_coop_b_hi(ru);
    };

    {
        const uint4 x0 = load_a(0);
        const CoopRaw rg0 = load_coop_b(g_tiles[0], a_lane, half_wave);
        const CoopRaw ru0 = load_coop_b(u_tiles[0], a_lane, half_wave);
        store_a(0, x0);
        store_b(rg0, ru0);
    }
    lds_sync();

    InklingAccumulator acc_g{};
    InklingAccumulator acc_u{};
    auto compute_tile = [&](int buf) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a0 = inkling_load_frag_swz32(As[buf], a_lane, kk);
            const auto bg = inkling_load_frag_swz32(Bs[wave_id][0], a_lane, kk);
            const auto bu = inkling_load_frag_swz32(Bs[wave_id][1], a_lane, kk);
            acc_g = inkling_wmma_mma(a0, bg, acc_g);
            acc_u = inkling_wmma_mma(a0, bu, acc_u);
        }
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        const uint4 x_nxt = load_a(kb + 1);
        const CoopRaw rg_nxt = load_coop_b(g_tiles[kb + 1], a_lane, half_wave);
        const CoopRaw ru_nxt = load_coop_b(u_tiles[kb + 1], a_lane, half_wave);
        compute_tile(buf);
        const int nxt = buf ^ 1;
        store_a(nxt, x_nxt);
        store_b(rg_nxt, ru_nxt);
        lds_sync();
        buf = nxt;
    }
    compute_tile(buf);

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row = coop_mt * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok = 2 * i + half_wave;
        const int j = (tok < tile_count) ? tile_jobs[tok] : -1;
        if (j >= 0) {
            if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                hidden_f16[size_t(j) * intermediate + row] =
                    static_cast<_Float16>(fast_situ(acc_g[i] * es, acc_u[i] * es));
            } else {
                hidden_f16[size_t(j) * intermediate + row] =
                    static_cast<_Float16>(fast_situ(acc_g[i], acc_u[i]));
            }
        }
    }
}

template<class TileQuant>
__global__ __launch_bounds__(128, 6) void expert_wmma_repacked_f16_down_coop16(
        const TileQuant * bank, const _Float16 * hidden_f16, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, _Float16 * output_f16,
        const float * exp_scale = nullptr) {
    constexpr int cols = intermediate;
    constexpr int rows = width;
    constexpr int k_blocks = cols / 32;
    constexpr int m_tiles_total = width / 16;

    const ExpertTile tile = tiles[blockIdx.y];
    const int tile_expert = readfirst_i(tile.expert);
    if (tile_expert < 0) return;
    const int tile_count = readfirst_i(tile.count);
    const int tile_first = readfirst_i(tile.first_job);

    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int c8 = threadIdx.x & 3;
    const int tok_g = threadIdx.x >> 2;

    __shared__ int tile_jobs[16];
    alignas(16) __shared__ _Float16 As[2][16][32];
    alignas(16) __shared__ _Float16 Bs[4][2][16][32];

    if (threadIdx.x < 16) {
        tile_jobs[threadIdx.x] = threadIdx.x < tile_count
            ? expert_jobs[size_t(tile_expert) * tokens + tile_first + threadIdx.x] : -1;
    }
    lds_sync();

    const bool is_a_loader = (threadIdx.x < 64);
    const int raw_job = is_a_loader ? tile_jobs[tok_g] : -1;
    const bool valid_a = (raw_job >= 0);
    const _Float16 * const a_ptr = hidden_f16 + size_t(valid_a ? raw_job : 0) * cols + c8 * 8;
    const int a_col = (c8 ^ ((tok_g >> 1) & 3)) * 8;
    auto load_a = [&](int kb) {
        return valid_a ? *reinterpret_cast<const uint4 *>(a_ptr + size_t(kb) * 32) : uint4{0u, 0u, 0u, 0u};
    };
    auto store_a = [&](int buf, uint4 x) {
        if (is_a_loader) *reinterpret_cast<uint4 *>(&As[buf][tok_g][a_col]) = x;
    };

    const int mt0 = readfirst_i(blockIdx.x * 8 + wave_id * 2);
    const TileQuant * const b0_tiles = bank + (size_t(tile_expert) * m_tiles_total + mt0) * k_blocks;
    const TileQuant * const b1_tiles = b0_tiles + k_blocks;
    using CoopRaw = typename TileCoopRawSelector<TileQuant>::type;
    const int b_swz = (a_lane >> 1) & 3;
    const int b_col_lo = (coop_b_c8_lo(CoopRaw{}, half_wave) ^ b_swz) * 8;
    const int b_col_hi = (coop_b_c8_hi(CoopRaw{}, half_wave) ^ b_swz) * 8;
    auto store_b = [&](const CoopRaw & r0, const CoopRaw & r1) {
        *reinterpret_cast<uint4 *>(&Bs[wave_id][0][a_lane][b_col_lo]) = unpack_coop_b_lo(r0);
        *reinterpret_cast<uint4 *>(&Bs[wave_id][0][a_lane][b_col_hi]) = unpack_coop_b_hi(r0);
        *reinterpret_cast<uint4 *>(&Bs[wave_id][1][a_lane][b_col_lo]) = unpack_coop_b_lo(r1);
        *reinterpret_cast<uint4 *>(&Bs[wave_id][1][a_lane][b_col_hi]) = unpack_coop_b_hi(r1);
    };

    {
        const uint4 x0 = load_a(0);
        const CoopRaw r0 = load_coop_b(b0_tiles[0], a_lane, half_wave);
        const CoopRaw r1 = load_coop_b(b1_tiles[0], a_lane, half_wave);
        store_a(0, x0);
        store_b(r0, r1);
    }
    lds_sync();

    InklingAccumulator acc[2]{};
    auto compute_tile = [&](int buf) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const auto a0 = inkling_load_frag_swz32(As[buf], a_lane, kk);
            const auto b0 = inkling_load_frag_swz32(Bs[wave_id][0], a_lane, kk);
            const auto b1 = inkling_load_frag_swz32(Bs[wave_id][1], a_lane, kk);
            acc[0] = inkling_wmma_mma(a0, b0, acc[0]);
            acc[1] = inkling_wmma_mma(a0, b1, acc[1]);
        }
    };

    int buf = 0;
    #pragma nounroll
    for (int kb = 0; kb + 1 < k_blocks; ++kb) {
        const uint4 x_nxt = load_a(kb + 1);
        const CoopRaw r0_nxt = load_coop_b(b0_tiles[kb + 1], a_lane, half_wave);
        const CoopRaw r1_nxt = load_coop_b(b1_tiles[kb + 1], a_lane, half_wave);
        compute_tile(buf);
        const int nxt = buf ^ 1;
        store_a(nxt, x_nxt);
        store_b(r0_nxt, r1_nxt);
        lds_sync();
        buf = nxt;
    }
    compute_tile(buf);

    const float es = (std::is_same_v<TileQuant, NVFP4Tile16> && exp_scale) ? readfirst_f(exp_scale[tile_expert]) : 1.0f;
    const int row_base = mt0 * 16 + a_lane;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok = 2 * i + half_wave;
        const int j = (tok < tile_count) ? tile_jobs[tok] : -1;
        if (j >= 0) {
            #pragma unroll
            for (int bm = 0; bm < 2; ++bm) {
                if constexpr (std::is_same_v<TileQuant, NVFP4Tile16>) {
                    output_f16[size_t(j) * rows + row_base + bm * 16] = static_cast<_Float16>(acc[bm][i] * es);
                } else {
                    output_f16[size_t(j) * rows + row_base + bm * 16] = static_cast<_Float16>(acc[bm][i]);
                }
            }
        }
    }
}

template<class Quant, bool gate>
__global__ __launch_bounds__(128) void expert_wmma_tiled(
        const Quant * bank, const float * input, int tokens,
        const int * expert_jobs, const ExpertTile * tiles, float * output) {
    constexpr int rows = gate ? intermediate : width;
    constexpr int cols = gate ? width : intermediate;
    constexpr int matrix_rows = gate ? 2 * intermediate : width;
    constexpr int k_blocks = cols / 32;
    const ExpertTile tile = tiles[blockIdx.y];
    if (tile.expert < 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int a_lane = lane & 15;
    const int half_wave = lane >> 4;
    const int m_base = blockIdx.x * 64;
    const bool two_halves = tile.count > 16;

    __shared__ int tile_jobs[32];
    __shared__ int tile_in_rows[32];
    alignas(16) __shared__ _Float16 As[64][40];
    alignas(16) __shared__ _Float16 Bs[32][40];

    if (threadIdx.x < 32) {
        const int job = threadIdx.x < tile.count
            ? expert_jobs[size_t(tile.expert) * tokens + tile.first_job + threadIdx.x] : -1;
        tile_jobs[threadIdx.x] = job;
        tile_in_rows[threadIdx.x] = job >= 0 ? (gate ? job / routes : job) : -1;
    }
    __syncthreads();

    InklingAccumulator acc0{}, acc1{}, up0{}, up1{};
    const Quant * expert_w = bank + (size_t(tile.expert) * matrix_rows + m_base) * k_blocks;

    for (int kb = 0; kb < k_blocks; ++kb) {
        {
            float xv[4]{};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int in_row = tile_in_rows[wave_id + u * 4];
                if (in_row >= 0) xv[u] = input[size_t(in_row) * cols + kb * 32 + lane];
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                Bs[wave_id + u * 4][lane] = static_cast<_Float16>(xv[u]);
            }
        }
        if (two_halves) {
            float xv[4]{};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int in_row = tile_in_rows[16 + wave_id + u * 4];
                if (in_row >= 0) xv[u] = input[size_t(in_row) * cols + kb * 32 + lane];
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                Bs[16 + wave_id + u * 4][lane] = static_cast<_Float16>(xv[u]);
            }
        }
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            __half sc[4];
            uint8_t raw[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r = blk * 16 + wave_id + u * 4;
                load_raw(expert_w[size_t(r) * k_blocks + kb], lane, sc[u], raw[u]);
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int r = blk * 16 + wave_id + u * 4;
                const float w = std::is_same_v<Quant, IQ4NL>
                    ? decode_raw_iq4(sc[u], raw[u], lane) : decode_raw_q8(sc[u], raw[u]);
                As[r][lane] = static_cast<_Float16>(w);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const auto a = inkling_load_frag(&As[wave_id * 16 + a_lane][ks]);
            const auto b0 = inkling_load_frag(&Bs[a_lane][ks]);
            acc0 = inkling_wmma_mma(a, b0, acc0);
            if (two_halves) {
                const auto b1 = inkling_load_frag(&Bs[16 + a_lane][ks]);
                acc1 = inkling_wmma_mma(a, b1, acc1);
            }
        }

        if constexpr (gate) {
            __syncthreads();
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                __half sc[4];
                uint8_t raw[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = blk * 16 + wave_id + u * 4;
                    load_raw(expert_w[size_t(intermediate + r) * k_blocks + kb], lane, sc[u], raw[u]);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = blk * 16 + wave_id + u * 4;
                    const float w = std::is_same_v<Quant, IQ4NL>
                        ? decode_raw_iq4(sc[u], raw[u], lane) : decode_raw_q8(sc[u], raw[u]);
                    As[r][lane] = static_cast<_Float16>(w);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                const auto a = inkling_load_frag(&As[wave_id * 16 + a_lane][ks]);
                const auto b0 = inkling_load_frag(&Bs[a_lane][ks]);
                up0 = inkling_wmma_mma(a, b0, up0);
                if (two_halves) {
                    const auto b1 = inkling_load_frag(&Bs[16 + a_lane][ks]);
                    up1 = inkling_wmma_mma(a, b1, up1);
                }
            }
        }
        __syncthreads();
    }

    if (a_lane < tile.count) {
        const int j0 = tile_jobs[a_lane];
        if (j0 >= 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m_base + wave_id * 16 + 2 * i + half_wave;
                output[size_t(j0) * rows + row] = gate ? situ(acc0[i], up0[i]) : acc0[i];
            }
        }
    }
    if (two_halves && 16 + a_lane < tile.count) {
        const int j1 = tile_jobs[16 + a_lane];
        if (j1 >= 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m_base + wave_id * 16 + 2 * i + half_wave;
                output[size_t(j1) * rows + row] = gate ? situ(acc1[i], up1[i]) : acc1[i];
            }
        }
    }
}

template<class Quant, int capacity>
int launch_experts(const void * gate_up, const void * down, const float * input,
        const ExpertGroup * groups, int group_count, int tokens, float * activations,
        float * contributions, const float * coefficients, float * output, hipStream_t stream,
        const inkling_moe_markers * markers = nullptr) {
    const int job_count = tokens * routes;
    if constexpr (QuantTraits<Quant>::repacked) {
        hipLaunchKernelGGL((expert_project_tile16<Quant, capacity, true>),
            dim3(intermediate / 16, group_count), dim3(128), 0, stream,
            static_cast<const Quant *>(gate_up), input, activations, groups, job_count);
    } else {
        hipLaunchKernelGGL((expert_project<Quant, capacity, true>),
            dim3(intermediate / rows_per_block, group_count), dim3(128), 0, stream,
            static_cast<const Quant *>(gate_up), input, activations, groups, job_count);
    }
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        return int(status);
    }
    if (markers) {
        status = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream);
        if (status != hipSuccess) return int(status);
    }
    if constexpr (QuantTraits<Quant>::repacked) {
        hipLaunchKernelGGL((expert_project_tile16<Quant, capacity, false>),
            dim3(width / 16, group_count), dim3(128), 0, stream,
            static_cast<const Quant *>(down), activations, contributions, groups, job_count);
    } else {
        hipLaunchKernelGGL((expert_project<Quant, capacity, false>),
            dim3(width / rows_per_block, group_count), dim3(128), 0, stream,
            static_cast<const Quant *>(down), activations, contributions, groups, job_count);
    }
    status = hipGetLastError();
    if (status != hipSuccess) {
        return int(status);
    }
    if (markers) {
        status = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream);
        if (status != hipSuccess) return int(status);
    }
    hipLaunchKernelGGL(reduce_routes, dim3((width / 4 + 127) / 128, tokens), dim3(128), 0, stream,
        contributions, coefficients, output);
    return int(hipGetLastError());
}

template<class Quant>
static int hybrid_experts(const void * gate_up, const void * down, const float * input, int tokens,
        const int * jobs, const ExpertGroup * simd_groups, int simd_cap, const ExpertTile * wmma_tiles,
        int wmma_cap, float * hidden, float * parts, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    const int job_count = tokens * routes;
    if (simd_cap > 0) {
        hipLaunchKernelGGL((expert_project<Quant, 4, true>),
            dim3(intermediate / rows_per_block, simd_cap), dim3(128), 0, stream,
            static_cast<const Quant *>(gate_up), input, hidden, simd_groups, job_count);
        if (const int error = hipGetLastError()) return error;
    }
    if (wmma_cap > 0) {
        expert_wmma_tiled<Quant, true><<<dim3(intermediate / 64, wmma_cap), 128, 0, stream>>>(
            static_cast<const Quant *>(gate_up), input, tokens, jobs, wmma_tiles, hidden);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (simd_cap > 0) {
        hipLaunchKernelGGL((expert_project<Quant, 4, false>),
            dim3(width / rows_per_block, simd_cap), dim3(128), 0, stream,
            static_cast<const Quant *>(down), hidden, parts, simd_groups, job_count);
        if (const int error = hipGetLastError()) return error;
    }
    if (wmma_cap > 0) {
        expert_wmma_tiled<Quant, false><<<dim3(width / 64, wmma_cap), 128, 0, stream>>>(
            static_cast<const Quant *>(down), hidden, tokens, jobs, wmma_tiles, parts);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    reduce_routes<<<dim3((width / 4 + 127) / 128, tokens), 128, 0, stream>>>(parts, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts(const void * gate_up, const void * down, const float * input, int tokens,
        const int * jobs, const ExpertGroup * simd_groups, int simd_cap, const ExpertTile * wmma_tiles,
        int wmma_cap, int tile_n, float * hidden, float * parts, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    const int job_count = tokens * routes;
    if (simd_cap > 0) {
        hipLaunchKernelGGL((expert_project_tile16<TileQuant, 4, true>),
            dim3(intermediate / 16, simd_cap), dim3(128), 0, stream,
            static_cast<const TileQuant *>(gate_up), input, hidden, simd_groups, job_count);
        if (const int error = hipGetLastError()) return error;
    }
    if (wmma_cap > 0) {
        if (tile_n == 64) {
            expert_wmma_repacked<TileQuant, true, 64><<<dim3(intermediate / 64, wmma_cap), 128, 0, stream>>>(
                static_cast<const TileQuant *>(gate_up), input, tokens, jobs, wmma_tiles, hidden);
        } else {
            expert_wmma_repacked<TileQuant, true, 32><<<dim3(intermediate / 64, wmma_cap), 128, 0, stream>>>(
                static_cast<const TileQuant *>(gate_up), input, tokens, jobs, wmma_tiles, hidden);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (simd_cap > 0) {
        hipLaunchKernelGGL((expert_project_tile16<TileQuant, 4, false>),
            dim3(width / 16, simd_cap), dim3(128), 0, stream,
            static_cast<const TileQuant *>(down), hidden, parts, simd_groups, job_count);
        if (const int error = hipGetLastError()) return error;
    }
    if (wmma_cap > 0) {
        if (tile_n == 64) {
            expert_wmma_repacked<TileQuant, false, 64><<<dim3(width / 64, wmma_cap), 128, 0, stream>>>(
                static_cast<const TileQuant *>(down), hidden, tokens, jobs, wmma_tiles, parts);
        } else {
            expert_wmma_repacked<TileQuant, false, 32><<<dim3(width / 64, wmma_cap), 128, 0, stream>>>(
                static_cast<const TileQuant *>(down), hidden, tokens, jobs, wmma_tiles, parts);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    reduce_routes<<<dim3((width / 4 + 127) / 128, tokens), 128, 0, stream>>>(parts, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * wmma_tiles, int wmma_cap, int tile_n,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    if (wmma_cap > 0) {
        if constexpr (!std::is_same_v<GateQuant, NVFP4Tile16> && !std::is_same_v<GateQuant, Q5KTile16>) {
            if (tile_n == 64) {
                expert_wmma_repacked_f16_gate<GateQuant, 64><<<dim3(intermediate / 64, wmma_cap), 128, 0, stream>>>(
                    static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, wmma_tiles, hidden_f16);
            } else {
                expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, wmma_cap), 128, 0, stream>>>(
                    static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, wmma_tiles, hidden_f16, gate_up_scale);
            }
        } else {
            expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, wmma_cap), 128, 0, stream>>>(
                static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, wmma_tiles, hidden_f16, gate_up_scale);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (wmma_cap > 0) {
        if constexpr (!std::is_same_v<DownQuant, NVFP4Tile16> && !std::is_same_v<DownQuant, Q5KTile16>) {
            if (tile_n == 64) {
                expert_wmma_repacked_f16_down<DownQuant, 64><<<dim3(width / 128, wmma_cap), 128, 0, stream>>>(
                    static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, wmma_tiles, parts_f16);
            } else {
                expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, wmma_cap), 128, 0, stream>>>(
                    static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, wmma_tiles, parts_f16, down_scale);
            }
        } else {
            expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, wmma_cap), 128, 0, stream>>>(
                static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, wmma_tiles, parts_f16, down_scale);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts_f16_dual(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles128, int cap128,
        const ExpertTile * tiles64, int cap64, _Float16 * hidden_f16, _Float16 * parts_f16,
        const float * coefficients, float * output, const inkling_moe_markers * markers,
        hipStream_t stream) {
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 128><<<dim3(intermediate / 64, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 64><<<dim3(intermediate / 64, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles64, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 128><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 64><<<dim3(width / 128, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles64, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts_f16_unified(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles, int cap,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    if (cap > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 128><<<dim3(intermediate / 64, cap), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 128><<<dim3(width / 128, cap), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts_f16_tri(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles128, int cap128,
        const ExpertTile * tiles64, int cap64, const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 128><<<dim3(intermediate / 64, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 64><<<dim3(intermediate / 64, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles64, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<TileQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 128><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 64><<<dim3(width / 128, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles64, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<TileQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16_tri_192(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles192, int cap192,
        const ExpertTile * tiles128, int cap128, const ExpertTile * tiles64, int cap64,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    if (cap192 > 0) {
        expert_wmma_repacked_f16_gate_coop<GateQuant, 192><<<dim3(intermediate / 64, cap192), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles192, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_coop<GateQuant, 128><<<dim3(intermediate / 64, cap128), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_gate_coop<GateQuant, 64><<<dim3(intermediate / 64, cap64), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles64, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap192 > 0) {
        expert_wmma_repacked_f16_down_coop<DownQuant, 192><<<dim3(width / 128, cap192), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles192, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_coop<DownQuant, 128><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_down_coop<DownQuant, 64><<<dim3(width / 128, cap64), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles64, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16_lpt256(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles256, int cap256,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    static const int use_opsel = read_env_int_exp("INKLING_MOE_OPSEL_F16", 0, 0, 1);
    if (cap256 > 0) {
        if (use_opsel) {
            expert_wmma_repacked_f16_gate_coop256<GateQuant, true><<<dim3(intermediate / 64, cap256), 256, 0, stream>>>(
                static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles256, hidden_f16, gate_up_scale);
        } else {
            expert_wmma_repacked_f16_gate_coop256<GateQuant, false><<<dim3(intermediate / 64, cap256), 256, 0, stream>>>(
                static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles256, hidden_f16, gate_up_scale);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap256 > 0) {
        if (use_opsel) {
            expert_wmma_repacked_f16_down_coop256<DownQuant, true><<<dim3(width / 128, cap256), 256, 0, stream>>>(
                static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles256, parts_f16, down_scale);
        } else {
            expert_wmma_repacked_f16_down_coop256<DownQuant, false><<<dim3(width / 128, cap256), 256, 0, stream>>>(
                static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles256, parts_f16, down_scale);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16_quad256(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs,
        const ExpertTile * tiles256, int cap256, const ExpertTile * tiles192, int cap192,
        const ExpertTile * tiles128, int cap128, const ExpertTile * tiles64, int cap64,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    static const int use_opsel = read_env_int_exp("INKLING_MOE_OPSEL_F16", 0, 0, 1);
    if (cap256 > 0) {
        if (use_opsel) {
            expert_wmma_repacked_f16_gate_coop256<GateQuant, true><<<dim3(intermediate / 64, cap256), 256, 0, stream>>>(
                static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles256, hidden_f16, gate_up_scale);
        } else {
            expert_wmma_repacked_f16_gate_coop_clean<GateQuant, 256><<<dim3(intermediate / 64, cap256), 256, 0, stream>>>(
                static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles256, hidden_f16, gate_up_scale);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (cap192 > 0) {
        expert_wmma_repacked_f16_gate_coop_clean<GateQuant, 192><<<dim3(intermediate / 64, cap192), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles192, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_coop_clean<GateQuant, 128><<<dim3(intermediate / 64, cap128), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_gate_m128_n64<GateQuant><<<dim3(intermediate / 128, cap64), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles64, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap256 > 0) {
        if (use_opsel) {
            expert_wmma_repacked_f16_down_coop256<DownQuant, true><<<dim3(width / 128, cap256), 256, 0, stream>>>(
                static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles256, parts_f16, down_scale);
        } else {
            expert_wmma_repacked_f16_down_coop_clean<DownQuant, 256><<<dim3(width / 128, cap256), 256, 0, stream>>>(
                static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles256, parts_f16, down_scale);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (cap192 > 0) {
        expert_wmma_repacked_f16_down_coop_clean<DownQuant, 192><<<dim3(width / 128, cap192), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles192, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_coop_clean<DownQuant, 128><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_down_m256_n64<DownQuant><<<dim3(width / 256, cap64), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles64, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16_dyn192(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles192, int cap192,
        const ExpertTile * tiles32, int cap32, uint32_t * dyn_meta,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    const uint32_t * exp_off = dyn_meta + 4;
    // LPT-sorted static 192 (V<=192, 4 blks/WGP, Priv=0!) + do_n2/do_n1/do_n0 + compact 32 tail
    if (cap192 > 0) {
        expert_wmma_repacked_f16_gate_coop<GateQuant, 192, true><<<dim3(intermediate / 64, cap192), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles192, hidden_f16, gate_up_scale, exp_off);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16, gate_up_scale, exp_off);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap192 > 0) {
        expert_wmma_repacked_f16_down_coop<DownQuant, 192, true><<<dim3(width / 128, cap192), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles192, parts_f16, down_scale, exp_off);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16, down_scale, exp_off);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16_duo192(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles192, int cap192,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    if (cap192 > 0) {
        expert_wmma_repacked_f16_gate_coop<GateQuant, 192><<<dim3(intermediate / 64, cap192), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles192, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap192 > 0) {
        expert_wmma_repacked_f16_down_coop<DownQuant, 192><<<dim3(width / 128, cap192), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles192, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16_duo(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles128, int cap128,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_coop<GateQuant, 128><<<dim3(intermediate / 64, cap128), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_coop<DownQuant, 128><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class GateQuant, class DownQuant = GateQuant>
static int repacked_experts_f16_duo16(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles128, int cap128,
        const ExpertTile * tiles32, int cap32, const ExpertTile * tiles16, int cap16,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_coop<GateQuant, 128><<<dim3(intermediate / 64, cap128), 256, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<GateQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap16 > 0) {
        expert_wmma_repacked_f16_gate_coop16<GateQuant><<<dim3(intermediate / 64, cap16), 128, 0, stream>>>(
            static_cast<const GateQuant *>(gate_up), act_f16, tokens, jobs, tiles16, hidden_f16, gate_up_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_coop<DownQuant, 128><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<DownQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap16 > 0) {
        expert_wmma_repacked_f16_down_coop16<DownQuant><<<dim3(width / 128, cap16), 128, 0, stream>>>(
            static_cast<const DownQuant *>(down), hidden_f16, tokens, jobs, tiles16, parts_f16, down_scale);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts_f16_quad(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles128, int cap128,
        const ExpertTile * tiles96, int cap96, const ExpertTile * tiles64, int cap64,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 128><<<dim3(intermediate / 64, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap96 > 0) {
        expert_wmma_repacked_f16_gate_coop96<TileQuant><<<dim3(intermediate / 64, cap96), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles96, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 64><<<dim3(intermediate / 64, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles64, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<TileQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 128><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap96 > 0) {
        expert_wmma_repacked_f16_down_coop96<TileQuant><<<dim3(width / 128, cap96), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles96, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 64><<<dim3(width / 128, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles64, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<TileQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts_f16_64_32(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles64, int cap64,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    if (cap64 > 0) {
        expert_wmma_repacked_f16_gate_coop<TileQuant, 64><<<dim3(intermediate / 64, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles64, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<TileQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap64 > 0) {
        expert_wmma_repacked_f16_down_coop<TileQuant, 64><<<dim3(width / 128, cap64), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles64, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<TileQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts_f16_m128_duo(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles128, int cap128,
        const ExpertTile * tiles32, int cap32,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    if (cap128 > 0) {
        expert_wmma_repacked_f16_gate_m128_coop<TileQuant><<<dim3(intermediate / 128, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles128, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_gate_coop32<TileQuant><<<dim3(intermediate / 32, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles32, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap128 > 0) {
        expert_wmma_repacked_f16_down_w4x2_coop<TileQuant><<<dim3(width / 128, cap128), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles128, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (cap32 > 0) {
        expert_wmma_repacked_f16_down_coop32<TileQuant><<<dim3(width / 64, cap32), 128, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles32, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

template<class TileQuant>
static int repacked_experts_f16_m128_unified(const void * gate_up, const void * down, const _Float16 * act_f16,
        int tokens, const int * jobs, const ExpertTile * tiles, int cap,
        _Float16 * hidden_f16, _Float16 * parts_f16, const float * coefficients, float * output,
        const inkling_moe_markers * markers, hipStream_t stream) {
    if (cap > 0) {
        expert_wmma_repacked_f16_gate_m128_coop<TileQuant><<<dim3(intermediate / 128, cap), 256, 0, stream>>>(
            static_cast<const TileQuant *>(gate_up), act_f16, tokens, jobs, tiles, hidden_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    if (cap > 0) {
        expert_wmma_repacked_f16_down_w4x2_coop<TileQuant><<<dim3(width / 128, cap), 256, 0, stream>>>(
            static_cast<const TileQuant *>(down), hidden_f16, tokens, jobs, tiles, parts_f16);
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    if (output) reduce_routes_f16<<<tokens, 288, 0, stream>>>(parts_f16, coefficients, output);
    return hipGetLastError();
}

static int launch_wide_routing(int tokens, const float * input, const void * router, int router_f16,
        const float * bias, float * logits, int32_t * ids, int32_t * jobs, int32_t * sizes,
        float * coefficients, bool has_wmma_tiles, const _Float16 * input_f16, hipStream_t stream) {
    if (tokens > 16 && has_wmma_tiles) {
        if (input_f16) {
            if (router_f16 && tokens >= 128) {
                router_logits_wmma_f16_32x32<<<dim3(expert_count / 32, (tokens + 31) / 32), 128, 0, stream>>>(
                    static_cast<const _Float16 *>(router), input_f16, tokens, logits, sizes);
                if (const int error = hipGetLastError()) return error;
                router_wide_scatter<<<(tokens + 3) / 4, 128, 0, stream>>>(
                    logits, bias, tokens, ids, coefficients, jobs, sizes);
                return hipGetLastError();
            } else if (router_f16) {
                router_logits_wmma_f16<_Float16><<<dim3(expert_count / 32, (tokens + 15) / 16), 64, 0, stream>>>(
                    static_cast<const _Float16 *>(router), input_f16, tokens, logits);
            } else {
                router_logits_wmma_f16<float><<<dim3(expert_count / 32, (tokens + 15) / 16), 64, 0, stream>>>(
                    static_cast<const float *>(router), input_f16, tokens, logits);
            }
        } else {
            if (router_f16) {
                router_logits_wmma<_Float16><<<dim3(expert_count / 32, (tokens + 15) / 16), 64, 0, stream>>>(
                    static_cast<const _Float16 *>(router), input, tokens, logits);
            } else {
                router_logits_wmma<float><<<dim3(expert_count / 32, (tokens + 15) / 16), 64, 0, stream>>>(
                    static_cast<const float *>(router), input, tokens, logits);
            }
        }
    } else if (tokens <= 4) {
        if (router_f16) {
            router_logits<_Float16><<<dim3(expert_count / rows_per_block, tokens), 128, 0, stream>>>(
                static_cast<const _Float16 *>(router), input, logits);
        } else {
            router_logits<float><<<dim3(expert_count / rows_per_block, tokens), 128, 0, stream>>>(
                static_cast<const float *>(router), input, logits);
        }
    } else {
        if (router_f16) {
            router_logits_wide<_Float16><<<dim3(expert_count / rows_per_block, (tokens + 7) / 8), 128, 0, stream>>>(
                static_cast<const _Float16 *>(router), input, tokens, logits);
        } else {
            router_logits_wide<float><<<dim3(expert_count / rows_per_block, (tokens + 7) / 8), 128, 0, stream>>>(
                static_cast<const float *>(router), input, tokens, logits);
        }
    }
    if (const int error = hipGetLastError()) return error;
    router_wide<<<(tokens + 3) / 4, 128, 0, stream>>>(logits, bias, tokens, ids, coefficients);
    if (const int error = hipGetLastError()) return error;
    pack_expert_jobs<<<expert_count, 256, 0, stream>>>(ids, tokens, jobs, sizes);
    return hipGetLastError();
}

static int route_wide_work(int tokens, const float * input, const void * router, int router_f16,
        const float * bias, float * logits, int32_t * ids, int32_t * jobs, int32_t * sizes,
        float * coefficients, inkling_expert_group * simd_groups, inkling_expert_tile * wmma_tiles,
        int min_wmma_jobs, int tile_n, int & simd_cap, int & wmma_cap, const inkling_moe_markers * markers,
        hipStream_t stream, const _Float16 * input_f16 = nullptr) {
    if (const int error = launch_wide_routing(tokens, input, router, router_f16, bias, logits, ids, jobs, sizes,
            coefficients, wmma_tiles != nullptr, input_f16, stream)) {
        return error;
    }

    if (!wmma_tiles) {
        simd_cap = tokens * routes <= expert_count ? tokens * routes
            : expert_count + (tokens * routes - expert_count) / 4;
        wmma_cap = 0;
        make_simd_groups<<<1, expert_count, 0, stream>>>(tokens, jobs, sizes, simd_groups, simd_cap);
    } else {
        simd_cap = min_wmma_jobs > 1 ? std::min(expert_count, tokens * routes) : 0;
        wmma_cap = tokens >= min_wmma_jobs
            ? std::min(tokens * routes, expert_count + (tokens * routes) / tile_n) : 0;
        build_expert_work<<<1, expert_count, 0, stream>>>(
            tokens, jobs, sizes, simd_groups, simd_cap, wmma_tiles, wmma_cap, min_wmma_jobs, tile_n);
    }
    if (const int error = hipGetLastError()) return error;
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
    }
    return hipSuccess;
}

} // namespace

extern "C" INKLING_EXPORT int inkling_repack_experts(
        int quant, const void * src, void * dst, int experts, int rows, int cols, void * opaque_stream) {
    if ((quant != 8 && quant != 20 && quant != 40 && quant != 13) || !src || !dst || experts < 1 || rows < 1 || cols < 32 || (cols % 32) != 0) {
        return int(hipErrorInvalidValue);
    }
    const auto stream = static_cast<hipStream_t>(opaque_stream);
    const int k_blocks = cols / 32;
    const int m_tiles = (rows + 15) / 16;
    const dim3 grid((k_blocks + 7) / 8, m_tiles, experts);
    const dim3 blk(16, 8);
    if (quant == 8) {
        repack_q8_expert_tiles<<<grid, blk, 0, stream>>>(
            static_cast<const Q8 *>(src), static_cast<Q8Tile16 *>(dst), rows, k_blocks, m_tiles);
    } else if (quant == 20) {
        repack_iq4_expert_tiles<<<grid, blk, 0, stream>>>(
            static_cast<const IQ4NL *>(src), static_cast<IQ4Tile16 *>(dst), rows, k_blocks, m_tiles);
    } else if (quant == 40) {
        if ((cols % 64) != 0) return int(hipErrorInvalidValue);
        repack_nvfp4_expert_tiles<<<grid, blk, 0, stream>>>(
            static_cast<const NVFP4 *>(src), static_cast<NVFP4Tile16 *>(dst), rows, k_blocks, m_tiles);
    } else {
        if ((cols % 256) != 0) return int(hipErrorInvalidValue);
        repack_q5k_expert_tiles<<<grid, blk, 0, stream>>>(
            static_cast<const Q5K *>(src), static_cast<Q5KTile16 *>(dst), rows, k_blocks, m_tiles);
    }
    return int(hipGetLastError());
}

extern "C" INKLING_EXPORT int inkling_experts_forward(
        int quant, int capacity, const void * gate_up, const void * down, const float * input,
        const ExpertGroup * groups, int group_count, int tokens, float * activations,
        float * contributions, const float * coefficients, float * output, void * opaque_stream) {
    if (!gate_up || !down || !input || !groups || !activations || !contributions ||
            !coefficients || !output || tokens < 1 || tokens > 4 || group_count < 1 ||
            group_count > tokens * routes || (capacity != 1 && capacity != 4)) {
        return int(hipErrorInvalidValue);
    }
    auto stream = static_cast<hipStream_t>(opaque_stream);
    if (quant == 20) {
        return capacity == 1
            ? launch_experts<IQ4NL, 1>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream)
            : launch_experts<IQ4NL, 4>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream);
    }
    if (quant == 8) {
        return capacity == 1
            ? launch_experts<Q8, 1>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream)
            : launch_experts<Q8, 4>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream);
    }
    if (quant == 120) {
        return capacity == 1
            ? launch_experts<IQ4Tile16, 1>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream)
            : launch_experts<IQ4Tile16, 4>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream);
    }
    if (quant == 108) {
        return capacity == 1
            ? launch_experts<Q8Tile16, 1>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream)
            : launch_experts<Q8Tile16, 4>(gate_up, down, input, groups, group_count, tokens,
                activations, contributions, coefficients, output, stream);
    }
    return int(hipErrorInvalidValue);
}

extern "C" INKLING_EXPORT int inkling_moe_forward_profiled_ex(
        int quant, int tokens, const void * gate_up, const void * down, const float * input,
        const void * router, int router_f16, const float * bias, float * logits, ExpertGroup * groups,
        float * activations, float * contributions, float * coefficients, float * output,
        const inkling_moe_markers * markers, void * opaque_stream) {
    if ((quant != 8 && quant != 20 && quant != 108 && quant != 120) || tokens < 1 || tokens > 4 || !gate_up ||
            !down || !input || !router || !bias || !logits || !groups || !activations || !contributions ||
            !coefficients || !output) {
        return int(hipErrorInvalidValue);
    }
    const auto stream = static_cast<hipStream_t>(opaque_stream);
    if (router_f16) {
        hipLaunchKernelGGL(router_logits<_Float16>, dim3(expert_count / rows_per_block, tokens), dim3(128),
            0, stream, static_cast<const _Float16 *>(router), input, logits);
    } else {
        hipLaunchKernelGGL(router_logits<float>, dim3(expert_count / rows_per_block, tokens), dim3(128),
            0, stream, static_cast<const float *>(router), input, logits);
    }
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        return int(status);
    }
    hipLaunchKernelGGL(router_groups, dim3(1), dim3(expert_count), 0, stream,
        logits, bias, tokens, groups, coefficients);
    status = hipGetLastError();
    if (status != hipSuccess) {
        return int(status);
    }
    if (markers) {
        status = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream);
        if (status != hipSuccess) return int(status);
    }
    if (quant == 20) {
        return tokens == 1
            ? launch_experts<IQ4NL, 1>(gate_up, down, input, groups, tokens * routes, tokens,
                activations, contributions, coefficients, output, stream, markers)
            : launch_experts<IQ4NL, 4>(gate_up, down, input, groups, tokens * routes, tokens,
                activations, contributions, coefficients, output, stream, markers);
    }
    if (quant == 8) {
        return tokens == 1
            ? launch_experts<Q8, 1>(gate_up, down, input, groups, tokens * routes, tokens,
                activations, contributions, coefficients, output, stream, markers)
            : launch_experts<Q8, 4>(gate_up, down, input, groups, tokens * routes, tokens,
                activations, contributions, coefficients, output, stream, markers);
    }
    if (quant == 120) {
        return tokens == 1
            ? launch_experts<IQ4Tile16, 1>(gate_up, down, input, groups, tokens * routes, tokens,
                activations, contributions, coefficients, output, stream, markers)
            : launch_experts<IQ4Tile16, 4>(gate_up, down, input, groups, tokens * routes, tokens,
                activations, contributions, coefficients, output, stream, markers);
    }
    return tokens == 1
        ? launch_experts<Q8Tile16, 1>(gate_up, down, input, groups, tokens * routes, tokens,
            activations, contributions, coefficients, output, stream, markers)
        : launch_experts<Q8Tile16, 4>(gate_up, down, input, groups, tokens * routes, tokens,
            activations, contributions, coefficients, output, stream, markers);
}

extern "C" INKLING_EXPORT int inkling_moe_forward_profiled(
        int quant, int tokens, const void * gate_up, const void * down, const float * input,
        const float * router, const float * bias, float * logits, ExpertGroup * groups,
        float * activations, float * contributions, float * coefficients, float * output,
        const inkling_moe_markers * markers, void * opaque_stream) {
    return inkling_moe_forward_profiled_ex(quant, tokens, gate_up, down, input, router, 0, bias, logits,
        groups, activations, contributions, coefficients, output, markers, opaque_stream);
}

static int read_env_int_exp(const char * name, int def_val, int min_v, int max_v) {
#if defined(_WIN32)
    char buf[16]{};
    size_t len = 0;
    if (getenv_s(&len, buf, sizeof(buf), name) == 0 && buf[0]) {
        const int v = std::atoi(buf);
        if (v >= min_v && v <= max_v) return v;
    }
    return def_val;
#else
    const char * env = std::getenv(name);
    if (!env || !*env) return def_val;
    const int v = std::atoi(env);
    return (v >= min_v && v <= max_v) ? v : def_val;
#endif
}

template<class TileQuant, int NextMode>
__global__ __launch_bounds__(256) void expert_down_reduce_conv_decode_topk_dev(
        const TileQuant * __restrict__ down, const InklingQ8Act * __restrict__ hidden_q8,
        const ExpertGroup * __restrict__ groups, const float * __restrict__ coefficients,
        const float * __restrict__ ffn_conv, float * __restrict__ ffn_history,
        const float * __restrict__ residual_in, float * __restrict__ residual_out,
        float * __restrict__ undo_ffn_conv, const int32_t * __restrict__ pos_ptr, int pos_immediate,
        const inkling_next_read * __restrict__ d_next_read, int topk) {
    const int m_tile = blockIdx.x;
    const int wave_id = readfirst_i(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int k_half = lane >> 4;
    __shared__ float partials[8][16];

    if (wave_id < topk) {
        const int expert = readfirst_i(groups[wave_id].expert);
        const float coeff = coefficients[wave_id];
        constexpr int k_blocks = intermediate / 32;
        const TileQuant * row_weights = down + (size_t(expert) * (width / 16) + m_tile) * k_blocks;
        const InklingQ8Act * x_exp = hidden_q8 + size_t(wave_id) * k_blocks;
        float sum = down_dot_2x_peeled<TileQuant, 2>(row_weights, x_exp, 0, r, k_half);
        sum += __shfl_xor(sum, 16, 32);
        if (k_half == 0) partials[wave_id][r] = sum * coeff;
    } else if (k_half == 0) {
        partials[wave_id][r] = 0.0f;
    }
    lds_sync();
    if (wave_id == 0 && k_half == 0) {
        float moe_val = 0.0f;
        #pragma unroll
        for (int h = 0; h < 8; ++h) moe_val += partials[h][r];
        const int row = m_tile * 16 + r;
        const int pos = pos_ptr ? *pos_ptr : pos_immediate;
        float * prelude_dst = NextMode >= 0 ? d_next_read->prelude_copy : nullptr;
        apply_ffn_conv_residual(moe_val, row, ffn_conv, ffn_history, residual_in,
            residual_out, undo_ffn_conv, pos, prelude_dst);
    }
    if constexpr (NextMode >= 0) {
        if (inkling_last_block_arrive(d_next_read->done_counter, width / 16)) {
            expert_next_depth_read_dev<NextMode == 1, 256>(d_next_read);
        }
    }
}

template<class TileQuant>
static int launch_down_decode(
        const void * down, const InklingQ8Act * hq, const ExpertGroup * groups,
        const float * coefficients, const float * ffn_conv, float * ffn_history,
        const float * residual_in, float * residual_out, float * undo_ffn_conv,
        const int32_t * pos_ptr, int pos_immediate, const inkling_next_read * next_read,
        int topk, hipStream_t stream) {
    const auto * dw = static_cast<const TileQuant *>(down);
    if (topk < routes) {
        if (!next_read || !next_read->done_counter) {
            inkling_next_read empty{};
            expert_down_reduce_conv_decode_topk<TileQuant, -1><<<width / 16, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, empty, topk);
        } else if (next_read->multi_query) {
            expert_down_reduce_conv_decode_topk<TileQuant, 1><<<width / 16, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, *next_read, topk);
        } else {
            expert_down_reduce_conv_decode_topk<TileQuant, 0><<<width / 16, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, *next_read, topk);
        }
        return int(hipGetLastError());
    }
    const bool use_splitk = next_read && next_read->down_partials && next_read->done_tile;
    if (use_splitk) {
        const dim3 split_grid(width / 32, 4);
        if (!next_read->done_counter) {
            expert_down_splitk_conv_decode<TileQuant, -1><<<split_grid, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, *next_read);
        } else if (next_read->multi_query) {
            expert_down_splitk_conv_decode<TileQuant, 1><<<split_grid, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, *next_read);
        } else {
            expert_down_splitk_conv_decode<TileQuant, 0><<<split_grid, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, *next_read);
        }
    } else if (!next_read || !next_read->done_counter) {
        inkling_next_read empty{};
        expert_down_reduce_conv_decode<TileQuant, -1><<<width / 16, 256, 0, stream>>>(
            dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
            undo_ffn_conv, pos_ptr, pos_immediate, empty);
    } else if (next_read->multi_query) {
        expert_down_reduce_conv_decode<TileQuant, 1><<<width / 16, 256, 0, stream>>>(
            dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
            undo_ffn_conv, pos_ptr, pos_immediate, *next_read);
    } else {
        expert_down_reduce_conv_decode<TileQuant, 0><<<width / 16, 256, 0, stream>>>(
            dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
            undo_ffn_conv, pos_ptr, pos_immediate, *next_read);
    }
    return int(hipGetLastError());
}

template<class TileQuant>
static int max_resident_down_decode_144() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0, b_m1 = 0, b_0 = 0, b_1 = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_m1, expert_down_reduce_conv_decode_dev_144<TileQuant, -1>, 512, 0) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_0, expert_down_reduce_conv_decode_dev_144<TileQuant, 0>, 512, 0) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_1, expert_down_reduce_conv_decode_dev_144<TileQuant, 1>, 512, 0) != hipSuccess) return 0;
    const int b = std::min(b_m1, std::min(b_0, b_1));
    res = (mps * 2) * b;
    return res;
}

struct MoeDecodeScratch {
    void * base;
    float * gu_scratch;
    uint32_t * done_gu;
    float * down_partials;
    uint32_t * done_down_tile;
};

static MoeDecodeScratch s_dec_scratch[8]{};

static int ensure_decode_scratch_dev(MoeDecodeScratch & out) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) dev = 0;
    MoeDecodeScratch & cur = s_dec_scratch[dev];
    if (!cur.base) {
        constexpr size_t gu_bytes = size_t(routes) * intermediate * sizeof(float);
        constexpr size_t done_gu_bytes = size_t(routes) * (intermediate / 32) * 32 * sizeof(uint32_t);
        constexpr size_t dn_bytes = size_t(routes) * width * sizeof(float);
        constexpr size_t done_dn_bytes = size_t(width / 32) * 32 * sizeof(uint32_t);
        constexpr size_t total_bytes = gu_bytes + done_gu_bytes + dn_bytes + done_dn_bytes;
        void * ptr = nullptr;
        if (const int error = hipMalloc(&ptr, total_bytes)) return error;
        if (const int error = hipMemset(ptr, 0, total_bytes)) {
            static_cast<void>(hipFree(ptr));
            return error;
        }
        char * p = static_cast<char *>(ptr);
        cur.base = ptr;
        cur.gu_scratch = reinterpret_cast<float *>(p);
        p += gu_bytes;
        cur.done_gu = reinterpret_cast<uint32_t *>(p);
        p += done_gu_bytes;
        cur.down_partials = reinterpret_cast<float *>(p);
        p += dn_bytes;
        cur.done_down_tile = reinterpret_cast<uint32_t *>(p);
    }
    out = cur;
    return int(hipSuccess);
}

template<class TileQuant>
static int max_resident_down_decode_128() {
    static int cached[8]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return 0;
    int & res = cached[dev];
    if (res > 0) return res;
    int mps = 0, b_m1 = 0, b_0 = 0, b_1 = 0;
    if (hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_m1, expert_down_split8_conv_decode_dev<TileQuant, -1>, 128, 0) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_0, expert_down_split8_conv_decode_dev<TileQuant, 0>, 128, 0) != hipSuccess) return 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &b_1, expert_down_split8_conv_decode_dev<TileQuant, 1>, 128, 0) != hipSuccess) return 0;
    const int b = std::min(b_m1, std::min(b_0, b_1));
    res = (mps * 2) * b;
    return res;
}

template<class TileQuant>
static int launch_down_decode_dev(
        const void * down, const InklingQ8Act * hq, const ExpertGroup * groups,
        const float * coefficients, const float * ffn_conv, float * ffn_history,
        const float * residual_in, float * residual_out, float * undo_ffn_conv,
        const int32_t * pos_ptr, int pos_immediate, const inkling_next_read * d_next_read,
        int next_mode, int topk, hipStream_t stream) {
    const auto * dw = static_cast<const TileQuant *>(down);
    if (topk < routes) {
        if (next_mode == 1) {
            expert_down_reduce_conv_decode_topk_dev<TileQuant, 1><<<width / 16, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, d_next_read, topk);
        } else if (next_mode == 0) {
            expert_down_reduce_conv_decode_topk_dev<TileQuant, 0><<<width / 16, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, d_next_read, topk);
        } else {
            expert_down_reduce_conv_decode_topk_dev<TileQuant, -1><<<width / 16, 256, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, d_next_read, topk);
        }
        return int(hipGetLastError());
    }
    if (next_mode < 0 || 72 <= max_resident_down_decode_128<TileQuant>()) {
        MoeDecodeScratch scr{};
        if (const int error = ensure_decode_scratch_dev(scr)) return error;
        const dim3 split8_grid(width / 32, routes);
        if (next_mode == 1) {
            expert_down_split8_conv_decode_dev<TileQuant, 1><<<split8_grid, 128, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, d_next_read, scr.down_partials, scr.done_down_tile);
        } else if (next_mode == 0) {
            expert_down_split8_conv_decode_dev<TileQuant, 0><<<split8_grid, 128, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, d_next_read, scr.down_partials, scr.done_down_tile);
        } else {
            expert_down_split8_conv_decode_dev<TileQuant, -1><<<split8_grid, 128, 0, stream>>>(
                dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
                undo_ffn_conv, pos_ptr, pos_immediate, d_next_read, scr.down_partials, scr.done_down_tile);
        }
        return int(hipGetLastError());
    }
    if (next_mode == 1) {
        expert_down_reduce_conv_decode_dev_512<TileQuant, 1><<<width / 32, 1024, 0, stream>>>(
            dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
            undo_ffn_conv, pos_ptr, pos_immediate, d_next_read);
    } else if (next_mode == 0) {
        expert_down_reduce_conv_decode_dev_512<TileQuant, 0><<<width / 32, 1024, 0, stream>>>(
            dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
            undo_ffn_conv, pos_ptr, pos_immediate, d_next_read);
    } else {
        expert_down_reduce_conv_decode_dev_512<TileQuant, -1><<<width / 32, 1024, 0, stream>>>(
            dw, hq, groups, coefficients, ffn_conv, ffn_history, residual_in, residual_out,
            undo_ffn_conv, pos_ptr, pos_immediate, d_next_read);
    }
    return int(hipGetLastError());
}

static int g_exp_skip_mask = 0;

static int launch_router_and_gate_up_decode(
        int quant, const void * gate_up, const void * input_f16, const void * input_q8,
        const void * router_f16, const float * bias, float * logits, ExpertGroup * groups,
        void * hidden_q8, float * coefficients, uint32_t * done_router, int probe_topk,
        const inkling_moe_markers * markers, hipStream_t stream) {
    if (router_f16 && !(g_exp_skip_mask & 16)) {
        if (probe_topk < routes) {
            if (done_router) {
                router_logits_and_topk_decode_f16<<<expert_count, 96, 0, stream>>>(
                    static_cast<const _Float16 *>(router_f16), static_cast<const _Float16 *>(input_f16),
                    bias, logits, groups, coefficients, done_router, probe_topk);
            } else {
                router_logits_decode_f16<<<expert_count, 96, 0, stream>>>(
                    static_cast<const _Float16 *>(router_f16), static_cast<const _Float16 *>(input_f16), logits);
                if (const int error = hipGetLastError()) return error;
                router_topk_decode<<<1, 32, 0, stream>>>(logits, bias, groups, coefficients, probe_topk);
            }
        } else if (done_router) {
            router_logits_and_top8_decode_f16<<<expert_count, 96, 0, stream>>>(
                static_cast<const _Float16 *>(router_f16), static_cast<const _Float16 *>(input_f16),
                bias, logits, groups, coefficients, done_router);
        } else {
            router_logits_decode_f16<<<expert_count, 96, 0, stream>>>(
                static_cast<const _Float16 *>(router_f16), static_cast<const _Float16 *>(input_f16), logits);
            if (const int error = hipGetLastError()) return error;
            router_top8_decode<<<1, 32, 0, stream>>>(logits, bias, groups, coefficients);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
    }
    if (!(g_exp_skip_mask & 32)) {
        MoeDecodeScratch scr{};
        if (const int error = ensure_decode_scratch_dev(scr)) return error;
        const auto * xq = static_cast<const InklingQ8Act *>(input_q8);
        auto * hq = static_cast<InklingQ8Act *>(hidden_q8);
        const dim3 gu_grid(intermediate / 16, probe_topk);
        if (quant == 120) {
            expert_gate_up_decode_q8_576<IQ4Tile16><<<gu_grid, 128, 0, stream>>>(
                static_cast<const IQ4Tile16 *>(gate_up), xq, groups, hq, scr.gu_scratch, scr.done_gu);
        } else {
            expert_gate_up_decode_q8_576<Q8Tile16><<<gu_grid, 128, 0, stream>>>(
                static_cast<const Q8Tile16 *>(gate_up), xq, groups, hq, scr.gu_scratch, scr.done_gu);
        }
        if (const int error = hipGetLastError()) return error;
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->gate_up), stream)) return error;
    }
    return int(hipSuccess);
}

extern "C" INKLING_EXPORT int inkling_moe_decode_q8_ex(
        int quant, const void * gate_up, const void * down, const void * input_f16,
        const void * input_q8, const void * router_f16, const float * bias, float * logits,
        ExpertGroup * groups, void * hidden_q8, float * coefficients,
        const float * ffn_conv, float * ffn_history, const float * residual_in,
        float * residual_out, float * undo_ffn_conv, const int32_t * pos_ptr, int pos_immediate,
        uint32_t * done_router, const inkling_next_read * next_read,
        const inkling_moe_markers * markers, void * opaque_stream) {
    if ((quant != 108 && quant != 120) || !gate_up || !down || !input_f16 || !input_q8 || !router_f16 ||
            !bias || !logits || !groups || !hidden_q8 || !coefficients || !ffn_conv || !ffn_history ||
            !residual_in || !residual_out) {
        return int(hipErrorInvalidValue);
    }
    if (next_read && ((next_read->down_partials != nullptr) != (next_read->done_tile != nullptr))) {
        return int(hipErrorInvalidValue);
    }
    if (next_read && next_read->done_counter) {
        if (next_read->row_count < 1 || next_read->row_count > 5 ||
                (next_read->out_streams != 1 && next_read->out_streams != 3) ||
                !(next_read->epsilon > 0.0f) ||
                (!next_read->out_f32 && !next_read->out_f16 && !next_read->out_q8)) {
            return int(hipErrorInvalidValue);
        }
        for (int i = 0; i < next_read->row_count; ++i) {
            if (!next_read->rows[i]) return int(hipErrorInvalidValue);
        }
    }
    static const int probe_topk = read_env_int_exp("INKLING_PROBE_TOPK", routes, 1, routes);
    const auto stream = static_cast<hipStream_t>(opaque_stream);
    if (const int error = launch_router_and_gate_up_decode(quant, gate_up, input_f16, input_q8, router_f16,
            bias, logits, groups, hidden_q8, coefficients, done_router, probe_topk, markers, stream)) {
        return error;
    }
    auto * hq = static_cast<InklingQ8Act *>(hidden_q8);
    if (quant == 120) {
        if (const int error = launch_down_decode<IQ4Tile16>(down, hq, groups, coefficients,
                ffn_conv, ffn_history, residual_in, residual_out, undo_ffn_conv, pos_ptr, pos_immediate,
                next_read, probe_topk, stream)) {
            return error;
        }
    } else {
        if (const int error = launch_down_decode<Q8Tile16>(down, hq, groups, coefficients,
                ffn_conv, ffn_history, residual_in, residual_out, undo_ffn_conv, pos_ptr, pos_immediate,
                next_read, probe_topk, stream)) {
            return error;
        }
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    return int(hipSuccess);
}

extern "C" INKLING_EXPORT void inkling_experts_set_skip_mask(int mask) {
    g_exp_skip_mask = mask;
}

extern "C" INKLING_EXPORT int inkling_experts_ensure_decode_scratch(void) {
    MoeDecodeScratch scr{};
    return ensure_decode_scratch_dev(scr);
}

extern "C" INKLING_EXPORT int inkling_moe_decode_q8_dev(
        int quant, const void * gate_up, const void * down, const void * input_f16,
        const void * input_q8, const void * router_f16, const float * bias, float * logits,
        ExpertGroup * groups, void * hidden_q8, float * coefficients,
        const float * ffn_conv, float * ffn_history, const float * residual_in,
        float * residual_out, float * undo_ffn_conv, const int32_t * pos_ptr, int pos_immediate,
        uint32_t * done_router, const inkling_next_read * d_next_read, int next_mode,
        const inkling_moe_markers * markers, void * opaque_stream) {
    if ((quant != 108 && quant != 120) || !gate_up || !down || !input_q8 ||
            (router_f16 && (!input_f16 || !bias || !logits)) ||
            !groups || !hidden_q8 || !coefficients || !ffn_conv || !ffn_history ||
            !residual_in || !residual_out || next_mode < -1 || next_mode > 1 ||
            (next_mode >= 0 && !d_next_read)) {
        return int(hipErrorInvalidValue);
    }
    static const int probe_topk = read_env_int_exp("INKLING_PROBE_TOPK", routes, 1, routes);
    const auto stream = static_cast<hipStream_t>(opaque_stream);
    if (const int error = launch_router_and_gate_up_decode(quant, gate_up, input_f16, input_q8, router_f16,
            bias, logits, groups, hidden_q8, coefficients, done_router, probe_topk, markers, stream)) {
        return error;
    }
    if (g_exp_skip_mask & 128) next_mode = -1;
    if (!(g_exp_skip_mask & 64)) {
        auto * hq = static_cast<InklingQ8Act *>(hidden_q8);
        if (quant == 120) {
            if (const int error = launch_down_decode_dev<IQ4Tile16>(down, hq, groups, coefficients,
                    ffn_conv, ffn_history, residual_in, residual_out, undo_ffn_conv, pos_ptr, pos_immediate,
                    d_next_read, next_mode, probe_topk, stream)) {
                return error;
            }
        } else {
            if (const int error = launch_down_decode_dev<Q8Tile16>(down, hq, groups, coefficients,
                    ffn_conv, ffn_history, residual_in, residual_out, undo_ffn_conv, pos_ptr, pos_immediate,
                    d_next_read, next_mode, probe_topk, stream)) {
                return error;
            }
        }
    }
    if (markers) {
        if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->down), stream)) return error;
    }
    return int(hipSuccess);
}

extern "C" INKLING_EXPORT int inkling_moe_decode_q8(
        int quant, const void * gate_up, const void * down, const void * input_f16,
        const void * input_q8, const void * router_f16, const float * bias, float * logits,
        ExpertGroup * groups, void * hidden_q8, float * coefficients,
        const float * ffn_conv, float * ffn_history, const float * residual_in,
        float * residual_out, float * undo_ffn_conv, const int32_t * pos_ptr, int pos_immediate,
        uint32_t * done_router, const inkling_moe_markers * markers, void * opaque_stream) {
    return inkling_moe_decode_q8_ex(
        quant, gate_up, down, input_f16, input_q8, router_f16, bias, logits,
        groups, hidden_q8, coefficients, ffn_conv, ffn_history, residual_in,
        residual_out, undo_ffn_conv, pos_ptr, pos_immediate, done_router, nullptr,
        markers, opaque_stream);
}

extern "C" INKLING_EXPORT int inkling_moe_forward(
        int quant, int tokens, const void * gate_up, const void * down, const float * input,
        const float * router, const float * bias, float * logits, ExpertGroup * groups,
        float * activations, float * contributions, float * coefficients, float * output,
        void * stream) {
    return inkling_moe_forward_profiled(quant, tokens, gate_up, down, input, router, bias, logits,
        groups, activations, contributions, coefficients, output, nullptr, stream);
}

static int inkling_moe_wide_impl(int quant, int tokens, const void * gate_up, const void * down,
        const float * input, const void * router, int router_f16, const float * bias, float * logits,
        int32_t * ids, int32_t * jobs, int32_t * sizes, float * hidden, float * parts, float * coefficients,
        float * output, inkling_expert_group * simd_groups, inkling_expert_tile * wmma_tiles,
        const inkling_moe_markers * markers, void * opaque) {
    if ((quant != 8 && quant != 20 && quant != 108 && quant != 120) || tokens < 1 || tokens > 4096 || !gate_up ||
            !down || !input || !router || !bias || !logits || !ids || !jobs || !sizes || !hidden || !parts ||
            !coefficients || !output || !simd_groups) {
        return hipErrorInvalidValue;
    }
    const auto stream = static_cast<hipStream_t>(opaque);
    const bool repacked = quant >= 100;
    const int min_wmma_jobs = repacked ? (tokens > 32 ? 1 : 5) : 5;
    const int tile_n = repacked ? (tokens <= 384 ? 32 : 64) : 32;
    int simd_cap = 0, wmma_cap = 0;
    if (const int error = route_wide_work(tokens, input, router, router_f16, bias, logits, ids, jobs, sizes,
            coefficients, simd_groups, wmma_tiles, min_wmma_jobs, tile_n, simd_cap, wmma_cap, markers, stream)) {
        return error;
    }
    if (!wmma_tiles) {
        if (quant == 20) {
            return launch_experts<IQ4NL, 4>(gate_up, down, input, simd_groups, simd_cap, tokens,
                hidden, parts, coefficients, output, stream, markers);
        }
        if (quant == 8) {
            return launch_experts<Q8, 4>(gate_up, down, input, simd_groups, simd_cap, tokens,
                hidden, parts, coefficients, output, stream, markers);
        }
        if (quant == 120) {
            return launch_experts<IQ4Tile16, 4>(gate_up, down, input, simd_groups, simd_cap, tokens,
                hidden, parts, coefficients, output, stream, markers);
        }
        return launch_experts<Q8Tile16, 4>(gate_up, down, input, simd_groups, simd_cap, tokens,
            hidden, parts, coefficients, output, stream, markers);
    }
    if (quant == 20) {
        return hybrid_experts<IQ4NL>(gate_up, down, input, tokens, jobs, simd_groups, simd_cap,
            wmma_tiles, wmma_cap, hidden, parts, coefficients, output, markers, stream);
    }
    if (quant == 8) {
        return hybrid_experts<Q8>(gate_up, down, input, tokens, jobs, simd_groups, simd_cap,
            wmma_tiles, wmma_cap, hidden, parts, coefficients, output, markers, stream);
    }
    if (quant == 120) {
        return repacked_experts<IQ4Tile16>(gate_up, down, input, tokens, jobs, simd_groups, simd_cap,
            wmma_tiles, wmma_cap, tile_n, hidden, parts, coefficients, output, markers, stream);
    }
    return repacked_experts<Q8Tile16>(gate_up, down, input, tokens, jobs, simd_groups, simd_cap,
        wmma_tiles, wmma_cap, tile_n, hidden, parts, coefficients, output, markers, stream);
}

int inkling_moe_wide(int quant, int tokens, const void * gate_up, const void * down, const float * input,
        const float * router, const float * bias, float * logits, int32_t * ids, int32_t * jobs,
        int32_t * sizes, float * hidden, float * parts, float * coefficients, float * output,
        inkling_expert_group * simd_groups, inkling_expert_tile * wmma_tiles,
        const inkling_moe_markers * markers, void * opaque) {
    return inkling_moe_wide_impl(quant, tokens, gate_up, down, input, router, 0, bias, logits, ids, jobs,
        sizes, hidden, parts, coefficients, output, simd_groups, wmma_tiles, markers, opaque);
}

static int inkling_moe_wide_f16_core(int quant, int tokens, const void * gate_up, const void * down, const float * input,
        void * act_f16, int act_f16_ready, const void * router, int router_f16, const float * bias,
        float * logits, int32_t * ids, int32_t * jobs, int32_t * sizes, float * hidden, float * parts,
        float * coefficients, float * output, inkling_expert_group * simd_groups,
        inkling_expert_tile * wmma_tiles, const inkling_moe_markers * markers, void * opaque,
        const float * gate_up_scale = nullptr, const float * down_scale = nullptr) {
    if ((quant != 8 && quant != 20 && quant != 108 && quant != 113 && quant != 114 && quant != 120 && quant != 140) || tokens < 1 || tokens > 4096 || !gate_up ||
            !down || !input || !router || !bias || !logits || !ids || !jobs || !sizes || !hidden || !parts ||
            !coefficients || !simd_groups) {
        return hipErrorInvalidValue;
    }
    const bool repacked = quant >= 100;
    if (!repacked || !wmma_tiles || (tokens <= 32 && quant != 140 && quant != 113 && quant != 114) || !act_f16) {
        if (!output) return hipErrorInvalidValue;
        return inkling_moe_wide_impl(quant, tokens, gate_up, down, input, router, router_f16,
            bias, logits, ids, jobs, sizes, hidden, parts, coefficients, output, simd_groups, wmma_tiles, markers, opaque);
    }
    const auto stream = static_cast<hipStream_t>(opaque);
    _Float16 * f16 = static_cast<_Float16 *>(act_f16);
    if (!act_f16_ready) {
        convert_rows_f32_to_f16<<<dim3(4, tokens), 128, 0, stream>>>(input, f16, width);
        if (const int error = hipGetLastError()) return error;
    }
    _Float16 * hidden_f16 = reinterpret_cast<_Float16 *>(hidden);
    _Float16 * parts_f16 = reinterpret_cast<_Float16 *>(parts);
    static const int unified_min = read_env_int_exp("INKLING_MOE_UNIFIED_MIN", 4097, 64, 8192);
    if (tokens >= unified_min && (quant == 120 || quant == 108)) {
        if (const int error = launch_wide_routing(tokens, input, router, router_f16, bias, logits, ids, jobs, sizes,
                coefficients, true, f16, stream)) {
            return error;
        }
        const int cap = (tokens * routes) / 128 + expert_count;
        build_expert_work_unified<<<1, expert_count, 0, stream>>>(tokens, jobs, sizes, wmma_tiles, cap);
        if (const int error = hipGetLastError()) return error;
        if (markers) {
            if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
        }
        if (quant == 120) {
            return repacked_experts_f16_unified<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap, hidden_f16, parts_f16, coefficients, output, markers, stream);
        }
        return repacked_experts_f16_unified<Q8Tile16>(gate_up, down, f16, tokens, jobs,
            wmma_tiles, cap, hidden_f16, parts_f16, coefficients, output, markers, stream);
    }
    static const int duo_min = read_env_int_exp("INKLING_MOE_DUO_MIN", 64, 64, 4096);
    if (tokens >= duo_min) {
        if (const int error = launch_wide_routing(tokens, input, router, router_f16, bias, logits, ids, jobs, sizes,
                coefficients, true, f16, stream)) {
            return error;
        }
        static const int moe_mode = read_env_int_exp("INKLING_MOE_MODE", 2, 0, 8);
        if (moe_mode == 7) {
            const int cap128 = (tokens * routes) / 128 + expert_count;
            const int cap32 = expert_count;
            inkling_expert_tile * tiles32 = wmma_tiles + cap128;
            build_expert_work_duo<<<1, expert_count, 0, stream>>>(
                tokens, jobs, sizes, wmma_tiles, cap128, tiles32, cap32);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 120) {
                return repacked_experts_f16_m128_duo<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles32, cap32, hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            return repacked_experts_f16_m128_duo<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap128, tiles32, cap32, hidden_f16, parts_f16, coefficients, output, markers, stream);
        }
        if (moe_mode == 8) {
            const int cap = (tokens * routes) / 128 + expert_count;
            build_expert_work_unified<<<1, expert_count, 0, stream>>>(tokens, jobs, sizes, wmma_tiles, cap);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 120) {
                return repacked_experts_f16_m128_unified<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap, hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            return repacked_experts_f16_m128_unified<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap, hidden_f16, parts_f16, coefficients, output, markers, stream);
        }
        if (moe_mode == 5) {
            const int cap64 = std::min(512, (tokens * routes) / 64 + expert_count);
            const int cap32 = expert_count;
            inkling_expert_tile * tiles32 = wmma_tiles + cap64;
            build_expert_work_64_32<<<1, expert_count, 0, stream>>>(
                tokens, jobs, sizes, wmma_tiles, cap64, tiles32, cap32);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 120) {
                return repacked_experts_f16_64_32<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap64, tiles32, cap32, hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            return repacked_experts_f16_64_32<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap64, tiles32, cap32, hidden_f16, parts_f16, coefficients, output, markers, stream);
        }
        if (moe_mode == 6) {
            const int cap128 = std::min(512, (tokens * routes) / 97 + expert_count);
            const int cap64 = expert_count;
            const int cap32 = expert_count;
            inkling_expert_tile * tiles64 = wmma_tiles + cap128;
            inkling_expert_tile * tiles32 = tiles64 + cap64;
            build_expert_work_tri_split96<<<1, expert_count, 0, stream>>>(
                tokens, jobs, sizes, wmma_tiles, cap128, tiles64, cap64, tiles32, cap32);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 120) {
                return repacked_experts_f16_tri<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles64, cap64, tiles32, cap32, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            return repacked_experts_f16_tri<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap128, tiles64, cap64, tiles32, cap32, hidden_f16, parts_f16,
                coefficients, output, markers, stream);
        }
        if (moe_mode == 4) {
            const int cap128 = std::min(512, (tokens * routes) / 97 + expert_count);
            const int cap96 = expert_count;
            const int cap64 = expert_count;
            const int cap32 = expert_count;
            inkling_expert_tile * tiles96 = wmma_tiles + cap128;
            inkling_expert_tile * tiles64 = tiles96 + cap96;
            inkling_expert_tile * tiles32 = tiles64 + cap64;
            build_expert_work_quad<<<1, expert_count, 0, stream>>>(
                tokens, jobs, sizes, wmma_tiles, cap128, tiles96, cap96, tiles64, cap64, tiles32, cap32);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 120) {
                return repacked_experts_f16_quad<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles96, cap96, tiles64, cap64, tiles32, cap32,
                    hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            return repacked_experts_f16_quad<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap128, tiles96, cap96, tiles64, cap64, tiles32, cap32,
                hidden_f16, parts_f16, coefficients, output, markers, stream);
        }
        if (moe_mode == 1) {
            const int cap128 = std::min(512, (tokens * routes) / 65 + 1);
            const int cap64 = expert_count;
            inkling_expert_tile * tiles64 = wmma_tiles + cap128;
            build_expert_work_dual<<<1, expert_count, 0, stream>>>(
                tokens, jobs, sizes, wmma_tiles, cap128, tiles64, cap64);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 120) {
                return repacked_experts_f16_dual<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles64, cap64, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            return repacked_experts_f16_dual<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap128, tiles64, cap64, hidden_f16, parts_f16,
                coefficients, output, markers, stream);
        }
        if (moe_mode == 2) {
            static const int use_coop16 = read_env_int_exp("INKLING_MOE_COOP16", 1, 0, 1);
            if (use_coop16 && tokens <= 256) {
                const int cap128 = std::min(512, (tokens * routes) / 33 + 1);
                const int cap32 = expert_count;
                const int cap16 = expert_count;
                inkling_expert_tile * tiles32 = wmma_tiles + cap128;
                inkling_expert_tile * tiles16 = tiles32 + cap32;
                build_expert_work_duo16<<<1, expert_count, 0, stream>>>(
                    tokens, jobs, sizes, wmma_tiles, cap128, tiles32, cap32, tiles16, cap16);
                if (const int error = hipGetLastError()) return error;
                if (markers) {
                    if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
                }
                if (quant == 140) {
                    return repacked_experts_f16_duo16<NVFP4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap128, tiles32, cap32, tiles16, cap16, hidden_f16, parts_f16,
                        coefficients, output, markers, stream, gate_up_scale, down_scale);
                }
                if (quant == 114) {
                    return repacked_experts_f16_duo16<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap128, tiles32, cap32, tiles16, cap16, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 113) {
                    return repacked_experts_f16_duo16<Q5KTile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap128, tiles32, cap32, tiles16, cap16, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 120) {
                    return repacked_experts_f16_duo16<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap128, tiles32, cap32, tiles16, cap16, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                return repacked_experts_f16_duo16<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles32, cap32, tiles16, cap16, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            static const int quad256_min = read_env_int_exp("INKLING_MOE_QUAD256_MIN", 3072, 64, 16384);
            if (tokens >= quad256_min) {
                const int cap256 = (tokens * routes) / 193 + 1;
                const int cap192 = expert_count;
                const int cap128 = expert_count;
                const int cap64  = expert_count;
                const int cap32  = expert_count;
                inkling_expert_tile * tiles192 = wmma_tiles + cap256;
                inkling_expert_tile * tiles128 = tiles192 + cap192;
                inkling_expert_tile * tiles64  = tiles128 + cap128;
                inkling_expert_tile * tiles32  = tiles64  + cap64;
                build_expert_work_quad256<<<1, expert_count, 0, stream>>>(
                    tokens, jobs, sizes, wmma_tiles, cap256, tiles192, cap192,
                    tiles128, cap128, tiles64, cap64, tiles32, cap32);
                if (const int error = hipGetLastError()) return error;
                if (markers) {
                    if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
                }
                if (quant == 140) {
                    return repacked_experts_f16_quad256<NVFP4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles192, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                        hidden_f16, parts_f16, coefficients, output, markers, stream, gate_up_scale, down_scale);
                }
                if (quant == 114) {
                    return repacked_experts_f16_quad256<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles192, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                        hidden_f16, parts_f16, coefficients, output, markers, stream);
                }
                if (quant == 113) {
                    return repacked_experts_f16_quad256<Q5KTile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles192, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                        hidden_f16, parts_f16, coefficients, output, markers, stream);
                }
                if (quant == 120) {
                    return repacked_experts_f16_quad256<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles192, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                        hidden_f16, parts_f16, coefficients, output, markers, stream);
                }
                return repacked_experts_f16_quad256<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap256, tiles192, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                    hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            static const int lpt256_min = read_env_int_exp("INKLING_MOE_LPT256_MIN", 16384, 64, 16384);
            if (tokens >= lpt256_min) {
                const int cap256 = (tokens * routes) / 256 + expert_count;
                const int cap32 = expert_count;
                inkling_expert_tile * tiles32 = wmma_tiles + cap256;
                build_expert_work_lpt256<<<1, expert_count, 0, stream>>>(
                    tokens, jobs, sizes, wmma_tiles, cap256, tiles32, cap32);
                if (const int error = hipGetLastError()) return error;
                if (markers) {
                    if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
                }
                if (quant == 140) {
                    return repacked_experts_f16_lpt256<NVFP4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream, gate_up_scale, down_scale);
                }
                if (quant == 114) {
                    return repacked_experts_f16_lpt256<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 113) {
                    return repacked_experts_f16_lpt256<Q5KTile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 120) {
                    return repacked_experts_f16_lpt256<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap256, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                return repacked_experts_f16_lpt256<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap256, tiles32, cap32, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            static const int dyn192_min = read_env_int_exp("INKLING_MOE_DYN192_MIN", 512, 64, 16384);
            if (tokens >= dyn192_min) {
                const int cap192 = (tokens * routes) / 192 + expert_count;
                const int cap32 = expert_count;
                inkling_expert_tile * tiles32 = wmma_tiles + cap192;
                uint32_t * dyn_meta = reinterpret_cast<uint32_t *>(tiles32 + cap32 + 4);
                build_expert_work_dyn192<<<1, expert_count, 0, stream>>>(
                    tokens, jobs, sizes, wmma_tiles, cap192, tiles32, cap32, dyn_meta);
                if (const int error = hipGetLastError()) return error;
                if (markers) {
                    if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
                }
                if (quant == 140) {
                    return repacked_experts_f16_dyn192<NVFP4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, dyn_meta, hidden_f16, parts_f16,
                        coefficients, output, markers, stream, gate_up_scale, down_scale);
                }
                if (quant == 114) {
                    return repacked_experts_f16_dyn192<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, dyn_meta, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 113) {
                    return repacked_experts_f16_dyn192<Q5KTile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, dyn_meta, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 120) {
                    return repacked_experts_f16_dyn192<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, dyn_meta, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                return repacked_experts_f16_dyn192<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap192, tiles32, cap32, dyn_meta, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            static const int duo192_min = read_env_int_exp("INKLING_MOE_DUO192_MIN", 16384, 64, 16384);
            if (tokens >= duo192_min) {
                const int cap192 = (tokens * routes) / 192 + expert_count;
                const int cap32 = expert_count;
                inkling_expert_tile * tiles32 = wmma_tiles + cap192;
                build_expert_work_duo192<<<1, expert_count, 0, stream>>>(
                    tokens, jobs, sizes, wmma_tiles, cap192, tiles32, cap32);
                if (const int error = hipGetLastError()) return error;
                if (markers) {
                    if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
                }
                if (quant == 140) {
                    return repacked_experts_f16_duo192<NVFP4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream, gate_up_scale, down_scale);
                }
                if (quant == 114) {
                    return repacked_experts_f16_duo192<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 113) {
                    return repacked_experts_f16_duo192<Q5KTile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                if (quant == 120) {
                    return repacked_experts_f16_duo192<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                        wmma_tiles, cap192, tiles32, cap32, hidden_f16, parts_f16,
                        coefficients, output, markers, stream);
                }
                return repacked_experts_f16_duo192<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap192, tiles32, cap32, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            const int cap128 = (tokens * routes) / 128 + expert_count;
            const int cap32 = expert_count;
            inkling_expert_tile * tiles32 = wmma_tiles + cap128;
            build_expert_work_duo<<<1, expert_count, 0, stream>>>(
                tokens, jobs, sizes, wmma_tiles, cap128, tiles32, cap32);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 140) {
                return repacked_experts_f16_duo<NVFP4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles32, cap32, hidden_f16, parts_f16,
                    coefficients, output, markers, stream, gate_up_scale, down_scale);
            }
            if (quant == 114) {
                return repacked_experts_f16_duo<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles32, cap32, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            if (quant == 113) {
                return repacked_experts_f16_duo<Q5KTile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles32, cap32, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            if (quant == 120) {
                return repacked_experts_f16_duo<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap128, tiles32, cap32, hidden_f16, parts_f16,
                    coefficients, output, markers, stream);
            }
            return repacked_experts_f16_duo<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap128, tiles32, cap32, hidden_f16, parts_f16,
                coefficients, output, markers, stream);
        }
        if (moe_mode == 3) {
            const int cap192 = (tokens * routes) / 192 + expert_count;
            const int cap128 = expert_count;
            const int cap64 = expert_count;
            const int cap32 = expert_count;
            inkling_expert_tile * tiles128 = wmma_tiles + cap192;
            inkling_expert_tile * tiles64 = tiles128 + cap128;
            inkling_expert_tile * tiles32 = tiles64 + cap64;
            build_expert_work_tri_192<<<1, expert_count, 0, stream>>>(
                tokens, jobs, sizes, wmma_tiles, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32);
            if (const int error = hipGetLastError()) return error;
            if (markers) {
                if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
            }
            if (quant == 140) {
                return repacked_experts_f16_tri_192<NVFP4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                    hidden_f16, parts_f16, coefficients, output, markers, stream, gate_up_scale, down_scale);
            }
            if (quant == 114) {
                return repacked_experts_f16_tri_192<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                    hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            if (quant == 113) {
                return repacked_experts_f16_tri_192<Q5KTile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                    hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            if (quant == 120) {
                return repacked_experts_f16_tri_192<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                    wmma_tiles, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                    hidden_f16, parts_f16, coefficients, output, markers, stream);
            }
            return repacked_experts_f16_tri_192<Q8Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap192, tiles128, cap128, tiles64, cap64, tiles32, cap32,
                hidden_f16, parts_f16, coefficients, output, markers, stream);
        }
        const int cap128 = std::min(512, (tokens * routes) / 65 + 1);
        const int cap64 = expert_count;
        const int cap32 = expert_count;
        inkling_expert_tile * tiles64 = wmma_tiles + cap128;
        inkling_expert_tile * tiles32 = tiles64 + cap64;
        build_expert_work_tri<<<1, expert_count, 0, stream>>>(
            tokens, jobs, sizes, wmma_tiles, cap128, tiles64, cap64, tiles32, cap32);
        if (const int error = hipGetLastError()) return error;
        if (markers) {
            if (const int error = hipEventRecord(static_cast<hipEvent_t>(markers->routed), stream)) return error;
        }
        if (quant == 120) {
            return repacked_experts_f16_tri<IQ4Tile16>(gate_up, down, f16, tokens, jobs,
                wmma_tiles, cap128, tiles64, cap64, tiles32, cap32, hidden_f16, parts_f16,
                coefficients, output, markers, stream);
        }
        return repacked_experts_f16_tri<Q8Tile16>(gate_up, down, f16, tokens, jobs,
            wmma_tiles, cap128, tiles64, cap64, tiles32, cap32, hidden_f16, parts_f16,
            coefficients, output, markers, stream);
    }
    const int tile_n = 32;
    int simd_cap = 0, wmma_cap = 0;
    if (const int error = route_wide_work(tokens, input, router, router_f16, bias, logits, ids, jobs, sizes,
            coefficients, simd_groups, wmma_tiles, 1, tile_n, simd_cap, wmma_cap, markers, stream, f16)) {
        return error;
    }
    if (quant == 140) {
        return repacked_experts_f16<NVFP4Tile16>(gate_up, down, f16, tokens, jobs, wmma_tiles,
            wmma_cap, tile_n, hidden_f16, parts_f16, coefficients, output, markers, stream,
            gate_up_scale, down_scale);
    }
    if (quant == 114) {
        return repacked_experts_f16<Q5KTile16, Q8Tile16>(gate_up, down, f16, tokens, jobs, wmma_tiles,
            wmma_cap, tile_n, hidden_f16, parts_f16, coefficients, output, markers, stream);
    }
    if (quant == 113) {
        return repacked_experts_f16<Q5KTile16>(gate_up, down, f16, tokens, jobs, wmma_tiles,
            wmma_cap, tile_n, hidden_f16, parts_f16, coefficients, output, markers, stream);
    }
    if (quant == 120) {
        return repacked_experts_f16<IQ4Tile16>(gate_up, down, f16, tokens, jobs, wmma_tiles,
            wmma_cap, tile_n, hidden_f16, parts_f16, coefficients, output, markers, stream);
    }
    return repacked_experts_f16<Q8Tile16>(gate_up, down, f16, tokens, jobs, wmma_tiles,
        wmma_cap, tile_n, hidden_f16, parts_f16, coefficients, output, markers, stream);
}

int inkling_moe_wide_f16_ex(int quant, int tokens, const void * gate_up, const void * down, const float * input,
        void * act_f16, int act_f16_ready, const void * router, int router_f16, const float * bias,
        float * logits, int32_t * ids, int32_t * jobs, int32_t * sizes, float * hidden, float * parts,
        float * coefficients, float * output, inkling_expert_group * simd_groups,
        inkling_expert_tile * wmma_tiles, const inkling_moe_markers * markers, void * opaque,
        const float * gate_up_scale, const float * down_scale) {
    if (!output) return hipErrorInvalidValue;
    return inkling_moe_wide_f16_core(quant, tokens, gate_up, down, input, act_f16, act_f16_ready,
        router, router_f16, bias, logits, ids, jobs, sizes, hidden, parts, coefficients, output,
        simd_groups, wmma_tiles, markers, opaque, gate_up_scale, down_scale);
}

int inkling_moe_wide_f16_parts(int quant, int tokens, const void * gate_up, const void * down, const float * input,
        void * act_f16, int act_f16_ready, const void * router, int router_f16, const float * bias,
        float * logits, int32_t * ids, int32_t * jobs, int32_t * sizes, float * hidden, float * parts,
        float * coefficients, inkling_expert_group * simd_groups,
        inkling_expert_tile * wmma_tiles, const inkling_moe_markers * markers, void * opaque,
        const float * gate_up_scale, const float * down_scale) {
    return inkling_moe_wide_f16_core(quant, tokens, gate_up, down, input, act_f16, act_f16_ready,
        router, router_f16, bias, logits, ids, jobs, sizes, hidden, parts, coefficients, nullptr,
        simd_groups, wmma_tiles, markers, opaque, gate_up_scale, down_scale);
}

int inkling_moe_wide_f16(int quant, int tokens, const void * gate_up, const void * down, const float * input,
        void * act_f16, const void * router, int router_f16, const float * bias, float * logits,
        int32_t * ids, int32_t * jobs, int32_t * sizes, float * hidden, float * parts, float * coefficients,
        float * output, inkling_expert_group * simd_groups, inkling_expert_tile * wmma_tiles,
        const inkling_moe_markers * markers, void * opaque) {
    return inkling_moe_wide_f16_ex(quant, tokens, gate_up, down, input, act_f16, 0, router, router_f16,
        bias, logits, ids, jobs, sizes, hidden, parts, coefficients, output, simd_groups, wmma_tiles,
        markers, opaque);
}
