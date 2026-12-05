#ifndef INKLING_LOOP_CONTROLS_H
#define INKLING_LOOP_CONTROLS_H

#include <stdint.h>

#if defined(_WIN32) && defined(INKLING_CONTROLS_BUILD_DLL) && !defined(__HIP_DEVICE_COMPILE__)
#define INKLING_CONTROLS_EXPORT __declspec(dllexport)
#else
#define INKLING_CONTROLS_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Inkling 2 Mini only. All buffers are device F32 in row-major order.
// The previous pass supplies bank[tokens][2][2304]. Queries are [layers][4][2304].
// Writing to separate scratch, normalize the two bank rows once for all layers.
INKLING_CONTROLS_EXPORT int inkling_loop_normalize_bank(
    int tokens, const float * bank, float * normalized, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_normalize_bank_f16(
    int tokens, const float * bank, float * normalized, void * normalized_f16, void * stream);

// The four streams are ordered Q, K, V, FFN. Per-layer device buffers use
// [layers][4][tokens] rows. Output row widths: message 2304, scale 1, partial 64.
// Down weights are [layers][4][64][2][2304]. A non-null partial computes the
// previous-pass half of the down projection before any current input is available.
INKLING_CONTROLS_EXPORT int inkling_loop_prepare(
    int tokens, int layers, const float * normalized, const float * query,
    const float * down, float * message, float * scale, float * partial, void * stream);

// Pass the buffers for one layer. stage=0 evaluates Q/K/V, stage=1 evaluates FFN.
// Input/output and scratch use the same four-stream layout as the prepared layer.
// Norm is [4][2304]. Gain and forget are each [4][2304][64].
// eps is the model's output RMSNorm epsilon. partial may be null for direct projection.
// Scratch row widths: projected 64, merged 2304. Input/output may alias.
INKLING_CONTROLS_EXPORT int inkling_loop_apply(
    int tokens, int stage, float eps, const float * input, const float * message,
    const float * message_scale, const float * partial, const float * down,
    const float * gain, const float * forget, const float * norm, float * projected,
    float * merged, float * output, void * stream);

// Batched FP16 matrix inputs, FP32 accumulation. partial must be prepared.
// inv_rms scratch has 4*tokens floats. Remaining layouts match loop_apply.
INKLING_CONTROLS_EXPORT int inkling_loop_apply_matrix(
    int tokens, int stage, float eps, const float * input, const float * message,
    const float * partial, const float * down, const float * gain, const float * forget,
    const float * norm, float * projected, float * merged, float * inv_rms,
    float * output, void * stream);

// Wide prefill controls that synthesize blended messages on-the-fly from bank_norm[tokens][2][2304]
// and msg_coeff[layers*4*tokens][2], avoiding the [layers*4*tokens][2304] message buffer.
INKLING_CONTROLS_EXPORT int inkling_loop_prepare_wide(
    int tokens, int layers, int use_wmma, const float * bank_norm, const float * query,
    const float * down, float * msg_coeff, float * msg_scale, float * msg_partial, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_apply_wide(
    int tokens, int stage, int use_wmma, float eps, const float * input, const float * bank_norm,
    const float * msg_coeff, const float * msg_partial, const float * down, const float * gain,
    const float * forget, const float * norm, const float * inv_rms, float * projected,
    float * merged, float * output, void * stream);

// Native FP16 control weights + fdot2 / fused batch-1 decode path (with optional Q8_1 / F16 outputs).
INKLING_CONTROLS_EXPORT int inkling_loop_prepare_decode_f16(
    int layers, const float * bank_norm, const void * bank_norm_f16, const float * query,
    const void * down_f16, float * msg_coeff, float * msg_scale, void * msg_f16,
    float * msg_partial, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_apply_decode_f16(
    int stage, float eps, const float * input, const void * input_f16, const float * inv_rms,
    const void * msg_f16, const float * msg_partial,
    const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
    float * projected, void * projected_f16, float * merged, float * block_sq,
    float * out_f32, void * out_f16, void * out_q8,
    uint32_t * done_counters, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_ffn_read_apply_decode_f16(
    const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
    int row_count, const float * ffn_read, float eps,
    const void * msg_f16, const float * msg_partial,
    const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
    float * projected, void * projected_f16, float * merged, float * block_sq,
    float * out_f32, void * out_f16, void * out_q8,
    uint32_t * done_counters, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_ffn_read_apply_router_decode_f16(
    const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
    int row_count, const float * ffn_read, float eps,
    const void * msg_f16, const float * msg_partial,
    const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
    float * projected, void * projected_f16, float * merged, float * block_sq,
    float * out_f32, void * out_f16, void * out_q8,
    const void * router_f16, const float * router_bias, float * router_logits,
    void * groups, float * coefficients, uint32_t * done_router,
    uint32_t * done_counters, void * stream);

INKLING_CONTROLS_EXPORT int inkling_ffn_read_router_decode_f16(
    const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
    int row_count, const float * ffn_read, const float * ffn_norm, float eps,
    float * scratch_merged, float * out_f32, void * out_f16, void * out_q8,
    const void * router_f16, const float * router_bias, float * router_logits,
    void * groups, float * coefficients, uint32_t * done_router,
    uint32_t * done_counters, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_attn_read_apply_decode_f16(
    const float * r0, const float * r1, const float * r2, const float * r3, const float * r4,
    int row_count, int multi_query, const float * attn_read, float eps,
    float * input_scratch, void * input_f16_scratch,
    const void * msg_f16, const float * msg_partial,
    const void * down_f16, const void * gain_f16, const void * forget_f16, const float * norm,
    float * projected, void * projected_f16, float * merged, float * block_sq,
    float * out_f32, void * out_f16, void * out_q8,
    uint32_t * done_counters, void * stream);

// Wide prefill controls using FP16 weights (down_f16, gain_f16, forget_f16).
INKLING_CONTROLS_EXPORT int inkling_loop_prepare_wide_f16(
    int tokens, int layers, int use_wmma, const float * bank_norm, const float * query,
    const void * down_f16, float * msg_coeff, float * msg_scale, float * msg_partial, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_apply_wide_f16(
    int tokens, int stage, int use_wmma, float eps, const float * input, const float * bank_norm,
    const float * msg_coeff, const float * msg_partial, const void * down_f16, const void * gain_f16,
    const void * forget_f16, const float * norm, const float * inv_rms, float * projected,
    float * merged, float * output, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_apply_wide_f16_ex(
    int tokens, int stage, int use_wmma, float eps, const float * input, const float * bank_norm,
    const float * msg_coeff, const float * msg_partial, const void * down_f16, const void * gain_f16,
    const void * forget_f16, const float * norm, const float * inv_rms, float * projected,
    float * merged, float * output, void * out_f16, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_apply_verify_q8(
    int tokens, int stage, float eps, const float * input, const float * bank_norm,
    const float * msg_coeff, const float * msg_partial, const void * down_f16, const void * gain_f16,
    const void * forget_f16, const float * norm, const float * inv_rms, float * projected,
    float * merged, float * block_sq, float * output_f32, void * out_q8, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_apply_verify_q8_w(
    int tokens, int stage, float eps, const float * input, const float * bank_norm,
    const float * msg_coeff, const float * msg_partial, const void * down_f16,
    const int8_t * gain_q8_q, const void * gain_q8_sc,
    const int8_t * forget_q8_q, const void * forget_q8_sc,
    const float * norm, const float * inv_rms, float * projected,
    float * merged, float * block_sq, float * output_f32, void * out_q8, void * stream);

INKLING_CONTROLS_EXPORT int inkling_loop_apply_verify_q8_w_fused(
    int tokens, int stage, float eps, const float * input, const float * bank_norm,
    const float * msg_coeff, const float * msg_partial, const void * down_f16,
    const int8_t * gain_q8_q, const void * gain_q8_sc,
    const int8_t * forget_q8_q, const void * forget_q8_sc,
    const float * norm, const float * inv_rms, float * projected,
    float * merged, float * block_sq, float * output_f32, void * out_q8,
    uint32_t * done_counters, void * stream);

#ifdef __cplusplus
}
#endif

#endif
