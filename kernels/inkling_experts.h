#ifndef INKLING_EXPERTS_H
#define INKLING_EXPERTS_H

#include <stdint.h>

#if defined(_WIN32) && defined(INKLING_BUILD_DLL) && !defined(__HIP_DEVICE_COMPILE__)
#define INKLING_EXPORT __declspec(dllexport)
#else
#define INKLING_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inkling_expert_group {
    int32_t expert;
    int32_t count;
    int32_t jobs[4];
} inkling_expert_group;

typedef struct inkling_expert_tile {
    int32_t expert;
    int32_t first_job;
    int32_t count;
} inkling_expert_tile;

// Quant is the GGUF type: Q8_0 (8) or IQ4_NL (20). Tokens must be in [1, 4].
// The resident gate/up and down banks use GGUF layout with 128 experts.
// Input and output are tokens x 2304 F32. Buffers belong to the caller.
// Scratch sizes in floats: activations = tokens x 8 x 1152,
// contributions = tokens x 8 x 2304, coefficients = tokens x 8.
// Each job (token * 8 + route) occurs in exactly one group, whose capacity
// is one or four. A negative expert ID disables an unused group.
INKLING_EXPORT int inkling_experts_forward(
    int quant, int capacity, const void * gate_up, const void * down, const float * input,
    const inkling_expert_group * groups, int group_count, int tokens, float * activations,
    float * contributions, const float * coefficients, float * output, void * stream);

// Route on device from the model's normalized FFN input.
// Router weights are 128 x 2304 F32 and bias is a vector of 128 F32.
// Additional scratch: logits = tokens x 128 floats and groups = tokens x 8 records.
INKLING_EXPORT int inkling_moe_forward(
    int quant, int tokens, const void * gate_up, const void * down, const float * input,
    const float * router, const float * bias, float * logits, inkling_expert_group * groups,
    float * activations, float * contributions, float * coefficients, float * output, void * stream);

// HIP events supplied by the diagnostic profiler, in execution order.
typedef struct inkling_moe_markers {
    void * routed, * gate_up, * down;
} inkling_moe_markers;

INKLING_EXPORT int inkling_moe_forward_profiled(
    int quant, int tokens, const void * gate_up, const void * down, const float * input,
    const float * router, const float * bias, float * logits, inkling_expert_group * groups,
    float * activations, float * contributions, float * coefficients, float * output,
    const inkling_moe_markers * markers, void * stream);

INKLING_EXPORT int inkling_moe_forward_profiled_ex(
    int quant, int tokens, const void * gate_up, const void * down, const float * input,
    const void * router, int router_f16, const float * bias, float * logits, inkling_expert_group * groups,
    float * activations, float * contributions, float * coefficients, float * output,
    const inkling_moe_markers * markers, void * stream);

typedef struct inkling_next_read {
    const float * rows[5];
    int32_t row_count;
    int32_t multi_query;
    int32_t out_streams;
    int32_t pad;
    const float * query;
    const float * gamma;
    float epsilon;
    float * out_f32;
    void * out_f16;
    void * out_q8;
    float * out_rms;
    float * prelude_copy;
    uint32_t * done_counter;
    float * down_partials;
    uint32_t * done_tile;
    uint32_t * done_sense;
} inkling_next_read;

// Batch-1 fused MoE decode: fdot2 FP16 router, Wave-32 top-8, sdot4 repacked gate/up + SiTU -> Q8_1,
// fused sdot4 repacked down + route combine + FFN post_conv + residual addition.
INKLING_EXPORT int inkling_moe_decode_q8(
    int quant, const void * gate_up, const void * down, const void * input_f16,
    const void * input_q8, const void * router_f16, const float * bias, float * logits,
    inkling_expert_group * groups, void * hidden_q8, float * coefficients,
    const float * ffn_conv, float * ffn_history, const float * residual_in,
    float * residual_out, float * undo_ffn_conv, const int32_t * pos_ptr, int pos_immediate,
    uint32_t * done_router, const inkling_moe_markers * markers, void * stream);

INKLING_EXPORT int inkling_moe_decode_q8_ex(
    int quant, const void * gate_up, const void * down, const void * input_f16,
    const void * input_q8, const void * router_f16, const float * bias, float * logits,
    inkling_expert_group * groups, void * hidden_q8, float * coefficients,
    const float * ffn_conv, float * ffn_history, const float * residual_in,
    float * residual_out, float * undo_ffn_conv, const int32_t * pos_ptr, int pos_immediate,
    uint32_t * done_router, const inkling_next_read * next_read,
    const inkling_moe_markers * markers, void * stream);

// Device-resident next_read descriptor variant (next_mode: -1 none, 0 single-query, 1 multi-query).
INKLING_EXPORT int inkling_moe_decode_q8_dev(
    int quant, const void * gate_up, const void * down, const void * input_f16,
    const void * input_q8, const void * router_f16, const float * bias, float * logits,
    inkling_expert_group * groups, void * hidden_q8, float * coefficients,
    const float * ffn_conv, float * ffn_history, const float * residual_in,
    float * residual_out, float * undo_ffn_conv, const int32_t * pos_ptr, int pos_immediate,
    uint32_t * done_router, const inkling_next_read * d_next_read, int next_mode,
    const inkling_moe_markers * markers, void * stream);

INKLING_EXPORT void inkling_experts_set_skip_mask(int mask);
INKLING_EXPORT int inkling_experts_ensure_decode_scratch(void);

// Quant is Q8_0 (8), IQ4_NL (20), or their repacked 16-row tile forms (108, 120).
// Group up to 1024 positions by expert. When wmma_tiles is non-null, tokens <= 32
// split small (1..4) experts on simd_groups and >=5 on WMMA; tokens > 32 route all
// active experts onto WMMA. When wmma_tiles is null, all groups run exact SIMD.
// Beyond regular scratch, route_ids needs tokens*8 ints, expert_jobs needs
// 128*tokens ints and expert_sizes needs 128 ints.
INKLING_EXPORT int inkling_moe_wide(
    int quant, int tokens, const void * gate_up, const void * down, const float * input,
    const float * router, const float * bias, float * logits, int32_t * route_ids,
    int32_t * expert_jobs, int32_t * expert_sizes, float * hidden, float * contributions,
    float * coefficients, float * output, inkling_expert_group * simd_groups,
    inkling_expert_tile * wmma_tiles, const inkling_moe_markers * markers, void * stream);

// Fast gfx1100 FP16 WMMA path for repacked tiles (tokens > 32). Uses caller-provided
// scratch act_f16[tokens * 2304] (_Float16), and stores FP16 intermediate/output tensors
// inside hidden and parts. Falls back to inkling_moe_wide when tokens <= 32 or un-repacked.
INKLING_EXPORT int inkling_moe_wide_f16(
    int quant, int tokens, const void * gate_up, const void * down, const float * input,
    void * act_f16, const void * router, int router_f16, const float * bias, float * logits,
    int32_t * route_ids, int32_t * expert_jobs, int32_t * expert_sizes, float * hidden,
    float * parts, float * coefficients, float * output, inkling_expert_group * simd_groups,
    inkling_expert_tile * wmma_tiles, const inkling_moe_markers * markers, void * stream);

INKLING_EXPORT int inkling_moe_wide_f16_ex(
    int quant, int tokens, const void * gate_up, const void * down, const float * input,
    void * act_f16, int act_f16_ready, const void * router, int router_f16, const float * bias,
    float * logits, int32_t * route_ids, int32_t * expert_jobs, int32_t * expert_sizes,
    float * hidden, float * parts, float * coefficients, float * output,
    inkling_expert_group * simd_groups, inkling_expert_tile * wmma_tiles,
    const inkling_moe_markers * markers, void * stream,
    const float * gate_up_scale = nullptr, const float * down_scale = nullptr);

INKLING_EXPORT int inkling_moe_wide_f16_parts(
    int quant, int tokens, const void * gate_up, const void * down, const float * input,
    void * act_f16, int act_f16_ready, const void * router, int router_f16, const float * bias,
    float * logits, int32_t * route_ids, int32_t * expert_jobs, int32_t * expert_sizes,
    float * hidden, float * parts, float * coefficients, inkling_expert_group * simd_groups,
    inkling_expert_tile * wmma_tiles, const inkling_moe_markers * markers, void * stream,
    const float * gate_up_scale = nullptr, const float * down_scale = nullptr);

// Repack raw expert weights (quant 8 -> 108 Q8Tile16, 20 -> 120 IQ4Tile16,
// 40 -> 140 NVFP4Tile16, 13 -> 108 Q8Tile16 from Q5_K) on GPU.
INKLING_EXPORT int inkling_repack_experts(
    int quant, const void * src, void * dst, int experts, int rows, int cols, void * stream);

#ifdef __cplusplus
}
#endif

#endif
