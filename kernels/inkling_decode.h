#ifndef INKLING_DECODE_H
#define INKLING_DECODE_H

#include <stdint.h>

#if defined(_WIN32) && defined(INKLING_DECODE_BUILD_DLL) && !defined(__HIP_DEVICE_COMPILE__)
#define INKLING_DECODE_EXPORT __declspec(dllexport)
#else
#define INKLING_DECODE_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Device pointers to the fixed Inkling 2 Mini GGUF tensors. Dense matrices and
// embeddings are Q8_0. Controls and the remaining small tensors are F32.
typedef struct inkling_layer_weights {
    const void * q, * k, * v, * o, * gate, * rel, * sink, * k_dyn, * v_dyn;
    const float * q_clip, * rel_clip, * rel_bias, * attn_norm;
    const float * attn_read, * ffn_read, * ffn_norm;
    const float * k_conv, * v_conv, * attn_conv, * ffn_conv;
    const float * router, * router_bias;
    const void * gate_up, * down;
    const float * gate_up_scale, * down_scale;
    const float * ctrl_gain, * ctrl_forget, * ctrl_norm;
    int32_t expert_quant;
    int32_t windowed;
} inkling_layer_weights;

typedef struct inkling_weights {
    const void * embedding, * head;
    const float * embedding_norm, * head_norm, * head_read;
    const float * ctrl_query, * ctrl_down;
    inkling_layer_weights layers[24];
    int32_t repacked_dense;
    int32_t f16_controls;
    int32_t f16_router;
    int32_t repacked_head;
} inkling_weights;

// Repack Q8_0 rows x cols dense weights into 16-row padded Q8Tile16 blocks on GPU.
INKLING_DECODE_EXPORT int inkling_repack_q8(const void * src, void * dst, int rows, int cols, void * stream);

typedef struct inkling_session inkling_session;

enum inkling_kv_type {
    INKLING_KV_Q8 = 0,
    INKLING_KV_Q4 = 1,
};

typedef struct inkling_kv_stats {
    int32_t kv_type;
    int32_t page_tokens;
    int32_t allocated_pages;
    int32_t max_pages;
    uint64_t page_bytes;
    uint64_t total_bytes;
} inkling_kv_stats;

// One text sequence and one HIP stream. Weights must outlive the session.
INKLING_DECODE_EXPORT int inkling_session_create(const inkling_weights * weights,
    int context, void * stream, inkling_session ** out);
INKLING_DECODE_EXPORT int inkling_session_create_ex(const inkling_weights * weights,
    int context, int kv_type, void * stream, inkling_session ** out);
INKLING_DECODE_EXPORT int inkling_session_reserve_kv(inkling_session * session, int tokens);
INKLING_DECODE_EXPORT int inkling_session_kv_stats(const inkling_session * session, inkling_kv_stats * out);
INKLING_DECODE_EXPORT int inkling_session_release_wide(inkling_session * session);
INKLING_DECODE_EXPORT int inkling_session_set_stream(inkling_session * session, void * stream);
INKLING_DECODE_EXPORT int inkling_session_reset(inkling_session * session);
INKLING_DECODE_EXPORT int inkling_session_destroy(inkling_session * session);
INKLING_DECODE_EXPORT int inkling_session_enable_graph(inkling_session * session, int enabled);
INKLING_DECODE_EXPORT int inkling_session_enable_prefill_matrix(inkling_session * session, int enabled);

// Save overwritten state for up to four tentative tokens. Settle with the
// accepted prefix size; rejected tokens are restored in reverse order.
INKLING_DECODE_EXPORT int inkling_session_begin_draft(inkling_session * session);
INKLING_DECODE_EXPORT int inkling_session_settle_draft(inkling_session * session, int accepted);

// Submit one token. logits may be null to skip the head. The optional device
// trace contains 48 x 2304 F32 activations after each logical layer visit.
INKLING_DECODE_EXPORT int inkling_session_step(inkling_session * session,
    int token, float * logits, float * trace);

// Submit one token and compute greedy argmax on GPU, writing the chosen token ID
// (-1 if any logit is non-finite) to device pointer out_token. If logits is non-null,
// full softcapped logits are also written. Compatible with HIP Graph capture.
INKLING_DECODE_EXPORT int inkling_session_step_argmax(inkling_session * session,
    int token, int32_t * out_token, float * logits);

// Process up to 1024 consecutive prompt tokens. Causality is preserved within
// each visit. With all_logits=0 only the last row is written, or all rows when
// all_logits=1. A non-null trace contains count x 48 x 2304 F32 activations.
// This entry point is for a committed prefix, outside a draft.
INKLING_DECODE_EXPORT int inkling_session_prefill(inkling_session * session,
    const int32_t * tokens, int count, float * logits, int all_logits, float * trace);

typedef struct inkling_step_timings {
    float total_ms, attention_ms, ffn_input_ms, moe_ms, ffn_tail_ms, head_ms;
} inkling_step_timings;

// Diagnostic, synchronous step. HIP events mark the boundaries inside a visit.
INKLING_DECODE_EXPORT int inkling_session_profile_step(inkling_session * session,
    int token, float * logits, inkling_step_timings * timings);

typedef struct inkling_phase_timings {
    float total_ms, attn_inputs_ms, qkv_ms, kv_setup_ms, kv_scan_ms, attn_output_ms;
    float ffn_inputs_ms, router_ms, gate_up_ms, down_ms, combine_ms, ffn_tail_ms, head_ms;
} inkling_phase_timings;

// Profiles either one decode token or one prompt block, with final-token logits.
// The prompt block reports cache write and attention scan together in kv_scan_ms.
INKLING_DECODE_EXPORT int inkling_session_profile_phases(inkling_session * session,
    const int32_t * tokens, int count, float * logits, inkling_phase_timings * timings);

#ifdef __cplusplus
}
#endif

#endif
