#ifndef INKLING_DFLASH2_H
#define INKLING_DFLASH2_H

#include <stdint.h>

#if defined(_WIN32) && defined(INKLING_DFLASH2_BUILD_DLL) && !defined(__HIP_DEVICE_COMPILE__)
#define INKLING_DFLASH2_EXPORT __declspec(dllexport)
#else
#define INKLING_DFLASH2_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inkling_dflash2_layer_weights {
    const float * input_layernorm;          // [2304] F32
    const float * attn_conv_base;           // [2, 2, 2304] F32
    const void  * attn_conv_proj;           // [576, 2304] Q8Tile16
    const void  * q_proj;                   // [4096, 2304] Q8Tile16
    const void  * k_proj;                   // [1024, 2304] Q8Tile16
    const void  * v_proj;                   // [1024, 2304] Q8Tile16
    const float * q_norm;                   // [128] F32
    const float * k_norm;                   // [128] F32
    const void  * o_proj;                   // [2304, 4096] Q8Tile16
    const float * post_attention_layernorm; // [2304] F32
    const float * mlp_conv_base;            // [2, 2, 2304] F32
    const void  * mlp_conv_proj;            // [576, 2304] Q8Tile16
    const void  * gate_proj;                // [6912, 2304] Q8Tile16
    const void  * up_proj;                  // [6912, 2304] Q8Tile16
    const void  * down_proj;                // [2304, 6912] Q8Tile16
} inkling_dflash2_layer_weights;

typedef struct inkling_dflash2_weights {
    // Shared target Decoder GPU pointers (not owned by DFlash2 session)
    const void  * target_embedding;         // [201024, 2304] Q8_0
    const float * target_embedding_norm;    // [2304] F32
    const void  * target_head;              // [201024, 2304] Q8Tile16
    int32_t       valid_vocab_size;         // 200058

    // Optional draft-owned Q4Tile16 or shared Decoder Q2/Q4 shadow copy of target_head
    const void  * target_head_q4;           // [200058, 2304] DfQ4Tile16, Q2HeadTile16, or Q4HeadTile16 (optional)
    int32_t       weight_quant;             // 0 = Q8Tile16, 1 = DfQ4Tile16 (group-16 FP16 scales)
    int32_t       cb_quant;                 // 0 = BF16 [201024, 256], 1 = DfQ8Row256 [201024]

    // Draft-owned GPU pointers
    const void  * fc;                       // [2304, 9216] Q8Tile16 or DfQ4Tile16
    const float * hidden_norm;              // [2304] F32
    const float * norm;                     // [2304] F32
    const void  * selector_hidden_proj;     // [256, 2304] Q8Tile16 or DfQ4Tile16
    const void  * selector_pred_cb;         // [201024, 256] BF16 or DfQ8Row256
    const void  * selector_succ_cb;         // [201024, 256] BF16 or DfQ8Row256
    inkling_dflash2_layer_weights layers[5];
    int32_t       target_head_bits;         // 0 = default (DfQ4Tile16 if target_head_q4 else Q8), 2 = Q2HeadTile16, 4 = Q4HeadTile16, 8 = force Q8
} inkling_dflash2_weights;

#define INKLING_DFLASH2_MAX_BLOCK 16
#define INKLING_DFLASH2_MAX_PRED  15
#define INKLING_DFLASH2_MAX_VERIFY 32

typedef struct inkling_dflash2_draft_out {
    int32_t draft_tokens[INKLING_DFLASH2_MAX_PRED];
    int32_t pred_count;
    int32_t cand_ids[INKLING_DFLASH2_MAX_PRED][16];
    float   q_probs[INKLING_DFLASH2_MAX_PRED][16];
    float   conf[INKLING_DFLASH2_MAX_PRED]; // calibrated T=1 top-1 softmax prob (available even at T=0!)
} inkling_dflash2_draft_out;

// Parallel UBTree candidate tree built on GPU (1..16 nodes, root at index 0).
// Nodes are ordered by descending reach probability so any prefix [:b] (b=4,8,12,16)
// is the optimal UBTree of budget b with cumulative expected accepted length est_tau[b-1].
typedef struct inkling_dflash2_tree_out {
    int32_t  node_count;                        // 1..16 (root + up to 15 draft nodes)
    int32_t  tokens[INKLING_DFLASH2_MAX_BLOCK]; // tokens[0] = anchor_token
    int8_t   parent[INKLING_DFLASH2_MAX_BLOCK]; // parent[0] = -1, parent[i] in [0..i-1]
    int8_t   depth[INKLING_DFLASH2_MAX_BLOCK];  // depth[0] = 0, depth[i] in [1..15]
    uint16_t mask[INKLING_DFLASH2_MAX_BLOCK];   // ancestor bitmask including self
    float    est_tau[INKLING_DFLASH2_MAX_BLOCK];// cumulative E[tau] for prefix [:b]
    float    root_top1_conf;                    // calibrated T=1 top-1 prob at depth 0
} inkling_dflash2_tree_out;

#define INKLING_DFLASH2_COLLECT_CAP 2048

typedef struct inkling_dflash2_sample_row {
    float   max_logit;
    float   sum_exp;
    int32_t collect_count;
    int32_t nonfinite;
    float   cand_logits[16];
    int32_t collect_ids[INKLING_DFLASH2_COLLECT_CAP];
    float   collect_vals[INKLING_DFLASH2_COLLECT_CAP];
} inkling_dflash2_sample_row;

typedef struct inkling_dflash2_sample_out {
    inkling_dflash2_sample_row rows[INKLING_DFLASH2_MAX_VERIFY];
} inkling_dflash2_sample_out;

typedef struct inkling_dflash2_session inkling_dflash2_session;

// Quantize & repack a row-major [rows, cols] BF16 matrix into Arcan Q8Tile16 on GPU.
// rows must be multiple of 16, cols must be multiple of 32.
INKLING_DFLASH2_EXPORT int inkling_dflash2_quantize_bf16_to_q8tile16(
    const void * src_bf16, void * dst_q8tile16, int rows, int cols, void * stream);

// Quantize & repack a row-major [rows, cols] BF16 matrix into DfQ4Tile16 (320 B/tile, group-16 FP16 scales).
INKLING_DFLASH2_EXPORT int inkling_dflash2_quantize_bf16_to_q4tile16(
    const void * src_bf16, void * dst_q4tile16, int rows, int cols, void * stream);

// Repack an existing Q8Tile16 matrix (e.g. target_head) into DfQ4Tile16 directly on GPU.
INKLING_DFLASH2_EXPORT int inkling_dflash2_repack_q8tile16_to_q4tile16(
    const void * src_q8tile16, void * dst_q4tile16, int rows, int cols, void * stream);

// Quantize a [rows, 256] BF16 selector codebook into DfQ8Row256 (260 B/row, halves VRAM!).
INKLING_DFLASH2_EXPORT int inkling_dflash2_quantize_bf16_to_q8row256(
    const void * src_bf16, void * dst_q8row256, int rows, void * stream);

INKLING_DFLASH2_EXPORT int inkling_dflash2_create(
    const inkling_dflash2_weights * weights, void * stream, inkling_dflash2_session ** out);

INKLING_DFLASH2_EXPORT int inkling_dflash2_destroy(inkling_dflash2_session * session);
INKLING_DFLASH2_EXPORT int inkling_dflash2_reset(inkling_dflash2_session * session);
INKLING_DFLASH2_EXPORT int inkling_dflash2_snapshot_size(const inkling_dflash2_session * session, uint64_t * out_bytes);
INKLING_DFLASH2_EXPORT int inkling_dflash2_save_state(
    inkling_dflash2_session * session, void * host_dst, uint64_t dst_bytes, int * out_ctx_end, int * out_ctx_valid);
INKLING_DFLASH2_EXPORT int inkling_dflash2_restore_state(
    inkling_dflash2_session * session, const void * host_src, uint64_t src_bytes, int ctx_end, int ctx_valid);
INKLING_DFLASH2_EXPORT int inkling_dflash2_enable_graph(inkling_dflash2_session * session, int enabled);
INKLING_DFLASH2_EXPORT int inkling_dflash2_set_top_p(inkling_dflash2_session * session, float top_p);

// Ingest target aux features [count, 9216] F32 (on GPU!) for absolute positions
// [start_pos .. start_pos + count - 1] into the 5-layer sliding_window=2048 ring KV cache.
INKLING_DFLASH2_EXPORT int inkling_dflash2_ingest_ctx(
    inkling_dflash2_session * session, const float * d_aux_features, int count, int start_pos);

// Run 1 parallel DFlash2 block [anchor_token, 200056 x (block_size-1)] (block_size = 8 or 12)
// at [start_pos .. start_pos+block_size-1], shared target LM head top-16, and on-GPU CandidateSelector.
INKLING_DFLASH2_EXPORT int inkling_dflash2_draft(
    inkling_dflash2_session * session, int anchor_token, int start_pos,
    float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out);

INKLING_DFLASH2_EXPORT int inkling_dflash2_draft_ex(
    inkling_dflash2_session * session, int anchor_token, int start_pos, int block_size,
    float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out);

// Combined fast decode step: ingest `accepted` (0..16) target aux rows at [ingest_start_pos..]
// and immediately draft next (block_size-1) tokens from `anchor_token` at `draft_start_pos`.
INKLING_DFLASH2_EXPORT int inkling_dflash2_step_and_draft(
    inkling_dflash2_session * session, const float * d_aux_features, int accepted,
    int ingest_start_pos, int anchor_token, int draft_start_pos,
    float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out);

INKLING_DFLASH2_EXPORT int inkling_dflash2_step_and_draft_ex(
    inkling_dflash2_session * session, const float * d_aux_features, int accepted,
    int ingest_start_pos, int anchor_token, int draft_start_pos, int block_size,
    float temperature, uint64_t rng_seed, inkling_dflash2_draft_out * host_out);

// Parallel UBTree drafting (block_size = 8, 12, or 16) with Depth Calibration on GPU.
INKLING_DFLASH2_EXPORT int inkling_dflash2_draft_tree(
    inkling_dflash2_session * session, int anchor_token, int start_pos, int block_size,
    inkling_dflash2_tree_out * host_out);

INKLING_DFLASH2_EXPORT int inkling_dflash2_step_and_draft_tree(
    inkling_dflash2_session * session, const float * d_aux_features, int accepted,
    int ingest_start_pos, int anchor_token, int draft_start_pos, int block_size,
    inkling_dflash2_tree_out * host_out);

// GPU-side penalty + max/sum_exp + high-prob token collection for zero-overhead T>0 lossless rejection sampling.
// Returns pointer to session's persistent host-mapped sample buffer via *out_ptr (valid until next call).
INKLING_DFLASH2_EXPORT int inkling_dflash2_prep_verify_sample(
    inkling_dflash2_session * session, float * d_logits8, int count, int vocab_size,
    float temperature, const int32_t * draft_tokens_host,
    const int32_t * pen_ids_host, const int32_t * pen_counts_host, int pen_len,
    float repeat_penalty, float presence_penalty, float frequency_penalty,
    const inkling_dflash2_sample_out ** out_ptr);

// Tree-aware variant of prep_verify_sample: applies exact ancestor-path penalties per tree node
// using tree_masks_host[row] (bitmask including root 0 and self; extra tokens are bits >= 1).
INKLING_DFLASH2_EXPORT int inkling_dflash2_prep_verify_sample_tree(
    inkling_dflash2_session * session, float * d_logits8, int count, int vocab_size,
    float temperature, const int32_t * tree_tokens_host, const uint16_t * tree_masks_host,
    const int32_t * pen_ids_host, const int32_t * pen_counts_host, int pen_len,
    float repeat_penalty, float presence_penalty, float frequency_penalty,
    const inkling_dflash2_sample_out ** out_ptr);

#ifdef __cplusplus
}
#endif

#endif
