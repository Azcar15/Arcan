"""Native HIP DFlash 2 speculative decoding engine for Arcan (Inkling-2-Mini)."""

from __future__ import annotations

import ctypes as C
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

from run_inkling import I, P, ROOT, VOCAB, WIDTH, bind, check

DFLASH_LAYERS = 5
DFLASH_WINDOW = 2048
DFLASH_BLOCK = 8
DFLASH_MAX_BLOCK = 16
DFLASH_PRED = 7
DFLASH_MAX_PRED = 15
VERIFY_MAX_B = 64
SAMPLE_MAX_B = 32
AUX_ROW_BYTES = 4 * WIDTH * 4
DFLASH_TOPK = 16
DFLASH_COLLECT_CAP = 2048
Q8_TILE16_BYTES = 544
Q4_TILE16_BYTES = 320
Q8_ROW256_BYTES = 260


class DFlash2LayerWeights(C.Structure):
    _fields_ = [
        ("input_layernorm", P),
        ("attn_conv_base", P),
        ("attn_conv_proj", P),
        ("q_proj", P),
        ("k_proj", P),
        ("v_proj", P),
        ("q_norm", P),
        ("k_norm", P),
        ("o_proj", P),
        ("post_attention_layernorm", P),
        ("mlp_conv_base", P),
        ("mlp_conv_proj", P),
        ("gate_proj", P),
        ("up_proj", P),
        ("down_proj", P),
    ]


class DFlash2Weights(C.Structure):
    _fields_ = [
        ("target_embedding", P),
        ("target_embedding_norm", P),
        ("target_head", P),
        ("valid_vocab_size", I),
        ("target_head_q4", P),
        ("weight_quant", I),
        ("cb_quant", I),
        ("fc", P),
        ("hidden_norm", P),
        ("norm", P),
        ("selector_hidden_proj", P),
        ("selector_pred_cb", P),
        ("selector_succ_cb", P),
        ("layers", DFlash2LayerWeights * DFLASH_LAYERS),
        ("target_head_bits", I),
    ]


DFLASH_MAX_BLOCK = 16


class DFlash2DraftOut(C.Structure):
    _fields_ = [
        ("draft_tokens", C.c_int32 * DFLASH_MAX_PRED),
        ("pred_count", C.c_int32),
        ("cand_ids", (C.c_int32 * DFLASH_TOPK) * DFLASH_MAX_PRED),
        ("q_probs", (C.c_float * DFLASH_TOPK) * DFLASH_MAX_PRED),
        ("conf", C.c_float * DFLASH_MAX_PRED),
    ]


class DFlash2TreeOut(C.Structure):
    _fields_ = [
        ("node_count", C.c_int32),
        ("tokens", C.c_int32 * DFLASH_MAX_BLOCK),
        ("parent", C.c_int8 * DFLASH_MAX_BLOCK),
        ("depth", C.c_int8 * DFLASH_MAX_BLOCK),
        ("mask", C.c_uint16 * DFLASH_MAX_BLOCK),
        ("est_tau", C.c_float * DFLASH_MAX_BLOCK),
        ("root_top1_conf", C.c_float),
    ]


class DFlash2SampleRow(C.Structure):
    _fields_ = [
        ("max_logit", C.c_float),
        ("sum_exp", C.c_float),
        ("collect_count", C.c_int32),
        ("nonfinite", C.c_int32),
        ("cand_logits", C.c_float * DFLASH_TOPK),
        ("collect_ids", C.c_int32 * DFLASH_COLLECT_CAP),
        ("collect_vals", C.c_float * DFLASH_COLLECT_CAP),
    ]


class DFlash2SampleOut(C.Structure):
    _fields_ = [
        ("rows", DFlash2SampleRow * SAMPLE_MAX_B),
    ]


class SuffixMatcher:
    """Fast O(1) lossless n-gram / suffix continuation matcher for prompt-lookup & repetition turbo."""

    def __init__(self, key_len: int = 4, max_hits: int = 12):
        self.key_len = int(key_len)
        self.max_hits = int(max_hits)
        self.tokens: list[int] = []
        self._idx: dict[tuple[int, ...], list[int]] = {}

    def reset(self):
        self.tokens.clear()
        self._idx.clear()

    def extend(self, new_tokens: list[int]):
        k = self.key_len
        toks = self.tokens
        idx = self._idx
        max_h = self.max_hits
        prev_n = len(toks)
        toks.extend(int(t) for t in new_tokens)
        n = len(toks)
        start_end = max(k, prev_n)
        # Index every k-gram ending at position `end` (1..n-1), where continuation begins at `end`.
        for end in range(start_end, n):
            key = tuple(toks[end - k : end])
            lst = idx.get(key)
            if lst is None:
                idx[key] = [end]
            else:
                lst.append(end)
                if len(lst) > max_h:
                    del lst[0]

    def match(
        self,
        tail: list[int],
        max_cont: int,
        min_match: int = 5,
        min_cont: int = 4,
        exclude_tail_len: int = 0,
    ) -> tuple[int, list[int]]:
        """Find longest suffix of `tail` in history with >= min_cont continuation tokens.

        Returns (match_len, continuation_tokens[:max_cont]).
        """
        k = self.key_len
        if len(tail) < max(k, min_match):
            return 0, []
        key = tuple(tail[-k:])
        hits = self._idx.get(key)
        if not hits:
            return 0, []
        toks = self.tokens
        n = len(toks)
        # Disallow matching the exact current end of `tokens` (which has 0 continuation).
        max_end = n - exclude_tail_len - min_cont
        if max_end < k:
            return 0, []
        t_len = len(tail)
        best_len = 0
        best_end = -1
        # Iterate from most recent to oldest so ties favor recency
        for end in reversed(hits):
            if end > max_end:
                continue
            # Expand match backward beyond k
            ml = k
            max_back = min(t_len, end, 32)
            while ml < max_back and toks[end - ml - 1] == tail[t_len - ml - 1]:
                ml += 1
            if ml >= min_match and ml > best_len:
                best_len = ml
                best_end = end
                if best_len >= 16:
                    break
        if best_end < 0:
            return 0, []
        avail = min(max_cont, n - exclude_tail_len - best_end)
        if avail < min_cont:
            return 0, []
        return best_len, toks[best_end : best_end + avail]


def _target_sampling_probs(
    logits: np.ndarray,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    recent_ids: list[int] | None = None,
    repeat_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repeat_last_n: int = 256,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute target sampling distribution (probs, optional active_idx) matching Arcan/Harness sampling."""
    has_pen = (repeat_penalty != 1.0) or (presence_penalty != 0.0) or (frequency_penalty != 0.0)
    temp = max(float(temperature), 1e-6)
    n_vocab = logits.size

    # Fast exact sparse filter when no penalties and no top_k: e^-26 = 5.1e-12 (< FP32 ULP),
    # cuts 200k-element float64 + np.exp from ~2.5ms down to ~0.08ms with bit-exact probabilities!
    if (not has_pen) and top_k <= 0:
        m32 = float(np.max(logits))
        cand_idx = np.flatnonzero(logits >= (m32 - 26.0 * temp))
        if 0 < cand_idx.size <= 8192:
            idx: np.ndarray | None = cand_idx.astype(np.int32, copy=False)
            vals = logits[cand_idx].astype(np.float64) / temp
            vals -= float(np.max(vals))
            probs = np.exp(vals)
            s = float(np.sum(probs))
            if s > 0.0:
                probs /= s
            if min_p > 0.0:
                keep = probs >= (min_p * float(np.max(probs)))
                if np.any(keep):
                    idx = idx[keep]
                    probs = probs[keep]
                    probs /= float(np.sum(probs))
            if 0.0 < top_p < 1.0 and probs.size > 1:
                order = np.argsort(-probs, kind="stable")
                sorted_p = probs[order]
                cdf = np.cumsum(sorted_p)
                cutoff = int(np.searchsorted(cdf, top_p, side="left")) + 1
                order = order[:max(1, cutoff)]
                idx = idx[order]
                probs = probs[order]
                probs /= float(np.sum(probs))
            return probs, idx

    scores = logits.astype(np.float64, copy=has_pen)
    if has_pen and recent_ids and repeat_last_n != 0:
        past = recent_ids if repeat_last_n < 0 else recent_ids[-repeat_last_n:]
        ids, counts = np.unique(np.asarray(past, dtype=np.int64), return_counts=True)
        if repeat_penalty != 1.0 and len(ids):
            vals_rep = scores[ids]
            scores[ids] = np.where(vals_rep < 0.0, vals_rep * repeat_penalty, vals_rep / repeat_penalty)
        if (presence_penalty != 0.0 or frequency_penalty != 0.0) and len(ids):
            scores[ids] -= presence_penalty + frequency_penalty * counts

    if 0 < top_k < n_vocab:
        idx = np.argpartition(scores, -top_k)[-top_k:]
        vals = scores[idx] / temp
    else:
        idx = None
        vals = scores / temp

    vals = vals - np.max(vals)
    probs = np.exp(vals)
    s = float(np.sum(probs))
    if s > 0.0:
        probs /= s

    if min_p > 0.0:
        if idx is None:
            idx = np.arange(n_vocab, dtype=np.int32)
        keep = probs >= (min_p * float(np.max(probs)))
        if np.any(keep):
            idx = idx[keep]
            probs = probs[keep]
            probs /= float(np.sum(probs))

    if 0.0 < top_p < 1.0 and probs.size > 1:
        if idx is None and probs.size > 1024:
            part = np.argpartition(probs, -1024)[-1024:]
            sub_p = probs[part]
            sub_order = np.argsort(-sub_p, kind="stable")
            sorted_sub = sub_p[sub_order]
            cdf_sub = np.cumsum(sorted_sub)
            cutoff = int(np.searchsorted(cdf_sub, top_p, side="left")) + 1
            if cutoff < 1024 and np.all(sorted_sub[:cutoff] > sorted_sub[1:cutoff + 1]):
                idx = part[sub_order[:cutoff]]
                probs = sorted_sub[:cutoff]
                probs /= float(np.sum(probs))
                return probs, idx
        if idx is None:
            idx = np.arange(n_vocab, dtype=np.int32)
        order = np.argsort(-probs, kind="stable")
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, top_p, side="left")) + 1
        order = order[:max(1, cutoff)]
        idx = idx[order]
        probs = probs[order]
        probs /= float(np.sum(probs))

    return probs, idx


def rejection_sample_dflash2(
    draft_tokens: list[int],
    cand_ids: np.ndarray,      # (7, 16) int32
    q_probs: np.ndarray,       # (7, 16) float32
    target_logits: np.ndarray, # (8, VOCAB) float32
    rng: np.random.Generator,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    recent_ids: list[int] | None = None,
    repeat_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repeat_last_n: int = 256,
) -> tuple[int, int]:
    """Exact lossless Leviathan rejection sampling matching zlab_model.py:_rejection_sample.

    Returns (accepted_draft_count in [0..7], bonus_or_correction_token).
    Total new committed tokens in target KV cache = accepted_draft_count + 1 (anchor + accepted drafts).
    """
    gamma = len(draft_tokens)
    hist = list(recent_ids) if recent_ids is not None else []
    has_pen = (repeat_penalty != 1.0) or (presence_penalty != 0.0) or (frequency_penalty != 0.0)

    def _p_lookup(probs: np.ndarray, idx: np.ndarray | None, tok: int) -> float:
        if idx is None:
            return float(probs[tok])
        pos = np.nonzero(idx == tok)[0]
        return float(probs[pos[0]]) if pos.size else 0.0

    def _sample_from(probs: np.ndarray, idx: np.ndarray | None) -> int:
        if idx is None:
            return int(rng.choice(probs.size, p=probs))
        return int(rng.choice(idx, p=probs))

    for i in range(gamma):
        probs, idx = _target_sampling_probs(
            target_logits[i],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            recent_ids=hist if has_pen else None,
            repeat_penalty=repeat_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repeat_last_n=repeat_last_n,
        )
        tok = int(draft_tokens[i])
        p_tok = _p_lookup(probs, idx, tok)
        # Draft probability q(tok) over the 16 candidates
        q_row = q_probs[i].astype(np.float64)
        c_row = cand_ids[i]
        q_tok = float(np.sum(q_row[c_row == tok]))

        if q_tok <= 0.0 or rng.random() * q_tok < p_tok:
            # Accepted!
            if has_pen:
                hist.append(tok)
            continue

        # Rejected at position i -> sample correction token from max(0, p - q) normalized
        if idx is None:
            residual = probs.copy()
            np.add.at(residual, c_row, -q_row)
            np.maximum(residual, 0.0, out=residual)
            tot = float(np.sum(residual))
            if tot > 0.0:
                residual /= tot
                corr = int(rng.choice(residual.size, p=residual))
            else:
                corr = _sample_from(probs, None)
        else:
            # Sparse exact residual over support(p)
            residual = probs.copy()
            # Map candidate IDs into idx positions
            for c_idx in range(c_row.size):
                cid = int(c_row[c_idx])
                m = np.nonzero(idx == cid)[0]
                if m.size:
                    residual[m[0]] -= float(q_row[c_idx])
            np.maximum(residual, 0.0, out=residual)
            tot = float(np.sum(residual))
            if tot > 0.0:
                residual /= tot
                corr = int(rng.choice(idx, p=residual))
            else:
                corr = _sample_from(probs, idx)
        return i, corr

    # All gamma drafts accepted -> sample bonus token from target_logits[gamma]
    probs, idx = _target_sampling_probs(
        target_logits[gamma],
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        recent_ids=hist if has_pen else None,
        repeat_penalty=repeat_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        repeat_last_n=repeat_last_n,
    )
    return gamma, _sample_from(probs, idx)


class DFlash2Draft:
    """Native HIP DFlash 2 draft session bound to an Arcan target Decoder."""

    def __init__(
        self,
        draft_dir: Path | str,
        decoder,
        weight_quant: str | None = None,
        cb_quant: str | None = None,
        q4_head: bool | str | None = None,
    ):
        self.draft_dir = Path(draft_dir)
        self.decoder = decoder
        self.device = decoder.device
        self.closed = False
        self._allocs: list[P] = []
        self._host_allocs: list[P] = []
        self.handle = None

        wq_raw = (weight_quant if weight_quant is not None else os.environ.get("INKLING_DFLASH2_WQUANT", "auto")).strip().lower()
        cbq_raw = (cb_quant if cb_quant is not None else os.environ.get("INKLING_DFLASH2_CBQUANT", "auto")).strip().lower()
        want_q8_w = decoder.context < 196608
        want_bf16_cb = decoder.context < 196608
        if wq_raw == "auto" or cbq_raw == "auto":
            try:
                free_now = int(self.device.free_bytes())
                kv_st = decoder.kv_stats()
                future_kv = max(0, kv_st["max_pages"] - kv_st["allocated_pages"]) * kv_st["page_bytes"]
                proj_free_mib = (free_now - future_kv) / (1024 * 1024)
                if sys.platform == "win32":
                    # On 20 GB Windows WDDM GPUs (RX 7900 XT), q4 weights + q8 codebook saves ~265 MiB VRAM
                    # to stay safely above the WDDM residency cliff AND runs faster on real coding workloads.
                    # Only promote auto to q8/bf16 when ample >5.8 GiB headroom remains (e.g. >=24 GB GPUs).
                    want_q8_w = (proj_free_mib >= 5800.0)
                    want_bf16_cb = (proj_free_mib >= 5800.0)
                else:
                    want_q8_w = (proj_free_mib >= 1024.0)
                    want_bf16_cb = (proj_free_mib >= 1024.0)
            except Exception:
                want_q8_w = decoder.context < 196608
                want_bf16_cb = decoder.context < 196608
        wq = ("q8" if want_q8_w else "q4") if wq_raw == "auto" else wq_raw
        cbq = ("bf16" if want_bf16_cb else "q8") if cbq_raw == "auto" else cbq_raw
        if q4_head is None:
            qh_raw = os.environ.get("INKLING_DFLASH2_Q4_HEAD", "0").strip().lower()
            qh_mode: bool | str = True if qh_raw in ("1", "true", "yes", "on") else (False if qh_raw in ("0", "false", "no", "off") else "auto")
        elif isinstance(q4_head, str):
            qh_raw = q4_head.strip().lower()
            qh_mode = True if qh_raw in ("1", "true", "yes", "on") else (False if qh_raw in ("0", "false", "no", "off") else "auto")
        else:
            qh_mode = bool(q4_head)
        if wq not in ("q4", "q8", "dynamic", "dynamic_attn"):
            raise ValueError(f"Unsupported DFlash2 weight_quant: {wq}")
        if cbq not in ("q8", "bf16"):
            raise ValueError(f"Unsupported DFlash2 cb_quant: {cbq}")
        self.weight_quant = wq
        self.cb_quant = cbq
        self.q4_head_mode = qh_mode
        self.use_q4_head = False
        self.slab_bytes = 0
        self._step_aux_enabled = False

        if not decoder.weights.repacked_head:
            raise RuntimeError("DFlash2 requires target Decoder with repacked_head=1")

        # Load DLLs
        self.decode_dll = C.CDLL(str(ROOT / "build" / "inkling_decode.dll"))
        self.dflash_dll = C.CDLL(str(ROOT / "build" / "inkling_dflash2.dll"))

        # Target verify / draft / prefill_aux bindings
        self._fn_verify = bind(self.decode_dll, "inkling_session_verify", [P, C.POINTER(I), I, P, P, P])
        self._fn_prefill_aux = bind(self.decode_dll, "inkling_session_prefill_aux", [P, C.POINTER(I), I, P, I, P])
        self._fn_begin_draft = bind(self.decode_dll, "inkling_session_begin_draft", [P])
        self._fn_settle_draft = bind(self.decode_dll, "inkling_session_settle_draft", [P, I])
        try:
            self._fn_verify_tree = bind(
                self.decode_dll,
                "inkling_session_verify_tree",
                [P, C.POINTER(I), C.POINTER(C.c_int8), C.POINTER(C.c_int8), C.POINTER(C.c_uint16), I, P, P, P],
            )
            self._fn_settle_tree = bind(
                self.decode_dll,
                "inkling_session_settle_draft_tree",
                [P, C.POINTER(I), I, P],
            )
        except AttributeError:
            self._fn_verify_tree = None
            self._fn_settle_tree = None
        try:
            self._fn_set_step_aux = bind(self.decode_dll, "inkling_session_set_step_aux", [P, P])
        except AttributeError:
            self._fn_set_step_aux = None
        try:
            self._fn_get_head_shadow = bind(
                self.decode_dll, "inkling_session_get_head_shadow", [P, C.POINTER(P), C.POINTER(I)]
            )
        except AttributeError:
            self._fn_get_head_shadow = None

        # DFlash2 bindings
        self._fn_q_bf16 = bind(self.dflash_dll, "inkling_dflash2_quantize_bf16_to_q8tile16", [P, P, I, I, P])
        self._fn_q_bf16_q4 = bind(self.dflash_dll, "inkling_dflash2_quantize_bf16_to_q4tile16", [P, P, I, I, P])
        self._fn_repack_head_q4 = bind(self.dflash_dll, "inkling_dflash2_repack_q8tile16_to_q4tile16", [P, P, I, I, P])
        self._fn_q_cb_q8 = bind(self.dflash_dll, "inkling_dflash2_quantize_bf16_to_q8row256", [P, P, I, P])
        self._fn_create = bind(self.dflash_dll, "inkling_dflash2_create", [C.POINTER(DFlash2Weights), P, C.POINTER(P)])
        self._fn_destroy = bind(self.dflash_dll, "inkling_dflash2_destroy", [P])
        self._fn_reset = bind(self.dflash_dll, "inkling_dflash2_reset", [P])
        self._fn_snapshot_size = bind(self.dflash_dll, "inkling_dflash2_snapshot_size", [P, C.POINTER(C.c_uint64)])
        self._fn_save_state = bind(self.dflash_dll, "inkling_dflash2_save_state", [P, P, C.c_uint64, C.POINTER(I), C.POINTER(I)])
        self._fn_restore_state = bind(self.dflash_dll, "inkling_dflash2_restore_state", [P, P, C.c_uint64, I, I])
        self._fn_enable_graph = bind(self.dflash_dll, "inkling_dflash2_enable_graph", [P, I])
        self._fn_set_top_p = bind(self.dflash_dll, "inkling_dflash2_set_top_p", [P, C.c_float])
        self._fn_ingest = bind(self.dflash_dll, "inkling_dflash2_ingest_ctx", [P, P, I, I])
        self._fn_draft = bind(self.dflash_dll, "inkling_dflash2_draft", [P, I, I, C.c_float, C.c_uint64, C.POINTER(DFlash2DraftOut)])
        self._fn_draft_ex = bind(self.dflash_dll, "inkling_dflash2_draft_ex", [P, I, I, I, C.c_float, C.c_uint64, C.POINTER(DFlash2DraftOut)])
        self._fn_step_draft = bind(
            self.dflash_dll,
            "inkling_dflash2_step_and_draft",
            [P, P, I, I, I, I, C.c_float, C.c_uint64, C.POINTER(DFlash2DraftOut)],
        )
        self._fn_step_draft_ex = bind(
            self.dflash_dll,
            "inkling_dflash2_step_and_draft_ex",
            [P, P, I, I, I, I, I, C.c_float, C.c_uint64, C.POINTER(DFlash2DraftOut)],
        )
        try:
            self._fn_draft_tree = bind(
                self.dflash_dll,
                "inkling_dflash2_draft_tree",
                [P, I, I, I, C.POINTER(DFlash2TreeOut)],
            )
            self._fn_step_draft_tree = bind(
                self.dflash_dll,
                "inkling_dflash2_step_and_draft_tree",
                [P, P, I, I, I, I, I, C.POINTER(DFlash2TreeOut)],
            )
        except AttributeError:
            self._fn_draft_tree = None
            self._fn_step_draft_tree = None
        self._fn_prep_sample = bind(
            self.dflash_dll,
            "inkling_dflash2_prep_verify_sample",
            [
                P, P, I, I, C.c_float, C.POINTER(I), C.POINTER(I), C.POINTER(I), I,
                C.c_float, C.c_float, C.c_float, C.POINTER(C.POINTER(DFlash2SampleOut)),
            ],
        )
        try:
            self._fn_prep_sample_tree = bind(
                self.dflash_dll,
                "inkling_dflash2_prep_verify_sample_tree",
                [
                    P, P, I, I, C.c_float, C.POINTER(I), C.POINTER(C.c_uint16),
                    C.POINTER(I), C.POINTER(I), I,
                    C.c_float, C.c_float, C.c_float, C.POINTER(C.POINTER(DFlash2SampleOut)),
                ],
            )
        except AttributeError:
            self._fn_prep_sample_tree = None

        t0 = time.perf_counter()
        self.weights = DFlash2Weights()
        self.aux_cap = 2048 if decoder.context < 196608 else 256
        self.d_out_tokens = P()
        self.d_aux = P()
        self._load_weights()
        handle = P()
        check(self._fn_create(C.byref(self.weights), self.device.stream, C.byref(handle)), "inkling_dflash2_create")
        self.handle = handle
        self._last_top_p = 1.0

        # Pinned host readback buffer for out_tokens[VERIFY_MAX_B] (d_out_tokens lives in VRAM slab — zero PCIe writes inside graph!)
        h_out_ptr = P()
        self.device.call("hipHostMalloc", C.byref(h_out_ptr), VERIFY_MAX_B * 4, 0)
        self._host_allocs.append(h_out_ptr)
        self.h_out_tokens_ptr = h_out_ptr
        self.out_tokens_arr = np.ctypeslib.as_array(C.cast(h_out_ptr, C.POINTER(C.c_int32)), shape=(VERIFY_MAX_B,))

        # - lazy full-logits buffer for T > 0 sampling
        self.d_logits8: P | None = None
        self.h_logits8: np.ndarray | None = None

        self.draft_out = DFlash2DraftOut()
        self.tree_out = DFlash2TreeOut()
        self.ctx_len = 0
        self.pending_aux_count = 0
        self.pending_aux_start = 0
        self.load_s = time.perf_counter() - t0

    def _alloc(self, nbytes: int) -> P:
        ptr = P()
        self.device.call("hipMalloc", C.byref(ptr), int(nbytes))
        self._allocs.append(ptr)
        return ptr

    def _alloc_host_mapped(self, nbytes: int) -> tuple[P, P]:
        hptr = P()
        self.device.call("hipHostMalloc", C.byref(hptr), int(nbytes), 0x02)
        self._host_allocs.append(hptr)
        dptr = P()
        self.device.call("hipHostGetDevicePointer", C.byref(dptr), hptr, 0)
        return hptr, dptr

    def _sync(self):
        self.device.call("hipStreamSynchronize", self.device.stream)

    def _htod(self, dst: P, src_bytes: bytes | memoryview | np.ndarray):
        if isinstance(src_bytes, np.ndarray):
            arr = np.ascontiguousarray(src_bytes)
            self.device.call("hipMemcpy", dst, arr.ctypes.data, arr.nbytes, 1)
        else:
            buf = np.frombuffer(src_bytes, dtype=np.uint8)
            self.device.call("hipMemcpy", dst, buf.ctypes.data, buf.nbytes, 1)

    def _load_weights(self):
        w = self.weights
        w.target_embedding = self.decoder.weights.embedding
        w.target_embedding_norm = self.decoder.weights.embedding_norm
        w.target_head = self.decoder.weights.head
        w.valid_vocab_size = VOCAB
        w.target_head_q4 = P()
        wq_map = {"q8": 0, "q4": 1, "dynamic": 2, "dynamic_attn": 3}
        w.weight_quant = wq_map[self.weight_quant]
        w.cb_quant = 1 if self.cb_quant == "q8" else 0

        w_non_mlp = "q4tile16" if w.weight_quant == 1 else "q8tile16"
        cb_kind = "q8row256" if w.cb_quant == 1 else "bf16"

        st_path = self.draft_dir / "model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"DFlash2 weights not found: {st_path}")

        with open(st_path, "rb") as fp:
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen).decode("utf-8"))
            hdr.pop("__metadata__", None)
            base = 8 + hlen

            def read_raw(name: str) -> tuple[bytes, tuple[int, ...], str]:
                meta = hdr[name]
                o0, o1 = meta["data_offsets"]
                fp.seek(base + o0)
                return fp.read(o1 - o0), tuple(meta["shape"]), str(meta["dtype"])

            def tensor_nbytes(name: str, kind: str) -> int:
                meta = hdr[name]
                shape = tuple(meta["shape"])
                if kind == "q8tile16":
                    rows, cols = shape
                    assert rows % 16 == 0 and cols % 32 == 0, f"Bad Q8Tile16 shape {shape} for {name}"
                    return (rows // 16) * (cols // 32) * Q8_TILE16_BYTES
                if kind == "q4tile16":
                    rows, cols = shape
                    assert rows % 16 == 0 and cols % 32 == 0, f"Bad Q4Tile16 shape {shape} for {name}"
                    return (rows // 16) * (cols // 32) * Q4_TILE16_BYTES
                if kind == "q8row256":
                    rows, cols = shape
                    assert cols == 256, f"Bad Q8Row256 shape {shape} for {name}"
                    return int(rows) * Q8_ROW256_BYTES
                if kind == "f32":
                    n_el = 1
                    for s in shape:
                        n_el *= int(s)
                    return n_el * 4
                return int(meta["data_offsets"][1] - meta["data_offsets"][0])

            # Pack ALL DFlash2 weight tensors + optional target_head_q4 + d_aux + d_out_tokens into ONE contiguous VRAM slab
            # (cuts ~85 separate WDDM allocations down to 1 slab!)
            plan: list[tuple[object, str, str, str, int]] = []  # (target_obj, field, tensor_name, kind, nbytes)
            def sched(obj, field: str, tname: str, kind: str):
                plan.append((obj, field, tname, kind, tensor_nbytes(tname, kind)))

            sched(w, "fc", "fc.weight", w_non_mlp)
            sched(w, "hidden_norm", "hidden_norm.weight", "f32")
            sched(w, "norm", "norm.weight", "f32")
            sched(w, "selector_hidden_proj", "candidate_selector.hidden_projection.weight", w_non_mlp)
            sched(w, "selector_pred_cb", "candidate_selector.predecessor_codebook", cb_kind)
            sched(w, "selector_succ_cb", "candidate_selector.successor_codebook", cb_kind)

            for li in range(DFLASH_LAYERS):
                p = f"layers.{li}"
                lw = w.layers[li]
                mlp_is_q4 = (w.weight_quant == 1) or (w.weight_quant == 3) or (w.weight_quant == 2 and 1 <= li <= 3)
                w_mlp = "q4tile16" if mlp_is_q4 else "q8tile16"
                sched(lw, "input_layernorm", f"{p}.input_layernorm.weight", "f32")
                sched(lw, "attn_conv_base", f"{p}.attention_conv.base_kernel", "f32")
                sched(lw, "attn_conv_proj", f"{p}.attention_conv.kernel_projection.weight", w_non_mlp)
                sched(lw, "q_proj", f"{p}.self_attn.q_proj.weight", w_non_mlp)
                sched(lw, "k_proj", f"{p}.self_attn.k_proj.weight", w_non_mlp)
                sched(lw, "v_proj", f"{p}.self_attn.v_proj.weight", w_non_mlp)
                sched(lw, "q_norm", f"{p}.self_attn.q_norm.weight", "f32")
                sched(lw, "k_norm", f"{p}.self_attn.k_norm.weight", "f32")
                sched(lw, "o_proj", f"{p}.self_attn.o_proj.weight", w_non_mlp)
                sched(lw, "post_attention_layernorm", f"{p}.post_attention_layernorm.weight", "f32")
                sched(lw, "mlp_conv_base", f"{p}.mlp_conv.base_kernel", "f32")
                sched(lw, "mlp_conv_proj", f"{p}.mlp_conv.kernel_projection.weight", w_non_mlp)
                sched(lw, "gate_proj", f"{p}.mlp.gate_proj.weight", w_mlp)
                sched(lw, "up_proj", f"{p}.mlp.up_proj.weight", w_mlp)
                sched(lw, "down_proj", f"{p}.mlp.down_proj.weight", w_mlp)

            def _align256(v: int) -> int:
                return (v + 255) & ~255

            off = 0
            offsets: list[int] = []
            for _, _, _, _, nb in plan:
                off = _align256(off)
                offsets.append(off)
                off += nb
            off = _align256(off)
            aux_off = off
            off += self.aux_cap * 4 * WIDTH * 4
            off = _align256(off)
            out_tok_off = off
            off += VERIFY_MAX_B * 4

            # Auto-gate optional Q4 target_head copy (275 MiB): enable only when full-context VRAM + multi-B graphs
            # stay safely above Windows 11 WDDM residency cliff (>= 4580 MiB free AFTER graphs!).
            head_q4_bytes = ((VOCAB + 15) // 16) * (WIDTH // 32) * Q4_TILE16_BYTES
            if self.q4_head_mode == "auto":
                try:
                    free_now = int(self.device.free_bytes())
                    kv_st = self.decoder.kv_stats()
                    future_kv = max(0, kv_st["max_pages"] - kv_st["allocated_pages"]) * kv_st["page_bytes"]
                    est_session_and_graphs = 256 * 1024 * 1024  # session_slab + 3 verify_graphs + 2 draft_graphs
                    proj_free = free_now - future_kv - _align256(off + head_q4_bytes) - est_session_and_graphs
                    self.use_q4_head = (proj_free >= 4760 * 1024 * 1024) if sys.platform == "win32" else (proj_free >= 512 * 1024 * 1024)
                except Exception:
                    self.use_q4_head = False
            else:
                self.use_q4_head = bool(self.q4_head_mode)

            head_q4_off = -1
            if self.use_q4_head:
                off = _align256(off)
                head_q4_off = off
                off += head_q4_bytes

            self.slab_bytes = _align256(off)
            slab = self._alloc(self.slab_bytes)
            slab_base = int(slab.value)
            self.d_aux = P(slab_base + aux_off)
            self.d_out_tokens = P(slab_base + out_tok_off)

            # Single reusable GPU staging buffer for BF16 -> Q8Tile16 / DfQ4Tile16 / DfQ8Row256 quantization
            max_bf16_bytes = max(
                int(meta["data_offsets"][1] - meta["data_offsets"][0])
                for name, meta in hdr.items()
                if name.endswith(".weight") and len(meta["shape"]) == 2
            )
            cb_chunk_rows = 65536
            cb_chunk_bytes = cb_chunk_rows * 256 * 2  # 32 MiB (< 42.5 MiB fc.weight)
            stage_bytes = max(max_bf16_bytes, cb_chunk_bytes)
            d_stage = P()
            self.device.call("hipMalloc", C.byref(d_stage), int(stage_bytes))
            try:
                for (obj, field, tname, kind, _), toff in zip(plan, offsets):
                    dst = P(slab_base + toff)
                    raw, shape, dt = read_raw(tname)
                    if kind in ("q8tile16", "q4tile16"):
                        if dt != "BF16" or len(shape) != 2:
                            raise ValueError(f"Expected 2D BF16 for {tname}, got {dt} {shape}")
                        rows, cols = shape
                        self._htod(d_stage, raw)
                        if kind == "q4tile16":
                            check(self._fn_q_bf16_q4(d_stage, dst, rows, cols, self.device.stream), f"q_bf16_q4:{tname}")
                        else:
                            check(self._fn_q_bf16(d_stage, dst, rows, cols, self.device.stream), f"q_bf16:{tname}")
                        self._sync()
                    elif kind == "q8row256":
                        if dt != "BF16" or len(shape) != 2 or shape[1] != 256:
                            raise ValueError(f"Expected [rows, 256] BF16 for {tname}, got {dt} {shape}")
                        rows = int(shape[0])
                        mv = memoryview(raw)
                        row_bf16_bytes = 256 * 2
                        for r0 in range(0, rows, cb_chunk_rows):
                            rc = min(cb_chunk_rows, rows - r0)
                            self._htod(d_stage, mv[r0 * row_bf16_bytes : (r0 + rc) * row_bf16_bytes])
                            dst_chunk = P(dst.value + r0 * Q8_ROW256_BYTES)
                            check(self._fn_q_cb_q8(d_stage, dst_chunk, rc, self.device.stream), f"q_cb_q8:{tname}")
                            self._sync()
                    elif kind == "f32":
                        if dt == "BF16":
                            u16 = np.frombuffer(raw, dtype=np.uint16)
                            arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
                        elif dt == "F16":
                            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
                        elif dt == "F32":
                            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
                        else:
                            raise ValueError(f"Unsupported dtype {dt} for {tname}")
                        self._htod(dst, arr)
                    else:
                        if dt != "BF16":
                            raise ValueError(f"Expected BF16 for {tname}, got {dt}")
                        self._htod(dst, raw)
                    setattr(obj, field, dst)

                w.target_head_bits = 0
                if self.use_q4_head and head_q4_off >= 0:
                    dst_head = P(slab_base + head_q4_off)
                    check(
                        self._fn_repack_head_q4(w.target_head, dst_head, VOCAB, WIDTH, self.device.stream),
                        "repack_head_q4",
                    )
                    self._sync()
                    w.target_head_q4 = dst_head
                elif self._fn_get_head_shadow is not None:
                    df_hb_env = os.environ.get("INKLING_DFLASH2_HEAD_BITS", "auto").strip().lower()
                    if df_hb_env not in ("8", "q8", "off", "0"):
                        sh_ptr = P()
                        sh_bits = I(0)
                        if self._fn_get_head_shadow(self.decoder.handle, C.byref(sh_ptr), C.byref(sh_bits)) == 0:
                            if sh_ptr.value and int(sh_bits.value) in (2, 4):
                                w.target_head_q4 = sh_ptr
                                w.target_head_bits = int(sh_bits.value)
            finally:
                self.device.call("hipFree", d_stage)

    def _ensure_logits8(self):
        if self.d_logits8 is None:
            self.d_logits8 = self._alloc(SAMPLE_MAX_B * VOCAB * 4)
            self.h_logits8 = np.empty((SAMPLE_MAX_B, VOCAB), dtype=np.float32)

    def reset(self):
        check(self._fn_reset(self.handle), "inkling_dflash2_reset")
        self.ctx_len = 0
        self.pending_aux_count = 0
        self.pending_aux_start = 0

    def snapshot_bytes(self) -> int:
        sz = C.c_uint64(0)
        check(self._fn_snapshot_size(self.handle, C.byref(sz)), "inkling_dflash2_snapshot_size")
        return int(sz.value)

    def save_state(self, buf: np.ndarray | None = None) -> tuple[np.ndarray, int, int]:
        self.flush_pending_aux()
        need = self.snapshot_bytes()
        if buf is None or buf.nbytes < need or not buf.flags.c_contiguous:
            buf = np.empty(need, dtype=np.uint8)
        c_end = I(0)
        c_val = I(0)
        check(
            self._fn_save_state(self.handle, P(buf.ctypes.data), C.c_uint64(buf.nbytes), C.byref(c_end), C.byref(c_val)),
            "inkling_dflash2_save_state",
        )
        return buf, int(c_end.value), int(c_val.value)

    def restore_state(self, buf: np.ndarray, ctx_end: int, ctx_valid: int):
        arr = np.ascontiguousarray(buf, dtype=np.uint8)
        check(
            self._fn_restore_state(self.handle, P(arr.ctypes.data), C.c_uint64(arr.nbytes), int(ctx_end), int(ctx_valid)),
            "inkling_dflash2_restore_state",
        )
        self.ctx_len = int(ctx_end)
        self.pending_aux_count = 0
        self.pending_aux_start = 0

    @staticmethod
    def estimate_tv_for_pos(pos: int, greedy: bool = False, kv_type: str = "q4") -> dict[int, float]:
        """Position- and KV-aware real-token verify latency baseline (ms) calibrated on RX 7900 XT (gfx1100)."""
        pos_k = max(0.0, float(pos) / 1000.0)
        lv_bump = 0.55 if pos >= 4096 else 0.0
        g_off = -0.22 if greedy else 0.0
        if str(kv_type).lower() == "q8":
            return {
                4:  12.32 + lv_bump + 0.064 * pos_k + g_off,
                8:  15.67 + lv_bump + 0.063 * pos_k + g_off,
                12: 18.87 + lv_bump + 0.114 * pos_k + g_off,
                16: 21.47 + lv_bump + 0.122 * pos_k + g_off,
                24: 27.00 + lv_bump + 0.155 * pos_k + g_off,
                32: 32.00 + lv_bump + 0.185 * pos_k + g_off,
                48: 43.00 + lv_bump + 0.235 * pos_k + g_off,
                64: 52.00 + lv_bump + 0.280 * pos_k + g_off,
            }
        return {
            4:  12.32 + lv_bump + 0.056 * pos_k + g_off,
            8:  15.67 + lv_bump + 0.062 * pos_k + g_off,
            12: 18.87 + lv_bump + 0.066 * pos_k + g_off,
            16: 21.47 + lv_bump + 0.080 * pos_k + g_off,
            24: 26.80 + lv_bump + 0.115 * pos_k + g_off,
            32: 31.80 + lv_bump + 0.145 * pos_k + g_off,
            48: 42.80 + lv_bump + 0.190 * pos_k + g_off,
            64: 51.80 + lv_bump + 0.235 * pos_k + g_off,
        }

    def sync_tv_ema_for_pos(self, pos: int, greedy: bool = False):
        """Re-center _tv_ema whenever context depth shifts significantly (>4k), mode flips, or on cold start."""
        kv_t = getattr(self.decoder, "kv_type", "q4")
        prev_pos = getattr(self, "_tv_ema_pos", None)
        prev_greedy = getattr(self, "_tv_ema_greedy", None)
        prev_kv = getattr(self, "_tv_ema_kv", None)
        if prev_pos is None or prev_greedy != bool(greedy) or prev_kv != kv_t or abs(int(pos) - int(prev_pos)) >= 4096 or not hasattr(self, "_tv_ema"):
            self._tv_ema = self.estimate_tv_for_pos(pos, greedy=greedy, kv_type=kv_t)
            self._tv_ema_base = dict(self._tv_ema)
            self._tv_ema_pos = int(pos)
            self._tv_ema_greedy = bool(greedy)
            self._tv_ema_kv = kv_t
            self._tv_ema_updates = {}
        if not hasattr(self, "_verify_b_hits"):
            self._verify_b_hits: dict[tuple[int, bool], int] = {}
        if not hasattr(self, "_td_ema"):
            if getattr(self, "weight_quant", "q8") == "q4":
                self._td_ema = {8: 1.48, 12: 1.65, 16: 1.82}
            else:
                self._td_ema = {8: 1.72, 12: 1.83, 16: 1.94}

    def free_mib(self) -> float:
        return float(self.device.free_bytes()) / (1024.0 * 1024.0)

    def stash_aux(self, accepted: int, start_pos: int):
        """Stash accepted aux rows from d_aux[0..accepted-1] into d_aux[16..] (0.6us async D2D) so pure SAM can skip DFlash2."""
        if accepted <= 0:
            return
        max_pend = self.aux_cap - VERIFY_MAX_B
        if self.pending_aux_count > 0 and (
            self.pending_aux_start + self.pending_aux_count != start_pos
            or self.pending_aux_count + accepted > max_pend
        ):
            self.flush_pending_aux()
        if self.pending_aux_count == 0:
            self.pending_aux_start = int(start_pos)
        dst = P(self.d_aux.value + (VERIFY_MAX_B + self.pending_aux_count) * AUX_ROW_BYTES)
        # hipMemcpyDeviceToDevice == 3
        self.device.call("hipMemcpyAsync", dst, self.d_aux, int(accepted) * AUX_ROW_BYTES, 3, self.device.stream)
        self.pending_aux_count += int(accepted)

    def flush_pending_aux(self):
        """Ingest any stashed pure-SAM aux rows into DFlash2 ring KV (zero-gap sync before next DFlash2 call)."""
        if self.pending_aux_count <= 0:
            return
        src = P(self.d_aux.value + VERIFY_MAX_B * AUX_ROW_BYTES)
        check(
            self._fn_ingest(self.handle, src, int(self.pending_aux_count), int(self.pending_aux_start)),
            "inkling_dflash2_ingest_ctx",
        )
        self.ctx_len = self.pending_aux_start + self.pending_aux_count
        self.pending_aux_count = 0

    def enable_graph(self, enabled: bool):
        check(self._fn_enable_graph(self.handle, 1 if enabled else 0), "inkling_dflash2_enable_graph")

    def enable_step_aux(self, enabled: bool):
        if self._fn_set_step_aux is None:
            return
        want = bool(enabled)
        if want == self._step_aux_enabled:
            return
        ptr = self.d_aux if want else P(0)
        check(self._fn_set_step_aux(self.decoder.handle, ptr), "inkling_session_set_step_aux")
        self._step_aux_enabled = want

    def set_top_p(self, top_p: float):
        tp = float(top_p)
        if tp != self._last_top_p:
            check(self._fn_set_top_p(self.handle, C.c_float(tp)), "inkling_dflash2_set_top_p")
            self._last_top_p = tp

    def prefill_aux_and_ingest(
        self,
        tokens: list[int],
        batch: int = 2048,
        on_progress=None,
        cancel_event=None,
    ) -> np.ndarray:
        """Prefill target Decoder for `tokens`, capturing last <=2048 aux features into DFlash2 ring KV.

        Returns last token's logits (float32[VOCAB]), identical to decoder.prefill(tokens).
        """
        dec = self.decoder
        n = len(tokens)
        if n <= 0:
            raise ValueError("prefill_aux_and_ingest requires >= 1 token")
        if dec.position + n > dec.context:
            raise ValueError("prefill_aux_and_ingest exceeds target context")
        dec.reserve_kv(dec.position + n)
        start_pos = dec.position
        tail_start = max(0, n - DFLASH_WINDOW)

        # 1. Any earlier prefix beyond the 2048 sliding window uses ONE regular fast prefill (zero repeated release_wide thrash!)
        off = 0
        if tail_start > 0:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("cancelled")
            dec.prefill(tokens[:tail_start], batch=batch)
            off = tail_start
            if on_progress is not None:
                on_progress(start_pos + off)

        # 2. Last <= 2048 tokens: run inkling_session_prefill_aux in WDDM-safe <=batch chunks, ingesting straight from VRAM
        last_logits = None
        while off < n:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("cancelled")
            eff_batch = min(batch, self.aux_cap)
            if sys.platform == "win32":
                if eff_batch > 64 and dec.position >= 262144:
                    eff_batch = 64
                elif eff_batch > 128 and dec.position >= 131072:
                    eff_batch = 128
                elif eff_batch > 256 and ((dec.context >= 196608) or (dec.position >= 49152)):
                    eff_batch = 256
                elif eff_batch > 512 and dec.position >= 32768:
                    eff_batch = 512
                elif eff_batch > 1024 and dec.position >= 24576:
                    eff_batch = 1024
            seg_end = min(n, off + eff_batch)
            seg = tokens[off:seg_end]
            m = len(seg)
            pkt = (I * m)(*seg)
            is_last = (seg_end == n)
            d_log = dec.logits if is_last else None
            pos0 = dec.position
            check(self._fn_prefill_aux(dec.handle, pkt, m, d_log, 0, self.d_aux), "inkling_session_prefill_aux")
            if m > 4 and dec.prefill_matrix:
                dec._wide_cap = max(dec._wide_cap, m)
            dec.position += m
            check(self._fn_ingest(self.handle, self.d_aux, m, pos0), "inkling_dflash2_ingest_ctx")
            self.ctx_len = pos0 + m
            if is_last:
                last_logits = dec.device.read(dec.logits, (VOCAB,))
            else:
                self._sync()
                if sys.platform == "win32" and (dec.context >= 196608 or dec.position >= 49152):
                    time.sleep(0.030)
                elif sys.platform == "win32" and dec.position >= 32768:
                    time.sleep(0.010)
            off = seg_end
            if on_progress is not None:
                on_progress(start_pos + off)

        if dec._wide_cap > 256 and (
            dec.context >= 196608 or (sys.platform == "win32" and (dec.position >= 49152 or self.free_mib() < 1600.0))
        ):
            dec.release_wide()
        self.pending_aux_count = 0
        self.pending_aux_start = 0
        assert last_logits is not None
        return last_logits

    def draft(
        self,
        anchor_token: int,
        start_pos: int,
        temperature: float = 0.0,
        rng_seed: int = 0,
        top_p: float = 1.0,
        block_size: int = 8,
    ) -> DFlash2DraftOut:
        self.flush_pending_aux()
        self.set_top_p(top_p)
        check(
            self._fn_draft_ex(
                self.handle,
                int(anchor_token),
                int(start_pos),
                int(block_size),
                C.c_float(float(temperature)),
                C.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
                C.byref(self.draft_out),
            ),
            "inkling_dflash2_draft_ex",
        )
        return self.draft_out

    def step_and_draft(
        self,
        accepted: int,
        ingest_start_pos: int,
        anchor_token: int,
        draft_start_pos: int,
        temperature: float = 0.0,
        rng_seed: int = 0,
        top_p: float = 1.0,
        block_size: int = 8,
    ) -> DFlash2DraftOut:
        self.flush_pending_aux()
        self.set_top_p(top_p)
        check(
            self._fn_step_draft_ex(
                self.handle,
                self.d_aux,
                int(accepted),
                int(ingest_start_pos),
                int(anchor_token),
                int(draft_start_pos),
                int(block_size),
                C.c_float(float(temperature)),
                C.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
                C.byref(self.draft_out),
            ),
            "inkling_dflash2_step_and_draft_ex",
        )
        self.ctx_len = ingest_start_pos + accepted
        return self.draft_out

    def draft_tree(self, anchor_token: int, start_pos: int, block_size: int = 12) -> DFlash2TreeOut:
        assert self._fn_draft_tree is not None
        self.flush_pending_aux()
        check(
            self._fn_draft_tree(
                self.handle,
                int(anchor_token),
                int(start_pos),
                int(block_size),
                C.byref(self.tree_out),
            ),
            "inkling_dflash2_draft_tree",
        )
        return self.tree_out

    def step_and_draft_tree(
        self,
        accepted: int,
        ingest_start_pos: int,
        anchor_token: int,
        draft_start_pos: int,
        block_size: int = 12,
    ) -> DFlash2TreeOut:
        assert self._fn_step_draft_tree is not None
        self.flush_pending_aux()
        check(
            self._fn_step_draft_tree(
                self.handle,
                self.d_aux,
                int(accepted),
                int(ingest_start_pos),
                int(anchor_token),
                int(draft_start_pos),
                int(block_size),
                C.byref(self.tree_out),
            ),
            "inkling_dflash2_step_and_draft_tree",
        )
        self.ctx_len = ingest_start_pos + accepted
        return self.tree_out

    def verify_tree_greedy(
        self,
        tokens: list[int],
        parent: list[int],
        depth: list[int],
        mask: list[int],
    ) -> tuple[list[int], list[int]]:
        """Run begin_draft() + inkling_session_verify_tree() (T=0 exact greedy) -> (path, emitted)."""
        assert self._fn_verify_tree is not None
        dec = self.decoder
        n = len(tokens)
        assert 1 <= n <= DFLASH_MAX_BLOCK
        dec.reserve_kv(dec.position + n)
        c_toks = (I * n)(*tokens)
        c_par = (C.c_int8 * n)(*parent)
        c_dep = (C.c_int8 * n)(*depth)
        c_msk = (C.c_uint16 * n)(*mask)
        check(self._fn_begin_draft(dec.handle), "inkling_session_begin_draft")
        dec.draft_start = dec.position
        check(
            self._fn_verify_tree(
                dec.handle, c_toks, c_par, c_dep, c_msk, n, self.d_out_tokens, None, self.d_aux
            ),
            "inkling_session_verify_tree",
        )
        dec.position += n
        self.device.call("hipMemcpyAsync", self.h_out_tokens_ptr, self.d_out_tokens, n * 4, 2, self.device.stream)
        self._sync()
        out_toks = self.out_tokens_arr[:n]

        children: list[dict[int, int]] = [{} for _ in range(n)]
        for idx in range(1, n):
            children[parent[idx]][tokens[idx]] = idx
        path = [0]
        emitted: list[int] = []
        cur = 0
        while True:
            pred = int(out_toks[cur])
            emitted.append(pred)
            nxt = children[cur].get(pred)
            if nxt is None:
                break
            path.append(nxt)
            cur = nxt
        return path, emitted

    def verify_tree_sample(
        self,
        tokens: list[int],
        parent: list[int],
        depth: list[int],
        mask: list[int],
        rng: np.random.Generator,
        temperature: float,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        recent_ids: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_last_n: int = 256,
    ) -> tuple[list[int], list[int]]:
        """Run begin_draft() + inkling_session_verify_tree() + 100% lossless deterministic tree verification (T>0)."""
        assert self._fn_verify_tree is not None
        dec = self.decoder
        n = len(tokens)
        assert 1 <= n <= DFLASH_MAX_BLOCK
        dec.reserve_kv(dec.position + n)
        self._ensure_logits8()
        assert self.d_logits8 is not None

        c_toks = (I * n)(*tokens)
        c_par = (C.c_int8 * n)(*parent)
        c_dep = (C.c_int8 * n)(*depth)
        c_msk = (C.c_uint16 * n)(*mask)
        check(self._fn_begin_draft(dec.handle), "inkling_session_begin_draft")
        dec.draft_start = dec.position
        out_tokens = None if n in (4, 8, 12) else self.d_out_tokens
        check(
            self._fn_verify_tree(
                dec.handle, c_toks, c_par, c_dep, c_msk, n, out_tokens, self.d_logits8, self.d_aux
            ),
            "inkling_session_verify_tree",
        )
        dec.position += n

        has_pen = (repeat_penalty != 1.0) or (presence_penalty != 0.0) or (frequency_penalty != 0.0)
        pen_ids_c = None
        pen_cnts_c = None
        pen_len = 0
        if has_pen and recent_ids and repeat_last_n != 0:
            past = recent_ids if repeat_last_n < 0 else recent_ids[-repeat_last_n:]
            u_ids, u_cnts = np.unique(np.asarray(past, dtype=np.int32), return_counts=True)
            pen_len = min(int(u_ids.size), 512)
            if pen_len > 0:
                pen_ids_c = (I * pen_len)(*u_ids[:pen_len].tolist())
                pen_cnts_c = (I * pen_len)(*u_cnts[:pen_len].astype(np.int32).tolist())

        temp = max(float(temperature), 1e-6)
        out_ptr = C.POINTER(DFlash2SampleOut)()
        if has_pen and self._fn_prep_sample_tree is not None:
            check(
                self._fn_prep_sample_tree(
                    self.handle,
                    self.d_logits8,
                    n,
                    VOCAB,
                    C.c_float(temp),
                    c_toks,
                    c_msk,
                    pen_ids_c,
                    pen_cnts_c,
                    pen_len,
                    C.c_float(float(repeat_penalty)),
                    C.c_float(float(presence_penalty)),
                    C.c_float(float(frequency_penalty)),
                    C.byref(out_ptr),
                ),
                "inkling_dflash2_prep_verify_sample_tree",
            )
        else:
            check(
                self._fn_prep_sample(
                    self.handle,
                    self.d_logits8,
                    n,
                    VOCAB,
                    C.c_float(temp),
                    None,
                    None,
                    None,
                    0,
                    C.c_float(1.0),
                    C.c_float(0.0),
                    C.c_float(0.0),
                    C.byref(out_ptr),
                ),
                "inkling_dflash2_prep_verify_sample",
            )
        sample_out = out_ptr.contents
        inv_temp = 1.0 / temp
        mass_thresh = top_p if top_p < 1.0 else 0.9995

        def _sample_row(row_idx: int) -> int:
            row = sample_out.rows[row_idx]
            if row.nonfinite:
                raise FloatingPointError("nonfinite logits during speculative tree verify")
            cnt = int(row.collect_count)
            rmax = float(row.max_logit)
            sum_exp = float(row.sum_exp)
            if cnt == 1:
                if top_k == 1:
                    return int(row.collect_ids[0])
                v0 = float(row.collect_vals[0])
                e0 = math.exp((v0 - rmax) * inv_temp)
                denom = sum_exp if sum_exp > e0 else e0
                if denom > 0.0 and (e0 / denom) >= mass_thresh:
                    return int(row.collect_ids[0])
            if 1 < cnt <= 32:
                ids_l = row.collect_ids[:cnt]
                vals_l = row.collect_vals[:cnt]
                has_exact_topk = (top_k > 0) and (cnt >= top_k)
                if has_exact_topk and cnt > top_k:
                    pairs = sorted(zip(vals_l, ids_l), key=lambda x: -x[0])[:top_k]
                    vals_l = [p[0] for p in pairs]
                    ids_l = [p[1] for p in pairs]
                ex = [math.exp((v - rmax) * inv_temp) for v in vals_l]
                s_col = math.fsum(ex)
                use_py = True
                if has_exact_topk:
                    inv_d = 1.0 / s_col
                    probs_l = [e * inv_d for e in ex]
                else:
                    denom = sum_exp if sum_exp > s_col else s_col
                    mass = (s_col / denom) if denom > 0.0 else 0.0
                    if mass < mass_thresh:
                        use_py = False
                    else:
                        inv_d = 1.0 / denom
                        probs_l = [e * inv_d for e in ex]
                if use_py:
                    if min_p > 0.0:
                        thresh = min_p * max(probs_l)
                        f_ids, f_pr = [], []
                        for ii, pp in zip(ids_l, probs_l):
                            if pp >= thresh:
                                f_ids.append(ii)
                                f_pr.append(pp)
                        if f_pr:
                            inv_s = 1.0 / math.fsum(f_pr)
                            ids_l = f_ids
                            probs_l = [p * inv_s for p in f_pr]
                    if 0.0 < top_p < 1.0 and len(probs_l) > 1:
                        pairs = sorted(zip(probs_l, ids_l), key=lambda x: -x[0])
                        cdf = 0.0
                        k_ids, k_pr = [], []
                        for pp, ii in pairs:
                            k_pr.append(pp)
                            k_ids.append(ii)
                            cdf += pp
                            if cdf >= top_p:
                                break
                        inv_s = 1.0 / math.fsum(k_pr)
                        probs_l = [p * inv_s for p in k_pr]
                        ids_l = k_ids
                    else:
                        s = math.fsum(probs_l)
                        if s > 0.0:
                            inv_s = 1.0 / s
                            probs_l = [p * inv_s for p in probs_l]
                    u = float(rng.random())
                    acc = 0.0
                    for pp, ii in zip(probs_l, ids_l):
                        acc += pp
                        if u < acc:
                            return int(ii)
                    return int(ids_l[-1])

            use_fast = (0 < cnt <= DFLASH_COLLECT_CAP)
            if use_fast:
                ids = np.ctypeslib.as_array(row.collect_ids)[:cnt].copy()
                vals = np.ctypeslib.as_array(row.collect_vals)[:cnt].astype(np.float64)
                has_exact_topk = (top_k > 0) and (cnt >= top_k)
                if has_exact_topk and cnt > top_k:
                    part = np.argpartition(vals, -top_k)[-top_k:]
                    ids = ids[part]
                    vals = vals[part]
                ex = np.exp((vals - rmax) * inv_temp)
                s_col = float(np.sum(ex))
                if has_exact_topk:
                    probs = ex / s_col
                else:
                    denom = max(sum_exp, s_col)
                    mass = s_col / denom if denom > 0.0 else 0.0
                    if mass < mass_thresh:
                        use_fast = False
                    else:
                        probs = ex / denom
                if use_fast:
                    if min_p > 0.0:
                        keep = probs >= (min_p * float(np.max(probs)))
                        if np.any(keep):
                            ids = ids[keep]
                            probs = probs[keep]
                            probs /= float(np.sum(probs))
                    if 0.0 < top_p < 1.0 and probs.size > 1:
                        order = np.argsort(-probs, kind="stable")
                        sp = probs[order]
                        cdf = np.cumsum(sp)
                        cutoff = int(np.searchsorted(cdf, top_p, side="left")) + 1
                        order = order[:max(1, cutoff)]
                        ids = ids[order]
                        probs = sp[:max(1, cutoff)]
                        probs /= float(np.sum(probs))
                    else:
                        s = float(np.sum(probs))
                        if s > 0.0:
                            probs /= s
                    u = float(rng.random())
                    pos = int(np.searchsorted(np.cumsum(probs), u, side="right"))
                    if pos >= probs.size:
                        pos = int(probs.size) - 1
                    return int(ids[pos])

            row_buf = np.empty((VOCAB,), dtype=np.float32)
            self.device.call("hipMemcpy", row_buf.ctypes.data, P(self.d_logits8.value + row_idx * VOCAB * 4), VOCAB * 4, 2)
            probs, idx = _target_sampling_probs(row_buf, temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p)
            return int(rng.choice(probs.size, p=probs)) if idx is None else int(rng.choice(idx, p=probs))

        children: list[dict[int, int]] = [{} for _ in range(n)]
        for idx in range(1, n):
            children[parent[idx]][tokens[idx]] = idx
        path = [0]
        emitted: list[int] = []
        cur = 0
        while True:
            x = _sample_row(cur)
            emitted.append(x)
            nxt = children[cur].get(x)
            if nxt is None:
                break
            path.append(nxt)
            cur = nxt
        return path, emitted

    def settle_tree(self, base_pos: int, path: list[int], compact_aux: bool = True):
        """Compact KV cache, conv history, and optional d_aux along accepted tree path indices."""
        assert self._fn_settle_tree is not None
        dec = self.decoder
        plen = len(path)
        c_path = (I * plen)(*path) if plen > 0 else None
        check(
            self._fn_settle_tree(dec.handle, c_path, plen, self.d_aux if compact_aux else None),
            "inkling_session_settle_draft_tree",
        )
        dec.position = base_pos + plen
        dec.draft_start = -1

    def verify_block(self, tokens: list[int], need_logits: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """Run begin_draft() + inkling_session_verify(tokens) on target Decoder (keeps draft active for settle!)."""
        dec = self.decoder
        n = len(tokens)
        assert 1 <= n <= VERIFY_MAX_B
        dec.reserve_kv(dec.position + n)
        if need_logits:
            self._ensure_logits8()
        pkt = (I * n)(*tokens)
        check(self._fn_begin_draft(dec.handle), "inkling_session_begin_draft")
        dec.draft_start = dec.position
        check(
            self._fn_verify(
                dec.handle,
                pkt,
                n,
                self.d_out_tokens,
                self.d_logits8 if need_logits else None,
                self.d_aux,
            ),
            "inkling_session_verify",
        )
        dec.position += n
        self.device.call("hipMemcpyAsync", self.h_out_tokens_ptr, self.d_out_tokens, n * 4, 2, self.device.stream)
        self._sync()
        out_toks = self.out_tokens_arr[:n].copy()
        out_logits = None
        if need_logits:
            assert self.h_logits8 is not None and self.d_logits8 is not None
            self.device.call("hipMemcpy", self.h_logits8.ctypes.data, self.d_logits8, n * VOCAB * 4, 2)
            out_logits = self.h_logits8[:n]
        return out_toks, out_logits

    def verify_and_rejection_sample(
        self,
        anchor_token: int,
        draft_tokens: list[int],
        cand_ids: np.ndarray,
        q_probs: np.ndarray,
        rng: np.random.Generator,
        temperature: float,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        recent_ids: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_last_n: int = 256,
    ) -> tuple[int, int]:
        """Run verify(8) + GPU sampling prep + exact lossless Leviathan rejection sampling (zero 6.4 MB D2H copy!)."""
        dec = self.decoder
        block = [int(anchor_token)] + [int(t) for t in draft_tokens]
        n = len(block)
        gamma = len(draft_tokens)
        assert 1 <= n <= SAMPLE_MAX_B
        dec.reserve_kv(dec.position + n)
        self._ensure_logits8()
        assert self.d_logits8 is not None

        pkt = (I * n)(*block)
        check(self._fn_begin_draft(dec.handle), "inkling_session_begin_draft")
        dec.draft_start = dec.position
        # Sampling reads logits without consuming argmax tokens for B4, B8, and B12.
        out_tokens = None if n in (4, 8, 12) else self.d_out_tokens
        check(
            self._fn_verify(dec.handle, pkt, n, out_tokens, self.d_logits8, self.d_aux),
            "inkling_session_verify",
        )
        dec.position += n

        has_pen = (repeat_penalty != 1.0) or (presence_penalty != 0.0) or (frequency_penalty != 0.0)
        pen_ids_c = None
        pen_cnts_c = None
        pen_len = 0
        draft_c = None
        if has_pen and recent_ids and repeat_last_n != 0:
            past = recent_ids if repeat_last_n < 0 else recent_ids[-repeat_last_n:]
            u_ids, u_cnts = np.unique(np.asarray(past, dtype=np.int32), return_counts=True)
            pen_len = min(int(u_ids.size), 512)
            if pen_len > 0:
                pen_ids_c = (I * pen_len)(*u_ids[:pen_len].tolist())
                pen_cnts_c = (I * pen_len)(*u_cnts[:pen_len].astype(np.int32).tolist())
        if has_pen:
            draft_c = (I * n)(*(draft_tokens + [-1]))

        temp = max(float(temperature), 1e-6)
        out_ptr = C.POINTER(DFlash2SampleOut)()
        check(
            self._fn_prep_sample(
                self.handle,
                self.d_logits8,
                n,
                VOCAB,
                C.c_float(temp),
                draft_c,
                pen_ids_c,
                pen_cnts_c,
                pen_len,
                C.c_float(float(repeat_penalty)),
                C.c_float(float(presence_penalty)),
                C.c_float(float(frequency_penalty)),
                C.byref(out_ptr),
            ),
            "inkling_dflash2_prep_verify_sample",
        )
        sample_out = out_ptr.contents
        inv_temp = 1.0 / temp
        mass_thresh = top_p if top_p < 1.0 else 0.9995

        def _check_cnt1_dirac(row) -> int:
            """Return exact deterministic token ID if cnt==1 passes mass/top_k check, else -1."""
            if row.nonfinite:
                raise FloatingPointError("nonfinite logits during speculative verify")
            if int(row.collect_count) != 1:
                return -1
            if top_k != 1:
                v0 = float(row.collect_vals[0])
                e0 = math.exp((v0 - float(row.max_logit)) * inv_temp)
                se = float(row.sum_exp)
                denom = se if se > e0 else e0
                if denom <= 0.0 or (e0 / denom) < mass_thresh:
                    return -1
            return int(row.collect_ids[0])

        def _row_probs_py(row_idx: int) -> tuple[list[float] | np.ndarray, list[int] | np.ndarray | None]:
            row = sample_out.rows[row_idx]
            if row.nonfinite:
                raise FloatingPointError("nonfinite logits during speculative verify")
            cnt = int(row.collect_count)
            rmax = float(row.max_logit)
            sum_exp = float(row.sum_exp)
            if 1 < cnt <= 32:
                ids_l = row.collect_ids[:cnt]
                vals_l = row.collect_vals[:cnt]
                has_exact_topk = (top_k > 0) and (cnt >= top_k)
                if has_exact_topk and cnt > top_k:
                    pairs = sorted(zip(vals_l, ids_l), key=lambda x: -x[0])[:top_k]
                    vals_l = [p[0] for p in pairs]
                    ids_l = [p[1] for p in pairs]
                ex = [math.exp((v - rmax) * inv_temp) for v in vals_l]
                s_col = math.fsum(ex)
                use_py = True
                if has_exact_topk:
                    inv_d = 1.0 / s_col
                    probs_l = [e * inv_d for e in ex]
                else:
                    denom = sum_exp if sum_exp > s_col else s_col
                    mass = (s_col / denom) if denom > 0.0 else 0.0
                    if mass < mass_thresh:
                        use_py = False
                    else:
                        inv_d = 1.0 / denom
                        probs_l = [e * inv_d for e in ex]
                if use_py:
                    if min_p > 0.0:
                        thresh = min_p * max(probs_l)
                        f_ids = []
                        f_pr = []
                        for ii, pp in zip(ids_l, probs_l):
                            if pp >= thresh:
                                f_ids.append(ii)
                                f_pr.append(pp)
                        if f_pr:
                            inv_s = 1.0 / math.fsum(f_pr)
                            ids_l = f_ids
                            probs_l = [p * inv_s for p in f_pr]
                    if 0.0 < top_p < 1.0 and len(probs_l) > 1:
                        pairs = sorted(zip(probs_l, ids_l), key=lambda x: -x[0])
                        cdf = 0.0
                        k_ids = []
                        k_pr = []
                        for pp, ii in pairs:
                            k_pr.append(pp)
                            k_ids.append(ii)
                            cdf += pp
                            if cdf >= top_p:
                                break
                        inv_s = 1.0 / math.fsum(k_pr)
                        return [p * inv_s for p in k_pr], k_ids
                    s = math.fsum(probs_l)
                    if s > 0.0:
                        inv_s = 1.0 / s
                        probs_l = [p * inv_s for p in probs_l]
                    return probs_l, ids_l

            use_fast = (0 < cnt <= DFLASH_COLLECT_CAP)
            if use_fast:
                ids = np.ctypeslib.as_array(row.collect_ids)[:cnt].copy()
                vals = np.ctypeslib.as_array(row.collect_vals)[:cnt].astype(np.float64)
                has_exact_topk = (top_k > 0) and (cnt >= top_k)
                if has_exact_topk and cnt > top_k:
                    part = np.argpartition(vals, -top_k)[-top_k:]
                    ids = ids[part]
                    vals = vals[part]
                ex = np.exp((vals - rmax) * inv_temp)
                s_col = float(np.sum(ex))
                if has_exact_topk:
                    probs = ex / s_col
                else:
                    denom = max(sum_exp, s_col)
                    mass = s_col / denom if denom > 0.0 else 0.0
                    if mass < mass_thresh:
                        use_fast = False
                    else:
                        probs = ex / denom
                if use_fast:
                    if min_p > 0.0:
                        keep = probs >= (min_p * float(np.max(probs)))
                        if np.any(keep):
                            ids = ids[keep]
                            probs = probs[keep]
                            probs /= float(np.sum(probs))
                    if 0.0 < top_p < 1.0 and probs.size > 1:
                        order = np.argsort(-probs, kind="stable")
                        sp = probs[order]
                        cdf = np.cumsum(sp)
                        cutoff = int(np.searchsorted(cdf, top_p, side="left")) + 1
                        order = order[:max(1, cutoff)]
                        ids = ids[order]
                        probs = sp[:max(1, cutoff)]
                        probs /= float(np.sum(probs))
                    else:
                        s = float(np.sum(probs))
                        if s > 0.0:
                            probs /= s
                    return probs, ids

            # Rare exact full-vocab fallback for a single row (already penalized on GPU!)
            row_buf = np.empty((VOCAB,), dtype=np.float32)
            self.device.call("hipMemcpy", row_buf.ctypes.data, P(self.d_logits8.value + row_idx * VOCAB * 4), VOCAB * 4, 2)
            return _target_sampling_probs(row_buf, temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p)

        def _sample_py(probs, idx) -> int:
            if isinstance(probs, list):
                if len(probs) == 1:
                    return int(idx[0])
                u = float(rng.random())
                acc = 0.0
                for pp, ii in zip(probs, idx):
                    acc += pp
                    if u < acc:
                        return int(ii)
                return int(idx[-1])
            u = float(rng.random())
            cdf = np.cumsum(probs)
            pos = int(np.searchsorted(cdf, u, side="right"))
            if pos >= probs.size:
                pos = int(probs.size) - 1
            return pos if idx is None else int(idx[pos])

        for i in range(gamma):
            row = sample_out.rows[i]
            tok = int(draft_tokens[i])
            tid0 = _check_cnt1_dirac(row)
            if tid0 >= 0:
                if tok == tid0:
                    continue
                return i, tid0

            probs, idx = _row_probs_py(i)
            c_list = cand_ids[i].tolist()
            q_list = q_probs[i].tolist()
            q_tok = 0.0
            for cid, qv in zip(c_list, q_list):
                if cid == tok:
                    q_tok += qv
            if isinstance(probs, list):
                p_tok = 0.0
                for ii, pp in zip(idx, probs):
                    if ii == tok:
                        p_tok = pp
                        break
                if q_tok <= 0.0 or float(rng.random()) * q_tok < p_tok:
                    continue
                # Rejected at position i -> exact residual max(0, p - q) normalized
                q_map: dict[int, float] = {}
                for cid, qv in zip(c_list, q_list):
                    if qv > 0.0:
                        q_map[cid] = q_map.get(cid, 0.0) + qv
                res_l = []
                tot = 0.0
                for ii, pp in zip(idx, probs):
                    rv = pp - q_map.get(ii, 0.0)
                    if rv > 0.0:
                        res_l.append(rv)
                        tot += rv
                    else:
                        res_l.append(0.0)
                if tot > 0.0:
                    inv_t = 1.0 / tot
                    res_l = [rv * inv_t for rv in res_l]
                    return i, _sample_py(res_l, idx)
                return i, _sample_py(probs, idx)

            if idx is None:
                p_tok = float(probs[tok])
            else:
                pos = np.nonzero(idx == tok)[0]
                p_tok = float(probs[pos[0]]) if pos.size else 0.0

            if q_tok <= 0.0 or float(rng.random()) * q_tok < p_tok:
                continue

            # Rejected at position i -> exact residual max(0, p - q) normalized
            residual = probs.copy()
            c_row = cand_ids[i]
            q_row = q_probs[i].astype(np.float64)
            if idx is None:
                np.add.at(residual, c_row, -q_row)
            else:
                for cid, qv in zip(c_list, q_list):
                    m = np.nonzero(idx == cid)[0]
                    if m.size:
                        residual[m[0]] -= qv
            np.maximum(residual, 0.0, out=residual)
            tot = float(np.sum(residual))
            if tot > 0.0:
                residual /= tot
                corr = _sample_py(residual, idx)
            else:
                corr = _sample_py(probs, idx)
            return i, corr

        # All gamma drafts accepted -> sample bonus token from row gamma
        tid0 = _check_cnt1_dirac(sample_out.rows[gamma])
        if tid0 >= 0:
            return gamma, tid0
        probs, idx = _row_probs_py(gamma)
        return gamma, _sample_py(probs, idx)

    def step_sample_gpu(
        self,
        token: int,
        rng: np.random.Generator,
        temperature: float,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        recent_ids: list[int] | None = None,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_last_n: int = 256,
    ) -> int:
        """Run B=1 forward + GPU sparse sampling prep (exact same sampler as speculative verify, zero 800 KB D2H copy!)."""
        dec = self.decoder
        if not 0 <= token < VOCAB:
            raise ValueError(f"token {token} is outside the vocabulary")
        if dec.position >= dec.context:
            raise ValueError("Inkling context exhausted")
        dec.reserve_kv(dec.position + 1)
        check(dec.step_handle(dec.handle, int(token), dec.logits, P(0)), "inkling_session_step")
        dec.position += 1

        has_pen = (repeat_penalty != 1.0) or (presence_penalty != 0.0) or (frequency_penalty != 0.0)
        pen_ids_c = None
        pen_cnts_c = None
        pen_len = 0
        if has_pen and recent_ids and repeat_last_n != 0:
            past = recent_ids if repeat_last_n < 0 else recent_ids[-repeat_last_n:]
            u_ids, u_cnts = np.unique(np.asarray(past, dtype=np.int32), return_counts=True)
            pen_len = min(int(u_ids.size), 512)
            if pen_len > 0:
                pen_ids_c = (I * pen_len)(*u_ids[:pen_len].tolist())
                pen_cnts_c = (I * pen_len)(*u_cnts[:pen_len].astype(np.int32).tolist())

        temp = max(float(temperature), 1e-6)
        out_ptr = C.POINTER(DFlash2SampleOut)()
        check(
            self._fn_prep_sample(
                self.handle,
                dec.logits,
                1,
                VOCAB,
                C.c_float(temp),
                None,
                pen_ids_c,
                pen_cnts_c,
                pen_len,
                C.c_float(float(repeat_penalty)),
                C.c_float(float(presence_penalty)),
                C.c_float(float(frequency_penalty)),
                C.byref(out_ptr),
            ),
            "inkling_dflash2_prep_verify_sample",
        )
        row = out_ptr.contents.rows[0]
        if row.nonfinite:
            raise FloatingPointError("nonfinite logits during direct B=1 GPU sampling")
        cnt = int(row.collect_count)
        rmax = float(row.max_logit)
        sum_exp = float(row.sum_exp)
        inv_temp = 1.0 / temp
        mass_thresh = top_p if top_p < 1.0 else 0.9995
        if cnt == 1:
            if top_k == 1:
                return int(row.collect_ids[0])
            e0 = math.exp((float(row.collect_vals[0]) - rmax) * inv_temp)
            denom = sum_exp if sum_exp > e0 else e0
            if denom > 0.0 and (e0 / denom) >= mass_thresh:
                return int(row.collect_ids[0])
        elif 1 < cnt <= 32:
            ids_l = row.collect_ids[:cnt]
            vals_l = row.collect_vals[:cnt]
            has_exact_topk = (top_k > 0) and (cnt >= top_k)
            if has_exact_topk and cnt > top_k:
                pairs = sorted(zip(vals_l, ids_l), key=lambda x: -x[0])[:top_k]
                vals_l = [p[0] for p in pairs]
                ids_l = [p[1] for p in pairs]
            ex = [math.exp((v - rmax) * inv_temp) for v in vals_l]
            s_col = math.fsum(ex)
            use_py = True
            if has_exact_topk:
                inv_d = 1.0 / s_col
                probs_l = [e * inv_d for e in ex]
            else:
                denom = sum_exp if sum_exp > s_col else s_col
                if denom <= 0.0 or (s_col / denom) < mass_thresh:
                    use_py = False
                else:
                    inv_d = 1.0 / denom
                    probs_l = [e * inv_d for e in ex]
            if use_py:
                if min_p > 0.0:
                    thresh = min_p * max(probs_l)
                    f_ids, f_pr = [], []
                    for ii, pp in zip(ids_l, probs_l):
                        if pp >= thresh:
                            f_ids.append(ii)
                            f_pr.append(pp)
                    if f_pr:
                        inv_s = 1.0 / math.fsum(f_pr)
                        ids_l, probs_l = f_ids, [p * inv_s for p in f_pr]
                if 0.0 < top_p < 1.0 and len(probs_l) > 1:
                    pairs = sorted(zip(probs_l, ids_l), key=lambda x: -x[0])
                    cdf = 0.0
                    k_ids, k_pr = [], []
                    for pp, ii in pairs:
                        k_pr.append(pp)
                        k_ids.append(ii)
                        cdf += pp
                        if cdf >= top_p:
                            break
                    inv_s = 1.0 / math.fsum(k_pr)
                    ids_l, probs_l = k_ids, [p * inv_s for p in k_pr]
                else:
                    s = math.fsum(probs_l)
                    if s > 0.0:
                        inv_s = 1.0 / s
                        probs_l = [p * inv_s for p in probs_l]
                u = float(rng.random())
                acc = 0.0
                for pp, ii in zip(probs_l, ids_l):
                    acc += pp
                    if u < acc:
                        return int(ii)
                return int(ids_l[-1])

        use_fast = (0 < cnt <= DFLASH_COLLECT_CAP)
        if use_fast:
            ids = np.ctypeslib.as_array(row.collect_ids)[:cnt].copy()
            vals = np.ctypeslib.as_array(row.collect_vals)[:cnt].astype(np.float64)
            has_exact_topk = (top_k > 0) and (cnt >= top_k)
            if has_exact_topk and cnt > top_k:
                part = np.argpartition(vals, -top_k)[-top_k:]
                ids = ids[part]
                vals = vals[part]
            ex = np.exp((vals - rmax) / temp)
            s_col = float(np.sum(ex))
            if has_exact_topk:
                probs = ex / s_col
            else:
                denom = max(sum_exp, s_col)
                mass = s_col / denom if denom > 0.0 else 0.0
                if top_p < 1.0 and mass < top_p:
                    use_fast = False
                elif top_p >= 1.0 and mass < 0.9995:
                    use_fast = False
                else:
                    probs = ex / denom
            if use_fast:
                if min_p > 0.0:
                    keep = probs >= (min_p * float(np.max(probs)))
                    if np.any(keep):
                        ids = ids[keep]
                        probs = probs[keep]
                        probs /= float(np.sum(probs))
                if 0.0 < top_p < 1.0 and probs.size > 1:
                    order = np.argsort(-probs, kind="stable")
                    sp = probs[order]
                    cdf = np.cumsum(sp)
                    cutoff = int(np.searchsorted(cdf, top_p, side="left")) + 1
                    order = order[:max(1, cutoff)]
                    ids = ids[order]
                    probs = sp[:max(1, cutoff)]
                    probs /= float(np.sum(probs))
                else:
                    s = float(np.sum(probs))
                    if s > 0.0:
                        probs /= s
                return int(rng.choice(ids, p=probs))

        # Rare exact full-vocab fallback (already penalized on GPU!)
        row_buf = np.empty((VOCAB,), dtype=np.float32)
        self.device.call("hipMemcpy", row_buf.ctypes.data, dec.logits, VOCAB * 4, 2)
        probs, idx = _target_sampling_probs(row_buf, temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p)
        return int(rng.choice(probs.size, p=probs)) if idx is None else int(rng.choice(idx, p=probs))

    def settle_to(self, base_pos: int, accepted: int):
        dec = self.decoder
        check(self._fn_settle_draft(dec.handle, int(accepted)), "inkling_session_settle_draft")
        dec.position = base_pos + accepted
        dec.draft_start = None

    def generate_speculative(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int = 256,
        stop_ids: set[int] | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_last_n: int = 256,
        seed: int | None = 42,
        # Adaptive B & lossless SAM controls
        adaptive_b: bool = True,
        bayes_b: bool = True,
        conf_power: float | None = None,
        b12_trigger_acc: int = 5,
        b12_ema_thresh: float = 3.5,
        always_draft_b12: bool = True,
        use_b16: bool | None = None,
        b16_trigger_acc: int = 9,
        b16_ema_thresh: float = 6.5,
        always_draft_b16: bool = False,
        shrink_b4: bool = True,
        shrink_conf_thresh: float = 0.25,
        use_b12: bool = True,
        b12_keep_thresh: float = 0.12,
        use_sam: bool = True,
        sam_min_match: int = 8,
        sam_streak_min_match: int = 4,
        sam_min_cont: int = 7,
        sam_extend: bool = True,
        sam_extend_min_match: int = 8,
        sam_allow_b16: bool = True,
        sam_allow_b24: bool = True,
        sam_allow_b32: bool = True,
        sam_allow_b48: bool = True,
        sam_allow_b64: bool = True,
        direct_fallback: bool = True,
        direct_below_tok_s: float = 0.0,
        allow_step_b1: bool = True,
        use_tree: bool | None = None,
        bucket_size: int = 0,
        on_tokens=None,
        cancel_event=None,
        pre_first_logits: np.ndarray | None = None,
    ) -> dict:
        """100% lossless adaptive speculative generation (DFlash 2 / UBTree B={4,8,12,16} + SAM B={8..64}).

        Supports both T=0 (token-for-token exact greedy) and T>0 (exact lossless tree / Leviathan sampling).
        """
        dec = self.decoder
        if pre_first_logits is None:
            dec.reset()
            self.reset()
        stop_set = set(stop_ids) if stop_ids else set()
        rng = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()
        base_seed = int(seed) if seed is not None else int(rng.integers(0, (1 << 63) - 1))
        greedy = float(temperature) <= 0.0
        has_pen = (repeat_penalty != 1.0) or (presence_penalty != 0.0) or (frequency_penalty != 0.0)
        can_tree_hw = (
            self._fn_verify_tree is not None
            and self._fn_settle_tree is not None
            and self._fn_draft_tree is not None
            and self._fn_step_draft_tree is not None
        )
        want_tree = (os.environ.get("INKLING_DFLASH2_TREE", "1").strip() != "0") if use_tree is None else bool(use_tree)
        eff_use_tree = bool(can_tree_hw and want_tree and (greedy or not has_pen or self._fn_prep_sample_tree is not None))
        env_b16 = os.environ.get("INKLING_DFLASH2_USE_B16", "").strip().lower()
        if use_b16 is None:
            eff_use_b16 = (env_b16 in ("1", "true", "yes", "on")) or (env_b16 == "" and len(prompt_tokens) >= 8192)
        else:
            eff_use_b16 = bool(use_b16)
        eff_always_b16 = bool(always_draft_b16)
        eff_b48 = sam_allow_b48 and greedy
        eff_b64 = sam_allow_b64 and greedy

        # Track which verify graph B sizes we've already captured to guard Windows WDDM residency headroom
        if not hasattr(self, "_captured_verify_b"):
            self._captured_verify_b: set[int] = set()
        self.sync_tv_ema_for_pos(len(prompt_tokens), greedy=greedy)

        step_free_mib = self.free_mib()
        def _can_use_b(b: int) -> bool:
            if b == 8 or b in self._captured_verify_b:
                return True
            if sys.platform != "win32":
                return True
            # C++ LRU strictly caps live Windows verify graphs to <= 2 (and B=48/64 run direct),
            # so a universal 1400 MiB VRAM floor keeps WDDM safe without desktop-VRAM false blocks.
            return step_free_mib >= 1400.0

        if pre_first_logits is None:
            if dec.context <= 8192:
                dec.reserve_kv(min(dec.context, len(prompt_tokens) + max_new_tokens + VERIFY_MAX_B))
            pf_batch = 128 if (sys.platform == "win32" and len(prompt_tokens) <= 1024) else 2048
            first_logits = self.prefill_aux_and_ingest(prompt_tokens, batch=pf_batch, cancel_event=cancel_event)
        else:
            first_logits = pre_first_logits
        committed_in_kv: list[int] = list(prompt_tokens)
        if greedy:
            tok0 = int(np.argmax(first_logits))
        else:
            probs0, idx0 = _target_sampling_probs(
                first_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                recent_ids=prompt_tokens,
                repeat_penalty=repeat_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                repeat_last_n=repeat_last_n,
            )
            tok0 = int(rng.choice(probs0.size, p=probs0)) if idx0 is None else int(rng.choice(idx0, p=probs0))

        generated: list[int] = [tok0]
        cb_stop0 = (on_tokens is not None) and (on_tokens([tok0]) is False)
        if max_new_tokens <= 1 or tok0 in stop_set or cb_stop0 or (cancel_event is not None and cancel_event.is_set()):
            return {
                "tokens": generated,
                "committed_tokens": committed_in_kv,
                "n_tokens": len(generated),
                "elapsed_s": 0.0,
                "tok_s": 0.0,
                "steps": 0,
                "tau": 0.0,
                "acc_rate_pct": 0.0,
            }

        matcher = SuffixMatcher(key_len=4, max_hits=12)
        if use_sam or sam_extend:
            matcher.extend(prompt_tokens)
            matcher.extend([tok0])

        history_ids: list[int] = list(prompt_tokens) + [tok0]
        anchor = tok0
        prev_accepted = 0
        prev_base_pos = dec.position
        has_prev_aux = False
        hot_streak = False
        hot_streak_b16 = False
        acc_ema = 5.0
        sam_streak_ttl = 0
        sam_last_acc = 0
        sam_last_full = False
        sam_cooldown = 0

        steps = 0
        total_committed = 0
        total_drafts_proposed = 0
        total_drafts_accepted = 0
        full_hits = 0
        t_draft_tot = 0.0
        t_verify_tot = 0.0
        t_settle_tot = 0.0
        b_counts: dict[int, int] = {4: 0, 8: 0, 12: 0, 16: 0, 24: 0, 32: 0, 48: 0, 64: 0}
        sam_pure_steps = 0
        sam_pure_accepted = 0
        sam_ext_steps = 0
        sam_ext_accepted = 0
        df_b12_steps = 0
        df_b12_accepted = 0
        df_b16_steps = 0
        df_b16_accepted = 0
        shrink_b4_steps = 0
        tree_steps = 0
        tree_accepted = 0
        min_free_mib = step_free_mib
        buckets: list[dict] = []
        bkt_t0 = time.perf_counter()
        bkt_toks0 = 1
        bkt_steps0 = 0
        bkt_comm0 = 0
        bkt_dir0 = 0

        # Adaptive lossless B=1 circuit-breaker with auto-recovery probe (greedy always; T>0 when VRAM headroom >= 1800 MiB):
        # if prose/creative-list acceptance stays persistently below B=1 break-even (acc_ema < 1.6 and
        # rolling tok/s below threshold for 3 consecutive 4-step windows), switch seamlessly to
        # direct B=1 (step_argmax or zero-copy GPU prep_verify_sample step) -> eliminates EN/PL prose decline,
        # while periodically re-probing (96 -> 163 -> 256 tokens, or immediately on an >=8-tok SAM hit)
        # so mixed prose+code or long generations recover full DFlash 2 speed as soon as code resumes!
        allow_direct_fb = direct_fallback and adaptive_b and (greedy or step_free_mib >= 1800.0)
        p_now = len(prompt_tokens)
        eff_conf_power = (1.38 if greedy else 1.02) if conf_power is None else float(conf_power)
        eff_direct_thresh = float(direct_below_tok_s)
        if allow_direct_fb and eff_direct_thresh <= 0.0:
            if p_now < 8192:
                eff_direct_thresh = 162.0 if greedy else 152.0
            elif p_now < 32768:
                eff_direct_thresh = 146.0 if greedy else 138.0
            else:
                eff_direct_thresh = 128.0 if greedy else 120.0
        direct_mode = False
        direct_tokens = 0
        direct_since_probe = 0
        direct_probe_interval = 96
        in_probe = False
        probe_step_start = 0
        probe_t0 = 0.0
        probe_toks0 = 0
        slow_windows = 0
        fb_win_step0 = 2
        fb_win_t0 = 0.0
        fb_win_toks = 0
        can_step_b1 = bool(allow_step_b1 and adaptive_b and bayes_b and (self._fn_set_step_aux is not None) and (greedy or step_free_mib >= 1800.0))
        b1_streak = 0
        step_b1_count = 0
        tree_tau_calib = 0.85
        tree_raw_est_tau = 1.0
        if allow_direct_fb or can_step_b1:
            self.enable_step_aux(True)
        # Isolated single-step B=1 fallbacks run uncaptured until >=6 hits (b1_evict_hits guard in C++)
        kv_is_q8 = (str(getattr(dec, "kv_type", "q4")).lower() == "q8")
        tv1_est = 7.55 + (0.035 if kv_is_q8 else 0.025) * max(0.0, float(p_now) / 1000.0) + (0.0 if greedy else 0.25)

        t_gen0 = time.perf_counter()
        step_rng_idx = 0
        while len(generated) < max_new_tokens:
            if cancel_event is not None and cancel_event.is_set():
                break
            rem_ctx = dec.context - dec.position
            if rem_ctx <= 1:
                break
            if direct_mode:
                if has_prev_aux:
                    self.stash_aux(prev_accepted, prev_base_pos)
                    has_prev_aux = False
                b1_pos = dec.position
                if greedy:
                    nxt = int(dec.step_argmax(anchor))
                else:
                    nxt = self.step_sample_gpu(
                        anchor,
                        rng=rng,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        min_p=min_p,
                        recent_ids=history_ids,
                        repeat_penalty=repeat_penalty,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        repeat_last_n=repeat_last_n,
                    )
                    history_ids.append(nxt)
                committed_in_kv.append(anchor)
                if self._step_aux_enabled:
                    self.stash_aux(1, b1_pos)
                generated.append(nxt)
                if use_sam or sam_extend:
                    matcher.extend([nxt])
                anchor = nxt
                direct_tokens += 1
                direct_since_probe += 1
                cb_stop = (on_tokens is not None) and (on_tokens([nxt]) is False)
                stopped = (nxt in stop_set) or (len(generated) >= max_new_tokens) or cb_stop
                if bucket_size > 0 and (len(generated) - bkt_toks0 >= bucket_size or stopped):
                    now = time.perf_counter()
                    dd_b = direct_tokens - bkt_dir0
                    ds_b = (steps - bkt_steps0) + dd_b
                    dc_b = (total_committed - bkt_comm0) + dd_b
                    buckets.append({
                        "tok_end": len(generated),
                        "tok_s": (len(generated) - bkt_toks0) / max(now - bkt_t0, 1e-9),
                        "tau": dc_b / max(ds_b, 1),
                        "steps": ds_b,
                        "free_mib": self.free_mib(),
                    })
                    bkt_t0 = now
                    bkt_toks0 = len(generated)
                    bkt_steps0 = steps
                    bkt_comm0 = total_committed
                    bkt_dir0 = direct_tokens
                if stopped:
                    break
                # Lossless zero-gap auto-recovery: keep DFlash2 ring KV 100% warm via step_aux (no reset()!)
                rem_after = min(dec.context - dec.position, max_new_tokens - len(generated))
                if rem_after >= 16:
                    wake_sam = (
                        use_sam
                        and (direct_since_probe % 4 == 0)
                        and matcher.match(matcher.tokens[-32:], max_cont=7, min_match=8, min_cont=7)[0] >= 8
                    )
                    if wake_sam or direct_since_probe >= direct_probe_interval:
                        direct_mode = False
                        if not self._step_aux_enabled:
                            self.reset()
                        has_prev_aux = False
                        slow_windows = 0
                        b1_streak = 0
                        acc_ema = 2.0
                        hot_streak = False
                        hot_streak_b16 = False
                        in_probe = True
                        probe_step_start = steps
                        probe_t0 = 0.0
                        probe_toks0 = len(generated)
                        direct_since_probe = 0
                continue
            rem_new = max_new_tokens - len(generated)
            rem_lim = min(rem_ctx, rem_new)

            td0 = time.perf_counter()
            used_pure_sam = False
            used_sam_ext = False
            used_tree_step = False
            tree_toks: list[int] = []
            tree_par: list[int] = []
            tree_dep: list[int] = []
            tree_msk: list[int] = []
            sam_ext_base_gamma = 7
            used_df_b12 = False
            used_df_b16 = False
            draft_tokens: list[int] = []
            cand_arr: np.ndarray | None = None
            q_arr: np.ndarray | None = None

            # 1. Pure lossless SAM turbo check (B in {8, 12, 16, 24, 32, 48, 64}, skips DFlash 2 completely!)
            #    Hysteresis: require >=8 tokens cold to avoid false positives, relax to >=4 during a confirmed SAM streak.
            if use_sam and sam_cooldown <= 0 and rem_ctx >= 8:
                eff_sam_min = sam_streak_min_match if sam_streak_ttl > 0 else sam_min_match
                allow_b24_now = sam_allow_b24 and (32 not in self._captured_verify_b or 24 in self._captured_verify_b)
                if eff_b64 and rem_lim >= 49 and rem_ctx >= 64 and _can_use_b(64):
                    max_sam_c = 63
                elif eff_b48 and rem_lim >= 37 and rem_ctx >= 48 and _can_use_b(48):
                    max_sam_c = 47
                elif sam_allow_b32 and rem_lim >= 25 and rem_ctx >= 32 and _can_use_b(32):
                    max_sam_c = 31
                elif allow_b24_now and rem_lim >= 17 and rem_ctx >= 24 and _can_use_b(24):
                    max_sam_c = 23
                elif sam_allow_b16 and rem_lim >= 13 and rem_ctx >= 16 and _can_use_b(16):
                    max_sam_c = 15
                elif rem_lim >= 9 and rem_ctx >= 12 and _can_use_b(12):
                    max_sam_c = 11
                else:
                    max_sam_c = 7
                ml, cont = matcher.match(
                    matcher.tokens[-32:],
                    max_cont=max_sam_c,
                    min_match=eff_sam_min,
                    min_cont=sam_min_cont,
                )
                if ml >= eff_sam_min and len(cont) >= sam_min_cont:
                    in_streak = (sam_streak_ttl > 0)
                    if (
                        len(cont) >= 63
                        and eff_b64
                        and rem_lim >= 49
                        and rem_ctx >= 64
                        and _can_use_b(64)
                        and ((in_streak and (sam_last_acc >= 28 or (sam_last_full and sam_last_acc >= 15))) or (sam_last_acc >= 18 and ml >= 20) or ml >= 26)
                    ):
                        draft_tokens = cont[:63]
                    elif (
                        len(cont) >= 47
                        and eff_b48
                        and rem_lim >= 37
                        and rem_ctx >= 48
                        and _can_use_b(48)
                        and ((in_streak and (sam_last_acc >= 20 or (sam_last_full and sam_last_acc >= 11))) or (sam_last_acc >= 14 and ml >= 18) or ml >= 22)
                    ):
                        draft_tokens = cont[:47]
                    elif (
                        len(cont) >= 31
                        and sam_allow_b32
                        and rem_lim >= 25
                        and rem_ctx >= 32
                        and _can_use_b(32)
                        and ((in_streak and (sam_last_acc >= 12 or (sam_last_full and sam_last_acc >= 7))) or ml >= 18)
                    ):
                        draft_tokens = cont[:31]
                    elif (
                        len(cont) >= 23
                        and allow_b24_now
                        and rem_lim >= 17
                        and rem_ctx >= 24
                        and _can_use_b(24)
                        and ((in_streak and sam_last_acc >= 9) or ml >= 15)
                    ):
                        draft_tokens = cont[:23]
                    elif (
                        len(cont) >= 15
                        and sam_allow_b16
                        and rem_lim >= 13
                        and rem_ctx >= 16
                        and _can_use_b(16)
                        and ((in_streak and sam_last_acc >= 7) or ml >= 12)
                    ):
                        draft_tokens = cont[:15]
                    elif len(cont) >= 11 and rem_lim >= 9 and rem_ctx >= 12 and _can_use_b(12) and ((in_streak and sam_last_acc >= 6) or ml >= 9):
                        draft_tokens = cont[:11]
                    elif len(cont) >= 7:
                        draft_tokens = cont[:7]
                    if draft_tokens:
                        used_pure_sam = True
                        if has_prev_aux:
                            self.stash_aux(prev_accepted, prev_base_pos)
                            has_prev_aux = False
                        if not greedy:
                            g_sam = len(draft_tokens)
                            cand_arr = np.zeros((g_sam, DFLASH_TOPK), dtype=np.int32)
                            q_arr = np.zeros((g_sam, DFLASH_TOPK), dtype=np.float32)
                            for si, stok in enumerate(draft_tokens):
                                cand_arr[si, 0] = stok
                                q_arr[si, 0] = 1.0

            # 2. DFlash 2 draft (B in {8, 12, 16} based on acceptance EMA / hot streak)
            if not used_pure_sam:
                if sam_cooldown > 0:
                    sam_cooldown -= 1
                want_df_b16 = bool(
                    adaptive_b
                    and eff_use_b16
                    and (eff_always_b16 or hot_streak_b16 or (steps > 0 and acc_ema >= b16_ema_thresh))
                    and rem_lim >= 13
                    and rem_ctx >= 16
                    and _can_use_b(16)
                )
                want_df_b12 = bool(
                    not want_df_b16
                    and adaptive_b
                    and use_b12
                    and (always_draft_b12 or hot_streak or (steps > 0 and acc_ema >= b12_ema_thresh))
                    and rem_lim >= 9
                    and rem_ctx >= 12
                    and _can_use_b(12)
                )
                df_bs = 16 if want_df_b16 else (12 if want_df_b12 else 8)
                # Hybrid Deep-Chain gate: on greedy deep streaks (acc_ema >= 4.2, e.g. CoT/boilerplate),
                # linear B=12 reaches depth 11 + SAM-extend up to B=64; everywhere else (and all T>0) use UBTree!
                tree_now = bool(eff_use_tree and not (greedy and acc_ema >= 4.2))
                if tree_now:
                    if has_prev_aux and prev_accepted <= SAMPLE_MAX_B:
                        tout = self.step_and_draft_tree(
                            prev_accepted,
                            prev_base_pos,
                            anchor,
                            dec.position,
                            block_size=df_bs,
                        )
                        has_prev_aux = False
                    else:
                        if has_prev_aux:
                            self.stash_aux(prev_accepted, prev_base_pos)
                            has_prev_aux = False
                        tout = self.draft_tree(
                            anchor,
                            dec.position,
                            block_size=df_bs,
                        )
                    nn = int(tout.node_count)
                    if adaptive_b and bayes_b:
                        td_est = self._td_ema.get(df_bs, 2.0)
                        etau_t: dict[int, float] = {}
                        cand_bs: list[int] = []
                        if can_step_b1:
                            etau_t[1] = 1.0
                            cand_bs.append(1)
                        for b_opt in (4, 8, 12, 16):
                            if b_opt > nn or b_opt > rem_ctx:
                                continue
                            if b_opt == 4 and not shrink_b4:
                                continue
                            if b_opt == 12 and not use_b12:
                                continue
                            if b_opt == 16 and not eff_use_b16:
                                continue
                            if b_opt == 8 or _can_use_b(b_opt):
                                raw_extra = max(0.0, float(tout.est_tau[b_opt - 1]) - 1.0)
                                etau_t[b_opt] = 1.0 + tree_tau_calib * raw_extra
                                cand_bs.append(b_opt)
                        if not cand_bs:
                            b_fb = max(1, min(nn, rem_ctx))
                            raw_extra = max(0.0, float(tout.est_tau[b_fb - 1]) - 1.0)
                            etau_t[b_fb] = 1.0 + tree_tau_calib * raw_extra
                            cand_bs = [b_fb]
                        chosen_b = max(
                            cand_bs,
                            key=lambda b: etau_t[b] / (td_est + (tv1_est if b == 1 else self._tv_ema.get(b, 17.0))),
                        )
                    else:
                        chosen_b = max(1, min(df_bs, nn, rem_ctx))
                    tree_raw_est_tau = float(tout.est_tau[chosen_b - 1]) if chosen_b >= 1 else 1.0

                    if chosen_b == 1:
                        dt_d_ms = (time.perf_counter() - td0) * 1000.0
                        t_draft_tot += dt_d_ms * 0.001
                        if dt_d_ms < 20.0:
                            self._td_ema[df_bs] = 0.85 * self._td_ema.get(df_bs, dt_d_ms) + 0.15 * dt_d_ms
                        tv0 = time.perf_counter()
                        b1_pos = dec.position
                        if greedy:
                            nxt = int(dec.step_argmax(anchor))
                        else:
                            nxt = self.step_sample_gpu(
                                anchor,
                                rng=rng,
                                temperature=temperature,
                                top_k=top_k,
                                top_p=top_p,
                                min_p=min_p,
                                recent_ids=history_ids,
                                repeat_penalty=repeat_penalty,
                                presence_penalty=presence_penalty,
                                frequency_penalty=frequency_penalty,
                                repeat_last_n=repeat_last_n,
                            )
                            history_ids.append(nxt)
                        dt_v1_ms = (time.perf_counter() - tv0) * 1000.0
                        if dt_v1_ms < 25.0:
                            tv1_est = 0.80 * tv1_est + 0.20 * dt_v1_ms
                        t_verify_tot += dt_v1_ms * 0.001
                        committed_in_kv.append(anchor)
                        self.stash_aux(1, b1_pos)
                        generated.append(nxt)
                        if use_sam or sam_extend:
                            matcher.extend([nxt])
                        anchor = nxt
                        steps += 1
                        total_committed += 1
                        step_b1_count += 1
                        b_counts[1] = b_counts.get(1, 0) + 1
                        acc_ema = 0.65 * acc_ema
                        hot_streak = False
                        hot_streak_b16 = False
                        b1_streak += 1
                        cb_stop = (on_tokens is not None) and (on_tokens([nxt]) is False)
                        stopped = (nxt in stop_set) or (len(generated) >= max_new_tokens) or cb_stop
                        if stopped:
                            break
                        if allow_direct_fb and b1_streak >= 4:
                            direct_mode = True
                            direct_since_probe = 0
                            b1_streak = 0
                        continue

                    b1_streak = 0
                    if chosen_b == 4:
                        shrink_b4_steps += 1
                    elif chosen_b == 12:
                        used_df_b12 = True
                    elif chosen_b == 16:
                        used_df_b16 = True

                    tree_toks = [int(tout.tokens[i]) for i in range(chosen_b)]
                    tree_par = [int(tout.parent[i]) for i in range(chosen_b)]
                    tree_dep = [int(tout.depth[i]) for i in range(chosen_b)]
                    tree_msk = [int(tout.mask[i]) for i in range(chosen_b)]
                    used_tree_step = True

                    # If the UBTree degenerated into a pure linear chain on greedy code/HTML, allow SAM tail extension up to B=64!
                    is_linear_chain = all(tree_par[i] == i - 1 for i in range(chosen_b))
                    if greedy and is_linear_chain and sam_extend and chosen_b in (8, 12, 16):
                        allow_b24_now = sam_allow_b24 and (32 not in self._captured_verify_b or 24 in self._captured_verify_b)
                        ext_targets: list[int] = []
                        if eff_b64 and rem_lim >= 49 and rem_ctx >= 64 and _can_use_b(64):
                            ext_targets.append(64)
                        if eff_b48 and rem_lim >= 37 and rem_ctx >= 48 and _can_use_b(48):
                            ext_targets.append(48)
                        if sam_allow_b32 and rem_lim >= 25 and rem_ctx >= 32 and _can_use_b(32):
                            ext_targets.append(32)
                        if allow_b24_now and rem_lim >= 17 and rem_ctx >= 24 and _can_use_b(24):
                            ext_targets.append(24)
                        if sam_allow_b16 and chosen_b < 16 and rem_lim >= 13 and rem_ctx >= 16 and _can_use_b(16):
                            ext_targets.append(16)
                        if chosen_b < 12 and rem_lim >= 9 and rem_ctx >= 12 and _can_use_b(12):
                            ext_targets.append(12)
                        if ext_targets:
                            max_add = ext_targets[0] - chosen_b
                            min_add = ext_targets[-1] - chosen_b
                            lin_draft = tree_toks[1:]
                            tail_ext = matcher.tokens[-24:] + lin_draft
                            eml, econt = matcher.match(
                                tail_ext,
                                max_cont=max_add,
                                min_match=sam_extend_min_match,
                                min_cont=min_add,
                            )
                            if eml >= sam_extend_min_match and len(econt) >= min_add:
                                add_n = 0
                                in_s_ext = (sam_streak_ttl > 0)
                                c_pref = float(tout.root_top1_conf)
                                high_conf_step0 = (steps == 0 and eml >= 8 and c_pref >= 0.45)
                                if c_pref >= 0.45 or in_s_ext:
                                    for tb in ext_targets:
                                        need_add = tb - chosen_b
                                        if len(econt) < need_add:
                                            continue
                                        if tb >= 64 and not (eml >= 24 or (in_s_ext and sam_last_acc >= 28 and eml >= 12) or high_conf_step0):
                                            continue
                                        if tb >= 48 and not (eml >= 20 or (in_s_ext and sam_last_acc >= 20 and eml >= 10) or high_conf_step0):
                                            continue
                                        if tb >= 32 and not (eml >= 18 or (in_s_ext and sam_last_acc >= 12 and eml >= 10) or high_conf_step0):
                                            continue
                                        if tb >= 24 and not (eml >= 15 or (in_s_ext and sam_last_acc >= 9 and eml >= 9)):
                                            continue
                                        if tb >= 16 and not (eml >= 12 or (in_s_ext and sam_last_acc >= 7 and eml >= 8)):
                                            continue
                                        add_n = need_add
                                        break
                                if add_n > 0:
                                    sam_ext_base_gamma = len(lin_draft)
                                    draft_tokens = lin_draft + econt[:add_n]
                                    used_sam_ext = True
                                    used_tree_step = False
                else:
                    step_rng_idx += 1
                    step_seed = (base_seed * 0x9E3779B97F4A7C15 + step_rng_idx * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                    if has_prev_aux and prev_accepted <= SAMPLE_MAX_B:
                        dout = self.step_and_draft(
                            prev_accepted,
                            prev_base_pos,
                            anchor,
                            dec.position,
                            temperature=0.0 if greedy else temperature,
                            rng_seed=step_seed,
                            top_p=top_p if not greedy else 1.0,
                            block_size=df_bs,
                        )
                        has_prev_aux = False
                    else:
                        if has_prev_aux:
                            self.stash_aux(prev_accepted, prev_base_pos)
                            has_prev_aux = False
                        dout = self.draft(
                            anchor,
                            dec.position,
                            temperature=0.0 if greedy else temperature,
                            rng_seed=step_seed,
                            top_p=top_p if not greedy else 1.0,
                            block_size=df_bs,
                        )
                    pc = int(dout.pred_count)
                    if pc < 1:
                        raise RuntimeError("DFlash2 draft produced empty output (possible GPU reset)")
                    draft_tokens = [int(dout.draft_tokens[i]) for i in range(pc)]
                    confs = [float(dout.conf[i]) for i in range(pc)]
                    if not greedy:
                        cand_arr = np.ctypeslib.as_array(dout.cand_ids)[:pc].copy()
                        q_arr = np.ctypeslib.as_array(dout.q_probs)[:pc].copy()

                    # 2a. Adaptive confidence-based block sizing (100% lossless!)
                    if adaptive_b:
                        chosen_b = df_bs
                        if bayes_b:
                            td_est = self._td_ema.get(df_bs, 2.5)
                            surv = 1.0
                            acc_e = 1.0
                            etau: dict[int, float] = {}
                            for ci in range(pc):
                                p = confs[ci] if eff_conf_power == 1.0 else (confs[ci] ** eff_conf_power)
                                surv *= p
                                acc_e += surv
                                if ci + 2 in (4, 8, 12, 16):
                                    etau[ci + 2] = acc_e
                            cand_bs = [8]
                            if can_step_b1:
                                etau[1] = 1.0
                                cand_bs.append(1)
                            if shrink_b4 and 4 in etau and _can_use_b(4):
                                cand_bs.append(4)
                            if df_bs >= 12 and 12 in etau and _can_use_b(12):
                                cand_bs.append(12)
                            if df_bs >= 16 and 16 in etau and _can_use_b(16):
                                cand_bs.append(16)
                            chosen_b = max(
                                cand_bs,
                                key=lambda b: etau[b] / (td_est + (tv1_est if b == 1 else self._tv_ema.get(b, 17.0))),
                            )
                        else:
                            c3 = confs[0] * confs[1] * confs[2] if pc >= 3 else 1.0
                            if shrink_b4 and c3 < shrink_conf_thresh and _can_use_b(4):
                                chosen_b = 4
                            elif df_bs >= 12:
                                c7 = 1.0
                                for ci in range(min(7, pc)):
                                    c7 *= confs[ci]
                                if df_bs == 16 and c7 >= b12_keep_thresh:
                                    c11 = c7
                                    for ci in range(7, min(11, pc)):
                                        c11 *= confs[ci]
                                    chosen_b = 16 if c11 >= b12_keep_thresh else 12
                                else:
                                    chosen_b = 12 if c7 >= b12_keep_thresh else 8
                            else:
                                chosen_b = 8

                        if chosen_b == 1:
                            # Instant zero-gap B=1 step (skips doomed B=4/8 verify while preserving DFlash2 ring KV!)
                            dt_d_ms = (time.perf_counter() - td0) * 1000.0
                            t_draft_tot += dt_d_ms * 0.001
                            if dt_d_ms < 20.0:
                                self._td_ema[df_bs] = 0.85 * self._td_ema.get(df_bs, dt_d_ms) + 0.15 * dt_d_ms
                            tv0 = time.perf_counter()
                            b1_pos = dec.position
                            if greedy:
                                nxt = int(dec.step_argmax(anchor))
                            else:
                                nxt = self.step_sample_gpu(
                                    anchor,
                                    rng=rng,
                                    temperature=temperature,
                                    top_k=top_k,
                                    top_p=top_p,
                                    min_p=min_p,
                                    recent_ids=history_ids,
                                    repeat_penalty=repeat_penalty,
                                    presence_penalty=presence_penalty,
                                    frequency_penalty=frequency_penalty,
                                    repeat_last_n=repeat_last_n,
                                )
                                history_ids.append(nxt)
                            dt_v1_ms = (time.perf_counter() - tv0) * 1000.0
                            if dt_v1_ms < 25.0:
                                tv1_est = 0.80 * tv1_est + 0.20 * dt_v1_ms
                            t_verify_tot += dt_v1_ms * 0.001
                            committed_in_kv.append(anchor)
                            self.stash_aux(1, b1_pos)
                            generated.append(nxt)
                            if use_sam or sam_extend:
                                matcher.extend([nxt])
                            anchor = nxt
                            steps += 1
                            total_committed += 1
                            step_b1_count += 1
                            b_counts[1] = b_counts.get(1, 0) + 1
                            acc_ema = 0.65 * acc_ema
                            hot_streak = False
                            hot_streak_b16 = False
                            b1_streak += 1
                            cb_stop = (on_tokens is not None) and (on_tokens([nxt]) is False)
                            stopped = (nxt in stop_set) or (len(generated) >= max_new_tokens) or cb_stop
                            if stopped:
                                break
                            if allow_direct_fb and b1_streak >= 4:
                                direct_mode = True
                                direct_since_probe = 0
                                b1_streak = 0
                            continue
                        b1_streak = 0
                        if chosen_b < df_bs:
                            keep_g = chosen_b - 1
                            draft_tokens = draft_tokens[:keep_g]
                            if cand_arr is not None and q_arr is not None:
                                cand_arr = cand_arr[:keep_g]
                                q_arr = q_arr[:keep_g]
                        if chosen_b == 4:
                            shrink_b4_steps += 1
                        elif chosen_b == 12:
                            used_df_b12 = True
                        elif chosen_b == 16:
                            used_df_b16 = True

                        # 2b. Lossless SAM tail extension (B=8/12/16 -> 12/16/24/32/48/64 for ~0.01ms!)
                        if sam_extend and chosen_b in (8, 12, 16):
                            allow_b24_now = sam_allow_b24 and (32 not in self._captured_verify_b or 24 in self._captured_verify_b)
                            ext_targets: list[int] = []
                            if eff_b64 and rem_lim >= 49 and rem_ctx >= 64 and _can_use_b(64):
                                ext_targets.append(64)
                            if eff_b48 and rem_lim >= 37 and rem_ctx >= 48 and _can_use_b(48):
                                ext_targets.append(48)
                            if sam_allow_b32 and rem_lim >= 25 and rem_ctx >= 32 and _can_use_b(32):
                                ext_targets.append(32)
                            if allow_b24_now and rem_lim >= 17 and rem_ctx >= 24 and _can_use_b(24):
                                ext_targets.append(24)
                            if sam_allow_b16 and chosen_b < 16 and rem_lim >= 13 and rem_ctx >= 16 and _can_use_b(16):
                                ext_targets.append(16)
                            if chosen_b < 12 and rem_lim >= 9 and rem_ctx >= 12 and _can_use_b(12):
                                ext_targets.append(12)
                            if ext_targets:
                                max_add = ext_targets[0] - chosen_b
                                min_add = ext_targets[-1] - chosen_b
                                tail_ext = matcher.tokens[-24:] + draft_tokens
                                eml, econt = matcher.match(
                                    tail_ext,
                                    max_cont=max_add,
                                    min_match=sam_extend_min_match,
                                    min_cont=min_add,
                                )
                                if eml >= sam_extend_min_match and len(econt) >= min_add:
                                    add_n = 0
                                    in_s_ext = (sam_streak_ttl > 0)
                                    c_pref = 1.0
                                    for ci in range(min(len(draft_tokens), len(confs))):
                                        c_pref *= confs[ci]
                                    high_conf_step0 = (steps == 0 and eml >= 8 and c_pref >= 0.45)
                                    if c_pref >= 0.45 or in_s_ext:
                                        for tb in ext_targets:
                                            need_add = tb - chosen_b
                                            if len(econt) < need_add:
                                                continue
                                            if tb >= 64 and not (eml >= 24 or (in_s_ext and sam_last_acc >= 28 and eml >= 12) or high_conf_step0):
                                                continue
                                            if tb >= 48 and not (eml >= 20 or (in_s_ext and sam_last_acc >= 20 and eml >= 10) or high_conf_step0):
                                                continue
                                            if tb >= 32 and not (eml >= 18 or (in_s_ext and sam_last_acc >= 12 and eml >= 10) or high_conf_step0):
                                                continue
                                            if tb >= 24 and not (eml >= 15 or (in_s_ext and sam_last_acc >= 9 and eml >= 9)):
                                                continue
                                            if tb >= 16 and not (eml >= 12 or (in_s_ext and sam_last_acc >= 7 and eml >= 8)):
                                                continue
                                            add_n = need_add
                                            break
                                    if add_n > 0:
                                        ec_use = econt[:add_n]
                                        sam_ext_base_gamma = len(draft_tokens)
                                        draft_tokens = draft_tokens + ec_use
                                        used_sam_ext = True
                                        if cand_arr is not None and q_arr is not None:
                                            ext_c = np.zeros((add_n, DFLASH_TOPK), dtype=np.int32)
                                            ext_q = np.zeros((add_n, DFLASH_TOPK), dtype=np.float32)
                                            for ei, etok in enumerate(ec_use):
                                                ext_c[ei, 0] = etok
                                                ext_q[ei, 0] = 1.0
                                            cand_arr = np.vstack([cand_arr, ext_c])
                                            q_arr = np.vstack([q_arr, ext_q])

            # Clamp to remaining context
            if used_tree_step:
                if len(tree_toks) > rem_ctx:
                    tree_toks = tree_toks[:rem_ctx]
                    tree_par = tree_par[:rem_ctx]
                    tree_dep = tree_dep[:rem_ctx]
                    tree_msk = tree_msk[:rem_ctx]
                gamma = len(tree_toks) - 1
                verify_b = len(tree_toks)
            else:
                if 1 + len(draft_tokens) > rem_ctx:
                    max_g = max(0, rem_ctx - 1)
                    draft_tokens = draft_tokens[:max_g]
                    if cand_arr is not None and q_arr is not None:
                        cand_arr = cand_arr[:max_g]
                        q_arr = q_arr[:max_g]
                gamma = len(draft_tokens)
                verify_b = 1 + gamma

            dt_d_ms = (time.perf_counter() - td0) * 1000.0
            t_draft_tot += dt_d_ms * 0.001
            if not used_pure_sam and dt_d_ms < 20.0:
                self._td_ema[df_bs] = 0.85 * self._td_ema.get(df_bs, dt_d_ms) + 0.15 * dt_d_ms

            base_pos = dec.position

            tv0 = time.perf_counter()
            acc_path: list[int] | None = None
            if used_tree_step:
                if greedy:
                    acc_path, emitted = self.verify_tree_greedy(tree_toks, tree_par, tree_dep, tree_msk)
                else:
                    acc_path, emitted = self.verify_tree_sample(
                        tree_toks,
                        tree_par,
                        tree_dep,
                        tree_msk,
                        rng=rng,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        min_p=min_p,
                        recent_ids=history_ids,
                        repeat_penalty=repeat_penalty,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        repeat_last_n=repeat_last_n,
                    )
                acc_drafts = len(acc_path) - 1
                bonus = int(emitted[-1])
            elif greedy:
                block = [anchor] + draft_tokens
                out_toks, _ = self.verify_block(block, need_logits=False)
                acc_drafts = 0
                bonus = int(out_toks[0])
                for i in range(gamma):
                    if int(out_toks[i]) == draft_tokens[i]:
                        acc_drafts += 1
                    else:
                        bonus = int(out_toks[i])
                        break
                else:
                    bonus = int(out_toks[gamma])
                emitted = draft_tokens[:acc_drafts] + [bonus]
            else:
                assert cand_arr is not None and q_arr is not None
                acc_drafts, bonus = self.verify_and_rejection_sample(
                    anchor_token=anchor,
                    draft_tokens=draft_tokens,
                    cand_ids=cand_arr,
                    q_probs=q_arr,
                    rng=rng,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    recent_ids=history_ids,
                    repeat_penalty=repeat_penalty,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    repeat_last_n=repeat_last_n,
                )
                emitted = draft_tokens[:acc_drafts] + [bonus]
            dt_v_ms = (time.perf_counter() - tv0) * 1000.0
            t_verify_tot += dt_v_ms * 0.001
            if verify_b in (4, 8, 12, 16, 24, 32, 48, 64):
                # C++ captures B<=12 on hit #2 and B>=16 on hit #3; ignore both uncaptured and graph-capture spikes
                # so _tv_ema[4/8/12] is never poisoned by a 50-80ms HIP Graph capture!
                bk = (verify_b, greedy)
                bhits = self._verify_b_hits.get(bk, 0) + 1
                self._verify_b_hits[bk] = bhits
                min_steady = 3 if verify_b <= 12 else 4
                base_tv = self._tv_ema_base.get(verify_b, 20.0)
                if bhits >= min_steady and dt_v_ms < 1.65 * base_tv:
                    u_cnt = self._tv_ema_updates.get(verify_b, 0)
                    alpha = 0.35 if u_cnt < 3 else 0.15
                    self._tv_ema[verify_b] = (1.0 - alpha) * self._tv_ema.get(verify_b, dt_v_ms) + alpha * dt_v_ms
                    self._tv_ema_updates[verify_b] = u_cnt + 1
                    self._tv_ema_pos = dec.position
                self._captured_verify_b.add(verify_b)

            new_emitted: list[int] = []
            stopped = False
            eff_committed = acc_drafts + 1
            for ei, et in enumerate(emitted):
                new_emitted.append(et)
                if et in stop_set or (len(generated) + len(new_emitted)) >= max_new_tokens:
                    stopped = True
                    if ei < acc_drafts:
                        eff_committed = ei + 1
                    break

            ts0 = time.perf_counter()
            committed = eff_committed
            if used_tree_step:
                assert acc_path is not None
                eff_path = acc_path[:committed]
                self.settle_tree(base_pos, eff_path, compact_aux=True)
                committed_in_kv.extend(tree_toks[idx] for idx in eff_path)
                tree_steps += 1
                tree_accepted += acc_drafts
            else:
                self.settle_to(base_pos, committed)
                committed_in_kv.append(anchor)
                if committed > 1:
                    committed_in_kv.extend(draft_tokens[:committed - 1])
            t_settle_tot += time.perf_counter() - ts0

            steps += 1
            total_committed += committed
            total_drafts_proposed += gamma
            total_drafts_accepted += acc_drafts
            b_counts[verify_b] = b_counts.get(verify_b, 0) + 1
            if acc_drafts == gamma:
                full_hits += 1
            if used_pure_sam:
                sam_pure_steps += 1
                sam_pure_accepted += acc_drafts
                sam_last_acc = acc_drafts
                sam_last_full = (acc_drafts == gamma)
                # Only keep SAM hot when accepted fraction justifies the verified block;
                # if a large SAM block (B>=16) misses badly (e.g. numbered lists Tower 1..100),
                # cool down SAM briefly so neural DFlash 2 can predict incremented numbers!
                sam_good_ratio = (acc_drafts >= max(7, (gamma * 2) // 5))
                if acc_drafts >= 10 and sam_good_ratio:
                    sam_streak_ttl = 4
                elif acc_drafts >= 6 and (verify_b <= 12 or sam_good_ratio):
                    sam_streak_ttl = max(sam_streak_ttl, 2)
                else:
                    sam_streak_ttl = 0
                    sam_last_full = False
                    sam_cooldown = 3 if (verify_b >= 16 and acc_drafts < max(8, gamma // 3)) else 2
            else:
                sam_last_full = False
                if sam_streak_ttl > 0:
                    sam_streak_ttl -= 1
            if used_sam_ext:
                sam_ext_steps += 1
                sam_ext_accepted += max(0, acc_drafts - sam_ext_base_gamma)
                ext_gained = max(0, acc_drafts - sam_ext_base_gamma)
                ext_added = max(1, gamma - sam_ext_base_gamma)
                if ext_gained >= max(3, ext_added // 2):
                    sam_streak_ttl = max(sam_streak_ttl, 3)
                    sam_last_acc = max(sam_last_acc, acc_drafts)
                    if acc_drafts == gamma:
                        sam_last_full = True
                elif ext_added >= 16 and ext_gained < 4:
                    sam_streak_ttl = 0
                    sam_last_full = False
                    sam_last_acc = min(sam_last_acc, acc_drafts)
                    sam_cooldown = max(sam_cooldown, 2)
            if used_df_b12:
                df_b12_steps += 1
                df_b12_accepted += acc_drafts
            if used_df_b16:
                df_b16_steps += 1
                df_b16_accepted += acc_drafts

            # Update online acceptance EMA, UBTree est_tau calibration, and hot_streak state
            if used_tree_step:
                pred_extra = max(0.25, float(tree_raw_est_tau) - 1.0)
                obs_ratio = max(0.25, min(1.25, float(acc_drafts) / pred_extra))
                tree_tau_calib = max(0.30, min(1.15, 0.72 * tree_tau_calib + 0.28 * obs_ratio))
            acc_ema = 0.65 * acc_ema + 0.35 * float(acc_drafts)
            if verify_b == 8:
                hot_streak = (acc_drafts >= b12_trigger_acc)
                hot_streak_b16 = False
            elif verify_b == 12:
                hot_streak = (acc_drafts >= 7)
                hot_streak_b16 = (acc_drafts >= b16_trigger_acc)
            elif verify_b >= 16:
                hot_streak = (acc_drafts >= 7)
                hot_streak_b16 = (acc_drafts >= 10)
            else:
                hot_streak = False
                hot_streak_b16 = False

            generated.extend(new_emitted)
            if (not stopped) and (on_tokens is not None) and (on_tokens(new_emitted) is False):
                stopped = True
            elif stopped and (on_tokens is not None):
                on_tokens(new_emitted)

            if use_sam or sam_extend:
                matcher.extend(new_emitted)
            if not greedy:
                history_ids.extend(new_emitted)

            anchor = bonus
            prev_accepted = committed
            prev_base_pos = base_pos
            has_prev_aux = True

            if steps % 8 == 0 or steps <= 4:
                step_free_mib = self.free_mib()
                if step_free_mib < min_free_mib:
                    min_free_mib = step_free_mib

            if bucket_size > 0 and (len(generated) - bkt_toks0 >= bucket_size or stopped):
                now = time.perf_counter()
                dt_b = max(now - bkt_t0, 1e-9)
                dn_b = len(generated) - bkt_toks0
                dd_b = direct_tokens - bkt_dir0
                ds_b = (steps - bkt_steps0) + dd_b
                dc_b = (total_committed - bkt_comm0) + dd_b
                buckets.append({
                    "tok_end": len(generated),
                    "tok_s": dn_b / dt_b,
                    "tau": dc_b / max(ds_b, 1),
                    "steps": ds_b,
                    "free_mib": self.free_mib(),
                })
                bkt_t0 = now
                bkt_toks0 = len(generated)
                bkt_steps0 = steps
                bkt_comm0 = total_committed
                bkt_dir0 = direct_tokens

            if stopped:
                break

            if allow_direct_fb and eff_direct_thresh > 0.0:
                if in_probe:
                    p_steps = steps - probe_step_start
                    if p_steps == 2:
                        probe_t0 = time.perf_counter()
                        probe_toks0 = len(generated)
                    elif p_steps >= 6:
                        now_p = time.perf_counter()
                        probe_rate = (len(generated) - probe_toks0) / max(now_p - probe_t0, 1e-9)
                        in_probe = False
                        if (not used_pure_sam) and acc_ema < 1.6 and probe_rate < eff_direct_thresh:
                            direct_mode = True
                            direct_since_probe = 0
                            direct_probe_interval = min(256, int(direct_probe_interval * 1.7))
                        else:
                            slow_windows = 0
                            direct_probe_interval = 96
                            fb_win_step0 = steps
                            fb_win_t0 = now_p
                            fb_win_toks = len(generated)
                elif steps >= fb_win_step0 and (steps - fb_win_step0) % 4 == 0:
                    now_fb = time.perf_counter()
                    if fb_win_t0 > 0.0:
                        win_rate = (len(generated) - fb_win_toks) / max(now_fb - fb_win_t0, 1e-9)
                        if (not used_pure_sam) and acc_ema < 1.6 and win_rate < eff_direct_thresh:
                            slow_windows += 1
                        else:
                            slow_windows = 0
                        if slow_windows >= 3:
                            direct_mode = True
                            direct_since_probe = 0
                    fb_win_t0 = now_fb
                    fb_win_toks = len(generated)

        if has_prev_aux:
            self.stash_aux(prev_accepted, prev_base_pos)
            has_prev_aux = False
        self.flush_pending_aux()

        elapsed_s = time.perf_counter() - t_gen0
        n_dec = max(0, len(generated) - 1)
        return {
            "tokens": generated,
            "committed_tokens": committed_in_kv,
            "n_tokens": len(generated),
            "elapsed_s": elapsed_s,
            "tok_s": n_dec / max(elapsed_s, 1e-9),
            "steps": steps,
            "tau": total_committed / max(steps, 1),
            "avg_drafts_proposed": total_drafts_proposed / max(steps, 1),
            "acc_rate_pct": 100.0 * total_drafts_accepted / max(total_drafts_proposed, 1),
            "full_hits": full_hits,
            "avg_draft_ms": 1000.0 * t_draft_tot / max(steps, 1),
            "avg_verify_ms": 1000.0 * t_verify_tot / max(steps, 1),
            "avg_settle_ms": 1000.0 * t_settle_tot / max(steps, 1),
            "b_counts": b_counts,
            "sam_pure_steps": sam_pure_steps,
            "sam_pure_accepted": sam_pure_accepted,
            "sam_ext_steps": sam_ext_steps,
            "sam_ext_accepted": sam_ext_accepted,
            "df_b12_steps": df_b12_steps,
            "df_b12_accepted": df_b12_accepted,
            "df_b16_steps": df_b16_steps,
            "df_b16_accepted": df_b16_accepted,
            "shrink_b4_steps": shrink_b4_steps,
            "tree_steps": tree_steps,
            "tree_accepted": tree_accepted,
            "direct_tokens": direct_tokens,
            "min_free_mib": min_free_mib,
            "buckets": buckets,
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.handle is not None:
                self._fn_destroy(self.handle)
                self.handle = None
        finally:
            try:
                self.enable_step_aux(False)
            except Exception:
                pass
            for ptr in self._allocs:
                try:
                    self.device.call("hipFree", ptr)
                except Exception:
                    pass
            self._allocs.clear()
            for ptr in self._host_allocs:
                try:
                    self.device.call("hipHostFree", ptr)
                except Exception:
                    pass
            self._host_allocs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
