"""Run Inkling 2 Mini text inference using the native HIP decoder."""

import argparse
import codecs
import ctypes as C
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(os.environ["INKLING_MODEL"]) if os.environ.get("INKLING_MODEL") else None
DEFAULT_REF = Path(os.environ["INKLING_REF_DIR"]) if os.environ.get("INKLING_REF_DIR") else (ROOT / "build" / "llama-ref")
GGUF_SOURCE = Path(os.environ["INKLING_GGUF_SOURCE"]) if os.environ.get("INKLING_GGUF_SOURCE") else None
HIP_BIN = Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\6.2").rstrip("\\/")) / "bin"
WIDTH, VOCAB, VISITS = 2304, 200058, 48
P, I = C.c_void_p, C.c_int32


def bind(module, name, args, result=I):
    fn = getattr(module, name)
    fn.argtypes, fn.restype = args, result
    return fn


def check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with HIP status {status}")


class Device:
    def __init__(self, hip_bin):
        self.path = os.add_dll_directory(str(Path(hip_bin).resolve()))
        self.stream = P()
        self.buffers = []
        self.host_buffers = []
        try:
            self.hip = C.CDLL(str(Path(hip_bin).resolve() / "amdhip64_6.dll"))
            for name, args in {
                "hipMalloc": [C.POINTER(P), C.c_size_t],
                "hipFree": [P],
                "hipHostMalloc": [C.POINTER(P), C.c_size_t, C.c_uint],
                "hipHostFree": [P],
                "hipMemcpy": [P, P, C.c_size_t, I],
                "hipMemcpyAsync": [P, P, C.c_size_t, I, P],
                "hipStreamCreate": [C.POINTER(P)],
                "hipStreamDestroy": [P],
                "hipStreamSynchronize": [P],
                "hipMemGetInfo": [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)],
            }.items():
                bind(self.hip, name, args)
            self.call("hipStreamCreate", C.byref(self.stream))
        except BaseException:
            self.path.close()
            raise

    def call(self, name, *args):
        check(getattr(self.hip, name)(*args), name)

    def allocate(self, size):
        ptr = P()
        self.call("hipMalloc", C.byref(ptr), size)
        self.buffers.append(ptr)
        return ptr

    def allocate_host(self, size):
        ptr = P()
        self.call("hipHostMalloc", C.byref(ptr), size, 0)
        self.host_buffers.append(ptr)
        return ptr

    def upload(self, data):
        data = np.ascontiguousarray(data)
        ptr = self.allocate(data.nbytes)
        self.call("hipMemcpy", ptr, data.ctypes.data, data.nbytes, 1)
        return ptr

    def read(self, ptr, shape):
        value = np.empty(shape, dtype=np.float32)
        self.call("hipStreamSynchronize", self.stream)
        self.call("hipMemcpy", value.ctypes.data, ptr, value.nbytes, 2)
        return value

    def free_bytes(self):
        free, total = C.c_size_t(), C.c_size_t()
        self.call("hipMemGetInfo", C.byref(free), C.byref(total))
        return free.value

    def close(self):
        if not self.stream:
            return
        # Try every release even when a prior kernel reported an asynchronous failure.
        failure = self.hip.hipStreamSynchronize(self.stream)
        for ptr in reversed(self.buffers):
            status = self.hip.hipFree(ptr)
            failure = failure or status
        for ptr in reversed(self.host_buffers):
            status = self.hip.hipHostFree(ptr)
            failure = failure or status
        status = self.hip.hipStreamDestroy(self.stream)
        self.stream = P()
        self.buffers.clear()
        self.host_buffers.clear()
        self.path.close()
        check(failure or status, "releasing Inkling GPU state")


class Reference:
    """llama.cpp vocabulary-only when depth is zero, Vulkan reference otherwise."""

    def __init__(self, model, runtime=DEFAULT_REF, depth=0, trace=False):
        lib = C.CDLL(str(ROOT / "build" / "inkling_reference.dll"))
        self.close_handle = bind(lib, "inkling_ref_close", [P], None)
        self.tokenize_handle = bind(lib, "inkling_ref_tokenize", [P, C.c_char_p, I, P, I])
        self.piece_handle = bind(lib, "inkling_ref_piece", [P, I, P, I])
        self.is_eog_handle = bind(lib, "inkling_ref_is_eog", [P, I])
        self.step_handle = bind(lib, "inkling_ref_step", [P, I, P], C.POINTER(C.c_float))
        open_handle = bind(lib, "inkling_ref_open", [C.c_wchar_p, C.c_char_p, I, I], P)
        self.handle = open_handle(str(Path(runtime).resolve()), str(Path(model).resolve()).encode("utf-8"), depth, trace)
        if not self.handle:
            raise RuntimeError("could not initialize the Inkling reference")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close_handle(self.handle)
        self.handle = None

    def tokenize(self, prompt):
        data = prompt.encode("utf-8")
        count = self.tokenize_handle(self.handle, data, len(data), None, 0)
        if count >= 0:
            return []
        ids = np.empty(-count, dtype=np.int32)
        actual = self.tokenize_handle(self.handle, data, len(data), ids.ctypes.data, len(ids))
        if actual != len(ids):
            raise RuntimeError("tokenizer returned an inconsistent length")
        return ids.tolist()

    def is_eog(self, token):
        return bool(self.is_eog_handle(self.handle, token))

    def piece(self, token):
        piece = C.create_string_buffer(256)
        size = self.piece_handle(self.handle, token, piece, len(piece))
        if size < 0:
            piece = C.create_string_buffer(-size)
            size = self.piece_handle(self.handle, token, piece, len(piece))
        if size < 0:
            raise RuntimeError("could not detokenize Inkling token")
        return piece.raw[:size]

    def reference_step(self, token, trace=False):
        layers = np.empty((VISITS, WIDTH), dtype=np.float32) if trace else None
        result = self.step_handle(self.handle, token, layers.ctypes.data if trace else None)
        if not result:
            raise RuntimeError("reference decode failed")
        return np.ctypeslib.as_array(result, shape=(VOCAB,)).copy(), layers


class LayerWeights(C.Structure):
    _fields_ = [(name, P) for name in (
        "q", "k", "v", "o", "gate", "rel", "sink", "k_dyn", "v_dyn",
        "q_clip", "rel_clip", "rel_bias", "attn_norm", "attn_read", "ffn_read", "ffn_norm",
        "k_conv", "v_conv", "attn_conv", "ffn_conv", "router", "router_bias", "gate_up", "down",
        "ctrl_gain", "ctrl_forget", "ctrl_norm",
    )] + [("expert_quant", I), ("windowed", I)]


class Weights(C.Structure):
    _fields_ = [(name, P) for name in (
        "embedding", "head", "embedding_norm", "head_norm", "head_read", "ctrl_query", "ctrl_down",
    )] + [("layers", LayerWeights * 24), ("repacked_dense", I), ("f16_controls", I), ("f16_router", I), ("repacked_head", I)]


def upload_model(device, path, gguf_source, context, repack_q8=None, repack_experts=None):
    if gguf_source is not None and Path(gguf_source).is_dir():
        sys.path.insert(0, str(gguf_source))
    from gguf import GGUFReader

    reader = GGUFReader(path, mode="r")
    fields = reader.fields
    if fields["general.architecture"].contents() != "inkling2_loop":
        raise ValueError("expected an Inkling 2 Mini inkling2_loop GGUF")
    assumptions = {
        "block_count": 24, "embedding_length": WIDTH, "loop.start": 6, "loop.end": 18,
        "loop.count": 3, "loop.gate_rank": 64, "loop.varying": False,
        "attn_res.block_size": 6, "attention.sliding_window": 1024, "shortconv.l_cache": 4,
        "attention.relative_length": 16, "attention.relative_extent": 1024,
        "attention.head_count": [24] * 24, "attention.head_count_kv": [8] * 24,
        "attention.key_length": 128, "attention.value_length": 128,
        "attention.key_length_swa": 128, "attention.value_length_swa": 128,
        "attention.log_scale_floor": 8192, "attention.log_scale_alpha": 0.1,
        "attention.qk_clip": 22.627416610717773, "attention.relative_clip": 8.0,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "vocab_size": 201024, "vocab_size_unpadded": VOCAB,
        "expert_count": 128, "expert_used_count": 8, "expert_feed_forward_length": 1152,
        "activation.situ_beta": 4.0, "activation.situ_linear_beta": 25.0,
        "expert_weights_scale": 8.0, "final_logit_softcapping": 30.0,
    }
    for key, expected in assumptions.items():
        field = fields.get(f"inkling2_loop.{key}")
        value = field.contents() if field else None
        equal = np.isclose(value, expected, rtol=1e-6, atol=0.0) if isinstance(expected, float) and value is not None else value == expected
        if not equal:
            raise ValueError(f"unsupported Inkling 2 Mini metadata {key}={value!r}")
    pattern = fields["inkling2_loop.attention.sliding_window_pattern"].contents()
    if pattern != [True, True, True, True, True, False] * 4:
        raise ValueError("unsupported Inkling attention window pattern")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    sink_pad = 24 * (32 - 24) * (WIDTH // 32) * 34
    resident = sum(t.n_bytes for t in tensors.values()) + sink_pad
    cache = (40 * min(context, 1024) + 8 * context) * 1024 * 4
    scratch = ((context + 63) // 64) * 24 * 4 * 130 * 4 + 480 * 1024 * 1024
    max_staging = 24 * 1024 * 1024
    free = device.free_bytes()
    if resident + cache + scratch + max_staging > free:
        raise MemoryError(f"GPU needs about {(resident + cache + scratch) / 2**30:.2f} GiB for this context, "
                          f"with {free / 2**30:.2f} GiB free")

    def tensor(name, shape, kind=0):
        t = tensors.get(name)
        if t is None or tuple(t.shape) != shape or int(t.tensor_type) != kind:
            raise ValueError(f"invalid tensor layout or type for {name}")
        return t.data

    prepared = Weights()
    prepared.repacked_dense = 1 if repack_q8 else 0
    prepared.f16_controls = 1
    prepared.f16_router = 1
    prepared.repacked_head = 1 if repack_q8 else 0
    staging = P()
    if repack_q8:
        device.call("hipMalloc", C.byref(staging), max_staging)
    try:
        def upload_q8_tiled(data, rows, cols):
            if not repack_q8:
                return device.upload(data)
            arr = np.ascontiguousarray(data)
            if arr.nbytes > max_staging:
                raise ValueError("dense projection exceeds staging buffer")
            m_tiles = (rows + 15) // 16
            dst = device.allocate(m_tiles * (cols // 32) * 544)
            device.call("hipMemcpy", staging, arr.ctypes.data, arr.nbytes, 1)
            check(repack_q8(staging, dst, rows, cols, device.stream), "repacking Q8 projection")
            device.call("hipStreamSynchronize", device.stream)
            return dst

        def upload_q8_head(data, rows, cols):
            if not repack_q8:
                return device.upload(data)
            one_row = (cols // 32) * 34
            tile_row = (cols // 32) * 544
            m_tiles = (rows + 15) // 16
            dst = device.allocate(m_tiles * tile_row)
            chunk_rows = ((max_staging // one_row) // 16) * 16
            if chunk_rows < 16:
                raise ValueError("head staging chunk too small")
            for r0 in range(0, rows, chunk_rows):
                n_rows = min(chunk_rows, rows - r0)
                block_arr = np.ascontiguousarray(data[r0:r0 + n_rows])
                dst_ptr = P(dst.value + (r0 // 16) * tile_row)
                device.call("hipMemcpy", staging, block_arr.ctypes.data, block_arr.nbytes, 1)
                check(repack_q8(staging, dst_ptr, n_rows, cols, device.stream), "repacking Q8 head")
                device.call("hipStreamSynchronize", device.stream)
            return dst

        def upload_experts_tiled(quant, data, experts, rows, cols):
            if not repack_experts:
                return device.upload(data)
            arr = np.ascontiguousarray(data)
            m_tiles = (rows + 15) // 16
            raw_bytes = 34 if quant == 8 else 18
            tile_bytes = 544 if quant == 8 else 288
            one_exp_src = rows * (cols // 32) * raw_bytes
            one_exp_dst = m_tiles * (cols // 32) * tile_bytes
            chunk = max(1, min(experts, max_staging // one_exp_src))
            dst = device.allocate(experts * one_exp_dst)
            for e0 in range(0, experts, chunk):
                n_exp = min(chunk, experts - e0)
                src_off = e0 * one_exp_src
                dst_ptr = P(dst.value + e0 * one_exp_dst)
                device.call("hipMemcpy", staging, arr.ctypes.data + src_off, n_exp * one_exp_src, 1)
                check(repack_experts(quant, staging, dst_ptr, n_exp, rows, cols, device.stream), "repacking experts")
                device.call("hipStreamSynchronize", device.stream)
            return dst

        ctrl_query, ctrl_down = [], []
        for index, layer in enumerate(prepared.layers):
            local = pattern[index]
            layer.windowed = local
            prefix = f"blk.{index}."

            def place(value, name, shape, kind=0):
                setattr(layer, value, device.upload(tensor(prefix + name, shape, kind)))

            for dest, name, shape in (
                ("q", "attn_q", (WIDTH, 3072)), ("k", "attn_k", (WIDTH, 1024)),
                ("v", "attn_v", (WIDTH, 1024)), ("o", "attn_output", (3072, WIDTH)),
                ("gate", "attn_gate", (WIDTH, 3072)), ("rel", "attn_rel", (WIDTH, 384)),
                ("sink", "attn_sink_proj", (WIDTH, 24)),
            ):
                setattr(layer, dest, upload_q8_tiled(tensor(prefix + name + ".weight", shape, 8), shape[1], shape[0]))
            for dest, name, shape in (
                ("q_clip", "attn_q_clip", (128, 24)), ("rel_clip", "attn_rel_clip", (16, 24)),
                ("rel_bias", "attn_rel_bias", (16, 1024)),
                ("ffn_read", "ffn_res_query", (WIDTH,)), ("ffn_norm", "ffn_norm", (WIDTH,)),
                ("k_conv", "attn_k_conv", (4, 1024)), ("v_conv", "attn_v_conv", (4, 1024)),
                ("attn_conv", "attn_post_conv", (4, WIDTH)), ("ffn_conv", "ffn_post_conv", (4, WIDTH)),
            ):
                place(dest, name + ".weight", shape)
            layer.router = device.upload(np.ascontiguousarray(
                tensor(prefix + "ffn_gate_inp.weight", (WIDTH, 128)), dtype=np.float16))
            place("router_bias", "exp_probs_b.bias", (128,))
            if index:
                place("attn_read", "attn_res_query.weight", (WIDTH,) if local else (WIDTH, 3))
            if local:
                norms = [tensor(prefix + "attn_norm.weight", (WIDTH,))] * 3
            else:
                norms = [tensor(prefix + f"attn_{label}_inp_norm.weight", (WIDTH,)) for label in ("q", "k", "v")]
                layer.k_dyn = upload_q8_tiled(tensor(prefix + "attn_k_conv_proj.weight", (WIDTH, 32), 8), 32, WIDTH)
                layer.v_dyn = upload_q8_tiled(tensor(prefix + "attn_v_conv_proj.weight", (WIDTH, 32), 8), 32, WIDTH)
            layer.attn_norm = device.upload(np.stack(norms))
            quant = int(tensors[prefix + "ffn_gate_up_exps.weight"].tensor_type)
            if quant not in (8, 20):
                raise ValueError(f"unsupported Inkling expert format {quant}")
            layer.expert_quant = quant + 100 if repack_experts else quant
            layer.gate_up = upload_experts_tiled(
                quant, tensor(prefix + "ffn_gate_up_exps.weight", (WIDTH, 2304, 128), quant), 128, 2304, WIDTH)
            layer.down = upload_experts_tiled(
                quant, tensor(prefix + "ffn_down_exps.weight", (1152, WIDTH, 128), quant), 128, WIDTH, 1152)
            if 6 <= index < 18:
                names = ("q", "k", "v", "ffn")
                ctrl_query.append(tensor(prefix + "loop_msg_query.weight", (WIDTH, 4)))
                ctrl_down.append(np.stack([tensor(prefix + f"loop_{name}_ctrl_down.weight", (2 * WIDTH, 64))
                                           for name in names]).astype(np.float16))
                layer.ctrl_gain = device.upload(np.stack([
                    tensor(prefix + f"loop_{name}_ctrl_gain.weight", (64, WIDTH)) for name in names]).astype(np.float16))
                layer.ctrl_forget = device.upload(np.stack([
                    tensor(prefix + f"loop_{name}_ctrl_forget.weight", (64, WIDTH)) for name in names]).astype(np.float16))
                layer.ctrl_norm = device.upload(np.stack(norms + [tensor(prefix + "ffn_norm.weight", (WIDTH,))]))
        prepared.ctrl_query = device.upload(np.stack(ctrl_query))
        prepared.ctrl_down = device.upload(np.ascontiguousarray(np.stack(ctrl_down), dtype=np.float16))
        prepared.head = upload_q8_head(tensor("output.weight", (WIDTH, 201024), 8)[:VOCAB], VOCAB, WIDTH)
    finally:
        if staging:
            device.call("hipFree", staging)
            staging = P()
    for dest, key, shape, kind in (
        ("embedding", "token_embd.weight", (WIDTH, 201024), 8),
        ("embedding_norm", "token_embd_norm.weight", (WIDTH,), 0),
        ("head_norm", "output_norm.weight", (WIDTH,), 0),
        ("head_read", "output_res_query.weight", (WIDTH,), 0),
    ):
        setattr(prepared, dest, device.upload(tensor(key, shape, kind)))
    return prepared


class Decoder:
    def __init__(self, model, context, hip_bin=HIP_BIN, gguf_source=GGUF_SOURCE):
        if not 1 <= context <= 1048576:
            raise ValueError("context must be between 1 and 1048576")
        self.device = Device(hip_bin)
        self.handle = P()
        self.trace_buffer = None
        self.prefill_logits = None
        self.prefill_logits_cap = 0
        try:
            lib = C.CDLL(str(ROOT / "build" / "inkling_decode.dll"))
            start = bind(lib, "inkling_session_create", [C.POINTER(Weights), I, P, C.POINTER(P)])
            repack_q8 = bind(lib, "inkling_repack_q8", [P, P, I, I, P])
            repack_experts = bind(lib, "inkling_repack_experts", [I, P, P, I, I, I, P])
            self.reset_handle = bind(lib, "inkling_session_reset", [P])
            self.destroy_handle = bind(lib, "inkling_session_destroy", [P])
            self.step_handle = bind(lib, "inkling_session_step", [P, I, P, P])
            self.step_argmax_handle = bind(lib, "inkling_session_step_argmax", [P, I, P, P])
            self.prefill_handle = bind(lib, "inkling_session_prefill", [P, C.POINTER(I), I, P, I, P])
            self.graph_handle = bind(lib, "inkling_session_enable_graph", [P, I])
            self.matrix_handle = bind(lib, "inkling_session_enable_prefill_matrix", [P, I])
            self.begin_handle = bind(lib, "inkling_session_begin_draft", [P])
            self.settle_handle = bind(lib, "inkling_session_settle_draft", [P, I])
            weights = upload_model(self.device, model, gguf_source, context, repack_q8, repack_experts)
            self.logits = self.device.allocate(VOCAB * 4)
            self.argmax_dev = self.device.allocate(4)
            self.argmax_host = np.empty(1, dtype=np.int32)
            self.argmax_pinned = self.device.allocate_host(4)
            self.argmax_pinned_i32 = C.cast(self.argmax_pinned, C.POINTER(I))
            check(start(C.byref(weights), context, self.device.stream, C.byref(self.handle)), "allocating Inkling session")
            self.context, self.position, self.draft_start, self.prefill_matrix = context, 0, None, True
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        try:
            if self.handle:
                status = self.destroy_handle(self.handle)
                self.handle = P()
                check(status, "closing Inkling session")
        finally:
            self.device.close()

    def reset(self):
        check(self.reset_handle(self.handle), "resetting Inkling session")
        self.position = 0
        self.draft_start = None

    def use_graph(self, enabled):
        check(self.graph_handle(self.handle, bool(enabled)), "selecting Inkling HIP graph execution")

    def use_prefill_matrix(self, enabled):
        check(self.matrix_handle(self.handle, bool(enabled)), "selecting Inkling prefill matrix execution")
        self.prefill_matrix = bool(enabled)

    def begin_draft(self):
        check(self.begin_handle(self.handle), "starting Inkling draft")
        self.draft_start = self.position

    def settle_draft(self, accepted):
        check(self.settle_handle(self.handle, accepted), "settling Inkling draft")
        self.position = self.draft_start + accepted
        self.draft_start = None

    def prefill_block(self, tokens, logits=True, all_logits=False):
        count = len(tokens)
        if not 1 <= count <= 2048 or any(not 0 <= token < VOCAB for token in tokens):
            raise ValueError("prefill block must contain one to 2048 valid tokens")
        if self.position + count > self.context:
            raise ValueError("Inkling context exhausted")
        if self.draft_start is not None:
            raise ValueError("commit or reject the draft before prefilling")
        packet = (I * count)(*tokens)
        output = self.logits if logits else None
        if not all_logits and self.prefill_logits is not None:
            self.device.call("hipFree", self.prefill_logits)
            self.device.buffers.remove(self.prefill_logits)
            self.prefill_logits = None
            self.prefill_logits_cap = 0
        if logits and all_logits:
            if self.prefill_logits is None or count > self.prefill_logits_cap:
                if self.prefill_logits is not None:
                    self.device.call("hipFree", self.prefill_logits)
                    self.device.buffers.remove(self.prefill_logits)
                    self.prefill_logits = None
                    self.prefill_logits_cap = 0
                self.prefill_logits = self.device.allocate(count * VOCAB * 4)
                self.prefill_logits_cap = count
            output = self.prefill_logits
        check(self.prefill_handle(self.handle, packet, count, output, all_logits, None), "prefilling Inkling")
        self.position += count
        if output:
            return self.device.read(output, (count, VOCAB) if all_logits else (VOCAB,))
        self.device.call("hipStreamSynchronize", self.device.stream)
        return None

    def prefill(self, tokens, batch=1024):
        if not tokens or not 1 <= batch <= 2048 or len(tokens) > self.context - self.position:
            raise ValueError("expected a nonempty prompt inside the context and a batch size of one to 2048")
        if any(not 0 <= token < VOCAB for token in tokens):
            raise ValueError("prompt contains a token outside the vocabulary")
        if not self.prefill_matrix and batch > 32:
            batch = 32
        for start in range(0, len(tokens), batch):
            chunk = tokens[start:start + batch]
            result = self.prefill_block(chunk, logits=start + len(chunk) == len(tokens))
        return result

    def step(self, token, logits=True, trace=False):
        if not 0 <= token < VOCAB:
            raise ValueError(f"token {token} is outside the vocabulary")
        if self.position >= self.context:
            raise ValueError("Inkling context exhausted")
        if trace and self.trace_buffer is None:
            self.trace_buffer = self.device.allocate(VISITS * WIDTH * 4)
        check(self.step_handle(self.handle, token, self.logits if logits else None,
                               self.trace_buffer if trace else None), "decoding Inkling token")
        self.position += 1
        if not logits and not trace:
            self.device.call("hipStreamSynchronize", self.device.stream)
        values = self.device.read(self.logits, (VOCAB,)) if logits else None
        layers = self.device.read(self.trace_buffer, (VISITS, WIDTH)) if trace else None
        return values, layers

    def step_argmax(self, token, logits=False):
        if not 0 <= token < VOCAB:
            raise ValueError(f"token {token} is outside the vocabulary")
        if self.position >= self.context:
            raise ValueError("Inkling context exhausted")
        out_logits = self.logits if logits else None
        check(self.step_argmax_handle(self.handle, token, self.argmax_dev, out_logits), "decoding Inkling argmax")
        self.position += 1
        self.device.call("hipMemcpyAsync", self.argmax_pinned, self.argmax_dev, 4, 2, self.device.stream)
        self.device.call("hipStreamSynchronize", self.device.stream)
        chosen = int(self.argmax_pinned_i32[0])
        if chosen < 0:
            raise FloatingPointError("nonfinite output from Inkling")
        if logits:
            values = np.empty((VOCAB,), dtype=np.float32)
            self.device.call("hipMemcpy", values.ctypes.data, self.logits, values.nbytes, 2)
            return chosen, values
        return chosen


def tokenize_or_fallback(model, prompt, fallback_ids, runtime=DEFAULT_REF):
    """Tokenize via llama.cpp reference DLL if present, else use deterministic token IDs."""
    ref_dll = ROOT / "build" / "inkling_reference.dll"
    if ref_dll.exists() and Path(runtime).exists():
        with Reference(model, runtime) as tokenizer:
            ids = tokenizer.tokenize(prompt)
            if ids:
                return ids
    print(f"note: optional {ref_dll.name} not present; using deterministic token IDs.",
          file=sys.stderr, flush=True)
    return list(fallback_ids)


def _run_generation(decoder, ids, prefill_batch, generate, full_logits, tokenizer=None):
    prefill_start = perf_counter()
    logits = decoder.prefill(ids, prefill_batch)
    prefill = perf_counter() - prefill_start
    writer = codecs.getincrementaldecoder("utf-8")(errors="replace") if tokenizer is not None else None
    began = perf_counter()
    count = 0
    if not np.isfinite(logits).all():
        raise FloatingPointError("nonfinite output from Inkling")
    chosen = int(np.argmax(logits))
    emitted_ids = []
    for index in range(generate):
        if tokenizer is not None and tokenizer.is_eog(chosen):
            break
        if tokenizer is not None:
            print(writer.decode(tokenizer.piece(chosen)), end="", flush=True)
        else:
            emitted_ids.append(chosen)
        count += 1
        if index + 1 < generate:
            if full_logits:
                logits, _ = decoder.step(chosen)
                if not np.isfinite(logits).all():
                    raise FloatingPointError("nonfinite output from Inkling")
                chosen = int(np.argmax(logits))
            else:
                chosen = decoder.step_argmax(chosen)
    if writer is not None:
        print(writer.decode(b"", final=True))
    else:
        print("generated_token_ids:", ",".join(str(tok) for tok in emitted_ids))
    duration = perf_counter() - began
    print(f"Prefill {len(ids)} tokens in {prefill:.3f} s. Generated {count} tokens in {duration:.3f} s.",
          file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path)
    source.add_argument("--tokens", help="comma-separated input token IDs (runs without llama.cpp tokenizer)")
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--prefill-batch", type=int, choices=range(1, 2049), default=1024)
    parser.add_argument("--hip-graph", action=argparse.BooleanOptionalAction, default=True,
                        help="replay captured HIP graphs")
    parser.add_argument("--prefill-matrix", action=argparse.BooleanOptionalAction, default=True,
                        help="use WMMA for batches above four")
    parser.add_argument("--full-logits", action="store_true",
                        help="read full 200k logits to CPU every decode step instead of on-GPU argmax")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_REF)
    parser.add_argument("--hip-bin", type=Path, default=HIP_BIN)
    parser.add_argument("--gguf-source", type=Path, default=GGUF_SOURCE)
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if args.generate < 1:
        parser.error("--generate must be positive")
    if args.tokens is not None:
        try:
            ids = [int(tok.strip()) for tok in args.tokens.split(",") if tok.strip()]
        except ValueError as exc:
            parser.error(f"invalid --tokens list: {exc}")
        if not ids:
            parser.error("--tokens produced no token IDs")
        if any(not 0 <= tok < VOCAB for tok in ids):
            parser.error(f"--tokens IDs must be in 0..{VOCAB - 1}")
        if len(ids) + args.generate - 1 > args.context:
            parser.error("the prompt and generation exceed the context")
        with Decoder(args.model, args.context, args.hip_bin, args.gguf_source) as decoder:
            decoder.use_graph(args.hip_graph)
            decoder.use_prefill_matrix(args.prefill_matrix)
            _run_generation(decoder, ids, args.prefill_batch, args.generate, args.full_logits, tokenizer=None)
        return

    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    with Reference(args.model, args.runtime) as tokenizer:
        ids = tokenizer.tokenize(prompt)
        if not ids:
            parser.error("the prompt produced no tokens")
        if len(ids) + args.generate - 1 > args.context:
            parser.error("the prompt and generation exceed the context")
        with Decoder(args.model, args.context, args.hip_bin, args.gguf_source) as decoder:
            decoder.use_graph(args.hip_graph)
            decoder.use_prefill_matrix(args.prefill_matrix)
            _run_generation(decoder, ids, args.prefill_batch, args.generate, args.full_logits, tokenizer=tokenizer)


if __name__ == "__main__":
    main()

