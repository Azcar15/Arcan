"""Run Inkling 2 Mini text inference using the native HIP decoder."""

import argparse
import codecs
import ctypes as C
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter, sleep

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(os.environ["INKLING_MODEL"]) if os.environ.get("INKLING_MODEL") else None
DEFAULT_PHOTON = Path(os.environ["INKLING_PHOTON"]) if os.environ.get("INKLING_PHOTON") else None
DEFAULT_PHOTON_KEEP_EXACT = os.environ.get("INKLING_PHOTON_KEEP_EXACT", "")
DEFAULT_REF = Path(os.environ["INKLING_REF_DIR"]) if os.environ.get("INKLING_REF_DIR") else (ROOT / "build" / "llama-ref")
GGUF_SOURCE = Path(os.environ["INKLING_GGUF_SOURCE"]) if os.environ.get("INKLING_GGUF_SOURCE") else None
HIP_BIN = Path(os.environ.get("HIP_PATH", r"C:\Program Files\AMD\ROCm\6.2").rstrip("\\/")) / "bin"
WIDTH, VOCAB, VISITS = 2304, 200058, 48
P, I = C.c_void_p, C.c_int32
KV_TYPE_MAP = {"q8": ("q8", 0), "q8_0": ("q8", 0), "8": ("q8", 0), "q4": ("q4", 1), "q4_0": ("q4", 1), "4": ("q4", 1)}


def parse_kv_type(kv_type=None):
    raw = (kv_type if kv_type is not None else os.environ.get("INKLING_KV_TYPE", "q8")).strip().lower()
    if raw not in KV_TYPE_MAP:
        raise ValueError(f"unsupported kv_type {kv_type!r} (expected 'q8' or 'q4')")
    return KV_TYPE_MAP[raw]


def parse_photon_keep_exact(spec=None):
    if spec is None:
        spec = DEFAULT_PHOTON_KEEP_EXACT
    if isinstance(spec, (set, frozenset, list, tuple)):
        vals = [int(x) for x in spec]
    else:
        raw = str(spec).strip().lower()
        if not raw or raw == "none":
            return frozenset()
        vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    valid = {5, 11, 17, 23}
    bad = [v for v in vals if v not in valid]
    if bad:
        raise ValueError(f"unsupported photon_keep_exact layer(s) {bad} (expected subset of {sorted(valid)})")
    return frozenset(vals)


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
                "hipHostGetDevicePointer": [C.POINTER(P), P, C.c_uint],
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

    def allocate_host_mapped(self, size):
        hptr = P()
        self.call("hipHostMalloc", C.byref(hptr), size, 0x02)
        self.host_buffers.append(hptr)
        dptr = P()
        self.call("hipHostGetDevicePointer", C.byref(dptr), hptr, 0)
        return hptr, dptr

    def upload_host_mapped(self, data):
        data = np.ascontiguousarray(data)
        hptr, dptr = self.allocate_host_mapped(data.nbytes)
        C.memmove(hptr.value, data.ctypes.data, data.nbytes)
        return dptr

    def read(self, ptr, shape):
        value = np.empty(shape, dtype=np.float32)
        self.call("hipStreamSynchronize", self.stream)
        self.call("hipMemcpy", value.ctypes.data, ptr, value.nbytes, 2)
        return value

    def free_bytes(self):
        free, total = C.c_size_t(), C.c_size_t()
        self.call("hipMemGetInfo", C.byref(free), C.byref(total))
        return free.value

    def refresh_stream(self):
        if self.stream:
            self.call("hipStreamSynchronize", self.stream)
            self.call("hipStreamDestroy", self.stream)
            self.stream = P()
        self.call("hipStreamCreate", C.byref(self.stream))
        return self.stream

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
        "gate_up_scale", "down_scale",
        "ctrl_gain", "ctrl_forget", "ctrl_norm",
    )] + [("expert_quant", I), ("windowed", I)] + [(name, P) for name in (
        "photon_k_norm", "photon_k_bias", "photon_k_proj",
        "photon_v_norm", "photon_v_bias", "photon_v_proj",
        "photon_coarse_bias",
    )] + [("photon_chunk_size", I), ("photon_diag", I)]


class Weights(C.Structure):
    _fields_ = [(name, P) for name in (
        "embedding", "head", "embedding_norm", "head_norm", "head_read", "ctrl_query", "ctrl_down",
    )] + [("layers", LayerWeights * 24), ("repacked_dense", I), ("f16_controls", I), ("f16_router", I), ("repacked_head", I)]


class KvStats(C.Structure):
    _fields_ = [
        ("kv_type", I),
        ("page_tokens", I),
        ("allocated_pages", I),
        ("max_pages", I),
        ("page_bytes", C.c_uint64),
        ("total_bytes", C.c_uint64),
    ]


class WeightArena:
    """Exact-fit chunked VRAM slab sub-allocator eliminating per-tensor hipMalloc fragmentation."""

    def __init__(self, device, max_slab=256 * 1024 * 1024, direct_threshold=64 * 1024 * 1024, align=256):
        self.device = device
        self.max_slab = max_slab
        self.direct_threshold = direct_threshold
        self.align = align
        self.slabs = []
        self._cur = []
        self._cur_off = 0
        self.paired_slabs = []
        self.direct_items = []
        self.packed_tensors = 0

    def schedule(self, nbytes, target, field, uploader):
        if nbytes >= self.direct_threshold:
            self.direct_items.append((nbytes, target, field, uploader))
            return
        aligned = (nbytes + self.align - 1) & ~(self.align - 1)
        if aligned > self.max_slab:
            self.direct_items.append((nbytes, target, field, uploader))
            return
        if self._cur and self._cur_off + aligned > self.max_slab:
            self.slabs.append((self._cur_off, self._cur))
            self._cur = []
            self._cur_off = 0
        self._cur.append((self._cur_off, target, field, uploader))
        self._cur_off += aligned
        self.packed_tensors += 1

    def schedule_slab_group(self, items):
        entries = []
        off = 0
        for nbytes, target, field, uploader in items:
            aligned = (nbytes + self.align - 1) & ~(self.align - 1)
            entries.append((off, target, field, uploader))
            off += aligned
        self.paired_slabs.append((off, entries))

    def commit(self):
        if self._cur:
            self.slabs.append((self._cur_off, self._cur))
            self._cur = []
            self._cur_off = 0
        for slab_bytes, entries in self.slabs:
            base = self.device.allocate(slab_bytes)
            for off, target, field, uploader in entries:
                ptr = P(base.value + off)
                setattr(target, field, ptr)
                uploader(ptr)
        for slab_bytes, entries in self.paired_slabs:
            base = self.device.allocate(slab_bytes)
            for off, target, field, uploader in entries:
                ptr = P(base.value + off)
                setattr(target, field, ptr)
                uploader(ptr)
        for nbytes, target, field, uploader in self.direct_items:
            ptr = self.device.allocate(nbytes)
            setattr(target, field, ptr)
            uploader(ptr)


def load_photon_safetensors(path):
    """Pure-Python (struct+json+numpy) loader for PHOTON Design B .safetensors weights."""
    path = Path(path)
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        raw_bytes = f.read()
    meta = header.get("__metadata__", {})
    chunk_size = int(meta.get("chunk_size", 4))
    if chunk_size not in (4, 8):
        raise ValueError(f"unsupported PHOTON chunk_size={chunk_size} (expected 4 or 8)")
    lora_rank = int(meta.get("lora_rank", 0))
    lora_alpha = float(meta.get("lora_alpha", 0.0))
    scaling = (lora_alpha / float(lora_rank)) if lora_rank > 0 else 0.0
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        buf = memoryview(raw_bytes)[start:end]
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).reshape(shape).copy()
        elif dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            arr = (u16.astype(np.uint32) << 16).view(np.float32).copy()
        else:
            raise ValueError(f"unsupported PHOTON safetensors dtype {dtype!r} for {name}")
        tensors[name] = arr
    present_layers = set()
    for ip in (5, 11, 17, 23):
        pfx = f"blk.{ip}.photon."
        req_names = ("k_norm", "k_proj_w", "k_proj_b", "v_norm", "v_proj_w", "v_proj_b", "coarse_bias")
        found = [req for req in req_names if pfx + req in tensors]
        if len(found) == len(req_names):
            present_layers.add(ip)
        elif found:
            missing = [req for req in req_names if req not in found]
            raise ValueError(f"incomplete PHOTON tensors at layer {ip} in {path}: missing {missing}")
    if not present_layers:
        raise ValueError(f"no PHOTON global layer tensors found in {path}")
    return {
        "path": path,
        "meta": meta,
        "chunk_size": chunk_size,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "scaling": scaling,
        "present_layers": frozenset(present_layers),
        "tensors": tensors,
    }


def upload_model(
    device, path, gguf_source, context, repack_q8=None, repack_experts=None,
    kv_type=None, photon_path=None, photon_keep_exact=None,
):
    if gguf_source is not None and Path(gguf_source).is_dir():
        sys.path.insert(0, str(gguf_source))
    from gguf import GGUFReader

    kv_name, kv_type_id = parse_kv_type(kv_type)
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
    resident = sink_pad
    for t in tensors.values():
        tt = int(t.tensor_type)
        if tt == 13:
            resident += (t.n_bytes * 24 + 21) // 22  # Q5_K (22 B/32) repacks to Q5KTile16 (24 B/32)
        elif tt == 30:
            resident += (t.n_bytes * 34 + 63) // 64  # BF16 (64 B/32) converts to Q8_0 (34 B/32)
        else:
            resident += t.n_bytes
    photon_pkg = load_photon_safetensors(photon_path) if photon_path is not None else None
    keep_exact = parse_photon_keep_exact(photon_keep_exact) if photon_pkg is not None else frozenset()
    if photon_pkg is not None:
        keep_exact = keep_exact | (frozenset((5, 11, 17, 23)) - photon_pkg["present_layers"])
    active_global_phys = [ip for ip in (5, 11, 17, 23) if ip not in keep_exact]
    if photon_pkg is not None and not active_global_phys:
        photon_pkg = None
    photon_chunk_size = photon_pkg["chunk_size"] if photon_pkg is not None else 0
    n_photon_visits = 0
    if photon_pkg is not None:
        for il in (5, 11, 17, 29, 35, 41, 47, 23):
            ip = il if il < 24 else 6 + (il - 24) % 12
            if ip not in keep_exact:
                n_photon_visits += 1
    n_exact_visits = 8 - n_photon_visits
    photon_extra_bytes = 0
    photon_diag_proj = {}
    if photon_pkg is not None:
        in_dim = photon_chunk_size * 1024
        force_dense = os.environ.get("INKLING_PHOTON_FORCE_DENSE") == "1"
        pt_all = photon_pkg["tensors"]
        for ip in active_global_phys:
            ppfx = f"blk.{ip}.photon."
            if not force_dense:
                kp = np.ascontiguousarray(pt_all[ppfx + "k_proj_w"], dtype=np.float16)
                vp = np.ascontiguousarray(pt_all[ppfx + "v_proj_w"], dtype=np.float16)
                if kp.shape == (1024, in_dim) and vp.shape == (1024, in_dim):
                    kw3 = kp.reshape(1024, photon_chunk_size, 1024)
                    vw3 = vp.reshape(1024, photon_chunk_size, 1024)
                    kw_nz = kw3.view(np.uint16) & np.uint16(0x7FFF)
                    vw_nz = vw3.view(np.uint16) & np.uint16(0x7FFF)
                    if (int(np.count_nonzero(kw_nz)) == int(np.count_nonzero(np.diagonal(kw_nz, axis1=0, axis2=2)))
                            and int(np.count_nonzero(vw_nz)) == int(np.count_nonzero(np.diagonal(vw_nz, axis1=0, axis2=2)))):
                        photon_diag_proj[ip] = (
                            np.ascontiguousarray(np.diagonal(kw3, axis1=0, axis2=2), dtype=np.float16),
                            np.ascontiguousarray(np.diagonal(vw3, axis1=0, axis2=2), dtype=np.float16),
                        )
            proj_bytes = (in_dim * 2) if (ip in photon_diag_proj) else (1024 * in_dim * 2)
            photon_extra_bytes += 2 * (in_dim * 4 + proj_bytes + 1024 * 4) + 24 * 4
    resident += photon_extra_bytes
    env_lq8 = os.environ.get("INKLING_LOCAL_Q8")
    use_local_q8 = (context >= 1024) and (env_lq8 != "0")
    local_kv = (40 * 2 * 1064960) if use_local_q8 else (40 * min(context, 1024) * 1024 * 4)
    page_bytes = 1179648 if kv_type_id == 1 else 2129920
    paged_global = (context >= 2048) or (photon_chunk_size > 0 and context > 1024)
    if paged_global:
        g_cap = ((context + 2047) // 2048) * 2048
        exact_pages = g_cap // 2048
        far_pages = max(1, ((g_cap // photon_chunk_size) + 2047) // 2048) if photon_chunk_size > 0 else 0
        global_kv = (
            n_exact_visits * 2 * exact_pages * page_bytes
            + n_photon_visits * 2 * (1 + far_pages) * page_bytes
        )
    else:
        global_kv = 8 * context * 1024 * 4
    cache = local_kv + global_kv
    wide_est = 72 if (sys.platform == "win32" and context >= 98304) else 132
    partial_chunks = (
        128 if (photon_chunk_size > 0 and n_exact_visits == 0 and paged_global)
        else max(128, (context + 1023) // 1024)
    )
    scratch = partial_chunks * 24 * 130 * 4 + wide_est * 1024 * 1024
    max_staging = 24 * 1024 * 1024
    free = device.free_bytes()
    emb_bytes = tensors["token_embd.weight"].n_bytes
    head_bytes = (VOCAB + 15) // 16 * (WIDTH // 32) * 544
    embed_margin = (2048 if sys.platform == "win32" else 512) * 1024 * 1024
    head_margin = 256 * 1024 * 1024

    env_host_emb = os.environ.get("INKLING_HOST_EMBED")
    if env_host_emb == "1":
        use_host_embed = True
    elif env_host_emb == "0":
        use_host_embed = False
    else:
        use_host_embed = (free - (resident + cache + scratch + max_staging)) < embed_margin
    effective_resident = resident - (emb_bytes if use_host_embed else 0)

    env_host_head = os.environ.get("INKLING_HOST_HEAD")
    if env_host_head == "1":
        use_host_head = True
        if sys.platform == "win32":
            print("warning: INKLING_HOST_HEAD=1 is experimental on Windows ROCm and may trigger driver resets.",
                  file=sys.stderr, flush=True)
    elif env_host_head == "0" or sys.platform == "win32":
        use_host_head = False
    else:
        use_host_head = (free - (effective_resident + cache + scratch + max_staging)) < head_margin
    effective_resident -= (head_bytes if use_host_head else 0)

    if effective_resident + cache + scratch + max_staging > free:
        raise MemoryError(f"GPU needs about {(effective_resident + cache + scratch) / 2**30:.2f} GiB for this context, "
                          f"with {free / 2**30:.2f} GiB free")

    def tensor(name, shape, kind=0):
        t = tensors.get(name)
        if t is None or tuple(t.shape) != shape or int(t.tensor_type) != kind:
            raise ValueError(f"invalid tensor layout or type for {name}")
        return t.data

    def f32_to_q8_0(f32, rows, cols):
        blk = np.ascontiguousarray(f32, dtype=np.float32).reshape(rows, cols // 32, 32)
        amax = np.max(np.abs(blk), axis=2)
        scales = (amax / 127.0).astype(np.float16)
        inv = np.where(scales > 0, 1.0 / scales.astype(np.float32), 0.0)
        q = np.clip(np.rint(blk * inv[:, :, None]), -127, 127).astype(np.int8)
        out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
        out[:, :, :2] = scales.view(np.uint8).reshape(rows, cols // 32, 2)
        out[:, :, 2:] = q.view(np.uint8)
        return out

    def q8_0_to_f32(raw_u8, rows, cols):
        arr = np.frombuffer(np.ascontiguousarray(raw_u8), dtype=np.uint8).reshape(rows, cols // 32, 34)
        scales = arr[:, :, :2].copy().view(np.float16).reshape(rows, cols // 32, 1).astype(np.float32)
        q = arr[:, :, 2:].view(np.int8).astype(np.float32)
        return (q * scales).reshape(rows, cols)

    def bf16_to_f32(raw_u8, rows, cols):
        u16 = np.frombuffer(np.ascontiguousarray(raw_u8), dtype=np.uint16).reshape(rows, cols)
        return (u16.astype(np.uint32) << 16).view(np.float32)

    def bf16_to_q8_0(raw_u8, rows, cols):
        return f32_to_q8_0(bf16_to_f32(raw_u8, rows, cols), rows, cols)

    def tensor_q8_or_bf16(name, shape, lora_delta=None):
        t = tensors.get(name)
        if t is None or tuple(t.shape) != shape:
            raise ValueError(f"invalid tensor layout for {name}")
        tt = int(t.tensor_type)
        rows, cols = shape[1], shape[0]
        if lora_delta is not None:
            if tt == 8:
                base = q8_0_to_f32(t.data, rows, cols)
            elif tt == 30:
                base = bf16_to_f32(t.data, rows, cols)
            else:
                raise ValueError(f"unsupported dense tensor type {tt} for {name}")
            return f32_to_q8_0(base + lora_delta, rows, cols)
        if tt == 8:
            return t.data
        if tt == 30:
            return bf16_to_q8_0(t.data, rows, cols)
        raise ValueError(f"unsupported dense tensor type {tt} for {name}")

    prepared = Weights()
    prepared.repacked_dense = 1 if repack_q8 else 0
    prepared.f16_controls = 1
    prepared.f16_router = 1
    prepared.repacked_head = 1 if repack_q8 else 0
    arena = WeightArena(device)
    staging = P()
    if repack_q8:
        device.call("hipMalloc", C.byref(staging), max_staging)
    try:
        def schedule_raw(target, field, data):
            arr = np.ascontiguousarray(data)

            def _upload(ptr, a=arr):
                device.call("hipMemcpy", ptr, a.ctypes.data, a.nbytes, 1)

            arena.schedule(arr.nbytes, target, field, _upload)

        def schedule_q8_tiled(target, field, data, rows, cols):
            if not repack_q8:
                schedule_raw(target, field, data)
                return
            arr = np.ascontiguousarray(data)
            if arr.nbytes > max_staging:
                raise ValueError("dense projection exceeds staging buffer")
            m_tiles = (rows + 15) // 16
            nbytes = m_tiles * (cols // 32) * 544

            def _upload(ptr, a=arr, r=rows, c=cols):
                device.call("hipMemcpy", staging, a.ctypes.data, a.nbytes, 1)
                check(repack_q8(staging, ptr, r, c, device.stream), "repacking Q8 projection")
                device.call("hipStreamSynchronize", device.stream)

            arena.schedule(nbytes, target, field, _upload)

        def make_experts_item(target, field, quant, data, experts, rows, cols):
            if not repack_experts:
                arr = np.ascontiguousarray(data)
                return (arr.nbytes, target, field, lambda ptr, a=arr: device.call("hipMemcpy", ptr, a.ctypes.data, a.nbytes, 1))
            arr = np.ascontiguousarray(data)
            m_tiles = (rows + 15) // 16
            if quant == 8:
                one_exp_src = rows * (cols // 32) * 34
                tile_bytes = 544
            elif quant == 20:
                one_exp_src = rows * (cols // 32) * 18
                tile_bytes = 288
            elif quant == 40:
                one_exp_src = rows * (cols // 64) * 36
                tile_bytes = 288
            elif quant == 13:
                one_exp_src = rows * (cols // 256) * 176
                tile_bytes = 384
            else:
                raise ValueError(f"unsupported expert quant {quant}")
            one_exp_dst = m_tiles * (cols // 32) * tile_bytes
            chunk = max(1, min(experts, max_staging // one_exp_src))

            def _upload(ptr, a=arr, q=quant, ex=experts, ch=chunk, es=one_exp_src, ed=one_exp_dst, r=rows, c=cols):
                for e0 in range(0, ex, ch):
                    n_exp = min(ch, ex - e0)
                    src_off = e0 * es
                    dst_ptr = P(ptr.value + e0 * ed)
                    device.call("hipMemcpy", staging, a.ctypes.data + src_off, n_exp * es, 1)
                    check(repack_experts(q, staging, dst_ptr, n_exp, r, c, device.stream), "repacking experts")
                    device.call("hipStreamSynchronize", device.stream)

            return (experts * one_exp_dst, target, field, _upload)

        def upload_q8_head(data, rows, cols, host_mapped=False):
            if not repack_q8:
                return device.upload_host_mapped(data) if host_mapped else device.upload(data)
            one_row = (cols // 32) * 34
            tile_row = (cols // 32) * 544
            m_tiles = (rows + 15) // 16
            chunk_rows = ((max_staging // one_row) // 16) * 16
            if chunk_rows < 16:
                raise ValueError("head staging chunk too small")
            if host_mapped:
                hptr, dst = device.allocate_host_mapped(m_tiles * tile_row)
                tmp_dst = P()
                device.call("hipMalloc", C.byref(tmp_dst), (chunk_rows // 16) * tile_row)
                try:
                    for r0 in range(0, rows, chunk_rows):
                        n_rows = min(chunk_rows, rows - r0)
                        block_arr = np.ascontiguousarray(data[r0:r0 + n_rows])
                        device.call("hipMemcpy", staging, block_arr.ctypes.data, block_arr.nbytes, 1)
                        check(repack_q8(staging, tmp_dst, n_rows, cols, device.stream), "repacking Q8 head")
                        device.call("hipStreamSynchronize", device.stream)
                        out_bytes = ((n_rows + 15) // 16) * tile_row
                        device.call("hipMemcpy", P(hptr.value + (r0 // 16) * tile_row), tmp_dst, out_bytes, 2)
                finally:
                    if tmp_dst:
                        device.call("hipFree", tmp_dst)
                return dst

            def _upload_head(ptr):
                for r0 in range(0, rows, chunk_rows):
                    n_rows = min(chunk_rows, rows - r0)
                    block_arr = np.ascontiguousarray(data[r0:r0 + n_rows])
                    dst_ptr = P(ptr.value + (r0 // 16) * tile_row)
                    device.call("hipMemcpy", staging, block_arr.ctypes.data, block_arr.nbytes, 1)
                    check(repack_q8(staging, dst_ptr, n_rows, cols, device.stream), "repacking Q8 head")
                    device.call("hipStreamSynchronize", device.stream)

            arena.schedule(m_tiles * tile_row, prepared, "head", _upload_head)
            return None

        ctrl_query, ctrl_down = [], []
        photon_lora_merged = 0
        for index, layer in enumerate(prepared.layers):
            local = pattern[index]
            layer.windowed = local
            prefix = f"blk.{index}."

            def place(value, name, shape, kind=0, lay=layer, pfx=prefix):
                schedule_raw(lay, value, tensor(pfx + name, shape, kind))

            use_photon_layer = (photon_pkg is not None) and (not local) and (index not in keep_exact)
            for dest, name, shape in (
                ("q", "attn_q", (WIDTH, 3072)), ("k", "attn_k", (WIDTH, 1024)),
                ("v", "attn_v", (WIDTH, 1024)), ("o", "attn_output", (3072, WIDTH)),
                ("gate", "attn_gate", (WIDTH, 3072)), ("rel", "attn_rel", (WIDTH, 384)),
                ("sink", "attn_sink_proj", (WIDTH, 24)),
            ):
                lora_delta = None
                if use_photon_layer:
                    ka = f"blk.{index}.photon.lora.{name}.a"
                    kb = f"blk.{index}.photon.lora.{name}.b"
                    pt = photon_pkg["tensors"]
                    if ka in pt and kb in pt:
                        la = np.ascontiguousarray(pt[ka], dtype=np.float32)
                        lb = np.ascontiguousarray(pt[kb], dtype=np.float32)
                        rows, cols = shape[1], shape[0]
                        if lb.shape[0] != rows or la.shape[1] != cols or lb.shape[1] != la.shape[0]:
                            raise ValueError(
                                f"PHOTON LoRA shape mismatch for {prefix}{name}: "
                                f"B={lb.shape}, A={la.shape}, expected ({rows}, r) x (r, {cols})"
                            )
                        lora_delta = (lb @ la) * np.float32(photon_pkg["scaling"])
                        photon_lora_merged += 1
                schedule_q8_tiled(
                    layer, dest,
                    tensor_q8_or_bf16(prefix + name + ".weight", shape, lora_delta=lora_delta),
                    shape[1], shape[0],
                )
            if use_photon_layer:
                pt = photon_pkg["tensors"]
                ppfx = f"blk.{index}.photon."
                in_dim = photon_chunk_size * 1024
                k_norm = np.ascontiguousarray(pt[ppfx + "k_norm"], dtype=np.float32)
                k_proj = np.ascontiguousarray(pt[ppfx + "k_proj_w"], dtype=np.float16)
                k_bias = np.ascontiguousarray(pt[ppfx + "k_proj_b"], dtype=np.float32)
                v_norm = np.ascontiguousarray(pt[ppfx + "v_norm"], dtype=np.float32)
                v_proj = np.ascontiguousarray(pt[ppfx + "v_proj_w"], dtype=np.float16)
                v_bias = np.ascontiguousarray(pt[ppfx + "v_proj_b"], dtype=np.float32)
                c_bias = np.ascontiguousarray(pt[ppfx + "coarse_bias"], dtype=np.float32)
                if (k_norm.shape != (in_dim,) or k_proj.shape != (1024, in_dim) or k_bias.shape != (1024,)
                        or v_norm.shape != (in_dim,) or v_proj.shape != (1024, in_dim) or v_bias.shape != (1024,)
                        or c_bias.shape != (24,)):
                    raise ValueError(f"invalid PHOTON compressor tensor shapes at layer {index}")
                schedule_raw(layer, "photon_k_norm", k_norm)
                if index in photon_diag_proj:
                    schedule_raw(layer, "photon_k_proj", photon_diag_proj[index][0])
                    schedule_raw(layer, "photon_v_proj", photon_diag_proj[index][1])
                    layer.photon_diag = 1
                else:
                    schedule_raw(layer, "photon_k_proj", k_proj)
                    schedule_raw(layer, "photon_v_proj", v_proj)
                    layer.photon_diag = 0
                schedule_raw(layer, "photon_k_bias", k_bias)
                schedule_raw(layer, "photon_v_norm", v_norm)
                schedule_raw(layer, "photon_v_bias", v_bias)
                schedule_raw(layer, "photon_coarse_bias", c_bias)
                layer.photon_chunk_size = photon_chunk_size
            for dest, name, shape in (
                ("q_clip", "attn_q_clip", (128, 24)), ("rel_clip", "attn_rel_clip", (16, 24)),
                ("rel_bias", "attn_rel_bias", (16, 1024)),
                ("ffn_read", "ffn_res_query", (WIDTH,)), ("ffn_norm", "ffn_norm", (WIDTH,)),
                ("k_conv", "attn_k_conv", (4, 1024)), ("v_conv", "attn_v_conv", (4, 1024)),
                ("attn_conv", "attn_post_conv", (4, WIDTH)), ("ffn_conv", "ffn_post_conv", (4, WIDTH)),
            ):
                place(dest, name + ".weight", shape)
            schedule_raw(layer, "router", np.ascontiguousarray(
                tensor(prefix + "ffn_gate_inp.weight", (WIDTH, 128)), dtype=np.float16))
            place("router_bias", "exp_probs_b.bias", (128,))
            if index:
                place("attn_read", "attn_res_query.weight", (WIDTH,) if local else (WIDTH, 3))
            if local:
                norms = [tensor(prefix + "attn_norm.weight", (WIDTH,))] * 3
            else:
                norms = [tensor(prefix + f"attn_{label}_inp_norm.weight", (WIDTH,)) for label in ("q", "k", "v")]
                schedule_q8_tiled(layer, "k_dyn", tensor_q8_or_bf16(prefix + "attn_k_conv_proj.weight", (WIDTH, 32)), 32, WIDTH)
                schedule_q8_tiled(layer, "v_dyn", tensor_q8_or_bf16(prefix + "attn_v_conv_proj.weight", (WIDTH, 32)), 32, WIDTH)
            schedule_raw(layer, "attn_norm", np.stack(norms))
            quant_gu = int(tensors[prefix + "ffn_gate_up_exps.weight"].tensor_type)
            quant_dn = int(tensors[prefix + "ffn_down_exps.weight"].tensor_type)
            if quant_gu not in (8, 13, 20, 40) or quant_dn not in (8, 13, 20, 40):
                raise ValueError(f"unsupported Inkling expert format gu={quant_gu} dn={quant_dn}")
            eff_gu = quant_gu + 100
            eff_dn = quant_dn + 100
            if repack_experts:
                if eff_gu == eff_dn:
                    layer.expert_quant = eff_gu
                elif eff_gu == 113 and eff_dn == 108:
                    layer.expert_quant = 114
                else:
                    raise ValueError(f"mismatched repacked expert formats gu={eff_gu} dn={eff_dn} at layer {index}")
            else:
                layer.expert_quant = quant_gu
            if prefix + "ffn_gate_up_exps.scale" in tensors:
                place("gate_up_scale", "ffn_gate_up_exps.scale", (128,))
            if prefix + "ffn_down_exps.scale" in tensors:
                place("down_scale", "ffn_down_exps.scale", (128,))
            arena.schedule_slab_group([
                make_experts_item(layer, "gate_up", quant_gu, tensor(prefix + "ffn_gate_up_exps.weight", (WIDTH, 2304, 128), quant_gu), 128, 2304, WIDTH),
                make_experts_item(layer, "down", quant_dn, tensor(prefix + "ffn_down_exps.weight", (1152, WIDTH, 128), quant_dn), 128, WIDTH, 1152),
            ])
            if 6 <= index < 18:
                names = ("q", "k", "v", "ffn")
                ctrl_query.append(tensor(prefix + "loop_msg_query.weight", (WIDTH, 4)))
                ctrl_down.append(np.stack([tensor(prefix + f"loop_{name}_ctrl_down.weight", (2 * WIDTH, 64))
                                           for name in names]).astype(np.float16))
                schedule_raw(layer, "ctrl_gain", np.stack([
                    tensor(prefix + f"loop_{name}_ctrl_gain.weight", (64, WIDTH)) for name in names]).astype(np.float16))
                schedule_raw(layer, "ctrl_forget", np.stack([
                    tensor(prefix + f"loop_{name}_ctrl_forget.weight", (64, WIDTH)) for name in names]).astype(np.float16))
                schedule_raw(layer, "ctrl_norm", np.stack(norms + [tensor(prefix + "ffn_norm.weight", (WIDTH,))]))
        schedule_raw(prepared, "ctrl_query", np.stack(ctrl_query))
        schedule_raw(prepared, "ctrl_down", np.ascontiguousarray(np.stack(ctrl_down), dtype=np.float16))

        head_data = tensor("output.weight", (WIDTH, 201024), 8)[:VOCAB]
        if use_host_head:
            prepared.head = upload_q8_head(head_data, VOCAB, WIDTH, host_mapped=True)
        else:
            upload_q8_head(head_data, VOCAB, WIDTH, host_mapped=False)

        for dest, key, shape, kind in (
            ("embedding", "token_embd.weight", (WIDTH, 201024), 8),
            ("embedding_norm", "token_embd_norm.weight", (WIDTH,), 0),
            ("head_norm", "output_norm.weight", (WIDTH,), 0),
            ("head_read", "output_res_query.weight", (WIDTH,), 0),
        ):
            arr = tensor(key, shape, kind)
            if key == "token_embd.weight" and use_host_embed:
                setattr(prepared, dest, device.upload_host_mapped(arr))
            else:
                schedule_raw(prepared, dest, arr)

        arena.commit()
        host_parts = []
        if use_host_embed:
            host_parts.append("token_embd")
        if use_host_head:
            host_parts.append("output.weight")
        host_note = f", host_mapped=[{', '.join(host_parts)}]" if host_parts else ""
        keep_note = f", keep_exact={sorted(keep_exact)}" if keep_exact else ""
        diag_note = f", diag={len(photon_diag_proj)}/{len(active_global_phys)}" if photon_diag_proj else ""
        photon_note = (
            f", photon=B{photon_chunk_size}(visits={n_photon_visits}/8{keep_note}{diag_note}, lora_merged={photon_lora_merged}, step={photon_pkg['meta'].get('step', '?')})"
            if photon_pkg is not None else ""
        )
        print(
            f"note: kv_type={kv_name}{photon_note}, WeightArena slabs={len(arena.slabs)} "
            f"(packed {arena.packed_tensors} tensors) + {len(arena.paired_slabs)} expert slabs "
            f"+ {len(arena.direct_items)} direct{host_note}.",
            file=sys.stderr,
            flush=True,
        )
    finally:
        if staging:
            device.call("hipFree", staging)
            staging = P()
    return prepared


class Decoder:
    def __init__(
        self, model, context, hip_bin=HIP_BIN, gguf_source=GGUF_SOURCE,
        kv_type=None, photon_path=None, photon_keep_exact=None,
    ):
        if not 1 <= context <= 1048576:
            raise ValueError("context must be between 1 and 1048576")
        if photon_path is None and DEFAULT_PHOTON is not None:
            photon_path = DEFAULT_PHOTON
        if photon_path is not None:
            allow_exp = os.environ.get("INKLING_PHOTON_EXPERIMENTAL", "0").strip().lower() in ("1", "true", "yes", "on")
            if not allow_exp:
                raise RuntimeError(
                    "PHOTON KV compression is temporarily disabled (experimental format with very high quality loss). "
                    "Use exact uncompressed Q4/Q8 KV cache, or set INKLING_PHOTON_EXPERIMENTAL=1 to opt in explicitly."
                )
            print(
                "WARNING: PHOTON KV compression is an experimental format with very high quality loss "
                "(enabled explicitly via INKLING_PHOTON_EXPERIMENTAL=1).",
                file=sys.stderr,
                flush=True,
            )
        self.photon_path = Path(photon_path) if photon_path is not None else None
        self.photon_keep_exact = parse_photon_keep_exact(photon_keep_exact) if self.photon_path is not None else frozenset()
        self.kv_type, kv_type_id = parse_kv_type(kv_type)
        self.device = Device(hip_bin)
        self.handle = P()
        self.trace_buffer = None
        self.prefill_logits = None
        self.prefill_logits_cap = 0
        try:
            lib = C.CDLL(str(ROOT / "build" / "inkling_decode.dll"))
            start = bind(lib, "inkling_session_create_ex", [C.POINTER(Weights), I, I, P, C.POINTER(P)])
            self.reserve_kv_handle = bind(lib, "inkling_session_reserve_kv", [P, I])
            self.kv_stats_handle = bind(lib, "inkling_session_kv_stats", [P, C.POINTER(KvStats)])
            self.release_wide_handle = bind(lib, "inkling_session_release_wide", [P])
            self.set_stream_handle = bind(lib, "inkling_session_set_stream", [P, P])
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
            self.snapshot_size_handle = bind(lib, "inkling_session_snapshot_size", [P, C.POINTER(C.c_uint64)])
            self.save_state_handle = bind(lib, "inkling_session_save_state", [P, P, C.c_uint64, C.POINTER(I)])
            self.restore_state_handle = bind(lib, "inkling_session_restore_state", [P, P, C.c_uint64, I])
            weights = upload_model(
                self.device, model, gguf_source, context, repack_q8, repack_experts,
                kv_type=self.kv_type, photon_path=self.photon_path,
                photon_keep_exact=self.photon_keep_exact,
            )
            self.weights = weights
            self.logits = self.device.allocate(VOCAB * 4)
            self.argmax_pinned, self.argmax_dev = self.device.allocate_host_mapped(4)
            self.argmax_host = np.empty(1, dtype=np.int32)
            self.argmax_pinned_i32 = C.cast(self.argmax_pinned, C.POINTER(I))
            self._sync_stream = self.device.hip.hipStreamSynchronize
            check(start(C.byref(weights), context, kv_type_id, self.device.stream, C.byref(self.handle)), "allocating Inkling session")
            self.context, self.position, self.draft_start, self.prefill_matrix = context, 0, None, True
            self._wide_cap = 0
            self._prefill_chunks = 0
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
        if self.context >= 196608:
            self._wide_cap = 0

    def snapshot_bytes(self):
        sz = C.c_uint64(0)
        check(self.snapshot_size_handle(self.handle, C.byref(sz)), "querying Inkling snapshot size")
        return int(sz.value)

    def save_state(self, buf=None):
        need = self.snapshot_bytes()
        if buf is None or buf.nbytes < need or not buf.flags.c_contiguous:
            buf = np.empty(need, dtype=np.uint8)
        pos_out = I(0)
        check(
            self.save_state_handle(self.handle, P(buf.ctypes.data), C.c_uint64(buf.nbytes), C.byref(pos_out)),
            "saving Inkling session state",
        )
        return buf, int(pos_out.value)

    def restore_state(self, buf, target_pos):
        arr = np.ascontiguousarray(buf, dtype=np.uint8)
        check(
            self.restore_state_handle(self.handle, P(arr.ctypes.data), C.c_uint64(arr.nbytes), int(target_pos)),
            "restoring Inkling session state",
        )
        self.position = int(target_pos)
        self.draft_start = None

    def reserve_kv(self, tokens):
        if not 0 <= tokens <= self.context:
            raise ValueError("reserve_kv tokens outside session context")
        check(self.reserve_kv_handle(self.handle, tokens), "reserving Inkling KV pages")

    def release_wide(self):
        check(self.release_wide_handle(self.handle), "releasing Inkling wide scratch")
        self._wide_cap = 0

    def kv_stats(self):
        st = KvStats()
        check(self.kv_stats_handle(self.handle, C.byref(st)), "reading Inkling KV stats")
        return {
            "kv_type": "q4" if st.kv_type == 1 else "q8",
            "page_tokens": int(st.page_tokens),
            "allocated_pages": int(st.allocated_pages),
            "max_pages": int(st.max_pages),
            "page_bytes": int(st.page_bytes),
            "total_bytes": int(st.total_bytes),
        }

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
        arr = np.asarray(tokens, dtype=np.int32)
        if arr.ndim != 1 or not 1 <= arr.size <= 4096 or int(arr.min()) < 0 or int(arr.max()) >= VOCAB:
            raise ValueError("prefill block must contain one to 4096 valid tokens")
        count = int(arr.size)
        if self.position + count > self.context:
            raise ValueError("Inkling context exhausted")
        if self.draft_start is not None:
            raise ValueError("commit or reject the draft before prefilling")
        arr = np.ascontiguousarray(arr, dtype=np.int32)
        packet = arr.ctypes.data_as(C.POINTER(I))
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
        del arr
        if count > 4 and self.prefill_matrix:
            self._wide_cap = max(self._wide_cap, count)
        self.position += count
        if output:
            return self.device.read(output, (count, VOCAB) if all_logits else (VOCAB,))
        self.device.call("hipStreamSynchronize", self.device.stream)
        return None

    def prefill(self, tokens, batch=2048, wddm_yield_s=None):
        if not tokens or not 1 <= batch <= 4096 or len(tokens) > self.context - self.position:
            raise ValueError("expected a nonempty prompt inside the context and a batch size of one to 4096")
        if any(not 0 <= token < VOCAB for token in tokens):
            raise ValueError("prompt contains a token outside the vocabulary")
        if not self.prefill_matrix and batch > 32:
            batch = 32
        self.reserve_kv(self.position + len(tokens))
        if sys.platform == "win32" and batch > 256 and self._wide_cap < 2048:
            free_b = self.device.free_bytes()
            if free_b < 650 * 1024 * 1024:
                print(f"note: clamping prefill batch {batch} -> 256 (free VRAM {free_b // (1024 * 1024)} MiB).", file=sys.stderr, flush=True)
                batch = 256
            elif batch > 1024 and free_b < 1400 * 1024 * 1024:
                print(f"note: clamping prefill batch {batch} -> 1024 (free VRAM {free_b // (1024 * 1024)} MiB).", file=sys.stderr, flush=True)
                batch = 1024
        if wddm_yield_s is None and sys.platform == "win32":
            env_yield_ms = os.environ.get("INKLING_WDDM_YIELD_MS")
            if env_yield_ms is not None and env_yield_ms.strip() != "":
                wddm_yield_s = max(0.0, float(env_yield_ms) * 1e-3)
        start = 0
        total = len(tokens)
        result = None
        # Compute VRAM-aware batch cap ONCE after KV reservation so 64k..256k Q4 KV keeps batch=2048
        # whenever >= 1200 MiB remains free (C++ 2-event WDDM pacing keeps submissions TDR-safe without sleep()).
        win_batch_cap = batch
        if sys.platform == "win32" and self.prefill_matrix:
            free_b = self.device.free_bytes()
            if self._wide_cap >= 2048 or free_b >= 1200 * 1024 * 1024:
                win_batch_cap = min(batch, 2048) if (self.position + total >= 16384) else batch
            elif self._wide_cap >= 1024 or free_b >= 800 * 1024 * 1024:
                win_batch_cap = min(batch, 1024)
            elif self._wide_cap >= 512 or free_b >= 550 * 1024 * 1024:
                win_batch_cap = min(batch, 512)
            else:
                win_batch_cap = min(batch, 256)
        while start < total:
            if sys.platform == "win32":
                eff_batch = min(batch, win_batch_cap)
                if eff_batch > 2048 and self.position >= 16384:
                    eff_batch = 2048
            else:
                eff_batch = batch
            chunk = tokens[start:start + eff_batch]
            start += len(chunk)
            is_last = start == total
            result = self.prefill_block(chunk, logits=is_last)
            if not is_last:
                if wddm_yield_s is not None:
                    if wddm_yield_s > 0.0:
                        sleep(wddm_yield_s)
                elif sys.platform == "win32" and self.position >= 65536:
                    # Tiny 2ms DWM preemption breather at >=64k (~0.25s total across 256k, zero TDR!)
                    sleep(0.002)
        if sys.platform == "win32" and self._wide_cap > 0:
            free_b = self.device.free_bytes()
            if (self._wide_cap > 512 and (self.context >= 196608 or free_b < 1400 * 1024 * 1024)) or (
                free_b < 800 * 1024 * 1024
            ):
                self.release_wide()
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
        self.argmax_pinned_i32[0] = -3
        check(self.step_argmax_handle(self.handle, token, self.argmax_dev, out_logits), "decoding Inkling argmax")
        self.position += 1
        check(self._sync_stream(self.device.stream), "hipStreamSynchronize")
        chosen = int(self.argmax_pinned_i32[0])
        if chosen == -3:
            raise RuntimeError("Inkling GPU argmax produced no result (possible driver reset); reset session")
        if chosen == -2:
            raise RuntimeError("Inkling GPU grid barrier timed out (TDR prevented); reset session")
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
    parser.add_argument("--prefill-batch", type=int, choices=range(1, 4097), default=2048, metavar="1..4096")
    parser.add_argument("--hip-graph", action=argparse.BooleanOptionalAction, default=True,
                        help="replay captured HIP graphs")
    parser.add_argument("--prefill-matrix", action=argparse.BooleanOptionalAction, default=True,
                        help="use WMMA for batches above four")
    parser.add_argument("--full-logits", action="store_true",
                        help="read full 200k logits to CPU every decode step instead of on-GPU argmax")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--kv-type", choices=("q8", "q4"), default=None,
                        help="KV cache quantization for global layers (default: q8 or INKLING_KV_TYPE)")
    parser.add_argument("--photon", type=Path, default=DEFAULT_PHOTON,
                        help="[EXPERIMENTAL / TEMPORARILY DISABLED — high quality loss; requires INKLING_PHOTON_EXPERIMENTAL=1] Path to PHOTON .safetensors weights (or INKLING_PHOTON)")
    parser.add_argument("--photon-keep-exact", type=str, default=DEFAULT_PHOTON_KEEP_EXACT,
                        help="[EXPERIMENTAL] Comma-separated global physical layers to keep uncompressed 1:1 when INKLING_PHOTON_EXPERIMENTAL=1 (or INKLING_PHOTON_KEEP_EXACT)")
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
        with Decoder(args.model, args.context, args.hip_bin, args.gguf_source, kv_type=args.kv_type, photon_path=args.photon, photon_keep_exact=args.photon_keep_exact) as decoder:
            decoder.use_graph(args.hip_graph)
            decoder.use_prefill_matrix(args.prefill_matrix)
            _run_generation(decoder, ids, args.prefill_batch, args.generate, args.full_logits, tokenizer=None)
        return

    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    ref_dll = ROOT / "build" / "inkling_reference.dll"
    if ref_dll.exists() and Path(args.runtime).exists():
        tok_ctx = Reference(args.model, args.runtime)
    else:
        from inkling_tokenizer import InklingTokenizer

        tok_ctx = InklingTokenizer(args.model, args.gguf_source)
    with tok_ctx as tokenizer:
        ids = tokenizer.tokenize(prompt)
        if not ids:
            parser.error("the prompt produced no tokens")
        if len(ids) + args.generate - 1 > args.context:
            parser.error("the prompt and generation exceed the context")
        with Decoder(args.model, args.context, args.hip_bin, args.gguf_source, kv_type=args.kv_type, photon_path=args.photon, photon_keep_exact=args.photon_keep_exact) as decoder:
            decoder.use_graph(args.hip_graph)
            decoder.use_prefill_matrix(args.prefill_matrix)
            _run_generation(decoder, ids, args.prefill_batch, args.generate, args.full_logits, tokenizer=tokenizer)


if __name__ == "__main__":
    main()

