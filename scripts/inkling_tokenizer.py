"""Pure-Python GGUF tokenizer and Inkling2 chat-template formatter (zero llama.cpp dependency)."""

import json
import os
from pathlib import Path
import re
import sys

import regex


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 reversible byte-to-unicode lookup table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Exact LLAMA_VOCAB_PRE_TYPE_GPT4O / o200k_base / inkling2 pre-tokenizer regex.
_GPT4O_PATTERN = regex.compile(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_EFFORT_MAP = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

_ROLE_TOKEN = {
    "user": "<|message_user|>",
    "assistant": "<|message_model|>",
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
}


def _field_value(fields, key: str, default=None):
    field = fields.get(key)
    return field.contents() if field is not None else default


class InklingTokenizer:
    """Standalone GGUF GPT-2 BPE + inkling2 (o200k_base + ignore_merges) tokenizer."""

    def __init__(self, model_or_reader, gguf_source: Path | str | None = None):
        if isinstance(model_or_reader, (str, Path)):
            if gguf_source is None:
                env_src = os.environ.get("INKLING_GGUF_SOURCE")
                if env_src:
                    gguf_source = Path(env_src)
            if gguf_source is not None and Path(gguf_source).is_dir():
                sys.path.insert(0, str(gguf_source))
            from gguf import GGUFReader

            reader = GGUFReader(model_or_reader, mode="r")
        else:
            reader = model_or_reader

        fields = reader.fields
        self.tokens: list[str] = list(_field_value(fields, "tokenizer.ggml.tokens", []))
        if not self.tokens:
            raise ValueError("GGUF is missing tokenizer.ggml.tokens")
        self.token_types: list[int] = [int(x) for x in _field_value(fields, "tokenizer.ggml.token_type", [])]
        merges_raw: list[str] = list(_field_value(fields, "tokenizer.ggml.merges", []))
        self.pre_type: str = str(_field_value(fields, "tokenizer.ggml.pre", "inkling2"))
        self.chat_template: str = str(_field_value(fields, "tokenizer.chat_template", ""))
        self.eos_token_id: int = int(_field_value(fields, "tokenizer.ggml.eos_token_id", 200006))
        self.eot_token_id: int = int(_field_value(fields, "tokenizer.ggml.eot_token_id", self.eos_token_id))
        self.pad_token_id: int = int(_field_value(fields, "tokenizer.ggml.padding_token_id", 199999))
        self.eog_ids: set[int] = {self.eos_token_id, self.eot_token_id, self.pad_token_id}
        self.ignore_merges: bool = self.pre_type == "inkling2"

        self.vocab_size = len(self.tokens)
        self.encoder: dict[str, int] = {tok: idx for idx, tok in enumerate(self.tokens)}

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, entry in enumerate(merges_raw):
            parts = entry.split(" ", 1)
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self.special_tokens: dict[str, int] = {}
        for idx, tok in enumerate(self.tokens):
            tt = self.token_types[idx] if idx < len(self.token_types) else 1
            if tt == 3:
                self.special_tokens[tok] = idx
        if self.special_tokens:
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")
        else:
            self._special_re = None

        self._piece_bytes_cache: dict[int, bytes] = {}
        self._bpe_cache: dict[str, list[int]] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def is_eog(self, token_id: int) -> bool:
        return int(token_id) in self.eog_ids

    def is_special(self, token_id: int) -> bool:
        if 0 <= token_id < len(self.token_types):
            return self.token_types[token_id] == 3
        return False

    def piece_bytes(self, token_id: int) -> bytes:
        cached = self._piece_bytes_cache.get(token_id)
        if cached is not None:
            return cached
        tok = self.tokens[token_id]
        if self.is_special(token_id):
            data = tok.encode("utf-8")
        else:
            data = bytes(_BYTE_DECODER.get(ch, 0x3F) if ch not in _BYTE_DECODER else _BYTE_DECODER[ch] for ch in tok)
            # Fall back to utf-8 bytes if any non-byte-mapped char slipped into vocab entry
            if any(ch not in _BYTE_DECODER for ch in tok):
                out = bytearray()
                for ch in tok:
                    if ch in _BYTE_DECODER:
                        out.append(_BYTE_DECODER[ch])
                    else:
                        out.extend(ch.encode("utf-8"))
                data = bytes(out)
        self._piece_bytes_cache[token_id] = data
        return data

    def piece(self, token_id: int) -> bytes:
        """Return raw UTF-8 bytes for compatibility with Reference.piece()."""
        return self.piece_bytes(token_id)

    def _bpe(self, token: str) -> tuple[str, ...]:
        if len(token) <= 1:
            return (token,)
        word = tuple(token)
        while len(word) > 1:
            best_pair = None
            best_rank = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        return word

    def _encode_chunk(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in _GPT4O_PATTERN.findall(text):
            encoded = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
            cached = self._bpe_cache.get(encoded)
            if cached is not None:
                ids.extend(cached)
                continue
            if self.ignore_merges and encoded in self.encoder:
                chunk_ids = [self.encoder[encoded]]
            else:
                bpe_parts = self._bpe(encoded)
                chunk_ids = []
                for part in bpe_parts:
                    tid = self.encoder.get(part)
                    if tid is not None:
                        chunk_ids.append(tid)
                    else:
                        for ch in part:
                            sub_id = self.encoder.get(ch)
                            if sub_id is not None:
                                chunk_ids.append(sub_id)
            if len(self._bpe_cache) < 65536:
                self._bpe_cache[encoded] = chunk_ids
            ids.extend(chunk_ids)
        return ids

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if not text:
            return []
        if not parse_special or self._special_re is None:
            return self._encode_chunk(text)
        ids: list[int] = []
        for seg in self._special_re.split(text):
            if not seg:
                continue
            sp_id = self.special_tokens.get(seg)
            if sp_id is not None:
                ids.append(sp_id)
            else:
                ids.extend(self._encode_chunk(seg))
        return ids

    def tokenize(self, text: str) -> list[int]:
        """Alias matching Reference.tokenize()."""
        return self.encode(text, parse_special=True)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = bytearray()
        for tid in ids:
            tid = int(tid)
            if skip_special_tokens and self.is_special(tid):
                continue
            raw.extend(self.piece_bytes(tid))
        return raw.decode("utf-8", errors="replace")

    @staticmethod
    def _emit_thinking_effort(reasoning_effort=0.0) -> str:
        if reasoning_effort is None:
            num = 0.9
        elif isinstance(reasoning_effort, str):
            key = reasoning_effort.strip()
            if key not in _EFFORT_MAP:
                raise ValueError(f"Unknown reasoning_effort: {reasoning_effort!r}")
            num = _EFFORT_MAP[key]
        else:
            num = float(reasoning_effort)
        if not 0.0 <= num <= 0.99:
            raise ValueError("reasoning_effort must be in [0.0, 0.99]")
        val_str = "0" if num == 0.0 else str(num)
        return f"<|message_system|><|content_text|>Thinking effort level: {val_str}<|end_message|>"

    def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        reasoning_effort: float | str | None = 0.0,
        add_generation_prompt: bool = True,
    ) -> str:
        """Render OpenAI/Inkling chat messages matching tokenizer.chat_template."""
        parts: list[str] = []
        if tools:
            specs = []
            for tool in tools:
                fn = tool.get("function", tool)
                specs.append({
                    "description": fn.get("description") or "",
                    "name": fn["name"],
                    "parameters": fn.get("parameters") or {},
                    "type": tool.get("type") or "function",
                })
            parts.append("<|message_system|>tool_declare<|content_xml|>")
            parts.append(json.dumps(specs, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            parts.append("<|end_message|>")

        effort_emitted = False
        for msg in messages:
            role = msg.get("role", "user")
            if role not in _ROLE_TOKEN:
                raise ValueError(f"Unknown message role: {role!r}")
            if not effort_emitted and role != "system":
                parts.append(self._emit_thinking_effort(reasoning_effort))
                effort_emitted = True

            header = _ROLE_TOKEN[role]
            if role == "tool":
                if msg.get("name"):
                    header += msg["name"]
                elif msg.get("tool_call_id"):
                    tcid = msg["tool_call_id"]
                    for prev in messages:
                        if prev.get("role") == "assistant" and prev.get("tool_calls"):
                            for tc in prev["tool_calls"]:
                                if tc.get("id") == tcid and isinstance(tc.get("function"), dict) and tc["function"].get("name"):
                                    header += tc["function"]["name"]
            elif role == "assistant" and msg.get("name"):
                header += msg["name"]

            rc = msg.get("reasoning_content")
            if role == "assistant" and rc:
                parts.append(f"{header}<|content_thinking|>{rc}<|end_message|>")

            content = msg.get("content")
            tool_calls = msg.get("tool_calls")
            if isinstance(content, str):
                if content or not (role == "assistant" and (tool_calls or rc)):
                    parts.append(f"{header}<|content_text|>{content}<|end_message|>")
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, str):
                        parts.append(f"{header}<|content_text|>{part}<|end_message|>")
                    elif isinstance(part, dict):
                        ptype = part.get("type")
                        if ptype is None or ptype in ("text", "input_text"):
                            text_part = part.get("text") if isinstance(part.get("text"), str) else ""
                            parts.append(f"{header}<|content_text|>{text_part}<|end_message|>")
                        elif ptype in ("image", "input_image", "image_url"):
                            if role not in ("user", "tool"):
                                raise ValueError("Image content is only supported for user and tool messages")
                            parts.append(f"{header}<|content_image|><|unused_200054|><|end_message|>")
                        elif ptype in ("audio", "input_audio", "audio_url"):
                            raise ValueError("Inkling 2 does not accept audio input")
                        else:
                            raise ValueError(f"Unsupported content part type: {ptype!r}")

            if role == "assistant" and tool_calls:
                for tc in tool_calls:
                    fn = tc["function"]
                    fname = fn["name"]
                    raw_args = fn.get("arguments") or {}
                    if isinstance(raw_args, str):
                        raw_args = json.loads(raw_args) if raw_args.strip() else {}
                    parts.append(f"<|message_model|>{fname}<|content_invoke_tool_json|>")
                    ordered_args = json.dumps(raw_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                    parts.append(f'{{"name":{json.dumps(fname, ensure_ascii=False)},"args":{ordered_args}}}<|end_message|>')

            if role == "assistant":
                parts.append("<|content_model_end_sampling|>")

        if not effort_emitted:
            parts.append(self._emit_thinking_effort(reasoning_effort))

        if add_generation_prompt:
            parts.append("<|message_model|>")
            eff_num = _EFFORT_MAP.get(reasoning_effort.strip(), 0.9) if isinstance(reasoning_effort, str) else float(reasoning_effort or 0.0)
            if eff_num == 0.0:
                parts.append("<|content_text|>")

        return "".join(parts)
