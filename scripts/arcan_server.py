"""Multi-protocol HTTP API server for Arcan (OpenAI, llama.cpp, Ollama, Anthropic)."""

import argparse
import codecs
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from time import perf_counter, time
import uuid

import numpy as np

from inkling_tokenizer import InklingTokenizer
from run_inkling import DEFAULT_MODEL, GGUF_SOURCE, HIP_BIN, Decoder


def _cors_headers(handler: BaseHTTPRequestHandler):
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")


class InklingOutputSplitter:
    """Incrementally split Inkling2 control tags into reasoning, text content, and tool calls."""

    def __init__(self, initial_section: str = "content"):
        self.section = initial_section
        self.tool_name = ""
        self.buf = ""

    def feed_special(self, tag: str) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        if tag == "<|content_thinking|>":
            self.section = "reasoning"
        elif tag == "<|content_text|>":
            self.section = "content"
        elif tag == "<|content_invoke_tool_json|>":
            self.section = "tool_json"
            self.buf = ""
        elif tag.startswith("<|message_model|>"):
            self.section = "model_header"
            self.tool_name = tag[len("<|message_model|>"):]
        elif tag == "<|end_message|>":
            if self.section == "tool_json":
                events.append(("tool_json", self.buf))
                self.buf = ""
            self.section = "content"
        return events

    def feed_text(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        if self.section == "model_header":
            self.tool_name += text
            return []
        if self.section == "tool_json":
            self.buf += text
            return []
        kind = "reasoning" if self.section == "reasoning" else "content"
        return [(kind, text)]


def _sample_from_logits(
    logits: np.ndarray,
    recent_ids: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    repeat_penalty: float,
    rng: np.random.Generator,
) -> int:
    has_rep = (repeat_penalty != 1.0) and bool(recent_ids)
    scores = logits
    if has_rep:
        scores = logits.astype(np.float64, copy=True)
        seen = np.unique(np.asarray(recent_ids[-256:], dtype=np.int64))
        vals_rep = scores[seen]
        scores[seen] = np.where(vals_rep > 0.0, vals_rep / repeat_penalty, vals_rep * repeat_penalty)

    if temperature <= 0.0:
        return int(np.argmax(scores))

    temp = max(temperature, 1e-6)
    n_vocab = scores.size
    if has_rep:
        scores /= temp
    if 0 < top_k < n_vocab:
        idx = np.argpartition(scores, -top_k)[-top_k:]
        vals = scores[idx]
    else:
        idx = None
        vals = scores
    if not has_rep:
        vals = vals.astype(np.float64, copy=False) / temp

    vals = vals - np.max(vals)
    probs = np.exp(vals)
    probs /= np.sum(probs)

    if min_p > 0.0:
        if idx is None:
            idx = np.arange(n_vocab)
        thresh = min_p * float(np.max(probs))
        keep = probs >= thresh
        if np.any(keep):
            idx = idx[keep]
            probs = probs[keep]
            probs /= np.sum(probs)

    if 0.0 < top_p < 1.0 and probs.size > 1:
        fast_k = 1024
        used_fast = False
        if idx is None and probs.size > fast_k:
            part = np.argpartition(probs, -fast_k)[-fast_k:]
            sub_p = probs[part]
            sub_order = np.argsort(-sub_p)
            sorted_sub = sub_p[sub_order]
            cdf_sub = np.cumsum(sorted_sub)
            cutoff = int(np.searchsorted(cdf_sub, top_p, side="left")) + 1
            if cutoff < fast_k and np.all(sorted_sub[:cutoff] > sorted_sub[1:cutoff + 1]):
                idx = part[sub_order[:cutoff]]
                probs = sorted_sub[:cutoff]
                probs /= np.sum(probs)
                used_fast = True
        if not used_fast:
            if idx is None:
                idx = np.arange(n_vocab)
            order = np.argsort(-probs)
            sorted_p = probs[order]
            cdf = np.cumsum(sorted_p)
            cutoff = int(np.searchsorted(cdf, top_p, side="left")) + 1
            order = order[:max(1, cutoff)]
            idx = idx[order]
            probs = probs[order]
            probs /= np.sum(probs)
    elif idx is None:
        idx = np.arange(n_vocab)

    return int(rng.choice(idx, p=probs))


class ArcanEngine:
    """Thread-safe single-GPU engine wrapper with KV prefix caching."""

    def __init__(
        self,
        model_path: Path,
        context: int,
        prefill_batch: int,
        use_graph: bool,
        model_name: str,
        hip_bin: Path,
        gguf_source: Path | None,
        default_effort: float,
        kv_type: str | None = None,
    ):
        self.model_path = model_path.resolve()
        self.model_size_bytes = self.model_path.stat().st_size
        self.model_name = model_name
        self.context = context
        self.prefill_batch = prefill_batch
        self.default_effort = default_effort
        self.lock = threading.Lock()
        self.tokenizer = InklingTokenizer(self.model_path, gguf_source)
        self.decoder = Decoder(self.model_path, context, hip_bin, gguf_source, kv_type=kv_type)
        self.kv_type = self.decoder.kv_type
        self.decoder.use_graph(use_graph)
        self.decoder.use_prefill_matrix(True)
        self.cached_ids: list[int] = []
        self.cached_logits: np.ndarray | None = None
        self.cached_argmax: int | None = None
        self.requests_served = 0

    def close(self):
        self.decoder.close()

    def _prefill_with_cache(self, prompt_ids: list[int], need_logits: bool) -> tuple[float, int, int, np.ndarray | None, int | None]:
        """Prefill prompt reusing matching KV prefix when prompt strictly extends cached_ids."""
        if not prompt_ids:
            raise ValueError("Prompt produced 0 tokens")
        if len(prompt_ids) >= self.context:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds server context {self.context}")

        t0 = perf_counter()
        lcp = 0
        limit = min(len(self.cached_ids), len(prompt_ids))
        while lcp < limit and self.cached_ids[lcp] == prompt_ids[lcp]:
            lcp += 1

        if lcp == len(self.cached_ids) == len(prompt_ids):
            if need_logits and self.cached_logits is not None:
                return perf_counter() - t0, lcp, 0, self.cached_logits, int(np.argmax(self.cached_logits))
            if not need_logits and self.cached_argmax is not None:
                return perf_counter() - t0, lcp, 0, None, self.cached_argmax
            self.decoder.reset()
            self.cached_ids = []
            lcp = 0

        if len(self.cached_ids) > 0 and lcp == len(self.cached_ids) and len(prompt_ids) > lcp:
            suffix = prompt_ids[lcp:]
        else:
            if len(self.cached_ids) > 0 or self.decoder.position > 0:
                self.decoder.reset()
                self.cached_ids = []
            lcp = 0
            suffix = prompt_ids

        logits = self.decoder.prefill(suffix, batch=self.prefill_batch)
        if not np.isfinite(logits).all():
            raise FloatingPointError("nonfinite logits after prefill")
        argmax_id = int(np.argmax(logits))
        self.cached_ids = list(prompt_ids)
        self.cached_logits = logits
        self.cached_argmax = argmax_id
        return perf_counter() - t0, lcp, len(suffix), logits, argmax_id

    def generate_stream(self, prompt_ids: list[int], params: dict, initial_section: str = "content"):
        """Yield incremental generation chunks and final metrics under the engine lock."""
        max_tokens = int(params.get("max_tokens", 512))
        temperature = float(params.get("temperature", 0.0))
        top_k = int(params.get("top_k", 40))
        top_p = float(params.get("top_p", 0.95))
        min_p = float(params.get("min_p", 0.0))
        repeat_penalty = float(params.get("repeat_penalty", 1.0))
        stop_strs = [s for s in (params.get("stop") or []) if isinstance(s, str) and s]
        seed = params.get("seed")
        rng = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()
        need_logits = temperature > 0.0 or repeat_penalty != 1.0

        with self.lock:
            self.requests_served += 1
            avail = self.context - len(prompt_ids)
            if avail < 1:
                raise ValueError(f"Prompt length {len(prompt_ids)} leaves no room in context {self.context}")
            max_tokens = max(1, min(max_tokens, avail))

            pf_s, cached_n, eval_n, first_logits, first_argmax = self._prefill_with_cache(prompt_ids, need_logits)
            splitter = InklingOutputSplitter(initial_section=initial_section)
            utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            recent = list(prompt_ids[-256:])

            if need_logits:
                chosen = _sample_from_logits(first_logits, recent, temperature, top_k, top_p, min_p, repeat_penalty, rng)
            else:
                chosen = int(first_argmax)

            gen_start = perf_counter()
            emitted_ids: list[int] = []
            finish_reason = "length"
            full_raw = ""
            stop_tail = max((len(s) for s in stop_strs), default=0)

            for step_idx in range(max_tokens):
                if self.tokenizer.is_eog(chosen):
                    finish_reason = "stop"
                    break

                emitted_ids.append(chosen)
                recent.append(chosen)

                if self.tokenizer.is_special(chosen):
                    flushed = utf8_dec.decode(b"", final=True)
                    utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    tag = self.tokenizer.tokens[chosen]
                    events = splitter.feed_text(flushed) + splitter.feed_special(tag)
                else:
                    piece = utf8_dec.decode(self.tokenizer.piece_bytes(chosen), final=False)
                    full_raw += piece
                    if stop_strs and any(full_raw.endswith(s) or s in full_raw[-(len(piece) + stop_tail):] for s in stop_strs):
                        finish_reason = "stop"
                        for s in stop_strs:
                            pos = full_raw.find(s)
                            if pos != -1:
                                trim = len(full_raw) - pos
                                if trim <= len(piece):
                                    piece = piece[:len(piece) - trim]
                                    events = splitter.feed_text(piece)
                                else:
                                    events = []
                                break
                        else:
                            events = splitter.feed_text(piece)
                        for kind, txt in events:
                            yield {"event": "delta", "kind": kind, "text": txt}
                        break
                    events = splitter.feed_text(piece)

                for kind, txt in events:
                    yield {"event": "delta", "kind": kind, "text": txt}

                if step_idx + 1 >= max_tokens or self.decoder.position >= self.context:
                    break

                if need_logits:
                    next_logits, _ = self.decoder.step(chosen, logits=True)
                    if not np.isfinite(next_logits).all():
                        raise FloatingPointError("nonfinite logits during decode")
                    self.cached_ids.append(chosen)
                    self.cached_logits = next_logits
                    self.cached_argmax = int(np.argmax(next_logits))
                    chosen = _sample_from_logits(next_logits, recent, temperature, top_k, top_p, min_p, repeat_penalty, rng)
                else:
                    next_chosen = self.decoder.step_argmax(chosen)
                    self.cached_ids.append(chosen)
                    self.cached_logits = None
                    self.cached_argmax = int(next_chosen)
                    chosen = next_chosen

            tail = utf8_dec.decode(b"", final=True)
            if tail:
                for kind, txt in splitter.feed_text(tail):
                    yield {"event": "delta", "kind": kind, "text": txt}

            gen_s = max(perf_counter() - gen_start, 1e-9)
            yield {
                "event": "done",
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "prompt_cached": cached_n,
                "prompt_eval": eval_n,
                "completion_tokens": len(emitted_ids),
                "emitted_ids": emitted_ids,
                "prompt_s": pf_s,
                "gen_s": gen_s,
            }


def _extract_effort(payload: dict, default_effort: float) -> float:
    if "reasoning_effort" in payload and payload["reasoning_effort"] is not None:
        return payload["reasoning_effort"]
    if payload.get("think") is True:
        return "high"
    if payload.get("think") is False:
        return 0.0
    thinking = payload.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "enabled":
        return "high"
    return default_effort


def _format_openai_tool_calls(tool_jsons: list[str]) -> list[dict]:
    calls = []
    for raw in tool_jsons:
        try:
            obj = json.loads(raw)
            name = str(obj.get("name", ""))
            args = obj.get("args", {})
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False) if not isinstance(args, str) else args,
                },
            })
        except Exception:
            continue
    return calls


def _collect_full(engine: ArcanEngine, prompt_ids: list[int], params: dict, initial_section: str = "content") -> dict:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_jsons: list[str] = []
    done_info: dict = {}
    for item in engine.generate_stream(prompt_ids, params, initial_section=initial_section):
        if item["event"] == "delta":
            if item["kind"] == "content":
                content_parts.append(item["text"])
            elif item["kind"] == "reasoning":
                reasoning_parts.append(item["text"])
            elif item["kind"] == "tool_json":
                tool_jsons.append(item["text"])
        else:
            done_info = item
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_jsons": tool_jsons,
        **done_info,
    }


def make_handler(engine: ArcanEngine, api_key: str | None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            xkey = self.headers.get("x-api-key", "")
            if auth == f"Bearer {api_key}" or xkey == api_key:
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": {"message": "Invalid API key", "type": "auth_error"}})
            return False

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _send_json(self, status: int, obj: dict | list):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            _cors_headers(self)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _start_stream(self, content_type: str):
            self.send_response(HTTPStatus.OK)
            _cors_headers(self)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _write_sse(self, payload: dict | str, event_name: str | None = None):
            lines = []
            if event_name:
                lines.append(f"event: {event_name}\n")
            data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
            lines.append(f"data: {data}\n\n")
            self.wfile.write("".join(lines).encode("utf-8"))
            self.wfile.flush()

        def _write_ndjson(self, payload: dict):
            line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            _cors_headers(self)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, {
                    "status": "ok",
                    "kv_type": engine.kv_type,
                    "kv_cache": engine.decoder.kv_stats(),
                })
                return
            if not self._check_auth():
                return
            if path in ("/v1/models", "/models"):
                self._send_json(HTTPStatus.OK, {
                    "object": "list",
                    "data": [{
                        "id": engine.model_name,
                        "object": "model",
                        "created": int(time()),
                        "owned_by": "arcan",
                    }],
                })
            elif path == "/props":
                self._send_json(HTTPStatus.OK, {
                    "default_generation_settings": {
                        "id": 0,
                        "n_ctx": engine.context,
                        "n_predict": 512,
                        "model": engine.model_name,
                    },
                    "kv_type": engine.kv_type,
                    "kv_cache": engine.decoder.kv_stats(),
                    "total_slots": 1,
                    "chat_template": engine.tokenizer.chat_template,
                    "bos_token": "",
                    "eos_token": "<|content_model_end_sampling|>",
                })
            elif path == "/slots":
                self._send_json(HTTPStatus.OK, [{
                    "id": 0,
                    "n_ctx": engine.context,
                    "n_past": len(engine.cached_ids),
                    "is_processing": engine.lock.locked(),
                }])
            elif path == "/api/version":
                self._send_json(HTTPStatus.OK, {"version": "0.5.0-arcan"})
            elif path == "/api/tags":
                self._send_json(HTTPStatus.OK, {
                    "models": [{
                        "name": f"{engine.model_name}:latest",
                        "model": f"{engine.model_name}:latest",
                        "size": engine.model_size_bytes,
                        "details": {
                            "format": "gguf",
                            "family": "inkling2_loop",
                            "parameter_size": "30B-A1.8B",
                            "quantization_level": "IQ4_NL",
                        },
                    }]
                })
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET endpoint: {path}"})

        def do_POST(self):
            if not self._check_auth():
                return
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if path == "/v1/chat/completions":
                    self._handle_openai_chat(body)
                elif path == "/v1/completions":
                    self._handle_openai_completions(body)
                elif path == "/completion":
                    self._handle_llama_completion(body)
                elif path == "/tokenize":
                    text = str(body.get("content", ""))
                    add_sp = bool(body.get("add_special", True))
                    ids = engine.tokenizer.encode(text, parse_special=add_sp)
                    if body.get("with_pieces"):
                        self._send_json(HTTPStatus.OK, {
                            "tokens": [{"id": tid, "piece": engine.tokenizer.tokens[tid]} for tid in ids]
                        })
                    else:
                        self._send_json(HTTPStatus.OK, {"tokens": ids})
                elif path == "/detokenize":
                    ids = [int(t) for t in (body.get("tokens") or [])]
                    self._send_json(HTTPStatus.OK, {"content": engine.tokenizer.decode(ids, skip_special_tokens=False)})
                elif path == "/apply-template":
                    prompt = engine.tokenizer.apply_chat_template(
                        body.get("messages") or [],
                        tools=body.get("tools"),
                        reasoning_effort=_extract_effort(body, engine.default_effort),
                        add_generation_prompt=bool(body.get("add_generation_prompt", True)),
                    )
                    self._send_json(HTTPStatus.OK, {"prompt": prompt})
                elif path == "/api/show":
                    self._send_json(HTTPStatus.OK, {
                        "modelfile": f"FROM {engine.model_name}",
                        "parameters": f"num_ctx {engine.context}",
                        "template": engine.tokenizer.chat_template,
                        "details": {
                            "format": "gguf",
                            "family": "inkling2_loop",
                            "quantization_level": "IQ4_NL",
                        },
                    })
                elif path == "/api/chat":
                    self._handle_ollama_chat(body)
                elif path == "/api/generate":
                    self._handle_ollama_generate(body)
                elif path == "/v1/messages":
                    self._handle_anthropic_messages(body)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST endpoint: {path}"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc), "type": "server_error"}})

        def _gen_params(self, body: dict, default_max: int = 512) -> dict:
            opts = body.get("options") if isinstance(body.get("options"), dict) else {}
            stop = body.get("stop") or body.get("stop_sequences") or opts.get("stop")
            if isinstance(stop, str):
                stop = [stop]
            return {
                "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens") or body.get("n_predict") or opts.get("num_predict") or default_max,
                "temperature": body.get("temperature") if body.get("temperature") is not None else opts.get("temperature", 0.0),
                "top_k": body.get("top_k") if body.get("top_k") is not None else opts.get("top_k", 40),
                "top_p": body.get("top_p") if body.get("top_p") is not None else opts.get("top_p", 0.95),
                "min_p": body.get("min_p") if body.get("min_p") is not None else opts.get("min_p", 0.0),
                "repeat_penalty": body.get("repeat_penalty") if body.get("repeat_penalty") is not None else opts.get("repeat_penalty", 1.0),
                "stop": stop,
                "seed": body.get("seed") if body.get("seed") is not None else opts.get("seed"),
            }

        def _handle_openai_chat(self, body: dict):
            messages = body.get("messages") or []
            tools = body.get("tools")
            effort = _extract_effort(body, engine.default_effort)
            eff_num = 0.0 if effort == 0.0 or effort == "none" else 0.9
            prompt_text = engine.tokenizer.apply_chat_template(
                messages, tools=tools, reasoning_effort=effort, add_generation_prompt=True
            )
            prompt_ids = engine.tokenizer.encode(prompt_text, parse_special=True)
            params = self._gen_params(body)
            init_sec = "content" if eff_num == 0.0 else "reasoning"
            model_id = body.get("model") or engine.model_name
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time())

            if body.get("stream"):
                self._start_stream("text/event-stream; charset=utf-8")
                self._write_sse({
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                })
                done_info = {}
                tool_jsons = []
                for item in engine.generate_stream(prompt_ids, params, initial_section=init_sec):
                    if item["event"] == "delta":
                        if item["kind"] == "tool_json":
                            tool_jsons.append(item["text"])
                        else:
                            delta_key = "reasoning_content" if item["kind"] == "reasoning" else "content"
                            self._write_sse({
                                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                "choices": [{"index": 0, "delta": {delta_key: item["text"]}, "finish_reason": None}],
                            })
                    else:
                        done_info = item
                tcalls = _format_openai_tool_calls(tool_jsons)
                if tcalls:
                    for idx, tc in enumerate(tcalls):
                        tc["index"] = idx
                    self._write_sse({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {"tool_calls": tcalls}, "finish_reason": None}],
                    })
                fin = "tool_calls" if tcalls else done_info.get("finish_reason", "stop")
                final_chunk = {
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                }
                if isinstance(body.get("stream_options"), dict) and body["stream_options"].get("include_usage"):
                    pt = done_info.get("prompt_tokens", 0)
                    ct = done_info.get("completion_tokens", 0)
                    final_chunk["usage"] = {
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "total_tokens": pt + ct,
                        "prompt_tokens_details": {"cached_tokens": done_info.get("prompt_cached", 0)},
                    }
                self._write_sse(final_chunk)
                self._write_sse("[DONE]")
                return

            res = _collect_full(engine, prompt_ids, params, initial_section=init_sec)
            msg_obj: dict = {"role": "assistant", "content": res["content"]}
            if res["reasoning"]:
                msg_obj["reasoning_content"] = res["reasoning"]
            tcalls = _format_openai_tool_calls(res["tool_jsons"])
            if tcalls:
                msg_obj["tool_calls"] = tcalls
            fin = "tool_calls" if tcalls else res.get("finish_reason", "stop")
            pt, ct = res["prompt_tokens"], res["completion_tokens"]
            self._send_json(HTTPStatus.OK, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "prompt_tokens_details": {"cached_tokens": res["prompt_cached"]},
                },
                "timings": {
                    "prompt_n": res["prompt_eval"],
                    "prompt_ms": round(res["prompt_s"] * 1000.0, 2),
                    "predicted_n": ct,
                    "predicted_ms": round(res["gen_s"] * 1000.0, 2),
                    "predicted_per_second": round(ct / res["gen_s"], 2) if ct else 0.0,
                },
            })

        def _handle_openai_completions(self, body: dict):
            prompt = body.get("prompt", "")
            if isinstance(prompt, list):
                prompt = str(prompt[0]) if prompt else ""
            prompt_ids = engine.tokenizer.encode(str(prompt), parse_special=True)
            params = self._gen_params(body)
            model_id = body.get("model") or engine.model_name
            req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
            created = int(time())

            if body.get("stream"):
                self._start_stream("text/event-stream; charset=utf-8")
                done_info = {}
                for item in engine.generate_stream(prompt_ids, params):
                    if item["event"] == "delta" and item["kind"] != "tool_json":
                        self._write_sse({
                            "id": req_id, "object": "text_completion", "created": created, "model": model_id,
                            "choices": [{"index": 0, "text": item["text"], "finish_reason": None}],
                        })
                    elif item["event"] == "done":
                        done_info = item
                self._write_sse({
                    "id": req_id, "object": "text_completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "text": "", "finish_reason": done_info.get("finish_reason", "stop")}],
                })
                self._write_sse("[DONE]")
                return

            res = _collect_full(engine, prompt_ids, params)
            pt, ct = res["prompt_tokens"], res["completion_tokens"]
            self._send_json(HTTPStatus.OK, {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "text": res["content"], "finish_reason": res.get("finish_reason", "stop")}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            })

        def _handle_llama_completion(self, body: dict):
            prompt = str(body.get("prompt", ""))
            prompt_ids = engine.tokenizer.encode(prompt, parse_special=True)
            params = self._gen_params(body)
            if body.get("stream"):
                self._start_stream("text/event-stream; charset=utf-8")
                for item in engine.generate_stream(prompt_ids, params):
                    if item["event"] == "delta" and item["kind"] != "tool_json":
                        self._write_sse({"content": item["text"], "stop": False})
                    elif item["event"] == "done":
                        self._write_sse({
                            "content": "",
                            "stop": True,
                            "tokens_evaluated": item["prompt_tokens"],
                            "tokens_predicted": item["completion_tokens"],
                            "timings": {
                                "prompt_n": item["prompt_eval"],
                                "prompt_ms": round(item["prompt_s"] * 1000.0, 2),
                                "predicted_n": item["completion_tokens"],
                                "predicted_ms": round(item["gen_s"] * 1000.0, 2),
                                "predicted_per_second": round(item["completion_tokens"] / item["gen_s"], 2),
                            },
                        })
                return

            res = _collect_full(engine, prompt_ids, params)
            self._send_json(HTTPStatus.OK, {
                "content": res["content"],
                "stop": True,
                "model": engine.model_name,
                "tokens_evaluated": res["prompt_tokens"],
                "tokens_predicted": res["completion_tokens"],
                "timings": {
                    "prompt_n": res["prompt_eval"],
                    "prompt_ms": round(res["prompt_s"] * 1000.0, 2),
                    "predicted_n": res["completion_tokens"],
                    "predicted_ms": round(res["gen_s"] * 1000.0, 2),
                    "predicted_per_second": round(res["completion_tokens"] / res["gen_s"], 2),
                },
            })

        def _handle_ollama_chat(self, body: dict):
            messages = body.get("messages") or []
            effort = _extract_effort(body, engine.default_effort)
            eff_num = 0.0 if effort == 0.0 or effort == "none" else 0.9
            init_sec = "content" if eff_num == 0.0 else "reasoning"
            prompt_text = engine.tokenizer.apply_chat_template(
                messages, tools=body.get("tools"), reasoning_effort=effort, add_generation_prompt=True
            )
            prompt_ids = engine.tokenizer.encode(prompt_text, parse_special=True)
            params = self._gen_params(body)
            model_id = body.get("model") or f"{engine.model_name}:latest"
            stream = bool(body.get("stream", True))

            if stream:
                self._start_stream("application/x-ndjson")
                for item in engine.generate_stream(prompt_ids, params, initial_section=init_sec):
                    if item["event"] == "delta" and item["kind"] != "tool_json":
                        key = "thinking" if item["kind"] == "reasoning" else "content"
                        self._write_ndjson({
                            "model": model_id,
                            "created_at": "",
                            "message": {"role": "assistant", key: item["text"]},
                            "done": False,
                        })
                    elif item["event"] == "done":
                        self._write_ndjson({
                            "model": model_id,
                            "created_at": "",
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": item["finish_reason"],
                            "total_duration": int((item["prompt_s"] + item["gen_s"]) * 1e9),
                            "prompt_eval_count": item["prompt_tokens"],
                            "prompt_eval_duration": int(item["prompt_s"] * 1e9),
                            "eval_count": item["completion_tokens"],
                            "eval_duration": int(item["gen_s"] * 1e9),
                        })
                return

            res = _collect_full(engine, prompt_ids, params, initial_section=init_sec)
            msg = {"role": "assistant", "content": res["content"]}
            if res["reasoning"]:
                msg["thinking"] = res["reasoning"]
            self._send_json(HTTPStatus.OK, {
                "model": model_id,
                "created_at": "",
                "message": msg,
                "done": True,
                "done_reason": res["finish_reason"],
                "total_duration": int((res["prompt_s"] + res["gen_s"]) * 1e9),
                "prompt_eval_count": res["prompt_tokens"],
                "prompt_eval_duration": int(res["prompt_s"] * 1e9),
                "eval_count": res["completion_tokens"],
                "eval_duration": int(res["gen_s"] * 1e9),
            })

        def _handle_ollama_generate(self, body: dict):
            prompt = str(body.get("prompt", ""))
            if not body.get("raw", False):
                msgs = []
                if body.get("system"):
                    msgs.append({"role": "system", "content": str(body["system"])})
                msgs.append({"role": "user", "content": prompt})
                prompt = engine.tokenizer.apply_chat_template(msgs, reasoning_effort=engine.default_effort, add_generation_prompt=True)
            prompt_ids = engine.tokenizer.encode(prompt, parse_special=True)
            params = self._gen_params(body)
            model_id = body.get("model") or f"{engine.model_name}:latest"
            stream = bool(body.get("stream", True))

            if stream:
                self._start_stream("application/x-ndjson")
                for item in engine.generate_stream(prompt_ids, params):
                    if item["event"] == "delta" and item["kind"] != "tool_json":
                        self._write_ndjson({"model": model_id, "created_at": "", "response": item["text"], "done": False})
                    elif item["event"] == "done":
                        self._write_ndjson({
                            "model": model_id,
                            "created_at": "",
                            "response": "",
                            "done": True,
                            "done_reason": item["finish_reason"],
                            "total_duration": int((item["prompt_s"] + item["gen_s"]) * 1e9),
                            "prompt_eval_count": item["prompt_tokens"],
                            "eval_count": item["completion_tokens"],
                            "eval_duration": int(item["gen_s"] * 1e9),
                        })
                return

            res = _collect_full(engine, prompt_ids, params)
            self._send_json(HTTPStatus.OK, {
                "model": model_id,
                "created_at": "",
                "response": res["content"],
                "done": True,
                "done_reason": res["finish_reason"],
                "total_duration": int((res["prompt_s"] + res["gen_s"]) * 1e9),
                "prompt_eval_count": res["prompt_tokens"],
                "eval_count": res["completion_tokens"],
                "eval_duration": int(res["gen_s"] * 1e9),
            })

        def _handle_anthropic_messages(self, body: dict):
            oai_msgs = []
            sys_val = body.get("system")
            if isinstance(sys_val, str) and sys_val:
                oai_msgs.append({"role": "system", "content": sys_val})
            elif isinstance(sys_val, list):
                txt = "\n".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
                if txt:
                    oai_msgs.append({"role": "system", "content": txt})

            for m in body.get("messages") or []:
                role = m.get("role", "user")
                c = m.get("content")
                if isinstance(c, str):
                    oai_msgs.append({"role": role, "content": c})
                elif isinstance(c, list):
                    texts = [b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"]
                    if texts:
                        oai_msgs.append({"role": role, "content": "\n".join(texts)})

            effort = _extract_effort(body, engine.default_effort)
            eff_num = 0.0 if effort == 0.0 or effort == "none" else 0.9
            init_sec = "content" if eff_num == 0.0 else "reasoning"
            prompt_text = engine.tokenizer.apply_chat_template(
                oai_msgs, tools=body.get("tools"), reasoning_effort=effort, add_generation_prompt=True
            )
            prompt_ids = engine.tokenizer.encode(prompt_text, parse_special=True)
            params = self._gen_params(body, default_max=int(body.get("max_tokens", 1024)))
            model_id = body.get("model") or engine.model_name
            msg_id = f"msg_{uuid.uuid4().hex[:16]}"

            if body.get("stream"):
                self._start_stream("text/event-stream; charset=utf-8")
                self._write_sse({
                    "type": "message_start",
                    "message": {
                        "id": msg_id, "type": "message", "role": "assistant", "content": [],
                        "model": model_id, "stop_reason": None, "stop_sequence": None,
                        "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                    },
                }, event_name="message_start")
                self._write_sse(
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    event_name="content_block_start",
                )
                done_info = {}
                for item in engine.generate_stream(prompt_ids, params, initial_section=init_sec):
                    if item["event"] == "delta" and item["kind"] == "content":
                        self._write_sse({
                            "type": "content_block_delta", "index": 0,
                            "delta": {"type": "text_delta", "text": item["text"]},
                        }, event_name="content_block_delta")
                    elif item["event"] == "done":
                        done_info = item
                self._write_sse({"type": "content_block_stop", "index": 0}, event_name="content_block_stop")
                stop_reason = "max_tokens" if done_info.get("finish_reason") == "length" else "end_turn"
                self._write_sse({
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": done_info.get("completion_tokens", 0)},
                }, event_name="message_delta")
                self._write_sse({"type": "message_stop"}, event_name="message_stop")
                return

            res = _collect_full(engine, prompt_ids, params, initial_section=init_sec)
            blocks = []
            if res["reasoning"]:
                blocks.append({"type": "thinking", "thinking": res["reasoning"]})
            blocks.append({"type": "text", "text": res["content"]})
            stop_reason = "max_tokens" if res.get("finish_reason") == "length" else "end_turn"
            self._send_json(HTTPStatus.OK, {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_id,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": res["prompt_tokens"],
                    "output_tokens": res["completion_tokens"],
                },
            })

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--kv-type", choices=("q8", "q4"), default=None,
                        help="KV cache quantization for global layers (default: q8, or INKLING_KV_TYPE)")
    parser.add_argument("--prefill-batch", type=int, choices=range(1, 2049), default=2048, metavar="1..2048")
    parser.add_argument("--hip-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--api-key", default=os.environ.get("ARCAN_API_KEY"))
    parser.add_argument("--reasoning-effort", type=float, default=0.0)
    parser.add_argument("--hip-bin", type=Path, default=HIP_BIN)
    parser.add_argument("--gguf-source", type=Path, default=GGUF_SOURCE)
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")

    model_name = args.model_name or args.model.stem
    print(f"Loading Arcan engine ({args.model}, ctx={args.context}, kv={args.kv_type or 'env/q8'})...", flush=True)
    t0 = perf_counter()
    engine = ArcanEngine(
        args.model,
        context=args.context,
        prefill_batch=args.prefill_batch,
        use_graph=args.hip_graph,
        model_name=model_name,
        hip_bin=args.hip_bin,
        gguf_source=args.gguf_source,
        default_effort=args.reasoning_effort,
        kv_type=args.kv_type,
    )
    print(f"Arcan ready in {perf_counter() - t0:.2f} s. Listening on http://{args.host}:{args.port}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.api_key))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
