import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from arcan_server import ArcanEngine, _sample_from_logits


class RepeatPenaltyTests(unittest.TestCase):
    def test_greedy_penalizes_seen_positive_and_negative_logits(self):
        for values in ([10.0, 9.0], [-1.0, -1.5]):
            with self.subTest(values=values):
                logits = np.array(values, dtype=np.float32)
                chosen = _sample_from_logits(logits, [0, 0], 0.0, 40, 0.95, 0.0, 2.0,
                                             np.random.default_rng(0))
                self.assertEqual(chosen, 1)
                np.testing.assert_array_equal(logits, values)

    def test_greedy_ignores_history_outside_last_256_tokens(self):
        chosen = _sample_from_logits(np.array([10.0, 9.0, 0.0]), [0] + [2] * 256,
                                     0.0, 40, 0.95, 0.0, 2.0, np.random.default_rng(0))
        self.assertEqual(chosen, 0)

    def test_sampled_top_k_uses_penalized_logits(self):
        chosen = _sample_from_logits(np.array([10.0, 9.0]), [0], 0.7, 1, 0.95, 0.0,
                                     2.0, np.random.default_rng(0))
        self.assertEqual(chosen, 1)

    def test_stream_applies_penalty_to_prefill_and_decode(self):
        engine = ArcanEngine.__new__(ArcanEngine)
        engine.context = 8
        engine.requests_served = 0
        engine.lock = threading.Lock()
        engine.cached_ids = [0]
        first = np.array([10.0, 9.0, 8.0], dtype=np.float32)
        second = np.array([1.0, 10.0, 9.0], dtype=np.float32)
        engine._prefill_with_cache = Mock(return_value=(0.0, 0, 1, first, 0))
        engine.decoder = SimpleNamespace(position=1, step=Mock(return_value=(second, None)))
        engine.tokenizer = SimpleNamespace(
            is_eog=lambda token: False,
            is_special=lambda token: False,
            piece_bytes=lambda token: str(token).encode(),
        )
        events = list(engine.generate_stream([0], {"max_tokens": 2, "repeat_penalty": 2.0}))

        self.assertEqual(events[-1]["emitted_ids"], [1, 2])
        engine._prefill_with_cache.assert_called_once_with([0], True)
        engine.decoder.step.assert_called_once_with(1, logits=True)


class DFlash2ServerTests(unittest.TestCase):
    def _make_draft_engine(self, chunks_by_call, wait_after_chunk=None):
        tokens = ["a", "b", "END", "c", "<|eos|>"]
        calls = {"n": 0, "prefill_suffixes": [], "cancelled": False}

        class FakeDecoder:
            def __init__(self):
                self.position = 0

            def reset(self):
                self.position = 0

        dec = FakeDecoder()

        class FakeDraft:
            def __init__(self):
                self.ctx_len = 0
                self.draft_dir = "mock_draft"
                self.weight_quant = "q8"
                self.cb_quant = "bf16"
                self.use_q4_head = False

            def reset(self):
                self.ctx_len = 0

            def prefill_aux_and_ingest(self, suffix, batch=2048):
                calls["prefill_suffixes"].append(list(suffix))
                dec.position += len(suffix)
                self.ctx_len += len(suffix)
                return np.array([1.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float32)

            def generate_speculative(self, prompt_tokens, on_tokens=None, cancel_event=None, **kwargs):
                idx = calls["n"]
                calls["n"] += 1
                committed = list(prompt_tokens)
                emitted = []
                for ci, chunk in enumerate(chunks_by_call[idx]):
                    if cancel_event is not None and cancel_event.is_set():
                        calls["cancelled"] = True
                        break
                    emitted.extend(chunk)
                    non_eog = [t for t in chunk if t != 4]
                    committed.extend(non_eog)
                    dec.position = len(committed)
                    self.ctx_len = len(committed)
                    if on_tokens is not None and on_tokens(chunk) is False:
                        calls["cancelled"] = True
                        break
                    if wait_after_chunk == (idx, ci) and cancel_event is not None:
                        cancel_event.wait(timeout=1.0)
                if cancel_event is not None and cancel_event.is_set():
                    calls["cancelled"] = True
                return {
                    "tokens": emitted,
                    "committed_tokens": committed,
                    "steps": 2,
                    "tau": 4.5,
                    "acc_rate_pct": 75.0,
                }

        engine = ArcanEngine.__new__(ArcanEngine)
        engine.context = 64
        engine.prefill_batch = 128
        engine.requests_served = 0
        engine.lock = threading.Lock()
        engine.cached_ids = []
        engine.cached_logits = None
        engine.cached_argmax = None
        engine.decoder = dec
        engine.draft = FakeDraft()
        engine.stop_ids = {4}
        engine.tokenizer = SimpleNamespace(
            tokens=tokens,
            is_eog=lambda t: t == 4,
            is_special=lambda t: False,
            piece_bytes=lambda t: tokens[t].encode(),
        )
        return engine, calls

    def test_draft_multiturn_prefix_cache_and_spec_metrics(self):
        engine, calls = self._make_draft_engine([[[0], [1, 4]], [[3, 4]]])
        ev1 = list(engine.generate_stream([0, 1], {"max_tokens": 8}))
        self.assertEqual("".join(e["text"] for e in ev1 if e["event"] == "delta"), "ab")
        self.assertEqual(ev1[-1]["prompt_cached"], 0)
        self.assertEqual(ev1[-1]["speculative_tau"], 4.5)
        self.assertEqual(engine.cached_ids, [0, 1, 0, 1])

        ev2 = list(engine.generate_stream([0, 1, 0, 1, 3], {"max_tokens": 8}))
        self.assertEqual("".join(e["text"] for e in ev2 if e["event"] == "delta"), "c")
        self.assertEqual(ev2[-1]["prompt_cached"], 4)
        self.assertEqual(ev2[-1]["prompt_eval"], 1)
        self.assertEqual(calls["prefill_suffixes"], [[0, 1], [3]])

    def test_draft_stop_string_and_client_abort_release_lock(self):
        engine, calls = self._make_draft_engine([[[0], [2, 3], [1]], [[0], [1], [3]]], wait_after_chunk=(0, 1))
        ev1 = list(engine.generate_stream([0], {"max_tokens": 8, "stop": ["END"]}))
        self.assertEqual("".join(e["text"] for e in ev1 if e["event"] == "delta"), "a")
        self.assertEqual(ev1[-1]["finish_reason"], "stop")
        self.assertTrue(calls["cancelled"])
        self.assertFalse(engine.lock.locked())

        gen = engine.generate_stream([1], {"max_tokens": 8})
        first = next(gen)
        self.assertEqual(first["text"], "a")
        gen.close()
        self.assertFalse(engine.lock.locked())


if __name__ == "__main__":
    unittest.main()

