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


if __name__ == "__main__":
    unittest.main()

