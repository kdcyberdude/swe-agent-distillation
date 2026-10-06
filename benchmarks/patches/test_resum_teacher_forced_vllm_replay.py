"""CPU-only checks; no request reaches the BF16 server."""

import io
import json
import unittest
from unittest.mock import patch

import resum_teacher_forced_vllm_replay as replay


class ReplayTest(unittest.TestCase):
    def test_saved_targets_and_bounds(self):
        rows = replay.load_targets(replay.DEFAULT_SOURCE_ROOT)
        self.assertEqual([(r["seed"], r["segment_index"], r["position"], r["token_id"])
                          for r in rows], [(44, 0, 1157, 2430), (42, 35, 23127, 1138),
                                           (42, 40, 2475, 528)])
        self.assertEqual([len(r["prompt_ids"]) for r in rows], [1158, 23128, 2476])
        self.assertEqual([r["old_sampled_logprob"] for r in rows],
                         [-0.9755447506904602, -4.583387851715088,
                          -2.4895124435424805])
        self.assertEqual(rows[0]["rollout_id"], replay.TARGETS[0][3])
        self.assertEqual(rows[1]["rollout_id"], replay.TARGETS[1][3])
        for row in rows:
            self.assertEqual(row["prompt_ids"][row["position"]], row["token_id"])
            body = replay.request_body(row["prompt_ids"], "gemma-4-31b-it")
            self.assertEqual((body["max_tokens"], body["prompt_logprobs"], body["top_k"]),
                             (1, 0, 0))
        with self.assertRaises(ValueError):
            replay.request_body([1] * 32768, "gemma-4-31b-it")

    def test_mocked_response_and_exact_id_guard(self):
        ids = [2, 10, 11]
        response = {"model": "gemma-4-31b-it", "usage": {"prompt_tokens": 3}, "choices": [{
            "prompt_token_ids": ids, "token_ids": [12],
            "logprobs": {"token_logprobs": [None, -0.1, -1.25, -0.3]}}]}
        target = {"prompt_ids": ids, "position": 2}
        class FakeStream:
            def __enter__(self):
                return io.BytesIO(json.dumps(response).encode())
            def __exit__(self, *_):
                return False
        with patch.object(replay, "urlopen", return_value=FakeStream()) as opened:
            self.assertEqual(replay.replay_one(target,
                             url="http://127.0.0.1:8020/v1/completions",
                             model="gemma-4-31b-it"), -1.25)
        body = json.loads(opened.call_args.args[0].data)
        self.assertEqual(body["prompt"], ids)
        response["choices"][0]["prompt_token_ids"] = [2, 10, 99]
        with self.assertRaisesRegex(ValueError, "exact saved prompt"):
            replay.parse_response(response, ids, 2, "gemma-4-31b-it")


if __name__ == "__main__":
    unittest.main()
