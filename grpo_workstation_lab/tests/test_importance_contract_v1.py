"""Pure CPU fixtures for the separate IMPORTANCE_V1 reference."""
import math
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import importance_contract_v1 as contract

H = "a" * 64


def token(role, b=None, p=None, token_id=42):
    return {"token_id": token_id, "role": role, "action_mask": role in contract.TRAINABLE_ROLES,
            "behavior_sample_logprob": b, "raw_model_logprob": b, "target_logprob": p}


def fixture(rewards=(True, False, True, False, False, False), counts=(3, 11, 2, 3, 4, 5)):
    episodes = []
    for i, (reward, count) in enumerate(zip(rewards, counts)):
        tokens = [token("prompt", token_id=1), token("tool", token_id=2),
                  token("summary_copy", token_id=3)]
        tokens += [token("actor", -2.0, -2.0, 10 + j) for j in range(count)]
        if i == 0:
            tokens += [token("summary_generated", token_id=99)]
        episodes.append({"rollout_id": f"rollout-{i}", "behavior_policy_version": "serve-A",
                         "reset_receipt_sha256": H, "grader_receipt_sha256": H,
                         "reward": reward,
                         "segments": [{"segment_id": "call-0", "original_context_sha256": H,
                                       "token_capture_sha256": H, "tokens": tokens}]})
    return {"schema_version": 1, "contract_sha256": contract.CONTRACT_SHA256, "group_size": 6, "selective_retry_count": 0, "task_number": 5, "instance_id": "fastapi_14301",
            "same_incident_equivalent_initial_states": True,
            "behavior_policy_version": "serve-A", "target_policy_version": "learner-B",
            "capture_sha256": H, "behavior_density_attestation_sha256": H,
            "target_context_attestation_sha256": H,
            "sampling": {"temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0,
                         "penalties": False, "forced_trace": False,
                         "raw_equals_sample_probability": True}, "episodes": episodes}


class ContractTest(unittest.TestCase):
    def test_equal_episode_weight_and_masked_tokens(self):
        group = fixture()
        result = contract.evaluate(group)
        self.assertTrue(result["ratio_screen_pass"])
        self.assertFalse(result["optimizer_admitted"])
        self.assertEqual(result["action_count"], 28)
        self.assertEqual(result["episodes"][0]["action_count"], 3)
        self.assertAlmostEqual(result["loss"], 0)
        group["episodes"][0]["segments"][0]["tokens"][3]["target_logprob"] = -1.9
        result = contract.evaluate(group)
        advantage = result["episodes"][0]["advantage"]
        self.assertAlmostEqual(result["loss"], -(math.exp(.1) - 1) * advantage / (6 * 3))
        self.assertEqual(result["episodes"][0]["normalized_token_ess_descriptive"] <= 1, True)

    def test_clipping_both_advantage_signs_and_support_screen(self):
        group = fixture(counts=(11, 11, 2, 3, 4, 5))
        group["episodes"][0]["segments"][0]["tokens"][3]["target_logprob"] = -2 + math.log(1.4)
        group["episodes"][1]["segments"][0]["tokens"][3]["target_logprob"] = -2 + math.log(.6)
        result = contract.evaluate(group)
        self.assertTrue(result["ratio_screen_pass"])
        self.assertEqual([e["clipped_gradient_count"] for e in result["episodes"][:2]], [1, 1])
        self.assertEqual([e["outside_clip_count"] for e in result["episodes"][:2]], [1, 1])
        self.assertAlmostEqual(result["episodes"][0]["episode_loss"],
                               -result["episodes"][0]["advantage"] * (10 + 1.2) / 11)
        group["episodes"][0]["segments"][0]["tokens"][4]["target_logprob"] = -1
        rejected = contract.evaluate(group)
        self.assertFalse(rejected["ratio_screen_pass"])
        self.assertTrue(any("ln 2" in reason for reason in rejected["rejection_reasons"]))

    def test_segment_split_invariance_and_generated_summary_once(self):
        group = fixture()
        original = contract.evaluate(group)
        tokens = group["episodes"][0]["segments"][0]["tokens"]
        group["episodes"][0]["segments"] = [
            {"segment_id": "call-0", "original_context_sha256": H, "token_capture_sha256": H,
             "tokens": tokens[:5]},
            {"segment_id": "call-1", "original_context_sha256": H, "token_capture_sha256": H,
             "tokens": tokens[5:]}]
        split = contract.evaluate(group)
        self.assertEqual(original["loss"], split["loss"])
        self.assertEqual(original["episodes"], split["episodes"])
        self.assertEqual(sum(t["role"] == "summary_generated" for s in group["episodes"][0]["segments"]
                             for t in s["tokens"]), 1)

    def test_zero_variance_is_no_update(self):
        result = contract.evaluate(fixture(rewards=(True,) * 6))
        self.assertEqual(result["loss"], 0)
        self.assertTrue(result["zero_variance_no_update"])
        self.assertFalse(result["ratio_screen_pass"])
        self.assertEqual([e["advantage"] for e in result["episodes"]], [0] * 6)

    def test_bad_metadata_mask_or_probability_rejects(self):
        mutations = [
            lambda g: g.update(contract_sha256=H),
            lambda g: g.update(target_policy_version="serve-A"),
            lambda g: g.update(group_size=5),
            lambda g: g.update(selective_retry_count=1),
            lambda g: g["episodes"][0]["segments"][0]["tokens"][0].update(role=[]),
            lambda g: g["sampling"].update(forced_trace=True),
            lambda g: g["episodes"][1].update(behavior_policy_version="serve-C"),
            lambda g: g["episodes"][0]["segments"][0]["tokens"][0].update(action_mask=True),
            lambda g: g["episodes"][0]["segments"][0]["tokens"][3].update(behavior_sample_logprob=float("-inf")),
            lambda g: g["episodes"][0]["segments"][0]["tokens"][3].update(raw_model_logprob=-1.8),
            lambda g: g["episodes"][0]["segments"][0]["tokens"][1].update(target_logprob=-2),
            lambda g: g.update(behavior_density_attestation_sha256="missing"),
            lambda g: g["episodes"][1].update(rollout_id="rollout-0"),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                group = fixture()
                mutate(group)
                with self.assertRaises(ValueError):
                    contract.evaluate(group)

    def test_local_contract_byte_change_rejects_even_with_correct_claim(self):
        with mock.patch.object(contract.CONTRACT_PATH.__class__, "read_bytes", return_value=b"forged"):
            with self.assertRaisesRegex(ValueError, "local contract bytes changed"):
                contract.evaluate(fixture())

    def test_numerical_clamp_is_diagnostic_rejection(self):
        group = fixture()
        row = group["episodes"][0]["segments"][0]["tokens"][3]
        row["behavior_sample_logprob"] = -1000
        row["raw_model_logprob"] = -1000
        row["target_logprob"] = 0
        result = contract.evaluate(group)
        self.assertFalse(result["ratio_screen_pass"])
        self.assertAlmostEqual(result["episodes"][0]["ratio_max"], math.exp(20))
        self.assertAlmostEqual(result["episodes"][0]["normalized_token_ess_descriptive"], 1 / 3)
        self.assertTrue(math.isfinite(result["loss"]))


if __name__ == "__main__":
    unittest.main()
