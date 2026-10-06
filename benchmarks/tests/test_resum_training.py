"""Small CPU checks for segmented GRPO arithmetic and selected-token gradients."""

import math
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resum_training import (Rollout, Segment, clipped_grpo_loss, rollout_advantages,
                            segment_schedule, selected_logprobs, load_rollouts,
                            make_policy, materialize_nonpersistent_buffers,
                            compaction_denominators, request_compaction_map,
                            verify_adapter_manifest, _file_sha256, BASE,
                            FLEX_KERNEL_OPTIONS, real_parity_config, parity_metrics,
                            attention_parity_preflight, host_available_gib,
                            measured_save_on_cpu, base_checkpoint_sha256,
                            require_base_checkpoint)


def segment(mask):
    return Segment.from_dict({
        "input_ids": [2, 10, 11, 12, 13],
        "action_mask": mask,
        "old_logprobs": [-0.5 if x else None for x in mask],
    })


def rollout(task, number, reward, segments):
    return Rollout(task, str(number), "base", "gemma-4-31b-it", "bf16",
                   "base-revision", "a" * 64, reward, "held_out_tests", tuple(segments))


class TrainingArithmeticTests(unittest.TestCase):
    def test_measured_offload_preserves_cpu_gradient_and_checks_host_guard(self):
        self.assertGreater(host_available_gib(), 0)
        x = torch.tensor([2.0, -3.0], requires_grad=True)
        stats = {}
        with measured_save_on_cpu(stats, min_host_available_gib=0):
            loss = x.square().sum()
        loss.backward()
        self.assertTrue(torch.equal(x.grad, torch.tensor([4.0, -6.0])))
        self.assertEqual(stats["cuda_bytes"], 0)
        self.assertEqual(stats["cuda_tensors"], 0)
        with self.assertRaisesRegex(RuntimeError, "MemAvailable"):
            with measured_save_on_cpu({}, min_host_available_gib=1e9):
                pass

    def test_advantage_belongs_to_original_rollout_not_segments(self):
        one = segment([0, 0, 1, 1, 0])
        samples = [rollout("issue", 0, 1, [one, one, one]),
                   rollout("issue", 1, 0, [one]),
                   rollout("issue", 2, 0, [one]),
                   rollout("issue", 3, 0, [one])]
        values = rollout_advantages(samples)
        self.assertAlmostEqual(values[("issue", "0")], math.sqrt(3))
        self.assertAlmostEqual(values[("issue", "1")], -1 / math.sqrt(3))

    def test_zero_variance_is_zero_and_finite(self):
        samples = [rollout("issue", n, 1, [segment([0, 0, 1, 0, 0])])
                   for n in range(4)]
        values = rollout_advantages(samples)
        self.assertEqual(set(values.values()), {0.0})
        loss = clipped_grpo_loss(torch.tensor([-1.0]), torch.tensor([-1.0]),
                                 values[("issue", "0")], clip_epsilon=0.2)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.item(), 0.0)

    def test_observation_and_summary_tokens_are_masked(self):
        item = segment([0, 0, 1, 0, 1])
        self.assertEqual([i for i, active in enumerate(item.action_mask) if active], [2, 4])
        with self.assertRaises(ValueError):
            Segment.from_dict({"input_ids": [2, 10, 11],
                               "action_mask": [0, 1, 0],
                               "old_logprobs": [None, None, None]})

    def test_selected_logprobs_and_gradient_match_full_logits(self):
        torch.manual_seed(8)
        hidden = torch.randn(17, 12, requires_grad=True)
        head = torch.nn.Linear(12, 23, bias=False)
        ids = torch.randint(0, 23, (17,))
        positions = torch.tensor([3, 5, 9, 16])
        selected = selected_logprobs(hidden, head, ids, positions,
                                    chunk_size=2, softcap=4.0)
        logits = torch.tanh(head(hidden[:-1]).float() / 4.0) * 4.0
        expected = torch.log_softmax(logits, -1)[positions - 1, ids[positions]]
        self.assertTrue(torch.allclose(selected, expected, atol=1e-6))
        selected.sum().backward(retain_graph=True)
        gradient = hidden.grad.clone()
        hidden.grad = None
        expected.sum().backward()
        self.assertTrue(torch.allclose(gradient, hidden.grad, atol=1e-6))

    def test_clipping_uses_advantage_sign(self):
        old = torch.tensor([0.0])
        new = torch.tensor([math.log(1.5)])
        self.assertAlmostEqual(clipped_grpo_loss(new, old, 1, clip_epsilon=0.2).item(), -1.2)
        self.assertAlmostEqual(clipped_grpo_loss(new, old, -1, clip_epsilon=0.2).item(), 1.5)

    def test_rank_schedule_matches_serial_segment_mean_with_padding(self):
        one = segment([0, 0, 1, 0, 0])
        two = segment([0, 0, 1, 1, 0])
        samples = [rollout("a", 0, 1, [one, two, one]),
                   rollout("a", 1, 0, [two]),
                   rollout("a", 2, 0, [one]),
                   rollout("a", 3, 0, [one])]
        advantages = rollout_advantages(samples)
        schedule = [segment_schedule(samples, advantages, rank=rank, world_size=4)
                    for rank in range(4)]
        self.assertEqual({len(x) for x in schedule}, {2})
        self.assertEqual(sum(real for rank in schedule for _, _, _, real in rank), 6)
        actual = sum(advantage / 6 for rank in schedule for _, _, advantage, real in rank if real)
        expected = sum(advantages[(sample.task_id, sample.rollout_id)] * len(sample.segments)
                       for sample in samples) / 6
        self.assertAlmostEqual(actual, expected)

    def test_multiple_calls_share_one_compaction_segment_denominator(self):
        first = Segment.from_dict({"input_ids": [2, 10, 11],
                                   "action_mask": [False, False, True],
                                   "old_logprobs": [None, None, -1.0],
                                   "resum_segment_index": 0})
        second = Segment.from_dict({"input_ids": [2, 10, 11, 12],
                                    "action_mask": [False, False, True, True],
                                    "old_logprobs": [None, None, -1.0, -2.0],
                                    "resum_segment_index": 0})
        resumed = Segment.from_dict({"input_ids": [2, 10, 11],
                                     "action_mask": [False, False, True],
                                     "old_logprobs": [None, None, -1.0],
                                     "resum_segment_index": 1})
        samples = [rollout("a", 0, 1, [first, second, resumed])]
        counts, total = compaction_denominators(samples)
        self.assertEqual(total, 2)
        self.assertEqual(counts[("a", "0", 0)], 3)
        self.assertEqual(counts[("a", "0", 1)], 1)

    def test_summary_requests_define_compaction_boundaries(self):
        requests = [{"request_kind": "agent", "rollout_id": "r", "segment_index": 0},
                    {"request_kind": "agent", "rollout_id": "r", "segment_index": 1},
                    {"request_kind": "summary", "rollout_id": "r", "segment_index": 2},
                    {"request_kind": "agent", "rollout_id": "r", "segment_index": 2},
                    {"request_kind": "summary", "rollout_id": "r", "segment_index": 3},
                    {"request_kind": "agent", "rollout_id": "r", "segment_index": 3}]
        mapped = request_compaction_map(requests)
        self.assertEqual([mapped[("r", i)][1] for i in range(4)], [0, 0, 1, 2])

    def test_input_rejects_quantized_old_policy_and_wrong_group_size(self):
        example = {"task_id": "a", "rollout_id": "1", "policy_version": "base",
                   "policy_base": "gemma-4-31b-it-qat-w4a16-ct",
                   "policy_precision": "quantized", "policy_checkpoint": "qat-v2", "reward": 1,
                   "base_checkpoint_sha256": "a" * 64,
                   "reward_source": "grader:v1", "segments": [{
                       "input_ids": [2, 10, 11], "action_mask": [False, False, True],
                       "old_logprobs": [None, None, -1.0]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            path.write_text(json.dumps([example]))
            with self.assertRaisesRegex(ValueError, "exactly 4"):
                load_rollouts(path)
            path.write_text(json.dumps([{**example, "rollout_id": str(n)} for n in range(4)]))
            with self.assertRaisesRegex(ValueError, "BF16"):
                load_rollouts(path)

    def test_content_digest_binds_rollouts_to_trainer_base(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "config.json").write_text("{}")
            (base / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"layer.weight": "model-00001.safetensors"}}))
            shard = base / "model-00001.safetensors"
            shard.write_bytes(b"first")
            digest = base_checkpoint_sha256(base)
            sample = replace(rollout("a", 0, 1, [segment([0, 0, 1, 0, 0])]),
                             base_checkpoint_sha256=digest)
            self.assertEqual(require_base_checkpoint([sample], base), digest)
            shard.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "Trainer BF16 base differs"):
                require_base_checkpoint([sample], base)

    def test_unknown_policy_revision_is_rejected(self):
        example = {"task_id": "a", "rollout_id": "0", "policy_version": "base",
                   "policy_base": "gemma-4-31b-it", "policy_precision": "bf16",
                   "policy_checkpoint": "unknown", "base_checkpoint_sha256": "a" * 64,
                   "reward": 1, "reward_source": "grader:v1", "segments": [{
                       "input_ids": [2, 10, 11], "action_mask": [False, False, True],
                       "old_logprobs": [None, None, -1.0]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            path.write_text(json.dumps([example] * 4))
            with self.assertRaisesRegex(ValueError, "Unknown policy checkpoint"):
                load_rollouts(path)

    def test_nonpersistent_gemma_buffers_leave_meta(self):
        policy = make_policy(BASE, attention_backend="flex_attention")
        self.assertEqual(policy.config._attn_implementation, "flex_attention")
        self.assertTrue(policy.text_model.embed_tokens.embed_scale.is_meta)
        self.assertTrue(policy.text_model.rotary_emb.full_attention_inv_freq.is_meta)
        materialize_nonpersistent_buffers(policy, torch.device("cpu"))
        self.assertFalse(policy.text_model.embed_tokens.embed_scale.is_meta)
        self.assertFalse(policy.text_model.rotary_emb.full_attention_inv_freq.is_meta)
        self.assertAlmostEqual(policy.text_model.embed_tokens.embed_scale.item(),
                               math.sqrt(policy.config.hidden_size), places=5)

    def test_dtensor_adamw_state_roundtrips_with_weights_only(self):
        import torch.distributed as dist
        from torch.distributed import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group("gloo", init_method="file://" + directory + "/init",
                                    rank=0, world_size=1)
            try:
                mesh = init_device_mesh("cpu", (1,))
                parameter = torch.nn.Parameter(distribute_tensor(
                    torch.randn(4, 3), mesh, [Shard(0)]))
                original = torch.optim.AdamW([parameter], lr=1e-3)
                parameter.to_local().square().sum().backward()
                original.step()
                path = Path(directory) / "optimizer.pt"
                torch.save(original.state_dict(), path)
                restored = torch.optim.AdamW([parameter], lr=1e-3)
                restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                old_moment = next(iter(original.state.values()))["exp_avg"].to_local()
                new_moment = next(iter(restored.state.values()))["exp_avg"].to_local()
                self.assertTrue(torch.equal(old_moment, new_moment))
            finally:
                dist.destroy_process_group()

    def test_adapter_manifest_checks_tensor_identity_and_file_integrity(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "adapter_model.safetensors"
            save_file({"lora_A.weight": torch.ones(2, 3)}, weights)
            (root / "adapter_manifest.json").write_text(json.dumps({
                "tensor_sha256": "policy-one",
                "safetensors_file_sha256": _file_sha256(weights),
            }))
            verify_adapter_manifest(root, "policy-one")
            with self.assertRaisesRegex(ValueError, "policy checkpoint"):
                verify_adapter_manifest(root, "policy-two")
            weights.write_bytes(weights.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "file checksum"):
                verify_adapter_manifest(root, "policy-one")

    def test_flex_attention_matches_sdpa_on_small_gemma_cpu_forward(self):
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

        kwargs = dict(vocab_size=128, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, global_head_dim=16,
                      num_global_key_value_heads=2,
                      layer_types=["sliding_attention", "full_attention"],
                      sliding_window=32, hidden_size_per_layer_input=0,
                      attention_k_eq_v=True)
        sdpa_config = Gemma4TextConfig(**kwargs)
        sdpa_config._attn_implementation = "sdpa"
        flex_config = Gemma4TextConfig(**kwargs)
        flex_config._attn_implementation = "flex_attention"
        torch.manual_seed(11)
        sdpa = Gemma4TextModel(sdpa_config).eval()
        flex = Gemma4TextModel(flex_config).eval()
        flex.load_state_dict(sdpa.state_dict())
        ids = torch.randint(3, 128, (1, 64))
        forwarded_options = []
        flex.layers[0].self_attn.register_forward_pre_hook(
            lambda module, inputs, kwargs: forwarded_options.append(kwargs.get("kernel_options")),
            with_kwargs=True)
        with torch.no_grad():
            expected = sdpa(input_ids=ids, use_cache=False).last_hidden_state
            actual = flex(input_ids=ids, use_cache=False,
                          kernel_options=FLEX_KERNEL_OPTIONS).last_hidden_state
        self.assertEqual(forwarded_options, [FLEX_KERNEL_OPTIONS])
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_real_parity_config_maps_checkpoint_layers(self):
        config = real_parity_config(BASE)
        self.assertEqual(config.layer_types, ["sliding_attention", "full_attention"])
        self.assertEqual(config.per_layer_config[0].head_dim, 256)
        self.assertEqual(config.per_layer_config[1].head_dim, 512)
        self.assertEqual(config.per_layer_config[1].num_key_value_heads, 4)

    def test_parity_metrics_are_scale_free_and_reject_zero_norm(self):
        reference = torch.tensor([1000.0, -2000.0])
        candidate = torch.tensor([1001.0, -1999.0])
        result = parity_metrics(candidate, reference)
        self.assertLess(result["relative_l2"], 0.001)
        self.assertGreater(result["cosine"], 0.999)
        self.assertEqual(result["max_abs_diagnostic_only"], 1.0)
        with self.assertRaisesRegex(RuntimeError, "Zero"):
            parity_metrics(torch.zeros(2), reference)

    @unittest.skipUnless(os.environ.get("RESUM_TEST_GPU") == "1", "GPU parity is an explicit integration gate")
    def test_flex_attention_matches_sdpa_real_checkpoint_cuda_gradient(self):
        result = attention_parity_preflight(torch.device("cuda"), BASE)
        self.assertLess(result["final"]["relative_l2"], 0.05)
        self.assertGreater(result["q_gradients"]["1"]["cosine"], 0.995)


if __name__ == "__main__":
    unittest.main()
