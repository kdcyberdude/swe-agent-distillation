"""Synthetic CPU checks of BF16/scoped backward and actual export/resume."""

import argparse
import copy
from dataclasses import asdict
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import torch
from torch.multiprocessing.reductions import StorageWeakRef

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_bf16_recomputed_policy_v1 as bf16
import qat_chunked_activations_policy_v1 as activations
import qat_chunked_qv_policy_v1 as chunks
import qat_recomputed_mlp_policy_v1 as mlp
import qat_recomputed_qv_norm_policy_v1 as nested
import qat_recomputed_serial_update_v1 as candidate
import grpo_workstation_lab.tests.test_qat_tiled_policy_v1 as fixtures


class RecomputedSerialUpdate(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TiledPolicyEntries()
        self.fixture.setUp()
        self.assertFalse(torch.cuda.is_initialized())
        for module in (activations, chunks):
            context = patch.object(module, "TOKEN_CHUNK", 17)
            context.start()
            self.addCleanup(context.stop)

    def tiny(self, zero_b=False):
        policy = nested.recompute_policy_qv_norm(mlp.recompute_policy_mlp(
            activations.chunk_policy_activations(self.fixture.tiny_policy())))
        bf16.select_bf16_adapters(policy)
        candidate.old.resum.materialize_nonpersistent_buffers(policy, "cpu")
        if zero_b:
            with torch.no_grad():
                for name, parameter in policy.named_parameters():
                    if name.endswith("lora_B.weight"):
                        parameter.zero_()
        policy.train()
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return policy

    def segment(self, policy, length=65):
        ids = torch.arange(length) % 39 + 1
        positions = torch.tensor([3, length // 2, length - 1])
        with torch.no_grad(), patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
            scores = self.fixture.full_vocab_reference(policy, ids, positions)
        old = scores - torch.tensor([.9, 1.25, .75]).log()
        lookup = dict(zip(positions.tolist(), old.tolist()))
        segment = candidate.old.resum.Segment(tuple(ids.tolist()), tuple(i in lookup for i in range(length)),
            tuple(lookup.get(i) for i in range(length)), 1)
        rollout = candidate.old.resum.Rollout("cpu_fixture", "cpu_fixture", "base", "cpu_fixture", "cpu_fixture",
            "cpu_fixture", "a" * 64, 1., "synthetic", (segment,))
        return rollout, segment

    def test_real_meta_factory_bf16_rank_keys_and_zero_adapter_outputs(self):
        prior = nested.make_recomputed_qv_norm_policy(candidate.BASE)
        identities = {n: id(p) for n, p in prior.named_parameters()}
        keys = set(prior.state_dict())
        bf16.select_bf16_adapters(prior)
        self.assertEqual(identities, {n: id(p) for n, p in prior.named_parameters()})
        self.assertEqual(keys, set(prior.state_dict()))
        selected = bf16.make_policy(candidate.BASE)
        self.assertIs(selected.lm_head.weight, selected.text_model.embed_tokens.weight)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in selected.parameters()))
        for layer in selected.text_model.layers:
            self.assertIs(type(layer.mlp), mlp.RecomputedMLP)
            for projection in (layer.self_attn.q_proj, layer.self_attn.v_proj):
                if projection is not None:
                    self.assertIs(projection._original_forward, bf16.bf16_lora_forward)
                    self.assertEqual(projection.lora_A.out_features, 32)
                    self.assertEqual(projection.scaling, 2)
        policy = self.tiny(zero_b=True)
        projection = policy.text_model.layers[0].self_attn.q_proj
        inputs = torch.randn(1, 65, 16, dtype=torch.bfloat16)
        with torch.no_grad():
            self.assertTrue(torch.equal(projection(inputs), projection.base_layer(inputs)))
        projection(inputs).square().mean().backward()
        self.assertEqual(projection.lora_A.weight.grad.abs().max().item(), 0.)
        self.assertGreater(projection.lora_B.weight.grad.abs().max().item(), 0.)
        self.assertEqual(projection.lora_B.weight.grad.dtype, torch.bfloat16)
        self.assertIsNone(projection.base_layer.weight.grad)

    def test_scoped_backward_frees_native_inputs_while_policy_remains_alive(self):
        policy = self.tiny()
        rollout, segment = self.segment(policy)
        refs = []

        def observe(layer, args):
            if len(refs) < 2:
                refs.append(StorageWeakRef(args[0].untyped_storage()))

        handles = [layer.register_forward_pre_hook(observe) for layer in policy.text_model.layers]
        try:
            with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
                scalar = candidate.backward_segment(policy, rollout, segment, .7, "cpu")
            self.assertIs(type(scalar), float)
            self.assertEqual(len(refs), 2)
            self.assertTrue(all(ref.expired() for ref in refs))
            self.assertEqual(len(policy.text_model.layers), 2)
            gradients = [p.grad for p in policy.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertTrue(any(g.abs().max() > 0 for g in gradients))
            candidate.old.assert_frozen_base(policy)
        finally:
            for handle in handles:
                handle.remove()
        self.assertFalse(torch.cuda.is_initialized())

    def test_signed_scoped_loss_and_all_gradients_equal_unscoped_entry(self):
        policy = self.tiny()
        reference = copy.deepcopy(policy)
        rollout, segment = self.segment(policy)
        for advantage in (.7, -.7):
            policy.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
                scalar = candidate.backward_segment(policy, rollout, segment, advantage, "cpu")
                with candidate.old.activation_storage_context("cpu"):
                    loss = candidate.old.episode_segment_loss(reference, rollout, segment, advantage, "cpu")
                (loss * 6).backward()
            self.assertEqual(scalar, loss.item())
            for (name, actual), (other, expected) in zip(policy.named_parameters(), reference.named_parameters()):
                self.assertEqual(name, other)
                if actual.requires_grad:
                    torch.testing.assert_close(actual.grad, expected.grad, atol=0, rtol=0)
                else:
                    self.assertIsNone(actual.grad)

    def records(self):
        contract = json.loads((LAB / "configs/evaluation_contract.json").read_text())
        task = contract["partitions"]["train"][0]["tasks"][0]["instance_id"]
        return [{"task_id": task, "rollout_id": f"fixture_{i}", "policy_version": "base",
                 "policy_base": candidate.BASE.name, "policy_precision": "quantized",
                 "policy_checkpoint": "fixture_checkpoint", "base_checkpoint_sha256": "a" * 64,
                 "reward": i % 2, "reward_source": "fixture_only_no_real_verifier",
                 "segments": [asdict(candidate.old.resum.Segment((2, 3), (False, True), (None, -1.), 0))],
                 "request_token_counts": [{"input_tokens": 1, "output_tokens": 1}]} for i in range(6)]

    def test_combined_65536_and_separate_token_ceilings_and_reward_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared_rollouts.json"
            records = self.records()
            records[0]["segments"][0] = asdict(candidate.old.resum.Segment(
                (1,) * 65536, (False,) * 32768 + (True,) * 32768,
                (None,) * 32768 + (-1.,) * 32768, 0))
            records[0]["request_token_counts"][0] = {"input_tokens": 32768, "output_tokens": 32768}
            path.write_text(json.dumps(records))
            candidate.validate_rollouts(path, "base", "a" * 64, 65536)
            with self.assertRaisesRegex(ValueError, "ceiling"):
                candidate.validate_rollouts(path, "base", "a" * 64, 32768)
            for counts in ({"input_tokens": 32769, "output_tokens": 32767},
                           {"input_tokens": 32767, "output_tokens": 32769},
                           {"input_tokens": True, "output_tokens": 65535}):
                records[0]["request_token_counts"][0] = counts
                path.write_text(json.dumps(records))
                with self.assertRaisesRegex(ValueError, "ceiling"):
                    candidate.validate_rollouts(path, "base", "a" * 64, 65536)
            records = self.records()
            records[0]["reward"] = .5
            path.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "binary"):
                candidate.validate_rollouts(path, "base", "a" * 64, 32768)
            records[0]["reward"] = 1
            records[0]["reward_source"] = "synthetic"
            path.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, "binary"):
                candidate.validate_rollouts(path, "base", "a" * 64, 32768)

    def optimizer_step(self, policy, optimizer, rollout, segment):
        optimizer.zero_grad(set_to_none=True)
        with patch.object(torch.nn.functional, "scaled_dot_product_attention", self.fixture.cpu_primitive):
            candidate.backward_segment(policy, rollout, segment, .7, "cpu")
        optimizer.step()

    def test_actual_bf16_export_optimizer_rng_resume_matches_continuous_second_step(self):
        initial = self.tiny()
        continuous = copy.deepcopy(initial)
        rollout, segment = self.segment(initial, length=17)
        optimizer = torch.optim.AdamW((p for p in continuous.parameters() if p.requires_grad), lr=.01)
        self.optimizer_step(continuous, optimizer, rollout, segment)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            checksum = candidate.save_adapter(continuous, path, candidate.BASE)
            # These six files come from one CPU fixture optimizer, not six FSDP ranks.
            hashes = {str(rank): candidate.save_rank_state(optimizer, path, rank, "cpu") for rank in range(6)}
            metadata = {"contract": candidate.CONTRACT, "base_sha256": "a" * 64,
                        "policy_version": "fixture_step1", "adapter_sha256": checksum,
                        "rank_state_sha256": hashes, "updates_completed": 1,
                        "applied_prepared_sha256": ["b" * 64],
                        "source_sha256": json.loads(candidate.SOURCE_RECORD.read_text())["source_sha256"]}
            (path / "training_state.json").write_text(json.dumps(metadata))
            candidate.verify_resume(path, "fixture_step1", checksum, "a" * 64, "c" * 64)
            expected_rng = torch.rand(5)
            resumed = copy.deepcopy(initial)
            restored_optimizer = torch.optim.AdamW((p for p in resumed.parameters() if p.requires_grad), lr=.01)
            torch.manual_seed(123)
            candidate.restore_resume(resumed, restored_optimizer, path, 0, "cpu")
            torch.testing.assert_close(torch.rand(5), expected_rng, atol=0, rtol=0)
            self.optimizer_step(continuous, optimizer, rollout, segment)
            self.optimizer_step(resumed, restored_optimizer, rollout, segment)
            self.assertEqual(candidate.adapter_checksum(candidate.old.resum.adapter_state(resumed)),
                             candidate.adapter_checksum(candidate.old.resum.adapter_state(continuous)))
            for first, second in zip(optimizer.state.values(), restored_optimizer.state.values()):
                for key in first:
                    torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "consumed"):
                candidate.verify_resume(path, "fixture_step1", checksum, "a" * 64, "b" * 64)
            with (path / "optimizer-rank0.pt").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "changed"):
                candidate.verify_resume(path, "fixture_step1", checksum, "a" * 64, "c" * 64)
        self.assertFalse(torch.cuda.is_initialized())

    def test_preflight_uses_new_factory_and_gpu_execution_requires_new_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rollouts = root / "prepared_rollouts.json"
            rollouts.write_text(json.dumps(self.records()))
            proof = root / "proof.json"
            proof.write_text(json.dumps({"schema_version": 1, "kind": "qat_recomputed_serial_preparation_v1",
                "source_model_sha256": "a" * 64, "output_sha256": candidate.old.file_sha256(rollouts),
                "learner_compatible": True, "source_hashes": {
                    str(rollouts): candidate.old.file_sha256(rollouts)}}))
            args = argparse.Namespace(base=candidate.BASE, rollouts=rollouts, provenance=proof,
                output=root / "update", resume=None, policy_version="base", next_policy_version="fixture_next",
                base_sha256="a" * 64, maximum_segment_tokens=32768, learning_rate=1e-5,
                backward_only=True, preflight=True)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                candidate.update(args)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["status"], "cpu_preflight_only")
            self.assertFalse(result["cuda_initialized"])
            args.preflight = False
            with patch.dict("os.environ", {"QAT_LAB_GPU_LEASE": "0"}), self.assertRaisesRegex(ValueError, "lease"):
                candidate.update(args)
            self.assertFalse(args.output.exists())
            records = self.records()
            for record in records:
                record["reward"] = 1
            rollouts.write_text(json.dumps(records))
            proof_data = json.loads(proof.read_text())
            proof_data.update(output_sha256=candidate.old.file_sha256(rollouts), source_hashes={
                str(rollouts): candidate.old.file_sha256(rollouts)})
            proof.write_text(json.dumps(proof_data))
            with redirect_stdout(io.StringIO()) as captured:
                candidate.update(args)
            self.assertEqual(json.loads(captured.getvalue())["event"], "zero_variance_skip")
            self.assertFalse(args.output.exists())

    def test_resume_rejects_requested_learning_rate_difference_before_step(self):
        policy = self.tiny()
        optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            candidate.save_adapter(policy, path, candidate.BASE)
            candidate.save_rank_state(optimizer, path, 0, "cpu")
            different = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=.02)
            with self.assertRaisesRegex(ValueError, "learning rate"):
                candidate.restore_resume(policy, different, path, 0, "cpu")
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
