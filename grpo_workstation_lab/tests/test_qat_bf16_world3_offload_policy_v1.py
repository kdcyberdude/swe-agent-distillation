import inspect
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.distributed.fsdp import CPUOffloadPolicy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import natural17_operation_trace_world3_v1 as entry
import qat_bf16_recomputed_policy_v1 as original
import qat_bf16_world3_offload_policy_v1 as candidate
import qat_load_probe as identities


class World3OffloadControls(unittest.TestCase):
    def test_saved_forward_reference_is_pinned_and_comparison_is_raw(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root/'run'
            output.mkdir()
            relative = 'grpo_workstation_lab/experiments/NATURAL17HIDDENCROSSOVER2/rank_2_result.json'
            reference = root/relative
            reference.parent.mkdir(parents=True)
            reference.write_text(json.dumps({'full_action_scores': {'full': [1.0, 2.0], 'midpoint': [1.0]}}))
            (output/'manifest.json').write_text(json.dumps({'source_sha256':
                {relative: hashlib.sha256(reference.read_bytes()).hexdigest()}}))
            payload = {'rank': 0, 'native_action_scores': {'full': [1.0, 2.25], 'midpoint': [1.0]}}
            with patch.object(entry.previous.prior, 'R', root), patch.object(entry, 'O', output):
                entry.atomic_new_json(output/'rank_0_result.json', payload)
                actual = json.loads((output/'rank_0_result.json').read_text())
                self.assertEqual(actual['offload_forward_reference_errors']['full'],
                    {'max_abs': .25, 'mean_abs': .125, 'exact_equal': False})
                self.assertTrue(actual['offload_forward_reference_errors']['midpoint']['exact_equal'])
                self.assertNotIn('offload_forward_reference_errors', payload)
                (output/'manifest.json').write_text(json.dumps({'source_sha256': {}}))
                with self.assertRaises(RuntimeError):
                    entry.atomic_new_json(output/'rank_0_again_result.json', payload)
                self.assertFalse((output/'rank_0_again_result.json').exists())
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_4090_identity_and_private_control_bindings(self):
        for rank, (bus, uuid) in enumerate(identities.EXPECTED_GPUS[2:5]):
            actual = entry.assert_rank_gpu_identity(rank, bus, uuid)
            self.assertEqual(actual['cuda_local_rank'], rank)
            self.assertEqual(actual['uuid'], uuid)
        with self.assertRaises(RuntimeError):
            entry.assert_rank_gpu_identity(0, *identities.EXPECTED_GPUS[0])
        self.assertEqual(len(identities.EXPECTED_GPUS), 6)
        self.assertIs(entry.scope.factory, candidate)
        self.assertIs(entry.previous.prior.factory, entry.previous.prior.__dict__['factory'])
        self.assertIsNot(entry.scope.factory, entry.previous.prior.factory)
        self.assertIs(entry.run.__globals__['OperationTrace'], entry.previous.OperationTrace)
        self.assertFalse(torch.cuda.is_initialized())

    def test_scope_rejects_wrong_group_before_loader_or_cuda(self):
        valid = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_VISIBLE_DEVICES': '2,3,4',
                 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'WORLD_SIZE': '3'}
        with patch.dict(os.environ, valid, clear=True):
            candidate.require_loader_scope(candidate.BASE)
            for key in valid:
                with patch.dict(os.environ, {key: 'wrong'}):
                    with self.assertRaises(RuntimeError):
                        candidate.require_loader_scope(candidate.BASE)
            with self.assertRaises(RuntimeError):
                candidate.require_loader_scope(Path('/tmp/wrong-checkpoint'))
        self.assertFalse(torch.cuda.is_initialized())

    def test_loader_changes_only_world_placement_and_validation(self):
        source = inspect.getsource(candidate.init_policy)
        source = source.replace('Independent world3 diagnostic loader; layer shards use pageable CPU offload.',
                                'Versioned six-rank loader; cast to target BF16 before DTensor sharding.')
        edits = [
            ('    require_loader_scope(base)\n', ''),
            ('from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard',
             'from torch.distributed.fsdp import fully_shard'),
            ('dist.get_world_size() != 3', 'dist.get_world_size() != 6'),
            ('Loader requires three ranks', 'Loader requires six ranks'),
            ('mesh = init_device_mesh("cuda", (3,))', 'mesh = init_device_mesh("cuda", (6,))'),
            ('fully_shard(layer, mesh=mesh, offload_policy=CPUOffloadPolicy(pin_memory=False))',
             'fully_shard(layer, mesh=mesh)'),
            ('            if isinstance(target, DTensor) and name.startswith("text_model.layers."):\n'
             '                loaded[name] = loaded[name].cpu()\n', ''),
            ('    for name, parameter in policy.named_parameters():\n'
             '        expected = "cpu" if name.startswith("text_model.layers.") and isinstance(parameter, DTensor) else "cuda"\n'
             '        if parameter.device.type != expected:\n'
             '            raise RuntimeError(f"Offloaded parameter location differs: {name} {parameter.device}")\n', ''),
        ]
        for left, right in edits:
            self.assertEqual(source.count(left), 1, left)
            source = source.replace(left, right)
        self.assertEqual(source, inspect.getsource(original.init_policy))
        self.assertFalse(CPUOffloadPolicy(pin_memory=False).pin_memory)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_factory8_meta_weights_keys_and_tie_preserved(self):
        self.assertIs(candidate.make_policy, candidate.previous.make_policy)
        policy = candidate.make_policy(candidate.BASE)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertEqual(policy.config._attn_implementation, 'gemma_tiled_efficient_training_v7')
        self.assertEqual(len(policy.text_model.layers), 60)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
