"""Exact private identity/loader/factory18/full24 binder checks, no CUDA."""
from copy import deepcopy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
import matched_cast_factory18_episode00_world3_5090_v1 as candidate


class FocusedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((candidate.LAB / 'reports/'
            'matched_cast_factory18_episode00_world3_5090_v1_manifest_template.json').read_text())

    def test_actual_full24_binder_and_preflight_freshstat(self):
        actual_read = candidate._scope['read_json']
        path = candidate.LAB / 'experiments' / candidate.IDENT / 'manifest.json'
        with patch.dict(candidate._scope, read_json=lambda p: self.manifest if Path(p) == path else actual_read(p)):
            _, evidence, rows = candidate.preflight(path)
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(len(row['generated']) for row in rows), 11606)
        self.assertEqual(max(len(row['prompt']) + len(row['generated']) for row in rows), 15951)
        self.assertTrue(evidence['external_reward_resolved'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_loader_and_all_identity_globals_exact_5090(self):
        self.assertIs(candidate.loader.init_policy.__globals__, candidate.loader.__dict__)
        self.assertIs(candidate.loader.init_policy.__globals__['require_loader_scope'], candidate.loader.require_loader_scope)
        self.assertEqual(candidate.loader.init_policy.__code__, candidate.original_loader.init_policy.__code__)
        self.assertIsNot(candidate.loader, candidate.original_loader)
        self.assertIn('2,3,4', candidate.original_loader.require_loader_scope.__code__.co_consts)
        environment = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_VISIBLE_DEVICES': '0,1,5',
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'WORLD_SIZE': '3'}
        with patch.dict(os.environ, environment):
            candidate.loader.require_loader_scope(candidate.original_loader.BASE)
            with self.assertRaises(RuntimeError):
                candidate.original_loader.require_loader_scope(candidate.original_loader.BASE)
        with patch.dict(os.environ, {**environment, 'CUDA_VISIBLE_DEVICES': '2,3,4'}):
            with self.assertRaises(RuntimeError):
                candidate.loader.require_loader_scope(candidate.original_loader.BASE)
        self.assertIs(candidate.verify_rank_gpu.__globals__['assert_rank_gpu_identity'], candidate.assert_rank_gpu_identity)
        self.assertEqual(candidate.verify_rank_gpu.__globals__['EXPECTED_GPUS'], candidate.EXPECTED_GPUS)
        for rank, (bus, uuid) in enumerate(candidate.EXPECTED_GPUS):
            self.assertEqual(candidate.assert_rank_gpu_identity(rank, bus, uuid)['uuid'], uuid)
            with self.assertRaises(RuntimeError):
                candidate.assert_rank_gpu_identity(rank, *candidate.identities.EXPECTED_GPUS[rank + 2])

    def test_factory18_meta_before_loader_only(self):
        policy = candidate.make_policy(candidate.original_loader.BASE)
        self.assertEqual(len(policy.text_model.layers), 60)
        self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertEqual(sum(getattr(m, '_grpo_actor_preweight_bf16', False) for m in policy.text_model.modules()), 361)
        self.assertEqual(sum(getattr(m, '_grpo_actor_v_rsqrt', False) for m in policy.text_model.modules()), 60)
        self.assertFalse(torch.cuda.is_initialized())

    def test_run_binding_has_only_declared_names_constants_delta(self):
        original = candidate.frozen.run.__code__
        self.assertEqual(candidate.run.__code__.co_code, original.co_code)
        self.assertEqual(candidate.run.__code__.co_names, tuple(
            'matched_cast_factory18_episode00_world3_5090_v1' if n == 'natural17_operation_trace_world3_v1'
            else n for n in original.co_names))
        self.assertEqual(candidate.run.__code__.co_consts, tuple(candidate.mapped_constant(c) for c in original.co_consts))
        self.assertIs(candidate.run.__globals__['make_policy'], candidate.make_policy)
        self.assertIs(candidate.run.__globals__['preflight'], candidate.preflight)
        self.assertEqual(self.manifest['head_chunk_size'], 128)
        self.assertFalse(self.manifest['allow_bf16_reduced_precision_reduction'])
        self.assertFalse(self.manifest['optimizer_admission'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
