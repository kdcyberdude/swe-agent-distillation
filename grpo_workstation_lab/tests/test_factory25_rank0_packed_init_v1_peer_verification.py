"""Independent CPU boundary fixtures; no real distributed or CUDA qualification."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'tests'))
import test_factory25_rank0_packed_init_v1 as fixtures
candidate = fixtures.candidate


class PeerVerification(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
        self.target_type = patch.object(candidate, 'DTensor', fixtures.Target)
        self.target_type.start()

    def tearDown(self):
        self.target_type.stop()
        self.assertFalse(torch.cuda.is_initialized())

    def test_target_metadata_refuses_changed_global_layout_or_frozen_flags(self):
        mesh = fixtures.Mesh(1)
        for field, value in (('requires_grad', True), ('is_leaf', False),
                             ('dtype', torch.float32), ('ndim', 3)):
            target = fixtures.Target(mesh)
            setattr(target, field, value)
            self.assertFalse(candidate.placeholder_allowed(fixtures.packed(), fixtures.scheme(), target, mesh))
            with self.assertRaises(ValueError):
                candidate.target_metadata(target, mesh)
        target = fixtures.Target(mesh)
        target.stride = lambda: (1, 7)
        with self.assertRaises(ValueError):
            candidate.target_metadata(target, mesh)

    def test_all410_assigned_logical_names_and_raw_hashes_are_required(self):
        mesh = fixtures.Mesh(1)
        target = fixtures.Target(mesh)
        # This is a tensor-free CUDA identity fixture; hashing is explicitly stubbed.
        target._local_tensor = SimpleNamespace(device=torch.device('cuda'), is_meta=False,
            grad=None, requires_grad=False, is_leaf=True, shape=(2, 64),
            stride=lambda: (64, 1), numel=lambda: 128)
        facts = candidate.target_metadata(target, mesh)
        expected = {'local_shape': [2, 64], 'local_stride': [64, 1], 'sha256': '1' * 64}
        reference = {**facts, 'source_coordinate': 0, 'logical_shards': [expected] * 6}
        targets = {f'CPU_ONLY_FIXTURE_{i}': facts for i in range(410)}
        references = {name: reference for name in targets}
        policy = SimpleNamespace(get_parameter=lambda name: target)
        with patch.object(candidate, 'logical_byte_hash', return_value='1' * 64) as hashed:
            rows = candidate.compare_assigned_local(policy, references, targets, mesh)
            self.assertEqual(len(rows), 410)
            self.assertEqual(hashed.call_count, 410)
        with patch.object(candidate, 'logical_byte_hash', return_value='2' * 64):
            with self.assertRaisesRegex(ValueError, 'shard differs'):
                candidate.compare_assigned_local(policy, references, targets, mesh)
        with self.assertRaisesRegex(ValueError, '410'):
            candidate.compare_assigned_local(policy, dict(list(references.items())[:-1]), targets, mesh)

    def collective_fixture(self, rank, verification, outcomes):
        def broadcast(payload, src):
            self.assertEqual(src, 0)
            payload[0] = {'CPU_ONLY_REFERENCE_FIXTURE': {}}
        def gather(destination, local):
            destination[:] = outcomes(local)
        return (patch('torch.distributed.is_initialized', return_value=True),
            patch('torch.distributed.get_world_size', return_value=6),
            patch('torch.distributed.get_rank', return_value=rank),
            patch('torch.distributed.broadcast_object_list', side_effect=broadcast),
            patch('torch.distributed.all_gather_object', side_effect=gather))

    def test_any_remote_failure_or_rank_shuffle_cannot_publish_receipt(self):
        mesh = fixtures.Mesh(1)
        verification = {'references': {}, 'targets': {}, 'placeholder_weights': 410, 'decoded_weights': 0}
        for mode in ('remote_failure', 'rank_shuffle'):
            def outcomes(local):
                result = [dict(rank=i, passed=True, error=None) for i in range(6)]
                result[1] = local
                if mode == 'remote_failure': result[4]['passed'] = False
                else: result[4]['rank'] = 3
                return result
            patches = self.collective_fixture(1, verification, outcomes)
            policy = SimpleNamespace()
            with patches[0], patches[1], patches[2], patches[3], patches[4], \
                    patch.object(candidate, 'compare_assigned_local', return_value={'CPU_ONLY_FIXTURE': {}}):
                with self.assertRaisesRegex(ValueError, 'All6'):
                    candidate.finish_verification(policy, mesh, verification)
            self.assertFalse(hasattr(policy, '_rank0_packed_init_verification'))

    def test_source0_cannot_substitute_placeholder_counts_for_original_decode(self):
        verification = {'references': {}, 'targets': {}, 'placeholder_weights': 1, 'decoded_weights': 409}
        def outcomes(local):
            return [local, *[dict(rank=i, passed=True) for i in range(1, 6)]]
        patches = self.collective_fixture(0, verification, outcomes)
        policy = SimpleNamespace()
        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                patch.object(candidate, 'compare_assigned_local') as assigned:
            with self.assertRaisesRegex(ValueError, 'All6'):
                candidate.finish_verification(policy, fixtures.Mesh(0), verification)
            assigned.assert_not_called()
        self.assertFalse(hasattr(policy, '_rank0_packed_init_verification'))


if __name__ == '__main__':
    unittest.main()
