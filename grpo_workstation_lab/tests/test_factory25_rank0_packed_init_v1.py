"""Source/transport fixtures only; no model files, process group or GPU calls."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.distributed.tensor import Shard

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_bf16_recomputed_policy_v25_rank0_packed_init_v1 as candidate


class Mesh:
    device_type, ndim = 'cuda', 1

    def __init__(self, rank):
        self.rank, self.mesh = rank, torch.arange(6)

    def size(self): return 6
    def get_coordinate(self): return [self.rank]


class Target:
    dtype, requires_grad, is_leaf, ndim = torch.bfloat16, False, True, 2

    def __init__(self, mesh, shape=(7, 64)):
        self.device_mesh, self.shape, self.placements = mesh, shape, (Shard(0),)
        self._local_tensor = torch.zeros(2, shape[1], dtype=torch.bfloat16)

    def stride(self): return (self.shape[1], 1)


def packed():
    return {'weight_packed': torch.zeros(7, 8, dtype=torch.int32),
        'weight_scale': torch.ones(7, 2, dtype=torch.bfloat16),
        'weight_shape': torch.tensor([7, 64])}


def scheme():
    return SimpleNamespace(weights=SimpleNamespace(num_bits=4, group_size=32,
        symmetric=True, type='int', strategy='group', actorder=None, dynamic=False))


class Rank0PackedInitializer(unittest.TestCase):
    def setUp(self):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
        self.target_type = patch.object(candidate, 'DTensor', Target)
        self.target_type.start()

    def tearDown(self):
        self.target_type.stop()
        self.assertFalse(torch.cuda.is_initialized())

    def test_inverse_AST_preserves_all_original_loader_and_factory_identity(self):
        class Original(ast.NodeTransformer):
            def visit_If(self, node):
                if ast.unparse(node.test) == 'placeholder_allowed(packed, scheme, target, mesh)':
                    return node.orelse[0]
                if ast.unparse(node.test) == 'source is not None and source not in keys':
                    return None
                return self.generic_visit(node)

            def visit_Assign(self, node):
                return None if ast.unparse(node.targets[0]) == 'verification' else self.generic_visit(node)

            def visit_Expr(self, node):
                return None if ast.unparse(node).startswith('finish_verification(') else self.generic_visit(node)

        restored = Original().visit(copy.deepcopy(candidate._tree))
        self.assertEqual(ast.dump(restored, include_attributes=False),
            ast.dump(candidate._original_tree, include_attributes=False))
        self.assertIs(candidate.make_policy, candidate.factory25.make_policy)
        self.assertEqual(inspect.signature(candidate.init_policy), inspect.signature(candidate.original.init_policy))
        self.assertEqual(candidate._changes, dict.fromkeys(('packed', 'reference', 'setup', 'finish'), 1))
        self.assertEqual(candidate.init_policy.__globals__['record_source_reference'], candidate.record_source_reference)
        self.assertEqual(candidate.init_policy.__globals__['finish_verification'], candidate.finish_verification)

    def test_exact_non_source_eligibility_and_original_fallbacks(self):
        for rank in range(6):
            mesh = Mesh(rank)
            self.assertEqual(candidate.placeholder_allowed(packed(), scheme(), Target(mesh), mesh), rank != 0)
        for field, value in (('num_bits', 8), ('group_size', 64), ('symmetric', False),
                ('type', 'float'), ('strategy', 'channel'), ('actorder', 'group'), ('dynamic', True)):
            mode = scheme(); setattr(mode.weights, field, value); mesh = Mesh(1)
            self.assertFalse(candidate.placeholder_allowed(packed(), mode, Target(mesh), mesh))
        for changed in ('meta', 'wrong_packed_shape', 'wrong_scale_dtype', 'wrong_shape', 'extra_key'):
            payload = packed(); mesh = Mesh(1)
            if changed == 'meta': payload['weight_packed'] = torch.empty(7, 8, dtype=torch.int32, device='meta')
            if changed == 'wrong_packed_shape': payload['weight_packed'] = torch.zeros(7, 9, dtype=torch.int32)
            if changed == 'wrong_scale_dtype': payload['weight_scale'] = payload['weight_scale'].float()
            if changed == 'wrong_shape': payload['weight_shape'] = torch.tensor([8, 64])
            if changed == 'extra_key': payload['weight_g_idx'] = torch.zeros(64, dtype=torch.int32)
            self.assertFalse(candidate.placeholder_allowed(payload, scheme(), Target(mesh), mesh))
        mesh = Mesh(1); mesh.mesh = torch.arange(6).flip(0)
        self.assertFalse(candidate.placeholder_allowed(packed(), scheme(), Target(mesh), mesh))
        mesh = Mesh(1); target = Target(mesh); target.placements = (Shard(1),)
        self.assertFalse(candidate.placeholder_allowed(packed(), scheme(), target, mesh))
        self.assertFalse(candidate.placeholder_allowed(packed(), scheme(), torch.empty(7, 64, device='meta'), mesh))

    def test_real_installed_split_unpad_reference_including_empty_logical_shards(self):
        mesh = Mesh(0); target = Target(mesh)
        value = torch.arange(448).reshape(7, 64).to(torch.bfloat16)
        reference = candidate.source_logical_shards(value, target, mesh)
        self.assertEqual([row['local_shape'][0] for row in reference['logical_shards']], [2, 2, 2, 1, 0, 0])
        for rank, (start, stop) in enumerate(((0, 2), (2, 4), (4, 6), (6, 7), (7, 7), (7, 7))):
            local = value[start:stop]
            self.assertEqual(reference['logical_shards'][rank]['sha256'],
                hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest())
        with self.assertRaises(ValueError): candidate.source_logical_shards(value, Target(Mesh(1)), Mesh(1))

    def test_bounded_raw_hash_preserves_signed_zero_and_rejects_nonlogical_layout(self):
        positive = torch.tensor([[0., 1.]], dtype=torch.bfloat16)
        negative = torch.tensor([[-0., 1.]], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(positive, negative))
        self.assertNotEqual(candidate.logical_byte_hash(positive), candidate.logical_byte_hash(negative))
        value = torch.arange(448).reshape(7, 64).to(torch.bfloat16)
        with patch.object(candidate, 'HASH_CHUNK_BYTES', 7):
            self.assertEqual(candidate.logical_byte_hash(value), hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest())
        for invalid in (value.t(), value.float(), torch.empty(7, 64, dtype=torch.bfloat16, device='meta')):
            with self.assertRaises(ValueError): candidate.logical_byte_hash(invalid)

    def test_no_CPU_or_incomplete_reference_can_publish_actual_all410_pass(self):
        mesh = Mesh(1); target = Target(mesh)
        reference = {'global_shape': [7, 64], 'global_stride': [64, 1],
            'dtype': str(torch.bfloat16), 'placements': [{'kind': 'Shard', 'dim': 0}],
            'mesh_ranks': list(range(6)), 'mesh_device_type': 'cuda', 'requires_grad': False, 'is_leaf': True,
            'source_coordinate': 0, 'logical_shards': [dict(local_shape=[2, 64], local_stride=[64, 1], sha256='0' * 64)] * 6}
        names = {f'fixture{i}': candidate.target_metadata(target, mesh) for i in range(410)}
        refs = {name: reference for name in names}
        policy = SimpleNamespace(get_parameter=lambda name: target)
        with self.assertRaisesRegex(ValueError, 'CUDA logical'):
            candidate.compare_assigned_local(policy, refs, names, mesh)
        with self.assertRaisesRegex(ValueError, '410'):
            candidate.compare_assigned_local(policy, {}, names, mesh)
        with self.assertRaisesRegex(ValueError, 'world6'):
            candidate.finish_verification(policy, mesh, {'targets': names, 'references': refs})
        with self.assertRaises(AttributeError): candidate.verification_report(policy)

    def test_generated_initializer_reaches_original_distribution_after_exact_source_branch(self):
        from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
        class StopBeforeTransport(Exception): pass
        observed = []
        for rank in (0, 1):
            mesh = Mesh(rank); target = Target(mesh); data = packed(); mode = scheme()
            name = 'text_model.layers.0.self_attn.q_proj.base_layer.weight'
            stem = 'model.language_model.layers.0.self_attn.q_proj'
            class Reader:
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def keys(self): return [stem + '.' + key for key in data]
                def get_tensor(self, key): return data[key.rsplit('.', 1)[1]]
            tied = torch.empty(1, dtype=torch.bfloat16, device='meta')
            policy = SimpleNamespace(text_model=SimpleNamespace(layers=[object() for _ in range(60)],
                embed_tokens=SimpleNamespace(weight=tied)), lm_head=SimpleNamespace(weight=tied),
                parameters=lambda: iter([tied]), state_dict=lambda: {name: target})
            wrapping = []
            def transport(value, actual_mesh, placements):
                observed.append((rank, value.clone(), actual_mesh, placements))
                raise StopBeforeTransport
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary); (base / 'config.json').write_text(json.dumps({'quantization_config': {}}))
                with patch.dict(candidate.init_policy.__globals__, {'BASE': base}), \
                        patch('torch.distributed.get_world_size', return_value=6), \
                        patch('torch.distributed.init_device_mesh', return_value=mesh), \
                        patch('torch.distributed.fsdp.fully_shard', side_effect=lambda *args, **kwargs: wrapping.append((args, kwargs))), \
                        patch('torch.distributed.tensor.DTensor', Target), \
                        patch('torch.distributed.tensor.distribute_tensor', side_effect=transport), \
                        patch('safetensors.safe_open', return_value=Reader()), \
                        patch('compressed_tensors.quantization.QuantizationConfig.model_validate',
                            return_value=SimpleNamespace(config_groups={'group_0': mode})), \
                        patch.object(PackedQuantizationCompressor, 'decompress', wraps=PackedQuantizationCompressor.decompress) as decode:
                    with self.assertRaises(StopBeforeTransport): candidate.init_policy(policy, base)
                    self.assertEqual(decode.call_count, int(rank == 0))
                    self.assertEqual(len(wrapping), 61)
                    self.assertEqual([args[0] for args, _ in wrapping[:60]], policy.text_model.layers)
                    self.assertEqual(wrapping[-1], ((policy,), {'mesh': mesh, 'ignored_params': {tied}}))
                    self.assertIs(policy.lm_head.weight, tied)
            self.assertEqual(observed[-1][1].dtype, torch.bfloat16)
            self.assertEqual(tuple(observed[-1][1].shape), (7, 64))
            self.assertEqual(tuple(observed[-1][1].stride()), (64, 1))
            self.assertEqual(observed[-1][1].device.type, 'cpu')
            self.assertIs(observed[-1][2], mesh)
            self.assertEqual(observed[-1][3], (Shard(0),))
        self.assertTrue(torch.equal(observed[0][1], torch.full((7, 64), -8., dtype=torch.bfloat16)))

    def test_helpers_preserve_rng_and_COMMON_flags_and_receipt_is_tensor_free(self):
        previous = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=False)
        try:
            rng = torch.get_rng_state().clone()
            value = torch.arange(448).reshape(7, 64).to(torch.bfloat16)
            mesh = Mesh(0)
            candidate.source_logical_shards(value, Target(mesh), mesh)
            mesh = Mesh(1); candidate.placeholder_allowed(packed(), scheme(), Target(mesh), mesh)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            policy = SimpleNamespace(_rank0_packed_init_verification={'fixture_only': True, 'sha256': '0' * 64})
            report = candidate.verification_report(policy); report['fixture_only'] = False
            self.assertTrue(policy._rank0_packed_init_verification['fixture_only'])
            policy._rank0_packed_init_verification['tensor'] = value
            with self.assertRaises(TypeError): candidate.verification_report(policy)
        finally:
            torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


if __name__ == '__main__': unittest.main()
