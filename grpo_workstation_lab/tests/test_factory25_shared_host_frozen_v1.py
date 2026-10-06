"""Small structural/provider fixtures only; no real checkpoint or GPU work."""
import ast
import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'adapters'))
import qat_bf16_recomputed_policy_v25_shared_host_frozen_v1 as candidate


def meta_fixture():
    policy = torch.nn.Module(); policy.text_model = torch.nn.Module()
    policy.text_model.layers = torch.nn.ModuleList()
    for index in range(60):
        layer = torch.nn.Module()
        for projection in range(7 if index < 50 else 6):
            module = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16, device='meta')
            module.weight.requires_grad_(False)
            module._actor_native_marlin_spec = {'shape': (2, 3), 'layer': index,
                'stem': f'model.language_model.layers.{index}.p{projection}'}
            setattr(layer, 'p' + str(projection), module)
        layer.norm = torch.nn.Linear(3, 3, bias=False, dtype=torch.bfloat16, device='meta')
        layer.norm.weight.requires_grad_(False)
        policy.text_model.layers.append(layer)
    policy.text_model.embed_tokens = torch.nn.Embedding(2, 3, dtype=torch.bfloat16, device='meta')
    policy.text_model.embed_tokens.weight.requires_grad_(False)
    policy.lm_head = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16, device='meta')
    policy.lm_head.weight = policy.text_model.embed_tokens.weight
    return policy


class SharedFrozenFactory(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.distributed.is_initialized())

    def test_exact_physical_exclusion_preserves_installed_managed_order(self):
        from torch.distributed.fsdp._fully_shard._fsdp_init import _get_managed_states
        policy = meta_fixture(); selected = candidate.selected_targets(policy)
        ignored = {module.weight for module, _ in selected.values()}
        self.assertEqual(len(ignored), 410)
        for layer in policy.text_model.layers:
            exact = candidate.ignored_in_layer(layer, selected)
            self.assertEqual({id(p) for p in exact}, {id(m.weight) for m in layer.children()
                if hasattr(m, '_actor_native_marlin_spec')})
            params, _ = _get_managed_states(list(layer.modules()), ignored_params=exact)
            self.assertEqual(params, [layer.norm.weight])
        # Independent trainable LoRA-like parameters stay registered and ordered.
        layer = policy.text_model.layers[0]
        layer.lora_A = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16, device='meta')
        layer.lora_B = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16, device='meta')
        managed, _ = _get_managed_states(list(layer.modules()), ignored_params=candidate.ignored_in_layer(layer, selected))
        self.assertEqual([id(p) for p in managed], [id(layer.norm.weight), id(layer.lora_A.weight), id(layer.lora_B.weight)])

    def test_exact_source_shape_dtype_stride_and_storage_alias(self):
        policy = meta_fixture(); selected = candidate.selected_targets(policy)
        name = next(iter(selected)); module, spec = selected[name]; target = module.state_dict()['weight']
        view = torch.arange(6).reshape(2, 3).to(torch.bfloat16)
        self.assertIs(candidate.load_shared_dense(name, spec['stem'] + '.weight', target, selected, lambda *args: view), view)
        for value in (view.float(), view.t(), view.detach().requires_grad_(True), torch.empty(2, 3, dtype=torch.bfloat16, device='meta')):
            with self.assertRaises((ValueError, RuntimeError)):
                candidate.load_shared_dense(name, spec['stem'] + '.weight', target, selected, lambda *args: value)
        with self.assertRaises(ValueError): candidate.load_shared_dense(name, 'wrong.weight', target, selected, lambda *args: view)
        with self.assertRaises(ValueError): candidate.load_shared_dense(name, spec['stem'] + '.weight', target.clone(), selected, lambda *args: view)

    def test_generated_loader_all61_wraps_and_original_non_target_cuda_path(self):
        from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
        policy = meta_fixture(); selected = candidate.selected_targets(policy); calls, wraps = [], []
        owner = object()
        def dense(name, spec):
            calls.append((name, spec)); return torch.zeros(spec['shape'], dtype=torch.bfloat16)
        bound = candidate.setup_shared_host_backing(dense, lambda spec: None, owner)
        class StopOriginalCuda(Exception): pass
        raw = torch.ones(3, 3, dtype=torch.bfloat16)
        class Reader:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def keys(self): return ['model.language_model.layers.0.norm.weight']
            def get_tensor(self, key):
                self_key = 'model.language_model.layers.0.norm.weight'
                if key != self_key: raise AssertionError('Unexpected target payload read')
                return raw
        original_to = torch.Tensor.to
        def checked_to(value, *args, **kwargs):
            if kwargs.get('device') == 'cuda':
                self.assertIs(value, raw); raise StopOriginalCuda
            return original_to(value, *args, **kwargs)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); (base / 'config.json').write_text(json.dumps({'quantization_config': {}}))
            with patch.dict(bound.init_policy.__globals__, {'BASE': base}), \
                    patch('torch.distributed.get_world_size', return_value=6), \
                    patch('torch.distributed.init_device_mesh', return_value=object()), \
                    patch('torch.distributed.fsdp.fully_shard', side_effect=lambda *a, **k: wraps.append((a, k))), \
                    patch('safetensors.safe_open', return_value=Reader()), \
                    patch('compressed_tensors.quantization.QuantizationConfig.model_validate',
                        return_value=SimpleNamespace(config_groups={'group_0': object()})), \
                    patch.object(PackedQuantizationCompressor, 'decompress', side_effect=AssertionError('Selected dense decode forbidden')), \
                    patch.object(torch.Tensor, 'to', checked_to):
                with self.assertRaises(StopOriginalCuda): bound.init_policy(policy, base)
        self.assertEqual(len(calls), 7)
        self.assertEqual([args[0] for args, _ in wraps[:-1]], list(policy.text_model.layers))
        self.assertEqual(len(wraps), 61)
        self.assertEqual({id(p) for p in wraps[-1][1]['ignored_params']},
            {id(module.weight) for module, _ in selected.values()} | {id(policy.text_model.embed_tokens.weight)})
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)

    def test_assigned_parameter_retains_exact_caller_view(self):
        policy = meta_fixture(); selected = candidate.selected_targets(policy)
        loaded = {}
        for name, (module, spec) in selected.items():
            value = torch.zeros(spec['shape'], dtype=torch.bfloat16)
            module.weight = torch.nn.Parameter(value, requires_grad=False); loaded[name] = value
        candidate.require_assigned_views(policy, selected, loaded)
        name = next(iter(selected)); module, _ = selected[name]
        module.weight = torch.nn.Parameter(loaded[name].clone(), requires_grad=False)
        with self.assertRaises(ValueError): candidate.require_assigned_views(policy, selected, loaded)

    def test_isolated_bound_factory_no_global_mutation_and_original_attention(self):
        policy = meta_fixture(); owner = object(); invoked = []
        old_init, old_make = candidate.factory25.init_policy, candidate.factory25.make_policy
        flags = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        rng = torch.get_rng_state().clone()
        bound = candidate.setup_shared_host_backing(lambda *args: None, lambda spec: None, owner)
        with patch.object(candidate.factory25, 'make_policy', return_value=policy), \
                patch.object(candidate.shared, 'native_marlin_shared_host_dense_vjp', side_effect=lambda *args: invoked.append(args) or args[0]):
            self.assertIs(bound.make_policy(Path('/invalid_CPU_fixture_only')), policy)
            module = policy.text_model.layers[0].p0
            x = torch.zeros(1, 3, dtype=torch.bfloat16)
            self.assertIs(module.forward(x), x)
        self.assertIs(candidate.factory25.init_policy, old_init); self.assertIs(candidate.factory25.make_policy, old_make)
        self.assertEqual(inspect.signature(bound.init_policy), inspect.signature(old_init))
        self.assertIs(policy._shared_host_frozen_backing_owner, owner)
        self.assertIs(invoked[0][1], module.weight)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(flags, (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()))
        self.assertFalse(bound.production_admission)

    def test_inverse_AST_retains_original_initializer(self):
        class Restore(ast.NodeTransformer):
            def visit_Assign(self, node):
                target = ast.unparse(node.targets[0])
                if target in ('selected', 'ignored') or target.startswith('policy._shared_host_frozen_'): return None
                if target == 'loaded[name]': node.value = node.value.orelse
                return self.generic_visit(node)
            def visit_If(self, node):
                if ast.unparse(node.test) == 'name in selected': return node.orelse[0]
                return self.generic_visit(node)
            def visit_Call(self, node):
                if ast.unparse(node.func) == 'fully_shard':
                    if ast.unparse(node.args[0]) == 'layer': node.keywords = [k for k in node.keywords if k.arg != 'ignored_params']
                    else: node.keywords[-1].value = ast.parse('{tied}', mode='eval').body
                return self.generic_visit(node)
            def visit_Expr(self, node):
                if ast.unparse(node).startswith('require_assigned_views('): return None
                return self.generic_visit(node)
        restored = Restore().visit(copy.deepcopy(candidate._tree))
        self.assertEqual(ast.dump(restored, include_attributes=False), ast.dump(candidate._original_tree, include_attributes=False))


if __name__ == '__main__': unittest.main()
