"""Invoke the real nested timing wrappers with tiny CPU arithmetic and fake CUDA."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import qat_actor_native_marlin_linear_v4 as native
import actual_MLP_paired_FW_BCB_component_v2 as paired
import actual_MLP_megakernel_pair_BCB_component_v2 as mega
import launch_actual_MLP_paired_FW_BCB_parent_v2 as paired_parent
import launch_actual_MLP_megakernel_pair_BCB_parent_v2 as mega_parent


class Tiny(torch.nn.Module):
    def __init__(self, candidate=False):
        super().__init__()
        self._megakernel_enabled = candidate
        self._megakernel_meter = {'calls': 9 if candidate else 0, 'persistent_compute_launches': 9 if candidate else 0,
            'rows': [1024] * 8 + [575] if candidate else [], 'compiled_shared_bytes': [24576] * 9 if candidate else [],
            'call_API_seconds': [.01] * 9 if candidate else []}
    def forward(self, x): return x * 2


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def invoke(self, module, *, old=False, fail=False, candidate=False):
        source = module._paired_binding_source if module is paired else module._mega_binding_source
        call = source.measured_phase if old else module.measured_phase
        owner = {'control_group': '/CPU_fixture/' + module.UNIT, 'invocation_id': 'c' * 32}
        reads, clears = [], []
        def read_json(path):
            reads.append(Path(path))
            return owner if Path(path) == module.OUT / 'parent_owned_v1.json' else {**owner, 'invocation_id': 'old'}
        def read_text(path, *args, **kwargs):
            if str(path) == '/proc/self/cgroup': return '0::' + owner['control_group']
            self.assertEqual(path.parent, Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
            return str({'memory.current': 64, 'memory.peak': 128, 'memory.max': 8 * 2**30}[path.name])
        cache = SimpleNamespace(readout=lambda: {'CPU_cache': True}, clear=lambda: clears.append('dense'))
        with ExitStack() as stack:
            for name in ('synchronize', 'reset_peak_memory_stats'):
                stack.enter_context(patch.object(torch.cuda, name, return_value=None))
            for name in ('max_memory_allocated', 'max_memory_reserved'):
                stack.enter_context(patch.object(torch.cuda, name, return_value=128))
            stack.enter_context(patch.object(torch, 'are_deterministic_algorithms_enabled', return_value=True))
            stack.enter_context(patch.object(torch, 'is_deterministic_algorithms_warn_only_enabled', return_value=False))
            original_flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            stack.callback(setattr, torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction', original_flag)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            stack.enter_context(patch.object(module.shared, 'read_json', side_effect=read_json))
            stack.enter_context(patch.object(Path, 'read_text', read_text))
            stack.enter_context(patch.dict(os.environ, INVOCATION_ID='wrong' if fail else owner['invocation_id']))
            stack.enter_context(patch.object(native, 'cache_readout', side_effect=[{'native_forward_calls': 0}, {'native_forward_calls': 81}]))
            stack.enter_context(patch.object(native, 'clear_native_marlin_caches', side_effect=lambda: clears.append('native')))
            if old or fail:
                with self.assertRaisesRegex(RuntimeError, 'Actual admitted component owner changed'):
                    call(Tiny(candidate), torch.ones(2, 3, dtype=torch.bfloat16), torch.ones(2, 3, dtype=torch.bfloat16), 'cpu', cache)
            else:
                values, timing, _ = call(Tiny(candidate), torch.ones(2, 3, dtype=torch.bfloat16), torch.ones(2, 3, dtype=torch.bfloat16), 'cpu', cache)
                self.assertTrue(torch.equal(values['forward'], torch.full((2, 3), 2, dtype=torch.bfloat16)))
                self.assertTrue(torch.equal(values['input_gradient'], values['forward']))
                self.assertEqual(timing['actual_owned_memory']['peak_bytes'], 128)
                self.assertEqual(timing['actual_native_FW_calls'], 81)
                if module is mega: self.assertEqual(timing['actual_megakernel']['calls'], 9 if candidate else 0)
        self.assertEqual(clears, ['dense', 'native'])
        if not old: self.assertEqual(reads, [module.OUT / 'parent_owned_v1.json'])

    def test_real_old_failure_and_full_new_nested_measurement_chain(self):
        for module in (paired, mega):
            self.invoke(module, old=True)
            self.invoke(module)
        self.invoke(mega, candidate=True)

    def test_changed_actual_owner_refuses_and_clears_both_caches(self):
        for module in (paired, mega): self.invoke(module, fail=True)

    def test_numeric_code_lifetime_guard_and_effective_globals_unchanged(self):
        for module, old in ((paired, paired._paired_binding_source), (mega, mega._mega_binding_source)):
            self.assertIs(module.mapped_dense, old.mapped_dense)
            self.assertIs(module.memory_snapshot.__code__, old.memory_snapshot.__code__)
            self.assertIs(module.measured.__code__, old.measured.__code__)
            self.assertIs(module.measured_phase.__globals__['measured'], module.measured)
            self.assertIs(module.run_component.__globals__['memory_snapshot'], module.memory_snapshot)
            self.assertIs(module.run.__globals__['_run'], module.run_component)
            self.assertIs(module._mlp_v2_source.measured.__globals__['memory_snapshot'], module.memory_snapshot)
            self.assertEqual(module.CONTRACT, old.CONTRACT)
        self.assertIs(mega._mega_previous_source.measured.__globals__['_mlp_v2_source'], mega._mlp_v2_source)

    def test_exact_new_configs_parents_and_wrong_namespace_preflight(self):
        for module, parent, old, port in ((paired, paired_parent, paired._paired_binding_source, 29821),
                (mega, mega_parent, mega._mega_binding_source, 29822)):
            row = json.loads(module.CONFIG.read_text()); prior = json.loads(old.CONFIG.read_text())
            self.assertEqual(row['component_contract'], prior['component_contract'])
            self.assertEqual(row['resource_request']['ports'], [port])
            self.assertEqual(row['resource_request']['artifact_root'], str(module.OUT))
            self.assertEqual(row['command'][-3], str(Path(module.__file__)))
            self.assertTrue(all(row['source_sha256'][key] == value for key, value in prior['source_sha256'].items()))
            self.assertIs(parent.build.__globals__['probe'], module)
            self.assertIs(parent.main.__globals__['live_preflight'], parent.live_preflight)
            with patch.object(module.shared, 'read_json', return_value=prior):
                with self.assertRaisesRegex(RuntimeError, 'Exact actual MLP'): module.preflight('CPU_wrong_namespace')


if __name__ == '__main__': unittest.main()
