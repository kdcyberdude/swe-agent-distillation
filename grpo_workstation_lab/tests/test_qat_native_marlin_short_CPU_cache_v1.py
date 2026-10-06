"""CPU cache lifetime, short-scope/memory bounds and profiling; no CUDA/vllm."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
import tempfile
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import qat_native_marlin_short_CPU_cache_scope_v1 as storage
import qat_actor_native_marlin_linear_v1 as old
import qat_actor_native_marlin_linear_v4 as native
import qat_actor_eager_native_norm_forward_v2 as norm
import qat_native_marlin_short_CPU_cache_worker_v1 as worker
import qat_native_marlin_short_CPU_cache_partial_comparison_v1 as partial
import qat_native_marlin_short_CPU_cache_partial_worker_v1 as partial_worker
sys.path.insert(0, str(G / 'tests'))
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy


def inputs(combined=8767, actions=2032):
    return {'rollouts': [NS(segments=[NS(input_ids=[1] * combined,
        action_mask=[False] * (combined-actions) + [True] * actions)])]}


class ShortCacheChecks(unittest.TestCase):
    def tearDown(self):
        native.clear_native_marlin_caches()
        self.assertFalse(storage._ACTIVE_SCOPE)
        self.assertFalse(torch.cuda.is_initialized())

    def test_shape_and_same_workload_memory_bounds_refuse_32k(self):
        self.assertTrue(storage.workload_bounds(inputs(16384, 8192))['whole_CPU_cache_shape_eligible'])
        for combined, actions in ((16385, 1), (16384, 8193), (32768, 16384)):
            self.assertFalse(storage.workload_bounds(inputs(combined, actions))['whole_CPU_cache_shape_eligible'])
        self.assertTrue(storage.memory_gate(48*2**30, 200*2**30, 160*2**30, 32*2**30)['whole_CPU_cache_memory_eligible'])
        self.assertFalse(storage.memory_gate(146*2**30, 200*2**30, 160*2**30, 32*2**30)['whole_CPU_cache_memory_eligible'])
        self.assertFalse(storage.memory_gate(48*2**30, 123*2**30, 160*2**30, 32*2**30)['whole_CPU_cache_memory_eligible'])

    def test_exact_user_slice_owner_and_wrong_owner_invocation_cgroup_refused(self):
        cgroup = '/user.slice/user-1000.slice/user@1000.service/app.slice/grpo-lab-cpu.service'
        expected = {'unit': 'grpo-lab-cpu.service', 'artifact_root': '/CPU/fake-artifact'}
        manifest = {'unit': expected['unit'], 'resource_request': {'artifact_root': expected['artifact_root']}}
        admission = {'manifest_sha256': 'a'*64, 'root_authorized_once': True}
        owner = {'unit': expected['unit'], 'invocation_id': 'CPU-fake-invocation',
            'control_group': cgroup, 'main_start_ticks': 123}
        storage.owned_memory_identity(expected, manifest, admission, owner, cgroup,
            'CPU-fake-invocation', 'a'*64, 123, cgroup)
        for keyword, value in (('cgroup', '/system.slice/grpo-lab-cpu.service'),
            ('invocation', 'stale-invocation'), ('manifest_sha', 'b'*64), ('main_start', 124),
            ('main_cgroup', '/user.slice/wrong.service')):
            kwargs = {'cgroup': cgroup, 'invocation': 'CPU-fake-invocation', 'manifest_sha': 'a'*64,
                'main_start': 123, 'main_cgroup': cgroup, keyword: value}
            with self.assertRaisesRegex(RuntimeError, 'differ'):
                storage.owned_memory_identity(expected, manifest, admission, owner, **kwargs)

    def test_partial_exact_first_real_call_keys_original_weights_and_namespace(self):
        records, native_values, denominators, intervals, advantages = fixture()
        learner = partial_worker.learner
        rollouts = [learner.old.resum.Rollout.from_dict({**record, 'reward': index % 2, 'reward_source': 'synthetic'})
            for index, record in enumerate(records)]
        prepared = {'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False,
            'plan': partial.planner.plan(records, native_values, denominators, intervals, advantages)}
        identities = [id(segment) for rollout in rollouts for segment in rollout.segments]
        with patch.object(partial.baseline, 'prepare', return_value=prepared):
            checked = partial.prepare('CPU-mocked-full-preparation')
        self.assertIs(checked, prepared)
        self.assertIs(checked['advantages'], advantages)
        self.assertEqual([id(segment) for rollout in checked['rollouts'] for segment in rollout.segments], identities)
        expected = {learner.call_key(rollout, segment) for rank in range(6)
            for rollout, segment, _, real in partial.baseline.effective_schedule(rollouts, advantages, rank)[:1] if real}
        self.assertEqual(checked['cache_selected_keys'], expected)
        self.assertEqual(len(expected), 6)
        self.assertEqual(len(checked['cache_active_segments']), 6)
        self.assertEqual(checked['plan']['original_calls'], 12)
        self.assertTrue(all(call['compaction_action_count'] == 3 and call['compaction_count'] == 6
            for chain in checked['plan']['chains'] for call in chain['call_slices']))
        for name in ('run', 'owned_start', 'load_checkpoint1', 'save_gradients'):
            self.assertIs(getattr(partial_worker, name).__globals__, partial_worker.__dict__)
        manifest = {'partial_workload': True, 'selected_original_calls': 6,
            'selection': 'first_real_original_call_per_rank'}
        with patch.object(partial_worker, '_full_preflight', return_value=(manifest, {}, checked)):
            self.assertIs(partial_worker.preflight(Path('/CPU/no-file'))[2], checked)
            manifest['partial_workload'] = False
            with self.assertRaisesRegex(ValueError, 'Explicit partial'): partial_worker.preflight(Path('/CPU/no-file'))

    def test_partial_API_original_backward_full_native_audit_subset_coverage_no_step(self):
        learner = partial_worker.learner
        records, values, denominators, intervals, advantages = fixture()
        records = [{**record, 'reward': index % 2, 'reward_source': 'synthetic'}
            for index, record in enumerate(records)]
        rollouts = [learner.old.resum.Rollout.from_dict(record) for record in records]
        policy = CausalToy(); optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        checksum = learner.adapter_checksum(state(policy))
        selected = [[learner.call_key(*partial.selected_schedule(rollouts, advantages, rank)[0][:2])]
            for rank in range(6)]
        def gather(output, local):
            self.assertEqual(local, selected[0]); output[:] = selected
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); prepared = root / 'prepared.json'; prepared.write_text(json.dumps(records))
            current = root / 'native.json'; current.write_text('{}')
            data = {'plan': partial.planner.plan(records, values, denominators, intervals, advantages),
                'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False, 'group_iteration': 3,
                'checkpoint_metadata': {'adapter_sha256': checksum}, 'prepared_path': prepared,
                'prepared_sha256': learner.old.file_sha256(prepared), 'native_current_path': current,
                'native_current_sha256': learner.old.file_sha256(current)}
            data['cache_selected_keys'] = partial.selected_keys(data)
            with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
                patch.object(learner, '_NATIVE_VALUES', values), patch.object(learner, '_ACCUMULATED', set()),
                patch.object(learner, '_ADAPTER_BEFORE', checksum), patch.object(learner, '_OPTIMIZER_STEPS', 0),
                patch.object(learner, '_ACTIVE_ADMISSION', None), patch.object(learner, '_AUDIT_DIRECTORY', None),
                patch.object(learner, 'CONTRACT', {**learner.CONTRACT, 'policy_factory': 'qat_bf16_recomputed_policy_v25'}),
                patch.object(learner.old.resum, 'adapter_state', side_effect=state),
                patch.object(learner.old, 'frozen_base_fingerprints', return_value={'CPU_fixture': 'same'}),
                patch.object(learner.old, 'assert_frozen_base'),
                patch.object(learner, 'audit_rollout_parity', return_value={'CPU_fixture_not_native': True}) as audit,
                patch.object(partial, 'require_replicated_head', return_value={'CPU_fixture_not_FSDP': True}),
                patch.object(torch.distributed, 'get_world_size', return_value=6),
                patch.object(torch.distributed, 'get_rank', return_value=0),
                patch.object(torch.distributed, 'all_gather_object', side_effect=gather),
                patch.object(torch.distributed, 'all_reduce'),
                patch.object(optimizer, 'step', side_effect=AssertionError('Forbidden')) as step):
                result = partial.partial_baseline_branch(policy, optimizer, data, 'cpu', root / 'audit', {}, 'baseline')
            self.assertEqual(len(audit.call_args.args[1]), 2)  # Full original native audit retained.
            self.assertEqual(result['training_macro_rounds'], 1)
            self.assertEqual(result['real_call_forwards'], 1)
            self.assertEqual(result['original_group_calls'], 12)
            self.assertEqual(result['selected_original_calls'], 6)
            self.assertTrue(result['original_native_objective_loss_exact'])
            self.assertTrue(result['partial_workload'])
            self.assertFalse(result['complete_group_backward'])
            self.assertFalse(result['complete_cycle_verified'])
            self.assertFalse(result['production_admission'])
            step.assert_not_called()

    def test_same_V4_GPU_objects_norm_clear_and_exact_32k_fallback_restore(self):
        original = native._current_layer, native.CPU_LIMIT_BYTES, native._native_prepared
        objects = native._CPU_CACHE, native._GPU_CACHE, native._METRICS
        self.assertIs(norm.clear_native_marlin_gpu_cache, native.clear_native_marlin_gpu_cache)
        with storage.cache_scope(inputs(), True) as profile:
            self.assertIs(native._current_layer.__globals__, native.__dict__)
            self.assertIs(native._current_layer.__code__, old._current_layer.__code__)
            self.assertEqual(native.CPU_LIMIT_BYTES, storage.FULL_CPU_BYTES)
            native._current_layer(0, 0)
            native._CPU_CACHE['tiny'] = (torch.zeros(2, dtype=torch.int32),)
            native._METRICS['CPU_prepared_bytes'] = 8
            norm.clear_native_marlin_gpu_cache()
            self.assertFalse(native._GPU_CACHE)
            native._current_layer(0, 0)
            self.assertIn('tiny', native._CPU_CACHE)
            native._current_layer(0, 1)
            self.assertIn('tiny', native._CPU_CACHE)
            with self.assertRaisesRegex(RuntimeError, 'Overlapping'):
                with storage.cache_scope(inputs(), True): pass
        self.assertTrue(profile['whole_CPU_cache_enabled'])
        self.assertEqual((native._current_layer, native.CPU_LIMIT_BYTES, native._native_prepared), original)
        for before, after in zip(objects, (native._CPU_CACHE, native._GPU_CACHE, native._METRICS)):
            self.assertIs(before, after)
        with self.assertRaisesRegex(RuntimeError, 'CPU-test-exception'):
            with storage.cache_scope(inputs(32768, 16384), True) as fallback:
                self.assertFalse(fallback['whole_CPU_cache_enabled'])
                self.assertIs(native._current_layer, original[0])
                self.assertEqual(native.CPU_LIMIT_BYTES, original[1])
                self.assertIs(native._native_prepared, original[2])
                self.assertFalse(fallback['instrumented'])
                native._current_layer(0, 0)
                native._CPU_CACHE['tiny'] = (torch.zeros(2, dtype=torch.int32),)
                native._METRICS['CPU_prepared_bytes'] = 8
                norm.clear_native_marlin_gpu_cache(); native._current_layer(0, 0)
                self.assertFalse(native._CPU_CACHE)
                raise RuntimeError('CPU-test-exception')
        self.assertEqual((native._current_layer, native.CPU_LIMIT_BYTES, native._native_prepared), original)

    def test_profile_counts_repack_and_hashes_same_bytes_without_GPU(self):
        def fake(spec, device):
            key = (spec['path'], spec['group_stems'], spec['group_shape'])
            native._current_layer(device.index, spec['layer'])
            if key not in native._CPU_CACHE:
                native._CPU_CACHE[key] = (torch.tensor([1, 2], dtype=torch.int32),
                    torch.tensor([.5, 1.], dtype=torch.bfloat16))
                native._METRICS['native_repack_calls'] += 1
                native._METRICS['CPU_prepared_bytes'] += 12
            return native._cache_current_layer(device.index, spec['layer'], key, native._CPU_CACHE[key])
        specs = [{'path': '/CPU-fake-never-opened', 'group_stems': (f'layer{index}',),
            'group_shape': (2, 2), 'layer': index} for index in range(2)]
        profiles = []
        with patch.object(native, '_native_prepared', side_effect=fake):
            for enabled in (False, True):
                with storage.cache_scope(inputs(), enabled) as profile:
                    for spec in (specs[0], specs[0]): native._native_prepared(spec, NS(index=0))
                    norm.clear_native_marlin_gpu_cache()
                    for spec in (specs[0], specs[1], specs[0]): native._native_prepared(spec, NS(index=0))
                profiles.append(profile)
        self.assertEqual([profile['native_prepared_calls'] for profile in profiles], [5, 5])
        self.assertEqual([profile['prepare_calls_that_repacked'] for profile in profiles], [4, 2])
        self.assertEqual(profiles[0]['prepared_buffers'], profiles[1]['prepared_buffers'])
        self.assertEqual(profiles[0]['prepared_unique_bytes'], 24)
        for profile in profiles:
            self.assertGreater(profile['prepared_buffer_hash_seconds'], 0)
            self.assertGreater(profile['native_prepared_wall_seconds'], 0)

    def test_original_math_AST_namespace_and_beforeCUDA_worker_admission(self):
        def nodes(module):
            return {node.name: node for node in ast.parse(Path(module.__file__).read_text()).body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for name in ('_native_forward', 'NativeMarlinFixedBase', 'native_marlin_fixed_base', '_native_linear_forward'):
            self.assertEqual(ast.dump(nodes(old)[name], include_attributes=False),
                ast.dump(nodes(native)[name], include_attributes=False))
        for name in ('run', 'owned_start', 'load_checkpoint1', 'save_gradients'):
            self.assertIs(getattr(worker, name).__globals__, worker.__dict__)
        manifest = {'cache_storage_diagnostic': True, 'resource_request': {
            'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
            'artifact_root': '/CPU/fake-artifact'}, 'unit': 'grpo-lab-cpu.service'}
        workload = inputs()
        with patch.object(worker, '_comparison_preflight', return_value=(manifest, {}, workload)):
            self.assertEqual(worker.preflight(Path('/CPU/no-file'))[2]['cache_resource_bounds']['peak_budget_bytes'], 160*2**30)
            workload['rollouts'] = inputs(32768, 16384)['rollouts']
            with self.assertRaisesRegex(ValueError, 'only admits'): worker.preflight(Path('/CPU/no-file'))
        self.assertNotIn('vllm', sys.modules)


if __name__ == '__main__':
    unittest.main()
