"""Focused isolated full-group step, ownership, diagnostic state and timer checks."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration'), str(G / 'tests')]
import BASE_cache_matched_cycle_common_v1 as common
import BASE_cache_matched_cycle_comparison_v1 as api
import BASE_cache_matched_cycle_update_worker_v1 as update
import BASE_cache_matched_cycle_restore_worker_v1 as restore
import launch_BASE_cache_matched_cycle_parent_v1 as parent
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy


class MatchedCycleChecks(unittest.TestCase):
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_actual_complete_original144_and_guard_cleanup_only_delta(self):
        group = G / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
        inputs = api.prepare(group / 'prepared_rollouts.json', group / 'preparation_proof.json',
            group / 'native_current_head_values_v1/native_current_values.json')
        self.assertEqual(inputs['plan']['original_calls'], 144)
        self.assertEqual((common.learner._GROUP['actions'], common.learner._GROUP['interval_count']), (61527, 13))
        keys = []
        for rank in range(6):
            schedule = api.full.effective_schedule(inputs['rollouts'], inputs['advantages'], rank)
            self.assertEqual(len(schedule), 24); self.assertTrue(all(row[3] for row in schedule))
            keys += [common.learner.call_key(*row[:2]) for row in schedule]
        self.assertEqual(len(set(keys)), 144); self.assertEqual(set(keys), set(common.learner._NATIVE_VALUES))
        original = copy.deepcopy(api.full._tree)
        original.body[0].name = '_guarded_full_backward'
        original.body[0].body = [node for node in original.body[0].body
            if not (isinstance(node, ast.Assign) and ast.unparse(node) in api._removed
                and original.body[0].body.index(node) > next(i for i, row in enumerate(original.body[0].body) if isinstance(row, ast.For)))]
        for node in ast.walk(original):
            if isinstance(node, ast.Constant) and node.value == 'isolated_zero_step_context_not_training_admission':
                node.value = 'isolated_diagnostic_cycle_not_production_admission'
        self.assertEqual(ast.dump(api._tree, include_attributes=False), ast.dump(original, include_attributes=False))
        self.assertEqual(api._removed, ['learner._ACCUMULATED = set()', 'learner._ADAPTER_BEFORE = None'])

    def test_actual_CPU_backward_coverage_arms_original_guard_one_step(self):
        learner = common.learner
        records, values, denominators, intervals, advantages = fixture()
        advantages[('synthetic-test', 'attempt-3')] = -.5
        records = [{**row, 'reward': i % 2, 'reward_source': 'synthetic'} for i, row in enumerate(records)]
        rollouts = [learner.old.resum.Rollout.from_dict(row) for row in records]
        policy = CausalToy(); optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        checksum = learner.adapter_checksum(state(policy))
        expected = [[learner.call_key(*entry[:2]) for entry in api.full.effective_schedule(rollouts, advantages, rank)] for rank in range(6)]
        def gather(output, local): self.assertEqual(local, expected[0]); output[:] = expected
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); prepared = root / 'prepared.json'; prepared.write_text(json.dumps(records))
            current = root / 'native.json'; current.write_text('{}')
            inputs = {'plan': api.full.planner.plan(records, values, denominators, intervals, advantages),
                'rollouts': rollouts, 'advantages': advantages, 'zero_variance': False, 'group_iteration': 1,
                'initial_BASE_diagnostic': True, 'initial_adapter_sha256': checksum, 'prepared_path': prepared,
                'prepared_sha256': learner.old.file_sha256(prepared), 'native_current_path': current,
                'native_current_sha256': learner.old.file_sha256(current)}
            with (patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}),
                patch.object(learner, '_NATIVE_VALUES', values), patch.object(learner, '_ACCUMULATED', set()),
                patch.object(learner, '_ADAPTER_BEFORE', checksum), patch.object(learner, '_OPTIMIZER_STEPS', 0),
                patch.object(learner, '_ACTIVE_ADMISSION', None), patch.object(learner, '_AUDIT_DIRECTORY', None),
                patch.object(learner.old.resum, 'adapter_state', side_effect=state),
                patch.object(learner.old, 'frozen_base_fingerprints', return_value={'CPU_fixture': 'same'}),
                patch.object(learner.old, 'assert_frozen_base'),
                patch.object(learner, 'audit_rollout_parity', return_value={'CPU_fixture_not_native': True}),
                patch.dict(api._guarded_full_backward.__globals__, {'require_replicated_head': lambda policy: {'CPU_fixture_not_FSDP': True}}),
                patch.object(torch.distributed, 'get_world_size', return_value=6), patch.object(torch.distributed, 'get_rank', return_value=0),
                patch.object(torch.distributed, 'all_gather_object', side_effect=gather), patch.object(torch.distributed, 'all_reduce')):
                result = api._full_baseline(policy, optimizer, inputs, 'cpu', root / 'audit', {}, 'baseline')
                self.assertEqual(sorted(learner._ACCUMULATED), expected[0]); self.assertEqual(learner._ADAPTER_BEFORE, checksum)
                before = policy.adapter.detach().clone()
                update.clip_and_step(policy, optimizer, result['grad_norm'])
                self.assertEqual(learner._OPTIMIZER_STEPS, 1); self.assertFalse(torch.equal(before, policy.adapter))
                self.assertEqual(set(common.state_summary(optimizer.state_dict())['optimizer_step_values']), {1.})
                with self.assertRaisesRegex(RuntimeError, 'Exactly one complete-group'): update.clip_and_step(policy, optimizer, result['grad_norm'])

    def test_candidate_negative_saved_before_step_and_no_new_tolerance(self):
        negative = {'all_six_ranks_exact_equal': False, 'global_unequal_elements': 1, 'global_max_abs_difference': .125,
            'global_relative_l2_difference': .25, 'comparison_tolerance': None}
        result = {'losses': [1.], 'grad_norm': 2., 'all240_packed_buffers_match_baseline': True,
            'all_original_call_selected_forward_outputs_exact_equal': True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); baseline = {'diagnostic_gradients': {'path': str(root / 'old'), 'sha256': 'CPU'},
                'backward': {'losses': [1.], 'grad_norm': 2.}}
            with (patch.object(update, 'phase_record', return_value=baseline), patch.object(update.controls, 'digest', return_value='CPU'),
                patch.object(update, 'compare_gradients', return_value=negative), patch.object(torch.distributed, 'all_reduce'),
                patch.object(update.learner, '_OPTIMIZER_STEPS', 0), patch.object(update.learner, 'guarded_optimizer_step') as step):
                with self.assertRaisesRegex(ValueError, 'optimizer step is refused'):
                    update.compare_before_step(root / 'manifest', {}, 'whole_cpu_cache_short_local_head8', 0, result, {}, 'cpu', root)
            raw = json.loads((root / 'comparison-before-step-rank0.json').read_text())
            self.assertFalse(raw['all_six_ranks_exact_equal']); self.assertIsNone(raw['comparison_tolerance'])
            self.assertEqual(raw['candidate_optimizer_steps_at_comparison'], 0); step.assert_not_called()

    def test_metadata_and_original_reader_refusal_cache_release_bindings(self):
        manifest = {'resource_request': {'artifact_root': '/CPU_fixture'}, 'source_sha256': {'CPU': 'x'},
            'benchmark_prepared_rollouts': '/CPU_prepared'}
        with patch.object(common.controls, 'digest', return_value='a' * 64), patch.dict(os.environ, {'INVOCATION_ID': 'CPU'}):
            metadata = common.diagnostic_metadata(manifest, 'whole_cpu_cache_short_local_head8', 'b' * 64, 'c' * 64,
                [{'optimizer': 'd' * 64, 'rng': 'e' * 64}] * 6)
        self.assertFalse({'updates_completed', 'applied_prepared_sha256', 'policy_version', 'contract'}.intersection(metadata))
        self.assertEqual(metadata['diagnostic_runtime_profile']['candidate_CPU_limit_bytes'], 16535715840)
        self.assertEqual(metadata['unchanged_math_source_contract'], common.learner.CONTRACT)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / 'training_state.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'Resume identity'):
                common.learner.verify_resume(root, 'diag', 'b'*64, common.controls.CHECKPOINT_SHA, 'z'*64)
        self.assertTrue(common.require_cache_closed()['whole_CPU_cache_scope_closed'])
        with patch.object(api.storage.native, '_current_layer', lambda *args: None):
            with self.assertRaisesRegex(ValueError, 'released before'): common.require_cache_closed()

    def test_common_flags_before_CUDA_and_restore_on_failure(self):
        prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            with self.assertRaisesRegex(RuntimeError, 'CPU interrupted'):
                with common.common_backend():
                    self.assertTrue(torch.are_deterministic_algorithms_enabled())
                    self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled()); raise RuntimeError('CPU interrupted')
        self.assertEqual((torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()), prior)
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':16:8'}):
            with self.assertRaisesRegex(ValueError, 'precede CUDA'): 
                with common.common_backend(): pass

    def test_combined_candidate_only_rebinds_attention_and_restores_all_configs(self):
        baseline = api.head8.attention.baseline.NAME
        configs = [SimpleNamespace(_attn_implementation=baseline) for _ in range(61)]
        policy = SimpleNamespace(config=configs[0], text_model=SimpleNamespace(layers=[
            SimpleNamespace(self_attn=SimpleNamespace(config=config)) for config in configs[1:]]))
        modes = []
        def observed(policy, optimizer, inputs, device, output, pins, branch):
            modes.append((branch, [config._attn_implementation for config in configs]))
            if inputs.get('CPU_interrupted'): raise RuntimeError('CPU interrupted attention')
            return {'CPU_scope_fixture': True}
        with (patch.object(api.head8.attention, 'require_common_determinism'),
            patch.object(api.head8.attention, 'register_training_backend', return_value=api.head8.attention.NAME),
            patch.object(api, '_storage_run_branch', side_effect=observed)):
            api.run_branch(policy, None, {}, 'cpu', None, {}, 'baseline')
            row = api.run_branch(policy, None, {}, 'cpu', None, {}, 'whole_cpu_cache_short_local_head8')
            self.assertEqual(modes[0], ('baseline', [baseline] * 61))
            self.assertEqual(modes[1], ('whole_cpu_cache', [api.head8.attention.NAME] * 61))
            self.assertEqual(row['diagnostic_arm'], 'whole_cpu_cache_short_local_head8')
            self.assertTrue(row['attention_config_restored_to_original_V8_before_step'])
            self.assertTrue(all(config._attn_implementation == baseline for config in configs))
            with self.assertRaisesRegex(RuntimeError, 'interrupted attention'):
                api.run_branch(policy, None, {'CPU_interrupted': True}, 'cpu', None, {}, 'whole_cpu_cache_short_local_head8')
            self.assertTrue(all(config._attn_implementation == baseline for config in configs))
            with self.assertRaisesRegex(ValueError, 'explicit combined'):
                api.run_branch(policy, None, {}, 'cpu', None, {}, 'whole_cpu_cache')
        self.assertTrue(common.require_cache_closed(policy)['attention_config_restored_to_original_V8_before_step'])
        configs[30]._attn_implementation = api.head8.attention.NAME
        with self.assertRaisesRegex(ValueError, 'V8 attention config'): common.require_cache_closed(policy)

    def test_fresh_export_source_and_all6_hash_preflight_precedes_CUDA(self):
        def original_header(path):
            result = preflight(path)
            self.assertFalse(torch.cuda.is_initialized())
            return result
        # Header code is rebound exactly as runtime; the sentinel has no CUDA.
        header = __import__('types').FunctionType(original_header.__code__, {'preflight': None, 'self': self, 'torch': torch},
            closure=original_header.__closure__)
        metadata = {'CPU_actual_export_fixture': True}
        with (patch.object(restore, 'owned_start', header), patch.object(restore, 'preflight', return_value=({'CPU': True}, None, {})),
            patch.object(restore, 'validate_diagnostic_export', return_value=(None, metadata)) as export,
            patch.object(restore, 'phase_record', return_value={'CPU_previous': True}), patch.dict(os.environ, {'LOCAL_RANK': '2'})):
            actual = restore.owned_restore_start('/CPU_manifest', 'baseline')
            self.assertEqual(actual[1], metadata); self.assertEqual(actual[2]['_actual_previous_update'], {'CPU_previous': True})
            export.assert_called_once()

    def test_actual_complete_verdict_refuses_partial_stale_boot_and_combined_scope_mismatch(self):
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        row = {'kind': parent.RECEIPT_KIND, 'status': 'pass', 'current_boot_id': boot,
            'production_admission': False, 'input_consumption': False, 'candidate_checkpoint_consumption': False,
            'real_training_registry_mutation': False, 'real_campaign_iteration_counter_mutation': False,
            'diagnostic_runtime_profile': common.PROFILE,
            'actual_workload': {'calls': 144, 'actions': 61527, 'intervals': 13, 'rounds_per_rank': 24, 'max_combined': 8767, 'max_actions': 2032},
            'full32k_COMMON_cache_qualification': False, 'historical_training_before_adapter_checksum': 'UNOBSERVED'}
        for wrong in ({'kind': 'BASE_partial'}, {'current_boot_id': 'CPU_previous_boot'}, {'production_admission': True},
            {'actual_workload': {**row['actual_workload'], 'calls': 6}}, {'full32k_COMMON_cache_qualification': True},
            {'diagnostic_runtime_profile': {'kind': 'CPU_cache_only'}}):
            with patch.object(parent.c, 'checked', return_value={**row, **wrong}):
                with self.assertRaisesRegex(RuntimeError, 'complete isolated BASE cycle'):
                    parent.verify_complete_cycle({'path': '/CPU_report', 'sha256': '0'*64})

    def test_final_closure_excludes_live_unit_logs_and_resource_monitors(self):
        with tempfile.TemporaryDirectory(dir=parent.R) as directory:
            root = Path(directory)
            for name in ('manifest.json', 'parent_owned_v1.json', 'parent_admission_v1.json',
                'parent_actual_cycle_CPU_preflight.json', 'parent_launch_return_v1.json', 'launch.json'):
                (root / name).write_text('{}')
            (root / 'unit.log').write_text('still live')
            (root / 'resource_monitor.jsonl').write_text('still live')
            snapshot = root / 'code_snapshot'; snapshot.mkdir(); (snapshot / 'frozen.py').write_text('pass')
            arms = {}
            for arm in parent.ARMS:
                output = root / arm; output.mkdir()
                for name in ('arm_completion_untimed.json', 'arm_elapsed.json', 'closed_rank.json'):
                    (output / name).write_text('{}')
                arms[arm] = {'source_and_raw_proofs': {str((output / 'closed_rank.json').relative_to(parent.R)): parent.p.sha(output / 'closed_rank.json')}}
            first = parent.immutable_cycle_pins(root, {'source_sha256': {}}, arms)
            self.assertNotIn(str((root / 'unit.log').relative_to(parent.R)), first)
            self.assertNotIn(str((root / 'resource_monitor.jsonl').relative_to(parent.R)), first)
            (root / 'unit.log').write_text('ordinary late output'); (root / 'resource_monitor.jsonl').write_text('new sample')
            self.assertEqual(first, parent.immutable_cycle_pins(root, {'source_sha256': {}}, arms))
            self.assertIn(str((snapshot / 'frozen.py').relative_to(parent.R)), first)
        with patch.object(torch.cuda, 'is_initialized', return_value=True), patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            with self.assertRaisesRegex(ValueError, 'precede CUDA'):
                with common.common_backend(): pass

    def test_coordinator_owner_changes_only_MainPID_argv_not_resource_lease_checks(self):
        tree = ast.parse(__import__('inspect').getsource(common.ownership.original_owner_gate))
        tree.body[0].name = 'coordinator_owner_gate'
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'entry':
                node.value = ast.parse("command.index('/usr/bin/python3')", mode='eval').body
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'allowed':
                node.value = ast.parse('[command[entry:]]', mode='eval').body
        self.assertEqual(ast.dump(tree, include_attributes=False), ast.dump(common._owner_tree, include_attributes=False))
        header = ast.unparse(common._header)
        self.assertIn('coordinator_owner_gate(manifest, owner)', header)
        self.assertLess(header.index('coordinator_owner_gate('), header.index('torch.cuda.set_device('))
        self.assertIn('require_lease(learner.BASE)', header)
        with self.assertRaisesRegex(ValueError, 'coordinator MainPID argv'):
            common.coordinator_owner_gate({'command': ['/usr/bin/python3', '/CPU_bad'], 'coordinator_command': ['/CPU_wrong']}, {})

    def test_timer_boundary_fresh_groups_original_storage_scope_and_no_registry_calls(self):
        tree = ast.parse(Path(parent.__file__).read_text()); text = ast.unparse(tree)
        coordinator = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'coordinator')
        loop = next(node for node in ast.walk(coordinator) if isinstance(node, ast.For) and ast.unparse(node.target) == 'arm')
        body = ast.unparse(loop)
        self.assertLess(body.index('arm_start ='), body.index('subprocess.run('))
        self.assertLess(body.index("'arm_completion_untimed.json'"), body.index('arm_end ='))
        self.assertLess(body.index('arm_end ='), body.index("'arm_elapsed.json'"))
        self.assertIn('29804', body); self.assertIn('29805', body)
        self.assertIn('require_phase_rows(', body); self.assertIn('global_deadline', body)
        self.assertNotIn('optimizer.step(', text); self.assertNotIn('REGISTRY', text)
        update_text = Path(update.__file__).read_text()
        self.assertLess(update_text.index('closed = require_cache_closed(policy)'), update_text.index('scale = clip_and_step('))
        self.assertLess(update_text.index('comparison = compare_before_step('), update_text.index('scale = clip_and_step('))
        self.assertNotIn('optimizer.step(', update_text)
        self.assertIn('learner.restore_resume(policy, optimizer, update, rank, device)', Path(restore.__file__).read_text())
        self.assertIs(common.learner.guarded_optimizer_step.__globals__, common.learner.__dict__)

    def test_actual_control_CPU_dry_and_held_execute_stop_before_resource_actions(self):
        args = argparse.Namespace(id='RESUMBASECYCLECPUCHECK', execute=False, parent_packet_sha=None,
            source_review=None, source_review_sha=None,
            first_cycle_receipt=G / 'reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json',
            first_cycle_receipt_sha='5aaf608883fd2cebadec3284134eb505bd5fd36bf6f330506c49dc50c18d7ace',
            resolved_control_verdict=G / 'reports/root_actual_COMMON_cache_control_resolution_v1.json',
            resolved_control_verdict_sha='ae1e9435c96e11cfde385e4847007429b411bb50439abbddf5a245ca5928935c')
        manifest, ready = parent.build(args)
        self.assertFalse(ready['CUDA_initialized']); self.assertFalse(ready['launch_admitted'])
        self.assertEqual(manifest['coordinator_command'][0], '/usr/bin/python3')
        self.assertEqual(manifest['diagnostic_runtime_profile'], common.PROFILE)
        self.assertFalse((G / 'experiments' / args.id).exists())
        prefix = manifest['command'][:manifest['command'].index('/usr/bin/python3')]
        prefix = ['CUDA_VISIBLE_DEVICES=' if item.startswith('CUDA_VISIBLE_DEVICES=') else item for item in prefix]
        self.assertIn('PYTHONPATH=' + str(parent.R / 'benchmarks/.venv/lib/python3.12/site-packages'), prefix)
        child = subprocess.run([*prefix, '/usr/bin/python3', '-c',
            "import runpy,torch;runpy.run_path(" + repr(str(Path(parent.__file__))) + ",run_name='CPU_IMPORT_ONLY');assert not torch.cuda.is_initialized();print('actual_stdlib_coordinator_import_CUDA_false')"],
            capture_output=True, text=True, timeout=120, env={key: value for key, value in os.environ.items() if key != 'PYTHONPATH'})
        self.assertEqual(child.returncode, 0, child.stderr); self.assertIn('actual_stdlib_coordinator_import_CUDA_false', child.stdout)
        with patch.object(parent.c, 'live_preflight') as live, patch.object(parent.c, 'launch_owned') as launch:
            with self.assertRaisesRegex(RuntimeError, 'Independent source review required'): parent.execute(manifest, ready)
            live.assert_not_called(); launch.assert_not_called()
        args.resolved_control_verdict = None; args.execute = True
        with self.assertRaisesRegex(RuntimeError, 'current-boot strict control'): parent.build(args)
        args.execute = False; args.id = 'RESUMBASECACHEFULLCPU'
        with self.assertRaisesRegex(RuntimeError, 'matched-cycle namespace'): parent.build(args)


if __name__ == '__main__': unittest.main(verbosity=2)
