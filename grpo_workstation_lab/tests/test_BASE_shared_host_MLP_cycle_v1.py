"""Held successor CPU boundaries; fake receipts, no original build or payloads."""
import ast
import copy
from contextlib import nullcontext
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import BASE_shared_host_MLP_cycle_common_v1 as c
import BASE_shared_host_MLP_cycle_worker_v1 as w
import launch_BASE_shared_host_MLP_cycle_parent_v1 as p


def dump(tree):
    return ast.dump(tree, include_attributes=False)


def tiny_spec():
    stem = 'model.language_model.layers.5.mlp.gate_proj'
    return {'stem': stem, 'layer': 5, 'shape': (2, 2), 'path': 'CPU_fixture',
        'checkpoint_stat': (0, 0, 0, 0), 'group_stems': (stem,),
        'group_shape': (2, 2), 'output_slice': (0, 2)}


class HeldMLPCycleCPU(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertIsNone(w._SCOPE)
        self.assertIsNone(w.mlp_caller._ACTIVE)
        self.assertIs(w.mlp_caller.norm.clear_native_marlin_gpu_cache, w.mlp_caller._NORM_CLEAR)

    def test_inverse_update_factory_and_common_AST(self):
        update = copy.deepcopy(w._update_tree); removed = 0
        for node in ast.walk(update):
            if hasattr(node, 'body') and isinstance(node.body, list):
                for statement in tuple(node.body):
                    if ast.unparse(statement) == "mlp_caller.clear_before_step(_SCOPE['MLP'])":
                        node.body.remove(statement); removed += 1
        self.assertEqual(removed, 1)
        self.assertEqual(dump(update), dump(w._old._run_trees['_update']))
        factory = copy.deepcopy(w._factory_tree); undone = 0
        for node in ast.walk(factory):
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'factory':
                node.value = ast.parse('setup_shared_host_backing(provider.dense, observer, provider)', mode='eval').body
                undone += 1
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == '_SCOPE' and isinstance(node.value, ast.Dict):
                self.assertEqual(node.value.keys.pop().value, 'MLP'); node.value.values.pop()
                node.value.values[2] = ast.Name(id='factory', ctx=ast.Load()); undone += 1
            elif isinstance(node, ast.With) and len(node.items) == 2:
                self.assertEqual(ast.unparse(node.items.pop().context_expr), 'mlp_caller.factory_scope(factory)')
                undone += 1
        self.assertEqual(undone, 3)
        self.assertEqual(dump(factory), dump(ast.parse(inspect.getsource(w._old.shared_factory_scope.__wrapped__))))
        common = copy.deepcopy(c._preflight_tree); common.body[0].name = 'preflight'
        inverse = {v: k for k, v in c._replacements.items()}
        for node in ast.walk(common):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in inverse:
                node.value = inverse[node.value]
        self.assertEqual(dump(common), dump(ast.parse(inspect.getsource(c._previous._previous_common.preflight))))
        parent = copy.deepcopy(p.tree)
        for node in ast.walk(parent):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == 'BASE_shared_host_MLP_cycle_common_v1': alias.name = 'BASE_shared_host_cycle_common_v2'
            elif isinstance(node, ast.Constant) and node.value == c.IDENT: node.value = 'RESUMBASESHARED1'
            elif isinstance(node, ast.BinOp) and ast.unparse(node) == "LAB / 'adapters/BASE_shared_host_MLP_cycle_worker_v1.py'":
                node.right.value = 'adapters/BASE_shared_host_cycle_worker_v2.py'
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'EXECUTION_SOURCES':
                del node.value.elts[-5:]
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'ENTRY_STARTED':
                node.value = ast.Name(id='V2_ENTRY_STARTED', ctx=ast.Load())
            elif isinstance(node, ast.Tuple) and [n.value for n in node.elts if isinstance(n, ast.Constant)] == ['packet', 'review', 'component-terminal', 'component-lease']:
                del node.elts[-2:]
        self.assertEqual(dump(parent), dump(p._old.tree))

    def test_effective_bindings_original_restore_and_sole_step(self):
        for name in ('_update', '_restore', '_initial_state', 'run_backward', 'run', 'require_cache_closed'):
            self.assertIs(getattr(w, name).__globals__, vars(w))
        self.assertIs(w._restore.__code__, w._old._restore.__code__)
        self.assertIs(w.clip_and_step, w._old.clip_and_step)
        self.assertIs(w._initial_state.__code__, w._old._initial_state.__code__)
        self.assertIs(w.shared_factory_scope.__wrapped__.__globals__, vars(w))
        self.assertIs(w.shared_backward.run_branch, w._cached_branch)
        self.assertIs(w._original_shared_backward.run_branch, w._old.shared_backward.run_branch)
        self.assertIs(c._ORIGINAL_CACHE_BINDINGS, c.original._ORIGINAL_CACHE_BINDINGS)
        self.assertIs(c._owned_start.__globals__['preflight'], c.preflight)
        self.assertIs(c._owned_start.__globals__['coordinator_owner_gate'], c.coordinator_owner_gate)
        self.assertIs(c.owned_start.__globals__, vars(c))
        self.assertIsNot(c._READY, c._previous._READY)
        self.assertEqual(c.PROFILE['attention_backend'], c._previous.PROFILE['attention_backend'])
        self.assertFalse(c.PROFILE['full32768_cached_capacity_qualified'])
        self.assertIs(p.coordinator.__globals__, vars(p))
        self.assertIs(p.accepted_final_memory, p._old.accepted_final_memory)
        self.assertEqual(p.ENTRY_STARTED, p.MLP_ENTRY_STARTED)
        self.assertEqual(p.EXECUTION_SOURCES[:13], p._old.EXECUTION_SOURCES)

    def test_actual_factory_generator_and_backward_cleanup(self):
        import shared_frozen_native_provider_v1 as provider_module
        caller = w.mlp_caller
        value = torch.ones((1,), dtype=torch.bfloat16)
        specs = {f'CPU_fixture_{index}': {} for index in range(410)}
        provider = SimpleNamespace(plan={'specs': specs}, dense=lambda *a: value,
            prepared=lambda *a: None, close=Mock(side_effect=AssertionError('Borrowed provider must remain open')))
        base = SimpleNamespace(CPU_fixture_only=True)
        root = LAB / 'reports/CPU_fixture_MLP_scope'
        manifest = {'resource_request': {'artifact_root': str(root)}, 'shared_backing_plan': {'fixture': 'plan'}}
        ready = {'fd_links': {}, 'owner': {}, 'build_receipts': {'dense': {'fixture': 'dense'}}}
        dense = {'raw_hashes': {'tensor_sha256': {name: w.tensor_sha(value) for name in specs}}}
        with patch.dict(c._READY, {str(root / 'manifest.json'): ({'sha256': 'a' * 64}, ready)}), \
                patch.object(provider_module, 'ReadonlySharedProvider', return_value=provider), \
                patch.object(caller.original, 'setup_shared_host_backing', return_value=base), \
                patch.object(w, 'check_link', side_effect=lambda spec: dense if spec.get('fixture') == 'dense' else {}), \
                patch.object(w.original.benchmark, 'factory25_scope', side_effect=nullcontext):
            with self.assertRaisesRegex(RuntimeError, 'CPU fixture end'):
                with w.shared_factory_scope(manifest):
                    storage, observer = w._SCOPE['MLP'], w._SCOPE['observer']
                    self.assertIs(w.current_factory(), storage.factory)
                    self.assertIs(w._SCOPE['provider'], provider)
                    weight = torch.ones((2, 2), dtype=torch.bfloat16)
                    def branch(*args, **kwargs):
                        self.assertIs(caller._ACTIVE, storage)
                        with patch.object(caller.comparison.original.storage, 'workload_bounds', return_value={}):
                            with observer.scope({}, True):
                                storage.cache.stage(weight, tiny_spec(), torch.device('cpu'))
                        return {'grad_norm': 3, 'CPU_fixture': True}
                    with patch.object(w._original_shared_backward, 'run_branch', side_effect=branch):
                        result = w._cached_branch()
                    self.assertEqual(result['branch'], c.ARM)
                    self.assertTrue(result['MLP_dense_cache_empty_before_step'])
                    self.assertEqual(result['MLP_dense_cache_profile']['copy_calls'], 1)
                    self.assertTrue(storage.cache.empty()); caller.clear_before_step(storage)
                    with patch.object(w._original_shared_backward, 'run_branch', side_effect=RuntimeError('branch failure')):
                        with self.assertRaisesRegex(RuntimeError, 'branch failure'): w._cached_branch()
                    self.assertTrue(storage.cache.empty()); self.assertIsNone(observer.profile)
                    raise RuntimeError('CPU fixture end')
        provider.close.assert_not_called()

    def fixture_receipts(self):
        terminal_spec = {'path': str(c.COMPONENT / 'root_actual_natural_terminal_component_v1.json'), 'sha256': 'b' * 64}
        lease_spec = {'path': str(c.COMPONENT / 'root_actual_exact_lease_closed_v1.json'), 'sha256': 'c' * 64}
        report_spec = {'path': str(c.COMPONENT / 'rank_0_result.json'), 'sha256': 'd' * 64}
        # In-memory fixture schema only. No fake positive receipt is published.
        owner = {'unit': 'CPU_fixture.service', 'main_pid': 91}
        terminal = {'kind': 'ROOT_actual_MLP_component_terminal_v1', 'component': 'mlp',
            'classification': 'strict_component_pass', 'strict_component_qualified': True,
            'actual_exitcode': 0, 'optimizer_steps': 0, 'campaign_counter_mutations': 0,
            'whole_model_or_policy_qualified': False, 'half_elapsed_verified': False,
            'helper_sha256': c.COMPONENT_HELPER_SHA, 'original_worker_epoch_gone': True,
            'selected_GPU_apps_absent': True, 'actual_terminal': {'state': 'inactive', 'main_pid': 0},
            'actual_systemd_outcome': {'Result': 'success', 'ExecMainStatus': '0'},
            'actual_report': report_spec, 'original_owner': owner}
        lease = {'kind': 'ROOT_actual_MLP_component_lease_closed_v1', 'original_owner': owner,
            'terminal': terminal_spec, 'campaign_counter_mutations': 0, 'service_actions': 0,
            'ended_lease': {'ended': True, 'state_at_launch': 'ended', 'id': c.COMPONENT.name,
                'unit': owner['unit'], 'main_pid_at_launch': '91',
                'terminal_proof': terminal_spec['path'], 'terminal_proof_sha256': terminal_spec['sha256']}}
        checks = {phase: {key: {'exact_equal': True, 'raw_bytes_exact': True}
            for key in ('forward', 'input_gradient')} for phase in ('candidate', 'baseline_after')}
        report = {'status': 'strict_component_pass', 'strict_component_pass': True,
            'optimizer_steps': 0, 'whole_model_or_policy_qualified': False, 'checks': checks}
        caller = c.check_link(c.MLP_CALLER_PACKET)
        manifest = {'MLP_caller_source_review': c.MLP_CALLER_REVIEW, 'source_sha256': caller['source_sha256'],
            'actual_MLP_component_terminal': terminal_spec, 'actual_MLP_component_lease_close': lease_spec}
        receipts = {terminal_spec['path']: terminal, lease_spec['path']: lease, report_spec['path']: report}
        actual_check = c.check_link
        return manifest, receipts, lambda spec: copy.deepcopy(receipts[spec['path']]) if spec['path'] in receipts else actual_check(spec)

    def test_actual_only_runtime_schema_rejects_unearned_and_failed_outcomes(self):
        manifest, receipts, check = self.fixture_receipts()
        with patch.object(c, 'check_link', side_effect=check): c.mlp_runtime_gates(manifest)
        cases = [
            ('actual_MLP_component_terminal', 'classification', 'strict_byte_failure'),
            ('actual_MLP_component_terminal', 'optimizer_steps', 1),
            ('actual_MLP_component_terminal', 'optimizer_steps', False),
            ('actual_MLP_component_terminal', 'original_worker_epoch_gone', False),
            ('actual_MLP_component_lease_close', 'original_owner', {'unit': 'other.service', 'main_pid': 91}),
        ]
        for field, key, value in cases:
            with self.subTest(field=field, key=key, value=value):
                original = receipts[manifest[field]['path']][key]
                receipts[manifest[field]['path']][key] = value
                with patch.object(c, 'check_link', side_effect=check), self.assertRaises(ValueError): c.mlp_runtime_gates(manifest)
                receipts[manifest[field]['path']][key] = original
        receipts[str(c.COMPONENT / 'rank_0_result.json')]['checks']['candidate']['input_gradient']['raw_bytes_exact'] = False
        with patch.object(c, 'check_link', side_effect=check), self.assertRaises(ValueError): c.mlp_runtime_gates(manifest)
        for bad in (None, '', 'placeholder', 'Z' * 64):
            with self.subTest(unpublished_SHA=bad):
                bad_manifest = copy.deepcopy(manifest); bad_manifest['actual_MLP_component_terminal']['sha256'] = bad
                with patch.object(c, 'check_link', side_effect=check), self.assertRaises(ValueError): c.mlp_runtime_gates(bad_manifest)

    def test_parent_fake_build_keeps_whole_workload_order_and_review_pins(self):
        # Both expensive original inputs are replaced; only small source files hash.
        old = {key: {'CPU_fixture': key} for key in ('benchmark_prepared_rollouts', 'benchmark_provenance',
            'benchmark_native_current_values', 'first_cycle_receipt', 'resolved_control_verdict',
            'branch_backend', 'current_model_identity', 'collection_cost')}
        old['resource_request'] = {'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32}
        verified = {'manifest': old, 'source_and_raw_proofs': {}, 'observed_baseline_arm_elapsed_seconds': 7743.94272846,
            'observed_old_shared_setup_seconds': 1.694644623, 'validation_elapsed_seconds_charge_to_future_candidate': 99}
        plan = {'specs': {'Z_fixture': {}, 'A_fixture': {}}}
        with patch.object(p.history, 'verify_baseline', return_value=verified) as verify, \
                patch.object(p, 'make_plan', return_value=plan) as make, \
                patch.object(sys, 'argv', ['CPU_fixture']):
            manifest, payloads = p.build(c.IDENT)
        verify.assert_called_once_with(); make.assert_called_once_with()
        self.assertEqual(manifest['id'], c.IDENT)
        self.assertEqual(manifest['comparison_branches'], [c.ARM]); self.assertEqual(manifest['selected_original_calls'], 144)
        self.assertFalse(manifest['partial_workload']); self.assertFalse(manifest['real_campaign_iteration_counter_mutation'])
        self.assertEqual(manifest['diagnostic_runtime_profile'], c.PROFILE)
        self.assertIn(str(Path(p.__file__).resolve()), manifest['coordinator_command'])
        self.assertEqual(list(json.loads(p.raw(plan, sort_keys=False))['specs']), ['Z_fixture', 'A_fixture'])
        self.assertEqual(manifest['MLP_caller_source_review'], c.MLP_CALLER_REVIEW)
        self.assertIsNone(manifest['actual_MLP_component_terminal']['sha256'])
        self.assertEqual(len(payloads), 2)
        self.assertIs(p.include_reviewed_sources, p._root_boundary.include_reviewed_sources)
        with self.assertRaises(RuntimeError):
            p.include_reviewed_sources({'source_sha256': {'same': 'first'}}, {'source_sha256': {'same': 'other'}})

    def test_missing_actual_component_blocks_before_live_resource_actions(self):
        manifest, _, _ = self.fixture_receipts()
        manifest['actual_MLP_component_terminal']['sha256'] = None
        with patch.object(sys, 'argv', ['CPU_fixture', '--execute', '--packet', '/tmp/CPU_fixture_packet',
                '--packet-sha', 'e' * 64, '--review', '/tmp/CPU_fixture_review', '--review-sha', 'f' * 64]), \
                patch.object(p, 'build', return_value=(manifest, {})), patch.object(p, '_review_gate'), \
                patch.object(p.original.c, 'live_preflight', side_effect=AssertionError('No resource actions')) as live, \
                self.assertRaisesRegex(ValueError, 'published SHA256'):
            p.main()
        live.assert_not_called()


if __name__ == '__main__':
    unittest.main()
