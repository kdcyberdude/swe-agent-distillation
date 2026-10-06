"""CPU-only immutable fixtures; no real owner/runtime/lease or tensor reads."""
import copy
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import contextlib

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_MLP_components_v1 as c


def fixtures(component='persistent'):
    owner = {'main_pid': 100, 'main_start_ticks': 200, 'invocation_id': 'a' * 32,
        'unit': 'fixture.service', 'control_group': '/fixture.service'}
    manifest = {'source_sha256': {'fixture': 'b' * 64}, 'component_contract': {'CPU_fixture': True}}
    started = {'worker_pid': 101, 'worker_start_ticks': 201, 'invocation_id': owner['invocation_id'],
        'optimizer_steps': 0, 'manifest_sha256': 'c' * 64, 'source_sha256': manifest['source_sha256'],
        'uuid': c.GPU5_UUID, 'contract': manifest['component_contract']}
    labels = ('forward', 'input_gradient') if component == 'mlp' else (
        'gate_input_gradient', 'up_input_gradient', 'sum_input_gradient')
    group = {'runs': {phase: {} for phase in sorted(c.ORDER)}, 'checks': {phase: {name: {
        'exact_equal': True, 'raw_bytes_exact': True} for name in labels} for phase in ('candidate', 'baseline_after')}}
    result = {**started, 'status': 'strict_component_pass', 'strict_component_pass': True}
    if component == 'mlp': result.update(group)
    else: result['cases'] = {str(rows): copy.deepcopy(group) for rows in (1, 1024, 575)}
    return owner, manifest, started, result


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_dynamic_owner_and_pass_versus_strict_byte_failure_both_components(self):
        for component in c.PRESETS:
            ident, name, packet_sha = c.PRESETS[component]
            out = LAB / 'experiments' / ident
            packet_path = LAB / 'reports' / (name + '_CPU_candidate.json')
            config_path = LAB / 'configs' / (('persistent_MLP_input_vjp_component_v1' if component == 'persistent'
                else 'actual_MLP_dense_cache_BCB_component_v3') + '.json')
            actual_sha, original_load = c.owned.sha, c.load
            actual_manifest = original_load(config_path)
            actual_manifest['source_sha256'].update({str(path.relative_to(c.ROOT)): actual_sha(path) for path in (packet_path, config_path)})
            start = actual_manifest['command'].index(str(c.ROOT / 'benchmarks/.venv/bin/torchrun'))
            allowed = [actual_manifest['command'][start:], [str(c.ROOT / 'benchmarks/.venv/bin/python'), *actual_manifest['command'][start:]]]
            actual_owner = {'unit': actual_manifest['unit'], 'main_pid': 100, 'main_start_ticks': 200,
                'invocation_id': 'a' * 32, 'control_group': '/' + actual_manifest['unit'],
                'allowed_cmdlines': allowed, 'cmdline': allowed[0]}
            admission = {'root_authorized_once': True, 'manifest_sha256': 'c' * 64,
                'CPU_candidate_sha256': packet_sha, 'optimizer_steps': 0}
            def saved_headers(path):
                if path.parent != out: return original_load(path)
                return {'manifest.json': actual_manifest, 'parent_owned_v1.json': actual_owner,
                    'parent_admission_v1.json': admission}[path.name]
            def fixture_sha(path): return 'c' * 64 if path == out / 'manifest.json' else actual_sha(path)
            with patch.object(c, 'load', side_effect=saved_headers), patch.object(c.owned, 'sha', side_effect=fixture_sha):
                self.assertEqual(c.immutable_inputs(component)[2]['main_start_ticks'], 200)
                actual_owner['cmdline'] = ['changed_coordinator']
                with self.assertRaisesRegex(RuntimeError, 'saved dynamic owner'): c.immutable_inputs(component)
            owner, manifest, started, report = fixtures(component)
            answer = c.classify(component, {'Result': 'success', 'ExecMainStatus': '0'}, started, report, manifest, owner, 'c' * 64)
            self.assertTrue(answer['strict_component_qualified'])
            if component == 'persistent':
                report['cases'] = {'1': report['cases']['1']}; group = report['cases']['1']
                label = 'gate_input_gradient'
            else: group = report; label = 'forward'
            group['checks']['candidate'][label]['raw_bytes_exact'] = False
            report.update(status='strict_component_failed', strict_component_pass=False)
            answer = c.classify(component, {'Result': 'success', 'ExecMainStatus': '0'}, started, report, manifest, owner, 'c' * 64)
            self.assertEqual(answer['classification'], 'strict_byte_failure'); self.assertFalse(answer['strict_component_qualified'])
            self.assertEqual(answer['actual_exitcode'], 0)

    def test_runtime_failure_never_qualifies_and_wrong_tuple_step_missing_outputs_refused(self):
        owner, manifest, started, report = fixtures()
        answer = c.classify('persistent', {'Result': 'exit-code', 'ExecMainStatus': '1'}, started, None, manifest, owner, 'c' * 64)
        self.assertEqual(answer['classification'], 'runtime_failure'); self.assertFalse(answer['strict_component_qualified'])
        variants = []
        for key, value in (('invocation_id', 'd' * 32), ('worker_start_ticks', 202), ('optimizer_steps', 1), ('uuid', 'unrelated')):
            wrong = copy.deepcopy(report); wrong[key] = value; variants.append(wrong)
        wrong = copy.deepcopy(report); wrong['cases']['1']['checks']['candidate'] = {}; variants.append(wrong)
        wrong = copy.deepcopy(report); wrong['cases'] = {'575': wrong['cases']['575']}; variants.append(wrong)
        for wrong in variants:
            with self.assertRaises(RuntimeError):
                c.classify('persistent', {'Result': 'success', 'ExecMainStatus': '0'}, started, wrong, manifest, owner, 'c' * 64)

    def test_original_natural_terminal_refuses_reused_invocation_live_epochs_and_cgroup(self):
        owner, _, _, _ = fixtures()
        ops = SimpleNamespace(start_ticks=lambda _: None, cgroup_pids=lambda _: [])
        row = {'ActiveState': 'failed', 'InvocationID': owner['invocation_id'], 'MainPID': '0', 'ControlGroup': ''}
        self.assertEqual(c.owned.terminal_owned(ops, owner, row)['state'], 'failed')
        with self.assertRaises(RuntimeError): c.owned.terminal_owned(ops, owner, {**row, 'InvocationID': 'd' * 32})
        with self.assertRaises(RuntimeError):
            c.owned.terminal_owned(SimpleNamespace(start_ticks=lambda _: 200, cgroup_pids=lambda _: []), owner, row)
        with self.assertRaises(RuntimeError):
            c.owned.terminal_owned(SimpleNamespace(start_ticks=lambda _: None, cgroup_pids=lambda _: [101]), owner, row)

    def test_one_exact_lease_only_and_campaign_counter_preserved(self):
        owner, _, _, _ = fixtures()
        original = {'id': 'CPU_fixture', 'unit': owner['unit'], 'main_pid_at_launch': '100', 'state_at_launch': 'active'}
        other = {**original, 'id': 'unrelated'}
        state = {'leases': [copy.deepcopy(original), copy.deepcopy(other)], 'active_lab_jobs': [original, other],
            'completed_training_iterations': 4, 'verified_optimizer_updates': 4}
        ended = c.end_exact_lease(state, 'CPU_fixture', owner, {'path': 'fixture', 'sha256': 'e' * 64}, 'fixed_UTC')
        self.assertTrue(ended['ended']); self.assertEqual(state['leases'][1]['state_at_launch'], 'active')
        self.assertEqual(state['active_lab_jobs'], [other]); self.assertEqual(state['verified_optimizer_updates'], 4)
        with self.assertRaises(RuntimeError):
            c.end_exact_lease(state, 'CPU_fixture', owner, {'path': 'fixture', 'sha256': 'e' * 64}, 'fixed_UTC')
        duplicate = {'leases': [copy.deepcopy(original), copy.deepcopy(original)], 'active_lab_jobs': []}
        with self.assertRaises(RuntimeError):
            c.end_exact_lease(duplicate, 'CPU_fixture', owner, {'path': 'fixture', 'sha256': 'e' * 64}, 'fixed_UTC')

    def test_real_default_dry_never_reads_runtime_or_resources(self):
        for component in c.PRESETS:
            output = io.StringIO()
            with patch.object(sys, 'argv', ['CPU_dry', component]), \
                    patch.object(c, 'load', side_effect=AssertionError('No runtime inputs in dry')), \
                    patch.object(c.owned, 'Ops', side_effect=AssertionError('No runtime queries in dry')), \
                    contextlib.redirect_stdout(output): c.main()
            row = json.loads(output.getvalue()); self.assertTrue(row['CPU_dry_only']); self.assertEqual(row['service_actions'], 0)


if __name__ == '__main__': unittest.main()
