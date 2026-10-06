import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_MLP_paired_FW_component_v1 as h


class ClosureChecks(unittest.TestCase):
    def facts(self, passed=True):
        manifest = json.loads((LAB / 'configs/actual_MLP_paired_FW_BCB_component_v1.json').read_text())
        owner = {'invocation_id': 'a' * 32}
        row = {'optimizer_steps': 0, 'invocation_id': owner['invocation_id'], 'manifest_sha256': 'f' * 64,
            'source_sha256': manifest['source_sha256'], 'uuid': h.previous.GPU5_UUID,
            'contract': manifest['component_contract'], 'worker_pid': 1001, 'worker_start_ticks': 12345}
        report = {**row, 'status': 'strict_component_pass' if passed else 'strict_component_failed',
            'strict_component_pass': passed, 'runs': {name: {'cache_before_clear': {'copy_calls': 3,
                'hits': 24, 'copied_operand_bytes': 693633024, 'peak_retained_bytes': 693633024},
                'cache_empty_after_clear': True, 'timing': {'actual_native_FW_calls': 50,
                    'peak_allocated_bytes': 2**30, 'peak_reserved_bytes': 2**30}}
                for name in h.previous.ORDER},
            'checks': {name: {label: {'exact_equal': passed or name == 'baseline_after',
                'raw_bytes_exact': passed or name == 'baseline_after'}
                for label in ('forward', 'input_gradient')} for name in ('candidate', 'baseline_after')}}
        return manifest, owner, row, report

    def test_actual_packet_config_dynamic_owner_and_wrong_epoch(self):
        ident, packet_name, packet_sha = h.PRESETS['mlp']
        config = LAB / 'configs/actual_MLP_paired_FW_BCB_component_v1.json'
        expected = json.loads(config.read_text())
        expected['source_sha256'].update({str(p.relative_to(LAB.parent)): h.previous.owned.sha(p)
            for p in (LAB / 'reports' / (packet_name + '_CPU_candidate.json'), config)})
        start = expected['command'].index(str(LAB.parent / 'benchmarks/.venv/bin/torchrun'))
        allowed = [expected['command'][start:], [str(LAB.parent / 'benchmarks/.venv/bin/python'), *expected['command'][start:]]]
        owner = {'unit': expected['unit'], 'allowed_cmdlines': allowed, 'cmdline': allowed[0],
            'main_pid': 2001, 'main_start_ticks': 999, 'invocation_id': 'b' * 32,
            'control_group': '/test/' + expected['unit']}
        manifest_sha = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        rows = {'manifest.json': expected, 'parent_owned_v1.json': owner,
            'parent_admission_v1.json': {'root_authorized_once': True, 'manifest_sha256': manifest_sha,
                'CPU_candidate_sha256': packet_sha, 'optimizer_steps': 0}}
        original_load, original_sha = h.previous.load, h.previous.owned.sha
        def load(path):
            return rows[path.name] if path.parent.name == ident else original_load(path)
        def sha(path):
            return manifest_sha if path.parent.name == ident and path.name == 'manifest.json' else original_sha(path)
        with patch.dict(h.immutable_inputs.__globals__, load=load), patch.object(h.previous.owned, 'sha', sha):
            out, actual, saved = h.immutable_inputs('mlp')
            self.assertEqual((out.name, actual, saved), (ident, expected, owner))
            for field, value in [('main_pid', 1), ('main_start_ticks', 0), ('cmdline', ['changed']),
                    ('invocation_id', 'bad')]:
                wrong = copy.deepcopy(owner); wrong[field] = value; rows['parent_owned_v1.json'] = wrong
                with self.assertRaises(RuntimeError): h.immutable_inputs('mlp')
            rows['parent_owned_v1.json'] = owner

    def test_strict_pass_and_byte_failure_preserve_status(self):
        for passed in (True, False):
            manifest, owner, started, report = self.facts(passed)
            result = h.classify('mlp', {'Result': 'success', 'ExecMainStatus': '0'}, started,
                report, manifest, owner, 'f' * 64)
            self.assertEqual(result['strict_component_qualified'], passed)
            self.assertEqual(result['classification'], 'strict_component_pass' if passed else 'strict_byte_failure')
        manifest, owner, started, report = self.facts()
        result = h.classify('mlp', {'Result': 'exit-code', 'ExecMainStatus': '1'}, started,
            {**started, 'traceback': 'preserved failure'}, manifest, owner, 'f' * 64)
        self.assertEqual(result, {'classification': 'runtime_failure', 'strict_component_qualified': False, 'actual_exitcode': 1})

    def test_fresh_cache_counter_and_zero_step_negatives(self):
        for key, value in [('copy_calls', 6), ('hits', 48), ('copied_operand_bytes', 0)]:
            manifest, owner, started, report = self.facts()
            report['runs']['baseline_before']['cache_before_clear'][key] = value
            with self.assertRaises(RuntimeError):
                h.classify('mlp', {'Result': 'success', 'ExecMainStatus': '0'}, started, report, manifest, owner, 'f' * 64)
        for mutate in (lambda row: row['runs']['candidate'].update(cache_empty_after_clear=False),
                lambda row: row['runs']['candidate']['timing'].update(actual_native_FW_calls=0),
                lambda row: row.update(optimizer_steps=1)):
            manifest, owner, started, report = self.facts(); mutate(report)
            with self.assertRaises(RuntimeError):
                h.classify('mlp', {'Result': 'success', 'ExecMainStatus': '0'}, started, report, manifest, owner, 'f' * 64)

    def test_unchanged_natural_terminal_and_exact_single_lease(self):
        self.assertEqual(h.close.__code__, h.previous.close.__code__)
        self.assertEqual(h.main.__code__, h.previous.main.__code__)
        self.assertIs(h.close.__globals__['classify'], h.classify)
        self.assertIs(h.close.__globals__['immutable_inputs'], h.immutable_inputs)
        ident = h.PRESETS['mlp'][0]; owner = {'unit': 'fixed.service', 'main_pid': 2001}
        row = {'id': ident, 'unit': owner['unit'], 'main_pid_at_launch': '2001', 'state_at_launch': 'active'}
        state = {'leases': [row], 'active_lab_jobs': [row.copy()]}
        ended = h.previous.end_exact_lease(state, ident, owner, {'path': 'saved-proof', 'sha256': 'a' * 64}, 'UTC')
        self.assertTrue(ended['ended']); self.assertEqual(state['active_lab_jobs'], [])
        with self.assertRaises(RuntimeError):
            h.previous.end_exact_lease(state, ident, owner, {'path': 'saved-proof', 'sha256': 'a' * 64}, 'UTC')


if __name__ == '__main__': unittest.main()
