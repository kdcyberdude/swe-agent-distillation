"""Saved JSON refusal checks; no live runtime or qualification publication."""
import ast
import copy
import inspect
import json
import os
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import root_verify_actual_completed_BASE_shared_cycle_v1 as c


def load(name): return json.loads((c.A / name).read_text())


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_exact_original_phase_body_removes_only_two_live_statements(self):
        original = ast.parse(inspect.getsource(c.history.cycle.require_phase_rows))
        for node in ast.walk(original):
            if isinstance(node, ast.For) and ast.unparse(node.target) == 'rank':
                node.body = [statement for statement in node.body
                    if not (ast.unparse(statement).startswith('proc = ')
                        or ast.unparse(statement).endswith("'Preceding rank process has not closed')"))]
        namespace = {**c.history.cycle.require_phase_rows.__globals__, 'PROFILE': c.common.PROFILE}
        exec(compile(ast.fix_missing_locations(original), c.__file__, 'exec'), namespace)
        expected = namespace['require_phase_rows']
        self.assertEqual(expected.__code__.co_code, c.phase_rows.__code__.co_code)
        self.assertEqual(expected.__code__.co_consts, c.phase_rows.__code__.co_consts)
        self.assertNotIn('/proc', c.phase_rows.__code__.co_consts)
        self.assertEqual(c.phase_rows.__globals__['PROFILE'], c.common.PROFILE)

    def test_exact_terminal_owner_exit_and_lease_refusals(self):
        terminal = load('root_actual_natural_terminal_before_p3_serving_v1.json')
        lease = load('root_actual_exact_lease_closed_v1.json'); owner = load('parent_owned_v1.json')
        link = {'path': str(c.A / 'candidate_cycle_result.json'), 'sha256': c.FIXED['candidate_cycle_result.json']}
        c.require_terminal(terminal, lease, owner, link)
        for key, value in (('all_original_worker_and_builder_epochs_gone', False), ('selected_GPU_apps_absent', False),
                ('actual_systemd_outcome', {'ExecMainStatus': '1', 'Result': 'exit-code'}), ('original_owner', {}), ('actual_report', {})):
            bad = copy.deepcopy(terminal); bad[key] = value
            with self.assertRaises((RuntimeError, ValueError)): c.require_terminal(bad, lease, owner, link)
        for key, value in (('ended', False), ('main_pid_at_launch', '1'), ('terminal_proof_sha256', '0' * 64)):
            bad = copy.deepcopy(lease); bad['ended_lease'][key] = value
            with self.assertRaises((RuntimeError, ValueError)): c.require_terminal(terminal, bad, owner, link)

    def test_observed_half_miss_and_distinct_memory_scope_preserved(self):
        report = load('candidate_cycle_result.json'); completion = load('candidate_cycle_completion_untimed.json')
        baseline = load('historical_baseline_access_v1.json'); owner = load('parent_owned_v1.json')
        c.require_timing_memory(report, completion, baseline, owner)
        self.assertFalse(report['half_elapsed_verified'])
        self.assertNotEqual(report['actual_owned_memory_before_backing_release']['peak_bytes'], baseline['saved_baseline_owner_live_peak_bytes'])
        for key, value in (('half_elapsed_verified', True), ('charged_elapsed_fraction', .5),
                ('shared_backing_creation_charged_to_candidate', False), ('serving_sync_and_rollouts_included', True)):
            bad = copy.deepcopy(report); bad[key] = value
            with self.assertRaises((RuntimeError, ValueError)): c.require_timing_memory(bad, completion, baseline, owner)
        bad = copy.deepcopy(report); bad['actual_owned_memory_before_backing_release']['peak_bytes'] = 161 * 2**30
        altered = copy.deepcopy(completion); altered['actual_owned_memory_before_backing_release'] = bad['actual_owned_memory_before_backing_release']
        with self.assertRaises((RuntimeError, ValueError)): c.require_timing_memory(bad, altered, baseline, owner)

    def test_unchanged_actual_comparer_mean_max_and_raw_scope_refusals(self):
        baseline = load('historical_baseline_access_v1.json')
        candidate = {'rows': {phase: {str(rank): json.loads((c.ARM / phase / f'rank_{rank}_result.json').read_text())
            for rank in range(6)} for phase in ('update', 'restore')}}
        self.assertEqual(c.common.compare_completed(baseline, candidate), load('candidate_cycle_result.json')['exact_comparison'])
        for key, value in (('mean_abs_error', .021), ('max_abs_error', .101)):
            bad = copy.deepcopy(candidate); bad['rows']['update']['0']['backward']['original_native_audit'][key] = value
            with self.assertRaises((RuntimeError, ValueError)): c.common.compare_completed(baseline, bad)
        bad = copy.deepcopy(candidate); bad['rows']['update']['0']['comparison_before_step']['global_unequal_elements'] = 1
        with self.assertRaises((RuntimeError, ValueError)): c.common.compare_completed(baseline, bad)
        bad = copy.deepcopy(candidate); del bad['rows']['restore']['5']
        with self.assertRaises(KeyError): c.common.compare_completed(baseline, bad)

    def test_fixed_closed_receipts_are_not_mutable_runtime_sources(self):
        self.assertEqual(len(c.FIXED), 8)
        self.assertFalse(any('state.json' in name or 'unit.log' in name for name in c.FIXED))
        source = Path(c.__file__).read_text()
        self.assertNotIn('systemctl', source)
        self.assertNotIn('cuda.init(', source)
        self.assertNotIn('history.verify_baseline(', source)
        self.assertNotIn('parent.accepted_final_memory(', source)


if __name__ == '__main__': unittest.main()
