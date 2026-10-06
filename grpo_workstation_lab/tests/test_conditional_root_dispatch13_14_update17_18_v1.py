"""CPU checks for conditional root launch gates; no launch or artifact writes."""
import copy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import launch_context32k13_parent_v1 as c13
import launch_context32k14_parent_v1 as c14
import launch_k6_update17_parent_v1 as u17
import launch_k6_update18_parent_v1 as u18


def fixture(module):
    phase = 'actor93_preweight_BF16' if module is c13 else 'actor93_all421_native_rsqrt'
    report = {'factory17_preweight_arm_all_case_gates_passed' if module is c13 else 'factory18_all_case_gates_passed': True}
    manifest = {'id': module.NORM_OUT.name, 'segment_indices': [0, 13], 'source_sha256': {'fixture': 'CPU-only'}}
    rows = []
    for rank in range(3):
        rows.append({'rank': rank, 'status': 'matched_cast_norm_two_case_world3_complete' if module is c13 else 'matched_cast_norm_two_case_world3_v3_complete',
            'source_sha256': manifest['source_sha256'], 'optimizer_steps': 0, 'optimizer_admission': False,
            'head_chunk_size': 128, 'allow_bf16_reduced_precision_reduction': False,
            'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}, 'phases': {phase: {
                'segments': [{'segment_index': index, 'learner_scores': [-.2] * n,
                    'actor_raw_scores': [-.2] * n, 'parity': {'fixed_gate_passed': True}} for index, n in ((0, 216), (13, 35))],
                'token_weighted_parity': {'fixed_gate_passed': True}}}})
    return report, manifest, rows, phase


class ConditionalDispatchTests(unittest.TestCase):
    def test_all_four_dry_builds_have_concrete_source_runtime_and_no_admission(self):
        for module in (c13, c14):
            manifest, _ = module.build(require_actual=False)
            self.assertEqual(manifest['sequence_tokens'], 32768)
            self.assertEqual(manifest['resource_request']['physical_gpu_indices'], list(range(6)))
            self.assertFalse(manifest['bf16_reduced_precision_reduction'])
        for module, version in ((u17, 17), (u18, 18)):
            manifest, packet, template, worker = module.build(require_actual=False)
            self.assertEqual(packet['runtime_contract']['kind'], f'qat_recomputed_serial_update_v{version}')
            self.assertEqual(packet['runtime_contract']['prepared_sha256'], 'e196eb779540c07eb7924cfdc2d3255bbe247525b4c462fb03adde549c32f9be')
            self.assertEqual(packet['runtime_contract']['provenance_sha256'], '6d680d707454764f1e2aa52fbbae1cb744f0099ae3bc2d69e8743137da8afe15')
            self.assertEqual(manifest['command'][manifest['command'].index('--') + 1:], template['update_command_argv'])
            self.assertEqual(worker[0], '/usr/bin/python3')
            self.assertFalse(module.REGISTRY.exists())
        for module in (c13, c14, u17, u18):
            self.assertFalse(module.O.exists())

    def test_norm_gate_recomputes_all251_scores_and_rejects_bad_rank_scope_or_density(self):
        for module in (c13, c14):
            report, manifest, rows, phase = fixture(module)
            module.validate_norm(report, manifest, rows)
            for mutation in ('false_report', 'rank', 'count', 'density', 'source', 'threshold'):
                r, m, data = copy.deepcopy((report, manifest, rows))
                if mutation == 'false_report':r[next(iter(r))] = False
                if mutation == 'rank':data[2]['rank'] = 1
                if mutation == 'count':data[0]['phases'][phase]['segments'][0]['learner_scores'].pop()
                if mutation == 'density':data[0]['phases'][phase]['segments'][1]['learner_scores'][7] += .11
                if mutation == 'source':data[0]['source_sha256'] = {'wrong': 'source'}
                if mutation == 'threshold':data[0]['thresholds_unchanged']['max_abs'] = 1.
                with self.assertRaises(RuntimeError, msg=mutation):module.validate_norm(r, m, data)

    def test_update_worker_release_requires_actual_invocation_and_owner_before_exec(self):
        for module in (u17, u18):
            inv = 'a' * 32
            command = ['/CPU-only-fixture/torchrun', '--nproc-per-node=6']
            row = {'root_authorized_once': True, 'invocation_id': inv,
                'owner_sha256': 'fixturehash', 'registry_sha256': 'fixturehash', 'manifest_sha256': 'fixturehash'}
            owner = {'invocation_id': inv, 'main_pid': os.getpid(), 'main_start_ticks': 123}
            manifest = {'command': ['/CPU-only-fixture/python', '--', *command]}
            for bad in (False, True):
                actual_owner = {**owner, 'invocation_id': 'b' * 32} if bad else owner
                with patch.object(Path, 'exists', return_value=True), patch.object(module.c, 'load', side_effect=[row, actual_owner, manifest]), \
                     patch.object(module.p, 'sha', return_value='fixturehash'), patch.object(module.p.Ops, 'start_ticks', return_value=123), \
                     patch.dict(os.environ, {'INVOCATION_ID': inv}), patch.object(module.os, 'execvpe') as execute:
                    if bad:
                        with self.assertRaises(RuntimeError):module.release_worker(module.O, command)
                        execute.assert_not_called()
                    else:
                        module.release_worker(module.O, command)
                        self.assertEqual(execute.call_args.args[:2], (command[0], command))


if __name__ == '__main__':
    unittest.main(verbosity=2)
