"""Saved-JSON TEST84 outcome and exact cleanup fixtures; no live resources."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_TEST84_paired_v1 as h


def fixture():
    manifest = {'episodes': [], 'actual_six_iteration_completion': {'path': 'CPU-proof', 'sha256': 'a' * 64}}
    episodes, saved, digests = [], {}, {}
    for index, (seed, arm) in enumerate((seed, arm) for seed in h.SEEDS for arm in (h.ARMS if seed == h.SEEDS[0] else h.ARMS[::-1])):
        run = h.OUT / 'group' / ('attempt_%02d_fastapi_14978_seed_%d' % (index, seed))
        expected = {'attempt_index': index, 'task_number': 84, 'instance_id': 'fastapi_14978',
            'seed': seed, 'arm': arm, 'output_directory': str(run)}
        manifest['episodes'].append(expected)
        row = {**{key: expected[key] for key in ('task_number', 'instance_id', 'seed', 'arm')},
            'rollout_index': index, 'status': 'complete', 'request_ids': ['CPU-request-' + str(index)],
            'rollout_id': 'CPU-rollout-' + str(index), 'snapshot_identity': ['CPU', 'same-snapshot'],
            'grader_version': 'CPU-grader', 'grader_image_id': 'CPU-image', 'resolved': False, 'reward': 0,
            'failure_counted': True, 'all_calls_strict_current_verified': True, 'test_only': True,
            'validation_only': False, 'all_agent_calls': 1, 'all_agent_actions': 2,
            'raw_source_sha256': {str(run / 'CPU-raw.json'): str(index) * 64}}
        saved[run / 'collection_attempt_result_v1.json'] = row
        saved[run / 'validation_current_proofs/all_calls_strict_result.json'] = {'status': 'pass',
            'optimizer_admission': False, 'all_original_calls': 1, 'all_original_actions': 2,
            'per_call_strict_results': [{'strict_selected_actions_pass': True,
                'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}}]}
        digests.update({Path(path): digest for path, digest in row['raw_source_sha256'].items()})
        episodes.append(copy.deepcopy(row))
    report = {'kind': h.KIND, 'episodes': episodes, 'planned_attempts': 4, 'terminal_attempts': 4,
        'retry_count': 0, 'test_only': True, 'optimizer_admission': False,
        'actual_six_iteration_completion': manifest['actual_six_iteration_completion'],
        'failure_attempts_including_unresolved': 4, **h.original_summary(episodes)}
    validate = FunctionType(h.interpret.__code__, {**h.interpret.__globals__, 'load': lambda path: saved[path],
        'owned': SimpleNamespace(sha=lambda path: digests[path]), 'link': lambda path: {'path': str(path), 'sha256': 'b' * 64}})
    return manifest, report, saved, validate


class Checks(unittest.TestCase):
    def test_four_strict_unresolved_is_complete_without_quality_gain(self):
        manifest, report, saved, validate = fixture()
        summary, strict = validate(report, manifest)
        self.assertEqual(summary['status'], 'complete_capture'); self.assertEqual(len(strict), 4)
        self.assertEqual(len(summary['paired_results']), 2); self.assertEqual(summary['incident_cluster_count'], 1)
        self.assertTrue(all(row['final_minus_BASE'] == 0 for row in summary['paired_results']))
        self.assertFalse(summary['quality_improvement_verified'])
        for field, value in (('seed', 1), ('rollout_index', 1), ('task_number', 63), ('arm', h.ARMS[1])):
            bad = copy.deepcopy(report); bad['episodes'][0][field] = value
            with self.assertRaises(RuntimeError): validate(bad, manifest)
        path = Path(manifest['episodes'][0]['output_directory']) / 'validation_current_proofs/all_calls_strict_result.json'
        saved[path]['all_original_actions'] = 1
        with self.assertRaises(RuntimeError): validate(report, manifest)

    def test_error_enrichment_retained_and_status_drift_refused(self):
        manifest, report, saved, validate = fixture(); expected = manifest['episodes'][1]
        published = {'rollout_index': 1, 'seed': expected['seed'], 'status': 'error', 'failure_counted': True,
            'output_directory': expected['output_directory'], 'Docker_cleanup_verified': True}
        saved[Path(expected['output_directory']) / 'collection_attempt_result_v1.json'] = published
        report['episodes'][1] = {**published, **{key: expected[key] for key in ('arm', 'task_number', 'instance_id')}}
        report.update(h.original_summary(report['episodes']))
        self.assertEqual(validate(report, manifest)[0]['status'], 'incomplete_capture')
        bad = copy.deepcopy(report); bad['episodes'][1]['status'] = 'timeout'
        with self.assertRaises(RuntimeError): validate(bad, manifest)

    def test_failure_still_cleans_exact_four_paths_and_three_serving_owners(self):
        manifest, _, _, _ = fixture(); owner = {'unit': 'CPU-collector', 'main_pid': 10}
        records = [(identity, {'unit': identity, 'main_pid': index + 20}, Path('/CPU') / identity,
            {'resource_request': {'gpu_uuids': ['CPU-GPU-' + str(index)]}}) for index, identity in enumerate(h.SERVING)]
        events, created = [], {}
        def read(path):
            if path == h.OUT / 'result.json': raise ValueError('CPU malformed preserved report')
            raise AssertionError(path)
        fake_owned = SimpleNamespace(sha=lambda path: 'a' * 64,
            terminal_owned=lambda ops, row: events.append(('terminal', row['unit'])) or {'state': 'failed'},
            stop_owned=lambda ops, row: events.append(('stop', row['unit'])) or 'CPU-stop',
            create=lambda path, row: created.update({path: row}))
        class Cleaner:
            def __init__(self, value): self.manifest = value
            def __call__(self, path):
                events.append(('Docker', str(path))); return {'reconciled': True, 'owned_after': []}
        ops = SimpleNamespace(run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='Result=exit-code\nExecMainStatus=1\n'))
        namespace = {**h.close.__globals__, 'immutable_inputs': lambda *args: (manifest, owner, records),
            'RetirementRaceOps': lambda: ops, 'owned': fake_owned, 'load': read,
            'link': lambda path: {'path': str(path), 'sha256': 'a' * 64},
            'retire_tail': lambda rows, unused: events.append(('leases', [row[0] for row in rows])),
            'subprocess': SimpleNamespace(check_output=lambda *args, **kwargs: 'CPU-unrelated-GPU, 99')}
        close = FunctionType(h.close.__code__, namespace)
        with patch.dict(sys.modules, {'paired_internal_TEST84_cleanup_v1': SimpleNamespace(AttemptDockerCleanup=Cleaner)}), \
                patch.object(Path, 'exists', return_value=True), redirect_stdout(io.StringIO()):
            close('a' * 64, 'b' * 64, 'c' * 64)
        self.assertEqual(events[0], ('terminal', owner['unit']))
        self.assertEqual([row[1] for row in events if row[0] == 'Docker'], [row['output_directory'] for row in manifest['episodes']])
        self.assertEqual([row[1] for row in events if row[0] == 'stop'], list(h.SERVING))
        self.assertEqual(events[-1], ('leases', [h.OUT.name, *h.SERVING]))
        terminal = created[h.OUT / 'root_actual_natural_terminal_TEST84_v1.json']
        self.assertFalse(terminal['complete_capture_verified']); self.assertEqual(terminal['actual_exitcode'], 1)
        self.assertEqual(terminal['publication_validation_error'], 'CPU malformed preserved report')

    def test_original_retirement_tail_ends_only_four_exact_leases(self):
        with tempfile.TemporaryDirectory() as directory:
            lab = Path(directory); (lab / 'orchestration').mkdir()
            records = [(identity, {'unit': identity + '.service', 'main_pid': i + 10}, lab / (identity + '.json'), {})
                for i, identity in enumerate((h.OUT.name, *h.SERVING))]
            for _, _, receipt, _ in records: receipt.write_text('{}')
            targets = [{'id': identity, 'unit': owner['unit'], 'main_pid_at_launch': str(owner['main_pid']),
                'state_at_launch': 'active'} for identity, owner, _, _ in records]
            unrelated = {'id': 'unrelated', 'unit': 'unrelated.service', 'main_pid_at_launch': '100', 'state_at_launch': 'active'}
            state = {'leases': [*targets, unrelated], 'active_lab_jobs': copy.deepcopy([*targets, unrelated])}
            path = lab / 'orchestration/state.json'; path.write_text(json.dumps(state))
            with patch.object(h, 'LAB', lab), redirect_stdout(io.StringIO()): h.retire_tail(records, None)
            result = json.loads(path.read_text())
            self.assertTrue(all(row['state_at_launch'] == 'ended' for row in result['leases'][:4]))
            self.assertEqual(result['leases'][-1], unrelated); self.assertEqual(result['active_lab_jobs'], [unrelated])

    def test_original_identity_guard_refuses_changed_epoch_before_signal(self):
        owner = {'unit': 'CPU.service', 'invocation_id': 'a' * 32, 'main_pid': 10,
            'main_start_ticks': 20, 'control_group': '/CPU.service', 'allowed_cmdlines': [['CPU']]}
        signals = []
        ops = SimpleNamespace(show=lambda unit: {'ActiveState': 'active', 'InvocationID': 'a' * 32,
                'MainPID': '10', 'ControlGroup': '/CPU.service'}, cmdline=lambda pid: ['CPU'],
            start_ticks=lambda pid: 21, terminate_exact_pid=lambda *args: signals.append(args))
        with self.assertRaises(RuntimeError): h.owned.stop_owned(ops, owner)
        self.assertEqual(signals, [])

    def test_default_dry_does_not_read_or_query(self):
        with patch.object(h, 'immutable_inputs', side_effect=AssertionError('read')), \
                patch.object(h, 'RetirementRaceOps', side_effect=AssertionError('runtime')), redirect_stdout(io.StringIO()):
            self.assertTrue(h.main([])['CPU_dry_only'])


if __name__ == '__main__': unittest.main()
