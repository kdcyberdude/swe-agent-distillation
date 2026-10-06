"""CPU-only bounded scheduling, identity and failure-path checks."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import real5_capture_recovery_entry_v1 as entry


class Clock:
    def __init__(self):
        self.value = 0.

    def __call__(self):
        return self.value


class RecoverySchedulingTests(unittest.TestCase):
    def fixture(self, root):
        old = root / 'old/attempt_00_seed_2026092900'
        old.mkdir(parents=True)
        live = {'observed_live': True, 'unit': 'original-92', 'invocation_id': 'same-owner',
            'main_pid': 100, 'main_start_ticks': 200, 'cgroup': '/exact', 'worker_uuid': 'same-GPU',
            'worker_pid': 101, 'worker_start_ticks': 201, 'endpoint_owner_pid': 100,
            'config_sha256': 'server-hash', 'port': 8023, 'adapter_request': None}
        bound = entry.original._binding(live, config_sha='server-hash', port=8023)
        first = {'attempt_index': 0, 'seed': 2026092900, 'status': 'complete',
            'optimizer_admission': False, 'run_dir': str(old), 'rollout_id': 'original-rollout',
            'grader_version': 'grader', 'grader_image_id': 'image', 'service_before': bound,
            'service_after': bound, 'docker_cleanup': {'reconciled': True}}
        result = old / 'result.json'
        result.write_text(json.dumps({'elapsed_seconds': 612.5422563552856,
            'finished_at': '2026-10-02T15:37:58.142104+00:00'}))
        ledger = root / 'old/group_real5_v1.json'
        ledger.write_text(json.dumps({'status': 'incomplete', 'task': {'instance_id': 'fastapi_14301'},
            'snapshot_sha256': 'snapshot-hash', 'snapshot_head': 'prepared-head', 'attempts': []}))
        snapshot = {'completed_receipt': first, 'result': {'path': str(result)},
            'original_group_ledger': {'path': str(ledger)}}
        parent = {'group_dir': str(old.parent), 'server_config_sha256': 'server-hash',
            'base_url': 'http://127.0.0.1:8023/v1', 'server_config': str(root / 'server_config.json')}
        return snapshot, parent, live, ledger

    def collect(self, root, *, fault=None):
        snapshot, parent, live, old_ledger = self.fixture(root)
        clock, calls, cleaned = Clock(), [], []
        service_count = 0

        def service():
            nonlocal service_count
            service_count += 1
            if fault == 'owner_drift' and service_count >= 3:
                return {**live, 'invocation_id': 'different'}
            return dict(live)

        def runner(argv, run_dir, timeout, environment):
            seed = int(argv[argv.index('--seed') + 1])
            calls.append({'seed': seed, 'timeout': timeout, 'run_dir': str(run_dir), 'argv': argv,
                'environment': {key: environment[key] for key in ('GRPO_LAB_BOUNDED_DOCKER',
                    'GRPO_LAB_EXACT_CONTEXT', 'GRPO_LAB_K6_EXPECTED_BASE_URL')}})
            clock.value += 901 if fault == 'episode_timeout' else 100
            return 1 if fault == 'runner_error' else 0

        def cleanup(run_dir):
            cleaned.append(str(run_dir))
            clock.value += 1
            return {'reconciled': True}

        def validate(run_dir, **kwargs):
            clock.value += 5400 if fault == 'group_timeout' else 1
            return {'status': 'complete', 'complete_worker_native_HTTP_segment_join_verified': True,
                'optimizer_admission': False,
                'rollout_id': 'original-rollout' if fault == 'duplicate_rollout' else f"new-{kwargs['seed']}",
                'grader_version': 'different' if fault == 'grader_drift' else 'grader', 'grader_image_id': 'image'}

        def sha(path):
            return 'server-hash' if Path(path) == Path(parent['server_config']) else 'snapshot-hash'

        before = old_ledger.read_bytes()
        with patch.object(entry.original.prior, 'sha256', sha), patch.object(entry, 'ROOT', root):
            ledger = entry.collect(group=root / 'new/group', snapshot=snapshot, parent=parent,
                service_witness=service, docker_witness=lambda _group: True,
                docker_cleanup=cleanup, runner=runner, validate=validate, monotonic=clock,
                wall_now=datetime(2026, 10, 2, 15, 40, tzinfo=timezone.utc))
        self.assertEqual(old_ledger.read_bytes(), before)
        return ledger, calls, cleaned, snapshot

    def test_fixed_remaining_five_and_original_episode_time_charge(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger, calls, cleaned, snapshot = self.collect(Path(temp))
            self.assertEqual(ledger['status'], 'complete')
            self.assertEqual([row['seed'] for row in calls], list(entry.original.SEEDS[1:]))
            self.assertEqual([row['attempt_index'] for row in ledger['attempts']], list(range(6)))
            self.assertEqual(ledger['attempts'][0]['run_dir'], snapshot['completed_receipt']['run_dir'])
            self.assertAlmostEqual(ledger['remaining_activity_seconds_at_admission'], 5387.457743644714)
            self.assertAlmostEqual(ledger['activity_seconds_charged_total'], 1122.5422563552856)
            self.assertAlmostEqual(ledger['read_only_recovery_interval_wall_seconds_excluded'], 121.857896)
            self.assertFalse(ledger['optimizer_admission'])
            self.assertEqual(len(cleaned), 5)
            for call in calls:
                self.assertEqual(call['timeout'], 900)
                self.assertNotIn('attempt_00', call['run_dir'])
                self.assertEqual(call['environment']['GRPO_LAB_K6_EXPECTED_BASE_URL'], 'http://127.0.0.1:8023/v1')
                self.assertEqual(call['argv'][call['argv'].index('--context') + 1], '32768')

    def test_each_failure_stops_without_retry_and_reconciles_owned_docker(self):
        for fault in ('runner_error', 'episode_timeout', 'owner_drift', 'duplicate_rollout', 'grader_drift', 'group_timeout'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as temp:
                ledger, calls, cleaned, snapshot = self.collect(Path(temp), fault=fault)
                self.assertEqual(ledger['status'], 'incomplete')
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(cleaned), 1)
                self.assertEqual(ledger['attempts'][-1]['status'], 'invalid')
                self.assertEqual(ledger['attempts'][-1]['seed'], entry.original.SEEDS[1])

    def test_existing_destination_is_rejected_before_runner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'new/group').mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                self.collect(root)

    def test_missing_witnesses_rejected_without_actions(self):
        with self.assertRaisesRegex(ValueError, 'live service'):
            entry.collect(group=Path('/unused'), snapshot={}, parent={}, service_witness=None,
                docker_witness=None, docker_cleanup=None, runner=None, validate=None)

    def test_no_torch_or_cuda_import(self):
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
