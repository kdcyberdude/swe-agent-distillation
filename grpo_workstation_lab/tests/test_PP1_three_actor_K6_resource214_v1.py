"""Focused CPU checks of actual Docker bounds and both214GiB admission paths."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import PP1_three_actor_K6_resource214_gate_v1 as gate
import launch_PP1_three_actor_parallel_support_v2 as support
import lease_run_PP1_three_actor_v2 as lease
import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v2 as collector
import fresh_grounded_K6_capture_PP1_three_actor_v2 as capture
import fresh_grounded_K6_group_entry_PP1_three_actor_task5_24_v2 as entry


class StopBeforeRuntime(Exception): pass


class Resource214CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.bundle = json.loads((LAB / 'orchestration/native_p1_actual_qualified_PP1_pool_v1.json').read_text())
        args = SimpleNamespace(id='FRESHHEADRESOURCE214CPU', iteration=2, task='fastapi_14301',
            seed_base=2026100490, parallel_attempts=3, episode_seconds=3000,
            model_receipt=gate.MODEL_RECEIPT, first_cycle=None, launch_review=None,
            learner_review=None, single_launch_review=None, resource_review=None)
        self.manifest = collector.build(args, self.bundle)
        self.live = [{'unit': 'CPU-owner%d.service' % i, 'host_ram_peak_gib_estimate': 48,
            'host_ram_reserve_gib': 0, 'cpu_threads': 8, 'docker_slots': 0,
            'gpu_uuids': [], 'ports': []} for i in range(4)]
        self.memory = 'MemTotal:       258947432 kB\nMemAvailable:   100000000 kB\n'

    def test_real_hash_checked_runner_load_changes_only_actual_memory_argument(self):
        original = capture._bound_docker_args
        observed = {}
        def stop_main(module):
            observed['before'] = module.docker_args(Path('/CPU-only/workspace'))
            original(module)
            module.main = lambda: module.docker_args(Path('/CPU-only/workspace'))
        with patch.dict(os.environ, {'GRPO_LAB_BOUNDED_DOCKER': '1'}), patch.dict(
                capture._resource_frozen_namespace_v2, {'_bound_docker_args': stop_main,
                    'adapt_updated_gate': lambda function: function}):
            actual = capture.run_frozen_entry(gate.ROOT / 'benchmarks/run_one.py', run_name='__main__')
        self.assertEqual(actual, ['--memory=6g' if x == '--memory=8g' else x for x in observed['before']])
        self.assertEqual(actual.count('--memory=6g'), 1)
        self.assertIn('--cpus=2', actual)
        with self.assertRaises(ValueError):
            capture.run_frozen_entry(gate.ROOT / 'benchmarks/run_one.py', run_name='changed')
        with patch.dict(capture._resource_frozen_namespace_v2, {'RUNNER_SHA': '0' * 64}), self.assertRaises(ValueError):
            capture.run_frozen_entry(gate.ROOT / 'benchmarks/run_one.py', run_name='__main__')

    def test_actual_controller_bounds_and_six_gib_docker_receipt(self):
        properties = 'MemoryMax=4294967296\nMemorySwapMax=0\nCPUQuotaPerSecUSec=2s\nKillMode=control-group\nRestart=no\n'
        with patch.object(collector.subprocess, 'run') as run, patch.object(collector.subprocess,
                'check_output', return_value=properties), patch.object(collector.parent.p, 'create') as create:
            collector.apply_bounds(self.manifest, {'CPU-owner': True})
        self.assertEqual(run.call_args.args[0][-2:], ['MemoryMax=4294967296', 'CPUQuota=200%'])
        receipt = create.call_args.args[1]
        self.assertEqual((receipt['process_MemoryMax_bytes'], receipt['Docker_memory_limit_bytes'],
            receipt['Docker_slots'], receipt['aggregate_RAM_reservation_GiB']), (4 * 2**30, 6 * 2**30, 3, 22))
        with (patch.object(collector.subprocess, 'run'), patch.object(collector.subprocess,
                'check_output', return_value=properties.replace('MemorySwapMax=0', 'MemorySwapMax=1')),
                patch.object(collector.parent.p, 'create') as create, self.assertRaises(ValueError)):
            collector.apply_bounds(self.manifest, {})
        create.assert_not_called()

    def test_real_preflight_214_fits_measured_total_minus32_and220_refuses(self):
        def show(unit): return {'ActiveState': 'active' if unit.startswith('CPU-owner') else 'inactive'}
        with (patch.object(support.lease, 'three_slot_admission') as admission, patch.object(support, 'load',
                return_value={'leases': self.live}), patch.object(support.p, 'Ops',
                return_value=SimpleNamespace(show=show)), patch.object(Path, 'read_text', return_value=self.memory),
                patch.object(support.os, 'cpu_count', return_value=48), patch.object(support.os,
                'pidfd_open', create=True), patch.object(support.shutil, 'disk_usage',
                return_value=SimpleNamespace(free=1000 * 2**30))):
            result = support.resource_preflight([self.manifest])
            self.assertEqual((result['aggregate_RAM_GiB'], result['aggregate_CPU'],
                result['aggregate_Docker_slots']), (214, 40, 3))
            admission.assert_called_once_with(self.manifest)
            bad = copy.deepcopy(self.manifest); bad['resource_request']['host_ram_peak_gib_estimate'] = 28
            with self.assertRaisesRegex(RuntimeError, 'Aggregate host memory'):
                support.resource_preflight([bad])

    def test_real_persistent_lease_boundary_stops_before_any_runtime_call(self):
        state = json.dumps({'active_lab_jobs': [], 'leases': self.live})
        def read_text(path, *args, **kwargs):
            return self.memory if str(path) == '/proc/meminfo' else state
        dependency = self.manifest['resource_request']['uses_live_service'].split()[0]
        def unit_state(unit):
            return ('active', '1') if unit.startswith('CPU-owner') or unit == dependency else ('inactive', '0')
        with (patch.object(lease, 'three_slot_admission'), patch.object(Path, 'read_text', read_text),
                patch.object(Path, 'read_bytes', side_effect=lambda: json.dumps(self.manifest).encode()),
                patch.object(Path, 'mkdir'), patch.object(Path, 'open', mock_open()),
                patch.object(lease.fcntl, 'flock'), patch.object(lease, 'unit_state', side_effect=unit_state),
                patch.object(lease.os, 'cpu_count', return_value=48), patch.object(lease, 'call',
                side_effect=StopBeforeRuntime) as call):
            with self.assertRaises(StopBeforeRuntime): lease.launch(Path('/CPU-only/manifest.json'))
            self.assertEqual(call.call_args.args[0][0], 'nvidia-smi')
            call.reset_mock(); self.manifest['resource_request']['host_ram_peak_gib_estimate'] = 28
            with self.assertRaisesRegex(RuntimeError, 'Host RAM lease budget'):
                lease.launch(Path('/CPU-only/manifest.json'))
            call.assert_not_called()

    def test_actual_capacity_proofs_and_original_queues_core_bindings_retained(self):
        admission = gate.actual_capacity_bundle(self.bundle)
        self.assertEqual((admission['aggregate_host_RAM_GiB'], admission['collector_host_RAM_GiB'],
            admission['Docker_memory_limit_bytes']), (214, 22, 6 * 2**30))
        self.assertEqual(self.manifest['actor_queues'], [[0, 3], [1, 4], [2, 5]])
        self.assertEqual([r['seed'] for r in self.manifest['episodes']], list(range(2026100490, 2026100496)))
        self.assertEqual(entry.run_queues.__code__, entry._resource_entry_source_v2.run_queues.__code__)
        self.assertEqual(entry.run_attempt.__code__, entry._resource_entry_source_v2.run_attempt.__code__)
        self.assertIs(entry.run_queues.__globals__, entry.__dict__)
        self.assertIs(support.parent.lease, lease)
        self.assertIs(collector.main.__globals__, collector.__dict__)
        self.assertIs(entry.main.__globals__, entry.__dict__)
        self.assertIs(capture.main.__globals__, capture.__dict__)
        self.assertIs(collector.gate, gate)
        self.assertEqual(gate.launch_review.__globals__['PACKET'], gate._resource_gate_source_v1.PACKET)
        self.assertIn('orchestration/lease_run_PP1_three_actor_v2.py', support.parent.launch_owned.__code__.co_consts)
        self.assertIn(6 * 2**30, entry.main.__code__.co_consts)


if __name__ == '__main__': unittest.main()
