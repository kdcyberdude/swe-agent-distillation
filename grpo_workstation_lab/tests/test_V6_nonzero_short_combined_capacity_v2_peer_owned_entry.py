"""Fresh actual owned_start, real owner core, CPU facts and CUDA stop sentinel."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import qat_load_probe as lease
import V6_nonzero_short_combined_capacity_worker_v2 as worker
import launch_V6_nonzero_short_combined_capacity_parent_v2 as parent


class BeforeCudaStop(RuntimeError):
    pass


class ActualOwnedEntryBoundary(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.path = LAB / 'experiments/CPU_fixture_not_created/manifest.json'
        self.unit = 'grpo-lab-cpu-fixture-capacity.service'
        self.group = f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{self.unit}'
        self.owner = {'main_pid': 424242, 'main_start_ticks': 987654,
            'invocation_id': 'CPU_fixture_only', 'control_group': self.group}
        self.request = {'physical_gpu_indices': list(range(6)),
            'gpu_uuids': [row[1] for row in lease.EXPECTED_GPUS], 'ports': [29806],
            'cpu_threads': 24, 'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
            'docker_slots': 0, 'timeout_seconds': 1800, 'timeout_stop_seconds': 20}
        self.coordinator = [str(ROOT / 'benchmarks/.venv/bin/python'),
            str(LAB / 'orchestration/launch_V6_nonzero_short_combined_capacity_parent_v2.py'),
            '--coordinator', '--manifest', str(self.path)]
        self.manifest = {'id': 'CPU_FIXTURE_ONLY', 'unit': self.unit,
            'coordinator_command': self.coordinator,
            'command': ['/usr/bin/env', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', *self.coordinator],
            'resource_request': self.request}
        self.actual_command = list(self.coordinator)
        self.props = {'ActiveState': 'active', 'MainPID': str(self.owner['main_pid']),
            'InvocationID': self.owner['invocation_id'], 'ControlGroup': self.group,
            'CPUQuotaPerSecUSec': '24s', 'MemoryMax': str(192 * 2**30), 'MemorySwapMax': '0',
            'RuntimeMaxUSec': '30min', 'TimeoutStopUSec': '20s',
            'KillMode': 'control-group', 'Restart': 'no'}
        self.lease_row = {'id': self.manifest['id'], 'unit': self.unit,
            'main_pid_at_launch': str(self.owner['main_pid']), **self.request}

    def read_text(self, path, *args, **kwargs):
        if str(path) in ('/proc/self/cgroup', f"/proc/{self.owner['main_pid']}/cgroup"):
            return '0::' + self.group
        if str(path) == f"/proc/{self.owner['main_pid']}/stat":
            return '424242 (CPU_fixture) ' + ' '.join(['S'] + ['0'] * 18 + [str(self.owner['main_start_ticks'])])
        if path == LAB / 'orchestration/state.json':
            return json.dumps({'active_lab_jobs': [self.lease_row]})
        raise AssertionError('Unregistered CPU fact read: ' + str(path))

    def read_bytes(self, path, *args, **kwargs):
        if str(path) == f"/proc/{self.owner['main_pid']}/cmdline":
            return b'\0'.join(value.encode() for value in self.actual_command) + b'\0'
        if str(path) == f"/proc/{self.owner['main_pid']}/environ":
            return ('INVOCATION_ID=' + self.owner['invocation_id']).encode() + b'\0'
        raise AssertionError('Unregistered CPU fact read: ' + str(path))

    def invoke_actual_entry(self):
        admission = {'root_authorized_once': True, 'manifest_sha256': 'CPU_fixture_hash'}
        def read_json(path):
            if Path(path).name == 'parent_admission_v1.json': return admission
            if Path(path).name == 'parent_owned_v1.json': return self.owner
            raise AssertionError('Unregistered CPU receipt read: ' + str(path))
        # Only saved preparation facts are stubbed; owned_start and its real gate run.
        with patch.object(worker, 'preflight', return_value=(self.manifest, {}, {})), \
            patch.object(worker.controls, 'read_json', side_effect=read_json), \
            patch.object(worker.controls, 'digest', return_value='CPU_fixture_hash'), \
            patch.object(Path, 'exists', return_value=True), \
            patch.object(Path, 'read_text', lambda path, *a, **k: self.read_text(path, *a, **k)), \
            patch.object(Path, 'read_bytes', lambda path, *a, **k: self.read_bytes(path, *a, **k)), \
            patch.object(subprocess, 'run', return_value=SimpleNamespace(
                stdout='\n'.join(f'{key}={value}' for key, value in self.props.items()))), \
            patch.object(lease, 'require_lease'), \
            patch.dict(os.environ, {'INVOCATION_ID': self.owner['invocation_id'], 'LOCAL_RANK': '0'}), \
            patch.object(torch.cuda, 'set_device', side_effect=BeforeCudaStop('CPU sentinel before CUDA')) as cuda:
            try:
                worker.owned_start(self.path)
            finally:
                self.assertFalse(torch.cuda.is_initialized())
                self.cuda_call_count = cuda.call_count

    def test_real_fresh_generated_header_reaches_only_pre_cuda_sentinel(self):
        self.assertIs(worker.owned_start.__globals__, worker.__dict__)
        self.assertIn('coordinator_owner_gate(manifest, owner)', ast.unparse(worker._owner_header_v2))
        with self.assertRaises(BeforeCudaStop): self.invoke_actual_entry()
        self.assertEqual(self.cuda_call_count, 1)

    def test_changed_actual_coordinator_argv_fails_real_gate_before_cuda(self):
        self.actual_command[-1] += '_wrong'
        with self.assertRaisesRegex(RuntimeError, 'launcher command or environment differs'):
            self.invoke_actual_entry()
        self.assertEqual(self.cuda_call_count, 0)

    def test_changed_declared_command_tail_fails_before_cuda(self):
        self.manifest['command'][-1] += '_wrong'
        with self.assertRaisesRegex(ValueError, 'coordinator MainPID command required'):
            self.invoke_actual_entry()
        self.assertEqual(self.cuda_call_count, 0)

    def test_unchanged_live_owner_resource_lease_gates_still_refuse(self):
        mutations = [('MainPID', '424243'), ('InvocationID', 'wrong'),
            ('ControlGroup', '/wrong'), ('CPUQuotaPerSecUSec', '23s'),
            ('MemoryMax', str(191 * 2**30)), ('MemorySwapMax', '1'),
            ('RuntimeMaxUSec', '29min'), ('TimeoutStopUSec', '19s'),
            ('KillMode', 'process'), ('Restart', 'always')]
        for key, wrong in mutations:
            with self.subTest(key=key):
                before = self.props[key]; self.props[key] = wrong
                with self.assertRaises(RuntimeError): self.invoke_actual_entry()
                self.assertEqual(self.cuda_call_count, 0); self.props[key] = before
        self.lease_row['ports'] = [29805]
        with self.assertRaisesRegex(RuntimeError, 'shared resource lease differs'):
            self.invoke_actual_entry()
        self.assertEqual(self.cuda_call_count, 0)


class ExactFreshChildPreflight(unittest.TestCase):
    def manifest(self):
        path = LAB / 'experiments/CPU_fixture_not_created/manifest.json'
        coordinator = [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(parent.__file__)),
            '--coordinator', '--manifest', str(path)]
        child = [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6',
            '--max-restarts=0', '--master-addr=127.0.0.1', '--master-port=29806',
            str(Path(worker.__file__)), '--manifest', str(path)]
        prefix = ['/usr/bin/env', '--chdir=' + str(ROOT), 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', 'QAT_LAB_GPU_LEASE=1',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'OMP_NUM_THREADS=4',
            'MKL_NUM_THREADS=4', 'CUBLAS_WORKSPACE_CONFIG=:4096:8']
        bounds = {'maximum_combined_tokens': 100, 'maximum_action_tokens': 2}
        manifest = {'optimizer_steps': 0, 'optimizer_admission': False,
            'production_admission': False, 'input_consumption': False,
            'candidate_checkpoint_consumption': False, 'checkpoint_loads': 1,
            'comparison_branches': list(worker.benchmark.BRANCHES), 'comparison_tolerance': None,
            'resource_request': {'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
                'ports': [29806], 'timeout_seconds': 1800, 'artifact_root': str(path.parent)},
            'coordinator_command': coordinator, 'capacity_worker_command': child,
            'command': prefix + coordinator, 'source_sha256': {}, 'update_dir': str(path.parent),
            'unit': 'CPU_fixture.service', 'selected_call_keys': [['CPU_fixture', 'rollout', 0, 0]],
            'actual_workload_bounds': bounds,
            'benchmark_prepared_rollouts': 'CPU_fixture', 'benchmark_provenance': 'CPU_fixture',
            'benchmark_native_current_values': 'CPU_fixture'}
        return path, manifest, bounds

    def run_preflight(self, path, manifest, bounds):
        inputs = {'zero_variance': False, 'cache_selected_keys': {('CPU_fixture', 'rollout', 0, 0)}}
        # Unavailable state/input proofs remain fixtures; actual argv guard runs.
        with patch.object(worker.controls, 'read_json', return_value=manifest), \
            patch.object(worker, 'source_gate'), \
            patch.object(worker, '_current_state_preflight', return_value=(manifest, {}, {})), \
            patch.object(worker.controls, 'pinned', return_value=path), \
            patch.object(worker.benchmark, 'prepare', return_value=inputs), \
            patch.object(worker.benchmark.storage, 'workload_bounds', return_value=bounds):
            result = worker.preflight(path)
        self.assertFalse(torch.cuda.is_initialized())
        return result

    def test_fresh_v2_parent_import_and_exact_child_commands(self):
        path, manifest, bounds = self.manifest()
        text = ast.unparse(parent._validate_v2)
        self.assertIn('import V6_nonzero_short_combined_capacity_worker_v2 as worker', text)
        self.assertNotIn('import V6_nonzero_short_combined_capacity_worker_v1 as worker', text)
        self.assertIs(parent.worker, worker)
        self.assertEqual(self.run_preflight(path, manifest, bounds)[0], manifest)

    def test_wrong_parent_worker_world_port_or_environment_refuses(self):
        path, original, bounds = self.manifest()
        changes = [('coordinator_command', 1, str(LAB / 'orchestration/launch_V6_nonzero_short_combined_capacity_parent_v1.py')),
            ('capacity_worker_command', 5, str(LAB / 'adapters/V6_nonzero_short_combined_capacity_worker_v1.py')),
            ('capacity_worker_command', 1, '--nproc-per-node=5'),
            ('capacity_worker_command', 4, '--master-port=29803'),
            ('command', 8, 'MKL_NUM_THREADS=3'), ('command', 9, 'CUBLAS_WORKSPACE_CONFIG=:16:8')]
        for key, index, wrong in changes:
            with self.subTest(key=key, index=index):
                manifest = copy.deepcopy(original); manifest[key][index] = wrong
                with self.assertRaisesRegex(ValueError, 'six-rank child under owned memory-closure'):
                    self.run_preflight(path, manifest, bounds)


if __name__ == '__main__':
    unittest.main()
