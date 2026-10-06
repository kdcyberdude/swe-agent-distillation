"""CPU-only metadata and natural ownership fixtures; no live or payload reads."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_native_CURRENT_shared_MLP_stream_cycle_v1 as close
import qatservicev90_eval_parent_support_v1 as owned


def fixture(arm='baseline'):
    source = {'CPU_fixture.py': 'a' * 64}; contract = {'CPU_fixture': True}
    runtime = {'CPU_fixture_runtime': True}
    p4 = {'updates_completed': 4, 'policy_version': 'native-p4', 'base_sha256': 'd' * 64,
        'adapter_sha256': '1' * 64, 'applied_prepared_sha256': [str(n) * 64 for n in range(1, 5)]}
    metadata = {'updates_completed': 5, 'source_policy_version': 'native-p4', 'policy_version': 'native-p5-controlled-proof',
        'adapter_sha256': '2' * 64, 'base_sha256': p4['base_sha256'], 'contract': contract,
        'applied_prepared_sha256': p4['applied_prepared_sha256'] + [close.GROUP5],
        'source_sha256': source, 'runtime_contract': runtime,
        'rank_state_sha256': {str(n): {'optimizer': 'o', 'rng': 'r'} for n in range(6)},
        'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required'}
    owner = {'unit': 'CPU_FIXTURE.service', 'main_pid': 900, 'main_start_ticks': 99,
        'invocation_id': 'a' * 32, 'control_group': '/CPU_FIXTURE.service'}
    manifest = {'controlled_arm': arm, 'runtime_contract': runtime,
        'resource_request': {'gpu_uuids': [str(n) for n in range(6)]}}
    parity = {'kind': 'resum_grpo_native_current_all_action_audit_v1', 'calls': 140, 'actions': 48238,
        'nonempty_compaction_intervals': 12, 'strict_native_current_behavior_parity_passed': True,
        'mean_abs_error': .000001, 'max_abs_error': .000007, 'mean_limit': .02, 'max_limit': .10,
        'audit_receipts': {str(n): {'path': 'CPU_fixture_audit' + str(n), 'sha256': 'a' * 64} for n in range(6)}}
    rows = {}; preclips = {}
    for rank in range(6):
        row = {'rank': rank, 'local_rank': rank, 'physical_index': rank, 'gpu_uuid': str(rank),
            'optimizer_steps': 1, 'adapter_sha256': metadata['adapter_sha256'], 'contract': contract,
            'source_sha256': source, 'runtime_contract': runtime, 'invocation_id': owner['invocation_id'],
            'worker_cgroup': '0::' + owner['control_group'], 'rounds': 24, 'real_segments': close.COUNTS[rank],
            'losses': [1.] * close.COUNTS[rank], 'maximum_real_segment_tokens': 8534,
            'grad_norm': .25, 'backward_seconds': 1., 'parity': parity,
            'worker_pid': 100 + rank, 'worker_start_ticks': 20 + rank}
        before = {key: row[key] for key in ('rank', 'source_sha256', 'runtime_contract', 'invocation_id',
            'losses', 'grad_norm', 'rounds', 'real_segments', 'parity')}
        before.update(kind='native_CURRENT_shared_MLP_stream_preclip_rank_v1', arm=arm,
            scope_closed_before_inspection=True, candidate_optimizer_steps_at_comparison=0,
            prepared_buffers={str(n): {} for n in range(240)}, selected_outputs=[{}] * 24,
            initial_state={'optimizer': {'tensor_count': 660, 'optimizer_step_values': [4.]}, 'rng': {'tensor_count': 2}},
            diagnostic_gradients={'candidate_gradients_before_clipping': True, 'comparison_tolerance': None,
                'named_local_gradients': [{'CPU_fixture': True}], 'baseline_moment_reconstruction_exact_gradient_claim': False},
            comparison_before_clip={'all_six_ranks_exact_equal': True,
                'all6_original_objective_forward_packed_state_exact': True})
        rows[str(rank)] = row; preclips[str(rank)] = before
    return metadata, p4, rows, preclips, manifest, owner, {'source_sha256': source}


class FakeOps:
    def __init__(self, owner):
        self.owner = owner; self.state = 'inactive'; self.invocation = ''; self.pid = '0'
        self.workers = {}; self.apps = ''; self.commands = []
    def show(self, unit):
        self.commands.append(('show', unit))
        return {'ActiveState': self.state, 'MainPID': self.pid, 'InvocationID': self.invocation, 'ControlGroup': ''}
    def start_ticks(self, pid): return self.workers.get(pid)
    def cgroup_pids(self, cgroup): return set()
    def run(self, command, timeout):
        self.commands.append(tuple(command))
        output = 'Result=success\nExecMainStatus=0\n' if command[0] == 'systemctl' else self.apps
        return SimpleNamespace(returncode=0, stdout=output)


class CPU(unittest.TestCase):
    def setUp(self): self.assertNotIn('torch', sys.modules)

    def test_exact_metadata_and_padding_both_arms(self):
        for arm in ('baseline', 'candidate'): close.validate_rows(*fixture(arm))
        for change, expected in (
                (lambda x: x[0]['applied_prepared_sha256'].reverse(), 'history'),
                (lambda x: x[2]['2'].update(real_segments=24), 'complete update'),
                (lambda x: x[2]['0']['parity'].update(actions=48237), 'complete update'),
                (lambda x: x[3]['0']['initial_state']['optimizer'].update(optimizer_step_values=[0.]), 'AdamW4'),
                (lambda x: x[3]['0']['comparison_before_clip'].update(all_six_ranks_exact_equal=False), 'raw/objective')):
            values = fixture('candidate'); change(values)
            with self.assertRaisesRegex(RuntimeError, expected): close.validate_rows(*values)

    def test_natural_terminal_accepts_GC_empty_invocation_rejects_active_and_reuse(self):
        owner = fixture()[5]; ops = FakeOps(owner)
        terminal, _ = close.natural_terminal(ops, owned, owner)
        self.assertEqual((terminal['state'], terminal['invocation_id'], terminal['main_pid']), ('inactive', '', 0))
        self.assertEqual(ops.commands[0], ('show', owner['unit']))
        for state, invocation, pid in (('active', '', '0'), ('inactive', 'b' * 32, '0'), ('failed', '', '0'), ('inactive', '', '90')):
            ops.state, ops.invocation, ops.pid = state, invocation, pid
            with self.assertRaises(RuntimeError): close.natural_terminal(ops, owned, owner)
        self.assertFalse(any('stop' in row or 'kill' in row for row in ops.commands))

    def test_live_worker_builder_and_selected_GPU_block_unrelated_GPU_allowed(self):
        _, _, rows, _, manifest, owner, _ = fixture(); ops = FakeOps(owner)
        ops.apps = 'UNRELATED_UUID, 88\n'
        close.require_epochs_and_GPU_apps_gone(ops, owner, rows, manifest)
        ops.workers[100] = 20
        with self.assertRaisesRegex(RuntimeError, 'worker epoch'): close.require_epochs_and_GPU_apps_gone(ops, owner, rows, manifest)
        ops.workers.clear(); ops.apps = '5, 99\n'
        with self.assertRaisesRegex(RuntimeError, 'GPU apps'): close.require_epochs_and_GPU_apps_gone(ops, owner, rows, manifest)
        ops.apps = ''; ops.workers[111] = 22
        with self.assertRaisesRegex(RuntimeError, 'builder epoch'):
            close.require_epochs_and_GPU_apps_gone(ops, owner, rows, manifest, {'pid': 111, 'start_ticks': 22})

    def test_exact_one_lease_ends_only_original_job_and_input_unchanged(self):
        artifact = close.LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTBASE1'; owner = fixture()[5]
        lease = {'id': artifact.name, 'unit': owner['unit'], 'main_pid_at_launch': str(owner['main_pid']), 'state_at_launch': 'active'}
        other = {'id': 'UNRELATED', 'unit': 'OTHER.service', 'main_pid_at_launch': '999', 'state_at_launch': 'active'}
        state = {'leases': [lease, other], 'active_lab_jobs': [lease, other], 'unrelated_metadata': {'keep': True}}
        before = copy.deepcopy(state); proof = {'path': '/CPU_fixture_terminal', 'sha256': 'a' * 64}
        result, ended = close.retire_exact_lease(state, artifact, owner, proof, 'CPU_fixture_time')
        self.assertEqual(state, before); self.assertEqual(result['leases'][1], other)
        self.assertEqual(result['active_lab_jobs'], [other]); self.assertTrue(ended['ended'])
        for leases in ([], [lease, copy.deepcopy(lease)], [{**lease, 'state_at_launch': 'ended'}]):
            with self.assertRaisesRegex(RuntimeError, 'one active'):
                close.retire_exact_lease({**state, 'leases': leases}, artifact, owner, proof, 'CPU_fixture_time')

    def test_execute_natural_gate_precedes_metadata_invocation_and_payload(self):
        artifact = close.LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTBASE1'; owner = fixture()[5]
        with patch.object(close, 'load', return_value=owner) as read, patch.object(owned, 'Ops', return_value=FakeOps(owner)), \
                patch.object(close, 'natural_terminal', side_effect=RuntimeError('NATURAL_FIRST')), \
                patch.object(close, 'checked') as checked, patch.object(close, 'rehash_artifacts') as raw:
            with self.assertRaisesRegex(RuntimeError, 'NATURAL_FIRST'): close.execute(artifact)
            self.assertEqual(read.call_args_list[0].args, (artifact / 'parent_owned_v1.json',))
            self.assertEqual(read.call_count, 1); checked.assert_not_called(); raw.assert_not_called()

    def test_actual_rehash_path_and_digest_guards_with_mock_bytes_only(self):
        metadata, _, rows, preclips, _, _, _ = fixture()
        artifact = close.LAB / 'experiments/CPU_FIXTURE_NO_FILES'
        digest = 'a' * 64
        metadata['rank_state_sha256'] = {str(n): {'optimizer': digest, 'rng': digest} for n in range(6)}
        for key, before in preclips.items():
            before['diagnostic_gradients'].update(path=str(artifact / 'baseline/preclip' / f'gradients-rank{key}.safetensors'), sha256=digest)
        receipts = {str(n): {'path': str(artifact / f'CPU_fixture_audit{n}.json'), 'sha256': digest} for n in range(6)}
        for row in rows.values(): row['parity']['audit_receipts'] = receipts
        adapter = {'tensor_sha256': metadata['adapter_sha256'], 'adapter_dtype': 'bfloat16', 'safetensors_file_sha256': digest}
        with patch.object(close, 'load', return_value=adapter), patch.object(close, 'sha', return_value=digest):
            actual = close.rehash_artifacts(artifact, metadata, rows, preclips)
            self.assertEqual(len(actual), 40)
            preclips['3']['diagnostic_gradients']['path'] = str(close.LAB / 'UNRELATED_PAYLOAD')
            with self.assertRaisesRegex(RuntimeError, 'Exact rank unclipped'):
                close.rehash_artifacts(artifact, metadata, rows, preclips)
        preclips['3']['diagnostic_gradients']['path'] = str(artifact / 'baseline/preclip/gradients-rank3.safetensors')
        with patch.object(close, 'load', return_value=adapter), patch.object(close, 'sha',
                side_effect=lambda path: 'b' * 64 if Path(path).name == 'rng-rank2.pt' else digest):
            with self.assertRaisesRegex(RuntimeError, 'bytes changed'): close.rehash_artifacts(artifact, metadata, rows, preclips)

    def test_default_dry_and_unknown_artifact_no_runtime(self):
        with patch.object(close, 'execute') as execute:
            row = close.main(['--artifact', str(close.LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTBASE1')])
            self.assertEqual(row['lease_mutations'], 0); execute.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'Only exact'): close.main(['--artifact', str(close.LAB / 'experiments/UNRELATED')])


if __name__ == '__main__': unittest.main()
