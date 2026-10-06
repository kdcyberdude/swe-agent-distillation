"""CPU metadata/entry/cleanup fixtures; no task, verifier or runtime access."""
import copy
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import paired_internal_TEST84_common_v1 as v
import paired_internal_TEST84_capture_v1 as capture
import paired_internal_TEST84_entry_v1 as entry
import launch_paired_internal_TEST84_parent_v1 as parent
from paired_internal_TEST84_cleanup_v1 import AttemptDockerCleanup


def binding(name, port, updated=False):
    def service(ident, endpoint, worker):
        root = LAB / 'experiments' / ident
        return {'artifact_root': str(root), 'owner_path': str(root / 'parent_owned_v1.json'),
            'unit': 'grpo-lab-' + ident.lower() + '.service', 'base_url': 'http://127.0.0.1:%d/v1' % endpoint,
            'server_config_sha256': 'c' * 64, 'native_capture_required': True,
            'workers': [{'pp_rank': rank, 'pid': worker + rank} for rank in range(3)],
            'original_service_owner': {'unit': 'grpo-lab-' + ident.lower() + '.service', 'main_pid': worker,
                'invocation_id': 'CPU_FIXTURE_ONLY_' + ident, 'control_group': '/cpu-fixture'}}
    return {'schema_version': 1, 'root_authorized_once': True,
        'acting': service(name, port, 100 if not updated else 200), 'summary': service('CPUFIXFROZEN', 8040, 300),
        'policy': {'version': 'native-p6' if updated else 'base', 'alias': 'CPUFIX-p6' if updated else v.MODEL,
            'checkpoint': v.plan_gate()['candidate_checkpoint']['adapter_tensor_sha256'] if updated else 'CPU_FIXTURE_BASE_URI'},
        'current_checkpoint_full_hash_and_identity': {'path': str(parent.first.MODEL_RECEIPT),
            'sha256': parent.first.MODEL_RECEIPT_SHA}}


def manifest():
    bundle = {'policy_bindings': dict(zip(v.ARMS, (binding('CPUFIXTESTBASE', 8051), binding('CPUFIXTESTP6', 8050, True)))),
        'native_qualifications': {arm: {'case': None, 'http': None} for arm in v.ARMS}}
    return parent.build(SimpleNamespace(id='PAIRTEST84FINALCPUFIX1', completion=None, first_cycle=None,
        validator_review=None), bundle)


class TEST84CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        if 'torch' in sys.modules:
            self.assertFalse(sys.modules['torch'].cuda.is_initialized())

    def test_frozen_metadata_roles_and_exposure_limits(self):
        plan = v.plan_gate()
        self.assertEqual(v.validation_task('fastapi_14978'), (84, False))
        self.assertFalse(plan['positive_gain_required'])
        self.assertFalse(plan['whole_partition_family_clean_claim'])
        self.assertFalse(plan['external_clean_holdout_claim'])
        self.assertEqual(plan['validation_selection_freeze']['default_policy'], v.ARMS[0])
        for instance in ('fastapi_14301', 'fastapi_14360', 'rich_3471', 'rich_3521'):
            with self.subTest(instance=instance), self.assertRaises(ValueError): v.validation_task(instance)

    def test_actual_parent_build_exact_four_paths_budgets_and_P6(self):
        m = manifest()
        self.assertIs(v.manifest_gate(m), m)
        self.assertEqual([(r['task_number'], r['instance_id'], r['seed'], r['arm']) for r in m['episodes']], v.expected_order())
        self.assertEqual(v.WAVES, ((0, 2), (1, 3)))
        self.assertEqual((m['partition'], m['test_only'], m['validation_only']), ('test', True, False))
        self.assertEqual((m['resource_request']['host_ram_peak_gib_estimate'], m['resource_request']['cpu_threads'],
            m['resource_request']['docker_slots'], m['resource_request']['timeout_seconds']), (20, 6, 2, 9900))
        self.assertEqual(m['resource_request']['physical_gpu_indices'], [])
        self.assertEqual(m['command'][3], str(parent.ENTRY))
        for r in m['episodes']:
            self.assertEqual(r['argv'][1], str(parent.RUNNER))
            self.assertTrue(r['output_directory'].endswith('attempt_%02d_fastapi_14978_seed_%d' % (r['attempt_index'], r['seed'])))
        bad = copy.deepcopy(m['policy_bindings']); bad[v.ARMS[1]]['policy']['version'] = 'native-p5'
        with self.assertRaises(ValueError): v.paired_bindings(bad)

    def test_actual_manifest_gate_refuses_role_count_order_budget_and_fake_BASE(self):
        for edit in ('role', 'count', 'seed', 'order', 'call', 'tokens', 'runner', 'fake_BASE'):
            m = manifest(); r = m['episodes'][0]
            if edit == 'role': m['partition'] = 'validation'
            elif edit == 'count': m['episodes'].append(copy.deepcopy(r))
            elif edit == 'seed': r['seed'] += 1
            elif edit == 'order': m['episodes'][0], m['episodes'][1] = m['episodes'][1], m['episodes'][0]
            elif edit == 'runner': r['argv'][1] = str(capture.original.main.__globals__['v'].LAB / 'adapters/paired_internal_validation_capture_v2.py')
            elif edit == 'fake_BASE': r['argv'] += ['--policy-checkpoint', 'a' * 64]
            else:
                flag = '--max-steps' if edit == 'call' else '--context'; r['argv'][r['argv'].index(flag) + 1] = '64'
            with self.subTest(edit=edit), self.assertRaises(ValueError): v.manifest_gate(m)

    def test_actual_main_default_and_execute_refusal_before_live_gate(self):
        with (patch.object(sys, 'argv', [str(parent.__file__)]),
                patch.object(parent, 'bind_live', side_effect=AssertionError('live')),
                patch('sys.stdout', new_callable=io.StringIO) as output):
            parent.main()
            value = json.loads(output.getvalue())
            self.assertEqual((value['attempts'], value['partition'], value['launch_performed']), (4, 'test', False))
        with patch.object(sys, 'argv', [str(parent.__file__), '--execute']), patch.object(parent, 'bind_live', side_effect=AssertionError('live')):
            with self.assertRaises(ValueError): parent.main()

    def test_default_worker_binding_and_two_waves_use_only_new_attempt(self):
        self.assertEqual(entry.run_waves.__defaults__, (entry.run_attempt,))
        self.assertIs(entry.run_waves.__code__, entry.original.run_waves.__code__)
        self.assertIs(capture.main.__globals__['v'], v)
        self.assertIs(capture.main.__globals__['install_capture'], capture.original.install_capture)
        self.assertEqual(capture.main.__defaults__, capture.original.main.__defaults__)
        seen = []
        def attempt(row, local, deadline):
            seen.append((row['attempt_index'], local['binding']['policy']['version']))
            return {'rollout_index': row['attempt_index'], 'status': 'fixture'}
        with patch.object(entry.original, 'run_attempt', attempt):
            results = entry.run_waves(manifest(), 123)
        self.assertEqual([r['rollout_index'] for r in results], list(range(4)))
        self.assertEqual(dict(seen), {0: 'base', 1: 'native-p6', 2: 'native-p6', 3: 'base'})

    def test_actual_summary_one_incident_two_pairs_and_duplicate_ID_refusal(self):
        results = [{'status': 'complete', 'request_ids': ['HTTP%d' % i], 'rollout_id': 'ROLLOUT%d' % i,
            'instance_id': instance, 'seed': seed, 'arm': arm, 'resolved': False, 'reward': 0,
            'snapshot_identity': ['CPU_FIXED_SNAPSHOT'], 'grader_version': 'CPU_FIXED_GRADER', 'grader_image_id': 'CPU_IMAGE'}
            for i, (_, instance, seed, arm) in enumerate(v.expected_order())]
        result = entry.paired_summary(results)
        self.assertEqual(result['incident_cluster_count'], 1)
        self.assertEqual(len(result['paired_results']), 2)
        self.assertFalse(result['quality_improvement_verified'])
        results[-1]['rollout_id'] = results[0]['rollout_id']
        with self.assertRaises(ValueError): entry.paired_summary(results)

    def test_real_four_path_cleanup_preserves_mount_and_unrelated_ID(self):
        m = manifest(); run = Path(m['episodes'][0]['output_directory']); owned, other = 'a' * 64, 'b' * 64
        alive = {owned, other}; commands = []
        def command(argv):
            commands.append(argv)
            if argv[1] == 'ps': return '\n'.join(sorted(alive))
            if argv[1] == 'inspect':
                return json.dumps([{'Id': cid, 'Name': '/agent-123-fastapi_14978', 'Mounts': [{'Type': 'bind',
                    'Source': str(run / 'workspace' if cid == owned else LAB / 'experiments/UNRELATED/workspace'),
                    'Destination': '/workspace'}]} for cid in argv[2:]])
            if argv[1] == 'stop': alive.remove(argv[-1]); return argv[-1]
            raise AssertionError(argv)
        result = AttemptDockerCleanup(m, command=command, monotonic=lambda: 100)(run)
        self.assertTrue(result['reconciled']); self.assertEqual(result['owned_before'], [owned])
        self.assertEqual(alive, {other}); self.assertEqual([x[-1] for x in commands if x[1] == 'stop'], [owned])
        for wrong in (run.parent / 'attempt_00_seed_2026100710', run.parent / 'attempt_04_fastapi_14978_seed_2026100711',
                run.parent / '..' / 'group' / run.name):
            with self.subTest(wrong=str(wrong)), self.assertRaises(ValueError):
                AttemptDockerCleanup(m, command=lambda args: self.fail('Docker before exact path gate'))(wrong)

    def test_source_map_reads_only_metadata_and_keeps_original_numeric_gates(self):
        real = parent.c.sha
        def bounded(path):
            path = Path(path)
            if path.suffix not in ('.json', '.py'):
                self.fail('payload source hashing during CPU readiness: ' + str(path))
            return real(path)
        with patch.object(parent.c, 'sha', bounded): pins = parent.source_pins()
        self.assertEqual(pins[str(parent.OLD_PACKET.relative_to(v.ROOT))], parent.OLD_PACKET_SHA)
        for f in parent.NEW_FILES: self.assertIn(str((LAB / f).relative_to(v.ROOT)), pins)
        self.assertIs(v.completion_gate.__code__, v.original.completion_gate.__code__)
        self.assertIs(v.strict_saved_qualification.__code__, v.original.strict_saved_qualification.__code__)
        self.assertIs(parent.runtime_window.__code__, parent.original.runtime_window.__code__)


if __name__ == '__main__': unittest.main(verbosity=2)
