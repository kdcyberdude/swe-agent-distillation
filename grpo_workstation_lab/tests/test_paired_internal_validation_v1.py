"""CPU fixtures only: immutable selection, original capture, waves and final-history refusals."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import paired_internal_validation_common_v1 as v
import paired_internal_validation_entry_v1 as entry
import paired_internal_validation_capture_v1 as capture
import launch_paired_internal_validation_parent_v1 as parent
import fresh_grounded_K6_capture_PP1_v1 as original_capture
import fresh_grounded_K6_group_entry_PP1_task5_24_v1 as original_entry
import adjudicate_paired_validation_metadata_v1 as metadata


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
        'policy': {'version': 'native-p1' if updated else 'base', 'alias': 'CPUFIX-final' if updated else v.MODEL,
            'checkpoint': 'a' * 64 if updated else 'CPU_FIXTURE_BASE_URI'},
        'current_checkpoint_full_hash_and_identity': {'path': str(parent.first.MODEL_RECEIPT), 'sha256': parent.first.MODEL_RECEIPT_SHA}}


def manifest():
    bundle = {'policy_bindings': dict(zip(v.ARMS, (binding('CPUFIXBASE', 8042), binding('CPUFIXFINAL', 8043, True)))),
        'native_qualifications': {arm: {'case': None, 'http': None} for arm in v.ARMS}}
    return parent.build(SimpleNamespace(id='PAIRINTERNALFINALCPUFIX1', completion=None, first_cycle=None), bundle)


class PairedValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()

    def test_metadata_exact_index_and_historical_limits(self):
        decision = metadata.build()
        self.assertEqual([row['task_number'] for row in decision['selected_tasks']], [63, 1])
        self.assertEqual(len(decision['selected_metadata_candidates_adjudicated']), 11)
        self.assertFalse(decision['whole_partition_family_clean_claim'])
        for task in ('fastapi_14301', 'fastapi_14430', 'fastapi_14459'):
            with self.assertRaises(ValueError): v.validation_task(task)

    def test_equal_controls_fixed_order_and_command_negative_cases(self):
        m = manifest()
        self.assertEqual((m['resource_request']['host_ram_peak_gib_estimate'], m['resource_request']['cpu_threads'],
            m['resource_request']['docker_slots'], m['resource_request']['timeout_seconds']), (20, 6, 2, 9900))
        for edit in ('seed', 'order', 'arm', 'output', 'call_cap', 'token_cap', 'instance', 'fake_BASE_adapter'):
            bad = copy.deepcopy(m)
            row = bad['episodes'][0]
            if edit == 'seed': row['seed'] += 1
            elif edit == 'order': bad['episodes'][0], bad['episodes'][1] = bad['episodes'][1], bad['episodes'][0]
            elif edit == 'arm': row['arm'] = v.ARMS[1]
            elif edit == 'output': row['output_directory'] = bad['episodes'][1]['output_directory']
            elif edit == 'fake_BASE_adapter': row['argv'] += ['--policy-checkpoint', 'a' * 64]
            else:
                flag = {'call_cap': '--max-steps', 'token_cap': '--context', 'instance': '--instance'}[edit]
                row['argv'][row['argv'].index(flag) + 1] = '64' if edit != 'instance' else 'fastapi_14301'
            with self.subTest(edit=edit), self.assertRaises(ValueError): v.manifest_gate(bad)

    def test_original_capture_and_attempt_code_identity(self):
        self.assertIs(capture.install_capture.__code__, original_capture.install_capture.__code__)
        self.assertIs(entry.run_attempt.__code__, original_entry.run_attempt.__code__)
        self.assertIs(entry.run_attempt.__globals__['AttemptDockerCleanup'], original_entry.AttemptDockerCleanup)
        self.assertIs(entry.run_attempt.__globals__['run_bounded'], original_entry.run_bounded)
        self.assertIs(entry.run_attempt.__globals__['validate_episode'], entry.validate_episode)
        self.assertIs(original_entry.validate_episode, entry.source.validate_episode)

    def test_new_completed_attempt_refreshes_original_cached_receipt_snapshot(self):
        import native_current_head_verify_v2 as pp3
        import single5090_native_policy_verify_v1 as pp1
        self.assertIs(entry.receipt_index, pp3.receipt_index)
        self.assertIs(entry.receipt_index, pp1._base_proxy.receipt_index)
        with tempfile.TemporaryDirectory(prefix='CPU_PAIR_INDEX_') as temp:
            root = Path(temp); (root / 'capture').mkdir()
            first = root / 'capture/terminal-first.json'
            first.write_text(json.dumps({'request_id': 'CPU-FIRST'}))
            entry.receipt_index.cache_clear()
            self.assertEqual(set(entry.receipt_index(str(root), 'CPU-manifest', 'CPU-epoch')[1]), {'CPU-FIRST'})
            second = root / 'capture/terminal-second.json'
            second.write_text(json.dumps({'request_id': 'CPU-SECOND'}))
            self.assertNotIn('CPU-SECOND', entry.receipt_index(str(root), 'CPU-manifest', 'CPU-epoch')[1])
            entry.receipt_index.cache_clear()
            self.assertEqual(set(entry.receipt_index(str(root), 'CPU-manifest', 'CPU-epoch')[1]), {'CPU-FIRST', 'CPU-SECOND'})
        entry.receipt_index.cache_clear()

    def test_four_actual_CPU_waves_one_per_actor_and_order(self):
        m, calls, lock = manifest(), [], threading.Lock()
        barriers = [threading.Barrier(2) for _ in range(4)]
        active = {arm: 0 for arm in v.ARMS}; peak = dict(active)
        wave_by_index = {index: wave for wave, indices in enumerate(v.WAVES) for index in indices}
        def attempt(row, local, deadline):
            with lock:
                active[row['arm']] += 1; peak[row['arm']] = max(peak[row['arm']], active[row['arm']])
                calls.append(row['attempt_index'])
            barriers[wave_by_index[row['attempt_index']]].wait(timeout=3)
            with lock: active[row['arm']] -= 1
            return {'rollout_index': row['attempt_index'], 'seed': row['seed'], 'status': 'error',
                'failure_counted': True, 'raw_artifacts_preserved': True}
        results = entry.run_waves(m, 0, attempt)
        self.assertEqual(len(results), 8); self.assertEqual(peak, dict.fromkeys(v.ARMS, 1))
        self.assertEqual([set(calls[index:index + 2]) for index in range(0, 8, 2)], [set(wave) for wave in v.WAVES])
        self.assertEqual(entry.paired_summary(results)['status'], 'incomplete_capture')
        self.assertEqual([row['rollout_index'] for row in results], list(range(8)))

    def test_paired_accounting_unresolved_retained_snapshot_and_ID_refusals(self):
        results = []
        for row in manifest()['episodes']:
            reward = int(row['arm'] == v.ARMS[1] and row['task_number'] == 63)
            results.append({**row, 'rollout_index': row['attempt_index'], 'status': 'complete', 'resolved': bool(reward),
                'reward': reward, 'failure_counted': not reward, 'request_ids': ['cpu-id%d' % row['attempt_index']],
                'rollout_id': 'cpu-rollout%d' % row['attempt_index'], 'snapshot_identity': [row['instance_id'], 'cpu-base'],
                'grader_version': '2026-09-25-dependency-era-v5', 'grader_image_id': 'cpu-grader'})
        summary = entry.paired_summary(results)
        self.assertEqual(len(summary['paired_results']), 4); self.assertEqual(sum(row['failure_counted'] for row in results), 6)
        self.assertFalse(summary['quality_improvement_verified']); self.assertEqual(summary['incident_cluster_count'], 2)
        for edit in ('snapshot', 'request'):
            bad = copy.deepcopy(results)
            if edit == 'snapshot': bad[1]['snapshot_identity'][1] = 'other'
            else: bad[1]['request_ids'] = bad[0]['request_ids']
            with self.assertRaises(ValueError): entry.paired_summary(bad)

    def test_owner_window_exact_epoch_finite_bound_and_matching_numeric_controls(self):
        owner = {'main_pid': 123, 'invocation_id': 'cpu-epoch', 'control_group': '/cpu-fixture'}
        props = {'ActiveState': 'active', 'MainPID': '123', 'InvocationID': 'cpu-epoch', 'ControlGroup': '/cpu-fixture',
            'RuntimeMaxUSec': '3h 20min', 'ActiveEnterTimestampMonotonic': '100000000'}
        self.assertEqual(parent.owner_window(owner, props, 2200)['remaining_seconds'], 9900)
        for changed in ({'InvocationID': 'restarted'}, {'RuntimeMaxUSec': 'infinity'}, {'RuntimeMaxUSec': '4h'},
            {'ActiveEnterTimestampMonotonic': '99999999'}):
            with self.assertRaises((ValueError, RuntimeError)): parent.owner_window(owner, {**props, **changed}, 2200)
        argv = ['vllm', 'serve', v.MODEL, '--host', '127.0.0.1', '--port', '8042', '--max-model-len', '32768', '--max-num-seqs', '1']
        updated = [*argv[:-2], '--max-num-seqs', '1', '--served-model-name', 'actual-final', '--lora-modules', 'actual-final=/actual']
        self.assertEqual(parent.normalized_serving_argv(argv), parent.normalized_serving_argv(updated))
        updated[updated.index('--max-num-seqs') + 1] = '2'
        self.assertNotEqual(parent.normalized_serving_argv(argv), parent.normalized_serving_argv(updated))

    def test_missing_final_proof_and_bad_iteration_count_fail_before_any_model_or_runtime(self):
        with self.assertRaises(TypeError): v.completion_gate(None, binding('CPUFIXFINAL', 8043, True))
        receipt = {'kind': 'actual_prespecified_TRAIN5_six_K6_iterations_complete_v1', 'status': 'pass',
            'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'source_model_sha256': v.MODEL_SHA256,
            'training_iterations_completed': 5, 'groups': [{}] * 6}
        with patch.object(v, 'checked', return_value=receipt), self.assertRaises(ValueError):
            v.completion_gate({'path': 'CPU_ONLY_FIXTURE', 'sha256': 'x'}, binding('CPUFIXFINAL', 8043, True))
        self.assertFalse(torch.cuda.is_initialized())

    def test_six_iteration_history_zero_variance_retains_real_step_and_missing_rank_refused(self):
        # Admission-interface fixture; native export/model/prepare validation is
        # independently covered by the unchanged reused original CPU reviews.
        import resum_grpo_training_v1 as original
        with tempfile.TemporaryDirectory(prefix='CPU_PAIR_HISTORY_', dir=LAB / 'experiments') as temp:
            root = Path(temp)
            def save(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
                return {'path': str(path), 'sha256': v.sha(path)}
            config = {'adapter_directory': str(root / 'updated'), 'policy_version': 'native-p1',
                'policy_alias': 'CPUFIX-final', 'policy_checkpoint': 'a' * 64}
            export = save(root / 'actual_export_CPU_fixture.json', config)
            prescribed = [list(range(2026100480, 2026100486))] + [row['seeds'] for row in v.load(v.TRAIN_PLAN)['remaining_training_iterations']]
            records, prepared_digests = [], []
            for iteration, seeds in enumerate(prescribed, 1):
                directory = root / ('group%d' % iteration)
                saved_manifest = save(directory / 'manifest.json', {'iteration': iteration, 'task_number': 5,
                    'instance_id': 'fastapi_14301', 'maximum_calls': 24, 'compaction_threshold': 8192,
                    'combined_context_tokens': 32768, 'episodes': [{'seed': seed} for seed in seeds]})
                episodes = [{'seed': seed, 'status': 'complete', 'reward': int(iteration == 1 and index == 0),
                    'rollout_id': 'CPU-rollout-%d-%d' % (iteration, index), 'request_ids': ['CPU-request-%d-%d' % (iteration, index)]}
                    for index, seed in enumerate(seeds)]
                group = save(directory / 'complete_group_binding_v1.json', {'manifest_sha256': saved_manifest['sha256'],
                    'episodes': episodes, 'policy_version': 'base' if iteration == 1 else 'native-p1',
                    'checkpoint_id': 'CPU_FIXTURE_BASE_URI' if iteration == 1 else 'a' * 64})
                prepared = save(directory / 'prepared_rollouts.json', {'CPU_fixture_iteration': iteration})
                prepared_digests.append(prepared['sha256'])
                preparation = save(directory / 'preparation_proof.json', {'complete_group_binding': group})
                result = save(directory / 'result.json', {'status': 'complete_capture', 'planned_attempts': 6,
                    'terminal_attempts': 6, 'retry_count': 0, 'episodes': episodes})
                records.append({'training_iteration': iteration, 'preparation': preparation, 'collection_result': result,
                    'optimizer_update_occurred': iteration == 1, 'post_iteration_export': export if iteration == 1 else None})
            resume = save(root / 'resume_manifest.json', {'update_dir': config['adapter_directory'], 'optimizer_steps': 0,
                'optimizer_admission': False, 'source_sha256': {}})
            ranks = [save(root / ('rank%d.json' % rank), {'rank': rank, 'status': 'restore_only_full_genuine_segment_complete',
                'manifest_sha256': resume['sha256'], 'source_sha256': {}, 'adapter_sha256': 'a' * 64, 'optimizer_steps': 0,
                'updates_completed_unchanged': 1, 'CPU_CUDA_RNG_exact': True, 'exported_vs_restored_scores_exact': True,
                'optimizer_state': {'optimizer_step_values': [1.]}}) for rank in range(6)]
            receipt = {'kind': 'actual_prespecified_TRAIN5_six_K6_iterations_complete_v1', 'status': 'pass',
                'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'source_model_sha256': v.MODEL_SHA256,
                'training_iterations_completed': 6, 'verified_optimizer_updates': 1, 'groups': records,
                'final_resume': {'manifest': resume, 'rank_results': ranks},
                'source_and_raw_proofs': {str(v.AMENDMENT.relative_to(ROOT)): v.sha(v.AMENDMENT)}}
            final = binding('CPUFIXFINAL', 8043, True)
            final['acting']['artifact_root'] = str(root / 'actor')
            save(root / 'actor/manifest.json', {'current_head_capture': config})
            identity = {'policy_version': 'native-p1', 'adapter_tensor_sha256': 'a' * 64, 'updates_completed': 1,
                'consumed_prepared_sha256': prepared_digests[:1]}
            def evaluate(value, exported=identity):
                spec = save(root / 'completion_CPU_fixture.json', value)
                with patch.object(original, 'verify_preparation'), patch.object(original, 'validate_rollouts'), \
                        patch.object(v.exports, 'verify_actual_export', return_value=exported):
                    return v.completion_gate(spec, final)
            self.assertEqual(evaluate(receipt)['verified_optimizer_updates'], 1)
            for edit in ('seed', 'zero_variance_export', 'invented_step', 'missing_rank', 'policy_drift'):
                bad = copy.deepcopy(receipt)
                if edit == 'seed':
                    path = Path(bad['groups'][1]['collection_result']['path'])
                    result = v.load(path); result['episodes'][0]['seed'] += 1
                    bad['groups'][1]['collection_result'] = save(root / 'wrong_seed.json', result)
                elif edit == 'zero_variance_export': bad['groups'][1]['post_iteration_export'] = export
                elif edit == 'invented_step': bad['verified_optimizer_updates'] = 6
                elif edit == 'missing_rank': bad['final_resume']['rank_results'] = ranks[:5]
                elif edit == 'policy_drift': bad['groups'][1]['optimizer_update_occurred'] = True
                with self.subTest(edit=edit), self.assertRaises(ValueError): evaluate(bad)
            wrong_consumption = {**identity, 'consumed_prepared_sha256': prepared_digests[1:2]}
            with self.assertRaises(ValueError): evaluate(receipt, wrong_consumption)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
