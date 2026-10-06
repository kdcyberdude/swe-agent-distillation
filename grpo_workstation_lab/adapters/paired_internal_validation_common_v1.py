"""Fixed internal validation roles and actual final-campaign admission gates."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_current_policy_geometry_dispatch_v1 as c
import native_current_density_probe_v1 as proof
import single5090_native_policy_export_reader_v3 as exports

PLAN = LAB / 'reports/prespecified_metadata_paired_internal_validation_v1.json'
PLAN_SHA = '6998ada0b715a4b46c001057319bb8501e935616e087743c0532f42cf90f55de'
TRAIN_PLAN = LAB / 'orchestration/prespecified_fastapi14301_updated_K6_task5_24_plan_v1.json'
ADJUDICATION = LAB / 'reports/paired_internal_validation_selected_metadata_adjudication_v1.json'
AMENDMENT = LAB / 'orchestration/paired_internal_validation_budget_amendment_v1.json'
ARMS = ('unchanged_BASE', 'final_verified_six_iteration_checkpoint')
TASKS = ((63, 'fastapi_14360'), (1, 'rich_3471'))
SEEDS = (2026100600, 2026100601)
WAVES = ((0, 2), (1, 3), (4, 6), (5, 7))
MODEL, MODEL_SHA256, require, load, sha, rows = c.MODEL, c.MODEL_SHA256, c.require, c.load, c.sha, c.rows


def checked(spec):
    path = Path(spec['path']).resolve()
    require(path.is_relative_to(LAB) and sha(path) == spec['sha256'], 'Exact saved lab proof required')
    return load(path)


def validation_task(instance):
    ids = load(ROOT / 'benchmarks/task_ids.json')
    require(instance in ids, 'Canonical task index required')
    number = ids.index(instance) + 1
    require((number, instance) in TASKS, 'Only the two prespecified heldout tasks admitted')
    contract = load(LAB / 'configs/evaluation_contract_v2.json')
    require(any(task['task_number'] == number and task['instance_id'] == instance
        and task['strict_calibration'] is True for cluster in contract['partitions']['validation'] for task in cluster['tasks']),
        'Frozen strict validation role required')
    legacy = load(ROOT / 'benchmarks/resum_task_splits.json')
    return number, instance in legacy['excluded_development_ids']


def plan_gate():
    require(sha(PLAN) == PLAN_SHA, 'Frozen metadata selection changed')
    plan, amendment, decision = load(PLAN), load(AMENDMENT), load(ADJUDICATION)
    require([(row['task_number'], row['instance_id']) for row in plan['tasks']] == list(TASKS)
        and plan['seeds'] == list(SEEDS) and plan['arms'] == list(ARMS) and plan['attempt_count'] == 8,
        'Exact original task/seed/arm plan required')
    require(decision['status'] == 'pass_current_TRAIN5_only_internal_scope'
        and decision['prespecified_plan'] == {'path': str(PLAN), 'sha256': PLAN_SHA}
        and decision['outcome_files_read'] is False and decision['patch_test_patch_verifier_fields_used'] is False
        and all(row['eligible_for_current_TRAIN5_only_internal_pair'] is True for row in decision['selected_tasks']),
        'Selected metadata adjudication required')
    for relative, digest in decision['source_sha256'].items(): require(sha(ROOT / relative) == digest, 'Metadata source changed')
    require(amendment['amended_before_any_evaluation_outcome'] is True
        and amendment['prespecified_plan_sha256'] == PLAN_SHA
        and (amendment['episode_timeout_seconds'], amendment['collector_timeout_seconds']) == (2400, 9900)
        and amendment['waves'] == [list(wave) for wave in WAVES], 'Exact pre-outcome equal-budget amendment required')
    for _, instance in TASKS: validation_task(instance)
    return plan


def expected_order():
    return [(number, instance, seed, arm) for number, instance in TASKS for seed in SEEDS
        for arm in (ARMS if seed == SEEDS[0] else ARMS[::-1])]


def manifest_gate(manifest):
    plan_gate()
    require(manifest['kind'] == 'paired_internal_validation_v1' and manifest['partition'] == 'validation'
        and manifest['validation_only'] is True and manifest['optimizer_admission'] is False
        and manifest['retry_count'] == 0 and manifest['parallel_attempts'] == 2
        and manifest['episode_timeout_seconds'] == 2400 and manifest['resource_request']['timeout_seconds'] == 9900,
        'Exact validation-only bounded parent required')
    episodes = manifest['episodes']
    require(len(episodes) == 8 and [row['attempt_index'] for row in episodes] == list(range(8))
        and [(row['task_number'], row['instance_id'], row['seed'], row['arm']) for row in episodes] == expected_order()
        and len({row['output_directory'] for row in episodes}) == 8, 'Exact fresh eight-attempt order required')
    for wave in WAVES:
        require({episodes[index]['arm'] for index in wave} == set(ARMS), 'One inflight attempt per actual actor required')
    for row in episodes:
        argv, binding = row['argv'], manifest['policy_bindings'][row['arm']]
        require(argv[1] == str(LAB / 'adapters/paired_internal_validation_capture_v1.py'), 'Original additive capture path required')
        expected = {'--model': MODEL, '--instance': row['instance_id'], '--seed': str(row['seed']),
            '--base-url': binding['acting']['base_url'], '--output-dir': row['output_directory'], '--harness': 'mini-swe-agent',
            '--context': '32768', '--max-output-tokens': '2048', '--max-steps': '24', '--tool-timeout-seconds': '60',
            '--compaction-threshold': '8192', '--summary-max-tokens': '2048', '--history-mode': 'summary',
            '--temperature': '1', '--top-p': '1', '--served-model-alias': binding['policy']['alias'],
            '--summary-model-alias': MODEL, '--policy-version': binding['policy']['version'],
            '--server-config': str(Path(binding['acting']['artifact_root']) / 'server_config.json')}
        require(all(argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value for flag, value in expected.items())
            and '--capture-training-data' in argv, 'Exact original harness, policy and equal token/call controls required')
        require(('--policy-checkpoint' in argv) == (binding['policy']['version'] != 'base'), 'No fabricated BASE adapter checkpoint')
        if binding['policy']['version'] != 'base':
            require(argv[argv.index('--policy-checkpoint') + 1] == binding['policy']['checkpoint'], 'Exact final adapter argument required')
    return manifest


def paired_bindings(bindings):
    require(set(bindings) == set(ARMS), 'Actual BASE and final policy bindings required')
    base, final = (c.validate_binding(bindings[arm]) for arm in ARMS)
    require(base['policy']['version'] == 'base' and base['policy']['alias'] == MODEL
        and final['policy']['version'] != 'base' and final['policy']['alias'] != MODEL,
        'Unchanged BASE and genuine final updated policies required')
    require(base['schema_version'] == final['schema_version']
        and base.get('native_policy_geometry') == final.get('native_policy_geometry')
        and base['summary'] == final['summary']
        and base['current_checkpoint_full_hash_and_identity'] == final['current_checkpoint_full_hash_and_identity']
        and base['acting']['artifact_root'] != final['acting']['artifact_root']
        and base['acting']['base_url'] != final['acting']['base_url'],
        'Same explicit native geometry, base provenance and frozen compactor; disjoint actor owners required')
    return base, final


def completion_gate(spec, final_binding):
    """Derive 36 original rollouts and real update history; never equate iterations to steps."""
    receipt = checked(spec)
    require(receipt['kind'] == 'actual_prespecified_TRAIN5_six_K6_iterations_complete_v1'
        and receipt['status'] == 'pass' and receipt['current_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and receipt['source_model_sha256'] == MODEL_SHA256 and receipt['training_iterations_completed'] == 6
        and len(receipt['groups']) == 6, 'Actual complete six-iteration ROOT receipt required')
    plan = load(TRAIN_PLAN)
    prescribed = [list(range(2026100480, 2026100486))] + [row['seeds'] for row in plan['remaining_training_iterations']]
    import resum_grpo_training_v1 as original
    consumed, rollout_ids, request_ids, last_export = [], set(), set(), None
    previous = None
    for iteration, (record, seeds) in enumerate(zip(receipt['groups'], prescribed), 1):
        require(record['training_iteration'] == iteration, 'Training iteration order changed')
        preparation = checked(record['preparation'])
        directory = Path(record['preparation']['path']).resolve().parent
        group = checked(preparation['complete_group_binding'])
        prepared = directory / 'prepared_rollouts.json'
        manifest, result = load(directory / 'manifest.json'), checked(record['collection_result'])
        require(sha(directory / 'manifest.json') == group['manifest_sha256']
            and manifest.get('training_iteration', manifest['iteration']) == iteration
            and manifest['task_number'] == 5 and manifest['instance_id'] == 'fastapi_14301'
            and manifest['maximum_calls'] == 24 and manifest['compaction_threshold'] == 8192
            and manifest['combined_context_tokens'] == 32768 and [row['seed'] for row in manifest['episodes']] == seeds,
            'Original #5 manifest and fresh prescribed six seeds required')
        require(result['status'] == 'complete_capture' and result['planned_attempts'] == result['terminal_attempts'] == 6
            and result['retry_count'] == 0 and [row['seed'] for row in group['episodes']] == seeds
            and [row['seed'] for row in result['episodes']] == seeds
            and all(row['status'] == 'complete' for row in result['episodes']), 'All original successful and failed rewards required')
        original.verify_preparation(prepared, Path(record['preparation']['path']), MODEL_SHA256)
        original.validate_rollouts(prepared, group['policy_version'], MODEL_SHA256, 32768)
        if previous is None:
            require(group['policy_version'] == 'base', 'Campaign must start from genuine BASE')
        else:
            require((group['policy_version'], group['checkpoint_id']) == previous, 'Fresh group policy history changed')
        for episode in group['episodes']:
            require(episode['rollout_id'] not in rollout_ids, 'Original rollout ID reused')
            rollout_ids.add(episode['rollout_id'])
            for identity in episode['request_ids']:
                require(identity not in request_ids, 'Original request ID reused')
                request_ids.add(identity)
        varied = len({episode['reward'] for episode in group['episodes']}) > 1
        require(record['optimizer_update_occurred'] is varied, 'Zero-variance iterations cannot invent an update')
        if varied:
            require(record['post_iteration_export'] is not None, 'Actual nonzero update export required')
            config = checked(record['post_iteration_export'])
            identity = exports.verify_actual_export(config)
            consumed.append(sha(prepared))
            require(identity['updates_completed'] == len(consumed) and identity['consumed_prepared_sha256'] == consumed,
                'Sole actual step per fresh nonzero group and exact export history required')
            previous = (identity['policy_version'], identity['adapter_tensor_sha256'])
            last_export = config
        else:
            require(record['post_iteration_export'] is None, 'Zero variance must retain its existing policy without a new export')
            previous = (group['policy_version'], group['checkpoint_id'])
    require(len(rollout_ids) == 36 and last_export is not None
        and receipt['verified_optimizer_updates'] == len(consumed), '36 genuine fresh rollouts and separate update count required')
    actor_manifest = load(Path(final_binding['acting']['artifact_root']) / 'manifest.json')
    require(actor_manifest['current_head_capture'] == last_export
        and (final_binding['policy']['version'], final_binding['policy']['checkpoint']) == previous,
        'Final actor must serve the actual last six-iteration export')
    resume = checked(receipt['final_resume']['manifest'])
    require(resume['update_dir'] == last_export['adapter_directory'] and resume['optimizer_steps'] == 0
        and resume['optimizer_admission'] is False and len(receipt['final_resume']['rank_results']) == 6,
        'Actual zero-step final all-six fresh resume required')
    for rank, link in enumerate(receipt['final_resume']['rank_results']):
        row = checked(link)
        require(row['rank'] == rank and row['status'] == 'restore_only_full_genuine_segment_complete'
            and row['manifest_sha256'] == receipt['final_resume']['manifest']['sha256']
            and row['source_sha256'] == resume['source_sha256'] and row['adapter_sha256'] == previous[1]
            and row['optimizer_steps'] == 0 and row['updates_completed_unchanged'] == len(consumed)
            and row['CPU_CUDA_RNG_exact'] is True and row['exported_vs_restored_scores_exact'] is True
            and set(row['optimizer_state']['optimizer_step_values']) == {float(len(consumed))},
            'Every actual final rank must restore exact AdamW/RNG/adapter/scores without a step')
    require(bool(receipt['source_and_raw_proofs']), 'Final campaign raw source proofs required')
    for relative, digest in {**receipt['source_and_raw_proofs'], **resume['source_sha256']}.items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT) and sha(path) == digest, 'Final campaign raw source proof changed')
    return {'actual_training_iterations': 6, 'actual_original_rollouts': 36,
        'verified_optimizer_updates': len(consumed), 'final_policy': final_binding['policy'],
        'runtime_quality_claim': False, 'optimizer_admission': False}


def strict_saved_qualification(binding, spec):
    case = checked(spec['case'])
    result = c.verify_call(binding, case, spec['http'])
    require(result['verified_policy'] == binding['policy'] and result['current_policy_identity_verified'] is True
        and result['strict_current_native_vs_behavior']['strict_selected_actions_pass'] is True
        and result['strict_current_native_vs_behavior']['thresholds_unchanged'] == {'mean_abs': .02, 'max_abs': .1},
        'Actual unchanged policy and separate strict native mean/max gates required for both arms')
    return result
