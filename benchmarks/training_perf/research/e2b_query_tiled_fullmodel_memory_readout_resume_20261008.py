"""CPU-only verify the closed actual13187 query-tiled unit-VJP memory screen."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_query_tiled_actual13187_fullmodel_memory_resume_20261008_gpu0_v2'


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def assess():
    began = time.monotonic()
    plan_path, manifest_path, review_path, prep_path = [HERE / (STEM + name) for name in
        ('admitted-plan-v2.json', 'manifest-v2.json', 'root-source-admission-v1.json', 'preparation-v1.json')]
    plan, manifest, review, prep = map(read, (plan_path, manifest_path, review_path, prep_path))
    launch, receipt = read(JOB / 'launch.json'), read(JOB / 'receipt.json')
    result_path = JOB / 'worker/fullmodel-memory-screen.json'
    result = read(result_path)
    require(plan['default_off'] is False and plan['dispatch_allowed'] is True
        and prep['default_off'] is True and prep['dispatch_allowed'] is False
        and set(plan) - set(prep) == {'root_source_admission'}, 'Original explicit root admission')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Protected preparation field: ' + key)
    require(plan['root_source_admission'] == {'path': str(review_path), 'sha256': sha(review_path)}
        and review['GPU_preparation'] == {'path': str(prep_path), 'sha256': sha(prep_path)}
        and review['resources']['worker_policy'] == plan['policy'], 'Prospective root source/resource binding')
    require(read(JOB / 'job.json') == manifest and sha(JOB / 'job.json') == launch['job_sha256']
        and read(JOB / 'worker/executed-plan.json') == plan, 'Actual executed manifest/plan')
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), plan['worker'], '--run', '--plan',
               str(plan_path), '--output', '{output}']
    require(manifest['command'] == command
        and launch['command'] == receipt['command'] == [x.replace('{output}', str(JOB / 'worker')) for x in command],
        'Original executed CLI')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 120
        and receipt['label'] == manifest['label'] == JOB.name, 'Closed clean bounded lifetime')
    require(launch['gpus'] == receipt['gpus'] == manifest['gpus'] == [0]
        and launch['uuids'] == [plan['UUID']] and len(launch['cores']) == 1
        and manifest['kind'] == 'diagnostic' and manifest['cpu_threads'] == manifest['worker_threads'] == 1
        and manifest['max_ram_gib'] == 16 and manifest['timeout_seconds'] == 120
        and manifest['max_gpu_memory_mib'] == {'0': 30000}, 'Fixed isolated resource contract')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == plan['UUID']
        and all(launch['environment'][key] == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
        'Actual one-GPU/one-math-thread environment')
    require(manifest['source_sha256'] == launch['source_sha256']
        == {**plan['source_sha256'], str(plan_path): sha(plan_path)}, 'Actual complete declared source closure')
    for path, digest in manifest['source_sha256'].items():
        require(sha(path) == sha(JOB / 'sources' / digest) == digest, 'Executed source/archive: ' + path)
    for path, entry in plan['runtime_source_sha256'].items():
        require(sha(path) == sha(entry['local_source_copy']) == entry['sha256'], 'Installed native model source: ' + path)
    checkpoint = plan['checkpoint_identity']
    path = Path(checkpoint['path'])
    stat = path.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == checkpoint['stat'], 'Unchanged frozen checkpoint stat')
    with path.open('rb') as stream:
        require(hashlib.sha256(stream.read(int.from_bytes(stream.read(8), 'little'))).hexdigest()
            == checkpoint['header_sha256'], 'Unchanged frozen checkpoint topology/header')
    record = read(plan['record']['path'])
    segment = record['segments'][7]
    require(record['seed'] == 731735 and len(segment['input_ids']) == 13187
        and segment['action_mask'] == [False] * 12755 + [True] * 432
        and record['request_token_counts'][7] == {'input_tokens': 12755, 'output_tokens': 432},
        'Retained original complete IDs and prompt/action mask geometry')
    earned = read(plan['earned_record_readout']['path'])
    require(earned['completed_indices'] == list(range(6)) and earned['pending_indices'] == []
        and earned['actual_real_rewards'] == [0] * 6 and earned['records'][4]['record'] == plan['record'],
        'Actual longest earned record authority')
    require(result['schema'] == 'e2b_query_tiled_fullmodel_retained13187_memory_screen_v1'
        and result['status'] == 'ACTUAL_13187_QUERY_TILED_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'
        and result['plan_sha256'] == sha(plan_path) and result['worker_sha256'] == sha(plan['worker'])
        == plan['worker_sha256'], 'Runtime identity/schema/source')
    require(result['record'] == plan['record'] and result['initial_adapter'] == plan['initial_adapter']
        and result['physical_GPU'] == 0 and result['UUID'] == plan['UUID'] and result['capability'] == [12, 0]
        and result['CPU_affinity'] == launch['cores'] and result['torch_threads'] == 1
        and len(result['inherited_leases']) == len(set(result['inherited_leases'])) == 2
        and 0 < result['worker_seconds'] <= 110 and result['peak_RSS_bytes'] <= 16 * 2**30,
        'Actual target/record/lease/CPU/cost witness')
    require([result[k] for k in ('full_tokens', 'actual_prompt_tokens', 'actual_action_tokens')] == [13187, 12755, 432]
        and result['actual_input_and_mask_unchanged'] and result['model_nonreentrant_checkpoint']
        and result['head_checkpoint_action_chunk_size'] == 128 and result['nested_query_checkpoint_size'] == 512
        and result['query_tile'] == 512 and result['attention_kernel_sha256'] == plan['kernel_sha256'],
        'Original full score geometry and exact query-tiled candidate')
    require(result['trainable_count'] == 100 and result['all100_trainable_VJPs_finite']
        and result['incoming_synthetic_unit_VJP_not_advantage']
        and result['future_moments_shape_reservation_bytes'] == 2 * result['trainable_bytes'] == 21430272,
        'Executed all100 finite local VJPs and explicit reservation geometry')
    require(result['native_attention_method_restored_in_finally'] is True
        and result['original_precision_flags_restored'] is True
        and result['original_8192_learner_admission_unchanged'] is True,
        'Methods/flags restored after finally; original learner guard preserved')
    for prefix in ('model_load', 'loaded_adapter_and_reservation', 'forward', 'forward_VJP', 'whole_worker'):
        require(0 < result[prefix + '_peak_allocated_bytes'] <= result[prefix + '_peak_reserved_bytes'] <= 30000 * 2**20,
            'Actual memory bound: ' + prefix)
    used = [result[k] for k in ('loaded_GPU0_used_MiB', 'forward_GPU0_used_MiB', 'final_GPU0_used_MiB')]
    require(max(used) - result['baseline_GPU0_used_MiB'] <= 30000, 'Observed added board memory cap')
    ledger = result['attention_operation_ledger']
    require([row['layer_idx'] for row in ledger] == list(range(35)) + list(reversed(range(35)))
        and Counter(row['layer_idx'] for row in ledger) == Counter({i: 2 for i in range(35)}),
        'All70 original forward/checkpoint-replay layer ledger rows')
    for row in ledger:
        dim = 512 if row['sliding_window'] is None else 256
        require(row['head_dim'] == dim and row['GQA_groups'] == 8 and row['scale'] == 1 and row['dropout'] == 0
            and row['Q_shape'] == [1, 8, 13187, dim] and row['K_shape'] == row['V_shape'] == [1, 1, 13187, dim]
            and row['mask_shape'] == [1, 1, 13187, 13187] and row['mask_dtype'] == 'torch.bfloat16'
            and row['sliding_window'] in (None, 512) and row['query_tile'] == 512 and row['planned_query_tiles'] == 26
            and row['F32_shared_casts_outside_tiles'] is True and row['probability_exported'] is False
            and row['nested_nonreentrant_tile_checkpoint'] is True, 'Full attention geometry/objective/checkpoint ledger')
    unqualified = ('probabilities_exported', 'optimizer_created', 'real_reward_or_sampling_or_objective_changed',
        'actual_K6_loss_or_optimizer_peak_equivalence', '12288_or32768_qualification',
        'whole_model_numerical_accuracy_qualified', 'genuine_GRPO_update', 'quality_or_controlled_performance_qualified', 'automatic_promotion')
    require(all(result[k] is False for k in unqualified), 'Memory diagnostic must retain unqualified scope')
    return {'schema': 'root_actual13187_query_tiled_fullmodel_memory_readout_v1',
        'status': 'ACTUAL_13187_QUERY_TILED_FULLMODEL_UNIT_VJP_MEMORY_SCREEN_VERIFIED',
        'reader': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'root_prospective_contract': {'path': str(review_path), 'sha256': sha(review_path)},
        'receipt': {'path': str(JOB / 'receipt.json'), 'sha256': sha(JOB / 'receipt.json')},
        'worker_result': {'path': str(result_path), 'sha256': sha(result_path)}, 'result': result,
        'source_archive_verified': True, 'declared_archived_source_pins': len(manifest['source_sha256']),
        'minimum_added_cap_headroom_among_three_observed_board_samples_MiB': 30000 - max(used) + result['baseline_GPU0_used_MiB'],
        'mask_and_finite_checks_scope': 'Original complete record IDs/action-mask verified on CPU; tensor mask semantics and100finite VJPs are enforced by the source-bound executed worker. No raw gradient or full mask payload is retained for a separate arithmetic check.',
        'checkpoint_scope': 'Unchanged dev/inode/size/mtime and topology/header; no new full10.246GB checkpoint hash.',
        'real_loss_optimizer_peak_equivalence': False, 'learner_ceiling_admitted': False,
        'numerical_accuracy_qualified': False, 'genuine_GRPO_update': False, 'quality_qualified': False,
        'hardware_limit_proven': False, 'automatic_promotion': False, 'CPU_readout_seconds': time.monotonic() - began,
        'GPU_calls': 0, 'framework_imports': 0}


if __name__ == '__main__':
    require(sorted(os.sched_getaffinity(0)) == [47] and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Owned CPU47/no visible GPU')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU readout120s')))
    signal.alarm(120)
    result = assess()
    require('torch' not in sys.modules, 'No framework import')
    result['CPU_affinity'] = sorted(os.sched_getaffinity(0))
    result['peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    with (HERE / (STEM + 'root-readout-result-v1.json')).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'CPU_seconds': result['CPU_readout_seconds'], 'peak_RSS_bytes': result['peak_RSS_bytes']}))
