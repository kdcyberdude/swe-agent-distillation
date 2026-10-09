"""Verify the prospectively declared actual10152 native-policy memory screen."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'e2b-graph-cycle-resume-fullmodel-memory-resume-20261008-'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_graph_actual10152_fullmodel_memory_resume_20261008_gpu0_v2'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def assess():
    began = time.monotonic()
    plan_path, manifest_path, review_path = [HERE / (STEM + name) for name in
        ('admitted-plan-v2.json', 'manifest-v2.json', 'root-source-admission-v1.json')]
    plan, manifest, review = map(read, (plan_path, manifest_path, review_path))
    launch, receipt = read(JOB / 'launch.json'), read(JOB / 'receipt.json')
    result_path = JOB / 'worker/fullmodel-memory-screen.json'
    result = read(result_path)
    assert review['postjob_readout_contract']['all100_local_VJPs_and512_selectedscores_finite']
    assert read(JOB / 'job.json') == manifest and sha(JOB / 'job.json') == launch['job_sha256']
    assert read(JOB / 'worker/executed-plan.json') == plan
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
    assert receipt['label'] == manifest['label'] == JOB.name and receipt['wall_seconds'] <= 120
    assert launch['gpus'] == receipt['gpus'] == manifest['gpus'] == [0]
    assert launch['uuids'] == [plan['UUID']] and len(launch['cores']) == 1
    assert launch['source_sha256'] == manifest['source_sha256']
    for path, digest in manifest['source_sha256'].items():
        assert sha(path) == sha(JOB / 'sources' / digest) == digest, path
    for path, entry in plan['runtime_source_sha256'].items():
        assert sha(path) == sha(entry['local_source_copy']) == entry['sha256']
    assert result['schema'] == 'e2b_graph_fullmodel_retained10152_memory_screen_v1'
    assert result['status'] == 'ACTUAL_10152_NATIVE_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'
    assert result['plan_sha256'] == sha(plan_path) and result['worker_sha256'] == sha(plan['worker'])
    assert result['record'] == plan['record'] and result['initial_adapter'] == plan['initial_adapter']
    assert result['physical_GPU'] == 0 and result['UUID'] == plan['UUID'] and result['capability'] == [12, 0]
    assert result['CPU_affinity'] == launch['cores'] and result['torch_threads'] == 1
    assert len(result['inherited_leases']) >= 2 and result['worker_seconds'] <= 110
    assert result['peak_RSS_bytes'] <= 16 * 2**30
    assert [result[k] for k in ('full_tokens', 'actual_prompt_tokens', 'actual_action_tokens')] == [10152, 9640, 512]
    assert result['actual_input_and_mask_unchanged'] and result['model_nonreentrant_checkpoint']
    assert result['head_checkpoint_action_chunk_size'] == 128 and result['trainable_count'] == 100
    assert result['all100_trainable_VJPs_finite'] and result['incoming_synthetic_unit_VJP_not_advantage']
    assert result['future_moments_shape_reservation_bytes'] == 2 * result['trainable_bytes']
    assert result['original_8192_learner_admission_unchanged']
    for prefix in ('model_load', 'loaded_adapter_and_reservation', 'forward', 'forward_VJP', 'whole_worker'):
        assert 0 < result[prefix + '_peak_allocated_bytes'] <= result[prefix + '_peak_reserved_bytes'] <= 30000 * 2**20
    used = [result[k] for k in ('loaded_GPU0_used_MiB', 'forward_GPU0_used_MiB', 'final_GPU0_used_MiB')]
    assert max(used) - result['baseline_GPU0_used_MiB'] <= 30000
    ledger = result['attention_operation_ledger']
    assert Counter(row['layer_idx'] for row in ledger) == Counter({i: 2 for i in range(35)})
    for row in ledger:
        dim = 512 if row['sliding_window'] is None else 256
        assert row['head_dim'] == dim and row['GQA_groups'] == 8 and row['scale'] == 1 and row['dropout'] == 0
        assert row['Q_shape'] == [1, 8, 10152, dim] and row['K_shape'] == row['V_shape'] == [1, 1, 10152, dim]
        assert row['mask_shape'] == [1, 1, 10152, 10152] and row['mask_dtype'] == 'torch.bfloat16'
        assert row['sliding_window'] in (None, 512)
    unqualified = ('optimizer_created', 'real_reward_or_sampling_or_objective_changed',
        'actual_K6_loss_or_optimizer_peak_equivalence', '12288_or32768_qualification',
        'whole_model_numerical_accuracy_qualified', 'genuine_GRPO_update',
        'quality_or_controlled_performance_qualified', 'automatic_promotion')
    assert all(result[k] is False for k in unqualified)
    return dict(schema='root_actual10152_fullmodel_memory_readout_v1', status='ACTUAL_10152_FULLMODEL_UNIT_VJP_MEMORY_SCREEN_VERIFIED',
        root_prospective_contract={'path': str(review_path), 'sha256': sha(review_path)},
        receipt={'path': str(JOB / 'receipt.json'), 'sha256': sha(JOB / 'receipt.json')},
        worker_result={'path': str(result_path), 'sha256': sha(result_path)}, result=result,
        source_archive_verified=True, minimum_observed_added_cap_headroom_MiB=30000 - max(used) + result['baseline_GPU0_used_MiB'],
        real_loss_optimizer_peak_equivalence=False, learner_ceiling_admitted=False,
        numerical_accuracy_qualified=False, genuine_GRPO_update=False, quality_qualified=False,
        hardware_limit_proven=False, automatic_promotion=False,
        CPU_readout_seconds=time.monotonic() - began, GPU_calls=0, framework_imports=0)


if __name__ == '__main__':
    result = assess()
    with (HERE / (STEM + 'root-readout-result-v1.json')).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(result['status'])
