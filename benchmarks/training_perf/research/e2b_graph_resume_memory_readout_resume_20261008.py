"""Verify the previously declared generated-geometry memory-screen contract."""
from pathlib import Path
import hashlib
import json
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'e2b-graph-cycle-resume-memory-screen-resume-20261008'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_graph_resume_native_memory_screen_resume_20261008_gpu0_v2'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def assess():
    began = time.monotonic()
    plan_path = HERE / (STEM + '-admitted-plan-v2.json')
    manifest_path = HERE / (STEM + '-manifest-v2.json')
    review_path = HERE / (STEM + '-root-source-admission-v1.json')
    plan, manifest, review = map(read, (plan_path, manifest_path, review_path))
    launch, receipt = read(JOB / 'launch.json'), read(JOB / 'receipt.json')
    result = read(JOB / 'worker/memory-screen.json')
    assert '4stagegeometry' in review['prospective_readout_contract']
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
    assert result['schema'] == 'e2b_graph_resume_native_attention_memory_screen_v1'
    assert result['status'] == 'DECLARED_9568_NATIVE_ATTENTION_RESIDENCY_STRESS_COMPLETED'
    assert result['plan_sha256'] == sha(plan_path)
    assert result['worker_sha256'] == sha(HERE / 'e2b_graph_cycle_resume_memory_screen_resume_20261008.py')
    assert result['physical_GPU'] == 0 and result['CUDA_VISIBLE_DEVICES'] == plan['UUID']
    assert result['capability'] == [12, 0] and result['CPU_affinity'] == launch['cores']
    assert result['torch_threads'] == 1 and len(result['inherited_leases']) >= 2
    assert result['synthetic_residency_bytes'] == 12 * 2**30
    assert result['worker_seconds'] <= 110 and result['peak_RSS_bytes'] <= 16 * 2**30
    stages = result['stages']
    expected = [(dim, window, layer, mode) for dim, window, layer in plan['policy']['cases']
                for mode in plan['policy']['modes']]
    assert len(stages) == len(expected) == 4
    for stage, geometry in zip(stages, expected):
        assert tuple(stage[k] for k in ('head_dim', 'window', 'layer_idx', 'mode')) == geometry
        assert stage['tokens'] == 9568 and stage['generated_operands'] is True
        assert stage['all_outputs_and_leaf_gradients_finite'] is True
        assert stage['complete_peak_allocated_bytes'] >= stage['forward_peak_allocated_bytes'] >= 12 * 2**30
        assert stage['complete_peak_reserved_bytes'] >= stage['complete_peak_allocated_bytes']
        assert stage['complete_peak_reserved_bytes'] <= 30000 * 2**20
        assert stage['actual_GPU0_used_MiB_after'] - result['baseline_GPU0_used_MiB'] <= 30000
        assert read(JOB / 'worker' / f"{geometry[0]}-{geometry[3]}.json") == stage
    unqualified = ('retained_actual_QKV_or_incoming_used', 'whole_model_peak_memory_qualified',
                   '12288_ceiling_admitted', 'numerical_accuracy_qualified', 'real_GRPO_update',
                   'quality_or_performance_qualified', 'automatic_promotion')
    assert all(result[key] is False for key in unqualified)
    return dict(schema='root_native_attention_memory_readout_v1', status='GENERATED_9568_RESIDENCY_SCREEN_VERIFIED',
                root_prospective_contract={'path': str(review_path), 'sha256': sha(review_path)},
                receipt={'path': str(JOB / 'receipt.json'), 'sha256': sha(JOB / 'receipt.json'), **receipt},
                worker_result={'path': str(JOB / 'worker/memory-screen.json'), 'sha256': sha(JOB / 'worker/memory-screen.json')},
                stages=stages, maximum_reserved_bytes=max(s['complete_peak_reserved_bytes'] for s in stages),
                minimum_added_cap_headroom_MiB=min(30000 - s['actual_GPU0_used_MiB_after'] + result['baseline_GPU0_used_MiB'] for s in stages),
                screen_seconds=result['worker_seconds'], screen_peak_RSS_bytes=result['peak_RSS_bytes'],
                source_archive_verified=True, generated_operands_only=True,
                whole_model_peak_memory_qualified=False, learner_ceiling_admitted=False,
                numerical_accuracy_qualified=False, real_GRPO_update=False, quality_qualified=False,
                hardware_limit_proven=False, automatic_promotion=False,
                next_decision='Admit a separately bounded actual9568 whole-learner screen, or finish pending collector-only attempts first. No12288 extrapolation.',
                CPU_readout_seconds=time.monotonic() - began, GPU_calls=0, framework_imports=0)


if __name__ == '__main__':
    result = assess()
    output = HERE / (STEM + '-root-readout-result-v1.json')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(result['status'])
