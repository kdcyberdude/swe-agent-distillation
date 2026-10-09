"""CPU-only integrity and qualification readout of the completed FP8 screen."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREFIX = 'low-precision-fp8-fp4-resume-20261009-'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/low_precision_actual_wide_fp8_screen_resume_20261009_gpu1_v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def proof(path):
    return dict(path=str(path), sha256=sha(path))


def readout():
    began = time.monotonic()
    job, launch, receipt, result = [json.loads((JOB / p).read_text())
                                   for p in ('job.json', 'launch.json', 'receipt.json', 'worker/screen-result.json')]
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
    assert result['status'] == 'PROVISIONAL_OPERATION_SCREEN_COMPLETE'
    assert sha(JOB / 'job.json') == launch['job_sha256']
    assert job['source_sha256'] == launch['source_sha256']
    for name, digest in job['source_sha256'].items():
        path = Path(name)
        assert path.stat().st_size <= 8 * 2**20
        assert sha(path) == digest and sha(JOB / 'sources' / digest) == digest
    plan_path = HERE / (PREFIX + 'fp8-screen-admitted-plan-v1.json')
    plan = json.loads(plan_path.read_text())
    assert sha(plan_path) == result['plan_sha256']
    worker = Path(receipt['command'][1])
    assert sha(worker) == result['worker_sha256'] == plan['source_sha256'][str(worker)]
    committed = subprocess.check_output(['git', 'show', 'ddb07f53451:' + str(worker.relative_to(ROOT))], cwd=ROOT)
    assert hashlib.sha256(committed).hexdigest() == result['worker_sha256']
    manifest_path = HERE / (PREFIX + 'fp8-screen-admitted-manifest-v1.json')
    assert sha(manifest_path) == sha(JOB / 'job.json')
    review_path = Path(plan['root_source_admission']['path'])
    assert sha(review_path) == plan['root_source_admission']['sha256']
    review = json.loads(review_path.read_text())
    assert review['source_and_fixture_hashes_verified'] and plan['dispatch_allowed']
    native_path = HERE / (PREFIX + 'native-capture-readout-result-v4.json')
    native = json.loads(native_path.read_text())
    assert plan['fixture'] == native['native_archive']
    # The admitted worker and root review hashed this archive; this readout avoids
    # another 449MB read while root prepares the next training allocation.
    assert Path(plan['fixture']['path']).stat().st_size == native['actual_archive_bytes']
    assert plan['precision_flags'] == dict(allow_tf32=False, allow_bf16_reduced_precision_reduction=False,
                                         allow_fp16_reduced_precision_reduction=False)
    assert all(r['original_policy_pass'] and r['unequal_coordinates'] == 0
               and r['relative_L2'] == 0 for r in result['native_replay'])
    assert result['new_FP64_operations'] == result['new_FP32_reference_GEMMs'] == 0
    assert not any(result[k] for k in ('numerical_qualification', 'pilot_quality_qualification',
                                     'broader_quality_qualification', 'controlled_training_performance',
                                     'automatic_promotion'))
    blocks, native_ms, candidate_ms, ratios = result['paired_blocks'], [], [], []
    assert len(blocks) == 5
    for block in blocks:
        samples = block['ABBA']
        a = statistics.median(samples[i]['wall_ms_per_pair'] for i in (0, 3))
        b = statistics.median(samples[i]['wall_ms_per_pair'] for i in (1, 2))
        assert abs(b / a - block['wall_ratio']) < 1e-12
        native_ms.append(a)
        candidate_ms.append(b)
        ratios.append(b / a)
    ratio = statistics.median(ratios)
    assert abs(ratio - result['median_paired_wall_ratio']) < 1e-12 and ratio > 1
    forward, backward = result['FP8_versus_retained_BF16']
    for row, cutoff in zip((forward, backward), plan['triage_relative_L2_limits']):
        assert row['nonfinite'] == 0 and row['relative_L2'] <= cutoff
        assert sum(row['coordinate_error_over_global_RMS_histogram']['counts']) == row['coordinates']
        assert not row['original_policy_pass']
    output = dict(status='EAGER_FP8_CANDIDATE_REJECTED_SLOWER_AND_ORIGINAL_POLICY_FAILED',
        created_utc=datetime.now(timezone.utc).isoformat(),
        completed_UTC=receipt['finished_utc'],
        completed_IST=datetime.fromisoformat(receipt['finished_utc']).astimezone(timezone(timedelta(hours=5, minutes=30))).isoformat(),
        decision='Keep BF16. Retain this rejected diagnostic; prepare attribution before any fusion claim. No GPU retry.',
        evidence={p: proof(JOB / p) for p in ('job.json', 'launch.json', 'receipt.json', 'worker/screen-result.json')},
        admitted_plan=proof(plan_path), root_review=proof(review_path), committed_worker=dict(**proof(worker), commit='ddb07f53451'),
        native_fixture_provenance=proof(native_path),
        source_and_snapshot_pins_checked=len(job['source_sha256']), actual_archive_rehashed_by_readout=False,
        native_archive_hash_evidence='Admitted root review and worker SHA checks; independent native v4 readout retained',
        native_replay=dict(forward_exact=True, input_VJP_exact=True, coordinates=forward['coordinates'] + backward['coordinates']),
        measurement=dict(scope='Actual layer15 frozen down projection forward plus input VJP, with same represented BF16 X/W/gY',
            physical_GPU=1, capability=plan['capability'], CPU_affinity=launch['cores'],
            blocks=5, pairs_per_arm_per_block=10, inferred_pairs_including_native_and_FP8_diagnostics_and_warmup=208,
            native_wall_ms=statistics.median(native_ms), candidate_wall_ms=statistics.median(candidate_ms),
            median_paired_wall_ratio=ratio, time_increase_percent=100 * (ratio - 1),
            operation_pair_rate_decrease_percent=100 * (1 - 1 / ratio), paired_block_wall_ratios=ratios,
            allocation_inclusive=True, dynamic_quantization_included=True,
            frozen_weight_prep_wall_ms=result['frozen_weight_preparation']['wall_ms'],
            frozen_weight_cache_bytes=result['frozen_weight_preparation']['cached_bytes'],
            frozen_weight_prep_cold_init_or_compilation_breakdown='unknown',
            component_quantization_and_GEMM_times='unknown; not instrumented',
            actual_GPU_kernel_or_bandwidth_attribution='unknown; no profiler trace retained',
            peak_allocated_bytes=result['peak_allocated_bytes'], peak_reserved_bytes=result['peak_reserved_bytes']),
        arithmetic_discrepancy=dict(reference='Retained native BF16, not a higher-precision reference',
            forward_relative_L2=forward['relative_L2'], input_VJP_relative_L2=backward['relative_L2'],
            forward_coordinate_violations=forward['original_coordinate_policy_violations'],
            input_VJP_coordinate_violations=backward['original_coordinate_policy_violations'],
            forward_row_violations=forward['original_row_policy_violations'],
            input_VJP_row_violations=backward['original_row_policy_violations'],
            forward_row_percentiles=forward['row_RMSE_over_reference_row_RMS_percentiles'],
            input_VJP_row_percentiles=backward['row_RMSE_over_reference_row_RMS_percentiles'],
            largest_forward_rows=forward['largest_row_errors'], largest_input_VJP_rows=backward['largest_row_errors'],
            input_VJP_zero_median_is_not_accuracy_evidence=True,
            quantization=result['dynamic_quantization'], frozen_weight=result['frozen_weight_preparation']['statistics'],
            original_coordinate_policy='1.5 BF16 ULP plus1e-6 reference RMS',
            original_each_row_RMSE_over_reference_row_RMS_limit=.0045,
            original_policy_unchanged=True, resource_triage_only_passed=True),
        qualification=dict(numerical=False, pilot_training_quality=False, broader_quality=False,
                           training_loop_speed='unknown', whole_job_time='unknown',
                           time_and_energy_to_equivalent_quality='unknown', board_energy_J=None,
                           useful_training_MFU=None, hardware_limit_proven=False),
        resource=dict(queue_wall_seconds=receipt['wall_seconds'], worker_seconds=result['worker_seconds'],
                      bounded_queue_completion=True, GPU_lease_evidence='Root review, queue launch and retained inherited READ/WRITE descriptors',
                      current_GPU_availability='unknown; do not infer availability from this completed receipt'),
        CPU_readout=dict(framework_imports=0, GPU_calls=0, dispatch=False,
                         CPU_affinity=list(os.sched_getaffinity(0)), AS_limit_bytes=2**30,
                         wall_seconds=time.monotonic() - began,
                         process_memory=[s for s in Path('/proc/self/status').read_text().splitlines()
                                         if s.startswith(('VmPeak:', 'VmRSS:'))]))
    return output


if __name__ == '__main__':
    result = readout()
    path = HERE / (PREFIX + 'fp8-screen-readout-result-v1.json')
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(readout=proof(path), status=result['status'], measurement=result['measurement'],
                         qualification=result['qualification'], CPU_readout=result['CPU_readout'])))
