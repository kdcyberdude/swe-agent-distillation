"""Locate credited-work changes without promoting an invalid cohort."""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    prep = BASE/'preparation/native_prefill32768_v527'
    rejected = read(prep/'closed_rejection_v532.json')
    assert rejected['qualification_rejected'] and rejected['qualified_MFU_pct'] is None
    run = Path(rejected['run'])
    window = read(run/'performance/window.json')
    begin, end = window['start_monotonic'], window['end_monotonic']
    record = BASE/'runs_native_prefill32768_v527'/run.name
    hardware = read(record/'hardware_artifact_manifest.json')
    baseline_path = BASE/'preparation/prefill16384_v502_cache/per_gpu_work_P16384_v502_cache.json'
    baseline = {r['rank']:r for r in read(baseline_path)['per_gpu']}
    candidate = []
    for path in sorted((run/'step_work').glob('*.jsonl')):
        assert sha(path) == hardware[str(path)]['sha256']
        lower = upper = prefill = sampled = invalid = steps = 0
        with path.open() as stream:
            rank = json.loads(next(stream))['rank']
            for line in stream:
                row = json.loads(line); left, right = row['start_ns']/1e9, row['end_ns']/1e9
                assert left <= right
                if left >= end or right <= begin: continue
                invalid += len(row['invalid_requests'])
                upper += row['useful_matrix_flops']
                if left >= begin and right <= end:
                    lower += row['useful_matrix_flops']
                    prefill += row['uncached_prefill_tokens']; sampled += row['sampled_tokens']; steps += 1
        denominator = (end-begin)*BF16_FP32_ACCUM_TFLOPS[rank]*1e12
        candidate.append(dict(rank=rank, source=str(path), source_sha256=hardware[str(path)]['sha256'],
            invalid_observations=invalid, fully_contained_steps=steps, lower_flops=lower, upper_flops=upper,
            original_partial_MFU_estimate_lower_pct=100*lower/denominator,
            original_partial_MFU_estimate_upper_pct=100*upper/denominator,
            original_partial_prefill_tokens=prefill, original_partial_sampled_tokens=sampled,
            native_P16384_MFU_lower_pct=baseline[rank]['MFU_pct_lower'],
            native_P16384_prefill_tokens=baseline[rank]['uncached_prefill_tokens'],
            native_P16384_sampled_tokens=baseline[rank]['sampled_tokens']))
    assert len(candidate) == 6 and {r['rank'] for r in candidate} == set(range(6))
    measurement = read(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/
        'adk-e2b-qat-native-P32768-20261019-v527/worker/measurement.json')['step_work']
    denominator = (end-begin)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12
    for bound in ['lower','upper']:
        assert math.isclose(100*sum(r[bound+'_flops'] for r in candidate)/denominator,
            measurement[bound+'_pct'], rel_tol=1e-12)
    assert sum(r['original_partial_prefill_tokens'] for r in candidate)/(end-begin) == measurement['uncached_prefill_tokens_per_wall_second']
    assert sum(r['original_partial_sampled_tokens'] for r in candidate)/(end-begin) == measurement['sampled_tokens_per_wall_second']
    assert sum(r['invalid_observations'] for r in candidate) == measurement['invalid_requests'] == 149
    result = dict(qualified_MFU_pct=None, original_validity_failure_preserved=True,
        original_aggregate_conservation=True, per_gpu=candidate,
        input_sha256={str(p):sha(p) for p in [Path(__file__),prep/'closed_rejection_v532.json',
            baseline_path,ROOT/'benchmarks/training_perf/inference_adk_readout_10m.py']},
        scope='Diagnostic reproduction of original partial credited-work counters, including invalid '
        'observations in the same overlapping-row policy. Invalid/recomputed work is not added. '
        'The whole P32768 cohort remains rejected, including rows without local invalid observations. '
        'Different trajectories do not establish a causal architecture or equivalent-work speedup. '
        'Original positive audit/conservation gates remain unchanged; this is not a new qualified bound.')
    with (prep/'work_balance_diagnostic_v545.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps([dict(rank=r['rank'],invalid_observations=r['invalid_observations'],
        baseline_pct=r['native_P16384_MFU_lower_pct'],
        rejected_partial_pct=r['original_partial_MFU_estimate_lower_pct']) for r in candidate]))
