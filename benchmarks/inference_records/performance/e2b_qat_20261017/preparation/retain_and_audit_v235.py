"""Align useful work to the actual short CUDA interval and quantify graph scope."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE/'native_uni_nsys_v205'
closed = json.loads((PREP/'closed_audit.json').read_text())
RUN = Path(closed['run'])
RECORD = BASE/'runs_native_uni_nsys_v205'/RUN.name
audit = SimpleNamespace(RUN=RUN, RECORD=RECORD)
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS


def read(path):
    return json.loads(path.read_text())


if __name__ == '__main__':
    gaps = read(PREP/'nsys_gap_readout_corrected_v214.json')
    window = read(RUN/'performance/window.json')
    manifest = read(RECORD/'hardware_artifact_manifest.json')
    original = read(PREP/'per_gpu_work_v215.json')
    details, clocks = gaps['capture_details'][0], gaps['capture_clocks'][0]
    begin, end = details['startTime'], details['stopTime']
    assert begin == clocks['systemClockNs'] and end-begin == gaps['capture_interval_ns'][1]
    anchor = window['start_clocks']
    clock_error = abs((begin-anchor['monotonic_ns'])-(clocks['utcEpochNs']-anchor['realtime_ns']))
    assert clock_error < 5_000_000
    assert window['start_monotonic']*1e9 <= begin < end <= window['end_monotonic']*1e9
    seconds = (end-begin)/1e9
    whole_begin, whole_end = window['start_monotonic']*1e9, window['end_monotonic']*1e9
    rows = []
    for path in sorted((RUN/'step_work').glob('*.jsonl')):
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert manifest[str(path)]['sha256'] == digest
        lower = upper = full_lower = full_upper = 0
        classes = {name: dict(steps=0, queries=0, flops=0) for name in
            ('no_uncached_prefill', 'uncached_prefill_le256', 'uncached_prefill_gt256')}
        with path.open() as stream:
            header = json.loads(next(stream))
            rank = header['rank']
            for line in stream:
                value = json.loads(line)
                left, right = value['start_ns'], value['end_ns']
                if left >= whole_end or right <= whole_begin:
                    continue
                flops = value['useful_matrix_flops']
                assert left <= right and not value['invalid_requests']
                if left < whole_end and right > whole_begin:
                    full_upper += flops
                    if left >= whole_begin and right <= whole_end:
                        full_lower += flops
                if left >= end or right <= begin:
                    continue
                upper += flops
                if left >= begin and right <= end:
                    lower += flops
                    name = ('no_uncached_prefill' if not value['uncached_prefill_tokens'] else
                        'uncached_prefill_le256' if value['queries'] <= 256 else 'uncached_prefill_gt256')
                    row = classes[name]
                    row['steps'] += 1
                    row['queries'] += value['queries']
                    row['flops'] += flops
        prior = next(r for r in original['per_gpu'] if r['rank'] == rank)
        assert (full_lower, full_upper) == (prior['lower_flops'], prior['upper_flops'])
        assert sum(r['flops'] for r in classes.values()) == lower
        gap = next(r for r in gaps['per_gpu'] if r['device'] == rank)
        late = gap['submission_late_us']/1e6
        assert 0 <= late < seconds
        peak = BF16_FP32_ACCUM_TFLOPS[rank]*1e12
        rows.append(dict(rank=rank, source_sha256=digest, lower_flops=lower, upper_flops=upper,
            MFU_pct_lower=100*lower/(seconds*peak), MFU_pct_upper=100*upper/(seconds*peak),
            fully_contained_work_classes=classes, internal_pre_API_gap_seconds=late,
            hypothetical_no_pre_API_MFU_pct_lower=100*lower/((seconds-late)*peak),
            hypothetical_no_pre_API_MFU_pct_upper=100*upper/((seconds-late)*peak)))
    assert {r['rank'] for r in rows} == set(range(6)) and len(rows) == 6
    peak = sum(BF16_FP32_ACCUM_TFLOPS)*1e12
    aggregate = {bound: 100*sum(r[bound+'_flops'] for r in rows)/(seconds*peak) for bound in ('lower', 'upper')}
    hypothetical = {bound: sum(r['hypothetical_no_pre_API_MFU_pct_'+bound]*BF16_FP32_ACCUM_TFLOPS[r['rank']]
        for r in rows)/sum(BF16_FP32_ACCUM_TFLOPS) for bound in ('lower', 'upper')}
    result = dict(passed=True, seconds=seconds, clock_anchor_error_ns=clock_error,
        actual_capture_monotonic_ns=[begin, end], aggregate_MFU_pct=aggregate,
        hypothetical_no_pre_API_aggregate_MFU_pct=hypothetical, per_gpu=rows,
        scope='Same short five-second capture only. Native Nsight monotonic/UTC anchor agrees with the '
            'independent campaign clock pair within the predeclared5ms limit. Useful work uses the existing '
            'fully-contained lower/intersecting upper policy; all120s totals exactly conserve V215. '
            'The hypothetical calculation compresses each rank by its internal pre-API gaps while holding '
            'work, kernels and task distribution fixed. It is a conditional scenario, not an achievable '
            'speedup, hard performance bound or600s qualification. Work classes use ledger prefill counts '
            'and query size only; they are not observed graph-mode or execution-duration categories.')
    with (PREP/'same_capture_work_v235.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(seconds=seconds, clock_anchor_error_ns=clock_error,
        MFU=aggregate, hypothetical_no_pre_API_MFU=hypothetical), indent=2))
