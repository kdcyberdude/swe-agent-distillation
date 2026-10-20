"""Derive per-replica useful work from the closed V331 host-capacity MTP4/M32 ledger; preserve its totals."""
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE/'native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'
closed = json.loads((PREP/'closed_audit_v502_cache.json').read_text())
RUN = Path(closed['run'])
RECORD = BASE/'runs_native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'/RUN.name
audit = SimpleNamespace(RUN=RUN, RECORD=RECORD)
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS


if __name__ == '__main__':
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/closed['metrics']['label']
    measurement = json.loads((job/'worker/measurement.json').read_text())
    window = json.loads((RUN/'performance/window.json').read_text())
    manifest = json.loads((RECORD/'hardware_artifact_manifest.json').read_text())
    begin, end = window['start_monotonic'], window['end_monotonic']
    rows = []
    for path in sorted((RUN/'step_work').glob('*.jsonl')):
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert manifest[str(path)]['sha256'] == digest
        lower = upper = prefill = samples = 0
        queries = []
        admitted = []
        with path.open() as stream:
            header = json.loads(next(stream))
            rank = header['rank']
            for line in stream:
                row = json.loads(line)
                left, right = row['start_ns']/1e9, row['end_ns']/1e9
                if left >= end or right <= begin:
                    continue
                assert left <= right and not row['invalid_requests']
                upper += row['useful_matrix_flops']
                if left >= begin and right <= end:
                    lower += row['useful_matrix_flops']
                    prefill += row['uncached_prefill_tokens']
                    samples += row['sampled_tokens']
                    queries.append(row['queries'])
                    total = row['queries'] + row['non_useful_scheduled_queries']
                    assert type(total) is int and row['queries'] <= total <= 32768
                    admitted.append(total)
        assert queries
        values = sorted(queries)
        rows.append(dict(rank=rank, source=str(path), sha256=digest, lower_flops=lower, upper_flops=upper,
            MFU_pct_lower=100*lower/((end-begin)*BF16_FP32_ACCUM_TFLOPS[rank]*1e12),
            MFU_pct_upper=100*upper/((end-begin)*BF16_FP32_ACCUM_TFLOPS[rank]*1e12),
            uncached_prefill_tokens=prefill, sampled_tokens=samples,
            uncached_prefill_tokens_per_second=prefill/(end-begin), sampled_tokens_per_second=samples/(end-begin),
            admitted_token_budget=dict(ceiling=32768, maximum=max(admitted), steps_at_cap=admitted.count(32768)),
            fully_contained_steps=len(queries), useful_queries_per_step=dict(mean=statistics.mean(values),
                median=statistics.median(values), p95=values[min(len(values)-1,int(.95*len(values)))], max=max(values)),
            power=measurement['power_energy']['per_gpu'][str(rank)],
            DRAM=closed['per_gpu_DRAM_GB_s'][str(rank)]))
    assert {r['rank'] for r in rows} == set(range(6)) and len(rows) == 6
    peak = sum(BF16_FP32_ACCUM_TFLOPS)*1e12
    for bound in ('lower', 'upper'):
        aggregate = 100*sum(r[bound+'_flops'] for r in rows)/((end-begin)*peak)
        assert math.isclose(aggregate, measurement['step_work'][bound+'_pct'], rel_tol=1e-12)
    assert sum(r['uncached_prefill_tokens'] for r in rows)/(end-begin) == measurement['step_work']['uncached_prefill_tokens_per_wall_second']
    assert sum(r['sampled_tokens'] for r in rows)/(end-begin) == measurement['step_work']['sampled_tokens_per_wall_second']
    result = dict(passed=True, seconds=end-begin, per_gpu=rows,
        scope='Per-replica useful work over the original120s wall window, with exactly the existing lower/upper boundary policy and hardware denominator. Sum conservation against original measured MFU/prefill/sampled totals passes. Power/DRAM are copied from the same audited window. Dynamic task/prefix histories differ by replica; this is not a causal architecture speed comparison, physical graph utilization, quality or600s qualification.')
    with (PREP/'per_gpu_work_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps([dict(rank=r['rank'], MFU_pct_lower=r['MFU_pct_lower'], prefill=r['uncached_prefill_tokens_per_second'], sampled=r['sampled_tokens_per_second'], queries=r['useful_queries_per_step']) for r in rows], indent=2))
