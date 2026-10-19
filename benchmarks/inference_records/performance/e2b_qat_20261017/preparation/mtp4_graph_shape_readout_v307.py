"""Inspect closed MTP4 scheduled shapes without claiming actual CUDA-graph dispatch."""
import ast
import collections
import hashlib
import json
from pathlib import Path
import re
import resource
import statistics

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREP = HERE/'mtp4_mem95_uni_w480_m120_v291'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    closed_path = PREP/'closed_audit.json'
    closed = json.loads(closed_path.read_text())
    assert not closed['valid_short_screen'] and closed['metrics']['context_failures']==1
    queue = HERE.parents[4]/'benchmarks/results/training_perf/gpu_queue/jobs'/closed['metrics']['label']
    measurement = json.loads((queue/'worker/measurement.json').read_text())
    assert measurement['step_work']['valid'] and measurement['step_work']['invalid_requests']==0
    run = Path(closed['run'])
    record = BASE/'runs_mtp4_mem95_uni_v291'/run.name
    native = record/'vllm_native_recovered.log'
    recovery = json.loads((record/'native_log_recovery.json').read_text())
    assert sha(native)==recovery['sha256']
    log = native.read_text()
    sizes = ast.literal_eval(re.search(r"cudagraph_capture_sizes': (\[[0-9, ]+\])",log).group(1))
    cap = int(re.search(r"max_cudagraph_capture_size': ([0-9]+)",log).group(1))
    assert max(sizes)==cap==512
    window = json.loads((run/'performance/window.json').read_text())
    begin,end = window['start_monotonic'],window['end_monotonic']
    assert end-begin==120
    hardware = json.loads((record/'hardware_artifact_manifest.json').read_text())
    result = []
    for path in sorted((run/'step_work').glob('*.jsonl')):
        assert path.stat().st_size==hardware[str(path)]['bytes']
        counters = collections.Counter()
        requests,slots = [],[]
        with path.open() as stream:
            header = json.loads(next(stream))
            assert header['speculation']=='mtp4' and header['async_scheduling']
            for line in stream:
                row = json.loads(line)
                if row['end_ns']==0:
                    break
                left,right = row['start_ns']/1e9,row['end_ns']/1e9
                assert left<=right
                if left>=end or right<=begin:
                    continue
                count = row['queries']+row['non_useful_scheduled_queries']
                assert type(count) is int and count>0
                counters['overlapping_steps']+=1
                counters['invalid_request_records']+=len(row['invalid_requests'])
                counters['scheduled_above_512_steps']+=count>cap
                if row['invalid_requests']:
                    counters['invalid_steps']+=1
                    continue
                if row['uncached_prefill_tokens']:
                    counters['credited_prefill_steps']+=1
                    continue
                counters['no_credited_prefill_valid_steps']+=1
                counters['no_credited_prefill_above_512_steps']+=count>cap
                if count==5*row['requests']:
                    counters['five_slots_per_request_steps']+=1
                    counters['five_slots_per_request_above_512_steps']+=count>cap
                    requests.append(row['requests'])
                    slots.append(count)
        distribution = None
        if slots:
            ordered = sorted(slots)
            distribution = dict(min=min(slots),median=statistics.median(slots),
                p95=ordered[min(len(ordered)-1,int(.95*len(ordered)))],max=max(slots),
                max_requests=max(requests))
        result.append(dict(rank=header['rank'],source=str(path),
            raw_file_SHA_verified_by_core_V292=hardware[str(path)]['sha256'],
            counts=dict(counters),five_slots_per_request_distribution=distribution))
    assert {r['rank'] for r in result}==set(range(6)) and len(result)==6
    assert sum(r['counts']['invalid_request_records'] for r in result)==0
    report = dict(closed_run_source=str(closed_path),closed_run_audit_sha256=sha(closed_path),
        original_step_work_valid=True,performance_claim_qualified=False,
        native_log_sha256=sha(native),native_graph_cap=cap,native_capture_sizes=sizes,
        seconds=end-begin,per_rank=result,
        source_sha256=sha(Path(__file__)),
        scope='Static closed-run shape diagnostic. Scheduled slots equal recorded useful queries plus recorded uncredited scheduled slots; they exclude graph padding. No credited prefill plus exactly5 slots/request is a shape filter, not proof of native uniform-decode classification, actual graph/eager dispatch, target/draft stage cost or achievable speedup. Original V291 remains unqualified because of its measured context failure. Reuse V149 negative GPU-ngram640 screen; any MTP4-specific graph candidate needs new evidence and actual witnesses.')
    with (PREP/'graph_shape_readout_v307.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(native_graph_cap=cap,per_rank=[dict(rank=r['rank'],counts=r['counts']) for r in result],
        actual_dispatch_proven=False),indent=2))
