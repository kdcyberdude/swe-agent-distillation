"""Audit the closed diagnostic and retain six-rank attribution without MFU claims."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[5]
PERF = ROOT / 'benchmarks/training_perf'
sys.path.insert(0, str(PERF))
from inference_profile import intervals_summary
from inference_adk_request_screen import matched

HERE = Path(__file__).resolve().parent
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-qualified-pp6-profile-20261018-v2'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def trace_report(path):
    with gzip.open(path, 'rt') as stream:
        trace = json.load(stream)
    events = [e for e in trace['traceEvents'] if e.get('ph') == 'X' and e.get('dur',0) > 0
        and e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')]
    if not events:
        return dict(path=str(path),sha256=sha(path),rank=trace.get('distributedInfo',{}).get('rank'),
            CUDA_events=0,scope='Empty native profiler fragment retained; excluded from CUDA coverage and timing.')
    device = {e['args'].get('device',e['pid']) for e in events}
    if len(device) != 1:
        raise ValueError('Require one CUDA device per rank trace')
    rank = trace['distributedInfo']['rank']
    prop = next(p for p in trace['deviceProperties'] if p['id'] in device)
    categories = defaultdict(list)
    names, counts = Counter(), Counter()
    for e in events:
        name = e['name']
        lower = name.lower()
        category = ('NCCL' if 'nccl' in lower else 'QAT_Marlin' if 'marlin' in lower else
            'attention' if 'attention' in lower or 'fmha' in lower else
            'dense_GEMM_GEMV' if 'gemm' in lower or 'gemv' in lower else
            'copy' if e['cat'] != 'kernel' else 'other')
        categories[category].append((e['ts'],e['ts']+e['dur']))
        names[name] += e['dur']
        counts[name] += 1
    all_intervals = [span for spans in categories.values() for span in spans]
    non_nccl = [span for key,spans in categories.items() if key != 'NCCL' for span in spans]
    union = lambda spans: intervals_summary(spans)['active_union_us']/1e6
    timing = intervals_summary(all_intervals)
    annotations = Counter(e['name'] for e in trace['traceEvents']
        if e.get('cat') == 'gpu_user_annotation' and e.get('ph') == 'X')
    return dict(path=str(path), sha256=sha(path), rank=rank, device=next(iter(device)), name=prop['name'],
        CUDA_events=len(events), observed_GPU_span_seconds=timing['span_us']/1e6,
        GPU_activity_union_seconds=union(all_intervals),
        non_NCCL_activity_union_seconds=union(non_nccl),
        NCCL_only_activity_seconds=union(all_intervals)-union(non_nccl),
        category_union_seconds={key:union(spans) for key,spans in categories.items()},
        annotations=dict(annotations), top_operations=[dict(name=name,count=counts[name],sum_seconds=value/1e6)
            for name,value in names.most_common(12)])


def audit():
    receipt_path = JOB / 'receipt.json'
    if not receipt_path.exists():
        print(json.dumps(dict(closed=False, pending=True)))
        return
    receipt = json.loads(receipt_path.read_text())
    job = json.loads((JOB/'job.json').read_text())
    sources = job['source_sha256']
    changed = [name for name,digest in sources.items() if sha(Path(name)) != digest]
    location = JOB / 'worker/campaign_location.json'
    directory = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    result = dict(closed=True, completed=receipt['exit_code']==0 and not receipt['timed_out'],
        promoted=False, source_pins_unchanged=not changed, changed_sources=changed,
        receipt=receipt, source_sha256={str(receipt_path):sha(receipt_path), str(JOB/'job.json'):sha(JOB/'job.json')},
        sustained_50pct_qualified=False, full_candidate_quality_qualified=False)
    if directory is not None:
        spec = json.loads((HERE/'qualified_pp6_profile_spec_v2.json').read_text())
        records = directory/'pp6_profile'
        responses = [json.loads(line) for line in (records/'responses.jsonl').read_text().splitlines()] if (records/'responses.jsonl').exists() else []
        reference = [json.loads(line) for line in Path(spec['history_reference']).read_text().splitlines()
            if json.loads(line)['phase']=='before']
        lookup = {(r['session'],r['turn']):r for r in reference}
        result['independent_reference_matches'] = [dict(phase=r['phase'],session=r['session'],turn=r['turn'],
            passed=matched([lookup[r['session'],r['turn']]],[r]) and all(
                r['reply']['choices'][0][key] == lookup[r['session'],r['turn']]['reply']['choices'][0][key]
                for key in ('text','finish_reason'))) for r in responses]
        result['observed_responses'] = len(responses)
        result['one_inflight_request_verified'] = all(a['after_ns'] <= b['before_ns']
            for a,b in zip(responses,responses[1:]))
        traces = [trace_report(path) for path in sorted((directory/'qualified_pp6_profile').glob('*.pt.trace.json.gz'))]
        result['traces'] = traces
        result['CUDA_trace_counts_by_rank'] = dict(Counter(r['rank'] for r in traces if r['CUDA_events']))
        result['six_ranks_both_requests_captured'] = Counter(r['rank'] for r in traces if r['CUDA_events'])==Counter({i:2 for i in range(6)})
        measurement = JOB/'worker/diagnostic_measurement.json'
        if measurement.exists():
            result['measurement'] = json.loads(measurement.read_text())
        result['run'] = str(directory)
        result['qualified_policy_profile_complete'] = (result['completed'] and not changed
            and len(responses)==7 and result['one_inflight_request_verified']
            and all(r['passed'] for r in result['independent_reference_matches'])
            and result['six_ranks_both_requests_captured'])
    result['scope'] = ('Short qualified-native-policy diagnostic only. Per-rank category unions may overlap. '
        'NCCL activity includes pipeline waits; neither it nor GPU activity proves transport saturation or useful MFU. '
        'Trace spans contain at most the configured25 steps per selected request, not all128 decode steps. '
        'Before/after fixed-work timings retain a profiler-configured engine. No new optimized policy, '
        'full1501 quality, real600s actor stability or50% milestone is inferred.')
    result['analysis_sha256'] = sha(Path(__file__).resolve())
    (HERE/'qualified_pp6_profile_closed_audit_v2.json').write_text(json.dumps(result,indent=2)+'\n')
    retainer = ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'
    retain = runpy.run_path(str(retainer))['retain']
    retain(JOB,HERE.parent/'qualified_pp6_profile_v2/queue')
    print(json.dumps({k:v for k,v in result.items() if k not in ('traces','source_sha256','measurement','receipt','scope')},indent=2))


if __name__ == '__main__':
    audit()
