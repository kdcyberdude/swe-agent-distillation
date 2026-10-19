"""Independently close one native heterogeneous PP short screen."""
import json
import math
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from audit_long_context_v2 import frozen,peak,sha
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware
from inference_quality import numeric_answer

PHASES=('partition_before','partition_after')


def work(generated):
    n=31489+generated-1;local=1024*1025//2+(n-1024)*1024
    return n*58573455360+50*32768*local+10*65536*n*(n+1)//2+generated*2818572288


def collector_closure(directory):
    exits=json.loads((directory/'collector_exit.json').read_text());window=json.loads((directory/'window.json').read_text())
    # The pinned native observer deliberately sends SIGINT; nsys propagates130
    # from its interrupted sleep child after exporting the completed recording.
    if set(exits)!={'gb20x','ad10x'} or any(code not in (0,130) for code in exits.values()) or 'cleanup_after' not in window:
        raise ValueError('Collector closure incomplete')
    for name in exits:
        log=(directory/(name+'.log')).read_text()
        if not (directory/(name+'.sqlite')).is_file() or 'Generated:\n' not in log or str(directory/(name+'.sqlite')) not in log.split('Generated:\n')[-1]:
            raise ValueError('Collector export incomplete')
    return dict(exit_codes=exits,intentional_SIGINT_shutdown=any(v==130 for v in exits.values()),exports_complete=True)


def evaluate(run,spec,measurements):
    for path,digest in spec['long_context_sources_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original near32K source changed')
    folder=run/'partition_screen';requests=[json.loads(l) for l in (folder/'requests.jsonl').read_text().splitlines()]
    responses=[json.loads(l) for l in (folder/'responses.jsonl').read_text().splitlines()]
    identity=lambda r:(r['phase'],r['warmup'],r['index'])
    expected={(p,False,i) for p in PHASES for i in range(12,18)}|{(p,True,12) for p in PHASES}
    if len(requests)!=14 or len(responses)!=14 or {identity(r) for r in requests}!=expected or {identity(r) for r in responses}!=expected:
        raise ValueError('Require all14 original calls/replies without duplicate identities')
    calls={identity(r):r for r in requests};replies={identity(r):r for r in responses}
    inputs={r['index']:r['prompt_token_ids'] for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines()) if r['dataset']=='retrieval'}
    labels=next(r for r in spec['datasets'] if r['name']=='retrieval')
    if sha(Path(labels['path']))!=labels['sha256']:raise ValueError('Public labels changed')
    answers=[numeric_answer(r['answer']) for r in map(json.loads,Path(labels['path']).read_text().splitlines())]
    for key,call in calls.items():
        row=replies[key];reply=row['reply'];choice=reply['choices'][0];usage=reply['usage']
        expected_payload=dict(model=spec['overrides']['model'],prompt=inputs[key[2]],add_special_tokens=False,temperature=0.,seed=42,
            max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        if call['payload']!=expected_payload or len(inputs[key[2]])!=31489 or len(reply['choices'])!=1 or choice['index']!=0 or not 1<=len(choice['token_ids'])<=128:
            raise ValueError('Changed original useful prompt/cap/policy')
        if choice['finish_reason']!='stop' or numeric_answer(choice['text']) is None or numeric_answer(choice['text'])!=answers[key[2]] or not frozen(row,row):
            raise ValueError('Original public quality/natural-stop/top5 gate failed')
        if usage['prompt_tokens']!=31489 or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0:
            raise ValueError('Changed actual work or cached tokens')
        if not key[1] and not frozen(replies[PHASES[0],False,key[2]],row):raise ValueError('Same-engine repeat changed')
    for name in ('placement_before','placement_after'):
        rows=json.loads((folder/(name+'.json')).read_text())['results'];start=0
        if len(rows)!=6 or {r['worker_rank'] for r in rows}!=set(range(6)):raise ValueError('Missing loaded worker placement')
        for row,count in zip(sorted(rows,key=lambda r:r['worker_rank']),spec['pp_layer_partition'],strict=True):
            end=start+count
            if (row['start_layer'],row['end_layer'])!=(start,end) or row['actual_layer_indices']!=list(range(start,end)) or row['full_attention_indices']!=[i for i in range(start,end) if (i+1)%6==0] or row['partition_env']!=','.join(map(str,spec['pp_layer_partition'])):
                raise ValueError('Wrong loaded native layer placement')
            start=end
        if start!=60:raise ValueError('Incomplete60-layer placement')
    metrics=list(folder.glob('*.metrics.json'))
    if len(metrics)!=4:raise ValueError('Missing metric brackets')
    for path in metrics:
        values=parse_metrics(json.loads(path.read_text())['raw']);counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Missing/nonzero raw preemptions')
    steps=[json.loads(l) for l in (run/'request_pipeline_steps.jsonl').read_text().splitlines()]
    useful=[r for r in steps if r['phase'] in PHASES and r['total_tokens']]
    if not useful or any(r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 or r['total_tokens']>2048 for r in useful):
        raise ValueError('Changed native singleton/2048chunk/7slot execution')
    if set(measurements)!=set(PHASES):raise ValueError('Missing phase measurements')
    for name,row in measurements.items():
        phase=json.loads((folder/(name+'.json')).read_text());expected_rows=[replies[name,False,i] for i in range(12,18)]
        start,end=phase['start_monotonic'],phase['end_monotonic'];elapsed=end-start
        generated=[len(r['reply']['choices'][0]['token_ids']) for r in expected_rows];actual_work=sum(map(work,generated))
        if row['useful_FLOPs']!=actual_work:raise ValueError('Changed exact useful-work numerator')
        if phase['responses']!=expected_rows or peak([r for r in responses if r['phase']==name])!=1 or any(not(start<=r['before_ns']/1e9<r['after_ns']/1e9<=end) for r in expected_rows):
            raise ValueError('Work is not serial and bracketed by its phase interval')
        expected_values=dict(wall_seconds=elapsed,useful_FLOPs=actual_work,useful_BF16_reference_MFU_pct=100*actual_work/(elapsed*1124.1e12),
            uncached_prefill_tokens_per_full_wall_second=6*31489/elapsed,output_tokens_per_full_wall_second=sum(generated)/elapsed,
            decode_queries_excluding_first_per_full_wall_second=(sum(generated)-6)/elapsed)
        if any(not math.isclose(row[k],v,rel_tol=1e-12) for k,v in expected_values.items()):raise ValueError('Changed useful-work numerator, denominator or token rate')
    return dict(short_quality_screen_passed=True,original_natural_replies_verified=14,measured_replies_verified=12,
        loaded_all60_layers_verified=True,raw_preemptions=0,cached_tokens=0,actual_HTTP_peak=1,
        full_candidate_quality_qualified=False,sustained_50pct_qualified=False)


def audit():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native-heterogeneous-partition-20261018-v1'
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    report=dict(closed=True,receipt=receipt,short_screen_passed=False,full_candidate_quality_qualified=False,sustained_50pct_qualified=False)
    for source,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest)!=digest:raise ValueError('Archived source missing or changed')
    spec_path=HERE/'partition_spec_v1.json'
    if sha(spec_path)!=manifest['source_sha256'][str(spec_path)]:raise ValueError('Admitted spec changed')
    spec=json.loads(spec_path.read_text());run=None
    if (job/'worker/campaign_location.json').exists():run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    if receipt.get('exit_code')==0:
        if run is None:raise ValueError('Missing actual campaign location')
        measurements=json.loads((job/'worker/diagnostic_measurement.json').read_text());report.update(evaluate(run,spec,measurements))
        report['collector_closure']=collector_closure(run/'performance')
        for name,row in measurements.items():
            phase=json.loads((run/'partition_screen'/(name+'.json')).read_text());start,end=phase['start_monotonic'],phase['end_monotonic']
            if row['hardware']!=hardware(run/'performance',start,end,spec['serving_gpu_uuids']) or row['power_energy']!=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']):
                raise ValueError('Hardware/energy report differs from closed raw data')
        coverage=all(r['hardware']['all_six_DRAM_PCIe_coverage_passed'] and r['power_energy']['min_power_coverage']>=.995 for r in measurements.values())
        baseline=json.loads((HERE/'long_context_workload_recovery_v2.json').read_text())
        if not baseline['short_quality_screen_passed'] or not baseline['hardware_energy_coverage_passed']:raise ValueError('Old native measurement not independently recovered')
        native=[baseline['measurements'][p]['useful_BF16_reference_MFU_pct'] for p in ('native_before','native_after')]
        report.update(short_screen_passed=coverage,hardware_energy_coverage_passed=coverage,measurements=measurements,
            conservative_useful_throughput_ratio_to_retained_native=min(r['useful_BF16_reference_MFU_pct'] for r in measurements.values())/max(native),
            scope='Provisional cross-engine near32K native-kernel partition screen. Raw work/public grading/repeat/placement/counters verified. '
                'Retained equal10-layer native controls are from a separate earlier engine whose reporting failure was independently recovered. '
                'No matched native/candidate/native-engine comparison, full1501/1458-correct no-loss or600s milestone qualification.')
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    destination=HERE.parent/'partition_screen_v1';retain(job,destination/'queue')
    if run is not None:retain(run,destination/'run')
    report['source_sha256']={str(p):sha(p) for p in (Path(__file__).resolve(),spec_path)}
    path=HERE/'partition_closed_audit_v1.json';path.write_text(json.dumps(report,indent=2)+'\n');print(path);return report


if __name__=='__main__':audit()
