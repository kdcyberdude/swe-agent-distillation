"""Independent closure of the same-engine native2K/1K/2K screen."""
import json
import math
from pathlib import Path
import runpy
import sys

from audit_partition import ROOT,HERE,collector_closure,frozen,peak,sha,work
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware
from inference_quality import numeric_answer

PHASES={'budget2048_before':2048,'budget1024':1024,'budget2048_after':2048}


def evaluate(run,spec,measurements):
    folder=run/'budget_screen'
    for path,digest in spec['long_context_sources_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original near32K input changed')
    requests=[json.loads(l) for l in (folder/'requests.jsonl').read_text().splitlines()];responses=[json.loads(l) for l in (folder/'responses.jsonl').read_text().splitlines()]
    identity=lambda r:(r['phase'],r['warmup'],r['index']);expected={(p,False,i) for p in PHASES for i in range(12,18)}|{(p,True,12) for p in PHASES}
    if len(requests)!=21 or len(responses)!=21 or {identity(r) for r in requests}!=expected or {identity(r) for r in responses}!=expected:
        raise ValueError('Require all21 original calls/replies')
    calls={identity(r):r for r in requests};replies={identity(r):r for r in responses}
    inputs={r['index']:r['prompt_token_ids'] for r in map(json.loads,Path(spec['reference_requests']).read_text().splitlines()) if r['dataset']=='retrieval'}
    labels=next(r for r in spec['datasets'] if r['name']=='retrieval')
    if sha(Path(labels['path']))!=labels['sha256']:raise ValueError('Original public labels changed')
    answers=[numeric_answer(r['answer']) for r in map(json.loads,Path(labels['path']).read_text().splitlines())]
    for key,call in calls.items():
        row=replies[key];reply=row['reply'];choice=reply['choices'][0];usage=reply['usage']
        payload=dict(model=spec['overrides']['model'],prompt=inputs[key[2]],add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        if call['payload']!=payload or len(inputs[key[2]])!=31489 or len(reply['choices'])!=1 or choice['index']!=0 or not 1<=len(choice['token_ids'])<=128 or choice['finish_reason']!='stop':
            raise ValueError('Changed original useful work or natural stopping')
        if numeric_answer(choice['text']) is None or numeric_answer(choice['text'])!=answers[key[2]] or not frozen(row,row):raise ValueError('Original public quality/top5 gate failed')
        if usage['prompt_tokens']!=31489 or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Changed actual work/cache accounting')
        if not key[1] and not frozen(replies['budget2048_before',False,key[2]],row):raise ValueError('Same-engine frozen2K/1K gate failed')
    for label in ('placement_before','placement_after'):
        rows=json.loads((folder/(label+'.json')).read_text())['results'];counts=spec['pp_layer_partition']
        if len(rows)!=6 or {r['worker_rank'] for r in rows}!=set(range(6)) or sum(counts)!=60:raise ValueError('Missing complete native placement')
        for i,row in enumerate(sorted(rows,key=lambda r:r['worker_rank'])):
            start,end=sum(counts[:i]),sum(counts[:i+1])
            if (row['start_layer'],row['end_layer'])!=(start,end) or row['actual_layer_indices']!=list(range(start,end)) or row['full_attention_indices']!=[j for j in range(start,end) if (j+1)%6==0] or row['partition_env']!=','.join(map(str,counts)):
                raise ValueError('Loaded native partition changed')
    metric_paths=list(folder.glob('*.metrics.json'))
    if len(metric_paths)!=9:raise ValueError('Missing measured/warmup metric brackets')
    metrics={}
    for path in metric_paths:
        value=json.loads(path.read_text());parsed=parse_metrics(value['raw'])
        if parsed!=value['metrics']:raise ValueError('Parsed metrics differ from raw server evidence')
        counters=[v for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):raise ValueError('Missing/nonzero preemptions')
        metrics[path.name]=parsed
    steps=[json.loads(l) for l in (run/'request_pipeline_steps.jsonl').read_text().splitlines()]
    if set(measurements)!=set(PHASES):raise ValueError('Missing measured phase')
    for phase,budget in PHASES.items():
        useful=[r for r in steps if r['phase']==phase and r['total_tokens']]
        if not useful or not any(r['total_tokens']==budget for r in useful) or any(r['token_budget']!=budget or r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 or r['total_tokens']>budget for r in useful):
            raise ValueError('Capacity-only or incorrect actual native token-budget execution')
        interval=json.loads((folder/(phase+'.json')).read_text());start,end=interval['start_monotonic'],interval['end_monotonic'];elapsed=end-start
        rows=[replies[phase,False,i] for i in range(12,18)];generated=[len(r['reply']['choices'][0]['token_ids']) for r in rows];row=measurements[phase]
        if interval['responses']!=rows or peak([r for r in responses if r['phase']==phase])!=1 or any(not(start<=r['before_ns']/1e9<r['after_ns']/1e9<=end) for r in rows):raise ValueError('Invalid serial measured work interval')
        actual_work=sum(map(work,generated))
        if row['useful_FLOPs']!=actual_work:raise ValueError('Changed exact useful-work numerator')
        expected_rates=dict(wall_seconds=elapsed,useful_BF16_reference_MFU_pct=100*actual_work/(elapsed*1124.1e12),uncached_prefill_tokens_per_full_wall_second=188934/elapsed,
            output_tokens_per_full_wall_second=sum(generated)/elapsed,decode_queries_excluding_first_per_full_wall_second=(sum(generated)-6)/elapsed)
        if any(not math.isclose(row[k],v,rel_tol=1e-12) for k,v in expected_rates.items()):raise ValueError('Incorrect full-wall rate or denominator')
        before,after=(metrics[phase+suffix+'.metrics.json'] for suffix in ('_before','_after'))
        def delta(name):
            keys=[k for k in after if k.startswith('vllm:'+name+'{')]
            if not keys or any(k not in before for k in keys):raise ValueError('Missing measured server phase metric')
            return sum(after[k]-before[k] for k in keys)
        if delta('request_prefill_time_seconds_count')!=6 or delta('request_decode_time_seconds_count')!=6:raise ValueError('Server phase brackets include warmup or miss requests')
        p,d=delta('request_prefill_time_seconds_sum'),delta('request_decode_time_seconds_sum');server=row['server_phase_rates']
        if p<=0 or d<=0 or server['measured_requests']!=6 or not math.isclose(server['uncached_prefill_tokens_per_server_prefill_second'],188934/p,rel_tol=1e-12) or not math.isclose(server['decode_queries_excluding_first_per_server_decode_second'],(sum(generated)-6)/d,rel_tol=1e-12):raise ValueError('Incorrect measured-only server phase rates')
    return dict(short_quality_screen_passed=True,original_natural_replies_verified=21,measured_replies_verified=18,actual_native_1024_batches_verified=True,
        loaded_all60_layers_verified=True,raw_preemptions=0,cached_tokens=0,full_candidate_quality_qualified=False,sustained_50pct_qualified=False)


def audit():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native-prefill-budget-20261018-v1';receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for source,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest)!=digest:raise ValueError('Missing archived source')
    path=HERE/'prefill_budget_spec_v1.json'
    if sha(path)!=manifest['source_sha256'][str(path)]:raise ValueError('Admitted spec changed')
    spec=json.loads(path.read_text());run=None
    if (job/'worker/campaign_location.json').exists():run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    report=dict(closed=True,receipt=receipt,short_screen_passed=False,full_candidate_quality_qualified=False,sustained_50pct_qualified=False)
    if receipt.get('exit_code')==0:
        measurements=json.loads((job/'worker/diagnostic_measurement.json').read_text());report.update(evaluate(run,spec,measurements));report['collector_closure']=collector_closure(run/'performance')
        workers=json.loads((run/'budget_screen/actual_workers.json').read_text())
        if len(workers)!=6 or {(r['rank'],r['uuid']) for r in workers}!=set(enumerate(spec['serving_gpu_uuids'])):raise ValueError('Actual GPU owner mapping changed')
        for phase,row in measurements.items():
            interval=json.loads((run/'budget_screen'/(phase+'.json')).read_text());start,end=interval['start_monotonic'],interval['end_monotonic']
            if row['hardware']!=hardware(run/'performance',start,end,spec['serving_gpu_uuids']) or row['power_energy']!=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']):raise ValueError('Closed raw hardware/energy differs')
        coverage=all(r['hardware']['all_six_DRAM_PCIe_coverage_passed'] and r['power_energy']['min_power_coverage']>=.995 for r in measurements.values())
        gain=min(measurements[p]['wall_seconds'] for p in ('budget2048_before','budget2048_after'))/measurements['budget1024']['wall_seconds']
        report.update(short_screen_passed=coverage,hardware_energy_coverage_passed=coverage,measurements=measurements,conservative_gain=gain)
    else:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-12:]) if (job/'log.txt').exists() else None
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain'];destination=HERE.parent/'prefill_budget_screen_v1';retain(job,destination/'queue')
    if run is not None:retain(run,destination/'run')
    report.update(scope='Same-engine original native2K/1K/2K near32K short screen only; full1501/1458-correct no-loss and sustained600s remain unqualified.',source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),path)})
    output=HERE/'prefill_budget_closed_audit_v1.json';output.write_text(json.dumps(report,indent=2)+'\n');print(output);return report


if __name__=='__main__':audit()
