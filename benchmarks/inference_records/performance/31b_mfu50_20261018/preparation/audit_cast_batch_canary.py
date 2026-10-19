"""Independently grade the first responses from the cast-preserving B6 screen."""
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT, HERE, PERF, sha, save
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards, hardware
from inference_quality import code_answer, datasets, numeric_answer, sandbox

GROUPS=[('gsm8k',list(range(828,834))),('gsm8k',[85,408,340]),('humaneval',list(range(126,132)))]


def audit():
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py');archive.parent.mkdir(exist_ok=True)
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cast-native-B6-canary-20261018-v1'
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/'cast_batch_canary_spec_v1.json';assert sha(path)==manifest['source_sha256'][str(path)]
    spec=json.loads(path.read_text());location=job/'worker/campaign_location.json'
    run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report=dict(closed=True,receipt=receipt,short_batch_canary_qualified=False,independent_grades=[],
        native_correct_candidate_incorrect=[],repeat_mismatches=[],full_quality_qualified=False,
        sustained_50pct_qualified=False,promoted=False,auditor_source_archive=str(archive),
        scope='Changed compiler-policy native mixed-batch short public/repeat gate only. No new numerical '
              'long-history, full1501/no-loss, native agent task-quality or sustained performance qualification.')
    read=lambda p:list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
    try:
        assert run is not None,'No campaign location'
        folder=run/'cast_batch_canary';calls=read(folder/'requests.jsonl');responses=read(folder/'responses.jsonl');logged=read(folder/'grades.jsonl')
        assert 0<=len(responses)<=len(calls)<=6
        inputs={(r['dataset'],r['index']):r for r in read(Path(spec['reference_requests']))}
        ref=spec['b1_reference']
        for name,digest in ref['sha256'].items():assert sha(Path(name))==digest
        stock={(r['dataset'],r['index']):r for r in read(Path(ref['outputs']))}
        scores={(r['dataset'],r['index']):r['passed'] for r in read(Path(ref['grades']))};data=datasets(spec);previous={}
        for call,(request,row) in enumerate(zip(calls,responses),1):
            kind,indices=GROUPS[(call-1)%3];repeat=(call-1)//3;cap=512 if kind=='gsm8k' else 1024
            prompts=[inputs[kind,i]['prompt_token_ids'] for i in indices]
            assert request==dict(call=call,repeat=repeat,dataset=kind,indices=indices,payload=dict(model=spec['overrides']['model'],
                prompt=prompts,add_special_tokens=False,temperature=0.,seed=42,max_tokens=cap,return_token_ids=True))
            assert row['call']==call and row['before_ns']<row['after_ns']
            reply=row['reply'];usage=reply['usage'];choices=sorted(reply['choices'],key=lambda r:r['index'])
            assert len(choices)==len(indices) and [r['index'] for r in choices]==list(range(len(indices)))
            assert usage['prompt_tokens']==sum(map(len,prompts)) and usage['prompt_tokens_details']['cached_tokens']==0
            assert usage['completion_tokens']==sum(len(c['token_ids']) for c in choices)
            for index,choice in zip(indices,choices,strict=True):
                key=kind,index;assert scores[key] is True and 0<len(choice['token_ids'])<=cap and choice['finish_reason'] in ('stop','length')
                exact=all(choice[k]==stock[key][k] for k in ('token_ids','text'))
                if exact:passed=True
                elif kind=='humaneval':passed=sandbox(code_answer(choice['text'],data[kind][index]),data[kind][index],spec['docker_image'])
                else:
                    answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
                grade=dict(call=call,repeat=repeat,dataset=kind,index=index,native_B1_passed=True,candidate_passed=bool(passed),native_tokens_text_identical=exact)
                report['independent_grades'].append(grade)
                if not passed:report['native_correct_candidate_incorrect'].append(dict(dataset=kind,index=index))
                if repeat and any(choice[k]!=previous[key][k] for k in ('token_ids','text','finish_reason')):
                    report['repeat_mismatches'].append(dict(dataset=kind,index=index))
                previous[key]=choice
            if report['native_correct_candidate_incorrect'] or report['repeat_mismatches']:
                assert call==len(calls)==len(responses),'Another group ran after the first observed failure'
        assert logged==report['independent_grades']
        result=json.loads((folder/'result.json').read_text());assert result['completed_responses']==len(logged)
        assert result['native_correct_candidate_incorrect']==report['native_correct_candidate_incorrect'] and result['repeat_mismatches']==report['repeat_mismatches']
        for edge in ('before','after'):
            workers=json.loads((folder/(edge+'.json')).read_text())['results'];verify_policy(workers);verify_placement(workers,spec['pp_layer_partition'])
            record=json.loads((folder/(edge+'.metrics.json')).read_text());assert parse_metrics(record['raw'])==record['metrics']
            counters=[v for k,v in record['metrics'].items() if k.startswith('vllm:num_preemptions_total{')];assert counters and all(v==0 for v in counters)
        actual=json.loads((folder/'actual_workers.json').read_text());assert len(actual)==6 and {(r['rank'],r['uuid']) for r in actual}==set(enumerate(spec['serving_gpu_uuids']))
        steps=[r for r in read(run/'request_pipeline_steps.jsonl') if r['phase']=='cast_native_B6' and r['total_tokens']]
        assert steps and all(not r['isolated'] and r['token_budget']==1024 and 0<r['total_tokens']<=1024 and
            r['total_tokens']==sum(r['scheduled'].values()) and r['pipeline_batches']==7 for r in steps)
        maximum=max(len(r['scheduled']) for r in steps);assert maximum==result['maximum_actual_requests_per_model_batch'] and maximum>=2
        begin,end=responses[0]['before_ns']/1e9,responses[-1]['after_ns']/1e9
        report['power_energy']=boards(run/'performance/boards.csv',begin,end,spec['serving_gpu_uuids'])
        report['hardware']=hardware(run/'performance',begin,end,spec['serving_gpu_uuids'])
        report['device_provenance']=device_provenance(job,run,spec,begin,end,report['hardware'])
        report['collector_closure']=collector_closure(run/'performance')
        report['completed_responses']=len(logged);report['maximum_actual_requests_per_model_batch']=maximum
        passed=len(logged)==30 and not report['native_correct_candidate_incorrect'] and not report['repeat_mismatches']
        assert result['short_batch_canary_passed']==passed
        report['short_batch_canary_qualified']=bool(passed and receipt['exit_code']==0 and not receipt['timed_out'] and
            report['hardware']['all_six_DRAM_PCIe_coverage_passed'] and report['power_energy']['min_power_coverage']>=.995)
    except Exception as error:report['audit_failure']=type(error).__name__+': '+str(error)
    report['source_sha256']={str(p):sha(p) for p in (source,path,job/'job.json',job/'receipt.json')}
    if run is not None:
        report['run']=str(run)
        for p in list((run/'cast_batch_canary').glob('*.json*'))+[run/'request_pipeline_steps.jsonl']:
            if p.is_file():report['source_sha256'][str(p)]=sha(p)
    if receipt['exit_code']!=0:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-24:])
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'cast_batch_canary_v1/queue')
    if run is not None:retain(run,HERE.parent/'cast_batch_canary_v1/run')
    save(HERE/'cast_batch_canary_closed_audit_v1.json',report)
    print(json.dumps({k:report.get(k) for k in ('closed','completed_responses','short_batch_canary_qualified',
        'native_correct_candidate_incorrect','repeat_mismatches','audit_failure')}))


if __name__=='__main__':audit()
