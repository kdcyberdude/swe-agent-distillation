"""Independently close the MTP4 canary and bounded native actor workload."""
import json
from pathlib import Path

from prepare_partition import ROOT,HERE,PERF,sha,save
from audit_long_context_v2 import frozen
from audit_partition import collector_closure
from audit_cast_quality import device_provenance
from inference_adk_31b_mtp4_native import validate_runtime
from inference_adk_31b_cast_policy_prefix import verify_policy
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware
from inference_quality import datasets,numeric_answer

CASES=(85,408,340,831)


def audit_phase(job, run, spec, exit_code, timed_out):
    report = dict(initialization_and_native_MTP_proof_qualified=False)
    read = lambda p:list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
    receipt = dict(exit_code=exit_code, timed_out=timed_out)
    runtime_validator = validate_runtime
    worker_extension = 'inference_31b_partial_prefill_worker.PartialPrefillCPUFeedbackWitness'
    assert run is not None,'No campaign location; inspect retained startup failure'
    folder=run/'mtp_bootstrap';requests=read(folder/'requests.jsonl');responses=read(folder/'responses.jsonl');logged=read(folder/'grades.jsonl')
    assert 0<=len(responses)<=len(requests)<=8
    ref=spec['b1_reference']
    for name,digest in ref['sha256'].items():assert sha(Path(name))==digest
    inputs={(r['dataset'],r['index']):r['prompt_token_ids'] for r in read(Path(spec['reference_requests']))}
    scores={(r['dataset'],r['index']):r['passed'] for r in read(Path(ref['grades']))};labels=datasets(spec)['gsm8k']
    first={};grades=[];losses=[];unstable=[]
    for call,(request,row) in enumerate(zip(requests,responses),1):
        index=CASES[(call-1)%4];repeat=(call-1)//4;prompt=inputs['gsm8k',index]
        assert request==dict(call=call,repeat=repeat,index=index,payload=dict(model=spec['overrides']['model'],prompt=prompt,
            add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5))
        assert (row['call'],row['repeat'],row['index'])==(call,repeat,index) and row['before_ns']<row['after_ns']
        reply=row['reply'];assert len(reply['choices'])==1;choice=reply['choices'][0];usage=reply['usage']
        assert scores['gsm8k',index] is True and choice['index']==0 and 0<len(choice['token_ids'])<=512
        assert choice['finish_reason'] in ('stop','length') and usage['prompt_tokens']==len(prompt)
        assert usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0 and frozen(row,row)
        answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(labels[index]['answer'])
        grades.append(dict(call=call,repeat=repeat,index=index,original_B1_passed=True,public_passed=bool(passed)))
        if not passed:losses.append(dict(dataset='gsm8k',index=index))
        if repeat and not frozen(first[index],row):unstable.append(dict(dataset='gsm8k',index=index))
        first.setdefault(index,row)
        if losses or unstable:assert call==len(requests)==len(responses),'Another response was requested after the first failure'
    assert logged==grades
    report.update(independent_grades=grades,native_correct_candidate_incorrect=losses,repeat_mismatches=unstable,completed_responses=len(responses))
    result=json.loads((folder/'summary.json').read_text());assert result['completed_responses']==len(responses)
    assert result['native_correct_candidate_incorrect']==losses and result['repeat_mismatches']==unstable
    for edge in ('before','after'):
        placement=json.loads((folder/(edge+'_placement.json')).read_text())['results'];verify_policy(placement);verify_placement(placement,spec['pp_layer_partition'])
        runtime=json.loads((folder/(edge+'_runtime.json')).read_text())['results'];runtime_validator(runtime,after=edge=='after')
        report[edge+'_runtime']=runtime
        record=json.loads((folder/(edge+'.metrics.json')).read_text());assert parse_metrics(record['raw'])==record['metrics']
        preempt=[v for k,v in record['metrics'].items() if k.startswith('vllm:num_preemptions_total{')];assert preempt and all(v==0 for v in preempt)
        report[edge+'_native_spec_metrics']={k:v for k,v in record['metrics'].items() if 'spec_decode' in k}
    actual=json.loads((folder/'actual_workers.json').read_text())
    assert len(actual)==6 and {(r['rank'],r['uuid']) for r in actual}==set(enumerate(spec['serving_gpu_uuids']))
    config=json.loads((run/'server_config.json').read_text());args=config['vllm_extra_args'];assert args[args.index('--scheduler-cls')+1]=='inference_31b_prefill_first_pairs.PrefillFirstDecodePairsScheduler'
    configured=json.loads(args[args.index('--speculative-config')+1])
    assert configured==dict(method='mtp',model='/assistant',num_speculative_tokens=4,quantization=None,rejection_sample_method='standard')
    assert args[args.index('--worker-extension-cls')+1]==worker_extension
    a,b=responses[0]['before_ns']/1e9,responses[-1]['after_ns']/1e9
    report['postready_response_window_seconds']=b-a
    report['power_energy']=boards(run/'performance/boards.csv',a,b,spec['serving_gpu_uuids'])
    report['hardware']=hardware(run/'performance',a,b,spec['serving_gpu_uuids'])
    report['device_provenance']=device_provenance(job,run,spec,a,b,report['hardware'])
    report['collector_closure']=collector_closure(run/'performance')
    passed=len(responses)==8 and not losses and not unstable
    assert result['initialization_and_native_MTP_proof_passed']==passed
    report['initialization_and_native_MTP_proof_qualified']=bool(passed and receipt['exit_code']==0 and not receipt['timed_out'] and
        report['power_energy']['min_power_coverage']>=.995 and report['hardware']['all_six_DRAM_PCIe_coverage_passed'])
    report['public_repeat_completed_passed']=passed
    report['raw_first_responses'] = responses
    return report
