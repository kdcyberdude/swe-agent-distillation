"""Independently close the MTP4 canary and bounded native actor workload."""
import json
import inspect
from pathlib import Path
import runpy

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
from MTP4_CPU_feedback_history_work_audit_v2 import analyze_native

CASES=(85,408,340,831)


def audit(*,label='adk-31b-MTP4-CPU-feedback-history-20261019-v1',stem='MTP4_CPU_feedback_history',
          worker_extension='inference_31b_mtp4_cpu_feedback.MTP4CPUFeedbackWitness',runtime_validator=validate_runtime):
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py');archive.parent.mkdir(exist_ok=True)
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    audit_dependencies=[HERE/'MTP4_CPU_feedback_history_work_audit_v2.py',HERE/'MTP4_CPU_frozen_audit.py',HERE/'MTP4_CPU_native_audit_v2.py',PERF/'inference_31b_fixed_window.py',PERF/'test_inference_31b_fixed_window.py',PERF/'inference_31b_mtp4_cpu_feedback.py',PERF/'inference_31b_cpu_feedback.py',PERF/'inference_adk_31b_mtp4_cpu_feedback_history.py',HERE/'MTP4_isolated_history_work_audit.py',PERF/'inference_adk_31b_mtp4_cached_isolated_history.py',Path(inspect.getfile(runtime_validator)),
        PERF/'inference_31b_native_bounds.py',PERF/'inference_adk_flops.py',PERF/'inference_adk_readout_10m.py']
    for dependency in audit_dependencies:
        archived=HERE/'audit_sources'/(sha(dependency)+'.py')
        if archived.exists():assert archived.read_bytes()==dependency.read_bytes()
        else:archived.write_bytes(dependency.read_bytes())
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    path=HERE/(stem+'_spec_v2.json');assert sha(path)==manifest['source_sha256'][str(path)]
    spec=json.loads(path.read_text());location=job/'worker/campaign_location.json'
    run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
    # Startup can fail before the ready callback writes campaign_location.
    # Retain the sole attempt's logs without treating its existence as readiness.
    attempts=sorted(p for p in (Path(spec['prepared'])/'runs').glob('*') if p.is_dir())
    if run is None and len(attempts)==1:run=attempts[0]
    report=dict(closed=True,receipt=receipt,initialization_and_native_MTP_proof_qualified=False,
        full_quality_qualified=False,QAT_pairing_fully_qualified=False,native_task_quality_qualified=False,
        sustained_50pct_qualified=False,promoted=False,auditor_source_archive=str(archive),
        campaign_ready_callback_seen=location.exists(),attempt_directories=list(map(str,attempts)),
        expected_worker_extension=worker_extension,runtime_validator=runtime_validator.__module__+'.'+runtime_validator.__name__,
        scope='Private native PP6 MTP4 canary followed by18 frozen long-history replies. No full native agent '
              'numerical gate, full1501/no-loss, task-quality, speedup, usefulMFU or whole-job energy qualification.')
    read=lambda p:list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
    try:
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
        config=json.loads((run/'server_config.json').read_text());args=config['vllm_extra_args'];assert args[args.index('--scheduler-cls')+1]=='inference_31b_mtp4_isolated.IsolatedMTP4Scheduler'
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
        if passed:
            report['native_diagnostic']=analyze_native(job,run,spec)
            report['short_MTP4_CPU_feedback_qualified']=report['initialization_and_native_MTP_proof_qualified'] and report['native_diagnostic']['qualified']
    except Exception as error:report['audit_failure']=type(error).__name__+': '+str(error)
    report['source_sha256']={str(p):sha(p) for p in [source,path,job/'job.json',job/'receipt.json']+audit_dependencies}
    if run is not None:
        report['run']=str(run)
        for p in list((run/'mtp_bootstrap').glob('*.json*'))+list((run/'native_mtp4_cpu').glob('*.json*'))+[run/'summary.json',run/'server_config.json',run/'request_pipeline_steps.jsonl',run/'cached_kernel_choices_after_history.json',run/'cache_control_seed.json',run/'feedback_mode_changes.json',run/'natural_pipeline/summary.json']:
            if p.is_file():report['source_sha256'][str(p)]=sha(p)
        for p in (run/'episodes').glob('*/provider_calls.jsonl'):report['source_sha256'][str(p)]=sha(p)
    if receipt['exit_code']!=0:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-24:])
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/(stem+'_v2')/'queue')
    if run is not None:retain(run,HERE.parent/(stem+'_v2')/'run')
    save(HERE/(stem+'_closed_audit_v3.json'),report)
    print(json.dumps({k:report.get(k) for k in ('closed','completed_responses','initialization_and_native_MTP_proof_qualified','short_MTP4_CPU_feedback_qualified','audit_failure')}))


if __name__=='__main__':audit()
