"""Read closed full-cohort ADK results; never infer MFU from GPU busy or power."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def load_lines(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def served_model_names(calls):
    starts, models, unknown = {}, set(), False
    for call in calls:
        key=call['call_id']
        if call['type']=='start':starts[key]=call.get('model')
        elif call['type']=='error':starts.pop(key,None)
        elif call['type']=='finish':
            model=starts.pop(key,None)
            if call.get('usage'):
                if model:models.add(model.removeprefix('openai/'))
                else:unknown=True
    return models,unknown


def model_identity(models, available, unknown=False):
    used=sorted(set(available)&models) if available is not None else None
    return dict(served_models=sorted(models),available_adapters=available,adapters=used,
        finetuning=bool(used) if models and available is not None and not unknown else None)


def weighted_samples(rows, index):
    if len(rows)<2:return None
    area=seconds=0.
    for left,right in zip(rows,rows[1:]):
        span=right['monotonic']-left['monotonic']
        if span<=0:raise ValueError('Telemetry clocks are not monotonic')
        area+=span*(left['gpu'][index]+right['gpu'][index])/2;seconds+=span
    return area/seconds


def readout(run, model, repository):
    sys.path.insert(0,str(repository/'benchmarks/training_perf'))
    from inference_adk_flops import coefficients,request_flops
    directory=run/model
    cohort=json.loads((run/'cohort.json').read_text())
    summary=json.loads((directory/'summary.json').read_text())
    rows=load_lines(directory/'progress.jsonl')
    expected={t['instance_id'] for t in cohort}
    if not summary['complete'] or len(rows)!=len(expected) or {r['instance_id'] for r in rows}!=expected:
        raise ValueError('Require one finished attempt for every selected task')
    server=json.loads((directory/'server_config.json').read_text())
    if server['context_length']!=32768 or server['task_minutes']!=180:
        raise ValueError('Require the fixed 32K/180-minute comparison')
    for name,digest in json.loads((run/'admission.json').read_text())['source_sha256'].items():
        if hashlib.sha256((run/'sources'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Pinned source changed: '+name)
    ledger=coefficients(json.loads((Path(server['model_dir'])/'config.json').read_text()))
    total_flops=prompt=cached=generated=max_context=0
    failures=Counter();latencies=[];unfinished=0;isolation=0;cache_records=[];context_ungraded=0
    models_served=set();unknown_model=False
    for row in rows:
        ep=directory/'episodes'/row['instance_id']
        isolation+=(ep/'actor_isolation.json').exists()
        if 'ContextWindowExceededError' in (row.get('official_result',{}).get('error_message') or ''):
            failures['context_rejection_tasks']+=1
            context_ungraded+=row.get('verification',{}).get('pytest_exit_code',-1)<0
        starts={}
        calls=load_lines(ep/'provider_calls.jsonl')
        names,unknown=served_model_names(calls)
        models_served.update(names);unknown_model |= unknown
        for call in calls:
            cid=call['call_id']
            if call['type']=='start':starts[cid]=call
            elif call['type']=='error':
                failures[call.get('error','unknown')]+=1;starts.pop(cid,None)
            elif call['type']=='finish':
                start=starts.pop(cid)
                usage=call.get('usage')
                if not usage:raise ValueError('Require non-streaming native token usage')
                p=usage['prompt_tokens'];g=usage['completion_tokens']
                details=usage.get('prompt_tokens_details') or {}
                c=details.get('cached_tokens')
                cache_records.append((p,g,c))
                c=c or 0
                if p!=start['prompt_tokens']:raise ValueError('Tokenized/native prompt mismatch')
                if p+g>32768:raise ValueError('Served response exceeded combined context')
                prompt+=p;cached+=c;generated+=g;max_context=max(max_context,p+g)
                if g:total_flops+=request_flops(ledger,p,c,g)['total']
                latencies.append((call['finished_ns']-start['model_started_ns'])/1e9)
        unfinished+=len(starts)
    telemetry=[]
    for row in load_lines(directory/'telemetry.jsonl'):
        if 'gpu_csv' in row:
            telemetry.append(row|{'gpu':[float(v) for v in row['gpu_csv'].split(',')]})
    seconds=summary['elapsed_seconds']
    inference_seconds=None
    if (directory/'inference_finished.json').exists():
        inference_seconds=json.loads((directory/'inference_finished.json').read_text())['elapsed_seconds']
        if not 0<inference_seconds<=seconds:
            raise ValueError('Inference phase must be within the complete evaluation interval')
    graded=sum(r.get('verification',{}).get('pytest_exit_code',-1)>=0 for r in rows)
    resolved=sum(bool(r.get('verification',{}).get('resolved')) for r in rows)
    power=weighted_samples(telemetry,3)
    cache_complete=all(c is not None for p,g,c in cache_records)
    mfu_lower=mfu_upper=None
    cache_source='per_request_usage' if cache_complete else 'unavailable'
    if not cache_complete and telemetry:
        def counter(row,name):
            values=[v for k,v in row['vllm'].items() if k.split('{')[0]=='vllm:'+name]
            if len(values)!=1:raise ValueError('Require one native engine counter: '+name)
            return values[0]
        before,after=telemetry[0],telemetry[-1]
        native_prompt=counter(after,'prompt_tokens_total')-counter(before,'prompt_tokens_total')
        native_output=counter(after,'generation_tokens_total')-counter(before,'generation_tokens_total')
        if native_prompt==prompt and native_output==generated:
            cached=int(counter(after,'prefix_cache_hits_total')-counter(before,'prefix_cache_hits_total'))
            if not 0<=cached<=prompt-len(cache_records):raise ValueError('Invalid native cached-token count')
            cache_source='complete_native_aggregate; per-request attention bounds'
            queries=prompt+generated-len(cache_records)-cached
            fixed=queries*ledger['projections_per_query']+generated*ledger['head_per_sample']
            attention_lower=attention_upper=0
            for p,g,c in cache_records:
                if g:
                    attention_lower+=request_flops(ledger,p,p-1,g)['components']['attention']
                    attention_upper+=request_flops(ledger,p,0,g)['components']['attention']
            mfu_lower=(fixed+attention_lower)/seconds/(209.5e12)*100
            mfu_upper=(fixed+attention_upper)/seconds/(209.5e12)*100
    if cache_complete:
        mfu_lower=mfu_upper=total_flops/seconds/(209.5e12)*100
    metrics=dict(model=model,full_cohort=True,unique_attempts=len(rows),cohort_size=len(expected),
        isolated_tasks=isolation,resolved=resolved,resolved_percent=100*resolved/len(expected),
        graded=graded,context_rejection_tasks=failures['context_rejection_tasks'],
        context_rejection_ungraded=context_ungraded,other_ungraded=len(rows)-graded-context_ungraded,
        elapsed_seconds=seconds,graded_tasks_per_hour=graded*3600/seconds,
        inference_elapsed_seconds=inference_seconds,
        grading_tail_seconds=seconds-inference_seconds if inference_seconds else None,
        finished_attempts_per_hour=len(rows)*3600/seconds,
        returned_prompt_tokens=prompt,cached_prompt_tokens=cached if cache_source!='unavailable' else None,cache_accounting=cache_source,returned_output_tokens=generated,
        output_tokens_per_second=generated/seconds,uncached_input_tokens_per_second=(prompt-cached)/seconds if cache_source!='unavailable' else None,
        useful_matrix_flops=total_flops if cache_complete else None,
        useful_matrix_mfu_percent=mfu_lower if cache_complete else None,
        inference_useful_matrix_mfu_percent=total_flops/inference_seconds/(209.5e12)*100
            if cache_complete and inference_seconds else None,
        useful_matrix_mfu_lower_percent=mfu_lower,useful_matrix_mfu_upper_percent=mfu_upper,
        max_served_combined_context=max_context,unfinished_provider_calls=unfinished,
        mean_power_w=power,mean_gpu_busy_percent=weighted_samples(telemetry,0),
        mean_memory_busy_percent=weighted_samples(telemetry,1),
        telemetry_observed_seconds=telemetry[-1]['monotonic']-telemetry[0]['monotonic'] if telemetry else 0,
        peak_vram_mib=max((r['gpu'][2] for r in telemetry),default=None),
        provider_errors=dict(failures),
        interpretation='MFU counts useful dense-equivalent model matrix work against the fixed published 209.5TFLOP/s BF16 reference, excluding cached queries, scalar/dequantization overhead and padding. Whole finite cohort; not a sustained600 milestone. Power/energy samples cover the telemetry interval, not startup.',
        worst_cases=sorted([{k:r.get(k) for k in ['task_number','instance_id','elapsed_seconds','status']}
                            for r in rows],key=lambda r:-r['elapsed_seconds'])[:8])
    if isolation!=len(rows):raise ValueError('An acting isolation witness is missing')
    metrics.update(model_identity(models_served,server.get('adapters'),unknown_model))
    metrics.update(competition_settings=server.get('competition_settings'),
        matrix_work_scope='Base model only; LoRA matrix work excluded' if metrics.get('adapters') else 'Base model')
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--model',choices=['e2b','e4b'],required=True)
    parser.add_argument('--repository-root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=readout(args.run,'gemma-4-'+args.model+'-it-qat-w4a16-ct',args.repository_root)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    if json.loads(args.output.read_text())!=result:raise RuntimeError('Readout verification failed')
    print(json.dumps(result))


if __name__=='__main__':main()
