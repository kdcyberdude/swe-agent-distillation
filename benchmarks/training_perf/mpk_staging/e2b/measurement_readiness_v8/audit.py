"""Read-only metadata audit; never imports model/runtime or copies prompt contents."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
RECORDS=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
OUTPUT=RECORDS/'preparation/mpk_cpu/e2b/measurement_readiness_v8'
ART=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def union_seconds(intervals,begin,end):
    merged=[]
    for a,b in sorted((max(a,begin),min(b,end)) for a,b in intervals if a<end and b>begin):
        if b<=a:continue
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    return sum(b-a for a,b in merged)
def longest_prefix(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return n

def replay_inventory():
    out={}
    for model,name in [('E2B','tool_replay_small_v1.json'),('31B_QAT','tool_replay_large_v1.json'),('Qwen_FP8','tool_replay_qwen_xhigh_v1.json')]:
        path=ART/name;data=json.loads(path.read_text());all_lengths=[];selected=[]
        for si,session in enumerate(data['sessions']):
            previous=None
            for ti,turn in enumerate(session['turns']):
                tokens=turn['prompt_token_ids'];all_lengths.append(len(tokens))
                if si in (0,2,3,4):
                    source=session['source'];sourcepath=Path(source['path'])
                    canonical=json.loads((ROOT/'benchmarks/task_ids.json').read_text())
                    if canonical[source['task_number']-1]!=source['instance_id']:raise ValueError('canonical one-based task ID changed')
                    if sha(sourcepath)!=source['sha256']:raise ValueError('retained original public trajectory changed')
                    if len(tokens)+data['maximum_output_tokens']>32768:raise ValueError('retained prompt exceeds original output reserve')
                    selected.append({'session':si,'turn':ti,'prompt_tokens':len(tokens),'token_ids_sha256':hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest(),'actual_common_prefix_with_previous':longest_prefix(previous,tokens) if previous is not None else None,'source':source,'source_message_index':turn['message_index']})
                previous=tokens
        out[model]={'path':str(path),'sha256':sha(path),'original_lengths':all_lengths,'original_20K_26K_count':sum(20000<=n<=26000 for n in all_lengths),'original_count':len(all_lengths),'selected_count':len(selected),'selected_20K_26K_count':sum(20000<=r['prompt_tokens']<=26000 for r in selected),'selected':selected,'context_limit':data['context_limit'],'original_maximum_output_tokens':data['maximum_output_tokens'],'chat_template_kwargs':data.get('chat_template_kwargs'),'scope':'selection indices only; no new prompt text/tokens or reference material generated'}
    return out

def qualified_31b():
    path=RECORDS/'ten_minute/readout10_31b_qualified_native_v1.json';data=json.loads(path.read_text());run=Path(data['run']);window=json.loads((run/'performance/window.json').read_text());begin=window['start_monotonic'];end=window['end_monotonic']
    if end-begin!=600:raise ValueError('actual final window changed')
    providers=[];tokenization=[];lengths=[];compactions=[];all_cached=0;sources={str(path):sha(path),str(run/'performance/window.json'):sha(run/'performance/window.json')}
    for p in sorted((run/'episodes').glob('*/provider_calls.jsonl')):
        sources[str(p)]=sha(p);logs=[json.loads(l) for l in p.read_text().splitlines()];starts={r['call_id']:r for r in logs if r['type']=='start'};finishes={r['call_id']:r for r in logs if r['type'] in ('finish','error')};previous=None
        for r in starts.values():
            start=r['model_started_ns']/1e9;client=r['client_started_ns']/1e9;f=finishes.get(r['call_id']);stop=f['finished_ns']/1e9 if f else end
            providers.append((start,stop));tokenization.append((client,start))
            if begin<=start<end:
                lengths.append(r['prompt_tokens'])
                if previous is not None and r['prompt_tokens']<previous:compactions.append({'instance_id':p.parent.name,'previous_prompt_tokens':previous,'next_prompt_tokens':r['prompt_tokens'],'scope':'observed length decrease; compaction cause not inferred from length alone'})
                previous=r['prompt_tokens']
        for r in finishes.values():
            if 'usage' in r:all_cached+=r['usage']['prompt_tokens_details']['cached_tokens']
    provider=union_seconds(providers,begin,end);dispatch=union_seconds(tokenization,begin,end)
    mfu=data['useful_matrix_MFU'];denominator=600*1e12*sum(mfu['peak_TFLOPs_per_gpu'])
    if abs(100*mfu['FLOPs_lower']/denominator-mfu['BF16_reference_pct_lower'])>1e-9:raise ValueError('MFU denominator mismatch')
    return {'source_sha256':sources,'actual_seconds':600,'started_requests':len(lengths),'actual_prompt_lengths':lengths,'20K_26K_count':sum(20000<=n<=26000 for n in lengths),'cached_tokens_all_finished':all_cached,'length_decreases':compactions,'provider_union_seconds':provider,'tokenization_dispatch_union_seconds':dispatch,'outside_provider_and_tokenization_seconds':600-provider-dispatch,'phase_scope':'provider includes HTTP/model/postprocessing; residual includes tools/setup/grading/retention; not a communication/kernel/tool-exclusive timeline','request_metrics':{k:v for k,v in data['request_metrics'].items() if not k.startswith('server_endpoint')},'MFU':{'lower':mfu['BF16_reference_pct_lower'],'upper':mfu['BF16_reference_pct_upper'],'denominator_FLOPs':denominator,'peak_TFLOPs_per_gpu':mfu['peak_TFLOPs_per_gpu'],'useful_FLOPs_lower':mfu['FLOPs_lower'],'useful_FLOPs_upper':mfu['FLOPs_upper'],'scope':mfu['scope']},'hardware':data['hardware'],'power_energy_summary':{k:v for k,v in data['power_energy'].items() if k!='per_gpu'}}

if __name__=='__main__':
    result={'qualified_31B':qualified_31b(),'retained_public_replay_inventory':replay_inventory(),'no_GPU_or_Torch':True}
    (OUTPUT/'coverage_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'qualified31B_20K_26K':[result['qualified_31B']['20K_26K_count'],result['qualified_31B']['started_requests']],'qualified31B_phases':{k:v for k,v in result['qualified_31B'].items() if k.endswith('_seconds')},'cohort_counts':{k:[v['selected_20K_26K_count'],v['selected_count']] for k,v in result['retained_public_replay_inventory'].items()}},indent=2))
