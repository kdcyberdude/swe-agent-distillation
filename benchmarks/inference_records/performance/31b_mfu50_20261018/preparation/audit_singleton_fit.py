"""Independently regrade the closed singleton fit, including partial failures."""
import csv
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT,HERE,sha,save
from inference_adk_metrics import parse_metrics
from inference_quality import datasets,numeric_answer

INDICES=(85,408,340,828,829,830,831)


def regrade(spec,folder):
    read=lambda path:[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    requests=read(folder/'requests.jsonl');responses=read(folder/'responses.jsonl');inputs={(r['dataset'],r['index']):r['prompt_token_ids'] for r in read(Path(spec['reference_requests']))}
    stock={(r['dataset'],r['index']):r for r in read(Path(spec['b1_reference']['outputs']))};scores={(r['dataset'],r['index']):r['passed'] for r in read(Path(spec['b1_reference']['grades']))};data=datasets(spec)
    order=[('gsm8k',i,repeat) for repeat in (0,1) for i in INDICES]+[('retrieval',12,0)];grades=[];previous={}
    assert len(responses)<=len(requests)<=15
    for call,(request,(kind,index,repeat)) in enumerate(zip(requests,order),1):
        prompt=inputs[kind,index];cap=512 if kind=='gsm8k' else 128
        assert request==dict(call=call,dataset=kind,index=index,repeat=repeat,payload=dict(model=spec['model_name'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=cap,return_token_ids=True))
        assert scores[kind,index] is True and (0<len(prompt)<1024 if kind=='gsm8k' else len(prompt)==31489)
        if call>len(responses):continue
        row=responses[call-1];assert row['call']==call and row['before_ns']<row['after_ns'];reply=row['reply'];assert len(reply['choices'])==1
        choice=reply['choices'][0];usage=reply['usage'];assert choice['index']==0 and choice['finish_reason'] in ('stop','length')
        assert 0<len(choice['token_ids'])<=cap and all(type(t) is int for t in choice['token_ids'])
        assert usage['prompt_tokens']==len(prompt) and usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0
        answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer']);key=kind,index
        repeat_exact=key not in previous or all(choice[k]==previous[key][k] for k in ('token_ids','text','finish_reason'))
        grade=dict(call=call,dataset=kind,index=index,repeat=repeat,public_grader_passed=passed,repeat_exact=repeat_exact,
            original_B1_tokens_text_identical=all(choice[k]==stock[key][k] for k in ('token_ids','text')),prompt_tokens=len(prompt),generated_tokens=len(choice['token_ids']))
        grades.append(grade);previous[key]=choice
        if not passed or not repeat_exact:assert call==len(requests)==len(responses)
    if len(responses)==15:assert all(r['public_grader_passed'] and r['repeat_exact'] for r in grades[:14])
    recorded=folder/'grades.json'
    if recorded.exists():assert json.loads(recorded.read_text())==grades
    return dict(requests=len(requests),responses=len(responses),grades=grades,short_prefix_passed=len(grades)>=14 and all(r['public_grader_passed'] and r['repeat_exact'] for r in grades[:14]),long_context_passed=len(grades)==15 and grades[-1]['public_grader_passed'])


def audit():
    version='v2';job=ROOT/('benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-single5090-native-fit-20261018-'+version)
    if not (job/'receipt.json').exists():print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text());specpath=HERE/('singleton_fit_spec_'+version+'.json');assert sha(specpath)==manifest['source_sha256'][str(specpath)]
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    spec=json.loads(specpath.read_text());work=Path(spec['work']);folder=work/'quality';report=dict(closed=True,receipt=receipt,singleton_fit_screen_passed=False,source_archives_verified=True,full_quality_qualified=False,sustained_50pct_qualified=False)
    if folder.exists():
        report.update(regrade(spec,folder));observations={}
        for path in folder.glob('worker_*.json'):
            reply=json.loads(path.read_text());assert len(reply['results'])==1;row=reply['results'][0];observations[path.stem]=row
        report['loaded_worker_observations']=observations
        report['complete_model_allocation_observed']=bool(observations) and all(row['actual_layer_indices']==list(range(60)) and row['GPU_UUID']==spec['gpu_uuid'] for row in observations.values())
        result=folder/'result.json'
        if result.exists():
            summary=json.loads(result.read_text());assert all(summary[k]==report[k] for k in ('responses','grades','short_prefix_passed','long_context_passed'))
            for row in observations.values():
                assert (row['parallel'],row['start_layer'],row['end_layer'],row['model_dtype'],row['KV_dtype'])==([1,1,1],0,60,'torch.bfloat16','auto')
                assert (row['max_model_len'],row['max_num_seqs'],row['max_num_batched_tokens'],row['gpu_memory_utilization'])==(32768,1,2048,.9)
                assert row['full_attention_indices']==list(range(5,60,6)) and row['tied_head_embedding_weight'] is True
                assert row['use_v2_model_runner'] is True and row['async_scheduling'] is True and row['max_concurrent_batches']==2
                assert row['compiler_policy']==dict(deterministic=False,batch_invariant=False,vllm_batch_invariant=False)
            assert set(observations)=={'worker_before','worker_after'}
            for path in folder.glob('*.metrics.json'):
                value=json.loads(path.read_text());parsed=parse_metrics(value['raw']);assert value['metrics']==parsed
                counts=[v for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{')];assert counts and all(v==0 for v in counts)
            with (work/'boards.csv').open() as stream:boards=list(csv.DictReader(stream))
            assert {row['uuid'] for row in boards}=={spec['gpu_uuid']}
            assert min(float(row['monotonic_seconds']) for row in boards)<summary['quality_start_monotonic']<summary['quality_end_monotonic']<max(float(row['monotonic_seconds']) for row in boards)
            report['board_observations']=dict(rows=len(boards),GPU_UUID=spec['gpu_uuid'],quality_interval_bracketed=True,maximum_sampled_VRAM_bytes=max(int(row['vram_used_bytes']) for row in boards if row['vram_used_bytes']),maximum_temperature_C=max(float(row['temperature_c']) for row in boards if row['temperature_c']),scope='One leased board; raw sampled power/energy/PCIe retained. No isolated six-GPU performance or DRAM claim.')
            report['singleton_fit_screen_passed']=receipt['exit_code']==0 and report['short_prefix_passed'] and report['long_context_passed'] and report['complete_model_allocation_observed']
    if receipt['exit_code']!=0:
        report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-16:]);log=(job/'worker/server.log').read_text()
        report['native_server_log_tail']='\n'.join(log.splitlines()[-25:])
        report['native_memory_error_observed']=any(text in log for text in ('CUDA out of memory','No available memory for the cache blocks','To serve at least one request with the models max seq len'))
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain'];destination=HERE.parent/('singleton_fit_'+version)
    retain(job,destination/'queue')
    if work.exists():retain(work,destination/'run')
    report['source_sha256']={str(Path(__file__).resolve()):sha(Path(__file__).resolve())};save(HERE/('singleton_fit_closed_audit_'+version+'.json'),report)
    print(json.dumps(dict(closed=True,screen_passed=report['singleton_fit_screen_passed'],responses=report.get('responses'),short_prefix=report.get('short_prefix_passed'),long_context=report.get('long_context_passed'),memory_error=report.get('native_memory_error_observed'))))


if __name__=='__main__':audit()
