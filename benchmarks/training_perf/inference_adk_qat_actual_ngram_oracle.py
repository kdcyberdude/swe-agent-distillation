"""CPU integer replay of the installed GPU ngram matcher on frozen ADK calls."""
import argparse
import ast
import hashlib
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import time

from inference_adk_qat_attention_probe import IMAGE, sha

NATIVE_SHA='6b304fb5a2b7a2e4b6ac05c90c49d228975a7b1f7d566dc1445f048992163b72'


def select(run, begin, end):
    chosen=defaultdict(list);seen=set()
    for folder in ('episodes','prior_attempts'):
        for path in (run/folder).rglob('provider_calls.jsonl'):
            route=json.loads((path.parent/'model_route.jsonl').read_text().splitlines()[0])
            rank=route['data_parallel_rank'];starts={}
            if rank!=int.from_bytes(hashlib.sha256(route['instance_id'].encode()).digest()[:4],'little')%6:
                raise ValueError('Original task affinity changed')
            for line in path.read_text().splitlines():
                row=json.loads(line)
                if row['type']=='start':starts[row['call_id']]=row
                elif row['type']=='finish' and row.get('token_trace_valid'):
                    start=starts[row['call_id']]
                    if (start['call_kind']!='actor' or start['model_started_ns']/1e9<begin
                            or row['finished_ns']/1e9>end or len(row['output_token_ids'])<2):continue
                    prompt,target=row['prompt_token_ids'],row['output_token_ids']
                    key=route['instance_id'],row['call_id']
                    if key in seen:raise ValueError('Duplicate original actor call')
                    seen.add(key)
                    if (len(prompt)!=start['prompt_tokens'] or len(prompt)!=row['usage']['prompt_tokens']
                            or len(target)!=row['usage']['completion_tokens'] or len(prompt)+len(target)>32768):
                        raise ValueError('Invalid original token metadata')
                    record=dict(instance_id=route['instance_id'],rank=rank,call_id=row['call_id'],
                        before_ns=start['model_started_ns'],after_ns=row['finished_ns'],
                        source_provider_file=str(path),prompt_token_ids=prompt,output_token_ids=target)
                    chosen[rank].append(record)
                    chosen[rank].sort(key=lambda r:(r['before_ns'],r['call_id']))
                    del chosen[rank][10:]
    if set(chosen)!=set(range(6)) or any(len(rows)!=10 for rows in chosen.values()):
        raise ValueError('Require ten complete measured actor calls per original replica')
    return [row for rank in sorted(chosen) for row in chosen[rank]]


def worker(spec, output):
    import torch
    native=Path('/usr/local/lib/python3.12/dist-packages/vllm/v1/spec_decode/ngram_proposer_gpu.py')
    if sha(native)!=NATIVE_SHA:raise ValueError('Installed native GPU matcher changed')
    tree=ast.parse(native.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NgramGPUKernel')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_find_first_and_extract_all_n_parallel')
    scope=dict(torch=torch)
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(native),'exec'),scope)
    matcher=scope[method.name]
    def propose(history):
        ids=torch.full((1,max(5,len(history))),-1,dtype=torch.int32)
        ids[0,:len(history)]=torch.tensor(history,dtype=torch.int32)
        result=matcher(None,ids,torch.tensor([len(history)],dtype=torch.int32),2,5,4)[0].tolist()
        return [token for token in result if token!=-1]
    assert propose([1,2,3,4,1,2])==[3,4,1,2]
    assert propose([1,2,3])==[]
    assert propose([1,2,1,2])==[1,2]
    records=select(Path('/run'),spec['begin'],spec['end'])
    sources={r['source_provider_file']:sha(Path(r['source_provider_file'])) for r in records}
    with (output/'corpus.jsonl').open('x') as stream:
        for record in records:stream.write(json.dumps(record)+'\n')
    counts=Counter();per_call=[];began=time.monotonic()
    for row in records:
        prompt,target=row['prompt_token_ids'],row['output_token_ids'];offset=1;stats=Counter()
        while offset<len(target):
            if time.monotonic()-began>180:raise TimeoutError('Bounded CPU matcher replay exceeded180s')
            draft=propose(prompt+target[:offset]);accepted=0
            for proposed,actual in zip(draft,target[offset:]):
                if proposed!=actual:break
                accepted+=1
            advance=min(accepted+1,len(target)-offset)
            stats['modeled_decode_passes']+=1;stats['proposed_tokens']+=len(draft)
            stats['accepted_draft_tokens']+=accepted;stats['terminal_bonus_omitted']+=accepted+1-advance
            stats[f'accepted_prefix_{accepted}']+=1;offset+=advance
        stats['baseline_decode_passes']=len(target)-1
        assert stats['baseline_decode_passes']==stats['modeled_decode_passes']+stats['accepted_draft_tokens']-stats['terminal_bonus_omitted']
        counts.update(stats)
        per_call.append(dict(instance_id=row['instance_id'],rank=row['rank'],call_id=row['call_id'],
            prompt_tokens=len(prompt),output_tokens=len(target),**stats))
    assert not torch.cuda.is_initialized()
    result=dict(native_source_sha256=NATIVE_SHA,controls_passed=3,selected_calls=len(records),
        selection='First ten fully enclosed measured long actor calls per original replica, output length>=2. '
        'Only provider metadata and original model routes are read; no grader/reference data.',
        policy=dict(method='ngram_gpu',prompt_lookup_min=2,prompt_lookup_max=5,num_speculative_tokens=4),
        totals=dict(counts),target_tokens_per_modeled_decode_pass=counts['baseline_decode_passes']/counts['modeled_decode_passes'],
        original_provider_files_sha256=sources,corpus_sha256=sha(output/'corpus.jsonl'),per_call=per_call,
        algorithm_seconds=time.monotonic()-began,GPU_kernels_executed=False,
        scope='Exact installed GPU matcher integer function executed on CPU. Each proposal sees only original '
        'prompt and already generated prefix; future target tokens score proposals only. Conditional frozen-trajectory '
        'token matches are not native rejection-sampler outcomes, a speedup forecast, task accuracy or useful MFU. '
        'Extra verification work, GPU compilation/padding, scheduling and sampling-numeric effects are excluded.')
    (output/'readout.json').write_text(json.dumps(result,indent=2)+'\n')


def run(spec_path, output):
    spec=json.loads(spec_path.read_text());output=output.resolve()
    if not output.is_relative_to('/alex/gemma_swe_artifacts'):raise ValueError('Keep generated evidence on Alex')
    output.mkdir(parents=True,exist_ok=False);name='gemma-qat-actual-ngram-'+str(os.getpid())
    command=['docker','run','--rm','--name',name,'--network','none','--cpus','2',
        '--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '--memory','4g','--memory-swap','4g','--env','NVIDIA_VISIBLE_DEVICES=void','--env','CUDA_VISIBLE_DEVICES=',
        '--env','OMP_NUM_THREADS=2','--env','OPENBLAS_NUM_THREADS=2','--env','PYTHONDONTWRITEBYTECODE=1',
        '--env','PYTHONPATH=/code','--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount',f'type=bind,src={spec["run"]},dst=/run,readonly',
        '--mount',f'type=bind,src={spec_path.resolve()},dst=/spec.json,readonly',
        '--mount',f'type=bind,src={output},dst=/out','--entrypoint','/usr/bin/python3',IMAGE,
        '/code/'+Path(__file__).name,'--worker','--spec','/spec.json','--output','/out']
    (output/'launch.json').write_text(json.dumps(command,indent=2)+'\n')
    try:
        with (output/'operation.log').open('x') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=210,check=True)
    finally:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:worker(json.loads(args.spec.read_text()),args.output)
    else:run(args.spec,args.output)
