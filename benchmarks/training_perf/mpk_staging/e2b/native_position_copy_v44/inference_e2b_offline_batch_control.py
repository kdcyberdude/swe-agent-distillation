"""Same-engine MP0 B6/B1/B6/B1 diagnostic for the retained native case85 loss."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from inference_bench import serialize,sha,write

INDICES=[73,79,85,91,97,103]
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'


def validate_inputs(data):
    expected=dict(dtype='bfloat16',kv_cache_dtype='auto',max_model_len=32768,max_num_seqs=6,
        max_num_batched_tokens=2048,gpu_memory_utilization=.8,language_model_only=True,
        enable_prefix_caching=False,seed=42,disable_log_stats=False,tensor_parallel_size=1,
        pipeline_parallel_size=1,kv_sharing_fast_prefill=False)
    config=dict(data['config']);model=config.pop('model')
    if (config!=expected or Path(model).name!='gemma-4-E2B-it' or data['gpu_uuid']!=UUID or
            [r['index'] for r in data['requests']]!=INDICES or any(r['dataset']!='gsm8k' or
            not r['prompt_token_ids'] or len(r['prompt_token_ids'])+512>32768 for r in data['requests'])):
        raise ValueError('Preserve the original six companions/configuration and physical GPU1')


def identity(worker):
    import torch
    device=torch.cuda.current_device();p=torch.cuda.get_device_properties(device)
    return dict(uuid=str(p.uuid),device=device,worker_class=type(worker).__name__)


def generate(llm,data,output):
    from vllm import SamplingParams
    rows=data['requests'];calls=0;count=0
    with (output/'requests.jsonl').open('w') as requests,(output/'outputs.jsonl').open('w') as outputs:
        for phase,batched in [('batch_before',True),('serial_first',False),('batch_after',True),('serial_repeat',False)]:
            groups=[rows] if batched else [[r] for r in rows];began=time.monotonic()
            for group in groups:
                calls+=1;prompts=[dict(prompt_token_ids=r['prompt_token_ids']) for r in group]
                requests.write(json.dumps(dict(call=calls,phase=phase,indices=[r['index'] for r in group],prompts=prompts,
                    sampling=dict(temperature=0.,max_tokens=512,seed=None,logprobs=None)))+'\n');requests.flush()
                before=time.monotonic_ns();replies=llm.generate(prompts,SamplingParams(temperature=0.,max_tokens=512),use_tqdm=False);after=time.monotonic_ns()
                if len(replies)!=len(group):raise ValueError('Missing original companion response')
                for request,reply in zip(group,replies,strict=True):
                    row=serialize(reply)
                    if (list(reply.prompt_token_ids)!=request['prompt_token_ids'] or not row['token_ids'] or len(row['token_ids'])>512 or
                            row['finish_reason'] not in ('stop','length') or row['metrics'] is None or
                            row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']):
                        raise ValueError('Changed prompt, incomplete output or preemption')
                    outputs.write(json.dumps(dict(call=calls,phase=phase,dataset=request['dataset'],index=request['index'],
                        actual_prompt_token_ids=list(reply.prompt_token_ids),before_ns=before,after_ns=after,**row))+'\n');outputs.flush();count+=1
            write(output/(phase+'.json'),dict(wall_seconds=time.monotonic()-began))
    write(output/'completion.json',dict(completed=True,promoted=False,calls=calls,responses=count,
        full_quality_qualified=False,valid_10minute_comparison=False,
        scope='Only original six companions around case85, same offlineMP0 engine. B6/B1/B6/B1 with unchanged greedy natural512 cap/seedNone/no logprobs. Original fullreference and all earlier failures remain binding; separate CPU grading required. No speed or serving qualification.'))


def worker(args,data):
    validate_inputs(data)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID:raise ValueError('Require physical GPU1 only')
    args.output.mkdir(parents=True,exist_ok=False);ipc=args.output/'ipc';ipc.mkdir()
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0',TMPDIR=str(ipc),VLLM_RPC_BASE_PATH=str(ipc),
        VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1')
    for key in ('VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUDA_CACHE_PATH'):
        os.environ[key]=str(args.output/'cache'/key)
    from vllm import LLM
    llm=LLM(**data['config']);actual=llm.collective_rpc(identity)
    if len(actual)!=1 or actual[0]['uuid'].removeprefix('GPU-')!=UUID.removeprefix('GPU-'):raise ValueError('Actual worker differs from original physical GPU1')
    write(args.output/'provenance.json',dict(input_sha256=sha(args.input),config=data['config'],actual_workers=actual,
        multiprocessing='0',sampling=dict(temperature=0.,max_tokens=512,seed=None,logprobs=None),
        scope='Exact original configuration and original B6 companions on physical GPU1. Fresh engine; prior original batch history is not replayed. No answers/tests enter prompts.'))
    generate(llm,data,args.output)


def run(args,spec):
    from gpu_queue import UUIDS
    from inference_adk_e2b_functional import contract
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=UUIDS:raise ValueError('Reserve physical0–5; exclude6')
    reference=Path(spec['reference_contract']);source=Path(spec['input']);frozen=Path(spec['frozen'])
    if sha(reference)!=spec['reference_contract_sha256'] or sha(source)!=spec['input_sha256']:raise ValueError('Original contract changed')
    original=json.loads(reference.read_text());_,requests,_,_=contract(original);data=json.loads(source.read_text());validate_inputs(data)
    expected=sorted([r for r in requests if r['dataset']=='gsm8k' and r['index'] in INDICES],key=lambda r:r['index'])
    provenance=Path(original['reference_generation'])/'stock-gpu1/provenance.json'
    if data['requests']!=expected or data['config']!=json.loads(provenance.read_text())['config']:raise ValueError('Original prompts or offline configuration changed')
    loss=Path(spec['closed_failure'])
    if sha(loss)!=spec['closed_failure_sha256'] or json.loads(loss.read_text())['native_correct_candidate_incorrect']!=[dict(dataset='gsm8k',index=85)]:raise ValueError('Require retained independently audited case85 failure')
    for name,digest in spec['frozen_sha256'].items():
        if sha(frozen/name)!=digest:raise ValueError('Frozen control source changed')
    args.output.mkdir(parents=True,exist_ok=False);name='e2b-offline-batch-'+uuid.uuid4().hex[:10]
    command=['docker','run','--rm','--name',name,'--gpus','"device=1"','--cpus','8','--memory','32g','--shm-size','8g',
        '-e','CUDA_VISIBLE_DEVICES='+UUID,'-e','PYTHONDONTWRITEBYTECODE=1','-e','OMP_NUM_THREADS=1']
    for src,dst,readonly in [(frozen,'/reproduction/benchmarks/training_perf',True),(source,'/inputs.json',True),
            (args.output.resolve(),'/out',False),(Path(data['config']['model']),data['config']['model'],True)]:
        command+=['--mount',f'type=bind,source={src},target={dst}'+(',readonly' if readonly else '')]
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=15s','540s','/usr/bin/python3',
        '/reproduction/benchmarks/training_perf/inference_e2b_offline_batch_control.py','worker','--input','/inputs.json','--output','/out/generation']
    write(args.output/'launch.json',dict(command=command,spec=spec))
    def stop(signum,frame):raise SystemExit(128+signum)
    prior=signal.signal(signal.SIGTERM,stop)
    try:subprocess.run(command,timeout=570,check=True)
    finally:
        subprocess.run(['docker','rm','-f',name],timeout=20,check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM,prior)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('run','worker'))
    parser.add_argument('--spec',type=Path);parser.add_argument('--input',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();path=args.spec if args.mode=='run' else args.input
    {'run':run,'worker':worker}[args.mode](args,json.loads(path.read_text()))
