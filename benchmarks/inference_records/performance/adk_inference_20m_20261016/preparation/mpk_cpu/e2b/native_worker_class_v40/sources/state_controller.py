"""Snapshot the reproducing E2B MP0 control after its known case85 response."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import uuid

import inference_e2b_offline_batch_control as original
from inference_bench import serialize,sha,write


def worker(args,data):
    original.validate_inputs(data)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=original.UUID:raise ValueError('Require the original physical GPU1')
    args.output.mkdir(parents=True,exist_ok=True)
    if any(p.name!='cache' for p in args.output.iterdir()):raise ValueError('Never reuse previous model records')
    ipc=args.output/'ipc';ipc.mkdir()
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING='0',TMPDIR=str(ipc),VLLM_RPC_BASE_PATH=str(ipc),
        VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
        ADK_NATIVE_IDENTITY_DIR=str(args.output/'identity'),ADK_NATIVE_STATE_DIR=str(args.output/'state'))
    for key in ['VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE','CUDA_CACHE_PATH']:
        os.environ[key]=str(args.output/'cache'/key)
    from vllm import LLM,SamplingParams
    config=copy.deepcopy(data['config']);config['worker_extension_cls']='inference_e2b_native_state.E2BNativeStateProbe'
    if os.environ['E2B_NATIVE_CLASS_MODE']=='passthrough':
        config['worker_cls']='native_worker.PassthroughWorker'
    llm=LLM(**config);target=None;calls=0;count=0
    with (args.output/'requests.jsonl').open('w') as requests,(args.output/'outputs.jsonl').open('w') as outputs:
        for group in [data['requests']]+[[r] for r in data['requests'][:3]]:
            calls+=1;phase='batch_before' if calls==1 else 'serial_first';prompts=[dict(prompt_token_ids=r['prompt_token_ids']) for r in group]
            requests.write(json.dumps(dict(call=calls,phase=phase,indices=[r['index'] for r in group],prompts=prompts,
                sampling=dict(temperature=0.,max_tokens=512,seed=None,logprobs=None)))+'\n');requests.flush()
            replies=llm.generate(prompts,SamplingParams(temperature=0.,max_tokens=512),use_tqdm=False)
            if len(replies)!=len(group):raise ValueError('Missing native control reply')
            for request,reply in zip(group,replies,strict=True):
                row=serialize(reply)
                if (list(reply.prompt_token_ids)!=request['prompt_token_ids'] or not row['token_ids'] or len(row['token_ids'])>512 or
                        row['finish_reason'] not in ('stop','length') or row['metrics'] is None or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']):
                    raise ValueError('Changed actual native prompt work, output or preemption')
                outputs.write(json.dumps(dict(call=calls,phase=phase,dataset=request['dataset'],index=request['index'],
                    actual_prompt_token_ids=list(reply.prompt_token_ids),**row))+'\n');outputs.flush();count+=1
                if calls==4:
                    if request['index']!=85:raise ValueError('Preserve the original first nine control responses')
                    target=request['prompt_token_ids'],row['token_ids']
    if count!=9 or target is None:raise ValueError('Incomplete original nine-response prefix')
    reports=llm.collective_rpc('e2b_native_state',args=(original.UUID,*target))
    if len(reports)!=1 or reports[0]['uuid']!=original.UUID or reports[0]['skipped']:
        raise ValueError('Require actual loaded-state capture on original GPU1')
    write(args.output/'completion.json',dict(completed=True,promoted=False,model_responses=count,full_quality_qualified=False,
        worker_state=reports[0],config=config,scope='First originalB6 plus firstthree originalB1 controls only, including case85; originalnatural512/temp0/seedNone. Newread-only snapshot afterall9 responses, no native methodoverride. Independentresponse reproduction/state audit required; no APIquality/speed/fullcorpus claim.'))


def run(args,spec):
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=UUIDS:raise ValueError('Reserve original physical0–5, exclude6')
    control=Path(spec['control_spec']);input_path=Path(spec['input']);bundle=Path(spec['bundle'])
    if sha(control)!=spec['control_spec_sha256'] or sha(input_path)!=spec['input_sha256']:raise ValueError('Original native control changed')
    data=json.loads(input_path.read_text());original.validate_inputs(data)
    prior=Path(spec['closed_control_audit'])
    if sha(prior)!=spec['closed_control_audit_sha256'] or not json.loads(prior.read_text())['completed']:
        raise ValueError('Require the independently closed original native control')
    for name,digest in spec['files_sha256'].items():
        if sha(bundle/name)!=digest:raise ValueError('Read-only probe source changed')
    seed=Path(spec['cache_seed']);manifest=seed/'manifest.json'
    if sha(manifest)!=spec['cache_manifest_sha256']:raise ValueError('Closed native cache manifest changed')
    cache=json.loads(manifest.read_text())
    if cache['image_id']!=spec['image_id'] or cache['closed_control_audit_sha256']!=spec['closed_control_audit_sha256']:
        raise ValueError('Reuse only this exact native control cache')
    args.output.mkdir(parents=True,exist_ok=False)
    import shutil
    for row in cache['files']:
        relative=Path(row['relative'])
        if relative.parts[0]!='cache' or '..' in relative.parts:raise ValueError('Cache path must stay inside the private generation directory')
        source=seed/relative
        if source.stat().st_size!=row['bytes'] or sha(source)!=row['sha256']:raise ValueError('Closed compiler bytes changed')
        target=args.output/'generation'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    name='e2b-state-control-'+uuid.uuid4().hex[:10]
    command=['docker','run','--rm','--name',name,'--gpus','"device=1"','--cpus','8','--memory','32g','--shm-size','8g',
        '-e','CUDA_VISIBLE_DEVICES='+original.UUID,'-e','PYTHONDONTWRITEBYTECODE=1','-e','OMP_NUM_THREADS=1']
    for src,dst,readonly in [(bundle,'/reproduction/benchmarks/training_perf',True),(input_path,'/inputs.json',True),
            (args.output.resolve(),'/out',False),(Path(data['config']['model']),data['config']['model'],True)]:
        command+=['--mount',f'type=bind,source={src},target={dst}'+(',readonly' if readonly else '')]
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=15s','270s','/usr/bin/python3',
        '/reproduction/benchmarks/training_perf/inference_e2b_state_control.py','worker','--input','/inputs.json','--output','/out/generation']
    write(args.output/'launch.json',dict(command=command,spec=spec))
    def stop(signum,frame):raise SystemExit(128+signum)
    previous=signal.signal(signal.SIGTERM,stop)
    try:subprocess.run(command,timeout=300,check=True)
    finally:
        subprocess.run(['docker','rm','-f',name],timeout=20,check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['run','worker']);parser.add_argument('--spec',type=Path);parser.add_argument('--input',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();(run if args.mode=='run' else worker)(args,json.loads((args.spec if args.mode=='run' else args.input).read_text()))
