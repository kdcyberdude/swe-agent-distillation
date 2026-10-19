"""Bounded native31B singleton memory and original natural-cap quality screen."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.request import urlopen

from inference_adk_31b_functional import choices
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import post,sha
from inference_quality import datasets,numeric_answer
from telemetry import Sampler

INDICES=(85,408,340,828,829,830,831)


def server_command(baseline):
    command=list(baseline)
    if command[:3]!=['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server']:raise ValueError('Unexpected retained native server entrypoint')
    for key,value in (('--pipeline-parallel-size','1'),('--gpu-memory-utilization','0.9'),('--max-num-seqs','1')):
        i=command.index(key);command[i+1]=value
    for key in ('--scheduler-cls','--profiler-config'):
        i=command.index(key);del command[i:i+2]
    return command+['--worker-extension-cls','inference_31b_singleton_witness.SingletonWitness']


def verify_witness(reply,spec):
    if len(reply['results'])!=1:raise ValueError('Require one loaded singleton worker')
    row=reply['results'][0]
    expected=dict(GPU_UUID=spec['gpu_uuid'],parallel=[1,1,1],start_layer=0,end_layer=60,actual_layer_indices=list(range(60)),
        full_attention_indices=list(range(5,60,6)),model_dtype='torch.bfloat16',KV_dtype='auto',max_model_len=32768,max_num_seqs=1,max_num_batched_tokens=2048,
        gpu_memory_utilization=.9,use_v2_model_runner=True,async_scheduling=True,max_concurrent_batches=2,tied_head_embedding_weight=True,compiler_policy=dict(deterministic=False,batch_invariant=False,vllm_batch_invariant=False))
    if 'emulate_precision_casts' in spec:
        expected['compiler_policy']['emulate_precision_casts']=spec['emulate_precision_casts']
    if any(row.get(k)!=v for k,v in expected.items()):raise ValueError('Actual singleton placement/precision/native policy differs')
    return row


def metrics(port,path):
    with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=10) as response:raw=response.read().decode()
    value=parse_metrics(raw);path.write_text(json.dumps(dict(raw=raw,metrics=value),indent=2)+'\n')
    counts=[v for k,v in value.items() if k.startswith('vllm:num_preemptions_total{')]
    if not counts or any(v!=0 for v in counts):raise ValueError('Require zero raw preemptions')


def screen(spec,work):
    read=lambda p:{(r['dataset'],r['index']):r for r in map(json.loads,Path(p).read_text().splitlines())}
    inputs=read(spec['reference_requests']);stock=read(spec['b1_reference']['outputs']);scores=read(spec['b1_reference']['grades']);data=datasets(spec)
    if any(scores['gsm8k',i]['passed'] is not True or not 0<len(inputs['gsm8k',i]['prompt_token_ids'])<1024 for i in INDICES):raise ValueError('Preserve the original correct sensitive prefix')
    port=spec['port'];folder=work/'quality';folder.mkdir();began=time.monotonic();results=[];previous={};stopped=False
    def witness(name):
        reply=post(port,'collective_rpc',dict(method='gemma31b_singleton_witness',timeout=30));(folder/(name+'.json')).write_text(json.dumps(reply,indent=2)+'\n');verify_witness(reply,spec)
    witness('worker_before');metrics(port,folder/'before.metrics.json')
    with (folder/'requests.jsonl').open('x') as requests,(folder/'responses.jsonl').open('x') as responses:
        def execute(kind,index,repeat):
            cap=512 if kind=='gsm8k' else 128;prompt=inputs[kind,index]['prompt_token_ids'];call=len(results)+1
            payload=dict(model=spec['model_name'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=cap,return_token_ids=True)
            requests.write(json.dumps(dict(call=call,dataset=kind,index=index,repeat=repeat,payload=payload))+'\n');requests.flush()
            before=time.monotonic_ns();reply=post(port,'v1/completions',payload)
            responses.write(json.dumps(dict(call=call,before_ns=before,after_ns=time.monotonic_ns(),reply=reply))+'\n');responses.flush()
            choice=choices(reply,[prompt],cap)[0];answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
            key=kind,index;identical=key not in previous or all(choice[k]==previous[key][k] for k in ('token_ids','text','finish_reason'))
            if scores[key]['passed'] is not True:raise ValueError('Require original-correct examples only')
            row=dict(call=call,dataset=kind,index=index,repeat=repeat,public_grader_passed=passed,repeat_exact=identical,
                original_B1_tokens_text_identical=all(choice[k]==stock[key][k] for k in ('token_ids','text')),prompt_tokens=len(prompt),generated_tokens=len(choice['token_ids']))
            results.append(row);previous[key]=choice;(folder/'grades.json').write_text(json.dumps(results,indent=2)+'\n');return passed and identical
        for repeat in (0,1):
            for index in INDICES:
                if not execute('gsm8k',index,repeat):stopped=True;break
            if stopped:break
        short_passed=len(results)==14 and not stopped
        if short_passed:
            long=inputs['retrieval',12]['prompt_token_ids']
            if len(long)!=31489 or len(long)+128>32768:raise ValueError('Preserve original useful near32K work')
            metrics(port,folder/'before_long.metrics.json')
            stopped=not execute('retrieval',12,0)
            metrics(port,folder/'after_long.metrics.json')
    metrics(port,folder/'after.metrics.json');witness('worker_after');end=time.monotonic()
    tail=wait_for_board_tail(work/'boards.csv',end,[spec['gpu_uuid']])
    result=dict(completed=True,memory_admitted=True,short_prefix_passed=short_passed,long_context_passed=len(results)==15 and not stopped,
        stopped_on_first_quality_loss=stopped,responses=len(results),grades=results,quality_start_monotonic=began,quality_end_monotonic=end,board_tail=tail,
        promoted=False,full_quality_qualified=False,sustained_50pct_qualified=False,DRAM_counters_collected=False,
        scope='Native one5090/TP1PP1/one sequence/0.9memory/QAT/BF16/32K. Original seven-call prefix twice, serial natural512/greedy42/cache0/preempt0, stop first original-correct loss or unstable repeat. Only after all14 pass, one original31489-token retrieval/natural128cap. No full1501/no-loss, isolated six-GPU speed or600s MFU qualification.')
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result


def docker_command(spec,work):
    command=['docker','run','-d','--name',spec['container'],'--gpus','device='+spec['gpu_uuid'],'--cpus','4','--memory','32g','--memory-swap','32g','--shm-size','2g','--pids-limit','1024',
        '-p',f'127.0.0.1:{spec["port"]}:8000','--mount','type=bind,src='+spec['model']+',dst=/model,readonly','--mount','type=bind,src='+spec['bundle']+',dst=/observer,readonly','--mount','type=bind,src='+str(work)+',dst=/work']
    env=dict(CUDA_VISIBLE_DEVICES=spec['gpu_uuid'],GEMMA31B_EXPECTED_UUID=spec['gpu_uuid'],PYTHONPATH='/observer',PYTHONDONTWRITEBYTECODE='1',VLLM_SERVER_DEV_MODE='1',VLLM_PP_LAYER_PARTITION='60',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MAX_JOBS='1',TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_DETERMINISTIC='0',TORCHINDUCTOR_BATCH_INVARIANT='0',VLLM_BATCH_INVARIANT='0',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR='/work/tmp',VLLM_CACHE_ROOT='/work/cache/vllm',TORCHINDUCTOR_CACHE_DIR='/work/cache/inductor',TRITON_CACHE_DIR='/work/cache/triton',CUDA_CACHE_PATH='/work/cache/cuda',XDG_CACHE_HOME='/work/cache')
    if 'emulate_precision_casts' in spec:
        env['TORCHINDUCTOR_EMULATE_PRECISION_CASTS']=str(int(spec['emulate_precision_casts']))
    for key,value in env.items():command+=['-e',key+'='+value]
    return command+['--entrypoint',spec['server_command'][0],spec['image'],*spec['server_command'][1:]]


def run(args,spec):
    from gpu_queue import UUIDS
    if spec['gpu']!=5 or spec['gpu_uuid']!=UUIDS[5] or os.environ.get('CUDA_VISIBLE_DEVICES')!=spec['gpu_uuid']:raise ValueError('Require the exact GPU5 lease')
    for name,digest in spec['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Singleton source/reference changed')
    if subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()!=spec['image_id']:raise ValueError('Native image changed')
    weight=Path(spec['model'])/'model.safetensors'
    if (weight.stat().st_size,weight.stat().st_mtime_ns)!=(spec['weight_bytes'],spec['weight_mtime_ns']):raise ValueError('Checkpoint metadata changed')
    args.output.mkdir(parents=True,exist_ok=False);work=Path(spec['work']);work.mkdir(exist_ok=False);(work/'tmp').mkdir();(work/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    command=docker_command(spec,work);(args.output/'launch_command.json').write_text(json.dumps(command,indent=2)+'\n');(args.output/'runtime_location.json').write_text(json.dumps(dict(directory=str(work)))+'\n')
    previous=signal.signal(signal.SIGTERM,lambda *a:(_ for _ in ()).throw(KeyboardInterrupt()));sampler=None
    try:
        sampler=Sampler(work/'boards.csv',[spec['gpu_uuid']]);container=subprocess.check_output(command,text=True).strip();(args.output/'container_id.txt').write_text(container+'\n');deadline=time.monotonic()+660
        while True:
            running=subprocess.check_output(['docker','inspect','-f','{{.State.Running}}',spec['container']],text=True).strip()
            if running!='true':raise RuntimeError('Singleton server exited before readiness; retain complete logs')
            try:
                with urlopen(f'http://127.0.0.1:{spec["port"]}/health',timeout=2) as response:
                    if response.status==200:break
            except OSError:pass
            if time.monotonic()>=deadline:raise TimeoutError('Bounded singleton startup')
            time.sleep(1)
        result=screen(spec,work);(args.output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    except BaseException as error:
        (args.output/'failure.json').write_text(json.dumps(dict(type=type(error).__name__,error=str(error),partial_records=str(work)),indent=2)+'\n');raise
    finally:
        with (args.output/'server.log').open('x') as log:subprocess.run(['docker','logs',spec['container']],stdout=log,stderr=subprocess.STDOUT,timeout=15)
        subprocess.run(['docker','rm','-f',spec['container']],capture_output=True,timeout=20)
        if sampler:sampler.close()
        signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
