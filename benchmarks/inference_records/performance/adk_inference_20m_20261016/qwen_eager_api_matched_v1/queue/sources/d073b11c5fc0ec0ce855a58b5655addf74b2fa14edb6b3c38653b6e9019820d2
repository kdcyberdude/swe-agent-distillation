"""Fixed-work native/Mirage/native replay before broad functional evaluation."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from inference_mirage_probe import sha


def equality(left,right):
    # Preserve the original token/top-five/5e-4 screen; no relaxed threshold.
    rows=[]
    for a,b in zip(left,right,strict=True):
        errors=[abs(x[k]-y[k]) for x,y in zip(a['logprobs'],b['logprobs']) for k in x.keys()&y.keys()]
        same=a['token_ids']==b['token_ids']
        sets=all(x.keys()==y.keys() for x,y in zip(a['logprobs'],b['logprobs']))
        finite=all(math.isfinite(v) for r in (a,b) for step in r['logprobs'] for v in step.values())
        complete=all(len(r['logprobs'])==len(r['token_ids']) for r in (a,b))
        error=max(errors,default=None)
        rows.append(dict(tokens_identical=same,topk_sets_identical=sets,max_common_logprob_error=error,
            passed=finite and complete and same and sets and error is not None and error<=.0005))
    return rows


def settings(spec):
    from inference_qwen import engine_config
    result=engine_config(spec['qwen'],1,6)
    result.update(enable_prefix_caching=True,enforce_eager=True,async_scheduling=True,
        compilation_config=dict(mode=0,cudagraph_mode=0),mamba_ssm_cache_dtype='float32',mamba_cache_mode='align',
        worker_cls='inference_mirage_quality_worker.QwenMirageQualityWorker')
    return result


def selector(llm,enabled):
    rows=llm.collective_rpc('mirage_quality_set',args=(enabled,))
    if (len(rows)!=6 or len({r['uuid'] for r in rows})!=6 or
            any(r['enabled'] is not enabled or r['worker_class']!='QwenMirageQualityWorker' for r in rows)):
        raise ValueError('Require effective eager selector state from all six actual workers')
    return {r['uuid']:r['hits'] for r in rows}


def counter_delta(before,after):
    if before.keys()!=after.keys() or any(before[u].keys()!=after[u].keys() for u in before):
        raise ValueError('Quality bindings changed')
    delta={u:{k:after[u][k]-value for k,value in before[u].items()} for u in before}
    if any(value<0 for row in delta.values() for value in row.values()):raise ValueError('Device counter reset')
    return {u:sum(row.values()) for u,row in delta.items()}


def child(args,spec):
    if os.environ['CUDA_VISIBLE_DEVICES'].split(',')!=spec['serving_gpu_uuids']:
        raise ValueError('Preserve original six-GPU serving order')
    os.environ.update(TMPDIR='/out/ipc',VLLM_RPC_BASE_PATH='/out/ipc',VLLM_ENABLE_V1_MULTIPROCESSING='0',
        VLLM_WORKER_MULTIPROC_METHOD='spawn',ADK_MIRAGE_SPEC='/mirage/spec.json',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1',
        CUDA_CACHE_PATH='/out/cache/cuda',HF_HOME='/out/cache/hf',XDG_CACHE_HOME='/out/cache/xdg',
        TORCH_EXTENSIONS_DIR='/out/cache/extensions')
    Path('/out/ipc').mkdir()
    for key in ('VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE'):
        os.environ[key]='/out/cache/'+key
    from vllm import LLM,SamplingParams
    from inference_bench import serialize,write
    from inference_qwen import CHAT_TEMPLATE_KWARGS,mtp_delta,validate_reasoning
    data_path=Path(spec['data'])
    if sha(data_path)!=spec['data_sha256']:raise ValueError('Frozen xhigh actor histories changed')
    data=json.loads(data_path.read_text());validate_reasoning(spec['qwen'])
    if data['chat_template_kwargs']!=CHAT_TEMPLATE_KWARGS or len(data['sessions'])!=6:
        raise ValueError('Use the frozen six xhigh actor histories')
    config=settings(spec);write(args.output/'provenance.json',dict(config=config,spec=spec,
        scope='Same eager engine and original FP8/MTP4/xhigh/FP32SSM/BF16KV. Original serving GPU order. Each session admitted alone to exercise target M5 kernels. Fixed128-token replay, not natural task-quality or production CUDA-graph timing.'))
    llm=LLM(**config)
    write(args.output/'before.json',llm.collective_rpc('mirage_report',args=('/out/before',)))
    policies=[('greedy42',dict(temperature=0,seed=42))]+[(f'sampled{seed}',dict(temperature=1.,top_p=.95,
        top_k=20,min_p=0.,presence_penalty=0.,repetition_penalty=1.,seed=seed)) for seed in (42,43)]
    records={};comparisons=[]
    with (args.output/'requests.jsonl').open('w') as calls:
        for label,policy in policies:
            for phase,enabled in (('native_before',False),('mirage',True),('native_after',False)):
                before_hits=selector(llm,enabled)
                if not llm.reset_prefix_cache():raise ValueError('Separate replay phases with a real cache reset')
                results=[];began=time.monotonic();metrics_before=[asdict(m) for m in llm.get_metrics()]
                for turn in range(3):
                    for index,session in enumerate(data['sessions']):
                        item=dict(prompt_token_ids=session['turns'][turn]['prompt_token_ids'])
                        calls.write(json.dumps(dict(policy=label,phase=phase,session=index,turn=turn,prompt=item,sampling=policy))+'\n');calls.flush()
                        replies=llm.generate([item],SamplingParams(**policy,max_tokens=128,min_tokens=128,
                            ignore_eos=True,logprobs=5),use_tqdm=False)
                        result=serialize(replies[0])
                        if len(replies)!=1 or len(result['token_ids'])!=128 or result['metrics'] is None or result['metrics']['is_corrupted']:
                            raise ValueError('Require complete finite fixed-work replies')
                        result['cached_tokens']=replies[0].num_cached_tokens
                        results.append(result)
                        write(args.output/f'{label}.{phase}.{turn}.{index}.json',result)
                elapsed=time.monotonic()-began;metrics_after=[asdict(m) for m in llm.get_metrics()]
                delta=counter_delta(before_hits,selector(llm,enabled))
                if enabled and any(value<=0 for value in delta.values()) or not enabled and any(delta.values()):
                    raise ValueError('Native must stay native and every candidate pipeline stage must execute Mirage')
                row=dict(replies=results,wall_seconds=elapsed,device_counter_delta=delta,mtp=mtp_delta(metrics_before,metrics_after),
                    preemptions=sum(r['metrics']['num_preemptions'] for r in results))
                records[label,phase]=row;write(args.output/f'{label}.{phase}.summary.json',{k:v for k,v in row.items() if k!='replies'})
            for phase in ('mirage','native_after'):
                a,b=records[label,'native_before'],records[label,phase];pairs=equality(a['replies'],b['replies'])
                passed=(all(p['passed'] for p in pairs) and a['preemptions']==b['preemptions']==0 and
                    [r['cached_tokens'] for r in a['replies']]==[r['cached_tokens'] for r in b['replies']])
                comparisons.append(dict(policy=label,phase=phase,pairs=pairs,passed=passed,
                    same_work_eager_time_ratio=a['wall_seconds']/b['wall_seconds'] if passed else None))
                write(args.output/'comparisons.json',comparisons)
            if not all(r['passed'] for r in comparisons):
                write(args.output/'actual_inputs.json',llm.collective_rpc('mirage_report',args=('/out/actual_inputs','1')))
                write(args.output/'completion.json',dict(completed=False,promoted=False,paired_frozen_screen_passed=False,
                    stopped_after_policy=label,scope='Frozen equality failed; remaining policies not run. Partial outputs/controls retained.'))
                raise ValueError('Frozen paired replay equality failed; stop before more costly evaluation')
            comparisons[-2]['conservative_native_bracket_ratio']=min(records[label,'native_before']['wall_seconds'],
                records[label,'native_after']['wall_seconds'])/records[label,'mirage']['wall_seconds']
            write(args.output/'comparisons.json',comparisons)
    write(args.output/'actual_inputs.json',llm.collective_rpc('mirage_report',args=('/out/actual_inputs','1')))
    passed=all(r['passed'] for r in comparisons)
    write(args.output/'completion.json',dict(completed=True,promoted=False,requests=162,
        chat_template_kwargs=CHAT_TEMPLATE_KWARGS,paired_frozen_screen_passed=passed,
        scope='Native/Mirage/native token/top5/logprob screen with real execution counters. Different engine mode from production. Fixed output work does not replace the full natural-stop functional corpus.'))
    if not passed:raise ValueError('Frozen paired replay equality failed; no quality promotion')


def parent(args,spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['gpu_uuids']:raise ValueError('Reserve all0–5/exclude6')
    from inference_adk_qwen_campaign import verify_model
    identity=verify_model(spec['native_spec'])
    for key in ('first_mirage_readout','first_mirage_admission'):
        if sha(Path(spec[key]))!=spec[key+'_sha256']:raise ValueError('Completed actual model gate changed')
    readout=json.loads(Path(spec['first_mirage_readout']).read_text())
    admission=json.loads(Path(spec['first_mirage_admission']).read_text())
    if not readout['valid_20minute_workload'] or not readout['hardware']['all_six_DRAM_PCIe_coverage_passed'] or not admission['passed']:
        raise ValueError('Complete the actual model/counter/numerical gate first')
    for name,digest in spec['frozen_sha256'].items():
        if sha(Path(spec['frozen'])/name)!=digest:raise ValueError('Frozen causal source changed')
    for name,digest in spec['bundle_sha256'].items():
        if sha(Path(spec['bundle'])/name)!=digest:raise ValueError('Frozen runtime changed')
    args.output.mkdir(parents=True,exist_ok=False);name='adk-mirage-causal-'+uuid.uuid4().hex[:10]
    (args.output/'model_preflight.json').write_text(json.dumps(identity,indent=2)+'\n')
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','16g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']),'-e','OMP_NUM_THREADS=1',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/mirage:/reproduction/benchmarks/training_perf']
    mounts=[(spec['frozen'],'/reproduction/benchmarks/training_perf',True),(spec['bundle'],'/mirage',True),
        (str(args.spec.resolve()),'/spec.json',True),(str(args.output.resolve()),'/out',False)]
    for key in ('model','qualification_contract','prepare_completion'):
        mounts.append((spec['qwen'][key],spec['qwen'][key],True))
    mounts.append((spec['data'],spec['data'],True))
    for source,target,ro in mounts:command+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if ro else '')]
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=15s','3450s','/usr/bin/python3',
        '/reproduction/benchmarks/training_perf/inference_mirage_qwen_causal.py','--child','--spec','/spec.json','--output','/out']
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n')
    def terminated(signum,frame):raise SystemExit(128+signum)
    previous=signal.signal(signal.SIGTERM,terminated)
    try:subprocess.run(command,check=True,timeout=3480)
    finally:
        subprocess.run(['docker','rm','-f',name],check=False,timeout=30,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--child',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text());child(args,spec) if args.child else parent(args,spec)
