"""One eager API engine with actual native/Mirage/native selectors and real histories."""
import argparse
import json
import math
from pathlib import Path
import time
from urllib.request import Request,urlopen

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_mirage_campaign_10m import configure as mirage_configure
from inference_adk_qwen_matched import POLICIES,compare,metric_delta,verify_model
from inference_adk_qwen_native_snapshot_v3 import seed_cache
from inference_adk_request_screen import post,sha
from inference_mirage_qwen_causal import counter_delta
from inference_qwen import CHAT_TEMPLATE_KWARGS


def phase_screen(selected,config,directory,worker,*,clock,spec):
    data=json.loads(Path(spec['data']).read_text());root=directory/'matched_screen';root.mkdir();port=config['port']
    def metrics():
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);number=len(list(root.glob('metrics-*.json')))
        (root/f'metrics-{number:02d}.json').write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n');return values
    def execute(index,turn,policy,label):
        prompt=data['sessions'][index]['turns'][turn]['prompt_token_ids']
        payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,max_tokens=128,min_tokens=128,
            ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5,**policy)
        requests.write(json.dumps(dict(policy=label,session=index,turn=turn,payload=payload))+'\n');requests.flush()
        before=time.monotonic_ns();reply=post(port,'v1/completions',payload)
        if (len(reply['choices'])!=1 or len(reply['choices'][0].get('token_ids') or [])!=128 or
                reply['usage']['completion_tokens']!=128 or reply['usage']['prompt_tokens']!=len(prompt)):
            raise ValueError('Incomplete or changed fixed-work request')
        logs=reply['choices'][0]['logprobs']['top_logprobs']
        if len(logs)!=128 or any(not math.isfinite(v) for step in logs for v in step.values()):raise ValueError('Incomplete or nonfinite logprobs')
        return dict(session=index,turn=turn,before_ns=before,after_ns=time.monotonic_ns(),reply=reply),payload
    with (root/'requests.jsonl').open('w') as requests,(root/'responses.jsonl').open('w') as outputs:
        row,_=execute(0,0,POLICIES[0][1],'warmup');outputs.write(json.dumps(dict(policy='warmup',**row))+'\n');outputs.flush()
        began=clock()
        for label,policy in POLICIES:
            post(port,'reset_prefix_cache?reset_running_requests=true');before=metrics();start=clock();rows=[]
            for turn in range(3):
                for index in range(6):
                    row,_=execute(index,turn,policy,label);rows.append(row)
                    outputs.write(json.dumps(dict(policy=label,**row))+'\n');outputs.flush()
            elapsed=clock()-start;after=metrics()
            mtp=metric_delta(before,after)
            (root/(label+'.json')).write_text(json.dumps(dict(responses=rows,wall_seconds=elapsed,mtp=mtp,
                metrics_before=before,metrics_after=after),indent=2)+'\n')
    summary=dict(diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,measured_minutes=(clock()-began)/60,
        scope='Explicit eager API mode with original FP8/MTP4/xhigh/FP32SSM/BF16KV. Fixed128-token real actor-history replay; no full functional qualification.')
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary


def screen(selected,config,directory,worker,*,clock,spec):
    root=directory/'eager_matched';root.mkdir();phases={};began=clock();execution={}
    def selector(enabled,label):
        request=Request(f'http://127.0.0.1:{config["port"]}/collective_rpc',data=json.dumps(dict(method='mirage_quality_set',args=[enabled],timeout=180)).encode(),headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=190) as response:reply=json.load(response)
        (root/(label+'.rpc.json')).write_text(json.dumps(reply,indent=2)+'\n');rows=reply['results']
        if (len(rows)!=6 or {r['uuid'] for r in rows}!={u.removeprefix('GPU-') for u in spec['serving_gpu_uuids']} or
                any(r['enabled'] is not enabled or r['worker_class']!='QwenMirageQualityWorker' for r in rows)):
            raise ValueError('Require effective original six-worker eager selector')
        for row in rows:
            if row['uuid']!=spec['serving_gpu_uuids'][row['rank']].removeprefix('GPU-'):raise ValueError('Actual pipeline order differs')
        return {r['uuid']:r['hits'] for r in rows}
    for phase,enabled in [('native_before',False),('mirage',True),('native_after',False)]:
        before=selector(enabled,phase+'_before');folder=root/phase;folder.mkdir()
        phase_screen(selected,config,folder,worker,clock=clock,spec=spec)
        delta=counter_delta(before,selector(enabled,phase+'_after'))
        if (enabled and any(v<=0 for v in delta.values()) or not enabled and any(delta.values())):
            raise ValueError('Candidate must execute on every stage; native controls must remain native')
        execution[phase]=delta;phases[phase]={name:json.loads((folder/'matched_screen'/(name+'.json')).read_text()) for name,_ in POLICIES}
    comparisons={name:compare(phases['native_before'][name],phases['mirage'][name],phases['native_after'][name]) for name,_ in POLICIES}
    passed=all(r['frozen_model_screen_passed'] for r in comparisons.values())
    result=dict(completed=True,promoted=False,diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,measured_minutes=(clock()-began)/60,
        measured_requests=162,warmup_requests=3,paired_frozen_screen_passed=passed,comparisons=comparisons,device_counter_delta=execution,
        positive_gain_in_all_policies=passed and all(r['conservative_gain']>1 for r in comparisons.values()),
        scope='Single eager API engine, actual native/Mirage/native RPC selectors; exact original FP8/MTP4/xhigh/FP32SSM/BF16KV/32K. Six real4K-26K histories x3growingturns xgreedy42/sampled42/43 xthreephases. Full tokens/top5/5e-4/cachework/zero-preemptions unchanged; every candidate stage active and nativezero. This is an eager serving comparison, not compiled-default speed or full functional/final600s evidence. Outer observer audits actual nativeBF16/F64 after request phases.')
    (root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if not passed:raise ValueError('Eager API matched screen failed frozen outputs or cache work')
    return result


def run(args,spec):
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Original xhigh histories changed')
    data=json.loads(Path(spec['data']).read_text())
    if (data['chat_template_kwargs']!=CHAT_TEMPLATE_KWARGS or len(data['sessions'])!=6 or
            any(len(s['turns'])!=3 or any(len(t['prompt_token_ids'])+128>32768 for t in s['turns']) for s in data['sessions'])):
        raise ValueError('Require original six xhigh sessions inside32K')
    flags=spec['overrides']['vllm_extra_args']
    if '--enforce-eager' not in flags or flags[flags.index('--worker-cls')+1]!='inference_mirage_quality_worker.QwenMirageQualityWorker':
        raise ValueError('Require explicit eager native/Mirage selectors')
    admission=Path(spec['fresh_native_eager'])
    if sha(admission)!=spec['fresh_native_eager_sha256'] or not json.loads(admission.read_text())['eager_fresh_engine_first_token_passed']:
        raise ValueError('Require verified fresh-native eager control first')
    admission=Path(spec['prerequisite'])
    if sha(admission)!=spec['prerequisite_sha256'] or not json.loads(admission.read_text())['paired_frozen_screen_passed']:
        raise ValueError('Require original successful eager integration')
    verify_model(spec);bundle=Path(spec['mirage']['bundle'])
    for name,digest in spec['mirage']['files_sha256'].items():
        if sha(bundle/name)!=digest:raise ValueError('Qualified Mirage bundle changed')
    seed=Path(spec['cache_seed']);manifest=seed/'manifest.json'
    if sha(manifest)!=spec['cache_manifest_sha256']:raise ValueError('Compiler seed manifest changed')
    cached=json.loads(manifest.read_text())
    if cached['image_id']!=spec['image_id']:raise ValueError('Compiler seed image differs')
    for row in cached['files']:
        path=seed/'cache'/row['relative']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Compiler seed bytes changed')
    if len(spec['serving_gpu_uuids'])!=6 or set(spec['serving_gpu_uuids'])!=set(native.UUIDS):raise ValueError('Use only physical0-5')
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec);mirage_configure(benchmark,bundle);original=benchmark.docker_command
        def docker(config,prepared,directory,name):
            seed_cache(seed,directory);command=original(config,prepared,directory,name)
            i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
