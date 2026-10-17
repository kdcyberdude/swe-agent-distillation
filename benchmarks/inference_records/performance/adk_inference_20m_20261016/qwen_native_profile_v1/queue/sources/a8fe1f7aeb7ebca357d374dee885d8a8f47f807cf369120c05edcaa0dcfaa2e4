"""Bounded native first-token repeats before further production qualification."""
import argparse
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from urllib.request import urlopen

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_qwen_campaign_10m import verify_model
from inference_adk_qwen_matched import metric_delta
from inference_adk_request_screen import matched,post,sha
from inference_qwen import CHAT_TEMPLATE_KWARGS


MODES=('production','uncached','compiled_no_graphs')


def settings_for(spec,mode):
    if mode not in MODES:raise ValueError('Unknown native diagnostic mode')
    settings=json.loads(json.dumps(spec));flags=settings['overrides']['vllm_extra_args']
    if any(flag in flags for flag in ('--worker-cls','--enforce-eager','--compilation-config','--no-enable-prefix-caching')):
        raise ValueError('Require unchanged native production defaults as the control')
    if '--enable-prefix-caching' not in flags:raise ValueError('Missing production prefix policy')
    if mode=='uncached':flags[flags.index('--enable-prefix-caching')]='--no-enable-prefix-caching'
    if mode=='compiled_no_graphs':flags+=['--compilation-config',json.dumps(dict(mode=3,cudagraph_mode=0))]
    settings['overrides']['port']=spec['phase_ports'][mode]
    return settings


def screen(selected,config,directory,worker,*,clock,spec):
    data=json.loads(Path(spec['data']).read_text());root=directory/'native_repro';root.mkdir()
    port=config['port']
    def metrics():
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:return parse_metrics(response.read().decode())
    def execute(index,repeat,tokens):
        prompt=data['sessions'][index]['turns'][0]['prompt_token_ids']
        payload=dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
            max_tokens=tokens,min_tokens=tokens,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        calls.write(json.dumps(dict(session=index,repeat=repeat,payload=payload))+'\n');calls.flush()
        before=time.monotonic_ns();reply=post(port,'v1/completions',payload)
        choice=reply['choices'][0];logs=choice['logprobs']['top_logprobs']
        if (len(reply['choices'])!=1 or len(choice.get('token_ids') or [])!=tokens or
                reply['usage']['completion_tokens']!=tokens or reply['usage']['prompt_tokens']!=len(prompt) or
                len(logs)!=tokens or any(not math.isfinite(v) for step in logs for v in step.values())):
            raise ValueError('Missing or changed fixed-work response')
        row=dict(session=index,repeat=repeat,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
        replies.write(json.dumps(row)+'\n');replies.flush();return row
    with (root/'requests.jsonl').open('w') as calls,(root/'responses.jsonl').open('w') as replies:
        before=metrics();execute(0,'warmup',128);warmup_mtp=metric_delta(before,metrics())
        baseline=metrics();repeats=[];start=clock()
        for repeat in range(3):
            rows=[]
            for index in range(6):
                post(port,'reset_prefix_cache?reset_running_requests=true')
                row=execute(index,repeat,1)
                if row['reply']['usage']['prompt_tokens_details']['cached_tokens']!=0:
                    raise ValueError('First-token diagnostic requires zero cached work')
                rows.append(row)
            repeats.append(rows)
        final=metrics()
    def preemptions(values):return sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))
    if not any(k.startswith('vllm:num_preemptions_total{') for k in baseline) or preemptions(final)!=preemptions(baseline):
        raise ValueError('Missing preemption counter or preempted diagnostic')
    result=dict(diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,promoted=False,
        within_engine_frozen_first_token_repeat_passed=all(matched(repeats[0],rows) for rows in repeats[1:]),
        warmup_mtp=warmup_mtp,measured_minutes=(clock()-start)/60,
        scope='Native original FP8/MTP4/xhigh/FP32 SSM/BF16 KV. Six original cold turn-zero histories, three first-token repeats. Full128-token warmup proves MTP4 drafting; one-token probes do not establish decode quality, speed, or MTP acceptance quality.')
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    if len(spec['serving_gpu_uuids'])!=6 or set(spec['serving_gpu_uuids'])!=set(native.UUIDS):
        raise ValueError('Serving order must contain exactly physical GPUs0-5')
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Frozen histories changed')
    data=json.loads(Path(spec['data']).read_text())
    if data['chat_template_kwargs']!=CHAT_TEMPLATE_KWARGS or len(data['sessions'])!=6:
        raise ValueError('Require all six original xhigh histories')
    if len(set(spec['phase_ports'].values()))!=len(MODES):raise ValueError('Require distinct native diagnostic ports')
    for mode in MODES:settings_for(spec,mode)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'model-preflight.json').write_text(json.dumps(verify_model(spec),indent=2)+'\n')
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    results={}
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);i=command.index('--entrypoint')
            command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1']
            i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5')
            command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids'])
            return command
        benchmark.docker_command=docker
    for mode in MODES:
        output=args.output/mode;native.run(SimpleNamespace(spec=args.spec,output=output),settings_for(spec,mode),configure=setup)
        directory=Path(json.loads((output/'campaign_location.json').read_text())['directory'])
        results[mode]=json.loads((directory/'native_repro/result.json').read_text())
    (args.output/'diagnostic.json').write_text(json.dumps(dict(completed=True,results=results,promoted=False,
        scope='One engine per mode, within-engine repeats only. Cross-mode differences do not isolate a cause from fresh-engine variation. No performance or full quality qualification.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
