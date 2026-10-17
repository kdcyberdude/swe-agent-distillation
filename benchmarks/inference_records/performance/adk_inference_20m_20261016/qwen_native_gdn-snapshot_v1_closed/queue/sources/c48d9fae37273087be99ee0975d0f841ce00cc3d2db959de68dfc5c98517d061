"""Compare actual loaded parameters and the native final-head boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from urllib.request import Request,urlopen

import torch

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_qwen_campaign_10m import verify_model
from inference_adk_qwen_matched import metric_delta
from inference_adk_qwen_native_snapshot import boundary_comparison
from inference_adk_request_screen import matched,post,sha


def identify_api_row(captures,choice):
    matches=[];logs=choice['logprobs']['top_logprobs'][0]
    if len(choice['token_ids'])!=1 or not logs:raise ValueError('Require one API generated token with logprobs')
    for call,values in enumerate(captures):
        logits=values['logits'].float();scores=torch.log_softmax(logits,dim=-1)
        for row in range(logits.shape[0]):
            error=max(abs(scores[row,int(k.removeprefix('token_id:'))].item()-v) for k,v in logs.items())
            if int(logits[row].argmax())==choice['token_ids'][0] and error<=.0005:
                matches.append(dict(call=call,row=row,API_logprob_max_error=error))
    if len(matches)!=1:raise ValueError(f'Require one unique head row matching actual API token/logprobs; found{len(matches)}')
    return matches[0]


def qualify_workers(rows,directory,reply):
    output=[r for r in rows.values() if r['heads']]
    if len(output)!=1 or output[0]['rank']!=5:raise ValueError('Require one output-stage head inventory')
    worker=output[0];folder=directory/'workers'/('gpu-'+worker['uuid']);captures=[]
    for head in worker['heads']:
        values=torch.load(folder/head['file'],map_location='cpu',weights_only=True)
        for name in ('hidden','logits'):
            if hashlib.sha256(values[name].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()!=head[name+'_sha256']:
                raise ValueError('Native head tensor bytes changed')
        captures.append(values)
    selected=identify_api_row(captures,reply['choices'][0]);call,row=selected['call'],selected['row'];values=captures[call]
    for report in rows.values():report['head']=None
    worker['head']=dict(worker['heads'][call],selected_row=row,API_identity=selected,API_response_id=reply['id'])
    for name in ('hidden','logits'):
        worker['head'][name+'_sha256']=hashlib.sha256(values[name][row:row+1].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    (directory/'qualified_workers.json').write_text(json.dumps(rows,indent=2)+'\n');return selected


def screen(selected,config,directory,worker,*,clock,spec):
    root=directory/'native_snapshot';root.mkdir();port=config['port'];data=json.loads(Path(spec['data']).read_text())
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:raw=response.read().decode()
        result=parse_metrics(raw);(root/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=result),indent=2)+'\n');return result
    def rpc(method,args):
        request=Request(f'http://127.0.0.1:{port}/collective_rpc',data=json.dumps(dict(method=method,args=args,timeout=300)).encode(),headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=310) as response:reply=json.load(response)
        (root/(method+'.json')).write_text(json.dumps(reply,indent=2)+'\n')
    def execute(label,tokens):
        payload=dict(model=config['model'],prompt=data['sessions'][0]['turns'][0]['prompt_token_ids'],
            add_special_tokens=False,temperature=0.,seed=42,max_tokens=tokens,min_tokens=tokens,ignore_eos=True,
            return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        calls.write(json.dumps(dict(label=label,payload=payload))+'\n');calls.flush();reply=post(port,'v1/completions',payload)
        row=dict(label=label,reply=reply);outputs.write(json.dumps(row)+'\n');outputs.flush()
        if (len(reply['choices'])!=1 or len(reply['choices'][0].get('token_ids') or [])!=tokens or
                reply['usage']['completion_tokens']!=tokens or reply['usage']['prompt_tokens']!=len(payload['prompt'])):
            raise ValueError('Incomplete native boundary request')
        if label!='warmup' and reply['usage']['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Require cold native boundary input')
        return row
    start=clock()
    with (root/'requests.jsonl').open('w') as calls,(root/'responses.jsonl').open('w') as outputs:
        before=metrics('before_warmup');execute('warmup',128);mtp=metric_delta(before,metrics('after_warmup'))
        post(port,'reset_prefix_cache?reset_running_requests=true');control=execute('unarmed',1)
        rpc('native_snapshot_arm',[]);post(port,'reset_prefix_cache?reset_running_requests=true');captured=execute('captured',1)
        final=metrics('after_probe');rpc('native_snapshot_report',['/kaggle/working/native_snapshot/workers'])
    rows={r['uuid']:r for r in [json.loads(p.read_text()) for p in (root/'workers').glob('gpu-*/report.json')]}
    if set(rows)!={u.removeprefix('GPU-') for u in spec['serving_gpu_uuids']}:raise ValueError('Missing actual worker snapshot')
    if any(rows[u.removeprefix('GPU-')]['rank']!=i for i,u in enumerate(spec['serving_gpu_uuids'])):raise ValueError('Native pipeline order differs from explicit UUID order')
    identity=qualify_workers(rows,root,captured['reply'])
    def count(values):return sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))
    if count(final)!=count(before):raise ValueError('Preempted native boundary diagnostic')
    result=dict(diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,promoted=False,
        passive_capture_output_screen_passed=matched([control],[captured]),mtp=mtp,measured_minutes=(clock()-start)/60,
        verified_API_head_identity=identity,
        scope='Original native FP8/MTP4/xhigh/FP32SSM/BF16KV. Retain all head calls/rows and require a unique match to actual API token/logprobs before comparing engines. Raw metrics and loaded-parameter hashes retained. No Mirage or performance/full quality claim.')
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Original xhigh histories changed')
    if len(spec['serving_gpu_uuids'])!=6 or set(spec['serving_gpu_uuids'])!=set(native.UUIDS):raise ValueError('Require exactly physical0-5')
    bundle=Path(spec['snapshot_bundle'])
    for name,digest in spec['snapshot_sha256'].items():
        if sha(bundle/name)!=digest:raise ValueError('Snapshot worker changed')
    if len(set(spec['phase_ports'].values()))!=2:raise ValueError('Require distinct native startup ports')
    args.output.mkdir(parents=True,exist_ok=False);(args.output/'model-preflight.json').write_text(json.dumps(verify_model(spec),indent=2)+'\n')
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);i=command.index('--entrypoint');command[i:i]=['-v',f'{bundle}:/native_probe:ro','-e','PYTHONPATH=/native_probe','-e','VLLM_SERVER_DEV_MODE=1']
            i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);return command
        benchmark.docker_command=docker
    phases={};passed=True
    for phase in ('native_before','native_after'):
        settings=json.loads(json.dumps(spec));settings['overrides']['port']=spec['phase_ports'][phase]
        output=args.output/phase;native.run(SimpleNamespace(spec=args.spec,output=output),settings,configure=setup)
        directory=Path(json.loads((output/'campaign_location.json').read_text())['directory'])/'native_snapshot'
        passed &= json.loads((directory/'result.json').read_text())['passive_capture_output_screen_passed']
        if not passed:raise ValueError('Passive capture changed native API output; do not start another engine')
        phases[phase]=json.loads((directory/'qualified_workers.json').read_text())
    result=boundary_comparison(phases['native_before'],phases['native_after']);result['passive_capture_both_engines_passed']=passed
    if not passed:result['earliest_observed_boundary']='unqualified_capture_changed_outputs'
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
