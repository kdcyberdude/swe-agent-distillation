"""Compare actual loaded parameters and the native final-head boundary."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
from urllib.request import Request,urlopen

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_qwen_campaign_10m import verify_model
from inference_adk_qwen_matched import metric_delta
from inference_adk_request_screen import matched,post,sha


def boundary_comparison(left,right):
    if left.keys()!=right.keys() or len(left)!=6:raise ValueError('Require all six matched native workers')
    changed=[];heads=[]
    for uuid,a in left.items():
        b=right[uuid]
        if (a['rank'],a['arch'])!=(b['rank'],b['arch']):raise ValueError('Changed native placement')
        if a['parameters'].keys()!=b['parameters'].keys():raise ValueError('Changed native parameter inventory')
        changed += [dict(uuid=uuid,name=name) for name,value in a['parameters'].items() if value!=b['parameters'][name]]
        if a['head'] is not None:
            if b['head'] is None:raise ValueError('Missing second native head')
            heads.append((a['head'],b['head']))
    if len(heads)!=1:raise ValueError('Require one native output-stage snapshot')
    a,b=heads[0];hidden_equal=a['hidden_sha256']==b['hidden_sha256'];logits_equal=a['logits_sha256']==b['logits_sha256']
    boundary=('loaded_parameters' if changed else 'before_final_head' if not hidden_equal else
        'final_head' if not logits_equal else 'after_final_head_or_no_difference')
    return dict(changed_parameters=changed,hidden_identical=hidden_equal,logits_identical=logits_equal,
        earliest_observed_boundary=boundary,promoted=False,
        scope='Boundary localization only, not an internal numerical root cause. Requires passive-copy within-engine output check and six matching placements. No performance/full quality claim.')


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
    def count(values):return sum(v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{'))
    if count(final)!=count(before):raise ValueError('Preempted native boundary diagnostic')
    result=dict(diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,promoted=False,
        passive_capture_output_screen_passed=matched([control],[captured]),mtp=mtp,measured_minutes=(clock()-start)/60,
        scope='Original native FP8/MTP4/xhigh/FP32SSM/BF16KV. Fixed original cold4K turnzero prompt. Real head clones occur after original output computation; raw metrics and post-request loaded-parameter hashes retained. No Mirage or performance/full quality claim.')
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
        phases[phase]={r['uuid']:r for r in [json.loads(p.read_text()) for p in (directory/'workers').glob('gpu-*/report.json')]}
    result=boundary_comparison(phases['native_before'],phases['native_after']);result['passive_capture_both_engines_passed']=passed
    if not passed:result['earliest_observed_boundary']='unqualified_capture_changed_outputs'
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
