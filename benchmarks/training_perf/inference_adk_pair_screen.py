"""Run only the missing 31B two-5090 branch against retained short controls."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_campaign_10m as native
from inference_adk_layout_screen_v2 import screen as layout_screen
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched,sha


PAIR=['GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-1738707b-dfa6-96df-839a-a291d4272011']


def controls(spec):
    rows={}
    for name,item in spec['retained_controls'].items():
        for path,digest in item['source_sha256'].items():
            if sha(Path(path))!=digest:raise ValueError('Retained control changed')
        previous=json.loads(Path(item['provenance']).read_text())['spec']
        if previous['image_id']!=spec['image_id'] or previous['data_sha256']!=spec['data_sha256']:
            raise ValueError('Retained image or histories differ')
        for key in ('model','minutes','context_length','compaction_tokens','vllm_extra_args'):
            if previous['overrides'][key]!=spec['overrides'][key]:raise ValueError('Retained policy differs')
        result=json.loads(Path(item['result']).read_text())
        if (len(result['responses'])!=18 or {(r['session'],r['turn']) for r in result['responses']}!=
                {(i,t) for i in range(6) for t in range(3)}):raise ValueError('Incomplete retained short control')
        data=json.loads(Path(spec['data']).read_text())
        for row in result['responses']:
            if (len(row['reply']['choices'][0]['token_ids'])!=128 or row['reply']['usage']['completion_tokens']!=128 or
                    row['reply']['usage']['prompt_tokens']!=len(data['sessions'][row['session']]['turns'][row['turn']]['prompt_token_ids'])):
                raise ValueError('Retained work differs')
        rows[name]=result
    if set(rows)!={'native_before','native_after'}:raise ValueError('Require both retained controls')
    return rows


def screen(*args,clock,spec,**kwargs):
    config,directory=args[1:3];port=config['port']
    def metrics():
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw)
        if not any(k.startswith('vllm:num_preemptions_total{') for k in values):raise ValueError('Missing preemption counter')
        return dict(raw=raw,metrics=values)
    before=metrics();result=layout_screen(*args,clock=clock,spec=spec,**kwargs);after=metrics();root=directory/'layout_screen'
    for name,row in [('before',before),('after',after)]:
        (root/(name+'.metrics.json')).write_text(json.dumps(row,indent=2)+'\n')
    def count(row):return sum(v for k,v in row['metrics'].items() if k.startswith('vllm:num_preemptions_total{'))
    if count(after)!=count(before):raise ValueError('Preempted layout screen')
    return result


def run(args,spec):
    reference=controls(spec)
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Original actor histories changed')
    c=spec['overrides']
    if (c['model'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c.get('reserved_two_gpu_screen'))!=(
            'gemma-4-31b-it-qat-w4a16-ct',2,1,1,True):raise ValueError('Only reserved two-5090 branch is eligible')
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);i=command.index('--entrypoint');command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1']
            i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(PAIR);return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory']);candidate=json.loads((directory/'layout_screen/result.json').read_text())
    comparisons={name:matched(value['responses'],candidate['responses']) for name,value in reference.items()}
    same=matched(reference['native_before']['responses'],reference['native_after']['responses'])
    passed=same and all(comparisons.values());ratio=min(v['wall_seconds'] for v in reference.values())/candidate['wall_seconds']
    result=dict(completed=True,promoted=False,native_controls_match=same,candidate_control_matches=comparisons,
        frozen_model_screen_passed=passed,candidate_wall_seconds=candidate['wall_seconds'],historical_control_wall_seconds={k:v['wall_seconds'] for k,v in reference.items()},
        descriptive_reference_time_ratio=ratio,qualified_gain=None,full_functional_quality_qualified=False,
        scope='Missing TP2/PP1 two-5090 branch only; original QAT/BF16 KV/32K/18real histories/128greedy42 outputs. Historical controls reused and not described as fresh brackets. All0-5 reserved, four idle. Exact output/cache/preemption gate retained; regardless of short result no final600s or full quality evidence inferred. No Mirage or persistent megakernel.')
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
