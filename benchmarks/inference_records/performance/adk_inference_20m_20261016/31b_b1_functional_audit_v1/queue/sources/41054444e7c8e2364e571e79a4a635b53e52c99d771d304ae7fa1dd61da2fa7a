"""Profile-justified native31B layouts, bracketed by unchanged serving controls."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import inference_adk_campaign_10m as native
from inference_adk_request_screen import matched,post,sha


def screen(selected,config,directory,worker,*,clock,spec):
    data=json.loads(Path(spec['data']).read_text());root=directory/'layout_screen';root.mkdir();port=config['port']
    def execute(index,turn):
        payload=dict(model=config['model'],prompt=data['sessions'][index]['turns'][turn]['prompt_token_ids'],
            add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,min_tokens=128,ignore_eos=True,
            return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        before=time.monotonic_ns();reply=post(port,'v1/completions',payload)
        if len(reply['choices'])!=1 or len(reply['choices'][0].get('token_ids') or [])!=128 or reply['usage']['completion_tokens']!=128:
            raise ValueError('Incomplete fixed-work layout output')
        return dict(session=index,turn=turn,before_ns=before,after_ns=time.monotonic_ns(),reply=reply),payload
    execute(0,0);post(port,'reset_prefix_cache?reset_running_requests=true');rows=[];began=clock()
    with (root/'requests.jsonl').open('w') as requests,(root/'responses.jsonl').open('w') as outputs:
        for turn in range(3):
            for index in range(6):
                row,payload=execute(index,turn);rows.append(row)
                requests.write(json.dumps(dict(session=index,turn=turn,payload=payload))+'\n');requests.flush()
                outputs.write(json.dumps(row)+'\n');outputs.flush()
    result=dict(wall_seconds=clock()-began,responses=rows)
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    summary=dict(diagnostic=True,valid_10minute_workload=False,ADK_actor_executed=False,measured_minutes=result['wall_seconds']/60)
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary


def run(args,spec):
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Frozen actor histories changed')
    args.output.mkdir(parents=True,exist_ok=False);results={};failures={}
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    for layout in spec['layouts']:
        label=layout['name'];settings=json.loads(json.dumps(spec))
        settings['overrides'].update(tensor_parallel=2,pipeline_parallel=layout['pipeline_parallel'],data_parallel=1)
        def setup(benchmark):
            benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
            original=benchmark.docker_command
            def docker(*a,**kw):
                command=original(*a,**kw);i=command.index('--entrypoint');extra=['-e','VLLM_SERVER_DEV_MODE=1']
                if layout.get('partition'):extra+=['-e','VLLM_PP_LAYER_PARTITION='+','.join(map(str,layout['partition']))]
                command[i:i]=extra
                if layout.get('gpu_uuids'):
                    i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(layout['gpu_uuids'])
                return command
            benchmark.docker_command=docker
        output=args.output/label
        try:
            native.run(SimpleNamespace(spec=args.spec,output=output),settings,configure=setup)
            directory=Path(json.loads((output/'campaign_location.json').read_text())['directory'])
            results[label]=json.loads((directory/'layout_screen/result.json').read_text())
        except Exception as error:
            failures[label]=dict(type=type(error).__name__,message=str(error))
            (args.output/'failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    if not {'native_before','native_after'}<=results.keys():raise ValueError('Missing unchanged native brackets')
    before,after=results['native_before'],results['native_after'];controls=matched(before['responses'],after['responses'])
    comparisons={}
    for label,value in results.items():
        if label.startswith('native_'):continue
        passed=controls and matched(before['responses'],value['responses']) and matched(after['responses'],value['responses'])
        comparisons[label]=dict(frozen_model_screen_passed=passed,
            conservative_gain=min(before['wall_seconds'],after['wall_seconds'])/value['wall_seconds'] if passed else None)
    result=dict(completed=True,promoted=False,native_brackets_match=controls,comparisons=comparisons,failures=failures,
        phase_wall_seconds={k:v['wall_seconds'] for k,v in results.items()},
        scope='Native original QAT/BF16 KV and TP2 reductions, 32K ceiling, same18real actor histories, same128greedy42 outputs, cache-matched growing turns. All0-5 reserved; TP2-only uses5090pair with other cards idle. No Mirage, full functional quality or final10minute performance claim.')
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    if not controls:raise ValueError('Native brackets changed frozen outputs')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
