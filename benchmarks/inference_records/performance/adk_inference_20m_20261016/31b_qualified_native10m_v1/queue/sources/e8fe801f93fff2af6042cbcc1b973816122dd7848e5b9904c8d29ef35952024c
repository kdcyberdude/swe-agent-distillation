"""Short API check of the original PP6 QAT policy and known quality cases."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import post,sha


def contract(spec):
    path=Path(spec['known_cases'])
    if sha(path)!=spec['known_cases_sha256']:raise ValueError('Original quality cases changed')
    data=json.loads(path.read_text())
    for name,digest in data['source_sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Retained full PP6 quality evidence changed')
    if [(r['dataset'],r['dataset_index_zero_based']) for r in data['cases']]!=[('gsm8k',831),('humaneval',130)]:
        raise ValueError('Keep both original stock-correct regression cases')
    for row in data['cases']:
        if (row['sampling']!=dict(temperature=0.,seed=42,max_tokens=512 if row['dataset']=='gsm8k' else 1024) or
                not row['prompt_token_ids'] or len(row['prompt_token_ids'])+row['sampling']['max_tokens']>32768):
            raise ValueError('Original prompt or natural stopping policy changed')
    provenance=Path(spec['reference_provenance'])
    if sha(provenance)!=spec['reference_provenance_sha256']:raise ValueError('Original PP6 configuration changed')
    reference=json.loads(provenance.read_text());model=Path(reference['config']['model'])
    if (reference['config']['seed']!=42 or reference['config']['tensor_parallel_size']!=1 or
            reference['config']['pipeline_parallel_size']!=6 or
            reference['CUDA_VISIBLE_DEVICES'].split(',')!=native.UUIDS or
            sha(model/'config.json')!=reference['model_config_sha256'] or
            [dict(name=p.name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
             for p in sorted(model.glob('*.safetensors'))]!=reference['weights']):
        raise ValueError('Original model/precision/topology provenance changed')
    c=spec['overrides'];flags=c['vllm_extra_args']
    if ((c['model'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])!=
            ('gemma-4-31b-it-qat-w4a16-ct',1,6,1,.8) or c['context_length']!=32768 or
            flags[flags.index('--seed')+1]!='42' or '--no-enable-prefix-caching' not in flags or
            any(flag in flags for flag in ('--worker-cls','--enforce-eager','--kv-sharing-fast-prefill')) or
            spec['serving_gpu_uuids']!=native.UUIDS or c['model_dir']!=str(model)):
        raise ValueError('Preserve original native PP6/seed42/BF16/APCoff and physical GPU order')
    return data['cases']


def screen(selected,config,directory,worker,*,clock,spec):
    cases=contract(spec);root=directory/'reference_screen';root.mkdir();port=config['port'];began=clock()
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{port}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);(root/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')]
        if not keys:raise ValueError('Missing preemption counter')
        return sum(values[k] for k in keys)
    before=metrics('before')
    with (root/'requests.jsonl').open('w') as requests,(root/'responses.jsonl').open('w') as outputs:
        for repeat in range(2):
            for row in cases:
                payload=dict(model=config['model'],prompt=row['prompt_token_ids'],add_special_tokens=False,
                    return_token_ids=True,**row['sampling'])
                requests.write(json.dumps(dict(repeat=repeat,dataset=row['dataset'],index=row['dataset_index_zero_based'],payload=payload))+'\n');requests.flush()
                reply=post(port,'v1/completions',payload)
                if (len(reply['choices'])!=1 or not reply['choices'][0].get('token_ids') or
                        reply['usage']['prompt_tokens']!=len(row['prompt_token_ids']) or
                        reply['usage']['completion_tokens']!=len(reply['choices'][0]['token_ids']) or
                        reply['usage']['prompt_tokens_details']['cached_tokens']!=0 or
                        len(reply['choices'][0]['token_ids'])>row['sampling']['max_tokens']):
                    raise ValueError('Incomplete or changed original request work')
                outputs.write(json.dumps(dict(repeat=repeat,dataset=row['dataset'],index=row['dataset_index_zero_based'],reply=reply))+'\n');outputs.flush()
    if metrics('after')!=before:raise ValueError('Preempted native reference control')
    result=dict(completed=True,promoted=False,full_quality_qualified=False,valid_10minute_workload=False,ADK_actor_executed=False,
        measured_minutes=(clock()-began)/60,responses=4,scope='Native originalPP6/seed42/.8memory/BF16/APCoff/canonicalGPUorder only. Two original stock-correct publiccases repeated with unchanged natural512/1024limits. Originalfull1501quality evidence retained. Separate CPUgrading required; no Mirage, fullquality or speed claim. Actual worker UUIDs not instrumented; explicit reserved UUIDmask recorded.')
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n');(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    contract(spec)
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec);original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
