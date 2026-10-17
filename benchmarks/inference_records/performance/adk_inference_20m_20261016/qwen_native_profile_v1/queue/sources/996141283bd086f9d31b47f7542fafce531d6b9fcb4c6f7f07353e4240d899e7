"""Short native Qwen MTP4 CUDA profile; separate from final600s comparisons."""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_campaign_10m as native
from inference_adk_metrics import parse_metrics
from inference_adk_qwen_campaign_10m import verify_model
from inference_adk_qwen_matched import metric_delta
from inference_adk_qwen_native_snapshot_v3 import seed_cache
from inference_adk_request_screen import screen as request_screen,sha


def screen(*args,clock,spec,**kwargs):
    config,directory=args[1:3]
    def metrics():
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        return dict(raw=raw,metrics=parse_metrics(raw))
    before=metrics();result=request_screen(*args,clock=clock,spec=spec,**kwargs);after=metrics()
    for name,row in [('before',before),('after',after)]:
        (directory/'request_screen'/(name+'.metrics.json')).write_text(json.dumps(row,indent=2)+'\n')
    mtp=metric_delta(before['metrics'],after['metrics'])
    if mtp['num_preemptions']!=0 or mtp['positions']!=list(range(4)) or mtp['spec_decode_num_draft_tokens']<=0:
        raise ValueError('Require actual MTP4 and zero preemptions')
    result.update(mtp=mtp,valid_10minute_workload=False,promoted=False)
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Original xhigh histories changed')
    verify_model(spec);seed=Path(spec['cache_seed']);manifest=seed/'manifest.json'
    if sha(manifest)!=spec['cache_manifest_sha256']:raise ValueError('Compiler cache manifest changed')
    data=json.loads(manifest.read_text())
    if data['image_id']!=spec['image_id']:raise ValueError('Compiler cache image differs')
    for row in data['files']:
        path=seed/'cache'/row['relative']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Compiler cache bytes changed')
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        original=benchmark.docker_command
        def docker(config,prepared,directory,name):
            seed_cache(seed,directory);command=original(config,prepared,directory,name);i=command.index('--entrypoint');command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1']
            i=command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');command[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);return command
        benchmark.docker_command=docker
    if len(spec['serving_gpu_uuids'])!=6 or set(spec['serving_gpu_uuids'])!=set(native.UUIDS):raise ValueError('Require only physical0-5')
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
