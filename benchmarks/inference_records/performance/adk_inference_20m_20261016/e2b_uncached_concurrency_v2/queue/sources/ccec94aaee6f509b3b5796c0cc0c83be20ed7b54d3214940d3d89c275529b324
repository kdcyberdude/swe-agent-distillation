"""Seed42/.8-memory B1-per-GPU screen, retaining the original frozen comparator."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import inference_adk_e2b_uncached_concurrency as original
from inference_adk_metrics import parse_metrics
from gpu_queue import UUIDS


def measured_screen(screen,*args,**kwargs):
    config,directory=args[1:3]
    def capture(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        values=parse_metrics(raw);keys=[k for k in values if k.startswith('vllm:num_preemptions_total{')]
        if not keys:raise ValueError('Missing preemption counter')
        (directory/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        return sum(values[k] for k in keys)
    before=capture('preemption_before');result=screen(*args,**kwargs);after=capture('preemption_after')
    if after!=before:raise ValueError('Preempted B1-per-GPU concurrency screen')
    return result


def run(args,spec):
    flags=spec['overrides']['vllm_extra_args']
    if (spec['overrides']['gpu_memory_utilization']!=.8 or flags[flags.index('--seed')+1]!='42' or
            len(spec['serving_gpu_uuids'])!=6 or set(spec['serving_gpu_uuids'])!=set(UUIDS)):
        raise ValueError('Require original memory/engine42 and only physical GPUs0–5')
    screen=original.screen;original.screen=lambda *a,**kw:measured_screen(screen,*a,**kw)
    native_run=original.native.run
    def configured(args,settings,configure):
        def setup(benchmark):
            configure(benchmark);docker=benchmark.docker_command
            def command(*a,**kw):
                value=docker(*a,**kw);i=value.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5');value[i]='CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']);return value
            benchmark.docker_command=command
        native_run(args,settings,configure=setup)
    original.native.run=configured
    original.run(args,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
