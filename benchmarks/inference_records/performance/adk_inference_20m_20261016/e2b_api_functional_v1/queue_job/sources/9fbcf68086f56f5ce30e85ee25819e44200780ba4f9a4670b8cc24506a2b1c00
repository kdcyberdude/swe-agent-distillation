"""Original E2B serial/concurrent/serial screen with prefix reuse disabled."""
import argparse
import json
from pathlib import Path
import time

import inference_adk_campaign_10m as native
from inference_adk_request_screen import screen,sha


def run(args,spec):
    flags=spec['overrides']['vllm_extra_args']
    if (spec['overrides']['data_parallel']!=6 or '--no-enable-prefix-caching' not in flags or
            '--enable-prefix-caching' in flags or '--kv-sharing-fast-prefill' in flags):
        raise ValueError('Require unchanged six native E2B replicas with both cache reuse and fast prefill disabled')
    if sha(Path(spec['data']))!=spec['data_sha256']:raise ValueError('Frozen actor histories changed')
    prerequisite=Path(spec['prerequisite'])
    if sha(prerequisite)!=spec['prerequisite_sha256'] or not json.loads(prerequisite.read_text())['uncached_repeat_passed']:
        raise ValueError('Require completed exact uncached repeat control first')
    def setup(benchmark):
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
        original=benchmark.docker_command
        def docker(*a,**kw):
            command=original(*a,**kw);i=command.index('--entrypoint');command[i:i]=['-e','VLLM_SERVER_DEV_MODE=1'];return command
        benchmark.docker_command=docker
    native.observe_campaign=lambda fn,selected,c,directory,worker,uuids:fn(selected,c,directory,worker,clock=time.monotonic)
    native.run(args,spec,configure=setup)
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    for phase in ('serial_before','parallel_cold','serial_after','parallel_warm'):
        rows=json.loads((directory/'request_screen'/(phase+'.json')).read_text())['responses']
        if any(r['reply']['usage']['prompt_tokens_details']['cached_tokens']!=0 for r in rows):
            raise ValueError('Uncached serving reused prefix tokens')
    (args.output/'uncached_work_audit.json').write_text(json.dumps(dict(passed=True,
        valid_10minute_workload=False,promoted=False,scope='All four phases have zero cached tokens; original full eighteen-request comparator and conservative bracketing gain apply. Not Mirage or closed-loop task speed.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
