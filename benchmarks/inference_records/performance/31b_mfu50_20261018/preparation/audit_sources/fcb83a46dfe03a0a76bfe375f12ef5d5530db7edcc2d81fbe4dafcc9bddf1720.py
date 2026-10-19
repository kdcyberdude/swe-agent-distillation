"""Bounded CUDA trace during real twelve-lane native agents after original gates."""
import argparse
import json
from pathlib import Path
import time

import inference_adk_31b_value_columns_native as parent
from inference_adk_31b_decode_trace import PROFILER,wrap_docker,wait_for_exports
from inference_adk_request_screen import sha

CONFIGURE=parent.configure
SCREEN=parent.screen
EXTENSION='inference_31b_value_columns_profile_worker.ColumnProfileWitness'


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize,docker=benchmark.normalize,benchmark.docker_command
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args'];i=args.index('--worker-extension-cls')+1
        assert args[i]==parent.EXTENSION;args[i]=EXTENSION
        args+=['--profiler-config',json.dumps(PROFILER)]
        return value
    def mounted(config,prepared,directory,name):
        (directory/'cuda_trace').mkdir()
        return wrap_docker(docker(config,prepared,directory,name),spec['nsys_root'])
    benchmark.normalize,benchmark.docker_command=configured,mounted


def profile_campaign(campaign,post,config,directory):
    def run(*args,**kwargs):
        events=[]
        def action(route):
            before=time.monotonic_ns();reply=post(config['port'],route)
            events.append(dict(action=route,before_ns=before,after_ns=time.monotonic_ns()))
            (directory/'cuda_trace/control.json').write_text(json.dumps(dict(profiler=PROFILER,
                workload='native12_actors_CPU_feedback',events=events),indent=2)+'\n')
            return reply
        action('start_profile')
        try:return campaign(*args,**kwargs)
        finally:action('stop_profile')
    return run


def screen(selected,config,directory,worker,*,clock,spec):
    base=parent.parent.base;original=base.campaign
    base.campaign=profile_campaign(original,base.history.post,config,directory)
    try:result=SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    finally:base.campaign=original
    reply=base.history.post(config['port'],'collective_rpc',dict(method='gemma31b_profile_witness',timeout=30))
    (directory/'cuda_trace/observer_witness.json').write_text(json.dumps(reply,indent=2)+'\n')
    assert len(reply['results'])==6 and all(r['target_logits_delegates'] and r['assistant_logits_delegates']
        and r['propose_delegates'] and not r['tensor_outputs_copied_or_modified'] for r in reply['results'])
    exported=wait_for_exports(directory/'cuda_trace')
    result.update(CUDA_trace_export=exported,profiled_timing_is_diagnostic=True,
        scope=result['scope']+' Native twelve-actor CPU-feedback capture arms only after original quality '
        'and paired-selection gates; delay256 native iterations then atmost32. Original NVTX head/proposal '
        'observers delegate untouched functions. Actual trace joins must prove M10/accepted-context coverage. '
        'All timings and MFU in this profiled run are diagnostic, with no new performance promotion.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    assert sha(Path(spec['nsys_root'])/'bin/nsys')==spec['nsys_launcher_sha256']
    before=parent.configure,parent.screen
    parent.configure,parent.screen=configure,screen
    try:return parent.run(args,spec)
    finally:parent.configure,parent.screen=before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
