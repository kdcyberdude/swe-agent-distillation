"""One bounded native CUDA capture of the passing cast-preserving PP6 path."""
import argparse
import json
from pathlib import Path
import threading
import time

import inference_adk_31b_natural_pipeline as base
from inference_adk_31b_decode_trace import PROFILER,wrap_docker,wait_for_exports
from inference_adk_request_screen import sha

NATIVE_CONFIGURE=base.configure
NATIVE_SCREEN=base.screen


class CapturePost:
    def __init__(self,post,directory):
        self.post=post;self.directory=directory;self.lock=threading.Lock();self.started=False;self.stopped=False;self.events=[]

    def __call__(self,port,route,payload=None):
        phase=json.loads((self.directory/'request_pipeline_mode.json').read_text())['phase']
        with self.lock:
            action=None
            if route=='v1/completions' and phase=='isolated6' and not self.started:action='start_profile'
            if route=='v1/completions' and phase=='serial_after' and self.started and not self.stopped:action='stop_profile'
            if action:
                before=time.monotonic_ns();self.post(port,action)
                self.events.append(dict(action=action,phase=phase,before_ns=before,after_ns=time.monotonic_ns()))
                if action=='start_profile':self.started=True
                else:self.stopped=True
                (self.directory/'cuda_trace/control.json').write_text(json.dumps(dict(profiler=PROFILER,events=self.events),indent=2)+'\n')
        return self.post(port,route,payload)


def configure(benchmark,spec,cache):
    NATIVE_CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize;docker=benchmark.docker_command
    def configured(config,prepared=None):
        value=normalize(config,prepared);value['vllm_extra_args']+=['--profiler-config',json.dumps(PROFILER)];return value
    def mounted(config,prepared,directory,name):
        (directory/'cuda_trace').mkdir();return wrap_docker(docker(config,prepared,directory,name),spec['nsys_root'])
    benchmark.normalize=configured;benchmark.docker_command=mounted


def screen(selected,config,directory,worker,*,clock,spec):
    original=base.post;capture=CapturePost(original,directory);base.post=capture
    try:result=NATIVE_SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    finally:base.post=original
    if not capture.started or not capture.stopped:raise ValueError('Require one controlled native CUDA range')
    exported=wait_for_exports(directory/'cuda_trace')
    result.update(CUDA_trace_export=exported,profiled_timing_is_diagnostic=True,
        scope=result['scope']+' One CUDA/Nsight capture, delay256 native worker iterations then at most32. '
              'Actual annotations must establish decode coverage on all six ranks. No new performance qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    proof=Path(spec['natural_response_evidence']);assert sha(proof)==spec['natural_response_evidence_sha256']
    if not json.loads(proof.read_text())['independent_frozen_natural_history_evidence_passed']:
        raise ValueError('Require the passing natural singleton response comparisons')
    assert sha(Path(spec['nsys_root'])/'bin/nsys')==spec['nsys_launcher_sha256']
    old=base.configure,base.screen;base.configure,base.screen=configure,screen
    try:return base.run(args,spec)
    finally:base.configure,base.screen=old


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
