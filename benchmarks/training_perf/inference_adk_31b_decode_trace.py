"""One bounded CUDA/Nsight decode capture on the passing request-isolated path."""
import argparse
import json
from pathlib import Path
import sqlite3
import threading
import time

import inference_adk_31b_request_pipeline_screen as pipeline
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import post,sha

PROFILER=dict(profiler='cuda',delay_iterations=256,max_iterations=32,ignore_frontend=True)
TRACE_ARGS=['profile','--trace=cuda,nvtx,nccl,osrt','--sample=none','--cpuctxsw=none','--trace-fork-before-exec=true',
    '--cuda-graph-trace=node','--capture-range=cudaProfilerApi','--capture-range-end=repeat:1:async','--wait=all','--kill=none',
    '--export=sqlite','--output=/kaggle/working/cuda_trace/decode']


def wrap_docker(command,nsys_root):
    i=command.index('--entrypoint')
    if command[i+1]!='python3' or command[i+3:]!=['/reproduction/runtime.py','serve']:raise ValueError('Unexpected frozen native runtime entrypoint')
    return command[:i]+['-v',str(nsys_root)+':/nsys:ro','-e','VLLM_WORKER_MULTIPROC_METHOD=spawn',
        '--entrypoint','/nsys/bin/nsys',command[i+2],*TRACE_ARGS,'python3',*command[i+3:]]


class CapturePost:
    def __init__(self,base,directory):
        self.base=base;self.directory=directory;self.lock=threading.Lock();self.candidate_calls=0;self.started=False;self.stopped=False;self.events=[]

    def __call__(self,port,route,payload=None):
        phase=json.loads((self.directory/'request_pipeline_mode.json').read_text())['phase']
        with self.lock:
            if route=='v1/completions' and phase=='isolated6':
                self.candidate_calls+=1
                # The first candidate call is its excluded warmup. Arm before
                # any of the six measured HTTP calls can reach the engine.
                if self.candidate_calls==2:
                    before=time.monotonic_ns();self.base(port,'start_profile');self.started=True
                    self.events.append(dict(action='start_profile',before_ns=before,after_ns=time.monotonic_ns(),candidate_calls=self.candidate_calls))
            if route=='v1/completions' and phase=='native_after' and self.started and not self.stopped:
                before=time.monotonic_ns();self.base(port,'stop_profile');self.stopped=True
                self.events.append(dict(action='stop_profile',before_ns=before,after_ns=time.monotonic_ns()))
            (self.directory/'cuda_trace/control.json').write_text(json.dumps(dict(profiler=PROFILER,events=self.events),indent=2)+'\n')
        return self.base(port,route,payload)


def wait_for_exports(folder,timeout=30):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        databases=list(folder.glob('decode*.sqlite'));reports=list(folder.glob('decode*.nsys-rep'))
        if len(databases)==1 and len(reports)==1 and reports[0].stat().st_size:
            try:
                with sqlite3.connect(databases[0].resolve().as_uri()+'?mode=ro',uri=True) as connection:
                    valid=connection.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
                    kernels=connection.execute('SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]
                if valid and kernels>0:return dict(database=str(databases[0]),report=str(reports[0]),kernel_events=kernels)
            except sqlite3.DatabaseError:pass
        time.sleep(.1)
    raise TimeoutError('Missing complete nonempty bounded CUDA trace export')


def contract(spec):
    cache=pipeline.contract(spec);path=Path(spec['isolated_short_audit'])
    if sha(path)!=spec['isolated_short_audit_sha256'] or not json.loads(path.read_text())['short_screen_passed']:raise ValueError('Require the closed passing request-isolated screen')
    root=Path(spec['nsys_root'])
    if sha(root/'bin/nsys')!=spec['nsys_launcher_sha256']:raise ValueError('Nsight launcher changed')
    return cache


def configure(benchmark,spec,cache):
    pipeline.configure(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);value['vllm_extra_args']+=['--profiler-config',json.dumps(PROFILER)];return value
    benchmark.normalize=configured;docker=benchmark.docker_command
    def wrapped(config,prepared,directory,name):
        (directory/'cuda_trace').mkdir();return wrap_docker(docker(config,prepared,directory,name),spec['nsys_root'])
    benchmark.docker_command=wrapped


def screen(selected,config,directory,worker,*,clock,spec):
    capture=CapturePost(post,directory);original=pipeline.post;pipeline.post=capture
    try:result=pipeline.screen(selected,config,directory,worker,clock=clock,spec=spec)
    finally:pipeline.post=original
    if not capture.started or not capture.stopped:raise ValueError('Missing exactly one controlled CUDA capture')
    exported=wait_for_exports(directory/'cuda_trace');tail=wait_for_board_tail(directory/'performance/boards.csv',time.monotonic(),spec['serving_gpu_uuids'])
    result.update(CUDA_trace_export=exported,board_tail=tail,
        scope=result['scope']+' One CUDA/Nsight range: delay256 native worker steps, max32. Captured execution is diagnostic, not a new performance qualification. Inspect actual annotations to establish decode-only coverage.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
