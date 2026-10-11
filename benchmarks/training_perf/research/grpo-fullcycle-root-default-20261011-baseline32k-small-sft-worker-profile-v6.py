"""Default-off first native small-SFT32K fit/update control; no new kernels."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREP=HERE/'grpo-fullcycle-root-default-20261011-baseline32k-small-sft-PREP-profile-v6.json'
AP=HERE/'grpo-fullcycle-root-default-20261011-baseline32k-small-sft-admitted-profile-v6.json'
ENTRY=Path(__file__).resolve()

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

guard=load(HERE/'grpo-fullcycle-root-default-20261011-full60-worker-v7.py','private_baseline_metadata_guard')
guard.PREP,guard.AP,guard.ENTRY=PREP,AP,ENTRY
require,sha,read,write=guard.require,guard.sha,guard.read,guard.write

def admission(path):
    require(Path(path).resolve()==AP,'Exact fresh baseline admission')
    prep,plan=read(PREP),read(path)
    require(prep['dispatch_allowed'] is False and prep['default_off'] is True
        and plan['dispatch_allowed'] is True and plan['default_off'] is False
        and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('dispatch_allowed','default_off')),
        'Unchanged source/workload/resource baseline control')
    require(plan['operation']==dict(recipe='small_sft',context_cap=32768,
        actual_tokens=[32140,32101,32212,32142,32078,32157],attention='sdpa',
        activation_storage='gpu',checkpoint_cache='none',trajectory=True,repeats=1,allocator='expandable_segments:True',mlp_chunk_tokens=1024,profile_rank=2,profile_repetition=1),
        'Original native long single-document objective and fit control')
    require(plan['root_admission']['admitted'] is True,'Explicit root source review')
    guard.review_sources(plan)
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Changed baseline source:'+name)
    return plan

def queue_sources(plan):return guard.queue_sources(plan)

def run(plan,output):
    rank=int(os.environ['LOCAL_RANK']);require(int(os.environ['WORLD_SIZE'])==6 and rank in range(6),'Six-card baseline')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s baseline fit bound')));signal.alarm(180)
    parent=os.getppid();require(ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent,'Exact rank parent-death teardown')
    deadline=began+5
    while not (output/'launch.json').exists() and time.monotonic()<deadline:time.sleep(.02)
    leases=guard.rank_leases(output,plan);write(output/f'rank{rank}.leases.json',leases)
    write(output/f'rank{rank}.boot.json',dict(pid=os.getpid(),parent_pid=parent,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
    sys.path[:0]=[str(HERE.parent),str(ROOT/'benchmarks'),str(ROOT/'grpo_workstation_lab/adapters')]
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
    require(str(torch.cuda.get_device_properties(rank).uuid).removeprefix('GPU-')==plan['GPU_UUIDs'][rank].removeprefix('GPU-'),'Exact physical baseline rank')
    torch.cuda.set_per_process_memory_fraction(plan['cost']['allocator_bytes'][str(rank)]/torch.cuda.get_device_properties(rank).total_memory,rank)
    source=ROOT/'benchmarks/training_perf/sft.py'
    native=load(source,'frozen_native32K_SFT')
    sys.argv=[str(source),'--model','e2b','--inputs',plan['inputs'],'--output',str(output),
        '--repeats','1','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none','--profile','--profile-rank','2','--profile-repetition','1']
    try:
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        chunks = load(HERE/'baseline32k-small-sft-mlp-chunks-v1.py', 'private_resident_MLP_chunks')
        with chunks.binding(torch, gemma, enabled=True):
            native.main()
    except BaseException as error:
        import traceback
        write(output/f'rank{rank}.baseline-failure.json',dict(rank=rank,type=type(error).__name__,
            message=str(error)[:8192],traceback=traceback.format_exception(error),
            allocated_bytes=torch.cuda.memory_allocated(rank),reserved_bytes=torch.cuda.memory_reserved(rank),
            elapsed_seconds=time.monotonic()-began,scope='Native32K smallSFT warmup/one-update fit control; no600s baseline.'))
        raise
    if rank == 2:
        require((output/'rank2.trace.json').stat().st_size <= 256*2**20, 'Bounded256MiB retainedtrace')
    signal.alarm(0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.run:run(admission(a.plan),a.output)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
