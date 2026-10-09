"""Default-off current six-rank SFT raw profile, observing only ranks1 and4."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load,sha
from e2b_pointer_profile_v2_resume_20261008 import CLASSES

PREP=HERE/'e2b-sft-critical-path-profile-resume-20261008-preparation-v2.json'
ADMITTED=HERE/'e2b-sft-critical-path-profile-resume-20261008-admitted-plan-v3.json'
PROFILE_RANKS=(1,4)
PATCHES=(
 ('        profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)\n',
  '        profiled = args.profile and repetition == args.profile_repetition and rank in (1, 4)\n'),
 ('        profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,\n',
  '        _critical_registry = _critical_install(policy, torch, arithmetic, repetition, rank) if profiled else None\n'
  '        profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,\n'),
 ('            (args.output / f"rank{rank}.profile.txt").write_text(prof.key_averages().table(\n'
  '                sort_by="self_cuda_time_total", row_limit=35))\n',''),
 ('        gradient_start = time.perf_counter()\n',
  '        if profiled:\n            _critical_export(_critical_registry, args.output, rank)\n'
  '        gradient_start = time.perf_counter()\n'))


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def fork_source(source):
    for old,new in PATCHES:
        require(source.count(old)==1,'Exact raw-profile instrumentation seam changed')
        source=source.replace(old,new,1)
    return source


def inverse_source(source):
    for old,new in reversed(PATCHES):
        if not new:
            anchor='            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))\n'
            require(source.count(anchor)==1,'Exact table inverse anchor')
            source=source.replace(anchor,anchor+old,1)
        else:
            require(source.count(new)==1,'Exact instrumentation inverse seam')
            source=source.replace(new,old,1)
    return source


def install_annotations(policy,torch,arithmetic,repetition,rank):
    originals=[];rows=[];properties=[]
    modules=[(name,module) for name,module in policy.named_modules() if type(module).__name__ in CLASSES]
    mlps=[module for _,module in modules if type(module).__name__=='Gemma4TextMLP']
    require(len(mlps)==35 and {module.intermediate_size for module in mlps}=={6144,12288},'Original35 narrow/wide MLPs required')
    for name,module in modules:
        cls=type(module).__name__
        if cls not in CLASSES:continue
        static={key:getattr(module,key) for key in ('hidden_size','intermediate_size','with_scale','eps')
            if isinstance(getattr(module,key,None),(int,float,bool))}
        properties.append(dict(module_name=name,module_class=cls,properties=static))
        original=module.forward
        def observed(*args,_name=name,_cls=cls,_static=static,_original=original,**kwargs):
            require(len(rows)<4096,'Bounded scalar module-call registry exhausted')
            phase=arithmetic.phase
            require(phase in ('forward','backward'),'Original source phase not observed')
            ordinal=len(rows);label=f'E2B/critical/rank{rank}/update{repetition}/{phase}/call{ordinal}/{_name}/{_cls}'
            tensors=[x for x in (*args,*kwargs.values()) if isinstance(x,torch.Tensor)]
            rows.append(dict(ordinal=ordinal,label=label,module_name=_name,module_class=_cls,properties=_static,
                rank=rank,repetition=repetition,source_phase=phase,grad_enabled=torch.is_grad_enabled(),
                input_metadata=[dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),device=str(x.device)) for x in tensors]))
            with torch.profiler.record_function(label):return _original(*args,**kwargs)
        originals.append((module,original));module.forward=observed
    return dict(originals=originals,module_calls=rows,module_properties=properties,restored=False)


def restore_annotations(registry):
    if registry is None or registry['restored']:return
    for module,original in registry['originals']:module.forward=original
    registry['restored']=True


def export_annotations(registry,output,rank):
    restore_annotations(registry)
    payload=dict(schema='e2b_sft_critical_module_calls_v1',rank=rank,pid=os.getpid(),module_calls=registry['module_calls'],
        module_properties=registry['module_properties'],tensor_values_captured=0,tensor_references_retained=0,
        original_methods_restored=True,source_phase='Original arithmetic.phase scalar, set by unchanged SFT immediately before each forward/backward',
        raw_trace=f'rank{rank}.trace.json',record_shapes=False,with_stack=False,FunctionEvent_decoding=False,key_averages_table=False)
    encoded=json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n'
    require(len(encoded.encode())<=2**20,'Original1MiB scalar companion budget')
    with (output/f'rank{rank}.critical-modules.json').open('x') as stream:stream.write(encoded)


def plan_contract(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_admitted'] is False and plan['default_off'] is False
        and plan['dispatch_admitted'] is True and plan['hold_reason'] is None
        and set(plan)-set(prep)=={'root_source_admission'},'Exact prospective root source admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_admitted','hold_reason','source_sha256'):
            require(plan[key]==value,'Protected profile field differs: '+key)
    require(all(plan['source_sha256'].get(k)==v for k,v in prep['source_sha256'].items()),'Frozen source pin omitted/replaced')
    review=plan['root_source_admission']
    require(set(review)=={'path','sha256'} and plan['source_sha256'].get(review['path'])==review['sha256'],'Root source review must be archived')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"payload_reads":0}');return
    require(args.plan.resolve()==ADMITTED,'Exact prospective GPU plan path')
    plan=read(args.plan);plan_contract(read(PREP),plan)
    require(os.environ.get('WORLD_SIZE')=='6' and os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==plan['uuids']
        and len(os.sched_getaffinity(0))==26,'Original full-six exclusive route/CPU allocation')
    from e2b_sft_critical_path_profile_lease_resume_20261008 import queued_ancestor_leases
    lease_provenance=queued_ancestor_leases(args.output,plan,args.plan,__file__)
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Frozen source changed: '+path)
    import shutil
    require(shutil.disk_usage(ROOT).free>=8*2**30,'Original8GiB disk reserve')
    source=fork_source(Path(plan['sft_worker']).read_text())
    require(hashlib.sha256(source.encode()).hexdigest()==plan['executed_source_fork_sha256'],'Exact declared instrumentation source fork')
    rank=int(os.environ['LOCAL_RANK']);began=time.monotonic();registry=None;delegations=Counter();patched=[];completed=False;error=None
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original170s profile worker bound')))
    signal.setitimer(signal.ITIMER_REAL,170)
    def install(policy,torch,arithmetic,repetition,actual_rank):
        nonlocal registry
        require(actual_rank==rank and rank in PROFILE_RANKS and repetition==1 and registry is None,'One admitted raw profile per selected rank')
        registry=install_annotations(policy,torch,arithmetic,repetition,rank);return registry
    def profile_load(path,name):
        path=str(path);delegations[path]+=1
        if path==plan['sft_worker']:
            require(delegations[path]==1,'Original SFT must execute exactly once')
            module=ModuleType(name);module.__file__=path;sys.modules[name]=module
            module.__dict__.update(_critical_install=install,_critical_export=export_annotations)
            exec(compile(source,path+':critical_raw_profile','exec'),module.__dict__)
            return module
        module=load(path,name)
        if path in [plan[k] for k in ('softmax_entry','norm_entry','composition_entry','compact_wrapper','pointer_wrapper')]:
            patched.append((module,module.load));module.load=profile_load
        return module
    try:
        wrapper=profile_load(plan['softmax_entry'],'_e2b_critical_current_softmax')
        sys.argv=[plan['softmax_entry'],'--run','--plan',str(args.plan),'--softmax-arm','forward_interleave','--output',str(args.output)]
        wrapper.main();completed=True
        require(delegations[plan['sft_worker']]==1,'Exactly one original full-six SFT execution')
        if rank in PROFILE_RANKS:
            trace=args.output/f'rank{rank}.trace.json'
            require(registry is not None and registry['restored'] and trace.stat().st_size<=512*2**20,'Original complete trace/restore/512MiB budget')
        require(time.monotonic()-began<=170,'Original170s worker cost bound')
    except BaseException as exc:
        completed=False;error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        restore_annotations(registry)
        for module,original in reversed(patched):module.load=original
        import torch
        args.output.mkdir(parents=True,exist_ok=True)
        witness=dict(schema='e2b_sft_critical_path_profile_runtime_v1',rank=rank,pid=os.getpid(),world_size=6,completed=completed,error=error,
            plan_sha256=sha(args.plan),entry_sha256=sha(__file__),original_SFT_source_sha256=sha(plan['sft_worker']),
            executed_source_fork_sha256=hashlib.sha256(source.encode()).hexdigest(),original_SFT_delegations=delegations[plan['sft_worker']],
            delegation_counts=dict(delegations),profile_ranks=list(PROFILE_RANKS),profiled=rank in PROFILE_RANKS,profile_repetition=1,
            record_shapes=False,with_stack=False,FunctionEvent_decoding=False,key_averages_table=False,observer_tensor_clones=0,
            observer_retained_tensor_references=0,original_methods_restored=registry is None or registry['restored'],
            loader_methods_restored=True,NCCL_closed=not torch.distributed.is_initialized(),CPU_affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
            UUID=str(torch.cuda.get_device_properties(rank).uuid),capability=list(torch.cuda.get_device_capability(rank)),
            peak_reserved_GPU_bytes=torch.cuda.max_memory_reserved(rank),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            lease_provenance=lease_provenance,wall_seconds=time.monotonic()-began,diagnostic_timing=True,controlled_throughput_claim=False,quality_claim=False,automatic_promotion=False)
        with (args.output/f'critical-profile-runtime-rank{rank}.json').open('x') as stream:
            json.dump(witness,stream,indent=2,allow_nan=False);stream.write('\n')


if __name__=='__main__':main()
