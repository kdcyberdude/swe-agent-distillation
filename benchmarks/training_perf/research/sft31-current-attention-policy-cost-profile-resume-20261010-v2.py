"""Bounded actual-shape default/scoped-strict native attention cost profile."""
import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREP=HERE/'sft31-current-attention-policy-cost-profile-resume-20261010-preparation-v2.json'
AP=HERE/'sft31-current-attention-policy-cost-profile-resume-20261010-admitted-plan-v2.json'


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def admission(path):
    require(path.resolve()==AP,'Exact root profiling AP')
    p,a=(json.loads(x.read_text()) for x in (PREP,path))
    require(p['default_off'] and not p['dispatch_allowed'] and not a['default_off'] and a['dispatch_allowed']
        and set(a)==set(p)|{'root_source_admission'} and all(a[k]==v for k,v in p.items() if k not in ('default_off','dispatch_allowed')),'Protected profile contract')
    for name,digest in a['source_sha256'].items():require(sha(name)==digest,'Pinned profile source: '+name)
    review=a['root_source_admission'];require(sha(review['path'])==review['sha256'],'Actual source/cost review')
    require(json.loads(Path(review['path']).read_text())['source_review_passed'],'Source approval')
    provenance=json.loads(Path(a['capture_provenance']['path']).read_text())
    require(provenance['capture_provenance_passed'] and provenance['root_capture_review_eligible'],'Earned original native capture provenance')
    return a


def profiled_implementation(base,torch):
    source=inspect.getsource(base.implementation)
    before="    with torch.autograd.graph.save_on_cpu(pin_memory=False):\n        output = backend.tiled_attention_forward(module, q, k, v, mask, **meta['caller_scalars'])[0]\n    gradients = torch.autograd.grad(output, (q, k, v), incoming)\n"
    after="    with torch.profiler.record_function('attention_forward'), torch.autograd.graph.save_on_cpu(pin_memory=False):\n        output = backend.tiled_attention_forward(module, q, k, v, mask, **meta['caller_scalars'])[0]\n        torch.cuda.synchronize()\n    with torch.profiler.record_function('attention_backward'):\n        gradients = torch.autograd.grad(output, (q, k, v), incoming)\n        torch.cuda.synchronize()\n"
    require(source.count(before)==1,'One original operation span seam')
    changed=source.replace(before,after,1);require(changed.replace(after,before,1)==source,'Whole operation inverse')
    namespace=dict(vars(base));exec(compile(changed,str(Path(__file__))+':phase_annotation_only','exec'),namespace)
    return namespace['implementation']


def union(intervals):
    total=0.;end=None
    for start,stop in sorted(intervals):
        if end is None or start>end:total+=stop-start;end=stop
        elif stop>end:total+=stop-end;end=stop
    return total


def summarize(path):
    trace=json.loads(path.read_text());events=trace['traceEvents']
    gpu=[e for e in events if e.get('ph')=='X' and e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e.get('dur',0)>0]
    kernels={}
    for e in gpu:
        if e['cat']!='kernel':continue
        item=kernels.setdefault(e['name'],dict(calls=0,sum_microseconds=0.,launch_shapes=[]))
        item['calls']+=1;item['sum_microseconds']+=e['dur']
        args=e.get('args',{});shape={k:args[k] for k in ('grid','block','device','stream') if k in args}
        if shape not in item['launch_shapes'] and len(item['launch_shapes'])<8:item['launch_shapes'].append(shape)
    spans={}
    for phase in ('attention_forward','attention_backward'):
        markers=[e for e in events if e.get('ph')=='X' and e.get('cat')=='user_annotation' and e.get('name')==phase]
        require(len(markers)==1,'One owned CUDA profile phase span')
        marker=markers[0];start,stop=marker['ts'],marker['ts']+marker['dur']
        contained=[(max(start,e['ts']),min(stop,e['ts']+e['dur'])) for e in gpu if e['ts']<stop and e['ts']+e['dur']>start]
        busy=union(contained)
        spans[phase]=dict(host_seconds=marker['dur']/1e6,GPU_kernel_and_transfer_union_seconds=busy/1e6,uncovered_seconds=max(0.,marker['dur']-busy)/1e6,scope='One synchronized host span and intersected kernel/copy union; uncovered time is not fully attributed CPU work or hardware idle.')
    return dict(phases=spans,GPU_kernel_events=sum(x['calls'] for x in kernels.values()),GPU_transfer_events=sum(e['cat']!='kernel' for e in gpu),top_kernels=[dict(name=name,**v) for name,v in sorted(kernels.items(),key=lambda x:x[1]['sum_microseconds'],reverse=True)[:12]],trace_bytes=path.stat().st_size,scope='Kernel sum may overlap; phase union handles overlap. No measured DRAM/PCIe byte counters or whole-training MFU.')


def run(path,output):
    started=time.monotonic();done=threading.Event();torch=None;old_flags=None;initial=None;scope=None;fixture=None;results=None;prof=None;primary=None
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Profile90s')));signal.alarm(90)
    threading.Thread(target=lambda:(done.wait(90) or os._exit(124)),daemon=True).start()
    report=dict(status='PROFILE_SETUP_OR_EXECUTION_FAILURE',cases=[],qualification={k:False for k in ('numerical','pilot','performance','hardware_limit')})
    try:
        plan=admission(path)
        # Four traces of at most16MiB each; the scalar report is separately1MiB.
        resource.setrlimit(resource.RLIMIT_FSIZE,(16*2**20,16*2**20))
        sys.path.insert(0,str(HERE));from e2b_actor_density_v1 import inherited_leases
        report['lease_FDs']=inherited_leases((3,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES')==plan['GPU']['UUID'] and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None,'Actual GPU3/CUBLASNone inherited lease')
        import torch
        import pynvml
        from safetensors.torch import load_file
        require(torch.version.git_version==plan['Torch_git'],'Actual Torch build')
        torch.set_num_threads(1);props=torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-')==plan['GPU']['UUID'].lower().removeprefix('gpu-') and [props.major,props.minor]==[8,9],'Actual SM89 allocation')
        sys.path.insert(0,str(ROOT/'grpo_workstation_lab/adapters'));import gemma_tiled_efficient_training_v8 as native
        strict=load(plan['strict_helper']['path'],'owned_scoped_attention_profile');base=load(plan['operation_source']['path'],'original_attention_operation_profile')
        old_flags=strict.flags(torch);torch.use_deterministic_algorithms(False,warn_only=False)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        initial=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID']);board_initial=pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def guard():
            while not done.wait(.05):
                rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                if rss>4*2**30 or torch.cuda.memory_allocated()>3*2**30 or pynvml.nvmlDeviceGetMemoryInfo(handle).used-board_initial>4*2**30:os._exit(125)
        threading.Thread(target=guard,daemon=True).start()
        phase_impl=profiled_implementation(base,torch);output.mkdir(exist_ok=False)
        for kind,item in plan['metadata'].items():
            meta=json.loads(Path(item['path']).read_text());base.pinned(meta['payload'])
            require(meta['completed'] and meta['kind']==kind and meta['mask_length']==1924 and meta['groups']==(2 if kind=='local' else 8) and meta['tensors']['Q']['shape'][-1]==(256 if kind=='local' else 512),'Exact represented operation contract')
            fixture=load_file(meta['payload']['path'],device='cpu')
            for policy in ('default','scoped_strict'):
                if kind=='local' and policy=='default':
                    earned=plan['earned_local_default_trace']
                    for key in ('outer_receipt','cleanup_report','trace'):base.pinned(earned[key])
                    prior=json.loads(Path(earned['outer_receipt']['path']).read_text());cleanup=json.loads(Path(earned['cleanup_report']['path']).read_text())
                    require(prior['exit_code']==1 and not prior['timed_out'] and cleanup['primary_error']['message']=='One owned CUDA profile phase span' and cleanup['flags_restored'] and cleanup['owned_allocator_cleanup_pass'] and not cleanup['secondary_cleanup_errors'],'Actual V1 annotation-reader-only failure and successful cleanup')
                    previous_trace=Path(earned['trace']['path']);summary=summarize(previous_trace)
                    require(summary['GPU_kernel_events']>0 and summary['GPU_transfer_events']>0,'Actual earned CUDA kernel/transfer trace')
                    report['cases'].append(dict(kind=kind,policy=policy,profile=summary,trace=earned['trace'],reused_actual_trace=True,source_receipt=earned['outer_receipt'],SM_clock_MHz_before=None,board_energy_joules=None,host_forward_backward_seconds=None,scope='Reuse actual V1 local-default trace after CPU/GPU duplicated annotation reader failure; source/inputs and cleanup retained. Clock/energy values were not saved before summary failed and remain unknown. No GPU operation repeated.'))
                    continue
                if policy=='scoped_strict':scope=strict.Scope(native,torch,rank=3,mode='control')
                results,_=base.implementation(torch,native,fixture,meta);results=None;gc.collect();torch.cuda.synchronize()
                if scope:scope.set_step(1,0,meta['batch_sha256'],meta['initial_adapter_sha256'],417)
                energy_before=pynvml.nvmlDeviceGetTotalEnergyConsumption(handle);SMclock=pynvml.nvmlDeviceGetClockInfo(handle,pynvml.NVML_CLOCK_SM)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False,profile_memory=False,with_stack=False) as prof:
                    results,seconds=phase_impl(torch,native,fixture,meta)
                energy_after=pynvml.nvmlDeviceGetTotalEnergyConsumption(handle);results=None;gc.collect();torch.cuda.synchronize()
                trace=output/(kind+'-'+policy+'-trace.json');prof.export_chrome_trace(str(trace));prof=None
                require(sum(p.stat().st_size for p in output.iterdir())<=64*2**20,'Profile artifact64MiB bound')
                entry=dict(kind=kind,policy=policy,host_forward_backward_seconds=seconds,SM_clock_MHz_before=SMclock,board_energy_joules=(energy_after-energy_before)/1000,energy_scope='NVML board counter around profiling context; includes profiler/observer overhead and idle, not kernel-only energy.',profile=summarize(trace),trace=dict(path=str(trace),sha256=sha(trace)))
                if scope:entry['strict_scope']=scope.finish(True);scope=None
                require(strict.flags(torch)==[False]*5,'False5 after actual profiled operation')
                report['cases'].append(entry)
            fixture=None;gc.collect();torch.cuda.synchronize()
        report.update(status='ACTUAL_SM89_ATTENTION_POLICY_COST_PROFILE_COMPLETE_ALL_QUALIFICATION_HELD',peak_allocator_bytes=torch.cuda.max_memory_allocated(),references_computed=0,FP64_contractions=0,scope='One native default/scoped-strict profile per actual retained local/global shape, one warmup each; ordering not ABBA. Profile-only phase synchronizations and trace collection preclude controlled performance qualification.')
    except BaseException as error:
        report['primary_error']=dict(type=type(error).__name__,message=str(error));error.__traceback__=None;error.__context__=None;error.__cause__=None;primary=error
    finally:
        errors=[]
        try:
            if scope:scope.finish(False)
        except BaseException as error:errors.append(dict(stage='strict_scope',type=type(error).__name__,message=str(error)))
        scope=None;fixture=None;results=None;prof=None;gc.collect()
        try:
            if torch is not None and old_flags is not None:
                torch.use_deterministic_algorithms(old_flags[0],warn_only=old_flags[1]);torch.backends.cuda.matmul.allow_tf32=old_flags[2];torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old_flags[3];torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=old_flags[4]
                report['flags_restored']=strict.flags(torch)==old_flags
        except BaseException as error:errors.append(dict(stage='flags',type=type(error).__name__,message=str(error)))
        try:
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.synchronize();torch._C._cuda_clearCublasWorkspaces();torch.cuda.empty_cache();report['final_allocator_bytes']=torch.cuda.memory_allocated();report['owned_allocator_cleanup_pass']=initial is not None and report['final_allocator_bytes']==initial
        except BaseException as error:errors.append(dict(stage='allocator',type=type(error).__name__,message=str(error)))
        report.update(secondary_cleanup_errors=errors,whole_worker_seconds=time.monotonic()-started)
        try:
            output.mkdir(exist_ok=True);body=json.dumps(report,indent=2,allow_nan=False)+'\n';require(len(body)<2**20,'Scalar report1MiB cap');(output/'profile.json').write_text(body)
        except BaseException as error:
            errors.append(dict(stage='report',type=type(error).__name__,message=str(error)))
            print(json.dumps(dict(primary_error=report.get('primary_error'),secondary_cleanup_errors=errors,receipt_written=False)),file=sys.stderr)
        finally:done.set();signal.alarm(0)
    if primary:raise primary from None
    require(not errors and report.get('flags_restored') and report.get('owned_allocator_cleanup_pass'),'Actual profiling cleanup')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan and args.output,'Root profile command')
        run(args.plan,args.output)
