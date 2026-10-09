"""Default-off world1 current-model/SAC profile; no DDP, quality or speed gate."""
import argparse
import ast
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load,sha
from e2b_gelu_product_local_sft_resume_20261008 import fork_main
from e2b_pointer_profile_v2_resume_20261008 import fork_source,install_annotations,export_annotations

UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'


def sft_main_fork(source):
    instrumented=fork_source(source)
    if instrumented.count('with_stack=True')!=1:raise ValueError('Exact profiler stack flag seam')
    instrumented=instrumented.replace('with_stack=True','with_stack=False',1)
    function,seams=fork_main(ast.parse(instrumented),'sft')
    return function,seams+['raw_trace_annotations','skip_FunctionEvent_table','with_stack_False']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--gelu-arm',choices=('native','fused'));args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"payload_reads":0}');return
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Local diagnostic180s')))
    signal.setitimer(signal.ITIMER_REAL,180)
    plan=json.loads(args.plan.read_text());arm=args.gelu_arm
    prep=HERE/f'e2b-gelu-product-local-profile-resume-20261008-{arm}-preparation-v1.json'
    prepared=json.loads(prep.read_text())
    if (args.plan.resolve()!=HERE/f'e2b-gelu-product-local-profile-resume-20261008-{arm}-admitted-plan-v2.json'
        or set(plan)-set(prepared)!={'root_source_admission'} or plan['dispatch_admitted'] is not True or plan['default_off'] is not False):
        raise ValueError('Exact root profile admission required')
    for key,value in prepared.items():
        if key not in ('source_sha256','dispatch_admitted','default_off') and plan[key]!=value:raise ValueError('Protected profile field changed: '+key)
    if not all(plan['source_sha256'].get(p)==h for p,h in prepared['source_sha256'].items()):raise ValueError('Incomplete prepared profile closure')
    for p,h in plan['source_sha256'].items():
        if sha(p)!=h:raise ValueError('Frozen profile source changed: '+p)
    review=plan['root_source_admission']
    if set(review)!={'path','sha256'} or sha(review['path'])!=review['sha256']:raise ValueError('Root source review binding')
    if (plan['gelu_arm']!=arm or plan['uuids']!=[UUID] or plan['norm_arm']!='fused' or plan['norm_candidate_ranks']!=[0]
        or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID or os.environ.get('WORLD_SIZE')!='1' or os.environ.get('LOCAL_RANK')!='0'
        or len(os.sched_getaffinity(0))!=1):raise ValueError('Exact single-CPU/world1/GPU1 profile required')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    if (torch.cuda.get_device_capability(0)!=(12,0)
        or str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').lower()!=UUID.removeprefix('GPU-').lower()):
        raise ValueError('Actual SM120 UUID differs')
    torch.cuda.set_per_process_memory_fraction(28*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    active=False;registry=None;module_properties=[];forks={};delegations=Counter();observed_calls=Counter();restores=[]
    def install(policy,framework):
        nonlocal active,registry,module_properties
        # Reuse scalar-only observer, restricting it to actual35 MLP invocations.
        import e2b_pointer_profile_v2_resume_20261008 as observer
        old=observer.CLASSES;observer.CLASSES={'Gemma4TextMLP'}
        try:registry=install_annotations(policy,framework)
        finally:observer.CLASSES=old
        if len(registry[0])!=35:raise ValueError('Actual35 current MLP modules required')
        module_properties=[dict(label='E2B/module/'+name+'/Gemma4TextMLP',hidden_size=module.hidden_size,
            intermediate_size=module.intermediate_size) for name,module in policy.named_modules() if type(module).__name__=='Gemma4TextMLP']
        if {row['intermediate_size'] for row in module_properties}!={6144,12288}:raise ValueError('Actual narrow+wide current MLP modules required')
        active=True;return registry
    def export(value,prof,output,rank):
        nonlocal active
        export_annotations(value,prof,output,rank);active=False
    def local_load(path,name):
        path=str(path);module=load(path,name);delegations[path]+=1
        kinds={plan['compact_wrapper']:'compact',plan['pointer_wrapper']:'pointer',plan['sft_worker']:'sft'}
        if path in kinds:
            if kinds[path]=='sft':
                function,seams=sft_main_fork(Path(path).read_text())
                module.__dict__.update(_install_profile_annotations=install,_export_profile_annotations=export)
            else:function,seams=fork_main(ast.parse(Path(path).read_text()),kinds[path])
            digest=hashlib.sha256(ast.dump(function,include_attributes=False).encode()).hexdigest()
            if digest!=plan['executed_main_AST_sha256'][kinds[path]]:raise ValueError('Declared private main AST differs')
            exec(compile(ast.Module(body=[function],type_ignores=[]),path+':local_profile', 'exec'),module.__dict__)
            forks[path]=dict(kind=kinds[path],original_source_sha256=sha(path),executed_main_AST_sha256=digest,seams=seams)
        if path in (plan['gelu_entry'],plan['norm_entry'],plan['composition_entry'],plan['compact_wrapper'],plan['pointer_wrapper']):module.load=local_load
        if path==plan['gelu_kernel']:
            original_forward=module.forward;original_backward=module.GELUProduct.backward
            def scoped_forward(gate,up):
                if not active:return original_forward(gate,up)
                observed_calls['custom_forward_'+str(gate.shape[-1])]+=1
                with torch.profiler.record_function('E2B/GELU/custom_forward/'+str(gate.shape[-1])):return original_forward(gate,up)
            def scoped_backward(ctx,incoming):
                if not active:return original_backward(ctx,incoming)
                observed_calls['custom_backward_'+str(incoming.shape[-1])]+=1
                with torch.profiler.record_function('E2B/GELU/custom_backward/'+str(incoming.shape[-1])):return original_backward(ctx,incoming)
            module.forward=scoped_forward;module.GELUProduct.backward=staticmethod(scoped_backward)
            restores.append((module,original_forward,original_backward))
        return module
    completed=False;error=None
    try:
        entry=local_load(plan['gelu_entry'],'_e2b_local_profile_gelu_entry')
        sys.argv=[plan['gelu_entry'],'--run','--plan',str(args.plan),'--output',str(args.output),'--gelu-arm',arm]
        entry.main()
        rows=registry[1] if registry else []
        widths={item['input_metadata'][0]['shape'][-1] for item in rows}
        if (active or not rows or widths!={1536} or {row['kind'] for row in forks.values()}!={'compact','pointer','sft'}
            or delegations[plan['sft_worker']]!=1 or torch.distributed.is_initialized()):raise ValueError('Actual local profile route/MLP/domain/closure failed')
        if not all(len(m['shape'])==3 and m['shape'][0]==1 and 0<m['shape'][1]<=8192 for row in rows for m in row['input_metadata']):
            raise ValueError('Actual B1 current retained input shape violated')
        if arm=='fused' and not all(observed_calls[k]>0 for k in ('custom_forward_6144','custom_forward_12288','custom_backward_6144','custom_backward_12288')):
            raise ValueError('Actual narrow+wide firstorder profile coverage missing')
        completed=True
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        if registry:
            for module,original in registry[0]:module.forward=original
        for module,original_forward,original_backward in restores:
            module.forward=original_forward;module.GELUProduct.backward=staticmethod(original_backward)
        args.output.mkdir(parents=True,exist_ok=True)
        witness=dict(schema='e2b_gelu_product_local_model_profile_runtime_v1',completed=completed,error=error,
            arm=arm,rank=0,world_size=1,physical_GPU=1,UUID=UUID,capability=[12,0],plan_sha256=sha(args.plan),entry_sha256=sha(__file__),
            source_main_forks=forks,original_SFT_delegations=delegations[plan['sft_worker']],
            profile_repetition=1,warmup_repetition=0,original_examples_per_update=6,actual_microbatch_size=1,
            original_loss_weight='world1/global_target_tokens; six original B1 examples sequentially per update',
            distributed_initialized=torch.distributed.is_initialized(),original_SAC_policy_unchanged=True,observer_tensor_clones=0,
            observer_retained_tensor_references=0,raw_chrome_trace='rank0.trace.json',module_metadata='rank0.source-attribution.json',
            FunctionEvent_decoding=False,key_averages_table=False,with_stack=False,record_shapes=False,
            module_properties=module_properties,custom_profile_calls=dict(observed_calls),
            original_methods_restored=True,CPU_affinity=sorted(os.sched_getaffinity(0)),torch_threads=torch.get_num_threads(),
            torch_interop_threads=torch.get_num_interop_threads(),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(0),
            fullsix_gradient_equivalence_claim=False,quality_admission=False,performance_qualified=False,automatic_promotion=False,
            scope='Actual35layer current Norm/MLP/SAC context on one SM120. Raw diagnostic timings alone do not qualify sixrank criticalpath, PCIe traffic, training throughput or hardware ceilings.')
        with (args.output/'gelu-product-local-profile-runtime.json').open('x') as f:json.dump(witness,f,indent=2,allow_nan=False);f.write('\n')
        signal.setitimer(signal.ITIMER_REAL,0)
    if witness['wall_seconds']>180 or witness['peak_RSS_bytes']>48*2**30 or witness['peak_allocator_reserved_bytes']>28*2**30:
        raise ValueError('Strict local profile resource cap exceeded')


if __name__=='__main__':main()
