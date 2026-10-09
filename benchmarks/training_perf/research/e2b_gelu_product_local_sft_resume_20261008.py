"""Default-off one-SM120 source fork; no distributed/performance/quality claim."""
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
sys.path.insert(0,str(HERE))
from e2b_compact_sft_resume_20261008 import load,sha

UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'


def fork_main(tree,kind):
    """Private exact main-function clones; all arithmetic statements unchanged."""
    function=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main'))
    changed=[]
    if kind in ('compact','pointer'):
        for n in ast.walk(function):
            if isinstance(n,ast.Compare) and ast.unparse(n)=="os.environ.get('WORLD_SIZE') != '6'":
                n.comparators[0].value='1';changed.append('WORLD_SIZE_guard_6_to_1')
        if changed!=['WORLD_SIZE_guard_6_to_1']:raise ValueError('One original wrapper world guard required')
    elif kind=='sft':
        for n in ast.walk(function):
            if isinstance(n,ast.If) and ast.unparse(n.test)=="varying and (not args.trajectory or args.assignment != 'original' or world != 6 or (args.repeats < 1))":
                comparisons=[x for x in ast.walk(n.test) if isinstance(x,ast.Compare) and ast.unparse(x)=='world != 6']
                if len(comparisons)!=1:raise ValueError('Exact changing-batch world admission guard')
                comparisons[0].comparators[0].value=1;changed.append('varying_world_guard_6_to_1')
            if isinstance(n,ast.Call) and ast.unparse(n)=='torch.set_num_threads(4)':
                n.args[0].value=1;changed.append('CPU_threads_4_to_1')
        if set(changed)!={'varying_world_guard_6_to_1','CPU_threads_4_to_1'} or len(changed)!=2:
            raise ValueError('Two exact original SFT admission/resource seams required')
    else:raise ValueError('Unknown local source fork')
    return ast.fix_missing_locations(function),changed


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--gelu-arm',choices=('native','fused'))
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print(json.dumps(dict(status='DEFAULT_OFF',GPU_calls=0,framework_imports=0,automatic_promotion=False)));return
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Local SFT170s')))
    signal.setitimer(signal.ITIMER_REAL,170)
    if not args.plan or not args.output or not args.gelu_arm:raise ValueError('Explicit local pilot paths/arm required')
    plan=json.loads(args.plan.read_text());arm=args.gelu_arm
    expected_name=f'e2b-gelu-product-local-sft-resume-20261008-{arm}-admitted-plan-v2.json'
    if (args.plan.resolve()!=HERE/expected_name or not plan['dispatch_admitted'] or not plan['default_off'] is False
        or plan['gelu_arm']!=arm or plan['norm_arm']!='fused' or plan['norm_candidate_ranks']!=[0]
        or plan['uuids']!=[UUID] or os.environ.get('CUDA_VISIBLE_DEVICES')!=UUID
        or os.environ.get('WORLD_SIZE')!='1' or os.environ.get('LOCAL_RANK')!='0'
        or len(os.sched_getaffinity(0))!=1):raise ValueError('Exact one-rank SM120 root admission required')
    for path,digest in plan['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Frozen local source changed: '+path)
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    if (torch.cuda.get_device_capability(0)!=(12,0)
        or str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').lower()!=UUID.removeprefix('GPU-').lower()):
        raise ValueError('Actual GPU1 UUID/capability differs')
    torch.cuda.set_per_process_memory_fraction(28*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    forks={};load_counts=Counter();modules={};canonical_MLP=Gemma4TextMLP.forward
    def observe(module,value):
        key=str(id(module));shape=list(value.shape)
        row=modules.setdefault(key,dict(class_name=type(module).__name__,intermediate_size=module.intermediate_size,
            hidden_size=module.hidden_size,calls=0,input_shapes=[],all_B1_admitted_shape=True))
        row['calls']+=1
        if shape not in row['input_shapes']:row['input_shapes'].append(shape)
        row['all_B1_admitted_shape']&=(len(shape)==3 and shape[0]==1 and 0<shape[1]<=8192 and shape[2]==1536)
    def native_forward(module,value):
        observe(module,value);return canonical_MLP(module,value)
    def local_load(path,name):
        path=str(path);module=load(path,name);load_counts[path]+=1
        kinds={plan['compact_wrapper']:'compact',plan['pointer_wrapper']:'pointer',plan['sft_worker']:'sft'}
        if path in kinds:
            source=Path(path).read_text();function,seams=fork_main(ast.parse(source),kinds[path])
            tree_sha=hashlib.sha256(ast.dump(function,include_attributes=False).encode()).hexdigest()
            exec(compile(ast.Module(body=[function],type_ignores=[]),path,'exec'),module.__dict__)
            forks[path]=dict(kind=kinds[path],original_source_sha256=sha(path),executed_main_AST_sha256=tree_sha,
                seams=seams,canonical_file_preserved=module.__file__==path)
        if path in (plan['gelu_entry'],plan['norm_entry'],plan['composition_entry'],plan['compact_wrapper'],plan['pointer_wrapper']):
            module.load=local_load
        return module
    completed=False;error=None
    try:
        Gemma4TextMLP.forward=native_forward
        gelu=local_load(plan['gelu_entry'],'_e2b_local_gelu_original_entry')
        canonical_install=gelu.install
        def installed(MLP,framework,kernel,calls):
            original=canonical_install(MLP,framework,kernel,calls);current=MLP.forward
            def observed(module,value):
                observe(module,value);return current(module,value)
            MLP.forward=observed
            return original
        gelu.install=installed
        sys.argv=[plan['gelu_entry'],'--run','--plan',str(args.plan),'--gelu-arm',arm,'--output',str(args.output)]
        gelu.main()
        if (set(row['kind'] for row in forks.values())!={'compact','pointer','sft'}
            or load_counts[plan['sft_worker']]!=1 or len(modules)!=35
            or not all(row['all_B1_admitted_shape'] for row in modules.values())
            or {row['intermediate_size'] for row in modules.values()}!={6144,12288}):
            raise ValueError('Actual local source/35-MLP/B1/domain coverage incomplete')
        if torch.distributed.is_initialized():raise ValueError('One-rank diagnostic unexpectedly initialized distributed state')
        completed=True
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        Gemma4TextMLP.forward=canonical_MLP;args.output.mkdir(parents=True,exist_ok=True)
        witness=dict(schema='e2b_gelu_product_local_SFT_runtime_v1',completed=completed,error=error,
            arm=arm,rank=0,world_size=1,physical_GPU=1,UUID=UUID,capability=[12,0],
            plan_sha256=sha(args.plan),entry_sha256=sha(__file__),source_main_forks=forks,
            source_SFT_forks=1,source_wrapper_guard_forks=2,original_SFT_delegations=load_counts[plan['sft_worker']],
            inherited_zero_sourcefork_metadata_is_superseded=True,
            modules=list(modules.values()),observer_retained_tensor_references=0,
            observer_tensor_clones=0,canonical_MLP_method_restored=True,
            distributed_initialized=torch.distributed.is_initialized(),CPU_affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(0),wall_seconds=time.monotonic()-began,
            global_examples_per_update=6,actual_microbatch_size=1,heldout_forward_calls=0,
            six_rank_DDP_qualified=False,quality_reuse_eligible=False,performance_qualified=False,automatic_promotion=False)
        with (args.output/'gelu-product-local-runtime.json').open('x') as f:json.dump(witness,f,indent=2,allow_nan=False);f.write('\n')
        signal.setitimer(signal.ITIMER_REAL,0)
    if witness['wall_seconds']>170 or witness['peak_RSS_bytes']>32*2**30 or witness['peak_allocator_reserved_bytes']>28*2**30:
        raise ValueError('Original local resource cap exceeded')


if __name__=='__main__':main()
