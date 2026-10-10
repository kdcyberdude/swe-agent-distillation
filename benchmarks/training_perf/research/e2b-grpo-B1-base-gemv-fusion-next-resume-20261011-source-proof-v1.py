"""Pure-stdlib source/driver/admission controls; GPU arithmetic is not executed."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import struct
import sys
import time
from types import FunctionType,SimpleNamespace

H=Path(__file__).resolve().parent;P='e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-'

def require(ok,message):
    if not ok:raise ValueError(message)

def module(path,name):
    raw=path.read_bytes();ns=dict(__file__=str(path),__name__=name)
    exec(compile(raw,str(path),'exec'),ns);return ns,raw

def bf16(value):
    word=struct.unpack('<I',struct.pack('<f',value))[0]
    word=(word+0x7fff+((word>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',word))[0]

def main():
    start=time.perf_counter();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45/empty CUDA')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    logical=0
    def audit(event,args):
        nonlocal logical
        if event=='import':require(str(args[0]).split('.')[0] not in ('torch','vllm','triton','numpy'),'No framework import')
        require(event not in ('subprocess.Popen','os.system','os.posix_spawn','socket.connect'),'No launch/network')
        if event!='open' or isinstance(args[0],int):return
        p=Path(os.fsdecode(args[0]));mode=args[1];flags=args[2] if type(args[2]) is int else 0
        write=isinstance(mode,str) and any(c in mode for c in ('w','a','x','+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT)
        if write:require(p==H/(P+'source-proof-v1.json'),'Only owned source receipt');return
        require('/gpu_queue/jobs/' not in str(p) and not str(p).endswith(('.safetensors','.so','.pt','.trace.json')),'No job/model/library/trace payload')
        if p.is_file():
            n=p.stat().st_size;require(n<=2*2**20 and logical+n<=32*2**20,'Source proof cost');logical+=n
    sys.addaudithook(audit)
    candidate,raw=module(H/(P+'candidate-v1.py'),'_B1_candidate_source')
    worker,worker_raw=module(H/(P+'worker-v1.py'),'_B1_worker_source')
    prep_path=H/(P+'preparation-v1.json');prep=json.loads(prep_path.read_bytes())
    require([[a,b,list(c),list(d)] for a,b,c,d in candidate['CASES']]==prep['cases'],'Exact prepared case identities')
    config=json.loads(Path(prep['model_config']['path']).read_bytes())['text_config']
    adapter=json.loads(Path(prep['adapter_config']['path']).read_bytes())
    require(config['hidden_size']==1536 and config['intermediate_size']==6144 and config['use_double_wide_mlp'] is True
            and config['num_attention_heads']==8 and config['num_key_value_heads']==1 and config['head_dim']==256 and config['global_head_dim']==512
            and config['attention_bias'] is False and config['num_hidden_layers']==35 and config['num_kv_shared_layers']==20
            and adapter['r']==32 and adapter['target_modules']==['q_proj','v_proj'],'Source-derived geometry/active targets')
    tree=ast.parse(candidate['KERNEL_SOURCE']);kernel=tree.body[0]
    require(kernel.name=='fused_b1' and not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('atomic_add','dot') for n in ast.walk(kernel)),'Bounded direct FP32 streaming reductions/no atomics or TF32 dot')
    source=candidate['KERNEL_SOURCE']
    require('base_rounded=base.to(tl.bfloat16).to(tl.float32)' in source
            and ').to(tl.bfloat16).to(tl.float32)\n        weight_b=' in source
            and 'adapter=tl.sum(scratch*weight_b,1).to(tl.bfloat16).to(tl.float32)' in source
            and 'result=(base_rounded+adapter).to(tl.bfloat16)' in source,'Exact base/scratch/product/add BF16 boundaries')
    require(candidate['epilogue_scalar'](1.002,.002,bf16)==1 and bf16(1.002+.002)!=1,'Changed arithmetic caught if base/product boundaries are merged')
    native=lambda *a:None;require(candidate['make'](native) is native,'Default-off identity')
    negatives=[]
    for kwargs in (dict(enabled=1),dict(enabled=True,capability=(9,0))):
        try:candidate['make'](native,**kwargs)
        except ValueError:negatives.append('invalid_optin_or_capability')
        else:raise AssertionError('opt-in')
    launches=[]
    class FakeKernel:
        def __init__(self,fn):
            require(inspect.getsource(fn)==source.strip()+'\n','Actual dynamic kernel inspect source/linecache provenance')
        def __getitem__(self,grid):
            def launch(*args,**kw):
                require(grid==((kw['N']+3)//4,) and kw['BN']==4 and kw['BK']==512 and kw['num_warps']==4
                        and kw['enable_fp_fusion'] is False and kw['SLICES'] in (1,2,3),'Actual fixed launch and rounding scope')
                launches.append((grid,kw))
            return launch
    backend=SimpleNamespace(jit=FakeKernel,cdiv=lambda a,b:(a+b-1)//b);tl=SimpleNamespace(constexpr=object())
    # Clone only the two imports into strict RAM backend collaborators. The
    # original make body, dynamic compilation, validation and launch execute.
    make_node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='make')
    make_source=ast.get_source_segment(raw.decode(),make_node)
    require(make_source.count('    import triton\n    import triton.language as tl\n')==1,'Exact backend-only CPU fixture seam')
    private=make_source.replace('    import triton\n    import triton.language as tl\n','    triton=_backend\n    tl=_tl\n')
    ns=dict(candidate,_backend=backend,_tl=tl);exec(compile(private,str(H/(P+'candidate-v1.py'))+':strict_RAM_backend','exec'),ns)
    modified=ns['make'](native,enabled=True,capability=(12,0))
    next_pointer=0;device=SimpleNamespace(type='cuda')
    class Tensor:
        def __init__(self,shape,dtype):
            nonlocal next_pointer
            next_pointer+=1;self.pointer=next_pointer;self.shape=shape;self.dtype=dtype;self.device=device;self.contiguous=True
        def is_contiguous(self):return self.contiguous
        def untyped_storage(self):return SimpleNamespace(data_ptr=lambda:self.pointer)
    def operands(case):
        _,k,widths,active=case;n=sum(widths)
        return [Tensor((1,k),'torch.bfloat16'),Tensor((n,k),'torch.bfloat16'),
                Tensor((len(widths),1,32),'torch.float32') if any(active) else None,
                Tensor((n,32),'torch.bfloat16') if any(active) else None,Tensor((1,n),'torch.bfloat16')]
    for case in candidate['CASES']:
        args=operands(case);require(modified(case,*args) is args[-1],'Actual six guarded launches')
    case=candidate['CASES'][0]
    for name,change in [('prefill',lambda a:setattr(a[0],'shape',(2,1536))),('base_FP32',lambda a:setattr(a[1],'dtype','torch.float32')),
                        ('scratch_BF16',lambda a:setattr(a[2],'dtype','torch.bfloat16')),('rank16',lambda a:setattr(a[2],'shape',(3,1,16))),
                        ('noncontiguous',lambda a:setattr(a[1],'contiguous',False)),('foreign_device',lambda a:setattr(a[1],'device',SimpleNamespace(type='cpu'))),
                        ('output_alias',lambda a:setattr(a[-1],'pointer',a[0].pointer))]:
        args=operands(case);change(args);count=len(launches)
        try:modified(case,*args)
        except ValueError:require(len(launches)==count,'Rejection before launch');negatives.append(name)
        else:raise AssertionError(name)
    # Execute the unchanged actual admission function with exactly published
    # source bytes, declared RAM outputs and fresh root-only metadata.
    payloads={path:Path(path).read_bytes() for path in prep['source_sha256']}
    require(all(hashlib.sha256(value).hexdigest()==prep['source_sha256'][path] for path,value in payloads.items()),'Every current source pin')
    prep_raw=prep_path.read_bytes();payloads[str(prep_path)]=prep_raw
    review_path='/RAM/independent-review.json';out='/RAM/result.json';plan_path='/RAM/plan.json'
    review=dict(source_review_passed=True,blockers=[],reviewed_source_sha256=prep['source_sha256'])
    def encoded(x):return json.dumps(x,sort_keys=True).encode()
    payloads[review_path]=encoded(review)
    plan=dict(schema='root_admitted_e2b_B1_base_gemv_fusion_operation_v1',root_admitted=True,independent_source_review_passed=True,default_off=False,
              budget=worker['BUDGET'],timing=worker['TIMING'],GPU_UUID=worker['GPU_UUID'],preparation_sha256=hashlib.sha256(prep_raw).hexdigest(),
              source_sha256=prep['source_sha256'],cases=prep['cases'],fixture_modes=['random','paired_cancellation'],
              independent_review=dict(path=review_path,bytes=len(payloads[review_path]),sha256=hashlib.sha256(payloads[review_path]).hexdigest()))
    class RAMPath:
        def __init__(self,value):self.value=str(value)
        def __str__(self):return self.value
        def __fspath__(self):return self.value
        def __truediv__(self,value):return RAMPath(self.value+'/'+str(value))
        def is_absolute(self):return self.value.startswith('/')
        def stat(self):return SimpleNamespace(st_size=len(payloads[self.value]))
        def read_bytes(self):return payloads[self.value]
        def exists(self):return self.value in payloads
        def is_dir(self):return self.value=='/RAM'
        @property
        def parent(self):return RAMPath(self.value.rsplit('/',1)[0])
        def with_suffix(self,suffix):return RAMPath(self.value.rsplit('.',1)[0]+suffix)
    env=dict(CUDA_VISIBLE_DEVICES=worker['GPU_UUID'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    admission=FunctionType(worker['admission'].__code__,dict(worker,Path=RAMPath,H=RAMPath(H),
        os=SimpleNamespace(environ=env,sched_getaffinity=lambda _:set((0,1,2))),
        sha=lambda p:hashlib.sha256(payloads[str(p)]).hexdigest()))
    def enter(value):payloads[plan_path]=encoded(value);return admission(RAMPath(plan_path),RAMPath(out))
    enter(plan)
    for name,change in [('root_false',lambda p:p.update(root_admitted=False)),('review_false',lambda p:p.update(independent_source_review_passed=False)),
                        ('changed_budget',lambda p:p['budget'].update(wall_seconds=241)),('changed_geometry',lambda p:p['cases'][0].__setitem__(1,1537)),
                        ('missing_source',lambda p:p['source_sha256'].pop(next(iter(p['source_sha256'])))),
                        ('source_superset',lambda p:p['source_sha256'].update({'/RAM/extra.py':'0'*64})),('changed_fixture',lambda p:p.update(fixture_modes=['random']))]:
        bad=copy.deepcopy(plan);change(bad)
        try:enter(bad)
        except ValueError:negatives.append(name)
        else:raise AssertionError(name)
    prior_review=payloads[review_path];bad=copy.deepcopy(review);bad['reviewed_source_sha256'].pop(str(H/(P+'candidate-v1.py')))
    payloads[review_path]=encoded(bad);badplan=copy.deepcopy(plan);badplan['independent_review']=dict(path=review_path,bytes=len(payloads[review_path]),sha256=hashlib.sha256(payloads[review_path]).hexdigest())
    try:enter(badplan)
    except ValueError:negatives.append('missing_published_candidate_provider')
    else:raise AssertionError('provider')
    payloads[review_path]=prior_review;payloads[out]=b'{}'
    try:enter(plan)
    except ValueError:negatives.append('existing_output')
    else:raise AssertionError('output')
    del payloads[out];payloads['/RAM/result.failure.json']=b'{}'
    try:enter(plan)
    except ValueError:negatives.append('retained_failure')
    else:raise AssertionError('failure')
    saved=sys.argv;sys.argv=[str(H/(P+'worker-v1.py'))]
    try:exec(compile(worker_raw,str(H/(P+'worker-v1.py')),'exec'),dict(__name__='__main__',__file__=str(H/(P+'worker-v1.py'))))
    finally:sys.argv=saved
    require(not any(k in sys.modules for k in ('torch','vllm','triton','numpy')),'No actual framework loaded')
    result=dict(schema='e2b_B1_base_gemv_fusion_source_proof_v1',source_preparation_passed=True,gates=10,negative_controls=negatives,
        source_sha256=prep['source_sha256'],six_actual_guarded_RAM_launches=len(candidate['CASES']),
        CPU_driver_scope='Actual make/validation/launch body, replacing only backend imports with strict RAM symbolic decorators; GPU kernel was not executed',
        real_admission_RAM_same_published_map=True,numerical_boundary_scalar_counterexample_passed=True,
        GPU_compilation_reference_errors_performance_actor_fit_sampling_quality='HELD; require independently admitted GPU operation screen',
        actual_framework_GPU_model_header_DSO_trace_archive_job_reads=0,
        CPU45_cost=dict(source_read_bytes=logical,wall_seconds=time.perf_counter()-start,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    with (H/(P+'source-proof-v1.json')).open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(passed=True,gates=10,negatives=len(negatives),cost=result['CPU45_cost'])))

if __name__=='__main__':main()
