"""Independent source-only small GRPO operation review; no framework or GPU."""
import ast,builtins,contextlib,hashlib,io,json,math,os,resource,signal,sys,tempfile,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import FunctionType,ModuleType,SimpleNamespace
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
AUTHOR='e2b-grpo-inference-megakernel-resume-20261011-';P='e2b-grpo-inference-independent-resume-20261011-'
OUTPUT=H/(P+'source-review-v1.json');MD=H/(P+'source-review-v1.md')
FROZEN={'candidate-v1.py':('fa1a7499cfc45dee48c4633863848fd21e5da19b2ded62fbf05bc9604a366d48',2081),
    'operation-worker-v1.py':('1db517ea1018bdc37c64e9506aae0ccb9ba36db369626f10f61cf494e74c0aab',7134),
    'source-proof-v1.py':('6686c1f37979da5d573e36f9460c5db81bfd67e31bb38965d1366334f83aab39',19969),
    'source-proof-v1.json':('6bd6101f0214ac83861c0e4e5e4f6aa5021a20a57a7dd7ea8b5cdda9b53dc5ed',12970),
    'preparation-v1.json':('5a1444d1bcae68f0e4af3b3c18e27e35e6b5a5ad06444642fd9c68b59d87449f',4689),
    'evidence-map-v1.json':('f423461a9a8cd95d926d505fe487ad37f758b2adeabb4f5efe96febf327e49ca',30519),
    'evidence-map-v1.md':('d253d901536d515e1a104ecb23d3b5431a856f19660ff55253c8a4f4b0fd67c5',2226)}
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def module(path,name):
    value=ModuleType(name);value.__file__=str(path);exec(compile(path.read_bytes(),str(path),'exec'),vars(value));return value
def reject(call):
    try:call()
    except (ValueError,AssertionError,KeyError):return
    raise AssertionError('Invalid source control admitted')
def main():
    started=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/e2b_independent_no_bytecode_'+str(os.getpid())
    tempfile.tempdir='/tmp'
    temporary=[];reads={};oldtemp=tempfile.TemporaryDirectory
    class Temporary(oldtemp):
        def __enter__(self):name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=Temporary
    def audit(event,args):
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','numpy','triton','vllm','transformers','safetensors','pynvml')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:assert path in (OUTPUT,MD) or any(path.is_relative_to(t) for t in temporary),'Only own review and declared temporary writes';return
        if any(path.is_relative_to(t) for t in temporary) or not path.is_relative_to(ROOT) or not path.exists():return
        assert path.suffix in ('.py','.json','.md') and path.stat().st_size<=1<<20 and '/results/' not in str(path)
        assert path.is_relative_to(H) or '/site-packages/vllm/' in str(path),'Source metadata only'
        reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
    sys.addaudithook(audit)
    try:
        packet={}
        for name,(digest,size) in FROZEN.items():
            path=H/(AUTHOR+name);assert path.stat().st_mode&0o222==0;ref=pin(path);assert (ref['sha256'],ref['bytes'])==(digest,size);packet[name]=ref
        prep=json.loads((H/(AUTHOR+'preparation-v1.json')).read_bytes());proof=json.loads((H/(AUTHOR+'source-proof-v1.json')).read_bytes())
        assert proof['passed'] and all(proof['gates'].values()) and prep['default_off'] and not prep['dispatch_allowed']
        sources={}
        for path,digest in prep['source_sha256'].items():ref=pin(Path(path));assert ref['sha256']==digest;sources[path]=ref
        candidate=module(H/(AUTHOR+'candidate-v1.py'),'independent_candidate');worker=module(H/(AUTHOR+'operation-worker-v1.py'),'independent_operation_worker')
        installed=candidate.EXPAND.read_text();kernel=(candidate.EXPAND.parent/'kernel_utils.py').read_text();utils=(candidate.EXPAND.parent/'utils.py').read_text()
        assert sources[str(candidate.EXPAND)]['sha256']==candidate.EXPAND_SHA
        getter=next(n for n in ast.parse(utils).body if isinstance(n,ast.FunctionDef) and n.name=='get_lora_op_configs');getter.decorator_list=[]
        ns=dict(is_batch_invariant=False,load_lora_op_config=lambda *_:None,logger=SimpleNamespace(warning_once=lambda *_:None),next_power_of_2=lambda n:1<<(n-1).bit_length(),Any=object)
        exec(compile(ast.Module(body=[getter],type_ignores=[]),'<installed_config_selector_source>','exec'),ns);native_getter=ns['get_lora_op_configs']
        metadata=ModuleType('independent_installed_expand_descriptor');metadata.__file__=str(candidate.EXPAND)
        metadata.get_lora_op_configs=native_getter
        metadata.torch=SimpleNamespace(Tensor=object,float16='FP16',bfloat16='BF16',float32='FP32',inference_mode=lambda:lambda fn:fn)
        metadata.envs=SimpleNamespace(VLLM_LORA_ENABLE_DUAL_STREAM=False);metadata.supports_pdl=lambda _:False;metadata.triton=SimpleNamespace(cdiv=lambda a,b:(a+b-1)//b)
        class Tensor:
            def __init__(self,shape,dtype='BF16',value=None):self.shape=shape;self.dtype=dtype;self.device='descriptor';self.value=value
            def size(self,i):return self.shape[i]
            def stride(self,i):return math.prod(self.shape[i+1:])
            def is_contiguous(self):return True
            def numel(self):return math.prod(self.shape)
            def item(self):return self.value
        class Kernel:
            def __init__(self):self.calls=[]
            def __getitem__(self,grid):
                def call(*args,**kwargs):self.calls.append((grid,args,kwargs))
                return call
        launch=Kernel();metadata._lora_expand_kernel=launch
        metadata._get_lora_b_ptr=lambda weights,offset,device:(0,'declared_native_pointer',32,32,1,tuple(w.shape[-2] for w in weights),len(set(w.shape[-2] for w in weights))==1,max(w.shape[-2] for w in weights))
        fn=next(n for n in ast.parse(installed).body if isinstance(n,ast.FunctionDef) and n.name=='_lora_expand');fn.decorator_list=[]
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(candidate.EXPAND),'exec'),vars(metadata));native_fn=metadata._lora_expand
        def baseline(*args,**kwargs):return native_fn(*args,**kwargs)
        baseline.__wrapped__=native_fn;metadata._lora_expand=baseline
        assert candidate.make_expand(metadata) is baseline
        modified=candidate.make_expand(metadata,enabled=True,capability=(12,0))
        assert modified.__code__ is native_fn.__code__ and modified.__defaults__==native_fn.__defaults__ and modified.__closure__==native_fn.__closure__
        assert modified.__kwdefaults__==native_fn.__kwdefaults__ and metadata.get_lora_op_configs is native_getter
        assert {k for k in vars(metadata) if modified.__globals__[k] is not vars(metadata)[k]}=={'get_lora_op_configs'}
        kernel_call=next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Subscript) and isinstance(n.func.value,ast.Name) and n.func.value.id=='_lora_expand_kernel')
        BM=next(i for i,a in enumerate(kernel_call.args) if isinstance(a,ast.Name) and a.id=='BLOCK_M')
        descriptors=[]
        for widths in worker.CASES:
            for dtype in ('FP32','BF16'):
                x=Tensor((len(widths),1,32),dtype);weights=[Tensor((1,1,n,32)) for n in widths];out=Tensor((1,sum(widths)))
                args=[Tensor((1,)),Tensor((1,)),Tensor((2,)),Tensor((3,)),Tensor((2,)),Tensor((1,),value=False),Tensor((1,),value=1)]
                baseline(x,weights,out,*args,offset_start=0,add_inputs=True);modified(x,weights,out,*args,offset_start=0,add_inputs=True)
                native,cand=launch.calls[-2:];assert native[0]==cand[0] and native[2]==cand[2]
                assert [i for i,(a,b) in enumerate(zip(native[1],cand[1])) if a!=b]==[BM] and (native[1][BM],cand[1][BM])==(64,16)
                descriptors.append(dict(widths=list(widths),input_dtype=dtype,output_width=sum(widths),grid=list(native[0]),changed_argument=BM))
        negative=[];kwargs=dict(batch=1,rank=32,max_loras=2,num_slices=1,hidden_size=1536,add_inputs=True)
        for key,value in [('batch',2),('rank',16),('max_loras',3),('num_slices',4),('hidden_size',262144),('add_inputs',False)]:reject(lambda key=key,value=value:candidate.specialize_config(native_getter,'expand',**{**kwargs,key:value}));negative.append(key)
        reject(lambda:candidate.make_expand(metadata,enabled=True,capability=(8,9)));negative.append('wrong_architecture')
        # Installed arithmetic and reference boundaries: no actor/sampler arithmetic is replaced.
        for text in ('dtype=tl.float32','tiled_a = tiled_a.to(b_dtype)','accumulator += tl.dot(tiled_a, tiled_b)','tiled_c = accumulator.to(cur_lora_ptr.dtype.element_ty)','tiled_c += tiled_out','tl.store(c_ptr, tiled_c, mask=c_mask)'):assert text in kernel
        worker_source=(H/(AUTHOR+'operation-worker-v1.py')).read_text();tree=ast.parse(worker_source)
        for text in ('torch.backends.cuda.matmul.allow_tf32=False','torch.backends.cudnn.allow_tf32=False','x[i,0].bfloat16().float()@w[0,0].float().T','reference=(reference+initial).bfloat16()',"outputs[arm].copy_(initial);torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True)","orders=[('native','candidate'),('candidate','native')]*6",'for _ in range(8):','end.synchronize()'):
            assert text in worker_source
        assert prep['cases']==[list(c) for c in worker.CASES] and prep['rank']==32 and prep['max_loras']==1 and prep['metadata_slots']==2
        assert prep['budget']==worker.BUDGET and prep['numerical_gates']['pointwise_atol']==1/512 and prep['numerical_gates']['pointwise_rtol']==1/128
        assert "energy_joules=None" in worker_source and "model_loaded=False,learner_invoked=False" in worker_source
        with tempfile.TemporaryDirectory(prefix='e2b_independent_entry_') as directory:
            root=Path(directory);plan_path=root/'plan.json';output=root/'output.json';seen=[]
            plan=dict(schema='root_admitted_e2b_lora_expand_SM120_operation_v1',root_admitted=True,default_off=False,independent_source_review_passed=True,
                budget=deepcopy(worker.BUDGET),GPU_UUID=worker.UUID,cases=[list(c) for c in worker.CASES],source_sha256=deepcopy(prep['source_sha256']),preparation_sha256=packet['preparation-v1.json']['sha256'])
            class StopBeforeFramework(Exception):pass
            def importing(name,*args,**kwargs):
                if name=='torch':seen.append('pre_framework');raise StopBeforeFramework()
                return builtins.__import__(name,*args,**kwargs)
            scope={**vars(worker),'os':SimpleNamespace(environ={**os.environ,'CUDA_VISIBLE_DEVICES':worker.UUID},sched_getaffinity=lambda _:{44,45,46}),
                '__builtins__':{**vars(builtins),'__import__':importing}}
            actual=FunctionType(worker.run.__code__,scope,argdefs=worker.run.__defaults__)
            def invoke(value):plan_path.write_text(json.dumps(value));seen.clear();actual(plan_path,output)
            try:invoke(plan)
            except StopBeforeFramework:assert seen==['pre_framework'] and not output.exists()
            else:raise AssertionError('Valid source plan did not stop before framework')
            for key,value in [('root_admitted',False),('default_off',True),('independent_source_review_passed',False),('GPU_UUID','GPU-other'),('cases',[[1]]),('budget',{})]:
                reject(lambda key=key,value=value:invoke({**plan,key:value}));assert not seen;negative.append('plan_'+key)
            bad=deepcopy(plan);bad['source_sha256'].pop(str(candidate.EXPAND));reject(lambda:invoke(bad));assert not seen;negative.append('missing_kernel_source')
            scope['os'].environ['CUDA_VISIBLE_DEVICES']='';reject(lambda:invoke(plan));assert not seen;negative.append('wrong_allocation')
            scope['os'].environ['CUDA_VISIBLE_DEVICES']=worker.UUID;scope['os'].environ.pop('NUMEXPR_NUM_THREADS')
            reject(lambda:invoke(plan));assert not seen;negative.append('queue_missing_NUMEXPR_before_framework')
            previous=sys.argv;sys.argv=[str(H/(AUTHOR+'operation-worker-v1.py'))]
            try:
                stream=io.StringIO()
                with contextlib.redirect_stdout(stream):exec(compile(worker_source,str(H/(AUTHOR+'operation-worker-v1.py')),'exec'),dict(__name__='__main__',__file__=str(H/(AUTHOR+'operation-worker-v1.py'))))
                assert 'HELD default-off' in stream.getvalue()
            finally:sys.argv=previous
        assert not any(k in sys.modules for k in ('torch','vllm','triton','numpy','safetensors'))
        gates=dict(frozen_packet_and_installed_source_pins_exact=True,private_native_code_globals_kernel_helpers_preserved=True,
            only_BM64_to16_six_operation_descriptor_variants=True,B1_rank32_adapter_slice_grid_and_CAST_TYPE_unchanged=True,
            BF16_product_and_base_add_FP32_reference_boundaries_correct=True,TF32_disabled_before_reference=True,
            balanced_paired_warm_timing_reset_outside_events=True,energy_unmeasured_and_all_fullcycle_quality_held=True,
            exact_source_plan_and_allocation_checked_before_framework=True,physical_defaultoff_framework_free=True,root_queue_resources_leases_and_actual_screen_held=True)
        result=dict(schema='independent_e2b_grpo_inference_operation_source_review_v1',source_review_passed=True,blockers=[],gates=gates,
            packet=packet,reviewed_source_sha256=prep['source_sha256'],installed_source_pins=sources,proof_source=pin(Path(__file__)),negative_controls=negative,
            launch_descriptors=descriptors,reused_source_proof=packet['source-proof-v1.json'],scope='Independent installed-source/descriptor and physical entry audit only; launch mock records arguments, not GPU output. Strict synthetic operation plan/resource affinity used solely to stop before first torch import. Root alone earns real plan/backend/device/lease/resource enforcement and GPU correctness/timing.',
            reference_scope='FP32 product of represented BF16 inputs and weights, BF16 product cast and original BF16 base-add boundary; predeclared pointwise1/512+abs(reference)/128. No actual numerical result earned.',
            timing_scope='8 warm calls per arm,12 balanced shuffled AB/BA pairs; copy/reset/synchronize precede events, one method per event, GPU event durations retained; no whole-request/cycle or isolated energy claim.',
            interpreter=dict(path=str(ROOT/'benchmarks/.venv/bin/python'),binary_hash_pinned=False,backend_closure='Future root-owned admission'),
            queue_launch_limitation='Root reports queue daemon does not set NUMEXPR_NUM_THREADS. Direct V1 worker dispatch rejects before framework; a separately pinned root launcher supplying NUMEXPR_NUM_THREADS=1 is required and not reviewed by this receipt.',
            root_holds=['Exact root admitted plan and installed backend/runtime identity','Fresh exclusive GPU0 UUID lease and3CPU/math1/process-tree4GiB/180s enforcement','Operation CUDA compile/finite/reference/timing/1GiB reserved-fit','Actual q/RNG/sampler/request checks before actor integration','Genuine nonzero-variance learner/fullcycle/quality/comparable gain'],
            actual_GPU_calls=0,framework_imports=0,actual_model_trace_state_archive_payload_bytes=0,quality_qualified=False,performance_qualified=False,
            created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_hard_bytes=1<<30,wall_hard_seconds=120,
                source_metadata_cap=32<<20,source_metadata_bytes=sum(reads.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        assert not OUTPUT.exists() and not MD.exists();OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        MD.write_text('Independent operation source review PASS: 11 gates, no source blockers.\n\nThe installed native LoRA-expand function, kernel and helpers are preserved; only block_m changes from 64 to 16. All six shape/dtype descriptor variants preserve the launch grid and other arguments. The BF16 input/product/base-add boundaries and FP32 reference with TF32 disabled match installed source. Eight warm calls and 12 balanced shuffled CUDA event pairs reset outside the timed call; energy remains unmeasured.\n\nThe physical CLI defaults off. Exact source/operation plan, opt-ins and proposed allocation checks reject before framework import; the positive synthetic fixture stops before torch. Root reports the queue does not set NUMEXPR_NUM_THREADS. Its absence independently rejects before framework, so direct V1 dispatch remains held until a separately reviewed pinned root launcher supplies it.\n\nThis earns no actual queue, lease, backend, resource admission or GPU numerical/timing result. Root must enforce 3 CPU threads, math 1, 4 GiB process-tree RSS, 1 GiB CUDA reserved, 180 seconds, 2 MiB output and exclusive proposed GPU0 UUID. The interpreter path is named, not binary-hashed. Actor, sampler, learner, whole request/cycle performance and quality remain held.\n')
        OUTPUT.chmod(0o444);MD.chmod(0o444);Path(__file__).chmod(0o444)
        print(json.dumps(dict(source_review_passed=True,gates=len(gates),negatives=len(negative),pins=[pin(p) for p in (OUTPUT,MD,Path(__file__))],resources=result['resources'])))
    finally:tempfile.TemporaryDirectory=oldtemp;signal.alarm(0)
if __name__=='__main__':main()
