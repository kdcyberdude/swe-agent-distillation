"""Focused training-interpreter binding correction; no old suite or framework replay."""
import ast,hashlib,importlib.util,json,math,os,resource,sys,time
from pathlib import Path
from types import SimpleNamespace,ModuleType
START=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
P="sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-"
checks,pins,source_cache,results={},{},{},{}
def check(name,ok):
    if not ok:raise AssertionError(name)
    checks[name]=True
def pin(path):
    path=str(path)
    if path not in source_cache:
        source_cache[path]=Path(path).read_bytes()
        check("bounded_source_metadata16MiB",sum(map(len,source_cache.values()))<=16*2**20)
    b=source_cache[path];item=dict(path=path,bytes=len(b),sha256=hashlib.sha256(b).hexdigest());pins[path]=item;return item
def load(path,name):
    pin(path);spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def function(tree,name):
    return next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
old_receipt_path=HERE/(P+"operation-proof-runner-v1.json")
old_pin=pin(old_receipt_path);old_receipt=json.loads(source_cache[str(old_receipt_path)])
check("reused144_no_replay",old_pin["sha256"]=="236c495e2fa27ebd8038431c23a783409e3c077775f5c8e55221ef4fd427380a" and old_receipt["all_passed"] and old_receipt["checks_count"]==144)
failed=HERE/(P+"actual-failure-readout-v1.json");pin(failed);failure=json.loads(source_cache[str(failed)])
check("V1_actual_failure_retained_no_arithmetic_credit",len(failure["arms"])==4 and all(a["full_operations_completed"]==0 and a["allocator_cleanup_passed"] and a["flags_restored"] for a in failure["arms"]))
contract_path=HERE/(P+"installed-training-Triton-source-contract-v2.json");pin(contract_path)
contract=json.loads(source_cache[str(contract_path)])
installed={}
for path,item in contract["installed_sources"].items():
    check("actual_installed_pin_"+Path(path).name,pin(path)==item);installed[path]=source_cache[path].decode()
B=Path(contract["interpreter"]).parent.parent/"lib/python3.12/site-packages/triton"
check("actual_training_Triton_version_source",ast.literal_eval(ast.parse(installed[str(B/"__init__.py")]).body[1].value)=="3.7.1")
cuda=ast.parse(installed[str(B/"backends/nvidia/compiler.py")]);options=function(cuda,"CUDAOptions")
fields={n.target.id:ast.literal_eval(n.value) for n in options.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id in ("enable_fp_fusion","enable_reflect_ftz","num_warps")}
check("actual_CUDAOptions_fields",fields==dict(enable_fp_fusion=True,enable_reflect_ftz=True,num_warps=4))
core_source=installed[str(B/"language/core.py")]
check("actual_inline_assembly_and_rtne_cast_API", "def inline_asm_elementwise(" in core_source and 'fp_downcast_rounding' in core_source and '"rtne"' in core_source)
compiler=installed[str(B/"compiler/compiler.py")]
check("actual_compiled_metadata_PTX_protocol",'self.metadata = KernelMetadata(**metadata)' in compiler and 'self.asm = AsmDict' in compiler and "metadata['target'] = GPUTarget" in compiler)
check("actual_preimport_cache_environment",'env_str_callable_default("TRITON_CACHE_DIR"' in installed[str(B/"knobs.py")] and 'self.cache_dir = knobs.cache.dir' in installed[str(B/"runtime/cache.py")])
c1=load(HERE/(P+"candidate-v1.py"),"frozen_fused_candidate");c2=load(HERE/(P+"candidate-v2.py"),"corrected_fused_candidate")
check("kernel_source_identical",c1.KERNEL_SOURCE==c2.KERNEL_SOURCE)
for scope in ("local","global"):check(scope+"_core_render_identical",c1.render(scope)==c2.render(scope))
r1=ast.parse((HERE/(P+"operation-runtime-v1.py")).read_text());r2=ast.parse((HERE/(P+"operation-runtime-v2.py")).read_text())
check("actual_parity_body_unchanged",ast.dump(function(r1,"prelude"))==ast.dump(function(r2,"prelude")))
# Reuse descriptor definitions only; no original proof body executes.
descriptor_path=HERE/"sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py";pin(descriptor_path)
names=("broadcast","Descriptor","Torch")
definitions=[n for n in ast.parse(source_cache[str(descriptor_path)]).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
check("descriptor_definitions_only",len(definitions)==3)
device=SimpleNamespace(type="cuda");calls=dict(mm=0,copy=0,outer_add=0,analytic_zero=0)
exec(compile(ast.Module(body=definitions,type_ignores=[]),str(descriptor_path)+":definitions_only","exec"),globals())
Descriptor.numel=lambda self:math.prod(self.shape)
def stride(self):
    step=1;out=[]
    for n in reversed(self.shape):out.append(step);step*=n
    return tuple(reversed(out))
Descriptor.stride=stride
det=dict(enabled=False,warn=False)
Torch.are_deterministic_algorithms_enabled=staticmethod(lambda:det["enabled"])
Torch.is_deterministic_algorithms_warn_only_enabled=staticmethod(lambda:det["warn"])
def setdet(enabled,*,warn_only=False):det.update(enabled=enabled,warn=warn_only)
Torch.use_deterministic_algorithms=staticmethod(setdet)
Torch.cuda=SimpleNamespace(get_device_capability=lambda:capability)
class Kernel:
    bad=False
    def __getitem__(self,grid):
        def launch(*args,**options):
            check("actual_guard_exact_pointwise_options",options==dict(BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False))
            metadata=SimpleNamespace(enable_fp_fusion=False,enable_reflect_ftz=self.bad,num_warps=4,target=SimpleNamespace(backend="cuda",arch=capability[0]*10+capability[1]))
            return SimpleNamespace(hash=hashlib.sha256(repr(args[5:]).encode()).hexdigest(),metadata=metadata,
                asm={"ptx":"sub.rn.f32 a,b,c; mul.rn.f32 a,b,c; sub.rn.f32 a,b,c; cvt.rn.bf16.f32 a,b;"})
        return launch
fake_triton=ModuleType("triton");fake_triton.__version__="3.7.1";fake_triton.__file__=str(B/"__init__.py")
fake_triton.jit=lambda f:Kernel()
fake_language=ModuleType("triton.language");fake_language.constexpr=object()
saved_modules={n:sys.modules.get(n) for n in ("triton","triton.language")}
sys.modules.update({"triton":fake_triton,"triton.language":fake_language})
try:
    check("actual_corrected_factory_accepts_training_version",isinstance(c2.bind_kernel(),Kernel))
    for label,version,path in [("old_version","3.6.0",str(B/"__init__.py")),("wrong_package","3.7.1","/CPU-proof-only/other-triton/__init__.py")]:
        fake_triton.__version__,fake_triton.__file__=version,path
        try:c2.bind_kernel()
        except ValueError:check("actual_factory_rejects_"+label,True)
        else:raise AssertionError(label)
    fake_triton.__version__,fake_triton.__file__="3.7.1",str(B/"__init__.py")
    for scope in ("local","global"):
        worker=load(HERE/(P+"operation-"+scope+"-worker-v2.py"),"corrected_worker_"+scope)
        check(scope+"_actual_worker_exact_inverse",worker._inverse==worker._payload)
        check(scope+"_actual_shared_Scope_namespace",worker.private_backend.__globals__ is worker.__dict__ and worker.ManualScope.region.__wrapped__.__globals__ is worker.__dict__ and worker.namespace["private_backend"] is worker.bound_backend)
        check(scope+"_compiled_controller_matches_source",worker.transform(worker.original_run,worker.RUN_SEAMS)==worker.rendered_run)
        check(scope+"_actual_V2_admission_paths",'admitted-runner-gpu{card}-v2.json' in worker._rendered and 'prepare-runner-gpu{card}-v2.json' in worker._rendered)
        check(scope+"_unchanged_run_and_Scope_except_bindings",worker._inverse==worker._ancestor._rendered)
        for card in (0,3):
            prep_path=HERE/(P+f"operation-{scope}-prepare-runner-gpu{card}-v2.json");pin(prep_path);prep=json.loads(source_cache[str(prep_path)])
            check(scope+"_gpu"+str(card)+"_protected_defaultoff",prep["default_off"] and not prep["dispatch_allowed"] and prep["job_label"].endswith("_v2") and prep["full_operations"]==2 and prep["additional_profile_replays"]==0 and prep["Triton_JIT_contract"]["version"]=="3.7.1")
            check(scope+"_gpu"+str(card)+"_queue_cache_binding",prep["root_command"]["argv"][0].endswith("queue-controller-v1.py") and "TRITON_CACHE_DIR" not in prep["root_command"]["environment"] and all(Path(p).resolve().is_relative_to(ROOT) for p in prep["queue_local_source_sha256"]) and not any(p.startswith("/home/kd/anaconda3") for p in prep["source_sha256"]))
        capability=(8,9) if scope=="local" else (12,0)
        fake_environment={"CUBLAS_WORKSPACE_CONFIG":":4096:8","TRITON_CACHE_DIR":"/CPU-proof-only/"+scope+"/triton-cache"}
        fake_os=SimpleNamespace(environ=fake_environment)
        worker.os=fake_os;worker._runtime_torch=Torch;worker.namespace["_runtime_torch"]=Torch
        actual_load=worker.load
        prelude_standin_calls=[]
        def corrected_load(path,name):
            module=actual_load(path,name)
            if Path(path)==worker.RUNTIME:
                module.os=fake_os;module.cache_bytes=lambda p:dict(files=0,bytes=0,CPU_IO_standin=True)
                def prelude(torch,guard,flags,restore_flags,receipt):
                    prelude_standin_calls.append(1)
                    torch.use_deterministic_algorithms(True)
                    guard[(1,)](None,None,None,None,None,182,7,13,256,32,2,300,39,3,24,3,True,BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False)
                    restore_flags(torch,[False]*5)
                    receipt.update(passed=True,flags_restored=True,CPU_parity_body_reused144=True)
                    guard.stage="operation"
                module.prelude=prelude
            return module
        worker.load=corrected_load
        calls.update(mm=0,copy=0,outer_add=0,analytic_zero=0)
        backend=worker.namespace["private_backend"](None,"BF16")
        q=Descriptor((1,32,1924,256 if scope=="local" else 512));k=Descriptor((1,16 if scope=="local" else 4,1924,q.shape[-1]));v=Descriptor(k.shape);incoming=Descriptor((1,1924,32,q.shape[-1]))
        scoped=worker.ManualScope(backend,Torch,rank=3 if scope=="local" else 0,mode="candidate")
        for step in (0,1):
            if step:scoped.set_step(1,0,"b"*64,"a"*64,417)
            with scoped.region("forward"):backend.forward(q,k,v)
            with scoped.region("backward"):backend.vjp(q,k,v,incoming)
        report=scoped.finish(True)
        check(scope+"_actual_factory_Scope_finish_ledgers",backend._manual_ledger==worker.EXPECTED_LEDGER and backend._pack_ledger==worker.EXPECTED_PACK_LEDGER and backend._fused_ledger==worker.EXPECTED_FUSED_LEDGER and calls["mm"]==worker.EXPECTED_LEDGER["FP32_output_mm"] and report["flags_final"]==[False]*5)
        jit=report["actual_Triton_JIT_ledger"]
        check(scope+"_actual_corrected_runtime_metadata_protocol",jit["Triton_version"]=="3.7.1" and jit["compiled_specializations"]==3 and jit["calls"]==dict(micro=1,operation=worker.EXPECTED_FUSED_LEDGER["launches"]) and prelude_standin_calls==[1])
        results[scope]=dict(Scope=report,descriptor_mm_calls=calls["mm"],actual_framework_calls=0,parity_scope="Unchanged body/evidence reused144; prelude execution stub here.")
        runtime=corrected_load(worker.RUNTIME,"negative_metadata")
        guard=runtime.TrackedKernel(Kernel(),Torch,worker.flags,0);guard.kernel.bad=True
        Torch.use_deterministic_algorithms(True)
        try:guard[(1,)](None,None,None,None,None,1,1,1,BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False)
        except ValueError:check(scope+"_actual_bad_metadata_rejected",True)
        else:raise AssertionError("bad metadata")
        worker.restore_flags(Torch,[False]*5)
finally:
    for n,old in saved_modules.items():
        if old is None:sys.modules.pop(n,None)
        else:sys.modules[n]=old
queue=HERE/(P+"queue-controller-v1.py");queue_pin=pin(queue)
check("unchanged_thin_queue_cache_before_worker_import",source_cache[str(queue)].decode().index('os.environ["TRITON_CACHE_DIR"] = cache')<source_cache[str(queue)].decode().index('spec.loader.exec_module(worker)'))
queue_receipt=HERE/(P+"queue-controller-proof-v1.json");pin(queue_receipt)
check("unchanged_queue_proof_retained",json.loads(source_cache[str(queue_receipt)]).get("passed",False))
check("no_real_framework_imports",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("CPU45_emptyCVD_math1_AS4GiB",os.sched_getaffinity(0)=={45} and os.environ["CUDA_VISIBLE_DEVICES"]=="" and resource.getrlimit(resource.RLIMIT_AS)[0]==4*2**30 and all(os.environ[n]=="1" for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
out=HERE/(P+"operation-proof-runner-v2.json");check("new_receipt_only",not out.exists())
receipt=dict(schema="fused_ds_training_interpreter_targeted_binding_CPUproof_v2",all_passed=True,checks_count=len(checks),checks=checks,source_pins=pins,actual_compiled_Scope_results=results,reused144=old_pin,queue_controller=queue_pin,inherited_suites_replayed=0,source_metadata_bytes_read=sum(map(len,source_cache.values())),wall_seconds=time.monotonic()-START,process_VmHWM_KiB=int(next(l.split()[1] for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmHWM:"))),actual_framework_imports=0,actual_GPU_calls=0,actual_compiles=0,payload_reference_trace_reads=0,arithmetic_changes=0,holds=["Actual3.7.1JIT/PTX/eagerbitparity","ActualCUDAstride/fit/time","Unchanged numerical gates","No learner/quality/sustained promotion"])
check("wall90s",receipt["wall_seconds"]<90)
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(all_passed=True,checks_count=len(checks),wall_seconds=receipt["wall_seconds"],source_metadata_bytes=receipt["source_metadata_bytes_read"])))
