"""Focused new fused controller/JIT binding and eager parity prelude, storage-free CPU proof."""
import ast,hashlib,importlib.util,json,math,os,resource,struct,sys,time
from pathlib import Path
from types import SimpleNamespace,ModuleType
START=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
P="sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-"
OLD="sft31-current-attention-centered-BF16-global-resume-20261010-"
checks,pins,cache,results={},{},{},{}
def check(name,ok):
    if not ok:raise AssertionError(name)
    checks[name]=True
def pin(path):
    path=str(path)
    if path not in cache:
        cache[path]=Path(path).read_bytes()
        check("source_metadata_under16MiB",sum(map(len,cache.values()))<=16*2**20)
    b=cache[path];item=dict(path=path,bytes=len(b),sha256=hashlib.sha256(b).hexdigest());pins[path]=item;return item
def load(path,name):
    pin(path);spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
old_proof_path=HERE/(OLD+"proof-runner-v1.py")
check("pinned_old_mock_source",pin(old_proof_path)["sha256"]=="05524dd86090da88420eb3bc7619ae703bf7ff74fa01192d54750f8d01a0b890")
old_source=cache[str(old_proof_path)].decode()
old_receipt_path=HERE/(OLD+"proof-runner-v1.json")
old_receipt_pin=pin(old_receipt_path);old_receipt=json.loads(cache[str(old_receipt_path)])
check("retained59_proof_reused_no_replay",old_receipt_pin["sha256"]=="708a70b5eeadc1caed14885e391b2e9b8b9d9a5607feaadca730377d3a3ad2ad" and old_receipt["all_passed"] and old_receipt["checks_count"]==59)
check("retained_primary_secondary_restoration",old_receipt["injected_primary_failure"]["flags_restored"] and old_receipt["injected_primary_and_secondary_failure"]["primary_error"]["type"]=="ArithmeticError" and old_receipt["injected_primary_and_secondary_failure"]["secondary_cleanup_errors"])
core_receipt_path=HERE/("sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-proof-v1.json");core_receipt_pin=pin(core_receipt_path)
core_receipt=json.loads(cache[str(core_receipt_path)])
check("retained45_core_proof_reused_no_replay",core_receipt_pin["sha256"]=="fc932d961916d3e4db0d60b5a42c11ffdfa97c0209d02697db11d04f5d57e894" and core_receipt["passed"] and core_receipt["checks_count"]==45)
pack_receipt_path=HERE/("sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-operation-proof-runner-v1.json")
pack_receipt_pin=pin(pack_receipt_path);pack_receipt=json.loads(cache[str(pack_receipt_path)])
check("retained123_runner_proof_reused_no_replay",pack_receipt_pin["sha256"]=="0416f04d50f42fa47ffbcb49011be5de496c36b23cf643e6f105fd88e2b76532" and pack_receipt["all_passed"] and pack_receipt["checks_count"]==123)
fused_source_path=HERE/(P+"proof-v1.py")
pin(fused_source_path)
scalar_names=("f32","bits","from_bits","bf16","Scalar","Ptr","Language")
scalar_defs=[n for n in ast.parse(cache[str(fused_source_path)].decode()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in scalar_names]
check("only_frozen57_scalar_definitions_no_suite",len(scalar_defs)==7)
exec(compile(ast.Module(body=scalar_defs,type_ignores=[]),str(fused_source_path)+":definitions_only","exec"),globals())
def function_body(tree,name):
    return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
def scope_region(tree):
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ManualScope")
    return ast.dump(next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=="region"),include_attributes=False)
class ReviewPath:
    def read_text(self):return '{"source_review_passed":true}'
class AdmissionPath:
    def __init__(self,plan,card,wrong=False):self.plan,self.card,self.wrong=plan,card,wrong
    def read_text(self):return json.dumps(self.plan)
    def resolve(self):return HERE/(NP+f"admitted-runner-gpu{self.card}-v1.json") if not self.wrong else HERE/(OLD+f"admitted-runner-gpu{self.card}-v1.json")
review_path="/CPU-proof-only/root-source-review.json"
review_SHA=hashlib.sha256(b'{"source_review_passed":true}').hexdigest()
for scope in ("local","global"):
    NP=P+"operation-"+scope+"-"
    worker=load(HERE/(NP+"worker-v1.py"),"owned_reusable_pack_"+scope+"_worker")
    inverse_path=HERE/(NP+"source-inverse-v1.json");pin(inverse_path);inverse=json.loads(cache[str(inverse_path)])
    check(scope+"_whole_worker_inverse",worker._inverse==worker._payload.decode() and hashlib.sha256(worker._rendered.encode()).hexdigest()==inverse["transformed_source_sha256"])
    check(scope+"_actual_shared_module_globals",worker.ManualScope.region.__wrapped__.__globals__ is worker.__dict__ and worker.private_backend.__globals__ is worker.__dict__ and worker.bound_backend.__globals__ is worker.__dict__)
    old_tree,new_tree=ast.parse(worker._payload.decode()),ast.parse(worker._rendered)
    check(scope+"_unchanged_flag_restore",function_body(old_tree,"restore_flags")==function_body(new_tree,"restore_flags"))
    check(scope+"_unchanged_region_lifetime_and_primary_secondary_cleanup",scope_region(old_tree)==scope_region(new_tree))
    check(scope+"_unchanged_metric_binding",worker.namespace["precision_errors"] is worker.local.precision_errors)
    real_Path,real_sha=worker.Path,worker.sha
    worker.Path=lambda p:ReviewPath() if str(p)==review_path else Path(p)
    worker.sha=lambda p:review_SHA if str(p)==review_path else pin(p)["sha256"]
    for card in (0,3):
        pp=HERE/(NP+f"prepare-runner-gpu{card}-v1.json");pin(pp);prep=json.loads(cache[str(pp)])
        admitted=dict(prep,default_off=False,dispatch_allowed=True,root_source_admission=dict(path=review_path,sha256=review_SHA))
        output=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/prep["job_label"]/"worker"
        check(scope+"_protected_AP_gpu"+str(card),worker.admission(AdmissionPath(admitted,card),output)==admitted)
        for label,bad,wrong_path,wrong_output in (
            ("pack_ledger",dict(admitted,expected_actual_pack_ledger_two_operations={}),False,False),
            ("old_AP_namespace",admitted,True,False),("wrong_output",admitted,False,True)):
            try:worker.admission(AdmissionPath(bad,card,wrong_path),output/"wrong" if wrong_output else output)
            except ValueError:check(scope+"_reject_gpu"+str(card)+"_"+label,True)
            else:raise AssertionError(label)
        check(scope+"_unchanged_policy_gpu"+str(card),prep["numerical_policy_unchanged"] and prep["legacy_1e6_pair_diagnostic_only"] is None and prep["full_operations"]==2 and prep["additional_profile_replays"]==0)
    worker.Path,worker.sha=real_Path,real_sha
    # Reuse only old stand-in definitions/setup, never its run_case/suite.
    setup=old_source[old_source.index('proof_path = HERE/'):old_source.index('\ndef run_case(')]
    before=OLD+"prepare-runner-gpu3-v1.json";after=NP+"prepare-runner-gpu3-v1.json"
    check(scope+"_one_mock_metadata_route",setup.count(before)==1);setup=setup.replace(before,after,1)
    if scope=="local":
        check(scope+"_three_mock_geometry_declarations",setup.count('["global"]')==3)
        setup=setup.replace('["global"]','["local"]')
    exec(compile(setup,str(old_proof_path)+":mock_setup_only:"+scope,"exec"),globals())
    Descriptor.numel=lambda self:math.prod(self.shape)
    def contig(shape):
        out=[];step=1
        for n in reversed(shape):out.append(step);step*=n
        return tuple(reversed(out))
    Descriptor.stride=lambda self:contig(self.shape)
    class Tiny:
        def __init__(self,shape,values=None,dtype="f32",strides=None):
            self.shape=tuple(shape);self.dtype=dtype;self.device=device
            self.values=list(values) if values is not None else [0.0]*math.prod(shape)
            self.strides=tuple(strides) if strides is not None else contig(shape)
        def stride(self):return self.strides
        def reshape(self,*shape):
            if len(shape)==1 and isinstance(shape[0],tuple):shape=shape[0]
            return Tiny(shape,self.values,self.dtype)
        def copy_(self,other):self.values=list(other.values);return self
        def __sub__(self,other):return self.binary(other,lambda a,b:f32(a-b))
        def __mul__(self,other):return self.binary(other,lambda a,b:f32(a*b))
        def binary(self,other,operation):
            values=[]
            for i,a in enumerate(self.values):
                b=other.values[i] if other.shape==self.shape else other.values[i//self.shape[-1]]
                values.append(operation(a,b))
            return Tiny(self.shape,values)
        def __setitem__(self,key,value):
            check("micro_only_analytic_first_row_zero",key==(slice(None),0,slice(None)) and value==0)
            for h in range(self.shape[0]):
                for k in range(self.shape[2]):self.values[h*self.shape[1]*self.shape[2]+k]=0.0
        def to(self,dtype):return Tiny(self.shape,[bf16(x) if dtype=="bf16" else x for x in self.values],dtype)
        def float(self):return self.to("f32")
        def view(self,dtype):
            check("micro_BF16_bit_reinterpretation",self.dtype=="bf16" and dtype=="i16")
            return Tiny(self.shape,[bits(x)>>16 for x in self.values],"i16")
        def storage(self):
            out={}
            for i,value in enumerate(self.values):
                h,row,k=i//(self.shape[1]*self.shape[2]),(i//self.shape[2])%self.shape[1],i%self.shape[2]
                out[h*self.strides[0]+row*self.strides[1]+k*self.strides[2]]=value
            return out
    Torch.empty_strided=staticmethod(lambda shape,strides,*,dtype,device:Tiny(shape,dtype=dtype,strides=strides))
    Torch.empty=staticmethod(lambda shape,*,dtype,device:Tiny(shape,dtype=dtype) if tuple(shape)==(2,7,13) else Descriptor(shape,dtype))
    Torch.tensor=staticmethod(lambda values,*,dtype,device:Tiny((len(values),),[f32(v) for v in values],dtype))
    Torch.int16="i16"
    Torch.cuda.get_device_capability=lambda:tuple(GPU["capability"])
    Torch.equal=staticmethod(lambda a,b:a.shape==b.shape and a.values==b.values)
    Torch.isfinite=staticmethod(lambda x:SimpleNamespace(all=lambda:SimpleNamespace(item=lambda:all(math.isfinite(v) for v in x.values) if isinstance(x,Tiny) else True)))
    VirtualPath.rglob=lambda self,pattern:self.iterdir()
    VirtualPath.is_file=lambda self:str(self) in memory
    micro_corrupt={"value":False}
    class KernelStandin:
        def __init__(self,source):
            self.language=Language();self.ns=dict(triton=SimpleNamespace(jit=lambda f:f),tl=self.language)
            exec(compile(source,"/CPU-proof-only/actual_kernel_source","exec"),self.ns)
        def __getitem__(self,grid):
            def launch(*a,**kw):
                check("actual_micro_and_operation_strict_JIT_launch",worker.flags(Torch)==[True,False,False,False,False])
                if isinstance(a[0],Tiny):
                    p,dp,delta,high,low,n,l,k,*rest=a
                    pp,gg,dd=p.storage(),dp.storage(),delta.storage();hh,ll={},{}
                    for i in range(256):
                        self.language.lane=i
                        self.ns["_kernel"](Ptr(pp),Ptr(gg),Ptr(dd),Ptr(hh),Ptr(ll),n,l,k,*rest,BLOCK=256)
                    high.values=[hh[i] for i in range(n)];low.values=[ll[i] for i in range(n)]
                    if micro_corrupt["value"]:low.values[19]=1.0
                static=repr((a[5:],kw,GPU["capability"]))
                metadata=SimpleNamespace(enable_fp_fusion=False,enable_reflect_ftz=False,num_warps=4,
                    target=SimpleNamespace(backend="cuda",arch=GPU["capability"][0]*10+GPU["capability"][1]))
                return SimpleNamespace(hash=hashlib.sha256(static.encode()).hexdigest(),metadata=metadata,
                    asm={"ptx":"sub.rn.f32 a,b,c; mul.rn.f32 a,b,c; sub.rn.f32 a,b,c; cvt.rn.bf16.f32 a,b;"})
            return launch
    worker_load=worker.load
    def new_owned_load(path,name):
        module=worker_load(path,name)
        if path==worker.RUNTIME:
            module.os=fake_os
            module.cache_bytes=lambda path:dict(files=0,bytes=0,CPU_IO_standin=True)
        if path==worker.CANDIDATE:
            module.bind_kernel=lambda:KernelStandin(module.KERNEL_SOURCE)
        return module
    worker.load=new_owned_load
    # No actual Triton API/import/compile; only the new JIT wrapper protocol is mocked.
    fake_environment["TRITON_CACHE_DIR"]=local_prep["Triton_JIT_contract"]["cache_directory"]

    old_strict_mm=strict_mm
    def bound_mm(a,b,*,out_dtype):
        caller=sys._getframe(1)
        if caller.f_code.co_name=="injected":caller=caller.f_back
        check(scope+"_actual_mm_from_new_factory",P+"candidate-v1.py:"+scope in caller.f_code.co_filename)
        return old_strict_mm(a,b,out_dtype=out_dtype)
    Torch.mm=staticmethod(bound_mm)
    def run_target(card,fail=False,corrupt_pack=False,fail_micro=False):
        global GPU,plan
        prep=json.loads((HERE/(NP+f"prepare-runner-gpu{card}-v1.json")).read_text())
        GPU=prep["GPU"];plan=dict(prep,Torch_git=Torch.version.git_version)
        fake_environment["CUDA_VISIBLE_DEVICES"]=GPU["UUID"]
        fake_environment["TRITON_CACHE_DIR"]=prep["Triton_JIT_contract"]["cache_directory"]
        micro_corrupt["value"]=fail_micro
        memory.clear();log.clear();calls.update(mm=0,copy=0,outer_add=0,analytic_zero=0)
        det.update(enabled=False,warn=False,fail_restore=False)
        restores.clear();pinned_payloads.clear()
        real_backend=namespace["private_backend"]
        def tracking_backend(*args):
            backend=real_backend(*args)
            if corrupt_pack:backend._fused_ledger["launches"]=-1
            return backend
        namespace["private_backend"]=tracking_backend
        if fail:
            def injected(a,b,*,out_dtype):
                if calls["mm"]==prep["required_runtime_ledger_per_full_operation"]["forward_mm"]+7:
                    raise ArithmeticError("injected reusable-pack backward product")
                return bound_mm(a,b,out_dtype=out_dtype)
            Torch.mm=staticmethod(injected)
        output=VirtualPath("/CPU-proof-only/"+scope+"-new-pack-"+str(card)+("-fail" if fail else "-corrupt" if corrupt_pack else "-micro" if fail_micro else ""))
        error=None
        try:worker.run(VirtualPath("/CPU-proof-only/AP"),output)
        except BaseException as e:error=e
        finally:Torch.mm=staticmethod(bound_mm);namespace["private_backend"]=real_backend
        report=json.loads(memory[str(output/"centered-BF16-fused-dS-pack-manual-screen.json")])
        key=scope+"_gpu"+str(card)+("_failure" if fail else "_corrupt" if corrupt_pack else "_micro" if fail_micro else "")
        check(key+"_cleanup",report["flags_restored"] and report["owned_allocator_cleanup_pass"] and not report["secondary_cleanup_errors"] and all(x in log for x in ("synchronize","clear_workspaces","empty_cache")))
        check(key+"_immutable_workspace",fake_environment=={"CUDA_VISIBLE_DEVICES":GPU["UUID"],"CUBLAS_WORKSPACE_CONFIG":worker.WORKSPACE,"TRITON_CACHE_DIR":prep["Triton_JIT_contract"]["cache_directory"]})
        if fail_micro:
            check(key+"_exact_bit_mismatch_stops_before_fullops",isinstance(error,ValueError) and report["full_operations_completed"]==0 and not report["pointwise_eager_parity_prelude"]["passed"] and report["pointwise_eager_parity_prelude"]["flags_restored"] and report["pointwise_eager_parity_prelude"]["high_BF16_bits_equal"] and not report["pointwise_eager_parity_prelude"]["low_BF16_bits_equal"])
            return dict(primary_error=report["primary_error"],prelude=report["pointwise_eager_parity_prelude"],full_operations_completed=report["full_operations_completed"],flags_restored=report["flags_restored"],owned_allocator_cleanup_pass=report["owned_allocator_cleanup_pass"])
        if fail or corrupt_pack:
            check(key+"_primary_preserved",isinstance(error,ArithmeticError if fail else ValueError) and report["primary_error"]["type"]==("ArithmeticError" if fail else "ValueError"))
            check(key+"_failed_scope_pack_report",report["failed_manual_scope"]["flags_final"]==[False]*5 and "actual_pack_ledger" in report["failed_manual_scope"])
            return dict(primary_error=report["primary_error"],failed_manual_scope=report["failed_manual_scope"],flags_restored=report["flags_restored"],owned_allocator_cleanup_pass=report["owned_allocator_cleanup_pass"])
        if error is not None:raise error
        check(key+"_two_fullops",error is None and report["full_operations_completed"]==2)
        entry=report["cases"][0]["variants"][0]
        check(key+"_original_mm_ledger",entry["actual_manual_dtype_ledger"]==worker.EXPECTED_LEDGER and calls["mm"]==worker.EXPECTED_LEDGER["FP32_output_mm"])
        check(key+"_actual_pack_ledger_and_Scope_finish",entry["actual_pack_ledger"]==worker.EXPECTED_PACK_LEDGER and entry["strict_scope"]["actual_pack_ledger"]==worker.EXPECTED_PACK_LEDGER)
        check(key+"_actual_same_kernel_eager_bit_prelude",report["pointwise_eager_parity_prelude"]["passed"] and report["pointwise_eager_parity_prelude"]["flags_restored"] and report["pointwise_eager_parity_prelude"]["elements"]==182 and report["pointwise_eager_parity_prelude"]["high_BF16_bits_equal"] and report["pointwise_eager_parity_prelude"]["low_BF16_bits_equal"])
        check(key+"_separate_fused_and_JIT_ledgers",entry["actual_fused_pack_ledger"]==worker.EXPECTED_FUSED_LEDGER and entry["actual_Triton_JIT_ledger"]["calls"]==dict(micro=1,operation=worker.EXPECTED_FUSED_LEDGER["launches"]) and entry["actual_Triton_JIT_ledger"]["compiled_specializations"]==3 and entry["actual_Triton_JIT_ledger"]["cache_environment_unchanged"])
        check(key+"_four_regions_restored",all(entry["strict_scope"].get(k)==v for k,v in plan["actual_manual_runtime_guard_required"].items()))
        check(key+"_profile_only_second_operation",log.count("attention_forward")==log.count("attention_backward")==log.count("profiler_enter")==1)
        check(key+"_runtime_framework_namespace",worker._runtime_torch is Torch and namespace["_runtime_torch"] is Torch and namespace["EXPECTED_PACK_LEDGER"] is worker.EXPECTED_PACK_LEDGER)
        check(key+"_retained_input_reference_joins",len(restores)==8 and len(pinned_payloads)==2)
        check(key+"_no_new_ref_FP64_pair",report["references_computed"]==report["FP64_contractions"]==0 and all(m["legacy_1e6_pair_diagnostic_only"] is None for m in entry["metrics"].values()))
        return dict(mm_calls=calls["mm"],original_mm_ledger=entry["actual_manual_dtype_ledger"],actual_pack_ledger=entry["actual_pack_ledger"],fused_ledger=entry["actual_fused_pack_ledger"],JIT_ledger=entry["actual_Triton_JIT_ledger"],prelude=report["pointwise_eager_parity_prelude"],Scope=entry["strict_scope"],flags_restored=report["flags_restored"],owned_allocator_cleanup_pass=report["owned_allocator_cleanup_pass"])
    results[scope]=dict(gpu0=run_target(0),gpu3=run_target(3),new_backward_failure=run_target(3,fail=True),wrong_fused_count_rejected=run_target(3,corrupt_pack=True),pointwise_mismatch_stops=run_target(3,fail_micro=True))
    check(scope+"_preimport_workspace_guard",worker.rendered_run.index("CUBLAS_WORKSPACE_CONFIG")<worker.rendered_run.index("import torch"))
    check(scope+"_compiled_controller_inverse",worker.transform(worker.original_run,worker.RUN_SEAMS)==worker.rendered_run)
    check(scope+"_unchanged_metric_policy_source",all("precision_errors" not in before+after for before,after,_ in worker.RUN_SEAMS))
    for name,old in imports.items():
        if old is None:sys.modules.pop(name,None)
        else:sys.modules[name]=old
check("no_actual_framework_imports",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("CPU45_emptyCVD_math1_AS4GiB",os.sched_getaffinity(0)=={45} and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and resource.getrlimit(resource.RLIMIT_AS)[0]==4*2**30 and all(os.environ[n]=="1" for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
check("bounded_wall90s",time.monotonic()-START<90)
out=HERE/(P+"operation-proof-runner-v1.json");check("new_receipt_only",not out.exists())
receipt=dict(schema="fused_pointwise_targeted_actual_compiled_local_global_runner_CPUproof_v1",all_passed=True,checks_count=len(checks),checks=checks,source_pins=pins,actual_controller_results=results,inherited_suites_replayed=0,reused59_failure_proof=old_receipt_pin,reused45_core_proof=core_receipt_pin,reused123_operation_proof=pack_receipt_pin,source_metadata_bytes_read=sum(map(len,cache.values())),wall_seconds=time.monotonic()-START,process_VmHWM_KiB=int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:"))),resource_envelope=dict(CPU=45,CUDA_VISIBLE_DEVICES="",math_threads=1,address_space_max_bytes=4*2**30),actual_framework_imports=0,actual_GPU_calls=0,payload_reference_trace_reads=0,scope="Actual new fused compiled local/global controllers, ManualScope finish, tracked kernel binding and micro-parity execute with scalar/descriptors. Reused45/59/123 receipts; no old suites. Runtime/cache/compiler metadata/IO are stand-ins. No actual Triton compile/CUDA parity/fit/timing claim.")
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(all_passed=True,checks_count=len(checks),wall_seconds=receipt["wall_seconds"],process_VmHWM_KiB=receipt["process_VmHWM_KiB"],source_metadata_bytes=receipt["source_metadata_bytes_read"])))
