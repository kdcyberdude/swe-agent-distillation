"""Focused empty-fill actual compiled-runner proof, no framework/payload execution."""
import ast,hashlib,importlib.util,json,math,os,resource,sys,time
from pathlib import Path
from types import SimpleNamespace,ModuleType
START=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
P="sft31-current-attention-deterministic-empty-fill-resume-20261010-"
PK="sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-"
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
core_receipt_path=HERE/(PK+"proof-v1.json");core_receipt_pin=pin(core_receipt_path)
core_receipt=json.loads(cache[str(core_receipt_path)])
check("retained45_core_proof_reused_no_replay",core_receipt_pin["sha256"]=="fc932d961916d3e4db0d60b5a42c11ffdfa97c0209d02697db11d04f5d57e894" and core_receipt["passed"] and core_receipt["checks_count"]==45)
pack_receipt_path=HERE/(PK+"operation-proof-runner-v1.json");pack_receipt_pin=pin(pack_receipt_path)
pack_receipt=json.loads(cache[str(pack_receipt_path)])
check("retained123_runner_proof_reused_no_replay",pack_receipt_pin["sha256"]=="0416f04d50f42fa47ffbcb49011be5de496c36b23cf643e6f105fd88e2b76532" and pack_receipt["all_passed"] and pack_receipt["checks_count"]==123)
EF_receipt_path=HERE/(P+"root-candidate-proof-v1.json");EF_receipt_pin=pin(EF_receipt_path)
EF_receipt=json.loads(cache[str(EF_receipt_path)])
check("retained_root_EF_scalar_proof_pin",EF_receipt_pin["sha256"]=="ea024064354cc790cf2c6848757f641ea6ec99e455f89e61f6fb3ff43f35cf0d")
PKreadout_path=HERE/(PK+"readout-actual-v2.json");PKreadout_pin=pin(PKreadout_path)
check("earned_PK_actual_readout_v2_pin",PKreadout_pin["sha256"]=="25219f038fc07748bb04e973342966f6b2d8b91c95a028743c0d514ade3c44cb")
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
            ("empty_fill_contract",dict(admitted,empty_fill_contract={}),False,False),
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
    class FillSetting:
        def __init__(self,incoming,mode=""):self.value=incoming;self.incoming=incoming;self.mode=mode;self.sets=0;self.history=[]
        @property
        def fill_uninitialized_memory(self):return self.value
        @fill_uninitialized_memory.setter
        def fill_uninitialized_memory(self,value):
            self.sets+=1;self.history.append(bool(value))
            if (self.mode=="once" and self.sets==4) or (self.mode=="permanent" and self.sets>=4):
                raise RuntimeError("injected empty-fill restoration failure")
            self.value=bool(value)
    Torch.utils=SimpleNamespace(deterministic=FillSetting(True))
    explicit_zeros={"calls":0}
    original_zeros=Torch.zeros_like
    def zeros_like(*a,**kw):
        explicit_zeros["calls"]+=1
        check(scope+"_explicit_zeros_remain_inside_owner",Torch.utils.deterministic.fill_uninitialized_memory is False)
        return original_zeros(*a,**kw)
    Torch.zeros_like=staticmethod(zeros_like)
    old_strict_mm=strict_mm
    def bound_mm(a,b,*,out_dtype):
        caller=sys._getframe(1)
        if caller.f_code.co_name=="injected":caller=caller.f_back
        check(scope+"_actual_mm_from_earned_factory",PK+"candidate-v1.py:"+scope in caller.f_code.co_filename)
        check(scope+"_all_native_mm_inside_empty_fill_false",not Torch.utils.deterministic.fill_uninitialized_memory)
        return old_strict_mm(a,b,out_dtype=out_dtype)
    Torch.mm=staticmethod(bound_mm)
    def run_target(card,incoming,fail=False,restore_mode=""):
        global GPU,plan
        prep=json.loads((HERE/(NP+f"prepare-runner-gpu{card}-v1.json")).read_text())
        GPU=prep["GPU"];plan=dict(prep,Torch_git=Torch.version.git_version)
        fake_environment["CUDA_VISIBLE_DEVICES"]=GPU["UUID"]
        setting=FillSetting(incoming,restore_mode);Torch.utils.deterministic=setting
        explicit_zeros["calls"]=0
        memory.clear();log.clear();calls.update(mm=0,copy=0,outer_add=0,analytic_zero=0)
        det.update(enabled=False,warn=False,fail_restore=False)
        restores.clear();pinned_payloads.clear()
        if fail:
            def injected(a,b,*,out_dtype):
                if calls["mm"]==prep["required_runtime_ledger_per_full_operation"]["forward_mm"]+7:
                    raise ArithmeticError("injected empty-fill backward product")
                return bound_mm(a,b,out_dtype=out_dtype)
            Torch.mm=staticmethod(injected)
        output=VirtualPath("/CPU-proof-only/"+scope+"-empty-fill-"+str(card)+"-"+str(incoming)+("-fail" if fail else "")+restore_mode)
        error=None
        try:worker.run(VirtualPath("/CPU-proof-only/AP"),output)
        except BaseException as e:error=e
        finally:Torch.mm=staticmethod(bound_mm)
        report=json.loads(memory[str(output/"centered-BF16-empty-fill-manual-screen.json")])
        key=scope+"_gpu"+str(card)+"_incoming"+str(incoming)+("_failure" if fail else "")+restore_mode
        check(key+"_original_flags_allocator_cleanup",report["flags_restored"] and report["owned_allocator_cleanup_pass"] and all(x in log for x in ("synchronize","clear_workspaces","empty_cache")))
        check(key+"_immutable_workspace",fake_environment=={"CUDA_VISIBLE_DEVICES":GPU["UUID"],"CUBLAS_WORKSPACE_CONFIG":worker.WORKSPACE})
        if restore_mode=="permanent":
            check(key+"_failed_fill_cleanup_honest",report["empty_fill_restored"] is False and any(e["stage"]=="empty_fill_cleanup" for e in report["secondary_cleanup_errors"]))
        else:
            check(key+"_incoming_fill_restored",report["empty_fill_initial"]==incoming and report["empty_fill_final"]==incoming and report["empty_fill_restored"] and setting.value==incoming)
        if fail:
            check(key+"_original_primary_preserved",isinstance(error,ArithmeticError) and report["primary_error"]["type"]=="ArithmeticError")
            failed=report["failed_manual_scope"]
            check(key+"_actual_failed_scope_fill_ledger",failed["flags_final"]==[False]*5 and failed["actual_empty_fill_ledger"]["entries"]==2 and failed["actual_empty_fill_ledger"]["completed"]==1)
            if restore_mode:
                check(key+"_owner_secondary_retained",failed["actual_empty_fill_ledger"]["secondary_errors"] and any(e["stage"]=="owner_empty_fill_restore" for e in failed["secondary_errors"]))
            else:check(key+"_failed_owner_restored_both_calls",failed["actual_empty_fill_ledger"]["restored"]==2 and not report["secondary_cleanup_errors"])
            return dict(primary_error=report["primary_error"],failed_manual_scope=failed,empty_fill_initial=incoming,empty_fill_final=report["empty_fill_final"],empty_fill_restored=report["empty_fill_restored"],secondary_cleanup_errors=report["secondary_cleanup_errors"],flags_restored=report["flags_restored"],owned_allocator_cleanup_pass=report["owned_allocator_cleanup_pass"])
        if error is not None:raise error
        check(key+"_two_fullops",report["full_operations_completed"]==2)
        entry=report["cases"][0]["variants"][0]
        wanted_fill=dict(entries=4,completed=4,restored=4,incoming=[incoming]*4,secondary_errors=[])
        check(key+"_actual_four_owner_calls_fill_false_then_restore",entry["actual_empty_fill_ledger"]==wanted_fill and entry["strict_scope"]["actual_empty_fill_ledger"]==wanted_fill and setting.history==[False,incoming]*4+[incoming])
        check(key+"_original_mm_pack_zero_ledger",entry["actual_manual_dtype_ledger"]==worker.EXPECTED_LEDGER and calls["mm"]==worker.EXPECTED_LEDGER["FP32_output_mm"] and entry["actual_pack_ledger"]==worker.EXPECTED_PACK_LEDGER and explicit_zeros["calls"]==6)
        check(key+"_four_actual_regions_restored",all(entry["strict_scope"].get(k)==v for k,v in plan["actual_manual_runtime_guard_required"].items()))
        check(key+"_profile_only_second_operation",log.count("attention_forward")==log.count("attention_backward")==log.count("profiler_enter")==1)
        check(key+"_actual_runtime_namespace",worker._runtime_torch is Torch and namespace["_runtime_torch"] is Torch and namespace["restore_fill"] is worker.restore_fill)
        check(key+"_retained_input_reference_joins",len(restores)==8 and len(pinned_payloads)==2)
        check(key+"_no_ref_FP64_false_pair",report["references_computed"]==report["FP64_contractions"]==0 and all(m["legacy_1e6_pair_diagnostic_only"] is None for m in entry["metrics"].values()))
        return dict(mm_calls=calls["mm"],original_mm_ledger=entry["actual_manual_dtype_ledger"],actual_pack_ledger=entry["actual_pack_ledger"],actual_empty_fill_ledger=entry["actual_empty_fill_ledger"],Scope=entry["strict_scope"],incoming_fill=incoming,final_fill=setting.value,setting_history=setting.history,explicit_zeros_calls=explicit_zeros["calls"],flags_restored=report["flags_restored"],owned_allocator_cleanup_pass=report["owned_allocator_cleanup_pass"])
    results[scope]={}
    for incoming in (True,False):
        label=str(incoming)
        results[scope][label]=dict(gpu0=run_target(0,incoming),gpu3=run_target(3,incoming),primary_failure=run_target(3,incoming,fail=True),primary_and_owner_restore_failure=run_target(3,incoming,fail=True,restore_mode="once"))
    results[scope]["permanent_fill_restore_failure"]=run_target(3,True,fail=True,restore_mode="permanent")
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
receipt=dict(schema="empty_fill_targeted_actual_compiled_local_global_runner_CPUproof_v1",all_passed=True,checks_count=len(checks),checks=checks,source_pins=pins,actual_controller_results=results,inherited_suites_replayed=0,reused59_failure_proof=old_receipt_pin,reused45_core_proof=core_receipt_pin,reused123_operation_proof=pack_receipt_pin,reused_rootEF_scalar_proof=EF_receipt_pin,earned_PK_readout_v2=PKreadout_pin,source_metadata_bytes_read=sum(map(len,cache.values())),wall_seconds=time.monotonic()-START,process_VmHWM_KiB=int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:"))),resource_envelope=dict(CPU=45,CUDA_VISIBLE_DEVICES="",math_threads=1,address_space_max_bytes=4*2**30),actual_framework_imports=0,actual_GPU_calls=0,payload_reference_trace_reads=0,scope="Actual new compiled local/global controllers, real EF owner wrapper over earned PKcore, ManualScope/finish and independent outer cleanup execute on storage-free descriptors. Both incoming flags, native arithmetic counts/explicit zeros, primary failure, recoverable owner-restore failure and permanent failed cleanup covered. Existing45/59/123/rootEF receipts reused without replay; metrics/profile/NVML/lease/payload I/O are stand-ins. Actual CUDA/numerics/lifetime/fit/timing held.")
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(all_passed=True,checks_count=len(checks),wall_seconds=receipt["wall_seconds"],process_VmHWM_KiB=receipt["process_VmHWM_KiB"],source_metadata_bytes=receipt["source_metadata_bytes_read"])))
