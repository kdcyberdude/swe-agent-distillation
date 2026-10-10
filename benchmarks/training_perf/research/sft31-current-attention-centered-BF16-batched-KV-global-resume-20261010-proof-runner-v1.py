"""Targeted actual global batched-KV runner proof; storage-free CPU45 only."""
import ast,hashlib,importlib.util,inspect,json,math,os,resource,sys,time
from pathlib import Path
from types import SimpleNamespace,ModuleType
START=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
P="sft31-current-attention-centered-BF16-batched-KV-global-resume-20261010-"
OLD="sft31-current-attention-centered-BF16-global-resume-20261010-"
checks,pins,cache={},{},{}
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
old_receipt_path=HERE/(OLD+"proof-runner-v1.json");old_receipt=json.loads(cache.setdefault(str(old_receipt_path),old_receipt_path.read_bytes()))
old_receipt_pin=pin(old_receipt_path)
check("retained59_proof_reused_no_replay",old_receipt_pin["sha256"]=="708a70b5eeadc1caed14885e391b2e9b8b9d9a5607feaadca730377d3a3ad2ad" and old_receipt["all_passed"] and old_receipt["checks_count"]==59)
check("retained_primary_secondary_restoration_evidence",old_receipt["injected_primary_failure"]["flags_restored"] and old_receipt["injected_primary_and_secondary_failure"]["primary_error"]["type"]=="ArithmeticError" and old_receipt["injected_primary_and_secondary_failure"]["secondary_cleanup_errors"])
worker=load(HERE/(P+"worker-v1.py"),"owned_batched_KV_global_worker")
inverse_path=HERE/(P+"source-inverse-v1.json");inverse=json.loads(Path(inverse_path).read_bytes());pin(inverse_path)
check("actual_worker_whole_inverse",worker._inverse==worker._payload.decode() and hashlib.sha256(worker._rendered.encode()).hexdigest()==inverse["transformed_source_sha256"])
check("actual_functions_share_real_module_globals",worker.ManualScope.region.__wrapped__.__globals__ is worker.__dict__ and worker.private_backend.__globals__ is worker.__dict__ and worker.bound_backend.__globals__ is worker.__dict__)
old_tree=ast.parse(worker._payload.decode());new_tree=ast.parse(worker._rendered)
def function_body(tree,name):
    return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
check("unchanged_flag_restore_source",function_body(old_tree,"restore_flags")==function_body(new_tree,"restore_flags"))
def scope_region(tree):
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ManualScope")
    return ast.dump(next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=="region"),include_attributes=False)
check("unchanged_Scope_region_failure_restoration_source",scope_region(old_tree)==scope_region(new_tree))
check("unchanged_metric_binding",worker.namespace["precision_errors"] is worker.local.precision_errors)
# Real protected admission; only the absent root review/AP is virtual.
class ReviewPath:
    def read_text(self):return '{"source_review_passed":true}'
class AdmissionPath:
    def __init__(self,plan,card,wrong=False):self.plan,self.card,self.wrong=plan,card,wrong
    def read_text(self):return json.dumps(self.plan)
    def resolve(self):return HERE/(P+f"admitted-runner-gpu{self.card}-v1.json") if not self.wrong else HERE/(OLD+f"admitted-runner-gpu{self.card}-v1.json")
review_path="/CPU-proof-only/root-source-review.json";review_SHA=hashlib.sha256(b'{"source_review_passed":true}').hexdigest()
real_Path,real_sha=worker.Path,worker.sha
worker.Path=lambda p:ReviewPath() if str(p)==review_path else Path(p)
worker.sha=lambda p:review_SHA if str(p)==review_path else pin(p)["sha256"]
for card in (0,3):
    pp=HERE/(P+f"prepare-runner-gpu{card}-v1.json");pin(pp);prep=json.loads(pp.read_bytes())
    admitted=dict(prep,default_off=False,dispatch_allowed=True,root_source_admission=dict(path=review_path,sha256=review_SHA))
    output=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/prep["job_label"]/"worker"
    check("new_protected_admission_gpu"+str(card),worker.admission(AdmissionPath(admitted,card),output)==admitted)
    bad=dict(admitted,expected_actual_runtime_ledger_two_operations={})
    for label,plan,wrong_path,wrong_output in (("changed_ledger",bad,False,False),("old_AP_namespace",admitted,True,False),("wrong_output_namespace",admitted,False,True)):
        try:worker.admission(AdmissionPath(plan,card,wrong_path),output/"wrong" if wrong_output else output)
        except ValueError:check("reject_gpu"+str(card)+"_"+label,True)
        else:raise AssertionError(label)
worker.Path,worker.sha=real_Path,real_sha
# Reuse ONLY pinned mock setup/definitions; old suite and run_case never execute.
setup=old_source[old_source.index('proof_path = HERE/'):old_source.index('\ndef run_case(')]
before='sft31-current-attention-centered-BF16-global-resume-20261010-prepare-runner-gpu3-v1.json'
after=P+'prepare-runner-gpu3-v1.json'
check("one_exact_mock_metadata_route",setup.count(before)==1);setup=setup.replace(before,after)
exec(compile(setup,str(old_proof_path)+":mock_setup_only","exec"),globals())
calls["bmm"]=0
def strict_bmm(a,b,*,out_dtype):
    check("actual_bmm_inside_five_flag_Scope",worker.flags(Torch)==[True,False,False,False,False])
    caller=sys._getframe(1)
    if caller.f_code.co_name=="injected":caller=caller.f_back
    check("actual_bmm_from_new_global_factory","batched-KV-resume-20261010-candidate-v1.py:global" in caller.f_code.co_filename)
    check("actual_bmm_global_batch_geometry_BF16_FP32",a.dtype==b.dtype=="bf16" and out_dtype=="f32" and len(a.shape)==len(b.shape)==3 and a.shape[0]==b.shape[0]==8 and a.shape[2]==b.shape[1])
    calls["bmm"]+=1;return Descriptor((8,a.shape[1],b.shape[2]),"f32")
Torch.bmm=staticmethod(strict_bmm)
def run_target(card,fail_bmm=False):
    global GPU,plan
    prep=json.loads((HERE/(P+f"prepare-runner-gpu{card}-v1.json")).read_bytes())
    GPU=prep["GPU"];plan=dict(prep,Torch_git=Torch.version.git_version)
    fake_environment["CUDA_VISIBLE_DEVICES"]=GPU["UUID"]
    memory.clear();log.clear();calls.update(mm=0,bmm=0,copy=0,outer_add=0,analytic_zero=0)
    det.update(enabled=False,warn=False,fail_restore=False)
    restores.clear();pinned_payloads.clear()
    if fail_bmm:
        def injected(a,b,*,out_dtype):
            if calls["bmm"]==3:raise ArithmeticError("injected new batched product")
            return strict_bmm(a,b,out_dtype=out_dtype)
        Torch.bmm=staticmethod(injected)
    output=VirtualPath("/CPU-proof-only/new-global-batched-"+str(card)+("-failure" if fail_bmm else ""))
    error=None
    try:worker.run(VirtualPath("/CPU-proof-only/AP"),output)
    except BaseException as e:error=e
    finally:Torch.bmm=staticmethod(strict_bmm)
    report=json.loads(memory[str(output/"centered-BF16-batched-KV-manual-screen.json")])
    check("target_cleanup_gpu"+str(card),report["flags_restored"] and report["owned_allocator_cleanup_pass"] and not report["secondary_cleanup_errors"] and all(x in log for x in ("synchronize","clear_workspaces","empty_cache")))
    check("actual_immutable_workspace_gpu"+str(card),fake_environment=={"CUDA_VISIBLE_DEVICES":GPU["UUID"],"CUBLAS_WORKSPACE_CONFIG":worker.WORKSPACE})
    if fail_bmm:
        check("new_bmm_primary_preserved",isinstance(error,ArithmeticError) and report["primary_error"]["type"]=="ArithmeticError" and report["primary_error"]["message"]=="injected new batched product")
        check("new_bmm_failed_scope_recorded",report["failed_manual_scope"]["complete_forward_calls"]==1 and report["failed_manual_scope"]["complete_backward_calls"]==0 and report["failed_manual_scope"]["flags_final"]==[False]*5)
        result=dict(primary_error=report["primary_error"],mm_calls=calls["mm"],bmm_calls=calls["bmm"],flags_restored=report["flags_restored"],owned_allocator_cleanup_pass=report["owned_allocator_cleanup_pass"],failed_manual_scope=report["failed_manual_scope"])
    else:
        check("actual_two_full_operations_gpu"+str(card),error is None and report["full_operations_completed"]==2)
        entry=report["cases"][0]["variants"][0]
        check("actual_new_mm_bmm_Scope_finish_ledger_gpu"+str(card),entry["actual_manual_dtype_ledger"]==worker.EXPECTED_LEDGER and calls["mm"]==112 and calls["bmm"]==64)
        check("actual_four_regions_restored_gpu"+str(card),all(entry["strict_scope"].get(k)==v for k,v in plan["actual_manual_runtime_guard_required"].items()))
        check("profile_second_existing_operation_gpu"+str(card),log.count("attention_forward")==log.count("attention_backward")==log.count("profiler_enter")==1)
        check("actual_new_factory_framework_namespace_gpu"+str(card),worker._runtime_torch is Torch and namespace["_runtime_torch"] is Torch)
        check("original_strided_input_and_reference_declarations_gpu"+str(card),len(restores)==8 and len(pinned_payloads)==2)
        check("no_new_reference_FP64_pair_gpu"+str(card),report["references_computed"]==report["FP64_contractions"]==0 and all(m["legacy_1e6_pair_diagnostic_only"] is None for m in entry["metrics"].values()))
        result=dict(mm_calls=calls["mm"],bmm_calls=calls["bmm"],matmul_launches=calls["mm"]+calls["bmm"],ledger=entry["actual_manual_dtype_ledger"],Scope=entry["strict_scope"],flags_restored=report["flags_restored"],owned_allocator_cleanup_pass=report["owned_allocator_cleanup_pass"],primary_error=None,secondary_cleanup_errors=report["secondary_cleanup_errors"])
    return result
success3=run_target(3);success0=run_target(0);failure=run_target(3,True)
check("original_two_chunk_causal_geometry",meta["groups"]==8 and meta["window"] is None and meta["mask_window"] is None and meta["caller_scalars"]=={"dropout":0.0,"scaling":1.0,"sliding_window":None} and meta["tensors"]["Q"]["shape"]==[1,32,1924,512] and meta["tensors"]["K"]["shape"]==[1,4,1924,512])
check("preimport_workspace_guard_preserved",worker.rendered_run.index("CUBLAS_WORKSPACE_CONFIG")<worker.rendered_run.index("import torch"))
check("unchanged_controller_source_inverse",worker.transform(worker.original_run,worker.RUN_SEAMS)==worker.rendered_run)
check("retained_metrics_policy_untransformed",all("precision_errors" not in before+after for before,after,_ in worker.RUN_SEAMS))
for name,old in imports.items():
    if old is None:sys.modules.pop(name,None)
    else:sys.modules[name]=old
check("no_actual_framework_imports",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("CPU45_empty_CVD_math1_AS512",os.sched_getaffinity(0)=={45} and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and resource.getrlimit(resource.RLIMIT_AS)[0]==512*2**20 and all(os.environ[n]=="1" for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
check("bounded_proof_wall90s",time.monotonic()-START<90)
out=HERE/(P+"proof-runner-v1.json");check("new_receipt_only",not out.exists())
receipt=dict(schema="global_batched_KV_targeted_actual_compiled_runner_CPUproof_v1",all_passed=True,checks_count=len(checks),checks=checks,source_pins=pins,actual_controller_success_gpu0=success0,actual_controller_success_gpu3=success3,new_bmm_primary_failure=failure,unchanged59_failure_proof_reused=old_receipt_pin,inherited_suites_replayed=0,inherited_mock_setup_only_source=pin(old_proof_path),source_metadata_bytes_read=sum(map(len,cache.values())),wall_seconds=time.monotonic()-START,process_VmHWM_KiB=int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:"))),resource_envelope=dict(CPU=45,CUDA_VISIBLE_DEVICES="",math_threads=1,address_space_max_bytes=512*2**20),actual_framework_imports=0,actual_GPU_calls=0,payload_reference_trace_reads=0,scope="Actual new compiled controller, bound global bmm core, ManualScope and finish ledgers execute against storage-free descriptors. Metrics/profile/NVML/leases/payload I/O are stand-ins; old failure suite is reused without execution. CUDA/numerical/fit/timing qualification held.")
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(all_passed=True,checks_count=len(checks),wall_seconds=receipt["wall_seconds"],process_VmHWM_KiB=receipt["process_VmHWM_KiB"],gpu0_matmuls=success0["matmul_launches"],gpu3_matmuls=success3["matmul_launches"])))
