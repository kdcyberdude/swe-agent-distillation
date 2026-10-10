"""One bounded metadata/current+archive closure; no tensor/reference/raw trace reads."""
import hashlib,json,math,os,resource,sys,time
from pathlib import Path
START=time.monotonic();R=Path(__file__).resolve().parents[3];H=R/"benchmarks/training_perf/research";O=R/"benchmarks/results/training_perf/gpu_queue/jobs"
P="sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-"
cache,pins,checks={},{},{}
def check(name,ok):
    if not ok:raise AssertionError(name)
    checks[name]=True
def read(path):
    path=Path(path).resolve();key=str(path)
    if key not in cache:
        check("read_root_owned_only",path.is_relative_to(R))
        check("no_payload_rawtrace_reads",path.suffix not in (".safetensors",".pt",".pth",".bin",".npz",".npy",".cubin") and "trace.json" not in path.name)
        size=path.stat().st_size;check("file16MiB",size<=16*2**20)
        raw=path.read_bytes();cache[key]=raw
        check("source_archive_metadata64MiB",sum(map(len,cache.values()))<=64*2**20)
        pins[key]=dict(path=key,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return cache[key]
def pin(path):read(path);return pins[str(Path(path).resolve())]
def data(path):return json.loads(read(path))
def item_join(item):
    actual=pin(item["path"]);check("exact_pin_"+item["sha256"],all(actual[k]==item[k] for k in ("path","bytes","sha256")))
    return actual
def finite_values(x):
    if isinstance(x,float):return math.isfinite(x)
    if isinstance(x,list):return all(finite_values(v) for v in x)
    if isinstance(x,dict):return all(finite_values(v) for v in x.values())
    return True
def stat_tree(root):
    files=[p for p in root.rglob("*") if p.is_file()]
    sizes=[p.stat().st_size for p in files]
    return dict(files=len(files),bytes=sum(sizes),max_file_bytes=max(sizes,default=0),scope="STAT only; no cache/PTX/binary/rawtrace contents read")
admission_path=H/(P+"root-operation-actual-admission-v3.json");admission=data(admission_path)
review_path=H/(P+"root-operation-source-review-v3.json");review=data(review_path)
check("root_review_admission",review["source_review_passed"] and len(admission["arms"])==4 and admission["qualification_held"])
inventory=item_join(review["inventory"]);inv=data(inventory["path"])
proof_pin=item_join(inv["files"]["operation-proof-runner-v2.json"]);proof=data(proof_pin["path"])
check("source_proof_earned_no_replay",proof["all_passed"] and all(proof["checks"].values()) and proof["inherited_suites_replayed"]==0 and inv["proof_passed"])
failure_pin=item_join(inv["retained_V1_actual_failure"]);failure=data(failure_pin["path"])
check("V1_failed_environment_retained",len(failure["arms"])==4 and all(a["full_operations_completed"]==0 and a["allocator_cleanup_passed"] and a["flags_restored"] for a in failure["arms"]))
source_archive_joins=[];arms=[];all_screens=[]
for arm in admission["arms"]:
    case,card=arm["case"],arm["card"];key=case+"_gpu"+str(card)
    check(key+"_admitted",arm["actual_worker_admission_passed"] and arm["actual_queue_validation_passed"])
    ap_pin=item_join(arm["AP"]);mf_pin=item_join(arm["MF"]);ap=data(ap_pin["path"]);mf=data(mf_pin["path"])
    expected_label=f"sft31_current_attention_centered_BF16_fused_dS_pack_{case}_resume_20261010_gpu{card}_v2"
    check(key+"_exact_job_namespace",ap["job_label"]==mf["label"]==expected_label)
    d=O/expected_label
    job=data(d/"job.json");launch=data(d/"launch.json");receipt=data(d/"receipt.json")
    report_path=d/"worker/centered-BF16-fused-dS-pack-manual-screen.json";report=data(report_path)
    check(key+"_C0_exit0",receipt["label"]==expected_label and receipt["exit_code"]==0 and receipt["reason"]=="completed" and not receipt["timed_out"])
    check(key+"_job_MF_launch",pin(d/"job.json")["sha256"]==mf_pin["sha256"]==launch["job_sha256"] and job==mf and launch["source_sha256"]==mf["source_sha256"])
    check(key+"_command_source_workspace",receipt["command"]==launch["command"] and launch["command"][:5]==mf["command"][:5] and launch["command"][-1]==str(d/"worker") and launch["environment"]["CUBLAS_WORKSPACE_CONFIG"]==ap["CUBLAS_WORKSPACE_CONFIG"]==":4096:8" and "TRITON_CACHE_DIR" not in mf["environment"])
    check(key+"_lease_UUID_join",launch["gpus"]==receipt["gpus"]==mf["gpus"]==[card] and launch["uuids"]==[ap["GPU"]["UUID"]] and launch["environment"]["CUDA_VISIBLE_DEVICES"]==ap["GPU"]["UUID"] and len(report["lease_FDs"])>=2 and all(type(v) is int and v>=0 for v in report["lease_FDs"]))
    check(key+"_AP_protected_prep",not ap["default_off"] and ap["dispatch_allowed"] and ap["root_source_admission"]["path"]==str(review_path) and pin(review_path)["sha256"]==ap["root_source_admission"]["sha256"])
    prep=data(H/(P+f"operation-{case}-prepare-runner-gpu{card}-v2.json"))
    check(key+"_exact_prep_join",set(ap)==set(prep)|{"root_source_admission"} and all(ap[k]==v for k,v in prep.items() if k not in ("default_off","dispatch_allowed")))
    check(key+"_unchanged_policy_reference_input_metadata",ap["numerical_policy_unchanged"] and ap["legacy_1e6_pair_diagnostic_only"] is None and ap["precision_variants"]==["BF16"] and set(ap["metadata"])=={case})
    for path,digest in ap["source_sha256"].items():
        check(key+"_current_AP_source_"+digest,pin(path)["sha256"]==digest)
    for path,digest in mf["source_sha256"].items():
        current=pin(path);archived=pin(d/"sources"/digest)
        check(key+"_current_archive_source_"+digest,current["sha256"]==archived["sha256"]==digest and current["bytes"]==archived["bytes"])
        source_archive_joins.append(dict(job=expected_label,current=current,archive=archived))
    check(key+"_two_ops_no_refs_F64",report["full_operations_completed"]==ap["full_operations"]==2 and report["references_computed"]==report["FP64_contractions"]==0 and ap["additional_profile_replays"]==0)
    check(key+"_cleanup_all_qualification_held",report["flags_restored"] and report["owned_allocator_cleanup_pass"] and report["final_allocator_bytes"]==0 and report["secondary_cleanup_errors"]==[] and all(v is False for v in report["qualification"].values()))
    check(key+"_worker_queue_host_resource_caps",receipt["wall_seconds"]<=75 and report["whole_worker_seconds"]<=60 and mf["timeout_seconds"]==75 and mf["max_ram_gib"]==4 and mf["cpu_threads"]==mf["worker_threads"]==1 and len(launch["cores"])==1 and report["peak_allocator_bytes"]<=3*2**30)
    prelude=report["pointwise_eager_parity_prelude"]
    check(key+"_actual_eager_bits_parity",prelude["passed"] and prelude["finite"] and prelude["high_BF16_bits_equal"] and prelude["low_BF16_bits_equal"] and prelude["flags_restored"] and prelude["secondary_flag_errors"]==[] and prelude["elements"]==182 and prelude["full_operation_credit"]==prelude["reference_calls"]==prelude["FP64_contractions"]==0)
    check(key+"_one_exact_case_variant",len(report["cases"])==1 and report["cases"][0]["kind"]==case and len(report["cases"][0]["variants"])==1)
    v=report["cases"][0]["variants"][0];s=v["strict_scope"]
    check(key+"_original_mm_pack_fused_ledger",v["actual_manual_dtype_ledger"]==ap["expected_actual_runtime_ledger_two_operations"] and v["actual_pack_ledger"]==ap["expected_actual_pack_ledger_two_operations"] and v["actual_fused_pack_ledger"]=={"launches":64 if case=="local" else 16,"elements":177873664 if case=="local" else 177931264})
    check(key+"_strict_scope_actual5flags_restored",all(s.get(k)==value for k,value in ap["actual_manual_runtime_guard_required"].items()) and s["actual_pack_ledger"]==v["actual_pack_ledger"] and s["actual_fused_pack_ledger"]==v["actual_fused_pack_ledger"])
    jit=v["actual_Triton_JIT_ledger"]
    check(key+"_actual3JIT_3_7_1_original_options",s["actual_Triton_JIT_ledger"]==jit and jit["compiled_specializations"]==len(jit["compiled"])==3 and jit["Triton_version"]=="3.7.1" and jit["calls"]=={"micro":1,"operation":64 if case=="local" else 16} and jit["cache_environment_unchanged"] and jit["cache_directory"]==str(d/"worker/triton-cache"))
    target=ap["GPU"]["capability"][0]*10+ap["GPU"]["capability"][1]
    check(key+"_actual_arch_PTX_pins",sum(x["stage_first_seen"]=="micro" for x in jit["compiled"].values())==1 and all(x["target_arch"]==target and x["num_warps"]==4 and x["enable_fp_fusion"] is False and x["enable_reflect_ftz"] is False and len(x["PTX_sha256"])==64 and x["PTX_bytes"]<=2**20 and x["first_call_host_seconds_including_compile_launch"]>=0 for x in jit["compiled"].values()) and jit["actual_PTX_check"]=="separate RN sub/mul, BF16 RTNE, no FMA")
    cache_stat=stat_tree(d/"worker/triton-cache");artifact_stat=stat_tree(d/"worker")
    check(key+"_cache_STAT_artifact_caps",cache_stat["bytes"]==jit["cache"]["bytes"] and cache_stat["files"]==jit["cache"]["files"] and artifact_stat["bytes"]<=64*2**20 and artifact_stat["max_file_bytes"]<=16*2**20)
    metrics={}
    for output,m in v["metrics"].items():
        precision=m["predeclared_BF16_precision_screen"];repeat=m["repeat"];row=precision["row_diagnostics"]
        check(key+"_"+output+"_unchanged_BF16_policy_pass",precision["passed"] and precision["finite"] and finite_values(precision) and precision["coordinate_failures"]==precision["row_failures"]==precision["exact_zero_row_failures"]==0 and precision["first32_significant_coordinate_outliers"]==[])
        check(key+"_"+output+"_repeat_pass",repeat["passed"] and repeat["finite"] and repeat["relative_L2"]==repeat["max_abs"]==0 and repeat["coordinate_failures"]==repeat["row_failures"]==repeat["exact_zero_row_failures"]==0)
        check(key+"_"+output+"_bounded_zero_rows_tail_diagnostics",row["diagnostic_only"] and row["acceptance_thresholds_changed"] is False and row["max_retained_rows"]==64 and len(row["retained_rows"])<=64 and row["reference_zero_failures"]==row["reference_zero_first_position_failures"]==row["reference_zero_other_position_failures"]==0 and m["legacy_1e6_pair_diagnostic_only"] is None)
        metrics[output]=dict(predeclared_BF16_precision_screen=precision,repeat=repeat,retained_FP32_reference_legacy_diagnostic=m["retained_FP32_reference_legacy_diagnostic"],legacy_1e6_pair_diagnostic_only=None,represented_output_SHA256=m["SHA256"])
        all_screens.append(precision["passed"])
    check(key+"_four_forward_backward_outputs",set(metrics)=={"Y","gQ","gK","gV"})
    arms.append(dict(case=case,card=card,job_label=expected_label,AP=ap_pin,MF=mf_pin,receipt=pin(d/"receipt.json"),launch=pin(d/"launch.json"),job=pin(d/"job.json"),runtime_report=pin(report_path),GPU=ap["GPU"],launch_started_utc=launch["started_utc"],finished_utc=receipt["finished_utc"],queue_wall_seconds=receipt["wall_seconds"],whole_worker_seconds=report["whole_worker_seconds"],lease_join_scope="Retained launch/AP UUID, lease FDs and C0 closure; no live lease reread.",full_operations_completed=2,parity_prelude=prelude,strict_scope=s,actual_manual_dtype_ledger=v["actual_manual_dtype_ledger"],actual_pack_ledger=v["actual_pack_ledger"],actual_fused_pack_ledger=v["actual_fused_pack_ledger"],actual_Triton_JIT_ledger=jit,cache_STAT=cache_stat,artifact_STAT=artifact_stat,PTX_pin_scope="Runtime checked PTX text and reported SHA; cache contents were STAT only, not reread.",metrics=metrics,diagnostic_timings=dict(unprofiled_host_seconds=v["unprofiled_host_seconds_diagnostic"],profiled_host_seconds=v["profiled_host_seconds_diagnostic"],profile=v["profile"],board_energy_joules=v["board_energy_joules"],energy_scope=v["energy_scope"]),peak_allocator_bytes=report["peak_allocator_bytes"],final_allocator_bytes=0,flags_restored=True,owned_allocator_cleanup_pass=True,qualification=report["qualification"]))
check("all16_predeclared_screens",len(all_screens)==16 and all(all_screens))
check("CPU45_emptyCVD_math1_AS4GiB",os.sched_getaffinity(0)=={45} and os.environ["CUDA_VISIBLE_DEVICES"]=="" and resource.getrlimit(resource.RLIMIT_AS)[0]==4*2**30 and all(os.environ[k]=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
check("no_framework_imports",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("wall90s",time.monotonic()-START<90)
out=H/(P+"readout-actual-v1.json");decision=H/(P+"decision-v1.md");check("new_output_files_only",not out.exists() and not decision.exists())
# Earlier schema reconnaissance was metadata only; keep its duplicate reads visible separately.
scout_paths=[H/(P+"root-operation-actual-admission-v3.json"),H/(P+"root-operation-source-review-v3.json"),H/(P+"operation-local-queue-manifest-gpu3-v3.json"),O/"sft31_current_attention_centered_BF16_fused_dS_pack_local_resume_20261010_gpu3_v2/receipt.json",O/"sft31_current_attention_centered_BF16_fused_dS_pack_local_resume_20261010_gpu3_v2/worker/centered-BF16-fused-dS-pack-manual-screen.json",O/"sft31_current_attention_centered_BF16_fused_dS_pack_local_resume_20261010_gpu3_v2/launch.json",O/"sft31_current_attention_centered_BF16_fused_dS_pack_local_resume_20261010_gpu3_v2/job.json",O/"sft31_current_attention_centered_BF16_fused_dS_pack_local_resume_20261010_gpu3_v2/worker/centered-BF16-fused-dS-pack-manual-screen.json",H/(P+"operation-inventory-v2.json"),H/(P+"operation-proof-runner-v2.json")]
scout_bytes=sum(p.stat().st_size for p in scout_paths)
result=dict(schema="fused_ds_pack_actual_four_retained_operations_closure_v1",passed=True,retained_operation_closure_passed=True,qualification=dict(numerical_full_model=False,pilot=False,performance=False,training_quality=False,sustained=False),root_admission=pin(admission_path),root_review=pin(review_path),inventory=inventory,source_proof_receipt=proof_pin,source_proof_counter_fields=dict(inventory_proof_checks=inv["proof_checks"],receipt_checks_count=proof["checks_count"],receipt_checks_dictionary_entries=len(proof["checks"]),all_check_values_true=all(proof["checks"].values()),scope="Fields retained exactly as written; no proof replay or counter normalization."),retained_V1_failed_environment=failure_pin,arms=arms,source_current_archive_joins=source_archive_joins,source_and_metadata_pins=pins,checks=checks,checks_count=len(checks),all16_unchanged_BF16_screens_passed=True,all16_repetitions_passed=True,same_kernel_eager_high_low_bits_four_passed=True,read_accounting=dict(unique_reader_files=len(cache),unique_read_hash_bytes=sum(map(len,cache.values())),each_current_archive_named_path_hashed_once=True,JSON_parse_uses_same_read_bytes=True,schema_reconnaissance_metadata_read_calls=len(scout_paths),schema_reconnaissance_bytes=scout_bytes,total_read_bytes_including_reconnaissance=sum(map(len,cache.values()))+scout_bytes,cache_trace_artifact_contents_read_bytes=0,payload_reference_array_contents_read_bytes=0),source_reader=pin(__file__),wall_seconds=time.monotonic()-START,process_VmHWM_KiB=int(next(l.split()[1] for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmHWM:"))),resource_envelope=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES="",address_space_bytes=4*2**30,wall_cap_seconds=90,source_archive_metadata_cap_bytes=64*2**20,file_cap_bytes=16*2**20,output_report_cap_bytes=2*2**20),scope="Four retained operation diagnostics only. Actual compile/parity/gates/counts/fit/cleanup closed. No model/learner/quality/controlledspeed or >=600s usefulMFU promotion; fixed original useful numerator unchanged.")
raw=json.dumps(result,indent=2,sort_keys=True)+"\n";check("report2MiB",len(raw.encode())<=2*2**20);out.write_text(raw)
rows=[]
for a in arms:
    ph=a["diagnostic_timings"]["profile"]["phases"]
    rows.append("| "+a["case"]+" | "+str(a["card"])+" | "+f'{ph["attention_forward"]["GPU_kernel_and_transfer_union_seconds"]*1000:.3f}'+" | "+f'{ph["attention_backward"]["GPU_kernel_and_transfer_union_seconds"]*1000:.3f}'+" | "+str(a["peak_allocator_bytes"])+" |")
notes=["# Fused dS V2 retained-operation decision","","All four C0 closures pass the exact source/AP/MF/current-archive joins, same-kernel eager high/low-bit prelude, unchanged BF16 numerical gates and repetition, actual compiler flags/three specializations, strict Scope counts, lease UUID metadata, resource and cleanup gates. The16 forward/backward component screens are finite with zero coordinate, row and exact-zero failures. Source evidence supports this retained pointwise fusion; full-model and training qualification remain held.","","| Case | Physical GPU | FW GPU union ms | BW GPU union ms | Peak allocator B |","|---|---:|---:|---:|---:|",*rows,"","These are historical operation diagnostics, including profiler/observer overhead and imperfectly attributed host uncovered spans. They are not a matched control or learner gain. First-call compile-plus-launch and the182-element prelude are separate from the second-operation profile, inside the unchanged worker caps. Board-counter joules cover the profiler scope; same-interval sustained energy and DRAM/PCIe/P2P bandwidth remain unknown.","","The original V1 environment failures remain: four jobs stopped before any full operation because preparation pinned Triton3.6.0 instead of actual training-interpreter3.7.1. V2 source/proof counter fields are retained verbatim in the JSON (declared count versus dictionary entries); no old suite was replayed. Historical native/legacy reference failures remain diagnostic holds; old1e-6 paired tensors are absent.","","References: [actual readout]("+str(out)+"), [root admission]("+str(admission_path)+"), [root review]("+str(review_path)+"), [failed V1]("+str(failure_pin["path"])+").","","Next decision stays with root: no learner integration or new GPU work is authorized by this readout. Removing temporary dS/cast launches earns an operation gate, not the>=25% average usefulMFU over>=600 productive seconds target."]
decision.write_text("\n".join(notes)+"\n")
print(json.dumps(dict(passed=True,checks=len(checks),readout_bytes=out.stat().st_size,readout_SHA256=hashlib.sha256(out.read_bytes()).hexdigest(),decision_bytes=decision.stat().st_size,decision_SHA256=hashlib.sha256(decision.read_bytes()).hexdigest(),unique_read_hash_bytes=result["read_accounting"]["unique_read_hash_bytes"],total_bytes_including_reconnaissance=result["read_accounting"]["total_read_bytes_including_reconnaissance"],wall_seconds=result["wall_seconds"],VmHWM_KiB=result["process_VmHWM_KiB"],timing_rows=rows)))
