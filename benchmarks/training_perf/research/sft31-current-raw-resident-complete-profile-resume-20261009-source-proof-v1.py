"""Stdlib-only complete-profile source and actual nested namespace proof."""
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-complete-profile-resume-20261009-"
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location("held_profile_proof_worker",HERE/(PREFIX+"worker-v1.py"))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def main():
    selected=Path(worker.read(worker.PREP)["selected_worker_snapshot"]).read_text()
    candidate=worker.raw.training_source(selected,"candidate")
    changed=worker.instrument_source(selected)
    checks=[]
    def check(label,condition):
        worker.require(condition,label);checks.append(label)
    inverse=worker.routed(changed,(("profiled = args.profile and repetition in (1, 2) and (args.profile_rank is None or rank == args.profile_rank)","profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)"),))
    check("wholeprofile source inverse equals frozenraw candidate",worker.helpers()["inverse_source"](inverse)==candidate)
    check("both actual original updates profiled","repetition in (1, 2)" in changed)
    tree=ast.parse(changed)
    complete=[n for n in ast.walk(tree) if isinstance(n,ast.With) and any(isinstance(i.context_expr,ast.IfExp) and isinstance(i.context_expr.body,ast.Call) and any(isinstance(a,ast.Constant) and a.value=="SFT31/complete_update" for a in i.context_expr.body.args) for i in n.items)]
    check("complete gradient clip allreduce optimizer finalsync insideprofiler",len(complete)==1 and all(s in ast.unparse(complete[0]) for s in ["SFT31/gradient_validation_clip","SFT31/norm_all_reduce","optimizer.step()","SFT31/final_sync"]))
    check("raw410preload/sharedgrouping220math preserved","_raw_training_ready" in changed)
    check("same Adam and gradient math unchanged",changed.count("optimizer.step()") == selected.count("optimizer.step()") and changed.count("torch.float64") == selected.count("torch.float64"))
    prep=worker.read(worker.PREP)
    check("all6 short original profile no tensorcapture",prep["endpoint_updates"]=={"control":2,"candidate":2} and prep["profile_policy"]["all6_ranks"] and prep["profile_policy"]["tensor_values"]==0)
    src=worker.observation_sources()
    check("decode+FSDP+nativelabels and dimensions",all(s in src["install"] for s in ["raw_BF16_reconstruction","FSDPParamGroup","in_features","out_features","_native_prepared"]))
    check("appendonly separateupdate traces","update{registry[\"repetition\"]}" in src["export"] and "not trace.exists()" in src["export"])
    check("GPUcalibration explicitlyunknown",prep["GPU_clock_calibration_qualified"] is False and "GPU_clock_calibration_qualified" in src["export"])
    check("no addedCUDA synchronization",changed.count("torch.cuda.synchronize()") == selected.count("torch.cuda.synchronize()"))
    cspec=importlib.util.spec_from_file_location("held_profile_proof_controller",HERE/(PREFIX+"controller-v1.py"));controller=importlib.util.module_from_spec(cspec);cspec.loader.exec_module(controller)
    cs=controller.controller_source()
    check("exactcontroller guards all6 and caps","job['gpus']==list(range(6))" in cs and "<=208*2**30" in cs and "<=630" in cs and "<=700" in cs and "job['timeout_seconds']==720" in cs)
    prior_path=HERE/"sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py"
    main_node=next(n for n in ast.parse(prior_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="main")
    oldns={};exec(compile(ast.Module(body=[main_node],type_ignores=[]),str(prior_path),"exec"),oldns)
    prior=SimpleNamespace(main=oldns["main"],ROOT=worker.ROOT,HERE=HERE)
    routed_main=worker.route_main_source(inspect.getsource(prior.main))
    outer=worker.raw.raw_outer_source(inspect.getsource(worker.basis.run))
    seam="    globals_['_raw_training_ready']=_raw_training_ready"
    outer=worker.routed(outer,((seam,seam+"\n    globals_.update(_profile_install=install,_profile_export=export,_profile_restore=restore,_profile_observer_context=observer_context)"),("'ENDPOINTS':{'control':6,'candidate':6}","'ENDPOINTS':{'control':2,'candidate':2}")))
    test=worker.routed(outer,(("    globals_['main']()\n","    return globals_\n"),))
    check("test only suppresses final framework main",worker.routed(test,(("    return globals_\n","    globals_['main']()\n"),))==outer)
    scope={**vars(worker.basis),**vars(worker.raw),**vars(worker),"admission":lambda _:prep,"read":lambda _: {"token":"tiny_profile_namespace_proof"},"write":lambda *args:None,"load_prior":lambda:prior,"initializer_only_source":worker.instrument_source,
      "_raw_route_init":worker.raw.raw_route_init,"_raw_route_context":worker.raw.raw_route_context,"_raw_frozen_weight_flag":worker.raw.raw_frozen_weight_flag,"_raw_enable_host_input_cache":worker.raw.raw_enable_host_input_cache,"_raw_init_memory_finish":worker.raw.raw_init_memory_finish,"_raw_training_ready":worker.raw.raw_training_ready,
      "ctypes":SimpleNamespace(CDLL=lambda _:SimpleNamespace(prctl=lambda *a:0)),"os":SimpleNamespace(getppid=lambda:10,getpid=lambda:11,getpgrp=lambda:12,environ={"LOCAL_RANK":"2"})}
    exec(compile(test,str(worker.ENTRY)+":actual_outer_tiny_test","exec"),scope)
    actual=scope["run"]("candidate",HERE)
    check("actual outer public profiling helpers and endpoints wired",actual["ENDPOINTS"]=={"control":2,"candidate":2} and actual["instrument_source"] is worker.instrument_source and actual["_profile_install"] is worker.install)
    nodes=[n for n in ast.parse(routed_main).body[0].body if (isinstance(n,ast.Assign) and any((isinstance(t,ast.Name) and t.id=="namespace") or (isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id=="namespace") for t in n.targets)) or (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=="namespace" and n.value.func.attr=="update")]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(worker.ENTRY)+":actual_inner_tiny_test","exec"),actual)
    check("actual innernamespace profilinghelpers wired",all(actual["namespace"][k] is actual[k] for k in ["_profile_install","_profile_export","_profile_restore","_profile_observer_context","_row_only_init_policy","_raw_training_ready"]))
    check("no framework imports sourcecheck",not any(x in sys.modules for x in ["torch","triton","vllm","safetensors","pynvml"]))
    result={"schema":"raw_complete_profile_source_proof_v1","status":"PASS_SOURCE_ONLY_WHOLE_INVERSE_AND_ACTUAL_NAMESPACE","checks":checks,"generated_profile_source_sha256":hashlib.sha256(changed.encode()).hexdigest(),"whole_inverse_sha256":hashlib.sha256(candidate.encode()).hexdigest(),"observer_sources":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in src.items()},"framework_GPU_tensor_trace_payload_calls":0,"GPU_clock_calibration_qualified":False,"numerical_pilot_performance_qualification":False,"namespace_scope":"Actual generated outer run executes against stdlib stubs with only final main call replaced to return globals; actual routed original prior-main namespace assignments executed; no framework/factory/tensor execution."}
    (HERE/(PREFIX+"source-proof-v1.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"checks":len(checks)}))

if __name__=="__main__":main()
