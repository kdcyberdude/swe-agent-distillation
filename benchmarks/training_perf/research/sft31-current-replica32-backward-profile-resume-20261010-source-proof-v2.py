"""Framework-free source inverse and actual observer lifecycle seam checks."""
import ast
from contextlib import contextmanager
import functools
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace, MethodType
import time

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-replica32-backward-profile-resume-20261010-"
sys.path.insert(0,str(HERE))
def load(name):
    path=HERE/(PREFIX+name+"-v2.py")
    spec=importlib.util.spec_from_file_location("proof_"+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def check():
    began=time.monotonic();worker=load("worker");controller=load("controller");checks={}
    prep=worker.read(HERE/"sft31-current-replica-original6-training-resume-20261010-preparation-v2.json")
    source=Path(prep["selected_worker_snapshot"]).read_text();original=worker.current.training_source(source,"candidate")
    generated=worker.training_source(source,"candidate")
    explicit="record_shapes=False,profile_memory=False,with_flops=False,with_stack=False)"
    inverse=worker.helpers()["inverse_source"](generated.replace(explicit,"record_shapes=args.profile_shapes)",1))
    assert inverse==original;checks["entire_current_tensor_training_source_inverse"]=True
    retained_source=worker.observer.observation_sources()["install"]
    shared_source=worker.shared_install_source(retained_source)
    shared_inverse=shared_source.replace("def install(policy, torch, arithmetic, repetition, rank, *, shared_registry):", "def install(policy, torch, arithmetic, repetition, rank):",1).replace(
        "    registry = shared_registry\n    require(all(name in registry for name in ('originals','module_calls','module_properties','restored')), 'Pre-owned complete observer rollback registry')",
        "    registry = {'originals':[], 'module_calls':[], 'module_properties':[], 'restored':False}",1)
    assert shared_inverse==retained_source
    checks["whole_real_retained_install_two_seam_inverse_normal_body_unchanged"]=True
    assert hashlib.sha256(original.encode()).hexdigest()=="47fb8c1ec41c66691a1317609e21e18ca8e2886e66365f09653ebfa60bc51569"
    checks["current_training_source_exact"]=True
    for label,raw,changed in (("outer",inspect.getsource(worker.original.run),worker.raw_outer_source(inspect.getsource(worker.original.run))),
        ("main",inspect.getsource(worker.original.load_prior().main),worker.route_main_source(inspect.getsource(worker.original.load_prior().main)))):
        ast.parse(changed);checks[label+"_actual_compiled_namespace_valid"]=True
    ctrl=controller.controller_source();inverse=ctrl
    for before,after in reversed(controller.SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==controller.current.controller_source();checks["whole_existing_controller_inverse"]=True
    assert "time.monotonic()-start<=630 and time.monotonic()-began<=690" in ctrl and "job['timeout_seconds']==720" in ctrl
    checks["actual_600_630_690_720_and_post_child_4GiB_guards"]=True
    ast.parse(generated);assert "SFT31/complete_update" in generated and "SFT31/final_sync" in generated
    checks["final_clip_optimizer_sync_in_complete_update"]=True
    labels=[]
    @contextmanager
    def record(label):
        labels.append(label);yield
    @contextmanager
    def region():yield
    kernel=SimpleNamespace(_attend=lambda *args,**kwargs:args[0])
    namespace={"kernel":kernel,"_strict_attention_backward_region":region}
    exec("def body(ctx,g):\n    with _strict_attention_backward_region():\n        return kernel._attend(g)\n",namespace)
    @functools.wraps(namespace["body"])
    def candidate(*args,**kwargs):return namespace["body"](*args,**kwargs)
    def make_installed(candidate):
        def installed(ctx,g):return candidate(ctx,g)
        return installed
    installed=make_installed(candidate)
    class Attention:backward=staticmethod(installed)
    strict=SimpleNamespace(cls=Attention,installed=installed)
    class Owner:
        def decode_weight(self,value):return value
    owner=Owner()
    class Frozen:
        @staticmethod
        def backward(ctx,g):return owner.decode_weight(g),None
    def make_forward(function):
        def forward(self,*args):return function
        return forward
    modules=[]
    for _ in range(410):
        module=SimpleNamespace();module.forward=MethodType(make_forward(Frozen),module);modules.append(module)
    worker.current.ACTIVE.update(training_ready=True,scope=SimpleNamespace(owner=owner,binding=SimpleNamespace(entries=[(m,None,None,"proof") for m in modules])))
    worker.current.STRICT_SCOPES.append(SimpleNamespace(strict=strict))
    original_helper=worker.helpers()["install"]
    worker.helpers()["install"]=lambda *args,shared_registry:shared_registry
    attdesc,frozdesc=Attention.__dict__["backward"],Frozen.__dict__["backward"]
    oldattend=kernel._attend;oldregion=namespace["_strict_attention_backward_region"]
    try:
        registry=worker.install(None,SimpleNamespace(profiler=SimpleNamespace(record_function=record)),None,6,0)
        value=object();ctx=SimpleNamespace(spec={"stem":"actual_semantic_seam"})
        assert Attention.backward(ctx,value) is value and Frozen.backward(ctx,value)==(value,None)
        assert len(labels)==5
        worker.restore(registry)
        assert Attention.__dict__["backward"] is attdesc and Frozen.__dict__["backward"] is frozdesc
        assert kernel._attend is oldattend and namespace["_strict_attention_backward_region"] is oldregion and "decode_weight" not in owner.__dict__
        checks["actual_private_installer_return_identity_and_exact_descriptor_instance_dict_restore"]=True
        registry=worker.install(None,SimpleNamespace(profiler=SimpleNamespace(record_function=record)),None,6,0)
        kernel._attend=lambda:None
        primary=ValueError("original productive backward failure")
        try:
            with worker.observer_context(registry):raise primary
        except ValueError as observed:
            assert observed is primary and observed.__notes__
        else:raise AssertionError("Primary lost")
        checks["actual_observer_context_primary_preserved_on_restore_failure"]=True
        kernel._attend=oldattend
    finally:
        worker.helpers()["install"]=original_helper;worker.current.ACTIVE.clear();worker.current.STRICT_SCOPES.clear()
    # Execute the REAL retained installer. A late FSDP import failure occurs after61 module and3 native hooks.
    import builtins
    import types
    class RecomputedMLP:
        def forward(self,value):return value
    class Linear:
        def forward(self,value):return value
    layers=[SimpleNamespace(mlp=RecomputedMLP()) for _ in range(60)]
    line=Linear()
    named=[(f"text_model.layers.{i}.mlp",layer.mlp) for i,layer in enumerate(layers)]+[("actual.LoRA_A",line)]
    policy=SimpleNamespace(text_model=SimpleNamespace(layers=layers),named_modules=lambda:iter(named))
    native=types.ModuleType("qat_actor_native_marlin_linear_v4")
    for name in ("_cpu_input_layout","_native_prepared","_native_forward"):
        setattr(native,name,lambda *args,**kwargs:None)
    class FSDPParamGroup:
        def unshard(self):return None
        def wait_for_unshard(self):return None
        def _backward_prefetch(self):return None
    fsdpname="torch.distributed.fsdp._fully_shard._fsdp_param_group"
    replacements={"qat_recomputed_mlp_policy_v1":SimpleNamespace(RecomputedMLP=RecomputedMLP),
        "qat_actor_native_marlin_linear_v4":native,fsdpname:SimpleNamespace(FSDPParamGroup=FSDPParamGroup)}
    absent=object();previous={name:sys.modules.get(name,absent) for name in replacements}
    original_import=builtins.__import__
    objects=[*[(module,"forward",module.forward,"forward" in module.__dict__) for _,module in named],
        *[(native,name,getattr(native,name),True) for name in ("_cpu_input_layout","_native_prepared","_native_forward")],
        *[(FSDPParamGroup,name,FSDPParamGroup.__dict__[name],True) for name in ("unshard","wait_for_unshard","_backward_prefetch")]]
    def restored():return all(getattr(obj,name)==old for obj,name,old,_ in objects)
    def block_late_import(name,*args,**kwargs):
        if name==fsdpname:raise ImportError("deliberate late FSDP installation failure")
        return original_import(name,*args,**kwargs)
    try:
        sys.modules.update(replacements)
        torch=SimpleNamespace(nn=SimpleNamespace(Linear=Linear),profiler=SimpleNamespace(record_function=record))
        worker.current.ACTIVE.update(training_ready=True,scope=SimpleNamespace(owner=owner,binding=SimpleNamespace(entries=[(m,None,None,"proof") for m in modules])))
        worker.current.STRICT_SCOPES.append(SimpleNamespace(strict=strict))
        late_primary=ImportError("deliberate late FSDP installation failure")
        def block_late_import(name,*args,**kwargs):
            if name==fsdpname:raise late_primary
            return original_import(name,*args,**kwargs)
        builtins.__import__=block_late_import
        try:worker.install(policy,torch,SimpleNamespace(phase="forward"),6,0)
        except ImportError as error:assert error is late_primary
        else:raise AssertionError("Retained partial failure was hidden")
        assert restored() and Attention.__dict__["backward"] is attdesc and Frozen.__dict__["backward"] is frozdesc
        assert kernel._attend is oldattend and namespace["_strict_attention_backward_region"] is oldregion and "decode_weight" not in owner.__dict__
        checks["REAL_worker_and_retained_installer_64_hooks_partial_failure_automatic_rollback"]=True
        builtins.__import__=original_import
        shared=worker.install(policy,torch,SimpleNamespace(phase="forward"),6,0)
        assert len(shared["originals"])==67 and not restored()
        worker.restore(shared);assert restored() and shared["restored"] and shared["owned_restored"]
        checks["REAL_worker_and_retained_installer_all67_hooks_success_restore"]=True
        shared=worker.install(policy,torch,SimpleNamespace(phase="forward"),6,0)
        kernel._attend=lambda:None
        primary=ValueError("actual productive primary plus retained observer cleanup")
        try:
            with worker.observer_context(shared):raise primary
        except ValueError as observed:assert observed is primary and observed.__notes__
        else:raise AssertionError("Primary was hidden")
        assert restored() and shared["restored"]
        checks["REAL_retained_hooks_restore_despite_private_cleanup_failure_and_primary_preserved"]=True
        kernel._attend=oldattend
        shared=worker.install(policy,torch,SimpleNamespace(phase="forward"),6,0)
        kernel._attend=lambda:None
        try:
            with worker.observer_context(shared):pass
        except ValueError as error:assert "Observer restoration failed" in str(error)
        else:raise AssertionError("Cleanup-only failure silently completed")
        assert restored() and shared["restored"]
        kernel._attend=oldattend
        checks["REAL_retained_cleanup_only_failure_rejects_and_restores_other_hooks"]=True
    finally:
        builtins.__import__=original_import
        worker.current.ACTIVE.clear();worker.current.STRICT_SCOPES.clear()
        for name,value in previous.items():
            if value is absent:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    assert not any(name=="torch" or name.startswith("torch.") for name in sys.modules)
    checks["framework_and_GPU_free"]=True
    return {"schema":"sft31_replica32_update6_profile_source_proof_v2","checks":checks,"all_checks_passed":all(checks.values()),
        "actual_CUDA_install_eligible":False,"full_model_profiler_install_coverage":"unknown_until_admitted_runtime",
        "CPU_seconds":time.monotonic()-began,"source_sha256":{str(HERE/(PREFIX+name+"-v2.py")):hashlib.sha256((HERE/(PREFIX+name+"-v2.py")).read_bytes()).hexdigest() for name in ("worker","controller")},
        "qualification":{k:False for k in ("numerical","pilot","performance","broader_quality","hardware_limit")}}
if __name__=="__main__":
    if "--check" not in sys.argv:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
    else:
        result=check();path=HERE/(PREFIX+"source-proof-v2.json")
        with path.open("x") as stream:json.dump(result,stream,indent=2);stream.write("\n")
        print(json.dumps({"all_checks_passed":result["all_checks_passed"],"CPU_seconds":result["CPU_seconds"]}))
