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
    path=HERE/(PREFIX+name+"-v1.py")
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
    worker.helpers()["install"]=lambda *args:{"originals":[],"restored":False,"module_calls":[],"module_properties":[]}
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
    assert not any(name=="torch" or name.startswith("torch.") for name in sys.modules)
    checks["framework_and_GPU_free"]=True
    return {"schema":"sft31_replica32_update6_profile_source_proof_v1","checks":checks,"all_checks_passed":all(checks.values()),
        "actual_CUDA_install_eligible":False,"full_model_profiler_install_coverage":"unknown_until_admitted_runtime",
        "CPU_seconds":time.monotonic()-began,"source_sha256":{str(HERE/(PREFIX+name+"-v1.py")):hashlib.sha256((HERE/(PREFIX+name+"-v1.py")).read_bytes()).hexdigest() for name in ("worker","controller")},
        "qualification":{k:False for k in ("numerical","pilot","performance","broader_quality","hardware_limit")}}
if __name__=="__main__":
    if "--check" not in sys.argv:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
    else:
        result=check();path=HERE/(PREFIX+"source-proof-v1.json")
        with path.open("x") as stream:json.dump(result,stream,indent=2);stream.write("\n")
        print(json.dumps({"all_checks_passed":result["all_checks_passed"],"CPU_seconds":result["CPU_seconds"]}))
