"""V3 exact declaration successor; real source-only historical admission plus protected guards."""
import ast, hashlib, importlib.abc, importlib.util, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-P2P-layer-sharded-owner-resume-20261010-"
class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split(".")[0] in ("torch","numpy","triton","cupy"):
            raise RuntimeError("No framework in source/protected-plan proof")
def run():
    guard=NoFramework();sys.meta_path.insert(0,guard);checks=[]
    def check(v,label):
        if not v:raise AssertionError(label)
        checks.append(label)
    try:
        path=HERE/(PREFIX+"training-entry-v3.py")
        spec=importlib.util.spec_from_file_location("actual_layer_shard_V3_source_proof",path)
        worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
        old=(HERE/(PREFIX+"training-entry-v2.py")).read_text();new=path.read_text()
        plan=json.loads((HERE/(PREFIX+"training-worker-preparation-v2.json")).read_text())
        quality=plan["qualification_policy"]["quality"]
        seams=[('training-worker-preparation-v2.json', 'training-worker-preparation-v3.json'), ('training-admitted-plan-v2.json', 'training-admitted-plan-v3.json'), ('training-controller-v2.py', 'training-controller-v3.py'), ('"resource_proposal", "status", "source_check", "source_preparation_verification", "scope",', '"resource_proposal", "status", "source_check", "source_preparation_verification", "scope", "qualification_policy",'), ('    require(plan["budget"] == {**earned["budget"], "CPU_threads": 24, "worker_threads": 4}', '    require(plan["qualification_policy"] == {**earned["qualification_policy"], "quality": \'New combined architecture. Actual finite/state/reducedgradient diagnostics required; actual one-update success does not qualify numericalaccuracy, pilot, fullsix, time-to-quality or sustainedhardware.\'},\n            "Only exact truthful combined-architecture quality declaration differs; all qualification gates unchanged")\n    require(plan["budget"] == {**earned["budget"], "CPU_threads": 24, "worker_threads": 4}')]
        inverse=new
        for before,after in reversed(seams):
            check(inverse.count(after)==1,"Unique V3 source seam: "+before[:75])
            inverse=inverse.replace(after,before,1)
        check(inverse==old,"Complete entry inverse; inherited guards/tensor body unchanged")
        ctrlpath=HERE/(PREFIX+"training-controller-v3.py");ctrl=ctrlpath.read_text()
        check(ctrl.count("training-entry-v3.py")==2 and ctrl.replace("training-entry-v3.py","training-entry-v2.py")==
              (HERE/(PREFIX+"training-controller-v2.py")).read_text(),"Complete controller inverse; only two entry namespace occurrences")
        pristine=worker.load(worker.INHERITED,"actual_V3_pristine_F_admission_proof")
        earned=pristine.admission(pristine.AP)
        check(pristine.STRICT_HELPER!=worker.base.STRICT_HELPER and worker.base.STRICT_HELPER==worker.INSTALLER,
              "REAL pristine F.admission(F.AP) passed; new bcd9 namespace remains distinct")
        function=next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=="admission")
        start=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="altered" for t in n.targets))
        end=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                 and len(n.value.args)>1 and isinstance(n.value.args[1],ast.Constant)
                 and n.value.args[1].value=="Only activation storage argument changes; checkpoint replay remains original")
        actual=ast.fix_missing_locations(ast.Module(body=function.body[start:end+1],type_ignores=[]))
        code=compile(actual,str(path)+":exact_actual_protected_declaration_guards","exec")
        mutable={"default_off","dispatch_allowed","source_sha256","hold_reason","layer_sharded_binding"}
        def protected(value):
            scope={"plan":value,"earned":earned,"mutable":mutable,"require":worker.require}
            exec(code,scope);return scope["altered"]
        altered=protected(plan)
        check(True,"Actual PREP-v2 versus REAL earned-F full protected keys/budget/rawcap/argv/qualification predicates pass")
        wrong={**plan,"qualification_policy":{**plan["qualification_policy"],"automatic_quality_reuse":True}}
        try:protected(wrong)
        except ValueError:check(True,"Actual declaration guard rejects changing another qualification predicate")
        else:raise AssertionError("Qualification predicate unexpectedly relaxed")
        wrong={**plan,"worker_arguments_by_arm":earned["worker_arguments_by_arm"]}
        try:protected(wrong)
        except ValueError:check(True,"Actual protected argument guard rejects old CPU-activation route")
        else:raise AssertionError("GPU storage guard unexpectedly relaxed")
        oldproof=json.loads((HERE/(PREFIX+"training-worker-proof-v2.json")).read_text())
        check(oldproof["passed"] and oldproof["check_count"]==14,"Exact prior14 namespace/inverse checks reused, not rerun")
        snapshot=Path(earned["selected_worker_snapshot"]).read_text();rendered=worker.training_source(snapshot,"candidate")
        check(hashlib.sha256(rendered.encode()).hexdigest()=="ec78cf623fee6d799fe71584107e4231daf797dff5b0d845e3a258a60a7d1feb",
              "Actual rendered source remains exact ec78; same objective/reset/Adam/activation/checkpoint")
        controller=worker.load(ctrlpath,"actual_layer_shard_V3_controller_proof");actualcontroller=controller.controller_source()
        check(PREFIX+"training-entry-v3.py" in actualcontroller and "job['cpu_threads']==24 and job['worker_threads']==4" in actualcontroller,
              "Actual controller uses V3 entry with original CPU24/math4 caps")
        check(worker.PREP.name==PREFIX+"training-worker-preparation-v3.json" and worker.AP.name==PREFIX+"training-admitted-plan-v3.json"
              and controller.AP==worker.AP and controller.PREP==worker.PREP,"Actual worker/controller V3 namespaces join")
        check(not any(x in sys.modules for x in ("torch","numpy","triton","cupy")),"No framework or GPU imports")
        return {"passed":True,"check_count":len(checks),"checks":checks,"entry_inverse_seams":seams,
            "real_pristine_historical_F_admission_passed":True,"actual_PREP_v2_protected_comparisons_passed":True,
            "actual_protected_guard_source_sha256":hashlib.sha256(ast.unparse(actual).encode()).hexdigest(),
            "earned_F_source_count":len(earned["source_sha256"]),"earned_F_fresh_source_bytes":sum(Path(x).stat().st_size for x in earned["source_sha256"]),
            "protected_keys_compared":sorted(k for k in earned if k not in altered),
            "qualification_policy_only_changed_key":"quality","qualification_policy_quality":quality,
            "rendered_training_source_sha256":hashlib.sha256(rendered.encode()).hexdigest(),
            "rendered_controller_sha256":hashlib.sha256(actualcontroller.encode()).hexdigest(),
            "reused_V2_checks":14,"reused_V1_checks":25,"new_AP_admission_executed":False,"actual_CUDA_eligible":False,
            "framework_imports":0,"tensor_payload_bytes_read":0,"GPU_calls":0}
    finally:sys.meta_path.remove(guard)
if __name__=="__main__":print(json.dumps(run(),indent=2))
