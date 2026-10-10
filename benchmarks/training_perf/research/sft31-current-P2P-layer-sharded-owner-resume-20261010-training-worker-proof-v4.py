"""V4 actual prepared-argv startup gate proof; no framework/model/payload/admission."""
import argparse,ast,hashlib,importlib.abc,importlib.util,json,os,sys
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-P2P-layer-sharded-owner-resume-20261010-"
class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split(".")[0] in ("torch","numpy","triton","cupy"):
            raise RuntimeError("No framework in actual startup proof")
def run():
    blocker=NoFramework();sys.meta_path.insert(0,blocker);checks=[];saved_env=dict(os.environ);saved_argv=list(sys.argv)
    def check(value,label):
        if not value:raise AssertionError(label)
        checks.append(label)
    try:
        path=HERE/(PREFIX+"training-entry-v4.py");spec=importlib.util.spec_from_file_location("actual_V4_startup_source",path)
        w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
        old=(HERE/(PREFIX+"training-entry-v3.py")).read_text();new=path.read_text();inverse=new
        seams=[('import inspect\n', 'import inspect\nimport os\n'), ('training-worker-preparation-v3.json', 'training-worker-preparation-v4.json'), ('training-admitted-plan-v3.json', 'training-admitted-plan-v4.json'), ('training-controller-v3.py', 'training-controller-v4.py'), ('    return load(BINDING, "frozen_layer_shard_source_seams").training_source(current)', '    current = load(BINDING, "frozen_layer_shard_source_seams").training_source(current)\n    return routed(current, ((\'    if args.trajectory and args.model == "31b" and (args.activation_storage != "cpu" or not 1 <= args.repeats <= 12):\\n        raise ValueError("31B continuous qualification requires CPU activation storage and at most twelve updates")\', \'    if not (args.trajectory and args.model == "31b" and args.activation_storage == "gpu" and args.repeats == 1):\\n        raise ValueError("Private layer-shard GPU activation fit requires trajectory31b/gpu/repeats1")\\n    _layer_shard_storage_guard(args.activation_storage)\'),))'), ('def layer_shard_storage_guard(value):\n    require(ACTIVE and ACTIVE["scope"] is not None, "Admitted actual activation storage scope")\n    ACTIVE["scope"].storage_guard(value)', 'def layer_shard_storage_guard(value):\n    require(ACTIVE and ACTIVE["scope"] is not None and ACTIVE["mode"] == "candidate"\n            and ACTIVE["rank"] in range(6), "Admitted actual all-six candidate activation storage scope")\n    plan = ACTIVE["plan"]\n    require(plan["default_off"] is False and plan["dispatch_allowed"] is True\n            and plan["root_source_admission"]["source_review_passed"] is True\n            and plan["root_source_admission"]["all_qualification_held"] is True\n            and plan["phase"] == "training" and plan["endpoint_updates"] == {"candidate": 1},\n            "Exact reviewed source-only fit admission before any framework/model initialization")\n    binding = plan["layer_sharded_binding"]\n    require(value == binding["activation_storage"] == "gpu" and binding["root_admitted"] is True\n            and binding["source_review_passed"] is True and binding["rank_group"] == list(range(6))\n            and binding["new_group_timeout_seconds"] == 120\n            and os.environ.get("WORLD_SIZE") == "6" and os.environ.get("LOCAL_RANK") == str(ACTIVE["rank"])\n            and os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") == plan["GPU_UUIDs"],\n            "GPU activation allowed only for the actual reviewed physical0-5 one-update UUID/rank cohort")\n    ACTIVE["scope"].storage_guard(value)')]
        for a,b in reversed(seams):
            check(inverse.count(b)==1,"Unique immutable V4 seam: "+a[:64]);inverse=inverse.replace(b,a,1)
        check(inverse==old,"Complete V4 entry inverse to frozen V3; policy/body/caps otherwise exact")
        ctrlpath=HERE/(PREFIX+"training-controller-v4.py");ctrl=ctrlpath.read_text()
        check(ctrl.count("training-entry-v4.py")==2 and ctrl.replace("training-entry-v4.py","training-entry-v3.py")==
              (HERE/(PREFIX+"training-controller-v3.py")).read_text(),"Exact controller inverse; two entry namespaces only")
        prep=json.loads((HERE/(PREFIX+"training-worker-preparation-v3.json")).read_text())
        snapshot=Path(prep["selected_worker_snapshot"]).read_text();rendered=w.training_source(snapshot,"candidate")
        guard_before='    if args.trajectory and args.model == "31b" and (args.activation_storage != "cpu" or not 1 <= args.repeats <= 12):\n        raise ValueError("31B continuous qualification requires CPU activation storage and at most twelve updates")';guard_after='    if not (args.trajectory and args.model == "31b" and args.activation_storage == "gpu" and args.repeats == 1):\n        raise ValueError("Private layer-shard GPU activation fit requires trajectory31b/gpu/repeats1")\n    _layer_shard_storage_guard(args.activation_storage)'
        check(rendered.count(guard_after)==1 and hashlib.sha256(rendered.replace(guard_after,guard_before,1).encode()).hexdigest()==
              "ec78cf623fee6d799fe71584107e4231daf797dff5b0d845e3a258a60a7d1feb",
              "Entire selected source inverse removes only the private startup guard; ec78 tensor body unchanged")
        def startup_parts(source):
            fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="main")
            parsed=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="args" for t in n.targets))
            end=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="started_utc" for t in n.targets))
            parser=ast.fix_missing_locations(ast.Module(body=fn.body[:parsed+1],type_ignores=[]))
            guards=ast.fix_missing_locations(ast.Module(body=fn.body[parsed+2:end],type_ignores=[]))
            check(all(not isinstance(n,(ast.Import,ast.ImportFrom)) for n in guards.body),"Startup runs before all framework imports")
            return compile(parser,"actual_selected_parser_before_Torch","exec"),compile(guards,"actual_selected_startup_predicates_before_Torch","exec"),len([n for n in guards.body if isinstance(n,ast.If)])
        parser_code,guard_code,guard_count=startup_parts(rendered)
        original_parser,old_guard,_=startup_parts(snapshot)
        argv=[str(prep["root_binding"]["concrete_output"])+"/candidate" if value=="{output}" else value for value in prep["worker_arguments_by_arm"]["candidate"]]
        sys.argv=[str(path),*argv]
        namespace={"argparse":argparse,"Path":Path,"__doc__":"Actual private startup source proof","_layer_shard_storage_guard":w.layer_shard_storage_guard}
        exec(parser_code,namespace);args=namespace["args"]
        check(args.model=="31b" and args.trajectory and args.repeats==1 and args.activation_storage=="gpu",
              "REAL original argparse declarations parse actual held PREP-v3 candidate argv")
        try:exec(old_guard,dict(namespace))
        except ValueError as error:check(str(error)=="31B continuous qualification requires CPU activation storage and at most twelve updates",
                                        "Actual original guard reproduces retained V3 pre-model failure")
        else:raise AssertionError("Old GPU guard failure not reproduced")
        rootplan={**prep,"default_off":False,"dispatch_allowed":True,
                  "root_source_admission":{"source_review_passed":True,"all_qualification_held":True},
                  "layer_sharded_binding":{**prep["layer_sharded_binding"],"root_admitted":True,"source_review_passed":True}}
        seen=[]
        class Scope:
            def storage_guard(self,value):seen.append(value)
        w.ACTIVE.clear();w.ACTIVE.update(scope=Scope(),mode="candidate",rank=0,plan=rootplan)
        os.environ.update(WORLD_SIZE="6",LOCAL_RANK="0",CUDA_VISIBLE_DEVICES=",".join(prep["GPU_UUIDs"]))
        exec(guard_code,dict(namespace));check(seen==["gpu"],"Actual V4 all startup predicates pass exact prepared args/reviewed metadata context")
        for updates,label in [({"repeats":2},"repeat2"),({"activation_storage":"cpu"},"CPUstorage"),({"trajectory":False},"nontrajectory"),
                              ({"softmax":"fused"},"invalid31Bsoftmax"),({"checkpoint_cache":"mlp_small"},"E2Bonlycache"),
                              ({"quality_inputs":Path("unused"),"quality_inputs_sha256":None},"unpairedqualitypin")]:
            bad=SimpleNamespace(**{**vars(args),**updates});scope={**namespace,"args":bad}
            try:exec(guard_code,scope)
            except ValueError:check(True,"Actual startup rejects "+label+" before framework/model")
            else:raise AssertionError("Invalid startup unexpectedly accepted: "+label)
        for mutate,label in [(lambda:rootplan.update(default_off=True),"defaultoff"),
                             (lambda:rootplan["root_source_admission"].update(source_review_passed=False),"unreviewed"),
                             (lambda:os.environ.update(LOCAL_RANK="6"),"outsidephysicalrank")]:
            mutate()
            try:exec(guard_code,dict(namespace))
            except ValueError:check(True,"Actual context guard rejects "+label+" before framework/model")
            else:raise AssertionError("Invalid context unexpectedly accepted: "+label)
            rootplan["default_off"]=False;rootplan["root_source_admission"]["source_review_passed"]=True;os.environ["LOCAL_RANK"]="0"
        prior=json.loads((HERE/(PREFIX+"training-worker-proof-v3.json")).read_text())
        check(prior["passed"] and prior["actual_PREP_v2_protected_comparisons_passed"],"V3 policy/pristine actual protected guards reused without rerun")
        # Actual unchanged admission resource predicate, with its pinned earned F AP.
        earned=json.loads(w.base.AP.read_text())
        admission=next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=="admission")
        capnode=next(n for n in admission.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                    and len(n.value.args)>1 and isinstance(n.value.args[1],ast.Constant)
                    and n.value.args[1].value=="Only declared CPU allocation and raw storage cap differ")
        capcode=compile(ast.fix_missing_locations(ast.Module(body=[capnode],type_ignores=[])),str(path)+":actual_unchanged_admission_resource_predicate","exec")
        exec(capcode,{"plan":prep,"earned":earned,"require":w.require})
        badcap={**prep,"budget":{**prep["budget"],"worker_seconds":241}}
        try:exec(capcode,{"plan":badcap,"earned":earned,"require":w.require})
        except ValueError:check(True,"Actual unchanged admission predicate rejects out-of-budget worker cap before startup")
        else:raise AssertionError("Resource predicate unexpectedly relaxed")
        control=w.load(ctrlpath,"actual_V4_controller_source");body=control.controller_source()
        check(PREFIX+"training-entry-v4.py" in body and control.AP==w.AP and control.PREP==w.PREP,
              "Actual V4 controller/worker namespaces and unchanged resource/body routing")
        check(not any(x in sys.modules for x in ("torch","numpy","triton","cupy")),"Actual parser/startup proof imports no framework")
        return {"passed":True,"check_count":len(checks),"checks":checks,"entry_inverse_seams":seams,
                "startup_guard_before":guard_before,"startup_guard_after":guard_after,"startup_predicate_count":guard_count,
                "actual_prepared_argv_startup_passed":True,"actual_original_failure_reproduced":True,
                "rendered_training_source_sha256":hashlib.sha256(rendered.encode()).hexdigest(),
                "startup_inverse_to_ec78_verified":True,"protected_G_tensor_source_sha256":"47fb8c1ec41c66691a1317609e21e18ca8e2886e66365f09653ebfa60bc51569",
                "new_own_AP_admission_executed":False,"root_metadata_context_is_tiny_fake_for_pure_guard_only":True,
                "framework_imports":0,"tensor_payload_bytes_read":0,"GPU_calls":0,"actual_CUDA_eligible":False}
    finally:
        w.ACTIVE.clear() if "w" in locals() else None
        os.environ.clear();os.environ.update(saved_env);sys.argv=saved_argv;sys.meta_path.remove(blocker)
if __name__=="__main__":print(json.dumps(run(),indent=2))
