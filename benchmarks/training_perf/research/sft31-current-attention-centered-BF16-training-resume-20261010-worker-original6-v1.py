"""Default-off same centered arithmetic, original six batches and continuous Adam1..6."""
import argparse
import ast
from contextlib import contextmanager
import importlib.util
import inspect
import linecache
from pathlib import Path
from types import FunctionType, SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-attention-centered-BF16-training-resume-20261010-"
ENTRY=Path(__file__).resolve()
PREP,AP=(HERE/(PREFIX+n) for n in ("prepare-original6-v1.json","admitted-original6-v1.json"))
INSTALLER=HERE/(PREFIX+"installer-original6-v1.py")
PRIOR=HERE/(PREFIX+"worker-v1.py")
BINDING1=HERE/"sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py"
BINDING2=BINDING1.with_name(BINDING1.name.replace("-v1.py","-v2.py"))
MLP_INSTALLER=HERE/"sft31-current-sharded-MLP-replay-resume-20261010-installer-v1.py"


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


base=load(PRIOR,"new_private_centered_original6_execution")
ROOT,original=base.ROOT,base.original
require,read,sha,write,routed=base.require,base.read,base.sha,base.write,base.routed
change=load(INSTALLER,"held_original6_source_seams").change


def compile_namespace(source,path,name,namespace=None):
    filename=str(path)+":private_original6"
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    scope={"__file__":str(path),"__name__":name,**(namespace or {})}
    exec(compile(source,filename,"exec"),scope)
    return scope


def compile_functions(source,names,namespace):
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
    require({n.name for n in nodes}==set(names),"Exact private original6 callback definitions")
    filename=str(ENTRY)+":private_callbacks:"+",".join(names)
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),filename,"exec"),namespace)


PHASE_BEFORE='        require((repetition, batch) in ((0, 0), (1, 0)) and phase in ("forward", "backward")\n                and len(self.phases) < 4\n                and (repetition, phase) == ((0, "forward"), (0, "backward"), (1, "forward"), (1, "backward"))[len(self.phases)],\n                "Original warm0/reset/productive Adam1 four phases only")'
PHASE_AFTER='        require(0 <= repetition <= 6 and phase in ("forward", "backward")\n                and batch == (0 if repetition == 0 else repetition - 1)\n                and len(self.phases) < 14\n                and (repetition, phase) == (len(self.phases) // 2, ("forward", "backward")[len(self.phases) % 2]),\n                "Exact original warm0/reset/continuous Adam1..6 fourteen phases")'
BINDING_SEAMS=((PHASE_BEFORE,PHASE_AFTER),
    ('len(self.phases) != 4 or self.layer_calls != 240', 'len(self.phases) != 14 or self.layer_calls != 840'),
    ('self.private_VJP_calls != 1400 or len(self.owner.visits) != 240',
     'self.private_VJP_calls != 4900 or len(self.owner.visits) != 840\n                          or self.owner.gather_calls_returned != 827\n                          or self.owner.gather_calls_started != self.owner.gather_calls_returned'),
    ('"actual_training_updates": 1 if completed else None','"actual_training_updates": 6 if completed else None'))
CONTEXT_SEAMS=(('regions_restored"] == 360','regions_restored"] == 1260'),
    ('BF16_input_mm"] == 64320','BF16_input_mm"] == 225120'),
    ('New manual warm/reset/Adam1:240FW/120VJP/360restores/64320mm','New manual warm/reset/Adam6:840FW/420VJP/1260restores/225120mm'),
    ('"training_updates_expected": 1,','"training_updates_expected": 6,'),
    ('completed_update1_export','completed_original6_export'),
    ('centered-attention-update1-backward-rank','centered-attention-original6-backward-rank'))
BODY_SEAMS=(('args.activation_storage == "gpu" and args.repeats == 1',
             'args.activation_storage == "gpu" and args.repeats == 6'),
    ('Private layer-shard GPU activation fit requires trajectory31b/gpu/repeats1',
     'Private centered original6 requires trajectory31b/gpu/repeats6'),
    ('        if repetition == 1:\n            _strict_training_step(',
     '        if repetition >= 1:\n            _strict_training_step('))


def build_route():
    route=base.worker
    v4,raw=route.worker,route.worker.base
    binding_ns=compile_namespace(change(BINDING1.read_text(),BINDING_SEAMS),BINDING1,"private_original6_layer_protocol")
    correction=load(BINDING2,"frozen_secondary_cleanup_unchanged")
    corrected=correction.corrected_source(inspect.getsource(binding_ns["make_scope_module"]))
    binding_ns["_retain_layer_shard_secondaries"]=correction.retain_secondaries
    compile_functions(corrected,("make_scope_module",),binding_ns)
    binding=NS(**binding_ns)
    mlp=NS(**compile_namespace(change(MLP_INSTALLER.read_text(),
        (('"expected_total_private_VJP_calls": 1400, "expected_outer_layer_entries": 240',
          '"expected_total_private_VJP_calls": 4900, "expected_outer_layer_entries": 840'),)),
        MLP_INSTALLER,"private_original6_MLP_counts"))
    old_load=route.load
    def private_load(path,name):
        if Path(path)==BINDING2:return binding
        if Path(path)==MLP_INSTALLER:return mlp
        return old_load(path,name)
    route.load=v4.load=raw.load=private_load
    raw.STRICT_HELPER=INSTALLER
    context=change(base.CONTEXT_SOURCE,CONTEXT_SEAMS)
    compile_functions(context,("raw_route_context",),vars(raw))
    step=change(inspect.getsource(base.strict_training_step),
        (('repetition == 1 and batch_index == 0 and targets == 417',
          '1 <= repetition <= 6 and batch_index == repetition - 1'),
         ('Original first productive marker after existing adapter reset/digest guard',
          'Original six productive markers after completed warmup/reset')))
    compile_functions(step,("strict_training_step",),vars(raw))
    route.strict_training_step=v4.strict_training_step=raw.strict_training_step
    old_storage=v4.layer_shard_storage_guard
    storage_ns=dict(old_storage.__globals__)
    storage=change(inspect.getsource(old_storage),
        (('{"candidate": 1}','{"candidate": 6}'),
         ('physical0-5 one-update UUID/rank cohort','physical0-5 six-update UUID/rank cohort')))
    compile_functions(storage,("layer_shard_storage_guard",),storage_ns)
    route.layer_shard_storage_guard=v4.layer_shard_storage_guard=storage_ns["layer_shard_storage_guard"]
    return NS(route=route,raw=raw,binding=binding,binding_namespace=binding_ns,mlp=mlp,context_source=context,
              step_source=step,storage_source=storage,storage_namespace=storage_ns,private_load=private_load)


prepared=build_route()
worker,raw=prepared.route,prepared.raw
raw_route_init,raw_route_context=worker.raw_route_init,worker.raw_route_context
raw_frozen_weight_flag,raw_enable_host_input_cache=worker.raw_frozen_weight_flag,worker.raw_enable_host_input_cache
raw_init_memory_finish,raw_training_ready=worker.raw_init_memory_finish,worker.raw_training_ready
strict_training_step=raw.strict_training_step
layer_shard_phase,layer_shard_storage_guard=worker.layer_shard_phase,worker.layer_shard_storage_guard


def training_source(source,mode):
    return change(base.training_source(source,mode),BODY_SEAMS)


def raw_outer_source(source):
    return change(base.raw_outer_source(source),(("'ENDPOINTS':{'candidate':1}","'ENDPOINTS':{'candidate':6}"),))


def route_main_source(source):
    return base.route_main_source(source)


def validate_plan(prep,plan,earned,review):
    require(set(plan)==set(prep)|{"root_source_admission"} and prep["default_off"] is True
        and prep["dispatch_allowed"] is False and plan["default_off"] is False and plan["dispatch_allowed"] is True,
        "Root must admit a concrete new original6 plan")
    mutable={"default_off","dispatch_allowed","source_sha256","hold_reason","layer_sharded_binding","inner_mlp_replay","centered_attention"}
    require(all(plan[k]==v for k,v in prep.items() if k not in mutable),"Protected original6 preparation fields")
    for key in ("layer_sharded_binding","inner_mlp_replay","centered_attention"):
        require(plan[key]=={**prep[key],"root_admitted":True,"source_review_passed":True},"Only exact reviewed installation switches")
    changed=mutable|{"schema","prepared_utc","job_label","decision","root_binding","held_commands","future_queue_schema",
        "source_check","source_preparation_verification","scope","endpoint_updates","worker_arguments_by_arm",
        "active_performance_target","original6_prerequisites","expected_original6_counts","root_source_admission"}
    require(set(prep)-set(earned)=={"original6_prerequisites","expected_original6_counts"}
        and all(plan[k]==v for k,v in earned.items() if k not in changed),"Same earned Adam1 recipe except original six-batch extent")
    argv=list(earned["worker_arguments_by_arm"]["candidate"]);argv[argv.index("--repeats")+1]="6"
    require(plan["worker_arguments_by_arm"]=={"candidate":argv} and plan["endpoint_updates"]=={"candidate":6}
        and plan["budget"]==earned["budget"] and plan["phase"]=="training", "Exact original6 argv and unchanged allocation/caps")
    require(review["source_review_passed"] is True and review["all_qualification_held"] is True
        and review["original6_prerequisites"]==plan["original6_prerequisites"],"Actual original6 source and prerequisite review")


def admission(path):
    require(Path(path).resolve()==AP,"Exact new original6 centered plan")
    prep,plan=read(PREP),read(path);review=plan["root_source_admission"]
    require(sha(review["path"])==review["sha256"],"Pinned independent root review")
    paths=(ENTRY,HERE/(PREFIX+"controller-original6-v1.py"),INSTALLER,HERE/(PREFIX+"candidate-v1.py"))
    require(all(review["reviewed_source_sha256"][str(p)]==sha(p) for p in paths),"New actual worker/controller/installer and same centered core")
    require(plan["source_sha256"]=={**prep["source_sha256"],str(PREP):sha(PREP),review["path"]:review["sha256"]},"Exact original6 source map; MF adds AP only")
    for name,digest in plan["source_sha256"].items():require(sha(name)==digest,"Changed original6 source: "+name)
    pristine=load(PRIOR,"untouched_pristine_centered_Adam1_admission")
    earned=pristine.admission(pristine.AP)
    validate_plan(prep,plan,earned,review)
    prior=plan["original6_prerequisites"]
    require(isinstance(prior["centered_Adam1_finite"],dict),"Fresh actual centered Adam1 finite prerequisite is still held")
    runtime=base.pinned(prior["centered_Adam1_metadata"],"Actual centered Adam1 metadata")
    finite=base.pinned(prior["centered_Adam1_finite"],"Actual centered Adam1 finite payload closure")
    require(runtime["runtime_metadata_closure_passed"] is True and runtime["source_archive_closure"]["passed"] is True
        and runtime["source_archive_closure"]["job_label"]==earned["job_label"],"Actual earned Adam1 runtime/source identity")
    require(finite["tensor_integrity_passed"] is True and finite["job_label"]==earned["job_label"]
        and finite["logical_payload_bytes"]==351104240 and finite["single_full_payload_pass"] is True
        and finite["metadata_closure"]==prior["centered_Adam1_metadata"]
        and finite["actual_productive_updates"]==1 and finite["all1320_Adam_step_scalars_exactly1"] is True
        and finite["all_Adam_second_moments_nonnegative"] is True
        and finite["terminal_matches_ordered_six_local_parameter_shards"] is True,
        "Fresh finite fullterminal/six complete Adam1 states, not an old learner terminal")
    require(all(v is False for v in runtime["qualification"].values())
        and all(v is False for v in finite["qualification"].values()),"No quality or performance inheritance")
    return plan


_run_namespace={**vars(worker),**globals()}
queued_leases=FunctionType(worker.queued_leases.__code__,_run_namespace,"queued_leases")
_run_namespace["queued_leases"]=queued_leases
run=FunctionType(worker.run.__code__,_run_namespace,"run")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");parser.add_argument("--plan",type=Path)
    parser.add_argument("--mode",choices=("candidate",));parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.mode and args.output,"Exact held original6 worker")
    run(args.mode,args.output)


if __name__=="__main__":main()
