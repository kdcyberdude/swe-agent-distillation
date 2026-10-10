"""Default-off rank2-only complete productive Adam1 profile; passive scopes only."""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import time
from types import FunctionType
import sft31_current_cached6_profile_resume_20261009_v2 as observer

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "profile-preparation-v1.json"), HERE / (PREFIX + "profile-admitted-plan-v1.json")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


current = load(HERE / (PREFIX + "worker-original6-v1.py"), "frozen_centered_original6_runtime")
ROOT, original = current.ROOT, current.original
require, read, sha, write = current.require, current.read, current.sha, current.write
BINDING, INSTALLER = current.BINDING2, current.INSTALLER
raw_route_init, raw_frozen_weight_flag = current.raw_route_init, current.raw_frozen_weight_flag
raw_enable_host_input_cache, raw_init_memory_finish = current.raw_enable_host_input_cache, current.raw_init_memory_finish
raw_training_ready, raw_route_context = current.raw_training_ready, current.raw_route_context
strict_training_step = current.strict_training_step
layer_shard_phase, layer_shard_storage_guard = current.layer_shard_phase, current.layer_shard_storage_guard
PROFILE_ARGS = ["--profile", "--profile-repetition", "1", "--profile-rank", "2"]
_HELPERS = None
VALIDATION_SEAMS = (
    ('            gradients.update(g.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())',
     '            with torch.profiler.record_function("SFT31/diagnostic_gradient_hash_CPU_readback") if profiled else nullcontext():\n                gradients.update(g.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())'),
    ('                saved_gradients[f"parameter_{index}"] = g.detach().cpu().contiguous()',
     '                with torch.profiler.record_function("SFT31/diagnostic_saved_gradient_CPU_copy") if profiled else nullcontext():\n                    saved_gradients[f"parameter_{index}"] = g.detach().cpu().contiguous()'),
    ('        norm = float(norm_squared.sqrt())',
     '        with torch.profiler.record_function("SFT31/clip_norm_scalar_readback") if profiled else nullcontext():\n            norm = float(norm_squared.sqrt())'))



def retained_restore(registry):
    if registry is None or registry["restored"]: return
    errors=[]
    installed={(id(owner),name):value for owner,name,value in registry["retained_installed"]}
    for owner,name,original in reversed(registry["originals"]):
        try:
            require(getattr(owner,name) is installed[(id(owner),name)],"Retained hook ownership "+name)
            setattr(owner,name,original)
        except BaseException as error:errors.append(repr(error))
    registry["restored"]=not errors
    require(not errors,"Retained observer restoration failed: "+repr(errors))


def helpers():
    global _HELPERS
    if _HELPERS is None:
        sources = observer.observation_sources()
        before = "    registry = {'originals':[], 'module_calls':[], 'module_properties':[], 'restored':False}"
        sources["install"] = observer.routed(sources["install"], (
            ("def install(policy, torch, arithmetic, repetition, rank):", "def install(policy, torch, arithmetic, repetition, rank, *, shared_registry):"),
            ("repetition == 6 and rank in range(6)", "repetition == 1 and rank == 2"),
            ("/update6/", "/update1/"), ("'repetition':6,", "'repetition':1,"),
            (before, "    registry = shared_registry")))
        sources["install"] = observer.routed(sources["install"], (
            ("        registry['originals'].append((owner,name,original)); setattr(owner,name,observed)",
             "        registry['originals'].append((owner,name,original)); registry['retained_installed'].append((owner,name,observed)); setattr(owner,name,observed)"),
            ("            tensors = [v for v in (*args,*kwargs.values()) if isinstance(v,torch.Tensor)]",
             "            tensors = []  # No shape/stride capture or retained tensor references.")))
        sources["restore"] = inspect.getsource(retained_restore).replace("def retained_restore(","def restore(",1)
        sources["export"] = observer.routed(sources["export"], (("'clock_anchors':registry['clock_anchors'],", "'clock_anchors':registry['clock_anchors'],'deterministic_fill_uninitialized_scope':registry['fill_policy'],"),))
        sources["export"] = observer.routed(sources["export"], (
            ("'profile_update':6,", "'profile_update':1,"),
            ("512*2**20", "1024*2**20")))
        scope = dict(require=require, hashlib=hashlib, Path=Path, time=time, os=os, json=json,
                     contextmanager=contextmanager, prior=original, ADMITTED=AP,
                     MLP_NAMES=tuple(f"text_model.layers.{i}.mlp" for i in range(60)),
                     ANNOTATION_SELECTOR="Actual rank2 complete productive update1 within original6 centered learner; manual FW/VJP, frozen owner, layer/native/FSDP; no tensor values/shapes/strides")
        for name, source in sources.items(): exec(compile(source, str(ENTRY) + ":retained_" + name, "exec"), scope)
        _HELPERS = {name: scope[name] for name in sources}
        scope["fork_source"] = lambda source: training_source(source, "candidate")
    return _HELPERS


def validation_source(source):
    changed = source
    for before, after in VALIDATION_SEAMS:
        require(changed.count(before) == 1, "Exact passive validation/readback label")
        changed = changed.replace(before, after, 1)
    return changed


def validation_inverse(source):
    for before, after in reversed(VALIDATION_SEAMS):
        require(source.count(after) == 1, "Exact passive validation/readback inverse")
        source = source.replace(after, before, 1)
    return source


def training_source(source, mode):
    require(mode == "candidate", "One original6 centered profiled candidate")
    raw = current.training_source(source, mode)
    labelled = validation_source(raw)
    changed = helpers()["fork_source"](labelled)
    require(validation_inverse(helpers()["inverse_source"](changed)) == raw,
            "Entire exact admitted MLP main inverse; only observer scopes/reindent/export placement")
    before = "record_shapes=args.profile_shapes)"
    return current.routed(changed, ((before, "record_shapes=False,profile_memory=False,with_flops=False,with_stack=False)"),))


def route_main_source(source):
    body = current.route_main_source(source)
    before = "and '--profile' not in argv and '--capture-attention' not in argv"
    after = "and argv.count('--profile')==1 and argv.count('--profile-repetition')==1 and argv[argv.index('--profile-repetition')+1]=='1' and argv.count('--profile-rank')==1 and argv[argv.index('--profile-rank')+1]=='2' and '--profile-shapes' not in argv and '--capture-attention' not in argv"
    marker = "    namespace['_layer_shard_storage_guard']=_layer_shard_storage_guard"
    return current.routed(body, ((before, after), (marker, marker +
        "\n    namespace.update(_profile_install=_profile_install,_profile_export=_profile_export,_profile_restore=_profile_restore,_profile_observer_context=_profile_observer_context)")))


def raw_outer_source(source):
    marker = "    globals_['_layer_shard_storage_guard']=_layer_shard_storage_guard"
    return current.routed(current.raw_outer_source(source), ((marker, marker +
        "\n    globals_.update(_profile_install=install,_profile_export=export,_profile_restore=restore,_profile_observer_context=observer_context)"),))


def owned_wrap(registry, owner, name, replacement, descriptor=False):
    old = owner.__dict__[name] if descriptor else getattr(owner, name)
    installed = staticmethod(replacement) if descriptor else replacement
    registry["owned_originals"].append((owner, name, old, installed, descriptor, name in owner.__dict__))
    setattr(owner, name, installed)


def install(policy, torch, arithmetic, repetition, rank):
    registry = {"owned_originals": [], "owned_restored": False, "originals": [],
                "module_calls": [], "module_properties": [], "restored": False,
                "retained_installed": [], "manual_call_counts": {"forward":0,"backward":0},
                "fill_policy": {"before_profile":bool(torch._C._get_deterministic_fill_uninitialized_memory()),
                    "first_manual_forward":None,"first_manual_backward":None,"after_restore":None,
                    "scope":"Read-only installed getter; before/after external False5 and first manual deterministic regions",
                    "policy_mutated_by_observer":False},"torch_for_fill_capture":torch}
    active = current.worker.worker.ACTIVE
    strict_scopes = current.raw.STRICT_SCOPES
    try:
        require(rank == 2 and repetition == 1 and active["training_ready"] and len(strict_scopes) == 1,
                "Only actual rank2 productive update1 after original reset and MLP installation")
        manual = strict_scopes[0].strict
        require(manual.step == 1 and manual.active is None and not manual.closed
                and manual.native._ReleasedInputsBackward.backward is manual.native_backward,
                "Actual current manual Owner after warm/reset and step1, native backward unchanged")
        for name, phase in (("forward","forward"),("vjp","backward")):
            original_method = getattr(manual.core,name)
            def observed_manual(*args, _method=original_method, _phase=phase, **kwargs):
                require(manual.step == 1 and manual.active == _phase,
                        "Actual manual region encloses source-correlated core call")
                if registry["fill_policy"]["first_manual_"+_phase] is None:
                    registry["fill_policy"]["first_manual_"+_phase] = bool(torch._C._get_deterministic_fill_uninitialized_memory())
                registry["manual_call_counts"][_phase] += 1
                with torch.profiler.record_function("SFT31/manual_centered/"+_phase+"/rank2/update1"):
                    return _method(*args,**kwargs)
            owned_wrap(registry, manual.core,name,observed_manual)
        registry["manual_owner"] = manual
        owner, protocol = active["scope"].owner, active["scope"].protocol
        decode = owner.decode_weight
        def observed_decode(*args, **kwargs):
            with torch.profiler.record_function("SFT31/frozen_BF16_reconstruction/rank2/update1"):
                return decode(*args, **kwargs)
        owned_wrap(registry, owner, "decode_weight", observed_decode)
        entries = active["scope"].binding.entries
        classes = {inspect.getclosurevars(module.forward.__func__).nonlocals["function"] for module, _, _, _ in entries}
        require(len(entries) == 410 and len(classes) == 1, "Actual410 shared frozen input-VJP class")
        cls = classes.pop(); backward = cls.backward
        def frozen_backward(ctx, gradient):
            with torch.profiler.record_function("SFT31/frozen_BF16_input_VJP/rank2/update1/" + ctx.spec["stem"]):
                return backward(ctx, gradient)
        owned_wrap(registry, cls, "backward", frozen_backward, True)
        for name in ("enter", "drain_FSDP", "sync"):
            original_method = getattr(protocol, name)
            def observed(*args, _method=original_method, _name=name, **kwargs):
                with torch.profiler.record_function("SFT31/layer_protocol/" + _name + "/rank2/update1"):
                    return _method(*args, **kwargs)
            owned_wrap(registry, protocol, name, observed)
        require(helpers()["install"](policy, torch, arithmetic, repetition, rank, shared_registry=registry) is registry,
                "All private and retained hooks share one rollback registry")
        registry["clock_anchors"] = {"before_profile": observer.clock_anchor()}
        return registry
    except BaseException as primary:
        try: restore(registry)
        except BaseException as secondary:
            current.worker.load(BINDING, "profile_secondary_retention").retain_secondaries(primary, [("profile_install_rollback", secondary)])
        raise


def restore(registry):
    if registry is None: return
    errors = []
    if "region_globals" in registry and not registry.get("region_restored"):
        namespace, old, installed = registry["region_globals"]
        try:
            require(namespace["_strict_attention_backward_region"] is installed, "Owned observer region globals")
            namespace["_strict_attention_backward_region"] = old; registry["region_restored"] = True
        except BaseException as error: errors.append(repr(error))
    if not registry["owned_restored"]:
        for owner, name, old, installed, descriptor, had in reversed(registry["owned_originals"]):
            try:
                live = owner.__dict__[name] if descriptor else getattr(owner, name)
                require(live is installed, "Exclusive passive profile hook ownership " + name)
                if had: setattr(owner, name, old)
                else: delattr(owner, name)
            except BaseException as error: errors.append(repr(error))
        registry["owned_restored"] = not errors
    try: helpers()["restore"](registry)
    except BaseException as error: errors.append(repr(error))
    try:
        if registry["fill_policy"]["after_restore"] is None:
            registry["fill_policy"]["after_restore"] = bool(registry["torch_for_fill_capture"]._C._get_deterministic_fill_uninitialized_memory())
    except BaseException as error: errors.append(repr(error))
    require(not errors, "Complete observer restoration failed: " + repr(errors))


@contextmanager
def observer_context(registry):
    primary = None
    try: yield
    except BaseException as error:
        primary = error; raise
    finally:
        if registry is not None: registry["clock_anchors"]["after_profile"] = observer.clock_anchor()
        try: restore(registry)
        except BaseException as secondary:
            if primary is None: raise
            current.worker.load(BINDING, "profile_context_secondary_retention").retain_secondaries(primary, [("profile_restore", secondary)])


def export(prof, registry, output, rank):
    require(rank == 2 and registry["owned_restored"] and registry["restored"], "Actual selected rank and all hooks restored before export")
    require(registry["manual_call_counts"] == {"forward":120,"backward":60}, "Actual profiled update1 manual120FW/60VJP, not missed aliases")
    helpers()["export"](prof, registry, output, rank)


def admission(path):
    require(Path(path).resolve()==AP,"Exact new original6 centered profile AP")
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{"root_source_admission"} and prep["default_off"] is True
            and prep["dispatch_allowed"] is False and plan["default_off"] is False and plan["dispatch_allowed"] is True,
            "Independent root profile admission")
    mutable={"default_off","dispatch_allowed","source_sha256","hold_reason","layer_sharded_binding","inner_mlp_replay","centered_attention"}
    require(all(plan[k]==v for k,v in prep.items() if k not in mutable),"Protected profile preparation/cost/workload")
    for key in ("layer_sharded_binding","inner_mlp_replay","centered_attention"):
        require(plan[key]=={**prep[key],"root_admitted":True,"source_review_passed":True},"Only reviewed inherited installation switches")
    review=plan["root_source_admission"]
    current.base.pinned(review,"Independent source-correlated centered profile review")
    require(review["source_review_passed"] is True and review["all_qualification_held"] is True,
            "Source/profile cannot promote numerical/quality/performance")
    for p in (ENTRY,HERE/(PREFIX+"profile-controller-v1.py"),Path(current.__file__)):
        require(review["reviewed_source_sha256"][str(p)]==sha(p),"Exact independent profile source pins")
    require(plan["source_sha256"]=={**prep["source_sha256"],str(PREP):sha(PREP),review["path"]:review["sha256"]},"AP source map; MF adds AP only")
    for p,digest in plan["source_sha256"].items():require(sha(p)==digest,"Frozen profile dependency "+p)
    earned=current.admission(current.AP)
    changed={"schema","prepared_utc","job_label","decision","hold_reason","source_sha256","root_source_admission",
             "root_binding","held_commands","future_queue_schema","source_check","source_preparation_verification","scope","profile","worker_arguments_by_arm","resource_proposal"}
    require(all(plan[k]==v for k,v in earned.items() if k not in changed),"Original6 centered math/objective/optimizer/hardware/deadlines unchanged")
    require(plan["resource_proposal"]=={**earned["resource_proposal"],"artifact_cap_GiB":2},"Only original artifact allowance becomes2GiB; hardware and time caps unchanged")
    require(plan["worker_arguments_by_arm"]=={"candidate":earned["worker_arguments_by_arm"]["candidate"]+PROFILE_ARGS},"Only exact rank2/update1 profiling arguments")
    require(plan["profile"]["trace_cap_bytes"]==1024*2**20 and plan["profile"]["artifact_cap_bytes"]==2*2**30
            and plan["profile"]["companion_cap_bytes"]==8*2**20 and plan["profile"]["owned_call_cap"]==16384,
            "Declared passive trace/companion/artifact caps")
    runtime=current.base.pinned(review["previous_original6_runtime"],"Actual source-closed unprofiled original6 prerequisite")
    require(review["previous_original6_runtime"]==plan["profile"]["previous_original6_runtime"]
            and runtime["runtime_metadata_closure_passed"] is True and runtime["source_archive_closure"]["passed"] is True
            and runtime["source_archive_closure"]["job_label"]==earned["job_label"]
            and runtime["measured_loop_diagnostic"]["updates"]==6 and all(v is False for v in runtime["qualification"].values()),
            "Current original6 actual runtime/source/6updates; no quality inheritance")
    require(plan["profile"]["independent_original6_finite_required_for_this_diagnostic"] is False,
            "Independent Adam6 finite remains separately held, unchanged arithmetic instrumentation only")
    return plan


_run_namespace = {**vars(current), **globals()}
queued_leases = FunctionType(current.queued_leases.__code__, _run_namespace, "queued_leases")
_run_namespace["queued_leases"] = queued_leases
_rank_run = FunctionType(current.run.__code__, _run_namespace, "run")


def run(mode, output):
    require(mode == "candidate", "One original6 centered profile arm")
    if os.environ.get("LOCAL_RANK") == "2": resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 2 ** 20, 1024 * 2 ** 20))
    _rank_run(mode, output)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path); parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.mode == "candidate" and args.output, "Exact held complete-update profile")
    run(args.mode, args.output)


if __name__ == "__main__": main()
