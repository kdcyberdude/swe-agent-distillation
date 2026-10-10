"""Default-off passive complete update6 profile of the frozen raw replica32 original6."""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import time

import sft31_current_cached6_profile_resume_20261009_v2 as observer

HERE, ROOT = observer.HERE, observer.ROOT
PREFIX = "sft31-current-replica32-backward-profile-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP, AP = (HERE / (PREFIX + name + "-v2.json") for name in ("preparation", "admitted-plan"))
import importlib.util
_spec = importlib.util.spec_from_file_location("frozen_replica_original6_for_profile", HERE / "sft31-current-replica-original6-training-resume-20261010-entry-v2.py")
current = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(current)
require, read, sha, write, routed = current.require, current.read, current.sha, current.write, observer.routed
original, STRICT_HELPER = current.original, current.STRICT_HELPER
_CALLBACKS = "_profile_install=install,_profile_export=export,_profile_restore=restore,_profile_observer_context=observer_context"
_HELPERS = None



def shared_install_source(source):
    # Allocate the full rollback registry in worker.install before either observer's first mutation.
    return routed(source, (("def install(policy, torch, arithmetic, repetition, rank):",
        "def install(policy, torch, arithmetic, repetition, rank, *, shared_registry):"),
        ("    registry = {'originals':[], 'module_calls':[], 'module_properties':[], 'restored':False}",
         "    registry = shared_registry\n    require(all(name in registry for name in ('originals','module_calls','module_properties','restored')), 'Pre-owned complete observer rollback registry')")))

def helpers():
    global _HELPERS
    if _HELPERS is None:
        scope = dict(require=require, hashlib=hashlib, Path=Path, time=time, os=os, json=json,
            contextmanager=contextmanager, prior=original, ADMITTED=AP,
            MLP_NAMES=tuple(f"text_model.layers.{i}.mlp" for i in range(60)),
            ANNOTATION_SELECTOR="Current replica32 attention and frozen BF16 VJP; original module/native/FSDP scopes; no tensor values")
        sources = observer.observation_sources()
        sources["install"] = shared_install_source(sources["install"])
        for name, source in sources.items():
            exec(compile(source, str(ENTRY) + ":retained_" + name, "exec"), scope)
        _HELPERS = {name: scope[name] for name in sources}
        scope["fork_source"] = lambda source: training_source(source, "candidate")
    return _HELPERS


def training_source(source, mode):
    require(mode == "candidate", "One original replica candidate")
    raw = current.training_source(source, mode)
    changed = helpers()["fork_source"](raw)
    require(helpers()["inverse_source"](changed) == raw, "Whole original current training body observation inverse")
    before = "record_shapes=args.profile_shapes)"
    return routed(changed, ((before, "record_shapes=False,profile_memory=False,with_flops=False,with_stack=False)"),))


def route_main_source(source):
    changed = current.route_main_source(source)
    return routed(changed, (("and '--profile' not in argv and '--capture-attention' not in argv",
        "and argv.count('--profile')==1 and argv.count('--profile-repetition')==1 and argv[argv.index('--profile-repetition')+1]=='6' and '--profile-rank' not in argv and '--profile-shapes' not in argv and '--capture-attention' not in argv"),
        ("    namespace['_strict_training_step']=_strict_training_step",
         "    namespace['_strict_training_step']=_strict_training_step\n    namespace.update(_profile_install=_profile_install,_profile_export=_profile_export,_profile_restore=_profile_restore,_profile_observer_context=_profile_observer_context)")))


def raw_outer_source(source):
    changed = current.raw_outer_source(source)
    before = "    globals_['_strict_training_step']=_strict_training_step"
    after = before + "\n    globals_.update(" + _CALLBACKS + ")"
    return routed(changed, ((before, after),))


def owned_wrap(registry, owner, name, replacement, descriptor=False):
    old = owner.__dict__[name] if descriptor else getattr(owner, name)
    installed = staticmethod(replacement) if descriptor else replacement
    registry["owned_originals"].append((owner, name, old, installed, descriptor, name in owner.__dict__))
    setattr(owner, name, installed)


def restore_owned(registry):
    if registry is None or registry.get("owned_restored"):
        return
    errors = []
    for owner, name, old, installed, descriptor, had_own_attribute in reversed(registry["owned_originals"]):
        try:
            live = owner.__dict__[name] if descriptor else getattr(owner, name)
            require(live is installed, "Exclusive observer hook ownership " + name)
            if had_own_attribute:
                setattr(owner, name, old)
            else:
                delattr(owner, name)
            require((owner.__dict__[name] if descriptor else getattr(owner, name)) == old
                    and (name in owner.__dict__) == had_own_attribute,
                    "Exact observer restoration " + name)
        except BaseException as error:
            errors.append(repr(error))
    registry["owned_restored"] = not errors
    require(not errors, "Private observer cleanup: " + repr(errors))


def install(policy, torch, arithmetic, repetition, rank):
    # Existing scalar observer does not change graphs, math, saved tensors, streams or scheduling.
    registry = {"owned_originals": [], "owned_restored": False, "originals": [],
                "module_calls": [], "module_properties": [], "restored": False}
    try:
        require(repetition == 6 and len(current.STRICT_SCOPES) == 1 and current.ACTIVE["training_ready"],
                "Profile only final productive update after existing raw/replica installation")
        strict = current.STRICT_SCOPES[0].strict
        require(strict.cls.backward is strict.installed, "Owned private replica backward identity")
        installed = strict.installed
        def complete(ctx, grad_output):
            with torch.profiler.record_function(f"SFT31/replica_attention_complete_backward/rank{rank}/update6"):
                return installed(ctx, grad_output)
        owned_wrap(registry, strict.cls, "backward", complete, True)
        # The once_differentiable wrapper owns the actual private candidate globals.
        candidate = inspect.getclosurevars(installed).nonlocals["candidate"]
        namespace = inspect.unwrap(candidate).__globals__
        kernel, region = namespace["kernel"], namespace["_strict_attention_backward_region"]
        attend = kernel._attend
        def observed_attend(*args, **kwargs):
            with torch.profiler.record_function(f"SFT31/replica_QK_softmax_PV_recompute/rank{rank}/update6"):
                return attend(*args, **kwargs)
        owned_wrap(registry, kernel, "_attend", observed_attend)
        @contextmanager
        def observed_region():
            with region():
                with torch.profiler.record_function(f"SFT31/replica_nested_attention_grad/rank{rank}/update6"):
                    yield
        # Dict globals require the same exclusive identity/restoration contract.
        registry["region_globals"] = (namespace, region, observed_region)
        namespace["_strict_attention_backward_region"] = observed_region
        owner = current.ACTIVE["scope"].owner
        decode = owner.decode_weight
        def observed_decode(*args, **kwargs):
            with torch.profiler.record_function(f"SFT31/frozen_BF16_reconstruction/rank{rank}/update6"):
                return decode(*args, **kwargs)
        owned_wrap(registry, owner, "decode_weight", observed_decode)
        entries = current.ACTIVE["scope"].binding.entries
        classes = {inspect.getclosurevars(module.forward.__func__).nonlocals["function"] for module, _, _, _ in entries}
        require(len(entries) == 410 and len(classes) == 1, "Actual410 shared frozen input-VJP class")
        cls = next(iter(classes)); backward = cls.backward
        def frozen_backward(ctx, grad_output):
            label = f"SFT31/frozen_BF16_input_VJP/rank{rank}/update6/{ctx.spec['stem']}"
            with torch.profiler.record_function(label):
                return backward(ctx, grad_output)
        owned_wrap(registry, cls, "backward", frozen_backward, True)
        retained = helpers()["install"](policy, torch, arithmetic, repetition, rank, shared_registry=registry)
        require(retained is registry, "Private and retained observers share one pre-owned rollback registry")
        retained["clock_anchors"] = {"before_profile": observer.clock_anchor()}
        retained["private_backward_scope"] = "Actual installed replica32; imported native v8 unchanged"
        return retained
    except BaseException as primary:
        try:
            restore(registry)
        except BaseException as secondary:
            primary.add_note("Profile installation rollback secondary: " + repr(secondary))
        raise


def restore(registry):
    if registry is None:
        return
    errors = []
    if "region_globals" in registry and not registry.get("region_restored"):
        namespace, old, installed = registry["region_globals"]
        try:
            require(namespace["_strict_attention_backward_region"] is installed, "Private region hook ownership")
            namespace["_strict_attention_backward_region"] = old
            registry["region_restored"] = True
        except BaseException as error:
            errors.append(repr(error))
    for callback in (restore_owned, helpers()["restore"]):
        try:
            if callback is restore_owned or "originals" in registry:
                callback(registry)
        except BaseException as error:
            errors.append(repr(error))
    require(not errors, "Observer restoration failed: " + repr(errors))


@contextmanager
def observer_context(registry):
    primary = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        if registry is not None:
            registry["clock_anchors"]["after_profile"] = observer.clock_anchor()
        try:
            restore(registry)
        except BaseException as secondary:
            if primary is None:
                raise
            primary.add_note("Profile restore secondary: " + repr(secondary))


def export(prof, registry, output, rank):
    # Corrected retained exporter writes one raw trace and one scalar companion; no decoded-event table.
    helpers()["export"](prof, registry, output, rank)


def admission(path):
    scope = {**vars(current), **globals()}
    exec(compile(inspect.getsource(current.admission), str(ENTRY) + ":unchanged_current_admission", "exec"), scope)
    plan = scope["admission"](path)
    require(plan["worker_arguments_by_arm"]["candidate"] == read(plan["profile"]["original_preparation"]["path"])["worker_arguments_by_arm"]["candidate"] + ["--profile", "--profile-repetition", "6"],
            "Only final-update profiler argv; fixed six updates and original quality scope")
    closed = current.pinned_record(plan["profile"]["actual_closed_original6"], "Actual original6 runtime closure")
    require(closed["closure_passed"] and all(closed["gates"].values()), "Actual allsix complete original6 runtime gate")
    require(plan["profile"]["timings"] == "diagnostic_only" and plan["profile"]["record_shapes"] is False,
            "Diagnostic observer scope only")
    return plan


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(original), **globals()}
    exec(compile(inspect.getsource(original.queued_leases), str(ENTRY) + ":unchanged_actual_ancestor_leases", "exec"), scope)
    return scope["queued_leases"](output, plan, plan_path, mode)


def run(mode, output):
    scope = {**vars(current), **globals()}
    exec(compile(inspect.getsource(current.run), str(ENTRY) + ":unchanged_current_outer_entry", "exec"), scope)
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 2**20, 512 * 2**20))
    scope["run"](mode, output)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path); parser.add_argument("--mode", choices=("candidate",)); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode == "candidate" and args.output, "Exact held diagnostic rank route")
    run(args.mode, args.output)


if __name__ == "__main__":
    main()
