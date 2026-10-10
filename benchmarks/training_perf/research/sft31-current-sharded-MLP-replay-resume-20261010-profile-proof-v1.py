"""CPU44 bounded actual source/argv/namespace and passive-hook rollback proof."""
import argparse
import ast
from contextlib import contextmanager, redirect_stdout
import hashlib
import importlib.abc
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import MethodType, SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "numpy", "triton", "cupy"):
            raise RuntimeError("No framework in rank2 profile source proof")


def run():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2 ** 20, 512 * 2 ** 20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("90s profile source proof"))); signal.alarm(90)
    blocker = NoFramework(); sys.meta_path.insert(0, blocker)
    saved_argv, saved_env, checks = list(sys.argv), dict(os.environ), []
    read_bound = {"bytes": 0}
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, Path)): return
        path, mode = Path(os.fsdecode(args[0])), args[1]
        if mode is not None and "r" not in mode: return
        if path.suffix == ".safetensors" or path.name.endswith(".trace.json"): raise RuntimeError("No payload/trace reads")
        if path.is_file():
            read_bound["bytes"] += path.stat().st_size
            if read_bound["bytes"] > 32 * 2 ** 20: raise RuntimeError("32MiB source/metadata read-open bound")
    sys.addaudithook(audit)
    def check(value, label):
        if not value: raise AssertionError(label)
        checks.append(label)
    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path); module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module); return module
    def statement(node):
        return compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "actual_profile_guard", "exec")
    try:
        check(os.sched_getaffinity(0) == {44} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
              and all(os.environ.get(key) == "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")),
              "CPU44/math1/noCUDA exact proof allocation")
        w = load(HERE / (PREFIX + "profile-worker-v1.py"), "actual_profile_source")
        c = load(HERE / (PREFIX + "profile-controller-v1.py"), "actual_profile_controller_source")
        prep = json.loads(w.PREP.read_text()); earned = json.loads(w.current.AP.read_text())
        raw = Path(prep["selected_worker_snapshot"]).read_text(); rendered = w.training_source(raw, "candidate")
        original = w.current.training_source(raw, "candidate")
        settings = "record_shapes=False,profile_memory=False,with_flops=False,with_stack=False)"
        stripped = rendered.replace(settings, "record_shapes=args.profile_shapes)", 1)
        check(w.validation_inverse(w.helpers()["inverse_source"](stripped)) == original,
              "Whole real main inverse to successful MLP body; every numerical and communication statement preserved")
        check(hashlib.sha256(original.encode()).hexdigest() == "7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b",
              "Exact successful unprofiled MLP selected main body")
        check(w._rank_run.__code__ is w.current.run.__code__ and w.queued_leases.__code__ is w.current.queued_leases.__code__
              and w._rank_run.__globals__["AP"] == w.AP and w.queued_leases.__globals__["AP"] == w.AP
              and w._rank_run.__globals__["admission"] is w.admission,
              "Actual immutable rank/lease code objects use new profile AP and admission")
        controller_inverse = c.controller_source()
        for before, after in reversed(c.SEAMS): controller_inverse = controller_inverse.replace(after, before, 1)
        check(controller_inverse == c.prior.controller_source()
              and c.PREP == w.PREP and c.AP == w.AP and c.prior.prior.prior.prior.prior.grouped.original is not None,
              "Actual profile controller whole inverse and execution namespace")
        for module in (w, c):
            sys.argv = [module.__file__]; captured = io.StringIO()
            with redirect_stdout(captured): module.main()
            check(json.loads(captured.getvalue()) == {"default_off": True, "framework_imports": 0, "GPU_calls": 0},
                  "Actual default-off CLI: " + Path(module.__file__).name)
        prior = w.original.load_prior()
        main_route = w.route_main_source(inspect.getsource(prior.main))
        outer_route = w.raw_outer_source(inspect.getsource(w.original.run))
        check("namespace.update(_profile_install=_profile_install" in main_route
              and "globals_.update(_profile_install=install" in outer_route
              and "namespace['_layer_shard_storage_guard']=_layer_shard_storage_guard" in main_route,
              "Actual nested selected-main/outer callback names route profile and existing storage guard")
        route_fn = next(node for node in ast.parse(main_route).body if isinstance(node, ast.FunctionDef) and node.name == "main")
        guard = next(node for node in ast.walk(route_fn) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                     and node.func.id == "require" and any(isinstance(arg, ast.BoolOp)
                         and "argv.count('--profile')" in ast.unparse(arg) for arg in node.args))
        condition = next(arg for arg in guard.args if isinstance(arg, ast.BoolOp) and "argv.count('--profile')" in ast.unparse(arg))
        argv = prep["worker_arguments_by_arm"]["candidate"]
        # Conditions preceding the profile subexpression retain original cold-cache policy.
        terms = [node for node in condition.values if "profile" in ast.unparse(node) or "capture-attention" in ast.unparse(node)]
        actual_profile_condition = ast.fix_missing_locations(ast.Expression(ast.BoolOp(op=ast.And(), values=terms)))
        profile_code = compile(actual_profile_condition, "actual_profile_argv_selected_terms", "eval")
        check(eval(profile_code, {"argv": argv}), "Actual wrapper profile predicates accept only exact prepared rank2/update1 argv")
        for bad, label in ((argv + ["--profile-shapes"], "shapes"), (argv + ["--profile"], "duplicateprofile"),
                           (["3" if index and argv[index-1] == "--profile-rank" else value for index, value in enumerate(argv)], "rank3")):
            check(not eval(profile_code, {"argv": bad}), "Actual wrapper profile predicate rejects " + label)
        fn = next(node for node in ast.parse(rendered).body if isinstance(node, ast.FunctionDef) and node.name == "main")
        parsed = next(index for index, node in enumerate(fn.body) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "args" for target in node.targets))
        end = next(index for index, node in enumerate(fn.body) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "started_utc" for target in node.targets))
        sys.argv = [str(w.ENTRY), *[prep["root_binding"]["concrete_output"] + "/candidate" if value == "{output}" else value for value in argv]]
        namespace = {"argparse": argparse, "Path": Path, "__doc__": "Actual profile startup", "_layer_shard_storage_guard": w.layer_shard_storage_guard}
        exec(compile(ast.fix_missing_locations(ast.Module(body=fn.body[:parsed+1], type_ignores=[])), "actual_profile_parser", "exec"), namespace)
        plan = {**prep, "default_off": False, "dispatch_allowed": True,
                "root_source_admission": {"source_review_passed": True, "all_qualification_held": True},
                "layer_sharded_binding": {**prep["layer_sharded_binding"], "root_admitted": True, "source_review_passed": True},
                "inner_mlp_replay": {**prep["inner_mlp_replay"], "root_admitted": True, "source_review_passed": True}}
        seen = []; w.current.worker.ACTIVE.update(scope=SimpleNamespace(storage_guard=lambda value: seen.append(value)), mode="candidate", rank=2, plan=plan)
        os.environ.update(WORLD_SIZE="6", LOCAL_RANK="2", CUDA_VISIBLE_DEVICES=",".join(prep["GPU_UUIDs"]))
        exec(compile(ast.fix_missing_locations(ast.Module(body=fn.body[parsed+2:end], type_ignores=[])), "actual_profile_startup", "exec"), namespace)
        check(seen == ["gpu"] and namespace["args"].profile and namespace["args"].profile_rank == 2
              and namespace["args"].profile_repetition == 1 and namespace["args"].repeats == 1,
              "Real prepared argv parses and passes every actual selected startup guard")
        main_tree = ast.parse(rendered)
        complete = next(node for node in ast.walk(main_tree) if isinstance(node, ast.With)
                        and any("SFT31/complete_update" in ast.unparse(item) for item in node.items))
        body = ast.unparse(complete)
        check(all(text in body for text in ("loss.backward()", "optimizer.step()", "dist.all_reduce(norm_squared)",
                                           "dist.barrier()", "stop = energy.snapshot()", "diagnostic_gradient_hash_CPU_readback",
                                           "diagnostic_saved_gradient_CPU_copy", "clip_norm_scalar_readback")),
              "Complete productive source scope includes backward/norm/clip/Adam/barrier and separate diagnostic readbacks")
        check("profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)" in rendered
              and "_profile_export" not in body and "record_shapes=False,profile_memory=False,with_flops=False,with_stack=False" in rendered,
              "Only selected productive rank captured; export excluded; expensive optional profiler features disabled")
        admission = next(node for node in ast.parse(Path(w.__file__).read_text()).body if isinstance(node, ast.FunctionDef) and node.name == "admission")
        changed = ast.literal_eval(next(node.value for node in admission.body if isinstance(node, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == "changed" for target in node.targets)))
        protected = next(node for node in admission.body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                         and len(node.value.args) > 1 and isinstance(node.value.args[1], ast.Constant)
                         and node.value.args[1].value == "Actual MLP math/resources/objective/Adam1 unchanged")
        exec(statement(protected), {"plan": plan, "earned": earned, "changed": changed, "require": w.require})
        check(True, "Actual new admission protected comparison passes successful MLP AP inheritance")
        for bad, label in (({**plan, "budget": {**plan["budget"], "worker_seconds": 241}}, "rankdeadline241"),
                           ({**plan, "GPU_UUIDs": list(reversed(plan["GPU_UUIDs"]))}, "rankUUIDs")):
            try: exec(statement(protected), {"plan": bad, "earned": earned, "changed": changed, "require": w.require})
            except ValueError: check(True, "Actual protected predicate rejects " + label)
            else: raise AssertionError("Protected change accepted")
        check(prep["budget"] == earned["budget"] and prep["resource_proposal"] == earned["resource_proposal"]
              and prep["worker_arguments_by_arm"]["candidate"] == earned["worker_arguments_by_arm"]["candidate"] + w.PROFILE_ARGS,
              "Exact prior all0-5 hardware/host/artifact/deadline envelope; profiler flags only")
        # Exercise the actual new private hooks with scalar metadata stand-ins.
        labels = []
        @contextmanager
        def record(label): labels.append(label); yield
        @contextmanager
        def region(): yield
        kernel = SimpleNamespace(_attend=lambda gradient: gradient + 1)
        candidate_namespace = {"kernel": kernel, "_strict_attention_backward_region": region}
        exec("def candidate(ctx, gradient):\n    with _strict_attention_backward_region():\n        return kernel._attend(gradient)\n", candidate_namespace)
        def installed_factory(candidate):
            def installed(ctx, gradient): return candidate(ctx, gradient)
            return installed
        installed = installed_factory(candidate_namespace["candidate"])
        strict_cls = type("Strict", (), {"backward": staticmethod(installed)})
        owner = SimpleNamespace(decode_weight=lambda *args: 3)
        def backward(ctx, gradient): return owner.decode_weight(None, None) + gradient
        frozen = type("OwnerFixedBase", (), {"backward": staticmethod(backward)})
        def module_forward(function):
            def forward(self, *args): return function
            return forward
        module = SimpleNamespace(); module.forward = MethodType(module_forward(frozen), module)
        entries = [(module, None, None, None)] * 410
        protocol = SimpleNamespace(enter=lambda index: index, drain_FSDP=lambda: None, sync=lambda: None)
        scope = SimpleNamespace(owner=owner, protocol=protocol, binding=SimpleNamespace(entries=entries))
        w.current.worker.ACTIVE.clear(); w.current.worker.ACTIVE.update(scope=scope, training_ready=True)
        strict_scopes = w.current.worker.base.STRICT_SCOPES; strict_scopes.append(SimpleNamespace(strict=SimpleNamespace(cls=strict_cls, installed=installed)))
        retained = w.helpers(); original_install = retained["install"]
        try:
            for failure in (False, True):
                def scalar_install(policy, torch, arithmetic, repetition, rank, *, shared_registry):
                    if failure: raise RuntimeError("retained observer install failure")
                    return shared_registry
                retained["install"] = scalar_install
                old_decode, old_enter = owner.decode_weight, protocol.enter
                old_backward, old_attend = frozen.__dict__["backward"], kernel._attend
                if failure:
                    try: w.install(None, SimpleNamespace(profiler=SimpleNamespace(record_function=record)), None, 1, 2)
                    except RuntimeError as error: check(str(error) == "retained observer install failure", "Actual partial observer install retains primary failure")
                    else: raise AssertionError("Partial install failure not raised")
                else:
                    registry = w.install(None, SimpleNamespace(profiler=SimpleNamespace(record_function=record)), None, 1, 2)
                    with w.observer_context(registry):
                        check(strict_cls.backward(None, 4) == 5 and frozen.backward(SimpleNamespace(spec={"stem": "actual.scalar.stem"}), 4) == 7,
                              "Actual passive attention/reconstruction/VJP wrappers return original scalar results")
                        protocol.enter(0); protocol.drain_FSDP(); protocol.sync()
                    check(registry["owned_restored"] and registry["restored"], "All actual observer hook registries restored")
                check(owner.decode_weight is old_decode and protocol.enter is old_enter
                      and frozen.__dict__["backward"] is old_backward and strict_cls.backward is installed
                      and kernel._attend is old_attend and candidate_namespace["_strict_attention_backward_region"] is region,
                      "Exact hook/descriptor/global restoration after " + ("partial failure" if failure else "complete capture"))
        finally: retained["install"] = original_install; strict_scopes.clear()
        check(any("frozen_BF16_reconstruction" in label for label in labels)
              and any("replica_nested_attention_grad" in label for label in labels)
              and any("layer_protocol/enter" in label for label in labels), "Actual source-labelled private hook coverage in scalar stand-ins")
        check(not (sys.modules.keys() & {"torch", "numpy", "triton", "cupy"}), "No frameworks throughout source/scalar proof")
        return {"schema": "large_SFT_rank2_complete_MLP_update_profile_source_proof_v1", "passed": True,
                "checks": checks, "check_count": len(checks), "CPU_seconds": time.monotonic() - started,
                "source_metadata_read_open_bytes_upper_bound": read_bound["bytes"],
                "rendered_training_source_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "whole_main_observation_inverse": True, "actual_PREP_startup_passed": True,
                "actual_profile_argv_predicates_passed": True, "actual_protected_MLP_AP_comparison_passed": True,
                "actual_profile_hook_scalar_and_restore_passed": True, "new_own_AP_admission_executed": False,
                "old_registry_rehashed": False, "actual_CUDA_eligible": False, "framework_imports": 0,
                "GPU_calls": 0, "tensor_payload_bytes_read": 0, "raw_trace_bytes_read": 0,
                "scalar_standins_prove_GPU_or_autograd": False,
                "qualification": {key: False for key in ("numeric", "pilot", "performance", "broader_quality", "sustained", "hardware_limit")}}
    finally:
        signal.alarm(0); sys.meta_path.remove(blocker); sys.argv = saved_argv
        os.environ.clear(); os.environ.update(saved_env)
        if "w" in locals(): w.current.worker.ACTIVE.clear(); w.current.worker.base.STRICT_SCOPES.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    result = run()
    with args.output.open("x") as output: output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "check_count", "CPU_seconds", "source_metadata_read_open_bytes_upper_bound")}))
