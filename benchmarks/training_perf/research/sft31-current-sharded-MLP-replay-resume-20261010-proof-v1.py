"""Bounded real-source/argv/namespace plus scalar lifecycle checks; no tensors."""
import argparse
import ast
from contextlib import redirect_stdout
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
from types import CodeType, ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "numpy", "triton", "cupy"):
            raise RuntimeError("No framework in MLP source/scalar proof")


def run():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2 ** 20, 512 * 2 ** 20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("90s MLP source proof")))
    signal.alarm(90)
    blocker = NoFramework(); sys.meta_path.insert(0, blocker)
    checks, reads = [], {"bytes": 0, "opens": 0}

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, Path)):
            return
        path, mode = Path(os.fsdecode(args[0])), args[1]
        if mode is not None and "r" not in mode:
            return
        if path.suffix == ".safetensors" or path.name.endswith(".trace.json"):
            raise RuntimeError("No tensor or raw trace payload reads")
        if path.is_file():
            reads["bytes"] += path.stat().st_size; reads["opens"] += 1
            if reads["bytes"] > 64 * 2 ** 20:
                raise RuntimeError("64MiB source/metadata open-byte bound")
    sys.addaudithook(audit)

    def check(value, label):
        if not value:
            raise AssertionError(label)
        checks.append(label)

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module

    old_argv, old_env = list(sys.argv), dict(os.environ)
    chunk_module = sys.modules.get("qat_chunked_activations_policy_v1")
    try:
        check(os.sched_getaffinity(0) == {44} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
              and all(os.environ.get(key) == "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")),
              "CPU44/math1/noCUDA exact bounded source allocation")
        w = load(HERE / (PREFIX + "entry-v1.py"), "actual_MLP_source_entry")
        c = load(HERE / (PREFIX + "controller-v1.py"), "actual_MLP_source_controller")
        helper = load(HERE / (PREFIX + "installer-v1.py"), "actual_MLP_scalar_installation")
        candidate = helper.candidate
        prep = json.loads(w.PREP.read_text()); earned = json.loads(w.worker.AP.read_text())
        original = candidate.ORIGINAL.read_text(); changed = candidate.candidate_source(original)
        check(changed.replace(candidate.AFTER, candidate.BEFORE, 1) == original,
              "Whole actual MLP module inverse changes only the nested checkpoint branch")
        check("self._original_forward(self, part)" in changed and "inputs.split(TOKEN_CHUNK, dim=-2)" in changed
              and "torch.cat(pieces, dim=-2)" in changed,
              "Original MLP function/input identity and exact chunk/cat order preserved")
        source = Path(prep["selected_worker_snapshot"]).read_text()
        rendered = w.training_source(source, "candidate")
        check(hashlib.sha256(rendered.encode()).hexdigest() ==
              "7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b",
              "Selected training body is the exact admitted V4 body; no arithmetic/normalization/Adam edits")
        binding = w.worker.load(w.worker.BINDING, "unchanged_required_protocol")
        protocol = binding.V1.read_text()
        check("self.private_VJP_calls != 1400" in protocol and "self.layer_calls != 240" in protocol,
              "Original 1400 required VJP and 240 outer-layer gates remain enforced, not waived")
        check(w.run.__globals__["AP"] == w.AP and w.queued_leases.__globals__["AP"] == w.AP
              and w.run.__globals__["admission"] is w.admission
              and w.run.__globals__["raw_training_ready"] is w.raw_training_ready,
              "Actual run/lease namespaces use NEW AP and private training-ready callback")
        def signature(code):
            return (code.co_code, code.co_names, code.co_varnames, code.co_argcount, code.co_flags,
                    tuple(signature(item) if isinstance(item, CodeType) else item for item in code.co_consts))
        check(signature(w.run.__code__) == signature(w.worker.run.__code__)
              and signature(w.queued_leases.__code__) == signature(w.worker.queued_leases.__code__),
              "Actual run and lease bodies recompiled byte-exact with only new globals")
        controller = c.controller_source(); inverse = controller
        for before, after in reversed(c.SEAMS): inverse = inverse.replace(after, before, 1)
        check(inverse == c.prior.controller_source() and c.AP == w.AP and c.PREP == w.PREP
              and c.NEW_ENTRY in controller and c.OLD_ENTRY not in controller,
              "Actual controller whole-source inverse; new child entry and truthful receipts only")
        check(c.prior.prior.prior.prior.grouped.original is not None,
              "Actual controller inherited execution namespace resolves")
        for module in (w, c):
            sys.argv = [str(Path(module.__file__))]
            output = io.StringIO()
            with redirect_stdout(output): module.main()
            check(json.loads(output.getvalue()) == {"default_off": True, "framework_imports": 0, "GPU_calls": 0},
                  "Actual " + Path(module.__file__).name + " defaults off before CUDA/model/queue work")
        # Execute the actual selected argparse and all pre-startup predicates.
        main = next(node for node in ast.parse(rendered).body if isinstance(node, ast.FunctionDef) and node.name == "main")
        parsed = next(index for index, node in enumerate(main.body) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "args" for target in node.targets))
        end = next(index for index, node in enumerate(main.body) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "started_utc" for target in node.targets))
        parser = compile(ast.fix_missing_locations(ast.Module(body=main.body[:parsed+1], type_ignores=[])),
                         "actual_selected_MLP_parser", "exec")
        guards = compile(ast.fix_missing_locations(ast.Module(body=main.body[parsed+2:end], type_ignores=[])),
                         "actual_selected_MLP_startup", "exec")
        argv = [prep["root_binding"]["concrete_output"] + "/candidate" if value == "{output}" else value
                for value in prep["worker_arguments_by_arm"]["candidate"]]
        sys.argv = [str(w.ENTRY), *argv]
        namespace = {"argparse": argparse, "Path": Path, "__doc__": "Actual MLP startup proof",
                     "_layer_shard_storage_guard": w.layer_shard_storage_guard}
        exec(parser, namespace)
        plan = {**prep, "default_off": False, "dispatch_allowed": True,
                "root_source_admission": {"source_review_passed": True, "all_qualification_held": True},
                "layer_sharded_binding": {**prep["layer_sharded_binding"], "root_admitted": True, "source_review_passed": True},
                "inner_mlp_replay": {**prep["inner_mlp_replay"], "root_admitted": True, "source_review_passed": True}}
        seen = []
        w.worker.ACTIVE.update(scope=SimpleNamespace(storage_guard=lambda value: seen.append(value)),
                               mode="candidate", rank=0, plan=plan)
        os.environ.update(WORLD_SIZE="6", LOCAL_RANK="0", CUDA_VISIBLE_DEVICES=",".join(prep["GPU_UUIDs"]))
        exec(guards, namespace)
        check(seen == ["gpu"] and namespace["args"].repeats == 1 and namespace["args"].trajectory,
              "Real new PREP argv passes every actual selected startup predicate in tiny metadata context")
        for updates, label in (({"activation_storage": "cpu"}, "CPUstorage"), ({"repeats": 2}, "repeat2"),
                               ({"trajectory": False}, "nontrajectory")):
            try: exec(guards, {**namespace, "args": SimpleNamespace(**{**vars(namespace["args"]), **updates})})
            except ValueError: check(True, "Actual startup rejects " + label)
            else: raise AssertionError("Invalid startup passed: " + label)
        tree = ast.parse(Path(w.__file__).read_text())
        admission = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "admission")
        protected = next(node for node in admission.body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                         and len(node.value.args) > 1 and isinstance(node.value.args[1], ast.Constant)
                         and node.value.args[1].value.startswith("Actual admitted sharded V4 workload/flags"))
        altered = next(node.value for node in admission.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "altered" for target in node.targets))
        altered = ast.literal_eval(altered)
        statement = compile(ast.fix_missing_locations(ast.Module(body=[protected], type_ignores=[])),
                            "actual_new_MLP_protected_V4_predicate", "exec")
        exec(statement, {"plan": plan, "earned": earned, "altered": altered, "require": w.require})
        check(True, "Actual new admission protected comparison passes actual V4 AP inheritance")
        for bad, label in (({**plan, "budget": {**plan["budget"], "worker_seconds": 241}}, "rankcap241"),
                           ({**plan, "worker_arguments_by_arm": {"candidate": argv + ["--profile"]}}, "uncontrolledprofile"),
                           ({**plan, "GPU_UUIDs": list(reversed(plan["GPU_UUIDs"]))}, "rankUUIDallocation")):
            try: exec(statement, {"plan": bad, "earned": earned, "altered": altered, "require": w.require})
            except ValueError: check(True, "Actual protected comparison rejects " + label)
            else: raise AssertionError("Protected change passed: " + label)
        check(prep["budget"] == earned["budget"] and prep["resource_proposal"] == earned["resource_proposal"]
              and prep["worker_arguments_by_arm"] == earned["worker_arguments_by_arm"],
              "Actual worker/whole-job/host/artifact/GPU caps and exact original argv unchanged")
        # Pure scalar stand-ins check ordered direct-forward semantics and ownership cleanup.
        fake_chunk = ModuleType("qat_chunked_activations_policy_v1"); fake_chunk.TOKEN_CHUNK = 1024
        sys.modules[fake_chunk.__name__] = fake_chunk
        class Inputs:
            requires_grad = True
            def __init__(self, values): self.values = tuple(values)
            def split(self, chunk, dim):
                assert dim == -2 and chunk == 1024
                return [Inputs(self.values[index:index+chunk]) for index in range(0, len(self.values), chunk)] or [Inputs(())]
        checkpoint_calls = []
        def checkpoint(function, module, part, **kwargs):
            assert kwargs == {"use_reentrant": False, "preserve_rng_state": False}
            checkpoint_calls.append(1); return function(module, part)
        cls = next(node for node in ast.parse(original).body if isinstance(node, ast.ClassDef) and node.name == "RecomputedMLP")
        fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
        forward = compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(candidate.ORIGINAL), "exec")
        scalar = {"torch": SimpleNamespace(is_grad_enabled=lambda: True, cat=lambda pieces, dim: sum(pieces, ())),
                  "checkpoint": checkpoint, "__name__": "scalar_original_MLP"}
        exec(forward, scalar)
        fake_class = type("RecomputedMLP", (), {"forward": scalar["forward"]})
        direct = dict(scalar); exec(compile(candidate.forward_source(original), "scalar_direct_MLP", "exec"), direct)
        module = fake_class(); module._original_forward = lambda self, part: tuple(value * value + 1 for value in part.values)
        for length in (0, 1, 1024, 1025, 1924, 1952):
            values = Inputs(range(length)); before = len(checkpoint_calls)
            native = module.forward(values); calls = len(checkpoint_calls) - before
            result = direct["forward"](module, values)
            check(result == native and len(checkpoint_calls) == before + calls,
                  "Scalar same ordered original-forward outputs, no candidate checkpoint invocation, tokens=" + str(length))
        def policy():
            layers = []
            for index in range(60):
                module = fake_class(); module._original_forward = lambda self, part: part.values
                layers.append(SimpleNamespace(mlp=module, gradient_checkpointing=True, _gradient_checkpointing_func=object(),
                                              self_attn=object(), norm=object()))
            return SimpleNamespace(text_model=SimpleNamespace(layers=layers))
        for case in ("success", "primary", "partial_install", "primary_and_writer", "foreign_method_and_writer"):
            current = policy(); modules = [layer.mlp for layer in current.text_model.layers]; records = []
            primary = RuntimeError("retained original worker failure")
            def writer(path, value):
                records.append(value)
                if "writer" in case: raise OSError("retained actual receipt failure")
            try:
                with helper.installation(HERE / "unused-no-artifact-created", 0, "candidate", plan, writer) as install:
                    if case == "partial_install": current.text_model.layers[31].mlp = SimpleNamespace()
                    install(current)
                    if case == "foreign_method_and_writer": modules[-1].forward = lambda inputs: inputs
                    if case in ("primary", "primary_and_writer", "foreign_method_and_writer"): raise primary
            except BaseException as error:
                if case == "success": raise
                if case in ("primary", "primary_and_writer", "foreign_method_and_writer"):
                    check(error is primary, "Preserve exact primary failure identity: " + case)
                if case == "foreign_method_and_writer":
                    check(len(error._layer_shard_secondary_errors) == 2,
                          "Both actual cleanup and receipt secondary failures retained with original primary")
            check(all("forward" not in module.__dict__ for module in modules[:-1])
                  and (case == "foreign_method_and_writer" or "forward" not in modules[-1].__dict__),
                  "Restore all still-owned MLP methods on success/failure: " + case)
            check(len(records) == 1 and records[0]["completed"] == (case in ("success",)),
                  "Bounded lifecycle receipt cannot label incomplete work successful: " + case)
        check(not (sys.modules.keys() & {"torch", "numpy", "triton", "cupy"}), "Zero framework imports throughout actual source/scalar proof")
        return {"schema": "large_SFT_sharded_inner_MLP_replay_source_scalar_proof_v1", "passed": True,
                "checks": checks, "check_count": len(checks), "CPU_seconds": time.monotonic() - began,
                "read_open_bytes_upper_bound": reads["bytes"], "read_opens": reads["opens"],
                "rendered_training_source_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "candidate_module_source_sha256": hashlib.sha256(changed.encode()).hexdigest(),
                "candidate_forward_source_sha256": hashlib.sha256(candidate.forward_source(original).encode()).hexdigest(),
                "whole_MLP_module_inverse": True, "actual_PREP_startup_passed": True,
                "actual_protected_V4_AP_comparison_passed": True, "actual_run_lease_and_controller_namespaces_passed": True,
                "required_private_VJP_calls_per_backward": 700, "required_total_private_VJP_calls": 1400,
                "required_outer_layer_entries": 240, "actual_removed_forward_replay_calls": None,
                "scalar_standins_prove_autograd_or_GPU": False, "new_own_AP_admission_executed": False,
                "actual_CUDA_eligible": False, "framework_imports": 0, "GPU_calls": 0, "tensor_payload_bytes_read": 0,
                "raw_trace_bytes_read": 0, "old_registry_rehashed": False,
                "qualification": {key: False for key in ("numeric", "pilot", "performance", "broader_quality", "sustained", "hardware_limit")}}
    finally:
        signal.alarm(0); sys.meta_path.remove(blocker)
        if "w" in locals(): w.worker.ACTIVE.clear()
        os.environ.clear(); os.environ.update(old_env); sys.argv = old_argv
        if chunk_module is None: sys.modules.pop("qat_chunked_activations_policy_v1", None)
        else: sys.modules["qat_chunked_activations_policy_v1"] = chunk_module


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); result = run()
    with args.output.open("x") as output: output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "check_count", "CPU_seconds", "read_open_bytes_upper_bound")}))
