"""Stdlib-only proof of observer-free strict original6 source and namespaces."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace, ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-strict-original6-training-resume-20261010-"
OLD = "sft31-current-raw-resident-original6-training-resume-20261009-"
CHECKS = []

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def check(name, ok):
    if not ok: raise AssertionError(name)
    CHECKS.append(name)

def pin(path):
    data = Path(path).read_bytes()
    check("bounded source/metadata " + Path(path).name, len(data) <= 4 * 2**20)
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

def main():
    started = time.monotonic()
    entry = load(HERE / (PREFIX + "entry-v1.py"), "strict_original6_source_proof_entry")
    old = load(HERE / (OLD + "entry-v1.py"), "earned_original6_source_proof_entry")
    controller = load(HERE / (PREFIX + "controller-v1.py"), "strict_original6_source_proof_controller")
    inverse_path = HERE / (PREFIX + "source-inverse-v1.json")
    inverse = json.loads(inverse_path.read_text())
    for kind, suffix in [("worker", "entry-v1.py"), ("controller", "controller-v1.py")]:
        changed = (HERE / (PREFIX + suffix)).read_text()
        for seam in reversed(inverse[kind + "_seams"]):
            check(kind + " exact inverse seam", changed.count(seam["after"]) == 1)
            changed = changed.replace(seam["after"], seam["before"], 1)
        check(kind + " complete predecessor byte inverse", changed.encode() == Path(inverse[kind + "_predecessor"]).read_bytes())
    selected = Path(entry.base.original.SELECTED).read_text() if hasattr(entry.base.original, "SELECTED") else (HERE / "sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py").read_text()
    marker = '        if repetition == 1:\n            _strict_training_step(repetition, batch_index, schedule.hashes[batch_index], initial_adapter_sha256, data["global_target_tokens"])\n'
    generated = {}
    for mode in ["control", "candidate"]:
        source = entry.training_source(selected, mode)
        check(mode + " one marker restores entire original6 training source", source.count(marker) == 1 and source.replace(marker, "", 1) == old.training_source(selected, mode))
        check(mode + " marker follows original reset hash before productive forward", source.index('if (reset and adapter_digest() != initial_adapter_sha256)') < source.index(marker) < source.index('loss = -logprobs.sum()'))
        check(mode + " no observer or extra adapter digest", "_diagnostic_install" not in source and "q59" not in source and source.count("adapter_digest()") == old.training_source(selected, mode).count("adapter_digest()"))
        check(mode + " generated source AST", bool(ast.parse(source)))
        generated[mode] = hashlib.sha256(source.encode()).hexdigest()
    # Execute the actual generated outer globals and inner-main namespace assembly.
    prior_path = HERE / "sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py"
    prior_source = prior_path.read_text()
    main_node = next(n for n in ast.parse(prior_source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    prior_namespace = {}
    exec(compile(ast.Module(body=[main_node], type_ignores=[]), str(prior_path), "exec"), prior_namespace)
    prior = SimpleNamespace(main=prior_namespace["main"], ROOT=entry.ROOT, HERE=HERE)
    routed_main = entry.route_main_source(inspect.getsource(prior.main))
    outer = entry.raw_outer_source(inspect.getsource(entry.original.run))
    test_outer = outer.replace("    globals_['main']()\n", "    return globals_\n", 1)
    check("test replaces only final heavy main invocation", test_outer.replace("    return globals_\n", "    globals_['main']()\n", 1) == outer)
    saved = sys.modules.get("qat_bf16_recomputed_policy_v1")
    sys.modules["qat_bf16_recomputed_policy_v1"] = ModuleType("qat_bf16_recomputed_policy_v1")
    try:
        for mode in ["control", "candidate"]:
            scope = {**vars(entry.original), **vars(entry), "admission": lambda _: {"earned_initializer_state_proof": {}},
                "read": lambda _: {"token": "tiny_source_proof"}, "write": lambda *args: None, "load_prior": lambda: prior,
                "initializer_only_source": lambda source, mode=mode: entry.training_source(source, mode),
                "_raw_route_init": entry.raw_route_init, "_raw_route_context": entry.raw_route_context,
                "_raw_frozen_weight_flag": entry.raw_frozen_weight_flag, "_raw_enable_host_input_cache": entry.raw_enable_host_input_cache,
                "_raw_init_memory_finish": entry.raw_init_memory_finish, "_raw_training_ready": entry.raw_training_ready,
                "_strict_training_step": entry.strict_training_step,
                "ctypes": SimpleNamespace(CDLL=lambda _: SimpleNamespace(prctl=lambda *args: 0)),
                "os": SimpleNamespace(getppid=lambda: 10, getpid=lambda: 11, getpgrp=lambda: 12, environ={"LOCAL_RANK": "2"})}
            exec(compile(test_outer, str(entry.ENTRY) + ":actual_outer_namespace_fake", "exec"), scope)
            globals_ = scope["run"](mode, HERE)
            main = ast.parse(routed_main).body[0]
            nodes = [node for node in main.body if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "namespace" or isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "namespace" for t in node.targets)
                or isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "namespace" and node.value.func.attr == "update"]
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(entry.ENTRY) + ":actual_inner_namespace_fake", "exec"), globals_)
            namespace = globals_["namespace"]
            check(mode + " actual outer and inner strict callable identity", globals_["_strict_training_step"] is namespace["_strict_training_step"] is entry.strict_training_step)
            check(mode + " original ready and factory namespaces retained", namespace["_raw_training_ready"] is entry.raw_training_ready and namespace["_row_only_init_policy"] is globals_["_row_only_init_policy"])
    finally:
        if saved is None: sys.modules.pop("qat_bf16_recomputed_policy_v1", None)
        else: sys.modules["qat_bf16_recomputed_policy_v1"] = saved
    # Actual added functions execute against tiny lifecycle spies, not tensor/framework stand-ins.
    events, writes = [], []
    class Strict:
        def set_step(self, *args): events.append(("set_step", args))
        def finish(self, completed):
            events.append(("finish", completed))
            if finish_error[0]: raise RuntimeError("secondary restore")
            return {"complete_backward_calls": 420, "False5_complete_backward_returns": 420}
    finish_error = [False]
    scope = SimpleNamespace(owner=SimpleNamespace(raw_bytes=16473784320), preload_all_raw=lambda: events.append("preload"))
    original_load, original_write, original_context = entry.load, entry.write, entry._original_raw_route_context
    entry.load = lambda path, name: SimpleNamespace(install=lambda *args, **kwargs: (events.append("strict_install") or Strict()))
    entry.write = lambda path, data: writes.append((str(path), data))
    @contextmanager
    def fake_context(native, output, rank, mode, plan):
        entry.ACTIVE.update(plan=plan, training_ready=False, mode=mode, scope=scope if mode == "candidate" else None,
            rank=rank, output=output, group_install=lambda _: events.append("group_install"))
        try: yield
        finally: entry.ACTIVE.clear()
    entry._original_raw_route_context = fake_context
    try:
        for mode in ["control", "candidate"]:
            events.clear()
            with entry.raw_route_context(object(), HERE, 2, mode, {"phase": "training"}):
                entry.raw_training_ready(object())
                entry.strict_training_step(1, 0, "a"*64, "b"*64, 417)
            check(mode + " install follows original group/preload then one step marker", events[:3] == (["group_install", "preload", "strict_install"] if mode == "candidate" else ["group_install", "strict_install", ("set_step", (1, 0, "a"*64, "b"*64, 417))]))
            check(mode + " completed420 and cleared scope", events[-1] == ("finish", True) and not entry.STRICT_SCOPES and writes[-1][1]["all_owned_class_and_flags_restored"])
        finish_error[0] = True
        primary = ValueError("original training primary")
        try:
            with entry.raw_route_context(object(), HERE, 2, "candidate", {"phase": "training"}):
                entry.raw_training_ready(object()); raise primary
        except BaseException as error: check("original primary preserved over helper cleanup failure", error is primary)
        check("cleanup failure recorded and cannot claim restoration", writes[-1][1]["cleanup_errors"] and not writes[-1][1]["all_owned_class_and_flags_restored"] and not entry.STRICT_SCOPES)
        try:
            with entry.raw_route_context(object(), HERE, 2, "control", {"phase": "training"}): entry.raw_training_ready(object())
        except RuntimeError as error: check("secondary-only cleanup fails job", "cleanup/count contract" in str(error))
        else: raise AssertionError("cleanup must fail")
    finally:
        entry.load, entry.write, entry._original_raw_route_context = original_load, original_write, original_context
        entry.ACTIVE.clear(); entry.STRICT_SCOPES.clear()
    generated_controller = controller.controller_source()
    check("controller original fullsix resource and namespace guards", all(x in generated_controller for x in ["job['gpus']==list(range(6))", "<=208*2**30", "<=630", "<=1380", PREFIX + "entry-v1.py"]))
    check("no observer import in entry/controller", all("capture-v1.py" not in Path(p).read_text() and "_diagnostic_install" not in Path(p).read_text() for p in [entry.__file__, controller.__file__]))
    check("no framework imported", not any(x in sys.modules for x in ["torch", "numpy", "triton", "transformers", "safetensors", "vllm"]))
    result = {"status": "PASS_EXACT_ORIGINAL6_INVERSES_NAMESPACES_AND_STRICT_LIFECYCLE_SOURCE_ONLY", "checks": CHECKS,
        "source_pins": [pin(entry.__file__), pin(controller.__file__), pin(inverse_path), pin(entry.STRICT_HELPER)],
        "generated_training_source_sha256": generated, "generated_controller_sha256": hashlib.sha256(generated_controller.encode()).hexdigest(),
        "CPU": 43, "math_threads": 1, "source_only": True, "framework_GPU_tensor_payload_calls": 0,
        "scope": "Wholefile inverse, unchanged original tensor training source except first-reset scalar marker, actual outer/inner namespace binding and added ready/finish/error paths against stdlib spies. Earned helper CUDA evidence separately required; no actual training or pilot admission.",
        "elapsed_seconds": time.monotonic() - started, "quality_performance_numerical_qualified": False}
    out = HERE / (PREFIX + "source-proof-result-v1.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": len(CHECKS), "elapsed_seconds": result["elapsed_seconds"], "result": str(out)}))

if __name__ == "__main__": main()
