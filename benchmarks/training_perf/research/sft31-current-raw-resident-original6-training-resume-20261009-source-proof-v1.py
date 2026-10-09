"""Bounded stdlib source/inverse and actual nested namespace wiring proof."""
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace, ModuleType
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-original6-training-resume-20261009-"
ROOT = HERE.parents[2]
CHECKS = []


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(name, value):
    if not value:
        raise AssertionError(name)
    CHECKS.append(name)


def reject(name, fn):
    try:
        fn()
    except ValueError:
        CHECKS.append(name)
    else:
        raise AssertionError(name)


def pin(path):
    data = Path(path).read_bytes()
    assert len(data) <= 4194304
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main():
    started = time.monotonic()
    entry = load(HERE / (PREFIX + "entry-v1.py"), "held_raw_entry_fakeproof")
    helper = load(HERE / "sft31-current-raw-resident-training-resume-20261009-helper-v1.py", "held_raw_helper_fakeproof")
    selected = (HERE / "sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py").read_text()
    control = entry.training_source(selected, "control")
    candidate = entry.training_source(selected, "candidate")
    check("control whole source inverse is original row-only fork", control.replace(entry.original.AFTER + "\n        _raw_training_ready(policy)", entry.original.AFTER, 1) == entry.original.initializer_only_source(selected))
    restored = candidate.replace("_raw_enable_host_input_cache(native_cache)", "native_cache.enable_native_marlin_cpu_input_layout_cache()", 1).replace("int(_raw_frozen_weight_flag(module))", "int(module.weight.requires_grad)", 1)
    check("entire candidate training source inverse equals control", restored == control)
    check("original LoRA Adam trajectory export row objective unchanged", all(x in candidate for x in [
        "optimizer = torch.optim.AdamW(parameters, lr=1e-5)", "original = [p.detach().clone() for p in parameters]",
        "export_training_state(parameters, parameter_names, optimizer", "loss = -logprobs.sum() * world / data[\"global_target_tokens\"]"]))
    check("shared callback precedes original LoRA initial clone and optimizer", candidate.index("_raw_training_ready(policy)") < candidate.index("original = [p.detach().clone() for p in parameters]") < candidate.index("optimizer = torch.optim.AdamW"))
    check("training route has no init-only return or callback", "_raw_init_memory_finish(policy)" not in candidate and "        _raw_training_ready(policy)\n        return" not in candidate)
    check("explicit training phase and corrected actual onegate prerequisite", 'plan["phase"] == "training"' in Path(entry.__file__).read_text() and 'root["corrected_one_gate_revision"] >= 3' in Path(entry.__file__).read_text())
    old = (ROOT / "grpo_workstation_lab/adapters/qat_full_update.py").read_text()
    sentinel_node = next(n for n in ast.parse(old).body if isinstance(n, ast.FunctionDef) and n.name == "frozen_base_fingerprints")
    sentinel_source = "".join(old.splitlines(keepends=True)[sentinel_node.lineno - 1:sentinel_node.end_lineno])
    changed_sentinel = helper.remaining_sentinel_source(sentinel_source)
    check("whole original remaining sentinel source inverse", changed_sentinel.replace("    for name in _raw_remaining_frozen_samples:\n", "    for name in FROZEN_SAMPLES:\n", 1) == sentinel_source)
    prior_path = HERE / "sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py"
    prior_source = prior_path.read_text()
    main_node = next(n for n in ast.parse(prior_source).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    prior_namespace = {}
    exec(compile(ast.Module(body=[main_node], type_ignores=[]), str(prior_path), "exec"), prior_namespace)
    prior = SimpleNamespace(main=prior_namespace["main"], ROOT=ROOT, HERE=HERE)
    routed_main = entry.route_main_source(inspect.getsource(prior.main))
    check("actual original prior-main routing AST valid", isinstance(ast.parse(routed_main).body[0], ast.FunctionDef))
    outer = entry.raw_outer_source(inspect.getsource(entry.original.run))
    original_assert = "require(len(projections)==410 and sum((id(m),'weight') in managed for m in projections)==410"
    check("control actual managed410 assertion remains byte unchanged", original_assert in outer)
    # Test-only replacement returns the actual generated inner main globals; no framework main runs.
    test_outer = outer.replace("    globals_['main']()\n", "    return globals_\n", 1)
    check("only test-only final-main call is replaced", test_outer.replace("    return globals_\n", "    globals_['main']()\n", 1) == outer)
    calls, writes = [], []
    class FakeScope:
        def init_policy(self, factory, policy, base):
            calls.append((factory, policy, base))
            return policy, SimpleNamespace(size=lambda: 6)
    class FakePolicy:
        def __init__(self, managed=True):
            shared = object()
            self.projections = [SimpleNamespace(_actor_native_marlin_spec={}, weight=object()) for _ in range(410)]
            fields = [SimpleNamespace(_module_info=SimpleNamespace(module=m, param_name="weight")) for m in self.projections] if managed else []
            group = SimpleNamespace(fsdp_params=fields)
            state = SimpleNamespace(_fsdp_param_groups=[group])
            layer = SimpleNamespace(_get_fsdp_state=lambda: state)
            self.text_model = SimpleNamespace(layers=[layer], embed_tokens=SimpleNamespace(weight=shared))
            self.lm_head = SimpleNamespace(weight=shared)
            self._get_fsdp_state = lambda: SimpleNamespace(_fsdp_param_groups=[])
        def modules(self):
            return self.projections
    stubs, old_modules = {}, {}
    for name in ["qat_bf16_recomputed_policy_v1", "sft31_row_first_loader_facade_resume_20261009_v1"]:
        old_modules[name] = sys.modules.get(name)
        stubs[name] = ModuleType(name)
        sys.modules[name] = stubs[name]
    stubs["sft31_row_first_loader_facade_resume_20261009_v1"].__file__ = str(HERE / "sft31_row_first_loader_facade_resume_20261009_v1.py")
    stubs["sft31_row_first_loader_facade_resume_20261009_v1"].setup = lambda original, factory: SimpleNamespace(init_policy=lambda policy, base: (policy, SimpleNamespace(size=lambda: 6)))
    try:
        for mode in ["candidate", "control"]:
            scope = {**vars(entry.original), **vars(entry), "admission": lambda _: {"earned_initializer_state_proof": {}},
                "read": lambda _: {"token": "tiny_source_proof"}, "write": lambda path, data: writes.append((str(path), data)),
                "load_prior": lambda: prior, "initializer_only_source": lambda source, mode=mode: entry.training_source(source, mode),
                "_raw_route_init": entry.raw_route_init, "_raw_route_context": entry.raw_route_context,
                "_raw_frozen_weight_flag": entry.raw_frozen_weight_flag, "_raw_enable_host_input_cache": entry.raw_enable_host_input_cache,
                "_raw_init_memory_finish": entry.raw_init_memory_finish, "_raw_training_ready": entry.raw_training_ready,
                "ctypes": SimpleNamespace(CDLL=lambda _: SimpleNamespace(prctl=lambda *args: 0)),
                "os": SimpleNamespace(getppid=lambda: 10, getpid=lambda: 11, getpgrp=lambda: 12, environ={"LOCAL_RANK": "2"})}
            exec(compile(test_outer, str(entry.ENTRY) + ":actual_nested_test", "exec"), scope)
            globals_ = scope["run"](mode, HERE)
            generated = ast.parse(routed_main).body[0]
            namespace_nodes = [node for node in generated.body if
                isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "namespace" or isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "namespace" for t in node.targets)
                or isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "namespace" and node.value.func.attr == "update"]
            exec(compile(ast.Module(body=namespace_nodes, type_ignores=[]), str(entry.ENTRY) + ":actual_inner_namespace", "exec"), globals_)
            namespace = globals_["namespace"]
            check(mode + " actual inner namespace uses nested factory function", namespace["_row_only_init_policy"] is globals_["_row_only_init_policy"])
            check(mode + " actual inner namespace public FLOP host and shared ready helpers", namespace["_raw_frozen_weight_flag"] is entry.raw_frozen_weight_flag and namespace["_raw_enable_host_input_cache"] is entry.raw_enable_host_input_cache and namespace["_raw_training_ready"] is entry.raw_training_ready)
            entry.ACTIVE.update(mode=mode, scope=FakeScope(), helper=helper)
            factory, policy, base = object(), FakePolicy(), Path("fake-base")
            policy_returned, mesh = namespace["_row_only_init_policy"](factory, policy, base)
            check(mode + " actual nested initializer returns original policy and mesh", policy_returned is policy and mesh.size() == 6)
            if mode == "candidate":
                check("candidate resolves actual public installer and active scope", calls[-1] == (factory, policy, base))
                native = SimpleNamespace(_CPU_INPUT_LAYOUT_CACHE_ENABLED=False, _CPU_INPUT_LAYOUT_CACHE={}, _CPU_CACHE={})
                namespace["_raw_enable_host_input_cache"](native)
                check("candidate host input layout remains disabled and empty", native._CPU_INPUT_LAYOUT_CACHE_ENABLED is False and not native._CPU_INPUT_LAYOUT_CACHE)
                native._CPU_INPUT_LAYOUT_CACHE_ENABLED = True
                reject("candidate enabled host input layout rejected", lambda: namespace["_raw_enable_host_input_cache"](native))
                module = SimpleNamespace(weight=None, bias=None, in_features=32, out_features=64,
                    _actor_native_marlin_spec={"shape": (64, 32)})
                check("None frozen native FLOP flag is False", namespace["_raw_frozen_weight_flag"](module) is False)
                check("useful frozen contraction numerator algebra unchanged", all(2 * m * k * n * (1 + int(x) + int(namespace["_raw_frozen_weight_flag"](module))) == 2 * m * k * n * (1 + int(x) + int(False)) for m, k, n in [(13, 5376, 21504), (1024, 5376, 21504)] for x in [False, True]))
                module.weight = SimpleNamespace(requires_grad=True)
                check("dense trainable FLOP flag remains original True", helper.frozen_native_weight_flag(module) is True)
                module.weight = None; del module._actor_native_marlin_spec
                reject("None without frozen descriptor rejects", lambda: helper.frozen_native_weight_flag(module))
            else:
                reject("control unchanged managed410 rejects missing owners", lambda: namespace["_row_only_init_policy"](factory, FakePolicy(False), base))
                check("control does not invoke candidate public installer", len(calls) == 1)
            entry.ACTIVE.clear()
    finally:
        entry.ACTIVE.clear()
        for name, old_module in old_modules.items():
            if old_module is None: sys.modules.pop(name, None)
            else: sys.modules[name] = old_module
    # Exercise actual ready callback and actual nested context ordering against only tiny spies.
    from contextlib import contextmanager
    events = []
    class ReadyScope:
        owner = SimpleNamespace(raw_bytes=16473784320)
        def preload_all_raw(self): events.append("raw_preload")
    @contextmanager
    def fake_raw(native, output, rank, mode, plan, write):
        events.append("raw_enter")
        try: yield ReadyScope() if mode == "candidate" else None
        finally: events.append("raw_close")
    @contextmanager
    def fake_grouped(native, enabled):
        check("grouped current-best enabled for actual context", enabled is True)
        events.append("grouped_enter")
        try: yield {"enabled": enabled}, lambda policy: events.append("install_same_policy")
        finally: events.append("grouped_close")
    original_load, original_helper, original_write = entry.load, entry.base.load_helper, entry.write
    entry.load = lambda path, name: SimpleNamespace(training_binding=fake_grouped)
    entry.base.load_helper = lambda: SimpleNamespace(route_context=fake_raw)
    entry.write = lambda path, data: writes.append((str(path), data))
    try:
        for mode in ["control", "candidate"]:
            events.clear()
            with entry.raw_route_context(object(), HERE, 2, mode, {"phase": "training"}):
                entry.raw_training_ready(object())
                reject(mode + " duplicate ready callback rejects", lambda: entry.raw_training_ready(object()))
            check(mode + " actual raw/group context nesting and cleanup", events[0:2] == ["raw_enter", "grouped_enter"] and events[-2:] == ["grouped_close", "raw_close"] and not entry.ACTIVE)
            check(mode + " installs current grouped policy before training", events.count("install_same_policy") == 1)
            check(mode + " raw preload candidate only", events.count("raw_preload") == int(mode == "candidate"))
        events.clear()
        try:
            with entry.raw_route_context(object(), HERE, 2, "candidate", {"phase": "training"}):
                raise RuntimeError("tiny failure")
        except RuntimeError: pass
        check("failure restores grouped before raw and clears actual active state", events == ["raw_enter", "grouped_enter", "grouped_close", "raw_close"] and not entry.ACTIVE)
    finally:
        entry.load, entry.base.load_helper, entry.write = original_load, original_helper, original_write
    controller = load(HERE / (PREFIX + "controller-v1.py"), "held_raw_original6_controller")
    controller_source = controller.controller_source()
    check("actual original controller fork AST valid and all6 guards retained", bool(ast.parse(controller_source)) and "job['gpus']==list(range(6))" in controller_source and "<=208*2**30" in controller_source and "<=630" in controller_source and "<=1380" in controller_source)
    check("controller actual worker command binds new entry", PREFIX + "entry-v1.py" in controller_source and "sft31-current-grouped-training-binding-resume-20261009-worker-v2.py" not in controller_source)
    check("controller marks both grouped/controlCPUlayout/candidateowner", "'grouped_forward_reuse_both_arms':True" in controller_source and "'CPU_layout_reuse_control_only':True" in controller_source and "'FSDP_owner_optimization':True" in controller_source)
    native_source = (ROOT / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py").read_text()
    group_source = (HERE / "sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py").read_text()
    owner_source = (HERE / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py").read_text()
    check("owner Function invokes live grouped native forward", "return native._native_forward(inputs, spec)" in owner_source)
    check("grouped fork resolves live owner preparation dynamically", "'_native_prepared':lambda *args:native._native_prepared(*args)" in group_source)
    check("native fallback reads current prepared hook", "_native_prepared(spec, inputs.device)" in native_source)
    helper_source = Path(helper.__file__).read_text()
    check("candidate installs owner before original row-first init", helper_source.index("owned.install_into_meta_policy(policy, self.owner)") < helper_source.index("selected.init_policy(policy, base)"))
    check("complete raw byte ledger guarded before full preload", 'sum(n * k * 9 // 16 for n, k in self.owner.shapes.values()) == CAP' in helper_source)
    check("candidate managed-native410 must be zero", 'not any((id(m), "weight") in managed for m in projections)' in helper_source)
    check("raw mutation/version guards and original remaining sentinels retained", "self.fingerprints(target)" in helper_source and "tuple(owned_tensor_identity(t) for t in values) == identities" in helper_source)
    check("no installed framework modules imported", not any(x in sys.modules for x in ["torch", "triton", "vllm", "safetensors", "pynvml"]))
    result = {"schema": "raw-resident-original6-training-source-proof-v1", "status": "PASS_SOURCE_INVERSES_AND_ACTUAL_NESTED_NAMESPACE_FAKES_ONLY", "checks": CHECKS,
        "elapsed_seconds": time.monotonic() - started, "source_pins": [pin(entry.__file__), pin(helper.__file__), pin(entry.base.__file__), pin(controller.__file__), pin(entry.original.__file__), pin(prior_path)],
        "actual_namespace_scope": "Executed source-forked original outer run with only final main call replaced to return its generated globals; executed actual routed prior-main namespace assignments; called its actual nested initializer and real public candidate installer against tiny spy scope. Additionally executed actual shared training-ready callback and raw/group context nesting/exception cleanup against stdlib spies. Real factory/FSDP and tensor math were not executed.",
        "CPU": 45, "math_threads": 1, "RAM_cap_MiB": 512, "worker_budget_seconds": 180,
        "framework_GPU_model_tensor_trace_payload_calls": 0, "training_numerical_quality_performance_qualification": False}
    out = HERE / (PREFIX + "source-proof-result-v1.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": len(CHECKS), "elapsed_seconds": result["elapsed_seconds"], "result": str(out)}))


if __name__ == "__main__":
    main()
