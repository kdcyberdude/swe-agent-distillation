"""Bounded stdlib source/inverse/lifecycle proof; never imports the candidate."""
import ast
from contextlib import contextmanager, redirect_stderr
import difflib
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace, ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-replica-original6-training-resume-20261010-"
OLD = "sft31-current-strict-original6-training-resume-20261010-"
F = "sft31-current-attention-native-order-replicas-resume-20261010-replica-full-update-"
CHECKS, READS = [], {}


def check(name, ok):
    if not ok:
        raise AssertionError(name)
    CHECKS.append(name)


def data(path):
    path = Path(path).resolve()
    check("bounded source/metadata file " + path.name, path.stat().st_size < 4 * 2**20)
    value = path.read_bytes()
    READS[str(path)] = len(value)
    check("unique explicit source/metadata reads below16MiB", sum(READS.values()) < 16 * 2**20)
    return value


def pin(path):
    value = data(path)
    return {"path": str(Path(path).resolve()), "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def record(path):
    return json.loads(data(path))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def whole_inverse(before, after):
    # Retain exact byte ranges rather than claiming an arithmetic inverse.
    operations = difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
    rebuilt, edits = [], []
    for tag, a, b, c, d in operations:
        rebuilt.append(before[a:b] if tag == "equal" else after[c:d])
        if tag != "equal":
            edits.append({"old_range": [a, b], "new_range": [c, d], "before": before[a:b], "after": after[c:d]})
    check("whole source forward byte reconstruction", "".join(rebuilt) == after)
    inverse = after
    for edit in reversed(edits):
        c, d = edit["new_range"]
        inverse = inverse[:c] + edit["before"] + inverse[d:]
    check("whole source predecessor byte inverse", inverse == before)
    return edits


def installer_cases(installer):
    outcomes = []
    for case in ("complete", "incomplete", "bad_count", "scope_constructor", "partial_register", "scope_finish", "double_failure"):
        original, private_backward, native_backward = object(), object(), object()
        private = SimpleNamespace(_ReleasedInputsBackward=SimpleNamespace(backward=private_backward),
            tiled_attention_forward=object(), _native_order_original_backward_source_sha256="a" * 64,
            _native_order_candidate_source="immutable-candidate-source")
        native = SimpleNamespace(NAME="original-native", tiled_attention_forward=original,
            _ReleasedInputsBackward=SimpleNamespace(backward=native_backward))
        events, captured, primary = [], [], ValueError("constructor primary")
        class Registry:
            current = original
            def __getitem__(self, name):
                return self.current
            def register(self, name, value):
                self.current = value
                events.append("register_private" if value is private.tiled_attention_forward else "restore_original")
                if value is private.tiled_attention_forward and case in ("partial_register", "double_failure"):
                    raise primary
        registry = Registry()
        class Scope:
            def __init__(self, backend, torch, rank, mode):
                if case == "scope_constructor":
                    raise primary
                self.source_inverse = {"original_backward_sha256": "b" * 64, "strict_backward_sha256": "c" * 64,
                    "original_CPU_accumulation_cast_return_and_tensor_operations_unchanged": True}
                backend._ReleasedInputsBackward.backward = object()
                captured.append(self)
            def set_step(self, *args):
                events.append(("set_step", args))
            def finish(self, completed):
                private._ReleasedInputsBackward.backward = private_backward
                events.append(("finish", completed))
                if case in ("scope_finish", "double_failure"):
                    raise RuntimeError("postrestore secondary")
                return {"strict_region_counts": {"warmup": 120, "productive": 719 if case == "bad_count" else 720},
                    "complete_backward_calls": 420, "False5_complete_backward_returns": 420,
                    "regions_restored_before_CPU_accumulation": 840}
        error, owner = None, None
        try:
            owner = installer.build(native, private, object(), registry, SimpleNamespace(Scope=Scope), 2, "candidate")
            owner.set_step(1, 0, "d" * 64, "e" * 64, 417)
            value = owner.finish(case != "incomplete")
            check(case + " honest new-body inverse label", not value["qualification"]["numerical"] and value["candidate_backward_is_new_body"])
        except BaseException as exc:
            error = exc
        check(case + " registry and native/private class restored", registry.current is original
              and native._ReleasedInputsBackward.backward is native_backward
              and private._ReleasedInputsBackward.backward is private_backward)
        if case in ("complete", "incomplete"):
            check(case + " successful close", error is None and not value["cleanup_errors"])
        else:
            check(case + " failure cannot qualify", error is not None)
        if case in ("scope_constructor", "partial_register", "double_failure"):
            check(case + " constructor primary retained", error is primary)
        if case == "double_failure":
            check("constructor secondary attached to primary", any("rollback failure" in note for note in error.__notes__))
        outcomes.append({"case": case, "pass": True, "events": [str(event) for event in events]})
    return outcomes


def namespace_check(entry):
    prior_path = HERE / "sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py"
    node = next(n for n in ast.parse(data(prior_path)) .body if isinstance(n, ast.FunctionDef) and n.name == "main")
    prior_ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(prior_path), "exec"), prior_ns)
    prior = SimpleNamespace(main=prior_ns["main"], ROOT=entry.ROOT, HERE=HERE)
    routed_main = entry.route_main_source(inspect.getsource(prior.main))
    outer = entry.raw_outer_source(inspect.getsource(entry.original.run))
    test_outer = outer.replace("    globals_['main']()\n", "    return globals_\n", 1)
    check("namespace proof changes sole final heavy invocation", test_outer.replace("    return globals_\n", "    globals_['main']()\n", 1) == outer)
    saved = sys.modules.get("qat_bf16_recomputed_policy_v1")
    sys.modules["qat_bf16_recomputed_policy_v1"] = ModuleType("qat_bf16_recomputed_policy_v1")
    try:
        scope = {**vars(entry.original), **vars(entry), "admission": lambda _: {"earned_initializer_state_proof": {}},
            "read": lambda _: {"token": "source_only_proof"}, "write": lambda *args: None, "load_prior": lambda: prior,
            "initializer_only_source": lambda source: entry.training_source(source, "candidate"),
            "_raw_route_init": entry.raw_route_init, "_raw_route_context": entry.raw_route_context,
            "_raw_frozen_weight_flag": entry.raw_frozen_weight_flag, "_raw_enable_host_input_cache": entry.raw_enable_host_input_cache,
            "_raw_init_memory_finish": entry.raw_init_memory_finish, "_raw_training_ready": entry.raw_training_ready,
            "_strict_training_step": entry.strict_training_step,
            "ctypes": SimpleNamespace(CDLL=lambda _: SimpleNamespace(prctl=lambda *args: 0)),
            "os": SimpleNamespace(getppid=lambda: 10, getpid=lambda: 11, getpgrp=lambda: 12, environ={"LOCAL_RANK": "2"})}
        exec(compile(test_outer, str(entry.ENTRY) + ":outer_namespace_proof", "exec"), scope)
        globals_ = scope["run"]("candidate", HERE)
        nodes = [n for n in ast.parse(routed_main).body[0].body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "namespace" or isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
            and t.value.id == "namespace" for t in n.targets) or isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute) and isinstance(n.value.func.value, ast.Name)
            and n.value.func.value.id == "namespace" and n.value.func.attr == "update"]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(entry.ENTRY) + ":inner_namespace_proof", "exec"), globals_)
        ns = globals_["namespace"]
        check("actual outer/inner first-step and ready callable identity", ns["_strict_training_step"] is entry.strict_training_step
              and ns["_raw_training_ready"] is entry.raw_training_ready and ns["_row_only_init_policy"] is globals_["_row_only_init_policy"])
    finally:
        if saved is None:
            sys.modules.pop("qat_bf16_recomputed_policy_v1", None)
        else:
            sys.modules["qat_bf16_recomputed_policy_v1"] = saved


def grouped_receipt_cases(entry, retained_v1):
    """Execute the actual context function with tiny ownership/receipt spies."""
    cases, normal_receipts = [], {}
    for implementation, module in (("v1", retained_v1), ("v2", entry)):
        for case in (("clean",) if implementation == "v1" else
                     ("clean", "training_only", "combined", "cleanup_only", "stderr_failure", "notes_failure")):
            receipts, stderr = [], io.StringIO()
            class NoNotesError(ValueError):
                def add_note(self, note):
                    raise OSError("note_secondary")
            primary = NoNotesError("training_primary") if case == "notes_failure" else ValueError("training_primary")
            secondary = OSError("receipt_write_secondary")
            @contextmanager
            def route_context(*args):
                yield object()
            @contextmanager
            def training_binding(*args):
                yield ({"frozen_binding": True}, object())
            def receipt_write(path, value):
                receipts.append((str(path), value))
                if case in ("combined", "cleanup_only", "stderr_failure", "notes_failure"):
                    raise secondary
            saved = module.base.load_helper, module.load, module.write, module.sha
            module.base.load_helper = lambda: SimpleNamespace(route_context=route_context)
            module.load = lambda *args: SimpleNamespace(training_binding=training_binding)
            module.write, module.sha = receipt_write, lambda _: "f" * 64
            class BrokenStderr:
                def write(self, message):
                    raise OSError("stderr_secondary")
            error = None
            try:
                with redirect_stderr(BrokenStderr() if case == "stderr_failure" else stderr):
                    try:
                        with module._original_raw_route_context(object(), HERE, 2, "candidate", {"phase": "training"}):
                            module.ACTIVE["training_ready"] = True
                            if case in ("training_only", "combined", "stderr_failure", "notes_failure"):
                                raise primary
                    except BaseException as exc:
                        error = exc
                check(implementation + " " + case + " clears owned active context", not module.ACTIVE)
                if case == "clean":
                    check(implementation + " clean completed unchanged receipt", error is None and len(receipts) == 1
                          and receipts[0][1]["completed"] is True)
                    normal_receipts[implementation] = receipts
                elif case == "cleanup_only":
                    check("receipt cleanup failure alone fails C1", error is secondary)
                else:
                    check(case + " rethrows identical training primary", error is primary and receipts[0][1]["completed"] is False)
                    if case in ("combined", "stderr_failure"):
                        check(case + " attaches retained receipt secondary", any("receipt_write_secondary" in note for note in primary.__notes__))
                    if case in ("combined", "notes_failure"):
                        check(case + " bounded fallback stderr retains secondary", "Grouped receipt cleanup secondary:" in stderr.getvalue()
                              and len(stderr.getvalue()) <= 8192)
                cases.append({"implementation": implementation, "case": case, "pass": True,
                    "raised_type": type(error).__name__ if error else None,
                    "primary_identity_preserved": error is primary, "completed_receipt": receipts[0][1]["completed"],
                    "primary_notes": getattr(primary, "__notes__", []), "stderr": stderr.getvalue()})
            finally:
                module.base.load_helper, module.load, module.write, module.sha = saved
                module.ACTIVE.clear()
    check("V2 successful grouped receipt byte-data unchanged from V1", normal_receipts["v1"] == normal_receipts["v2"])
    return cases


def verify_preparation():
    """In-memory schema negatives; no actual AP/MF is created or admitted."""
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (80, 90))
    entry = load(HERE / (PREFIX + "entry-v2.py"), "source_only_preparation_schema_entry")
    prep = record(entry.PREP)
    check("held candidate-only explicit limits", prep["default_off"] and not prep["dispatch_allowed"]
          and not prep["GPU_ready"] and prep["endpoint_updates"] == {"candidate": 6}
          and set(prep["worker_arguments_by_arm"]) == {"candidate"}
          and prep["budget"]["queue_seconds"] == 720)
    for suffix in ("entry-v2.py", "controller-v2.py", "installer-v1.py", "source-proof-v2.py", "source-proof-v2.json"):
        ref = pin(HERE / (PREFIX + suffix))
        check("actual owned source pin " + suffix, prep["source_sha256"][ref["path"]] == ref["sha256"])
    old_ap = record(HERE / "sft31-current-raw-resident-original6-training-resume-20261009-admitted-plan-v1.json")
    root = dict(old_ap["root_source_admission"])
    root.update(source_review_passed=True, replica32_cost_screen_passed=True,
        reviewed_source_sha256={str(entry.ENTRY): pin(entry.ENTRY)["sha256"],
                                str(entry.STRICT_HELPER): pin(entry.STRICT_HELPER)["sha256"]})
    plan = json.loads(json.dumps(prep))
    plan.update(default_off=False, dispatch_allowed=True, root_source_admission=root)
    refs = [root["one_gate_prerequisite"], root["init_memory_prerequisite"]]
    plan["source_sha256"] = {**prep["source_sha256"], str(entry.PREP): pin(entry.PREP)["sha256"],
        root["path"]: root["sha256"], **{ref["path"]: ref["sha256"] for ref in refs}}
    real_read, real_sha = entry.read, entry.sha
    # The inherited251-source registry is retained, never bulk rehashed here.
    entry.sha = lambda path: plan["source_sha256"].get(str(path), "unused-proof-pin")
    entry.read = lambda path: prep if str(path) == str(entry.PREP) else plan if str(path) == str(entry.AP) else record(path)
    try:
        check("protected admission schema positive in memory only", entry.admission(entry.AP) is plan)
        for field, value in (("endpoint_updates", {"control": 6, "candidate": 6}),
            ("worker_arguments_by_arm", {}), ("phase", "init_only"), ("budget", {})):
            saved = plan[field]
            plan[field] = value
            try:
                entry.admission(entry.AP)
            except (RuntimeError, ValueError):
                check("protected admission rejects changed " + field, True)
            else:
                raise AssertionError("accepted changed " + field)
            plan[field] = saved
        root["replica32_cost_screen_passed"] = False
        try:
            entry.admission(entry.AP)
        except (RuntimeError, ValueError):
            check("schema rejects missing actual favorable replica screen", True)
        else:
            raise AssertionError("accepted missing screen")
        root["replica32_cost_screen_passed"] = True
    finally:
        entry.read, entry.sha = real_read, real_sha
    queue = load(HERE.parent / "gpu_queue.py", "source_only_replica_schema_queue")
    mf = dict(prep["future_queue_schema"])
    mf["source_sha256"] = {**plan["source_sha256"], str(entry.AP): "0" * 64}
    check("future queue schema validates without AP/MF or bulk hash", queue.validate(mf, verify_sources=False) is mf)
    check("one output placeholder and exact controller argv", mf["command"] == prep["held_commands"]["controller"]
          and mf["command"][-2:] == ["--output", "{output}"] and mf["command"].count("{output}") == 1)
    check("no framework imported in schema proof", not any(m in sys.modules for m in ("torch", "numpy", "transformers", "safetensors")))
    print(json.dumps({"status": "PASS_HELD_PREPARATION_AND_IN_MEMORY_AP_MF_SCHEMA_NEGATIVES",
        "checks": len(CHECKS), "actual_AP_MF_created_admitted_or_enqueued": False,
        "inherited_source_registry_rehashed": False, "framework_GPU_tensor_payload_calls": 0,
        "source_metadata_bytes": sum(READS.values())}))


def main():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (80, 90))
    check("CPU46 one thread empty CUDA visibility", os.sched_getaffinity(0) == {46}
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ.get(k) == "1"
          for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")))
    entry = load(HERE / (PREFIX + "entry-v2.py"), "source_only_replica_original6_entry")
    old = load(HERE / (OLD + "entry-v1.py"), "source_only_retained_strict6_entry")
    installer = load(entry.STRICT_HELPER, "source_only_replica_original6_installer")
    controller = load(HERE / (PREFIX + "controller-v2.py"), "source_only_replica_original6_controller")
    retained_v1 = load(HERE / (PREFIX + "entry-v1.py"), "source_only_rejected_replica_original6_v1")
    correction_inverse = whole_inverse(data(retained_v1.__file__).decode(), data(entry.__file__).decode())
    context_cases = grouped_receipt_cases(entry, retained_v1)
    source_pins = [pin(p) for p in (Path(__file__), Path(entry.__file__), Path(controller.__file__),
        entry.STRICT_HELPER, installer.BASE, installer.base.CANDIDATE, installer.base.HELPER)]
    entry_inverse = whole_inverse(data(old.__file__).decode(), data(entry.__file__).decode())
    finish_before, finish_after = installer.finish_source()
    check("new constructor/install exact immutable source code", installer.build.__code__.co_code == installer.base.build.__code__.co_code
          and installer.install.__code__.co_code == installer.base.install.__code__.co_code)
    check("private subclass leaves old owner unchanged", installer.OwnedDispatch is not installer.base.OwnedDispatch
          and installer.base.OwnedDispatch.finish.__code__.co_code != installer.OwnedDispatch.finish.__code__.co_code)
    selected = data(HERE / "sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py").decode()
    source = entry.training_source(selected, "candidate")
    check("entire original strict6 candidate tensor-training source unchanged", source == old.training_source(selected, "candidate"))
    check("original training AST observer-free", bool(ast.parse(source)) and "_diagnostic_install" not in source and "q59" not in source)
    namespace_check(entry)
    cases = installer_cases(installer)
    fixture_path = HERE / "sft-quality-preparation-v1/sft_31b_short_varying_quality_v1.json"
    fixture = record(fixture_path)
    counts = []
    for rank in range(6):
        lengths = [len(batch["examples"][rank]["input_ids"]) for batch in fixture["batches"]]
        chunks = [(n + 1023) // 1024 for n in lengths]
        check("actual schedule rank%d six two-query-chunk cases" % rank, len(chunks) == 6 and chunks == [2] * 6)
        counts.append({"rank": rank, "tokens_by_productive_batch": lengths, "query_chunks": chunks,
            "warmup_regions": 60 * chunks[0], "productive_regions": 60 * sum(chunks),
            "complete_backward_calls": 60 * 7, "False5_complete_backward_returns": 60 * 7,
            "regions_restored_before_CPU_accumulation": 60 * (chunks[0] + sum(chunks))})
    generated = controller.controller_source()
    check("single candidate diagnostic protected controller and output/argv guards", all(s in generated for s in (
        "for mode in ('candidate',):", "job['kind']=='diagnostic'", "job['diagnostic_timing'] is True",
        "job['gpus']==list(range(6))", "job['timeout_seconds']==720", "<=208*2**30", "<=630", "<=690",
        PREFIX + "entry-v2.py", "replica-original6-backward-rank", "launch['command']==expected", "job['source_sha256']")))
    check("controller exact inverse retained", whole_inverse(controller.prior.controller_source(), generated) is not None)
    defaults = []
    for suffix in ("installer-v1.py", "entry-v2.py", "controller-v2.py"):
        completed = subprocess.run([sys.executable, str(HERE / (PREFIX + suffix))], capture_output=True, text=True, timeout=10)
        check(suffix + " default-off CLI", completed.returncode == 0 and json.loads(completed.stdout) ==
              {"default_off": True, "framework_imports": 0, "GPU_calls": 0})
        defaults.append({"source": suffix, "exit_code": completed.returncode})
    closed, paired, receipt = [record(HERE / (F + suffix)) for suffix in (
        "closed-readout-v1.json", "paired-reader-result-v1.json", "paired-reader-actual-receipt-v1.json")]
    check("actual closed source/registry/Adam1 and independent values mandatory", closed["closure_passed"]
          and closed["actual_CUDA_fixture_eligible"] and all(closed["gates"].values())
          and len(closed["per_rank"]) == 6 and len(paired["metrics"]) == 28
          and all(v["finite"] and v["unequal_BF16_coordinates"] == 0 for v in paired["metrics"].values())
          and all(v is False for v in paired["qualification"].values()) and receipt["exit_code"] == 0
          and receipt["output"] == pin(HERE / (F + "paired-reader-result-v1.json")))
    check("no framework imported", not any(m in sys.modules for m in ("torch", "numpy", "triton", "transformers", "safetensors", "vllm")))
    # Account for every imported local source; no inherited251-source bulk rehash.
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and str(Path(path).resolve()).startswith(str(entry.ROOT)) and str(path).endswith(".py"):
            pin(path)
    result = {"status": "PASS_SOURCE_ONLY_ORIGINAL6_REPLICA_COUNTS_INVERSES_NAMESPACES_AND_CLEANUP",
        "checks": CHECKS, "source_pins": source_pins, "entry_predecessor": pin(old.__file__),
        "entry_byte_inverse": entry_inverse, "v1_predecessor": pin(retained_v1.__file__),
        "v2_correction_byte_inverse": correction_inverse, "grouped_receipt_cleanup_cases": context_cases,
        "finish_seams": installer.FINISH_SEAMS,
        "constructor_install_source_unchanged": True, "lifecycle_cases": cases,
        "actual_six_rank_count_cases": counts, "default_off_CLI_cases": defaults,
        "generated_training_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "generated_controller_sha256": hashlib.sha256(generated.encode()).hexdigest(),
        "CPU": 46, "math_threads": 1, "AS_limit_bytes": 512 * 2**20, "wall_limit_seconds": 90,
        "unique_explicit_source_metadata_bytes": sum(READS.values()), "read_ledger": READS,
        "framework_GPU_tensor_payload_calls": 0, "elapsed_seconds": time.monotonic() - started,
        "scope": "Stdlib source/lifecycle spies and actual context receipt failure paths only. Retained actual CPU constructor and CUDA update1 evidence reused; no new tensors, actual CUDA, original6 trajectory, numerical or pilot qualification.",
        "qualification": {k: False for k in ("numerical", "pilot", "performance", "broader_quality", "hardware_limit")}}
    process_status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    result["peak_RSS_bytes"] = int(process_status["VmHWM"].split()[0]) * 1024
    result["inherited_exec_rusage_maxrss_bytes_diagnostic"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    check("bounded runtime and RSS: " + str(result["peak_RSS_bytes"]), result["elapsed_seconds"] < 90
          and result["peak_RSS_bytes"] < 512 * 2**20)
    out = HERE / (PREFIX + "source-proof-v2.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": len(CHECKS), "elapsed_seconds": result["elapsed_seconds"], "result": str(out)}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-preparation"]:
        verify_preparation()
    else:
        main()
