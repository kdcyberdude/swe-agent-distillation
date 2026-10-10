"""Default-off retained-global manual centered-BF16 diagnostic; stdlib at load."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-attention-centered-BF16-global-resume-20261010-"
LOCAL = HERE / "sft31-current-attention-BF16-local-resume-20261010-worker-v1.py"
CANDIDATE = HERE / (PREFIX + "candidate-v1.py")
WORKSPACE = ":4096:8"
EXPECTED_LEDGER = dict(forward_mm=48, backward_mm=576, FP32_output_mm=624,
    BF16_input_mm=624, analytic_one_key_rows=64, KV_group_adds=224, outer_KV_adds=32)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def flags(torch):
    return [torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]

def restore_flags(torch, wanted):
    # Attempt every restoration; caller preserves the primary operation error.
    errors = []
    setters = [lambda: torch.use_deterministic_algorithms(wanted[0], warn_only=wanted[1])]
    matmul = torch.backends.cuda.matmul
    setters += [lambda key=key, value=value: setattr(matmul, key, value) for key, value in zip(
        ("allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"), wanted[2:])]
    for setter in setters:
        try:
            setter()
        except BaseException as error:
            errors.append(dict(type=type(error).__name__, message=str(error)))
    return errors

class ManualScope:
    """Owned manual phases: no inherited SDPA instrumentation or global patch."""
    def __init__(self, backend, torch, *, rank, mode):
        require(rank in (0, 3) and mode == "candidate", "Exact manual operation card/cohort")
        require(flags(torch) == [False] * 5 and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == WORKSPACE,
            "Manual entry False5 and prelaunch cuBLAS workspace")
        require(getattr(backend, "_scope", None) is None, "One private manual scope")
        self.backend, self.torch = backend, torch
        self.environment = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        self.active = None
        self.step = 0
        self.completed = dict(forward=0, backward=0)
        self.regions = dict(warmup=0, productive=0)
        self.restored = 0
        self.secondary_errors = []
        self.finished = False
        backend._scope = self

    def set_step(self, step, microstep, batch, initial, tokens):
        require(self.active is None and step == 1 and microstep == 0 and tokens == 417
            and len(batch) == len(initial) == 64, "Exact retained operation step boundary")
        self.step = step

    @contextmanager
    def region(self, phase):
        require(not self.finished and self.active is None and phase in self.completed
            and flags(self.torch) == [False] * 5
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == self.environment,
            "Manual phase entry and immutable workspace")
        self.active = phase
        primary = None
        try:
            self.torch.use_deterministic_algorithms(True, warn_only=False)
            matmul = self.torch.backends.cuda.matmul
            matmul.allow_tf32 = False
            matmul.allow_bf16_reduced_precision_reduction = False
            matmul.allow_fp16_reduced_precision_reduction = False
            require(flags(self.torch) == [True, False, False, False, False],
                "Actual deterministic manual phase; TF32/BF16/FP16 reduced reductions false")
            yield
            require(flags(self.torch) == [True, False, False, False, False],
                "Manual arithmetic kept scoped flag contract")
            self.completed[phase] += 1
        except BaseException as error:
            primary = error
            raise
        finally:
            errors = restore_flags(self.torch, [False] * 5)
            self.secondary_errors.extend(dict(stage=phase + "_flag_restore", **e) for e in errors)
            restored = not errors and flags(self.torch) == [False] * 5
            if restored:
                self.restored += 1
            self.regions["productive" if self.step else "warmup"] += 1
            self.active = None
            if not restored and primary is None:
                raise RuntimeError("Manual phase flag restoration failed")

    def finish(self, complete):
        require(self.active is None, "No live manual phase at finish")
        self.finished = True
        report = dict(complete_forward_calls=self.completed["forward"],
            complete_backward_calls=self.completed["backward"],
            strict_region_counts=dict(self.regions), regions_restored_before_return=self.restored,
            flags_final=flags(self.torch), secondary_errors=list(self.secondary_errors),
            CUBLAS_environment_unchanged=os.environ.get("CUBLAS_WORKSPACE_CONFIG") == self.environment,
            direct_manual_scope=True, inherited_SDPA_scope=False)
        if complete:
            require(self.completed == dict(forward=2, backward=2)
                and self.regions == dict(warmup=2, productive=2) and self.restored == 4
                and not self.secondary_errors and report["flags_final"] == [False] * 5
                and report["CUBLAS_environment_unchanged"]
                and self.backend._manual_ledger == EXPECTED_LEDGER,
                "Actual two complete manual operations, 624 BF16 mm/FP32 outputs and restoration")
        return report

def private_backend(native, precision):
    require(precision == "BF16", "Only new manual BF16 cohort; no fresh controls")
    # Framework object is supplied by admitted runner, never imported here.
    core = load(CANDIDATE, "owned_centered_BF16_core").create(_runtime_torch, enabled=True)
    return SimpleNamespace(forward=core.forward, vjp=core.vjp, _manual_ledger=core.ledger, _scope=None)

def validate_manual_meta(meta):
    require(meta["completed"] and meta["kind"] == "global" and meta["groups"] == 8
        and meta["window"] is None and meta["mask_window"] is None
        and meta["mask_length"] == 1924 and meta["module_is_causal"] is True
        and meta["caller_scalars"] == {"dropout": 0.0, "scaling": 1.0, "sliding_window": None}
        and meta["query_chunk"] == 1024, "Exact original global mask/scale/GQA/query chunks")

OP_SEAMS = (
    ("needs_grad=True", "needs_grad=False", 1),
    ("    require(all(bool(torch.isfinite(t).all()) for t in result.values()), 'Finite complete operation outputs')",
     "    require(all(bool(torch.isfinite(t).all()) for t in result.values()), 'Finite complete operation outputs')\n"
     "    require(all(t.dtype == torch.bfloat16 and t.device == q.device and tuple(t.shape) == tuple(meta['tensors'][name]['shape']) for name, t in result.items()), 'Exact manual BF16 CUDA output/gradient geometry')", 1),
    ("    module = SimpleNamespace(is_causal=meta['module_is_causal'], sliding_window=meta['window'],\n"
     "                             num_key_value_groups=meta['groups'])\n"
     "    mask = backend.TrainingMask(meta['mask_length'], meta['mask_window'])\n",
     "    validate_manual_meta(meta)\n", 1),
    ("    with torch.autograd.graph.save_on_cpu(pin_memory=False):\n"
     "        output = backend.tiled_attention_forward(module, q, k, v, mask, **meta['caller_scalars'])[0]\n"
     "    gradients = torch.autograd.grad(output, (q, k, v), incoming)\n",
     "    with backend._scope.region('forward'):\n"
     "        output = backend.forward(q, k, v)\n"
     "    with backend._scope.region('backward'):\n"
     "        gradients = backend.vjp(q, k, v, incoming)\n", 1),
)

def transform(source, seams):
    changed = source
    for before, after, count in seams:
        require(changed.count(before) == count, "One exact manual source seam")
        changed = changed.replace(before, after)
    inverse = changed
    for before, after, count in reversed(seams):
        require(inverse.count(after) == count, "Exact manual source inverse")
        inverse = inverse.replace(after, before)
    require(inverse == source, "Whole retained source inverse")
    return changed

def manual_operation(base, torch):
    source = transform(inspect.getsource(base.implementation), OP_SEAMS)
    namespace = {**vars(base), "validate_manual_meta": validate_manual_meta}
    exec(compile(source, str(Path(__file__)) + ":direct_manual_operation", "exec"), namespace)
    owned = SimpleNamespace(**vars(base))
    owned.implementation = namespace["implementation"]
    owned._manual_source = source
    return owned

def manual_profile(base, torch):
    before = ("    with backend._scope.region('forward'):\n"
        "        output = backend.forward(q, k, v)\n"
        "    with backend._scope.region('backward'):\n"
        "        gradients = backend.vjp(q, k, v, incoming)\n")
    after = ("    with torch.profiler.record_function('attention_forward'), backend._scope.region('forward'):\n"
        "        output = backend.forward(q, k, v)\n"
        "        torch.cuda.synchronize()\n"
        "    with torch.profiler.record_function('attention_backward'), backend._scope.region('backward'):\n"
        "        gradients = backend.vjp(q, k, v, incoming)\n"
        "        torch.cuda.synchronize()\n")
    source = transform(base._manual_source, ((before, after, 1),))
    namespace = {**vars(base), "validate_manual_meta": validate_manual_meta}
    exec(compile(source, str(Path(__file__)) + ":direct_manual_profile", "exec"), namespace)
    return namespace["implementation"]

def admission(path, output):
    plan = json.loads(path.read_text())
    card = plan["GPU"]["index"]
    require(card in (0, 3) and path.resolve() == HERE / (PREFIX + f"admitted-runner-gpu{card}-v1.json"),
        "Exact root-owned manual admission path")
    prep = json.loads((HERE / (PREFIX + f"prepare-runner-gpu{card}-v1.json")).read_text())
    require(prep["default_off"] and not prep["dispatch_allowed"]
        and not plan["default_off"] and plan["dispatch_allowed"]
        and set(plan) == set(prep) | {"root_source_admission"}
        and all(plan[k] == v for k, v in prep.items() if k not in ("default_off", "dispatch_allowed")),
        "Protected source/policy/workspace/resource preparation")
    require(output.resolve() == ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / plan["job_label"] / "worker",
        "Exact fresh centered-owned output")
    require(plan["precision_variants"] == ["BF16"] and plan["full_operations"] == 2
        and plan["metadata"].keys() == {"global"} and plan["CUBLAS_WORKSPACE_CONFIG"] == WORKSPACE,
        "Two global operations and declared prelaunch workspace only")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Exact runner source/metadata pin: " + name)
    review = plan["root_source_admission"]
    require(sha(review["path"]) == review["sha256"]
        and json.loads(Path(review["path"]).read_text())["source_review_passed"], "Actual root manual review")
    producer = json.loads(Path(plan["retained_reference_producer"]["path"]).read_text())
    require(producer["owned_allocator_cleanup_pass"] and producer["numerical_qualified"] is False
        and next(c["reference"] for c in producer["cases"] if c["kind"] == "global") == plan["retained_references"]["global"],
        "Exact retained independent FP32 reference producer; historical holds")
    original = json.loads(Path(plan["original_reference_AP"]["path"]).read_text())
    require(original["capture_join"]["metadata"]["global"] == plan["metadata"]["global"]
        and original["numerical_policy"] == plan["reference_numerical_policy"],
        "Original represented-input/mask/scalars/reference-policy join")
    provenance = json.loads(Path(plan["capture_provenance"]["path"]).read_text())
    require(provenance["capture_provenance_passed"] and provenance["root_capture_review_eligible"],
        "Actual closed original capture")
    return plan

# Preserve admitted fixture/hash/metrics/profile/resource/failure cleanup code.
require(sha(LOCAL) == "4169a4a5f90bcc16e551b35c7d7abbb5c0b5f2c95bbf9c582eaadf6b0b4dc11d",
    "Frozen local scalar/profile scaffold")
require(sha(CANDIDATE) == "66c6a508fc2287390a1063c6da097b294feb8003294fafa560c73b7d90639dfa",
    "Frozen centered math candidate")
local = load(LOCAL, "retained_local_BF16_scaffold")
original_run = local.rendered_run
RUN_SEAMS = (
    ("and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None, 'Actual GPU3/CUBLASNone inherited lease')",
     "and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == plan['CUBLAS_WORKSPACE_CONFIG'], 'Exact prelaunch GPU UUID/workspace inherited lease')", 1),
    ("        sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))\n"
     "        import gemma_tiled_efficient_training_v8 as native\n"
     "        strict = load(plan['strict_helper']['path'], 'owned_head_strict_helper')",
     "        native = None\n"
     "        strict = SimpleNamespace(flags=flags, Scope=ManualScope)\n"
     "        global _runtime_torch\n"
     "        _runtime_torch = torch", 1),
    ("        phase_impl = profile.profiled_implementation(base, torch)",
     "        base = manual_operation(base, torch)\n"
     "        phase_impl = manual_profile(base, torch)", 1),
    ("                    require(all(entry['strict_scope'].get(k) == v for k, v in plan['actual_BF16_strict_runtime_guard_required'].items()), 'Actual two-operation strict counts/flags/descriptor restoration')\n"
     "                    require(backend._precision_ledger == {'forward_SDPA_BF16_calls': 16, 'nested_SDPA_BF16_calls': 4, 'incoming_VJP_BF16_hooks': 4}, 'Actual BF16 operands/output/incoming VJP and both complete-operation counts')\n"
     "                    entry['actual_SDPA_dtype_ledger'] = dict(backend._precision_ledger)",
     "                    require(all(entry['strict_scope'].get(k) == v for k, v in plan['actual_manual_runtime_guard_required'].items()), 'Actual direct manual phases/flags/restoration')\n"
     "                    require(backend._manual_ledger == EXPECTED_LEDGER, 'Actual manual BF16 inputs/FP32 outputs and 624 mm for two operations')\n"
     "                    entry['actual_manual_dtype_ledger'] = dict(backend._manual_ledger)", 1),
    ("entry['outer_forward_entry_code_preserved'] = backend.tiled_attention_forward.__code__ is native.tiled_attention_forward.__code__",
     "entry['outer_forward_entry_code_preserved'] = False", 1),
    ("ACTUAL_LOCAL_BF16_PRECISION_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD",
     "ACTUAL_GLOBAL_CENTERED_BF16_MANUAL_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD", 1),
    ("Retained operation save_on_cpu differs from current resident training; timing is diagnostic only.",
     "Manual operation has no autograd/save_on_cpu or staging; timing is diagnostic only.", 1),
    ("Original causal mask/scales/chunks, forward head grouping and reverse outer FP32 KV sums retained.",
     "Original causal mask/scale/query chunks retained; ascending global GQA and reverse FP32 KV sums are a new arithmetic cohort.", 1),
    ("                scope.finish(False)",
     "                failed_scope = scope.finish(False)\n"
     "                report['failed_manual_scope'] = failed_scope\n"
     "                errors.extend(scope.secondary_errors)", 1),
    ("dict(head_chunk=32, precision=precision, unprofiled_host_seconds_diagnostic=unprofiled_seconds,",
     "dict(head_chunk=8, query_chunk=1024, implementation='manual_centered_BF16_mm', precision=precision, unprofiled_host_seconds_diagnostic=unprofiled_seconds,", 1),
    ("                torch.use_deterministic_algorithms(old_flags[0], warn_only=old_flags[1])\n"
     "                torch.backends.cuda.matmul.allow_tf32 = old_flags[2]\n"
     "                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old_flags[3]\n"
     "                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = old_flags[4]",
     "                restoration_errors = restore_flags(torch, old_flags)\n"
     "                errors.extend(dict(stage='flags', **e) for e in restoration_errors)", 1),
    ("output / 'BF16-precision-screen.json'", "output / 'centered-BF16-manual-screen.json'", 1),
    ("Local D256/groups2/window1024 represented BF16 QKV/gO", "Global D512/groups8/causal-only represented BF16 QKV/gO", 1),
)
rendered_run = transform(original_run, RUN_SEAMS)
namespace = {**local.namespace, "HERE": HERE, "ROOT": ROOT, "admission": admission,
    "private_backend": private_backend, "load": load, "flags": flags,
    "ManualScope": ManualScope, "restore_flags": restore_flags, "SimpleNamespace": SimpleNamespace, "EXPECTED_LEDGER": EXPECTED_LEDGER,
    "manual_operation": manual_operation, "manual_profile": manual_profile}
# private_backend receives the admitted framework via this exact global seam.
exec(compile(rendered_run, str(Path(__file__)) + ":direct_manual_runner", "exec"), namespace)
run = namespace["run"]
# Functions need the SAME runtime object, despite the compiled controller namespace.
def bound_backend(native, precision):
    global _runtime_torch
    _runtime_torch = namespace["_runtime_torch"]
    return private_backend(native, precision)
namespace["private_backend"] = bound_backend

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan and args.output, "Explicit root-admitted manual arguments")
        run(args.plan, args.output)
