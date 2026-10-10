"""Bounded descriptor/source stand-ins; no numerical, tensor or GPU operation."""
import ast
import builtins
from contextlib import contextmanager
import symtable
import hashlib
import importlib.util
import inspect
import json
import linecache
import os
from pathlib import Path
import resource
import sys
import textwrap
import time
from types import SimpleNamespace as NS

START = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-attention-BF16-local-resume-20261010-"
GLOBAL_PREFIX = "sft31-current-attention-BF16-resume-20261010-"
checks, sources = {}, {}
read_bytes = 0


def check(name, value):
    if not value:
        raise AssertionError(name)
    checks[name] = True


def read(path):
    global read_bytes
    path = Path(path)
    blob = path.read_bytes()
    read_bytes += len(blob)
    check("bounded_source_metadata_reads", read_bytes <= 32 * 2**20)
    sources[str(path.resolve())] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    return blob.decode()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidate_path = HERE / (PREFIX + "candidate-v1.py")
worker_path = HERE / (PREFIX + "worker-v1.py")
candidate_source, worker_source = read(candidate_path), read(worker_path)
wrapper = load(candidate_path, "scalar_BF16_candidate")
candidate = wrapper.implementation
v4_path = ROOT / "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v4.py"
v6_path = ROOT / "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v6.py"
v8_path = ROOT / "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py"
resident_path = HERE / "sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py"
v4, v6, v8, resident_source = (read(p) for p in (v4_path, v6_path, v8_path, resident_path))
check("exact_current_c98_resident", sources[str(resident_path)]["sha256"] == "c98d3405ad9ce8ed64850b63f8afffe7a7b4c131bfaebae8214ee225f3a5beef")
seed = json.loads(read(HERE / "sft31-current-attention-keysplit-resume-20261010-preparation-gpu0-v1.json"))
producer = json.loads(read(seed["retained_reference_producer"]["path"]))
reference_AP = json.loads(read(seed["original_reference_AP"]["path"]))
seed["metadata"] = {"local": reference_AP["capture_join"]["metadata"]["local"]}
seed["retained_references"] = {"local": next(c["reference"] for c in producer["cases"] if c["kind"] == "local")}
meta = json.loads(read(seed["metadata"]["local"]["path"]))
provenance = json.loads(read(seed["capture_provenance"]["path"]))
check("represented_reference_provenance_join",
      reference_AP["capture_join"]["metadata"]["local"] == seed["metadata"]["local"]
      and reference_AP["numerical_policy"] == seed["numerical_policy"]
      and producer["owned_allocator_cleanup_pass"] and producer["numerical_qualified"] is False
      and next(c["reference"] for c in producer["cases"] if c["kind"] == "local") == seed["retained_references"]["local"]
      and provenance["capture_provenance_passed"] and provenance["root_capture_review_eligible"])
check("local_exact_BF16_input_geometry_and_scalars",
      meta["tensors"]["Q"]["shape"] == [1, 32, 1924, 256]
      and meta["tensors"]["K"]["shape"] == meta["tensors"]["V"]["shape"] == [1, 16, 1924, 256]
      and meta["tensors"]["gO"]["shape"] == [1, 1924, 32, 256]
      and all(meta["tensors"][n]["dtype"] == "torch.bfloat16" for n in ("Q", "K", "V", "gO"))
      and meta["groups"] == 2 and meta["window"] == 1024 and meta["scaling"] == 1
      and meta["dropout"] == 0 and meta["mask_length"] == 1924
      and meta["mask_window"] == 1024 and meta["module_is_causal"] is True)
check("retained_fixture_reference_payloads_never_opened",
      not any(p.endswith((".safetensors", ".pt", ".npz", ".tar", ".gz")) for p in sources))


def function_source(source, name):
    nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise AssertionError("One exact method")
    node = nodes[0]
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return textwrap.dedent("".join(source.splitlines(True)[start-1:node.end_lineno]))


def make(source, name, namespace, tag):
    filename = str(HERE / (PREFIX + "proof-v1.py")) + ":descriptor:" + tag
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = dict(namespace)
    exec(compile(source, filename, "exec"), scope)
    fn = scope[name]
    return fn.__func__ if isinstance(fn, staticmethod) else fn


phase = {"grad": False}
class ScalarOutput:
    dtype = "bf16"
    def register_hook(self, hook):
        self.hook = hook
torch = NS(bfloat16="bf16", float32="fp32", bool="bool", is_grad_enabled=lambda: phase["grad"],
           nn=NS(functional=NS(scaled_dot_product_attention=lambda *args, **kwargs: ScalarOutput())))
attend_text = function_source(v4, "_attend")
fw_attend = make(attend_text, "_attend", {"torch": torch, "QUERY_HEAD_CHUNK": 8, "prior": NS(KV_HEAD_CHUNK=4)}, "forward_attend")
bw_attend = make(attend_text, "_attend", {"torch": torch, "QUERY_HEAD_CHUNK": 32, "prior": NS(KV_HEAD_CHUNK=32)}, "backward_attend")
fw_kernel, bw_kernel = NS(_attend=fw_attend), NS(_attend=bw_attend)
forward_text = function_source(v6, "forward")
backward_text = function_source(resident_source, "backward")
forward = make(forward_text, "forward", {"torch": torch, "previous": NS(prior=fw_kernel), "QUERY_CHUNK": 1024}, "forward")
backward = make(backward_text, "backward", {"torch": torch, "kernel": bw_kernel,
    "once_differentiable": lambda f: f, "QUERY_CHUNK": 1024, "BACKWARD_QUERY_HEAD_CHUNK": 32}, "backward")
cls = type("ScalarCurrentResident", (), {"forward": staticmethod(forward), "backward": staticmethod(backward)})
entry = make(function_source(v8, "tiled_attention_forward"), "tiled_attention_forward",
             {"_ReleasedInputsBackward": cls}, "entry")
resident = NS(torch=torch, kernel=bw_kernel, _ReleasedInputsBackward=cls,
              tiled_attention_forward=entry, BACKWARD_QUERY_HEAD_CHUNK=32, _gradient_return_stage="gpu",
              __file__=str(v8_path), _native_order_replica_body=True, once_differentiable=lambda f: f,
              _accumulator_device="gpu", _native_order_original_backward_source_sha256=hashlib.sha256(
                  textwrap.indent(function_source(v8, "backward"), "    ").encode()).hexdigest())
return_helper = make(function_source(v8, "_return_gradients"), "_return_gradients", {}, "original_return_helper")
resident.QUERY_CHUNK = 1024
resident._return_gradients = return_helper
backward.__globals__["_return_gradients"] = return_helper
before_fw, before_bw = dict(forward.__globals__), dict(backward.__globals__)
try:
    wrapper.create(resident)
    raise AssertionError("Default off")
except ValueError:
    checks["default_off"] = True
owned = wrapper.create(resident, enabled=True)
check("private_descriptor_assignment_native_unchanged",
      resident._ReleasedInputsBackward is cls and cls.forward is forward and cls.backward is backward
      and forward.__globals__ == before_fw and backward.__globals__ == before_bw
      and resident.kernel is bw_kernel and owned._ReleasedInputsBackward is not cls)
check("separate_original_forward8_backward32_head_grouping",
      owned._precision_forward_kernel._attend.__globals__["QUERY_HEAD_CHUNK"] == 8
      and owned.kernel._attend.__globals__["QUERY_HEAD_CHUNK"] == 32
      and owned._precision_forward_kernel is not owned.kernel)
check("single_bound_BF16_dtype_actual_private_descriptors",
      all(fn.__globals__["_attention_dtype"] == "bf16" for fn in
          (owned._ReleasedInputsBackward.forward, inspect.unwrap(owned._ReleasedInputsBackward.backward),
           owned.kernel._attend, owned._precision_forward_kernel._attend)))
for label, original, changed, seams in (
    ("attend", attend_text, inspect.getsource(owned.kernel._attend), candidate.ATTEND_SEAMS),
    ("forward", forward_text, inspect.getsource(owned._ReleasedInputsBackward.forward), candidate.FORWARD_SEAMS),
    ("backward", backward_text, inspect.getsource(inspect.unwrap(owned._ReleasedInputsBackward.backward)), candidate.BACKWARD_SEAMS)):
    expected = candidate.change(original, seams)
    check(label + "_exact_actual_source_inverse", textwrap.dedent(changed) == expected and ast.parse(expected) is not None)
    check(label + "_no_internal_FP32_copies", ".float()" not in changed and "float64" not in changed and ".double()" not in changed)
check("original_bool_mask_scales_and_SDPA_backend",
      "allowed &= k_positions > q_positions-window" in attend_text
      and "attn_mask=allowed[None, None], dropout_p=0.0, scale=scaling, is_causal=False" in attend_text
      and "SDPBackend.EFFICIENT_ATTENTION" in attend_text)
suffix = backward_text[backward_text.index("        grad_query[:, q_start:q_stop, start:end].copy_"):]
actual_backward_source = inspect.getsource(inspect.unwrap(owned._ReleasedInputsBackward.backward))
new_backward = textwrap.dedent(actual_backward_source)
check("original_outer_FP32_order_GPU_returns_and_release_unchanged",
      suffix == new_backward[new_backward.index("        grad_query[:, q_start:q_stop, start:end].copy_"):]
      and "dtype=torch.float32, device=key_device" in new_backward
      and ".cpu()" not in new_backward
      and "del query, key, value" in new_backward)
for fn, args in (
    (owned._ReleasedInputsBackward.forward, (None, NS(dtype="fp32"), NS(dtype="fp32"), NS(dtype="fp32"), None, None, 0, 1, True, None, {})),
    (owned._ReleasedInputsBackward.backward, (None, NS(dtype="fp32")))):
    try:
        fn(*args)
        raise AssertionError("BF16 contract guard")
    except ValueError:
        pass
check("FP32_represented_inputs_or_incoming_gradient_rejected", True)
proxy = owned.kernel._attend.__globals__["torch"].nn.functional.scaled_dot_product_attention
args = (NS(dtype="bf16"), NS(dtype="bf16"), NS(dtype="bf16"))
kwargs = {"attn_mask": NS(dtype="bool"), "dropout_p": 0, "is_causal": False, "scale": 1}
proxy(*args, **kwargs)
phase["grad"] = True
nested_output = proxy(*args, **kwargs)
gradient = NS(dtype="bf16")
check("actual_proxy_preserves_nested_incoming_gradient_identity", nested_output.hook(gradient) is gradient)
check("actual_SDPA_forward_nested_and_incoming_BF16_ledger",
      owned._precision_ledger == {"forward_SDPA_BF16_calls": 1, "nested_SDPA_BF16_calls": 1, "incoming_VJP_BF16_hooks": 1})
for bad_call in (
    lambda: proxy(NS(dtype="fp32"), args[1], args[2], **kwargs),
    lambda: nested_output.hook(NS(dtype="fp32"))):
    try:
        bad_call()
        raise AssertionError("Actual runtime dtype guard")
    except ValueError:
        pass
phase["grad"] = False
check("actual_SDPA_or_incoming_VJP_FP32_rejected", True)
check("outer_entry_code_identity_preserved_but_common_forward_changed",
      owned.tiled_attention_forward.__code__ is entry.__code__
      and owned._ReleasedInputsBackward.forward.__code__ is not forward.__code__)
# Inventory the exact helper import closure without importing frameworks.
for name in (
    "sft31-current-GPU-resident-backward-resume-20261010-worker-v1.py",
    "sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-worker-v1.py",
    "sft31-current-attention-native-order-replicas-resume-20261010-worker-v1.py",
    "sft31-current-attention-native-order-replicas-resume-20261010-candidate-v1.py",
    "sft31-current-attention-head-parallelism-resume-20261010-v1.py",
    "sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py",
    "sft31-current-attention8-qualified-fixture-resume-20261009-operation-v3.py",
    "sft31-current-attention-policy-cost-profile-resume-20261010-v2.py",
    "e2b_actor_density_v1.py"):
    path = HERE / name
    read(path)
    check("frozen_helper_pin_" + name, sources[str(path)]["sha256"] == seed["source_sha256"][str(path)])
for version in (1, 2, 3, 5, 7):
    path = ROOT / ("grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v" + str(version) + ".py")
    read(path)
    check("frozen_native_v" + str(version), sources[str(path)]["sha256"] == seed["source_sha256"][str(path)])
worker = load(worker_path, "source_only_BF16_worker")
check("retained_operation_runner_exact_inverse", worker.inverse == worker.original_run)
check("retained_operation_cleanup_strict_and_false5_seams_unchanged",
      worker.rendered_run.count("scope.finish(False)") == worker.original_run.count("scope.finish(False)") == 1
      and "strict.flags(torch) == [False] * 5" in worker.rendered_run
      and "with torch.autograd.graph.save_on_cpu" not in worker.rendered_run)
check("global_two_operation_60s_bounded_runner",
      "full_operations_completed=2" in worker.rendered_run and "signal.alarm(60)" in worker.rendered_run
      and "for precision in plan['precision_variants']" in worker.rendered_run)
check("strict_helper_can_inspect_actual_decorated_precision_backward",
      "@staticmethod\n" in new_backward and "@once_differentiable\n" in new_backward
      and new_backward.count("gradients = torch.autograd.grad(output, (q, k, v),") == 1)
check("no_new_synchronization_staging_padding_or_dtype_changes_outside_seams",
      "synchronize" not in candidate_source and ".cpu()" not in candidate_source and ".pad(" not in candidate_source)
strict = load(HERE / "sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py", "actual_strict_scalar_v2")
flag = {"deterministic": False, "warn": False}
def set_deterministic(value, *, warn_only=False):
    flag.update(deterministic=value, warn=warn_only)
torch.are_deterministic_algorithms_enabled = lambda: flag["deterministic"]
torch.is_deterministic_algorithms_warn_only_enabled = lambda: flag["warn"]
torch.use_deterministic_algorithms = set_deterministic
torch.backends = NS(cuda=NS(matmul=NS(allow_tf32=False, allow_bf16_reduced_precision_reduction=False,
                                      allow_fp16_reduced_precision_reduction=False)))
# Actual original instrument must accept the real inspected V2 method24/28.
instrumented = strict.instrument(actual_backward_source)
check("actual_original_strict_instrument_and_inverse_accept_V2_class_indent",
      actual_backward_source.count(strict.BEFORE) == 1
      and instrumented.replace(strict.AFTER, strict.BEFORE, 1) == actual_backward_source)
v1 = load(HERE / (GLOBAL_PREFIX + "candidate-v1.py"), "reproduce_frozen_V1_indent_failure")
failed = v1.create(resident, enabled=True)
failed_original = failed._ReleasedInputsBackward.backward
try:
    strict.Scope(failed, torch, rank=3, mode="candidate")
    raise AssertionError("Frozen V1 actual constructor must reproduce failure")
except RuntimeError as error:
    check("actual_V1_factory_Scope_reproduces_closed_primary_without_assignment",
          str(error) == "One exact original v8 nested grad seam"
          and failed._ReleasedInputsBackward.backward is failed_original and strict.flags(torch) == [False] * 5)
scope = strict.Scope(owned, torch, rank=3, mode="candidate")
original = scope.original
check("actual_strict_Scope_constructor_installs_owned_backward", owned._ReleasedInputsBackward.backward is scope.installed)
with scope.region():
    check("actual_strict_warm_region_flags", strict.flags(torch) == [True, False, False, False, False])
scope.set_step(1, 0, meta["batch_sha256"], meta["initial_adapter_sha256"], 417)
with scope.region():
    check("actual_strict_productive_region_flags", strict.flags(torch) == [True, False, False, False, False])
scope.backward_calls = scope.backward_returns = 2
receipt = scope.finish(True)
check("actual_strict_finish_restores_descriptor_flags_counts",
      owned._ReleasedInputsBackward.backward is original and receipt["class_backward_restored"]
      and receipt["flags_final"] == [False] * 5 and receipt["strict_region_counts"] == {"warmup": 1, "productive": 1}
      and receipt["secondary_errors"] == [])
scope = strict.Scope(owned, torch, rank=3, mode="candidate")
scope.finish(False)
check("actual_failed_operation_Scope_close_restores_original_descriptor",
      owned._ReleasedInputsBackward.backward is original and strict.flags(torch) == [False] * 5)
runtime_strict = worker.namespace["load"](
    HERE / "sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py",
    "owned_head_strict_helper")
runtime_scope = runtime_strict.Scope(owned, torch, rank=3, mode="candidate")
runtime_receipt = runtime_scope.finish(False)
check("actual_worker_transformed_strict_factory_constructs_and_restores_V2",
      runtime_receipt["class_backward_restored"] and runtime_receipt["flags_final"] == [False] * 5
      and runtime_receipt["source_inverse"]["native_v8_backward_body_unchanged"] is False
      and owned._ReleasedInputsBackward.backward is original)
check("V2_has_no_synthetic_FP32_tensor_pair_or_control_operation",
      "legacy_1e6_pair_diagnostic_only=None" in worker.rendered_run
      and worker.local_source.count('plan["precision_variants"] == ["BF16"]') == 1)

# Execute the actual frozen and worker-transformed strict factories; no tensor
# storage exists. The scalar descriptor covers the retained global geometry.
v2 = load(HERE / (GLOBAL_PREFIX + "candidate-v2.py"), "reproduce_frozen_V2_namespace_failure")
failed_v2 = v2.create(resident, enabled=True)
failed_v2_scope = runtime_strict.Scope(failed_v2, torch, rank=3, mode="candidate")
try:
    failed_v2._ReleasedInputsBackward.backward(None, NS(dtype="fp32"))
    raise AssertionError("Frozen V2 actual execution must reproduce failure")
except NameError as error:
    check("actual_V2_installed_backward_reproduces_missing_dtype_primary",
          str(error) == "name '_attention_dtype' is not defined")
failed_v2_receipt = failed_v2_scope.finish(False)
check("actual_V2_execution_failure_restores_flags_and_descriptor",
      failed_v2_receipt["class_backward_restored"] and failed_v2_receipt["flags_final"] == [False] * 5
      and failed_v2_receipt["complete_backward_calls"] == 1
      and failed_v2_receipt["False5_complete_backward_returns"] == 0)

descriptor_calls = {"copy": 0, "add": 0, "nested_grad": 0}
class ScalarTensor:
    def __init__(self, shape, dtype="bf16", device="cuda", hook=None, origin=None):
        self.shape, self.dtype, self.device, self.hook = tuple(shape), dtype, device, hook
        self.origin = origin
    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        dims, index = [], 0
        for entry in keys:
            if entry is None:
                dims.append(1)
            elif isinstance(entry, slice):
                dims.append(len(range(*entry.indices(self.shape[index])))); index += 1
            else:
                index += 1
        return ScalarTensor(dims + list(self.shape[index:]), self.dtype, self.device, self.hook, self.origin)
    def detach(self):
        return self
    def requires_grad_(self):
        return self
    def to(self, argument=None, *, dtype=None, device=None):
        if argument in ("bf16", "fp32", "bool"):
            dtype = argument
        elif argument is not None:
            device = argument
        return ScalarTensor(self.shape, self.dtype if dtype is None else dtype,
                            self.device if device is None else device, self.hook, self.origin)
    def repeat_interleave(self, times, dim):
        shape = list(self.shape); shape[dim] *= times
        return ScalarTensor(shape, self.dtype, self.device, self.hook)
    def transpose(self, first, second):
        shape = list(self.shape); shape[first], shape[second] = shape[second], shape[first]
        return ScalarTensor(shape, self.dtype, self.device, self.hook)
    def register_hook(self, hook):
        self.hook = hook
    def copy_(self, value):
        check("executed_original_query_copy_shape_dtype", self.shape == value.shape and self.dtype == value.dtype)
        descriptor_calls["copy"] += 1
        return self
    def add_(self, value):
        check("executed_original_outer_KV_add_shape_and_FP32_accumulator",
              self.shape == value.shape and self.dtype == "fp32" and value.dtype == "bf16")
        descriptor_calls["add"] += 1
        return self
    def __le__(self, other):
        return ScalarMask((other.shape[0], self.shape[1]), self.origin, other.origin,
                          lambda q,k: self.origin+k <= other.origin+q)
    def __sub__(self, value):
        return ScalarTensor(self.shape, self.dtype, self.device, origin=self.origin-value)
    def __gt__(self, other):
        return ScalarMask((other.shape[0], self.shape[1]), self.origin, other.origin,
                          lambda q,k: self.origin+k > other.origin+q)

class ScalarMask(ScalarTensor):
    def __init__(self, shape, key_origin, query_origin, allowed):
        super().__init__(shape, "bool")
        self.key_origin, self.query_origin, self.allowed = key_origin, query_origin, allowed
    def __iand__(self, other):
        previous = self.allowed
        self.allowed = lambda q,k: previous(q,k) and other.allowed(q,k)
        return self
    def __getitem__(self, key):
        shape = super().__getitem__(key).shape
        return ScalarMask(shape, self.key_origin, self.query_origin, self.allowed)

@contextmanager
def enable_grad():
    original_phase = phase["grad"]
    phase["grad"] = True
    try:
        yield
    finally:
        phase["grad"] = original_phase

def scalar_grad(output, operands, incoming):
    check("actual_installed_nested_grad_strict_flags_and_BF16_descriptor",
          strict.flags(torch) == [True, False, False, False, False] and phase["grad"]
          and incoming.dtype == "bf16" and incoming.shape == output.shape)
    descriptor_calls["nested_grad"] += 1
    check("actual_installed_nested_VJP_identity_hook", output.hook(incoming) is incoming)
    return tuple(ScalarTensor(t.shape, t.dtype, t.device) for t in operands)

def scalar_cat(pieces, dim):
    if len(pieces) == 1:
        return pieces[0]
    shape = list(pieces[0].shape); shape[dim] = sum(p.shape[dim] for p in pieces)
    return ScalarTensor(shape, pieces[0].dtype, pieces[0].device)

torch.empty_like = lambda t, **kw: ScalarTensor(t.shape, kw.get("dtype", t.dtype), kw.get("device", t.device))
torch.zeros_like = torch.empty_like
torch.enable_grad = enable_grad
torch.arange = lambda start, stop, **kw: ScalarTensor([stop-start], "int64", kw["device"], origin=start)
torch.cat = scalar_cat
torch.autograd = NS(grad=scalar_grad)
def scalar_SDPA(query, key, value, **kwargs):
    mask = kwargs["attn_mask"]
    q_count, k_count = mask.shape[-2:]
    check("actual_local_SDPA_boolean_mask_scalar_contract", mask.dtype == "bool"
          and kwargs["scale"] == 1 and kwargs["is_causal"] is False and kwargs["dropout_p"] == 0)
    for qi in (0, q_count-1):
        q_absolute = mask.query_origin + qi
        points = {0,k_count-1}
        for absolute in (q_absolute, q_absolute+1, q_absolute-1023, q_absolute-1024):
            ki = absolute-mask.key_origin
            if 0 <= ki < k_count:
                points.add(ki)
        for ki in points:
            k_absolute = mask.key_origin + ki
            check("actual_local_mask_causal_and_exact_window_boundary",
                  mask.allowed(qi,ki) == (k_absolute <= q_absolute and k_absolute > q_absolute-1024))
    return ScalarTensor(query.shape, query.dtype, query.device)
torch.nn.functional.scaled_dot_product_attention = scalar_SDPA
@contextmanager
def scalar_sdpa_kernel(**kwargs):
    check("original_explicit_efficient_SDPA_backend_descriptor", kwargs == {"backends": ["efficient"]})
    yield
for descriptor in (owned.kernel._attend, owned._precision_forward_kernel._attend):
    descriptor.__globals__.update(
        repeat_kv=lambda t, groups: t.repeat_interleave(groups, dim=1),
        sdpa_kernel=scalar_sdpa_kernel, SDPBackend=NS(EFFICIENT_ATTENTION="efficient"))
owned.kernel._attend(ScalarTensor([1,32,2,256]), ScalarTensor([1,16,1025,256]),
                     ScalarTensor([1,16,1025,256]), 1023, 0, 1024, 1)
check("actual_local_window_lower_boundary_probe_executed", True)
class ScalarTrainingMask:
    def __init__(self, length, window):
        self.length, self.window = length, window
owned._ReleasedInputsBackward.forward.__globals__["TrainingMask"] = ScalarTrainingMask
torch.empty = lambda shape, **kw: ScalarTensor(shape, kw["dtype"], kw["device"])
for key in owned._precision_ledger:
    owned._precision_ledger[key] = 0

def installed_globals(scope):
    actual_body = inspect.getclosurevars(scope.installed).nonlocals["candidate"]
    body_source = textwrap.dedent(strict.instrument(inspect.getsource(scope.original)))
    table = symtable.symtable(body_source, "<scalar_strict_binding>", "exec")
    function = next(t for t in table.get_children() if t.get_name() == "backward")
    dependencies = {s.get_name() for s in function.get_symbols() if s.is_global() and s.is_referenced()}
    dependencies -= set(vars(builtins))
    expected = {"torch", "kernel", "QUERY_CHUNK", "BACKWARD_QUERY_HEAD_CHUNK",
                "_attention_dtype", "_return_gradients", "_strict_attention_backward_region"}
    check("all_actual_Scope_compiled_backward_global_dependencies_enumerated", dependencies == expected)
    for name in dependencies - {"_strict_attention_backward_region"}:
        check("actual_Scope_compiled_binding_identity_" + name,
              name in vars(owned) and actual_body.__globals__[name] is vars(owned)[name]
              and scope.original.__globals__[name] is vars(owned)[name])
    region = actual_body.__globals__["_strict_attention_backward_region"]
    check("actual_Scope_compiled_region_bound_to_same_owner",
          region.__self__ is scope and region.__func__ is scope.region.__func__)
    check("actual_Scope_compiled_decorator_binding_identity",
          actual_body.__globals__["once_differentiable"] is owned.once_differentiable)
    return sorted(dependencies)

runtime_scope = runtime_strict.Scope(owned, torch, rank=3, mode="candidate")
dependency_names = installed_globals(runtime_scope)
try:
    owned._ReleasedInputsBackward.backward(None, NS(dtype="fp32"))
    raise AssertionError("Installed dtype guard must execute")
except ValueError as error:
    check("actual_Scope_installed_backward_executes_new_dtype_guard",
          str(error) == "Original represented BF16 incoming gradient required")
guard_receipt = runtime_scope.finish(False)
check("actual_installed_dtype_guard_failure_close_primary_preserved",
      guard_receipt["class_backward_restored"] and guard_receipt["flags_final"] == [False] * 5
      and guard_receipt["complete_backward_calls"] == 1 and guard_receipt["False5_complete_backward_returns"] == 0)

ctx = NS(saved_tensors=(ScalarTensor(meta["tensors"]["Q"]["shape"]),
                       ScalarTensor(meta["tensors"]["K"]["shape"]),
                       ScalarTensor(meta["tensors"]["V"]["shape"])),
         window=meta["window"], scaling=meta["scaling"])
incoming = ScalarTensor(meta["tensors"]["gO"]["shape"])
runtime_scope = runtime_strict.Scope(owned, torch, rank=3, mode="candidate")
installed_globals(runtime_scope)
for repetition in (0, 1):
    if repetition:
        runtime_scope.set_step(1, 0, meta["batch_sha256"], meta["initial_adapter_sha256"], 417)
    ctx.save_for_backward = lambda *inputs: setattr(ctx, "saved_tensors", inputs)
    forward_output = owned._ReleasedInputsBackward.forward(ctx, *ctx.saved_tensors,
        NS(is_causal=True, sliding_window=1024, num_key_value_groups=2),
        ScalarTrainingMask(1924,1024), 0, 1, True, None, {})
    check("actual_local_common_forward_executes_BF16_exact_geometry",
          forward_output.shape == tuple(meta["tensors"]["gO"]["shape"])
          and forward_output.dtype == "bf16" and forward_output.device == "cuda")
    output = owned._ReleasedInputsBackward.backward(ctx, incoming)
    check("actual_installed_backward_complete_descriptor_return",
          len(output) == 10 and all(t is None for t in output[3:])
          and [t.shape for t in output[:3]] == [t.shape for t in ctx.saved_tensors]
          and all(t.dtype == "bf16" and t.device == "cuda" for t in output[:3]))
executed_receipt = runtime_scope.finish(True)
check("actual_transformed_Scope_executed_two_complete_backwards_and_exact_count_restoration",
      executed_receipt["class_backward_restored"] and owned._ReleasedInputsBackward.backward is original
      and executed_receipt["flags_final"] == [False] * 5
      and executed_receipt["strict_region_counts"] == {"warmup": 2, "productive": 2}
      and executed_receipt["complete_backward_calls"] == executed_receipt["False5_complete_backward_returns"] == 2
      and executed_receipt["regions_restored_before_accumulation"] == 4
      and executed_receipt["secondary_errors"] == [])
check("actual_installed_global_backward_descriptor_nested_ledger_and_outer_order_count",
      owned._precision_ledger == {"forward_SDPA_BF16_calls": 16, "nested_SDPA_BF16_calls": 4, "incoming_VJP_BF16_hooks": 4}
      and descriptor_calls == {"copy": 8, "add": 64, "nested_grad": 4})
complete_local_ledger = dict(owned._precision_ledger)

def scalar_nested_failure(*args):
    raise RuntimeError("scalar nested VJP failure")
torch.autograd.grad = scalar_nested_failure
failed_nested_scope = runtime_strict.Scope(owned, torch, rank=3, mode="candidate")
try:
    owned._ReleasedInputsBackward.backward(ctx, incoming)
    raise AssertionError("Real installed nested exception must escape")
except RuntimeError as error:
    check("actual_installed_nested_exception_primary_and_False5_restoration",
          str(error) == "scalar nested VJP failure" and strict.flags(torch) == [False] * 5)
failed_nested_receipt = failed_nested_scope.finish(False)
check("actual_installed_nested_exception_close_preserves_descriptor_and_counts",
      failed_nested_receipt["class_backward_restored"] and failed_nested_receipt["flags_final"] == [False] * 5
      and failed_nested_receipt["complete_backward_calls"] == 1
      and failed_nested_receipt["False5_complete_backward_returns"] == 0
      and failed_nested_receipt["regions_restored_before_accumulation"] == 1
      and failed_nested_receipt["secondary_errors"] == [])
torch.autograd.grad = scalar_grad
read(wrapper.SOURCE)
check("local_reuses_frozen_global_V3_arithmetic", sources[str(wrapper.SOURCE)]["sha256"] ==
      "4143516e1ed031f5090d1306471f69f8a6be35300bec8636dfcb697712878de0"
      and owned._native_order_candidate_source == str(wrapper.SOURCE))
read(worker.GLOBAL)
check("whole_local_worker_inverse_to_frozen_global_V3", worker.source_inverse == worker.global_source)
check("actual_local_metric_function_bound_to_extra_diagnostic_helper",
      worker.namespace["precision_errors"].__globals__["local_row_diagnostics"] is worker.local_row_diagnostics)
rows = worker.choose_diagnostic_rows(list(range(100,132)), list(range(32)), list(range(200,232)))
check("actual_diagnostic_row_selection_priority_and64_bound", rows == list(range(100,132))+list(range(200,232)) and len(rows) == 64)
check("actual_diagnostic_row_dedup_and_zero_only_bound",
      worker.choose_diagnostic_rows([0,1], list(range(64)), [0,1,64,65]) == list(range(32))+[64,65])
check("actual_row_coordinate_preserves_local_query_or_key_axis",
      worker.row_coordinate(1924+7,[1,32,1924]) == [0,1,7]
      and worker.row_coordinate(32*7+1,[1,1924,32]) == [0,7,1])
extra = json.loads(read(HERE/(PREFIX+"extra-row-diagnostics-policy-v1.json")))
check("extra_diagnostics_declared_before_local_outputs_without_tolerance_change",
      extra["local_outputs_seen"] is False and extra["max_retained_rows_per_output"] == 64
      and extra["diagnostic_only"] and not extra["acceptance_thresholds_changed"])

control_join = json.loads(read(HERE/(PREFIX+"retained-native-local-control-join-v1.json")))
for native_control in control_join["cases"]:
    actual_AP = json.loads(read(native_control["pins"]["AP"]["path"]))
    actual_scalar = json.loads(read(native_control["pins"]["actual_scalar_report"]["path"]))
    read(native_control["closed_readout"]["path"])
    for descriptor in native_control["pins"].values():
        read(descriptor["path"])
        check("actual_local_native_control_pin_"+str(native_control["GPU"])+"_"+Path(descriptor["path"]).name,
              sources[str(Path(descriptor["path"]).resolve())]["sha256"] == descriptor["sha256"])
    check("actual_local_native_control_same_input_reference_current_c98_route_"+str(native_control["GPU"]),
          actual_AP["metadata"]["local"] == seed["metadata"]["local"]
          and actual_AP["retained_references"]["local"] == seed["retained_references"]["local"]
          and actual_AP["candidate_source"]["sha256"] == "c98d3405ad9ce8ed64850b63f8afffe7a7b4c131bfaebae8214ee225f3a5beef"
          and actual_scalar["owned_allocator_cleanup_pass"] and actual_scalar["flags_restored"]
          and native_control["fresh_BF16_performance_comparison_qualified"] is False)
policy = json.loads(read(HERE / (GLOBAL_PREFIX + "numerical-policy-v1.json")))
check("precision_policy_declared_before_outputs_and_legacy_diagnostic_only",
      policy["new_candidate_outputs_seen"] is False
      and policy["precision_screen"]["Y"]["relative_L2_max"] == .01
      and policy["precision_screen"]["gQ_gK_gV"]["relative_L2_max"] == .02
      and policy["reference_reruns"] == policy["FP64_contractions"] == 0
      and "Diagnostic only" in policy["legacy_1e6_residency_pair_and_repeat"])
for card in (0, 3):
    prepared_path = HERE / (PREFIX + f"preparation-gpu{card}-v1.json")
    if not prepared_path.is_file():
        continue
    plan = json.loads(read(prepared_path))
    # Preparation embeds this proof pin; keep its semantic contract checks but
    # avoid a circular proof/preparation byte hash. Final inventory pins both.
    sources.pop(str(prepared_path.resolve()))
    check("protected_preparation_local_cost_" + str(card),
          plan["default_off"] and not plan["dispatch_allowed"]
          and plan["precision_numerical_policy"] == policy
          and plan["GPU"]["index"] == card and plan["GPU6_excluded"]
          and plan["full_operations"] == plan["cost"]["operations_per_card"] == 2
          and plan["cost"]["hard_operation_calls_per_card_max"] == 8
          and plan["cost"]["worker_wall_seconds"] == 60
          and plan["cost"]["host_GiB"] == plan["cost"]["incremental_board_GiB"] == 4
          and plan["cost"]["allocator_GiB"] == 3
          and plan["metadata"] == seed["metadata"] and plan["retained_references"] == seed["retained_references"]
          and plan["retained_V1_FP32_controls"] == [] and plan["extra_row_diagnostics_policy"] == extra)
check("source_only_no_framework_imports",
      not any(n == "torch" or n.startswith(("torch.", "triton", "safetensors", "numpy")) for n in sys.modules))
check("CPU45_empty_CVD_math1_AS512",
      os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
      and all(os.environ.get(n) == "1" for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"))
      and resource.getrlimit(resource.RLIMIT_AS)[0] == 512 * 2**20)
check("proof_resource_bounds", time.monotonic()-START <= 90 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= 512*1024)
result = dict(passed=True, checks=checks, default_off=True, dispatch_allowed=False, CPU=45, CVD="",
    math_threads=1, AS_bytes=512*2**20, framework_imports=0, GPU_calls=0, tensor_payload_reads=0,
    reference_reruns=0, FP64_contractions=0, elapsed_seconds=time.monotonic()-START,
    max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, source_metadata_bytes=read_bytes,
    sources=sources, actual_installed_backward_descriptor_receipt=executed_receipt,
    compiled_global_dependencies=dependency_names, scalar_descriptor_calls=descriptor_calls,
    actual_local_BF16_ledger=complete_local_ledger, qualification={k: False for k in ("numerical", "pilot", "speedup", "broader_quality", "sustained_MFU")})
(HERE / (PREFIX + "proof-v1.json")).write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
print(json.dumps({k:v for k,v in result.items() if k not in ("sources", "checks")}, sort_keys=True))
