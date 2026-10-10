"""Actual manual controller storage-free proof; no framework, GPU or payload."""
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace, ModuleType

START = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = "sft31-current-attention-centered-BF16-global-resume-20261010-"
checks, pins = {}, {}
read_bytes = 0
def check(name, good):
    if not good:
        raise AssertionError(name)
    checks[name] = True
def pin(path):
    global read_bytes
    path = Path(path)
    b = path.read_bytes()
    read_bytes += len(b)
    check("source_metadata_read_under16MiB", read_bytes <= 16 * 2**20)
    item = dict(path=str(path), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
    pins[str(path)] = item
    return item
def load(path, name):
    pin(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

worker = load(HERE/(P+"worker-v1.py"), "owned_manual_worker_proof")
check("frozen_default_metric_binding_exact", worker.namespace["precision_errors"] is worker.local.precision_errors)
# Execute real protected admission against a virtual root AP/review only.
# Preparation and source/producer/capture/policy reads are real metadata.
class ReviewPath:
    def read_text(self): return '{"source_review_passed":true}'
class AdmissionPath:
    def __init__(self, plan, card, wrong_path=False):
        self.plan, self.card, self.wrong_path = plan, card, wrong_path
    def read_text(self): return json.dumps(self.plan)
    def resolve(self):
        return HERE/(P+f"admitted-runner-gpu{self.card}-v1.json") if not self.wrong_path else HERE/"invalid.json"
real_Path, real_sha = worker.Path, worker.sha
review_path = "/CPU-proof-only/root-source-review.json"
review_SHA = hashlib.sha256(b'{"source_review_passed":true}').hexdigest()
hash_cache = {}
def admitted_sha(path):
    if str(path) == review_path: return review_SHA
    key = str(path)
    if key not in hash_cache:
        hash_cache[key] = pin(path)["sha256"]
    return hash_cache[key]
worker.Path = lambda p: ReviewPath() if str(p) == review_path else Path(p)
worker.sha = admitted_sha
for card in (0,3):
    prep_file = HERE/(P+f"prepare-runner-gpu{card}-v1.json")
    pin(prep_file)
    prep = json.loads(prep_file.read_text())
    check("default_off_preparation_gpu"+str(card), prep["default_off"] and not prep["dispatch_allowed"])
    admitted = dict(prep, default_off=False, dispatch_allowed=True,
        root_source_admission=dict(path=review_path,sha256=review_SHA))
    output = ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/prep["job_label"]/"worker"
    check("actual_protected_admission_gpu"+str(card),
        worker.admission(AdmissionPath(admitted,card),output) == admitted)
    for label, altered, path_error, output_error in (
        ("changed_policy", dict(admitted, precision_variants=["FP32"]),False,False),
        ("changed_workspace",dict(admitted,CUBLAS_WORKSPACE_CONFIG=":16:8"),False,False),
        ("default_off",dict(admitted,default_off=True),False,False),
        ("wrong_path",admitted,True,False),
        ("wrong_output",admitted,False,True)):
        try: worker.admission(AdmissionPath(altered,card,path_error), output/"invalid" if output_error else output)
        except ValueError: check("admission_reject_gpu"+str(card)+"_"+label,True)
        else: raise AssertionError(label)
worker.Path, worker.sha = real_Path, real_sha
proof_path = HERE/"sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py"
source = proof_path.read_text()
pin(proof_path)
# Extract ONLY storage-free descriptor definitions, never execute sealed proof.
nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    and n.name in ("broadcast", "Descriptor", "Torch")]
check("frozen_descriptor_definitions_only", len(nodes) == 3)
calls = dict(mm=0, copy=0, outer_add=0, analytic_zero=0)
device = SimpleNamespace(type="cuda")
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(proof_path)+":definitions_only", "exec"), globals())
Descriptor.detach = lambda self: self
det = dict(enabled=False, warn=False, fail_restore=False)
def set_det(enabled, *, warn_only=False):
    if not enabled and det["fail_restore"]:
        raise RuntimeError("injected flag restore")
    det.update(enabled=enabled, warn=warn_only)
Torch.use_deterministic_algorithms = staticmethod(set_det)
Torch.are_deterministic_algorithms_enabled = staticmethod(lambda: det["enabled"])
Torch.is_deterministic_algorithms_warn_only_enabled = staticmethod(lambda: det["warn"])
Torch.set_num_threads = staticmethod(lambda n: check("actual_CPU_thread_contract", n == 1))
Torch.isfinite = staticmethod(lambda _: SimpleNamespace(all=lambda: True))
Torch.version = SimpleNamespace(git_version="CPU_DESCRIPTOR_BUILD")
Torch._C = SimpleNamespace(_cuda_clearCublasWorkspaces=lambda: log.append("clear_workspaces"))
log = []
cuda = SimpleNamespace(
    get_device_properties=lambda _: SimpleNamespace(uuid=GPU["UUID"], major=GPU["capability"][0], minor=GPU["capability"][1]),
    synchronize=lambda: log.append("synchronize"),
    memory_allocated=lambda: 0, max_memory_allocated=lambda: 0,
    reset_peak_memory_stats=lambda: log.append("reset_peak"),
    is_initialized=lambda: True, empty_cache=lambda: log.append("empty_cache"))
Torch.cuda = cuda
descriptor_mm = Torch.mm
def strict_mm(a,b,*,out_dtype):
    check("every_actual_manual_mm_five_flag_contract", worker.flags(Torch)==[True,False,False,False,False])
    return descriptor_mm(a,b,out_dtype=out_dtype)
Torch.mm = staticmethod(strict_mm)

class ProfileContext:
    def __enter__(self):
        log.append("profiler_enter")
        return self
    def __exit__(self, *errors):
        log.append("profiler_exit")
    def export_chrome_trace(self, path):
        VirtualPath(path).write_text(json.dumps({"CPU_descriptor_profile": True}))
        log.append("profile_export")
class Marker:
    def __init__(self, name): self.name = name
    def __enter__(self): log.append(self.name)
    def __exit__(self, *errors): pass
Torch.profiler = SimpleNamespace(profile=lambda **_: ProfileContext(),
    record_function=Marker, ProfilerActivity=SimpleNamespace(CPU=1, CUDA=2))

memory = {}
class VirtualPath:
    def __init__(self, path): self.path = str(path)
    def __str__(self): return self.path
    def __fspath__(self): return self.path
    def __truediv__(self, child): return VirtualPath(str(Path(self.path)/child))
    def resolve(self): return self
    def read_text(self):
        if self.path in memory: return memory[self.path]
        return Path(self.path).read_text()
    def write_text(self, text): memory[self.path] = text
    def mkdir(self, **_): pass
    def stat(self):
        return SimpleNamespace(st_size=len(memory[self.path].encode())) if self.path in memory else Path(self.path).stat()
    def iterdir(self):
        return [VirtualPath(p) for p in memory if Path(p).parent == Path(self.path)]
class Event:
    def wait(self, *_): return True
    def set(self): log.append("done")
class Thread:
    def __init__(self, **_): pass
    def start(self): log.append("bounded_thread_declared")

local_prep = json.loads((HERE/"sft31-current-attention-centered-BF16-global-resume-20261010-prepare-runner-gpu3-v1.json").read_text())
meta = json.loads(Path(local_prep["metadata"]["global"]["path"]).read_text())
pin(local_prep["metadata"]["global"]["path"])
base = load(local_prep["operation_source"]["path"], "retained_operation_CPUproof")
profile = load(local_prep["profile_source"]["path"], "retained_profile_CPUproof")
original_restore, original_pinned = base.restore, base.pinned
restores, pinned_payloads = [], []
def restore(torch, cpu, tensor_meta, *, needs_grad=False):
    check("original_restore_needs_grad_false", needs_grad is False)
    check("retained_shape_dtype_stride_SHA_descriptor",
        tuple(cpu.shape) == tuple(tensor_meta["shape"]) and cpu.dtype == "bf16"
        and cpu.declared_SHA == tensor_meta["represented_sha256"] and cpu.recorded_stride == tensor_meta["stride"])
    restores.append(tensor_meta)
    return cpu
base.restore = restore
def pinned(item):
    # Exact payload declarations only. No payload bytes opened or hashed.
    check("exact_fixture_reference_declarations", item in (meta["payload"], local_prep["retained_references"]["global"]))
    pinned_payloads.append(item)
base.pinned = pinned
base.errors = lambda *a, **k: {"CPU_descriptor_only": True}
base.represented_digest = lambda *a: "CPU_DESCRIPTOR_NO_VALUES"
profile.summarize = lambda *a: {"CPU_descriptor_only": True}
fixture = {}
for name, tensor_meta in meta["tensors"].items():
    d = Descriptor(tensor_meta["shape"])
    d.declared_SHA = tensor_meta["represented_sha256"]
    d.recorded_stride = tensor_meta["stride"]
    fixture[name] = d
reference = {name: Descriptor(meta["tensors"][name]["shape"], "f32") for name in ("Y","gQ","gK","gV")}
GPU = local_prep["GPU"]
plan = dict(local_prep, Torch_git=Torch.version.git_version,
    CUBLAS_WORKSPACE_CONFIG=worker.WORKSPACE,
    actual_manual_runtime_guard_required=local_prep["actual_manual_runtime_guard_required"],
    precision_variants=["BF16"], full_operations=2)
imports = {}
for name, value in (("torch", Torch), ("pynvml", SimpleNamespace(
    nvmlInit=lambda: log.append("nvml_init"),
    nvmlDeviceGetHandleByUUID=lambda uuid: check("exact_GPU_UUID", uuid == GPU["UUID"]),
    nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(used=0),
    nvmlDeviceGetTotalEnergyConsumption=lambda _: 1,
    nvmlDeviceGetClockInfo=lambda *a: 1234, NVML_CLOCK_SM=1)),
    ("safetensors", ModuleType("safetensors")),
    ("safetensors.torch", SimpleNamespace(load_file=lambda path, device:
        fixture if device == "cpu" else reference)),
    ("e2b_actor_density_v1", SimpleNamespace(inherited_leases=lambda cards:
        [check("actual_inherited_card_lease", cards == (GPU["index"],))]))):
    imports[name] = sys.modules.get(name)
    sys.modules[name] = value
fake_environment = {"CUDA_VISIBLE_DEVICES": GPU["UUID"], "CUBLAS_WORKSPACE_CONFIG": worker.WORKSPACE}
fake_os = SimpleNamespace(environ=fake_environment, _exit=lambda code: (_ for _ in ()).throw(RuntimeError(code)),
    sysconf=os.sysconf)
worker.os = fake_os
namespace = worker.namespace
namespace.update(Path=VirtualPath, os=fake_os,
    sha=lambda p: hashlib.sha256(memory[str(p)].encode()).hexdigest(),
    threading=SimpleNamespace(Event=Event, Thread=Thread),
    signal=SimpleNamespace(SIGALRM=14, signal=lambda *a: None, alarm=lambda n: log.append(("alarm",n))),
    resource=SimpleNamespace(RLIMIT_FSIZE=1, setrlimit=lambda *a: log.append("file_cap")),
    admission=lambda *a: plan,
    precision_errors=lambda *a: {"CPU_descriptor_only": True})
real_load = worker.load
def controller_load(path, name):
    if path == plan["operation_source"]["path"]: return base
    if path == plan["profile_source"]["path"]: return profile
    raise AssertionError("unexpected controller helper")
namespace["load"] = controller_load

def run_case(name, injected=None, cleanup_failure=False):
    memory.clear(); log.clear(); calls.update(mm=0, copy=0, outer_add=0, analytic_zero=0)
    det.update(enabled=False, warn=False, fail_restore=False)
    restores.clear(); pinned_payloads.clear()
    old_mm = Torch.mm
    if injected:
        def fail_mm(a, b, *, out_dtype):
            if calls["mm"] == injected:
                if cleanup_failure: det["fail_restore"] = True
                raise ArithmeticError("injected manual mm")
            return old_mm(a,b,out_dtype=out_dtype)
        Torch.mm = staticmethod(fail_mm)
    output = VirtualPath("/CPU-proof-only/"+name)
    error = None
    try:
        worker.run(VirtualPath("/CPU-proof-only/AP"), output)
    except BaseException as e:
        error = e
    finally:
        Torch.mm = staticmethod(old_mm)
        det["fail_restore"] = False
        worker.restore_flags(Torch, [False]*5)
    report = json.loads(memory[str(output/"centered-BF16-manual-screen.json")])
    if injected:
        check(name+"_primary_preserved", isinstance(error, ArithmeticError)
            and report["primary_error"]["message"] == "injected manual mm")
        check(name+"_allocator_cleanup", report["owned_allocator_cleanup_pass"]
            and "synchronize" in log and "clear_workspaces" in log and "empty_cache" in log)
        if cleanup_failure:
            check(name+"_secondary_error_retained", any(e["stage"] == "backward_flag_restore" for e in report["secondary_cleanup_errors"])
                and report["failed_manual_scope"]["secondary_errors"])
    else:
        check("actual_controller_two_full_operations", error is None and report["full_operations_completed"] == 2)
        entry = report["cases"][0]["variants"][0]
        check("actual_controller_624_mm_ledger", entry["actual_manual_dtype_ledger"] == worker.EXPECTED_LEDGER and calls["mm"] == 624)
        check("actual_controller_scope_2FW_2BW", entry["strict_scope"]["complete_forward_calls"] == 2
            and entry["strict_scope"]["complete_backward_calls"] == 2
            and entry["strict_scope"]["regions_restored_before_return"] == 4)
        check("actual_controller_profile_single_second_operation", log.count("attention_forward") == log.count("attention_backward") == 1)
        check("actual_controller_original_strided_restore_join", len(restores) == 8 and len(pinned_payloads) == 2)
        check("actual_controller_cleanup_and_flags", report["flags_restored"]
            and report["owned_allocator_cleanup_pass"] and not report["secondary_cleanup_errors"])
        check("actual_controller_environment_unchanged", fake_environment ==
            {"CUDA_VISIBLE_DEVICES": GPU["UUID"],"CUBLAS_WORKSPACE_CONFIG": worker.WORKSPACE})
        check("actual_controller_no_new_reference_or_FP64", report["references_computed"] == report["FP64_contractions"] == 0)
        check("actual_legacy_paired_metric_unknown", all(m["legacy_1e6_pair_diagnostic_only"] is None for m in entry["metrics"].values()))
    return {"primary_error": report.get("primary_error"), "secondary_cleanup_errors":report["secondary_cleanup_errors"],
        "mm_calls":calls["mm"], "flags_restored": report.get("flags_restored"),
        "owned_allocator_cleanup_pass": report.get("owned_allocator_cleanup_pass")}
actual = run_case("success")
GPU0 = json.loads((HERE/"sft31-current-attention-centered-BF16-global-resume-20261010-prepare-runner-gpu0-v1.json").read_text())["GPU"]
GPU_saved = GPU
GPU = GPU0
plan["GPU"] = GPU
fake_environment["CUDA_VISIBLE_DEVICES"] = GPU["UUID"]
actual_gpu0 = run_case("success-gpu0")
GPU = GPU_saved
plan["GPU"] = GPU
fake_environment["CUDA_VISIBLE_DEVICES"] = GPU["UUID"]
failed = run_case("failure", injected=100)
failed_restore = run_case("failure-secondary", injected=100, cleanup_failure=True)
# Source runtime guard itself rejects wrong mask/scale before core work.
for key, value in (("window",512), ("groups",2), ("query_chunk",512)):
    changed = dict(meta); changed[key] = value
    try: worker.validate_manual_meta(changed)
    except ValueError: check("reject_changed_"+key, True)
    else: raise AssertionError(key)
worker.validate_manual_meta(meta)
check("actual_mask_scalar_join", True)
check("operation_restore_source_unchanged", inspect_source := "Actual restored represented values/strides" in __import__("inspect").getsource(original_restore))
check("retained_metric_policy_not_transformed", all("precision_errors" not in before+after for before,after,_ in worker.RUN_SEAMS))
check("whole_source_inverses_enforced", worker.transform(worker.original_run,worker.RUN_SEAMS) == worker.rendered_run)
check("preimport_workspace_guard", worker.rendered_run.index("CUBLAS_WORKSPACE_CONFIG") < worker.rendered_run.index("import torch"))
check("manual_no_native_autograd_staging", "import gemma_" not in worker.rendered_run
    and "autograd.grad" not in worker.transform(__import__("inspect").getsource(base.implementation),worker.OP_SEAMS))
for name, old in imports.items():
    if old is None:sys.modules.pop(name,None)
    else:sys.modules[name] = old
check("actual_CPU46_empty_CVD_math1", os.sched_getaffinity(0)=={46}
    and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("OMP_NUM_THREADS")=="1")

check("global_causal_two_chunks",worker.load(worker.CANDIDATE,"global_contract_proof").blocks()==[(0,1024,0),(1024,1924,0)])
check("global_explicit_geometry",meta["groups"]==8 and meta["window"] is None and meta["mask_window"] is None and meta["tensors"]["Q"]["shape"]==[1,32,1924,512] and meta["tensors"]["K"]["shape"]==[1,4,1924,512])

receipt = dict(schema="centered_BF16_global_actual_manual_runner_source_CPUproof_v1",
    all_passed=all(checks.values()), checks=checks, checks_count=len(checks), source_pins=pins,
    actual_controller_success_gpu3=actual, actual_controller_success_gpu0=actual_gpu0, injected_primary_failure=failed, injected_primary_and_secondary_failure=failed_restore,
    source_metadata_bytes_read=read_bytes, wall_seconds=time.monotonic()-START,
    peak_RSS_KiB=int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:"))),
    inherited_launch_rusage_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    rusage_scope="Inherited launcher maximum; process VmHWM is the proof memory metric.",
    resource_envelope=dict(CPU=46, CUDA_VISIBLE_DEVICES="", math_threads=1, address_space_max_bytes=512*2**20),
    actual_framework_imports=0, actual_GPU_calls=0, payload_or_reference_reads=0,
    scope="Actual compiled controller/manual operation/profile/Scope/global binding executed against storage-free descriptors. Metrics/profiler/NVML/leases/payload I/O have declared stand-ins; no CUDA/numerical/fit/speed qualification.")
(HERE/(P+"proof-runner-v1.json")).write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(all_passed=receipt["all_passed"],checks_count=len(checks),wall_seconds=receipt["wall_seconds"],peak_RSS_KiB=receipt["peak_RSS_KiB"],mm=actual["mm_calls"])))
