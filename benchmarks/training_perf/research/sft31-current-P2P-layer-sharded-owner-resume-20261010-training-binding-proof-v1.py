"""Focused actual-source and scalar-call proof; no tensor/framework imports."""
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as N, MethodType

START = time.monotonic()
assert os.sched_getaffinity(0) == {45}
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
signal.alarm(180)
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
OUTPUT = HERE / (PREFIX + "training-binding-proof-v1.json")
assert not OUTPUT.exists()
READS = {}
def read(path):
    value = Path(path).read_bytes()
    READS[str(Path(path).resolve())] = {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    assert sum(x["bytes"] for x in READS.values()) <= 128 * 2**20
    return value

def load(path, name):
    source = read(path)
    module = N(__file__=str(Path(path).resolve()), __name__=name)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module

binding = load(HERE / (PREFIX + "training-binding-v1.py"), "actual_new_binding")
original = load(HERE / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py", "actual_frozen_owner")
helper = read(binding.HELPER).decode()
changed = binding.helper_source(helper)
assert changed.replace(binding.CTOR_AFTER, binding.CTOR_BEFORE).replace("CAP = 3045998592", "CAP = 16473784320") == helper
worker = read(HERE / "sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py").decode()
body = binding.training_source(worker)
assert body.count("_layer_shard_phase(") == 2 and body.count("_layer_shard_storage_guard(") == 1
checks = ["actual helper complete byte inverse", "actual original training phase/storage seams and AST"]

# Exercise the REAL modified init_policy function up to its constructor seam.
# Named imports resolve tiny local stdlib stubs; no installed framework is loaded.
class Stop(Exception): pass
stub_torch = N(bfloat16="bf16", device=lambda *a: ("device", a), cuda=N(current_device=lambda: 3))
plan = {"raw_resident": {"cap_bytes_per_rank": binding.CAP}}
policy = N(named_parameters=lambda: [(f"lora_{i}", N(shape=(2, 3), requires_grad=True,
                                                    is_meta=True, dtype="bf16")) for i in range(220)])
seen = []
def constructor(*args):
    assert args[0] is original and args[1] is stub_torch and args[2] == "native" and args[5] is plan
    seen.append(args)
    raise Stop("actual_constructor_reached")
ns = {"__file__": str(binding.HELPER), "__name__": "actual_private_helper", "_make_layer_owner": constructor}
exec(compile(changed, str(binding.HELPER), "exec"), ns)
ns["load"] = lambda path, name: original if path == ns["OWNER"] else N(decode_weight="decode")
replaced = {name: sys.modules.get(name) for name in ("torch", "qat_bf16_recomputed_policy_v1", "qat_full_update", "sft31_row_first_loader_facade_resume_20261009_v1")}
try:
    sys.modules.update(torch=stub_torch, qat_bf16_recomputed_policy_v1=N(), qat_full_update=N(),
                       sft31_row_first_loader_facade_resume_20261009_v1=N())
    scope = ns["RawTrainingScope"]("native", Path("/scalar-only"), 3, plan)
    inspect.signature(scope.init_policy).bind("factory", policy, "base")
    try: scope.init_policy("factory", policy, "base")
    except Stop as error: assert str(error) == "actual_constructor_reached"
    else: raise AssertionError("Real constructor seam not exercised")
finally:
    for name, prior in replaced.items():
        if prior is None: sys.modules.pop(name, None)
        else: sys.modules[name] = prior
assert len(seen) == 1
checks.append("REAL actual private init_policy constructor call/signature reached with220 meta scalar parameters")

EVENTS = []
class Work:
    def wait(self): EVENTS.append("FSDP_Work.wait")
work = Work()
dist = N(distributed_c10d=N(Work=Work))
torch = N(cuda=N(synchronize=lambda device: EVENTS.append("device_sync")), autograd=N(Function=object))
class Owner:
    def __init__(self):
        self.active, self.current_layer, self.device = True, None, "scalar_device"
        self.torch, self.native = torch, N()
        self.native._native_prepared = self.prepared
        self.phase_order, self.visits = (), []
        self.visit_index = self.gathers = self.mark_calls = 0
    def prepared(self, *args): return "prepared"
    def begin_phase(self, phase):
        assert self.visit_index in (0, 60)
        self.phase, self.visit_index = phase, 0
        self.phase_order = tuple(range(60)) if phase == "forward" else tuple(range(59, -1, -1))
    def enter_layer(self, layer):
        assert layer == self.phase_order[self.visit_index]
        if self.current_layer != layer:
            EVENTS.append("old_buffer_release_then_raw_gather")
            self.gathers += 1
        self.current_layer = layer
        self.visits.append((self.phase, layer)); self.visit_index += 1
    def mark_stream(self): self.mark_calls += 1
owner = Owner()
# This is the real unchanged autograd class factory and original static backward.
function = original.owner_function(owner)
old_backward = function.__dict__["backward"]
def module_forward(function):
    def forward(self, value): return function, value
    return forward
entries = []
for _ in range(410):
    module = N(); module.forward = MethodType(module_forward(function), module)
    entries.append((module, None, None, "scalar"))
states = [N(_fsdp_param_groups=[N(_all_gather_result=N(all_gather_work=work))]) for _ in range(61)]
root_state = states[-1]
root_state._state_ctx = N(all_states=states)
layers = []
for i in range(60):
    layer = N()
    def forward(self, value, *, kw=None): return value, kw
    layer.forward = MethodType(forward, layer)
    layer._get_fsdp_state = lambda i=i: states[i]
    layers.append(layer)
policy = N(text_model=N(layers=layers), _get_fsdp_state=lambda: root_state)
protocol = binding.LayerProtocol(policy, owner, entries, torch, dist)
protocol.install()
value = object()
for repetition in (0, 1):
    for phase in ("forward", "backward"):
        protocol.phase(phase, repetition, 0)
        for layer in (range(60) if phase == "forward" else range(59, -1, -1)):
            at = len(EVENTS); previous = owner.current_layer
            assert layers[layer].forward(value, kw=value) == (value, value)
            if previous != layer:
                assert EVENTS[at:] == ["FSDP_Work.wait", "device_sync", "old_buffer_release_then_raw_gather", "device_sync"]
            else: assert EVENTS[at:] == []
            if phase == "backward":
                # Actual false-needs-input branch uses no tensor operations;
                # multiple VJPs consume a retained layer with zero collectives.
                for _ in range(12 if layer < 40 else 11):
                    at = len(EVENTS)
                    ctx = N(spec={"layer": layer}, needs_input_grad=[False])
                    assert function.backward(ctx, value) == (None, None)
                    assert EVENTS[at:] == []
assert owner.gathers == 237 and protocol.private_VJP_calls == 1400
record = protocol.close(True)
assert record["methods_and_private_class_restored"] and not record["cleanup_errors"]
assert function.__dict__["backward"] is old_backward
assert record["new_device_synchronizations_started"] == record["new_device_synchronizations_returned"] == 474
assert record["FSDP_Work_waits_started"] == record["FSDP_Work_waits_returned"] == 237
checks.extend(["REAL LayerProtocol preserves layer arguments/keyword/result and actual static false-input VJP return",
               "deduplicated root plus all60 FSDP pending Work join BEFORE buffer release and sync AFTER raw gather",
               "four observed phase semantics240 layer calls237 raw gathers1400 synthetic VJP calls",
               "474 explicitly counted new device synchronizations in synthetic full warm/Adam1",
               "actual owned methods/static descriptor restored"])

# Root state cannot silently omit a prefetched group.
protocol = binding.LayerProtocol(policy, owner, entries, torch, dist)
root_state._state_ctx.all_states = states[:-1]
try: protocol.drain_FSDP()
except ValueError: pass
else: raise AssertionError("Missing root/prefetch group silently accepted")
root_state._state_ctx.all_states = states
checks.append("actual drain_FSDP rejects incomplete root all_states closure")
# Stored alias, not only the dynamically looked-up method, must use subclass guards.
owner.native._native_prepared = lambda *a: None
protocol = binding.LayerProtocol(policy, owner, entries, torch, dist)
try: protocol.install()
except ValueError: pass
else: raise AssertionError("Unguarded prepared alias accepted")
assert not protocol.restores
assert protocol.close(False)["prepared_alias_subclass_guard_bound_at_install"] is False
owner.native._native_prepared = owner.prepared
checks.append("actual install rejects wrong retained prepared alias before mutations")

binding_plan = {"root_admitted": True, "source_review_passed": True, "activation_storage": "cpu",
                "rank_group": list(range(6)), "new_group_timeout_seconds": 120}
namespace = binding.make_scope_module(dist, binding_plan)
Scope = namespace["RawTrainingScope"]
assert inspect.signature(Scope.init_policy) == inspect.signature(ns["RawTrainingScope"].init_policy)
assert Scope.__bases__[0].init_policy.__code__.co_filename.endswith(":private_byte_inverse")
checks.append("actual composable Scope inherits real private modified init_policy signature")
# Exercise REAL Scope.close ordering and partial-preload audit failure fallback.
EVENTS.clear()
class ClosingOwner:
    def __init__(self, partial=False):
        self.active, self.device, self.torch = True, "scalar_device", torch
        self.gather_calls_started = self.gather_calls_returned = self.eviction_sync_calls = 0
        self.visits, self.raw_items, self.local_shards = [], {}, {}
        self.raw_bytes = self.raw_peak_bytes = self.raw_misses = self.gather_bytes = 0
        self.persistent_local_bytes = 1 if partial else 0
        self.close_sync_calls = 0
    def close(self):
        EVENTS.append("owned_cache_raw_local_release")
        self.active = False
for partial in (False, True):
    actual_scope = Scope(N(_CPU_CACHE={}, _CPU_INPUT_LAYOUT_CACHE={}, checkpoint_stat=lambda path: ()),
                         Path("/scalar-only"), 0, {"checkpoint_identity": {"path":"scalar", "stat":[]}})
    actual_scope.owner = ClosingOwner(partial)
    held_owner = actual_scope.owner
    actual_scope.binding = N(entries=[])
    if partial:
        try: actual_scope.close()
        except ValueError: pass
        else: raise AssertionError("Partial preload failure incorrectly reported success")
    else: actual_scope.close()
    assert not held_owner.active
    assert EVENTS[-2:] == ["device_sync", "owned_cache_raw_local_release"]
    assert actual_scope.stats["cleanup_device_sync_started"] == actual_scope.stats["cleanup_device_sync_returned"] == 1
checks.append("REAL Scope.close device join precedes raw/native/local release, including partial-preload audit failure fallback")

# The real route context must retain a productive primary even if cleanup and
# add_note both fail. No framework or tensors are involved in this failure path.
class Primary(ValueError):
    def add_note(self, *args): raise OSError("note_failure")
old_close = Scope.close
Scope.close = lambda self: (_ for _ in ()).throw(OSError("cleanup_failure"))
primary = Primary("productive_primary")
receipts = []
try:
    with namespace["route_context"]("native", Path("/scalar-only"), 0, "candidate", {"phase":"training"},
                                    lambda path, record: receipts.append(record)):
        raise primary
except Primary as caught: assert caught is primary
else: raise AssertionError("Productive primary not preserved")
finally: Scope.close = old_close
assert receipts[0]["completed"] is False and receipts[0]["primary_failure_retained"] is True
checks.append("actual route context retains primary with failing cleanup and add_note and writes partial receipt")

installed = Path("benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/fsdp/_fully_shard")
for name in ("_fsdp_state.py", "_fsdp_param_group.py", "_fsdp_collectives.py"):
    read(installed / name)
read(Path("benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py"))
read(Path("grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py"))
read(HERE / (PREFIX + "candidate-v2.py"))
read(HERE / (PREFIX + "candidate-v1.py"))
result = {"schema": "sft31_layer_shard_training_binding_source_scalar_proof_v1", "passed": True,
          "checks": checks, "check_count": len(checks), "source_registry": READS,
          "CPU":45,"math_threads":1,"elapsed_seconds":time.monotonic()-START,
          "peak_own_RSS_bytes":int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:")))*1024,
          "RUSAGE_peak_RSS_bytes_including_inherited_highwater":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          "cost_limit":{"AS_bytes":2**30,"wall_seconds":180,"source_metadata_bytes":128*2**20},
          "framework_imports":0,"tensor_payload_bytes":0,"GPU_calls":0,"training_updates":0,
          "scalar_proof_does_not_prove": ["CUDA collective completion/order/deadlock", "new memory fit", "native hidden-stream lifetime",
             "numerical accuracy", "quality", "performance", "sustained training"],
          "actual_worker_entry_AP_MF_prepared":False,
          "qualification":{k:False for k in ("numerical","pilot","broader_quality","performance","sustained","hardware_limit")}}
OUTPUT.write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps({"passed":True,"checks":len(checks),"seconds":result["elapsed_seconds"],
                  "peak_RSS":result["peak_own_RSS_bytes"],"read_bytes":sum(v["bytes"]for v in READS.values())}))
