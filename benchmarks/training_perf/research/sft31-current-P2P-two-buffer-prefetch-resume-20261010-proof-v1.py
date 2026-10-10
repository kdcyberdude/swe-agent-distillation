"""CPU-only actual private factory/protocol proof. No framework/tensor payloads."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import time
from types import MethodType, SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
PINS = {}
def load(name, alias):
    path = HERE / name
    data = path.read_bytes()
    PINS[str(path)] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class Vector:
    """Metadata only; billion-byte shapes allocate no represented arrays."""
    pointer = 100000000000
    widths = {"u8": 1, "i32": 4, "bf16": 2}
    def __init__(self, shape, dtype, device, pointer=None, offset=0):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.dtype, self.device, self.offset, self._version = dtype, device, offset, 0
        Vector.pointer += 1000000000
        self.pointer = Vector.pointer if pointer is None else pointer
    def numel(self): return math.prod(self.shape)
    def is_contiguous(self): return True
    def stride(self): return tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))
    def storage_offset(self): return self.offset // self.widths[self.dtype]
    def data_ptr(self): return self.pointer + self.offset
    def narrow(self, dim, start, size):
        assert dim == 0 and len(self.shape) == 1 and 0 <= start <= start + size <= self.numel()
        return Vector(size, self.dtype, self.device, self.pointer, self.offset + start * self.widths[self.dtype])
    def view(self, dtype):
        size = self.numel() * self.widths[self.dtype]
        assert size % self.widths[dtype] == self.offset % self.widths[dtype] == 0
        return Vector(size // self.widths[dtype], dtype, self.device, self.pointer, self.offset)
    def reshape(self, *shape):
        assert math.prod(shape) == self.numel()
        return Vector(shape, self.dtype, self.device, self.pointer, self.offset)
    def record_stream(self, stream): pass

class Stream:
    def __init__(self, cuda, name): self.cuda, self.name, self.fail = cuda, name, False
    def synchronize(self):
        self.cuda.log.append(("sync", self.name))
        if self.fail: raise RuntimeError("stream join injected")
    def wait_stream(self, other): self.cuda.log.append(("wait_stream", self.name, other.name))
    def wait_event(self, event): self.cuda.log.append(("wait_event", self.name, event.stream.name))

class Event:
    def __init__(self, cuda): self.cuda, self.stream = cuda, None
    def record(self, stream): self.stream = stream; self.cuda.log.append(("record", stream.name))
    def synchronize(self): self.cuda.log.append(("event_sync", self.stream.name))

class CUDA:
    def __init__(self):
        self.log, self.fail_device = [], False
        self.caller = self.current = Stream(self, "caller")
    def Stream(self, device): return Stream(self, "prefetch")
    def Event(self): return Event(self)
    def current_stream(self, device): return self.current
    def current_device(self): return 0
    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try: yield
        finally: self.current = previous
    def synchronize(self, device):
        self.log.append(("device_sync",))
        if self.fail_device: raise RuntimeError("device join injected")

class Work:
    def __init__(self, dist): self.dist = dist
    def wait(self):
        assert self.dist.torch.cuda.current.name == "prefetch"
        self.dist.waits += 1
        if self.dist.fail_wait: raise RuntimeError("Work wait injected")
        return True

class Dist:
    distributed_c10d = NS(Work=Work)
    def __init__(self, torch, rank):
        self.torch, self.rank, self.calls, self.waits, self.fail_wait, self.destroyed = torch, rank, [], 0, False, []
        self.outputs = {}
    def get_world_size(self, group): return 6
    def get_rank(self, group): return self.rank
    def all_gather_into_tensor(self, output, value, group, async_op):
        assert output.numel() == 6 * value.numel() and output.dtype == value.dtype == "u8"
        self.calls.append((output.pointer, output.numel(), value.pointer, async_op))
        self.outputs[output.pointer] = (output.offset + self.rank * value.numel(), value.pointer, value.numel())
        return Work(self) if async_op else None
    def new_group(self, **kwargs): return object()
    def is_initialized(self): return True
    def destroy_process_group(self, group): self.destroyed.append(group)

class FSDPMeshInfo: pass

def fixture(candidate, original, ledger, rank=0):
    cuda = CUDA()
    torch = NS(cuda=cuda, uint8="u8", int32="i32", bfloat16="bf16", autograd=NS(Function=object))
    torch.empty = lambda shape, dtype, device: Vector(shape, dtype, device)
    dist = Dist(torch, rank)
    torch.equal = lambda left, right: (left.dtype == right.dtype == "u8" and left.numel() == right.numel()
        and dist.outputs.get(left.pointer) == (left.offset, right.pointer, right.numel()))
    stat = tuple(ledger["checkpoint_identity"]["stat"])
    native = NS(_CPU_CACHE={}, _GPU_CACHE={}, _CPU_INPUT_LAYOUT_CACHE={}, _CPU_PREPARED_MIRROR_ENABLED=False,
                _NO_CPU_MIRROR_DEVICE=None, _native_prepared=lambda *args: None, checkpoint_stat=lambda p: stat)
    native.clear_native_marlin_gpu_cache = native._GPU_CACHE.clear
    device = NS(type="cuda", index=rank)
    owner = candidate.owner_class(original)(torch, native, None, device, dist, root_admitted=True,
        lifecycle_bound=True, shard_loader=lambda t, item, rank, d: Vector(item["shard_bytes"], t.uint8, d))
    path = ledger["checkpoint_identity"]["path"]
    owner.shapes = {(path, stem): tuple(item["shape"]) for stem, item in ledger["layouts"].items()}
    specs = {key: dict(path=key[0], stem=key[1], shape=shape, layer=int(key[1].split(".")[3]), checkpoint_stat=stat)
             for key, shape in owner.shapes.items()}
    owner.descriptors = {key: tuple(sorted(spec.items())) for key, spec in specs.items()}
    owner.active = True
    native._native_prepared = owner.prepared
    function = original.owner_function(owner)
    def module_forward(function):
        def forward(self, value): return function, value
        return forward
    entries = []
    for spec in specs.values():
        module = NS(_actor_native_marlin_spec=spec)
        module.forward = MethodType(module_forward(function), module)
        entries.append((module, None, module.forward, spec["stem"]))
    context = NS(**{name: Stream(cuda, name) for name in
                   ("all_gather_copy_in_stream", "all_gather_stream", "reduce_scatter_stream", "all_reduce_stream")})
    context.get_all_gather_streams = lambda async_op, state: (context.all_gather_copy_in_stream, context.all_gather_stream)
    states = []
    for _ in range(61):
        group = NS(comm_ctx=context, unshard_async_op=False, mesh_info=FSDPMeshInfo(), _all_reduce_hook=None,
                   _all_reduce_hook_stream=None, _training_state="FORWARD", _all_gather_result=None)
        states.append(NS(_comm_ctx=context, _fsdp_param_groups=[group], _states_to_forward_prefetch=[], _states_to_backward_prefetch=[]))
    layers = []
    for state in states[:60]:
        layer = NS(_get_fsdp_state=lambda state=state: state)
        def body(self, value):
            # Actual installed wrapper must not wait caller on next prefetch.
            owner._fresh()
            assert owner.current_slot["checked"]
            return value
        layer.forward = MethodType(body, layer)
        layers.append(layer)
    states[-1]._state_ctx = NS(all_states=states)
    policy = NS(text_model=NS(layers=layers), _get_fsdp_state=lambda: states[-1])
    return owner, torch, dist, native, policy, entries, function, specs, states


def main():
    start = time.monotonic()
    data = Path(__file__).read_bytes()
    PINS[str(Path(__file__).resolve())] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    candidate = load(PREFIX + "candidate-v1.py", "actual_two_slot_candidate")
    binding = load(PREFIX + "binding-v1.py", "actual_two_slot_binding")
    original = load("sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py", "exact_raw_owner")
    path = HERE / "sft31-packed-layer-owner-full-v1-plan.json"
    data = path.read_bytes()
    PINS[str(path)] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert PINS[str(path)]["sha256"] == "66d30c3938d5008e22e8ddc9813ead02988dd5ea03b88b842415ef80724737f6"
    ledger = json.loads(data)
    binding_plan = dict(root_admitted=True, source_review_passed=True, activation_storage="gpu",
                        rank_group=list(range(6)), new_group_timeout_seconds=120)
    plan = dict(phase="CPU_descriptor_only", checkpoint_identity=ledger["checkpoint_identity"], layer_sharded_binding=binding_plan,
                raw_resident={"cap_bytes_per_rank": candidate.CAP}, two_buffer_prefetch={"raw_cap_bytes_per_rank": candidate.CAP})
    gates = {}
    owner, torch, dist, native, policy, entries, function, specs, states = fixture(candidate, original, ledger)
    module = binding.make_scope_module(dist, binding_plan)
    Scope = module["RawTrainingScope"]
    scope = Scope(native, HERE, 0, plan)
    scope.owner, scope.binding, scope.policy = owner, NS(entries=entries), policy
    originals = [layer.forward for layer in policy.text_model.layers]
    backward = function.__dict__["backward"]
    scope.preload_all_raw()  # Actual compiled factory setup/protocol/alias guards.
    for repetition in range(2):
        for phase in ("forward", "backward"):
            scope.protocol.phase(phase, repetition, 0)
            order = range(60) if phase == "forward" else range(59, -1, -1)
            for layer in order:
                index = len(torch.cuda.log)
                policy.text_model.layers[layer].forward(None)
                segment = torch.cuda.log[index:]
                if phase == "forward" and layer < 59:
                    record = max(i for i, event in enumerate(segment) if event == ("record", "prefetch"))
                    assert all(not (e[0] == "wait_event" and e[1] == "caller") for e in segment[record + 1:])
                for key, spec in specs.items():
                    if spec["layer"] == layer:
                        q, scales = owner.raw(spec, spec["stem"])
                        assert q.shape == (spec["shape"][0], spec["shape"][1] // 8)
                        assert scales.shape == (spec["shape"][0], spec["shape"][1] // 32)
                if phase == "backward":
                    spec = next(s for s in specs.values() if s["layer"] == layer)
                    for _ in range(12 if layer < 40 else 11):
                        assert function.backward(NS(spec=spec, needs_input_grad=(False,)), None) == (None, None)
    assert len(owner.issue_ledger) == len(dist.calls) == owner.gather_calls_returned == 237
    assert owner.async_started == owner.async_returned == 118
    assert owner.byte_checks_started == owner.byte_checks_returned == 237
    assert len(owner.visits) == 240 and owner.raw_peak_bytes == 3346366464
    assert scope.protocol.private_VJP_calls == 1400
    assert all(row["async"] is False for row in owner.issue_ledger if row["phase"] == "backward")
    assert not any(row["async"] and row["layer"] == 0 for row in owner.issue_ledger)
    assert [r["layer"] for r in owner.issue_ledger[:60]] == list(range(60))
    assert [r["layer"] for r in owner.issue_ledger[60:119]] == list(range(58, -1, -1))
    assert [r["layer"] for r in owner.issue_ledger[119:178]] == list(range(1, 60))
    assert [r["layer"] for r in owner.issue_ledger[178:]] == list(range(58, -1, -1))
    gates["actual_compiled_factory_four_phase_237gather_240entry_1400VJP_118async_237byte_checks"] = True
    scope.completed = True
    scope.close()
    assert scope.stats["two_buffer_prefetch"]["completed"] is True and scope.stats["owned_raw_released"] is True
    assert scope.stats["two_buffer_prefetch"]["slots_released"] is True and not owner.slots and not owner.local_shards
    assert function.__dict__["backward"] is backward and all(l.forward == f for l, f in zip(policy.text_model.layers, originals))
    assert len(dist.destroyed) == 1
    gates["actual_Scope_success_restores_methods_aliases_releases_slots_private_group_after_joins"] = True
    successful_report = scope.stats["two_buffer_prefetch"]
    for rank in range(1, 6):
        other, other_torch, other_dist, _, _, _, _, _, _ = fixture(candidate, original, ledger, rank)
        other.preload_all_shards()
        streams = tuple(Stream(other_torch.cuda, str(i)) for i in range(4))
        for _ in range(2):
            for phase in ("forward", "backward"):
                other.begin_phase(phase)
                for layer in other.phase_order:
                    other.enter_layer(layer)
                    other.check_current_bytes()
                    other.prefetch_next(streams)
        assert other.issue_ledger == successful_report["issue_ledger"]
        assert other.byte_checks_returned == 237 and len(other.visits) == 240
        other.close()
    gates["six_rank_metadata_host_issue_order_and_phase_boundary_reuse"] = True
    for mode in ("device", "Work", "consumer", "bytes"):
        owner, torch, dist, native, policy, entries, function, specs, states = fixture(candidate, original, ledger)
        Scope = binding.make_scope_module(dist, binding_plan)["RawTrainingScope"]
        scope = Scope(native, HERE, 0, plan)
        scope.owner, scope.binding, scope.policy = owner, NS(entries=entries), policy
        scope.preload_all_raw()
        scope.protocol.phase("forward", 0, 0)
        if mode == "Work": dist.fail_wait = True
        if mode == "bytes": torch.equal = lambda left, right: False
        try:
            policy.text_model.layers[0].forward(None)
            if mode == "device": torch.cuda.fail_device = True
            if mode == "consumer": torch.cuda.caller.fail = True
            scope.close()
        except (RuntimeError, ValueError): pass
        else: raise AssertionError("Injected failure did not raise")
        try: scope.close()
        except ValueError: pass
        assert owner.retention_required and len(owner.slots) == 2 and len(owner.local_shards) == 60
        assert not owner.slots_released and scope.owner is owner and not dist.destroyed
        assert scope.stats["two_buffer_prefetch"]["completed"] is False
        if mode == "Work": assert any(s["input"] is not None and s["work"] is not None for s in owner.slots)
        gates["actual_Scope_failure_retains_" + mode] = True
    # Actual factory route context retains primary + both cleanup/receipt errors.
    module = binding.make_scope_module(dist, binding_plan)
    context = module["route_context"]
    primary = RuntimeError("primary")
    def writer(*args): raise RuntimeError("receipt secondary")
    try:
        with context(native, HERE, 0, "candidate", plan, writer) as empty_scope:
            empty_scope.close = lambda: (_ for _ in ()).throw(RuntimeError("cleanup secondary"))
            raise primary
    except RuntimeError as actual:
        assert actual is primary and [r["stage"] for r in actual._layer_shard_secondary_errors] == ["cleanup", "receipt"]
    gates["actual_compiled_route_preserves_primary_and_two_secondaries"] = True
    for mutation in ("async", "context", "alias"):
        owner, torch, dist, native, policy, entries, function, specs, states = fixture(candidate, original, ledger)
        owner.preload_all_shards()
        protocol = binding.LayerProtocol(policy, owner, entries, torch, dist)
        if mutation == "async": states[0]._fsdp_param_groups[0].unshard_async_op = True
        if mutation == "context": states[0]._comm_ctx = object()
        if mutation == "alias": native._native_prepared = owner.original_prepared
        try:
            protocol.install() if mutation == "alias" else protocol.verify_streams(0)
        except ValueError: pass
        else: raise AssertionError("Unsafe default accepted")
        gates["reject_" + mutation] = True
    try: binding.make_scope_module(dist, {**binding_plan, "root_admitted": False})
    except ValueError: gates["default_off"] = True
    else: raise AssertionError("Default-off authorization bypassed")
    result = {"passed": all(gates.values()), "schema": "two_buffer_source_proof_v1", "gates": gates,
              "source_pins": PINS, "successful_descriptor_report": successful_report,
              "scope": "Actual stdlib-compiled Scope/factory/protocol with metadata-only fakes; no CUDA/collective/numerical claim",
              "wall_seconds": time.monotonic() - start, "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "qualification": {"GPU_correctness": False, "ordering_runtime": False, "fit": False, "performance": False, "training_quality": False}}
    target = HERE / (PREFIX + "proof-v1.json")
    assert not target.exists(), "Immutable proof receipt exists"
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"passed": result["passed"], "gates": len(gates), "wall_seconds": result["wall_seconds"],
                      "peak_rss_KiB": result["peak_rss_KiB"], "receipt": str(target)}))

if __name__ == "__main__": main()
