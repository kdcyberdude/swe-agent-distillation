"""Default-off one-update synchronous layer-shard binding. No framework imports.

Root must compose this source module into a new pinned worker/admitted packet.
The original FSDP setup, fixed-weight autograd math and grouped codec stay intact.
This correctness baseline drains communication; it is not a tuned pipeline.
"""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
from datetime import timedelta
from pathlib import Path
from types import MethodType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
HELPER = HERE / "sft31-current-raw-resident-training-resume-20261009-helper-v1.py"
HELPER_SHA = "b51745793eb054cf62fae24e99d6242587679acc478d2fd57d1e87cc5f5ff109"
OWNER = HERE / (PREFIX + "candidate-v2.py")
RAW_BYTES, LOCAL_BYTES, LAYER_BYTES = 16473784320, 2745630720, 300367872
CAP = LOCAL_BYTES + LAYER_BYTES
CTOR_BEFORE = '        self.owner = owned.RawOwner(torch, self.native, decode.decode_weight,\n            owned.checkpoint_raw_loader, torch.device("cuda", torch.cuda.current_device()), CAP, root_admitted=True)'
CTOR_AFTER = '        self.owner = _make_layer_owner(owned, torch, self.native, decode.decode_weight,\n            torch.device("cuda", torch.cuda.current_device()), self.plan)'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helper_source(source):
    require(hashlib.sha256(source.encode()).hexdigest() == HELPER_SHA, "Exact frozen actual RawTrainingScope source")
    seams = [("CAP = 16473784320", "CAP = 3045998592"), (CTOR_BEFORE, CTOR_AFTER)]
    current = source
    for before, after in seams:
        require(current.count(before) == 1 and after not in current, "One private helper seam")
        current = current.replace(before, after, 1)
    inverse = current
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "One helper inverse seam")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Complete byte inverse to original initialization/FSDP source")
    ast.parse(current)
    return current


def training_source(source):
    seams = [('                arithmetic.phase = "forward"',
              '                _layer_shard_phase("forward", repetition, batch_index)\n                arithmetic.phase = "forward"'),
             ('                arithmetic.phase = "backward"',
              '                _layer_shard_phase("backward", repetition, batch_index)\n                arithmetic.phase = "backward"'),
             ('                storage = torch.autograd.graph.save_on_cpu(pin_memory=False) if args.activation_storage == "cpu" else nullcontext()',
              '                _layer_shard_storage_guard(args.activation_storage)\n                storage = torch.autograd.graph.save_on_cpu(pin_memory=False) if args.activation_storage == "cpu" else nullcontext()')]
    current = source
    for before, after in seams:
        require(current.count(before) == 1 and after not in current, "Actual one-update training phase/storage seam")
        current = current.replace(before, after, 1)
    inverse = current
    for before, after in reversed(seams):
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Exact original tokens/objective/checkpoint/warm/reset/optimizer inverse")
    ast.parse(current)
    return current


class LayerProtocol:
    """Explicit phase/layer entries; no full-backward hooks or autograd views."""
    def __init__(self, policy, owner, entries, torch, dist):
        require(len(policy.text_model.layers) == 60 and len(entries) == 410 and owner.active,
                "Actual materialized original60/410 owner")
        self.policy, self.owner, self.entries, self.torch, self.dist = policy, owner, entries, torch, dist
        self.restores, self.phases = [], []
        self.current_phase = None
        self.closed = False
        self.device_sync_started = self.device_sync_returned = self.Work_waits_started = self.Work_waits_returned = 0
        self.layer_calls = self.private_VJP_calls = 0
        self.prepared_alias_verified = False

    def install(self):
        # Assign the scope's protocol object before this first mutation so a
        # partial install can always be restored by the enclosing scope.
        functions = {inspect.getclosurevars(m.forward.__func__).nonlocals.get("function")
                     for m, _, _, _ in self.entries}
        require(len(functions) == 1, "One actual private OwnerFixedBase autograd class")
        function = functions.pop()
        require(isinstance(function, type) and function.__name__ == "OwnerFixedBase", "Actual private VJP closure")
        old = function.__dict__["backward"]
        require(isinstance(old, staticmethod), "Actual static backward descriptor")
        callback = self.owner.native._native_prepared
        require(getattr(callback, "__self__", None) is self.owner
                and getattr(callback, "__func__", None) is self.owner.prepared.__func__,
                "Retained native prepared alias must bind subclass guards")
        self.prepared_alias_verified = True
        for index, layer in enumerate(self.policy.text_model.layers):
            had, old_local, original = "forward" in layer.__dict__, layer.__dict__.get("forward"), layer.forward
            def forward(_layer, *args, _index=index, _original=original, **kwargs):
                self.enter(_index)
                self.layer_calls += 1
                return _original(*args, **kwargs)  # preserve checkpoint early-stop
            replacement = MethodType(forward, layer)
            self.restores.append((layer, "forward", had, old_local, replacement))
            layer.forward = replacement
        def backward(ctx, gradient):
            require(self.current_phase == "backward" and ctx.spec["layer"] == self.owner.current_layer,
                    "Private VJP must consume current retained recomputed layer; never gathers per projection")
            self.owner.mark_stream()
            self.private_VJP_calls += 1
            return old.__func__(ctx, gradient)
        replacement = staticmethod(backward)
        self.restores.append((function, "backward", True, old, replacement))
        function.backward = replacement

    def phase(self, phase, repetition, batch):
        require((repetition, batch) in ((0, 0), (1, 0)) and phase in ("forward", "backward")
                and len(self.phases) < 4
                and (repetition, phase) == ((0, "forward"), (0, "backward"), (1, "forward"), (1, "backward"))[len(self.phases)],
                "Original warm0/reset/productive Adam1 four phases only")
        self.owner.begin_phase(phase)
        self.current_phase = phase
        self.phases.append((repetition, phase))

    def drain_FSDP(self):
        # Installed 2.13 FSDP's backward prefetch can leave a pending work on
        # another stream. Join Work objects before crossing communicators.
        expected_states = [module._get_fsdp_state() for module in
                           [*self.policy.text_model.layers, self.policy]]
        states = self.policy._get_fsdp_state()._state_ctx.all_states
        require({id(state) for state in states} == {id(state) for state in expected_states},
                "Actual lazy-initialized FSDP root state must close all60 layer plus root groups")
        groups = [group for state in states for group in state._fsdp_param_groups]
        seen = set()
        for group in groups:
            pending = group._all_gather_result
            work = None if pending is None else pending.all_gather_work
            if isinstance(work, self.dist.distributed_c10d.Work) and id(work) not in seen:
                self.Work_waits_started += 1
                work.wait()
                self.Work_waits_returned += 1
                seen.add(id(work))
        # Device-wide join covers FSDP's implicit all-gather, copy-in/out,
        # pending reduce-scatter and original consumer streams. No reset,
        # clearing results, tolerance, compute/reduction or env change.
        self.sync()

    def sync(self):
        self.device_sync_started += 1
        self.torch.cuda.synchronize(self.owner.device)
        self.device_sync_returned += 1

    def enter(self, layer):
        require(self.current_phase is not None, "Explicit original phase before layer forward/recompute")
        new_gather = self.owner.current_layer != layer
        if new_gather:
            self.drain_FSDP()
        self.owner.enter_layer(layer)
        if new_gather:
            # async_op=False orders the issuing stream, but completion before
            # resuming a different communicator is made explicit here.
            self.sync()

    def close(self, completed):
        errors = []
        if completed and (len(self.phases) != 4 or self.layer_calls != 240
                          or self.private_VJP_calls != 1400 or len(self.owner.visits) != 240
                          or self.owner.visit_index != 60):
            errors.append({"name": "completed_protocol", "type": "ValueError",
                           "message": "Actual warm/Adam1 protocol counts differ; no success promotion"})
        for target, name, had, old, replacement in reversed(self.restores):
            try:
                require(target.__dict__.get(name) is replacement, "Owned layer/VJP descriptor replaced")
                if had:
                    setattr(target, name, old)
                else:
                    delattr(target, name)
            except BaseException as error:
                errors.append({"name": name, "type": type(error).__name__, "message": str(error)[:2048]})
        self.restores.clear()
        self.closed = True
        return {"completed": completed, "phases": self.phases, "layer_forward_recompute_calls": self.layer_calls,
                "private_VJP_calls": self.private_VJP_calls, "cleanup_errors": errors,
                "methods_and_private_class_restored": not errors,
                "new_device_synchronizations_started": self.device_sync_started,
                "new_device_synchronizations_returned": self.device_sync_returned,
                "FSDP_Work_waits_started": self.Work_waits_started, "FSDP_Work_waits_returned": self.Work_waits_returned,
                "prepared_alias_subclass_guard_bound_at_install": self.prepared_alias_verified,
                "module_full_backward_hooks": 0, "performance_ready": False}


def make_scope_module(dist, binding_plan):
    """Compose private actual factory; caller owns new entry/AP/MF and receipts."""
    require(binding_plan["root_admitted"] is True and binding_plan["source_review_passed"] is True
            and binding_plan["activation_storage"] in ("cpu", "gpu")
            and binding_plan["rank_group"] == list(range(6)) and binding_plan["new_group_timeout_seconds"] == 120,
            "Default-off exact root-reviewed one-update binding contract")
    owner_module = load(OWNER, "private_same_stream_layer_owner_V2")
    def constructor(original, torch, native, decode, device, plan):
        require(plan["layer_sharded_binding"] == binding_plan, "Exact root binding in actual training plan")
        cls = owner_module.owner_class(original)
        return cls(torch, native, decode, device, dist, root_admitted=True, lifecycle_bound=True)
    namespace = {"__file__": str(HELPER), "__name__": "private_actual_sharded_RawTrainingScope",
                 "_make_layer_owner": constructor}
    exec(compile(helper_source(HELPER.read_text()), str(HELPER) + ":private_byte_inverse", "exec"), namespace)
    original_scope = namespace["RawTrainingScope"]
    class Scope(original_scope):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.protocol, self.raw_group, self.completed = None, None, False
            self.stats.update(scope="rank_equal_byte_shards_plus_one_synchronous_layer", original_global_raw_bytes=RAW_BYTES,
                              local_shard_bytes=LOCAL_BYTES, maximum_layer_buffer_bytes=LAYER_BYTES,
                              activation_storage=binding_plan["activation_storage"], expected_speed_gain=None)

        def preload_all_raw(self):
            require(self.owner is not None and self.binding is not None and self.raw_group is None,
                    "One original after-FSDP before-warmup local-shard setup")
            # All six ranks create exactly this one group, in the same setup
            # order, after original FSDP group creation and before warmup.
            self.raw_group = dist.new_group(ranks=list(range(6)), backend="nccl", timeout=timedelta(seconds=120))
            self.owner.group = self.raw_group
            self.owner.preload_all_shards()
            self.audit_raw()
            self.protocol = LayerProtocol(self.policy, self.owner, self.binding.entries, self.owner.torch, dist)
            self.protocol.install()
            self.stats["full_raw_preload_completed"] = True

        def audit_raw(self):
            super().audit_raw()
            for value, identity in self.owner.local_shards.values():
                require(namespace["owned_tensor_identity"](value) == identity, "Persistent local shard identity changed")
            require(self.owner.persistent_local_bytes in (0, LOCAL_BYTES)
                    and self.owner.gather_bytes <= LAYER_BYTES and self.owner.raw_bytes <= CAP,
                    "Original raw bit storage ownership bound")

        def storage_guard(self, value):
            require(value == binding_plan["activation_storage"], "Actual activation storage must match admitted cohort")

        def close(self):
            errors = []
            if self.protocol is not None:
                self.stats["layer_protocol"] = self.protocol.close(self.completed)
                if self.stats["layer_protocol"]["cleanup_errors"]:
                    errors.append("Layer/VJP restoration failed")
            if self.owner is not None and self.owner.active:
                self.stats.update(raw_gathers_started=self.owner.gather_calls_started,
                                  raw_gathers_returned=self.owner.gather_calls_returned,
                                  owner_eviction_stream_sync_calls=self.owner.eviction_sync_calls,
                                  owner_layer_visits=len(self.owner.visits))
                # Partial exceptions may leave an unrecorded native consumer.
                # Join all device work BEFORE releasing cache/raw/local views.
                try:
                    self.stats["cleanup_device_sync_started"] = 1
                    self.owner.torch.cuda.synchronize(self.owner.device)
                    self.stats["cleanup_device_sync_returned"] = 1
                except BaseException as error:
                    errors.append(type(error).__name__ + ": " + str(error)[:2048])
            try:
                closing_owner = self.owner
                super().close()
                if closing_owner is not None:
                    self.stats["owner_close_stream_sync_calls"] = closing_owner.close_sync_calls
            except BaseException as error:
                errors.append(type(error).__name__ + ": " + str(error)[:2048])
                # The original scope audits before close. A partial shard load
                # can fail that audit; still attempt ownership release.
                if self.owner is not None and self.owner.active:
                    try:
                        self.owner.close()
                    except BaseException as cleanup:
                        errors.append(type(cleanup).__name__ + ": " + str(cleanup)[:2048])
            # The unchanged original endpoint destroys all process groups on
            # success. A partial failure may leave our private raw group live.
            if self.raw_group is not None:
                try:
                    if dist.is_initialized():
                        dist.destroy_process_group(self.raw_group)
                        self.stats["raw_group_cleanup"] = "explicit_owned_group_on_partial_route"
                    else:
                        self.stats["raw_group_cleanup"] = "unchanged_original_endpoint_destroyed_all_groups"
                except BaseException as error:
                    errors.append(type(error).__name__ + ": " + str(error)[:2048])
                self.raw_group = None
            self.stats["sharded_cleanup_errors"] = errors
            require(not errors, "Layer-shard cleanup failed: " + repr(errors))
    namespace["RawTrainingScope"] = Scope
    original_context = namespace["route_context"]
    @contextmanager
    def route_context(native, output, rank, mode, plan, write):
        if mode == "control":
            with original_context(native, output, rank, mode, plan, write) as scope:
                yield scope
            return
        require(mode == "candidate", "Original two-arm mode contract")
        scope = Scope(native, output, rank, plan)
        primary, completed = None, False
        try:
            yield scope
            scope.audit_raw()
            scope.completed = completed = True
        except BaseException as error:
            primary = error
            raise
        finally:
            secondary = None
            try:
                scope.close()
            except BaseException as error:
                completed, secondary = False, error
            try:
                write(output / f"raw-resident-route-rank{rank}.json", {
                    "rank": rank, "mode": mode, "phase": plan["phase"], "completed": completed,
                    "actual_training_updates": 1 if completed else None, "stats": scope.stats,
                    "primary_failure_retained": primary is not None,
                    "no_numerical_training_quality_or_performance_promotion": True})
            except BaseException as error:
                secondary = secondary or error
            if secondary is not None:
                if primary is None:
                    raise secondary
                try:
                    primary.add_note("Layer-shard cleanup secondary: " + repr(secondary)[:4096])
                except BaseException:
                    pass
    namespace["route_context"] = route_context
    return namespace
