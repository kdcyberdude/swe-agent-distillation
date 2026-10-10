"""CPU scalar observer of unchanged replicated-owner training; no Torch imports.

Records actual layer forward/recompute and private fixed-base VJP boundaries.
It deliberately avoids full-backward Module hooks, which insert autograd views.
No tensor reads/copies, CUDA calls or arithmetic changes are made by this helper.
"""
import inspect
from types import MethodType


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class Inventory:
    def __init__(self, policy, owner, entries, rank):
        require(owner.active and len(policy.text_model.layers) == 60 and len(entries) == 410,
                "Actual original materialized owner/60 layers/410 projections")
        self.rank, self.owner = rank, owner
        self.phase, self.repetition, self.batch = "ready", None, None
        self.events, self.restores, self.frames = [], [], []
        self.closed, self.failed_event_cap = False, False
        functions = set()
        for module, _, _, _ in entries:
            function = inspect.getclosurevars(module.forward.__func__).nonlocals.get("function")
            require(isinstance(function, type) and function.__name__ == "OwnerFixedBase",
                    "Actual privately created fixed-base autograd class closure")
            functions.add(function)
        require(len(functions) == 1, "One original owner autograd class for all410 projections")
        function = functions.pop()
        original_backward = function.__dict__["backward"]
        require(isinstance(original_backward, staticmethod), "Original static backward descriptor")
        self.record("install")
        try:
            for index, layer in enumerate(policy.text_model.layers):
                self.wrap_method(layer, "forward", index, "layer")
            self.wrap_method(owner, "raw", None, "raw")
            self.wrap_method(owner, "prepared", None, "prepared")
            def backward(ctx, gradient):
                spec = ctx.spec
                return self.observe("VJP", spec["layer"], spec["stem"],
                                    lambda: original_backward.__func__(ctx, gradient))
            replacement = staticmethod(backward)
            self.restores.append((function, "backward", True, original_backward, replacement))
            function.backward = replacement
        except BaseException:
            self.close(False)
            raise

    def record(self, kind, layer=None, stem=None, error=None):
        require(not self.closed, "Active scalar inventory")
        if len(self.events) >= 50000:
            self.failed_event_cap = True
            raise RuntimeError("Bounded50000 scalar events per rank; partial events retained")
        # No timestamp per event: ordering evidence, not CPU/GPU timing.
        self.events.append([len(self.events), kind, self.phase, self.repetition,
                            self.batch, layer, stem, len(self.frames), error])

    def observe(self, kind, layer, stem, call):
        self.record(kind + "_begin", layer, stem)
        self.frames.append((kind, layer, stem))
        error = None
        try:
            return call()
        except BaseException as caught:
            error = type(caught).__name__
            raise  # Preserve checkpoint early-stop and real training failures.
        finally:
            self.frames.pop()
            self.record(kind + "_end", layer, stem, error)

    def wrap_method(self, target, name, fixed_layer, kind):
        had_local = name in target.__dict__
        old_local = target.__dict__.get(name)
        original = getattr(target, name)
        def wrapped(_target, *args, **kwargs):
            spec = args[0] if kind in ("raw", "prepared") else None
            layer = spec["layer"] if spec is not None else fixed_layer
            stem = (args[1] if kind == "raw" else spec["stem"]) if spec is not None else None
            return self.observe(kind, layer, stem, lambda: original(*args, **kwargs))
        replacement = MethodType(wrapped, target)
        self.restores.append((target, name, had_local, old_local, replacement))
        setattr(target, name, replacement)

    def set_phase(self, phase, repetition, batch):
        require(phase in ("forward", "backward") and repetition in (0, 1) and batch == 0
                and not self.frames, "Original warmup and first productive batch phase boundary")
        self.phase, self.repetition, self.batch = phase, repetition, batch
        self.record("phase")

    def close(self, completed):
        require(not self.closed, "One observer cleanup")
        ownership_errors = []
        # Cleanup remains possible after an event-cap failure.
        for target, name, had_local, original, replacement in reversed(self.restores):
            if target.__dict__.get(name) is not replacement:
                ownership_errors.append(name)
            if had_local:
                setattr(target, name, original)
            else:
                delattr(target, name)
        self.restores.clear()
        self.closed = True
        return {"schema": "sft31_scalar_layer_protocol_inventory_v1", "rank": self.rank,
                "completed_training_export": completed, "events": self.events,
                "event_fields": ["sequence", "kind", "CPU_phase", "repetition", "batch",
                                 "layer", "raw_stem", "nested_depth", "exception_type"],
                "event_cap": 50000, "event_cap_reached": self.failed_event_cap,
                "live_frames_at_cleanup": list(self.frames), "ownership_errors": ownership_errors,
                "owned_methods_and_private_class_restored": not ownership_errors,
                "new_tensor_reads_or_copies": 0, "new_GPU_synchronizations": 0,
                "module_full_backward_hooks_installed": 0,
                "scope": "CPU dispatch order including recomputation/early stop and actual original fixed-weight VJP; not CUDA completion, timing or all-rank deadlock proof",
                "qualification": {k: False for k in ("numerical", "pilot", "broader_quality",
                                                       "performance", "hardware_limit")}}
