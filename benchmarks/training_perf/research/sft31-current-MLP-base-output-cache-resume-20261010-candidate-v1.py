"""Default-off selective frozen MLP-output cache prototype; no framework imports."""
from contextlib import contextmanager

MAX_BYTES = 11333468160
ROLES = ("gate_proj", "up_proj", "down_proj")

def require(ok, message):
    if not ok:
        raise ValueError(message)

class BaseOutputCache:
    """Caller must bind exact cycle/chunk and successful existing-join seams."""
    def __init__(self, owner, module_entries, identity, *, enabled=False,
                 replay_input_equivalence_admitted=False, layers=(), roles=(), cap_bytes=0):
        require(enabled and replay_input_equivalence_admitted,
            "Default-off: exact checkpoint replay input-equivalence contract must be admitted")
        require(layers and set(layers) <= set(range(60)) and roles and set(roles) <= set(ROLES)
            and 0 < cap_bytes <= MAX_BYTES, "Explicit selective layers/roles and existing card reserve")
        self.owner, self.identity = owner, identity
        # Retain only original module objects/immutable descriptors, no inputs/graph.
        self.modules = {(m._actor_native_marlin_spec["path"], m._actor_native_marlin_spec["stem"]): m
            for m, *_ in module_entries}
        self.layers, self.roles, self.cap_bytes = set(layers), set(roles), cap_bytes
        self.items, self.consumed = {}, set()
        self.bytes = self.peak_bytes = self.hits = self.misses = self.unconsumed_retired = 0
        self.cycle = self.active_chunk = None
        self.phase = None
        self.last_nonce = -1
        self.blocked_on_failed_join = False

    def begin_cycle(self, nonce, adam_step, batch_sha, tokens):
        require(not self.items and self.active_chunk is None and not self.blocked_on_failed_join
            and type(nonce) is int and nonce > self.last_nonce and type(adam_step) is int
            and adam_step >= 0 and len(batch_sha) == 64 and 0 < tokens <= 1952,
            "Fresh cycle nonce separates warmup/reset/Adam steps; prior cache must be retired")
        self.cycle = (self.owner.generation, nonce, adam_step, batch_sha, tokens)
        self.last_nonce = nonce
        self.phase = "forward"
        self.consumed.clear()

    def begin_backward(self):
        expected = len(self.layers) * len(self.roles) * (1 + (self.cycle[-1] > 1024))
        require(self.phase == "forward" and self.active_chunk is None and len(self.items) == expected,
            "All selected original-forward entries precede one matching replay phase")
        self.phase = "backward"

    @contextmanager
    def chunk(self, layer, ordinal, rows):
        require(self.cycle is not None and self.active_chunk is None and not self.blocked_on_failed_join
            and layer == self.owner.current_layer and ordinal in (0, 1)
            and rows == min(1024, self.cycle[-1] - 1024 * ordinal) and rows > 0,
            "Original MLP token chunks and current sharded layer")
        self.active_chunk = (layer, ordinal, rows)
        try:
            yield
        finally:
            self.active_chunk = None

    def get(self, inputs, spec):
        # OwnerFixedBase already creates fresh ctx.spec/owner_generation first.
        self.owner.validate(spec)
        role = spec["stem"].rsplit(".", 1)[-1]
        if spec["layer"] not in self.layers or role not in self.roles or ".mlp." not in spec["stem"]:
            return self.owner.native._native_forward(inputs, spec)
        require(self.active_chunk is not None and self.cycle[0] == self.owner.generation
            and self.active_chunk[0] == spec["layer"] == self.owner.current_layer
            and inputs.dtype == self.owner.torch.bfloat16 and inputs.device == self.owner.device
            and tuple(inputs.shape) == (1, self.active_chunk[2], spec["shape"][1]),
            "Admitted original represented BF16 input geometry")
        module = self.modules[(spec["path"], spec["stem"])]
        require(module._actor_native_marlin_spec == spec, "Exact original logical module/spec")
        key = (self.cycle, self.active_chunk, id(module), spec["path"], spec["stem"],
            tuple(sorted(spec.items())))
        shape = (*inputs.shape[:-1], spec["shape"][0])
        size = self.active_chunk[2] * spec["shape"][0] * 2
        if self.phase == "backward":
            # Re-gathered storage addresses differ; validate every original group
            # member through the current owner's raw/version guard before reuse.
            for stem in set(spec["group_stems"]):
                self.owner.raw(spec, stem)
            require(key in self.items and key not in self.consumed,
                "Exactly one selected replay per original chunk/module; no fallback")
            value, stamp, stored_size = self.items[key]
            require(self.identity(value) == stamp and stored_size == size,
                "Private detached cached output remains immutable")
            # Independent storage avoids any Function-output alias/consumer mutation.
            result = value.detach().clone()
            self.check_output(result, shape)
            self.consumed.add(key)
            self.hits += 1
        else:
            require(self.phase == "forward" and key not in self.items
                and self.bytes + size <= self.cap_bytes, "Unique original forward and pre-allocation cap")
            result = self.owner.native._native_forward(inputs, spec)
            self.check_output(result, shape)
            value = result.detach().clone()
            self.check_output(value, shape)
            stamp = self.identity(value)
            # Commit only after successful native call/clone/descriptor checks.
            self.items[key] = (value, stamp, size)
            self.bytes += size
            self.peak_bytes = max(self.peak_bytes, self.bytes)
            self.misses += 1
        self.check_output(result, shape)
        return result

    def check_output(self, value, shape):
        require(tuple(value.shape) == shape and value.dtype == self.owner.torch.bfloat16
            and value.device == self.owner.device and value.is_contiguous()
            and value.grad_fn is None and not value.requires_grad,
            "Bare BF16 CUDA base result, independent of Function graph wrapping")

    def retire_after_existing_joins(self, layer, *, FSDP_join_returned, device_join_returned,
                                    used_stream_joins_returned):
        # layer=None is terminal/cycle-end retirement, including partial FW failure.
        require(self.active_chunk is None and (layer is None or self.phase == "backward"),
            "Retire after layer replay/VJPs or terminal existing joins")
        if not (FSDP_join_returned and device_join_returned and used_stream_joins_returned):
            self.blocked_on_failed_join = True
            raise RuntimeError("Required existing join failed: retain all cached outputs")
        keys = [key for key in self.items if layer is None or key[1][0] == layer]
        for key in keys:
            value, stamp, size = self.items[key]
            require(self.identity(value) == stamp, "Private cache version/geometry unchanged at retirement")
        for key in keys:
            self.unconsumed_retired += key not in self.consumed
            self.bytes -= self.items.pop(key)[2]
            self.consumed.discard(key)
        require(self.bytes >= 0, "Exact retained-output byte ledger")

def owner_source(source):
    """Exact minimal owner seam: ctx/spec and entire original backward unchanged."""
    before = "            return native._native_forward(inputs, spec)"
    after = "            return owner._mlp_base_output_cache.get(inputs, spec)"
    require(source.count(before) == 1, "One exact OwnerFixedBase native forward seam")
    changed = source.replace(before, after, 1)
    require(changed.count(after) == 1 and changed.replace(after, before, 1) == source,
        "Whole OwnerFixedBase source inverse")
    return changed
