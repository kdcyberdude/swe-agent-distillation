"""Default-off owner-private cache; unchanged decoder, at most one current layer.

No framework import. Only a future independently admitted recipe may enable this.
Device/FSDP join receipts are supplied at exact frozen binding seams; used-stream
joins finish in the owner before evict_after_join. A failed join retains ownership.
"""
MAX_LAYER_BYTES = 1067974656


def require(ok, message):
    if not ok:
        raise ValueError(message)


class CurrentLayerDecodedCache:
    def __init__(self, owner, tensor_identity, *, enabled=False, cap_bytes=MAX_LAYER_BYTES):
        require(type(enabled) is bool and type(cap_bytes) is int
                and 0 < cap_bytes <= MAX_LAYER_BYTES, "Explicit bounded decoded-cache configuration")
        self.owner, self.identity, self.enabled, self.cap_bytes = owner, tensor_identity, enabled, cap_bytes
        self.items, self.pending, self.layer_token, self.device_join = {}, None, None, None
        self.bytes = self.peak_bytes = self.hits = self.misses = self.evictions = 0

    def get(self, spec, q, scales):
        if not self.enabled:
            return self.owner.decode_weight(q, scales)
        owner = self.owner
        require(owner.active and spec["layer"] == owner.current_layer,
                "Decoded lookup follows active current-layer raw validation")
        values, stored = owner.raw_items[(spec["path"], spec["stem"])]
        actual = tuple(self.identity(t) for t in (q, scales))
        require(values[0] is q and values[1] is scales and actual == stored,
                "Exact validated retained raw objects and semantic view identities")
        token = (owner.generation, owner.current_layer)
        require(self.layer_token in (None, token) and self.pending is None,
                "Old layer or failed decode remains owned until its existing joins")
        key = (*token, spec["path"], spec["stem"], actual)
        if key in self.items:
            raw, weight, identity = self.items[key]
            require(raw[0] is q and raw[1] is scales and self.identity(weight) == identity,
                    "Cached raw objects or private BF16 decoded weight changed")
            self.hits += 1
            return weight
        n, k = spec["shape"]
        expected = 2 * n * k
        require(self.bytes + expected <= self.cap_bytes, "One-layer decoded cap checked before allocation")
        self.layer_token = token
        weight = owner.decode_weight(q, scales)
        # Retain even an invalid returned decode until the existing joins. No
        # further decode is allowed after a partial validation failure.
        self.pending = ((q, scales), weight)
        self.bytes += expected
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        require(tuple(weight.shape) == tuple(spec["shape"])
                and weight.dtype == owner.torch.bfloat16 and weight.device == owner.device
                and weight.is_contiguous(), "Original temporary BF16 W differs")
        self.items[key] = ((q, scales), weight, self.identity(weight))
        self.pending = None
        self.misses += 1
        return weight

    def begin_device_join(self):
        if self.enabled:
            self.device_join = None

    def note_device_join(self, kind, target):
        if self.enabled:
            require(kind in ("layer", "close"), "Only exact existing layer/close join receipts")
            self.device_join = (self.owner.generation, self.owner.current_layer, kind, target)

    def evict_after_join(self, kind, target):
        if not self.enabled:
            return
        expected = (self.owner.generation, self.owner.current_layer, kind, target)
        require(not (self.items or self.pending) or self.device_join == expected,
                "Retain decoded weights unless the required device/FSDP join returned")
        # The source seam is AFTER every existing used-stream synchronize and
        # BEFORE either native prepared or raw views are released.
        self.items.clear()
        self.pending = self.layer_token = self.device_join = None
        self.bytes = 0
        self.evictions += 1
