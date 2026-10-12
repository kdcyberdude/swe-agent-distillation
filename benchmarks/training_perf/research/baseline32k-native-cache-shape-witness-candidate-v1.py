"""Default-off native cache/attention shape witnesses; no framework imports.

Install only in a NEW source-pinned worker at a verified native frontend seam.
These wrappers do not establish execution coverage inside an opaque compiler.
"""
import functools
import json


class ShapeWitness:
    def __init__(self, device_map, *, enabled=False):
        assert type(enabled) is bool
        assert all(type(k) is str and type(v) is int and 0 <= v <= 5
                   for k, v in device_map.items())
        self.device_map = dict(device_map)
        self.enabled = enabled
        self.rows = []
        self.bytes = 0
        self.errors = []
        self.overflow = False
        self.counts = {}

    def tensor(self, value):
        if value is None:
            return None
        shape = tuple(value.shape)
        assert len(shape) <= 8 and all(type(x) is int and x >= 0 for x in shape)
        device = str(value.device)
        strides = tuple(value.stride())
        assert len(strides) == len(shape) and all(type(x) is int for x in strides)
        return {"shape": shape, "stride": strides, "dtype": str(value.dtype),
                "device": device, "physical_gpu": self.device_map.get(device)}

    @staticmethod
    def positions(value):
        # Never call tensor .item/.min/.max/.cpu. Host lists must already exist.
        if type(value) not in (list, tuple) or len(value) > 32768:
            return {"min": None, "max": None, "scope": "No host position ledger"}
        if not value or not all(type(x) is int and x >= 0 for x in value):
            return {"min": None, "max": None, "scope": "Unsupported host positions"}
        return {"min": min(value), "max": max(value),
                "scope": "Exact supplied host-list positions only"}

    def retain(self, kind, layer, make):
        if not self.enabled or self.overflow:
            return
        total = sum(n for (k, index, _), n in self.counts.items()
                    if k == kind and index == layer["layer_index"])
        if total >= (2 if kind == "cache_update_return" else 3):
            return
        try:
            row = make()
            qlen = row.get("Q", {}).get("shape", [0, 0, 0])[-2] if row.get("Q") else None
            # Shape bucket is explicit; one-query prefill is not proved decode.
            bucket = "one_query" if qlen == 1 else "multi_query" if qlen else "unknown"
            key = (kind, layer["layer_index"], bucket)
            limit = 2 if bucket != "multi_query" else 1
            if self.counts.get(key, 0) >= limit:
                return
            row.update(kind=kind, layer=dict(layer), shape_bucket=bucket,
                       generation_phase="UNKNOWN without caller execution ledger",
                       ordinal=len(self.rows), storage_alias="UNKNOWN")
            size = len(json.dumps(row, allow_nan=False).encode()) + 2
            if len(self.rows) >= 64 or self.bytes + size > 61440:
                self.overflow = True
                return
            self.rows.append(row)
            self.bytes += size
            self.counts[key] = self.counts.get(key, 0) + 1
        except (TimeoutError, InterruptedError, KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            if len(self.errors) < 8:
                self.errors.append({"kind": kind, "error_type": type(error).__name__[:80]})

    def wrap_attention(self, original, layer):
        """Original attention interface: module,Q,K,V,mask then native kwargs."""
        layer = self._layer(layer)

        @functools.wraps(original)
        def call(*args, **kwargs):
            if self.enabled and not self.overflow:
                def make():
                    def operand(index, key):
                        return args[index] if len(args) > index else kwargs.get(key)
                    q, k, v = operand(1, "query"), operand(2, "key"), operand(3, "value")
                    mask = operand(4, "attention_mask")
                    scalar = {name: kwargs.get(name) if type(kwargs.get(name))
                              in (int, float, bool, type(None)) else "UNKNOWN non-scalar"
                              for name in ("is_causal", "scaling", "sliding_window", "dropout")}
                    return {"Q": self.tensor(q), "K": self.tensor(k), "V": self.tensor(v),
                            "mask": self.tensor(mask), "native_scalar_kwargs": scalar,
                            "cache_position": self.positions(kwargs.get("cache_position")),
                            "valid_KV_extent": None,
                            "valid_extent_scope": "Actual mask/host cache ledger required",
                            "K_is_V_object": k is v}
                self.retain("attention_dispatch", layer, make)
            return original(*args, **kwargs)
        return call

    def wrap_cache_update(self, original, layer):
        """Wrap a bound native CacheLayer.update without changing its context."""
        layer = self._layer(layer)

        @functools.wraps(original)
        def call(*args, **kwargs):
            output = original(*args, **kwargs)
            if self.enabled and not self.overflow:
                def make():
                    owner = original.__self__
                    capacity = getattr(owner, "max_cache_len", None)
                    capacity = capacity if type(capacity) is int else None
                    k, v = output
                    return {"Q": None, "K": self.tensor(k), "V": self.tensor(v),
                            "incoming_K": self.tensor(args[0] if args else kwargs.get("key_states")),
                            "incoming_V": self.tensor(args[1] if len(args) > 1 else kwargs.get("value_states")),
                            "allocated_capacity_tokens": capacity,
                            "backing_K": self.tensor(getattr(owner, "keys", None)),
                            "backing_V": self.tensor(getattr(owner, "values", None)),
                            "returned_K_is_backing_object": k is getattr(owner, "keys", None),
                            "returned_V_is_backing_object": v is getattr(owner, "values", None),
                            "K_is_V_object": k is v,
                            "cache_position": self.positions(kwargs.get("cache_position")),
                            "valid_KV_extent": None,
                            "valid_extent_scope": "Native cumulative_length is not read or reduced"}
                self.retain("cache_update_return", layer, make)
            return output
        return call

    @staticmethod
    def _layer(layer):
        assert set(layer) == {"layer_index", "layer_type", "shared", "producer_layer"}
        assert type(layer["layer_index"]) is int and type(layer["shared"]) is bool
        assert type(layer["layer_type"]) is str and len(layer["layer_type"]) <= 128
        assert layer["producer_layer"] is None or type(layer["producer_layer"]) is int
        return dict(layer)

    def snapshot(self):
        return {"schema": "baseline32k_native_cache_shape_witness_v1",
                "enabled": self.enabled, "rows": list(self.rows),
                "metadata_errors": list(self.errors), "overflow": self.overflow,
                "encoded_row_bytes": self.bytes, "execution_coverage_qualified": False,
                "actual_cache_position_or_valid_mask_coverage_qualified": False,
                "MFU": None, "physical_wire_bandwidth": None}
