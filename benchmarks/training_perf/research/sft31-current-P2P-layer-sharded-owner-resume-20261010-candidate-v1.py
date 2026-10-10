"""Default-off byte-sharded RawOwner. No framework imports or training hook binding.

Caller must prove that every rank enters the same complete forward/backward
layer sequence, including nonreentrant recompute and all subsequent input VJPs.
raw()/prepared() never communicate; only explicit enter_layer() all-gathers.
"""
WORLD = 6
RAW_BYTES = 16473784320
LAYER_BYTES = 300367872
LOCAL_BYTES = RAW_BYTES // WORLD


def require(ok, message):
    if not ok:
        raise ValueError(message)


def layer_layout(shapes):
    """Canonical original q/scales byte fields; no per-stem padding/copy-out."""
    layers = {i: {"layer": i, "entries": [], "bytes": 0} for i in range(60)}
    for (path, stem), (n, k) in sorted(shapes.items()):
        pieces = stem.split(".")
        require(pieces[:3] == ["model", "language_model", "layers"]
                and n > 0 and n % 64 == 0 and k > 0 and k % 32 == 0,
                "Original packed layer geometry")
        layer = int(pieces[3])
        require(layer in layers, "Original layer index")
        item = layers[layer]
        qbytes, sbytes = n * k // 2, n * k // 16
        qoffset, soffset = item["bytes"], item["bytes"] + qbytes
        require(qoffset % 4 == 0 and soffset % 2 == 0, "Typed raw view alignment")
        item["entries"].append({"key": (path, stem), "shape": (n, k),
                                "qoffset": qoffset, "qbytes": qbytes,
                                "soffset": soffset, "sbytes": sbytes})
        item["bytes"] += qbytes + sbytes
    require(len(shapes) == 410 and sum(x["bytes"] for x in layers.values()) == RAW_BYTES
            and max(x["bytes"] for x in layers.values()) == LAYER_BYTES,
            "Exact410/60 original raw byte ledger")
    for item in layers.values():
        require(item["entries"] and item["bytes"] % WORLD == 0
                and (item["bytes"] // WORLD) % 4 == 0, "Equal aligned CUDA byte shards; no padding")
        item["shard_bytes"] = item["bytes"] // WORLD
    return layers


def spans(item, rank):
    """Setup-only intersections with this rank's contiguous layer-byte shard."""
    require(type(rank) is int and 0 <= rank < WORLD, "Physical rank mapping")
    begin, end = rank * item["shard_bytes"], (rank + 1) * item["shard_bytes"]
    output = []
    for entry in item["entries"]:
        for field, offset, length in [("weight_packed", entry["qoffset"], entry["qbytes"]),
                                      ("weight_scale", entry["soffset"], entry["sbytes"])]:
            lo, hi = max(begin, offset), min(end, offset + length)
            if lo < hi:
                output.append({"key": entry["key"], "field": field, "source_byte": lo - offset,
                               "local_byte": lo - begin, "bytes": hi - lo})
    require(sum(x["bytes"] for x in output) == item["shard_bytes"], "Complete local byte partition")
    return output


def load_local_shard(torch, item, rank, device):
    """Only setup reads the mmap checkpoint; no steady-state host loads."""
    from safetensors import safe_open
    output = torch.empty(item["shard_bytes"], dtype=torch.uint8, device=device)
    entries = {x["key"]: x for x in item["entries"]}
    plan = spans(item, rank)
    paths = {x["key"][0] for x in plan}
    require(len(paths) == 1, "One immutable original checkpoint")
    with safe_open(next(iter(paths)), framework="pt", device="cpu") as reader:
        for part in plan:
            path, stem = part["key"]
            entry = entries[(path, stem)]
            n, k = entry["shape"]
            value = reader.get_tensor(stem + "." + part["field"])
            packed = part["field"] == "weight_packed"
            require(value.device.type == "cpu" and value.is_contiguous()
                    and value.dtype == (torch.int32 if packed else torch.bfloat16)
                    and tuple(value.shape) == (n, k // (8 if packed else 32)), "Original mmap dtype/geometry")
            source = value.view(torch.uint8).reshape(-1)
            output.narrow(0, part["local_byte"], part["bytes"]).copy_(
                source.narrow(0, part["source_byte"], part["bytes"]), non_blocking=False)
    return output


def owner_class(original):
    """Subclass supplied exact RawOwner; original native preparation/VJP stay intact."""
    class LayerShardedOwner(original.RawOwner):
        def __init__(self, torch, native, decode_weight, device, dist, *, group=None,
                     root_admitted=False, lifecycle_bound=False, shard_loader=load_local_shard):
            require(root_admitted and lifecycle_bound, "Default-off; reviewed all-rank lifecycle binding required")
            require(dist.get_world_size(group) == WORLD and device.index == dist.get_rank(group),
                    "Original six-rank CUDA group/device mapping")
            def no_host_reload(*args):
                raise ValueError("No per-projection load or collective")
            super().__init__(torch, native, decode_weight, no_host_reload, device,
                             LOCAL_BYTES + LAYER_BYTES, root_admitted=True)
            self.dist, self.group, self.rank = dist, group, dist.get_rank(group)
            self.shard_loader = shard_loader
            self.layers, self.local_shards, self.layer_buffer = {}, {}, None
            self.current_layer, self.phase, self.visit_index = None, None, 0
            self.phase_order, self.visits, self.collective_layers, self.used_streams = (), [], [], []
            self.persistent_local_bytes, self.gather_bytes = 0, 0
            self.eviction_sync_calls = self.close_sync_calls = 0
            self.gather_calls_started = self.gather_calls_returned = 0

        def preload_all_shards(self):
            require(self.active and self.shapes and not self.local_shards, "Install exact meta ownership before setup")
            self.layers = layer_layout(self.shapes)
            for layer, item in self.layers.items():
                value = self.shard_loader(self.torch, item, self.rank, self.device)
                require(value.dtype == self.torch.uint8 and value.device == self.device
                        and value.is_contiguous() and value.numel() == item["shard_bytes"], "Exact local byte shard")
                self.local_shards[layer] = (value, original.tensor_identity(value))
                self.persistent_local_bytes += value.numel()
            require(self.persistent_local_bytes == LOCAL_BYTES, "Exact persistent local-shard byte cap")
            self.raw_bytes = self.persistent_local_bytes
            self.raw_peak_bytes = self.raw_bytes

        def begin_phase(self, phase):
            require(len(self.local_shards) == 60 and phase in ("forward", "backward"), "Setup and explicit phase")
            require((self.phase is None and phase == "forward") or
                    (self.visit_index == 60 and self.phase != phase), "Complete alternating layer phases")
            self.phase, self.visit_index = phase, 0
            self.phase_order = tuple(range(60)) if phase == "forward" else tuple(range(59, -1, -1))

        def mark_stream(self):
            stream = self.torch.cuda.current_stream(self.device)
            if stream not in self.used_streams:
                self.used_streams.append(stream)
            if self.layer_buffer is not None:
                self.layer_buffer.record_stream(stream)

        def enter_layer(self, layer):
            require(self.active and self.phase is not None, "Active explicit layer phase")
            if self.visits and self.visits[-1] == (self.phase, layer):
                require(self.current_layer == layer, "Repeated entry must retain current layer")
                return
            require(self.visit_index < 60 and layer == self.phase_order[self.visit_index], "Common monotonic layer protocol")
            if self.current_layer != layer:
                # First implementation is deliberately synchronous at layer eviction.
                # Every raw/prepared accessor records its consuming stream. No second
                # full layer allocation is allowed to overlap an old consumer.
                for stream in self.used_streams:
                    self.eviction_sync_calls += 1
                    stream.synchronize()
                self.native.clear_native_marlin_gpu_cache()
                self.raw_items.clear()
                self.layer_buffer, self.used_streams = None, []
                item = self.layers[layer]
                value, identity = self.local_shards[layer]
                require(original.tensor_identity(value) == identity, "Persistent shard mutation guard")
                output = self.torch.empty(item["bytes"], dtype=self.torch.uint8, device=self.device)
                self.gather_calls_started += 1
                self.dist.all_gather_into_tensor(output, value, group=self.group, async_op=False)
                self.gather_calls_returned += 1
                self.layer_buffer, self.current_layer = output, layer
                self.gather_bytes = output.numel()
                self.raw_bytes = self.persistent_local_bytes + self.gather_bytes
                require(self.gather_bytes <= LAYER_BYTES and self.raw_bytes <= self.raw_cap_bytes, "Persistent-plus-one-gather cap")
                self.raw_peak_bytes = max(self.raw_peak_bytes, self.raw_bytes)
                for entry in item["entries"]:
                    n, k = entry["shape"]
                    q = output.narrow(0, entry["qoffset"], entry["qbytes"]).view(self.torch.int32).reshape(n, k // 8)
                    scales = output.narrow(0, entry["soffset"], entry["sbytes"]).view(self.torch.bfloat16).reshape(n, k // 32)
                    self.raw_items[entry["key"]] = ((q, scales), tuple(original.tensor_identity(t) for t in (q, scales)))
                self.collective_layers.append((self.phase, layer))
            self.mark_stream()
            self.visits.append((self.phase, layer))
            self.visit_index += 1

        def raw(self, spec, stem):
            self.validate(spec)
            require(spec["layer"] == self.current_layer and (spec["path"], stem) in self.raw_items,
                    "Explicit collective layer entry required before raw use")
            values, identities = self.raw_items[(spec["path"], stem)]
            require(tuple(original.tensor_identity(t) for t in values) == identities, "Gathered raw view mutation guard")
            self.mark_stream()
            return values

        def prepared(self, spec, device):
            require(spec["layer"] == self.current_layer, "Explicit layer entry required before native preparation")
            self.mark_stream()
            return super().prepared(spec, device)

        def close(self):
            for stream in self.used_streams:
                self.close_sync_calls += 1
                stream.synchronize()
            super().close()
            self.layer_buffer, self.current_layer = None, None
            self.local_shards.clear()
            self.persistent_local_bytes = self.gather_bytes = 0
            self.used_streams.clear()

    return LayerShardedOwner
