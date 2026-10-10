"""Source-only private module composition; no worker, GPU or frozen-module edits."""
import ast
import hashlib
import json
import sys
from types import SimpleNamespace

PINS = {
    "raw": "4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98",
    "shard1": "3200c63e0994684f10ecf0f8b200892621196156284910e3f2515e2e61eb436e",
    "shard2": "37a092ae2cc8223892a510a259bfc2a724ce36021ac58bfeb3f5e91b18bd373d",
    "binding1": "d5640c8f91029939c1a27f91bdf1b32a56ec3be84d78555dc08911d6c34a6edb",
    "binding2": "987696fa52f1a78a80a0d0c59f9c5f53e9f9d8f4e3bb60d1a13fce06dde14d71",
}
RAW_SEAMS = (("            weight = owner.decode_weight(q, scales)",
              "            weight = owner.decoded_weight_cache.get(ctx.spec, q, scales)"),)
SHARD_SEAMS = (
    ("            self.gather_calls_started = self.gather_calls_returned = 0",
     "            self.gather_calls_started = self.gather_calls_returned = 0\n"
     "            self.decoded_weight_cache = _DecodedCache(self, original.tensor_identity, enabled=_cache_enabled)"),
    ("                self.native.clear_native_marlin_gpu_cache()",
     "                self.decoded_weight_cache.evict_after_join(\"layer\", layer)\n"
     "                self.native.clear_native_marlin_gpu_cache()"),
    ("            super().close()", "            self.decoded_weight_cache.evict_after_join(\"close\", None)\n"
     "            super().close()"),
)
BINDING_SEAMS = (
    ('    seams = [("CAP = 16473784320", "CAP = 3045998592"), (CTOR_BEFORE, CTOR_AFTER)]',
     '    seams = [("CAP = 16473784320", "CAP = 3045998592"), (CTOR_BEFORE, CTOR_AFTER),\n'
     '             (\'        owned = load(OWNER, "private_training_raw_owner")\',\n'
     '              "        owned = _decoded_cache_owner_module")]'),
    ('    owner_module = load(OWNER, "private_same_stream_layer_owner_V2")',
     '    owner_module = _decoded_cache_sharded_module'),
    ('                 "_make_layer_owner": constructor}',
     '                 "_make_layer_owner": constructor, "_decoded_cache_owner_module": _decoded_cache_owner_module}'),
    ("            self.drain_FSDP()\n        self.owner.enter_layer(layer)",
     "            self.owner.decoded_weight_cache.begin_device_join()\n"
     "            self.drain_FSDP()\n"
     '            self.owner.decoded_weight_cache.note_device_join("layer", layer)\n'
     "        self.owner.enter_layer(layer)"),
    ('                    self.stats["cleanup_device_sync_started"] = 1',
     '                    self.owner.decoded_weight_cache.begin_device_join()\n'
     '                    self.stats["cleanup_device_sync_started"] = 1'),
    ('                    self.stats["cleanup_device_sync_returned"] = 1',
     '                    self.stats["cleanup_device_sync_returned"] = 1\n'
     '                    self.owner.decoded_weight_cache.note_device_join("close", None)'),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def transform(source, seams):
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1 and after not in changed, "One exact private decoded-cache seam")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "One decoded-cache source inverse")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Complete source inverse outside explicitly owned seams")
    ast.parse(changed)
    return changed


def definition(source, name):
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name]
    require(len(nodes) == 1, "One exact frozen source definition: " + name)
    return ast.get_source_segment(source, nodes[0])


def source_packet(sources):
    require(set(sources) == set(PINS), "Exact bounded frozen source set")
    for key, digest in PINS.items():
        require(hashlib.sha256(sources[key].encode()).hexdigest() == digest, "Frozen source pin: " + key)
    return {"raw": transform(sources["raw"], RAW_SEAMS),
            "shard1": transform(sources["shard1"], SHARD_SEAMS),
            "binding1": transform(sources["binding1"], BINDING_SEAMS)}


def private_modules(sources, cache_class, *, enabled=False, filename="private_decoded_cache_source"):
    """Compose copies only; future worker admission remains a separate root task.

    Scalar proofs may enable this against stand-ins. Calling this function does
    not create an owner, policy, device, communicator, job or training worker.
    """
    packet = source_packet(sources)
    raw_ns = {"__file__": filename, "__name__": "private_decoded_raw_owner"}
    exec(compile(packet["raw"], filename + ":raw", "exec"), raw_ns)
    raw = SimpleNamespace(**raw_ns)
    shard_ns = {"_DecodedCache": cache_class, "_cache_enabled": enabled}
    exec(compile(packet["shard1"], filename + ":shard1", "exec"), shard_ns)
    v2_ns = {"baseline": SimpleNamespace(**shard_ns), "load_local_shard": shard_ns["load_local_shard"]}
    exec(compile(definition(sources["shard2"], "owner_class"), filename + ":same_stream", "exec"), v2_ns)
    sharded = SimpleNamespace(**{**shard_ns, "owner_class": v2_ns["owner_class"]})
    binding_ns = {"__file__": filename, "__name__": "private_decoded_layer_binding",
                  "_decoded_cache_owner_module": raw, "_decoded_cache_sharded_module": sharded}
    exec(compile(packet["binding1"], filename + ":binding1", "exec"), binding_ns)
    binding = SimpleNamespace(**binding_ns)
    # Reuse the frozen V2 primary/secondary semantics exactly, without its
    # disk loader or any mutation of the live/frozen binding module.
    v2_names = {"TAIL_BEFORE", "TAIL_AFTER", "SEAMS", "retain_secondaries", "corrected_source"}
    v2_nodes = []
    for node in ast.parse(sources["binding2"]).body:
        if isinstance(node, ast.FunctionDef) and node.name in v2_names:
            v2_nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in v2_names for t in node.targets):
            v2_nodes.append(node)
    v2_tail_ns = {**binding_ns, "baseline": binding, "json": json, "sys": sys}
    exec(compile(ast.Module(body=v2_nodes, type_ignores=[]), filename + ":binding2", "exec"), v2_tail_ns)
    body = v2_tail_ns["corrected_source"](definition(packet["binding1"], "make_scope_module"))
    final_ns = {**binding_ns, "_retain_layer_shard_secondaries": v2_tail_ns["retain_secondaries"]}
    exec(compile(body, filename + ":scope", "exec"), final_ns)
    binding.make_scope_module = final_ns["make_scope_module"]
    binding.retain_secondaries = v2_tail_ns["retain_secondaries"]
    return raw, sharded, binding
