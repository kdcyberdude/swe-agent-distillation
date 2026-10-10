"""Bounded real-module/control-flow proof with scalar tensor metadata and tiny bytes."""
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace, ModuleType

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
pins, read_bytes, checks = [], 0, []


def read(path, expected=None):
    global read_bytes
    raw = path.read_bytes()
    read_bytes += len(raw)
    assert read_bytes <= 32 * 2**20
    digest = hashlib.sha256(raw).hexdigest()
    assert expected is None or digest == expected
    pins.append({"path": str(path), "bytes": len(raw), "sha256": digest})
    return raw


def load(path, name):
    read(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(ok, name):
    assert ok, name
    checks.append(name)


def rejected(fn, name):
    try:
        fn()
    except ValueError:
        checks.append(name)
    else:
        raise AssertionError(name)


class Vector:
    """Metadata only: sizes do not allocate or represent numerical tensor contents."""
    next_pointer = 1024
    widths = {"u8": 1, "i32": 4, "bf16": 2}
    def __init__(self, shape, dtype, device, *, pointer=None, offset=0, data=None):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.dtype, self.device, self.offset, self._version = dtype, device, offset, 0
        Vector.next_pointer += 1000000000
        self.pointer = Vector.next_pointer if pointer is None else pointer
        self.data = data
    def numel(self):
        return math.prod(self.shape)
    def is_contiguous(self):
        return True
    def stride(self):
        return tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))
    def storage_offset(self):
        return self.offset // self.widths[self.dtype]
    def data_ptr(self):
        return self.pointer + self.offset
    def narrow(self, dim, start, size):
        assert dim == 0 and len(self.shape) == 1 and start >= 0 and start + size <= self.numel()
        return Vector(size, self.dtype, self.device, pointer=self.pointer,
                      offset=self.offset + start * self.widths[self.dtype], data=self.data)
    def view(self, dtype):
        length = self.numel() * self.widths[self.dtype]
        assert self.offset % self.widths[dtype] == 0 and length % self.widths[dtype] == 0
        return Vector(length // self.widths[dtype], dtype, self.device,
                      pointer=self.pointer, offset=self.offset, data=self.data)
    def reshape(self, *shape):
        if shape == (-1,):
            shape = (self.numel(),)
        assert math.prod(shape) == self.numel()
        return Vector(shape, self.dtype, self.device, pointer=self.pointer, offset=self.offset, data=self.data)
    def copy_(self, source, *, non_blocking=False):
        assert non_blocking is False and self.dtype == source.dtype == "u8" and self.numel() == source.numel()
        self.data[self.offset:self.offset + self.numel()] = source.data[source.offset:source.offset + source.numel()]
        return self
    def record_stream(self, stream):
        pass


def main():
    started = time.perf_counter()
    assert os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.alarm(60)
    read(Path(__file__).resolve())
    candidate = load(H / (PREFIX + "candidate-v1.py"), "byte_sharded_owner_source_proof")
    original_path = H / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py"
    read(original_path, "4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98")
    original = load(original_path, "unchanged_actual_RawOwner_for_byte_shard_proof")
    ledger = json.loads(read(H / "sft31-packed-layer-owner-full-v1-plan.json",
                            "66d30c3938d5008e22e8ddc9813ead02988dd5ea03b88b842415ef80724737f6"))
    g = json.loads(read(H / "sft31-current-GPU-accum-original6-resume-20261010-preparation-v1.json"))
    check(ledger["checkpoint_identity"]["stat"] == g["checkpoint_identity"]["stat"]
          and ledger["checkpoint_identity"]["header_sha256"] == g["checkpoint_identity"]["header_sha256"], "Retained exact checkpoint metadata joins current G")
    path = ledger["checkpoint_identity"]["path"]
    shapes = {(path, stem): tuple(x["shape"]) for stem, x in ledger["layouts"].items()}
    layers = candidate.layer_layout(shapes)
    check(len(shapes) == 410 and len(layers) == 60, "Actual retained410/60 inventory")
    check(sum(x["bytes"] for x in layers.values()) == 16473784320, "Actual raw byte total")
    check(sum(x["shard_bytes"] for x in layers.values()) == 2745630720, "Exact contiguous-byte local storage, no padding")
    check([x["bytes"] for x in layers.values()].count(269402112) == 50
          and [x["bytes"] for x in layers.values()].count(300367872) == 10, "50 sliding and10 full layer byte totals")
    for rank in range(6):
        for item in layers.values():
            parts = candidate.spans(item, rank)
            check(sum(x["bytes"] for x in parts) == item["shard_bytes"], f"Exact contiguous span coverage rank{rank}/layer{item['layer']}")
    # Independent tiny byte oracle includes all sign/NaN-looking bit patterns;
    # no floating conversion occurs. Use uneven field intersections explicitly.
    toy = {"bytes": 72, "shard_bytes": 12, "entries": [
        {"key": ("toy", "a"), "shape": (2, 32), "qoffset": 0, "qbytes": 32, "soffset": 32, "sbytes": 4},
        {"key": ("toy", "b"), "shape": (2, 32), "qoffset": 36, "qbytes": 32, "soffset": 68, "sbytes": 4}]}
    fields = {(e["key"], field): bytes((17 * i + 255) % 256 for i in range(size))
              for e in toy["entries"] for field, size in [("weight_packed", e["qbytes"]), ("weight_scale", e["sbytes"])]}
    reference = b"".join(fields[(e["key"], f)] for e in toy["entries"] for f in ["weight_packed", "weight_scale"])
    shards = []
    for rank in range(6):
        shard = bytearray(12)
        for part in candidate.spans(toy, rank):
            blob = fields[(part["key"], part["field"])]
            shard[part["local_byte"]:part["local_byte"] + part["bytes"]] = blob[part["source_byte"]:part["source_byte"] + part["bytes"]]
        shards.append(bytes(shard))
    check(b"".join(shards) == reference, "Pure-byte partition and rank-major concatenation exact oracle")
    # Real setup-loader body, with a tiny byte-backed safetensors API spy.
    cpu = SimpleNamespace(type="cpu")
    fake_safetensors = ModuleType("safetensors")
    class Reader:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get_tensor(self, key):
            stem, field = key.split(".")
            packed = field == "weight_packed"
            return Vector((2, 4 if packed else 1), "i32" if packed else "bf16", cpu,
                          data=bytearray(fields[(("toy", stem), field)]))
    def safe_open(path, *, framework, device):
        assert (path, framework, device) == ("toy", "pt", "cpu")
        return Reader()
    fake_safetensors.safe_open = safe_open
    tiny_torch = SimpleNamespace(uint8="u8", int32="i32", bfloat16="bf16",
        empty=lambda shape, *, dtype, device: Vector(shape, dtype, device, data=bytearray(shape)))
    before_module = sys.modules.get("safetensors")
    sys.modules["safetensors"] = fake_safetensors
    try:
        loaded = [candidate.load_local_shard(tiny_torch, toy, rank, SimpleNamespace(type="cuda", index=rank))
                  for rank in range(6)]
        check(b"".join(bytes(x.data) for x in loaded) == reference, "Real setup-loader API and copy body preserve tiny original I32/BF16 bits")
    finally:
        if before_module is None:
            del sys.modules["safetensors"]
        else:
            sys.modules["safetensors"] = before_module
    # Execute the REAL installed compatibility wrapper body with a signature-
    # bound terminal spy. Its decorators are omitted to avoid framework import.
    api_path = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py"
    api_source = read(api_path).decode()
    function = copy.deepcopy(next(x for x in ast.parse(api_source).body
                                  if isinstance(x, ast.FunctionDef) and x.name == "all_gather_into_tensor"))
    function.decorator_list = []
    calls = []
    def all_gather_single(output_tensor, input_tensor, group=None, async_op=False):
        inspect.signature(all_gather_single).bind(output_tensor, input_tensor, group, async_op)
        assert output_tensor.dtype == input_tensor.dtype == "u8" and async_op is False
        assert output_tensor.numel() == 6 * input_tensor.numel()
        calls.append((output_tensor.numel(), input_tensor.numel(), group, async_op))
    api_scope = {"all_gather_single": all_gather_single}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(api_path), "exec"), api_scope)
    api = api_scope["all_gather_into_tensor"]
    check(str(inspect.signature(api)) == "(output_tensor, input_tensor, group=None, async_op=False)", "Actual installed all_gather_into_tensor signature and forwarding body")
    device = SimpleNamespace(type="cuda", index=0)
    syncs = []
    stream = SimpleNamespace(synchronize=lambda: syncs.append(True))
    torch = SimpleNamespace(uint8="u8", int32="i32", bfloat16="bf16",
                            cuda=SimpleNamespace(current_stream=lambda _device: stream),
                            empty=lambda shape, *, dtype, device: Vector(shape, dtype, device))
    native = SimpleNamespace(_CPU_CACHE={}, _GPU_CACHE={}, _CPU_PREPARED_MIRROR_ENABLED=False,
                             _NO_CPU_MIRROR_DEVICE=None, _native_prepared=lambda *a: None,
                             clear_native_marlin_gpu_cache=lambda: None,
                             checkpoint_stat=lambda _path: tuple(ledger["checkpoint_identity"]["stat"]))
    saved_prepared = native._native_prepared
    dist = SimpleNamespace(get_world_size=lambda group: 6, get_rank=lambda group: 0, all_gather_into_tensor=api)
    cls = candidate.owner_class(original)
    rejected(lambda: cls(torch, native, None, device, dist), "Actual new constructor default-off gate")
    owner = cls(torch, native, None, device, dist, root_admitted=True, lifecycle_bound=True,
                shard_loader=lambda torch, item, rank, device: Vector(item["shard_bytes"], torch.uint8, device))
    owner.shapes, owner.active = shapes, True
    specs = {key: {"path": key[0], "stem": key[1], "shape": shape,
                   "layer": int(key[1].split(".")[3]), "checkpoint_stat": tuple(ledger["checkpoint_identity"]["stat"])}
             for key, shape in shapes.items()}
    owner.descriptors = {key: tuple(sorted(spec.items())) for key, spec in specs.items()}
    native._native_prepared = owner.prepared
    owner.preload_all_shards()
    check(owner.persistent_local_bytes == 2745630720, "Actual candidate preload control-flow with metadata-only allocation spies")
    owner.begin_phase("forward")
    rejected(lambda: owner.enter_layer(1), "Out-of-order explicit layer entry rejected before communication")
    for phase, order in [("forward", range(60)), ("backward", range(59, -1, -1))]:
        if phase == "backward":
            owner.begin_phase(phase)
        for layer in order:
            owner.enter_layer(layer)
            before = len(calls)
            owner.enter_layer(layer)
            for entry in layers[layer]["entries"]:
                spec = specs[entry["key"]]
                q, scales = owner.raw(spec, spec["stem"])
                n, k = entry["shape"]
                assert q.shape == (n, k // 8) and scales.shape == (n, k // 32)
                assert q.pointer == scales.pointer == owner.layer_buffer.pointer
            check(len(calls) == before, f"Raw accesses/repeated entry add no collective {phase}/layer{layer}")
    check(len(calls) == 119 and len(owner.visits) == 120, "Explicit toy protocol119 layer transitions/120 visits, reuse last forward layer")
    check(owner.raw_peak_bytes == 3045998592 and owner.gather_bytes <= 300367872,
          "One direct-view gather plus persistent storage byte envelope")
    wrong = dict(next(spec for spec in specs.values() if spec["layer"] == 1))
    rejected(lambda: owner.raw(wrong, wrong["stem"]), "Wrong active layer raw use rejected")
    old_generation = owner.generation
    owner.close()
    check(owner.generation == old_generation + 1 and not owner.active and not owner.local_shards
          and not owner.raw_items and owner.layer_buffer is None and native._native_prepared is saved_prepared,
          "Actual inherited cleanup/generation/restoration control-flow preserved")
    check(owner.gather_calls_started == owner.gather_calls_returned == 119
          and owner.eviction_sync_calls == 118 and owner.close_sync_calls == 1,
          "Explicit synchronous proof-baseline call accounting for one stream/one toy iteration")
    report = {"status": "CPU_SOURCE_BYTE_LAYOUT_AND_METADATA_CONTROL_FLOW_PASS_ACTUAL_RUNTIME_LIFECYCLE_HELD",
              "checks": checks, "scope": "Real new candidate and exact old RawOwner constructor/validate/close plus installed collective wrapper body; metadata-only Tensor spies and72-byte oracle. No CUDA/autograd/collective completion or actual training layer-order proof.",
              "inventory": {"projections": 410, "layers": 60, "raw_bytes": 16473784320, "persistent_each_rank_bytes": 2745630720,
                            "largest_gather_bytes": 300367872, "persistent_plus_gather_bytes": 3045998592, "padding_bytes": 0,
                            "second_reassembly_buffer_bytes": 0, "prepared_cache_and_decode_scratch_included": False},
              "runtime_holds": ["Actual checkpoint recomputation and subsequent VJP layer-use order not yet observed/bound", "No training worker/AP/MF prepared", "Peak total VRAM/host fit and performance unknown"],
              "source_and_metadata_receipts": pins, "resources": {"CPU": 45, "math_threads": 1, "CUDA_VISIBLE_DEVICES": "",
                 "AS_limit_bytes": 512 * 2**20, "deadline_seconds": 60, "logical_source_metadata_bytes_read": read_bytes,
                 "logical_read_limit_bytes": 32 * 2**20, "seconds": time.perf_counter() - started,
                 "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                 "tensor_payload_reads": 0, "framework_imports": 0, "GPU_calls": 0, "training_calls": 0}}
    out = H / (PREFIX + "proof-v1.json")
    assert not out.exists()
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "checks": len(checks), "resources": report["resources"]}))


if __name__ == "__main__":
    main()
