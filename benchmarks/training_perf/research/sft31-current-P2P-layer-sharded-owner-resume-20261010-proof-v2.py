"""Focused actual V2 same-stream rejection and inherited-lifecycle CPU proof."""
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
from types import SimpleNamespace

H = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
refs, total, checks = [], 0, []


def read(path):
    global total
    raw = path.read_bytes(); total += len(raw)
    assert total <= 32 * 2**20
    refs.append({"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return raw


def load(path, name):
    read(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def check(ok, label):
    assert ok, label
    checks.append(label)


def rejects(call, label):
    try: call()
    except ValueError as error:
        check("SAME" in str(error), label)
    else: raise AssertionError(label)


def main():
    start = time.perf_counter()
    assert os.sched_getaffinity(0) == {45} and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20)); signal.alarm(60)
    read(Path(__file__).resolve())
    candidate = load(H / (PREFIX + "candidate-v2.py"), "actual_same_stream_owner_V2")
    read(candidate.V1)
    oldproof = load(H / (PREFIX + "proof-v1.py"), "frozen_metadata_Vector_only")
    retained = json.loads(read(H / (PREFIX + "proof-v1.json")))
    original = load(H / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py", "actual_base_owner_V2_proof")
    ledger = json.loads(read(H / "sft31-packed-layer-owner-full-v1-plan.json"))
    path = ledger["checkpoint_identity"]["path"]
    shapes = {(path, stem): tuple(row["shape"]) for stem, row in ledger["layouts"].items()}
    device = SimpleNamespace(type="cuda", index=0)
    class Stream:
        def __init__(self, name): self.name, self.syncs = name, 0
        def synchronize(self): self.syncs += 1
    a, b = Stream("A"), Stream("B"); current = [a]
    torch = SimpleNamespace(uint8="u8", int32="i32", bfloat16="bf16",
        cuda=SimpleNamespace(current_stream=lambda device: current[0]),
        empty=lambda shape, *, dtype, device: oldproof.Vector(shape, dtype, device))
    native = SimpleNamespace(_CPU_CACHE={}, _GPU_CACHE={}, _CPU_PREPARED_MIRROR_ENABLED=False,
        _NO_CPU_MIRROR_DEVICE=None, _native_prepared=lambda *args: None,
        clear_native_marlin_gpu_cache=lambda: None,
        checkpoint_stat=lambda path: tuple(ledger["checkpoint_identity"]["stat"]))
    saved = native._native_prepared; calls = []
    def gather(output, value, *, group, async_op):
        calls.append((current[0], output.numel(), value.numel(), async_op))
    dist = SimpleNamespace(get_world_size=lambda group: 6, get_rank=lambda group: 0, all_gather_into_tensor=gather)
    cls = candidate.owner_class(original)
    inspect.signature(cls.__init__).bind(None, torch, native, None, device, dist,
        root_admitted=True, lifecycle_bound=True, shard_loader=lambda *args: None)
    owner = cls(torch, native, None, device, dist, root_admitted=True, lifecycle_bound=True,
                shard_loader=lambda torch, item, rank, device: oldproof.Vector(item["shard_bytes"], torch.uint8, device))
    owner.shapes, owner.active = shapes, True
    specs = {key: {"path": key[0], "stem": key[1], "shape": shape,
             "layer": int(key[1].split('.')[3]), "checkpoint_stat": tuple(ledger["checkpoint_identity"]["stat"])}
             for key, shape in shapes.items()}
    owner.descriptors = {key: tuple(sorted(row.items())) for key, row in specs.items()}
    native._native_prepared = owner.prepared
    owner.preload_all_shards(); owner.begin_phase("forward"); owner.enter_layer(0)
    row = next(x for x in specs.values() if x["layer"] == 0)
    check(owner.raw(row, row["stem"])[0].pointer == owner.layer_buffer.pointer
          and owner.gather_stream is a and calls[-1][0] is a, "Actual V2 gather and raw consumption on issuing stream A")
    current[0] = b
    rejects(lambda: owner.raw(row, row["stem"]), "Cross-stream raw accessor rejected before use")
    rejects(lambda: owner.prepared(row, device), "Cross-stream prepared accessor rejected before native preparation")
    rejects(lambda: owner.enter_layer(0), "Repeated same-phase entry cannot bypass stream guard")
    check(len(calls) == 1 and b.syncs == 0, "Rejected new consumer stream adds no gather/synchronization")
    # A new layer is allowed to use B only after inherited eviction joins A.
    owner.enter_layer(1)
    check(a.syncs == 1 and owner.gather_stream is b and calls[-1][0] is b,
          "New layer gathers on B only after inherited A eviction synchronization")
    for layer in range(2, 60): owner.enter_layer(layer)
    owner.begin_phase("backward")
    current[0] = a
    rejects(lambda: owner.enter_layer(59), "Backward first-layer reuse cannot consume forward buffer on a different stream")
    current[0] = b
    for layer in range(59, -1, -1): owner.enter_layer(layer)
    check(owner.gather_calls_started == owner.gather_calls_returned == 119
          and owner.eviction_sync_calls == 118 and owner.raw_peak_bytes == 3045998592,
          "Inherited119 gathers/118 eviction synchronizations and single-buffer cap unchanged")
    owner.close()
    check(owner.close_sync_calls == 1 and owner.gather_stream is None and owner.layer_buffer is None
          and native._native_prepared is saved and not owner.active,
          "Actual inherited cleanup and V2 issuing-stream lifetime restored")
    check("torch" not in sys.modules and retained["resources"]["GPU_calls"] == 0,
          "Frozen V1 byte proof reused without executing it; no framework/GPU calls")
    hwm = int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1]) * 1024
    check(hwm <= 512 * 2**20, "Own process RSS within512MiB")
    result = {"status": "CPU_V2_SAME_ISSUING_CONSUMER_STREAM_GUARD_PASS_RUNTIME_LIFECYCLE_HELD", "checks": checks,
        "V1_byte_layout_setup_loader_proof_reused": True,
        "scope": "Actual new restrictive subclass with actual base owner and metadata-only Tensor/stream stubs. Not CUDA completion/autograd/fit/collective-deadlock proof.",
        "runtime_holds": ["Actual common forward/recompute/VJP layer order unbound", "All consumers must use gather issuing stream; internal native stream use not runtime-verified", "No runtime owner worker/AP/MF", "Total VRAM and performance unknown"],
        "source_and_metadata_registry": refs,
        "resources": {"CPU": 45, "CUDA_VISIBLE_DEVICES": "", "math_threads": 1,
            "AS_limit_bytes": 512 * 2**20, "deadline_seconds": 60,
            "source_metadata_bytes_read": total, "read_limit_bytes": 32 * 2**20,
            "seconds": time.perf_counter() - start, "peak_RSS_bytes": hwm,
            "framework_imports": 0, "tensor_payload_reads": 0, "GPU_calls": 0, "training_calls": 0}}
    (H / (PREFIX + "proof-v2.json")).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({"status": result["status"], "checks": len(checks), "resources": result["resources"]}))


if __name__ == "__main__": main()
