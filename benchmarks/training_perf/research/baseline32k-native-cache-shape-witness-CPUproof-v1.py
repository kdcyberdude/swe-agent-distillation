"""Bounded stdlib metadata fixtures, not CUDA or kernel qualification."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


HERE = Path(__file__).resolve().parent
CANDIDATE = HERE / "baseline32k-native-cache-shape-witness-candidate-v1.py"
AUDIT = HERE / "baseline32k-GRPO-generation-cache-extent-and-peer-source-audit-v1.json"
OUTPUT = HERE / "baseline32k-native-cache-shape-witness-CPUproof-v1.json"


class Tensor:
    def __init__(self, shape, device="cuda:0", dtype="torch.bfloat16"):
        self.shape, self.device, self.dtype = shape, device, dtype
    def stride(self):
        result, n = [], 1
        for x in reversed(self.shape):
            result.append(n)
            n *= x
        return tuple(reversed(result))
    def forbidden(self, *args, **kwargs):
        raise AssertionError("Tensor data/transfer/reduction API used")
    item = cpu = to = clone = min = max = sum = forbidden


class Cache:
    max_cache_len = 32766
    def __init__(self):
        self.keys = Tensor((2, 1, 32766, 512))
        self.values = Tensor((2, 1, 32766, 512))
        self.calls = 0
        self.output = (self.keys, self.values)
    def update(self, *args, **kwargs):
        self.calls += 1
        return self.output


def main():
    start = time.monotonic()
    assert not OUTPUT.exists(), "Owned append-only proof receipt already exists"
    module = importlib.util.spec_from_file_location("native_cache_shape", CANDIDATE)
    loaded = importlib.util.module_from_spec(module)
    module.loader.exec_module(loaded)
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    layer = dict(layer_index=14, layer_type="full_attention", shared=False, producer_layer=14)
    q, k, v = Tensor((2, 8, 1, 512)), Tensor((2, 1, 32766, 512)), Tensor((2, 1, 32766, 512))
    mask = Tensor((2, 1, 1, 32766), dtype="torch.bool")
    marker = object()
    original_calls = []
    def attention(*args, **kwargs):
        original_calls.append((args, kwargs))
        return marker
    disabled = loaded.ShapeWitness({"cuda:0": 3})
    check("default_off_preserves_return", disabled.wrap_attention(attention, layer)(None, q, k, v, mask) is marker)
    check("default_off_no_records", disabled.snapshot()["rows"] == [])
    witness = loaded.ShapeWitness({"cuda:0": 3}, enabled=True)
    wrapped = witness.wrap_attention(attention, layer)
    kwargs = {"scaling": 1.0, "sliding_window": None, "dropout": 0.0, "cache_position": Tensor((1,))}
    check("active_return_identity", wrapped(None, q, k, v, mask, **kwargs) is marker)
    got_args, got_kwargs = original_calls[-1]
    check("native_argument_identity", all(a is b for a, b in zip(got_args[1:], (q, k, v, mask))))
    check("native_kwargs_identity_and_keys", set(got_kwargs) == set(kwargs) and all(got_kwargs[x] is kwargs[x] for x in kwargs))
    row = witness.rows[0]
    check("full_return_capacity_metadata", row["K"]["shape"][-2] == 32766)
    check("physical_device_join", row["Q"]["physical_gpu"] == 3)
    check("CUDA_positions_unknown_without_reduction", row["cache_position"]["min"] is None and row["valid_KV_extent"] is None)
    check("one_query_not_claimed_decode", row["shape_bucket"] == "one_query" and "UNKNOWN" in row["generation_phase"])
    prefill = Tensor((2, 8, 64, 512))
    wrapped(None, prefill, k, v, None, cache_position=[0, 1, 63])
    check("host_positions_exact_sample", witness.rows[-1]["cache_position"]["min"] == 0 and witness.rows[-1]["cache_position"]["max"] == 63)
    check("host_positions_do_not_prove_valid_extent", witness.rows[-1]["valid_KV_extent"] is None)
    for _ in range(20):
        wrapped(None, q, k, v, mask)
    check("bounded_prefill_and_early_query_rows", len(witness.rows) == 3)
    cache = Cache()
    capture = witness.wrap_cache_update(cache.update, layer)
    check("cache_output_tuple_identity", capture(k, v) is cache.output)
    check("cache_delegates_once", cache.calls == 1)
    c = witness.rows[-1]
    check("backing_capacity_and_object_identity", c["allocated_capacity_tokens"] == 32766 and c["returned_K_is_backing_object"] and c["returned_V_is_backing_object"])
    check("separate_KV_objects_not_storage_claim", not c["K_is_V_object"] and c["storage_alias"] == "UNKNOWN")
    for _ in range(20):
        capture(k, v)
    check("cache_first_two_rows_only", len([x for x in witness.rows if x["kind"] == "cache_update_return"]) == 2 and cache.calls == 21)
    class Broken:
        @property
        def shape(self):
            raise RuntimeError("ordinary archive metadata failure")
    check("metadata_failure_native_return_preserved", loaded.ShapeWitness({"cuda:0": 3}, enabled=True).wrap_attention(attention, layer)(None, Broken(), k, v, mask) is marker)
    for error_type in (TimeoutError, InterruptedError, KeyboardInterrupt, SystemExit):
        class Fatal:
            @property
            def shape(self):
                raise error_type("owned timeout or interrupt")
        try:
            loaded.ShapeWitness({"cuda:0": 3}, enabled=True).wrap_attention(attention, layer)(None, Fatal(), k, v, mask)
        except error_type:
            checks.append(error_type.__name__ + "_propagates")
        else:
            raise AssertionError("Fatal interrupt swallowed")
    failure = RuntimeError("native failure")
    def failing(*args, **kwargs):
        raise failure
    try:
        witness.wrap_attention(failing, layer)(None, q, k, v, mask)
    except RuntimeError as error:
        check("native_exception_identity", error is failure)
    cap = loaded.ShapeWitness({"cuda:0": 3}, enabled=True)
    for i in range(100):
        meta = dict(layer, layer_index=i)
        cap.wrap_attention(attention, meta)(None, q, k, v, mask)
    check("record_overflow_bounded", len(cap.rows) <= 64 and cap.overflow)
    check("aggregate_snapshot_below_64KiB", len(json.dumps(cap.snapshot()).encode()) <= 65536)
    check("overflow_does_not_block_native", cap.wrap_attention(attention, layer)(None, q, k, v, mask) is marker)
    try:
        loaded.ShapeWitness({"cuda:0": 6}, enabled=True)
    except AssertionError:
        checks.append("unrelated_physical_GPU6_rejected")
    else:
        raise AssertionError("GPU6 accepted")
    audit = json.loads(AUDIT.read_text())
    check("pinned_actual_native_capacity_source", audit["cache_update_contract"]["global"]["returned"].startswith("update returns self.keys,self.values"))
    source_sha = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (CANDIDATE, Path(__file__), AUDIT)}
    receipt = {"schema": "baseline32k_native_cache_shape_witness_CPUproof_v1", "passed": True,
               "checks": checks, "source_sha256": source_sha, "CPU": 45,
               "seconds": time.monotonic() - start, "framework_imports": 0,
               "GPU_API_calls": 0, "tensor_payload_reads": 0,
               "scope": "Pure metadata mocks plus exact source-audit pin; no actual CUDA/compiled/frontend execution qualification"}
    with OUTPUT.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps({"passed": True, "checks": len(checks), "seconds": receipt["seconds"], "path": str(OUTPUT)}))


if __name__ == "__main__":
    main()
