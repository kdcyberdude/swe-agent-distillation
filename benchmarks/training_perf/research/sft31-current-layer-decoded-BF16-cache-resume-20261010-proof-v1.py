"""Bounded stdlib scalar/source proof. No frameworks or tensor payloads."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
from types import MethodType, SimpleNamespace as NS
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-layer-decoded-BF16-cache-resume-20261010-"
FILES = {
    "raw": "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py",
    "shard1": "sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v1.py",
    "shard2": "sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v2.py",
    "binding1": "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py",
    "binding2": "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v2.py",
    "MLP_entry": "sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py",
    "helper": "sft31-current-raw-resident-training-resume-20261009-helper-v1.py",
}
EVENTS, CHECKS = [], {}
SOURCE_BYTES = 0


def check(ok, name):
    if not ok:
        raise AssertionError(name)
    CHECKS[name] = True


def fails(call, name, error=ValueError):
    try:
        call()
    except error:
        CHECKS[name] = True
    else:
        raise AssertionError(name)


def source(path):
    global SOURCE_BYTES
    data = path.read_bytes()
    SOURCE_BYTES += len(data)
    check(SOURCE_BYTES <= 32 * 1024**2, "source_read_cap")
    return data.decode()


def module(path):
    namespace = {"__file__": str(path), "__name__": path.stem}
    exec(compile(source(path), str(path), "exec"), namespace)
    return NS(**namespace)


class Tensor:
    """Metadata/scalar stand-in; bytes are never materialized."""
    def __init__(self, shape, dtype="BF16", ptr=100, offset=0, value=3):
        self.shape, self.dtype, self.ptr, self.offset, self.value = tuple(shape), dtype, ptr, offset, value
        self.device, self._version = DEVICE, 0
    def stride(self):
        return tuple(math.prod(self.shape[i+1:]) for i in range(len(self.shape)))
    def storage_offset(self): return self.offset // self.element_size()
    def data_ptr(self): return self.ptr + self.offset
    def is_contiguous(self): return True
    def numel(self): return math.prod(self.shape)
    def element_size(self): return {"BF16": 2, "I32": 4, "U8": 1}[self.dtype]
    def record_stream(self, stream): pass
    def narrow(self, axis, start, length): return Tensor((length,), self.dtype, self.ptr, self.offset + start)
    def view(self, dtype): return Tensor((self.numel() * self.element_size() // {"I32": 4, "BF16": 2, "U8": 1}[dtype],), dtype, self.ptr, self.offset)
    def reshape(self, *shape):
        if -1 in shape:
            shape = tuple(self.numel() // math.prod(x for x in shape if x != -1) if x == -1 else x for x in shape)
        return Tensor(shape, self.dtype, self.ptr, self.offset, self.value)
    def matmul(self, weight):
        EVENTS.append("matmul")
        return Tensor((self.shape[0], weight.shape[1]), value=self.value * weight.value)


class Stream:
    fail = False
    def synchronize(self):
        EVENTS.append("stream_join")
        if self.fail: raise RuntimeError("stand-in used-stream join failed")


STREAM = Stream()
DEVICE = NS(type="cuda", index=0)
CUDA = NS(current_device=lambda: 0, current_stream=lambda device: STREAM, fail=False)


def device_sync(device):
    EVENTS.append("device_join")
    if CUDA.fail: raise RuntimeError("stand-in device join failed")


CUDA.synchronize = device_sync
TORCH = NS(int32="I32", bfloat16="BF16", uint8="U8", cuda=CUDA,
           autograd=NS(Function=type("Function", (), {})),
           backends=NS(cuda=NS(matmul=NS(allow_bf16_reduced_precision_reduction=False))),
           empty=lambda size, **kwargs: Tensor((size,), kwargs["dtype"], ptr=1000))
DIST = NS(get_world_size=lambda group: 6, get_rank=lambda group: 0,
          all_gather_into_tensor=lambda *args, **kwargs: EVENTS.append("gather"),
          distributed_c10d=NS(Work=type("Work", (), {})))


def native():
    return NS(_CPU_CACHE={}, _GPU_CACHE={}, _CPU_PREPARED_MIRROR_ENABLED=False,
              _NO_CPU_MIRROR_DEVICE=None, _native_prepared=object(),
              checkpoint_stat=lambda path: (1, 2, 3),
              clear_native_marlin_gpu_cache=lambda: EVENTS.append("native_release"))


def policy():
    states = [NS(_fsdp_param_groups=[]) for _ in range(61)]
    states[-1]._state_ctx = NS(all_states=states)
    layers = [NS(_get_fsdp_state=lambda state=state: state) for state in states[:-1]]
    return NS(text_model=NS(layers=layers), _get_fsdp_state=lambda: states[-1])


def make_owner(raw, sharded):
    def decode(q, scales):
        EVENTS.append("decode")
        if getattr(q, "decode_fail", False): raise RuntimeError("stand-in decode failed")
        return Tensor((64, 32), dtype=getattr(q, "decode_dtype", "BF16"), ptr=200, value=q.value * scales.value)
    owner = sharded.owner_class(raw)(TORCH, native(), decode, DEVICE, DIST,
                                   root_admitted=True, lifecycle_bound=True)
    owner.active, owner.current_layer, owner.phase = True, 59, "backward"
    owner.phase_order, owner.visit_index, owner.visits = tuple(range(59, -1, -1)), 1, [("backward", 59)]
    owner.layer_buffer, owner.gather_stream = Tensor((1152,), "U8"), STREAM
    spec = {"path": "/stand-in", "stem": "model.language_model.layers.59.projection",
            "layer": 59, "shape": (64, 32), "checkpoint_stat": (1, 2, 3)}
    q, scales = Tensor((64, 4), "I32"), Tensor((64, 1), ptr=150)
    owner.raw_items[(spec["path"], spec["stem"])] = ((q, scales), tuple(raw.tensor_identity(t) for t in (q, scales)))
    owner.descriptors[(spec["path"], spec["stem"])] = tuple(sorted(spec.items()))
    owner.native._native_prepared = owner.prepared
    ctx = NS(spec=spec, owner_generation=owner.generation, needs_input_grad=[True])
    function = raw.owner_function(owner)
    return owner, spec, q, scales, ctx, function


def call_vjp(parts):
    owner, spec, q, scales, ctx, function = parts
    return function.backward(ctx, Tensor((1, 64), value=7))


def main():
    started = time.perf_counter()
    signal.alarm(85)
    check(os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"))
          and resource.getrlimit(resource.RLIMIT_AS)[0] <= 512 * 1024**2, "bounded_CPU45_CVD_empty_math1_AS512MiB")
    cache = module(HERE / (PREFIX + "candidate-v1.py"))
    install = module(HERE / (PREFIX + "installer-v1.py"))
    sources = {key: source(HERE / name) for key, name in FILES.items()}
    check(hashlib.sha256(sources["MLP_entry"].encode()).hexdigest()
          == "7410379a6e7e1c50f295a4620c8b53ec2f283596cc101cdd66b0dd3cf20537aa", "actual_MLP_entry_pin")
    frozen = {key: sources[key] for key in install.PINS}
    packet = install.source_packet(frozen)
    check("self.private_VJP_calls += 1" in packet["binding1"]
          and "self.private_VJP_calls != 1400" in packet["binding1"]
          and "self.layer_calls != 240" in packet["binding1"], "unchanged_VJP_and_outer_count_contract")
    check(packet["raw"].replace(install.RAW_SEAMS[0][1], install.RAW_SEAMS[0][0]) == frozen["raw"],
          "raw_validation_original_matmul_dtype_shape_return_byte_inverse")
    fails(lambda: install.private_modules({**frozen, "raw": frozen["raw"] + "\n# changed"},
                                           cache.CurrentLayerDecodedCache), "source_pin_failure_before_private_install")
    raw, sharded, binding = install.private_modules(frozen, cache.CurrentLayerDecodedCache, enabled=True,
                                                    filename=str(HERE / (PREFIX + "installer-v1.py")))
    parts = make_owner(raw, sharded)
    owner, spec, q, scales, ctx, function = parts
    first, second = call_vjp(parts), call_vjp(parts)
    check(first[0].value == second[0].value == 63 and EVENTS.count("matmul") == 2
          and EVENTS.count("decode") == 1 and owner.decoded_weight_cache.hits == 1, "duplicate_decode_hit_preserves_both_VJPs_and_matmuls")
    check(owner.raw(spec, spec["stem"])[0] is q and owner.raw(spec, spec["stem"])[1] is scales,
          "actual_sharded_raw_returns_stable_objects")
    q._version += 1
    fails(lambda: call_vjp(parts), "raw_version_mutation_rejected_before_lookup")
    q._version -= 1
    owner.native.checkpoint_stat = lambda path: (9, 9, 9)
    fails(lambda: call_vjp(parts), "checkpoint_mutation_rejected_before_lookup")
    owner.native.checkpoint_stat = lambda path: (1, 2, 3)
    STREAM2 = Stream()
    TORCH.cuda.current_stream = lambda device: STREAM2
    fails(lambda: call_vjp(parts), "same_caller_stream_guard_retained")
    TORCH.cuda.current_stream = lambda device: STREAM
    value = next(iter(owner.decoded_weight_cache.items.values()))[1]
    value._version += 1
    fails(lambda: call_vjp(parts), "private_decoded_version_mutation_rejected")
    value._version -= 1
    clone = Tensor(q.shape, q.dtype, q.ptr)
    owner.raw_items[(spec["path"], spec["stem"])] = ((clone, scales), tuple(raw.tensor_identity(t) for t in (clone, scales)))
    fails(lambda: call_vjp(parts), "same_address_new_object_cannot_reuse_weight")
    owner.raw_items[(spec["path"], spec["stem"])] = ((q, scales), tuple(raw.tensor_identity(t) for t in (q, scales)))
    owner.generation += 1
    fails(lambda: call_vjp(parts), "autograd_generation_guard_retained")
    ctx.owner_generation = owner.generation
    fails(lambda: call_vjp(parts), "generation_change_cannot_reuse_old_layer")
    owner.generation = ctx.owner_generation = 0
    owner.decoded_weight_cache.cap_bytes = owner.decoded_weight_cache.bytes
    other = {**spec, "stem": spec["stem"] + ".other"}
    owner.descriptors[(other["path"], other["stem"])] = tuple(sorted(other.items()))
    owner.raw_items[(other["path"], other["stem"])] = owner.raw_items[(spec["path"], spec["stem"])]
    fails(lambda: owner.decoded_weight_cache.get(other, q, scales), "cap_rejected_before_second_decode")
    owner.decoded_weight_cache.cap_bytes = cache.MAX_LAYER_BYTES
    other_weight = owner.decoded_weight_cache.get(other, q, scales)
    check(other_weight is not value and owner.decoded_weight_cache.misses == 2, "different_stem_is_a_distinct_miss")
    fails(lambda: owner.close(), "close_without_device_join_retains_cache")
    check(owner.active and owner.decoded_weight_cache.bytes > 0, "failed_close_retains_raw_and_decoded_ownership")
    owner.layers[58] = {"bytes": 1152, "entries": [{"key": ("/stand-in", "layer58"), "shape": (64, 32),
                                                  "qoffset": 0, "qbytes": 1024, "soffset": 1024, "sbytes": 128}]}
    shard = Tensor((192,), "U8", ptr=300)
    owner.local_shards[58] = (shard, raw.tensor_identity(shard))
    protocol = binding.LayerProtocol(policy(), owner, [None] * 410, TORCH, DIST)
    protocol.current_phase = "backward"
    start = len(EVENTS)
    protocol.enter(58)
    check(EVENTS[start:] == ["device_join", "stream_join", "native_release", "gather", "device_join"]
          and owner.decoded_weight_cache.bytes == 0 and owner.current_layer == 58,
          "layer_eviction_after_existing_FSDP_device_stream_joins_before_native_raw_release")
    plan = {"root_admitted": True, "source_review_passed": True, "activation_storage": "gpu",
            "rank_group": list(range(6)), "new_group_timeout_seconds": 120}
    # The frozen helper is read once by this actual source factory; account for
    # its exact bounded read even though its local Path.read_text performs it.
    global SOURCE_BYTES
    scope_module = binding.make_scope_module(DIST, plan)
    SOURCE_BYTES += len(sources["helper"].encode())
    Scope = scope_module["RawTrainingScope"]
    failed = make_owner(raw, sharded)
    call_vjp(failed)
    def attach(scope, parts):
        scope.owner = parts[0]
        scope.audit_raw = lambda: None  # stand-in lacks a real FSDP policy
    scope = Scope(native(), Path("/stand-in"), 0, {})
    attach(scope, failed)
    CUDA.fail = True
    fails(scope.close, "failed_cleanup_device_join_retains_cache", ValueError)
    check(failed[0].active and failed[0].decoded_weight_cache.bytes > 0, "device_failure_retains_decoded_raw_and_native_ownership")
    CUDA.fail = False
    STREAM.fail = True
    fails(scope.close, "failed_cleanup_used_stream_join_retains_cache", ValueError)
    check(failed[0].decoded_weight_cache.bytes > 0, "used_stream_failure_does_not_evict")
    STREAM.fail = False
    CUDA.fail = True
    fails(scope.close, "stale_successful_join_receipt_cannot_survive_failed_retry", ValueError)
    check(failed[0].decoded_weight_cache.bytes > 0, "failed_retry_retains_cached_weights")
    CUDA.fail = False
    scope.close()
    check(not failed[0].active and not failed[0].decoded_weight_cache.items
          and failed[0].decoded_weight_cache.bytes == 0 and failed[0].generation == 1,
          "successful_existing_cleanup_joins_release_once")
    pending = make_owner(raw, sharded)
    pending[2].decode_dtype = "I32"
    fails(lambda: call_vjp(pending), "invalid_returned_decode_rejected")
    check(pending[0].decoded_weight_cache.pending is not None, "invalid_returned_decode_retained_until_join")
    pending[0].decoded_weight_cache.note_device_join("close", None)
    pending[0].close()
    thrown = make_owner(raw, sharded)
    thrown[2].decode_fail = True
    fails(lambda: call_vjp(thrown), "decoder_exception_no_cache_publication", RuntimeError)
    check(not thrown[0].decoded_weight_cache.items and not thrown[0].decoded_weight_cache.pending,
          "decoder_exception_no_partial_entry")
    # Exercise the actual corrected V2 route wrapper with a primary failure,
    # failed cleanup device join and a separate receipt failure.
    primary = RuntimeError("stand-in primary")
    retained = make_owner(raw, sharded)
    call_vjp(retained)
    def receipt_failure(*args): raise OSError("stand-in receipt")
    CUDA.fail = True
    try:
        with scope_module["route_context"](native(), Path("/stand-in"), 0, "candidate", {}, receipt_failure) as routed:
            attach(routed, retained)
            raise primary
    except RuntimeError as caught:
        check(caught is primary and [r["stage"] for r in caught._layer_shard_secondary_errors] == ["cleanup", "receipt"],
              "actual_V2_primary_and_both_secondary_errors_retained")
    finally:
        CUDA.fail = False
    rollback = make_owner(raw, sharded)
    rollback_policy = policy()
    prior_forwards = []
    for layer in rollback_policy.text_model.layers:
        layer.forward = lambda *args, **kwargs: None
        prior_forwards.append(layer.forward)
    def projection(function):
        def forward(module, inputs):
            return function.apply(inputs, module._actor_native_marlin_spec)
        result = NS()
        result.forward = MethodType(forward, result)
        return result
    entries = [(projection(rollback[5]), None, None, None) for _ in range(410)]
    restoring = binding.LayerProtocol(rollback_policy, rollback[0], entries, TORCH, DIST)
    restoring.current_phase = "backward"
    old_backward = rollback[5].__dict__["backward"]
    restoring.install()
    call_vjp(rollback)
    restoration = restoring.close(False)
    check(restoration["methods_and_private_class_restored"]
          and rollback[5].__dict__["backward"] is old_backward
          and all(layer.forward is old for layer, old in zip(rollback_policy.text_model.layers, prior_forwards))
          and rollback[0].decoded_weight_cache.bytes > 0,
          "actual_partial_route_layer_VJP_descriptors_restore_without_early_cache_release")
    raw_off, sharded_off, _ = install.private_modules(frozen, cache.CurrentLayerDecodedCache,
                                                     filename=str(HERE / (PREFIX + "installer-v1.py")))
    off = make_owner(raw_off, sharded_off)
    start = EVENTS.count("decode")
    call_vjp(off); call_vjp(off)
    check(EVENTS.count("decode") - start == 2 and off[0].decoded_weight_cache.bytes == 0
          and not off[0].decoded_weight_cache.enabled, "default_off_uses_original_decoder_each_time")
    check(not any(name in sys.modules for name in ("torch", "triton", "numpy", "safetensors")),
          "zero_framework_imports_GPU_calls_or_payload_reads")
    check(all(source(HERE / FILES[key]) == value for key, value in sources.items()), "frozen_sources_unchanged_after_success_failure_and_inverse")
    check(time.perf_counter() - started < 90 and SOURCE_BYTES < 32 * 1024**2, "proof_time_and_source_caps")
    result = {"passed": all(CHECKS.values()), "checks": CHECKS, "CPU": 45, "CUDA_VISIBLE_DEVICES": "",
              "math_threads": 1, "address_space_cap_bytes": resource.getrlimit(resource.RLIMIT_AS)[0],
              "max_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "elapsed_seconds": time.perf_counter() - started, "source_metadata_bytes": SOURCE_BYTES,
              "framework_imports": 0, "GPU_calls": 0, "payload_reads": 0,
              "sources": {str(HERE / FILES[k]): {"bytes": len(v.encode()), "sha256": hashlib.sha256(v.encode()).hexdigest()}
                          for k, v in sources.items()},
              "qualification": {"numerical": False, "performance": False, "training_quality": False,
                                "sustained_useful_MFU": False, "hardware_bandwidth_power": False},
              "worker_built": False, "dispatch_allowed": False, "default_off": True}
    (HERE / (PREFIX + "proof-v1.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("passed", "elapsed_seconds", "source_metadata_bytes", "max_rss_KiB", "default_off", "dispatch_allowed")}))


if __name__ == "__main__":
    main()
