"""Lease-guarded, load-only six-rank QAT-effective-weight FSDP2 diagnostic.

This entry point has no forward pass, backward pass, or optimizer. Its source
digest is an inventory assertion; it does not rehash the 23 GB checkpoint.
"""

import argparse
import ctypes
import ctypes.util
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

from qat_train import BASE, ROOT, checkpoint_contract, init_qat_fsdp2_policy, plan_full_model


EXPECTED_SHA_FILE = ROOT / "grpo_workstation_lab/inventory/model_safetensors.sha256"
EXPECTED_GPUS = (
    ("00000000:01:00.0", "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4"),
    ("00000000:02:00.0", "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67"),
    ("00000000:21:00.0", "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445"),
    ("00000000:C1:00.0", "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7"),
    ("00000000:C2:00.0", "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c"),
    ("00000000:E1:00.0", "GPU-1738707b-dfa6-96df-839a-a291d4272011"),
)
FINGERPRINTS = (
    "text_model.layers.0.self_attn.q_proj.base_layer.weight",
    "text_model.layers.59.self_attn.q_proj.base_layer.weight",
    "text_model.layers.0.input_layernorm.weight",
)


def require_lease(base: Path) -> None:
    if os.environ.get("QAT_LAB_GPU_LEASE") != "1":
        raise RuntimeError("QAT_LAB_GPU_LEASE=1 is required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly 0,1,2,3,4,5")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("CUDA_DEVICE_ORDER=PCI_BUS_ID is required for physical GPU mapping")
    if int(os.environ.get("WORLD_SIZE", "0")) != 6:
        raise RuntimeError("Exactly six torchrun ranks are required")
    if base.resolve() != BASE.resolve():
        raise RuntimeError(f"Only the exact local checkpoint is permitted: {BASE}")


def canonical_pci_bus_id(bus_id: str) -> str:
    domain, bus, device_function = bus_id.split(":")
    device, function = device_function.split(".")
    return f"{int(domain, 16):08X}:{int(bus, 16):02X}:{int(device, 16):02X}.{int(function, 16)}"


def assert_rank_gpu_identity(rank: int, bus_id: str, uuid: str) -> dict:
    bus_id = canonical_pci_bus_id(bus_id)
    if (bus_id, uuid) != EXPECTED_GPUS[rank]:
        raise RuntimeError(f"CUDA rank {rank} resolved to {bus_id} {uuid}; "
                           f"expected physical GPU {rank}: {EXPECTED_GPUS[rank]}")
    return {"cuda_local_rank": rank, "pci_bus_id": bus_id, "uuid": uuid}


def verify_rank_gpu(rank: int) -> dict:
    """Resolve the CUDA ordinal through the runtime, then the UUID through NVML."""
    import pynvml

    if not 0 <= rank < len(EXPECTED_GPUS):
        raise ValueError(f"Unexpected local rank: {rank}")
    runtime = ctypes.CDLL(ctypes.util.find_library("cudart") or "libcudart.so")
    get_bus = runtime.cudaDeviceGetPCIBusId
    get_bus.argtypes = (ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int)
    get_bus.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(32)
    status = get_bus(buffer, len(buffer), rank)
    if status != 0:
        raise RuntimeError(f"cudaDeviceGetPCIBusId({rank}) failed with status {status}")
    bus_id = canonical_pci_bus_id(buffer.value.decode("ascii"))
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByPciBusId(bus_id)
        uuid = pynvml.nvmlDeviceGetUUID(handle)
        if isinstance(uuid, bytes):
            uuid = uuid.decode("ascii")
    finally:
        pynvml.nvmlShutdown()
    return assert_rank_gpu_identity(rank, bus_id, uuid)


def source_digest(base: Path) -> str:
    fields = EXPECTED_SHA_FILE.read_text().strip().split(maxsplit=1)
    if (len(fields) != 2 or len(fields[0]) != 64 or
            fields[1].lstrip("*") != "models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors"):
        raise ValueError("Unexpected checkpoint digest manifest")
    int(fields[0], 16)
    if (base / "model.safetensors").stat().st_size != 23_265_352_448:
        raise ValueError("Unexpected checkpoint file size")
    return fields[0]


def host_headroom_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    else:
        raise RuntimeError("Cannot read host MemAvailable")
    # A container limit can be much tighter than physical RAM.
    cgroup = Path("/sys/fs/cgroup")
    maximum = cgroup / "memory.max"
    current = cgroup / "memory.current"
    if maximum.is_file() and current.is_file():
        limit = maximum.read_text().strip()
        if limit != "max":
            available = min(available, max(0, int(limit) - int(current.read_text())))
    return available / 2**30


def tensor_digest(tensor) -> str:
    value = tensor.detach().to(device="cpu").contiguous()
    return hashlib.sha256(value.view(__import__("torch").uint8).numpy().tobytes()).hexdigest()


def expected_fingerprint(base: Path, name: str) -> str:
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    import torch

    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum

    source = resum.checkpoint_key(name)
    config = json.loads((base / "config.json").read_text())
    scheme = QuantizationConfig.model_validate(config["quantization_config"]).config_groups["group_0"]
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as reader:
        if source in reader.keys():
            value = reader.get_tensor(source).to(torch.bfloat16)
        else:
            stem = source.removesuffix(".weight")
            packed = {key: reader.get_tensor(stem + "." + key)
                      for key in ("weight_packed", "weight_scale", "weight_shape")}
            value = PackedQuantizationCompressor.decompress(packed, scheme)["weight"].to(torch.bfloat16)
    return tensor_digest(value)


def model_counts(policy) -> dict:
    seen = set()
    frozen = trainable = 0
    lora_tensors = 0
    for name, param in policy.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        if name.endswith(("lora_A.weight", "lora_B.weight")):
            lora_tensors += 1
        if param.requires_grad:
            trainable += param.numel()
        else:
            frozen += param.numel()
    return {"frozen_base_parameters": frozen, "lora_parameters": trainable,
            "lora_tensor_count": lora_tensors}


def synchronized_stage(label: str, operation):
    import torch.distributed as dist

    result = None
    error = None
    try:
        result = operation()
    except Exception:
        error = traceback.format_exc(limit=8)
    errors = [None] * 6
    # Rank-local failures are shared at stage boundaries. A failure inside an
    # FSDP collective can still stall peers; the process-group timeout bounds it.
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"{label} failed on ranks: " + json.dumps(
            {rank: issue for rank, issue in enumerate(errors) if issue}))
    return result


def run(args) -> dict:
    require_lease(args.base)
    if args.min_host_free_gib < 80 or args.min_gpu_free_gib < 18:
        raise ValueError("Headroom floors cannot be below 80 GiB host and 18 GiB per GPU")
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available() or torch.cuda.device_count() != 6:
        raise RuntimeError("Expected six visible CUDA devices")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    started = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        if dist.get_world_size() != 6:
            raise RuntimeError("Process group is not six ranks")

        def preflight():
            gpu_identity = verify_rank_gpu(rank)
            contract = checkpoint_contract(args.base)
            digest = source_digest(args.base)
            host_free = host_headroom_gib()
            gpu_free, gpu_total = torch.cuda.mem_get_info(rank)
            gpu_free_gib = gpu_free / 2**30
            if host_free < args.min_host_free_gib:
                raise RuntimeError(f"Host headroom {host_free:.2f} GiB below {args.min_host_free_gib}")
            if gpu_free_gib < args.min_gpu_free_gib:
                raise RuntimeError(f"GPU {rank} headroom {gpu_free_gib:.2f} GiB below {args.min_gpu_free_gib}")
            return {"gpu_identity": gpu_identity, "contract": contract, "manifest_sha256": digest,
                    "host_available_gib_before": host_free,
                    "gpu_free_gib_before": gpu_free_gib,
                    "gpu_total_gib": gpu_total / 2**30}

        before = synchronized_stage("preflight", preflight)
        digests = [None] * 6
        dist.all_gather_object(digests, before["manifest_sha256"])
        if len(set(digests)) != 1:
            raise RuntimeError("Ranks disagree on source digest manifest")
        plan = synchronized_stage("static source mapping", lambda: plan_full_model(args.base))
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import resum_training as resum
        policy = synchronized_stage("meta policy construction", lambda: resum.make_policy(
            args.base, rank=32, alpha=64, attention_backend="sdpa"))
        torch.cuda.reset_peak_memory_stats(rank)
        policy, _ = synchronized_stage("QAT FSDP2 load", lambda: init_qat_fsdp2_policy(policy, args.base))
        counts = model_counts(policy)
        if counts["frozen_base_parameters"] != plan["frozen_base_parameters"] or counts["lora_parameters"] != 43_827_200:
            raise RuntimeError(f"Post-load text-model parameter count differs: {counts}")
        if counts["lora_tensor_count"] != 220:
            raise RuntimeError(f"Expected 110 q/v adapters with A and B tensors: {counts}")
        if policy.lm_head.weight is not policy.text_model.embed_tokens.weight:
            raise RuntimeError("Embedding and LM head are not tied")
        state = policy.state_dict()
        fingerprints = {}
        for name in FINGERPRINTS:
            def verify():
                value = state[name]
                # full_tensor is collective for a DTensor; every rank enters.
                whole = value.full_tensor() if hasattr(value, "full_tensor") else value
                actual = tensor_digest(whole)
                expected = expected_fingerprint(args.base, name)
                if actual != expected:
                    raise RuntimeError(f"Frozen weight mismatch: {name}: {actual} != {expected}")
                return actual
            fingerprints[name] = synchronized_stage(f"fingerprint {name}", verify)
        torch.cuda.synchronize(rank)
        gpu_free_after, _ = torch.cuda.mem_get_info(rank)
        return {"event": "qat_load_probe", "status": "pass", "rank": rank,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "peak_cuda_allocated_gib": round(torch.cuda.max_memory_allocated(rank) / 2**30, 3),
                "peak_cuda_reserved_gib": round(torch.cuda.max_memory_reserved(rank) / 2**30, 3),
                "cuda_allocated_after_gib": round(torch.cuda.memory_allocated(rank) / 2**30, 3),
                "gpu_free_gib_after": round(gpu_free_after / 2**30, 3),
                "host_available_gib_after": round(host_headroom_gib(), 3),
                "process_peak_rss_gib": round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss * 1024 / 2**30, 3),
                "counts": counts, "source_mapping": {key: plan[key] for key in
                    ("packed_source_tensors", "plain_source_tensors", "missing_source_tensors")},
                "tied_embedding_head": True, "frozen_weight_sha256": fingerprints,
                "source_sha256_from_manifest_unverified": before["manifest_sha256"],
                "source_bytes": before["contract"]["safetensors_bytes"],
                "gpu_free_gib_before": before["gpu_free_gib_before"],
                "host_available_gib_before": before["host_available_gib_before"],
                "gpu_identity": before["gpu_identity"],
                "load_only": True}
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--min-host-free-gib", type=float, default=80)
    parser.add_argument("--min-gpu-free-gib", type=float, default=18)
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        print(json.dumps({"event": "qat_load_probe", "status": "failed",
                          "rank": os.environ.get("RANK"), "error": str(exc)}), flush=True)
        raise
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
