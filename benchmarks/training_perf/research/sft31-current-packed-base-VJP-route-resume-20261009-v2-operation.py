"""Default-off gate-only transient BF16 reconstruction/VJP diagnostic. No training."""
import argparse
import hashlib
import importlib.util
import json
import os
import signal
from pathlib import Path
import threading
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def deadline(_signum, _frame):
    raise TimeoutError("Whole-worker90-second deadline exceeded")


def main():
    began = time.monotonic()
    hard_stop = threading.Event()
    def hard_deadline():
        if not hard_stop.wait(90):
            os._exit(124)
    threading.Thread(target=hard_deadline, daemon=True).start()
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(90)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-admitted-plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    admission_path = Path(args.root_admitted_plan)
    admission = json.loads(admission_path.read_text())
    require(admission.get("root_admitted") is True, "Root admission is required")
    design_path = Path(admission["design_path"])
    require(sha(design_path) == admission["design_sha256"], "Frozen design changed")
    design = json.loads(design_path.read_text())
    plan = design["operation_packet"]
    require(admission["decision"] == plan["decision"], "Admitted decision differs")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == plan["GPU_UUID"], "Exact GPU2 lease required")
    require(len(os.sched_getaffinity(0)) == 1, "One assigned CPU required")
    for path in plan["lease_import_closure"]:
        require(sha(path) == plan["source_sha256"][path], "Pinned lease helper closure changed")
    from e2b_actor_density_v1 import inherited_leases
    observed_lease_FDs = inherited_leases((2,))
    require(sha(__file__) == plan["worker_sha256"], "Held worker source changed")
    for path, digest in plan["source_sha256"].items():
        require(sha(path) == digest, "Pinned source/input changed: " + path)
    checkpoint = Path(plan["checkpoint"])
    stat = checkpoint.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == plan["checkpoint_stat"], "Checkpoint identity changed")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    require(plan["worker_seconds"] == 90, "Frozen whole-worker deadline differs")
    stop = threading.Event()
    report = {"scope": "gate-only transient reconstruction then original dense matmul; no FSDP/training/quality/speed promotion", "admission_sha256": sha(admission_path), "design_sha256": sha(design_path), "worker_sha256": sha(__file__), "status": "STARTED", "observed_lease_FDs": list(observed_lease_FDs), "cases": {}, "new_FP64_contractions": 0, "numerical_qualified": False, "training_quality_qualified": False, "performance_qualified": False}
    def write_report():
        (output / "operation.json").write_text(json.dumps(report, indent=2) + "\n")
    write_report()
    try:
        import torch
        import pynvml as nvml
        from safetensors import safe_open
        from safetensors.torch import load_file
        from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
        from compressed_tensors.quantization import QuantizationConfig
        require(torch.version.git_version == plan["torch_git"] and torch.__version__ == plan["torch_version"] and torch.version.cuda == plan["cuda_version"], "Pinned Torch/CUDA runtime differs")
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.cuda.set_device(0)
        props = torch.cuda.get_device_properties(0)
        actual_UUID = "GPU-" + str(props.uuid).removeprefix("GPU-")
        require(actual_UUID == plan["GPU_UUID"] and list(torch.cuda.get_device_capability()) == plan["capability"], "Pinned actual Torch GPU UUID/capability differs")
        initial_allocator_allocated_bytes = torch.cuda.memory_allocated()
        report["initial_allocator_allocated_bytes"] = initial_allocator_allocated_bytes
        report["actual_Torch_UUID"] = actual_UUID
        torch.cuda.set_per_process_memory_fraction(plan["allocator_cap_bytes"] / props.total_memory)
        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByUUID(plan["GPU_UUID"])
        require(nvml.nvmlDeviceGetUUID(handle) == plan["GPU_UUID"], "GPU UUID differs")
        report["runtime"] = {"torch": torch.__version__, "torch_git": torch.version.git_version, "cuda": torch.version.cuda, "capability": list(torch.cuda.get_device_capability()), "BF16_reduced_precision_reduction": False}
        peak = {"board_used_bytes": 0, "host_RSS_bytes": 0}
        def guard():
            while not stop.wait(.05):
                peak["board_used_bytes"] = max(peak["board_used_bytes"], nvml.nvmlDeviceGetMemoryInfo(handle).used)
                rss = int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmRSS:"))) * 1024
                peak["host_RSS_bytes"] = max(peak["host_RSS_bytes"], rss)
                if peak["board_used_bytes"] > plan["board_used_cap_bytes"] or rss > plan["host_RAM_cap_bytes"] or time.monotonic() - began > plan["worker_seconds"]:
                    (output / "resource-limit.json").write_text(json.dumps({"status": "BOUND_EXCEEDED", "peaks": peak, "wall_seconds": time.monotonic() - began}))
                    os._exit(86)
        watcher = threading.Thread(target=guard, daemon=True)
        watcher.start()
        prototype = load_source(plan["decode_source"], "held_original_gate_decode")
        assess = load_source(plan["accuracy_source"], "held_original_component_policy")
        require(prototype.triton.__version__ == plan["triton_version"], "Pinned Triton runtime differs")
        config = json.loads(Path(plan["config"]).read_text())
        scheme = QuantizationConfig.model_validate(config["quantization_config"]).config_groups["group_0"]
        cold = time.perf_counter()
        with safe_open(checkpoint, framework="pt", device="cpu") as reader:
            state = {key: reader.get_tensor(plan["stem"] + "." + key) for key in ("weight_packed", "weight_scale", "weight_shape")}
        dense_cpu = PackedQuantizationCompressor.decompress(state, scheme)["weight"].to(torch.bfloat16).contiguous()
        digest = hashlib.sha256(memoryview(dense_cpu.view(torch.uint8).numpy()).cast("B")).hexdigest()
        require(digest == plan["represented_weight_sha256"], "Original BF16 represented weight changed")
        report["CPU_checkpoint_and_dense_reference_seconds"] = time.perf_counter() - cold
        packed = state["weight_packed"].to("cuda")
        scales = state["weight_scale"].to("cuda")
        fixture = load_file(plan["fixture"], device="cpu")
        proof = load_file(plan["higher_reference"]["path"], device="cpu")
        representation_checked = False
        for case in plan["cases"]:
            incoming = fixture[case + ".gO"].reshape(-1, 21504).to("cuda").contiguous()
            recorded = fixture[case + ".gI"].reshape(-1, 5376)
            require(incoming.dtype == torch.bfloat16 and tuple(incoming.shape) == tuple(plan["case_shapes"][case]), "Original incoming contract differs")
            native_W = dense_cpu.to("cuda")
            torch.cuda.synchronize()
            native_start = time.perf_counter()
            native = incoming.matmul(native_W).cpu()
            torch.cuda.synchronize()
            native_seconds = time.perf_counter() - native_start
            del native_W
            torch.cuda.empty_cache()
            # The candidate has no persistent dense GPU W and calls only original matmul.
            torch.cuda.synchronize()
            transient_start = time.perf_counter()
            reconstructed = prototype.decode_weight(packed, scales)
            torch.cuda.synchronize()
            decode_seconds = time.perf_counter() - transient_start
            if not representation_checked:
                reconstructed_cpu = reconstructed.cpu()
                require(torch.equal(reconstructed_cpu.view(torch.uint8), dense_cpu.view(torch.uint8)), "Complete BF16 representation mismatch")
                del reconstructed_cpu
                representation_checked = True
                report["represented_weight_complete_byte_exact"] = True
                report["represented_weight_sha256"] = digest
                write_report()
            torch.cuda.synchronize()
            multiply_start = time.perf_counter()
            candidate = incoming.matmul(reconstructed).cpu()
            torch.cuda.synchronize()
            multiply_seconds = time.perf_counter() - multiply_start
            del reconstructed
            torch.cuda.empty_cache()
            rows = list(range(native.shape[0]))
            columns = list(range(native.shape[1]))
            paired = assess.accuracy(native.double(), candidate, rows, columns)
            replay = assess.accuracy(recorded.double(), native, rows, columns)
            entry = {"original_shape": list(incoming.shape), "finite": bool(torch.isfinite(candidate).all()), "paired_native_regression_policy": paired, "original_retained_gI_replay_policy": replay, "exact_hashes_diagnostic_only": {"native_vs_candidate": assess.difference(candidate, native), "native_vs_retained": assess.difference(native, recorded)}, "phase_wall_seconds_diagnostic_includes_output_copy": {"original_dense_matmul_with_resident_W": native_seconds, "transient_decode_including_first_compile": decode_seconds, "transient_original_matmul": multiply_seconds}, "tail_higher_precision_accuracy": "unknown: no retained tail13 higher reference" if case == "tail13" else None}
            if case == "full1024":
                rr = plan["higher_reference"]["rows"]
                cc = plan["higher_reference"]["columns"]
                reference = proof["reference64_sample"]
                entry["reused_sampled_higher_reference"] = {"native": assess.accuracy(reference, native[rr][:, cc], rr, cc), "candidate": assess.accuracy(reference, candidate[rr][:, cc], rr, cc), "historical_absolute_gate_failure_remains_visible": True, "no_reference_recomputation": True}
            report["cases"][case] = entry
            write_report()
            require(entry["finite"] and paired["passes_predeclared_sampled_component_budget"] and replay["passes_predeclared_sampled_component_budget"], "Original represented-input regression gate failed")
            del incoming, native, candidate
        report["represented_weight_complete_byte_exact"] = representation_checked
        report["status"] = "REPRESENTATION_AND_TRANSIENT_NATIVE_REGRESSION_SCREEN_PASSED_ABSOLUTE_ACCURACY_HELD"
        report["peaks"] = {**peak, "allocator_allocated_bytes": torch.cuda.max_memory_allocated(), "allocator_reserved_bytes": torch.cuda.max_memory_reserved()}
        del packed, scales, dense_cpu, fixture, proof, state
        torch.cuda.empty_cache()
        report["allocator_after_owned_tensor_release_bytes"] = torch.cuda.memory_allocated()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        report["allocator_after_framework_workspace_clear_bytes"] = torch.cuda.memory_allocated()
        report["framework_workspace_clear_released_bytes"] = (
            report["allocator_after_owned_tensor_release_bytes"]
            - report["allocator_after_framework_workspace_clear_bytes"])
        report["final_allocator_allocated_bytes"] = torch.cuda.memory_allocated()
        report["no_surviving_dense_GPU_W"] = locals().get("native_W") is None and locals().get("reconstructed") is None
        require(report["no_surviving_dense_GPU_W"] and report["final_allocator_allocated_bytes"] <= initial_allocator_allocated_bytes, "Owned dense W/cache allocator cleanup failed")
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = repr(error)
        report["failure_cleanup_scope"] = "Worker process exit releases CUDA allocations; successful lifecycle cleanup was not established."
        raise
    finally:
        stop.set()
        report["wall_seconds"] = time.monotonic() - began
        write_report()
        signal.alarm(0)
        hard_stop.set()


if __name__ == "__main__":
    main()
