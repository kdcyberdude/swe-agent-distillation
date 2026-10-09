"""Default-off one-gate raw-owner/autograd screen. No FSDP/training."""
import argparse
import hashlib
import importlib.util
import json
import os
import signal
from pathlib import Path
import threading
import time
import sys
import gc
import weakref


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
    report = {"scope": "one-gate real meta-registration, raw-resident original Marlin forward and original autograd matmul; no FSDP/training/quality/speed promotion", "admission_sha256": sha(admission_path), "design_sha256": sha(design_path), "worker_sha256": sha(__file__), "status": "STARTED", "observed_lease_FDs": list(observed_lease_FDs), "cases": {}, "new_FP64_contractions": 0, "numerical_qualified": False, "training_quality_qualified": False, "performance_qualified": False}
    def write_report():
        payload = (json.dumps(report, indent=2) + "\n").encode()
        require(len(payload) <= plan["receipt_cap_bytes"], "Receipt serialization cap exceeded")
        (output / "operation.json").write_bytes(payload)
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
        owned_source = load_source(plan["owner_source"], "held_private_raw_owner")
        require(prototype.triton.__version__ == plan["triton_version"], "Pinned Triton runtime differs")
        sys.path.insert(0, plan["adapter_dir"])
        sys.path.insert(0, plan["benchmark_dir"])
        import qat_bf16_recomputed_policy_v25 as factory
        import qat_actor_native_marlin_linear_v4 as native
        policy = factory.make_policy(checkpoint.parent)
        before = tuple(policy.named_parameters())
        before_state = tuple(policy.state_dict())
        trainable = tuple((name, p) for name, p in before if p.requires_grad)
        native_modules = [(name, module) for name, module in policy.named_modules()
                          if hasattr(module, "_actor_native_marlin_spec")]
        require(len(native_modules) == 410 and len(trainable) == 220
                and all(p.is_meta and p.dtype == torch.bfloat16 for _, p in before),
                "Actual original meta410/220 factory discovery failed")
        require(policy.lm_head.weight is policy.text_model.embed_tokens.weight, "Original head alias changed")
        gate = next(module for _, module in native_modules if module._actor_native_marlin_spec["stem"] == plan["stem"])
        spec = gate._actor_native_marlin_spec
        require(tuple(spec["shape"]) == (21504, 5376) and tuple(spec["group_shape"]) == (43008, 5376),
                "Original actual gate/up native group differs")
        report["actual_meta_factory_scope"] = {"native_modules": 410, "trainable_parameter_objects": 220,
             "all_parameters_meta": True, "tied_head_identity": True, "FSDP_or_loader_executed": False,
             "LoRA_arithmetic_or_optimizer_executed": False}
        native.disable_native_marlin_cpu_mirror()
        config = json.loads(Path(plan["config"]).read_text())
        scheme = QuantizationConfig.model_validate(config["quantization_config"]).config_groups["group_0"]
        with safe_open(checkpoint, framework="pt", device="cpu") as reader:
            state = {key: reader.get_tensor(plan["stem"] + "." + key)
                     for key in ("weight_packed", "weight_scale", "weight_shape")}
        dense_cpu = PackedQuantizationCompressor.decompress(state, scheme)["weight"].to(torch.bfloat16).contiguous()
        def tensor_sha(value):
            value = value.detach().cpu().contiguous()
            return hashlib.sha256(memoryview(value.view(torch.uint8).numpy()).cast("B")).hexdigest()
        require(tensor_sha(dense_cpu) == plan["represented_weight_sha256"], "Original represented W changed")
        fixture = load_file(plan["fixture"], device="cpu")
        proof = load_file(plan["higher_reference"]["path"], device="cpu")
        retained, controls = {}, {}
        for case in plan["cases"]:
            join = plan["retained_X_Y_joins"][case]
            with safe_open(join["source_array"], framework="pt", device="cpu") as reader:
                X = reader.get_tensor(join["X_key"])
                source_gO = reader.get_tensor(join["source_gO_key"])
                source_gI = reader.get_tensor(join["source_gI_key"])
            require(list(X.shape) == join["X_shape"] and X.dtype == torch.bfloat16,
                    "Actual norm-output alias X shape/dtype differs")
            require(tensor_sha(X) == join["X_sha256"],
                    "Actual norm-output alias differs from captured native X bytes")
            require(source_gO.dtype == source_gI.dtype == fixture[case + ".gO"].dtype
                    == fixture[case + ".gI"].dtype == torch.bfloat16
                    and tuple(source_gO.shape) == tuple(fixture[case + ".gO"].shape)
                    == (1, plan["case_shapes"][case][0], 21504)
                    and tuple(source_gI.shape) == tuple(fixture[case + ".gI"].shape)
                    == (1, plan["case_shapes"][case][0], 5376)
                    and torch.equal(source_gO.view(torch.uint8), fixture[case + ".gO"].view(torch.uint8))
                    and torch.equal(source_gI.view(torch.uint8), fixture[case + ".gI"].view(torch.uint8)),
                    "Selected captured gO/gI bytes differ from pinned fixture")
            retained[case] = X
            del source_gO, source_gI
        def actual_X(case):
            join = plan["retained_X_Y_joins"][case]
            layout = join["X_layout"]
            shape, stride, offset = layout["shape"], layout["stride"], layout["storage_offset"]
            size = offset + sum((d - 1) * s for d, s in zip(shape, stride)) + 1
            storage = torch.empty(size, dtype=torch.bfloat16, device="cuda")
            value = storage.as_strided(shape, stride, offset)
            value.copy_(retained[case])
            require(list(value.stride()) == stride and value.storage_offset() == offset
                    and value.data_ptr() % 256 == layout["data_pointer_mod256"], "Original X live layout differs")
            return value.requires_grad_(True)
        def strict(reference, candidate):
            a, b = reference.reshape(-1, reference.shape[-1]), candidate.reshape(-1, candidate.shape[-1])
            return assess.accuracy(a.double(), b, list(range(a.shape[0])), list(range(a.shape[1])))
        for case in plan["cases"]:
            inputs = actual_X(case)
            incoming = fixture[case + ".gO"].to("cuda").contiguous()
            require(tuple(incoming.shape) == (1, plan["case_shapes"][case][0], 21504), "Incoming contract differs")
            native_W = dense_cpu.to("cuda")
            Y_control = native.native_marlin_fixed_base(inputs, native_W, spec)
            control_Y_sha256 = tensor_sha(Y_control)
            require(control_Y_sha256 == plan["retained_X_Y_joins"][case]["Y_sha256"],
                    "Original control Y differs from captured native hash witness")
            gI_control = torch.autograd.grad(Y_control, inputs, incoming)[0]
            controls[case] = (Y_control.detach().cpu(), gI_control.detach().cpu())
            control_prepared = native._native_prepared(spec, inputs.device)
            prepared_hashes = [tensor_sha(t) for t in control_prepared]
            require(prepared_hashes == plan["prepared_witness_sha256"], "Original native prepared witness differs")
            report["cases"][case] = {"original_X_alias_and_native_metadata_hash_join_verified": True,
                "source_gO_gI_byte_equal_pinned_fixture": True,
                "captured_native_Y_payload_available": False,
                "captured_native_Y_witness_scope": "Represented SHA only; absolute Y accuracy unknown",
                "captured_native_Y_sha256": plan["retained_X_Y_joins"][case]["Y_sha256"],
                "control_Y_sha256": control_Y_sha256,
                "control_Y_recorded_hash_witness_match": True,
                "original_live_X_layout_recreated": True,
                "original_live_gO_layout": "unknown; represented pinned contiguous fixture",
                "prepared_control_sha256": prepared_hashes,
                "control_gI_recorded_regression": strict(fixture[case + ".gI"], controls[case][1]),
                "control_gI_recorded_exact_diagnostic": assess.difference(controls[case][1], fixture[case + ".gI"])}
            write_report()
            del inputs, incoming, native_W, Y_control, gI_control, control_prepared
        native.clear_native_marlin_caches()
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        representation_checks, transient_weight_refs = [], []
        def exact_decode(q, scales):
            weight = prototype.decode_weight(q, scales)
            require(torch.equal(weight.detach().cpu().view(torch.uint8), dense_cpu.view(torch.uint8)),
                    "Complete transient BF16 W representation differs")
            representation_checks.append(True)
            transient_weight_refs.append(weakref.ref(weight))
            return weight
        owner = owned_source.RawOwner(torch, native, exact_decode,
                   owned_source.checkpoint_raw_loader, torch.device("cuda", 0),
                   plan["raw_owner_screen_cap_bytes"], root_admitted=True)
        binding = owned_source.install_into_meta_policy(policy, owner)
        removed = {name + ".weight" for name, _ in native_modules}
        require(tuple(policy.named_parameters()) == tuple((name, p) for name, p in before if name not in removed),
                "Actual remaining parameter names/objects/order changed")
        require(tuple((n, p) for n, p in policy.named_parameters() if p.requires_grad) == trainable,
                "Actual220 LoRA identities/order changed")
        report["actual410_deregistered_220_LoRA_preserved_meta_only"] = True
        torch.cuda.reset_peak_memory_stats()
        for case in plan["cases"]:
            inputs = actual_X(case)
            incoming = fixture[case + ".gO"].to("cuda").contiguous()
            Y_candidate = gate(inputs)
            candidate_Y_sha256 = tensor_sha(Y_candidate)
            require(candidate_Y_sha256 == plan["retained_X_Y_joins"][case]["Y_sha256"],
                    "Candidate Y differs from captured native hash witness")
            require(not Y_candidate.grad_fn.saved_tensors, "Owner autograd saved a tensor")
            require(isinstance(Y_candidate.grad_fn.spec, dict)
                    and all(not isinstance(v, torch.Tensor) for v in Y_candidate.grad_fn.spec.values()),
                    "Owner autograd retained tensor descriptor")
            candidate_prepared = native._native_prepared(spec, inputs.device)
            hashes = [tensor_sha(t) for t in candidate_prepared]
            require(hashes == plan["prepared_witness_sha256"], "Resident raw staging prepared bytes differ")
            gI_candidate = torch.autograd.grad(Y_candidate, inputs, incoming)[0]
            torch.cuda.synchronize()
            require(all(ref() is None for ref in transient_weight_refs),
                    "Transient decoded dense W survived original backward")
            Y_cpu, gI_cpu = Y_candidate.detach().cpu(), gI_candidate.detach().cpu()
            entry = report["cases"][case]
            entry.update(candidate_prepared_sha256=hashes,
                paired_Y_regression=strict(controls[case][0], Y_cpu),
                paired_gI_regression=strict(controls[case][1], gI_cpu),
                candidate_Y_sha256=candidate_Y_sha256,
                candidate_Y_recorded_hash_witness_match=True,
                candidate_gI_recorded_regression=strict(fixture[case + ".gI"], gI_cpu),
                finite=bool(torch.isfinite(Y_cpu).all() and torch.isfinite(gI_cpu).all()),
                descriptor_only_context=True, transient_dense_W_weakrefs_released=True,
                exact_hashes_diagnostic={"Y_native_candidate": assess.difference(Y_cpu, controls[case][0]),
                    "gI_native_candidate": assess.difference(gI_cpu, controls[case][1])},
                raw_owner_bytes=owner.raw_bytes, raw_owner_misses=owner.raw_misses)
            if case == "full1024":
                rr, cc = plan["higher_reference"]["rows"], plan["higher_reference"]["columns"]
                reference = proof["reference64_sample"]
                entry["reused_higher_reference"] = {
                    "native": assess.accuracy(reference, controls[case][1].reshape(-1, 5376)[rr][:, cc], rr, cc),
                    "candidate": assess.accuracy(reference, gI_cpu.reshape(-1, 5376)[rr][:, cc], rr, cc),
                    "historical_two_absolute_outliers_remain_visible": True, "new_reference_contractions": 0}
            else:
                entry["higher_precision_accuracy"] = "unknown: no retained tail13 higher reference"
            gates = [v for k, v in entry.items() if k.endswith("regression")]
            write_report()
            require(entry["finite"] and all(v["passes_predeclared_sampled_component_budget"] for v in gates),
                    "Original captured gate strict regression gate failed")
            require(owner.raw_bytes == plan["raw_owner_screen_cap_bytes"] and owner.raw_misses == 2,
                    "Original two-stem raw dedup/cap differs")
            del inputs, incoming, Y_candidate, gI_candidate, candidate_prepared, Y_cpu, gI_cpu
        report["represented_weight_complete_byte_exact"] = len(representation_checks) == 2 and all(representation_checks)
        report["raw_owner_peak_bytes"] = owner.raw_peak_bytes
        report["candidate_allocator_peak_bytes"] = torch.cuda.max_memory_allocated()
        binding.restore_meta()
        require(tuple(policy.named_parameters()) == before and tuple(policy.state_dict()) == before_state,
                "Actual meta inverse failed")
        require(policy.lm_head.weight is policy.text_model.embed_tokens.weight, "Actual meta head alias inverse failed")
        report["actual_meta_inverse_and_raw_release"] = True
        report["no_surviving_owned_dense_GPU_W"] = (not owner.raw_items and owner.raw_bytes == 0
            and all(ref() is None for ref in transient_weight_refs))
        del binding, owner, controls, retained, fixture, proof, dense_cpu, state, policy, gate, native_modules, before, trainable
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        report["allocator_after_owned_tensor_release_bytes"] = torch.cuda.memory_allocated()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        report["allocator_after_framework_workspace_clear_bytes"] = torch.cuda.memory_allocated()
        report["framework_workspace_clear_released_bytes"] = report["allocator_after_owned_tensor_release_bytes"] - report["allocator_after_framework_workspace_clear_bytes"]
        report["final_allocator_allocated_bytes"] = torch.cuda.memory_allocated()
        require(report["final_allocator_allocated_bytes"] <= initial_allocator_allocated_bytes,
                "Exact initial allocator baseline cleanup failed")
        report["peaks"] = peak
        report["status"] = "ONE_GATE_RAW_OWNER_AUTOGRAD_REGRESSION_AND_META_INVERSE_PASS_ABSOLUTE_ACCURACY_HELD"
        report["performance_timing_scope"] = "whole-worker diagnostic includes meta factory/import/compile/control/references; no performance pair or MFU claim"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = repr(error)
        report["failure_cleanup_scope"] = "Worker process exit releases CUDA allocations; successful lifecycle cleanup not established."
        raise
    finally:
        stop.set()
        report["wall_seconds"] = time.monotonic() - began
        write_report()
        signal.alarm(0)
        hard_stop.set()


if __name__ == "__main__":
    main()
