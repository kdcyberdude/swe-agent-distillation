"""CPU-only retained metadata/source audit; never imports the training framework."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-direct-P2P-hardware-resume-20261010-"
G = "sft31-current-GPU-accum-original6-resume-20261010-"
B = "sft31-current-replica32-backward-profile-resume-20261010-"
JOB = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_GPU_accum_original6_resume_20261010_v1"
TORCH = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/torch"
ledger, logical_bytes = [], 0
started = time.perf_counter()


def read(path, *, expected=None, structured=True):
    global logical_bytes
    path = Path(path).resolve()
    assert path.suffix in {".json", ".py", ".md", ".txt", ".log", ""}
    size = path.stat().st_size
    assert size < 8 * 2**20 and logical_bytes + size <= 256 * 2**20
    data = path.read_bytes()
    logical_bytes += len(data)
    digest = hashlib.sha256(data).hexdigest()
    assert expected is None or digest == expected, str(path)
    ledger.append({"path": str(path), "bytes": len(data), "sha256": digest})
    return json.loads(data) if structured else data.decode()


def source(path, pins):
    return read(path, expected=pins.get(str(Path(path).resolve())), structured=False)


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.alarm(180)
    hardware = read(HERE / "hardware-peer-first-principles-resume-20261009-snapshot-v2.json")
    topology = read(HERE / "four-recipe-current-PCIe-owner-topology-resume-20261009-v1.json")
    peer = read(HERE / "current-boot-peer-matrix-resume-20261009-result-v1.json")
    collective = read(HERE / "current-boot-training-size-NCCL-resume-20261009-readout-result-v1.json")
    closed = read(HERE / (G + "runtime-independent-readout-v1.json"))
    prep = read(HERE / (G + "preparation-v1.json"))
    pins = prep["source_sha256"]
    result = read(JOB / "worker/candidate/result.json", expected=closed["evidence"]["actual_training_result"]["sha256"])
    log = read(JOB / "worker/candidate/launcher.log", structured=False)
    profile = read(HERE / (B + "bottleneck-independent-readout-v1.json"))
    descriptors = read(HERE / (B + "trace-reader-rank0-result-v1.json"))
    prior_fit = read(HERE / "sft31-current-raw-resident-GPU-activation-fit-resume-20261009-readout-result-v1.json")
    routes = [read(JOB / f"worker/candidate/raw-resident-route-rank{i}.json") for i in range(6)]
    chain, current = [], "qat_bf16_recomputed_policy_v25"
    while True:
        text = source(ROOT / f"grpo_workstation_lab/adapters/{current}.py", pins)
        tree = ast.parse(text)
        chain.append(current)
        if any(isinstance(x, ast.FunctionDef) and x.name == "init_policy" for x in tree.body):
            initializer = text
            break
        assignment = next(x for x in tree.body if isinstance(x, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "init_policy"
                                  for target in x.targets for t in ast.walk(target)))
        alias = next(x.value.id for x in ast.walk(assignment.value)
                     if isinstance(x, ast.Attribute) and x.attr == "init_policy")
        current = next(a.name for x in tree.body if isinstance(x, ast.Import)
                       for a in x.names if (a.asname or a.name) == alias)
        assert len(chain) <= 16
    calls = [ast.unparse(x) for x in ast.walk(ast.parse(initializer))
             if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "fully_shard"]
    assert len(calls) == 2 and set(calls) == {"fully_shard(layer, mesh=mesh)", "fully_shard(policy, mesh=mesh, ignored_params={tied})"}
    installed = {}
    for filename in ["version.py", "distributed/fsdp/_fully_shard/_fully_shard.py",
                     "distributed/fsdp/_fully_shard/_fsdp_api.py", "distributed/fsdp/_fully_shard/_fsdp_param.py",
                     "distributed/fsdp/_fully_shard/_fsdp_param_group.py", "distributed/fsdp/_fully_shard/_fsdp_collectives.py"]:
        installed[filename] = read(TORCH / filename, structured=False)
    fully = next(x for x in ast.parse(installed["distributed/fsdp/_fully_shard/_fully_shard.py"]).body
                 if isinstance(x, ast.FunctionDef) and x.name == "fully_shard" and len(x.body) > 1)
    defaults = dict(zip([x.arg for x in fully.args.kwonlyargs],
                        [ast.unparse(x) if x is not None else None for x in fully.args.kw_defaults]))
    assert defaults["offload_policy"] == "OffloadPolicy()" and defaults["mp_policy"] == "MixedPrecisionPolicy()"
    for name in ["sft31-current-raw-resident-training-resume-20261009-helper-v1.py",
                 "sft31_row_first_loader_facade_resume_20261009_v1.py",
                 "sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py"]:
        source(HERE / name, pins)
    read(ROOT / "benchmarks/.venv/lib/python3.12/site-packages/nvidia_nccl_cu13-2.29.7.dist-info/METADATA", structured=False)
    read(ROOT / "benchmarks/results/gpu_setup/driver615/patched-source/README.md", structured=False)
    read(ROOT / "benchmarks/results/gpu_setup/driver615/patched-source/patch-libcuda-p2p.py", structured=False)
    riser = read(ROOT / "benchmarks/results/gpu_setup/riser-layout.json")
    config = read(ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/config.json", expected=result["model_config_sha256"])["text_config"]
    transports = [x for x in log.splitlines() if " via " in x and "Channel " in x]
    assert transports and all("via P2P/CUMEM" in x for x in transports)
    edges = sorted({tuple(map(int, (x.split(": ", 1)[1].split("[", 1)[0],
                                    x.split(" -> ", 1)[1].split("[", 1)[0]))) for x in transports})
    assert all((i, (i + 1) % 6) in edges for i in range(6))
    assert "NCCL version 2.29.7+cuda13.2" in log and "NCCL_P2P_LEVEL set by environment to SYS" in log
    raw_bytes = 16473784320
    assert all(r["completed"] and r["stats"]["native_removed"] == 410
               and r["stats"]["FSDP_native_weights"] == 0 and r["stats"]["raw_peak_bytes"] == raw_bytes
               and r["stats"]["trainable_parameter_objects"] == 220 for r in routes)
    rows = []
    for rank in range(6):
        endpoint = hardware["endpoints"][rank]
        assert endpoint["physical_GPU"] == rank
        assert endpoint["lineage"][-1]["max_link_speed"] == "16.0 GT/s PCIe"
        rows.append({"rank": rank, "UUID": result["uuids"][rank], "board": "RTX5090" if rank in [0, 1, 5] else "RTX4090",
                     "nominal_VRAM_GiB": 32 if rank in [0, 1, 5] else 24,
                     "endpoint": endpoint["lineage"][0], "upstream": endpoint["lineage"][-1],
                     "BAR1_aperture_bytes": endpoint["BAR1"]["aperture_bytes"], "IOMMU_domain": endpoint["iommu_domain_type"],
                     "declared_board_cap_MiB": prep["budget"]["GPU_memory_MiB"][str(rank)],
                     "allocator_reserve_MiB": prep["budget"]["allocator_reserve_MiB"],
                     "max_allocated_bytes_original6_G": max(x["peak_allocated_bytes"] for x in result["per_rank"][rank]["rows"]),
                     "max_reserved_bytes_original6_G": max(x["peak_reserved_bytes"] for x in result["per_rank"][rank]["rows"])})
    nccl_descriptors = [x for x in descriptors["actual_kernel_launch_descriptors"] if "nccl" in x["descriptor"]["name"].lower()]
    report = {"schema": "large_SFT_direct_P2P_retained_hardware_and_route_audit_v1",
              "created_UTC": datetime.now(timezone.utc).isoformat(), "status": "SOURCE_AND_RETAINED_METADATA_AUDIT_ONLY_NO_DISPATCH",
              "scope": "large SFT GPUs0–5; GPU6 excluded; no current GPU queries or lease/allocation changes",
              "hardware_snapshot_capture_UTC": topology["captured_utc"], "hardware_snapshot_boot": hardware["current_boot"],
              "driver": hardware["current_driver"], "patched_driver_fork_commit": hardware["model"]["driver_fork_commit"],
              "riser_description": riser, "cards": rows,
              "topology": "PHB 0↔1 and3↔4; all other training-card pairs NODE; single NUMA0; no NVLink reported",
              "P2P_capability": "retained read/write capability OK for all30 directed training-card pairs",
              "peer_copy": {"evidence_scope": "2026-10-09 current-boot CUDA sample copy diagnostics; pair tests, not simultaneous training",
                            "write_range_GB_per_s": peer["peer_write_offdiag_GB_per_s_range"],
                            "read_range_GB_per_s": peer["peer_read_offdiag_GB_per_s_range"],
                            "write_matrix_first_read_case_GB_per_s": peer["cases"][0]["peer_writes_GB_per_s"],
                            "encoding_ceiling_GB_per_s_per_direction": peer["Gen4_x16_encoding_ceiling_GB_per_s_per_direction"],
                            "limits": peer["limits"]},
              "current_G_transport": {"job": str(JOB), "NCCL_log_version": "2.29.7+cuda13.2", "torch": result["torch"],
                                      "torch_git_version": "cf30153c4c131c8164ee7798e5022d810682e2cb", "torch_CUDA_build": "13.0",
                                      "P2P_LEVEL": "SYS", "channel_transport": "P2P/CUMEM", "logged_channel_connection_lines": len(transports),
                                      "logged_directed_edges": edges, "SHM_or_NET_channel_connection_lines": 0,
                                      "kernel_protocol_per_current_G_collective": None,
                                      "scope": "All logged channel connections direct; bootstrap sockets/CPU proxy are control, not evidence of host-staged payload. No per-message wire counters."},
              "FSDP_configuration": {"implementation": "FSDP2 fully_shard", "factory_initializer_alias_chain": chain,
                                     "actual_factory_calls": calls, "mesh": "CUDA one-dimensional six-rank",
                                     "shard": "dimension0 DTensor", "offload_policy_default": defaults["offload_policy"],
                                     "CPU_parameter_gradient_optimizer_offload": False, "mixed_precision_policy_default": defaults["mp_policy"],
                                     "trainable_parameters": "220 BF16 LoRA tensors; remaining frozen norms managed; tied embedding/head ignored and GPU-replicated",
                                     "native_frozen_matrix_registered_parameters_removed": 410,
                                     "raw_frozen_checkpoint_storage_bytes_each_GPU": raw_bytes,
                                     "explicit_host_crossings": "save_on_cpu(pin_memory=False) and attention backward retained tensors/final CPU cast-return; separate from FSDP. Owned detailed audit by CPU44.",
                                     "clip": "Existing each-local-shard squared norm, scalar CUDA float64 SUM all-reduce, one shared global min(1,1/norm); no new FP64 matrix arithmetic"},
              "collective_device_routes": [
                  {"operation": "all_gather", "route": "CUDA FSDP grouped parameter inputs/output -> NCCL P2P/CUMEM -> peer GPU", "B_profile_evidence": "AllGather_RING_LL;120 four-block launches +1 one-block launch onrank0"},
                  {"operation": "reduce_scatter", "route": "CUDA unsharded BF16 gradients -> NCCL P2P/CUMEM -> CUDA local BF16 gradient shard", "B_profile_evidence": "ReduceScatter_Sum_bf16_RING_LL;60 four-block launches onrank0"},
                  {"operation": "all_reduce", "route": "CUDA global clipping norm scalar -> NCCL P2P/CUMEM -> same CUDA scalar; B also records separate float32 collective whose precise owner stays unknown here", "B_profile_evidence": "one f64 and one f32 AllReduce_Sum_RING_LL launch onrank0"}],
              "B_profile_separate_cohort": {"job": profile["job"], "rank0_actual_NCCL_descriptors": nccl_descriptors,
                                            "rows": [{"rank": x["rank"], "update_seconds": x["complete_update"]["seconds"],
                                                      "NCCL_union_seconds": x["GPU_intervals_seconds"]["NCCL_union"],
                                                      "non_NCCL_compute_union_seconds": x["GPU_intervals_seconds"]["non_NCCL_compute_union"]} for x in profile["rows"]],
                                            "interpretation": "Overlapping intervals, readiness waits and heterogeneous batches; not additive time, not wire bandwidth or hardware ceiling"},
              "synthetic_collectives_separate_cohort": {"status": collective["status"], "scope": collective["limits"], "versions": [x["version"] for x in collective["cases"]]},
              "G_original6_observation": closed["performance"],
              "prior_GPU_activation_fit_reused": {k: prior_fit[k] for k in ["status", "first_update_fit_passed", "actual_productive_updates", "rank_peaks", "child_finished_utc", "fullsix_fit_numerical_quality_sustained_performance_hardware_limit", "numerical_qualified", "performance_qualified"]},
              "GPU_raw_shard_design": {"implemented": False, "dispatch_ready": False, "expected_gain": None, "peak_fit": None,
                                       "nominal_equal_shard_bytes": raw_bytes // 6,
                                       "nominal_replicated_storage_reduction_bytes_each_rank": raw_bytes - raw_bytes // 6,
                                       "scope": "Storage arithmetic before per-tensor row padding, alignment, gather buffers, decoded BF16 layer, prepared cache, activations, communication and optimizer scratch",
                                       "compressed_gather_payload_per_complete_raw_model_pass_bytes_each_rank_nominal": raw_bytes * 5 // 6,
                                       "head_replicated_BF16_bytes": config["hidden_size"] * config["vocab_size"] * 2,
                                       "strategy": "GPU-local packed W4+BF16 scale row shards, bounded one-layer CUDA P2P all-gather into local storage, original native preparation and unchanged BF16 VJP; keep LoRA shards/gradient/Adam GPU-resident and preserve global clipping/objective"},
              "sustainable_bounds_unknown": ["actual concurrent six-GPU PCIe fabric cut capacity", "training wire bytes per cut and exposed wait", "loaded link speed/error/thermal stability for hours", "shape/precision-specific sustainable compute and GDDR6X/GDDR7 bandwidth", "all-GPU activation-resident peak and time/energy to equivalent quality"],
              "qualification": {k: False for k in ["new_numerical", "new_pilot", "new_broader_quality", "new_performance", "sustained", "hardware_limit"]},
              "source_and_metadata_receipts": ledger,
              "resources": {"CPU_affinity": sorted(os.sched_getaffinity(0)), "math_threads": 1, "CUDA_VISIBLE_DEVICES": "", "AS_limit_bytes": 512 * 2**20,
                            "deadline_seconds": 180, "logical_read_limit_bytes": 256 * 2**20, "logical_bytes_read_this_audit_phase": logical_bytes,
                            "seconds": time.perf_counter() - started, "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                            "raw_trace_bytes_read": 0, "tensor_payload_bytes_read": 0, "framework_imports": 0, "GPU_calls": 0, "training_calls": 0}}
    out = HERE / (PREFIX + "report-v1.json")
    assert not out.exists(), "Immutable report already exists"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "output": str(out), "bytes": out.stat().st_size,
                      "source_receipts": len(ledger), "resources": report["resources"]}))


if __name__ == "__main__":
    main()
