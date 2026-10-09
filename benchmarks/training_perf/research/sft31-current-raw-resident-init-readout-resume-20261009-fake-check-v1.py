"""Tiny synthetic metadata guard checks; never reads the actual job or tensors."""
import copy, hashlib, json, pathlib, runpy

H = pathlib.Path(__file__).resolve().parent
P = "sft31-current-raw-resident-init-readout-resume-20261009-"
reader = H / (P + "reader-v1.py")
n = runpy.run_path(str(reader))
AP, MF, ENTRY, EX = (n[k] for k in ("AP_SHA", "MF_SHA", "ENTRY_SHA", "EXECUTED_SHA"))
uuids = ["GPU-synthetic-rank-" + str(i) for i in range(6)]
caps = {str(i): 30720 if i in (0, 1, 5) else 22528 for i in range(6)}
pin = lambda x: {"path": "/synthetic/" + x + ".json", "sha256": x}
p = {"job_label": "synthetic-init-only", "python": "/synthetic/python", "torchrun": "/synthetic/torchrun", "worker": "/synthetic/worker", "candidate": "/synthetic/worker/candidate", "repository": "/synthetic/repo", "raw_helper": "/synthetic/helper", "owner": "/synthetic/owner", "inputs": {k: pin(k) for k in ("AP", "MF", "launch", "child_launch", "root_review", "one_gate")}}
p["inputs"]["AP"]["sha256"], p["inputs"]["MF"]["sha256"] = AP, MF
sources = {p["raw_helper"]: "b51745793eb054cf62fae24e99d6242587679acc478d2fd57d1e87cc5f5ff109", p["owner"]: "4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98"}
binding = {"controller": {"path": "/synthetic/controller", "sha256": "controller"}, "entry": {"path": "/synthetic/entry", "sha256": ENTRY}}
ap = {"job_label": p["job_label"], "GPU_UUIDs": uuids, "phase": "init_only", "source_sha256": sources, "budget": {"GPU_memory_MiB": caps}, "controller_binding": binding, "root_source_admission": {"sha256": p["inputs"]["root_review"]["sha256"], "one_gate_prerequisite": p["inputs"]["one_gate"]}}
command = [p["python"], binding["controller"]["path"], "--run", "--plan", p["inputs"]["AP"]["path"], "--output", p["worker"]]
cc = [p["torchrun"], "--standalone", "--nproc-per-node=6", "--", binding["entry"]["path"], "--run", "--plan", p["inputs"]["AP"]["path"], "--mode", "candidate", "--output", p["candidate"]]
fullsources = {**sources, p["inputs"]["AP"]["path"]: AP}
mf = {"label": p["job_label"], "gpus": list(range(6)), "source_sha256": fullsources, "command": command[:-1] + ["{output}"], "cpu_threads": 24, "worker_threads": 4, "max_ram_gib": 208, "timeout_seconds": 1440, "max_gpu_memory_mib": caps}
start, innerstart, end, closed = ("2026-01-01T00:00:" + s + "+00:00" for s in ("00", "02", "10", "12"))
d = {"AP": ap, "MF": mf, "job": copy.deepcopy(mf), "launch": {"job_sha256": MF, "source_sha256": fullsources, "uuids": uuids, "gpus": list(range(6)), "command": command, "started_utc": start, "pid": 100, "boot_id": "fake-boot", "cores": list(range(24))}, "receipt": {"exit_code": 0, "reason": "completed", "timed_out": False, "gpus": list(range(6)), "command": command, "finished_utc": closed, "wall_seconds": 12}, "child_launch": {"uuids": uuids, "command": cc, "outer_plan_sha256": AP, "controller_pid": 100, "boot_id": "fake-boot", "pid": 101, "started_utc": innerstart, "cores": list(range(24))}, "child_receipt": {"exit_code": 0, "command": cc, "plan_SHA256": AP, "started_utc": innerstart, "finished_utc": end, "whole_child_wall_seconds": 8, "complete_child_board_energy": {"scope": "synthetic fake, not measured", "joules": 0}}, "result": {"phase": "init_only", "order": ["candidate"], "actual_training_updates": 0, "controller_seconds": 11, "peak_tree_RSS_bytes": 1234, "peak_board_increment_MiB": {str(i): 1 for i in range(6)}, "training_peak_fit": "unknown", **{k: False for k in ("numerical_qualified", "performance_qualified", "training_quality_qualified", "performance_promotion", "physics_ceiling")}}}
d["root_review"] = {"onegate_scalar_gates_verified": True, "independent_init_review_embedded": {"source_review_passed": True}, "entry": binding["entry"], "controller": binding["controller"], "one_gate_prerequisite": p["inputs"]["one_gate"]}
d["one_gate"] = {"status": "ONE_GATE_RAW_OWNER_AUTOGRAD_REGRESSION_AND_META_INVERSE_PASS_ABSOLUTE_ACCURACY_HELD", "actual410_deregistered_220_LoRA_preserved_meta_only": True, "actual_meta_inverse_and_raw_release": True, "initial_allocator_allocated_bytes": 0, "final_allocator_allocated_bytes": 0}
d["admission_check"] = {"admission": p["inputs"]["AP"], "entry": binding["entry"], "controller": binding["controller"], "actual_admission_function_returned_exact_plan": True, "onegate_prerequisite_required_descriptor_present": True, "full_source_pins_verified_by_actual_admission": len(sources), "controller_generated_AST_and_whole_inverse": True, "framework_imports": 0, "GPU_calls": 0}
norms = ["text_model.norm.weight"] + [f"text_model.layers.{r}.{name}.weight" for r in range(60) for name in ("self_attn.q_norm", "self_attn.k_norm", "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")]
records = [{"rank": i, "phase": "init_only", "mode": "candidate", "actual_training_updates": 0, "UUID": u[4:], "allocator_allocated_bytes": n["RAW_BYTES"], "allocator_peak_bytes": n["RAW_BYTES"], "allocator_cap_bytes": (caps[str(i)] - 1024) * n["MIB"], "registered_parameter_objects_remaining": 582, "trainable_parameter_objects": 220, "native_registered_weights": 0, "logical_native_frozen_elements": 29286727680, "head_alias": True, "raw_owner_bytes": n["RAW_BYTES"], "activation_optimizer_training_peak_fit": "unknown", "no_training_numerical_quality_or_performance_qualification": True} for i, u in enumerate(uuids)]
lease = "/synthetic/repo/grpo_workstation_lab/orchestration/"
desc = {lease + "lease.lock": {"fd": 4, "mode": "READ", "inode": 111, "lock": "FLOCK ADVISORY READ 111"}}
desc.update({lease + "gpu-leases/" + u + ".lock": {"fd": i + 5, "mode": "WRITE", "inode": i + 112, "lock": "FLOCK ADVISORY WRITE " + str(i + 112)} for i, u in enumerate(uuids)})
for i in range(6):
    witness = {"schema": "e2b_queue_ancestor_lease_witness_v1", "source_closure_exact": True, "outer_job_sha256": MF, "outer_launch_sha256": "launch", "inner_launch_sha256": "child_launch", "boot_id": "fake-boot", "rank_PID": i + 102, "launch_PID": 101, "launch_start_ticks": 2, "launch_argv": [p["python"], *cc], "ancestry": [{"pid": i + 102, "ppid": 101, "start_ticks": 3}, {"pid": 101, "ppid": 100, "start_ticks": 2}, {"pid": 100, "ppid": 1, "start_ticks": 1}], "lease_descriptors": desc, "conflict_probes_blocked": 7, "duplicate_lease_acquisition": False}
    d["memory" + str(i)] = {"rank": i, "records": records, "status": "INIT_AND_RAW_RESIDENCY_ONLY_PASS_TRAINING_PEAK_UNKNOWN"}
    stats = {"trainable_parameter_objects": 220, "FSDP_native_weights": 0, "logical_native_frozen_elements": 29286727680, "head_alias": True, "raw_cap_bytes": n["RAW_BYTES"], "raw_peak_bytes": n["RAW_BYTES"], "final_raw_bytes_before_close": n["RAW_BYTES"], "native_removed": 410, "raw_misses": 410, "full_raw_preload_completed": True, "owned_raw_released": True, "methods_restored": True, "init_state_names_preserved": True, "remaining_sentinel_calls": 1, "raw_identity_guard_calls": 4, "original_seed": 7, "norm_parameter_names": norms, "remaining_sentinels": ["text_model.layers.59.input_layernorm.weight"], "full_model_runtime_qualified": False}
    d["route" + str(i)] = {"rank": i, "mode": "candidate", "phase": "init_only", "actual_training_updates": 0, "completed": True, "stats": stats}
    cache = {k: 0 for k in ("CPU_prepared_bytes", "GPU_current_layer_bytes", "CPU_input_layout_bytes", "CPU_projection_entries", "GPU_projection_entries", "native_forward_calls", "native_repack_calls")}; cache.update({"CPU_prepared_mirror_enabled": False, "CPU_input_layout_cache_enabled": False})
    d["packed" + str(i)] = {"rank": i, "mode": "candidate", "actual_UUID": uuids[i][4:], "completed": True, "allocator_cap_bytes": records[i]["allocator_cap_bytes"], "peak_allocated_bytes": n["RAW_BYTES"], "original_native_methods_restored": True, "plan_sha256": AP, "entry_sha256": ENTRY, "executed_SFT_source_sha256": EX, "source_sha256": sources, "queue_ancestor_lease_witness": witness, "original_native_final_cache": cache, "fresh_initial_and_final_NLL": False, "automatic_promotion": False}
    d["startup" + str(i)] = {"rank": i, "mode": "candidate", "rank_PID": i + 102, "plan_sha256": AP, "entry_sha256": ENTRY, "framework_imports": 0, "GPU_calls": 0, "queue_ancestor_lease_witness": witness}
base = n["qualify"](p, copy.deepcopy(d))
assert base["initialization_qualified"] and base["actual_training_updates"] == 0
cases = {
    "closed_failure": lambda x: x["receipt"].update(exit_code=1),
    "actual_clock": lambda x: x["receipt"].update(wall_seconds=999),
    "child_command": lambda x: x["child_launch"]["command"].append("unadmitted"),
    "source_join": lambda x: x["packed3"].update(executed_SFT_source_sha256="altered"),
    "missing_rank": lambda x: x.pop("route5"),
    "wrong_UUID": lambda x: x["packed4"].update(actual_UUID="wrong"),
    "raw_bytes": lambda x: x["route2"]["stats"].update(final_raw_bytes_before_close=1),
    "cleanup_failure": lambda x: x["route1"]["stats"].update(owned_raw_released=False),
    "norm_missing": lambda x: x["route0"]["stats"]["norm_parameter_names"].pop(),
    "lease_mode": lambda x: x["startup2"]["queue_ancestor_lease_witness"]["lease_descriptors"][lease + "lease.lock"].update(mode="WRITE"),
    "training_claim": lambda x: x["result"].update(performance_qualified=True),
    "training_updates": lambda x: x["route5"].update(actual_training_updates=1),
}
out = {}
for name, mutate in cases.items():
    altered = copy.deepcopy(d); mutate(altered)
    try:
        n["qualify"](p, altered)
    except (ValueError, KeyError) as error:
        out[name] = {"rejected": True, "reason": str(error)}
    else:
        raise AssertionError(name + " was accepted")
report = {"status": "SYNTHETIC_METADATA_GUARDS_PASS", "reader_sha256": hashlib.sha256(reader.read_bytes()).hexdigest(), "positive_fake": True, "negative_fakes": out, "actual_job_qualification_executed": False, "framework_imports": 0, "GPU_calls": 0, "tensor_payload_reads": 0}
(H / (P + "fake-proof-v1.json")).write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"status": report["status"], "negative_guards": len(out)}))
