"""Default-off, framework-free qualification of one closed INIT-only diagnostic."""
import argparse, datetime, hashlib, json, os, pathlib, resource, signal, time

HERE = pathlib.Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-init-readout-resume-20261009-"
AP_SHA = "808557fd4dfd1368e7e33c5584a7eb5a963cffb98af834ffe6275582344bca68"
MF_SHA = "778ad70b1024e740e35f58d1f0628272255917b94ca4b93ac5d131e623e2cf03"
ENTRY_SHA = "08a4a294ad6e0706344ccaf05bec314f67e0a768cccfeb0dc655eecd7326b415"
EXECUTED_SHA = "6e1b151784474a08ae49a3945687093d780506d8d0f292c234336d78d2626338"
RAW_BYTES, MIB = 16473784320, 1048576

def require(value, reason):
    if not value:
        raise ValueError(reason)

def load(pin):
    p = pathlib.Path(pin["path"])
    require(p.suffix == ".json" and p.stat().st_size <= 4 * MIB, "Small JSON metadata only")
    b = p.read_bytes()
    require(hashlib.sha256(b).hexdigest() == pin["sha256"], "Metadata pin mismatch: " + str(p))
    return json.loads(b)

def qualify(p, d):
    ap, mf, job, launch, closed = (d[k] for k in ("AP", "MF", "job", "launch", "receipt"))
    inner, child, result = (d[k] for k in ("child_launch", "child_receipt", "result"))
    require(closed["exit_code"] == 0 and closed["reason"] == "completed" and not closed["timed_out"], "Closed INIT failed: " + str(closed))
    require(job == mf and launch["job_sha256"] == MF_SHA and job["label"] == ap["job_label"] == p["job_label"], "Canonical job/AP/MF identity")
    require(mf["source_sha256"] == launch["source_sha256"] == {**ap["source_sha256"], p["inputs"]["AP"]["path"]: AP_SHA}, "Exact declared source closure")
    uuids, sources = ap["GPU_UUIDs"], ap["source_sha256"]
    require(len(set(uuids)) == 6 and launch["uuids"] == inner["uuids"] == uuids and mf["gpus"] == launch["gpus"] == closed["gpus"] == list(range(6)), "Original six GPU allocation")
    require(ap["phase"] == result["phase"] == "init_only" and result["order"] == ["candidate"] and result["actual_training_updates"] == 0, "INIT-only scope")
    command = [str(p["python"]), ap["controller_binding"]["controller"]["path"], "--run", "--plan", p["inputs"]["AP"]["path"], "--output", p["worker"]]
    child_command = [str(p["torchrun"]), "--standalone", "--nproc-per-node=6", "--", ap["controller_binding"]["entry"]["path"], "--run", "--plan", p["inputs"]["AP"]["path"], "--mode", "candidate", "--output", p["candidate"]]
    require(closed["command"] == launch["command"] == command and inner["command"] == child["command"] == child_command and mf["command"] == command[:-1] + ["{output}"], "Actual controller/child command")
    require(child["exit_code"] == 0 and child["plan_SHA256"] == inner["outer_plan_sha256"] == AP_SHA and inner["controller_pid"] == launch["pid"] and inner["boot_id"] == launch["boot_id"], "Actual child closure")
    clock = lambda s: datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    require(clock(launch["started_utc"]) <= clock(inner["started_utc"]) <= clock(child["finished_utc"]) <= clock(closed["finished_utc"]), "Actual nested clocks")
    require(child["started_utc"] == inner["started_utc"] and abs((clock(closed["finished_utc"]) - clock(launch["started_utc"])).total_seconds() - closed["wall_seconds"]) < 0.1, "Direct actual job clock")
    require(0 < closed["wall_seconds"] <= 1440 and 0 < child["whole_child_wall_seconds"] <= 630 and 0 < result["controller_seconds"] <= 1380, "Bounded actual durations")
    require(mf["cpu_threads"] == 24 and mf["worker_threads"] == 4 and mf["max_ram_gib"] == 208 and mf["timeout_seconds"] == 1440 and launch["cores"] == inner["cores"] == list(range(24)), "Admitted CPU/RAM/time envelope")
    caps = ap["budget"]["GPU_memory_MiB"]
    require(caps == mf["max_gpu_memory_mib"] == {"0": 30720, "1": 30720, "2": 22528, "3": 22528, "4": 22528, "5": 30720} and result["peak_tree_RSS_bytes"] <= 208 * 1024**3 and all(result["peak_board_increment_MiB"][str(r)] <= caps[str(r)] for r in range(6)), "Actual resource caps")
    review, gate = d["root_review"], d["one_gate"]
    check = d["admission_check"]
    require(check["admission"] == p["inputs"]["AP"] and check["entry"] == ap["controller_binding"]["entry"] and check["controller"] == ap["controller_binding"]["controller"] and check["actual_admission_function_returned_exact_plan"] and check["onegate_prerequisite_required_descriptor_present"] and check["full_source_pins_verified_by_actual_admission"] == len(sources) and check["controller_generated_AST_and_whole_inverse"] and check["framework_imports"] == check["GPU_calls"] == 0, "Actual root source/admission check")
    require(ap["root_source_admission"]["sha256"] == p["inputs"]["root_review"]["sha256"] and ap["root_source_admission"]["one_gate_prerequisite"] == p["inputs"]["one_gate"] and review["one_gate_prerequisite"] == p["inputs"]["one_gate"], "Pinned prerequisite/admission identity")
    require(review["onegate_scalar_gates_verified"] and review["independent_init_review_embedded"]["source_review_passed"] and review["entry"]["sha256"] == ENTRY_SHA and review["controller"] == ap["controller_binding"]["controller"], "Scoped source admission")
    require(gate["status"] == "ONE_GATE_RAW_OWNER_AUTOGRAD_REGRESSION_AND_META_INVERSE_PASS_ABSOLUTE_ACCURACY_HELD" and gate["actual410_deregistered_220_LoRA_preserved_meta_only"] and gate["actual_meta_inverse_and_raw_release"] and gate["final_allocator_allocated_bytes"] == gate["initial_allocator_allocated_bytes"], "Existing one-gate prerequisite")
    require(sources[p["raw_helper"]] == "b51745793eb054cf62fae24e99d6242587679acc478d2fd57d1e87cc5f5ff109" and sources[p["owner"]] == "4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98", "Original frozen helper/owner")
    records = d["memory0"]["records"]
    require(len(records) == 6 and [x["rank"] for x in records] == list(range(6)), "Six allgather ranks")
    norms = {"text_model.norm.weight"} | {f"text_model.layers.{r}.{name}.weight" for r in range(60) for name in ("self_attn.q_norm", "self_attn.k_norm", "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")}
    lease_root = pathlib.Path(p["repository"]) / "grpo_workstation_lab/orchestration"
    lease_paths = {str(lease_root / "lease.lock"): "READ", **{str(lease_root / "gpu-leases" / (u + ".lock")): "WRITE" for u in uuids}}
    for rank in range(6):
        mem, route, packed, startup = (d[k + str(rank)] for k in ("memory", "route", "packed", "startup"))
        m, s, w = records[rank], route["stats"], startup["queue_ancestor_lease_witness"]
        require(mem["rank"] == rank and mem["records"] == records and mem["status"] == "INIT_AND_RAW_RESIDENCY_ONLY_PASS_TRAINING_PEAK_UNKNOWN", "Consistent actual allgather")
        require(m["mode"] == route["mode"] == packed["mode"] == startup["mode"] == "candidate" and m["phase"] == route["phase"] == "init_only" and m["actual_training_updates"] == route["actual_training_updates"] == 0, "Per-rank INIT-only mode")
        require(m["UUID"] == packed["actual_UUID"] == uuids[rank][4:] and route["rank"] == packed["rank"] == startup["rank"] == rank and route["completed"] and packed["completed"], "Actual rank/UUID completion")
        require(m["allocator_cap_bytes"] == packed["allocator_cap_bytes"] == (caps[str(rank)] - 1024) * MIB and 0 < m["allocator_allocated_bytes"] <= m["allocator_peak_bytes"] <= packed["peak_allocated_bytes"] <= m["allocator_cap_bytes"], "Initialization allocator fit")
        require(m["registered_parameter_objects_remaining"] == 582 and m["trainable_parameter_objects"] == s["trainable_parameter_objects"] == 220 and m["native_registered_weights"] == s["FSDP_native_weights"] == 0 and m["logical_native_frozen_elements"] == s["logical_native_frozen_elements"] == 29286727680 and m["head_alias"] and s["head_alias"], "Unchanged model/220LoRA/head contract")
        require(m["raw_owner_bytes"] == s["raw_cap_bytes"] == s["raw_peak_bytes"] == s["final_raw_bytes_before_close"] == RAW_BYTES and s["native_removed"] == s["raw_misses"] == 410 and s["full_raw_preload_completed"], "All410 full raw residency")
        require(s["owned_raw_released"] and s["methods_restored"] and packed["original_native_methods_restored"] and s["init_state_names_preserved"] and s["remaining_sentinel_calls"] == 1 and s["raw_identity_guard_calls"] == 4 and s["original_seed"] == 7 and len(s["norm_parameter_names"]) == len(norms) and set(s["norm_parameter_names"]) == norms and s["remaining_sentinels"] == ["text_model.layers.59.input_layernorm.weight"], "Source-bound checkpoint/storage/version/remaining norm guards and cleanup")
        require(packed["plan_sha256"] == startup["plan_sha256"] == AP_SHA and packed["entry_sha256"] == startup["entry_sha256"] == ENTRY_SHA and packed["executed_SFT_source_sha256"] == EXECUTED_SHA and packed["source_sha256"] == sources and startup["framework_imports"] == startup["GPU_calls"] == 0, "Actual executed source joins")
        require(packed["queue_ancestor_lease_witness"] == w and w["source_closure_exact"] and w["outer_job_sha256"] == MF_SHA and w["outer_launch_sha256"] == p["inputs"]["launch"]["sha256"] and w["inner_launch_sha256"] == p["inputs"]["child_launch"]["sha256"] and w["boot_id"] == launch["boot_id"], "Actual historical lease source join")
        ancestry = w["ancestry"]
        require(w["rank_PID"] == startup["rank_PID"] == ancestry[0]["pid"] and w["launch_PID"] == inner["pid"] == ancestry[1]["pid"] and ancestry[2]["pid"] == launch["pid"] and w["launch_start_ticks"] == ancestry[1]["start_ticks"] and w["launch_argv"] == [p["python"], *child_command] and all(x["ppid"] == y["pid"] for x, y in zip(ancestry, ancestry[1:])) and all(x["start_ticks"] > 0 for x in ancestry), "Actual direct queue ancestor chain")
        desc = w["lease_descriptors"]
        require(set(desc) == set(lease_paths) and len({x["fd"] for x in desc.values()}) == 7 and w["conflict_probes_blocked"] == 7 and not w["duplicate_lease_acquisition"], "Canonical seven inherited leases")
        require(all(v["mode"] == lease_paths[k] and v["fd"] >= 3 and v["inode"] > 0 and "FLOCK" in v["lock"] and "ADVISORY" in v["lock"] and v["mode"] in v["lock"].split() and str(v["inode"]) in v["lock"] for k, v in desc.items()), "Recorded OFD lock modes/inodes")
        cache = packed["original_native_final_cache"]
        require(all(cache[k] == 0 for k in ("CPU_prepared_bytes", "GPU_current_layer_bytes", "CPU_input_layout_bytes", "CPU_projection_entries", "GPU_projection_entries", "native_forward_calls", "native_repack_calls")) and not cache["CPU_prepared_mirror_enabled"] and not cache["CPU_input_layout_cache_enabled"] and not packed["fresh_initial_and_final_NLL"] and not packed["automatic_promotion"], "No training forwards/cache leak/promotion")
        require(m["activation_optimizer_training_peak_fit"] == "unknown" and m["no_training_numerical_quality_or_performance_qualification"] and not s["full_model_runtime_qualified"], "Training qualification unknown")
    require(all(result[k] is False for k in ("numerical_qualified", "performance_qualified", "training_quality_qualified", "performance_promotion", "physics_ceiling")) and result["training_peak_fit"] == "unknown", "No broader qualification")
    return {"status": "CLOSED_INIT_RAW_RESIDENCY_SOURCE_AND_LEASE_JOIN_PASS_TRAINING_UNKNOWN", "initialization_qualified": True, "actual_training_updates": 0, "closed_utc": closed["finished_utc"], "initialization_memory_records": records, "diagnostic_job_wall_seconds": closed["wall_seconds"], "diagnostic_child_wall_seconds": child["whole_child_wall_seconds"], "complete_child_board_energy": child["complete_child_board_energy"], "peak_host_tree_RSS_bytes": result["peak_tree_RSS_bytes"], "peak_board_increment_MiB": result["peak_board_increment_MiB"], "lease_scope": "Recorded closed-job ancestor and inherited OFD evidence; no assertion about current availability", "source_scope": "Small metadata digests and declared/executed source joins; raw tensor/checkpoint bytes not independently inspected", "cleanup_scope": "Owned raw storage and original hooks released; full model discarded, no materialized registration inverse claimed"}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true"); parser.add_argument("--plan"); parser.add_argument("--output"); args = parser.parse_args()
    if not args.run:
        print(json.dumps({"status": "DEFAULT_OFF", "GPU_calls": 0})); return
    started = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("90-second reader deadline"))); signal.alarm(90)
    resource.setrlimit(resource.RLIMIT_AS, (512 * MIB, 512 * MIB)); resource.setrlimit(resource.RLIMIT_FSIZE, (4 * MIB, 4 * MIB))
    require(len(os.sched_getaffinity(0)) == 1 and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "Single CPU/math1 admission")
    root = json.loads(pathlib.Path(args.plan).read_text()); require(root.get("root_admitted") is True, "Root CPU admission required")
    p = load(root["preparation"]); require(p["inputs"]["AP"]["sha256"] == AP_SHA and p["inputs"]["MF"]["sha256"] == MF_SHA and p["default_off"] and not p["dispatch_allowed"], "Frozen exact preparation")
    require(root["reader_sha256"] == hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), "Reader source pin")
    try:
        receipt = load(p["inputs"]["receipt"])
        require(receipt["exit_code"] == 0 and not receipt["timed_out"], "Closed INIT failure: " + str(receipt))
        data = {k: load(v) for k, v in p["inputs"].items()}; out = qualify(p, data)
    except (ValueError, KeyError, FileNotFoundError, TimeoutError) as error:
        out = {"status": "UNQUALIFIED_CLOSED_INIT_FAILURE_OR_MISSING_EVIDENCE", "initialization_qualified": False, "cause": str(error)}
    out.update({"schema": "closed_raw_resident_init_readout_v1", "refresh_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "CPU_readout_seconds": time.monotonic() - started, "preparation": root["preparation"], "evidence": p["inputs"], "actual_GPU_calls_by_reader": 0, "numerical_qualified": False, "pilot_training_quality_qualified": False, "broader_quality_qualified": False, "performance_qualified": False, "complete_training_peak_fit": "unknown", "useful_MFU": None, "bandwidth_utilization": None, "time_to_equivalent_quality": None, "sustainable_hardware_limit": "unknown", "promotion": False, "independent_tensor_recomputation": "not performed"})
    target = pathlib.Path(args.output); require(not target.exists(), "Refuse to overwrite result")
    target.write_text(json.dumps(out, indent=2) + "\n"); signal.alarm(0)

if __name__ == "__main__":
    main()
