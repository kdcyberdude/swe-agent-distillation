"""Default-off closed original6 readout. Raw-candidate pilot is never inherited."""
import argparse, ast, datetime, hashlib, importlib.util, json, math, os, pathlib, resource, signal, sys, time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-raw-resident-original6-training-readout-resume-20261009-"
GPU_PREFIX = "sft31-current-raw-resident-original6-training-resume-20261009-"
JOB = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_raw_resident_original6_training_pair_resume_20261009_v1"
AP = HERE / (GPU_PREFIX + "admitted-plan-v1.json")
MF = HERE / (GPU_PREFIX + "manifest-admitted-v1.json")
AP_SHA = "f4a0133cc3f0b0f8589f2f6e074ab0b05741415f1b17ff1e9da337f77e7f70b6"
MF_SHA = "126b2c010b3439bcc7235a1fa5ae7a0b903e9b018465f78e6ff6812e737c0b0e"
ENTRY_SHA = "edb19169688ee8dcfc907a84d9d81ab98bcf8da8be5322f712ec2ef7df197529"
NATIVE_SHA = "0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8"
RAW_BYTES = 16473784320
ARMS = ("candidate", "control")
IDENTITY = ("workload", "measurement_scope", "model", "model_config_sha256", "world_size", "uuids", "lora_rank", "lora_alpha", "precision", "attention", "activation_storage", "checkpoint_cache", "native_prepared_cache", "native_host_input_cache", "softmax", "assignment", "example_order", "inputs_sha256", "input_helper_sha256", "checkpoint_header_sha256", "checkpoint_bytes", "torch", "transformers")

def require(value, reason):
    if not value: raise ValueError(reason)

def sha(path):
    value = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): value.update(chunk)
    return value.hexdigest()

def read(path):
    path = pathlib.Path(path)
    require(path.stat().st_size <= 4 * 2**20 and path.suffix == ".json", "Small JSON metadata only")
    return json.loads(path.read_text())

def adapt(function, seams, bindings):
    original = changed = function
    for before, after in seams:
        require(changed.count(before) == 1, "Unique retained contract seam")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams): inverse = inverse.replace(after, before, 1)
    require(inverse == original, "Whole retained contract inverse")
    namespace = dict(bindings); exec(compile(changed, __file__ + ":retained-contract", "exec"), namespace)
    return namespace[next(x.name for x in ast.parse(changed).body if isinstance(x, ast.FunctionDef))]

def contracts(prep):
    """Only called after C0 closure and explicit root export-verification admission."""
    provider = HERE / "analyze_sft_quality_pair_v2.py"
    spec = importlib.util.spec_from_file_location("raw_original6_retained_export_contracts", provider)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    source = provider.read_text(); functions = {n.name: ast.get_source_segment(source, n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    protocol = adapt(functions["derive_protocol"], prep["protocol_seams"], vars(module))
    export = adapt(functions["verify_export"], [("item[\"path\"]/\"worker\"", "item[\"worker_path\"]")], vars(module))
    source = pathlib.Path(prep["grouped_contract_provider"]).read_text()
    function = next(ast.get_source_segment(source, n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "validate_grouped")
    grouped = adapt(function, prep["grouped_seams"], {"require": require, "NATIVE_SHA": NATIVE_SHA})
    require(not any(x in sys.modules for x in ("torch", "transformers", "vllm")), "Framework-free retained analyzers")
    return module, protocol, export, grouped

def validate_witness(w, boot, inner, outer, plan, pin):
    lease = ROOT / "grpo_workstation_lab/orchestration"
    wanted = {str(lease / "lease.lock"): "READ", **{str(lease / "gpu-leases" / (u + ".lock")): "WRITE" for u in plan["GPU_UUIDs"]}}
    require(w["schema"] == "e2b_queue_ancestor_lease_witness_v1" and w["source_closure_exact"] and w["launch_PID"] == inner["pid"] and w["rank_PID"] == boot["pid"] and w["boot_id"] == inner["boot_id"] == outer["boot_id"] and w["conflict_probes_blocked"] == 7 and not w["duplicate_lease_acquisition"], "Actual ancestor lease identity")
    chain = w["ancestry"]
    require(chain[0]["pid"] == boot["pid"] and chain[0]["ppid"] == inner["pid"] and chain[0]["start_ticks"] == boot["proc_start_ticks"] and chain[0]["pgrp"] == chain[0]["session"] == boot["pgid"] == boot["pid"] and any(x["pid"] == inner["pid"] and x["ppid"] == outer["pid"] and x["start_ticks"] == w["launch_start_ticks"] for x in chain), "Retained direct torchrun ancestry")
    require(w["outer_launch_sha256"] == pin[ str(JOB / "launch.json") ] and w["outer_job_sha256"] == MF_SHA and w["inner_launch_sha256"] == pin[ str(pathlib.Path(inner["command"][-1]) / "launch.json") ] and w["launch_argv"] == [str(ROOT / "benchmarks/.venv/bin/python"), *inner["command"]], "Historical actual lease/source/argv joins")
    require(set(w["lease_descriptors"]) == set(wanted) and len({x["fd"] for x in w["lease_descriptors"].values()}) == 7 and all(v["mode"] == wanted[k] and "FLOCK" in v["lock"] and "ADVISORY" in v["lock"] and v["mode"] in v["lock"].split() for k, v in w["lease_descriptors"].items()), "Seven existing OFD leases; no current-availability assertion")

def first_recorded_gradient_difference(results, states):
    values, initial = [], []
    for rank in range(6):
        a, b = (results[arm]["per_rank"][rank] for arm in ("control", "candidate"))
        require(a["parameter_names"] == b["parameter_names"] and len(a["parameter_names"]) == 220, "Same actual220 LoRA logical names")
        c, d = states["control"][rank], states["candidate"][rank]
        require(c["parameter_names"] == d["parameter_names"] == a["parameter_names"], "Actual logical export/name order")
        geometry = all(c["tensors"][f"parameter_{i}"].get(k) == d["tensors"][f"parameter_{i}"].get(k) for i in range(220) for k in ("parameter_name", "local_shape", "global_shape", "dtype", "distributed", "mesh_ranks", "mesh_coordinate", "placements"))
        equal = a["initial_adapter_sha256"] == b["initial_adapter_sha256"]
        initial.append({"rank": rank, "shard_geometry_and_name_order_equal": geometry, "prewarmup_local_digest_equal": equal, "logical_initial_adapter_equality": bool(equal) if geometry else "unknown"})
        require(len(a["rows"]) == len(b["rows"]) == 7, "Original warmup plus six updates")
        for c, d in zip(a["rows"], b["rows"]):
            require(c["repetition"] == d["repetition"] and all(math.isfinite(x[k]) for x in (c, d) for k in ("global_loss_contribution", "adapter_grad_norm")), "Finite matched trajectory")
            if c["gradient_sha256"] != d["gradient_sha256"]:
                values.append({"rank": rank, "repetition": c["repetition"], "warmup": c["warmup"], "control_gradient_sha256": c["gradient_sha256"], "candidate_gradient_sha256": d["gradient_sha256"]}); break
    return {"initial_adapters": initial, "matching_actual_initial_adapter_bytes_proved": all(x["shard_geometry_and_name_order_equal"] and x["prewarmup_local_digest_equal"] for x in initial), "first_recorded_post_reduction_digest_differences_by_rank": values, "floating_hashes_are_numerical_failure": False, "first_unreduced_local_divergence": "unknown", "scope": "Initial digests compare bytes only after matching geometry; changed shard geometry leaves logical initial equality unknown. Gradient hashes are post-FSDP reduction and cannot attribute independent local failures. Norm/loss similarity does not qualify gradients."}

def analyze(root, prep, metadata):
    pins = root["actual_metadata"]
    get = lambda path: metadata[str(path)]
    closed, outer, job, mf, plan = (get(x) for x in (JOB / "receipt.json", JOB / "launch.json", JOB / "job.json", MF, AP))
    if closed.get("exit_code") != 0 or closed.get("timed_out") or closed.get("resource_violation") or closed.get("reason") != "completed":
        children = {arm: metadata.get(str(JOB / "worker" / arm / "receipt.json")) for arm in ARMS}
        return {"status": "UNQUALIFIED_CLOSED_ORIGINAL6_FAILURE", "cause": closed, "available_child_receipts": children, "complete_cycle_result": False, "failure_scope": "Runtime/resource/source failure; numerical cause unknown unless separately evidenced", "profile_gate": {"ready_for_diagnostic_profile": False, "reason": "Complete bounded training contract did not close"}}
    summary = get(JOB / "worker/result.json")
    require(job == mf and outer["job_sha256"] == MF_SHA and pins[str(AP)] == AP_SHA and pins[str(MF)] == pins[str(JOB / "job.json")] == MF_SHA, "Actual AP/MF/job pins")
    require(job["label"] == closed["label"] == plan["job_label"] == JOB.name and job["gpus"] == closed["gpus"] == outer["gpus"] == list(range(6)) and outer["uuids"] == plan["GPU_UUIDs"], "Original physical allocation")
    require(outer["source_sha256"] == job["source_sha256"] == {**plan["source_sha256"], str(AP): AP_SHA} and plan["phase"] == "training" and plan["worker_arguments_by_arm"]["candidate"] == plan["worker_arguments_by_arm"]["control"] and plan["grouped_forward_reuse"]["both_arms"], "Actual matching objective/source/arguments")
    expected_outer = [str(ROOT / "benchmarks/.venv/bin/python"), str(HERE / (GPU_PREFIX + "controller-v1.py")), "--run", "--plan", str(AP), "--output", str(JOB / "worker")]
    require(outer["command"] == closed["command"] == expected_outer and job["command"] == expected_outer[:-1] + ["{output}"] and 0 < closed["wall_seconds"] <= 1440, "Actual bounded outer command")
    items, loops, receipts, runtimes, states = {}, {}, {}, {}, {arm: [] for arm in ARMS}
    provider, protocol, export, grouped = contracts(prep) if root.get("verify_exports") is True else (None, None, None, None)
    anchor = get(pathlib.Path(plan["current_qualified_control"]["path"]))
    source_inverse = get(HERE / (GPU_PREFIX + "source-inverse-v1.json"))
    require(anchor["performance_qualified"] and source_inverse["entire_candidate_to_control_inverse"] and source_inverse["entire_control_to_original_selected_inverse"], "Existing qualified control/source inverse only")
    for arm in ARMS:
        path = JOB / "worker" / arm
        inner, receipt, result, config = (get(path / x) for x in ("launch.json", "receipt.json", "result.json", "config.json"))
        command = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nproc-per-node=6", "--", str(HERE / (GPU_PREFIX + "entry-v1.py")), "--run", "--plan", str(AP), "--mode", arm, "--output", str(path)]
        require(inner["command"] == receipt["command"] == command and inner["controller_pid"] == outer["pid"] and inner["uuids"] == result["uuids"] == plan["GPU_UUIDs"] and inner["outer_plan_sha256"] == receipt["plan_SHA256"] == AP_SHA and receipt["exit_code"] == 0 and 0 < receipt["whole_child_wall_seconds"] <= 630, "Actual complete child")
        require(receipt["mode"] == config["mode"] == arm and config["outer_job"] == str(JOB) and config["outer_plan_sha256"] == AP_SHA and inner["started_utc"] == receipt["started_utc"] and receipt["checkpoint_conditioning"] == get(path / "checkpoint-conditioning.json"), "Actual child clock/config/cache-conditioning")
        require(result["trajectory"] and result["full_adapter_export"] and result["world_size"] == 6 and result["diagnostic_timing"] is False and result["profiled_repetition"] is None and "heldout_quality" not in result and not (path / "quality.json").exists(), "Unprofiled real updates; no fabricated fresh heldout")
        loops[arm] = result["measured_loop"]; receipts[arm] = receipt; runtimes[arm] = []
        require(all(loops[arm][k] == value for k, value in {"updates": 6, "input_tokens": 58910, "target_tokens": 2365}.items()) and loops[arm]["seconds"] > 0, "Original useful-work denominators")
        actual = [x.replace("{output}", str(path)) for x in plan["worker_arguments_by_arm"][arm]]
        item = {"path": JOB, "archive_root": JOB, "worker_path": path, "job": {**job, "command": actual}, "result": result}
        if provider:
            item["protocol"], item["export_proofs"] = protocol(item), export(item)
        for rank in range(6):
            runtime, startup, boot, ready, group = (get(path / (stem + str(rank) + suffix)) for stem, suffix in (("packed-retention-rank", ".json"), ("lease-startup-rank", ".json"), ("rank", ".boot.json"), ("raw-original6-ready-rank", ".json"), ("raw-original6-grouped-binding-rank", ".json")))
            require(runtime["rank"] == startup["rank"] == boot["rank"] == ready["rank"] == group["rank"] == rank and runtime["mode"] == startup["mode"] == ready["mode"] == group["mode"] == arm and runtime["completed"] and runtime["endpoint_updates"] == startup["endpoint_updates"] == 6 and runtime["plan_sha256"] == startup["plan_sha256"] == AP_SHA and runtime["entry_sha256"] == startup["entry_sha256"] == ENTRY_SHA, "Actual six-rank complete runtime")
            require(runtime["executed_SFT_source_sha256"] == source_inverse[arm + "_generated_sha256"] and runtime["source_sha256"] == plan["source_sha256"] and runtime["original_native_methods_restored"] and runtime["final_flags"] == [False] * 5 and not runtime["fresh_initial_and_final_NLL"] and runtime["Torch_threads"] == 4 and runtime["actual_UUID"].removeprefix("GPU-") == plan["GPU_UUIDs"][rank].removeprefix("GPU-"), "Actual unchanged math/objective source and cleanup")
            cap = (plan["budget"]["GPU_memory_MiB"][str(rank)] - 1024) * 2**20
            require(runtime["allocator_cap_bytes"] == cap and 0 < runtime["peak_allocated_bytes"] <= runtime["peak_reserved_bytes"] <= cap and runtime["peak_RSS_bytes"] <= 208 * 2**30, "Actual training allocation caps")
            require(runtime["queue_ancestor_lease_witness"] == startup["queue_ancestor_lease_witness"] and boot["token"] == config["token"], "Actual rank boot/lease joins")
            validate_witness(runtime["queue_ancestor_lease_witness"], boot, inner, outer, plan, pins)
            require(ready["phase"] == group["phase"] == "training" and ready["grouped_MLP_bindings"] == 60 and ready["warmup_and_measured_training_not_yet_executed"] and ready["raw_owner_bytes"] == (RAW_BYTES if arm == "candidate" else 0) and group["completed"] and group["grouped_forward_reuse_both_arms"] and group["original_percall_BF16_input_VJP"] and group["no_automatic_quality_or_performance_promotion"], "Actual before-warmup ownership/group binding")
            cache = runtime["original_native_final_cache"]
            require(cache["GPU_current_layer_bytes"] == cache["CPU_input_layout_bytes"] == cache["GPU_projection_entries"] == 0 and cache["GPU_peak_layer_bytes"] <= 306561024 and not cache["CPU_prepared_mirror_enabled"], "Original current-layer preparation and cleanup")
            if arm == "candidate":
                route = get(path / f"raw-resident-route-rank{rank}.json"); s = route["stats"]
                require(route["completed"] and route["phase"] == "training" and s["native_removed"] == s["raw_misses"] == 410 and s["FSDP_native_weights"] == 0 and s["trainable_parameter_objects"] == 220 and s["head_alias"] and s["full_raw_preload_completed"] and s["raw_cap_bytes"] == s["raw_peak_bytes"] == s["final_raw_bytes_before_close"] == RAW_BYTES and s["owned_raw_released"] and s["methods_restored"] and s["init_state_names_preserved"] and s["raw_identity_guard_calls"] > 0 and s["remaining_sentinel_calls"] > 0 and not cache["CPU_input_layout_cache_enabled"], "Full raw storage/version/checkpoint/remaining sentinel and release declarations")
            else:
                initializer = get(path / f"row-only-initializer-rank{rank}.json")
                require(initializer["initializer_only"] and initializer["managed_frozen_projections"] == 410 and initializer["seed"] == 7 and initializer["earned_full_state_proof"] == plan["earned_initializer_state_proof"], "Original qualified managed410 initializer")
                route = get(path / f"raw-resident-route-rank{rank}.json"); s = route["stats"]; before = s["cache_before_close"]
                require(route["completed"] and route["mode"] == "control" and route["phase"] == "training" and s["enabled"] and s["scope"] == "all240_immutable_original_CPU_input_layouts" and s["cap_bytes"] == s["maximum_CPU_layout_bytes"] == before["CPU_input_layout_bytes"] == 16535715840 and s["maximum_entries"] == before["CPU_input_layout_entries"] == before["CPU_input_layout_misses"] == 240 and s["immutable_versions_unchanged"] and s["full_native_source_inverse"] and s["methods_restored"] and s["owned_cache_empty_after_close"] and not s["new_repack_arithmetic"] and all(s[k] == 0 for k in ("new_collectives", "new_CUDA_streams", "new_CUDA_synchronizations")) and s["executed_native_layout_fork_sha256"] == "761e5912191c41879db20dbba7bc019f8f6606414789848f06e30d930a07cd9a", "Actual original qualified control240 layouts/version/cleanup")
            if grouped:
                prior = anchor["grouped_receipts"]["candidate"][rank]["stats"]
                grouped(group, arm, rank, plan_sha=AP_SHA, binding_sha=plan["grouped_forward_reuse"]["binding"]["sha256"], model_fork_sha=prior["model_fork_sha256"], native_fork_sha=prior["reuse"]["executed_native_fork_sha256"])
            require(get(path / f"rank{rank}.json")["rows"] == result["per_rank"][rank]["rows"], "Actual rank and aggregated rows")
            state = get(path / f"rank{rank}.training-state.json"); states[arm].append(state)
            require(state["rank"] == rank and state["world_size"] == 6 and len(state["parameter_names"]) == 220 and len(state["tensors"]) == 880, "Actual complete named state metadata")
            if provider:
                header, _ = provider.safetensors_header(path / f"rank{rank}.gradients.safetensors")
                require(len(state["parameter_names"]) == 220 and len(state["tensors"]) == 880 and set(header) == {f"parameter_{i}" for i in range(220)} and all(header[f"parameter_{i}"]["shape"] == state["tensors"][f"parameter_{i}"]["local_shape"] and {"BF16": "torch.bfloat16", "F32": "torch.float32"}[header[f"parameter_{i}"]["dtype"]] == state["tensors"][f"parameter_{i}"]["dtype"] for i in range(220)), "Actual220 reduced update1 gradient and880 Adam/state coverage")
            runtimes[arm].append(runtime)
        item["result"] = result; items[arm] = item
    results = {arm: items[arm]["result"] for arm in ARMS}
    require(all(results["control"][k] == results["candidate"][k] for k in IDENTITY), "Comparable workload/hardware/objective/precision")
    diagnostics = first_recorded_gradient_difference(results, states)
    if provider: require(items["control"]["protocol"] == items["candidate"]["protocol"], "Exact independently derived masks/batches/Adam contract")
    require(summary["arm_receipts"] == [receipts[a] for a in ARMS] and datetime.datetime.fromisoformat(receipts["candidate"]["finished_utc"]) <= datetime.datetime.fromisoformat(receipts["control"]["started_utc"]), "Actual ordered nonoverlapping complete pair")
    require(summary["same_six_update_schedule"] and summary["both_row_only_initializer"] and summary["CPU_layout_reuse_control_only"] and summary["grouped_forward_reuse_both_arms"] and summary["raw_resident_candidate_only"] and summary["peak_tree_RSS_bytes"] <= 208 * 2**30 and summary["controller_seconds"] <= 1380 and all(summary["peak_board_increment_MiB"][str(i)] <= plan["budget"]["GPU_memory_MiB"][str(i)] for i in range(6)), "Actual source/ownership/controller resource envelope")
    return {"status": "CLOSED_MATCHED_RAW_ORIGINAL6_PROVISIONAL_TRAINING_SCREEN_QUALITY_HELD", "complete_cycle_result": True, "performance": loops, "whole_child_wall_seconds": {a: receipts[a]["whole_child_wall_seconds"] for a in ARMS}, "complete_child_board_energy": {a: receipts[a]["complete_child_board_energy"] for a in ARMS}, "checkpoint_conditioning": {a: receipts[a]["checkpoint_conditioning"] for a in ARMS}, "provisional_comparable_gain_pct": 100 * (loops["candidate"]["input_tokens_per_second"] / loops["control"]["input_tokens_per_second"] - 1), "baseline_scope": "Fresh matched grouped+CPU-layout control only; historical current best remains an independent anchor", "original_protocol": items["control"].get("protocol"), "full_export_proofs": {a: items[a].get("export_proofs") for a in ARMS}, "finite_state_scope": "Pinned exporter finite checks; retained geometry/Adamstep/file hashes verified only when root admits verify_exports; no independent array recomputation", "gradient_diagnostics": diagnostics, "profile_gate": {"ready_for_diagnostic_profile": bool(provider) and diagnostics["matching_actual_initial_adapter_bytes_proved"], "scope": "Complete6/initial220/batches/Adam/export/source/lease/memory and finite runtime screen only; root must admit. Preserved local one-gate numerical evidence does not qualify full training.", "actual_training_updates": 6, "fresh_pilot_qualified": False}, "qualification_holds": ["Raw candidate inherits no old pilot", "Affected local unreduced gradients/full projection numerical coverage unresolved", "Fresh pilot terminal common-native evaluation if needed; broader quality/time to equivalent quality unknown", "Single candidate-first pair; host-isolation assessment required before timing qualification", "Useful MFU is original-model work over nominal denseBF16 reference; instruction utilization, bandwidth and physical ceiling unknown"]}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true"); parser.add_argument("--plan"); parser.add_argument("--output"); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    start = time.monotonic(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("90-second closed reader bound"))); signal.alarm(90)
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20)); resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 2**20, 4 * 2**20))
    require(sorted(os.sched_getaffinity(0)) == [46] and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")) and not os.environ.get("CUDA_VISIBLE_DEVICES"), "CPU46/math1, GPU unavailable")
    root = read(args.plan); require(root.get("root_admitted") is True and sha(root["preparation"]["path"]) == root["preparation"]["sha256"], "Exact root CPU preparation admission")
    prep = read(root["preparation"]["path"]); require(prep["default_off"] and not prep["dispatch_allowed"] and prep["reader"]["sha256"] == sha(__file__) and root["reader_sha256"] == sha(__file__), "Frozen default-off reader source")
    metadata = {}
    try:
        receipt_path = str(JOB / "receipt.json"); require(receipt_path in root["actual_metadata"] and sha(receipt_path) == root["actual_metadata"][receipt_path], "Actual closed outer receipt pin")
        receipt = read(receipt_path); metadata[receipt_path] = receipt
        failed = receipt.get("exit_code") != 0 or receipt.get("timed_out") or receipt.get("resource_violation") or receipt.get("reason") != "completed"
        if failed:
            result = {"status": "UNQUALIFIED_CLOSED_ORIGINAL6_FAILURE", "cause": receipt, "complete_cycle_result": False, "failure_scope": "Runtime/resource/source failure; no numerical/performance attribution", "profile_gate": {"ready_for_diagnostic_profile": False}}
        else:
            for path, digest in prep["source_sha256"].items(): require(sha(path) == digest, "Retained reader source drift: " + path)
            for path, digest in root["actual_metadata"].items():
                require(sha(path) == digest, "Closed metadata pin drift: " + path); metadata[path] = read(path)
            result = analyze(root, prep, metadata)
    except (ValueError, KeyError, FileNotFoundError, TimeoutError) as error:
        result = {"status": "UNQUALIFIED_ORIGINAL6_MISSING_OR_INCOMPATIBLE_EVIDENCE", "cause": str(error), "complete_cycle_result": False, "profile_gate": {"ready_for_diagnostic_profile": False}}
    result.update({"schema": "raw_resident_original6_closed_readout_v1", "refresh_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "CPU_seconds": time.monotonic() - start, "framework_imports": 0, "GPU_calls": 0, "performance_qualified": False, "numerical_qualified": False, "fresh_pilot_training_quality_qualified": False, "broader_quality_qualified": False, "automatic_promotion": False, "useful_work_reference": prep["useful_work_reference"], "bandwidth_utilization": None, "time_to_equivalent_quality": None, "hardware_limit": "unknown", "operation": {"job": str(JOB), "admitted_plan": str(AP), "manifest": str(MF)}, "evidence_SHA256": root["actual_metadata"], "preparation": root["preparation"]})
    require(not any(x in sys.modules for x in ("torch", "transformers", "vllm")), "No framework import")
    output = pathlib.Path(args.output); require(not output.exists(), "Append-only closed result"); output.write_text(json.dumps(result, indent=2) + "\n"); signal.alarm(0)

if __name__ == "__main__": main()
