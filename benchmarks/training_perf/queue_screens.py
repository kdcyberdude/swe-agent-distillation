"""Offline charts of completed unprofiled queue SFT screens; stdlib only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "benchmarks/results/training_perf"


def read(path):
    return json.loads(path.read_text())


def evidence(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def execution_identity(directory, result, job, worker):
    if Path(worker).name in ("sft31_gpu_input_layout_sft_entry_v1.py", "sft31_gpu_input_layout_quality_entry_v1.py"):
        pins = job["source_sha256"]
        sft = str(ROOT / "benchmarks/training_perf/sft.py")
        native = str(ROOT / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py")
        layout = str(ROOT / "benchmarks/training_perf/research/sft31_gpu_input_layout_v1.py")
        shared = str(ROOT / "benchmarks/training_perf/research/sft31_gpu_input_layout_sft_entry_v1.py")
        quality_wrapper = Path(worker).name == "sft31_gpu_input_layout_quality_entry_v1.py"
        mode = job["layout_mode"]
        valid = result["world_size"] == 6 and result["source_sha256"] == pins.get(sft)
        sources = []
        for rank in range(6):
            entry_path = directory / f"worker/gpu-layout-entry-rank{rank}.json"
            done_path = directory / f"worker/gpu-layout-completed-rank{rank}.json"
            entry, done = read(entry_path), read(done_path)
            cleared = done["after_full_clear"]
            rows = cleared["input_layout_stage_observation"]["rowmajor_cache"]
            valid &= (mode in ("cpu", "gpu") and entry["rank"] == done["rank"] == rank
                      and entry["mode"] == done["mode"] == mode
                      and entry["entry_sha256"] == done["entry_sha256"] == pins.get(shared)
                      and entry["executed_native_path"] == native
                      and entry["selected_before_native_use"] and entry["factory_selector_alias_exact"]
                      and entry["norm_GPU_clear_alias_exact"] and done["NCCL_destroyed"]
                      and done["all60_layers_staged"] and done["full_clear_complete"]
                      and all(cleared[k] == 0 for k in ("GPU_projection_entries", "CPU_projection_entries", "CPU_input_layout_bytes"))
                      and (rows is None if mode == "cpu" else rows["host_rowmajor_bytes"] == 0)
                      and all(pins.get(p) == h for p, h in entry["source_sha256"].items()))
            sources.extend((evidence(entry_path), evidence(done_path)))
            if quality_wrapper:
                wrapper_path = directory / f"worker/gpu-layout-quality-wrapper-rank{rank}.json"
                wrapper = read(wrapper_path)
                plan_path = ROOT / "benchmarks/training_perf/research/sft31-gpu-input-layout-quality-v1-plan.json"
                plan = read(plan_path)
                valid &= (wrapper["rank"] == rank and mode == "gpu"
                          and wrapper["outer_entry_sha256"] == pins.get(worker)
                          and wrapper["shared_entry_sha256"] == pins.get(shared)
                          and wrapper["plan_sha256"] == entry["plan_sha256"] == pins.get(str(plan_path))
                          and wrapper["shared_lifecycle_and_native_math_unchanged"]
                          and wrapper["actual_original_SFT_argv"] == [str(directory / "worker") if x == "{output}" else x for x in plan["sft_argv"]]
                          and wrapper["quality_reference"] == job["reused_control"])
                sources.append(evidence(wrapper_path))
        identity = {"SFT": result["source_sha256"], "entry": pins.get(shared),
                    "native": pins.get(native), "GPU_input_layout": pins.get(layout) if mode == "gpu" else None}
        if quality_wrapper:
            identity["quality_outer_entry"] = pins.get(worker)
        return valid, identity, sources
    storage = result.get("native_layer_backward_storage")
    if storage:
        pins = job["source_sha256"]
        sft = str(ROOT / "benchmarks/training_perf/sft.py")
        draft = str(ROOT / "benchmarks/training_perf/research/sft31-layer-backward-native-v1.draft.py")
        valid = (Path(worker).name == "sft31-packed-layer-owner-full-v1-entry.py"
                 and result["world_size"] == 6 and result["source_sha256"] == pins.get(sft)
                 and storage["entry_sha256"] == pins.get(worker)
                 and storage["mode"] == "original_axis_packed_layer_owner"
                 and storage["original_dense_shards_retained"] is True
                 and storage["measured_fullW_D2H_hashes"] == 0)
        sources, references = [], None
        for rank in range(6):
            path = directory / f"worker/packed-full-owner-rank{rank}.json"
            done = read(path)
            ledger = done["transport"]
            hashes = done["CPU_reference_weight_sha256"]
            references = hashes if references is None else references
            valid &= (done["rank"] == rank and done["status"] == "FULL60_SHORT_SCREEN_EXECUTED"
                      and done["entry_sha256"] == storage["entry_sha256"]
                      and len(hashes) == 410 and hashes == references
                      and ledger["warmup_D2H_full_weight_hashes"] == 410
                      and ledger["measured_D2H_full_weight_hashes"] == 0 and ledger["released"]
                      and ledger["live_resident_python_aliases_after_close"] == 0
                      and all(pins.get(p) == h for p, h in done["source_sha256"].items()))
            sources.append(evidence(path))
        return valid, {"SFT": result["source_sha256"], "entry": storage["entry_sha256"],
                       "native_draft": pins.get(draft)}, sources
    reuse = result.get("gate_up_output_reuse")
    if not reuse:
        return result["source_sha256"] == job["source_sha256"].get(worker), result["source_sha256"], []
    # This wrapper records the unchanged SFT source separately from its executed
    # draft. Both arms belong to their own cohort, preserving that distinction.
    pins = job["source_sha256"]
    sft = str(ROOT / "benchmarks/training_perf/sft.py")
    draft = str(ROOT / "benchmarks/training_perf/research/sft31-gate-up-output-reuse-v1.draft.py")
    valid = (Path(worker).name == "sft31_gate_up_sft_entry_v2.py" and result["world_size"] == 6
             and result["source_sha256"] == pins.get(sft)
             and reuse["entry_sha256"] == pins.get(worker)
             and reuse["native_draft_sha256"] == pins.get(draft)
             and reuse["mode"] in ("none", "gate_up") and reuse["norm_clear_alias_exact"] is True)
    sources = []
    for rank in range(result["world_size"]):
        entry_path = directory / f"worker/gate-up-entry-rank{rank}.json"
        done_path = directory / f"worker/gate-up-completed-rank{rank}.json"
        entry, done = read(entry_path), read(done_path)
        valid &= (entry["rank"] == done["rank"] == rank and entry["mode"] == done["mode"] == reuse["mode"]
                  and entry["entry_sha256"] == done["entry_sha256"] == reuse["entry_sha256"]
                  and entry["SFT_sha256"] == result["source_sha256"]
                  and entry["executed_native_sha256"] == reuse["native_draft_sha256"]
                  and entry["norm_clear_alias_exact"] and entry["factory_selector_alias_exact"]
                  and entry["selected_before_native_use"] and done["NCCL_destroyed"]
                  and done["final_cache"]["GPU_gate_up_output_bytes"] == 0
                  and all(pins.get(path) == digest for path, digest in entry["source_sha256"].items()))
        sources.extend((evidence(entry_path), evidence(done_path)))
    return valid, {"SFT": result["source_sha256"], "entry": reuse["entry_sha256"],
                   "native_draft": reuse["native_draft_sha256"]}, sources


def collect(queue, references):
    records, excluded, diagnostics, paired_sources = [], [], {}, {}
    reports = set((queue / "jobs").glob("*/*analysis*.json")) | set((queue / "jobs").glob("*/*readout*.json"))
    gate_pair = Path(__file__).with_name("research") / "sft31-gate-up-short-sft-pair-v1-readout.json"
    if gate_pair.exists():
        reports.add(gate_pair)
    packed_pair = Path(__file__).with_name("research") / "sft31-packed-layer-owner-full-v1-actual-readout.json"
    if packed_pair.exists():
        reports.add(packed_pair)
    layout_pair = Path(__file__).with_name("research") / "sft31-gpu-input-layout-sft-pair-v1-independent-readout.json"
    if layout_pair.exists():
        reports.add(layout_pair)
    layout_quality = Path(__file__).with_name("research") / "sft31-gpu-input-layout-quality-v1-independent-readout.json"
    if layout_quality.exists():
        reports.add(layout_quality)
    for path in sorted(reports):
        report = read(path)
        if path == layout_quality and report.get("schema") == "sft31_gpu_input_layout_quality_readout_v1":
            for source, digest in report["evidence_sha256"].items():
                if evidence(Path(source))["sha256"] != digest:
                    raise ValueError("GPU input-layout quality evidence changed")
            control = read(Path(report["native"]) / "worker/result.json")
            label = Path(report["candidate"]).name
            # Admit this reviewed wrapper to the original six-update fixture
            # cohort while retaining its actual executed sources separately.
            paired_sources[label] = control["source_sha256"]
            diagnostics[label] = {"status": report["status"],
                "scope": report["performance_comparison_scope"],
                "qualification_state": "provisional", "automatic_promotion": False,
                "quality_delta_nats": report["final_delta_nats_per_token"],
                "quality_margin_nats": report["quality_margin_nats_per_token"],
                "quality_repo_upper95_nats": report["repo_bootstrap"]["upper95_nats_per_token"],
                "evidence": evidence(path)}
            continue
        if path == layout_pair and report.get("status") == "completed_matched_prefix_pair":
            for source, digest in report["evidence_sha256"].items():
                if evidence(Path(source))["sha256"] != digest:
                    raise ValueError("GPU input-layout pair evidence changed")
            control_job = Path(report["control_job"])
            pins = read(control_job / "job.json")["source_sha256"]
            bundle = {"SFT": pins[str(ROOT / "benchmarks/training_perf/sft.py")],
                      "entry": pins[str(ROOT / "benchmarks/training_perf/research/sft31_gpu_input_layout_sft_entry_v1.py")],
                      "native": pins[str(ROOT / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py")],
                      "paired_GPU_layout": pins[str(ROOT / "benchmarks/training_perf/research/sft31_gpu_input_layout_v1.py")]}
            for key in ("control_job", "candidate_job"):
                label = Path(report[key]).name
                paired_sources[label] = bundle
                diagnostics[label] = {"status": "byte-exact component layouts; full-model named-gradient/state diagnostics retained",
                    "scope": report["scope"], "evidence": evidence(path)}
            continue
        if path == packed_pair and report.get("status") == "FULL60_STORAGE_LIFETIME_SHORT_SCREEN_EXECUTED":
            for source, digest in report["evidence_sha256"].items():
                if evidence(Path(source))["sha256"] != digest:
                    raise ValueError("Packed owner pair evidence changed")
            control = read(Path(report["control_job"]) / "worker/result.json")
            for role in ("control_job", "candidate_job"):
                label = Path(report[role]).name
                paired_sources[label] = {"SFT": control["source_sha256"],
                                         "reviewed_storage_pair": evidence(path)["sha256"]}
                diagnostics[label] = {"status": "loss exact; named gradient differences retained; candidate slower with less energy",
                    "scope": "One provisional storage pair. Warmup represented weights and lifetimes pass; gradient accuracy and training quality unqualified. Original dense shards retained.",
                    "evidence": evidence(path)}
            continue
        if path == gate_pair and report.get("status") == "completed_short_pair":
            for source, digest in report["evidence_sha256"].items():
                if evidence(Path(source))["sha256"] != digest:
                    raise ValueError("Gate/up pair evidence changed")
            labels = {Path(source).parent.parent.name for source in report["evidence_sha256"]
                      if source.endswith("/worker/result.json")}
            for label in labels:
                diagnostics[label] = {"status": "paired loss exact; named gradient differences retained",
                    "scope": "One provisional ownership-cache pair. Isolated operation output/input VJP exact; full-gradient accuracy and training quality remain unqualified",
                    "evidence": evidence(path)}
            continue
        if report.get("kind", "").startswith("sft_quality_pair_analysis_v") and report.get("status") == "PILOT_NLL_NONINFERIORITY_SUPPORTED":
            for role in ("native", "candidate"):
                label = Path(report[role]).name
                diagnostics[label] = {"status": "six-update held-out NLL pilot supports the declared tolerance",
                    "scope": "Pilot teacher-forced quality evidence; full attention accuracy, converged quality and exact time-to-target remain separate",
                    "evidence": evidence(path)}
            continue
        if report.get("schema") == "sft31_host_input_cache_readout_v1":
            label = Path(report["candidate"]).parent.name
            diagnostics[label] = {"status": "exact host input layouts; gradient differences retained",
                "scope": "Historical performance screen; numerical hashes are diagnostics and training quality is unmeasured",
                "evidence": evidence(path)}
            continue
        if report.get("schema") == "sft31_matched_cache_readout_v1":
            for role in ("control", "candidate"):
                label = Path(report[role]).parent.name
                diagnostics[label] = {"status": "paired losses exact; gradient differences retained",
                    "scope": "Matched numerical regression diagnostic; higher-precision accuracy and training quality unmeasured",
                    "evidence": evidence(path)}
            continue
        rows = report.get("trajectory_diagnostics", [])
        ranks = report.get("per_rank", [])
        returning = report.get("per_rank_new_return_diagnostics", [])
        exact = (bool(rows) and all(x["gradient_sha_exact"] and x["loss_absolute_delta"] == 0 for x in rows)
                 and all(x["first_update_gradient_arrays"]["raw_bytes_exact"] and x["final_adapter_optimizer_arrays"]["raw_bytes_exact"] for x in ranks))
        if returning:
            exact = all(x["all_update_loss_exact"] and x["all_update_gradient_hash_exact"]
                        and x["return_first_update_gradient_arrays_vs_candidate"]["raw_bytes_exact"]
                        and x["return_final_adapter_optimizer_arrays_vs_candidate"]["raw_bytes_exact"] for x in returning)
        if rows or returning:
            for label in report["labels"]:
                diagnostics[label] = {"status": "paired loss/gradient/state bytes exact" if exact else "paired differences observed",
                                      "scope": "Implementation diagnostic; training quality and full attention arithmetic accuracy are unmeasured",
                                      "evidence": evidence(path)}
    for directory in sorted((queue / "jobs").iterdir()):
        if not directory.is_dir():
            continue
        receipt_path, result_path = directory / "receipt.json", directory / "worker/result.json"
        if not receipt_path.exists() or not result_path.exists():
            excluded.append({"label": directory.name, "reason": "No completed result"})
            continue
        receipt, result, job, launch = [read(directory / name) for name in ["receipt.json", "worker/result.json", "job.json", "launch.json"]]
        parent_failed = receipt["exit_code"] != 0 or receipt.get("reason") != "completed"
        retained_output = False
        proof_path = directory / "completed-output-admission-v1.json"
        if parent_failed and proof_path.exists():
            sys.path.insert(0, str(Path(__file__).with_name("research")))
            from completed_sft_output_v1 import admissible
            retained_output = admissible({"path": directory.resolve(), "receipt": receipt}, proof_path)
        if (parent_failed and not retained_output) or result.get("workload") != "SFT":
            excluded.append({"label": directory.name, "reason": "Failed or non-SFT receipt"})
            continue
        if result.get("diagnostic_timing") or job.get("diagnostic_timing"):
            excluded.append({"label": directory.name, "reason": "Profile/capture timing excluded"})
            continue
        loops = result["measured_loop"]
        ranks = result["per_rank"]
        if len(ranks) != result["world_size"] or launch["uuids"] != result["uuids"] or launch["source_sha256"] != job["source_sha256"]:
            raise ValueError(f"Incomplete or mismatched queue evidence: {directory.name}")
        worker = next(arg for arg in job["command"] if arg.endswith(".py"))
        source_valid, executed_sources, entry_evidence = execution_identity(directory, result, job, worker)
        if not source_valid or any(i not in range(6) for i in launch["gpus"]):
            raise ValueError(f"Worker identity or training GPU scope changed: {directory.name}")
        for digest in job["source_sha256"].values():
            snapshot = directory / "sources" / digest
            if not snapshot.exists() or evidence(snapshot)["sha256"] != digest:
                raise ValueError(f"Missing pinned source snapshot: {directory.name}")
        cohort = {key: result.get(key) for key in ["model", "model_config_sha256", "checkpoint_header_sha256", "checkpoint_bytes", "inputs_sha256", "input_helper_sha256", "precision", "world_size", "uuids", "lora_rank", "lora_alpha", "trajectory", "measurement_scope", "assignment", "activation_storage"]}
        heldout = result.get("heldout_quality", {})
        cohort["quality_inputs_sha256"] = heldout.get("initial", {}).get("inputs_sha256")
        cohort["full_adapter_export"] = result.get("full_adapter_export", False)
        cohort["updates"] = loops["updates"]
        cohort["measured_batch_indices"] = [row.get("batch_index") for row in result["aggregate"]]
        cohort["worker_sha256"] = paired_sources.get(directory.name, executed_sources)
        cohort_id = hashlib.sha256(json.dumps(cohort, sort_keys=True).encode()).hexdigest()[:12]
        per_gpu = []
        for rank in ranks:
            index = launch["gpus"][rank["rank"]]
            rows = [row for row in rank["rows"] if not row["warmup"]]
            if len(rows) != loops["updates"]:
                raise ValueError(f"Incomplete measured updates: {directory.name}")
            board = rank["measured_loop_energy"]
            seconds, joules = board["seconds"], board["joules"]
            token_count = sum(row["input_tokens"] for row in rows)
            work = sum(row["useful_model_training_flops_estimate"] for row in rows) if all("useful_model_training_flops_estimate" in row for row in rows) else None
            if work is None and not result.get("input_schedule_format"):
                fixed_work = rank.get("arithmetic", {}).get("useful_model_training_flops_estimate")
                work = fixed_work * len(rows) if fixed_work is not None else None
            model = references["installed"]["training_gpu_models"][index]
            nominal = references["gpus"][model]["dense_bf16_fp32_acc_tflops"]
            per_gpu.append({"physical_gpu": index, "uuid": result["uuids"][rank["rank"]], "model": model,
                "input_tokens_per_second": token_count / seconds,
                "useful_mfu_pct": 100 * work / seconds / (nominal * 1e12) if work is not None else None,
                "useful_model_flops": work, "nominal_dense_bf16_tflops": nominal,
                "gpu_joules": joules, "mean_gpu_watts": joules / seconds if joules is not None else None,
                "joules_per_input_token": joules / token_count if joules is not None else None,
                "peak_reserved_mib": max(row["peak_reserved_bytes"] for row in rank["rows"]) / 2**20,
                "dram_gb_s": None, "pcie_gb_s": None,
                "scope": "Rank-local measured token count / board loop interval includes waits; useful MFU uses pinned nominal dense BF16 reference; reserved memory includes warmup"})
        total_work = sum(gpu["useful_model_flops"] for gpu in per_gpu) if all(gpu["useful_model_flops"] is not None for gpu in per_gpu) else None
        useful_mfu = 100 * total_work / loops["seconds"] / (sum(gpu["nominal_dense_bf16_tflops"] for gpu in per_gpu) * 1e12) if total_work is not None else None
        configuration = result["softmax"]
        if result.get("checkpoint_cache", "none") != "none":
            configuration += " / checkpoint " + result["checkpoint_cache"]
        if result.get("native_prepared_cache"):
            configuration += " / prepared " + result["native_prepared_cache"]
        if result.get("native_host_input_cache", "none") not in ("none", None):
            configuration += " / host inputs " + result["native_host_input_cache"]
        if result.get("gate_up_output_reuse"):
            state = "on" if result["gate_up_output_reuse"]["mode"] == "gate_up" else "off"
            configuration = "gate/up cache " + state + " / " + configuration
        if Path(worker).name in ("sft31_gpu_input_layout_sft_entry_v1.py", "sft31_gpu_input_layout_quality_entry_v1.py"):
            configuration = "input layout " + job["layout_mode"].upper() + " / " + configuration
        elif directory.name in paired_sources:
            storage = "packed backward owner" if result.get("native_layer_backward_storage") else "dense FSDP control"
            configuration = storage + " / " + configuration
        final_quality = heldout.get(f"update{loops['updates']}", {}).get("score", {})
        status = "provisional short screen" if loops["updates"] < 12 else "benchmark; quality unmeasured"
        if final_quality:
            status = "provisional; common-native held-out NLL measured"
        if diagnostics.get(directory.name, {}).get("status") == "PILOT_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN":
            status = "provisional; failed held-out quality margin; not promoted"
        if retained_output:
            status += "; completed measurements retained, parent teardown timed out"
        records.append({"label": directory.name, "started_utc": launch["started_utc"], "cohort_id": cohort_id,
            "cohort": cohort, "configuration": configuration, "status": status,
            "executed_source_identity": executed_sources,
            "heldout_quality": heldout or None,
            "process_receipt": receipt,
            "retained_output_admission": evidence(proof_path) if retained_output else None,
            "diagnostic": diagnostics.get(directory.name, {"status": "No paired numerical diagnostic", "scope": "Quality unmeasured"}),
            "overall": {"input_tokens_per_second": loops["input_tokens_per_second"], "useful_mfu_pct": useful_mfu,
                "gpu_joules": loops["joules"], "mean_gpu_watts": loops["joules"] / loops["seconds"] if loops["joules"] is not None else None,
                "joules_per_input_token": loops["joules"] / sum(row["input_tokens"] for rank in ranks for row in rank["rows"] if not row["warmup"]) if loops["joules"] is not None else None,
                "peak_reserved_mib": sum(gpu["peak_reserved_mib"] for gpu in per_gpu), "dram_gb_s": None, "pcie_gb_s": None,
                "heldout_native_nll": final_quality.get("nll")},
            "per_gpu": per_gpu, "warmup_seconds_by_rank": [rank["rows"][0]["step_seconds"] for rank in ranks],
            "memory_scope": "Overall memory is sum of individual GPU peaks, not a simultaneous system peak",
            "evidence": [evidence(directory / name) for name in ["job.json", "launch.json", "receipt.json", "worker/result.json"]] + entry_evidence})
    return {"generated_utc": datetime.now(timezone.utc).isoformat(), "scope": "Complete retained unprofiled queue SFT measurements; compare only within cohorts. Parent lifecycle failures remain labeled. Board energy excludes CPU/RAM/PSU. Useful MFU is an estimate; DRAM and PCIe rates are unmeasured for these loop records. The captured-prefix panel has its own scope.",
            "records": sorted(records, key=lambda row: row["started_utc"]), "excluded": excluded}


def render(data):
    payload = json.dumps(data, allow_nan=False).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return HTML.replace("__DATA__", payload)


def hardware_references(path):
    report = read(path)
    rows = []
    for item in report["readouts"]:
        if item["mode"] != "copy":
            continue
        source = Path(item["report_path"])
        if evidence(source)["sha256"] != item["report_sha256"]:
            raise ValueError("Hardware reference evidence changed")
        rows.append({key: item[key] for key in ["physical_index", "model", "total_gb_s",
            "official_vram_gb_s", "official_total_utilization_pct", "coverage_pct"]})
    return {"rows": rows, "evidence": evidence(path),
        "scope": "Device-wide local VRAM copy: measured DRAM read + write traffic, includes background graphics. These selected-board workload references are separate from training bandwidth and PCIe payload; uncovered sample edges/gaps are unknown."}


def training_prefix(path):
    report = read(path)
    if (report["schema"] != "sft_pm_prefix_readout_v5" or not report["diagnostic_timing"]
            or report["whole_update_dram_gb_s"] is not None or report["six_gpu_training_dram_gb_s"] is not None):
        raise ValueError("Expected a separately scoped training-prefix measurement")
    for source, digest in report["evidence_sha256"].items():
        if evidence(Path(source))["sha256"] != digest:
            raise ValueError("Training-prefix evidence changed")
    return {"label": report["label"], "physical_gpu": report["selected_physical_gpu"],
        "training_model": report["training_model"], "prefix": report["prefix"],
        "references": report["references"], "evidence": evidence(path),
        "scope": "Selected GPU2 during larger-model SFT: device-wide read + write traffic, including graphics, averaged only over captured intervals. Coverage is 42.01% of one update; the rest and other GPUs are unmeasured. Copy bandwidth is a separate workload reference. These profiled timings do not enter training speed comparisons."}


def pcie_calibration(path):
    report = read(path)
    if (report["schema"] != "pcie_DRAM_copy_calibration_v1"
            or report["status"] != "valid_bounded_device_counter_capture"
            or report["whole_training_pcie_gb_s"] is not None):
        raise ValueError("Expected separately scoped PCIe calibration")
    for source, digest in report["evidence_sha256"].items():
        if evidence(Path(source))["sha256"] != digest:
            raise ValueError("PCIe calibration evidence changed")
    rows = []
    for item in report["phases"]:
        phase = item["phase"]
        if phase["type"] != "copy_phase" or phase["payload_bytes_per_copy"] != 268435456:
            continue
        seconds = (phase["end_monotonic_ns"] - phase["start_monotonic_ns"]) / 1e9
        rows.append({"direction": phase["direction"],
            "payload_gb_s": phase["known_completed_payload_bytes"] / seconds / 1e9,
            "counter_read_gb_s": item["pcie_read_GB_s"],
            "counter_write_gb_s": item["pcie_write_GB_s"],
            "counter_coverage_pct": item["phase_coverage_pct"]})
    if {row["direction"] for row in rows} != {"H2D", "D2H"} or len(rows) != 2:
        raise ValueError("Both bulk transfer directions required")
    return {"physical_gpu": report["physical_gpu"], "rows": rows, "evidence": evidence(path),
        "scope": "GPU2 host transfers through its negotiated Gen4 ×16 path, with 256 MiB pinned copies and counters active. Payload rate covers completed copies and launch waits; hardware counter rates cover contained sample intervals and include background traffic. Their units and windows differ. Gen4 ×16 has a 31.508 GB/s encoded limit per direction before protocol overhead. This measures the complete host path, not an individual cable, P2P, or training."}


def training_update(path, interpretation_path):
    report, interpretation = read(path), read(interpretation_path)
    if (report["schema"] != "sft_pm_pcie_bounded_update_v1" or not report["diagnostic_timing"]
            or report["whole_update_dram_gb_s"] is not None
            or report["whole_training_pcie_gb_s"] is not None
            or report["pcie_physical_link_utilization_pct"] is not None
            or interpretation["source_readout_sha256"] != evidence(path)["sha256"]):
        raise ValueError("Expected separately scoped contained-interval training counters")
    for source, digest in report["evidence_sha256"].items():
        if evidence(Path(source))["sha256"] != digest:
            raise ValueError("Training-update counter evidence changed")
    rows = [{"phase": "Covered update", **report["covered_update"]}]
    rows.extend({"phase": item["phase"].capitalize(), **item["counters"]} for item in report["phases"])
    keys = ["phase", "covered_ns", "coverage_pct_of_certain_scope", "dram_read_write_GB_s",
            "pcie_read_GB_s", "pcie_write_GB_s"]
    return {"rows": [{key: row[key] for key in keys} for row in rows],
        "references": report["references"], "evidence": [evidence(path), evidence(interpretation_path)],
        "low_traffic_time_pct": interpretation["joint_counter_threshold_observations"]["DRAM_below1_and_PCIe_sum_below0.1"]["covered_time_pct"],
        "scope": "Larger-model SFT on GPU2 / RTX 4090, Gen4 ×16. Device-wide complete sample intervals cover 99.9956% of one update; 1.776 ms of edge bytes are unknown. Graphics traffic is included. DRAM reference ratios compare separate workloads; PCIe counters do not establish copied payload or physical link utilization. Other GPUs are unmeasured. These profiled times stay outside throughput and energy comparisons."}


HTML = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Queue SFT short screens</title><style>body{font:15px system-ui;margin:0;background:#f4f6fa;color:#162238}main{max-width:1180px;margin:36px auto;padding:0 24px}h1{margin-bottom:8px}p{color:#536178;line-height:1.5}.panel{background:white;border:1px solid #dbe2ee;border-radius:14px;padding:20px;margin:18px 0}label{display:inline-block;margin:8px 20px 8px 0}select{padding:7px;border:1px solid #b9c6d9;border-radius:6px}svg{width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:10px;border-bottom:1px solid #e1e7f0}th{color:#536178}.scroll{overflow:auto}.badge{font-size:12px;background:#fff1cc;padding:5px;border-radius:5px}a{color:#2565be}footer{color:#536178;font-size:13px}</style>
<main><h1>Queue SFT short screens</h1><p>Measured training loops, overall and per GPU. Select one matching cohort before comparing changes. Short screens remain provisional; matching weights are an implementation diagnostic, not a quality evaluation.</p>
<div class="panel"><label>Cohort <select id="cohort"></select></label><label>Scope <select id="gpu"><option value="all">Overall</option></select></label><label>Metric <select id="metric"><option value="input_tokens_per_second">Input tokens/s</option><option value="useful_mfu_pct">Estimated useful MFU (%)</option><option value="gpu_joules">GPU board energy (J)</option><option value="mean_gpu_watts">Mean GPU board power (W)</option><option value="joules_per_input_token">GPU joules / input token</option><option value="peak_reserved_mib">Peak reserved memory (MiB)</option><option value="heldout_native_nll">Held-out native NLL (lower is better)</option><option value="dram_gb_s">DRAM bandwidth (GB/s)</option><option value="pcie_gb_s">PCIe bandwidth (GB/s)</option></select></label><div id="note"></div><svg id="chart" role="img" aria-label="Selected metric across matched runs"></svg></div>
<div class="panel scroll"><table><thead><tr><th>Run / configuration</th><th>Input tokens/s</th><th>Useful MFU</th><th>Board joules</th><th>Mean watts</th><th>Reserved MiB</th><th>Held-out NLL</th><th>Status / diagnostic</th></tr></thead><tbody id="rows"></tbody></table></div>
<div class="panel scroll"><h2>Measured hardware references</h2><p id="hardware-note"></p><table><thead><tr><th>Selected GPU</th><th>Official VRAM GB/s</th><th>Measured DRAM GB/s</th><th>Official reference used</th><th>ROI coverage</th></tr></thead><tbody id="hardware-rows"></tbody></table></div>
<div class="panel"><h2>Captured training memory bandwidth</h2><p id="prefix-note"></p><svg id="prefix-chart" role="img" aria-label="Captured training prefix compared with memory-copy and official bandwidth references"></svg><p id="prefix-values"></p></div>
<div class="panel scroll"><h2>Calibrated PCIe host transfers</h2><p id="pcie-note"></p><table><thead><tr><th>Direction</th><th>Copied payload GB/s</th><th>Hardware read GB/s</th><th>Hardware write GB/s</th><th>Counter coverage</th></tr></thead><tbody id="pcie-rows"></tbody></table></div>
<div class="panel scroll"><h2>Current larger-model traffic · GPU2</h2><p id="update-note"></p><svg id="update-chart" role="img" aria-label="Covered training update DRAM compared with tested and official memory references"></svg><table><thead><tr><th>Measured phase</th><th>Covered seconds</th><th>Coverage</th><th>DRAM GB/s</th><th>Official DRAM %</th><th>Tested copy %</th><th>PCIe read GB/s</th><th>PCIe write GB/s</th></tr></thead><tbody id="update-rows"></tbody></table><p id="update-observation"></p></div><footer id="footer"></footer></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent),byId=id=>document.getElementById(id),cohorts=[...new Set(data.records.map(r=>r.cohort_id))];
function option(select,value,label){const o=document.createElement('option');o.value=value;o.textContent=label;select.append(o)}
for(const id of cohorts){const r=data.records.find(r=>r.cohort_id===id);option(byId('cohort'),id,`${r.cohort.model.toUpperCase()} · ${r.cohort.updates} updates · ${id}`)}
for(const i of [...new Set(data.records.flatMap(r=>r.per_gpu.map(g=>g.physical_gpu)))].sort())option(byId('gpu'),String(i),`GPU${i}`);
const fmt=x=>x===null||x===undefined?'Not measured':Number(x).toLocaleString(undefined,{maximumFractionDigits:2});
const nll=x=>x===null||x===undefined?'Not measured':Number(x).toFixed(5);
byId('pcie-note').textContent=data.pcie_calibration?.scope||'No PCIe calibration attached.';
for(const r of data.pcie_calibration?.rows||[]){const tr=document.createElement('tr'),rate=x=>Number(x).toLocaleString(undefined,{maximumFractionDigits:4});[r.direction==='H2D'?'Host → GPU':'GPU → host',rate(r.payload_gb_s),rate(r.counter_read_gb_s),rate(r.counter_write_gb_s),fmt(r.counter_coverage_pct)+'%'].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});byId('pcie-rows').append(tr)}
byId('hardware-note').textContent=data.hardware_references?.scope||'No hardware reference attached.';
for(const r of data.hardware_references?.rows||[]){const tr=document.createElement('tr');[`GPU${r.physical_index} · ${r.model}`,fmt(r.official_vram_gb_s),fmt(r.total_gb_s),fmt(r.official_total_utilization_pct)+'%',fmt(r.coverage_pct)+'%'].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});byId('hardware-rows').append(tr)}
const prefix=data.training_prefix;
byId('prefix-note').textContent=prefix?.scope||'No training-prefix measurement attached.';
if(prefix){const p=prefix.prefix,r=prefix.references,chart=byId('prefix-chart');chart.setAttribute('viewBox','0 0 1100 150');[['Training prefix',p.total_gb_s,'#19877d'],['Tested memory copy',r.tested_copy_vram_gb_s,'#3978cc'],['Official memory reference',r.official_vram_gb_s,'#a1adc1']].forEach(([label,value,color],i)=>{const y=12+i*46;for(const [tag,attrs,text] of [['text',{x:0,y:y+18,'font-size':13},label],['rect',{x:230,y,width:680*value/r.official_vram_gb_s,height:26,rx:5,fill:color}],['text',{x:Math.min(242+680*value/r.official_vram_gb_s,988),y:y+18,'font-size':13},fmt(value)+' GB/s']]){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;chart.append(e)}});byId('prefix-values').textContent=`Read ${fmt(p.read_gb_s)} + write ${fmt(p.write_gb_s)} GB/s over ${fmt(p.covered_ns/1e9)} s; ${fmt(p.coverage_pct)}% update coverage. ${fmt(100*r.tested_copy_fraction)}% of tested copy bandwidth; ${fmt(100*r.official_fraction)}% of the official reference.`;}
const update=data.training_update;
byId('update-note').textContent=update?.scope||'No training-update counter measurement attached.';
if(update){const ref=update.references,chart=byId('update-chart');chart.setAttribute('viewBox','0 0 1100 150');[['Covered update',update.rows[0].dram_read_write_GB_s,'#19877d'],['Tested memory copy',ref.tested_copy_vram_gb_s,'#3978cc'],['Official memory reference',ref.official_vram_gb_s,'#a1adc1']].forEach(([label,value,color],i)=>{const y=12+i*46;for(const [tag,attrs,text] of [['text',{x:0,y:y+18,'font-size':13},label],['rect',{x:230,y,width:680*value/ref.official_vram_gb_s,height:26,rx:5,fill:color}],['text',{x:Math.min(242+680*value/ref.official_vram_gb_s,988),y:y+18,'font-size':13},fmt(value)+' GB/s']]){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;chart.append(e)}});for(const r of update.rows){const tr=document.createElement('tr');[r.phase,fmt(r.covered_ns/1e9),Number(r.coverage_pct_of_certain_scope).toFixed(4)+'%',fmt(r.dram_read_write_GB_s),fmt(100*r.dram_read_write_GB_s/ref.official_vram_gb_s)+'%',fmt(100*r.dram_read_write_GB_s/ref.tested_copy_vram_gb_s)+'%',fmt(r.pcie_read_GB_s),fmt(r.pcie_write_GB_s)].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});byId('update-rows').append(tr)}byId('update-observation').textContent=`DRAM below 1 GB/s and combined PCIe below 0.1 GB/s occupied ${fmt(update.low_traffic_time_pct)}% of covered time. This indicates low traffic, not proven SM idleness or a specific source of waits.`;}
function svg(tag,attrs,text){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;byId('chart').append(e);return e}
function selected(r){return byId('gpu').value==='all'?r.overall:r.per_gpu.find(g=>String(g.physical_gpu)===byId('gpu').value)}
function draw(){const records=data.records.filter(r=>r.cohort_id===byId('cohort').value),key=byId('metric').value,values=records.map(r=>selected(r)?.[key]),max=Math.max(1,...values.filter(v=>v!==null&&v!==undefined)),height=Math.max(130,records.length*50+45);byId('chart').replaceChildren();byId('chart').setAttribute('viewBox',`0 0 1100 ${height}`);byId('rows').replaceChildren();
byId('note').textContent=(key==='dram_gb_s'||key==='pcie_gb_s')?'No retained hardware bandwidth measurement for these queue SFT loops. GPU busy percentages are not GB/s.':key==='heldout_native_nll'?'Common native teacher-forced NLL after the measured updates, outside training timing. Overall held-out quality is recorded; per-GPU quality is not a separate model-quality metric. Early NLL does not establish converged repair quality.':(key==='peak_reserved_mib'&&byId('gpu').value==='all')?'Sum of per-GPU reserved-memory peaks; includes warmup.':'Loop excludes setup, warmup and final state export. Per-GPU token rates include waits; MFU uses estimated useful work.';
records.forEach((r,i)=>{const v=values[i],y=i*50+24,label=r.configuration+' · '+r.label.split('_').slice(-3).join('_'),text=svg('text',{x:0,y:y+16,'font-size':12},label.length>39?label.slice(0,36)+'…':label),title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=label;text.append(title);if(v!==null&&v!==undefined)svg('rect',{x:280,y,width:650*v/max,height:26,rx:5,fill:r.configuration.includes('pointer')?'#19877d':'#3978cc'});svg('text',{x:Math.min(280+650*(v??0)/max+12,985),y:y+18,'font-size':13},key==='heldout_native_nll'?nll(v):fmt(v));const tr=document.createElement('tr'),s=selected(r)||{};[r.label+' / '+r.configuration,s.input_tokens_per_second,s.useful_mfu_pct,s.gpu_joules,s.mean_gpu_watts,s.peak_reserved_mib,s.heldout_native_nll,r.status+' · '+r.diagnostic.status].forEach((v,n)=>{const td=document.createElement('td');td.textContent=n===6?nll(v):n>0&&n<6?fmt(v):v;if(n===0){const a=document.createElement('a');a.href=`gpu_queue/jobs/${encodeURIComponent(r.label)}/worker/result.json`;a.textContent=td.textContent;td.replaceChildren(a)}tr.append(td)});byId('rows').append(tr)});
byId('footer').textContent=`${data.records.length} included runs; ${data.excluded.length} excluded/pending. ${data.scope} Generated ${data.generated_utc}.`;}
for(const id of ['cohort','gpu','metric'])byId(id).addEventListener('change',draw);
if(data.records.length)byId('cohort').value=data.records.reduce((latest,r)=>r.started_utc>latest.started_utc?r:latest).cohort_id;
draw();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=OUTPUT / "gpu_queue")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    references = Path(__file__).with_name("references.json")
    data = collect(args.queue, read(references))
    hardware = Path(__file__).with_name("research") / "pm_byte_readout_v1.json"
    if hardware.exists():
        data["hardware_references"] = hardware_references(hardware)
    prefix = Path(__file__).with_name("research") / "sft31-pm-gpu2-hostcache-prefix-v5-cap600-readout-v1.json"
    if prefix.exists():
        data["training_prefix"] = training_prefix(prefix)
    pcie = Path(__file__).with_name("research") / "pm-pcie-calibration-gpu2-v1-actual-readout.json"
    if pcie.exists():
        data["pcie_calibration"] = pcie_calibration(pcie)
    update = Path(__file__).with_name("research") / "sft31-pm-gpu2-hostcache-pcie-dram-v3-update-v1-readout.json"
    interpretation = update.with_name("sft31-pm-gpu2-hostcache-pcie-dram-v3-update-v1-interpretation.json")
    if update.exists() and interpretation.exists():
        data["training_update"] = training_update(update, interpretation)
    data["source_evidence"] = [evidence(Path(__file__).resolve()), evidence(references)]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "short-screens.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (args.output / "short-screens.html").write_text(render(data))
    print(json.dumps({"runs": len(data["records"]), "cohorts": len({r["cohort_id"] for r in data["records"]}), "output": str(args.output / "short-screens.html")}))


if __name__ == "__main__":
    main()
