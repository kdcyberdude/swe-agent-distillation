"""CPU-only E2B update accounting using the retained strict PM validators."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import sft_pm_pcie_readout_v1 as strict


HERE = Path(__file__).resolve().parent
pm, five = strict.pm, strict.five
REFERENCE_PATHS = {
    2: HERE / "pm_byte_readout_v1_artifacts/pm_gpu2_copy_v2-roi-readout.json",
    0: HERE / "pm_byte_readout_v1_artifacts/pm_gpu0_copy_v2-roi-readout.json",
}


def analyze(job):
    job = Path(job).resolve()
    recipe, launch, queue = [strict.read(job / name) for name in ("job.json", "launch.json", "receipt.json")]
    worker, capture, sync = job / "worker", job / "worker/pm", job / "worker/pm_sync"
    receipt, config, result = [strict.read(path) for path in (capture / "receipt.json", sync / "config.json", worker / "result.json")]
    pm.require(queue["reason"] == "completed" and queue["exit_code"] == 0
               and not queue.get("timed_out") and not queue.get("resource_violation"), "Queue did not complete normally")
    pm.require(pm.sha(job / "job.json") == launch["job_sha256"]
               and recipe["source_sha256"] == launch["source_sha256"], "Queue launch identity changed")
    pm.require(receipt["status"] == "selected_rank_diagnostic_completed" and receipt["enabled"]
               and receipt["collector_exit_code"] == receipt["trainer_exit_code"] == 0, "PM capture did not complete")
    pm.require(recipe["gpus"] == list(range(6)) and recipe["diagnostic_timing"]
               and result["diagnostic_timing"] and result["world_size"] == 6, "Exclusive diagnostic scope changed")
    pm.require(result["model"] == "e2b" and result["source_sha256"] == config["worker_sha256"]
               and result["softmax"] == "window_pointer_av_4090" and result["checkpoint_cache"] == "mlp_window_capacity"
               and result["activation_storage"] == "gpu" and result["assignment"] == "original"
               and result["trajectory"] and not result["full_adapter_export"], "Qualified E2B recipe changed")
    evidence = {str(job / name): pm.sha(job / name) for name in ("job.json", "launch.json", "receipt.json")}
    for name, expected in receipt["output_sha256"].items():
        pm.require(pm.sha(name) == expected, "Captured output changed: " + name)
        evidence[name] = expected
    for name, expected in recipe["source_sha256"].items():
        archive = job / "sources" / expected
        pm.require(pm.sha(archive) == expected, "Archived queue source changed: " + name)
        evidence[str(archive)] = expected
    for name, expected in receipt["source_sha256"].items():
        archive = capture / "code" / Path(name).name
        pm.require(pm.sha(archive) == expected and recipe["source_sha256"].get(name) == expected,
                   "Controller source snapshot differs from admission")
        evidence[str(archive)] = expected
    for name, expected in receipt["collector_runtime_sha256"].items():
        pm.require(pm.sha(name) == expected, "Sealed collector runtime changed: " + name)
        evidence[name] = expected
    index, rank, uuid = receipt["selected_physical_gpu"], receipt["selected_rank"], receipt["selected_uuid"]
    pm.require(index in range(6) and rank in range(6) and config["uuids"] == result["uuids"]
               and config["uuids"][rank] == uuid, "Selected GPU/rank UUID changed")
    for kind, key in (("ready", "native_training_ready"), ("start", "rank_starts"), ("stop", "rank_stops")):
        rows = [strict.read(sync / f"rank{r}.{kind}.json") for r in range(6)]
        pm.require(rows == receipt[key] and all(row["rank"] == r and row["token"] == config["token"]
                   for r, row in enumerate(rows)), "Rank rendezvous receipt differs from raw")
    records = pm.jsonl(capture / "capture.jsonl")
    samples = five.validate_raw_five(records)
    _, summary, counter_config = strict.capture_integrity(five.projected_dram(records))
    pm.require(summary == receipt["counter_summary"], "Raw/controller counter totals differ")
    pm.require(pm.sha(capture / "counter-image-before-final.bin") == pm.sha(capture / "counter-image.bin"), "Stopped image changed")
    chip = "ad102" if index in (2, 3, 4) else "gb202"
    metrics = five.METRICS if chip == "ad102" else ["dram__bytes_op_read.sum", "dram__bytes_op_write.sum", *five.METRICS[2:]]
    metric_rows = [row for row in records if row["type"] == "metric"]
    pm.require(counter_config["chip"] == chip and [row["name"] for row in metric_rows] == metrics
               and all(row["unit"] == "byte" and row["scope"] == "device" for row in metric_rows), "Counter architecture/order/units changed")
    target = next(row for row in records if row["type"] == "target")
    ready = next(row for row in records if row["type"] == "ready")
    pm.require(target["uuid"] == uuid and target["physical_index"] == index and target["cuda_ordinal"] == 0
               and target["trigger"] == "GPU_TIME_INTERVAL" and target["period_ns"] == 1000000
               and target["append"] == "KEEP_OLDEST", "Counter target/protocol changed")
    start, stop = receipt["rank_starts"][rank], receipt["rank_stops"][rank]
    pm.require(ready == receipt["collector_ready"] and ready["first_sample_discard"] and ready["guard_completed_samples"] > 0
               and ready["monotonic_ns"] <= start["monotonic_before_ns"], "Guard not ready before rank start")
    pm.require(ready["device_used_after_guard"] - target["setup_device_used_before"]
               <= receipt["profiler_extra_gpu_bytes_max"] <= 32 * 1024**2, "Profiler memory budget exceeded")
    pm.require(0 < len(receipt["collection_cpu_cores"]) <= 2
               and not set(receipt["collection_cpu_cores"]) & set(receipt["trainer_cpu_cores"])
               and receipt["peak_collection_rss_bytes"] <= receipt["collection_rss_bytes_max"] <= 1024**3
               and receipt["peak_collection_cpu_seconds"] <= receipt["collection_cpu_seconds_max"] <= 120
               and receipt["peak_summed_native_training_rss_bytes"] <= receipt["native_training_rss_bytes_max"], "Collector/trainer resource budget exceeded")
    resources = [row for row in records if row["type"] == "resources"]
    pm.require(resources and all(row["cpu_affinity"] == receipt["collection_cpu_cores"] and row["process_thread_count"] <= 32
               and all(set(thread["affinity"]).issubset(row["cpu_affinity"]) for thread in row["threads"])
               for row in resources), "Collector resource evidence changed")
    alignment = strict.clock_alignment(records)
    window = strict.rank_window(start, stop)
    covered = strict.contained_five(samples, window, alignment)
    selected_result = next(row for row in result["per_rank"] if row["rank"] == rank)
    measured = next(row for row in selected_result["rows"] if row["repetition"] == receipt["repetition"])
    pm.require(measured["optimizer_step"] == receipt["repetition"] and not measured["profiled"]
               and math.isfinite(measured["adapter_grad_norm"]) and measured["adapter_grad_norm"] > 0, "Continuous update/finite gradient gate changed")
    expected = len(measured["phase_energy"]["forward"])
    pm.require(expected == len(measured["phase_energy"]["backward"]), "FW/BW example ownership differs")
    phases = strict.phase_windows(pm.jsonl(sync / f"rank{rank}.phases.jsonl"), config["token"], rank, expected)
    refs = strict.read(pm.REFERENCES)
    model = refs["installed"]["training_gpu_models"][index]
    official = refs["gpus"][model]["vram_gb_s"]
    tested_path = REFERENCE_PATHS.get(index)
    tested = strict.read(tested_path) if tested_path else None
    if tested:
        pm.require(tested["physical_index"] == index and tested["uuid"] == uuid and tested["mode"] == "copy", "Copy reference device differs")
    for path in (Path(__file__), Path(strict.__file__), Path(pm.__file__), Path(five.__file__), pm.REFERENCES, capture / "receipt.json"):
        evidence[str(path)] = pm.sha(path)
    return {"schema": "e2b_sft_resume_pm_update_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "strict_contained_actual_update_counters", "label": job.name, "selected_physical_gpu": index,
            "selected_rank": rank, "uuid": uuid, "model": model, "training_model": "e2b", "diagnostic_timing": True,
            "covered_update": covered, "rank_boundary_window": window, "clock_alignment": alignment,
            "phases": [{**row, "counters": strict.contained_five(samples, row["window"], alignment)} for row in phases],
            "references": {"official_vram_gb_s": official,
                           "tested_copy_vram_gb_s": tested["roi"]["total_gb_s"] if tested else None,
                           "tested_copy_path": str(tested_path) if tested_path else None,
                           "pcie_gen4_x16_encoding_ceiling_gb_s_per_direction": refs["links"]["pcie4_x16"]["encoding_ceiling_gb_s_per_direction"]},
            "selected_rank_native_update": measured, "measurement_metrics": metric_rows, "evidence_sha256": evidence,
            "whole_update_dram_gb_s": None, "six_gpu_training_dram_gb_s": None, "PCIe_wire_bytes": None,
            "limits": ["Certainly contained complete intervals only; uncovered edge/gap bytes remain unknown.",
                       "Device-wide bytes include recorded graphics/native context traffic; no idle subtraction.",
                       "PCIe counters have 512-byte granularity and are not wire bytes, payload bytes or cable-only rates.",
                       "A single selected rank in one diagnostic execution does not provide simultaneous six-GPU rates.",
                       "Timing is diagnostic and must remain excluded from ordinary speed and energy comparisons."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.job)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({"status": report["status"], "covered_update": report["covered_update"]}))
