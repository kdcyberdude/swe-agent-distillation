"""Offline selected-rank SFT PM prefix accounting; no GPU/runtime calls."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import pm_byte_readout_v1 as pm

HERE = Path(__file__).resolve().parent
READER_SHA = "5888a22e37bb31322c213de09c521cb1e7f6f26a0fe8f87a4a2bb21d56c8e16f"
COPY_REFERENCE = HERE / "pm_byte_readout_v1_artifacts/pm_gpu2_copy_v2-roi-readout.json"
COPY_REFERENCE_SHA = "fb5fbd5f2edc5401d8f9bb84876070adee829e28e43d5296c82cf2ef79fb6a24"
REFERENCES_SHA = "df317de1760cfff3d0768e9c8cb78197449a5f9c3b9754936a7fac72e52d6d57"


def read(path):
    return json.loads(Path(path).read_text())


def rank_window(start, stop):
    for row in (start, stop):
        before, after = row["monotonic_before_ns"], row["monotonic_after_ns"]
        pm.require(type(before) is int and type(after) is int and 0 < before <= after,
                   "Invalid rank CPU boundary bracket")
        energy = row["energy_monotonic_seconds"] * 1e9
        pm.require(math.isfinite(energy) and before - 256 <= energy <= after + 256,
                   "Energy timestamp outside retained CPU bracket")
    lower = stop["monotonic_before_ns"] - start["monotonic_after_ns"]
    upper = stop["monotonic_after_ns"] - start["monotonic_before_ns"]
    pm.require(lower > 0, "Selected rank did not complete a positive update")
    return {"certain_start_ns": start["monotonic_after_ns"],
            "certain_end_ns": stop["monotonic_before_ns"],
            "update_duration_ns_bounds": [lower, upper],
            "start_bracket_ns": [start["monotonic_before_ns"], start["monotonic_after_ns"]],
            "stop_bracket_ns": [stop["monotonic_before_ns"], stop["monotonic_after_ns"]],
            "selection": "After the latest possible start snapshot and before the earliest possible stop snapshot; no midpoint boundary fit."}


def capture_integrity(records):
    pm.require(not any(r["type"] == "error" for r in records), "Raw collector error")
    configs = [r for r in records if r["type"] == "config"]
    pm.require(len(configs) == 1 and configs[0]["num_passes"] == 1
               and configs[0]["availability_verified_on_device"], "Device single-pass availability failed")
    disabled = [r for r in records if r["type"] == "sampling_disabled"]
    pm.require(len(disabled) == 1 and disabled[0]["success"], "Sampling drain/disable failed")
    decodes = [r for r in records if r["type"] == "decode"]
    pm.require(decodes and all(r["return_code"] == 0 and r["overflow"] == 0
               and r["stop_reason"] in (0, 2) for r in decodes), "Overflow, image full or decode failure")
    samples = [r for r in records if r["type"] == "sample"]
    pm.validate_samples(samples)
    summaries = [r for r in records if r["type"] == "summary"]
    pm.require(len(summaries) == 1 and len(samples) > 1, "Missing complete counter summary")
    summary = summaries[0]
    pm.require(summary["accepted_samples"] == len(samples) - 1
               and summary["incomplete_trailing_samples"] == 0, "Incomplete sample accounting")
    for key, index in (("read_bytes", 0), ("write_bytes", 1), ("total_bytes", 2)):
        pm.require(sum(s["metric_values_bytes"][index] for s in samples[1:]) == summary[key],
                   "Raw byte sum differs from summary")
    covered = sum(s["end_cpu_ns"] - s["start_cpu_ns"] for s in samples[1:])
    gaps = sum(b["start_cpu_ns"] - a["end_cpu_ns"] for a, b in zip(samples[1:], samples[2:]))
    pm.require(covered == summary["covered_ns"] and gaps == summary["gap_ns"]
               and summary["covered_dram_gb_s"] == summary["total_bytes"] / covered,
               "Raw time/gap/rate accounting differs from summary")
    return samples, summary, configs[0]


def prefix_roi(samples, window, alignment):
    roi = pm.select_roi(samples, window["certain_start_ns"], window["certain_end_ns"], alignment)
    roi.update(whole_update_bytes=None, uncaptured_remainder_bytes=None,
               uncaptured_remainder_dram_gb_s=None, whole_update_dram_gb_s=None,
               scope="Actual device-wide read+write bytes during contained samples of the selected rank update prefix; denominator is covered intervals only.")
    return roi


def analyze(job):
    job = Path(job).resolve()
    pm.require(pm.sha(Path(pm.__file__)) == READER_SHA, "Sealed shared PM reader changed")
    spec, launch, queue_receipt = [read(job / n) for n in ("job.json", "launch.json", "receipt.json")]
    pm.require(queue_receipt["reason"] == "completed" and queue_receipt["exit_code"] == 0
               and not queue_receipt.get("timed_out") and not queue_receipt.get("resource_violation"),
               "Queue process did not complete normally")
    pm.require(pm.sha(job / "job.json") == launch["job_sha256"]
               and spec["source_sha256"] == launch["source_sha256"], "Queue recipe/launch changed")
    worker, capture, sync = job / "worker", job / "worker/pm", job / "worker/pm_sync"
    receipt, config, result = [read(p) for p in (capture / "receipt.json", sync / "config.json", worker / "result.json")]
    pm.require(receipt["status"] == "selected_rank_diagnostic_completed" and receipt["enabled"]
               and receipt["collector_exit_code"] == receipt["trainer_exit_code"] == 0,
               "Selected-rank capture did not complete")
    pm.require(spec["gpus"] == list(range(6)) and spec["diagnostic_timing"]
               and result["diagnostic_timing"] and result["world_size"] == 6,
               "Capture timing or six-GPU scope was relabeled")
    pm.require(result["model"] == "31b" and result["source_sha256"] == config["worker_sha256"],
               "Expected admitted native31B worker")
    evidence = {str(job / n): pm.sha(job / n) for n in ("job.json", "launch.json", "receipt.json")}
    for name, expected in receipt["output_sha256"].items():
        pm.require(pm.sha(name) == expected, "Captured output changed: " + name)
        evidence[name] = expected
    for name, expected in spec["source_sha256"].items():
        archive = job / "sources" / expected
        pm.require(pm.sha(archive) == expected, "Archived queue source changed")
        evidence[str(archive)] = expected
    for name, expected in receipt["source_sha256"].items():
        archive = capture / "code" / Path(name).name
        pm.require(pm.sha(archive) == expected and spec["source_sha256"].get(name) == expected,
                   "Controller source snapshot differs from admitted queue pin")
        evidence[str(archive)] = expected
    for name, expected in receipt["collector_runtime_sha256"].items():
        pm.require(pm.sha(name) == expected, "Sealed collector runtime changed")
        evidence[name] = expected
    records = pm.jsonl(capture / "capture.jsonl")
    samples, summary, counter_config = capture_integrity(records)
    pm.require(summary == receipt["counter_summary"], "Controller counter summary differs from raw")
    alignment = pm.clock_envelope([r for r in records if r["type"] == "clock_anchor"])
    selected = receipt["selected_rank"]
    index, uuid = receipt["selected_physical_gpu"], receipt["selected_uuid"]
    pm.require(index == 2 and selected in range(6) and config["uuids"] == result["uuids"]
               and config["uuids"][selected] == uuid, "Expected selected physicalGPU2 with consistent rank UUID")
    for kind, key in (("ready", "native_training_ready"), ("start", "rank_starts"), ("stop", "rank_stops")):
        rows = [read(sync / f"rank{rank}.{kind}.json") for rank in range(6)]
        pm.require(rows == receipt[key] and all(r["rank"] == rank and r["token"] == config["token"]
                   for rank, r in enumerate(rows)), "Rank rendezvous receipt differs from raw")
    start, stop = receipt["rank_starts"][selected], receipt["rank_stops"][selected]
    window = rank_window(start, stop)
    ready = next(r for r in records if r["type"] == "ready")
    pm.require(ready == receipt["collector_ready"] and ready["first_sample_discard"]
               and ready["monotonic_ns"] <= start["monotonic_before_ns"], "Guard not ready before rank start")
    pm.require(samples[0]["end_cpu_ns"] - alignment["offset_min_cpu_minus_monotonic_ns"]
               <= start["monotonic_before_ns"], "Discarded guard overlaps update")
    roi = prefix_roi(samples, window, alignment)
    target = next(r for r in records if r["type"] == "target")
    metrics = [r for r in records if r["type"] == "metric"]
    pm.require(counter_config["chip"] == "ad102" and [r["name"] for r in metrics]
               == ["dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum"]
               and all(r["unit"] == "byte" and r["scope"] == "device" for r in metrics),
               "Architecture byte units/scope differ")
    pm.require(target["uuid"] == uuid and target["physical_index"] == index and target["cuda_ordinal"] == 0
               and target["trigger"] == "GPU_TIME_INTERVAL" and target["period_ns"] == 1000000
               and target["append"] == "KEEP_OLDEST", "Selected target or sampling protocol differs")
    resources = [r for r in records if r["type"] == "resources"]
    pm.require(resources and all(r["cpu_affinity"] == receipt["collection_cpu_cores"]
               and r["process_thread_count"] <= 32 and all(set(t["affinity"]).issubset(r["cpu_affinity"])
               for t in r["threads"]) for r in resources), "Collector CPU resource evidence failed")
    pm.require(0 < len(receipt["collection_cpu_cores"]) <= 2
               and not set(receipt["collection_cpu_cores"]) & set(receipt["trainer_cpu_cores"])
               and receipt["peak_collection_rss_bytes"] <= receipt["collection_rss_bytes_max"] <= 1024**3
               and receipt["peak_collection_cpu_seconds"] <= receipt["collection_cpu_seconds_max"] <= 120
               and receipt["peak_summed_native_training_rss_bytes"] <= receipt["native_training_rss_bytes_max"]
               and receipt["sampling_seconds_max"] <= 20, "Controller CPU/RSS/sampling budget exceeded")
    pm.require(ready["device_used_after_guard"] - target["setup_device_used_before"]
               <= receipt["profiler_extra_gpu_bytes_max"] <= 32 * 1024**2, "Paused profiler-extra GPU memory cap exceeded")
    pm.require(pm.sha(pm.REFERENCES) == REFERENCES_SHA and pm.sha(COPY_REFERENCE) == COPY_REFERENCE_SHA,
               "Pinned official/tested byte references changed")
    refs, tested = read(pm.REFERENCES), read(COPY_REFERENCE)
    official = refs["gpus"]["RTX 4090"]["vram_gb_s"]
    pm.require(refs["installed"]["training_gpu_models"][index] == "RTX 4090"
               and tested["physical_index"] == index and tested["uuid"] == uuid
               and tested["mode"] == "copy", "Official/tested reference device differs")
    tested_rate = tested["roi"]["total_gb_s"]
    for path in (capture / "receipt.json", pm.REFERENCES, COPY_REFERENCE, Path(pm.__file__), Path(__file__),
                 HERE / "test_sft_pm_prefix_readout_v1.py"):
        evidence[str(path.resolve())] = pm.sha(path)
    return {"schema": "sft_pm_prefix_readout_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "label": job.name, "selected_physical_gpu": index, "selected_rank": selected, "uuid": uuid,
            "model": "RTX 4090", "training_model": result["model"], "repetition": receipt["repetition"],
            "scope": receipt["scope"], "diagnostic_timing": True, "rank_boundary_window": window,
            "clock_alignment": alignment, "prefix": roi,
            "references": {"official_vram_gb_s": official, "tested_copy_vram_gb_s": tested_rate,
                "official_fraction": roi["total_gb_s"] / official, "tested_copy_fraction": roi["total_gb_s"] / tested_rate,
                "official_path": str(pm.REFERENCES), "tested_copy_path": str(COPY_REFERENCE),
                "scope": "Device read+write decimal GB/s; tested10-second copy is a measured workload reference, not a universal hardware ceiling."},
            "measurement": {"metrics": metrics, "target": target, "single_pass": 1, "overflow": 0,
                "whole_capture_summary": summary, "excluded_complete_samples": len(samples) - 1 - roi["sample_count"],
                "api_versions": [r for r in records if r["type"] == "api_version"],
                "loaded_libraries": [r for r in records if r["type"] == "library"],
                "timestamp_units": "CUPTI sample CPU nanoseconds; SYSCLK ticks are not treated as time",
                "boot_id": receipt["boot_id"], "loaded_driver": receipt["loaded_driver"]},
            "owners": {"baseline_graphics_pids": receipt["baseline_graphics_pids"],
                       "declared_native_training_pids": receipt["native_training_pids"], "attribution": "Device-wide; GUI/native context activity is included, not isolated per process."},
            "resource_evidence": {key: receipt[key] for key in ("collection_cpu_cores", "trainer_cpu_cores",
                "peak_collection_rss_bytes", "peak_collection_cpu_seconds", "peak_summed_native_training_rss_bytes",
                "native_training_rss_bytes_max", "profiler_memory_accounting", "peak_observed_native_plus_profiler_memory_mib")},
            "whole_update_bytes": None, "whole_update_dram_gb_s": None, "six_gpu_training_dram_gb_s": None,
            "limits": ["Captured prefix is not the entire update; uncovered edges/gaps/remainder bytes and rates are unknown.",
                "Three anchors support the explicit constant-offset clock model; unobserved clock jumps are not independently excluded.",
                "No replay, idle subtraction, interpolation, whole-update extrapolation or per-context attribution.",
                "Paused ready-time sampler allocation delta is bounded; later native activation/optimizer growth is recorded separately.",
                "Observed RSS/CPU/memory polling is not a hard cgroup or continuous GPU-memory peak guarantee.",
                "Profiled training timings are excluded from throughput improvement curves; no unprofiled sampling-overhead or quality claim."],
            "evidence_sha256": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.job)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False); out.write("\n")
    print(json.dumps({"prefix_total_gb_s": report["prefix"]["total_gb_s"],
        "coverage_pct": report["prefix"]["coverage_pct"], "whole_update_dram_gb_s": None}))
