"""Offline PM byte/ROI audit. No CUDA, NVML, workload or service calls."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

REFERENCES = Path(__file__).resolve().parents[1] / "references.json"

def require(condition, text):
    if not condition:
        raise ValueError(text)

def sha(path):
    with Path(path).open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()

def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]

def clock_envelope(anchors):
    require(len(anchors) == 3 and [a["name"] for a in anchors] == ["before_start", "ready_after_discarded_guard", "after_stop"], "Missing or unordered clock anchors")
    bounds = []
    last = 0
    for a in anchors:
        before, after, cpu = a["monotonic_before_ns"], a["monotonic_after_ns"], a["cupti_ns"]
        require(0 < before <= after and before > last, "Invalid monotonic anchor bracket")
        last = after
        bounds.append([cpu - after, cpu - before])
    require(max(b[0] for b in bounds) <= min(b[1] for b in bounds), "Anchors do not admit a constant offset; a separately validated drift model is needed")
    return {"offset_min_cpu_minus_monotonic_ns": min(b[0] for b in bounds),
            "offset_max_cpu_minus_monotonic_ns": max(b[1] for b in bounds),
            "uncertainty_envelope_ns": max(b[1] for b in bounds) - min(b[0] for b in bounds),
            "constant_offset_feasible_intersection_ns": [max(b[0] for b in bounds), min(b[1] for b in bounds)],
            "anchor_offset_bounds_ns": bounds,
            "method": "Conservative envelope of all CPU-minus-monotonic bracket bounds; no midpoint fit or interpolation.",
            "assumption": "CUPTI sample and anchor CPU clocks share a continuous constant offset from CLOCK_MONOTONIC across this bounded capture. Three consistent anchors support this model; an unobserved clock jump is not independently excluded."}

def validate_samples(samples):
    previous = None
    for index, s in enumerate(samples):
        require(s["index"] == index and s["discard_first"] == (index == 0), "Sample index or first-discard integrity failed")
        start, end = s["start_cpu_ns"], s["end_cpu_ns"]
        require(isinstance(start, int) and isinstance(end, int) and end > start and (previous is None or start >= previous), "Invalid/overlapping sample timestamps")
        values = s["metric_values_bytes"]
        require(len(values) == 3 and all(math.isfinite(v) and v >= 0 for v in values), "Invalid read/write/total bytes")
        require(abs(values[0] + values[1] - values[2]) <= max(1., abs(values[2]) * 16 * math.ulp(1.)), "Read plus write differs from total")
        previous = end

def select_roi(samples, start, end, alignment):
    low, high = alignment["offset_min_cpu_minus_monotonic_ns"], alignment["offset_max_cpu_minus_monotonic_ns"]
    require(end > start, "Invalid workload ROI")
    selected = [s for s in samples if not s["discard_first"] and s["start_cpu_ns"] - high >= start and s["end_cpu_ns"] - low <= end]
    require(selected, "No complete sample interval is certainly inside ROI under clock envelope")
    covered = sum(s["end_cpu_ns"] - s["start_cpu_ns"] for s in selected)
    gaps = [b["start_cpu_ns"] - a["end_cpu_ns"] for a, b in zip(selected, selected[1:]) if b["start_cpu_ns"] > a["end_cpu_ns"]]
    values = [sum(s["metric_values_bytes"][i] for s in selected) for i in range(3)]
    first, last = selected[0], selected[-1]
    return {"sample_first_index": first["index"], "sample_last_index": last["index"], "sample_count": len(selected),
            "covered_ns": covered, "internal_gap_ns": sum(gaps), "internal_gap_count": len(gaps),
            "workload_monotonic_start_ns": start, "workload_monotonic_end_ns": end, "workload_duration_ns": end - start,
            "left_uncovered_edge_ns_bounds": [first["start_cpu_ns"] - high - start, first["start_cpu_ns"] - low - start],
            "right_uncovered_edge_ns_bounds": [end - (last["end_cpu_ns"] - low), end - (last["end_cpu_ns"] - high)],
            "uncovered_roi_ns_under_constant_offset_model": end - start - covered,
            "coverage_pct": 100 * covered / (end - start),
            "read_bytes": values[0], "write_bytes": values[1], "total_bytes": values[2],
            "read_gb_s": values[0] / covered, "write_gb_s": values[1] / covered, "total_gb_s": values[2] / covered,
            "aggregation": "Only complete intervals contained for every offset in the observed conservative envelope; byte counts are measured, no interpolation/subtraction."}

def analyze(pilot, references=REFERENCES):
    pilot = Path(pilot).resolve()
    receipt = json.loads((pilot / "pilot-receipt.json").read_text())
    require(receipt["status"] == "device_component_pilot_complete" and receipt["physical_index"] in range(6), "Pilot failed or selected excluded GPU")
    for path, expected in receipt["output_sha256"].items():
        require(sha(path) == expected, "Retained raw output changed: " + path)
    records = jsonl(pilot / "capture.jsonl")
    require(not any(x["type"] == "error" for x in records), "Capture contains an error")
    require(any(x["type"] == "sampling_disabled" and x["success"] for x in records), "Sampling disable not verified")
    configs = [x for x in records if x["type"] == "config"]
    require(len(configs) == 1 and configs[0]["num_passes"] == 1 and configs[0]["availability_verified_on_device"], "Device single-pass availability gate failed")
    decodes = [x for x in records if x["type"] == "decode"]
    require(decodes and all(d["return_code"] == 0 and d["overflow"] == 0 and d["stop_reason"] in (0, 2) for d in decodes), "Overflow, image full, decode failure or unknown stop reason")
    samples = [x for x in records if x["type"] == "sample"]
    validate_samples(samples)
    summary = next(x for x in records if x["type"] == "summary")
    require(summary["accepted_samples"] == len(samples) - 1 and summary["incomplete_trailing_samples"] == 0, "Incomplete or lost sample accounting")
    for name, index in (("read_bytes", 0), ("write_bytes", 1), ("total_bytes", 2)):
        require(sum(s["metric_values_bytes"][index] for s in samples[1:]) == summary[name], "Capture aggregate does not match raw bytes")
    require(sum(s["end_cpu_ns"] - s["start_cpu_ns"] for s in samples[1:]) == summary["covered_ns"], "Capture denominator does not match raw durations")
    raw_gaps = sum(b["start_cpu_ns"] - a["end_cpu_ns"] for a, b in zip(samples[1:], samples[2:]))
    require(raw_gaps == summary["gap_ns"], "Capture gaps do not match raw timestamps")
    require(summary["covered_dram_gb_s"] == summary["total_bytes"] / summary["covered_ns"], "Capture rate does not match raw byte/time accounting")
    alignment = clock_envelope([x for x in records if x["type"] == "clock_anchor"])
    workload = receipt["workload_done"]
    require(workload == next(x for x in jsonl(pilot / "workload.jsonl") if x["type"] == "workload_done"), "Workload receipt differs from raw ROI")
    ready = next(x for x in records if x["type"] == "ready")
    require(ready == receipt["collector_ready"] and ready["first_sample_discard"] and ready["monotonic_ns"] <= workload["start_monotonic_ns"], "First-sample guard not completed before workload")
    require(samples[0]["end_cpu_ns"] - alignment["offset_min_cpu_minus_monotonic_ns"] <= workload["start_monotonic_ns"], "Discarded first sample overlaps workload under clock uncertainty")
    roi = select_roi(samples, workload["start_monotonic_ns"], workload["end_monotonic_ns"], alignment)
    refs = json.loads(Path(references).read_text())
    model = refs["installed"]["training_gpu_models"][receipt["physical_index"]]
    official = refs["gpus"][model]["vram_gb_s"]
    chip, names = {"RTX 4090": ("ad102", ["dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum"]),
                   "RTX 5090": ("gb202", ["dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "dram__bytes.sum"])}[model]
    metrics = [x for x in records if x["type"] == "metric"]
    require(configs[0]["chip"] == chip and [x["name"] for x in metrics] == names and all(x["unit"] == "byte" and x["scope"] == "device" for x in metrics), "Architecture-specific byte metrics or units differ")
    target = next(x for x in records if x["type"] == "target")
    require(target["uuid"] == receipt["uuid"] and target["physical_index"] == receipt["physical_index"] and target["cuda_ordinal"] == 0, "Target UUID/index differs")
    require(target["trigger"] == "GPU_TIME_INTERVAL" and target["period_ns"] == 1000000 and target["append"] == "KEEP_OLDEST", "Sampling trigger or retention differs from verified protocol")
    resources = [x for x in records if x["type"] == "resources"]
    require(resources and all(len(x["cpu_affinity"]) <= 2 and x["process_thread_count"] <= 32 for x in resources), "Resource budget evidence failed")
    for x in resources:
        require(x["cpu_affinity"] == receipt["cpu_affinity"], "Collector affinity differs from controller allocation")
        require(all(set(t["affinity"]).issubset(x["cpu_affinity"]) for t in x["threads"]), "SDK thread escaped captured affinity")
    require(receipt["peak_summed_rss_bytes"] <= receipt["host_rss_bytes_max"] <= 1024**3 and receipt["final_aggregate_cpu_seconds"] <= receipt["aggregate_cpu_seconds_max"] <= 120, "Host RSS/CPU resource budget exceeded")
    require(receipt["sampling_peak_delta_mib"] * 1024**2 <= receipt["collector_extra_gpu_bytes_max"] <= 32 * 1024**2, "Sampler device memory cap exceeded")
    require(receipt["collector_exit_code"] == 0 and receipt["workload_exit_code"] == 0, "Pilot child failed")
    evidence = {str(p): sha(p) for p in pilot.iterdir() if p.is_file()}
    evidence.update({str(Path(references).resolve()): sha(references), str(Path(__file__).resolve()): sha(__file__),
                     str(Path(__file__).with_name("test_pm_byte_readout_v1.py")): sha(Path(__file__).with_name("test_pm_byte_readout_v1.py"))})
    for path, expected in receipt["source_sha256"].items():
        require(sha(path) == expected, "Captured source/tool evidence changed: " + path)
        evidence[path] = expected
    payload = workload["copy_payload_bytes"]
    require(payload == workload["copies"] * (128 * 1024**2) and workload["payload_is_dram_traffic"] is False, "Copy payload declaration changed")
    return {"schema": "pm-byte-roi-readout-v1", "label": pilot.name, "physical_index": receipt["physical_index"], "uuid": receipt["uuid"], "model": model,
            "mode": workload["mode"], "scope": "One-GPU fixed-buffer copy/idle component, device-wide memory traffic including recorded GUI contexts and collection/device bookkeeping. No pure-copy attribution or SFT training claim.",
            "baseline_graphics_pids": receipt["baseline_graphics_pids"], "clock_alignment": alignment, "roi": roi,
            "measurement": {"chip": chip, "metrics": metrics, "target": target,
                "api_versions": [x for x in records if x["type"] == "api_version"], "loaded_libraries": [x for x in records if x["type"] == "library"],
                "timestamps": "CUPTI PM CounterDataGetSampleInfo CPU timestamps in nanoseconds; SYSCLK ticks are not used as time.",
                "loaded_driver": receipt["loaded_driver"], "boot_id": receipt["boot_id"]},
            "official_reference": {"vram_gb_s": official, "roi_total_utilization_pct": 100 * roi["total_gb_s"] / official,
                "path": str(Path(references).resolve()), "sha256": sha(references), "units": "Decimal GB/s, hardware read+write traffic", "sources": refs["sources"][:3]},
            "copy_payload_comparison": {"copies": workload["copies"], "full_roi_payload_bytes": payload,
                "payload_gb_s": payload / (workload["end_monotonic_ns"] - workload["start_monotonic_ns"]),
                "hardware_selected_read_vs_full_payload_ratio": roi["read_bytes"] / payload if payload else None,
                "hardware_selected_write_vs_full_payload_ratio": roi["write_bytes"] / payload if payload else None,
                "hardware_selected_total_vs_twice_full_payload_ratio": roi["total_bytes"] / (2 * payload) if payload else None,
                "interpretation": "Different quantities/scopes: each D2D copy has a read and write, but cache/implementation, GUI/sampler traffic and excluded endpoint intervals prevent payload=DRAM assumptions."},
            "capture_integrity": {"single_pass": 1, "decode_calls": len(decodes), "overflow_count": 0, "read_plus_write_valid_for_every_sample": True,
                "capture_samples_including_discarded_first": len(samples), "outside_roi_complete_samples_excluded": len(samples) - 1 - roi["sample_count"],
                "capture_gap_ns": summary["gap_ns"], "full_capture_total_gb_s": summary["covered_dram_gb_s"], "first_sample_discarded_before_workload": True,
                "sdk_thread_count_max": max(x["process_thread_count"] for x in resources), "cpu_affinity": receipt["cpu_affinity"],
                "collector_peak_rss_bytes": max(x["peak_rss_bytes"] for x in resources), "final_aggregate_cpu_seconds": receipt["final_aggregate_cpu_seconds"],
                "peak_summed_rss_bytes": receipt["peak_summed_rss_bytes"],
                "observed_sampler_peak_memory_delta_mib": receipt["sampling_peak_delta_mib"]},
            "whole_update_dram_gb_s": None, "six_gpu_training_dram_gb_s": None,
            "limits": ["Clock-continuity/offset model is explicit; three anchors cannot exclude unobserved clock steps.", "Missing endpoint/gap bytes are unknown and are never interpolated.",
                       "No idle subtraction, no kernel replay, no per-context attribution, no training bandwidth result.", "This one workload is not proof of a universal hardware ceiling or zero sampling overhead.",
                       "Controller memory peaks are observed at roughly one-second polls; additional setup/start/guard checks passed, but sub-poll transients are not independently bounded by the readout."],
            "evidence_sha256": evidence}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.pilot)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps({"label": report["label"], "roi_gb_s": report["roi"]["total_gb_s"], "official_pct": report["official_reference"]["roi_total_utilization_pct"], "six_gpu_training_dram_gb_s": None}))
