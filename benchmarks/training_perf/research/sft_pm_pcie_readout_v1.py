"""Offline selected-rank SFT PM prefix accounting; no GPU/runtime calls."""
import argparse
from datetime import datetime, timezone
import json
import math
import statistics
import pm_pcie_calibration_readout_v1 as five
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
    by = {}
    for row in records:
        by.setdefault(row["type"], []).append(row)
    pm.require(not by.get("error") and not by.get("final_timestamp_instability"), "Collector error/unstable final timestamp")
    configs = by.get("config", [])
    pm.require(len(configs) == 1 and configs[0]["num_passes"] == 1
               and configs[0]["availability_verified_on_device"], "Device single-pass availability failed")
    decodes = by.get("decode", [])
    pm.require(decodes and all(r["return_code"] == 0 and not r["overflow"] and r["stop_reason"] in (0, 2) for r in decodes)
               and decodes[-1]["stop_reason"] == 2, "Decode/overflow/complete-drain gate failed")
    begin, end = by.get("finalization_begin", []), by.get("finalization_end", [])
    pm.require(len(begin) == len(end) == 1 and begin[0]["sampling_stopped"] and begin[0]["complete_drain"]
               and begin[0]["further_decode_calls"] == 0
               and all(end[0][k] for k in ("counter_image_unchanged", "all_metric_values_match_online", "strict_final_intervals_valid")),
               "Stopped-object immutable finalization failed")
    first, last = records.index(begin[0]), records.index(end[0])
    pm.require(first < last and not any(r["type"] in ("decode", "clock_anchor") for r in records[first+1:last]),
               "Decode/clock anchor occurred during finalization")
    stability = by.get("final_timestamp_stability", [])
    pm.require([r["stage"] for r in stability] == ["before_metrics", "after_metrics"]
               and all(r["all_bit_exact"] and r["samples_requeried"] == begin[0]["completed_samples"] for r in stability),
               "ALL timestamp stability sweeps missing or changed")
    disabled = by.get("sampling_disabled", [])
    pm.require(len(disabled) == 1 and disabled[0]["success"], "Sampler disable failed")
    online, snapshots, final, samples = [by.get(key, []) for key in
        ("sample_observation", "final_timestamp_snapshot", "final_sample_before_validation", "sample")]
    count = len(samples)
    pm.require(count > 1 and begin[0]["completed_samples"] == count
               and len(online) == len(snapshots) == len(final) == count, "Every finalized sample must be retained")
    previous, covered, gaps = 0, 0, 0
    for index, (o, t, f, sample) in enumerate(zip(online, snapshots, final, samples)):
        pm.require(all(row["index"] == index for row in (o, t, f, sample)), "Sample ledger reordered or missing")
        pm.require((t["start_cpu_ns"], t["end_cpu_ns"]) == (f["start_cpu_ns"], f["end_cpu_ns"])
                   == (sample["start_cpu_ns"], sample["end_cpu_ns"]), "Final timestamp fields changed")
        pm.require(o["metric_values_bytes"] == f["metric_values_bytes"] == sample["metric_values_bytes"]
                   and f["metric_values_match_online"], "Completed metric values changed")
        pm.require(f["previous_accepted_end_cpu_ns"] == previous and sample["discard_first"] == (index == 0),
                   "Exactly whole predeclared guard0 must contribute no endpoint")
        if index == 0:
            continue  # Its invalid timestamps/bytes remain evidence, never a denominator or total.
        start, stop = sample["start_cpu_ns"], sample["end_cpu_ns"]
        values = sample["metric_values_bytes"]
        pm.require(type(start) is int and type(stop) is int and stop > start and (not previous or start >= previous)
                   and not f["nonpositive"] and not f["overlap_with_original_previous"], "Invalid post-guard interval")
        pm.require(len(values) == 3 and all(math.isfinite(v) and v >= 0 for v in values)
                   and math.isclose(values[0]+values[1], values[2], rel_tol=16*2**-52, abs_tol=1), "Invalid actual byte counters")
        covered += stop - start
        gaps += start - previous if previous else 0
        previous = stop
    summaries = by.get("summary", [])
    pm.require(len(summaries) == 1, "Missing complete counter summary")
    summary = summaries[0]
    pm.require(summary["discarded_guard_samples"] == 1 and summary["accepted_samples"] == count - 1
               and summary["incomplete_trailing_samples"] == 0 and summary["covered_ns"] == covered
               and summary["gap_ns"] == gaps, "Final strict time/ledger accounting differs")
    totals = [math.fsum(row["metric_values_bytes"][i] for row in samples[1:]) for i in range(3)]
    pm.require(totals == [summary[k] for k in ("read_bytes", "write_bytes", "total_bytes")]
               and math.isclose(summary["covered_dram_gb_s"], totals[2]/covered, rel_tol=1e-14), "Actual bytes/rate summary differs")
    return samples, summary, configs[0]


def clock_alignment(records):
    anchors = [r for r in records if r["type"] == "clock_anchor"]
    boundary_names = ("before_start", "ready_after_observed_guard", "after_stop")
    boundary = [r for r in anchors if r["name"] in boundary_names]
    pm.require([r["name"] for r in boundary] == list(boundary_names)
               and all(r["name"] in (*boundary_names, "decode_batch_before_evaluation") for r in anchors), "V5 clock anchors changed")
    alignment = pm.clock_envelope([{**r, "name": "ready_after_discarded_guard" if r["name"] == "ready_after_observed_guard" else r["name"]} for r in boundary])
    bounds, previous = [], 0
    for row in anchors:
        before, after, cpu = row["monotonic_before_ns"], row["monotonic_after_ns"], row["cupti_ns"]
        pm.require(0 < previous < before <= after if previous else 0 < before <= after, "Invalid all-anchor brackets")
        bounds.append([cpu-after, cpu-before]); previous = after
    pm.require(max(b[0] for b in bounds) <= min(b[1] for b in bounds), "ALL anchors do not admit a constant offset")
    alignment.update(offset_min_cpu_minus_monotonic_ns=min(b[0] for b in bounds),
                     offset_max_cpu_minus_monotonic_ns=max(b[1] for b in bounds),
                     uncertainty_envelope_ns=max(b[1] for b in bounds)-min(b[0] for b in bounds),
                     constant_offset_feasible_intersection_ns=[max(b[0] for b in bounds), min(b[1] for b in bounds)],
                     anchor_offset_bounds_ns=bounds, raw_boundary_anchor_names=list(boundary_names),
                     observed_anchor_count=len(anchors), method="Conservative envelope of ALL observed CUPTI CPU-minus-monotonic bracket bounds; no midpoint fit or interpolation.")
    return alignment


def prefix_roi(samples, window, alignment):
    roi = pm.select_roi(samples, window["certain_start_ns"], window["certain_end_ns"], alignment)
    roi.update(whole_update_bytes=None, uncaptured_remainder_bytes=None,
               uncaptured_remainder_dram_gb_s=None, whole_update_dram_gb_s=None,
               scope="Actual device-wide read+write bytes during contained samples of the selected rank update prefix; denominator is covered intervals only.")
    return roi


def analyze_base(job):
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
    samples = five.validate_raw_five(records)
    _, summary, counter_config = capture_integrity(five.projected_dram(records))
    pm.require(summary == receipt["counter_summary"], "Controller counter summary differs from raw")
    alignment = clock_alignment(records)
    pm.require(pm.sha(capture / "counter-image-before-final.bin") == pm.sha(capture / "counter-image.bin"), "Immutable image bytes changed")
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
    pm.require(ready["guard_completed_samples"] > 0, "Initial observed guard missing before rank release")
    # Guard0's malformed converted endpoints are retained and wholly excluded.
    # Ready-before-start proves release ordering; guard timestamps are not fitted.

    roi = prefix_roi(samples, window, alignment)
    target = next(r for r in records if r["type"] == "target")
    metrics = [r for r in records if r["type"] == "metric"]
    pm.require(counter_config["chip"] == "ad102" and [r["name"] for r in metrics]
               == five.METRICS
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
               and receipt["sampling_seconds_max"] <= 60, "Controller CPU/RSS/sampling budget exceeded")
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
                 HERE / "pm-sft-pcie-v1-cpu-admission.json"):
        evidence[str(path.resolve())] = pm.sha(path)
    return {"schema": "sft_pm_pcie_bounded_update_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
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
                "timestamp_units": "Stopped-object CUPTI sample CPU nanoseconds; SYSCLK/rawGPU ticks are not treated as phase time",
                "final_timestamp_stability": [r for r in records if r["type"] == "final_timestamp_stability"],
                "discarded_guard0_evidence": next(r for r in records if r["type"] == "final_sample_before_validation" and r["index"] == 0),
                "online_overlap_observations": sum(bool(r["overlap_with_original_previous"]) for r in records if r["type"] == "sample_observation"),
                "whole_guard_samples_discarded": 1,
                "boot_id": receipt["boot_id"], "loaded_driver": receipt["loaded_driver"]},
            "owners": {"baseline_graphics_pids": receipt["baseline_graphics_pids"],
                       "declared_native_training_pids": receipt["native_training_pids"], "attribution": "Device-wide; GUI/native context activity is included, not isolated per process."},
            "resource_evidence": {key: receipt[key] for key in ("collection_cpu_cores", "trainer_cpu_cores",
                "peak_collection_rss_bytes", "peak_collection_cpu_seconds", "peak_summed_native_training_rss_bytes",
                "native_training_rss_bytes_max", "profiler_memory_accounting", "peak_observed_native_plus_profiler_memory_mib")},
            "whole_update_bytes": None, "whole_update_dram_gb_s": None, "six_gpu_training_dram_gb_s": None,
            "limits": ["Exactly whole guard0 is discarded before endpoint/time/byte totals; every later finalized sample is strict and accepted exactly once. Online overlaps are retained observations, not mixed-epoch aggregates.", "Only contained complete intervals are counted; uncovered edges/gaps/remainder bytes and rates are unknown even when the capture spans both update boundaries.",
                "ALL observed boundary/decode anchors support the explicit constant-offset clock model; unobserved clock jumps or a distinct PM sample clock mapping are not independently excluded.",
                "No replay, idle subtraction, interpolation, whole-update extrapolation or per-context attribution.",
                "Paused ready-time sampler allocation delta is bounded; later native activation/optimizer growth is recorded separately.",
                "Observed RSS/CPU/memory polling is not a hard cgroup or continuous GPU-memory peak guarantee.",
                "Profiled training timings are excluded from throughput improvement curves; no unprofiled sampling-overhead or quality claim."],
            "evidence_sha256": evidence}


def contained_five(samples, window, alignment):
    low = alignment['offset_min_cpu_minus_monotonic_ns']
    high = alignment['offset_max_cpu_minus_monotonic_ns']
    start, end = window['certain_start_ns'], window['certain_end_ns']
    selected = [row for row in samples[1:]
                if row['start_cpu_ns'] - high >= start and row['end_cpu_ns'] - low <= end]
    pm.require(selected and end > start, 'No positive certainly-contained scope')
    covered = sum(row['end_cpu_ns'] - row['start_cpu_ns'] for row in selected)
    gaps = sum(b['start_cpu_ns'] - a['end_cpu_ns'] for a, b in zip(selected, selected[1:]))
    counts = [math.fsum(row['metric_values_bytes'][i] for row in selected) for i in range(5)]
    pm.require(covered <= end - start, 'Contained time exceeds scope')
    bins = {}
    for name, column, thresholds in [('dram_GB_s', 2, [1, 10, 100, 504]),
                                      ('pcie_read_GB_s', 3, [.1, 1, 10, 25]),
                                      ('pcie_write_GB_s', 4, [.1, 1, 10, 25])]:
        rates = [row['metric_values_bytes'][column] / (row['end_cpu_ns'] - row['start_cpu_ns']) for row in selected]
        bins[name] = {'minimum': min(rates), 'median_sample_rate': statistics.median(rates),
                      'maximum': max(rates), 'time_pct_at_or_above': {
                          str(threshold): 100 * sum(row['end_cpu_ns'] - row['start_cpu_ns']
                              for row, rate in zip(selected, rates) if rate >= threshold) / covered
                          for threshold in thresholds},
                      'scope': 'Device-wide complete sample intervals; low traffic does not establish SM idleness or a kernel roof.'}
    return {'certain_scope_ns': end - start, 'covered_ns': covered,
            'coverage_pct_of_certain_scope': 100 * covered / (end - start),
            'uncovered_certain_scope_ns': end - start - covered, 'gap_ns': gaps,
            'complete_sample_count': len(selected), 'first_index': selected[0]['index'],
            'last_index': selected[-1]['index'], 'metric_counts_bytes': dict(zip(five.METRICS, counts)),
            'dram_read_GB_s': counts[0] / covered, 'dram_write_GB_s': counts[1] / covered,
            'dram_read_write_GB_s': counts[2] / covered, 'pcie_read_GB_s': counts[3] / covered,
            'pcie_write_GB_s': counts[4] / covered, 'pcie_read_write_sum_GB_s': (counts[3] + counts[4]) / covered,
            'counter_distribution': bins,
            'whole_scope_bytes': None, 'uncovered_scope_bytes': None,
            'scope': 'Actual five counters divided by certainly-contained accepted interval time; no edge apportionment or extrapolation.'}


def phase_windows(events, token, rank, expected_pairs):
    names = ['forward_start', 'forward_end', 'backward_start', 'backward_end']
    pm.require(len(events) == 4 * expected_pairs and expected_pairs > 0, 'Missing FW/BW snapshot phase brackets')
    result = []
    for index in range(expected_pairs):
        group = events[index * 4:(index + 1) * 4]
        pm.require([row['event'] for row in group] == names
                   and all(row['token'] == token and row['rank'] == rank for row in group), 'Phase ledger/token/order changed')
        for phase, start, stop in [('forward', group[0], group[1]), ('backward', group[2], group[3])]:
            result.append({'phase': phase, 'example_index_on_rank': index, 'window': rank_window(start, stop)})
    return result


def analyze(job):
    job = Path(job).resolve()
    report = analyze_base(job)
    worker, capture = job / 'worker', job / 'worker/pm'
    receipt, result, config = [read(path) for path in (capture / 'receipt.json', worker / 'result.json', worker / 'pm_sync/config.json')]
    pm.require(result['native_prepared_cache'] == 'gpu_only' and result['native_host_input_cache'] == 'layer'
               and result['softmax'] == 'torch' and result['activation_storage'] == 'cpu'
               and not result['trajectory'] and not result['full_adapter_export'], 'Qualified fixed native hostcache recipe changed')
    records = pm.jsonl(capture / 'capture.jsonl')
    samples = five.validate_raw_five(records)
    window, alignment = report['rank_boundary_window'], report['clock_alignment']
    report['covered_update'] = contained_five(samples, window, alignment)
    rank = report['selected_rank']
    selected_result = next(row for row in result['per_rank'] if row['rank'] == rank)
    measured = next(row for row in selected_result['rows'] if row['repetition'] == receipt['repetition'])
    pm.require(measured['optimizer_step'] == 1 and not measured['profiled']
               and measured['nonzero_lora_a_gradient_count'] == 0
               and math.isfinite(measured['adapter_grad_norm']) and measured['adapter_grad_norm'] > 0, 'Fixed reset update or finite gradient gate changed')
    observation = measured['native_prepared_cache_observation']
    pm.require(observation['CPU_prepared_bytes'] == observation['CPU_peak_prepared_bytes'] == 0
               and observation['CPU_input_peak_layout_bytes'] <= 306561024
               and observation['CPU_input_layout_cache_enabled'], 'Qualified cache/mirror bounds changed')
    expected = len(measured['phase_energy']['forward'])
    pm.require(expected == len(measured['phase_energy']['backward']), 'FW/BW example ownership differs')
    events = pm.jsonl(worker / f'pm_sync/rank{rank}.phases.jsonl')
    phases = phase_windows(events, config['token'], rank, expected)
    report['phases'] = [{**row, 'counters': contained_five(samples, row['window'], alignment)} for row in phases]
    rates = pm.jsonl(capture / 'nvml-pcie.jsonl')
    pm.require(rates and all(row['uuid'] == report['uuid'] and row['rx_KB_s'] >= 0 and row['tx_KB_s'] >= 0
               and row['monotonic_before_ns'] <= row['monotonic_after_ns'] for row in rates), 'Independent NVML rate ledger missing/invalid')
    contained = [row for row in rates if row['monotonic_before_ns'] >= window['certain_start_ns']
                 and row['monotonic_after_ns'] <= window['certain_end_ns']]
    report['NVML_observations'] = {'total_observations': len(rates), 'query_brackets_contained_in_update': len(contained),
        'median_RX_KB_s': statistics.median(row['rx_KB_s'] for row in contained) if contained else None,
        'median_TX_KB_s': statistics.median(row['tx_KB_s'] for row in contained) if contained else None,
        'negotiated_generation_width_observations': sorted({(row['negotiated_generation'], row['negotiated_width']) for row in rates}),
        'integrated_bytes': None, 'scope': 'Sequential20ms driver-rate windows; query brackets do not reveal actual window endpoints.'}
    report['selected_rank_native_update'] = measured
    report['whole_training_pcie_gb_s'] = None
    report['six_gpu_training_pcie_gb_s'] = None
    report['PCIe_wire_bytes'] = None
    report['pcie_physical_link_utilization_pct'] = None
    report['limits'].extend(['PCIe read/write direction was calibrated by separate H2D/D2H pilot; counts are512B-granularity device counters and showed about1.125times payload in bulk. No factor correction, wire-byte equality or idle subtraction.',
        'FW/BW windows bracket existing synchronized snapshots. Gradient validation, optimizer and final-rank wait have no separate absolute boundaries; no precise subphase ownership is inferred.',
        'No Torch profiler is active; these counters cannot independently attribute traffic to NCCL, a CPU copy, an individual projection, riser cable or endpoint.',
        'All six-GPU and whole-update byte/rate fields remainnull because fractional update edges are not measured.'])
    for path in (Path(__file__), Path(five.__file__), capture / 'nvml-pcie.jsonl', worker / f'pm_sync/rank{rank}.phases.jsonl'):
        report['evidence_sha256'][str(path)] = pm.sha(path)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.job)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False); out.write('\n')
    print(json.dumps({'status': 'strict_contained_actual_update_counters', 'covered_update': report['covered_update'],
                      'whole_training_pcie_gb_s': None, 'whole_update_dram_gb_s': None}))
