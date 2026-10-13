"""Read the closed calibrated small GRPO run; never launches GPU work."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
LABEL = "rl32k-longbench-small-sustained900-calibration-counter-v2-runtime4"
JOB = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / LABEL
RAW = Path("/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197") / LABEL / "reference.json"
SUMMARY = HERE / "rl32k_extra_models_20261012/readout_v5/gemma4_e2b_calibrated_sustained900_counter_v2_runtime4_actual/summary.json"


def source(path):
    data = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def phases(worker, start, end):
    """Partition host time; nested generation/rollout/training calls count once."""
    spans = {}
    for field in ("generation", "rollouts", "training_calls"):
        spans[field] = []
        for row in worker[field]:
            assert row["status"] == "returned"
            a = max(start, datetime.fromisoformat(row["started_UTC"]).timestamp())
            b = min(end, datetime.fromisoformat(row["closed_UTC"]).timestamp())
            if a < b:
                spans[field].append((a, b))
    edges = sorted({start, end} | {x for rows in spans.values() for pair in rows for x in pair})
    out = dict(generation=0.0, rollout_outside_generation=0.0,
               training_call_outside_rollout=0.0, outside_training_call=0.0)
    for a, b in zip(edges, edges[1:]):
        midpoint = (a + b) / 2
        membership = {key: any(x <= midpoint < y for x, y in rows) for key, rows in spans.items()}
        key = ("generation" if membership["generation"] else
               "rollout_outside_generation" if membership["rollouts"] else
               "training_call_outside_rollout" if membership["training_calls"] else
               "outside_training_call")
        out[key] += b - a
    assert abs(sum(out.values()) - (end - start)) < 1e-6
    return out


def main():
    worker = json.loads(RAW.read_text())
    summary = json.loads(SUMMARY.read_text())
    parent = json.loads((JOB / "worker/controller.json").read_text())
    queue = json.loads((JOB / "receipt.json").read_text())
    assert queue["exit_code"] == parent["exit_code"] == 0
    assert parent["passed"] and parent["owned_consumer_removed"]
    assert worker["closed"] and worker["passed"] and worker["stage"] == "complete"
    assert parent["reference_receipt_sha256"] == source(RAW)["sha256"]
    assert summary["sources"]["worker_result"]["sha256"] == source(RAW)["sha256"]
    assert summary["all_six_byte_collectors_finalized"] and summary["all_six_byte_window_full_coverage"]
    assert summary["all_six_board_energy_full_coverage"]
    assert worker["actual_global_step"] == 6 and worker["verified_genuine_GRPO_updates"] == 4
    start = datetime.fromisoformat(worker["sustained_window"]["t0_UTC"]).timestamp()
    assert worker["sustained_window"]["continuous_seconds"] == 900
    partition = phases(worker, start, start + 900)
    devices = []
    for index, counter in summary["byte_counters"]["per_gpu"].items():
        rates = {k: v["covered_interval_mean_GB_s"] for k, v in counter["metrics"].items()}
        power = summary["board_energy"]["per_gpu"][index]
        devices.append(dict(physical_gpu=int(index), **rates,
                            board_mean_W=power["covered_mean_board_power_W"],
                            board_energy_J=power["board_energy_estimate_J"]))
    mapping = worker["model_hf_device_map"]
    decoder_devices = {key: value for key, value in mapping.items() if "language_model.layers." in key}
    assert len(decoder_devices) == 35 and set(decoder_devices.values()) == {0}
    out = {
        "schema": "baseline32k_small_calibrated_phase_readout_v1",
        "closed_measurement_verified": True,
        "label": LABEL,
        "cohort": "Native small E2B/r32/31,488-token prompt/G8/three calibrated rewards; separate from official notebook and original G2 objective.",
        "window_UTC": worker["sustained_window"]["t0_UTC"],
        "window_seconds": 900,
        "actual_optimizer_calls": 6,
        "verified_effective_updates": 4,
        "verified_effective_updates_in_intersecting_ROI_cycles": 2,
        "cycle_step5_parameter_delta": "Unknown: selective full-parameter audit was not performed.",
        "host_phase_seconds": partition,
        "host_phase_percent": {key: value / 9 for key, value in partition.items()},
        "phase_scope": "UTC-clipped outer host call intervals, exclusive by priority generation then rollout then training call. Training-call remainder includes learner/scoring/synchronization and observers; it is not kernel-active time. No nested duration double count.",
        "infinite_generation_speedup_whole_window_upper_bound": 900 / (900 - partition["generation"]),
        "amdahl_scope": "Conditional bound if only measured generation host time vanishes and all other costs remain fixed; no prediction for changes affecting learner or scheduling.",
        "estimated_MFU": summary["MFU"],
        "requested900_cycle_interpolated_estimates": summary["requested_window_cycle_average_estimates"],
        "minute_MFU_qualification": "Unknown: cycle-average interpolation does not measure per-minute useful work and cannot qualify the ten-window milestone.",
        "per_GPU_measured_rates": devices,
        "bandwidth_scope": "Device-wide CUPTI byte counts; includes declared graphics. PCIe read/write are per-device metrics, not unique fabric payload or proof of host staging. Board energy includes graphics; boundary samples are prorated.",
        "decoder_placement": decoder_devices,
        "max_Torch_allocated_bytes": worker["per_device_max_Torch_allocated_bytes"],
        "max_Torch_reserved_bytes": worker["per_device_max_Torch_reserved_bytes"],
        "diagnosis": "All decoder blocks reside on GPU0; aggregate hardware throughput is dominated by one device. Low average PCIe traffic does not establish transfer latency or route correctness. A kernel trace is still required to split learner compute, memory stalls and launch overhead.",
        "next_decisions": [
            "Measure per-layer learner time/geometry and dominant kernels on retained workload before assigning arithmetic FLOPs to minute windows.",
            "Screen tensor-parallel packed projections at real shapes with direct P2P; compare saved compute time against collective cost.",
            "Evaluate group-preserving data parallel or tensor parallel placement only after verifying identical reward groups, reduction scaling and real optimizer updates.",
        ],
        "convergence_qualified": False,
        "sustained_25pct_MFU_qualified": False,
        "sources": [source(p) for p in (Path(__file__), RAW, SUMMARY, JOB / "receipt.json", JOB / "worker/controller.json", JOB / "job.json", JOB / "launch.json")],
        "GPU_runs": 0,
    }
    dest = HERE / "baseline32k-small-calibrated-phase-closed-readout-v1.json"
    assert not dest.exists(), "Retain existing evidence; use a new version."
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"path": str(dest), "phase_percent": out["host_phase_percent"],
                      "generation_only_bound": out["infinite_generation_speedup_whole_window_upper_bound"]}))


if __name__ == "__main__":
    main()
