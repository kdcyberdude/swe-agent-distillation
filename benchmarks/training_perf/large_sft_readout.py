"""Offline, closed-job readout for natural-32K large SFT experiments.

Useful work uses retained conservative event bounds. Cumulative board energy
uses query brackets, without power interpolation or assigning straddling work
uniformly to minutes. Numerical and training-quality qualification are separate.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE / "research"
PEAK_TFLOPS = (209.5, 209.5, 165.2, 165.2, 165.2, 209.5)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_retained(filename):
    spec = importlib.util.spec_from_file_location(filename[:-3], RESEARCH / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def energy_samples(records, uuids):
    """Validate ordered cumulative counters; a reset invalidates the trace."""
    samples = [[] for _ in uuids]
    for row in records:
        gpu = row["gpu"]
        require(type(gpu) is int and 0 <= gpu < len(uuids) and row["uuid"] == uuids[gpu],
                "Energy rank/UUID differs from the measured allocation")
        before, after, value = (row[key] for key in ("before_ns", "after_ns", "millijoules"))
        require(all(type(x) is int for x in (before, after, value)) and 0 <= before <= after and value >= 0,
                "Energy requires nonnegative integer cumulative mJ and monotonic query brackets")
        previous = samples[gpu][-1] if samples[gpu] else None
        require(previous is None or (previous["after_ns"] <= before and previous["millijoules"] <= value),
                "Energy counter reset or overlapping/out-of-order queries")
        samples[gpu].append(row)
    require(all(samples), "Missing a measured GPU's cumulative energy samples")
    return samples


def energy_interval(samples, start_ns, end_ns):
    require(type(start_ns) is int and type(end_ns) is int and 0 <= start_ns < end_ns,
            "Energy interval must have ordered integer monotonic boundaries")
    ranks = []
    for gpu, rows in enumerate(samples):
        # At each boundary the true counter lies between the last query wholly
        # before and the first query wholly after it. Straddling queries cannot
        # establish which side of a boundary their returned value belongs to.
        left_before = next((row for row in reversed(rows) if row["after_ns"] <= start_ns), None)
        left_after = next((row for row in rows if row["before_ns"] >= start_ns), None)
        right_before = next((row for row in reversed(rows) if row["after_ns"] <= end_ns), None)
        right_after = next((row for row in rows if row["before_ns"] >= end_ns), None)
        lower = max(0, right_before["millijoules"] - left_after["millijoules"]) / 1000 if (
            right_before is not None and left_after is not None) else 0.0
        upper = (right_after["millijoules"] - left_before["millijoules"]) / 1000 if (
            right_after is not None and left_before is not None) else None
        require(upper is None or 0 <= lower <= upper, "Contradictory cumulative energy bounds")
        ranks.append(dict(gpu=gpu, uuid=rows[0]["uuid"], joules_lower=lower, joules_upper=upper,
            boundary_brackets_complete=all(row is not None for row in
                (left_before, left_after, right_before, right_after)),
            witnesses=dict(start_before=left_before, start_after=left_after,
                           end_before=right_before, end_after=right_after)))
    seconds = (end_ns - start_ns) / 1e9
    lower = math.fsum(row["joules_lower"] for row in ranks)
    upper = None if any(row["joules_upper"] is None for row in ranks) else math.fsum(
        row["joules_upper"] for row in ranks)
    return dict(start_ns=start_ns, end_ns=end_ns, seconds=seconds, per_GPU=ranks,
        joules_lower=lower, joules_upper=upper, mean_board_watts_lower=lower / seconds,
        mean_board_watts_upper=None if upper is None else upper / seconds,
        boundary_brackets_complete=all(row["boundary_brackets_complete"] for row in ranks))


def endpoint_intervals(results, launch, samples):
    """Keep inter-update gaps and startup in their actual wall-clock intervals."""
    require(results and len({len(rows) for rows in results}) == 1 and len(results[0]) >= 2,
            "Matching nonempty measured trajectories required")
    require(all(math.isfinite(row[key]) for rows in results for row in rows
                for key in ("start_monotonic_seconds", "stop_monotonic_seconds"))
            and all(row["start_monotonic_seconds"] < row["stop_monotonic_seconds"] for rows in results for row in rows)
            and all(a["stop_monotonic_seconds"] <= b["start_monotonic_seconds"]
                    for rows in results for a, b in zip(rows, rows[1:])),
            "Ordered, finite warmup and measured update intervals required")
    start = math.floor(min(rows[1]["start_monotonic_seconds"] for rows in results)*1e9)
    stop = math.ceil(max(rows[-1]["stop_monotonic_seconds"] for rows in results)*1e9)

    def interval(begin, scope):
        return dict(start_ns=begin, end_ns=stop, seconds=(stop-begin)/1e9,
            measured_updates=len(results[0])-1,
            energy=None if samples is None else energy_interval(samples, begin, stop), scope=scope)

    measured = interval(start, "Continuous measured trajectory including every inter-update gap and rank wait; reset warmup excluded")
    job_start = launch.get("job_start_ns")
    if job_start is None:
        return dict(continuous_measured_trajectory=measured, job_start_to_training_endpoint=None,
                    job_start_to_training_endpoint_unavailable_reason="Launch has no retained pre-torchrun monotonic start")
    require(type(job_start) is int and 0 < job_start <= math.floor(
        min(rows[0]["start_monotonic_seconds"] for rows in results)*1e9),
        "Job start must precede model execution and reset warmup")
    whole = interval(job_start, "Pre-torchrun launch through the last measured update: model initialization, reset warmup, all measured updates and waits; post-training export and held-out evaluation excluded. Matched short endpoint, not convergence time")
    return dict(continuous_measured_trajectory=measured, job_start_to_training_endpoint=whole)


def validate_observer(value, native, rows, rank, plan):
    updates = len(rows) - 1
    require(updates >= plan["updates"] and native["optimizer_steps"] == updates
            and value["native_measured_updates"] == updates
            and native["raw_gathers"] == 120 * (updates + 1)
            and native["all220_LoRA_gradients"] is True and native["cleanup_complete"] is True,
            "Measured updates, all220 gradients, original gathers and cleanup must agree")
    require(native["rank"] == value["rank"] == rank and value["gpu_UUIDs"] == plan["GPU_UUIDs"]
            and value["stage"] == plan["mode"] and value["attention"] == plan["attention"]
            and not value["run_failed"] and value["query_thread_stopped"]
            and value["actual_event_completion_bounds"] is True,
            "Actual rank, attention and completed query-observer identity")
    require(rows[0]["warmup"] is True and all(not row["warmup"] and row["optimizer_step"] == update
            for update, row in enumerate(rows[1:], 1)), "Warmup reset and consecutive measured Adam updates")
    arithmetic = native["arithmetic"]
    require(arithmetic["tokens"] == plan["operation"]["actual_tokens"][rank]
            and all(row["input_tokens"] == arithmetic["tokens"] and
                    row["target_tokens"] == arithmetic["supervised_tokens"] for row in rows),
            "Useful token and supervised-target accounting changed")
    require(all(math.isfinite(row[key]) for row in rows for key in
                ("global_loss_contribution", "adapter_grad_norm", "step_seconds")),
            "Finite measured loss, gradient norm and duration")
    ingress = value["ingress"]
    require(ingress["common_start_ns"] == value["common_start_ns"] > 0
            and value["common_end_ns"] == value["common_start_ns"] + 600_000_000_000
            and ingress["GPU_UUIDs"] == plan["GPU_UUIDs"] and ingress["window_seconds"] == 600
            and ingress["attempt_id"] == plan["root_admission"]["attempt_id"],
            "Original common600 ingress join")
    handles = []
    for record in value["records"]:
        require(record["rank"] == record["gpu"] == rank and record["gpu_UUID"] == plan["GPU_UUIDs"][rank],
                "Event rank or GPU UUID mismatch")
        if record["completed"]:
            require(record["stream_join_verified"] and record["time_bounds_verified"]
                    and record["status"] == "complete_actual_query_envelopes"
                    and 0 < record["start_ns_min"] <= record["start_ns_max"]
                    and 0 < record["end_ns_min"] <= record["end_ns_max"]
                    and record["start_ns_min"] <= record["end_ns_max"]
                    and len(record["event_handles"]) == 2,
                    "Unverified event completion envelope")
            handles.extend(record["event_handles"])
    require(len(handles) == len(set(handles)), "Event handles were recycled inside a rank capture")
    if value["capture_disabled"]:
        return False
    chunks = math.ceil(arithmetic["supervised_tokens"] / 128)
    for update in range(1, updates + 1):
        records = [record for record in value["records"] if record["update"] == update]
        groups = Counter((row["unit"], row["phase"]) for row in records if row["unit"].startswith("large_native_layers_"))
        expected = Counter((f"large_native_layers_{start}_{start+3}", phase)
            for start in range(0, 60, 4) for phase in ("forward", "backward", "replay"))
        heads = Counter(row["phase"] for row in records if row["unit"] == "large_original_selected_head_chunk")
        require(groups == expected and heads == Counter(forward=chunks, backward=chunks)
                and len(records) == 45 + 2 * chunks and all(row["completed"] for row in records)
                and all(row["useful_flops"] == 0 for row in records if row["phase"] == "replay")
                and sum(row["useful_flops"] for row in records) == arithmetic["useful_model_training_flops_estimate"],
                "Original per-update useful FLOPs or forward/backward/replay coverage changed")
    require(len(value["records"]) == updates * (45 + 2 * chunks), "Unaccounted observation records")
    return True


def analyze(job):
    job = Path(job).resolve()
    output = job / "worker"
    evidence = {}

    def read(path, cap=8 * 2**20):
        require(path.is_file() and path.stat().st_size <= cap, "Missing or oversized artifact: " + str(path))
        evidence[str(path)] = sha(path)
        return json.loads(path.read_text())

    manifest, launch, receipt = (read(job / name) for name in ("job.json", "launch.json", "receipt.json"))
    require(receipt.get("exit_code") is not None and receipt.get("finished_utc"), "Closed queue job required")
    require(manifest["gpus"] == launch["gpus"] == list(range(6)) and
            launch["job_sha256"] == sha(job / "job.json") and manifest["source_sha256"] == launch["source_sha256"],
            "All-six queue source/launch join")
    for name, digest in manifest["source_sha256"].items():
        require(sha(job / "sources" / digest) == digest, "Retained source archive changed: " + name)
    inner = read(output / "launch.json")
    plan = read(job / "sources" / inner["plan_sha256"])
    require(plan["job_label"] == manifest["label"] and Path(plan["queue_directory"]).resolve() == job
            and Path(plan["artifact_directory"]).resolve() == output.resolve()
            and manifest["source_sha256"][plan["plan_path"]] == inner["plan_sha256"]
            and plan["GPU_UUIDs"] == launch["uuids"] and len(set(plan["GPU_UUIDs"])) == 6
            and all(manifest["source_sha256"].get(path) == digest for path, digest in plan["source_sha256"].items()),
            "Plan, artifact directory, UUIDs and source pins must join actual launch")
    summary = read(output / "summary.json")
    require(summary["plan_sha256"] == inner["plan_sha256"] and summary["mode"] == plan["mode"]
            and summary["attention"] == plan["attention"], "Controller summary plan identity")
    report = dict(schema="large_sft_closed_readout_v1", job=str(job), closed=True,
        mode=plan["mode"], attention=plan["attention"], queue_exit_code=receipt["exit_code"],
        source_archive_join=True, source_pin_count=len(manifest["source_sha256"]),
        controller=summary, runtime_complete=False, ranks=[], steps=[], failures=[], counters=[],
        sustained_MFU=None, energy600=None, energy_minutes=[], numerical_qualified=False,
        training_quality_qualified=False, performance_gain_qualified=False,
        sustained_15pct_measured=False, evidence_sha256=evidence)
    if receipt["exit_code"] != 0 or not summary["passed"]:
        report["failures"].append(dict(scope="runtime", error=summary.get("error", "Nonzero queue exit")))
    try:
        values, results, natives = [], [], []
        for rank in range(6):
            native = read(output / f"rank{rank}.result.json")
            rows = read(output / f"rank{rank}.json")["rows"]
            value = read(output / f"rank{rank}.SFT600-observer.json")
            complete = validate_observer(value, native, rows, rank, plan)
            values.append(value); results.append(rows); natives.append(native)
            report["ranks"].append(dict(rank=rank, updates=native["optimizer_steps"],
                useful_FLOPs_per_update=native["arithmetic"]["useful_model_training_flops_estimate"],
                operation_records_complete=complete, capture_complete600=value["capture_complete"],
                original_adapter_sha256=native["original_adapter_sha256"],
                postupdate_adapter_sha256=native["postupdate_adapter_sha256"]))
        require(len({len(rows) for rows in results}) == 1 and
                len({row["original_adapter_sha256"] for row in report["ranks"]}) == 1 and
                len({row["postupdate_adapter_sha256"] for row in report["ranks"]}) == 1 and
                sum(native["arithmetic"]["supervised_tokens"] for native in natives) == plan["operation"]["global_target_tokens"],
                "Replicated initial/final adapters, updates and global target count")
        report["runtime_complete"] = receipt["exit_code"] == 0 and summary["passed"]
        trace_path = output / "energy.jsonl"
        samples = None
        try:
            require(not summary.get("energy_capture_error") and trace_path.stat().st_size <= 64 * 2**20,
                    "Missing, failed or oversized energy capture")
            evidence[str(trace_path)] = sha(trace_path)
            with trace_path.open() as stream:
                samples = energy_samples((json.loads(line) for line in stream if line.strip()), plan["GPU_UUIDs"])
        except (ValueError, KeyError, OSError) as error:
            report["failures"].append(dict(scope="energy", error=str(error)))
        useful = sum(row["useful_FLOPs_per_update"] for row in report["ranks"])
        for index in range(1, len(results[0])):
            rows = [rank[index] for rank in results]
            start = min(row["start_monotonic_seconds"] for row in rows)
            end = max(row["stop_monotonic_seconds"] for row in rows)
            require(end > start, "Positive common update interval")
            step = dict(update=index, seconds=end-start, useful_FLOPs=useful,
                full_six_MFU_pct=100*useful/(sum(PEAK_TFLOPS)*1e12*(end-start)),
                global_loss=math.fsum(row["global_loss_contribution"] for row in rows),
                per_rank_gradient_norms=[row["adapter_grad_norm"] for row in rows],
                nonzero_LoRA_A_gradient_counts=[row["nonzero_lora_a_gradient_count"] for row in rows],
                scope="One complete update including rank waits; not a sustained600-second result")
            if samples is not None:
                step["energy"] = energy_interval(samples, math.floor(start*1e9), math.ceil(end*1e9))
            report["steps"].append(step)
        report.update(endpoint_intervals(results, inner, samples))
        clocks = {(value["common_start_ns"], value["ingress"]["common_start_UTC_ns"]) for value in values}
        require(len(clocks) == 1, "Ranks disagree on post-warmup common600 clock")
        start_ns, utc_ns = clocks.pop()
        report["common600"] = dict(start_ns=start_ns, end_ns=start_ns + 600_000_000_000)
        if plan["mode"] == "sustained":
            reader = load_retained("baseline32k-inference600-observer-v1.py")
            minute = reader.MinuteFlops(t0=start_ns/1e9,
                t0_UTC=datetime.fromtimestamp(utc_ns/1e9, timezone.utc).isoformat(),
                geometries={}, active_gpus=list(range(6)), peaks=PEAK_TFLOPS)
            for rank, value in enumerate(values):
                for row in value["records"]:
                    minute.add_work(dict(row, host_begin=row["start_ns_min"]/1e9,
                        host_completed=None if row["end_ns_max"] is None else row["end_ns_max"]/1e9),
                        useful_flops=row["useful_flops"])
                if not value["capture_complete"]:
                    ordinal = max((int(row["record_id"].rsplit(":", 1)[1]) for row in value["records"]), default=0)+1
                    minute.add_work(dict(record_id=f"{rank}:coverage:{ordinal}", gpu=rank,
                        host_begin=start_ns/1e9, host_completed=None, stream_join_verified=False,
                        time_bounds_verified=False), useful_flops=None)
            ends = [value["observed_end_ns"] for value in values]
            report["sustained_MFU"] = minute.finish(observed_end=None if None in ends else min(ends)/1e9,
                capture_complete=all(value["capture_complete"] for value in values), threshold_pct=15)
            report["sustained_MFU"]["scope"] = "Original useful SFT forward and backward matrix work; replay and padding excluded. Whole-unit straddles give bounds; all waits remain in each denominator."
            if samples is not None:
                report["energy600"] = energy_interval(samples, start_ns, start_ns+600_000_000_000)
                report["energy_minutes"] = [energy_interval(samples, start_ns+i*60_000_000_000,
                    start_ns+(i+1)*60_000_000_000) for i in range(10)]
            sys.path.insert(0, str(RESEARCH))
            counters = load_retained("baseline32k-large-SFT600-observer-query600-readout-v1.py")
            for gpu, uuid in enumerate(plan["GPU_UUIDs"]):
                try:
                    report["counters"].append(counters.counter_windows(output / "pm" / f"gpu{gpu}", gpu, uuid, start_ns))
                except (ValueError, KeyError, OSError, StopIteration, AssertionError) as error:
                    report["failures"].append(dict(scope=f"counter_gpu{gpu}", error=str(error)))
            bounds = report["sustained_MFU"]
            energy_complete = report["energy600"] is not None and report["energy600"]["boundary_brackets_complete"] and all(
                row["boundary_brackets_complete"] for row in report["energy_minutes"])
            counters_complete = len(report["counters"]) == 6 and all(window["full_window_counter_coverage"]
                for counter in report["counters"] for window in counter["windows"])
            report["sustained_15pct_measured"] = bool(report["runtime_complete"] and not report["failures"]
                and average_threshold_met(bounds) and energy_complete and counters_complete)
            report["sustained_15pct_scope"] = "600-second average lower bound strictly above 15%; all ten minute windows reported without an individual 15% requirement."
    except (ValueError, KeyError, OSError, TypeError, AssertionError) as error:
        report["failures"].append(dict(scope="artifact_join", error=str(error)))
    report["energy_scope"] = "Selected GPU boards including idle, waits and graphics; no CPU/RAM/PSU energy. Cumulative monotonic counters bounded by actual queries; missing outer brackets leave upper energy unknown."
    return report


def average_threshold_met(bounds):
    whole = bounds["whole"]["full_six_hardware"]
    windows = bounds["windows"]
    return bool(bounds["complete600_capture"] and bounds["records"] > 0
        and bounds["unplaced_records"] == 0 and whole["useful_FLOPs_upper"] is not None
        and whole["MFU_lower_pct"] > 15 and len(windows) == 10
        and all(window["index"] == index and window["offset_seconds"] == [60*index, 60*(index+1)]
                and window["full_six_hardware"]["useful_FLOPs_upper"] is not None
                for index, window in enumerate(windows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Keep prior readout receipts intact")
    report = analyze(args.closed)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("runtime_complete", "sustained_15pct_measured", "failures")}))


if __name__ == "__main__":
    main()
