"""Predeclared average600-second milestone over the frozen strict readout.

Retains the old all-ten-minutes criterion separately. Numerical and training
quality qualification remain independent of this measurement criterion.
"""
import argparse
import json
import math
from pathlib import Path

try:
    from . import large_sft_readout as reader
except ImportError:
    import large_sft_readout as reader

HERE = Path(__file__).resolve().parent
POLICY = HERE / "research/large_sft_mfu_20261013/milestone_measurement_policy_v2.json"
POLICY_SHA = "628268cacb627321007ed932a542974e2fdebac76552f71a6f2159ea48e6e32f"
READER_SHA = "d57d0bda55427faa5ba24afb68b6f807b7ecc7a7e2a14dac8409cc20f7018edb"


def policy_join(job):
    manifest = json.loads((Path(job) / "job.json").read_text())
    for path, wanted in ((POLICY, POLICY_SHA), (Path(reader.__file__), READER_SHA),
                         (Path(__file__), reader.sha(__file__))):
        digest = manifest["source_sha256"].get(str(path.resolve()))
        reader.require(digest == wanted and reader.sha(path) == wanted,
                       "Missing or stale prelaunch policy/reader pin: " + str(path))
        reader.require(reader.sha(Path(job) / "sources" / digest) == digest,
                       "Policy/reader retained archive changed")
    policy = json.loads((Path(job) / "sources" / POLICY_SHA).read_text())
    reader.require(policy["declared_before_new_candidate_training_and_sustained_measurements"] is True,
                   "Measurement policy was not predeclared")
    return dict(policy=str(POLICY), policy_sha256=POLICY_SHA, reader_sha256=READER_SHA,
                wrapper_sha256=reader.sha(__file__), prelaunch_source_archive_join=True)


def average_gate(report, uuids):
    """Keep every coverage gate while dropping only the all-minute threshold."""
    try:
        start, stop = (report["common600"][key] for key in ("start_ns", "end_ns"))
        bounds = report["sustained_MFU"]
        reader.require(type(start) is int and stop == start + 600_000_000_000,
                       "Exact common600 interval required")
        reader.require(bounds["whole_seconds"] == 600 and bounds["t0_monotonic"] == start / 1e9,
                       "Useful work/common600 clocks differ")
        reader.require(bounds["complete600_capture"] and bounds["records"] > 0
                       and bounds["unplaced_records"] == 0, "Incomplete or unplaced work")
        reader.require(bounds["compute_GPUs"] == bounds["reserved_GPUs"] == list(range(6)),
                       "All six hardware denominator required")
        whole = bounds["whole"]["full_six_hardware"]
        windows = bounds["windows"]
        reader.require(len(windows) == 10, "Exactly ten minute bounds required")
        for index, window in enumerate(windows):
            reader.require(window["index"] == index and window["offset_seconds"] == [60*index, 60*(index+1)],
                           "Minute useful-work clocks differ")
        for metric in [whole, *(w["full_six_hardware"] for w in windows)]:
            reader.require(metric["useful_FLOPs_upper"] is not None and
                           math.isfinite(metric["MFU_lower_pct"]) and math.isfinite(metric["useful_FLOPs_upper"])
                           and metric["useful_FLOPs_upper"] >= metric["useful_FLOPs_lower"] >= 0, "Unknown useful work")
        intervals = [(start, stop)] + [(start+i*60_000_000_000, start+(i+1)*60_000_000_000) for i in range(10)]
        energies = [report["energy600"], *report["energy_minutes"]]
        reader.require(len(energies) == 11, "All energy windows required")
        for energy, (left, right) in zip(energies, intervals):
            reader.require(energy["start_ns"] == left and energy["end_ns"] == right
                           and energy["seconds"] == (right-left)/1e9
                           and energy["boundary_brackets_complete"] and energy["joules_upper"] is not None,
                           "Energy coverage or clock join incomplete")
            reader.require([(r["gpu"], r["uuid"]) for r in energy["per_GPU"]] == list(enumerate(uuids))
                           and all(r["boundary_brackets_complete"] and r["joules_upper"] is not None for r in energy["per_GPU"]),
                           "All-six energy identity/coverage required")
        counters = report["counters"]
        reader.require(len(counters) == 6 and len(set(uuids)) == 6, "All six counters required")
        for gpu, counter in enumerate(counters):
            reader.require(counter["gpu"] == gpu and counter["UUID"] == uuids[gpu]
                           and counter["integrity_passed"], "Counter identity/integrity differs")
            alignment = counter["clock_alignment"]
            reader.require(alignment["offset_min_cpu_minus_monotonic_ns"] <= alignment["offset_max_cpu_minus_monotonic_ns"], "Counter clock envelope invalid")
            rows = counter["windows"]
            reader.require(len(rows) == 11, "Counter whole and ten minutes required")
            for index, row in enumerate(rows):
                reader.require(row["index"] == (None if index == 10 else index)
                               and row["seconds"] == (600 if index == 10 else 60)
                               and row["full_window_counter_coverage"]
                               and row["DRAM_PCIe_read_write_bytes_upper"] is not None,
                               "Counter interval coverage incomplete")
        reader.require(report["closed"] and report["source_archive_join"] and report["mode"] == "sustained"
                       and report["runtime_complete"] and report["queue_exit_code"] == 0 and not report["failures"],
                       "Runtime/source/artifact qualification failed")
        reader.require(len(report["ranks"]) == 6 and all(r["operation_records_complete"] and r["capture_complete600"] for r in report["ranks"]),
                       "Rank work coverage incomplete")
        return whole["MFU_lower_pct"] > 15, None
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        return False, str(error)


def analyze(job):
    policy = policy_join(job)
    report = reader.analyze(job)
    manifest = json.loads((Path(job) / "launch.json").read_text())
    passed, error = average_gate(report, manifest["uuids"])
    report.update(measurement_policy=policy, milestone_average15_measured=passed,
                  legacy_all_ten_minutes15_measured=report["sustained_15pct_measured"],
                  milestone_coverage_error=error, counter_clock_origin="Pinned reader counter_windows called with common600.start_ns")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reader.require(not args.output.exists(), "Retain prior readout")
    report = analyze(args.closed)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
