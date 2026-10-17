"""Cumulative energy bounds must cover uncertainty without interpolating."""
import pytest

from benchmarks.training_perf.large_sft_readout import average_threshold_met, endpoint_intervals, energy_interval, energy_samples


def trace(entries, gpu=0, uuid="gpu0"):
    return [dict(gpu=gpu, uuid=uuid, before_ns=before, after_ns=after, millijoules=value)
            for before, after, value in entries]


def test_straddling_queries_are_excluded_from_boundary_witnesses():
    rows = trace([(90, 95, 100), (100, 110, 120), (115, 120, 150),
                  (180, 185, 250), (195, 205, 290), (210, 215, 320)])
    result = energy_interval(energy_samples(rows, ["gpu0"]), 105, 200)
    assert result["joules_lower"] == pytest.approx(0.1)
    assert result["joules_upper"] == pytest.approx(0.22)
    witnesses = result["per_GPU"][0]["witnesses"]
    assert witnesses["start_before"]["millijoules"] == 100
    assert witnesses["start_after"]["millijoules"] == 150
    assert witnesses["end_before"]["millijoules"] == 250
    assert witnesses["end_after"]["millijoules"] == 320


def test_instantaneous_boundary_queries_produce_exact_energy():
    samples = energy_samples(trace([(100, 100, 10), (200, 200, 210)]), ["gpu0"])
    result = energy_interval(samples, 100, 200)
    assert result["joules_lower"] == result["joules_upper"] == 0.2
    assert result["boundary_brackets_complete"]


def test_missing_outer_coverage_retains_earned_lower_and_unknown_upper():
    samples = energy_samples(trace([(120, 130, 50), (170, 180, 125)]), ["gpu0"])
    result = energy_interval(samples, 100, 200)
    assert result["joules_lower"] == 0.075
    assert result["joules_upper"] is None
    assert not result["boundary_brackets_complete"]


def test_queries_outside_entire_interval_cannot_create_negative_lower():
    samples = energy_samples(trace([(80, 90, 50), (210, 220, 125)]), ["gpu0"])
    result = energy_interval(samples, 100, 200)
    assert result["joules_lower"] == 0
    assert result["joules_upper"] == 0.075


def test_one_uncovered_gpu_makes_aggregate_upper_unknown():
    records = trace([(90, 90, 0), (120, 120, 10), (180, 180, 30), (210, 210, 50)])
    records += trace([(120, 120, 100), (180, 180, 160)], gpu=1, uuid="gpu1")
    result = energy_interval(energy_samples(records, ["gpu0", "gpu1"]), 100, 200)
    assert result["joules_lower"] == pytest.approx(0.08)
    assert result["joules_upper"] is None
    assert result["per_GPU"][0]["joules_upper"] == 0.05


@pytest.mark.parametrize("entries", [
    [(0, 10, 20), (20, 30, 10)],  # Counter reset.
    [(0, 20, 10), (10, 30, 20)],  # Queries overlap.
    [(20, 30, 10), (0, 10, 20)],  # Reordered trace.
    [(10, 0, 20)],
])
def test_counter_or_clock_discontinuity_rejects_the_trace(entries):
    with pytest.raises(ValueError):
        energy_samples(trace(entries), ["gpu0"])


def test_uuid_and_missing_rank_are_checked_before_bounds():
    with pytest.raises(ValueError, match="UUID"):
        energy_samples(trace([(0, 0, 0)]), ["another_gpu"])
    with pytest.raises(ValueError, match="Missing"):
        energy_samples(trace([(0, 0, 0)]), ["gpu0", "gpu1"])


def endpoint_rows():
    return [[dict(start_monotonic_seconds=start, stop_monotonic_seconds=stop)
             for start, stop in intervals] for intervals in (
                 [(1, 2), (4, 5), (8, 10), (11, 12)],
                 [(1.1, 2.1), (4.1, 5.1), (8.1, 10.1), (11.1, 12.2)])]


def test_endpoint_retains_inter_update_gaps_startup_and_energy_brackets():
    rows = trace([(0, 0, 0), (1_000_000_000, 1_000_000_000, 1000),
                  (4_000_000_000, 4_000_000_000, 4000),
                  (12_000_000_000, 12_000_000_000, 12000),
                  (13_000_000_000, 13_000_000_000, 13000)])
    report = endpoint_intervals(endpoint_rows(), dict(job_start_ns=500_000_000), energy_samples(rows, ["gpu0"]))
    measured = report["continuous_measured_trajectory"]
    whole = report["job_start_to_training_endpoint"]
    assert measured["seconds"] == pytest.approx(8.2)
    assert measured["measured_updates"] == 3
    assert measured["energy"]["joules_lower"] == 8
    assert measured["energy"]["joules_upper"] == 9
    assert whole["seconds"] == pytest.approx(11.7)
    assert whole["energy"]["joules_lower"] == 11
    assert whole["energy"]["joules_upper"] == 13


def test_historical_launch_without_start_retains_only_known_trajectory():
    report = endpoint_intervals(endpoint_rows(), {}, None)
    assert report["continuous_measured_trajectory"]["seconds"] == pytest.approx(8.2)
    assert report["continuous_measured_trajectory"]["energy"] is None
    assert report["job_start_to_training_endpoint"] is None


def test_endpoint_rejects_start_after_warmup_and_reordered_updates():
    with pytest.raises(ValueError, match="Job start"):
        endpoint_intervals(endpoint_rows(), dict(job_start_ns=2_000_000_000), None)
    rows = endpoint_rows()
    rows[0][2]["start_monotonic_seconds"] = 4.5
    with pytest.raises(ValueError, match="Ordered"):
        endpoint_intervals(rows, {}, None)


def average_bounds():
    return dict(complete600_capture=True, records=100, unplaced_records=0,
                whole=dict(full_six_hardware=dict(MFU_lower_pct=15.1, useful_FLOPs_upper=100)),
                windows=[dict(index=i, offset_seconds=[60*i, 60*(i+1)],
                              full_six_hardware=dict(MFU_lower_pct=8 if i % 2 else 22.2,
                                                     useful_FLOPs_upper=10)) for i in range(10)])


def test_average_milestone_allows_minutes_below_fifteen():
    assert average_threshold_met(average_bounds())


@pytest.mark.parametrize("fault", ["incomplete", "unplaced", "missing_minute", "wrong_minute", "unknown", "equal_threshold"])
def test_average_milestone_requires_complete_evidence_and_strict_threshold(fault):
    bounds = average_bounds()
    if fault == "incomplete":
        bounds["complete600_capture"] = False
    elif fault == "unplaced":
        bounds["unplaced_records"] = 1
    elif fault == "missing_minute":
        bounds["windows"].pop()
    elif fault == "wrong_minute":
        bounds["windows"][1]["offset_seconds"] = [0, 60]
    elif fault == "unknown":
        bounds["windows"][1]["full_six_hardware"]["useful_FLOPs_upper"] = None
    else:
        bounds["whole"]["full_six_hardware"]["MFU_lower_pct"] = 15
    assert not average_threshold_met(bounds)
