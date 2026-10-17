import gzip
import json

from benchmarks.training_perf.inference_profile import analyze, intervals_summary


def test_active_union_does_not_count_concurrent_kernels_twice():
    result = intervals_summary([(4, 8), (0, 5), (1, 2), (10, 12)])
    assert result == {"span_us": 12, "active_union_us": 10, "gaps_us": [2]}


def test_profile_keeps_distinct_devices_and_discards_cpu_events(tmp_path):
    path = tmp_path / "trace.json.gz"
    with gzip.open(path, "wt") as file:
        json.dump({"traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "attention", "ts": 1, "dur": 4, "args": {"device": 0}},
            {"ph": "X", "cat": "kernel", "name": "norm", "ts": 2, "dur": 4, "args": {"device": 0}},
            {"ph": "X", "cat": "kernel", "name": "norm", "ts": 4, "dur": 4, "args": {"device": 1}},
            {"ph": "X", "cat": "cpu_op", "name": "schedule", "ts": 0, "dur": 10}]}, file)
    report = analyze(path)
    assert report["gpu_events"] == 3
    assert report["device_intervals"]["0"]["active_union_us"] == 5
    assert report["device_intervals"]["1"]["active_union_us"] == 4
