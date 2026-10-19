"""CPU regressions for the queued large SFT stopping and private runtime binding."""
from copy import deepcopy
import inspect
import json
import sys
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_run as runner


def plan(mode="pilot"):
    return dict(attention="fused", mode=mode, updates=2,
        minimum_seconds=600 if mode == "sustained" else 0,
        operation=dict(actual_tokens=[32140, 32101, 32212, 32142, 32078, 32157],
                       global_target_tokens=2027, learning_rate=1e-5, gradient_clip=1.0),
        cost=dict(worker_seconds=600, controller_seconds=660),
        GPU_UUIDs=[f"GPU-{i}" for i in range(6)])


def test_only_rank_zero_can_finish_after_both_bounds():
    original = plan("sustained")
    start = dict(monotonic_seconds=10.0)
    assert not runner.finished(original, 0, 1, dict(monotonic_seconds=700), start)
    assert not runner.finished(original, 0, 2, dict(monotonic_seconds=609.999), start)
    assert runner.finished(original, 0, 2, dict(monotonic_seconds=610), start)
    for rank in range(1, 6):
        assert not runner.finished(original, rank, 12, dict(monotonic_seconds=1000), start)
    pilot = plan()
    assert not runner.finished(pilot, 0, 0, dict(monotonic_seconds=1000), start)
    assert not runner.finished(pilot, 0, 1, dict(monotonic_seconds=1000), start)
    assert runner.finished(pilot, 0, 2, dict(monotonic_seconds=11), start)


def test_local_gradient_diagnostics_preserve_signed_raw_gradients(tmp_path):
    import torch
    parameter = torch.nn.Parameter(torch.zeros(3))
    parameter.grad = torch.tensor([-3.0, 0.0, 3.0])
    original = parameter.grad.clone()
    runner.capture_local_gradients(dict(plan=dict(capture_local_gradients=True),
        repetition=1, torch=torch, selected=[parameter], parameter_names=["query.lora_A"],
        rank=2, output=tmp_path))
    record = json.loads((tmp_path / "rank2.update1.local_gradients.json").read_text())
    assert record["parameters"][0] == pytest.approx(dict(name="query.lora_A", mean=0,
        rms=6**.5, maximum_absolute=3, nonzero_fraction=2/3))
    assert torch.equal(parameter.grad, original)


@pytest.mark.parametrize("status,expected", [
    ("Name:\tpython\nVmRSS:\t123 kB\n", 123 * 1024),
    ("Name:\tpython\nState:\tZ (zombie)\n", 0),
    (None, 0),
])
def test_process_rss_handles_exiting_workers(monkeypatch, status, expected):
    def read_text():
        if status is None:
            raise FileNotFoundError
        return status

    monkeypatch.setattr(runner, "Path", lambda path: SimpleNamespace(read_text=read_text))
    assert runner.process_rss(123) == expected


def test_energy_ready_means_all_six_initial_readings_are_flushed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(nvmlInit=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
        nvmlDeviceGetTotalEnergyConsumption=lambda handle: 1000))
    trace = runner.EnergyTrace(tmp_path, [f"GPU-{index}" for index in range(6)])
    try:
        assert trace.ready.wait(timeout=1)
        rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
        assert {row["gpu"] for row in rows} == set(range(6))
        assert all(row["before_ns"] <= row["after_ns"] for row in rows)
    finally:
        trace.close()
    assert trace.error is None


@pytest.mark.parametrize("path,value", [
    (("attention",), "math"), (("mode",), "capacity"),
    (("minimum_seconds",), 599), (("updates",), 0), (("updates",), 13),
    (("operation", "actual_tokens"), [32768]*6),
    (("operation", "global_target_tokens"), 2028),
    (("operation", "learning_rate"), 1e-4),
    (("operation", "gradient_clip"), .5),
    (("cost", "worker_seconds"), 660),
    (("cost", "controller_seconds"), 3601),
])
def test_plan_rejects_changed_workload_or_unbounded_experiment(path, value):
    candidate = deepcopy(plan("sustained"))
    target = candidate
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(AssertionError):
        runner.validate_plan(candidate)


@pytest.mark.parametrize("seconds", [1281, 1480])
def test_sustained_plan_rejects_duration_above_collector_cap(seconds):
    candidate = plan("sustained")
    candidate["cost"]["controller_seconds"] = seconds
    with pytest.raises(AssertionError, match="collector"):
        runner.validate_plan(candidate)


@pytest.mark.parametrize("mode,seconds", [("sustained", 1280), ("pilot", 3600)])
def test_plan_accepts_collector_boundary_and_collector_free_pilot(mode, seconds):
    candidate = plan(mode)
    candidate["cost"]["controller_seconds"] = seconds
    assert runner.validate_plan(candidate) is candidate


def test_private_runtime_reaches_new_lease_gate_before_framework_import(tmp_path, monkeypatch):
    candidate = plan()
    provider = object()
    events = []
    bridge = SimpleNamespace(
        validate_rank=lambda rank, world, uuids: events.append((rank, world, uuids)),
        close=lambda **kwargs: events.append(kwargs))
    retained = __import__("baseline32k-large-SFT600-observer-query600-worker-v1")
    original = retained.native.run
    original_globals = dict(original.__globals__)
    bound = runner.make_rank_run(candidate, bridge, provider)
    private = inspect.getclosurevars(bound).nonlocals["function"]
    assert bound.sft600_source_inverse_verified
    assert private is not original and private.__globals__ is not original.__globals__
    assert private.__globals__["_attention_provider"] is provider
    assert private.__globals__["_finished"] is runner.finished
    assert private.__globals__["_sft600"] is bridge
    assert "_check_rank_lease" in private.__code__.co_names
    assert "_evaluate_quality" in private.__code__.co_names
    assert "rank_leases" not in private.__code__.co_names
    assert "admission" not in private.__code__.co_names

    class ReachedLeaseGate(Exception):
        pass

    def lease(output, selected_plan):
        assert output == tmp_path and selected_plan is candidate
        raise ReachedLeaseGate

    # Stop at the new lease boundary, before the original signal alarm and
    # framework imports. Stub prctl so this test changes no process lifecycle.
    private.__globals__["_check_rank_lease"] = lease
    private.__globals__["ctypes"] = SimpleNamespace(CDLL=lambda _: SimpleNamespace(prctl=lambda *args: 0))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "6")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(candidate["GPU_UUIDs"]))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    (tmp_path / "config.json").write_text(json.dumps(dict(token="cpu-test")))
    (tmp_path / "launch.json").write_text("{}")
    with pytest.raises(ReachedLeaseGate):
        bound(candidate, tmp_path)
    assert events == [(0, 6, candidate["GPU_UUIDs"]), dict(failed=True)]
    assert json.loads((tmp_path / "rank0.boot.json").read_text())["token"] == "cpu-test"
    assert retained.native.run is original
    assert all(original.__globals__[name] is value for name, value in original_globals.items())
