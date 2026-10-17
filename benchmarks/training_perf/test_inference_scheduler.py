from types import SimpleNamespace

import pytest

from benchmarks.training_perf import inference_scheduler as scheduling


class Native:
    def schedule(self, fail=False):
        if fail:
            raise RuntimeError("native failure")
        return SimpleNamespace(num_scheduled_tokens={"request": self.max_num_scheduled_tokens})


class Example(scheduling._PrefillBudget, Native):
    def __init__(self):
        self.running, self.waiting, self.skipped_waiting = [], [], []
        self.max_num_scheduled_tokens = 2048


@pytest.mark.parametrize("queue", ["running", "waiting", "skipped_waiting"])
def test_long_request_keeps_native_budget_in_every_native_queue(queue):
    scheduler = Example()
    scheduler.running.append(SimpleNamespace(num_prompt_tokens=4096))
    assert scheduler.schedule().num_scheduled_tokens == {"request": 512}
    getattr(scheduler, queue).append(SimpleNamespace(num_prompt_tokens=8192))
    assert scheduler.schedule().num_scheduled_tokens == {"request": 2048}
    assert scheduler.max_num_scheduled_tokens == 2048


def test_budget_restored_on_failure_and_never_increases_native_limit():
    scheduler = Example()
    with pytest.raises(RuntimeError, match="native failure"):
        scheduler.schedule(fail=True)
    assert scheduler.max_num_scheduled_tokens == 2048
    scheduler.max_num_scheduled_tokens = 128
    assert scheduler.schedule().num_scheduled_tokens == {"request": 128}


@pytest.mark.parametrize("asynchronous", [True, False])
def test_factory_preserves_native_async_choice(monkeypatch, asynchronous):
    selected = []
    def factory(label):
        def construct(config, **kwargs):
            selected.append((label, config, kwargs))
            return label
        return construct
    monkeypatch.setattr(scheduling, "AdaptiveAsyncScheduler", factory("async"))
    monkeypatch.setattr(scheduling, "AdaptiveSyncScheduler", factory("sync"))
    config = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=asynchronous))
    assert scheduling.AdaptivePrefillScheduler(config, block_size=32) == ("async" if asynchronous else "sync")
    assert selected[0][1:] == (config, {"block_size": 32})


def test_native_compilation_hash_and_buffers_are_unchanged():
    from vllm.config.scheduler import SchedulerConfig
    native = SchedulerConfig.default_factory(max_model_len=32768, max_num_seqs=6,
                                             max_num_batched_tokens=2048)
    adaptive = SchedulerConfig.default_factory(max_model_len=32768, max_num_seqs=6,
        max_num_batched_tokens=2048, scheduler_cls="inference_scheduler.AdaptivePrefillScheduler")
    assert native.compute_hash() == adaptive.compute_hash()


def test_audit_records_actual_short_and_long_admission_once(monkeypatch, tmp_path):
    import json
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("GEMMA_PREFILL_SCHEDULER_AUDIT", str(path))
    scheduler = Example()
    scheduler.schedule()
    scheduler.schedule()
    scheduler.running.append(SimpleNamespace(num_prompt_tokens=31488))
    scheduler.schedule()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["admission_budget"] for r in rows] == [512, 2048]
    assert all(r["scheduled_tokens"] <= r["admission_budget"] for r in rows)
