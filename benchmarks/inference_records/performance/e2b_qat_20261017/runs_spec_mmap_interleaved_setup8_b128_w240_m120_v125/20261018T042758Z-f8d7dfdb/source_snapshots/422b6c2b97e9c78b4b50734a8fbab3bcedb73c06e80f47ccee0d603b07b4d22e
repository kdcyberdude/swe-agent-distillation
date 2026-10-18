import hashlib
import json
import threading
import pytest

from benchmarks.training_perf.inference_adk_qat_run import concurrent_campaign, MODEL
from benchmarks.training_perf import inference_adk_qat_run as qat


@pytest.mark.parametrize('layout', [[1]*5,[1]*7,[193]*6,[0]*6,[True]*6,'192'])
def test_invalid_heterogeneous_layout_fails_before_loading_checkpoint_or_GPU(tmp_path,monkeypatch,layout):
    from types import SimpleNamespace
    config=dict(model=MODEL,minutes=6,competition_settings=False,context_length=32768,
        compaction_tokens=24000,adaptive_compaction=True,tensor_parallel=1,pipeline_parallel=1,
        data_parallel=6,vllm_extra_args=['--max-num-seqs','192'])
    (tmp_path/'run-config.json').write_text(json.dumps(config))
    spec=dict(prepared=str(tmp_path),prepared_sources_sha256={},image='fixture',image_id='fixture-id',
        measurement_seconds=120,warmup_seconds=240,batch_size_per_gpu=192,batch_sizes_per_gpu=layout)
    path=tmp_path/'spec.json';path.write_text(json.dumps(spec))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',','.join(qat.UUIDS))
    monkeypatch.setattr(qat.subprocess,'check_output',lambda *a,**k:'fixture-id')
    with pytest.raises(ValueError,match='six positive task batches'):
        qat.run(SimpleNamespace(spec=path,output=tmp_path/'output'))


def test_parallel_adk_lanes_keep_task_affinity_and_the_shared_deadline(tmp_path):
    tasks = []
    for rank in range(6):
        for index in range(1000):
            name = f'task-{rank}-{index}'
            actual = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little') % 6
            if actual == rank:
                tasks.extend([dict(instance_id=name, number=len(tasks) + 1),
                              dict(instance_id=name + '-later', number=len(tasks) + 2)])
                break
    # The first tasks occupy all replicas together; none can start after expiry.
    barrier = threading.Barrier(6, timeout=5)
    expired = threading.Event()
    calls = []
    def worker(task, seconds):
        calls.append((task, seconds))
        barrier.wait()
        expired.set()
        return dict(status='interrupted', instance_id=task['instance_id'], elapsed_seconds=.02)
    config = dict(minutes=.0001, task_minutes=60, model=MODEL, agent_profile='mini-swe', competition_settings=True)
    summary = concurrent_campaign(tasks, config, tmp_path, worker,
                                  clock=lambda: 1. if expired.is_set() else 0.)
    assert len(calls) == 6
    assert all(0 < seconds <= .006 for _, seconds in calls)
    assert len({int.from_bytes(hashlib.sha256(t['instance_id'].encode()).digest()[:4], 'little') % 6
                for t, _ in calls}) == 6
    assert summary['budget_exhausted'] and summary['measured_minutes'] == .0001
    assert summary['attempted'] == summary['interrupted'] == 6
    assert len((tmp_path / 'progress.jsonl').read_text().splitlines()) == 6
    assert json.loads((tmp_path / 'summary.json').read_text()) == summary


def test_mfu_counts_completed_work_and_bounds_inflight_without_double_counting_time(tmp_path, monkeypatch):
    performance = tmp_path / 'performance'
    performance.mkdir()
    (performance / 'window.json').write_text(json.dumps(dict(start_monotonic=0, end_monotonic=600)))
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'summary.json').write_text('{"errors":0}')
    episode = tmp_path / 'episodes' / 'fixture'
    episode.mkdir(parents=True)
    rows = []
    for call_id, left, right in ((1, 1, 4), (2, 2, 6), (3, 599, None)):
        rows.append(dict(type='start', call_id=call_id, model_started_ns=left * 10**9,
                         prompt_tokens=100, parameters=dict(max_tokens=128)))
        if right is not None:
            rows.append(dict(type='finish', call_id=call_id, finished_ns=right * 10**9,
                usage=dict(prompt_tokens=100, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=0))))
    (episode / 'provider_calls.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    monkeypatch.setattr(qat, 'coefficients', lambda _: {})
    monkeypatch.setattr(qat, 'request_flops', lambda *args: dict(total=100))
    monkeypatch.setattr(qat, 'hardware', lambda *args: dict(all_six_DRAM_PCIe_coverage_passed=True))
    monkeypatch.setattr(qat, 'boards', lambda *args: dict(min_power_coverage=1))
    result = qat.measurement(tmp_path, dict(model_dir=str(tmp_path), compaction_tokens=24000))
    peak = sum(qat.BF16_FP32_ACCUM_TFLOPS) * 1e12
    assert result['completed_calls'] == 2
    assert result['provider_interval_union_seconds'] == 6
    assert result['useful_BF16_reference_MFU_pct_lower'] == 100 * 200 / (600 * peak)
    assert result['useful_BF16_reference_MFU_pct_upper'] == 100 * 300 / (600 * peak)
    assert result['valid_600second_window']
    assert result['completed_uncached_prefill_tokens_per_wall_second'] == 200 / 600
    assert len(result['one_minute_MFU_bounds']) == 10
    failed = dict(start_monotonic=0, end_monotonic=600, campaign_error='cleanup failed')
    assert not qat.measurement(tmp_path, dict(model_dir=str(tmp_path), compaction_tokens=24000),
                               window=failed)['valid_600second_window']
    assert result['one_minute_MFU_bounds'][0]['lower_pct'] == 100 * 200 / (60 * peak)
    assert result['one_minute_MFU_bounds'][-1]['lower_pct'] == 0
    assert result['one_minute_MFU_bounds'][-1]['upper_pct'] == 100 * 100 / (60 * peak)
    row = dict(type='error', call_id=3, finished_ns=int(600.01 * 1e9), error='KeyboardInterrupt')
    log = episode / 'provider_calls.jsonl'
    original = log.read_text()
    log.write_text(original + json.dumps(row) + '\n')
    assert qat.measurement(tmp_path, dict(model_dir=str(tmp_path), compaction_tokens=24000))['valid_600second_window']
    row['finished_ns'] = int(599.5 * 1e9)
    log.write_text(original + json.dumps(row) + '\n')
    assert not qat.measurement(tmp_path, dict(model_dir=str(tmp_path), compaction_tokens=24000))['valid_600second_window']


def test_selected_batches_allow_multiple_actual_adk_tasks_per_gpu(tmp_path):
    tasks = []
    for rank in range(6):
        count = 0
        for index in range(1000):
            name = f'batch-{rank}-{index}'
            if int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little') % 6 == rank:
                tasks.append(dict(instance_id=name, number=len(tasks) + 1))
                count += 1
                if count == 2:
                    break
    barrier = threading.Barrier(12, timeout=5)
    expired = threading.Event()
    calls = []
    def worker(task, seconds):
        calls.append(task['instance_id'])
        barrier.wait()
        expired.set()
        return dict(status='interrupted', instance_id=task['instance_id'])
    config = dict(minutes=.1, task_minutes=60, model=MODEL, agent_profile='mini-swe',
                  competition_settings=False, selected_batches=[2] * 6)
    result = concurrent_campaign(tasks, config, tmp_path, worker, clock=lambda: 10 if expired.is_set() else 0)
    assert len(calls) == result['concurrent_task_lanes'] == 12


def test_context_failure_restarts_original_task_and_retains_failed_attempt_separately(tmp_path):
    now = [0.]
    calls = []
    task = dict(instance_id='fixture', number=1)
    def worker(task, seconds):
        episode = tmp_path / 'episodes' / task['instance_id']
        assert not episode.exists()
        episode.mkdir(parents=True)
        calls.append(len(calls))
        now[0] += .01
        if len(calls) == 1:
            (episode / 'compaction_monitor.jsonl').write_text(json.dumps(dict(
                type='context_failure', attempted_threshold=24000, next_threshold=23000)) + '\n')
            return dict(status='error', instance_id='fixture')
        return dict(status='complete', instance_id='fixture')
    config = dict(minutes=1, task_minutes=60, model=MODEL, agent_profile='mini-swe', competition_settings=False)
    result = concurrent_campaign([task], config, tmp_path, worker, clock=lambda: now[0])
    rows = [json.loads(line) for line in (tmp_path / 'progress.jsonl').read_text().splitlines()]
    assert result['attempted'] == 2 and result['completed'] == 1
    assert 'prior_attempts' in rows[0]['episode_directory']
    assert (tmp_path / 'episodes/fixture').is_dir()
    assert list((tmp_path / 'prior_attempts/fixture').glob('*/compaction_monitor.jsonl'))


def test_continuous_refill_keeps_original_task_numbers_and_isolates_every_attempt(tmp_path):
    tasks = []
    for index in range(100):
        instance = f'refill-{index}'
        if int.from_bytes(hashlib.sha256(instance.encode()).digest()[:4], 'little') % 6 == 0:
            tasks.append(dict(instance_id=instance, number=100 + index))
            if len(tasks) == 2:
                break
    now = [0.]
    calls = []
    def worker(task, seconds):
        episode = tmp_path / 'episodes' / task['instance_id']
        assert not episode.exists()  # Previous output must never become a new task input.
        episode.mkdir(parents=True)
        (episode / 'agent.patch').write_text(str(len(calls)))
        calls.append(task.copy())
        now[0] += 10
        return dict(status='complete', instance_id=task['instance_id'])
    config = dict(minutes=.5, task_minutes=60, model=MODEL, agent_profile='mini-swe',
                  competition_settings=False, selected_batches=[1] * 6, refill_tasks=True)
    result = concurrent_campaign(tasks, config, tmp_path, worker, clock=lambda: now[0])
    assert calls == [tasks[0], tasks[1], tasks[0]]
    assert result['attempted'] == 3 and result['unique_tasks_attempted'] == 2
    assert result['budget_exhausted'] and result['workload'] == 'continuous ADK task restarts'
    rows = [json.loads(line) for line in (tmp_path / 'progress.jsonl').read_text().splitlines()]
    paths = [row['episode_directory'] for row in rows]
    assert len(set(paths)) == 3
    from pathlib import Path
    assert [Path(p, 'agent.patch').read_text() for p in paths] == ['0', '1', '2']


@pytest.mark.parametrize('batches', [[2] * 6, [3,3,1,1,1,3]])
def test_replicated_lanes_supply_more_sessions_than_tasks_with_separate_workspaces(tmp_path,batches):
    tasks = []
    for rank in range(6):
        for i in range(100):
            name = f'replicated-{rank}-{i}'
            if int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little') % 6 == rank:
                tasks.append(dict(instance_id=name, number=rank + 1))
                break
    barrier = threading.Barrier(12, timeout=5)
    expired = threading.Event()
    calls = []
    def worker(task, seconds):
        calls.append(task.copy())
        episode = tmp_path / 'episodes' / task['episode_key']
        episode.mkdir(parents=True)
        (episode / 'agent.patch').write_text(task['episode_key'])
        barrier.wait()
        expired.set()
        return dict(status='interrupted', instance_id=task['instance_id'], task_number=task['number'])
    config = dict(minutes=.0001, task_minutes=60, model=MODEL, agent_profile='mini-swe',
                  competition_settings=False, selected_batches=batches, refill_tasks=True, replicated_lanes=True)
    result = concurrent_campaign(tasks, config, tmp_path, worker, clock=lambda: 1 if expired.is_set() else 0)
    assert len(calls) == result['attempted'] == 12
    assert result['unique_tasks_attempted'] == 6
    assert len({r['episode_key'] for r in calls}) == 12
    assert [sum(f'--r{rank}-lane' in r['episode_key'] for r in calls) for rank in range(6)] == batches
    assert result['selected_batches']==batches and result['concurrent_task_lanes']==12
    assert all(r['number'] == next(t['number'] for t in tasks if t['instance_id'] == r['instance_id']) for r in calls)
    rows = [json.loads(line) for line in (tmp_path / 'progress.jsonl').read_text().splitlines()]
    assert len({r['episode_directory'] for r in rows}) == 12


@pytest.mark.parametrize('empty_rank', [None,4])
def test_replicated_lane_submission_interleaves_replicas_without_changing_tasks(tmp_path,monkeypatch,empty_rank):
    from concurrent.futures import Future
    batches = [3,2,1,1,1,3]
    selected,groups = [],[]
    for rank in range(6):
        tasks=[]
        for i in range(1000):
            name=f'interleave-{rank}-{i}'
            if rank != empty_rank and int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little') % 6 == rank:
                tasks.append(dict(instance_id=name,number=rank*10+len(tasks)))
                if len(tasks)==2:break
        groups.append(tasks);selected.extend(tasks)
    submitted=[]
    class Pool:
        def __init__(self,*,max_workers):assert max_workers==sum(batches)
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def submit(self,function,tasks):
            submitted.append(tasks)
            future=Future();future.set_result(None);return future
    monkeypatch.setattr(qat,'ThreadPoolExecutor',Pool)
    config=dict(minutes=1,task_minutes=60,model=MODEL,agent_profile='mini-swe',
        competition_settings=False,selected_batches=batches,refill_tasks=True,replicated_lanes=True)
    concurrent_campaign(selected,config,tmp_path,lambda *args:None,clock=lambda:0)
    expected=[]
    for slot in range(max(batches)):
        for rank,tasks in enumerate(groups):
            if tasks and slot < batches[rank]:
                rotation=slot % len(tasks)
                expected.append([dict(t,episode_key=f"{t['instance_id']}--r{rank}-lane{slot}")
                    for t in tasks[rotation:]+tasks[:rotation]])
    assert submitted==expected


@pytest.mark.parametrize('failed_cleanup', [False, True])
def test_warmup_clock_keeps_workers_running_across_the_measurement_boundary(tmp_path, monkeypatch, failed_cleanup):
    from benchmarks.training_perf import inference_adk_metrics_10m as metrics
    durations = []
    class Collector:
        def __init__(self, directory, duration):
            durations.append(duration)
        def start(self): pass
        def close(self): pass
    class Sampler:
        def __init__(self, *args): pass
        def close(self): pass
    monkeypatch.setattr(metrics, 'HardwareCollectors', Collector)
    monkeypatch.setattr(metrics, 'Sampler', Sampler)
    monkeypatch.setattr(metrics, 'ServerSamples', Sampler)
    monkeypatch.setattr(metrics, 'wait_for_samples', lambda *args: None)
    now = [1000.]
    monkeypatch.setattr(metrics.time, 'monotonic', lambda: now[0])
    def campaign(selected, config, directory, worker, clock):
        assert clock() == 1000  # Campaign deadline includes warm-up; no worker restart.
        now[0] += 720
        summary = dict(measured_minutes=12, budget_exhausted=True)
        if failed_cleanup:
            (directory / 'summary.json').write_text(json.dumps(summary))
            raise RuntimeError('worker deadline cleanup failed')
        return summary
    args = (campaign, [], dict(minutes=12, port=8000, measurement_warmup_seconds=120), tmp_path, None, [])
    if failed_cleanup:
        with pytest.raises(RuntimeError, match='deadline cleanup failed'):
            metrics.observe_campaign(*args)
    else:
        metrics.observe_campaign(*args)
    window = json.loads((tmp_path / 'performance/window.json').read_text())
    assert window['campaign_start_monotonic'] == 1000
    assert window['start_monotonic'] == 1120 and window['end_monotonic'] == 1720
    assert window['measured_seconds'] == 600 and window['campaign_seconds'] == 720
    assert durations == [780]
    assert bool(window.get('campaign_error')) == failed_cleanup


def test_warmup_failures_are_retained_but_do_not_enter_the_postwarmup_measurement(tmp_path, monkeypatch):
    (tmp_path / 'performance').mkdir()
    (tmp_path / 'performance/window.json').write_text(json.dumps(dict(
        campaign_start_monotonic=0, start_monotonic=120, end_monotonic=720, warmup_seconds=120)))
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'summary.json').write_text('{"errors":1}')
    (tmp_path / 'progress.jsonl').write_text('{"status":"error","benchmark_elapsed_seconds":50}\n')
    episode = tmp_path / 'episodes/fixture'
    episode.mkdir(parents=True)
    calls = [dict(type='start', call_id=1, model_started_ns=121 * 10**9,
                  prompt_tokens=100, parameters=dict(max_tokens=128)),
             dict(type='finish', call_id=1, finished_ns=122 * 10**9,
                  usage=dict(prompt_tokens=100, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=0))),
             dict(type='error', call_id=99, error='warmup-error', finished_ns=90 * 10**9)]
    (episode / 'provider_calls.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in calls))
    records = [dict(type='context_failure', monotonic_ns=100 * 10**9),
               dict(type='summary_completed', monotonic_ns=130 * 10**9),
               dict(type='context_failure', monotonic_ns=721 * 10**9)]
    (episode / 'compaction_monitor.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    monkeypatch.setattr(qat, 'coefficients', lambda _: {})
    monkeypatch.setattr(qat, 'request_flops', lambda *args: dict(total=100))
    monkeypatch.setattr(qat, 'hardware', lambda *args: dict(all_six_DRAM_PCIe_coverage_passed=True))
    monkeypatch.setattr(qat, 'boards', lambda *args: dict(min_power_coverage=1))
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'state.json').write_text('{"threshold":22000}')
    config = dict(model_dir=str(tmp_path), compaction_tokens=24000, adaptive_compaction=True,
                  compaction_state_dir=str(state), compaction_state_before=dict(threshold=22000))
    result = qat.measurement(tmp_path, config)
    assert result['valid_600second_window'] and result['measurement_warmup_seconds'] == 120
    assert result['observed_task_errors'] == result['observed_context_failures'] == 0
    assert result['observed_completed_summaries'] == 1
    (tmp_path / 'progress.jsonl').write_text('{"status":"error","benchmark_elapsed_seconds":150}\n')
    assert not qat.measurement(tmp_path, config)['valid_600second_window']


def test_compiler_cache_is_pinned_and_copied_into_a_private_run(tmp_path):
    seed = tmp_path / 'seed'
    source = seed / 'cache/triton/fixture.cubin'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'fixture compiler bytes')
    source.chmod(0o755)
    manifest = dict(image_id='fixture-image', checkpoint_config_sha256='fixture-config',
                    files=[dict(relative='cache/triton/fixture.cubin', bytes=source.stat().st_size, sha256=qat.sha(source))])
    (seed / 'manifest.json').write_text(json.dumps(manifest))
    spec = dict(image_id='fixture-image', checkpoint_files={'config.json': dict(sha256='fixture-config')},
                compile_cache=dict(directory=str(seed), manifest_sha256=qat.sha(seed / 'manifest.json')))
    destination = tmp_path / 'run'
    qat.seed_compiler_cache(spec, destination)
    copied = destination / 'cache/triton/fixture.cubin'
    assert copied.read_bytes() == source.read_bytes()
    assert copied.stat().st_mode & 0o777 == source.stat().st_mode & 0o777
    copied.write_bytes(b'new private cache data')
    assert source.read_bytes() == b'fixture compiler bytes'
    with pytest.raises(ValueError, match='image/checkpoint'):
        qat.seed_compiler_cache(spec | dict(image_id='different-image'), tmp_path / 'wrong')
    source.write_bytes(b'changed compiler bytes')
    with pytest.raises(ValueError, match='bytes changed'):
        qat.seed_compiler_cache(spec, tmp_path / 'bad')


def test_resource_stop_ends_refill_without_reporting_a_user_cancellation(tmp_path):
    calls = []
    def worker(task, seconds):
        calls.append(task)
        episode = tmp_path / 'episodes' / task['instance_id']
        episode.mkdir(parents=True)
        return dict(instance_id=task['instance_id'], status='interrupted', stop_campaign=True, stopped_by_user=False)
    config = dict(minutes=10, task_minutes=60, model=MODEL, agent_profile='mini-swe',
                  competition_settings=False, refill_tasks=True)
    result = concurrent_campaign([dict(instance_id='fixture', number=1)], config, tmp_path, worker, clock=lambda: 0)
    assert len(calls) == result['attempted'] == 1 and not result['budget_exhausted']
    row = json.loads((tmp_path / 'progress.jsonl').read_text())
    assert row['stop_campaign'] and not row['stopped_by_user']


def test_stopping_during_warmup_cannot_create_a_negative_measurement(tmp_path):
    (tmp_path / 'performance').mkdir()
    (tmp_path / 'performance/window.json').write_text('{"start_monotonic":120,"end_monotonic":60}')
    with pytest.raises(ValueError, match='ended during warm-up'):
        qat.measurement(tmp_path, {})
