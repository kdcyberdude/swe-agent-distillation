"""Queue-owned E2B QAT inference through concurrent official ADK task loops."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time

from gpu_queue import UUIDS
from inference_bench import write
from inference_adk_metrics_10m import observe_campaign
from inference_adk_flops import coefficients, request_flops
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS, boards, hardware, sha
from inference_adk_qat_readout import step_work


MODEL = 'gemma-4-e2b-it-qat-w4a16-ct'


def seed_compiler_cache(spec, directory):
    cache = spec.get('compile_cache')
    if not cache:
        return
    seed = Path(cache['directory'])
    if sha(seed / 'manifest.json') != cache['manifest_sha256']:
        raise ValueError('Compiler cache manifest changed')
    manifest = json.loads((seed / 'manifest.json').read_text())
    if (manifest['image_id'] != spec['image_id'] or manifest['checkpoint_config_sha256']
            != spec['checkpoint_files']['config.json']['sha256']):
        raise ValueError('Compiler cache image/checkpoint mismatch')
    for row in manifest['files']:
        relative = Path(row['relative'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe compiler cache path')
        source = seed / relative
        if source.stat().st_size != row['bytes'] or sha(source) != row['sha256']:
            raise ValueError('Compiler cache bytes changed')
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def measurement(directory, config, *, window=None):
    if window is None:
        window = json.loads((directory / 'performance/window.json').read_text())
    begin, end = window['start_monotonic'], window['end_monotonic']
    if end <= begin:
        raise ValueError('Campaign ended during warm-up; no measured interval')
    ledger = coefficients(json.loads((Path(config['model_dir']) / 'config.json').read_text()))
    starts, finishes, errors = {}, {}, []
    for path in sorted(directory.rglob('provider_calls.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['type'] == 'start':
                starts[row['call_id']] = row
            elif row['type'] == 'finish':
                finishes[row['call_id']] = row
            else:
                errors.append(row)
    lower = upper = generated = completed = prefill_tokens = 0
    # Keep minute boundaries relative to the actual measurement clock.
    minute_windows = [dict(start=begin + i * 60, end=min(begin + (i + 1) * 60, end), lower=0, upper=0)
                      for i in range(int((end - begin + 59) // 60))]
    intervals, prompts = [], []
    for call_id, call in starts.items():
        left = call['model_started_ns'] / 1e9
        finish = finishes.get(call_id)
        right = finish['finished_ns'] / 1e9 if finish else end
        if left >= end or right <= begin:
            continue
        intervals.append((max(left, begin), min(right, end)))
        prompts.append(call['prompt_tokens'])
        if finish and left >= begin and right <= end:
            usage = finish['usage']
            if usage['prompt_tokens'] != call['prompt_tokens']:
                raise ValueError('Consumed usage and tokenized prompt differ')
            cached = usage['prompt_tokens_details']['cached_tokens']
            work = request_flops(ledger, call['prompt_tokens'], cached, usage['completion_tokens'])['total']
            lower += work
            upper += work
            generated += usage['completion_tokens']
            prefill_tokens += call['prompt_tokens'] - cached
            completed += 1
        else:
            parameters = call['parameters']
            cap = parameters.get('max_completion_tokens') or parameters.get('max_tokens') or 32768
            cap = min(cap, 32768 - call['prompt_tokens'])
            work = request_flops(ledger, call['prompt_tokens'], 0, cap)['total']
            upper += work
        for minute in minute_windows:
            if left >= minute['end'] or right <= minute['start']:
                continue
            minute['upper'] += work
            if finish and left >= minute['start'] and right <= minute['end']:
                minute['lower'] += work
    active = 0.
    previous = begin
    for left, right in sorted(intervals):
        active += max(0., right - max(left, previous))
        previous = max(previous, right)
    seconds = end - begin
    peak = sum(BF16_FP32_ACCUM_TFLOPS) * 1e12
    summary = json.loads((directory / 'summary.json').read_text())
    warmup = window.get('warmup_seconds', 0)
    task_errors = summary['errors']
    if warmup:
        origin = window['campaign_start_monotonic']
        task_errors = sum(row['status'] == 'error' and origin + row['benchmark_elapsed_seconds'] >= begin
                          for row in (json.loads(line) for line in (directory / 'progress.jsonl').read_text().splitlines()))
    result = dict(model=MODEL, seconds=seconds, completed_calls=completed,
        measurement_warmup_seconds=warmup, observed_task_errors=task_errors,
        context_ceiling=32768, compaction_tokens=config['compaction_tokens'],
        adaptive_compaction=config.get('adaptive_compaction', False),
        selected_batches=config.get('selected_batches'),
        actual_prompt_min=min(prompts) if prompts else None, actual_prompt_max=max(prompts) if prompts else None,
        completed_output_tokens_per_wall_second=generated / seconds,
        completed_uncached_prefill_tokens_per_wall_second=prefill_tokens / seconds,
        one_minute_MFU_bounds=[dict(start_seconds=row['start'] - begin,
            seconds=row['end'] - row['start'],
            lower_pct=100 * row['lower'] / ((row['end'] - row['start']) * peak),
            upper_pct=100 * row['upper'] / ((row['end'] - row['start']) * peak)) for row in minute_windows],
        useful_BF16_reference_MFU_pct_lower=100 * lower / (seconds * peak),
        useful_BF16_reference_MFU_pct_upper=100 * upper / (seconds * peak),
        provider_interval_union_seconds=active,
        useful_BF16_reference_MFU_during_provider_intervals_pct_lower=100 * lower / (active * peak) if active else None,
        useful_BF16_reference_MFU_during_provider_intervals_pct_upper=100 * upper / (active * peak) if active else None,
        hardware=hardware(directory / 'performance', begin, end, UUIDS),
        power_energy=boards(directory / 'performance/boards.csv', begin, end, UUIDS), provider_errors=errors,
        scope='Useful dense-equivalent matrix work divided by six-GPU BF16/FP32-accumulate peak; '
              'not INT4 hardware utilization. In-flight work is bounded. Provider intervals include serving waits.')
    result['campaign_error'] = window.get('campaign_error')
    result['valid_600second_window'] = (not result['campaign_error']
        and seconds == 600 and completed > 0 and task_errors == 0
        and result['hardware']['all_six_DRAM_PCIe_coverage_passed']
        and result['power_energy']['min_power_coverage'] >= .995
        and all(row['error'] in ('CancelledError', 'KeyboardInterrupt')
                and row['finished_ns'] / 1e9 >= end - .1 for row in errors if row['finished_ns'] / 1e9 >= begin))
    steps = step_work(directory, begin, end)
    if steps:
        steps['valid'] &= all(header['ledger'] == ledger
            and header.get('checkpoint_config_sha256') == sha(Path(config['model_dir']) / 'config.json')
            and header['source_sha256'] == config.get('step_observer_source_sha256') for header in steps['headers'])
        result['step_work'] = steps
        result['valid_600second_window'] &= steps['valid']
    if config.get('adaptive_compaction'):
        path = Path(config['compaction_state_dir']) / 'state.json'
        result['compaction_state_before'] = config['compaction_state_before']
        result['compaction_state_after'] = json.loads(path.read_text()) if path.exists() else None
        records = [json.loads(line) for path in directory.rglob('compaction_monitor.jsonl')
                   for line in path.read_text().splitlines()]
        if warmup:
            records = [row for row in records if begin <= row['monotonic_ns'] / 1e9 <= end]
        result['observed_completed_summaries'] = sum(row['type'] == 'summary_completed' for row in records)
        result['observed_context_failures'] = sum(row['type'] == 'context_failure' for row in records)
        result['summary_stability_observed'] = result['observed_completed_summaries'] > 0 and result['observed_context_failures'] == 0
    return result


def concurrent_campaign(selected, config, directory, worker, *, clock=time.monotonic):
    start = clock()
    deadline = start + config['minutes'] * 60
    # Each lane owns a sticky replica, including actor and compaction requests.
    groups = [[] for _ in range(6)]
    for task in selected:
        rank = int.from_bytes(hashlib.sha256(task['instance_id'].encode()).digest()[:4], 'little') % 6
        groups[rank].append(task)
    batches = config.get('selected_batches', [1] * 6)
    lanes = [tasks[slot::batch] for tasks, batch in zip(groups, batches, strict=True) for slot in range(batch)]
    if config.get('replicated_lanes'):
        if not config.get('refill_tasks'):
            raise ValueError('Replicated lanes require continuous independent task restarts')
        lanes = [[dict(task, episode_key=f"{task['instance_id']}--r{rank}-lane{slot}")
                  for task in tasks[slot % len(tasks):] + tasks[:slot % len(tasks)]]
                 for slot in range(max(batches))
                 for rank, (tasks, batch) in enumerate(zip(groups, batches, strict=True))
                 if tasks and slot < batch]
    rows = []
    lock = threading.Lock()

    def lane(tasks):
        for task in itertools.cycle(tasks) if config.get('refill_tasks') else tasks:
            if deadline <= clock():
                break
            while deadline > clock():
                row = worker(task, min(deadline - clock(), config['task_minutes'] * 60))
                row['benchmark_elapsed_seconds'] = clock() - start
                row['completed_within_budget'] = row.get('status') == 'complete' and clock() <= deadline
                row['resolved_within_budget'] = row['completed_within_budget'] and bool(row.get('verification', {}).get('resolved'))
                episode = directory / 'episodes' / (task.get('episode_key') or task['instance_id'])
                monitor = episode / 'compaction_monitor.jsonl'
                failures = [json.loads(line) for line in monitor.read_text().splitlines()
                            if json.loads(line).get('type') == 'context_failure'] if monitor.exists() else []
                retry = row.get('status') == 'error' and failures and any(
                    item['next_threshold'] < item['attempted_threshold'] for item in failures)
                if retry or config.get('refill_tasks'):
                    # Restart from the original input; keep failed attempts intact.
                    archive = directory / 'prior_attempts' / (task.get('episode_key') or task['instance_id']) / str(time.time_ns())
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(episode), archive)
                    episode = archive
                row['episode_directory'] = str(episode)
                with lock:
                    rows.append(row)
                    with (directory / 'progress.jsonl').open('a') as output:
                        output.write(json.dumps(row, default=str) + '\n')
                if not retry:
                    break
            if deadline <= clock() or row.get('stopped_by_user') or row.get('stop_campaign'):
                break

    try:
        with ThreadPoolExecutor(max_workers=sum(batches)) as pool:
            futures = [pool.submit(lane, tasks) for tasks in lanes if tasks]
            for future in as_completed(futures):
                future.result()
    finally:
        seconds = min(clock() - start, config['minutes'] * 60)
        completed = sum(row['completed_within_budget'] for row in rows)
        resolved = sum(row['resolved_within_budget'] for row in rows)
        summary = dict(harness='adk', agent_profile=config['agent_profile'], model=config['model'],
            eligible_tasks=len(selected), attempted=len(rows), completed=completed, resolved=resolved,
            interrupted=sum(row.get('status') == 'interrupted' for row in rows),
            errors=sum(row.get('status') == 'error' for row in rows),
            late_results=sum(row.get('status') == 'complete' and not row['completed_within_budget'] for row in rows),
            budget_minutes=config['minutes'], measured_minutes=seconds / 60,
            completed_per_minute=completed / (seconds / 60) if seconds else 0,
            resolved_per_minute=resolved / (seconds / 60) if seconds else 0,
            budget_exhausted=clock() >= deadline, concurrent_task_lanes=sum(batches), selected_batches=batches,
            competition_context_settings=config['competition_settings'], grader='official-swegemma-0.2.11',
            refill_tasks=config.get('refill_tasks', False),
            replicated_lanes=config.get('replicated_lanes', False),
            unique_tasks_attempted=len({row['instance_id'] for row in rows}),
            workload='continuous ADK task restarts' if config.get('refill_tasks') else 'finite ADK task cohort',
            timing='Fixed-batch concurrent official ADK task loops; model startup excluded; tools and grading included')
        write(directory / 'summary.json', summary)
    return summary


def run(args, *, functional_campaign=None):
    spec = json.loads(args.spec.read_text())
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != UUIDS:
        raise ValueError('Require the queue allocation of physical GPUs0-5')
    prepared = Path(spec['prepared'])
    for name, digest in spec['prepared_sources_sha256'].items():
        if sha(prepared / name) != digest:
            raise ValueError('Prepared source changed: ' + name)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', spec['image']], text=True).strip()
    if image_id != spec['image_id']:
        raise ValueError('Prepared image changed')
    config = json.loads((prepared / 'run-config.json').read_text())
    seconds = spec.get('measurement_seconds', 600)
    warmup = spec.get('warmup_seconds', 0)
    if seconds not in (120, 600):
        raise ValueError('Require a bounded120second diagnostic or600second measurement')
    if warmup not in (0, 120, 240):
        raise ValueError('Require either no warm-up,120 or240seconds of explicit warm-up')
    if (config['model'] != MODEL or config['minutes'] * 60 != seconds + warmup or config['competition_settings']
            or config['context_length'] != 32768 or config['compaction_tokens'] != 24000
            or not config.get('adaptive_compaction')
            or (config['tensor_parallel'], config['pipeline_parallel'], config['data_parallel']) != (1, 1, 6)):
        raise ValueError('Require competition E2B QAT, adaptive24000 compaction,32K andDP6')
    batch = spec['batch_size_per_gpu']
    flags = config['vllm_extra_args']
    if type(batch) is not int or batch < 1 or int(flags[flags.index('--max-num-seqs') + 1]) != batch:
        raise ValueError('Match the requested batch size to the native per-GPU sequence limit')
    batches = spec.get('batch_sizes_per_gpu', [batch] * 6)
    if (not isinstance(batches, list) or len(batches) != 6
            or any(type(value) is not int or not 1 <= value <= batch for value in batches)):
        raise ValueError('Require six positive task batches within the native sequence limit')
    model = Path(config['model_dir'])
    for name, row in spec['checkpoint_files'].items():
        path = model / name
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Pinned QAT checkpoint changed: ' + name)
    args.output.mkdir(parents=True, exist_ok=False)
    # Probe hardware access only after exclusive GPU admission.
    from inference_adk_profile_probe import run as probe
    probe(args.output / 'hardware_admission', campaign_collector=True)
    sys.path.insert(0, str(prepared))
    module_spec = importlib.util.spec_from_file_location('qat_adk_benchmark', prepared / 'benchmark.py')
    benchmark = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(benchmark)
    benchmark.IMAGE = spec['image']
    original_docker = benchmark.docker_command
    def docker(*values):
        seed_compiler_cache(spec, values[2])
        command = original_docker(*values)
        command[command.index('CUDA_VISIBLE_DEVICES=0,1,2,3,4,5')] = 'CUDA_VISIBLE_DEVICES=' + ','.join(UUIDS)
        command[command.index('--entrypoint'):command.index('--entrypoint')] = [
            '--cpuset-cpus', ','.join(map(str, sorted(os.sched_getaffinity(0))))]
        if spec.get('step_observer'):
            command[command.index('--entrypoint'):command.index('--entrypoint')] = ['-e', 'PYTHONPATH=/reproduction']
        return command
    benchmark.docker_command = docker
    def campaign(selected, settings, directory, worker):
        write(args.output / 'campaign_location.json', dict(directory=str(directory), spec_sha256=sha(args.spec)))
        settings['selected_batches'] = batches
        settings['refill_tasks'] = spec.get('refill_tasks', False)
        settings['replicated_lanes'] = spec.get('replicated_lanes', False)
        if spec.get('step_observer'):
            observer = spec.get('step_observer_source', 'inference_adk_qat_scheduler.py')
            settings['step_observer_source_sha256'] = spec['prepared_sources_sha256'][observer]
        config['selected_batches'] = settings['selected_batches']
        write(directory / 'config.json', settings)
        stopped = threading.Event()
        def profile():
            if not stopped.wait(settings.get('measurement_warmup_seconds', 0) + 45):
                from urllib.request import Request, urlopen
                try:
                    with urlopen(Request(f"http://127.0.0.1:{settings['port']}/start_profile", method='POST'), timeout=10) as reply:
                        write(directory / 'kernel_profile_request.json', dict(status=reply.status, at=time.monotonic()))
                except Exception as error:
                    write(directory / 'kernel_profile_request.json', dict(error=str(error), at=time.monotonic()))
        thread = threading.Thread(target=profile, daemon=True) if spec.get('kernel_profile') else None
        if thread:
            thread.start()
        try:
            if functional_campaign is not None:
                return functional_campaign(settings, directory)
            return observe_campaign(concurrent_campaign, selected, settings, directory, worker, UUIDS)
        finally:
            stopped.set()
            if thread:
                thread.join(timeout=12)
    benchmark.campaign = campaign
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    write(args.output / 'provenance.json', dict(spec=spec, source_sha256=sha(Path(__file__))))
    config = benchmark.normalize(config, prepared)
    config['measurement_warmup_seconds'] = warmup
    state = Path(config['compaction_state_dir']) / 'state.json'
    config['compaction_state_before'] = json.loads(state.read_text()) if state.exists() else dict(
        threshold=config['compaction_tokens'], backoffs=0, successful_summaries=0)
    campaign_error = None
    try:
        try:
            benchmark.run(config, prepared,
                          json.loads((prepared / 'selected-tasks.json').read_text()))
        except BaseException as error:
            campaign_error = f'{type(error).__name__}: {error}'
            raise
        finally:
            if (args.output / 'campaign_location.json').exists():
                location = json.loads((args.output / 'campaign_location.json').read_text())
                try:
                    valid = False
                    if functional_campaign is None:
                        result = measurement(Path(location['directory']), config)
                        result['campaign_error'] = campaign_error
                        result['valid_600second_window'] &= campaign_error is None
                        write(args.output / 'measurement.json', result)
                        valid = result['valid_600second_window']
                    write(args.output / 'completion.json', dict(completed=campaign_error is None,
                        campaign_error=campaign_error, promoted=False, run=location['directory'],
                        valid_600second_window=valid))
                except Exception as error:
                    write(args.output / 'measurement_failure.json', dict(
                        campaign_error=campaign_error, readout_error=f'{type(error).__name__}: {error}'))
                    if campaign_error is None:
                        raise
    finally:
        if (args.output / 'campaign_location.json').exists():
            directory = Path(json.loads((args.output / 'campaign_location.json').read_text())['directory'])
            retained = Path(spec['records']) / directory.name
            retained.mkdir(parents=True, exist_ok=False)
            for name in spec['prepared_sources_sha256']:
                target = retained / 'prepared_sources' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(prepared / name, target)
            job = args.output.parent
            for name in ('job.json', 'launch.json'):
                if (job / name).exists():
                    shutil.copyfile(job / name, retained / name)
            for source in (job / 'sources').glob('*'):
                target = retained / 'source_snapshots' / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            for name in ('config.json', 'server_config.json', 'summary.json', 'progress.jsonl', 'server.log', 'vllm_native.log', 'kernel_profile_request.json'):
                if (directory / name).exists():
                    shutil.copyfile(directory / name, retained / name)
            for name in ('measurement.json', 'measurement_failure.json', 'completion.json', 'provenance.json'):
                if (args.output / name).exists():
                    shutil.copyfile(args.output / name, retained / name)
            raw = {str(p):dict(bytes=p.stat().st_size, sha256=sha(p))
                   for name in ('performance', 'batch_tuning', 'step_work', 'kernel_profile')
                   for p in (directory / name).rglob('*') if p.is_file()}
            write(retained / 'hardware_artifact_manifest.json', raw)
            for path in (directory / 'batch_tuning').glob('*.json*'):
                shutil.copyfile(path, retained / ('batch_' + path.name))
            state = Path(config['compaction_state_dir']) / 'state.json'
            if state.exists():
                shutil.copyfile(state, retained / 'compaction_state.json')
            if (directory / 'functional').exists():
                shutil.copytree(directory / 'functional', retained / 'functional')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
