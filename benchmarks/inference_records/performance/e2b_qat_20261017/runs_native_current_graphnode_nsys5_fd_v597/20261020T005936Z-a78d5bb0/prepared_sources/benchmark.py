"""Run a prepared local comparison with one deadline shared by all tasks."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
from uuid import uuid4

from local_settings import add_options, validate


IMAGE = 'gemma-swe-official-adk-local:0.19.1'


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


def campaign(selected, c, directory, worker, *, clock=time.monotonic):
    start = clock()
    deadline = start + c['minutes'] * 60
    rows = []
    try:
        for task in selected:
            remaining = deadline - clock()
            if remaining <= 0:
                break
            result = worker(task, min(remaining, c['task_minutes'] * 60))
            result['completed_within_budget'] = result.get('status') == 'complete' and clock() <= deadline
            result['resolved_within_budget'] = result['completed_within_budget'] and bool(result.get('verification', {}).get('resolved'))
            result['benchmark_elapsed_seconds'] = clock() - start
            rows.append(result)
            with (directory / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(result, default=str) + '\n')
            print(json.dumps({'task_number': task['number'], 'instance_id': task['instance_id'],
                              'status': result.get('status'), 'resolved': result['resolved_within_budget']}), flush=True)
            if result.get('stopped_by_user'):
                break
    finally:
        elapsed = min(clock() - start, c['minutes'] * 60)
        measured_minutes = elapsed / 60
        completed = sum(row['completed_within_budget'] for row in rows)
        resolved = sum(row['resolved_within_budget'] for row in rows)
        summary = dict(harness='adk', agent_profile=c['agent_profile'], model=c['model'], eligible_tasks=len(selected),
                       attempted=len(rows), completed=completed, resolved=resolved,
                       interrupted=sum(row.get('status') == 'interrupted' for row in rows),
                       errors=sum(row.get('status') == 'error' for row in rows),
                       late_results=sum(row.get('status') == 'complete' and not row['completed_within_budget'] for row in rows),
                       budget_minutes=c['minutes'], measured_minutes=measured_minutes,
                       completed_per_minute=completed / measured_minutes if measured_minutes else 0,
                       resolved_per_minute=resolved / measured_minutes if measured_minutes else 0,
                       budget_exhausted=clock() >= deadline,
                       timing='build/server startup and final shutdown excluded; task setup, agent, grading and retention included',
                       competition_context_settings=c['competition_settings'], grader='official-swegemma-0.2.11')
        write(directory / 'summary.json', summary)
    return summary


def normalize(c, prepared=None):
    c = validate(c)
    root = Path(c['repository_root'])
    c['model_dir'] = str(Path(c['model_dir'] or root / 'models' / c['model']).resolve())
    if c.get('adaptive_compaction'):
        c['compaction_state_dir'] = str(Path(c['compaction_state_dir'] or
            Path('/alex/gemma_swe_artifacts/adk_context_monitor') / c['model'] / str(c['context_length'])).resolve())
    c['builtin_submission'] = c['submission_dir'] is None
    if c['submission_dir'] is not None:
        c['agent_profile'] = 'custom'
    elif c['agent_profile'] == 'mini-swe':
        c['submission_dir'] = (prepared or Path(__file__).resolve().parent) / 'mini-swe-submission'
    else:
        c['submission_dir'] = root / 'data/sample_submission'
    c['submission_dir'] = str(Path(c['submission_dir']).resolve())
    if not Path(c['submission_dir']).is_dir():
        raise ValueError(f"Missing ADK submission: {c['submission_dir']}")
    sys.path.insert(0, str(root / 'benchmarks'))
    from serve_model import MODELS
    profile = MODELS.get(c['model'], {})
    gemma = c['model'].startswith('gemma-4-')
    c['tool_call_parser'] = c['tool_call_parser'] or profile.get('tool_parser') or ('gemma4' if gemma else None)
    c['reasoning_parser'] = c['reasoning_parser'] or profile.get('reasoning_parser') or ('gemma4' if gemma else None)
    if c['tool_call_parser'] is None:
        raise ValueError('Supply --tool-call-parser for an unregistered model')
    config = json.loads((Path(c['model_dir']) / 'config.json').read_text())
    text = config.get('text_config', config)
    heads = text.get('num_attention_heads')
    if heads and heads % c['tensor_parallel']:
        raise ValueError(f"{heads} attention heads cannot be split over TP={c['tensor_parallel']}")
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', c['port']))
    return c


def docker_command(c, prepared, directory, name):
    root = Path(c['repository_root'])
    state = ['-v', f"{c['compaction_state_dir']}:/compaction-state"] if c.get('adaptive_compaction') else []
    return ['docker', 'run', '-d', '--name', name, '--gpus', '"device=0,1,2,3,4,5"',
            '--cpus', str(c['cpu_threads']), '--memory', f"{c['memory_gib']}g", '--shm-size', '16g',
            '-p', f"127.0.0.1:{c['port']}:8000", '-e', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
            '-e', 'TMPDIR=/kaggle/working/tmp', '-e', 'HF_HOME=/kaggle/working/cache/huggingface',
            '-e', 'VLLM_CACHE_ROOT=/kaggle/working/cache/vllm', '-e', 'TRITON_CACHE_DIR=/kaggle/working/cache/triton',
            '-e', 'CUDA_CACHE_PATH=/kaggle/working/cache/cuda',
            '-v', f'{prepared}:/reproduction:ro', '-v', f'{directory}:/kaggle/working',
            '-v', '/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2:/nsys:ro',
            '-v', f'{root / "data"}:/kaggle/input/competitions/gemma-4-developer-agent:ro',
            '-v', '/alex/gemma_swe_artifacts/models/gemma-4-e2b-it-assistant-bf16-v237:/assistant:ro',
            '-v', f"{c['model_dir']}:/model:ro", '-v', f"{c['submission_dir']}:/submission-source:ro",
            '-v', f"{c['native_pip_seed']}:/native-pip-seed:ro",
            '-v', f"{c['shared_git_seed']}:/git-seed:ro",
            *state, '--entrypoint', 'python3', IMAGE, '/reproduction/runtime.py', 'serve']


def wait_ready(c, directory, name):
    deadline = time.monotonic() + c['startup_timeout']
    while time.monotonic() < deadline:
        if (directory / 'server-ready.json').is_file():
            with urlopen(f"http://127.0.0.1:{c['port']}/health", timeout=2) as response:
                if response.status == 200:
                    return
        state = subprocess.check_output(['docker', 'inspect', '-f', '{{.State.Running}}', name], text=True).strip()
        if state != 'true':
            raise RuntimeError('Model container exited; inspect server.log')
        time.sleep(1)
    raise TimeoutError('Model startup exceeded --startup-timeout')


def episode_command(task, name, seconds):
    return ['docker', 'exec', name, 'timeout', '--signal=INT', '--kill-after=10s',
            f'{seconds}s', 'python3', '/reproduction/runtime.py', 'task', task['instance_id'],
            *(['--episode-key', task['episode_key']] if task.get('episode_key') else [])]


def stop_process(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def run_episode(c, task, directory, name, seconds):
    root = Path(c['repository_root'])
    sys.path.insert(0, str(root / 'benchmarks'))
    from retain_inference import retain_episode
    key = task.get('episode_key') or task['instance_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', key):
        raise ValueError('Episode key must be a single safe directory name')
    episode = directory / 'episodes' / key
    episode.mkdir(parents=True)
    shutil.copyfile(directory / 'server_config.json', episode / 'server_config.json')
    command = episode_command(task, name, seconds)
    started = time.monotonic()
    interrupted = False
    stopped_by_user = False
    process = None
    try:
        with (episode / 'cli_stderr.log').open('w') as log:
            process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=seconds)
                interrupted = code in (124, 137)
            except subprocess.TimeoutExpired:
                interrupted = True
                # The in-container timeout owns the worker, including its cleanup.
                try:
                    # Outlive the fork RPC's16s reply grace, including process
                    # exit/flush time. Cleanup stays outside completion credit.
                    code = process.wait(timeout=20)
                    if code not in (0, 124, 137):
                        raise RuntimeError(f'ADK worker cleanup failed with exit code{code}')
                except subprocess.TimeoutExpired:
                    stop_process(process)
                    raise RuntimeError('ADK worker did not exit after its timeout grace period')
    except KeyboardInterrupt:
        interrupted = True
        stopped_by_user = True
    finally:
        if process is not None:
            stop_process(process)
        output = episode / 'result.json'
        record = json.loads(output.read_text()) if output.is_file() else {}
        if interrupted:
            record.update(status='interrupted', error='Task/benchmark wall-clock budget exhausted')
        elif not record:
            record.update(status='error', error='Worker exited without a task result')
        record.update(model=c['model'], harness='adk', agent_profile=c['agent_profile'], instance_id=task['instance_id'],
                      task_number=task['number'], elapsed_seconds=time.monotonic() - started,
                      stopped_by_user=stopped_by_user)
        write(output, record)
        retain_episode(episode)
    return record


def run(c, prepared, selected):
    import hashlib
    if c.get('adaptive_compaction'):
        Path(c['compaction_state_dir']).mkdir(parents=True, exist_ok=True)
    root = Path(c['repository_root'])
    if hashlib.sha256((root / 'data/tasks.jsonl').read_bytes()).hexdigest() != selected['tasks_sha256']:
        raise ValueError('Task file changed since preparation; prepare a new run')
    directory = prepared / 'runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8])
    (directory / 'tmp').mkdir(parents=True)
    write(directory / 'config.json', c)
    wheelhouse = prepared / 'wheelhouse'
    wheelhouse.mkdir(exist_ok=True)
    if not c.get('prebuilt_serving_image') and not (wheelhouse / 'vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl').exists():
        subprocess.run(['kaggle', 'datasets', 'download', 'metric/gemma-4-developer-agent-wheelhouse',
                        '--unzip', '-p', str(wheelhouse)], check=True)
    if not c.get('prebuilt_serving_image'):
        subprocess.run(['docker', 'build', '-t', IMAGE, str(prepared)], check=True)
    c['serving_image_id'] = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', IMAGE], text=True).strip()
    write(directory / 'config.json', c)
    name = 'gemma-time-benchmark-' + uuid4().hex[:12]
    try:
        subprocess.run(docker_command(c, prepared, directory, name), check=True)
        wait_ready(c, directory, name)
        summary = campaign(selected['selected'], c, directory,
                           lambda task, seconds: run_episode(c, task, directory, name, seconds))
        print(json.dumps(summary, indent=2))
    finally:
        with (directory / 'server.log').open('w') as log:
            subprocess.run(['docker', 'logs', name], stdout=log, stderr=subprocess.STDOUT)
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
        if (directory / 'summary.json').exists():
            sys.path.insert(0, str(root / 'benchmarks'))
            from retain_inference import retain_episode
            summary = json.loads((directory / 'summary.json').read_text())
            for line in (directory / 'progress.jsonl').read_text().splitlines() if (directory / 'progress.jsonl').exists() else []:
                row = json.loads(line)
                episode = Path(row.get('episode_directory') or directory / 'episodes' / row['instance_id'])
                row['benchmark_summary'] = summary
                write(episode / 'result.json', row)
                retain_episode(episode)
        print(f'Artifacts: {directory}', flush=True)


def main():
    prepared = Path(__file__).resolve().parent
    base = json.loads((prepared / 'run-config.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser, base)
    parser.add_argument('--dry-run', action='store_true', help='Validate and display settings; do not build or launch')
    args = parser.parse_args()
    try:
        c = normalize(vars(args), prepared)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    selected = json.loads((prepared / 'selected-tasks.json').read_text())
    if args.dry_run:
        print(json.dumps(dict(c, eligible_tasks=len(selected['selected'])), indent=2))
        return
    run(c, prepared, selected)


if __name__ == '__main__':
    main()
