"""Time accounting, supported ADK profiles and dispatch without GPU execution."""

import importlib.util
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parents[1] / 'official_adk'
sys.path.insert(0, str(HERE))
from local_settings import DEFAULTS, validate

spec = importlib.util.spec_from_file_location('official_time_benchmark', HERE / 'benchmark.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class Clock:
    def __init__(self):
        self.now = 0
    def __call__(self):
        return self.now


def test_campaign_shares_one_deadline_and_never_starts_after_expiry(tmp_path):
    clock = Clock()
    tasks = [{'number': i, 'instance_id': str(i)} for i in range(1, 130)]
    allowances = []
    def worker(task, seconds):
        allowances.append(seconds)
        clock.now += min(40, seconds)
        return {'status': 'complete', 'verification': {'resolved': task['number'] == 1}}
    result = benchmark.campaign(tasks, DEFAULTS | {'minutes': 1}, tmp_path, worker, clock=clock)
    assert allowances == [60, 20]
    assert result['eligible_tasks'] == 129
    assert result['attempted'] == result['completed'] == 2
    assert result['resolved'] == result['resolved_per_minute'] == 1
    assert result['budget_exhausted'] is True
    assert json.loads((tmp_path / 'summary.json').read_text()) == result


def test_late_grading_is_retained_but_never_credited(tmp_path):
    clock = Clock()
    def worker(task, seconds):
        clock.now = 65  # Includes a five-second timeout cleanup grace period.
        return {'status': 'complete', 'verification': {'resolved': True}, 'partial_evidence': 'preserved'}
    result = benchmark.campaign([{'number': 1, 'instance_id': 'one'}], DEFAULTS | {'minutes': 1},
                                tmp_path, worker, clock=clock)
    assert result['completed'] == result['resolved'] == 0
    assert result['measured_minutes'] == 1
    assert result['late_results'] == 1
    row = json.loads((tmp_path / 'progress.jsonl').read_text())
    assert row['verification']['resolved'] is True
    assert row['resolved_within_budget'] is False
    assert row['partial_evidence'] == 'preserved'


def test_task_cap_and_user_stop_do_not_discard_attempt(tmp_path):
    clock = Clock()
    def worker(task, seconds):
        assert seconds == 30
        clock.now += 12
        return {'status': 'interrupted', 'stopped_by_user': True}
    result = benchmark.campaign([{'number': n, 'instance_id': str(n)} for n in (1, 2)],
        DEFAULTS | {'minutes': 5, 'task_minutes': .5}, tmp_path, worker, clock=clock)
    assert result['attempted'] == result['interrupted'] == 1
    assert result['budget_exhausted'] is False


def test_prebuilt_serving_image_skips_download_build_and_still_cleans_up(tmp_path, monkeypatch):
    import hashlib
    root = tmp_path / 'repo'
    (root / 'data').mkdir(parents=True)
    tasks = root / 'data/tasks.jsonl'
    tasks.write_text('[]\n')
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    commands = []
    monkeypatch.setattr(benchmark.subprocess, 'run', lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(benchmark.subprocess, 'check_output', lambda *args, **kwargs: 'sha256:fixed\n')
    monkeypatch.setattr(benchmark, 'docker_command', lambda *args: ['docker', 'run', 'owned'])
    monkeypatch.setattr(benchmark, 'wait_ready', lambda *args: None)
    monkeypatch.setitem(sys.modules, 'retain_inference', SimpleNamespace(retain_episode=lambda *args: None))
    def campaign(selected, config, directory, worker):
        assert config['serving_image_id'] == 'sha256:fixed'
        benchmark.write(directory / 'summary.json', {'completed': 0})
        return {'completed': 0}
    monkeypatch.setattr(benchmark, 'campaign', campaign)
    benchmark.run(DEFAULTS | {'repository_root': str(root), 'prebuilt_serving_image': True}, prepared,
        {'tasks_sha256': hashlib.sha256(tasks.read_bytes()).hexdigest(), 'selected': []})
    assert commands[0] == ['docker', 'run', 'owned']
    assert not any(command[0] == 'kaggle' or command[:2] == ['docker', 'build'] for command in commands)
    assert commands[-1][:3] == ['docker', 'rm', '-f']


def test_default_is_pi_profile_with_organizer_context_settings():
    c = validate(DEFAULTS)
    assert c['agent_profile'] == 'pi'
    assert c['competition_settings'] is True
    assert c['compaction_tokens'] == 14336


@pytest.mark.parametrize('profile', ['pi', 'starter', 'mini-swe'])
def test_profiles_share_adk_and_approved_local_default(profile):
    c = validate(DEFAULTS | {'agent_profile': profile, 'competition_settings': False})
    assert c['harness'] == 'adk'
    assert c['agent_profile'] == profile
    assert c['compaction_tokens'] == 24576
    assert c['max_tool_calls'] == 200
    assert c['max_turns'] == 800


def test_competition_context_settings_are_explicit_and_not_silently_overridden():
    c = validate(DEFAULTS | {'competition_settings': True})
    assert c['compaction_tokens'] == 14336
    assert c['context_length'] == 32768
    for overrides in ({'compaction_tokens': 24576}, {'context_length': 65536}, {'no_compaction': True}):
        with pytest.raises(ValueError, match='organizer context'):
            validate(DEFAULTS | {'competition_settings': True} | overrides)
    with pytest.raises(ValueError, match='permitted Gemma'):
        validate(DEFAULTS | {'competition_settings': True, 'model': 'unregistered-model'})


@pytest.mark.parametrize('context,threshold', [
    (32768, 24576), (65536, 52428), (131072, 104857),
    (184320, 147456), (225280, 180224), (262144, 209715),
])
def test_local_compaction_scales_with_context_and_preserves_explicit_override(context, threshold):
    local = DEFAULTS | {'competition_settings': False}
    assert validate(local | {'context_length': context})['compaction_tokens'] == threshold
    assert validate(local | {'context_length': context, 'compaction_tokens': 20000})['compaction_tokens'] == 20000


@pytest.mark.parametrize('overrides', [
    {'minutes': 0}, {'minutes': float('nan')}, {'task_minutes': -1},
    {'tensor_parallel': 6, 'pipeline_parallel': 3}, {'compaction_tokens': 32768},
    {'data_parallel': 0}, {'data_parallel': 2},
    {'compaction_overlap': 15}, {'compaction_retain_events': 0}, {'port': 0},
    {'agent_profile': 'custom'}, {'agent_profile': 'unregistered'},
    {'harness': 'codex', 'compaction_tokens': 16000},
    {'harness': 'live-swe-agent', 'temperature': .2},
    {'harness': 'pi', 'no_compaction': True},
    {'harness': 'mini-swe-agent', 'thinking_budget': 1000},
    {'harness': 'adk', 'max_turns': 0},
])
def test_unsupported_or_invalid_overrides_fail_before_launch(overrides):
    with pytest.raises(ValueError):
        validate(DEFAULTS | overrides)


def test_e2b_replicas_use_the_same_six_gpu_contract():
    config = validate(DEFAULTS | dict(tensor_parallel=1, pipeline_parallel=1, data_parallel=6))
    assert config['data_parallel'] == 6 and config['context_length'] == 32768
    with pytest.raises(ValueError, match='exactly GPUs'):
        validate(config | dict(data_parallel=5))


def test_port_preflight_accepts_time_wait_from_previous_owned_server(tmp_path):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(('127.0.0.1', 0))
    port = listener.getsockname()[1]
    listener.listen()
    client = socket.create_connection(('127.0.0.1', port))
    connection, _ = listener.accept()
    connection.shutdown(socket.SHUT_WR)
    assert client.recv(1) == b''
    client.close()
    assert connection.recv(1) == b''
    connection.close()
    listener.close()
    with socket.socket() as plain:
        with pytest.raises(OSError):
            plain.bind(('127.0.0.1', port))
    model, submission = tmp_path / 'model', tmp_path / 'submission'
    model.mkdir()
    submission.mkdir()
    (model / 'config.json').write_text('{"num_attention_heads": 32}')
    c = benchmark.normalize(DEFAULTS | dict(repository_root=str(HERE.parents[1]), port=port,
        model_dir=str(model), submission_dir=str(submission)))
    assert c['port'] == port


def test_gpu_container_and_ports_are_explicit_and_exclude_gpu6(tmp_path):
    c = DEFAULTS | {'repository_root': '/project', 'model_dir': '/models/31b', 'submission_dir': '/agent'}
    command = benchmark.docker_command(c, tmp_path, tmp_path / 'run', 'owned-container')
    assert command[command.index('--gpus') + 1] == '"device=0,1,2,3,4,5"'
    assert 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5' in command
    assert '127.0.0.1:8000:8000' in command
    assert '/models/31b:/model:ro' in command
    assert command[-1] == 'serve'


def test_all_profiles_dispatch_to_official_adk_worker():
    assert benchmark.episode_command({'instance_id': 'fixture'}, 'owned', 30) == [
        'docker', 'exec', 'owned', 'timeout', '--signal=INT', '--kill-after=10s',
        '30s', 'python3', '/reproduction/runtime.py', 'task', 'fixture']


def test_namespaced_episode_keeps_the_canonical_task_argument():
    command = benchmark.episode_command(dict(instance_id='fixture', episode_key='fixture--lane1'), 'owned', 30)
    assert command[-3:] == ['fixture', '--episode-key', 'fixture--lane1']


def test_real_cpu_worker_is_interrupted_and_partial_evidence_retained(tmp_path, monkeypatch):
    directory = tmp_path / 'run'
    directory.mkdir()
    (directory / 'server_config.json').write_text('{}')
    retained = []
    monkeypatch.setitem(sys.modules, 'retain_inference', SimpleNamespace(retain_episode=lambda p: retained.append(p)))
    script = '''
import json
from pathlib import Path
import signal
import sys
import time
import os
import threading
episode = Path(sys.argv[1])
(episode / 'events.jsonl').write_text('partial agent event\\n')
def stop(signum, frame):
    (episode / 'result.json').write_text(json.dumps({'status':'running','partial':True}))
    raise SystemExit(124)
signal.signal(signal.SIGINT, stop)
threading.Timer(.1, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
time.sleep(60)
'''
    def command(task, name, seconds):
        return [sys.executable, '-c', script, str(directory / 'episodes/fixture')]
    monkeypatch.setattr(benchmark, 'episode_command', command)
    c = DEFAULTS | {'repository_root': str(tmp_path)}
    record = benchmark.run_episode(c, {'number': 1, 'instance_id': 'fixture'}, directory, 'unused', .5)
    episode = directory / 'episodes/fixture'
    assert record['status'] == 'interrupted'
    assert record['partial'] is True
    assert (episode / 'events.jsonl').read_text() == 'partial agent event\n'
    assert retained == [episode]
