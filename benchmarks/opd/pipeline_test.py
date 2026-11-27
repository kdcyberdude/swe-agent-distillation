"""CPU run of the whole loop through the real harness, with stand-in model servers.

Uses no GPU. Two scripted student rollouts per update edit a real repository in
the training actor image; context compaction is forced with a low threshold; the
learner trains a tiny random model. Two updates without policy lag, then a resume
for three more with rollouts collected ahead of the learner.

    benchmarks/.venv/bin/python benchmarks/opd/pipeline_test.py

What it proves: record format through LiteLLM, context reconstruction, alignment,
teacher scoring calls, accumulation, adapter publication, checkpoint and resume.
What it cannot prove: anything about vLLM, SGLang, E4B memory or speed.
"""
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = Path('/alex/gemma_swe_artifacts')
DEPS = f'{ARTIFACTS}/e4b_compaction_sft_20261106/deps:{ARTIFACTS}/e4b_distillation_20261106/deps'
PYTHON = str(ROOT / 'benchmarks/.venv/bin/python')
IMAGE = 'gemma-swe-adk-perf:0.30.0-split-v1'


def main():
    run = ARTIFACTS / 'opd' / time.strftime('pipeline-test-%Y%m%dT%H%M%S')
    (run / 'adapters').mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=DEPS)
    subprocess.run([PYTHON, str(HERE / 'stub_servers.py'), 'make-tiny', str(run / 'tiny')], check=True, env=env)
    pool = json.loads((ARTIFACTS / 'training_env_20261123/prompt_split.json').read_text())['optimize']
    (run / 'pool.json').write_text(json.dumps(pool[:3]))
    names = {kind: f'opd-stub-{kind}-{os.getpid()}' for kind in ('student', 'teacher')}
    interpreter = os.path.realpath(PYTHON)
    home = str(Path(interpreter).parents[1])  # The interpreter's installation, mounted at the same path.
    try:
        for kind, port in (('student', 8000), ('teacher', 30000)):
            subprocess.run(['docker', 'run', '-d', '--name', names[kind], '--network', 'inkling-adk-net', '--cpus', '4',
                            '-v', f'{home}:{home}:ro', '-v', f'{ROOT}:{ROOT}:ro', '-v', f'{ARTIFACTS}:{ARTIFACTS}:ro',
                            '-v', f'{run / "adapters"}:/adapters:ro', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONPATH=' + DEPS,
                            '-e', 'HF_HUB_OFFLINE=1', '--entrypoint', PYTHON, IMAGE,
                            str(HERE / 'stub_servers.py'), kind, str(run / 'tiny'), str(port)], check=True)
        common = ['--run', str(run), '--student-server', names['student'], '--teacher-server', names['teacher']]
        # Created, then started by its first resume: the path the systemd service takes.
        create = [PYTHON, str(HERE / 'run.py'), 'create', *common, '--pool', str(run / 'pool.json'), '--group-size', '2',
                  '--compaction-tokens', '2500', '--lr', '0.01', '--cpu-start', '40', '--cpu-count', '6',
                  '--memory-gib', '16', '--setup-slots', '2', '--task-minutes', '10', '--keep-minutes', '600',
                  '--trainer-arg=--tiny-base', f'--trainer-arg={run / "tiny/student"}']
        subprocess.run(create, check=True, env=env)
        subprocess.run([PYTHON, str(HERE / 'run.py'), 'resume', *common, '--max-updates', '2', '--wave-groups', '1',
                        '--wave-ahead', '0'], check=True, env=env)
        subprocess.run([PYTHON, str(HERE / 'run.py'), 'resume', *common, '--max-updates', '5', '--wave-groups', '2',
                        '--wave-ahead', '2'], check=True, env=env)
        # A helper learner: after the last wave the learner has queued groups, and the helper takes part of them.
        subprocess.run([PYTHON, str(HERE / 'run.py'), 'resume', *common, '--max-updates', '9', '--wave-groups', '4',
                        '--wave-ahead', '4', '--helper', '2', '--budget-start', '4', '--budget-growth', '0',
                        '--episode-weighting', '1', '--reward-weight', '0.1', '--fail-weight', '0.5'], check=True, env=env)
        # --brake: early policies are recorded as solving everything, later ones nothing, so the first graded
        # episode of the fourth launch rolls back to the newest kept checkpoint at or before the best policy.
        policy_of = {key: json.loads(path.read_text())['policy_update'] for path in (run / 'groups').glob('*/group.json')
                     for key in json.loads(path.read_text())['episode_keys'].values()}
        rows = [json.loads(line) for line in (run / 'episodes.jsonl').read_text().splitlines()]
        for row in rows:
            row['resolved'] = policy_of.get(row['episode_key'], 99) <= 1
        (run / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        subprocess.run([PYTHON, str(HERE / 'run.py'), 'resume', *common, '--max-updates', '13', '--wave-groups', '2',
                        '--wave-ahead', '2', '--brake', '1', '--brake-episodes', '1', '--brake-minimum', '0.1'],
                       check=True, env=env)
        sys.path.insert(0, str(HERE))
        from run import address, http
        sent = http(address(names['student'], 8000) + '/requests')
    finally:
        for name in names.values():
            subprocess.run(['docker', 'logs', '--tail', '30', name])
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True)

    logged = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
    updates = [e for e in logged if e.get('event', 'update') == 'update']
    events = [e for e in updates if e['update'] <= 9]  # The first three launches.
    launches = [json.loads(line) for line in (run / 'launches.jsonl').read_text().splitlines()]
    assert [e['update'] for e in events] == list(range(1, 10)), events
    assert [e['policy_lag'] for e in events[:3]] == [0, 0, 0] and max(e['policy_lag'] for e in events) > 0, events
    # The third launch had a helper learner: some update was split between the two processes.
    assert any(e['helper_episodes'] for e in events[5:]), [e.get('helper_episodes') for e in events]
    assert launches[0]['fresh'] and launches[1]['resumed_update'] == 2 and launches[1]['trainer']['updates'] == 2
    # One checkpoint per 600 minutes is kept (update 0) plus the newest; the ones between were replaced.
    assert sorted(p.name for p in (run / 'checkpoints').iterdir()) == ['latest', 'update-000000', 'update-000013']
    board = list((run.parent / 'tensorboard' / run.name).glob('events.out.tfevents.*'))
    assert len(board) == 4 and all(p.stat().st_size > 1000 for p in board), board  # One file per launch.
    for event in events:
        assert event['aligned_calls'] > 0 and event['supervised_tokens'] > 0 and event['grad_norm'] > 0
        # The server's log-probabilities equal the learner's on the same tokens: the contexts were rebuilt
        # exactly and the server really held the adapter the learner trained (checkable when nothing lags).
        assert event['policy_lag'] or event['behavior_logp_gap_max'] < 1e-3, event['behavior_logp_gap_max']
        assert event['lr'] == 0.01 and not event['oom_sequence_tokens']
    assert events[1]['adapter_step_norm'] > 0
    groups = sorted((run / 'groups').glob('g00000[0-8]'))  # The first three launches.
    tasks = [task for group in groups for task in json.loads((group / 'group.json').read_text())['tasks']]
    assert len(tasks) == 18 and sorted(tasks.count(t) for t in set(tasks)) == [6, 6, 6]  # Three tasks, balanced passes.
    summaries = patches = observations = 0
    for directory in (run / 'actor/episodes').iterdir():
        log = directory / 'provider_logprobs.jsonl'
        opener = gzip.open(str(log) + '.gz', 'rt') if not log.exists() else log.open()
        with opener as stream:
            rows = [json.loads(line) for line in stream]
        summaries += sum(not row['request'].get('tools') for row in rows)
        observations += sum(m['role'] == 'tool' and 'OPD_SMOKE.md' in str(m['content'])
                            for row in rows for m in row['request']['messages'])
        patch = directory / 'workspace.patch'
        patches += 'OPD_SMOKE.md' in (patch.read_text() if patch.exists() else (directory / 'agent.patch').read_text())
    assert summaries > 0, 'no context compaction was exercised'
    # The third launch: a 4-call budget reached the harness, and its groups were weighted per episode with rewards.
    rows = [json.loads(line) for line in (run / 'episodes.jsonl').read_text().splitlines()]
    budgeted = [row for row in rows if row.get('max_tool_calls') == 4]
    assert budgeted and not any('(200 calls)' in str(row.get('error')) for row in budgeted), budgeted
    assert all(json.loads((run / 'actor/episodes' / row['episode_key'] / 'config_override.json').read_text())
               == dict(max_tool_calls=4) for row in budgeted)
    scored = [row for path in (run / 'groups').glob('g*/scored.json') for row in json.loads(path.read_text())['rows']]
    assert any('episode_scale' in row and 'reward' in row for row in scored), scored
    for path in (run / 'groups').glob('g*/scored.json'):  # --fail-weight 0.5: unsolved episodes at half weight.
        rows_ = [r for r in json.loads(path.read_text())['rows'] if r.get('episode_scale') is not None and r.get('sequences')]
        if rows_ and 'reward' in rows_[0] and json.loads((path.parent / 'group.json').read_text())['policy_update'] >= 5:
            mean = sum(r['supervised_tokens'] for r in rows_) / len(rows_)
            for r in rows_:
                expected = mean / r['supervised_tokens'] * (1 if r['reward'] else 0.5)
                assert abs(r['episode_scale'] - expected) < 1e-9, (r['episode_scale'], expected)
    assert observations > 0 and patches > 0, 'repository write was not observed'
    rollbacks = [json.loads(line) for line in (run / 'rollbacks.jsonl').read_text().splitlines()]
    assert rollbacks and rollbacks[0]['best_policy'] <= 1 and rollbacks[0]['checkpoint'] <= rollbacks[0]['best_policy']
    assert rollbacks[0]['lr'] == 0.005 and json.loads((run / 'config.json').read_text())['lr'] == 0.005
    after = [e for e in updates if e['update'] > rollbacks[0]['update']]
    assert after and all(e['policy_update'] >= rollbacks[0]['update'] for e in after), after
    excluded = {}
    for event in events:
        for reason, count in event.get('excluded_calls', {}).items():
            excluded[reason] = excluded.get(reason, 0) + count
    print(json.dumps(dict(run=str(run), updates=len(events), compaction_summary_calls=summaries,
                          episodes_with_patch=patches, excluded_calls=excluded,
                          aligned_calls=sum(e['aligned_calls'] for e in events), calls=sum(e['calls'] for e in events),
                          policy_lag=[e['policy_lag'] for e in events],
                          behavior_logp_gap_max=[round(e['behavior_logp_gap_max'], 5) for e in events],
                          seconds=[e['seconds'] for e in events],
                          harness_request_parameters=sent[0] if sent else None), indent=1))
    print('PIPELINE_TEST_PASSED')


def grow_main(task='mkdocs_click_29'):
    """`--grow`: the training list grows while the run trains. The order starts with two pool tasks; once the first
    group is drawn, a validated external task (its own actor, image from the archive) is appended to the order
    file and its ok row to the status file: it must be served in the next group, before any task repeats. Before
    the resume its status turns not-ok: it must be dropped, and the saved sampler round must continue."""
    env_dir = ARTIFACTS / 'opd_tasks_20261125/env'
    run = ARTIFACTS / 'opd' / time.strftime('pipeline-grow-%Y%m%dT%H%M%S')
    (run / 'adapters').mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=DEPS)
    subprocess.run([PYTHON, str(HERE / 'stub_servers.py'), 'make-tiny', str(run / 'tiny')], check=True, env=env)
    pool = json.loads((ARTIFACTS / 'training_env_20261123/prompt_split.json').read_text())['optimize'][:2]
    (run / 'pool.json').write_text(json.dumps(pool))
    order, status = run / 'order.jsonl', run / 'validation/status.jsonl'
    order.write_text(''.join(json.dumps(dict(task_id=t)) + '\n' for t in pool))
    status.parent.mkdir()
    status.write_text('')
    (status.parent / 'images').symlink_to(env_dir / 'images')  # The archive index beside the status file.
    sys.path.insert(0, str(HERE / 'task_env'))
    from common import latest_status
    ok_row = latest_status(env_dir / 'status.jsonl')[task]
    assert ok_row['ok'], ok_row

    def grow():
        while not (run / 'groups/g000000/group.json').exists():
            time.sleep(1)
        with order.open('a') as stream:
            stream.write(json.dumps(dict(task_id=task)) + '\n')
        with status.open('a') as stream:
            stream.write(json.dumps(ok_row) + '\n')
    threading.Thread(target=grow, daemon=True).start()
    names = {kind: f'opd-stub-{kind}-{os.getpid()}' for kind in ('student', 'teacher')}
    home = str(Path(os.path.realpath(PYTHON)).parents[1])
    venv = str(Path(PYTHON).parents[1].resolve())  # A worktree may link benchmarks/.venv to the main checkout's.
    try:
        for kind, port in (('student', 8000), ('teacher', 30000)):
            subprocess.run(['docker', 'run', '-d', '--name', names[kind], '--network', 'inkling-adk-net', '--cpus', '4',
                            '-v', f'{home}:{home}:ro', '-v', f'{ROOT}:{ROOT}:ro', '-v', f'{ARTIFACTS}:{ARTIFACTS}:ro',
                            '-v', f'{venv}:{venv}:ro',
                            '-v', f'{run / "adapters"}:/adapters:ro', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONPATH=' + DEPS,
                            '-e', 'HF_HUB_OFFLINE=1', '--entrypoint', f'{venv}/bin/python', IMAGE,
                            str(HERE / 'stub_servers.py'), kind, str(run / 'tiny'), str(port)], check=True)
        common = ['--run', str(run), '--student-server', names['student'], '--teacher-server', names['teacher']]
        subprocess.run([PYTHON, str(HERE / 'run.py'), 'start', *common, '--pool', str(run / 'pool.json'),
                        '--group-size', '2', '--compaction-tokens', '2500', '--lr', '0.01', '--cpu-start', '40',
                        '--cpu-count', '6', '--memory-gib', '16', '--setup-slots', '2', '--task-minutes', '10',
                        '--keep-minutes', '0', '--trainer-arg=--tiny-base', f'--trainer-arg={run / "tiny/student"}',
                        '--max-updates', '2', '--wave-groups', '1', '--wave-ahead', '0', '--train-order', str(order),
                        '--grow', '1', '--task-source', str(env_dir / 'tasks'), '--task-status', str(status)],
                       check=True, env=env)
        with status.open('a') as stream:  # Its status turns not-ok: dropped from the next group on.
            stream.write(json.dumps(dict(instance_id=task, ok=False, reason='pipeline_test_drop')) + '\n')
        subprocess.run([PYTHON, str(HERE / 'run.py'), 'resume', *common, '--max-updates', '3'], check=True, env=env)
    finally:
        for name in names.values():
            subprocess.run(['docker', 'logs', '--tail', '30', name])
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
    tasks = [json.loads((run / f'groups/g{i:06d}/group.json').read_text())['tasks'] for i in range(3)]
    assert tasks == [pool, [task, pool[0]], [pool[1], pool[0]]], tasks
    events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
    assert [e['update'] for e in events] == [1, 2, 3], events
    episodes = [json.loads(line) for line in (run / 'episodes.jsonl').read_text().splitlines()]
    external = [e for e in episodes if e['episode_key'].startswith(task + '__')]
    # Graded in its own actor, with model calls recorded.
    assert external and all(e['status'] == 'complete' and e['worker_exit_code'] == 0 for e in external), external
    assert all((run / 'actor/episodes' / e['episode_key'] / 'provider_logprobs.jsonl.gz').exists() for e in external)
    counts = json.loads((run / 'task_counts.json').read_text())['counts']  # Trained attempts per task, across the resume.
    assert counts == {t: sum(g.count(t) for g in tasks) for t in set(sum(tasks, []))}, counts
    print(json.dumps(dict(run=str(run), groups=tasks, updates=len(events), external_episodes=external), indent=1))
    print('PIPELINE_GROW_TEST_PASSED')


def teacher_main(task='mkdocs_click_29'):
    """`--teacher-generate`: a teacher episode on a validated external task runs in its own actor with the
    teacher's harness (model name, parsers) through the gate, beside the student's waves, and is recorded in
    teacher_episodes.jsonl. The run is stopped by a signal once it is."""
    env_dir = ARTIFACTS / 'opd_tasks_20261125/env'
    run = ARTIFACTS / 'opd' / time.strftime('pipeline-tgen-%Y%m%dT%H%M%S')
    (run / 'adapters').mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=DEPS)
    subprocess.run([PYTHON, str(HERE / 'stub_servers.py'), 'make-tiny', str(run / 'tiny')], check=True, env=env)
    pool = json.loads((ARTIFACTS / 'training_env_20261123/prompt_split.json').read_text())['optimize'][:2]
    (run / 'pool.json').write_text(json.dumps(pool))
    order = run / 'order.jsonl'
    order.write_text(''.join(json.dumps(dict(task_id=t)) + '\n' for t in pool + [task]))
    names = {kind: f'opd-stub-{kind}-{os.getpid()}' for kind in ('student', 'teacher')}
    home = str(Path(os.path.realpath(PYTHON)).parents[1])
    venv = str(Path(PYTHON).parents[1].resolve())
    process = None
    try:
        for kind, port in (('student', 8000), ('teacher', 30000)):
            subprocess.run(['docker', 'run', '-d', '--name', names[kind], '--network', 'inkling-adk-net', '--cpus', '4',
                            '-v', f'{home}:{home}:ro', '-v', f'{ROOT}:{ROOT}:ro', '-v', f'{ARTIFACTS}:{ARTIFACTS}:ro',
                            '-v', f'{venv}:{venv}:ro',
                            '-v', f'{run / "adapters"}:/adapters:ro', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONPATH=' + DEPS,
                            '-e', 'HF_HUB_OFFLINE=1', '--entrypoint', f'{venv}/bin/python', IMAGE,
                            str(HERE / 'stub_servers.py'), kind, str(run / 'tiny'), str(port)], check=True)
        common = ['--run', str(run), '--student-server', names['student'], '--teacher-server', names['teacher']]
        process = subprocess.Popen([PYTHON, str(HERE / 'run.py'), 'start', *common, '--pool', str(run / 'pool.json'),
                                    '--group-size', '2', '--compaction-tokens', '2500', '--lr', '0.01', '--cpu-start', '40',
                                    '--cpu-count', '6', '--memory-gib', '16', '--setup-slots', '2', '--task-minutes', '10',
                                    '--keep-minutes', '0', '--trainer-arg=--tiny-base', f'--trainer-arg={run / "tiny/student"}',
                                    '--max-updates', '40', '--wave-groups', '1', '--wave-ahead', '0', '--train-order',
                                    str(order), '--task-source', str(env_dir / 'tasks'), '--teacher-generate', '1',
                                    '--teacher-attempts', '1', '--teacher-task-minutes', '10'], env=env)
        deadline = time.monotonic() + 1800
        while not (run / 'teacher_episodes.jsonl').exists():
            assert process.poll() is None and time.monotonic() < deadline, 'no teacher episode recorded'
            time.sleep(5)
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=1800)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
        for name in names.values():
            subprocess.run(['docker', 'logs', '--tail', '30', name])
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
    rows = [json.loads(line) for line in (run / 'teacher_episodes.jsonl').read_text().splitlines()]
    assert rows[0]['instance_id'] == task and rows[0]['status'] == 'complete' and rows[0]['worker_exit_code'] == 0, rows
    calls = (run / 'actor/episodes' / rows[0]['episode_key'] / 'provider_logprobs.jsonl').read_text()  # Not gzipped.
    assert '"Inkling-2-Mini"' in calls, calls[:500]
    left = subprocess.run(['docker', 'ps', '-a', '-q', '--filter', 'name=opd-tgen-', '--filter', f'label=opd={run.name}'],
                          capture_output=True, text=True).stdout
    assert not left.strip(), left
    print(json.dumps(dict(run=str(run), teacher_episodes=rows), indent=1))
    print('PIPELINE_TEACHER_TEST_PASSED')


if __name__ == '__main__':
    grow_main() if '--grow' in sys.argv[1:] else teacher_main() if '--teacher' in sys.argv[1:] else main()
