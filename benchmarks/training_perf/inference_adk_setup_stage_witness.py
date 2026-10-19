"""Check the frozen setup observer in real private native-image forks, without actors."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from inference_adk_setup_profile import IMAGE, sha, write


def inside(spec, output):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    sys.path.insert(0, '/reproduction')
    import fork_worker
    fork_worker.preload()
    from swegemma.harness import agent_runner, container_setup
    from swegemma.sandbox.subprocess import SubprocessManager
    from inference_adk_setup_stages import observe_setup, STAGES
    from setup_admission import limit_setup
    assert sha(agent_runner.__file__) == spec['native_runner_sha256']
    assert sha(container_setup.__file__) == spec['native_setup_sha256']
    assert sha('/reproduction/inference_adk_setup_stages.py') == spec['observer_sha256']
    assert sha('/native-pip-seed/seed.json') == spec['seed_manifest_sha256']
    assert len(list(Path('/proc/self/task').iterdir())) == 1 and 'torch' not in sys.modules
    data = Path('/kaggle/input/competitions/gemma-4-developer-agent')
    tasks = {r['instance_id']: r for line in (data / 'tasks.jsonl').open()
             if (r := json.loads(line))['instance_id'] in ('rich_3471', 'requests_7505')}
    config = type('Config', (), dict(wheels_dir=data / 'wheels'))()
    children = []
    for index, instance in enumerate(('rich_3471', 'requests_7505')):
        pid = os.fork()
        if pid == 0:
            import gc
            gc.enable()
            child = output / f'child{index}'; child.mkdir()
            episode = child / 'episodes' / instance; episode.mkdir(parents=True)
            sandboxes = child / 'sandboxes'; sandboxes.mkdir()
            manager = SubprocessManager(timeout_seconds=60, base_dir=sandboxes)
            originals = {name: getattr(agent_runner, name) for name in STAGES}
            async def setup():
                with observe_setup(episode, manager, agent_runner), limit_setup(episode, 16):
                    sid = await asyncio.to_thread(manager.start)
                    for name, args, kwargs in [
                        ('setup_container_wheels', (manager, sid, config), {}),
                        ('extract_snapshot', (manager, sid, data / 'snapshots' / f'{instance}.tgz'), {}),
                        ('setup_git_exclude', (manager, sid), {}),
                        ('install_editable_package', (manager, sid), {}),
                        ('install_test_dependencies', (manager, sid, tasks[instance]['repo']), dict(config=config)),
                        ('setup_workspace_test_config', (manager, sid), dict(repo=tasks[instance]['repo'])),
                        ('setup_baseline_commit', (manager, sid, 'baseline'), {})]:
                        await asyncio.to_thread(getattr(agent_runner, name), *args, **kwargs)
                    return sid
            with (child / 'setup.log').open('w') as log:
                os.dup2(log.fileno(), 1); os.dup2(log.fileno(), 2)
                sid = asyncio.run(setup())
                result = manager.exec(sid, 'git status --porcelain && git rev-parse _swegemma_baseline^{tree}')
                assert result.exit_code == 0 and len(result.stdout.strip()) == 40
                assert all(getattr(agent_runner, name) is original for name, original in originals.items())
                assert 'start' not in vars(manager)
                log.flush()
            rows = [json.loads(line) for line in (child / 'setup.log').read_text().splitlines() if line.startswith('{')]
            stages = [r for r in rows if r.get('type') == 'setup_stage']
            assert {r['stage'] for r in stages} == {'venv_start', *STAGES} and len(stages) == 8
            assert all(r['outcome'] == 'complete' for r in stages)
            acquired = next(r['monotonic_ns'] for r in rows if r.get('event') == 'acquired')
            released = next(r['monotonic_ns'] for r in rows if r.get('event') == 'released')
            assert all(acquired <= r['start_ns'] <= r['end_ns'] <= released for r in stages if r['stage'] != 'venv_start')
            assert len(list(Path('/proc/self/task').iterdir())) == 1 and 'torch' not in sys.modules
            write(child / 'result.json', dict(passed=True, instance_id=instance,
                baseline_tree=result.stdout.strip(), stages=stages, restored=True, threads=1, torch_imported=False))
            os._exit(0)
        children.append(pid)
    for pid in children:
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
    assert len(list(Path('/proc/self/task').iterdir())) == 1 and 'torch' not in sys.modules
    write(output / 'witness.json', dict(passed=True, parent_threads=1, torch_imported=False,
        children=[json.loads((output / f'child{i}/result.json').read_text()) for i in range(2)],
        scope='Frozen preload and two private native setup forks with actual async dispatch/gate; '
              'no actor/model/grader, serving speedup or quality claim.'))


def run(spec, output):
    assert all(sha(p) == h for p, h in spec['source_sha256'].items())
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable, '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_setup_stages'], stdout=log, stderr=subprocess.STDOUT, check=True)
    work = Path(spec['work']); assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir(); (work / 'tmp').mkdir()
    root = Path(__file__).resolve().parents[2]
    name = f'e2b-setup-stages-v485-{os.getpid()}'
    argv = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--cpus=2', '--memory=6g', '--memory-swap=6g', '--pids-limit=128',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'TMPDIR=/kaggle/working/tmp',
        '--mount', f'type=bind,src={root / "data"},dst=/kaggle/input/competitions/gemma-4-developer-agent,readonly',
        '--mount', f'type=bind,src={spec["prepared"]},dst=/reproduction,readonly',
        '--mount', f'type=bind,src={spec["seed"]},dst=/native-pip-seed,readonly',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
        '--mount', f'type=bind,src={work},dst=/kaggle/working', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_setup_stage_witness.py', '--inside', '--plan', '/plan.json', '--output', '/kaggle/working']
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'witness.log').open('x') as log:
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=150)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0, exit_code=result.returncode,
        seconds=time.monotonic() - started, work=str(work)))
    result.check_returncode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.plan.read_text())
    inside(spec, args.output) if args.inside else run(spec, args.output)
