"""Bounded CPU-only pristine/retained-patch test-collection cause probe."""
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time

import e2b_next_TRAIN8_episode_resume_20261008 as episode
from e2b_next_TRAIN8_group_resume_20261008 import require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN8_K6_collectors_resume_20261008_gpu0_v1'
ATTEMPT = JOB/'worker/cycle/attempt0'
OUTPUT = HERE/'e2b-next-TRAIN8-grader-cause-resume-20261008-v1.json'


def main():
    require(not OUTPUT.exists() and sorted(os.sched_getaffinity(0)) == [45]
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Fresh CPU45/empty CUDA cause probe required')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    began = time.monotonic()
    commands = []
    def command(args, **kw):
        limit = min(kw.get('timeout') or 45, max(1, 105-(time.monotonic()-began)))
        run = subprocess.run(args, cwd=kw.get('cwd'), text=True, capture_output=True, timeout=limit)
        commands.append({'argv': list(args), 'exit_code': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr})
        return run
    spec = importlib.util.spec_from_file_location('_TRAIN8_causal_original_runner', ROOT/'benchmarks/run_one.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.command = command
    require(sha(runner.__file__) == episode.prepared().RUNNER_SHA, 'Original runner source changed')
    task = runner.load_task('requests_7505')
    result = {'schema': 'e2b_next_TRAIN8_pristine_vs_retained_patch_cause_v1', 'status': 'FAILURE_RETAINED',
        'acting_episode_created': False, 'old_reward_relabelled': False, 'training_reward': None,
        'original_binary_grader_source': {'path': str(Path(runner.__file__)), 'sha256': sha(runner.__file__), 'line': 566,
            'resolved_expression': 'pytest.returncode == 0'},
        'original_episode_restriction': {'path': str(episode.SOURCE), 'sha256': sha(episode.SOURCE), 'line': 141,
            'required_nonzero_pytest_exit': 1}, 'commands': commands}
    container_id = None
    try:
        with tempfile.TemporaryDirectory(prefix='e2b-next-TRAIN8-grader-cause-') as temporary:
            tmp = Path(temporary)
            workspace = runner.start_workspace(task, tmp/'reset')
            result['original_reset'] = episode.verify_snapshot_reset(task, {'snapshot_sha256': episode.SNAPSHOT_SHA}, workspace,
                command(['git', 'rev-parse', 'HEAD'], cwd=workspace), command)
            result['original_model_source_sha256'] = sha(workspace/'src/requests/models.py')
            artifacts = tmp/'patches'
            artifacts.mkdir()
            (artifacts/'test.patch').write_text(task['test_patch'].rstrip('\n')+'\n')
            (artifacts/'agent.patch').write_bytes((ATTEMPT/'agent.patch').read_bytes())
            image = command(['docker', 'image', 'inspect', runner.IMAGE, '--format', '{{.Id}}'])
            require(image.returncode == 0 and image.stdout.strip().startswith('sha256:'), 'Exact original sandbox image missing')
            result['image_id'] = image.stdout.strip()
            name = 'e2b-train8-cause-'+str(os.getpid())
            os.environ['GRPO_LAB_BOUNDED_DOCKER'] = '1'
            created = command(['docker', 'run', '-d', '--name', name, '--runtime=runc', '--cpuset-cpus=45',
                '--cpus=1', '--pids-limit=256', '--env', 'CUDA_VISIBLE_DEVICES=', '--env', 'NVIDIA_VISIBLE_DEVICES=void',
                '--env', 'OMP_NUM_THREADS=1', '--env', 'OPENBLAS_NUM_THREADS=1', '--env', 'MKL_NUM_THREADS=1',
                *[x for x in runner.docker_args(workspace, network='bridge') if x != '--cpus=2'],
                '--mount', f'type=bind,src={artifacts},dst=/artifacts,readonly', '-w', '/workspace',
                result['image_id'], 'sleep', '110'])
            require(created.returncode == 0, 'CPU-only owned cause container failed')
            container_id = created.stdout.strip()
            info = command(['docker', 'inspect', container_id, '--format', '{{json .HostConfig}}'])
            host = json.loads(info.stdout)
            require(info.returncode == 0 and host['Memory'] == 8*2**30 and host['CpusetCpus'] == '45'
                and host['NanoCpus'] == 10**9 and host.get('DeviceRequests') in (None, [])
                and host['Runtime'] == 'runc', 'Actual CPU-only Docker resource contract differs')
            result['Docker_resource_contract'] = {'memory_bytes': host['Memory'], 'cpuset': host['CpusetCpus'],
                'NanoCpus': host['NanoCpus'], 'Runtime': host['Runtime'], 'DeviceRequests': host.get('DeviceRequests')}
            runner.bootstrap(container_id, task['repo'], tmp/'bootstrap.log', created_at=task['created_at'])
            result['bootstrap_log'] = (tmp/'bootstrap.log').read_text()
            require(sha(workspace/'src/requests/models.py') == result['original_model_source_sha256'], 'Bootstrap changed original model source')
            test = command(['docker', 'exec', '-w', '/workspace', container_id, 'git', 'apply', '--unsafe-paths', '/artifacts/test.patch'])
            require(test.returncode == 0, 'Original hidden test patch did not apply to pristine snapshot')
            setup = command(['docker', 'exec', '-w', '/workspace', container_id, 'python', '/sandbox/setup.py', '--fast-path', task['repo']])
            require(setup.returncode == 0, 'Original grader fast-path setup failed')
            targets = runner.test_targets(task['test_patch'])
            pytest = ['docker', 'exec', '-w', '/workspace', '-e', 'PYTHONSAFEPATH=1', container_id,
                'python', '-m', 'pytest', *targets, '-o', 'addopts=--import-mode=importlib', '-o', 'timeout=120',
                '-o', 'norecursedirs=.* build dist venv', '-o', 'python_classes=Test* *Test', '-q', '--collect-only']
            clean = command(pytest)
            result['pristine_test_collection_exit'] = clean.returncode
            result['pristine_test_collection_stdout'] = clean.stdout
            result['pristine_test_collection_stderr'] = clean.stderr
            require(clean.returncode == 0, 'Pristine original test collection failed; retain infrastructure evidence')
            patch = command(['docker', 'exec', '-w', '/workspace', container_id, 'git', 'apply', '--unsafe-paths', '/artifacts/agent.patch'])
            require(patch.returncode == 0, 'Exact retained agent patch did not apply independently')
            compile_result = command(['docker', 'exec', '-w', '/workspace', container_id, 'python', '-m', 'py_compile', 'src/requests/models.py'])
            bad = command(pytest)
            result.update(retained_patch_compile_exit=compile_result.returncode, retained_patch_compile_stderr=compile_result.stderr,
                retained_patch_collection_exit=bad.returncode, retained_patch_collection_stdout=bad.stdout,
                retained_patch_collection_stderr=bad.stderr, patched_model_source_sha256=sha(workspace/'src/requests/models.py'))
            require(compile_result.returncode != 0 and 'SyntaxError' in compile_result.stderr
                and bad.returncode != 0 and 'SyntaxError' in bad.stderr and '_SupportsRead):/g' in bad.stderr,
                'Retained agent patch syntax cause was not independently reproduced')
            result['status'] = 'PRISTINE_COLLECTION_PASS_RETAINED_AGENT_PATCH_SYNTAX_FAILURE_REPRODUCED'
            result['temporary_disk_bytes'] = sum(p.stat().st_size for p in tmp.rglob('*') if p.is_file())
            require(result['temporary_disk_bytes'] <= 2**30, 'Cause probe temporary disk cap exceeded')
    except BaseException as error:
        result['error'] = type(error).__name__+': '+str(error)
    finally:
        if container_id:
            cleanup = command(['docker', 'rm', '-f', container_id])
            result['owned_container_cleanup_exit'] = cleanup.returncode
        sources = [Path(__file__), episode.SOURCE, Path(episode.__file__), episode.UPSTREAM,
            ROOT/'data/snapshots/requests_7505.tgz', ROOT/'data/tasks.jsonl', ROOT/'benchmarks/run_one.py', ROOT/'data/sandbox/setup.py',
            JOB/'receipt.json', JOB/'worker/cycle/collector0.log', ATTEMPT/'agent.patch', ATTEMPT/'verification_pytest.log',
            ATTEMPT/'verification_setup_initial.log', ATTEMPT/'verification_setup.log', ATTEMPT/'training_calls.jsonl', ATTEMPT/'density-calls.json']
        result['sources'] = {str(p): sha(p) for p in sources}
        result['CPU'] = {'affinity': [45], 'wall_seconds': time.monotonic()-began, 'RLIMIT_AS_bytes': 2*2**30,
            'actual_VmHWM_bytes': int(next(row.split()[1] for row in Path('/proc/self/status').read_text().splitlines() if row.startswith('VmHWM:')))*1024,
            'external_seconds': 120, 'GPU_calls': 0}
        with OUTPUT.open('x') as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps({key: result.get(key) for key in ('status', 'error', 'image_id', 'pristine_test_collection_exit',
        'retained_patch_compile_exit', 'retained_patch_collection_exit', 'owned_container_cleanup_exit', 'CPU')}))
    raise SystemExit(0 if result['status'].startswith('PRISTINE_COLLECTION_PASS') else 1)


if __name__ == '__main__':
    main()
