"""CPU-only timing of unchanged native ADK workspace setup, with no actor/grader."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
INSTANCES = ('rich_3471', 'fastapi_14873', 'requests_7505')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def profile(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    from swegemma.harness import container_setup as setup
    from swegemma.sandbox.subprocess import SubprocessManager
    sys.path.insert(0, '/adk-code')
    from readonly_inputs import install
    data = Path('/kaggle/input/competitions/gemma-4-developer-agent')
    install(data)
    tasks = {row['instance_id']: row['repo'] for line in (data / 'tasks.jsonl').open()
             if (row := json.loads(line))['instance_id'] in INSTANCES}
    ids = json.loads(Path('/task_ids.json').read_text())
    config = SimpleNamespace(wheels_dir=data / 'wheels')
    manager = SubprocessManager(timeout_seconds=60, base_dir=output / 'sandboxes')
    manager.base_dir.mkdir()
    stages, commands, stage = [], [], None
    native_exec = manager.exec

    def measured_exec(*args, **kwargs):
        started = time.monotonic()
        result = native_exec(*args, **kwargs)
        commands.append(dict(stage=stage, command=args[1], seconds=time.monotonic() - started,
            exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr))
        return result

    manager.exec = measured_exec

    def measure(name, function, *args, **kwargs):
        nonlocal stage
        stage = name
        before = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        started = time.monotonic()
        result = function(*args, **kwargs)
        after = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        row = dict(instance_id=instance, task_number=ids.index(instance) + 1, stage=name,
            seconds=time.monotonic() - started,
            cpu_seconds=sum(a.ru_utime + a.ru_stime - b.ru_utime - b.ru_stime for a, b in zip(after, before)),
            input_blocks=sum(a.ru_inblock - b.ru_inblock for a, b in zip(after, before)),
            output_blocks=sum(a.ru_oublock - b.ru_oublock for a, b in zip(after, before)))
        stages.append(row)
        print(json.dumps(row), flush=True)
        write(output / f'{instance}-{name}.json', dict(timing=row, commands=[c for c in commands if c['stage'] == name]))
        return result

    inputs = []
    for instance in INSTANCES:
        snapshot = data / 'snapshots' / f'{instance}.tgz'
        inputs.append(dict(instance_id=instance, task_number=ids.index(instance) + 1,
            snapshot=str(snapshot), snapshot_bytes=snapshot.stat().st_size, snapshot_sha256=sha(snapshot)))
        sandbox = measure('venv_start', manager.start)
        measure('wheels', setup.setup_container_wheels, manager, sandbox, config)
        measure('snapshot', setup.extract_snapshot, manager, sandbox, snapshot)
        measure('git_exclude', setup.setup_git_exclude, manager, sandbox)
        measure('editable', setup.install_editable_package, manager, sandbox)
        measure('dependencies', setup.install_test_dependencies, manager, sandbox, tasks[instance], config=config)
        measure('test_config', setup.setup_workspace_test_config, manager, sandbox, repo=tasks[instance])
        measure('baseline', setup.setup_baseline_commit, manager, sandbox, 'baseline')
        result = manager.exec(sandbox, 'git status --porcelain && git rev-parse _swegemma_baseline^{tree}')
        assert result.exit_code == 0 and len(result.stdout.strip()) == 40, result
        inputs[-1].update(sandbox_paths={k: str(v) for k, v in manager.sandboxes[sandbox].items()},
            baseline_tree=result.stdout.strip())
    sources = [Path(setup.__file__), Path(sys.modules[SubprocessManager.__module__].__file__)]
    write(output / 'profile.json', dict(passed=True, stages=stages, commands=commands, inputs=inputs,
        source_sha256={str(p): sha(p) for p in sources}, task_file_sha256=sha(data / 'tasks.jsonl'),
        scope='Three unchanged native setup paths only; private workspaces retained. No acting model, '
              'verification, reference fixes, GPU, numerical/performance change or MFU claim.'))


def run(plan, output):
    spec = json.loads(plan.read_text())
    assert all(sha(p) == digest for p, digest in spec['source_sha256'].items())
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    assert os.statvfs(work.parent).f_bavail * os.statvfs(work.parent).f_frsize > 24 * 2**30
    work.mkdir()
    output.mkdir(parents=True)
    name = f'e2b-setup-profile-v392-{os.getpid()}'
    root = Path(__file__).resolve().parents[2]
    argv = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}', '--name', name,
        '--cpus=2', '--memory=4g', '--memory-swap=4g', '--pids-limit=96',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'TMPDIR=/work/tmp', '-e', 'UV_CACHE_DIR=/work/uv_cache',
        '--mount', f'type=bind,src={root / "data"},dst=/kaggle/input/competitions/gemma-4-developer-agent,readonly',
        '--mount', f'type=bind,src={root / "benchmarks/task_ids.json"},dst=/task_ids.json,readonly',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={root / "benchmarks/official_adk"},dst=/adk-code,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_setup_profile.py', '--inside', '--output', '/work']
    (work / 'tmp').mkdir()
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'profile.log').open('x') as stream:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=200)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0,
        exit_code=result.returncode, seconds=time.monotonic() - started, work=str(work)))
    result.check_returncode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    profile(args.output) if args.inside else run(args.plan, args.output)
