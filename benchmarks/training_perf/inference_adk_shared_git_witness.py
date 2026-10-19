"""Bounded CPU-only native/candidate/native workspace and Git isolation witness."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

from inference_adk_setup_profile import IMAGE, INSTANCES, sha, write


def inventory(root):
    files = {}
    for directory, names, leaves in os.walk(root, followlinks=False):
        if Path(directory) == root:
            names[:] = [name for name in names if name != '.git']
        for name in names + leaves:
            path = Path(directory) / name
            relative = str(path.relative_to(root))
            mode = path.lstat().st_mode
            files[relative] = dict(mode=mode, target=os.readlink(path)) if path.is_symlink() else (
                dict(mode=mode, sha256=sha(path)) if path.is_file() else dict(mode=mode))
    return files


def inside(spec, output):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    sys.path.insert(0, '/adk-code')
    from readonly_inputs import install as readonly_install
    from venv_seed import install as pip_install
    from shared_git_objects import install, SharedGitObjects
    from swegemma.harness import agent_runner, container_setup
    from swegemma.sandbox.subprocess import SubprocessManager
    assert sha(agent_runner.__file__) == spec['native_runner_sha256']
    assert sha(container_setup.__file__) == spec['native_setup_sha256']
    assert sha('/native-pip-seed/seed.json') == spec['pip_manifest_sha256']
    data = Path('/kaggle/input/competitions/gemma-4-developer-agent')
    readonly_install(data); pip_install('/native-pip-seed')
    seed = SharedGitObjects(data, '/git-seed')
    originals = (agent_runner.extract_snapshot, container_setup.extract_snapshot)
    tasks = {r['instance_id']: r['repo'] for line in (data / 'tasks.jsonl').open()
             if (r := json.loads(line))['instance_id'] in INSTANCES}
    ids = json.loads(Path('/task_ids.json').read_text())
    manager = SubprocessManager(timeout_seconds=90, base_dir=output / 'sandboxes')
    manager.base_dir.mkdir()
    config = SimpleNamespace(wheels_dir=data / 'wheels')
    timings, cases = [], []

    def command(sandbox, text):
        result = manager.exec(sandbox, text)
        assert result.exit_code == 0, (text, result.exit_code, result.stderr[:200])
        return result.stdout

    def measure(instance, provider, name, function, *args, **kwargs):
        before = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        started = time.monotonic()
        result = function(*args, **kwargs)
        after = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        row = dict(instance_id=instance, task_number=ids.index(instance) + 1, provider=provider, stage=name,
            seconds=time.monotonic() - started,
            cpu_seconds=sum(a.ru_utime + a.ru_stime - b.ru_utime - b.ru_stime for a, b in zip(after, before)),
            output_blocks=sum(a.ru_oublock - b.ru_oublock for a, b in zip(after, before)))
        timings.append(row); print(json.dumps(row), flush=True)
        return result

    for instance in INSTANCES:
        controls = []
        for provider in ('native_before', 'shared', 'native_after'):
            restore = install(data, '/git-seed') if provider == 'shared' else None
            try:
                sid = measure(instance, provider, 'venv_start', manager.start)
                for name, args, kwargs in [
                    ('setup_container_wheels', (manager, sid, config), {}),
                    ('extract_snapshot', (manager, sid, data / 'snapshots' / f'{instance}.tgz'), {}),
                    ('setup_git_exclude', (manager, sid), {}),
                    ('install_editable_package', (manager, sid), {}),
                    ('install_test_dependencies', (manager, sid, tasks[instance]), dict(config=config)),
                    ('setup_workspace_test_config', (manager, sid), dict(repo=tasks[instance])),
                    ('setup_baseline_commit', (manager, sid, 'baseline'), {})]:
                    measure(instance, provider, name, getattr(agent_runner, name), *args, **kwargs)
            finally:
                if restore:
                    restore()
            assert (agent_runner.extract_snapshot, container_setup.extract_snapshot) == originals
            workspace = Path(command(sid, 'pwd').strip())
            files = inventory(workspace)
            write(output / f'{instance}-{provider}-files.json', files)
            git = {name: command(sid, text) for name, text in {
                'status': 'git status --porcelain=v1',
                'tree': 'git rev-parse _swegemma_baseline^{tree}',
                'parent': 'git rev-parse HEAD^',
                'tracked': 'git ls-files --stage',
                'history': 'git log --format=%H HEAD^',
                'integrity': 'git fsck --full >/dev/null 2>&1',
                'diff': 'git diff --exit-code _swegemma_baseline',
            }.items()}
            assert git['status'] == ''
            packs = list((workspace / '.git/objects/pack').glob('*'))
            packed_bytes = sum(path.stat().st_size for path in packs)
            if provider == 'shared':
                assert not packs
                assert (workspace / '.git/objects/info/alternates').read_text().splitlines() == [
                    '/git-seed/' + seed.manifest['entries'][instance + '.tgz']['objects']]
            else:
                assert packed_bytes > 0
            controls.append(dict(sandbox=sid, workspace=workspace, files=files, git=git,
                packed_bytes=packed_bytes))
        before, shared, after = controls
        assert before['files'] == shared['files'] == after['files'], (instance, 'worktree differs')
        assert before['git'] == shared['git'] == after['git'], (instance, 'native Git differs')
        # A new object and commit belong to this workspace; gc/repack must remain correct.
        sid = shared['sandbox']
        command(sid, "printf 'isolated edit\\n' > .git-sharing-witness && git add -f .git-sharing-witness && "
            "git commit -qm isolated-edit && git fsck --full >/dev/null 2>&1 && "
            "git gc --quiet && git repack -a -d && git fsck --full >/dev/null 2>&1 && "
            "git reset --hard _swegemma_baseline >/dev/null")
        assert command(sid, 'git status --porcelain=v1') == ''
        assert inventory(shared['workspace']) == before['files']
        assert inventory(before['workspace']) == before['files']
        assert inventory(after['workspace']) == after['files']
        assert before['workspace'].stat().st_ino != shared['workspace'].stat().st_ino
        for name, row in before['files'].items():
            if 'sha256' in row:
                assert (before['workspace'] / name).stat().st_ino != (shared['workspace'] / name).stat().st_ino
        cases.append(dict(instance_id=instance, task_number=ids.index(instance) + 1,
            compared_files=len(before['files']), baseline_tree=before['git']['tree'].strip(),
            original_parent=before['git']['parent'].strip(), avoided_private_pack_bytes=before['packed_bytes'],
            worktree_exact=True, native_git_equivalent=True, private_file_inodes=True,
            private_commit_gc_repack_reset=True, other_workspaces_unchanged=True))
    for relative in seed.manifest['files']:
        try:
            with (Path('/git-seed') / relative).open('ab'):
                pass
        except OSError:
            break
        raise AssertionError('Git seed was writable')
    SharedGitObjects(data, '/git-seed')
    assert 'torch' not in sys.modules
    write(output / 'witness.json', dict(passed=True, cases=cases, timings=timings,
        seed_immutable=True, original_aliases_restored=True, torch_imported=False,
        scope='Three canonical task setups, each native/shared/native with the same native pip seed. '
              'Worktree bytes/modes/symlinks, baseline tree/parent/status/history and private mutations checked. '
              'Pack placement intentionally differs. CPU timing is diagnostic, not loaded throughput, '
              'GPU MFU, acting-model task quality or submission-environment equivalence proof.'))


def run(spec, output):
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    root = Path(__file__).resolve().parents[2]
    work = Path(spec['work']); assert work.is_relative_to('/alex/gemma_swe_artifacts')
    assert os.statvfs(work.parent).f_bavail * os.statvfs(work.parent).f_frsize > 24 * 2**30
    work.mkdir(); (work / 'tmp').mkdir(); output.mkdir(parents=True)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable, '-B', '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_shared_git_objects'], check=True,
            env=dict(os.environ, TMPDIR=str(work / 'tmp')), stdout=log, stderr=subprocess.STDOUT)
    sys.path.insert(0, str(root / 'benchmarks/official_adk'))
    from shared_git_objects import make_seed
    git_seed = Path(str(work) + '_seed')
    manifest = make_seed(root / 'data', INSTANCES, git_seed)
    assert all(entry['files'] for entry in manifest['entries'].values())
    write(output / 'seed_manifest.json', manifest)
    name = 'e2b-shared-git-cpu-' + str(os.getpid())
    argv = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--cpus=2', '--memory=6g', '--memory-swap=6g', '--pids-limit=128',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'TMPDIR=/work/tmp',
        '--mount', f'type=bind,src={root / "data"},dst=/kaggle/input/competitions/gemma-4-developer-agent,readonly',
        '--mount', f'type=bind,src={root / "benchmarks/task_ids.json"},dst=/task_ids.json,readonly',
        '--mount', f'type=bind,src={root / "benchmarks/official_adk"},dst=/adk-code,readonly',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["pip_seed"]},dst=/native-pip-seed,readonly',
        '--mount', f'type=bind,src={git_seed},dst=/git-seed,readonly',
        '--mount', f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_shared_git_witness.py', '--inside', '--plan', '/plan.json', '--output', '/work']
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'witness.log').open('x') as log:
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=480)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0,
        exit_code=result.returncode, seconds=time.monotonic() - started, work=str(work)))
    result.check_returncode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.plan.read_text())
    inside(spec, args.output) if args.inside else run(spec, args.output)
