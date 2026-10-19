"""Check the pack-free cached transform against all retained native input controls."""
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
from types import SimpleNamespace

from inference_adk_setup_profile import IMAGE, sha, write


def worktree(state):
    names = {name for name in state['entries'] if name != '.git' and not name.startswith('.git/')}
    groups = [sorted(name for name in group if name in names) for group in state['internal_hardlinks']]
    return dict(entries={name: row for name, row in state['entries'].items() if name in names},
        identities={name: row for name, row in state['identities'].items() if name in names},
        internal_hardlinks=sorted(group for group in groups if len(group) > 1))


def inside(spec, output):
    assert os.getuid() == os.getgid() == 0 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    sys.path.insert(0, '/adk-code')
    import inference_adk_snapshot_copy_probe as probe
    from shared_git_cached_snapshot import CachedSharedGit
    from inference_adk_snapshot_cache import verify
    from readonly_inputs import install as readonly_install
    from venv_seed import install as pip_install
    from swegemma.harness import agent_runner, container_setup as setup
    from swegemma.sandbox.subprocess import SubprocessManager
    assert sha(setup.__file__) == spec['native_setup_sha256']
    assert sha('/native-pip-seed/seed.json') == spec['pip_manifest_sha256']
    assert sha('/snapshot-cache/manifest.json') == spec['snapshot_manifest_sha256']
    assert sha('/git-seed/manifest.json') == spec['git_manifest_sha256']
    data = Path('/kaggle/input/competitions/gemma-4-developer-agent')
    readonly_install(data); pip_install('/native-pip-seed')
    combined = CachedSharedGit(data, '/git-seed', '/snapshot-cache', '/selection.json')
    references = json.loads(Path('/native-controls.json').read_text())
    selection = json.loads(Path('/selection.json').read_text())['selected']
    ids = json.loads(Path('/task_ids.json').read_text())
    assert len(selection) == len(references['cases']) == 129
    assert {r['instance_id'] for r in selection} == set(references['cases'])
    tasks = {r['instance_id']: r['repo'] for line in (data / 'tasks.jsonl').open()
             if (r := json.loads(line))['instance_id'] in references['cases']}
    config = SimpleNamespace(wheels_dir=data / 'wheels')
    manager = SubprocessManager(timeout_seconds=90, base_dir=output / 'sandboxes')
    manager.base_dir.mkdir()
    original = agent_runner.extract_snapshot
    assert setup.extract_snapshot is original
    restore = combined.install()
    results, live_inodes = [], set()
    try:
        for selected in selection:
            instance, number = selected['instance_id'], selected['number']
            assert ids[number - 1] == instance
            metadata = json.loads((Path('/snapshot-cache') / (instance + '.json')).read_text())
            reference = worktree(metadata['inventory'])
            sid = manager.start(); setup.setup_container_wheels(manager, sid, config)
            started = time.monotonic()
            agent_runner.extract_snapshot(manager, sid, data / 'snapshots' / (instance + '.tgz'))
            extraction_seconds = time.monotonic() - started
            workspace = Path(manager.sandboxes[sid]['workspace'])
            full = probe.inventory(workspace); actual = worktree(full)
            probe.equivalent(reference, actual, metadata['archive_files'])
            identities = set(map(tuple, full['identities'].values()))
            assert not identities & live_inodes
            assert not identities & set(map(tuple, metadata['inventory']['identities'].values()))
            write(output / (instance + '-initial.json'), actual)
            entry = combined.shared.manifest['entries'][instance + '.tgz']
            if entry['files']:
                assert not list((workspace / '.git/objects/pack').iterdir())
                assert (workspace / '.git/objects/info/alternates').read_text().splitlines() == [
                    '/git-seed/' + entry['objects']]
            for function, args, kwargs in [
                (setup.setup_git_exclude, (), {}),
                (setup.install_editable_package, (), {}),
                (setup.install_test_dependencies, (tasks[instance],), dict(config=config)),
                (setup.setup_workspace_test_config, (), dict(repo=tasks[instance])),
                (setup.setup_baseline_commit, ('baseline',), {})]:
                function(manager, sid, *args, **kwargs)
            result = manager.exec(sid, 'git status --porcelain && git rev-parse _swegemma_baseline^{tree}')
            assert result.exit_code == 0 and result.stdout.strip() == references['cases'][instance]['baseline_tree']
            assert manager.exec(sid, 'git fsck --full >/dev/null 2>&1').exit_code == 0
            mutation_name = references['cases'][instance]['mutation_path']
            expected = metadata['inventory']['entries'][mutation_name]['sha256']
            assert sha(workspace / mutation_name) == expected
            (workspace / mutation_name).write_bytes(b'isolated combined-cache mutation')
            (workspace / mutation_name).chmod(0o600)
            assert sha(Path('/snapshot-cache') / instance / mutation_name) == expected
            # Git replaces its index/refs atomically: retain only inodes still live after setup.
            for parent, _, files in os.walk(workspace, followlinks=False):
                for name in files:
                    info = (Path(parent) / name).lstat()
                    if stat.S_ISREG(info.st_mode):
                        live_inodes.add((info.st_dev, info.st_ino))
            row = dict(instance_id=instance, task_number=number, passed=True,
                worktree_entries=len(actual['entries']), baseline_tree=result.stdout.strip(),
                initial_metadata=True, private_inodes=True, Git_integrity=True, isolated_mutation=True,
                mutation_path=mutation_name, pack_free_cached_path=bool(entry['files']),
                extraction_seconds=extraction_seconds)
            results.append(row); write(output / (instance + '-result.json'), row)
            print(json.dumps(row), flush=True)
    finally:
        restore()
        assert agent_runner.extract_snapshot is setup.extract_snapshot is original
    verify(Path('/snapshot-cache'), data, Path('/selection.json'))
    for name, expected in combined.shared.manifest['files'].items():
        path = Path('/git-seed') / name
        assert sha(path) == expected['sha256'] and path.stat().st_size == expected['bytes']
        assert stat.S_IMODE(path.stat().st_mode) == expected['mode']
    assert len(results) == 129 and 'torch' not in sys.modules
    write(output / 'cohort.json', dict(passed=True, canonical_inputs=129, private_environments=129,
        reused_native_controls=129, uid=0, gid=0, validation_seconds=combined.validation_seconds,
        cache_verified_after_all_mutations=True, seed_verified_after_all_mutations=True,
        original_aliases_restored=True, rows=results,
        scope='All129combined inputs match original native worktree bytes/paths/ownership/modes/'
              'symlinks/archive mtimes/hardlinks and retained CPU499 native baseline trees. '
              'Private mutable inodes, Git integrity and mutation isolation pass; full immutable '
              'cache and pack seed reverified. Native controls are reused, not rerun or replaced '
              'with candidate controls. No acting model, grader, GPU, loaded speedup or quality claim.'))


def run(spec, output):
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    assert all(sha(Path(spec['frozen_code']) / name) == digest
        for name, digest in spec['frozen_code_sha256'].items())
    assert json.loads(Path(spec['representative_gate']).read_text())['passed']
    work = Path(spec['work']); assert work.is_relative_to('/alex/gemma_swe_artifacts')
    assert os.statvfs(work.parent).f_bavail * os.statvfs(work.parent).f_frsize > 32 * 2**30
    work.mkdir(); work.chmod(0o777); (work / 'tmp').mkdir(mode=0o777); (work / 'tmp').chmod(0o777)
    output.mkdir(parents=True)
    with (output / 'CPU_tests.log').open('x') as stream:
        subprocess.run([sys.executable, '-B', '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_shared_git_cohort'], check=True,
            stdout=stream, stderr=subprocess.STDOUT)
    root = Path(__file__).resolve().parents[2]
    name = 'e2b-combined-cohort-' + str(os.getpid())
    argv = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user=0:0',
        '--cpus=2', '--memory=6g', '--memory-swap=6g', '--pids-limit=128',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'TMPDIR=/work/tmp',
        '--mount', f'type=bind,src={root / "data"},dst=/kaggle/input/competitions/gemma-4-developer-agent,readonly',
        '--mount', f'type=bind,src={root / "benchmarks/task_ids.json"},dst=/task_ids.json,readonly',
        '--mount', f'type=bind,src={spec["frozen_code"]},dst=/adk-code,readonly',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["pip_seed"]},dst=/native-pip-seed,readonly',
        '--mount', f'type=bind,src={spec["git_seed"]},dst=/git-seed,readonly',
        '--mount', f'type=bind,src={spec["snapshot_cache"]},dst=/snapshot-cache,readonly',
        '--mount', f'type=bind,src={spec["selection"]},dst=/selection.json,readonly',
        '--mount', f'type=bind,src={spec["native_controls"]},dst=/native-controls.json,readonly',
        '--mount', f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_shared_git_cohort.py', '--inside', '--plan', '/plan.json', '--output', '/work']
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'cohort.log').open('x') as stream:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=1100)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0,
        exit_code=result.returncode, seconds=time.monotonic() - started, work=str(work)))
    result.check_returncode()
    write(output / 'cohort.json', json.loads((work / 'cohort.json').read_text()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.plan.read_text())
    inside(spec, args.output) if args.inside else run(spec, args.output)
