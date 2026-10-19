"""Check cached pack-free extraction against native setup as serving UID0."""
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from inference_adk_setup_profile import IMAGE, sha, write


def inside(spec, output):
    assert os.getuid() == os.getgid() == 0 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    sys.path.insert(0, '/adk-code')
    import shared_git_objects
    from shared_git_cached_snapshot import CachedSharedGit
    import inference_adk_shared_git_witness as witness
    from swegemma.harness import agent_runner, container_setup
    data = Path('/kaggle/input/competitions/gemma-4-developer-agent')
    combined = CachedSharedGit(data, '/git-seed', '/snapshot-cache', '/selection.json')
    write(output / 'validation.json', dict(seconds=combined.validation_seconds,
        cache_entries=len(combined.manifest['entries']), pack_entries=len(combined.shared.manifest['entries'])))
    original_extract = container_setup.extract_snapshot
    assert agent_runner.extract_snapshot is original_extract
    original_install, original_inventory = shared_git_objects.install, witness.inventory
    initial = {}

    def metadata(workspace, *, mtimes=False):
        rows = original_inventory(workspace)
        groups = {}
        for name, row in rows.items():
            info = (workspace / name).lstat()
            row.update(uid=info.st_uid, gid=info.st_gid)
            if stat.S_ISREG(info.st_mode):
                groups.setdefault((info.st_dev, info.st_ino), []).append(name)
                if mtimes:
                    row['mtime_ns'] = info.st_mtime_ns
        for names in groups.values():
            if len(names) > 1:
                for name in names:
                    rows[name]['internal_hardlinks'] = sorted(names)
        return rows

    def observed_extract(manager, sid, snapshot, **kwargs):
        result = original_extract(manager, sid, snapshot, **kwargs)
        workspace = Path(manager.sandboxes[sid]['workspace'])
        rows = metadata(workspace, mtimes=True)
        name = Path(snapshot).stem
        initial.setdefault(name, []).append(rows)
        write(output / f'{name}-initial-{len(initial[name])}.json', rows)
        return result

    # The native controls retain the original extractor; only the candidate installer composes hooks.
    container_setup.extract_snapshot = agent_runner.extract_snapshot = observed_extract
    shared_git_objects.install = lambda data, seed: combined.install()
    witness.inventory = metadata
    try:
        witness.inside(spec, output)
    finally:
        shared_git_objects.install, witness.inventory = original_install, original_inventory
        assert container_setup.extract_snapshot is agent_runner.extract_snapshot is observed_extract
        container_setup.extract_snapshot = agent_runner.extract_snapshot = original_extract
    assert len(initial) == 3
    for name, rows in initial.items():
        assert len(rows) == 3 and rows[0] == rows[1] == rows[2], (name, 'initial worktree metadata differs')
    assert 'torch' not in sys.modules
    write(output / 'combined_gate.json', dict(passed=True, serving_uid=0, serving_gid=0,
        initial_worktree_bytes_modes_uid_gid_symlinks_file_mtimes_hardlinks=True,
        native_shared_native_setups=9, original_aliases_restored=True,
        validation_seconds=combined.validation_seconds,
        inherited_witness_sha256=sha(output / 'witness.json'),
        scope='Same three canonical native/candidate/native full setups and Git/private-inode/mutation '
              'gates as CPU502, plus initial worktree ownership/file-mtime/internal-hardlink equality '
              'as serving UID0. Worktree metadata observation is included in extraction timings. '
              'Read-only full cache and Git seed verified; Git pack/index/alternate placement intentionally '
              'differs. No model, actor, grader, GPU, loaded MFU or task-quality qualification.'))


def run(spec, output):
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    assert all(sha(Path(spec['frozen_code']) / name) == digest
        for name, digest in spec['frozen_code_sha256'].items())
    work = Path(spec['work']); assert work.is_relative_to('/alex/gemma_swe_artifacts')
    assert os.statvfs(work.parent).f_bavail * os.statvfs(work.parent).f_frsize > 24 * 2**30
    work.mkdir(); work.chmod(0o777); (work / 'tmp').mkdir(mode=0o777)
    (work / 'tmp').chmod(0o777); output.mkdir(parents=True)
    with (output / 'CPU_tests.log').open('x') as stream:
        subprocess.run([sys.executable, '-B', '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_shared_git_objects',
            'benchmarks.training_perf.test_inference_adk_shared_git_cached'], check=True,
            env=dict(os.environ, TMPDIR=str(work / 'tmp')), stdout=stream, stderr=subprocess.STDOUT)
    root = Path(__file__).resolve().parents[2]
    name = 'e2b-cached-shared-git-' + str(os.getpid())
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
        '--mount', f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_shared_git_cached_witness.py', '--inside', '--plan', '/plan.json', '--output', '/work']
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'witness.log').open('x') as stream:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=540)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0,
        exit_code=result.returncode, seconds=time.monotonic() - started, work=str(work)))
    result.check_returncode()
    for filename in ['combined_gate.json', 'validation.json', 'witness.json']:
        write(output / filename, json.loads((work / filename).read_text()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.plan.read_text())
    inside(spec, args.output) if args.inside else run(spec, args.output)
