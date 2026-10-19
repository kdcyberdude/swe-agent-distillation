"""Build original snapshot pack seeds, then check the actual private-fork preload."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from inference_adk_setup_profile import IMAGE, sha, write


def inside(spec, output):
    sys.path.insert(0, '/reproduction')
    import fork_worker
    from inference_adk_setup_stage_witness import inside as stage_witness
    original = fork_worker.preload
    timing = {}

    def preload():
        started = time.monotonic()
        result = original()
        timing['seconds'] = time.monotonic() - started
        write(output / 'preload_time.json', timing)
        assert timing['seconds'] < 45, 'Original preload readiness bound exceeded'
        return result

    fork_worker.preload = preload
    try:
        stage_witness(spec, output)
    finally:
        fork_worker.preload = original
    result = json.loads((output / 'witness.json').read_text())
    for child in result['children']:
        assert child['baseline_tree'] == spec['expected_trees'][child['instance_id']]
    assert result['passed'] and 'torch' not in sys.modules
    write(output / 'gate.json', dict(passed=True, original_45s_preload_bound=True,
        preload_seconds=timing['seconds'], native_pip_seed=True, shared_git_installed=True,
        async_private_forks=len(result['children']), expected_baseline_trees=True,
        torch_imported=False, scope='All-task original archive pack seed and actual private prepared '
              'preload/two-fork setup gate only. No model, actor, grader, GPU, serving throughput or quality claim.'))


def run(spec, output):
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    assert all(sha(Path(spec['prepared']) / path) == digest
        for path, digest in spec['prepared_sources_sha256'].items())
    output.mkdir(parents=True)
    work, seed = Path(spec['work']), Path(spec['git_seed'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts') and seed.is_relative_to(work.parent)
    assert not seed.is_relative_to(work)
    assert os.statvfs(work.parent).f_bavail * os.statvfs(work.parent).f_frsize > 100 * 2**30
    work.mkdir(); (work / 'tmp').mkdir()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'benchmarks/official_adk'))
    from shared_git_objects import make_seed
    instances = [json.loads(line)['instance_id'] for line in (root / 'data/tasks.jsonl').open()]
    assert len(instances) == len(set(instances)) == 129
    started = time.monotonic()
    manifest = make_seed(root / 'data', instances, seed)
    write(output / 'seed_manifest.json', manifest)
    write(output / 'seed_build.json', dict(passed=True, seconds=time.monotonic() - started,
        canonical_archives=len(instances), eligible_archives=sum(bool(e['files']) for e in manifest['entries'].values()),
        files=len(manifest['files']), bytes=sum(f['bytes'] for f in manifest['files'].values()),
        manifest_sha256=sha(seed / 'manifest.json'), seed=str(seed)))
    name = 'e2b-git-seed-preload-' + str(os.getpid())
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
        '--mount', f'type=bind,src={seed},dst=/git-seed,readonly',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
        '--mount', f'type=bind,src={work},dst=/kaggle/working', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_git_seed_preload.py', '--inside', '--plan', '/plan.json', '--output', '/kaggle/working']
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'preload.log').open('x') as log:
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0,
        exit_code=result.returncode, seconds=time.monotonic() - started, work=str(work)))
    result.check_returncode()
    gate = json.loads((work / 'gate.json').read_text())
    assert gate['passed']
    write(output / 'gate.json', gate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.plan.read_text())
    inside(spec, args.output) if args.inside else run(spec, args.output)
