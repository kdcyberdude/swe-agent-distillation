"""Gate a frozen combined cache preload and its two private async setup forks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from inference_adk_setup_profile import IMAGE, sha, write


def inside(spec, output):
    assert os.getuid() == os.getgid() == 0 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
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
        assert timing['seconds'] < 120, 'Cache-specific120second readiness bound exceeded'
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
    write(output / 'gate.json', dict(passed=True, uid=0, gid=0,
        preload_seconds=timing['seconds'], readiness_bound_seconds=120,
        async_private_forks=len(result['children']), native_baseline_trees=True,
        parent_single_threaded=True, torch_imported=False,
        scope='Actual new frozen combined-cache/pip preload and two private async setups only. '
              'All16native stages and original observation/restoration gates pass. Complete '
              'immutable-input validation is inside the timed readiness bound. No GPU/model/'
              'actor/grader, serving MFU or task-quality qualification.'))


def run(spec, output):
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    assert all(sha(Path(spec['prepared']) / path) == digest
        for path, digest in spec['prepared_sources_sha256'].items())
    proof = json.loads(Path(spec['cohort_gate']).read_text())
    assert proof['passed'] and proof['canonical_inputs'] == 129
    assert proof['cache_verified_after_all_mutations'] and proof['seed_verified_after_all_mutations']
    output.mkdir(parents=True)
    work = Path(spec['work']); assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir(); work.chmod(0o777); (work / 'tmp').mkdir(mode=0o777); (work / 'tmp').chmod(0o777)
    root = Path(__file__).resolve().parents[2]
    name = 'e2b-combined-preload-' + str(os.getpid())
    argv = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user=0:0',
        '--cpus=2', '--memory=6g', '--memory-swap=6g', '--pids-limit=128',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'TMPDIR=/kaggle/working/tmp',
        '--mount', f'type=bind,src={root / "data"},dst=/kaggle/input/competitions/gemma-4-developer-agent,readonly',
        '--mount', f'type=bind,src={spec["prepared"]},dst=/reproduction,readonly',
        '--mount', f'type=bind,src={spec["seed"]},dst=/native-pip-seed,readonly',
        '--mount', f'type=bind,src={spec["git_seed"]},dst=/git-seed,readonly',
        '--mount', f'type=bind,src={spec["snapshot_cache"]},dst=/snapshot-cache,readonly',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
        '--mount', f'type=bind,src={work},dst=/kaggle/working', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_combined_preload.py', '--inside', '--plan', '/plan.json', '--output', '/kaggle/working']
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'preload.log').open('x') as stream:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0,
        exit_code=result.returncode, seconds=time.monotonic() - started, work=str(work)))
    result.check_returncode()
    for name in ['gate.json', 'preload_time.json', 'witness.json']:
        write(output / name, json.loads((work / name).read_text()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.plan.read_text())
    inside(spec, args.output) if args.inside else run(spec, args.output)
