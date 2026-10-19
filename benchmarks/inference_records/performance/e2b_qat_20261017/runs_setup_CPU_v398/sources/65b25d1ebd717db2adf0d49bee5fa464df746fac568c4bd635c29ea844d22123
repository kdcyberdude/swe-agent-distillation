"""Check seeded setup after native single-thread ADK preload and real forks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from inference_adk_setup_profile import IMAGE, sha, write


def inside(output, expected):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.path.insert(0, '/reproduction')
    import fork_worker
    assert sha(Path('/native-pip-seed/seed.json')) == expected
    runtime = fork_worker.preload()
    from swegemma.sandbox import subprocess as sandbox
    assert type(sandbox.venv).__name__ == 'SeededVenv'
    assert len(list(Path('/proc/self/task').iterdir())) == 1 and 'torch' not in sys.modules
    children = []
    for index in range(2):
        pid = os.fork()
        if pid == 0:
            import gc
            gc.enable()
            root = output / f'child{index}'
            root.mkdir()
            manager = sandbox.SubprocessManager(base_dir=root)
            started = time.monotonic()
            sid = manager.start()
            result = manager.exec(sid, 'python3 -m pip --version')
            assert result.exit_code == 0
            write(root / 'result.json', dict(passed=True, pid=os.getpid(), seconds=time.monotonic()-started,
                pip=result.stdout, threads=len(list(Path('/proc/self/task').iterdir())),
                torch_imported='torch' in sys.modules, venv=str(manager.sandboxes[sid]['venv'])))
            os._exit(0)
        children.append(pid)
    for pid in children:
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
    assert len(list(Path('/proc/self/task').iterdir())) == 1 and 'torch' not in sys.modules
    write(output / 'preload_witness.json', dict(passed=True, parent_threads=1, torch_imported=False,
        seed_manifest_sha256=expected, native_runtime=str(Path(runtime.__file__)),
        children=[json.loads((output / f'child{i}/result.json').read_text()) for i in range(2)],
        scope='Actual frozen preload and two fresh setup forks only; no actor/grader/GPU or MFU/quality claim.'))


def run(plan, output):
    spec = json.loads(plan.read_text())
    assert all(sha(Path(p)) == h for p, h in spec['source_sha256'].items())
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir()
    (work / 'tmp').mkdir()
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    name = f'e2b-seeded-preload-v396-{os.getpid()}'
    argv = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--cpus=2', '--memory=6g', '--memory-swap=6g',
        '--pids-limit=96', '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'OMP_NUM_THREADS=1',
        '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'TMPDIR=/kaggle/working/tmp',
        '--mount', f'type=bind,src={root / "data"},dst=/kaggle/input/competitions/gemma-4-developer-agent,readonly',
        '--mount', f'type=bind,src={spec["prepared"]},dst=/reproduction,readonly',
        '--mount', f'type=bind,src={spec["seed"]},dst=/native-pip-seed,readonly',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={work},dst=/kaggle/working', '--entrypoint=/opt/adk/bin/python', IMAGE,
        '-B', '/code/inference_adk_seeded_preload_witness.py', '--inside', '--output', '/kaggle/working',
        '--expected', spec['seed_manifest_sha256']]
    write(output / 'launch.json', dict(command=argv))
    started = time.monotonic()
    try:
        with (output / 'preload.log').open('x') as stream:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=90)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    write(output / 'completion.json', dict(passed=result.returncode == 0, exit_code=result.returncode,
        seconds=time.monotonic()-started, work=str(work)))
    result.check_returncode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--expected')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inside(args.output, args.expected) if args.inside else run(args.plan, args.output)
