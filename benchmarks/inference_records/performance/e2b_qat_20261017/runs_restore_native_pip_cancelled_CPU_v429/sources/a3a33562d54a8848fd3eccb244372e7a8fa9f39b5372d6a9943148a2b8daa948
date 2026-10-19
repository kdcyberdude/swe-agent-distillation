"""Compare native and privately seeded subprocess venvs in the pinned ADK image."""
import argparse
import csv
import hashlib
import json
import marshal
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time

from inference_adk_setup_profile import IMAGE, sha, write


def witness(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.path.insert(0, '/adk-code')
    from venv_seed import SeededVenv, relocate_code
    from swegemma.sandbox import subprocess as sandbox
    native_venv = sandbox.venv
    seeded = SeededVenv('/seed')
    manager = sandbox.SubprocessManager(base_dir=output / 'sandboxes', timeout_seconds=30)
    manager.base_dir.mkdir()
    records = []
    environments = {}
    for provider in ('native_before', 'seeded', 'native_after'):
        sandbox.venv = seeded if provider == 'seeded' else native_venv
        times, paths = [], []
        for repeat in range(3):
            started = time.monotonic()
            sid = manager.start()
            times.append(time.monotonic() - started)
            paths.append((sid, manager.sandboxes[sid]['venv']))
        environments[provider] = paths
        records.append(dict(provider=provider, start_seconds=times, median=statistics.median(times)))
    sandbox.venv = native_venv
    gold = environments['native_before'][0][1]
    gold_files = {str(p.relative_to(gold)): p for p in gold.rglob('*') if p.is_file() and not p.is_symlink()}
    comparisons = []
    record_relative = seeded.manifest['record']
    commands = ('pip --version', 'python3 -m pip --version', 'pip --disable-pip-version-check list --format=json', 'pip check',
        'python3 -c ' + shlex.quote('import json,pip,sys,site;print(json.dumps(dict(prefix=sys.prefix,base_prefix=sys.base_prefix,path=sys.path,pip_version=pip.__version__,pip_file=pip.__file__,user_site=site.ENABLE_USER_SITE),sort_keys=True))'))
    for provider, paths in environments.items():
        for repeat, (sid, path) in enumerate(paths):
            files = {str(p.relative_to(path)): p for p in path.rglob('*') if p.is_file() and not p.is_symlink()}
            assert set(files) == set(gold_files), (provider, set(files) ^ set(gold_files))
            counts = dict(source=0, bytecode=0, record=0)
            for relative, actual in files.items():
                expected = gold_files[relative]
                assert actual.stat().st_mode & 0o777 == expected.stat().st_mode & 0o777
                assert actual.stat().st_nlink == 1, (relative, 'shared mutable inode')
                if relative.endswith('.pyc'):
                    a, b = actual.read_bytes(), expected.read_bytes()
                    assert a[:4] == b[:4]
                    left = relocate_code(marshal.loads(a[16:]), str(path), '@ENV@')
                    right = relocate_code(marshal.loads(b[16:]), str(gold), '@ENV@')
                    assert left == right, relative
                    counts['bytecode'] += 1
                elif relative == record_relative:
                    rows = list(csv.reader(actual.read_text().splitlines()))
                    gold_rows = list(csv.reader(expected.read_text().splitlines()))
                    assert [r[0] for r in rows] == [r[0] for r in gold_rows]
                    import base64
                    for name, digest, size in rows:
                        target = (actual.parent.parent / name).resolve()
                        assert target.is_relative_to(path)
                        if digest:
                            data = target.read_bytes()
                            observed = 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
                            assert observed == digest and int(size) == len(data), name
                    counts['record'] += 1
                else:
                    assert actual.read_bytes().replace(str(path).encode(), b'@ENV@') == expected.read_bytes().replace(str(gold).encode(), b'@ENV@'), relative
                    counts['source'] += 1
            comparisons.append(dict(provider=provider, repeat=repeat, compared_files=len(files), **counts))
    command_results = []
    for command in commands:
        pair = []
        for provider in ('native_before', 'seeded', 'native_after'):
            sid, path = environments[provider][0]
            result = manager.exec(sid, command)
            root = str(path.parent)
            pair.append(dict(provider=provider, exit_code=result.exit_code,
                stdout=result.stdout.replace(root, '@SANDBOX@'), stderr=result.stderr.replace(root, '@SANDBOX@')))
        assert all({k: v for k, v in row.items() if k != 'provider'} == {k: v for k, v in pair[0].items() if k != 'provider'} for row in pair), command
        command_results.append(dict(command=command, outputs=pair))
    _, mutated = environments['seeded'][0]
    victim_relative = next(r for r in seeded.manifest['files'] if r.endswith('/pip/__init__.py'))
    seed_digest = sha(Path('/seed') / victim_relative)
    (mutated / victim_relative).write_text('# Deliberately mutate only this disposable test venv.\n')
    assert sha(Path('/seed') / victim_relative) == seed_digest
    assert all(sha(path / victim_relative) == seed_digest for _, path in environments['seeded'][1:])
    sandbox.venv = seeded
    fresh_sid = manager.start()
    assert sha(manager.sandboxes[fresh_sid]['venv'] / victim_relative) == seed_digest
    sandbox.venv = native_venv
    write(output / 'witness.json', dict(passed=True, timings=records, comparisons=comparisons,
        command_results=command_results, immutable_seed=True, private_mutation_isolated=True,
        fresh_environment_unpoisoned=True, files_per_environment=len(gold_files),
        scope='Actual-image CPU setup/bytecode/package/CLI/private-file witness; no task actor, '
              'grader, numerical/model change, serving throughput, quality or MFU qualification.'))
    print(json.dumps(dict(passed=True, timings=records, compared_environments=len(comparisons))), flush=True)


def run(plan, output):
    spec = json.loads(plan.read_text())
    assert all(sha(p) == digest for p, digest in spec['source_sha256'].items())
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir()
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    common = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--cpus=2', '--memory=4g', '--memory-swap=4g', '--pids-limit=96',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'TMPDIR=/work/tmp',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={root / "benchmarks/official_adk"},dst=/adk-code,readonly',
        '--mount', f'type=bind,src={work},dst=/work']
    (work / 'tmp').mkdir()
    seed_command = common + ['--mount', f'type=bind,src={spec["original_venv"]},dst=/original,readonly',
        '--entrypoint=/opt/adk/bin/python', IMAGE, '-B', '-c',
        'import sys;from pathlib import Path;sys.path.insert(0,"/adk-code");from venv_seed import make_seed;'
        'make_seed(Path("/original"),sys.argv[1],Path("/work/seed"))', spec['original_prefix']]
    commands = [seed_command, common + ['--mount', f'type=bind,src={work / "seed"},dst=/seed,readonly',
        '--entrypoint=/opt/adk/bin/python', IMAGE, '-B', '/code/inference_adk_venv_seed_witness.py', '--inside', '--output', '/work']]
    write(output / 'launch.json', dict(commands=commands))
    started = time.monotonic()
    for index, command in enumerate(commands):
        name = f'e2b-venv-seed-v393-{os.getpid()}-{index}'
        command[2:2] = ['--name', name]
        try:
            with (output / f'phase{index}.log').open('x') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
        finally:
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
        if result.returncode:
            write(output / 'completion.json', dict(passed=False, phase=index, exit_code=result.returncode,
                seconds=time.monotonic() - started, work=str(work)))
            result.check_returncode()
    write(output / 'completion.json', dict(passed=True, seconds=time.monotonic() - started, work=str(work)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    witness(args.output) if args.inside else run(args.plan, args.output)
