"""Default-off original reset/reference-grader preparation for canonical TRAIN40.

Root allocates CPU and Docker before --reset or --grader. Reference fix and test
patch remain confined to the original verifier and never enter acting context.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SELECTION = HERE/'baseline32k-small-grpo-task40-selection-v1.json'
SELECTION_SHA = '084842abdc20442287e4726e7db7bd109f37a9051b0960e9f299ef4e75aaf947'
RUNNER_SHA = '83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863'
IMAGE_ID = 'sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def prepare(mode, output):
    require(os.environ.get('BASELINE32K_TASK40_ROOT_PREP_ADMITTED') == '1'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Explicit root CPU preparation allocation required')
    require(os.sched_getaffinity(0) == ({46} if mode == 'reset' else {43}), 'Exact allocated preparation CPU required')
    def expired(signum, frame):
        raise TimeoutError('Root-bounded preparation exceeded180s')

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(180)
    began = time.monotonic()
    require(sha(SELECTION) == SELECTION_SHA, 'Canonical selection changed')
    selection = json.loads(SELECTION.read_text())
    require(selection['task_number'] == 40 and selection['instance_id'] == 'rich_3468'
            and selection['selected_partition_roles'] == ['train'], 'Canonical TRAIN40 required')
    runner_path = ROOT/'benchmarks/run_one.py'
    require(sha(runner_path) == RUNNER_SHA, 'Original verifier/reset source changed')
    spec = importlib.util.spec_from_file_location('_original_TRAIN40_runner', runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    task = runner.load_task('rich_3468')
    with (ROOT/'data/tasks.jsonl').open('rb') as stream:
        line = next(value for index, value in enumerate(stream, 1)
                    if index == selection['dataset_row']['line_number']).rstrip(b'\r\n')
    require(hashlib.sha256(line).hexdigest() == selection['dataset_row']['raw_line_sha256']
            and json.loads(line) == task, 'Exact selected original dataset row required')
    require(task['repo'] == 'Textualize/rich'
            and task['base_commit'] == 'ae15db600976a7999d21653002f338d0761b180c'
            and task['created_at'] == '2024-08-26T13:28:30Z', 'Selected original task metadata changed')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    original_command = runner.command
    deadline = began+180

    def bounded(argv, *, cwd=None, timeout=None):
        return original_command(argv, cwd=cwd, timeout=min(timeout or 45, 45, max(1, deadline-time.monotonic())))

    runner.command = bounded
    report = dict(task_number=40, instance_id=task['instance_id'], mode=mode,
        selection_sha256=SELECTION_SHA, original_runner_sha256=RUNNER_SHA,
        source_sha256=sha(__file__), original_semantics_unchanged=True,
        GPU_framework_calls=0, actor_rollouts=0, root_dispatch_authority=False)
    try:
        if mode == 'reset':
            resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
            url = 'https://api.github.com/repos/Textualize/rich/git/commits/'+task['base_commit']
            request = urllib.request.Request(url, headers={'Accept':'application/vnd.github+json', 'User-Agent':'gemma-swe-bounded-reset-proof'})
            with urllib.request.urlopen(request, timeout=20) as response:
                upstream = response.read(2**20+1)
                require(response.status == 200 and len(upstream) <= 2**20, 'Bounded primary commit response required')
            commit = json.loads(upstream)
            require(commit['sha'] == task['base_commit'], 'Primary upstream commit differs')
            (output/'upstream-commit.json').write_bytes(upstream)
            snapshot = ROOT/'data/snapshots/rich_3468.tgz'
            require(snapshot.stat().st_size == selection['snapshot_stat']['compressed_size_bytes'], 'Selected snapshot stat differs')
            with tempfile.TemporaryDirectory(prefix='baseline32k-TRAIN40-reset-') as temporary:
                workspace = runner.start_workspace({'instance_id': task['instance_id']}, Path(temporary)/'original-reset')
                commands = [bounded(['git', 'rev-parse', 'HEAD'], cwd=workspace),
                    bounded(['git', 'rev-parse', 'HEAD^{tree}'], cwd=workspace),
                    bounded(['git', 'status', '--porcelain=v1', '--untracked-files=all', '--ignored'], cwd=workspace)]
                require(all(row.returncode == 0 for row in commands)
                        and commands[1].stdout.strip() == commit['tree']['sha'] and not commands[2].stdout,
                        'Fresh original snapshot must match the exact clean upstream tree')
                disk = sum(path.stat().st_size for path in Path(temporary).rglob('*') if path.is_file())
                require(disk <= 4*2**30, 'Bounded temporary snapshot disk exceeded')
            report.update(passed=True, Docker_calls=0, snapshot_sha256=sha(snapshot),
                primary_upstream_url=url, primary_upstream_sha256=hashlib.sha256(upstream).hexdigest(),
                reset=dict(schema='published_fast_import_snapshot_reset_v2', base_commit=task['base_commit'],
                    snapshot_head=commands[0].stdout.strip(), snapshot_tree=commands[1].stdout.strip(),
                    upstream_tree=commit['tree']['sha'], fresh_index_worktree_clean=True),
                actual_temporary_disk_bytes=disk, temporary_removed=True)
        else:
            os.environ['GRPO_LAB_BOUNDED_DOCKER'] = '1'
            original_args = runner.docker_args
            runner.docker_args = lambda workspace, network='none': [*original_args(workspace, network=network), '--cpuset-cpus=43,44']
            image = bounded(['docker', 'image', 'inspect', runner.IMAGE, '--format', '{{.Id}}'])
            require(image.returncode == 0 and image.stdout.strip() == IMAGE_ID, 'Pinned original public grader image required')
            results = {}
            for arm, patch in [('reference', task['patch']), ('baseline', '')]:
                directory = output/arm
                directory.mkdir()
                results[arm] = runner.verify(task, patch, directory)
                (output/'partial.json').write_text(json.dumps(results, indent=2)+'\n')
            require(results['reference']['resolved'] is True and results['reference']['pytest_exit_code'] == 0
                    and results['baseline']['resolved'] is False and results['baseline']['failure_stage'] == 'pytest'
                    and results['baseline']['pytest_exit_code'] == 1
                    and all(row['excluded_tests'] == [] for row in results.values()), 'Original reference pass/baseline failure without exclusions required')
            report.update(passed=True, actual_image_id=image.stdout.strip(), results=results,
                CPU_affinity=[43], Docker_CPU_affinity=[43, 44], Docker_RAM_GiB=8,
                scope='Original reference control only; fixes/test patch never forwarded to actor, and no policy reward or training qualification inferred.')
    except BaseException as error:
        report.update(passed=False, error=type(error).__name__+': '+str(error))
        raise
    finally:
        if mode == 'grader':
            subprocess.run(['docker', 'rm', '-f', f'verify-{os.getpid()}-rich_3468'], capture_output=True, timeout=10)
        report.update(seconds=time.monotonic()-began, worker_seconds=180, command_seconds=45)
        write(output/'result.json', report)
        signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--reset', action='store_true')
    group.add_argument('--grader', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.reset or args.grader:
        require(args.output is not None, 'Unique retained output directory required')
        prepare('reset' if args.reset else 'grader', args.output)
    else:
        print('{"default_off":true,"GPU_Docker_framework_calls":0,"task_number":40}')
