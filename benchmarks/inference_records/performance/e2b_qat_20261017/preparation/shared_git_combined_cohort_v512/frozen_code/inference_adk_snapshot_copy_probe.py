"""Compare native extraction with private copies of native input-only snapshots."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import resource
import stat
import subprocess
import sys
import tarfile
import time

from inference_adk_setup_profile import IMAGE, INSTANCES, sha, write

DATA = Path('/kaggle/input/competitions/gemma-4-developer-agent')


def inventory(directory):
    root_info = directory.lstat()
    entries = {'.': dict(kind='directory', mode=stat.S_IMODE(root_info.st_mode),
        uid=root_info.st_uid, gid=root_info.st_gid)}
    identities, groups = {}, {}
    for parent, dirs, files in os.walk(directory, followlinks=False):
        for name in [*dirs, *files]:
            path = Path(parent) / name; info = path.lstat()
            relative = str(path.relative_to(directory))
            row = dict(mode=stat.S_IMODE(info.st_mode), uid=info.st_uid, gid=info.st_gid)
            if stat.S_ISLNK(info.st_mode): row.update(kind='symlink', target=os.readlink(path))
            elif stat.S_ISDIR(info.st_mode): row.update(kind='directory')
            elif stat.S_ISREG(info.st_mode):
                row.update(kind='file', bytes=info.st_size, sha256=sha(path), mtime_ns=info.st_mtime_ns)
                identities[relative] = [info.st_dev, info.st_ino]
                groups.setdefault((info.st_dev, info.st_ino), []).append(relative)
            else: raise ValueError(f'Unsupported snapshot entry: {relative}')
            entries[relative] = row
    return dict(entries=entries, identities=identities,
        internal_hardlinks=sorted(sorted(paths) for paths in groups.values() if len(paths) > 1))


def equivalent(left, right, archive_files):
    if left['entries'].keys() != right['entries'].keys():
        raise ValueError('Snapshot path inventory differs')
    for name, row in left['entries'].items():
        other = right['entries'][name]
        # Native Git initialization creates incidental files with fresh timestamps.
        # Archive-provided regular files retain their represented native mtime.
        keys = set(row) - (set() if name in archive_files else {'mtime_ns'})
        if keys != set(other) - (set() if name in archive_files else {'mtime_ns'}) or any(row[k] != other[k] for k in keys):
            raise ValueError(f'Native snapshot bytes/metadata differ: {name}')
    if left['internal_hardlinks'] != right['internal_hardlinks']:
        raise ValueError('Internal hardlink relationships differ')
    if set(map(tuple, left['identities'].values())) & set(map(tuple, right['identities'].values())):
        raise ValueError('Writable file inode shared between private trees')


def copy_private(source, target):
    subprocess.run(['/bin/cp', '-a', '--no-preserve=ownership', '--reflink=never',
        str(source) + '/.', str(target)], check=True, timeout=60)


def native():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    sys.path.insert(0, '/reproduction')
    import fork_worker
    fork_worker.preload()
    from swegemma.harness import agent_runner, container_setup
    from swegemma.sandbox.subprocess import SubprocessManager
    assert len(list(Path('/proc/self/task').iterdir())) == 1 and 'torch' not in sys.modules
    return container_setup, SubprocessManager


def manager_for(cls, output):
    output.mkdir()
    return cls(timeout_seconds=60, base_dir=output)


def build(spec, output):
    assert sha('/native-pip-seed/seed.json') == spec['seed_manifest_sha256']
    setup, cls = native()
    assert sha(setup.__file__) == spec['native_setup_sha256']
    config = type('Config', (), dict(wheels_dir=DATA / 'wheels'))()
    items = []
    for instance in INSTANCES:
        manager = manager_for(cls, output / instance)
        sid = manager.start(); setup.setup_container_wheels(manager, sid, config)
        archive = DATA / 'snapshots' / f'{instance}.tgz'
        setup.extract_snapshot(manager, sid, archive)
        workspace = Path(manager.sandboxes[sid]['workspace'])
        target = Path('/snapshot-cache') / instance; target.mkdir()
        copy_private(workspace, target)
        with tarfile.open(archive) as stream:
            archive_files = [str(Path(r.name)) for r in stream.getmembers() if r.isfile() or r.islnk()]
        original, copied = inventory(workspace), inventory(target)
        equivalent(original, copied, archive_files)
        write(Path('/snapshot-cache') / f'{instance}.json', dict(instance_id=instance,
            archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
            archive_files=archive_files, inventory=copied))
        items.append(dict(instance_id=instance, entries=len(copied['entries']),
            bytes=sum(r.get('bytes', 0) for r in copied['entries'].values())))
    write(output / 'build.json', dict(passed=True, items=items,
        native_setup_sha256=sha(setup.__file__), actor_or_grader_used=False))


def compare(spec, output):
    assert sha('/native-pip-seed/seed.json') == spec['seed_manifest_sha256']
    setup, cls = native()
    assert sha(setup.__file__) == spec['native_setup_sha256']
    assert os.statvfs('/snapshot-cache').f_flag & os.ST_RDONLY
    tasks = {r['instance_id']: r for line in (DATA / 'tasks.jsonl').open()
             if (r := json.loads(line))['instance_id'] in INSTANCES}
    config = type('Config', (), dict(wheels_dir=DATA / 'wheels'))()
    trials, mutation = [], []
    for instance in INSTANCES:
        source = Path('/snapshot-cache') / instance
        manifest = json.loads((source.parent / f'{instance}.json').read_text())
        archive = DATA / 'snapshots' / f'{instance}.tgz'
        assert sha(archive) == manifest['archive_sha256']
        reference = inventory(source)
        assert reference == manifest['inventory']
        previous, baselines, candidate = [], [], None
        for repeat in range(2):
            for provider in ('native_before', 'cached', 'native_after'):
                label = f'{instance}-{repeat}-{provider}'
                manager = manager_for(cls, output / label)
                sid = manager.start(); setup.setup_container_wheels(manager, sid, config)
                workspace = Path(manager.sandboxes[sid]['workspace'])
                before = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
                start = time.monotonic()
                if provider == 'cached': copy_private(source, workspace)
                else: setup.extract_snapshot(manager, sid, archive)
                elapsed = time.monotonic() - start
                after = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
                state = inventory(workspace)
                equivalent(reference, state, manifest['archive_files'])
                current_inodes = set(map(tuple, state['identities'].values()))
                if any(current_inodes & control for control in previous):
                    raise ValueError('Writable inode shared with another live environment')
                write(output / f'{label}.json', state)
                setup.setup_git_exclude(manager, sid)
                setup.install_editable_package(manager, sid)
                setup.install_test_dependencies(manager, sid, tasks[instance]['repo'], config=config)
                setup.setup_workspace_test_config(manager, sid, repo=tasks[instance]['repo'])
                setup.setup_baseline_commit(manager, sid, 'baseline')
                result = manager.exec(sid, 'git status --porcelain && git rev-parse _swegemma_baseline^{tree}')
                assert result.exit_code == 0 and len(result.stdout.strip()) == 40
                baselines.append(result.stdout.strip())
                previous.append(set(map(tuple, inventory(workspace)['identities'].values())))
                trials.append(dict(instance_id=instance, repeat=repeat, provider=provider,
                    extraction_seconds=elapsed,
                    cpu_seconds=sum(a.ru_utime+a.ru_stime-b.ru_utime-b.ru_stime for a,b in zip(after,before)),
                    input_blocks=sum(a.ru_inblock-b.ru_inblock for a,b in zip(after,before)),
                    output_blocks=sum(a.ru_oublock-b.ru_oublock for a,b in zip(after,before)),
                    entries=len(state['entries']), baseline_tree=result.stdout.strip()))
                if provider == 'cached': candidate = workspace
        assert len(set(baselines)) == 1
        name = next(n for n,r in reference['entries'].items()
            if r['kind'] == 'file' and not n.startswith('.git/') and r['mode'] & stat.S_IWUSR)
        original = sha(source / name)
        (candidate / name).write_bytes(b'private mutation')
        (candidate / name).chmod(0o600)
        assert sha(source / name) == original
        try: (source / name).write_bytes(b'forbidden')
        except OSError as error: assert error.errno == errno.EROFS
        else: raise AssertionError('Cache unexpectedly writable')
        fresh = output / f'{instance}-fresh'; fresh.mkdir(); copy_private(source, fresh)
        equivalent(reference, inventory(fresh), manifest['archive_files'])
        assert inventory(source) == reference
        mutation.append(dict(instance_id=instance, path=name, readonly_cache=True,
            mutation_isolated=True, future_private_copy_unchanged=True))
    write(output / 'comparison.json', dict(passed=True, trials=trials, mutation=mutation,
        native_setup_sha256=sha(setup.__file__), actor_or_grader_used=False,
        scope='Two native/cached/native repeats per input. All pre-baseline files/modes/owners/'
            'symlinks/archive mtimes and internal hardlinks match, with distinct cross-tree regular '
            'inodes and equal native baseline trees. Standalone CPU timing only, no serving/quality claim.'))


def run(spec, output):
    assert all(sha(p) == h for p,h in spec['source_sha256'].items())
    assert all(sha(Path(spec['prepared']) / name) == h for name,h in spec['prepared_sources_sha256'].items())
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable, '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_snapshot_copy_probe'], stdout=log, stderr=subprocess.STDOUT, check=True)
    work = Path(spec['work']); assert work.is_relative_to('/alex/gemma_swe_artifacts')
    assert os.statvfs(work.parent).f_bavail * os.statvfs(work.parent).f_frsize >= 32*2**30
    work.mkdir(); cache = work / 'cache'; cache.mkdir()
    root = Path(__file__).resolve().parents[2]
    receipts = []
    for mode in ('build', 'compare'):
        directory = work / mode; directory.mkdir(); (directory / 'tmp').mkdir()
        name = f'e2b-snapshot-copy-{mode}-{os.getpid()}'
        argv = ['docker','run','--rm','--name',name,'--pull=never','--runtime=runc',
            '--network=none','--read-only','--cap-drop=ALL','--user',f'{os.getuid()}:{os.getgid()}',
            '--cpus=2','--memory=6g','--memory-swap=6g','--pids-limit=96',
            '--cpuset-cpus='+','.join(map(str,sorted(os.sched_getaffinity(0)))),
            '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1',
            '-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1','-e','TMPDIR=/kaggle/working/tmp',
            '--mount',f'type=bind,src={root / "data"},dst={DATA},readonly',
            '--mount',f'type=bind,src={spec["prepared"]},dst=/reproduction,readonly',
            '--mount',f'type=bind,src={spec["seed"]},dst=/native-pip-seed,readonly',
            '--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
            '--mount',f'type=bind,src={spec["plan"]},dst=/plan.json,readonly',
            '--mount',f'type=bind,src={directory},dst=/kaggle/working',
            '--mount',f'type=bind,src={cache},dst=/snapshot-cache'+(',readonly' if mode=='compare' else ''),
            '--entrypoint=/opt/adk/bin/python',IMAGE,'-B','/code/inference_adk_snapshot_copy_probe.py',
            '--inside',mode,'--plan','/plan.json','--output','/kaggle/working']
        write(output / f'{mode}_launch.json', dict(command=argv))
        start = time.monotonic()
        try:
            with (output / f'{mode}.log').open('x') as log:
                result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        finally: subprocess.run(['docker','rm','-f',name], capture_output=True, timeout=15)
        receipts.append(dict(mode=mode, exit_code=result.returncode, seconds=time.monotonic()-start))
        write(output / f'{mode}_receipt.json', receipts[-1]); result.check_returncode()
    write(output / 'completion.json', dict(passed=True, work=str(work), receipts=receipts,
        comparison_sha256=sha(work / 'compare/comparison.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inside', choices=('build','compare'))
    parser.add_argument('--plan', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); spec = json.loads(args.plan.read_text())
    {'build':build,'compare':compare}[args.inside](spec,args.output) if args.inside else run(spec,args.output)
