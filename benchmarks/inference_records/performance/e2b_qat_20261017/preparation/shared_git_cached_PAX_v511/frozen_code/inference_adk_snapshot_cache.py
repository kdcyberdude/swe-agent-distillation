"""Opt-in native input snapshot copies; every mutable workspace stays private."""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_tree(directory, metadata):
    expected = metadata['inventory']['entries']
    paths = {'.': directory}
    for parent, dirs, files in os.walk(directory, followlinks=False):
        for name in [*dirs, *files]:
            path = Path(parent) / name; paths[str(path.relative_to(directory))] = path
    if paths.keys() != expected.keys(): raise ValueError('Snapshot cache path inventory changed')
    groups = {}
    archive_files = set(metadata['archive_files'])
    for name, path in paths.items():
        info = path.lstat(); row = expected[name]
        if (stat.S_IMODE(info.st_mode), info.st_uid, info.st_gid) != (row['mode'], row['uid'], row['gid']):
            raise ValueError(f'Snapshot cache ownership/mode changed: {name}')
        if row['kind'] == 'file':
            if not stat.S_ISREG(info.st_mode) or info.st_size != row['bytes'] or sha(path) != row['sha256']:
                raise ValueError(f'Snapshot cache bytes changed: {name}')
            if name in archive_files and info.st_mtime_ns != row['mtime_ns']:
                raise ValueError(f'Snapshot cache archive mtime changed: {name}')
            groups.setdefault((info.st_dev, info.st_ino), []).append(name)
        elif row['kind'] == 'directory':
            if not stat.S_ISDIR(info.st_mode): raise ValueError(f'Snapshot cache directory changed: {name}')
        elif row['kind'] == 'symlink':
            if not stat.S_ISLNK(info.st_mode) or os.readlink(path) != row['target']:
                raise ValueError(f'Snapshot cache link changed: {name}')
        else: raise ValueError('Unsupported snapshot cache file type')
    links = sorted(sorted(names) for names in groups.values() if len(names) > 1)
    if links != metadata['inventory']['internal_hardlinks']:
        raise ValueError('Snapshot cache internal hardlinks changed')


def verify(cache, data, selection):
    from swegemma.harness import container_setup
    if not os.statvfs(cache).f_flag & os.ST_RDONLY or not os.statvfs(data).f_flag & os.ST_RDONLY:
        raise ValueError('Snapshot cache and canonical inputs must be read-only mounts')
    manifest = json.loads((cache / 'manifest.json').read_text())
    assert manifest['format'] == 1 and manifest['native_setup_sha256'] == sha(container_setup.__file__)
    assert manifest['tasks_sha256'] == sha(data / 'tasks.jsonl')
    assert manifest['selection_sha256'] == sha(selection)
    chosen = json.loads(selection.read_text())['selected']
    assert set(manifest['entries']) == {r['instance_id'] for r in chosen}
    for instance, entry in manifest['entries'].items():
        assert instance == Path(instance).name and instance not in ('.', '..')
        metadata = cache / f'{instance}.json'
        assert sha(metadata) == entry['metadata_sha256']
        assert sha(data / 'snapshots' / f'{instance}.tgz') == entry['archive_sha256']
        verify_tree(cache / instance, json.loads(metadata.read_text()))
    return manifest


def install(cache, data, selection):
    from swegemma.harness import agent_runner, container_setup
    start = time.monotonic()
    manifest = verify(cache, data, selection)
    original = agent_runner.extract_snapshot
    if hasattr(original, 'snapshot_cache_manifest_sha256'):
        raise RuntimeError('Snapshot cache already installed')
    digest = sha(cache / 'manifest.json')

    @wraps(original)
    def cached(manager, sandbox_id, snapshot_path, *, patch_path=None, base_snapshot_path=None):
        archive = Path(snapshot_path)
        instance = archive.name.removesuffix('.tgz')
        eligible = (type(manager).__name__ == 'SubprocessManager' and patch_path is None
            and base_snapshot_path is None and archive.parent.resolve() == (data / 'snapshots').resolve()
            and archive.name == instance + '.tgz' and instance in manifest['entries'])
        if not eligible:
            print(json.dumps(dict(type='native_snapshot_copy', event='native_fallback',
                instance_id=instance)), file=sys.stderr, flush=True)
            return original(manager, sandbox_id, snapshot_path,
                patch_path=patch_path, base_snapshot_path=base_snapshot_path)
        workspace = Path(manager.sandboxes[sandbox_id]['workspace'])
        try:
            subprocess.run(['/bin/cp', '-a', '--no-preserve=ownership', '--reflink=never',
                str(cache / instance) + '/.', str(workspace)], capture_output=True, check=True, timeout=60)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise container_setup.ContainerSetupError(f'Private snapshot cache copy failed: {instance}') from error
        print(json.dumps(dict(type='native_snapshot_copy', event='private_copy', instance_id=instance,
            manifest_sha256=digest)), file=sys.stderr, flush=True)

    cached.snapshot_cache_manifest_sha256 = digest
    agent_runner.extract_snapshot = cached
    header = dict(type='native_snapshot_cache', entries=len(manifest['entries']), manifest_sha256=digest,
        helper_sha256=sha(__file__), validation_seconds=time.monotonic()-start,
        private_copy=True, cache_readonly=True, native_fallback_preserved=True)
    print(json.dumps(header), flush=True)
    return header
