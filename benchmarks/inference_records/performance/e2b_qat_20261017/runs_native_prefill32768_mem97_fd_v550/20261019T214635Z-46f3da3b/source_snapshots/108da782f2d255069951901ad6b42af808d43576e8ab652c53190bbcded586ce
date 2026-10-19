"""Use immutable snapshot pack objects through Git's native alternates mechanism."""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import tarfile


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def make_seed(data, instances, output):
    output.mkdir()
    entries, files = {}, {}
    for instance in instances:
        assert re.fullmatch(r'[A-Za-z0-9_-]+', instance)
        snapshot = data / 'snapshots' / f'{instance}.tgz'
        entry = dict(instance=instance, bytes=snapshot.stat().st_size, sha256=sha(snapshot),
            objects=f'{instance}/objects', files=[])
        seen = set()
        with tarfile.open(snapshot, 'r|gz') as archive:
            for member in archive:
                name = PurePosixPath(member.name.removeprefix('./'))
                if name.parts[:3] != ('.git', 'objects', 'pack'):
                    continue
                assert not name.is_absolute() and '..' not in name.parts
                if member.isdir():
                    continue
                assert member.isfile() and len(name.parts) >= 4
                relative = str(Path(instance, 'objects', *name.parts[2:]))
                assert relative not in seen
                seen.add(relative)
                target = output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open('xb') as destination:
                    shutil.copyfileobj(source, destination, 2**20)
                target.chmod(member.mode & 0o777)
                files[relative] = dict(bytes=target.stat().st_size, sha256=sha(target),
                    mode=target.stat().st_mode & 0o777)
                entry['files'].append(relative)
        entries[snapshot.name] = entry
    manifest = dict(entries=entries, files=files)
    with (output / 'manifest.json').open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    return manifest


class SharedGitObjects:
    def __init__(self, data, seed):
        self.data, self.seed = Path(data), Path(seed)
        assert os.statvfs(self.seed).f_flag & os.ST_RDONLY
        self.manifest = json.loads((self.seed / 'manifest.json').read_text())
        for relative, expected in self.manifest['files'].items():
            source = self.seed / relative
            assert source.resolve().is_relative_to(self.seed.resolve())
            assert source.stat().st_size == expected['bytes'] and sha(source) == expected['sha256']
            assert source.stat().st_mode & 0o777 == expected['mode']
        for name, expected in self.manifest['entries'].items():
            source = self.data / 'snapshots' / name
            assert os.statvfs(source).f_flag & os.ST_RDONLY
            assert source.stat().st_size == expected['bytes'] and sha(source) == expected['sha256']

    def wrap(self, original):
        @wraps(original)
        def extract(manager, sandbox, snapshot, *, patch_path=None, base_snapshot_path=None):
            snapshot = Path(snapshot)
            entry = self.manifest['entries'].get(snapshot.name)
            eligible = (entry and entry['files'] and patch_path is None and base_snapshot_path is None
                and snapshot.resolve() == (self.data / 'snapshots' / snapshot.name).resolve()
                and not callable(getattr(manager, 'extract_archive_to_container', None)))
            if not eligible:
                return original(manager, sandbox, snapshot, patch_path=patch_path,
                    base_snapshot_path=base_snapshot_path)
            expected = (f'(tar --no-same-owner -I pigz -xf /tmp/{snapshot.name} -C /workspace 2>/dev/null'
                f' || tar --no-same-owner -xzf /tmp/{snapshot.name} -C /workspace) && rm -f /tmp/{snapshot.name}')
            proxy = _ExtractionProxy(manager, sandbox, expected)
            result = original(proxy, sandbox, snapshot, patch_path=None, base_snapshot_path=None)
            assert proxy.intercepted == 1, 'Pinned native archive command was not intercepted exactly once'
            objects = self.seed / entry['objects']
            command = ('mkdir -p /workspace/.git/objects/info /workspace/.git/objects/pack && '
                "printf '%s\\n' " + shlex.quote(str(objects)) +
                ' >> /workspace/.git/objects/info/alternates')
            added = manager.exec(sandbox, command)
            if added.exit_code != 0:
                raise RuntimeError('Failed to attach the read-only Git object seed')
            # Refresh private stat data without rewriting already-present blobs to a read-only alternate.
            refreshed = manager.exec(sandbox, 'cd /workspace && git update-index -q --refresh')
            if refreshed.exit_code not in (0, 1):
                raise RuntimeError('Failed to refresh the private Git index')
            return result
        return extract


class _ExtractionProxy:
    def __init__(self, manager, sandbox, expected):
        self.manager, self.sandbox, self.expected = manager, sandbox, expected
        self.intercepted = 0

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def exec(self, sandbox, command, *args, **kwargs):
        if sandbox == self.sandbox and command == self.expected:
            self.intercepted += 1
            command = command.replace('tar --no-same-owner ',
                'tar --exclude=.git/objects/pack --exclude=./.git/objects/pack --no-same-owner ')
        return self.manager.exec(sandbox, command, *args, **kwargs)


def install(data, seed):
    from swegemma.harness import agent_runner, container_setup
    shared = SharedGitObjects(data, seed)
    original = container_setup.extract_snapshot
    assert agent_runner.extract_snapshot is original
    wrapped = shared.wrap(original)
    container_setup.extract_snapshot = agent_runner.extract_snapshot = wrapped

    def restore():
        assert container_setup.extract_snapshot is agent_runner.extract_snapshot is wrapped
        container_setup.extract_snapshot = agent_runner.extract_snapshot = original
    return restore
