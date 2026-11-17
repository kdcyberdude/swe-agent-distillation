"""Copy verified snapshot trees without pack writes or archive decompression."""
from functools import wraps
from pathlib import Path
import shlex
import time

from shared_git_objects import SharedGitObjects


class CachedSharedGit:
    def __init__(self, data, seed, cache, selection):
        from inference_adk_snapshot_cache import verify
        started = time.monotonic()
        self.shared = SharedGitObjects(data, seed)
        self.cache = Path(cache)
        self.manifest = verify(self.cache, Path(data), Path(selection))
        for name, entry in self.shared.manifest['entries'].items():
            assert self.manifest['entries'][entry['instance']]['archive_sha256'] == entry['sha256']
        self.validation_seconds = time.monotonic() - started

    def wrap(self, original):
        shared_extract = self.shared.wrap(original)

        @wraps(original)
        def extract(manager, sandbox, snapshot, *, patch_path=None, base_snapshot_path=None):
            snapshot = Path(snapshot)
            entry = self.shared.manifest['entries'].get(snapshot.name)
            eligible = (entry and entry['files'] and type(manager).__name__ == 'SubprocessManager'
                and patch_path is None and base_snapshot_path is None
                and snapshot.resolve() == (self.shared.data / 'snapshots' / snapshot.name).resolve()
                and not callable(getattr(manager, 'extract_archive_to_container', None)))
            if not eligible:
                return original(manager, sandbox, snapshot, patch_path=patch_path,
                    base_snapshot_path=base_snapshot_path)
            native = (f'(tar --no-same-owner -I pigz -xf /tmp/{snapshot.name} -C /workspace 2>/dev/null'
                f' || tar --no-same-owner -xzf /tmp/{snapshot.name} -C /workspace) && rm -f /tmp/{snapshot.name}')
            expected = native.replace('tar --no-same-owner ',
                'tar --exclude=.git/objects/pack --exclude=./.git/objects/pack --no-same-owner ')
            tree = self.cache / entry['instance']
            assert tree.resolve().is_relative_to(self.cache.resolve())
            pipeline = ('tar --format=posix --exclude=.git/objects/pack --exclude=./.git/objects/pack -C '
                + shlex.quote(str(tree)) + ' -cf - . | tar --no-same-owner -xpf - -C /workspace')
            replacement = 'bash -o pipefail -c ' + shlex.quote(pipeline) + f' && rm -f /tmp/{snapshot.name}'
            proxy = _CachedCopy(manager, sandbox, expected, replacement)
            result = shared_extract(proxy, sandbox, snapshot)
            assert proxy.intercepted == 1, 'Pinned pack-excluding extraction command was not intercepted once'
            return result
        return extract

    def install(self):
        from swegemma.harness import agent_runner, container_setup
        original = container_setup.extract_snapshot
        assert agent_runner.extract_snapshot is original
        wrapped = self.wrap(original)
        agent_runner.extract_snapshot = container_setup.extract_snapshot = wrapped

        def restore():
            assert agent_runner.extract_snapshot is container_setup.extract_snapshot is wrapped
            agent_runner.extract_snapshot = container_setup.extract_snapshot = original
        return restore


class _CachedCopy:
    def __init__(self, manager, sandbox, expected, replacement):
        self.manager, self.sandbox = manager, sandbox
        self.expected, self.replacement = expected, replacement
        self.intercepted = 0

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def exec(self, sandbox, command, *args, **kwargs):
        if sandbox == self.sandbox and command == self.expected:
            self.intercepted += 1
            command = self.replacement
        return self.manager.exec(sandbox, command, *args, **kwargs)
