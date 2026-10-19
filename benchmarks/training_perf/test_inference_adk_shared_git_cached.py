import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'official_adk'))
from shared_git_cached_snapshot import CachedSharedGit, _CachedCopy


class CachedSharedGitTests(unittest.TestCase):
    def test_proxy_requires_exact_sandbox_and_command(self):
        calls = []
        manager = SimpleNamespace(exec=lambda *args, **kwargs: calls.append((args, kwargs)), marker=object())
        proxy = _CachedCopy(manager, 'a', 'native', 'cached')
        proxy.exec('b', 'native')
        proxy.exec('a', 'native ')
        proxy.exec('a', 'native', timeout=5)
        self.assertEqual([row[0][1] for row in calls], ['native', 'native ', 'cached'])
        self.assertEqual(calls[-1][1], dict(timeout=5))
        self.assertEqual(proxy.intercepted, 1)
        self.assertIs(proxy.marker, manager.marker)

    def test_unsupported_paths_keep_original_manager_and_arguments(self):
        cached = object.__new__(CachedSharedGit)
        cached.shared = SimpleNamespace(data=Path('/data'), manifest=dict(entries={}), wrap=lambda f: f)
        calls = []
        wrapped = cached.wrap(lambda *args, **kwargs: calls.append((args, kwargs)))
        manager = object()
        wrapped(manager, 'sandbox', Path('/data/snapshots/unknown.tgz'), patch_path=Path('/patch'))
        self.assertIs(calls[-1][0][0], manager)
        self.assertEqual(calls[-1][1], dict(patch_path=Path('/patch'), base_snapshot_path=None))

    def test_copy_preserves_fractional_mtime_modes_and_hardlinks(self):
        root = Path(tempfile.mkdtemp(prefix='cached-git-timestamp-'))
        tree = root / 'cache/task_1'; tree.mkdir(parents=True)
        source = tree / 'payload'; source.write_bytes(b'original input')
        source.chmod(0o654)
        stamp = 1_700_000_000_123456789
        os.utime(source, ns=(stamp, stamp)); os.link(source, tree / 'linked')
        pack = tree / '.git/objects/pack'; pack.mkdir(parents=True)
        (pack / 'ignored.pack').write_bytes(b'pack')
        data = root / 'data'; snapshot = data / 'snapshots/task_1.tgz'
        cached = object.__new__(CachedSharedGit)
        cached.cache = root / 'cache'
        cached.shared = SimpleNamespace(data=data, wrap=lambda f: f,
            manifest=dict(entries={'task_1.tgz': dict(files=['pack'], instance='task_1')}))
        native = ('(tar --no-same-owner -I pigz -xf /tmp/task_1.tgz -C /workspace 2>/dev/null'
            ' || tar --no-same-owner -xzf /tmp/task_1.tgz -C /workspace) && rm -f /tmp/task_1.tgz')
        native = native.replace('tar --no-same-owner ',
            'tar --exclude=.git/objects/pack --exclude=./.git/objects/pack --no-same-owner ')

        class SubprocessManager:
            def __init__(self, destination, gnu=False):
                self.destination, self.gnu = destination, gnu

            def exec(self, sid, command):
                command = command.replace('/workspace', str(self.destination)).replace(
                    '/tmp/task_1.tgz', str(root / 'unused.tgz'))
                if self.gnu:
                    command = command.replace('--format=posix', '--format=gnu')
                return subprocess.run(command, shell=True, executable='/bin/bash', capture_output=True)

        wrapped = cached.wrap(lambda manager, sid, path, **kwargs: manager.exec(sid, native))
        for name, gnu in [('pax', False), ('gnu_control', True)]:
            destination = root / name; destination.mkdir()
            result = wrapped(SubprocessManager(destination, gnu), 'sandbox', snapshot)
            self.assertEqual(result.returncode, 0, result.stderr)
        copied = root / 'pax/payload'
        self.assertEqual(copied.read_bytes(), source.read_bytes())
        self.assertEqual(copied.stat().st_mtime_ns, stamp)
        self.assertEqual(copied.stat().st_mode & 0o777, 0o654)
        self.assertEqual(copied.stat().st_ino, (root / 'pax/linked').stat().st_ino)
        self.assertNotEqual(copied.stat().st_ino, source.stat().st_ino)
        self.assertFalse((root / 'pax/.git/objects/pack/ignored.pack').exists())
        self.assertNotEqual((root / 'gnu_control/payload').stat().st_mtime_ns, stamp)


if __name__ == '__main__':
    unittest.main()
