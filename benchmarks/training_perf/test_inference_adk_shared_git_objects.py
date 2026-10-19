"""CPU regressions for archive selection and native extraction interception."""
import io
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest

from benchmarks.official_adk.shared_git_objects import make_seed, sha, SharedGitObjects, _ExtractionProxy


class SharedObjectsTests(unittest.TestCase):
    def archive(self, members):
        root = Path(tempfile.mkdtemp(prefix='git-object-fixture-'))
        (root / 'snapshots').mkdir()
        with tarfile.open(root / 'snapshots/task_1.tgz', 'w:gz') as archive:
            for name, kind in members:
                member = tarfile.TarInfo(name)
                member.mode = 0o444
                member.type = kind
                member.size = 4 if kind == tarfile.REGTYPE else 0
                member.linkname = '/outside' if kind == tarfile.SYMTYPE else ''
                archive.addfile(member, io.BytesIO(b'pack') if member.size else None)
        return root

    def test_seed_contains_only_original_pack_members(self):
        root = self.archive([('./.git/objects/pack/a.pack', tarfile.REGTYPE),
            ('.git/objects/pack/a.idx', tarfile.REGTYPE), ('source.py', tarfile.REGTYPE)])
        manifest = make_seed(root, ['task_1'], root / 'seed')
        self.assertEqual(set(manifest['files']), {'task_1/objects/pack/a.pack', 'task_1/objects/pack/a.idx'})
        self.assertEqual(manifest['entries']['task_1.tgz']['sha256'], sha(root / 'snapshots/task_1.tgz'))
        for name, expected in manifest['files'].items():
            self.assertEqual((root / 'seed' / name).read_bytes(), b'pack')
            self.assertEqual(expected['mode'], 0o444)

    def test_pack_traversal_symlink_and_duplicate_are_rejected(self):
        for members in [
            [('.git/objects/pack/../../escape', tarfile.REGTYPE)],
            [('.git/objects/pack/link', tarfile.SYMTYPE)],
            [('.git/objects/pack/a', tarfile.REGTYPE)] * 2,
        ]:
            with self.subTest(members=members):
                root = self.archive(members)
                with self.assertRaises(AssertionError):
                    make_seed(root, ['task_1'], root / 'seed')

    def test_proxy_changes_both_tar_branches_only_for_exact_command(self):
        calls = []
        manager = SimpleNamespace(exec=lambda *args, **kwargs: calls.append((args, kwargs)), marker=object())
        expected = '(tar --no-same-owner -I pigz -xf /tmp/a -C /workspace || tar --no-same-owner -xzf /tmp/a -C /workspace)'
        proxy = _ExtractionProxy(manager, 'sandbox', expected)
        proxy.exec('other', expected)
        proxy.exec('sandbox', expected + ' ')
        proxy.exec('sandbox', expected, timeout=7)
        self.assertEqual(calls[0][0][1], expected)
        self.assertEqual(calls[1][0][1], expected + ' ')
        self.assertEqual(calls[2][0][1].count('--exclude=.git/objects/pack'), 2)
        self.assertEqual(calls[2][1], dict(timeout=7))
        self.assertEqual(proxy.intercepted, 1)
        self.assertIs(proxy.marker, manager.marker)

    def test_unsupported_inputs_keep_original_manager_and_arguments(self):
        shared = object.__new__(SharedGitObjects)
        shared.data, shared.seed = Path('/data'), Path('/seed')
        shared.manifest = dict(entries={'task_1.tgz': dict(files=['pack'])})
        calls = []
        wrapped = shared.wrap(lambda *args, **kwargs: calls.append((args, kwargs)))
        normal, direct = object(), SimpleNamespace(extract_archive_to_container=lambda: None)
        for manager, path, options in [
            (normal, '/data/snapshots/task_1.tgz', dict(patch_path=Path('/patch'))),
            (normal, '/data/snapshots/task_1.tgz', dict(base_snapshot_path=Path('/base'))),
            (normal, '/elsewhere/task_1.tgz', {}),
            (normal, '/data/snapshots/unknown.tgz', {}),
            (direct, '/data/snapshots/task_1.tgz', {}),
        ]:
            wrapped(manager, 'sandbox', Path(path), **options)
            self.assertIs(calls[-1][0][0], manager)
            self.assertEqual(calls[-1][0][2], Path(path))
            self.assertEqual(calls[-1][1], dict(patch_path=options.get('patch_path'),
                base_snapshot_path=options.get('base_snapshot_path')))


if __name__ == '__main__':
    unittest.main()
