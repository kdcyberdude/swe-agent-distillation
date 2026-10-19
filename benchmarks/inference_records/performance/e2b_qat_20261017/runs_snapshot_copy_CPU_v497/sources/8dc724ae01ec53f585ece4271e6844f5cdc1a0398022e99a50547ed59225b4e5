from pathlib import Path
import os
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_snapshot_copy_probe import copy_private, equivalent, inventory


class SnapshotCopyTests(unittest.TestCase):
    def fixture(self, root):
        root.mkdir(); (root / 'code').mkdir()
        (root / 'code/a.py').write_text('answer = 42\n')
        (root / 'code/a.py').chmod(0o640)
        os.link(root / 'code/a.py', root / 'linked.py')
        (root / 'alias').symlink_to('code', target_is_directory=True)
        (root / 'dangling').symlink_to('missing')

    def test_private_copy_bytes_modes_symlinks_hardlinks_and_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source, target = root / 'source', root / 'target'
            self.fixture(source); target.mkdir(); copy_private(source, target)
            left, right = inventory(source), inventory(target)
            equivalent(left, right, ['code/a.py', 'linked.py'])
            self.assertEqual(left['internal_hardlinks'], [['code/a.py', 'linked.py']])
            self.assertEqual(left['entries']['alias']['target'], 'code')
            self.assertNotIn('alias/a.py', left['entries'])
            (target / 'code/a.py').write_text('private')
            self.assertEqual((source / 'code/a.py').read_text(), 'answer = 42\n')

    def test_changes_and_shared_inodes_fail(self):
        for change in ('content','mode','symlink','missing','shared'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); source, target = root / 'source', root / 'target'
                self.fixture(source); target.mkdir(); copy_private(source, target)
                if change == 'content': (target / 'code/a.py').write_text('changed')
                elif change == 'mode': (target / 'code/a.py').chmod(0o600)
                elif change == 'symlink':
                    (target / 'dangling').unlink(); (target / 'dangling').symlink_to('other')
                elif change == 'missing': (target / 'linked.py').unlink()
                else:
                    (target / 'linked.py').unlink(); os.link(source / 'linked.py', target / 'linked.py')
                with self.assertRaises(ValueError): equivalent(inventory(source), inventory(target), ['code/a.py'])

    def test_archive_mtime_is_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source, target = root / 'source', root / 'target'
            self.fixture(source); target.mkdir(); copy_private(source, target)
            os.utime(target / 'code/a.py', ns=(1,1))
            with self.assertRaises(ValueError): equivalent(inventory(source), inventory(target), ['code/a.py'])
