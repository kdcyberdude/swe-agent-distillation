import json
from pathlib import Path
import tempfile
import unittest
import compact_backup as backup


class BackupTests(unittest.TestCase):
    def test_source_and_configs_survive_bulk_exclusions(self):
        for name in ('proj/app/train.py', 'proj/app/config.yaml', 'proj/app/.env',
                     'proj/app/models/network.py', 'proj/app/optimizer.py', 'gemma_swe_artifacts/run/prepared_sources/scheduler.py'):
            self.assertTrue(backup.keep_file(Path(name), 100), name)
        for name in ('run/model.safetensors', 'run/optimizer.pt', 'run/trainer_state.json',
                     'run/resume_state.json', 'run/training_state.json', 'run/data.parquet'):
            self.assertFalse(backup.keep_file(Path(name), 100, True), name)

    def test_git_objects_preserved_but_lfs_bulk_excluded(self):
        self.assertTrue(backup.keep_file(Path('proj/app/.git/objects/pack/a.pack'), 100_000_000))
        self.assertFalse(backup.keep_file(Path('proj/app/.git/lfs/objects/aa'), 100))
        self.assertTrue(backup.skip_directory(Path('proj/app/.git/lfs')))
        self.assertTrue(backup.skip_directory(Path('gemma_swe_artifacts/run/workspaces')))
        self.assertTrue(backup.skip_directory(Path('gemma_swe_artifacts/run/uv-cache')))
        self.assertTrue(backup.skip_directory(Path('gemma_swe_artifacts/run/plot-dependency-cache')))
        self.assertFalse(backup.skip_directory(Path('gemma_swe_artifacts/run/prepared_sources')))
        self.assertFalse(backup.skip_directory(Path('proj/app/.git/objects')))

    def test_verified_copy_preserves_files_and_symlink_without_following_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source'; dest = root / 'dest'
            source.mkdir(); dest.mkdir()
            (source / 'run.py').write_text('print(42)\n')
            (source / 'model').symlink_to('/not-a-backup-source')
            backup.copy_verified(source, dest, {'files': ['run.py', 'model'], 'errors': []})
            self.assertEqual((dest / 'alex/run.py').read_bytes(), (source / 'run.py').read_bytes())
            self.assertEqual((dest / 'alex/model').readlink(), Path('/not-a-backup-source'))
            self.assertTrue(json.loads((dest / 'verified_summary.json').read_text())['verified'])
            backup.verify_source(source, dest)
            (source / 'run.py').write_text('print(43)\n')
            with self.assertRaises(AssertionError):
                backup.verify_source(source, dest)
            with self.assertRaises(FileExistsError):
                backup.copy_verified(source, dest, {'files': [], 'errors': []})


if __name__ == '__main__':
    unittest.main()
