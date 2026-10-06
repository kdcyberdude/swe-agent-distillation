"""CPU-only checks for lease source provenance."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orchestration"))
import lease_run


class LeaseSnapshotTest(unittest.TestCase):
    def test_archives_exact_bytes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapters = root / "grpo_workstation_lab/adapters"
            adapters.mkdir(parents=True)
            entry = adapters / "entry.py"
            imported = adapters / "helper.py"
            entry_bytes = b"import helper\nfrom extra import value\nprint(helper.value, value)\n"
            entry.write_bytes(entry_bytes)
            imported.write_bytes(b"value = 1\n")
            (adapters / "extra.py").write_bytes(b"value = 2\n")
            manifest = root / "grpo_workstation_lab/experiments/T/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest_bytes = b'{"command": ["entry.py"]}\n'
            manifest.write_bytes(manifest_bytes)
            artifact = manifest.parent
            with patch.object(lease_run, "ROOT", root), patch.object(
                    lease_run, "LOCAL_SOURCE_DIRS", (adapters, root / "benchmarks")):
                hashes = lease_run.snapshot_code(manifest, manifest_bytes, [str(entry)], artifact)
                snapshot = artifact / "code_snapshot"
                self.assertEqual((snapshot / entry.relative_to(root)).read_bytes(), entry_bytes)
                self.assertEqual((snapshot / imported.relative_to(root)).read_bytes(), imported.read_bytes())
                self.assertEqual((snapshot / (adapters / "extra.py").relative_to(root)).read_bytes(), b"value = 2\n")
                self.assertEqual((snapshot / manifest.relative_to(root)).read_bytes(), manifest_bytes)
                self.assertEqual(hashes[str(entry.relative_to(root))], hashlib.sha256(entry_bytes).hexdigest())
                self.assertEqual(hashes[str(manifest.relative_to(root))], hashlib.sha256(manifest_bytes).hexdigest())
                entry.write_bytes(b"changed\n")
                with self.assertRaises(FileExistsError):
                    lease_run.snapshot_code(manifest, manifest_bytes, [str(entry)], artifact)
                self.assertEqual((snapshot / entry.relative_to(root)).read_bytes(), entry_bytes)

    def test_missing_entry_fails_before_creating_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            manifest.write_bytes(b"{}")
            with patch.object(lease_run, "ROOT", root):
                with self.assertRaisesRegex(RuntimeError, "no Python entry"):
                    lease_run.snapshot_code(manifest, b"{}", ["torchrun", "--standalone"], root)
            self.assertFalse((root / "code_snapshot").exists())

    def test_venv_script_is_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            manifest.write_bytes(b"{}")
            entry = root / "benchmarks/.venv/bin/script.py"
            entry.parent.mkdir(parents=True)
            entry.write_bytes(b"pass\n")
            with patch.object(lease_run, "ROOT", root):
                with self.assertRaisesRegex(RuntimeError, "not a local file"):
                    lease_run.snapshot_code(manifest, b"{}", [str(entry)], root)
            self.assertFalse((root / "code_snapshot").exists())


if __name__ == "__main__":
    unittest.main()
