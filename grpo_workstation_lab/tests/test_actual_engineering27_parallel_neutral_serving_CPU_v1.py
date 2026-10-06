"""Focused refusal checks; fixtures do not qualify live serving."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'orchestration/read_actual_engineering27_parallel_neutral_serving_v1.py'
spec = importlib.util.spec_from_file_location('neutral_serving_readout', SOURCE)
readout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readout)


class FocusedChecks(unittest.TestCase):
    def test_default_dry_never_reads_live_state_or_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'report.json'
            with patch.object(readout, 'REPORT', report), \
                    patch.object(readout.frozen, 'sources_and_entries', side_effect=AssertionError('live source gate')), \
                    patch.object(readout.frozen, 'actual_export_gate', side_effect=AssertionError('export gate')), \
                    patch.object(readout.frozen, 'selected_snapshot', side_effect=AssertionError('live snapshot')), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                readout.main([])
            self.assertEqual(json.loads(output.getvalue())['status'], 'default_dry_no_live_checks_no_write')
            self.assertFalse(report.exists())

    def test_incomplete_probe_rejected_before_join(self):
        with tempfile.TemporaryDirectory() as directory:
            lab = Path(directory)
            probe = lab / 'experiments' / 'probe'
            probe.mkdir(parents=True)
            manifest = {'root_authorized_once': True, 'resource_request': {'artifact_root': str(probe)},
                'original_service_owner': {}, 'workers': [], 'adapter_tensor_sha256': readout.EXPORT_SHA}
            fake = SimpleNamespace(actor=SimpleNamespace(ARTIFACT=lab / 'actor'),
                join=lambda *args: self.fail('incomplete result must not reach join'))
            with patch.object(readout, 'G', lab), \
                    patch.object(readout.importlib, 'import_module', return_value=fake), \
                    patch.object(readout.frozen, 'load', side_effect=[manifest, {'status': 'failed'}]):
                with self.assertRaisesRegex(RuntimeError, 'Complete honest four-request'):
                    readout.saved_group('5090', {}, probe, {'adapter_tensor_sha256': readout.EXPORT_SHA},
                        {}, {'workers': []}, {})

    def test_pinned_artifact_change_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / 'raw.json'
            artifact.write_text('{}')
            pins = {}
            with patch.object(readout, 'R', root):
                self.assertEqual(readout.pin(artifact, pins), hashlib.sha256(b'{}').hexdigest())
                artifact.write_text('{"changed":true}')
                with self.assertRaisesRegex(RuntimeError, 'Proof changed'):
                    readout.pin(artifact, pins)


if __name__ == '__main__':
    unittest.main()
