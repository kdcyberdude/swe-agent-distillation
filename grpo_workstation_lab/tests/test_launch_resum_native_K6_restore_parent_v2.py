"""Current-boot receipt gate and preserved six-rank restore routing on CPU."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import launch_resum_native_K6_restore_parent_v2 as parent
import native_current_density_probe_v1 as native


class CurrentRestoreReceiptChecks(unittest.TestCase):
    def args(self, **changes):
        return NS(**({'update': None, 'execute': False, 'id': 'RESUMNATIVEK6RESTORE1',
            'model_receipt': None, 'model_receipt_sha': None} | changes))

    def test_original_worker_and_source_contract_are_preserved(self):
        self.assertEqual(parent.WORKER, parent.previous.WORKER)
        for name in ('actual_inputs', 'validate_manifest_without_writing', 'execute', '_build_v1'):
            self.assertIs(getattr(parent, name).__globals__, parent.__dict__)
        manifest, ready = parent.build(self.args())
        self.assertIsNone(manifest)
        self.assertEqual(ready['optimizer_steps'], 0)
        self.assertEqual(ready['physical_gpu_indices'], list(range(6)))

    def test_receipt_is_explicit_checked_and_old_boot_rejected_before_export(self):
        old = parent.previous.MODEL_PROOF
        with self.assertRaisesRegex(RuntimeError, 'explicit current model receipt'):
            parent.build(self.args(update=G / 'experiments/NOT_AN_EXPORT'))
        with self.assertRaisesRegex(RuntimeError, 'Both current'):
            parent.build(self.args(model_receipt=old))
        with self.assertRaisesRegex(RuntimeError, 'Frozen dispatch source changed'):
            parent.build(self.args(model_receipt=old, model_receipt_sha='0' * 64))
        with self.assertRaisesRegex(ValueError, 'Fresh root full-hash'):
            parent.build(self.args(model_receipt=old, model_receipt_sha=parent.p.sha(old)))

    def test_actual_current_receipt_reaches_unchanged_build_with_exact_path_and_sha(self):
        receipt = G / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'
        sha = 'e8c8ae80fa94af816d463bb8bf1839286a4808501324d8315b5f71b504927ab0'
        with patch.object(parent, '_build_v1', return_value=(None, {'CPU_fixture': True})) as build:
            self.assertEqual(parent.build(self.args(model_receipt=receipt, model_receipt_sha=sha)),
                (None, {'CPU_fixture': True}))
            build.assert_called_once()
            self.assertEqual(parent.MODEL_PROOF, receipt.resolve())
            self.assertEqual(parent.MODEL_PROOF_SHA, sha)
        # A genuine receipt is read and file identity checked; the 23GB model is not rehashed.
        self.assertEqual(native.checkpoint_gate({'path': str(receipt), 'sha256': sha})['boot_id'],
            Path('/proc/sys/kernel/random/boot_id').read_text().strip())


if __name__ == '__main__':
    unittest.main()
