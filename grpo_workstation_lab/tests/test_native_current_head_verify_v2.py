"""Saved actual nonce origin, mismatched identity rejection and source retention."""
import ast
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import native_current_head_verify_v2 as verify


class NonceChecks(unittest.TestCase):
    def setUp(self):
        self.artifact = verify.source.LAB / 'experiments/RESUMHEADACTING5090V1'
        self.manifest = verify.source.load(self.artifact / 'manifest.json')
        self.resident = verify.source.load(self.artifact / 'resident/resident-pp0-85985.json')
        self.worker = {'pid': self.resident['pid']}
        self.invocation = self.resident['invocation_id']

    def test_actual_saved_activation_nonce_is_independent_from_actual_kernel_boot(self):
        nonce = verify.activation_nonce(self.artifact, self.manifest, self.worker, self.invocation, self.resident)
        self.assertEqual(nonce, '970034548f5f510a')
        proof_path = verify.source.LAB / 'reports/root_current_model_full_hash_and_identity_resume_v2.json'
        proof = verify.source.checkpoint_gate({'path': str(proof_path), 'sha256': verify.source.sha(proof_path)})
        self.assertNotEqual(nonce, proof['boot_id'])
        self.assertEqual(proof['sha256'], verify.head.BASE_SHA)

    def test_wrong_nonce_type_and_actual_activation_invocation_are_rejected(self):
        wrong = {**self.resident, 'boot_id': 'da7be0d7-c26b-4dcf-88e9-f26046ca90e9'}
        with self.assertRaisesRegex(ValueError, 'activation nonce required'):
            verify.activation_nonce(self.artifact, self.manifest, self.worker, self.invocation, wrong)
        with self.assertRaisesRegex(ValueError, 'nonce origin differs'):
            verify.activation_nonce(self.artifact, self.manifest, self.worker, 'wrong-invocation', self.resident)

    def test_all3PP_scoring_and_kernel_identity_checks_remain_in_exact_source_transform(self):
        original = ast.parse(inspect.getsource(verify._previous_verify_v1.verify_call))
        changed = verify._tree
        old = ast.unparse(original)
        new = ast.unparse(changed)
        self.assertEqual(old.replace("proof['boot_id']", 'activation_nonce(artifact, manifest, worker, invocation, r)', 1), new)
        self.assertIn('source.checkpoint_gate(', new)
        self.assertIn("checkpoint['recorded_full_sha256'] == proof['sha256']", new)
        self.assertIn('verify_density_rows(case, workers, raw, committed)', new)
        self.assertIs(verify.verify_call.__globals__, verify.__dict__)


if __name__ == '__main__':
    unittest.main()
