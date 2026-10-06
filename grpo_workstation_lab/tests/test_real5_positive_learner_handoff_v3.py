"""The updater must reject caller-authored receipt and review chains."""

from pathlib import Path
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "tests"))
import qat_full_update as learner
import real5_positive_learner_handoff_v3 as handoff
from test_real5_positive_learner_handoff_v2 import PositiveTests


class ClosedHandoffTests(unittest.TestCase):
    def setUp(self):
        self.fixture = PositiveTests("test_complete_linked_fixture_produces_positive_proof_but_no_launch_authorization")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_self_hashed_forged_receipts_cannot_pass_real_updater_entrypoint(self):
        records, proof = handoff.build_consistency(
            self.fixture.fixture.group_path, source_sha256=self.fixture.source_sha,
            attestations=self.fixture.index,
            parent_manifest_path=self.fixture.parent_manifest_path,
            parent_manifest_sha256=self.fixture.parent_manifest_sha)
        self.assertEqual(len(records), 6)
        self.assertGreater(proof["reward_variance"], 0)
        self.assertFalse(proof["learner_compatible"])
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "prepared"
            handoff.write_consistency(output, records, proof)
            prepared = output / handoff.OUTPUT_NAME
            provenance = output / handoff.PROOF_NAME
            with self.assertRaisesRegex(ValueError, "evaluation record only"):
                learner.verify_preparation(prepared, provenance, self.fixture.source_sha)
            # A caller can rewrite its proof and compute new hashes, but it
            # cannot supply the parent-owned approval registry to this call.
            proof.update(learner_compatible=True, optimizer_admission=True,
                         independent_update_launch_authorized=True)
            provenance.write_text(__import__("json").dumps(proof))
            with self.assertRaisesRegex(ValueError, "registry is absent"):
                learner.verify_preparation(prepared, provenance, self.fixture.source_sha)


if __name__ == "__main__":
    unittest.main()
