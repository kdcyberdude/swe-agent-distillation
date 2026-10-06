"""Only the changed cleanup, plus unchanged tiny V1 source fixtures."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import qat_short_outer_checkpoint_MLP_v2 as candidate
import test_qat_short_outer_checkpoint_MLP_v1 as old


class Cleanup(unittest.TestCase):
    def test_missing_and_replaced_binding_cleanup_then_refusal(self):
        with patch.object(old, 'candidate', candidate):
            for remove in (True, False):
                fixture = old.Fixture()
                with self.assertRaisesRegex(ValueError, 'ownership changed'):
                    with candidate.short_outer_checkpoint_mlp_scope(fixture.policy, [2], enabled=True) as row:
                        if remove: del fixture.layers[0].mlp.forward
                        else: fixture.layers[0].mlp.forward = lambda x: x
                self.assertTrue(row['closed'] and row['all_original_forwards_restored'])
                self.assertIsNone(candidate._ACTIVE)
                self.assertTrue(all('forward' not in vars(layer.mlp) for layer in fixture.layers))
                with candidate.short_outer_checkpoint_mlp_scope(fixture.policy, [2], enabled=True): pass


if __name__ == '__main__':
    with patch.object(old, 'candidate', candidate):
        suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(old.CPU),
            unittest.defaultTestLoader.loadTestsFromTestCase(Cleanup)])
        result = unittest.TextTestRunner().run(suite)
    sys.exit(not result.wasSuccessful())
