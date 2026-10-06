from pathlib import Path
import unittest
from unittest.mock import patch

import native_offline_search_v2 as probe


class OriginalIDTests(unittest.TestCase):
    def test_replacement_id_never_removed_or_overwrites_original(self):
        receipt = {"container_id": "a" * 64, "cleanup": {}}
        with patch.object(probe.prior, "inspect_owned", return_value=("b" * 64, {})), \
                patch.object(probe.probe, "checked") as command:
            probe.reconcile(Path("/tmp/owned"), receipt, "owned", "marker", launch_confirmed=True)
        command.assert_not_called()
        self.assertEqual(receipt["container_id"], "a" * 64)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("Original container ID changed", receipt["unresolved_container"]["reason"])

    def test_original_id_removal_and_absence(self):
        receipt = {"container_id": "a" * 64, "cleanup": {}}
        with patch.object(probe.prior, "inspect_owned", side_effect=[("a" * 64, {}), None]), \
                patch.object(probe.probe, "checked") as command:
            probe.reconcile(Path("/tmp/owned"), receipt, "owned", "marker", launch_confirmed=True)
        command.assert_called_once_with(["docker", "rm", "-f", "a" * 64], timeout=20)
        self.assertTrue(receipt["cleanup"]["named_container_absent"])

    def test_confirmed_without_original_id_never_removes(self):
        receipt = {"container_id": None, "cleanup": {}}
        with patch.object(probe.prior, "inspect_owned", return_value=("b" * 64, {})), \
                patch.object(probe.probe, "checked") as command:
            probe.reconcile(Path("/tmp/owned"), receipt, "owned", "marker", launch_confirmed=True)
        command.assert_not_called()
        self.assertIn("no saved original", receipt["unresolved_container"]["reason"])


if __name__ == "__main__":
    unittest.main()
