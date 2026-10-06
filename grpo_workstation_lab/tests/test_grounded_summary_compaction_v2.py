"""Focused fenced-JSON acceptance and evidence ID rejection checks."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import grounded_summary_compaction_v2 as grounded


class GroundedJSONTest(unittest.TestCase):
    def test_whole_json_fence_keeps_known_ids_without_fallback(self):
        catalog = {2: {"id": 2, "type": "issued_shell_text", "file_effects": "unverified"},
                   3: {"id": 3, "type": "returned_observation", "issued_command_id": 2,
                       "shell_status": "exit code 2", "quotes": ["SyntaxError: invalid syntax"]},
                   4: {"id": 4, "type": "issued_shell_text", "file_effects": "unverified"}}
        memory, proof = grounded.select_memory('```json\n{"retain": [4]}\n```', catalog, {2, 3})
        self.assertFalse(proof["proposal_fallback_used"])
        self.assertEqual(proof["selected_ids"], [2, 3, 4])
        self.assertIn("SyntaxError: invalid syntax", memory)

    def test_prose_unknown_noninteger_or_excess_ids_still_fall_back(self):
        catalog = {2: {"id": 2, "type": "issued_shell_text", "file_effects": "unverified"}}
        proposals = ['Done.\n```json\n{"retain": [2]}\n```', '{"retain": [9]}',
                     '{"retain": ["2"]}', '{"retain": [true]}',
                     json.dumps({"retain": [2] * 17})]
        for proposal in proposals:
            with self.subTest(proposal=proposal):
                _, proof = grounded.select_memory(proposal, catalog, {2})
                self.assertTrue(proof["proposal_fallback_used"])
                self.assertEqual(proof["protected_ids"], [2])


if __name__ == "__main__":
    unittest.main()
