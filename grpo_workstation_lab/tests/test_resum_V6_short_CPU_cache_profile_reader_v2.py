"""Two-line staged reader correction; real Path/SHA checks, no runtime proofs."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import torch
import launch_BASE_cache_matched_cycle_parent_v2 as diagnostic
import native_V6_short_CPU_cache_source_compatibility_v1 as profile


class ReaderCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),'')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):self.assertFalse(torch.cuda.is_initialized())

    def test_snapshot_preserved_and_exact_two_line_change(self):
        previous=LAB/'reports/source_snapshots/native_V6_short_CPU_cache_source_compatibility_v1_before_diagnostic_Path_fix.py'
        receipt=json.loads((LAB/'reports/resum_V6_short_CPU_cache_profile_v1_sealed_reader_preservation_receipt.json').read_text())
        self.assertEqual(hashlib.sha256(previous.read_bytes()).hexdigest(),receipt['original_reader']['sha256'])
        expected=previous.read_text().replace("LAB / 'reports/resum_V6_short_CPU_cache_profile_v1_CPU_candidate.json'",
            "LAB / 'reports/resum_V6_short_CPU_cache_profile_v2_CPU_candidate.json'").replace(
            'import launch_BASE_cache_matched_cycle_parent_v1 as diagnostic',
            'import launch_BASE_cache_matched_cycle_parent_v2 as diagnostic')
        self.assertEqual(Path(profile.__file__).read_text(),expected)
        self.assertEqual(sum(left!=right for left,right in zip(previous.read_text().splitlines(),expected.splitlines())),2)
        parsed=ast.parse(expected)
        self.assertTrue(any(isinstance(node,ast.Import) and node.names[0].name=='launch_BASE_cache_matched_cycle_parent_v2' for node in ast.walk(parsed)))

    def test_real_saved_review_JSON_string_and_Path_boundary_and_wrong_SHA(self):
        path=LAB/'reports/BASE_cache_matched_cycle_v1_independent_source_review.json'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(diagnostic.c.checked(str(path),digest),diagnostic.c.checked(path,digest))
        self.assertEqual(diagnostic.c.checked(str(path),digest)['status'],'pass_CPU_source_scope_only')
        with self.assertRaises(RuntimeError):diagnostic.c.checked(str(path),'0'*64)

    def test_real_source_review_cannot_be_actual_complete_cycle(self):
        path=LAB/'reports/BASE_cache_matched_cycle_v1_independent_source_review.json'
        with self.assertRaises(RuntimeError):diagnostic.verify_complete_cycle({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})

    def test_all_existing_role_imports_bind_new_shared_packet_without_copies(self):
        import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as learner
        import launch_resum_native_K6_update_parent_v5 as update
        import single5090_native_policy_actor_parent_v5 as actor
        import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v4 as collector
        import resum_native_K6_restore_only_v3 as restore
        import launch_resum_native_K6_restore_parent_v4 as restore_parent
        self.assertEqual(profile.PACKET,LAB/'reports/resum_V6_short_CPU_cache_profile_v2_CPU_candidate.json')
        for value in (learner.SOURCE_RECORD,update.PACKET,restore.SOURCE_RECORD,restore.RESTORE_PACKET,restore_parent.PARENT_PACKET):
            self.assertEqual(value,profile.PACKET)
        self.assertIs(actor.updated,profile);self.assertIs(collector.export_reader,profile)
        original=json.loads((LAB/'reports/resum_V6_short_CPU_cache_profile_v1_CPU_candidate.json').read_text())
        for name in original['seven_runtime_leaves']:
            if name.endswith('native_V6_short_CPU_cache_source_compatibility_v1.py'):continue
            path=LAB/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),original['source_sha256'][str(path.relative_to(ROOT))])


if __name__=='__main__':unittest.main(verbosity=2)
