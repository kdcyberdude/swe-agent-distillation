"""Fresh saved rows/provenance with unchanged small common-head math."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import matched_cast_outlier_common_head_v1 as entry
from test_genuine_outlier_common_head_5090_v1 import CommonHeadTests


class FreshCommonHeadTests(unittest.TestCase):
    def manifest(self):
        reference_path = entry.ROOT / 'grpo_workstation_lab/experiments/MATCHEDCASTFIRSTCALLWORLD3V1/rank_0_result.json'
        reference = json.loads(reference_path.read_text())
        evidence_path = Path(reference['first_call_evidence']['path'])
        evidence = json.loads(evidence_path.read_text())
        source = entry.ROOT / 'grpo_workstation_lab/adapters/real5_matched_cast_first_call_v1.py'
        pins = {**evidence['source_sha256'], str(evidence_path.relative_to(entry.ROOT)): entry.first.sha(evidence_path),
            str(source.relative_to(entry.ROOT)): entry.first.sha(source)}
        return {'head_rows_source': str(Path(reference['worst_head_rows_path']).relative_to(entry.ROOT)),
            'original4090_head_scores': str(reference_path.relative_to(entry.ROOT)),
            'actor_arithmetic_candidate': evidence['actor_arithmetic_candidate'], 'optimizer_admission': False,
            'source_sha256': pins, 'action_indices': [row['action_index'] for row in reference['worst_actions']],
            'target_ids': [row['token_id'] for row in reference['worst_actions']]}

    def test_actual_fresh_saved_rows_and_wrong_scope_rejection(self):
        manifest = self.manifest()
        self.assertEqual(entry.validate_cpu_sources(manifest), [121,182,200,123,21,62,34,84])
        for alteration in ('old_saved', 'old_reference', 'target', 'index', 'actor92', 'optimizer'):
            wrong = copy.deepcopy(manifest)
            if alteration == 'old_saved': wrong['head_rows_source'] = 'grpo_workstation_lab/experiments/GENUINEEPISODEWORLD3REPLAY3/rank_0_head_rows.pt'
            elif alteration == 'old_reference': wrong['original4090_head_scores'] = 'old92.json'
            elif alteration == 'target': wrong['target_ids'][0] += 1
            elif alteration == 'index': wrong['action_indices'][0] += 1
            elif alteration == 'actor92': wrong['actor_arithmetic_candidate'] = 'QATSERVICEV92'
            elif alteration == 'optimizer': wrong['optimizer_admission'] = True
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                entry.validate_cpu_sources(wrong)

    def test_frozen_math_helpers_unchanged_and_exact_two_binding_sites(self):
        self.assertIs(entry.head_details, entry.frozen.head_details)
        self.assertIs(entry.difference, entry.frozen.difference)
        self.assertEqual((entry._binding.rows_replaced, entry._binding.gpus_replaced), (1,1))
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
