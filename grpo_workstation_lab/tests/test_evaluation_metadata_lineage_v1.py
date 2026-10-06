"""Focused metadata projection and cross-partition lineage negatives."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import audit_evaluation_metadata_lineage_v1 as source


class Lineage(unittest.TestCase):
    def test_only_allowed_metadata_fields_and_exact_URL_normalization(self):
        class Allowed:
            def get(self, key):
                self.assert_key(key)
                return {'instance_id': 'id1', 'repo': 'Org/Repo', 'base_commit': 'abc',
                    'problem_statement': '# ✨ SAME title!\nhttps://GitHub.com/Org/Repo/issues/42?x=1#frag'}[key]
            def assert_key(self, key):
                if key not in source.FIELDS: raise AssertionError('Forbidden metadata access')
        result = source.metadata(Allowed())
        self.assertEqual(result['normalized_title'], 'same title')
        self.assertEqual(result['issue_urls'], ['https://github.com/org/repo/issues/42'])
        self.assertEqual(set(result) - set(source.FIELDS), {'title', 'normalized_title', 'normalized_text', 'issue_urls'})
        self.assertEqual(source.reference_numbers(result), {'42'})
        related = source.metadata({'instance_id': 'id1', 'repo': 'Org/Repo', 'base_commit': 'abc',
                                   'problem_statement': 'Related: #43. Code value=44. Fixes #45'})
        self.assertEqual(source.reference_numbers(related), {'43', '45'})

    def test_exact_cross_partition_rules_and_disjoint_negative(self):
        rows = [source.metadata({'instance_id': identity, 'repo': 'Org/Repo', 'base_commit': commit,
                                 'problem_statement': text}) for identity, commit, text in (
                    ('id1', 'aaa', 'Case title\nhttps://github.com/Org/Repo/issues/7'),
                    ('id2', 'aaa', 'CASE TITLE!\nhttps://github.com/org/repo/issues/7'),
                    ('id3', 'bbb', 'Distinct unrelated request timeout behavior'))]
        result = source.audit(rows, {'id1': 'train', 'id2': 'validation', 'id3': 'test'}, {'id1': 5, 'id2': 6, 'id3': 7})
        self.assertEqual(len(result['exact_rule_cross_partition']), 1)
        self.assertEqual(result['exact_rule_cross_partition'][0]['reasons'][:3],
            ['same_repo_exact_base_commit', 'same_repo_exact_normalized_title', 'same_repo_shared_issue_URL'])
        self.assertEqual(len(result['TRAIN5_cross_partition_rule_or_similarity_candidates']), 1)
        same_partition = source.audit(rows[:2], {'id1': 'train', 'id2': 'train'}, {'id1': 5, 'id2': 6})
        self.assertEqual(same_partition['exact_rule_cross_partition'], [])


if __name__ == '__main__': unittest.main()
