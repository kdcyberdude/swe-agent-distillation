"""CPU interval/cohort safeguards; no runtime imports or inference."""
import unittest
from audit import union_seconds,longest_prefix,replay_inventory
class Measurement(unittest.TestCase):
    def test_union_does_not_double_count_concurrency(self):
        self.assertEqual(union_seconds([(0,4),(2,7),(9,15)],1,10),7)
        self.assertEqual(union_seconds([(0,600),(300,900)],0,600),600)
    def test_exact_common_prefix(self):
        self.assertEqual(longest_prefix([1,2,3],[1,2,4]),2)
        self.assertEqual(longest_prefix([],[]),0)
    def test_retained_public_cohort_is_majority_long_and_context_safe(self):
        for model,record in replay_inventory().items():
            self.assertEqual(record['selected_count'],12)
            self.assertGreater(record['selected_20K_26K_count']/record['selected_count'],.5)
            self.assertTrue(all(r['prompt_tokens']+record['original_maximum_output_tokens']<=32768 for r in record['selected']))
if __name__=='__main__':unittest.main()
