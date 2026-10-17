import unittest
from pathlib import Path
from prepare import SOURCE,OLD,NEW
class CastTests(unittest.TestCase):
    def test_only_numerator_BF16_cast_changes(self):
        original=SOURCE.read_text();candidate=(Path(__file__).parent/'gemma4_attention_probability_cast.cuh').read_text()
        self.assertEqual(candidate.replace(NEW,OLD),original)
        self.assertIn('denominator+=probability;',candidate)
        self.assertIn('accumulator[j]/denominator',candidate)
        self.assertEqual(original.count('__syncthreads()'),candidate.count('__syncthreads()'))
    def test_rounding_is_before_value_multiply(self):
        candidate=(Path(__file__).parent/'gemma4_attention_probability_cast.cuh').read_text()
        self.assertIn('float(type::bfloat16_t(probability))*float(v[',candidate)
        self.assertNotIn('type::bfloat16_t(probability*',candidate)
if __name__=='__main__':unittest.main()
