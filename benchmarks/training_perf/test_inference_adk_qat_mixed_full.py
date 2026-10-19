from dataclasses import dataclass
from types import SimpleNamespace
import unittest

from inference_adk_qat_mixed_full import promote_mixed_graphs


@dataclass(frozen=True)
class Descriptor:
    cg_mode: str
    num_tokens: int
    num_reqs: int | None
    uniform_token_count: int | None = None
    max_query_len: int | None = None


class MixedFullTests(unittest.TestCase):
    def manager(self):
        decode = Descriptor('FULL', 4, 4, 1)
        mixed4 = Descriptor('PIECEWISE', 4, None)
        mixed8 = Descriptor('PIECEWISE', 8, None)
        return SimpleNamespace(max_num_reqs=4,
            _capture_descs={'FULL': [decode], 'PIECEWISE': [mixed8, mixed4]},
            _candidates={(3, 0): [decode, mixed4], (7, 0): [mixed8]}), decode

    def test_uniform_identity_priority_and_general_request_padding(self):
        manager, original = self.manager()
        piecewise = manager._capture_descs['PIECEWISE']
        promote_mixed_graphs(manager, 'FULL', 'PIECEWISE')
        self.assertIs(manager._candidates[(3, 0)][0], original)
        self.assertEqual(manager._candidates[(3, 0)][1:], [Descriptor('FULL', 4, 4, max_query_len=1),
            Descriptor('FULL', 4, 4, max_query_len=4)])
        self.assertEqual(manager._candidates[(7, 0)], [Descriptor('FULL', 8, 4, max_query_len=8)])
        self.assertEqual([d.num_tokens for d in manager._capture_descs['FULL']], [8, 4, 4, 4])
        self.assertIs(manager._capture_descs['PIECEWISE'], piecewise)
        self.assertTrue(manager._mixed_full_policy['original_piecewise_captures_preserved'])
        self.assertEqual(manager._mixed_full_policy['original_piecewise_graphs'], 2)
        self.assertTrue(manager._mixed_full_policy['uniform_graphs_preserved'])
        self.assertEqual(manager._mixed_full_policy['added_mixed_graphs'], 3)
        self.assertTrue(manager._mixed_full_policy['query_length_paths_preserved'])

    def test_second_installation_is_rejected(self):
        manager, _ = self.manager()
        promote_mixed_graphs(manager, 'FULL', 'PIECEWISE')
        with self.assertRaises(ValueError):
            promote_mixed_graphs(manager, 'FULL', 'PIECEWISE')

    def test_bad_native_priority_is_rejected_before_any_plan_mutation(self):
        manager, _ = self.manager()
        manager._candidates[(3, 0)].reverse()
        captures = dict(manager._capture_descs)
        with self.assertRaisesRegex(ValueError, 'priority'):
            promote_mixed_graphs(manager, 'FULL', 'PIECEWISE')
        self.assertEqual(manager._capture_descs, captures)
        self.assertFalse(hasattr(manager, '_mixed_full_policy'))


if __name__ == '__main__':
    unittest.main()
