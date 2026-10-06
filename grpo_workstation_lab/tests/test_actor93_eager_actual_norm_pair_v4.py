"""Meta ABI and safe post-wrap mode arm switch; CPU only."""
import ast
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import actor93_eager_actual_norm_pair_world3_replay_v4 as replay


class FreshNormPairChecks(unittest.TestCase):
    def test_meta_same1053keys220trainables_and421_dispatchers(self):
        reference=replay.factory.make_policy(replay.native.BASE)
        policy=replay.make_policy(replay.native.BASE)
        self.assertEqual(tuple(reference.state_dict()),tuple(policy.state_dict()))
        self.assertEqual(len(policy.state_dict()),1053)
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertEqual(sum(hasattr(m,'_actor_native_marlin_spec') for m in policy.modules()),410)
        norms=replay.norm_modules(policy)
        self.assertEqual(len(norms),421);self.assertEqual(sum(m.with_scale for m in norms),361)
        self.assertTrue(all(m.forward.__func__ is replay.norm_dispatch for m in norms))
        self.assertTrue(all(m._eager_replay_norm_mode == 'Torch' for m in norms))
        # Simulate unavailable/stateful FSDP views: setters must never query them.
        with (patch.object(policy,'state_dict',side_effect=AssertionError('post-wrap state_dict')),
             patch.object(policy,'named_parameters',side_effect=AssertionError('post-wrap parameter views'))):
            for mode in ('literal','C_native','Torch'):
                replay.set_norm_arm(policy,mode)
                self.assertTrue(all(m._eager_replay_norm_mode == mode for m in norms))
            with self.assertRaises(ValueError):replay.set_norm_arm(policy,'unknown')
        self.assertFalse(torch.cuda.is_initialized())

    def test_dispatch_delegates_exact_old_or_literal_method(self):
        policy=replay.make_policy(replay.native.BASE);norms=replay.norm_modules(policy)
        weighted=next(m for m in norms if m.with_scale);unweighted=next(m for m in norms if not m.with_scale)
        inputs=object()
        with (patch.object(replay.literal,'previous_weighted',return_value='weighted') as old_w,
             patch.object(replay.literal,'previous_unweighted',return_value='V') as old_v,
             patch.object(replay.literal,'chunked_forward',return_value='literal') as literal,
             patch.object(replay.eager,'chunked_forward',return_value='C') as eager):
            self.assertEqual(weighted(inputs),'weighted');self.assertEqual(unweighted(inputs),'V')
            old_w.assert_called_once_with(weighted,inputs);old_v.assert_called_once_with(unweighted,inputs)
            replay.set_norm_arm(policy,'literal')
            self.assertEqual(weighted(inputs),'literal');self.assertEqual(unweighted(inputs),'literal')
            self.assertEqual(literal.call_count,2)
            replay.set_norm_arm(policy,'C_native')
            self.assertEqual(weighted(inputs),'C');self.assertEqual(unweighted(inputs),'C')
            self.assertEqual(eager.call_count,2)
        self.assertTrue(all(m._actor_literal_norm_stem == m._actor_eager_norm_stem for m in norms))

    def test_one_loader_threearms_phase_receipts_and_actual_token_head_logic(self):
        source=ast.unparse(replay._tree)
        self.assertEqual(source.count('controls.loader.init_policy('),1)
        self.assertIn('for phase, mode in ARMS:',source)
        self.assertIn('set_norm_arm(policy, mode)',source)
        self.assertIn('for case, joined in zip(segments, evidence[',source)
        self.assertIn('case[\'generated\'][index]',source)
        self.assertIn('rank_{rank}_{phase}_selected_hidden_rows.pt',source)
        self.assertIn('rank_{rank}_{phase}_request_',source)
        self.assertNotIn('state_dict(',source)
        self.assertNotIn('named_parameters(',source)
        self.assertEqual(len(replay.ARMS),3)
        self.assertEqual(replay.cases.THRESHOLDS,{'mean_abs':.02,'max_abs':.1})
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
