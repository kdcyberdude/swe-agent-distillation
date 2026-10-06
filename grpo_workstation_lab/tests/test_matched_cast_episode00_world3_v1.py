import copy
from pathlib import Path
import sys
import unittest

import torch

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import matched_cast_episode00_world3_v1 as candidate
import natural17_operation_trace_world3_v1 as controls
import gemma_tiled_efficient_training_v8 as attention8
import gemma_tiled_efficient_training_v7 as attention7
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer, Gemma4TextMLP, Gemma4TextModel


class CompleteEpisodeChecks(unittest.TestCase):
    def test_actual_fresh93_complete_episode_reader_and_faults(self):
        path=LAB/'experiments/MATCHEDCASTEPISODE00CPU1/episode00_evidence_v1.json'
        evidence=candidate.read_json(path)
        pins={**evidence['source_sha256'],str(path.relative_to(candidate.ROOT)):candidate.digest(path),
              str(Path(candidate.binding.__file__).relative_to(candidate.ROOT)):candidate.digest(candidate.binding.__file__)}
        spec={'path':str(path),'sha256':candidate.digest(path)}
        actual,segments=candidate.binding.validate_complete_episode_evidence(spec,pins)
        self.assertEqual(actual,evidence)
        self.assertEqual(len(segments),24)
        self.assertEqual(sum(len(c['generated']) for c in segments),11606)
        self.assertEqual(max(len(c['prompt'])+len(c['generated']) for c in segments),15951)
        self.assertEqual([c['segment_index'] for c in segments],list(range(24)))
        self.assertTrue(evidence['external_reward_resolved'])
        self.assertEqual(actual['actor_arithmetic_candidate'],'QATSERVICEV93_emulate_precision_casts_true')
        bad=copy.deepcopy(spec);bad['sha256']='0'*64
        with self.assertRaises(ValueError):candidate.binding.validate_complete_episode_evidence(bad,pins)
        self.assertFalse(torch.cuda.is_initialized())

    def test_plain_factory9_meta_unchanged_math_and_frozen_loader(self):
        policy=candidate.make_policy(controls.previous.prior.controls.BASE)
        self.assertEqual(policy.config._attn_implementation,attention8.NAME)
        self.assertIs(attention8._ReleasedInputsBackward.forward,attention7._CPUAccumulatedBackward.forward)
        self.assertIs(policy.text_model.forward.__func__,Gemma4TextModel.forward)
        self.assertTrue(all(l.forward.__func__ is Gemma4TextDecoderLayer.forward for l in policy.text_model.layers))
        self.assertTrue(all(l.mlp._original_forward is Gemma4TextMLP.forward for l in policy.text_model.layers))
        self.assertTrue(all(p.is_meta and p.dtype==torch.bfloat16 for p in policy.parameters()))
        self.assertIs(policy.lm_head.weight,policy.text_model.embed_tokens.weight)
        self.assertEqual(len(policy.text_model.layers),60)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
