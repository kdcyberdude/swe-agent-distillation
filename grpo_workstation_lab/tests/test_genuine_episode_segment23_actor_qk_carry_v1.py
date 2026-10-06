import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import genuine_episode_segment23_actor_qk_carry_v1 as candidate
import natural17_operation_trace_world3_v1 as controls
from qat_actor_fused_norm_carry_v1 import carry_decoder_forward, carry_model_forward
from qat_actor_aligned_qk_rope_v1 import fused_attention_forward
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward, select_actor_aligned_gelu
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP


class CarryArmChecks(unittest.TestCase):
    def test_actual_hardware_bound_QK_two_arm_reference(self):
        for rank in range(3):
            ref = candidate.read_json(ROOT / f'grpo_workstation_lab/experiments/GENUINEEPISODEWORLD3REPLAY5/rank_{rank}_result.json')
            scores = candidate.checked_qk_reference(ref, rank, ref['uuid'])
            self.assertEqual(scores['QK_plus_decoder'][201], -11.187517166137695)
            self.assertEqual(scores['GELU_plus_QK_plus_decoder'][201], -11.062519073486328)
            for mutate in (lambda r: r.update(rank=rank+1),
                           lambda r: r.update(allow_bf16_reduced_precision_reduction=True),
                           lambda r: r['phases'][0]['head_audits'][0]['learner_scores'].pop()):
                bad = copy.deepcopy(ref)
                mutate(bad)
                with self.assertRaises(ValueError):
                    candidate.checked_qk_reference(bad, rank, ref['uuid'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_meta_one_policy_decoder_QK_then_GELU_identity(self):
        policy = candidate.make_policy(controls.previous.prior.controls.BASE)
        identity = {n: id(p) for n,p in policy.named_parameters()}
        self.assertTrue(all(l.forward.__func__.__code__ is carry_decoder_forward.__code__ for l in policy.text_model.layers))
        self.assertTrue(all(l.self_attn.forward.__func__.__code__ is fused_attention_forward.__code__ for l in policy.text_model.layers))
        self.assertTrue(all(l.mlp._original_forward is Gemma4TextMLP.forward for l in policy.text_model.layers))
        from genuine_attention_tile_capture_v1 import ActualAttentionTileCapture
        capture = ActualAttentionTileCapture()
        capture.install(policy)
        self.assertIs(policy.text_model.forward.__func__, carry_model_forward)
        self.assertEqual(capture.tensor_bytes(), 0)
        select_actor_aligned_gelu(policy)
        self.assertEqual(identity, {n: id(p) for n,p in policy.named_parameters()})
        self.assertTrue(all(l.forward.__func__.__code__ is carry_decoder_forward.__code__ for l in policy.text_model.layers))
        self.assertTrue(all(l.mlp._original_forward is actor_aligned_gelu_forward for l in policy.text_model.layers))
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_private_capture_passthrough_layout_hash_and_weights_only(self):
        from genuine_attention_tile_capture_v1 import ActualAttentionTileCapture, tensor_hash
        capture = ActualAttentionTileCapture(query_position=15, query_chunk=16, sequence_tokens=37)
        calls = []
        for arm, full in [('QK_plus_carry', True), ('GELU_plus_QK_plus_carry', False)]:
            capture.begin(arm, full)
            for layer, dim, kvheads, window in [(0,256,16,1024),(5,512,4,None)]:
                q = torch.randn(1,37,32,dim,dtype=torch.bfloat16).transpose(1,2)
                k = torch.randn(1,37,kvheads,dim,dtype=torch.bfloat16).transpose(1,2)
                v = torch.randn_like(k)
                result = torch.randn(1,37,32,dim,dtype=torch.bfloat16)
                def backend(*args, **kwargs):
                    calls.append(layer)
                    return result, None
                actual, weights = capture.call(backend, SimpleNamespace(layer_idx=layer,sliding_window=window),
                                                q,k,v,None,scaling=1.0)
                self.assertIs(actual,result)
                self.assertIsNone(weights)
                saved = capture.records[arm][-1]['tensors']
                self.assertNotEqual(saved['query'].data_ptr(),q.data_ptr())
                self.assertTrue(saved['query'].transpose(1,2).is_contiguous())
                for name,tensor in saved.items():
                    self.assertEqual(tensor_hash(tensor),capture.records[arm][-1]['tensor_sha256'][name])
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'capture.pt'
                receipt=capture.write_phase(path,{'native_request_id':'CPU_only'})
                restored=torch.load(path,weights_only=True,map_location='cpu')
                self.assertEqual(receipt['sha256'],candidate.digest(path))
                self.assertEqual([r['layer_idx'] for r in restored['records']],[0,5])
                self.assertTrue(all(torch.equal(r['tensors']['query'],s['tensors']['query'])
                                    for r,s in zip(restored['records'],capture.records[arm])))
        self.assertEqual(calls,[0,5,0,5])
        self.assertLess(capture.tensor_bytes(),400*2**20)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
