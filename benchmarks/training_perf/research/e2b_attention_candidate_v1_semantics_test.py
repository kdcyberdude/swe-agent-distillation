"""CPU mask/scaling/GQA/registry/precision tests; no model weights or CUDA."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
from e2b_attention_candidate_v1_integration import attention_forward, installed_attention


class Tests(unittest.TestCase):
    def setUp(self):
        self.saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self): torch.backends.cuda.matmul.allow_tf32 = self.saved

    def test_actual_E2B_native_masks_full_and_512_sliding_with_padding(self):
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        root=Path(__file__).resolve().parents[3]
        config=Gemma4TextConfig(**json.loads((root/'models/gemma-4-E2B-it/config.json').read_text())['text_config'])
        config._attn_implementation='eager'; embeddings=torch.zeros(1,517,4,dtype=torch.bfloat16)
        pad=torch.ones(1,517,dtype=torch.long);pad[:,0]=0
        arguments=dict(config=config,inputs_embeds=embeddings,attention_mask=pad,past_key_values=None,
            position_ids=torch.arange(517).unsqueeze(0))
        full=gemma.create_causal_mask(**arguments); sliding=gemma.create_sliding_window_causal_mask(**arguments)
        self.assertTrue(full.is_floating_point() and sliding.is_floating_point())
        self.assertEqual(full[0,0,516].eq(0).nonzero().flatten().tolist(),list(range(1,517)))
        self.assertEqual(sliding[0,0,516].eq(0).nonzero().flatten().tolist(),list(range(5,517)))
        q=torch.zeros(1,8,517,4,dtype=torch.bfloat16)
        k=torch.zeros(1,1,517,4,dtype=torch.bfloat16);v=torch.arange(517).reshape(1,1,517,1).expand(1,1,517,4).to(torch.bfloat16)
        module=SimpleNamespace(num_key_value_groups=8)
        for mask in (full,sliding):
            output,p=attention_forward(module,q,k,v,mask,scaling=1.)
            self.assertEqual(output.shape,(1,517,8,4));self.assertEqual(output.dtype,torch.bfloat16)
            self.assertEqual(p.dtype,torch.float32)
            self.assertTrue(torch.equal(p[0,0,516][mask[0,0,516]!=0],torch.zeros_like(p[0,0,516][mask[0,0,516]!=0])))
            valid=mask[0,0,516]==0
            expected=v[0,0,valid].float().mean(0).to(torch.bfloat16)
            torch.testing.assert_close(output[0,516,0],expected,rtol=0,atol=0)

    def test_full_prefill_256_and_512_GQA_against_FP64_same_mask(self):
        module=SimpleNamespace(num_key_value_groups=8);generator=torch.Generator().manual_seed(31)
        for dimension in (256,512):
            q=torch.randn(1,8,7,dimension,generator=generator).mul(.01).to(torch.bfloat16)
            k=torch.randn(1,1,7,dimension,generator=generator).mul(.01).to(torch.bfloat16)
            v=torch.randn(1,1,7,dimension,generator=generator).to(torch.bfloat16)
            mask=torch.full((1,1,7,7),torch.finfo(torch.bfloat16).min,dtype=torch.bfloat16).triu(1)
            output,p=attention_forward(module,q,k,v,mask,scaling=1.)
            refp=(q.double()@k.double().transpose(-1,-2)+mask.double()).softmax(-1)
            ref=refp@v.double()
            torch.testing.assert_close(output.transpose(1,2).float(),ref.float(),rtol=.004,atol=.002)
            torch.testing.assert_close(p.double(),refp,rtol=2e-6,atol=1e-8)
        with self.assertRaises(ValueError):attention_forward(module,q,k,v,mask.bool(),scaling=1.)
        with self.assertRaises(ValueError):attention_forward(module,q,k,v,mask,scaling=.5)

    def test_original_registry_restored_and_backward_TF32_contract_enforced(self):
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        original=gemma.eager_attention_forward
        with self.assertRaises(RuntimeError):
            with installed_attention():
                self.assertIs(gemma.ALL_ATTENTION_FUNCTIONS.get_interface('eager',gemma.eager_attention_forward),attention_forward)
                raise RuntimeError('deliberateexception')
        self.assertIs(gemma.eager_attention_forward,original)
        q=torch.ones(1,8,2,4,dtype=torch.bfloat16,requires_grad=True)
        k=v=torch.ones(1,1,2,4,dtype=torch.bfloat16,requires_grad=True)
        out,p=attention_forward(SimpleNamespace(num_key_value_groups=8),q,k,v,None,scaling=1.)
        torch.backends.cuda.matmul.allow_tf32=True
        with self.assertRaisesRegex(ValueError,'throughout backward'):out.sum().backward()


if __name__=='__main__':unittest.main()
