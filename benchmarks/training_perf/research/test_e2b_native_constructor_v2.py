"""No full weights/CUDA: actual-config meta constructor/placement check only."""
import unittest
from unittest.mock import patch
import torch
import e2b_grpo_native_v2 as native
from test_e2b_grpo_native_v1 import full_stub
from transformers import AutoConfig


class Constructor(unittest.TestCase):
    def test_explicit_placement_without_accelerate_device_map(self):
        torch.set_num_threads(2)
        config=AutoConfig.from_pretrained(native.BASE,local_files_only=True).text_config;config._attn_implementation='eager'
        model=full_stub(config,'meta');text=model.model.language_model;ple=text.embed_tokens_per_layer.weight
        with patch('transformers.Gemma4ForConditionalGeneration.from_pretrained',return_value=model) as loader,patch.object(model,'to',wraps=model.to) as placement:
            policy=native.make_policy(device='meta')
        self.assertNotIn('device_map',loader.call_args.kwargs);self.assertEqual(loader.call_args.kwargs['dtype'],torch.bfloat16)
        self.assertEqual(loader.call_args.kwargs['attn_implementation'],'eager');placement.assert_called_once_with('meta')
        self.assertIs(policy.text_model,text);self.assertIs(ple,policy.text_model.embed_tokens_per_layer.weight)
        self.assertEqual(sum(s.endswith('q_proj') for s in policy.adapter_target_names),35)
        self.assertEqual(sum(s.endswith('v_proj') for s in policy.adapter_target_names),15)
        self.assertTrue(all(not hasattr(layer.self_attn,'v_proj') for layer in text.layers[15:]))
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),100);self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
