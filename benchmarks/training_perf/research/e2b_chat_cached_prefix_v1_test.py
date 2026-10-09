"""Focused actual HFcache/masks + saved-token schedule checks; no model weights."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask,create_sliding_window_causal_mask

from e2b_chat_cached_prefix_v1_policy import CachedPrefix

ROOT=Path(__file__).resolve().parents[3]


class CachedSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config=AutoConfig.from_pretrained(ROOT/'models/gemma-4-E2B-it',local_files_only=True).text_config
        cls.config.use_cache=False;cls.config._attn_implementation='eager'
        cls.segment=json.loads((Path(__file__).parent/'e2b_chat_native_control_v1_packet.json').read_text())['segment']

    def test_actual_cache_and_native_masks_schedule(self):
        config=self.config;calls=[];seen=[]
        class Text(nn.Module):
            def __init__(self):super().__init__();self.config=config
            def forward(self,*,input_ids,position_ids,past_key_values,use_cache,return_shared_kv_states):
                self_outer=seen
                self_outer.append({'ids':input_ids.tolist(),'positions':position_ids.tolist(),
                    'use_cache':use_cache,'shared':return_shared_kv_states})
                cache=past_key_values if past_key_values is not None else DynamicCache(config=config)
                query=input_ids.shape[1];end=int(position_ids[0,-1])+1;start=end-query
                embeds=torch.zeros(1,query,1536,dtype=torch.bfloat16)
                kwargs=dict(config=config,inputs_embeds=embeds,attention_mask=None,
                    past_key_values=cache,position_ids=position_ids)
                masks={'full_attention':create_causal_mask(**kwargs),
                    'sliding_attention':create_sliding_window_causal_mask(**kwargs)}
                expected=torch.arange(end).unsqueeze(0)<=position_ids[0].unsqueeze(1)
                for mask in masks.values():
                    assert mask.dtype==torch.bfloat16 and list(mask.shape)==[1,1,query,end]
                    assert torch.equal(mask[0,0]==0,expected)
                for index in range(15):
                    dim=512 if config.layer_types[index]=='full_attention' else 256
                    kv=torch.zeros(1,1,query,dim,dtype=torch.bfloat16)
                    cache.update(kv,kv.clone(),index)
                for index in range(35):
                    kind=config.layer_types[index];dim=512 if kind=='full_attention' else 256
                    calls.append({'layer_idx':index,'Q_shape':[1,8,query,dim],'K_shape':[1,1,end,dim],
                        'V_shape':[1,1,end,dim],'head_dim':dim,'GQA_groups':8,'scale':1.,'dropout':0.,
                        'mask_shape':list(masks[kind].shape),'mask_dtype':str(masks[kind].dtype),
                        'sliding_window':512 if dim==256 else None})
                shared={kind:(cache.layers[index].keys,cache.layers[index].values)
                    for kind,index in (('full_attention',14),('sliding_attention',13))}
                return SimpleNamespace(past_key_values=cache,last_hidden_state=embeds,shared_kv_states=shared)
        policy=nn.Module();policy.text_model=Text().eval();policy.config=config;policy.lm_head=nn.Linear(1,1)
        ids=torch.tensor([self.segment['input_ids'][:137]],dtype=torch.long)
        wrapper=CachedPrefix(policy,calls,ids[0].tolist())
        with torch.no_grad():output=wrapper(ids)
        self.assertEqual(output.shape,(1,136,1536));self.assertEqual(len(seen),45);self.assertEqual(calls,[])
        self.assertEqual(seen[0]['ids'],[self.segment['input_ids'][:92]])
        self.assertEqual([entry['ids'][0][0] for entry in seen[1:]],self.segment['input_ids'][92:136])
        self.assertEqual([entry['positions'][0][0] for entry in seen[1:]],list(range(92,136)))
        self.assertEqual(wrapper.steps[-1]['incoming_cache_position'],135)
        self.assertEqual(wrapper.steps[-1]['returned_cache_length'],136)
        self.assertEqual(wrapper.steps[-1]['input_ids'],[self.segment['input_ids'][135]])
        self.assertEqual(self.segment['input_ids'][136],808)  # target44 is never fed
        self.assertTrue(all(entry['use_cache'] and entry['shared'] for entry in seen))
        self.assertFalse(config.use_cache)
        with torch.no_grad(),self.assertRaises(ValueError):wrapper(ids)

    def test_mismatched_ids_and_gradient_mode_reject_before_native_call(self):
        policy=nn.Module();policy.text_model=nn.Module();policy.config=self.config;policy.lm_head=nn.Linear(1,1)
        ids=torch.tensor([self.segment['input_ids'][:137]],dtype=torch.long)
        wrapper=CachedPrefix(policy,[],ids[0].tolist())
        with self.assertRaises(ValueError):wrapper(ids)
        bad=ids.clone();bad[0,91]+=1
        with torch.no_grad(),self.assertRaises(ValueError):wrapper(bad)


if __name__=='__main__':unittest.main()
