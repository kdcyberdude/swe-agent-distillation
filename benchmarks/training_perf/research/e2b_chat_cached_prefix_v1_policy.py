"""Actual native HF cache schedule; 92-token prefill then44 saved token steps.

No generation, cache emulation, body override or gradient update. The caller
holds the existing FP32 attention context throughout all45 body calls.
"""
import torch
from torch import nn


def require(condition, message):
    if not condition: raise ValueError(message)


class CachedPrefix(nn.Module):
    def __init__(self, policy, calls, expected_ids):
        super().__init__()
        self.policy=policy;self.calls=calls;self.expected_ids=expected_ids
        self.steps=[];self.finished=False

    @property
    def config(self): return self.policy.config

    @property
    def lm_head(self): return self.policy.lm_head

    def forward(self, ids):
        require(not self.finished and not torch.is_grad_enabled(), 'One no-grad cached diagnostic only')
        require(ids.shape==(1,137) and ids[0].tolist()==self.expected_ids, 'Same92+45 retained IDs required')
        text=self.policy.text_model;config=text.config
        require(not text.training and config.use_cache is False, 'Native eval/default use_cacheFalse must remain')
        require(config.num_hidden_layers==35 and config.num_kv_shared_layers==20 and config.sliding_window==512,
                'Only pinned E2B35layers/20sharedKV/512window')
        cache=None;hidden=[]
        for step in range(45):
            start,end=(0,92) if step==0 else (91+step,92+step)
            require(cache is None if step==0 else cache.get_seq_length()==start, 'Incoming native cache position differs')
            tokens=ids[:,start:end];positions=torch.arange(start,end,device=ids.device).unsqueeze(0)
            before=len(self.calls)
            output=text(input_ids=tokens, position_ids=positions, past_key_values=cache,
                        use_cache=True, return_shared_kv_states=True)
            cache=output.past_key_values;active=self.calls[before:];del self.calls[before:]
            require(type(cache).__name__=='DynamicCache' and len(cache.layers)==15, 'Actual15-source-layer HF DynamicCache required')
            require(cache.get_seq_length()==end and output.last_hidden_state.shape==(1,end-start,1536),
                    'Returned context/hidden length differs')
            require(len(active)==35 and [c['layer_idx'] for c in active]==list(range(35)), 'All35 actual attention calls required')
            for index,call in enumerate(active):
                dim=512 if config.layer_types[index]=='full_attention' else 256
                require(call['Q_shape']==[1,8,end-start,dim] and call['K_shape']==call['V_shape']==[1,1,end,dim],
                        'Native sharedKV/query/current-context shape differs')
                require(call['mask_shape']==[1,1,end-start,end] and call['mask_dtype']=='torch.bfloat16'
                        and call['GQA_groups']==8 and call['scale']==1. and call['dropout']==0.
                        and call['sliding_window']==(512 if dim==256 else None), 'Native mask/scale/window route differs')
            require(set(output.shared_kv_states)=={'full_attention','sliding_attention'}, 'Native sharedKV outputs unavailable')
            cache_shapes=[]
            for index,layer in enumerate(cache.layers):
                dim=512 if config.layer_types[index]=='full_attention' else 256
                require(layer.keys.shape==layer.values.shape==(1,1,end,dim)
                        and layer.keys.dtype==layer.values.dtype==torch.bfloat16
                        and cache.get_seq_length(index)==end, 'Source cache shape/dtype/position differs')
                cache_shapes.append(list(layer.keys.shape))
            for kind,index in (('full_attention',14),('sliding_attention',13)):
                key,value=output.shared_kv_states[kind]
                require(key.data_ptr()==cache.layers[index].keys.data_ptr()
                        and value.data_ptr()==cache.layers[index].values.data_ptr(), 'SharedKV source storage differs')
            self.steps.append({'step':step,'target_action_index':step,'incoming_cache_position':start,
                'input_ids':tokens[0].tolist(),'position_ids':positions[0].tolist(),'returned_cache_length':end,
                'actual_attention_calls':len(active),'cache_shapes':cache_shapes,
                'shared_source_layers':{'full_attention':14,'sliding_attention':13},
                'per_layer_embeddings':'native input_ids lookup/project on this actual call'})
            hidden.append(output.last_hidden_state)
        self.finished=True
        require(config.use_cache is False and end==136, 'Cache diagnostic must preserve config and stop BEFORE target44')
        return torch.cat(hidden,dim=1)
