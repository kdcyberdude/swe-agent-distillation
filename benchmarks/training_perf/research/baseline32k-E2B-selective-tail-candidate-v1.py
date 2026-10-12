"""Default-off source-only E2B private scoring prototype; no runtime bindings."""
import ast,hashlib,types
MODEL_SHA='64ecac478c7d11b9a6993ea194bdf98ce867d0e6d361295d976140e0ded53933'
GRPO_SHA='2a8bb6002dc50d9dba4a51f0766a2d89e0856090a7bcf8468f75a325d6f96c57'
PRIVATE_KEY='_baseline_E2B_selected_tail_contract_v1'

def validate_selection(contract,config,use_cache,kwargs):
    if contract is None:return None
    assert type(contract) is dict and set(contract)=={'schema','consumer','returned_rows','full_rows','return_hidden_states'}
    assert contract['schema']==1 and contract['consumer']=='ordinary_text_grpo_accumulated_loss'
    assert contract['return_hidden_states'] is True
    assert config.num_hidden_layers==35 and config.num_kv_shared_layers==20 and not config.enable_moe_block
    assert use_cache is False
    assert not kwargs.get('output_hidden_states',False) and not kwargs.get('output_attentions',False)
    assert not getattr(config,'output_hidden_states',False) and not getattr(config,'output_attentions',False)
    assert not any(kwargs.get(key) is not None for key in ('prefix_seg_info','labels','pixel_values','input_features','return_shared_kv_states'))
    assert type(contract['returned_rows']) is int and type(contract['full_rows']) is int
    assert 1<=contract['returned_rows']<contract['full_rows']
    return contract

def selected_tail_transition(hidden,PLE,positions,masks,position_ids,contract):
    """Duck-array suffix selection; preserves full KV outside this function."""
    if contract is None:return hidden,PLE,positions,masks,position_ids
    S=contract['full_rows'];Q=contract['returned_rows'];start=S-Q
    assert hidden.ndim==3 and hidden.shape[1]==S and position_ids.shape[-1]==S
    assert PLE is None or (PLE.ndim==4 and PLE.shape[1]==S and PLE.shape[2]==35)
    assert set(positions)==set(masks)=={'sliding_attention','full_attention'}
    # Current source prototype only accepts actual explicit full masks. A None
    # causal mask needs an earned offset-aware provider; never substitute the
    # left-aligned SDPA causal flag after shortening queries.
    assert all(mask is not None and mask.ndim==4 and mask.shape[-2:]==(S,S) for mask in masks.values())
    assert all(len(pair)==2 and all(value.ndim==3 and value.shape[-2]==S for value in pair) for pair in positions.values())
    return (hidden[:,start:,:],None if PLE is None else PLE[:,start:,:,:],
        {kind:(cos[:,start:,:],sin[:,start:,:]) for kind,(cos,sin) in positions.items()},
        {kind:mask[...,start:,:] for kind,mask in masks.items()},position_ids[...,start:])

def private_scoring_call(model,input_ids,attention_mask,completion_rows,max_left_pad=0,**kwargs):
    """Only a source-qualified private model consumer may use this handoff."""
    assert type(completion_rows) is int and type(max_left_pad) is int and max_left_pad>=0
    assert PRIVATE_KEY not in kwargs and kwargs.get('use_cache') in (None,False)
    contract=dict(schema=1,consumer='ordinary_text_grpo_accumulated_loss',returned_rows=completion_rows+max_left_pad+1,
        full_rows=input_ids.shape[1],return_hidden_states=True)
    validate_selection(contract,model.config.get_text_config(),False,kwargs)
    named=dict(kwargs);named['use_cache']=False;named[PRIVATE_KEY]=contract
    return model(input_ids=input_ids,attention_mask=attention_mask,**named).logits

def prepare_private_textmodel_source(text):
    """Compile-only full-module context transform; never import/execute Torch."""
    assert hashlib.sha256(text.encode()).hexdigest()==MODEL_SHA
    marker='        # decoder layers\n        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):\n'
    before='''        shared_kv_states = kwargs.pop("shared_kv_states", {})
'''
    after=before+'''        _baseline_contract = kwargs.pop('_baseline_E2B_selected_tail_contract_v1', None)
        _baseline_contract = _baseline_validate_selection(_baseline_contract, self.config, use_cache, kwargs)
'''
    block='''            if i == 15 and _baseline_contract is not None:
                hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping, position_ids = _baseline_selected_tail_transition(
                    hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping, position_ids, _baseline_contract)
'''
    assert text.count(before)==1 and text.count(marker)==1
    changed=text.replace(before,after,1).replace(marker,marker+block,1)
    assert changed.replace(marker+block,marker,1).replace(after,before,1)==text
    original=compile(text,'<pinned full Gemma4 module>','exec',dont_inherit=True)
    candidate=compile(changed,'<private selected full Gemma4 module>','exec',dont_inherit=True)
    def core(module):
        cls=next(c for c in module.co_consts if isinstance(c,types.CodeType) and c.co_name=='Gemma4TextModel')
        return next(c for c in cls.co_consts if isinstance(c,types.CodeType) and c.co_name=='forward')
    old=core(original);new=core(candidate)
    assert (old.co_argcount,old.co_kwonlyargcount,old.co_freevars)==(new.co_argcount,new.co_kwonlyargcount,new.co_freevars)
    return changed,dict(source_inverse_exact=True,full_module_compile_without_exec=True,entry='Gemma4TextModel.forward core',
        runtime_binding_implemented=False,original_freevars=list(old.co_freevars),candidate_code_sha256=hashlib.sha256(new.co_code).hexdigest(),
        future_binding='Original decorator/checkpoint wrapper chain requires actual per-instance core-pointer/code/source qualification; source text alone is not authority to replace installed/global functions.')
def prepare_private_GRPO_source(text):
    """Compile-only ordinary text fallback caller; packed paths remain unchanged."""
    assert hashlib.sha256(text.encode()).hexdigest()==GRPO_SHA
    before="""                        new_hidden_states_chunk = unwrapped_model(
                            input_ids = input_ids_chunk,
                            attention_mask = attention_mask_chunk,
                            **vision_chunk,
                        ).logits
"""
    after="""                        new_hidden_states_chunk = _baseline_private_scoring_call(
                            unwrapped_model, input_ids_chunk, attention_mask_chunk,
                            logits_to_keep, max_left_pad=max_left_pad, **vision_chunk)
"""
    assert text.count(before)==1
    changed=text.replace(before,after,1);assert changed.replace(after,before,1)==text
    original=compile(text,'<pinned full generated GRPO module>','exec',dont_inherit=True)
    candidate=compile(changed,'<private selected full generated GRPO module>','exec',dont_inherit=True)
    def core(module):return next(c for c in module.co_consts if isinstance(c,types.CodeType) and c.co_name=='grpo_accumulated_loss')
    old=core(original);new=core(candidate)
    assert (old.co_argcount,old.co_kwonlyargcount,old.co_freevars)==(new.co_argcount,new.co_kwonlyargcount,new.co_freevars)
    return changed,dict(source_inverse_exact=True,full_module_compile_without_exec=True,
        ordinary_text_fallback_call_only=True,late_suffix_and_drop_last_unchanged=True,packed_PrefixGrouper_calls_unchanged=True,
        runtime_binding_implemented=False,candidate_code_sha256=hashlib.sha256(new.co_code).hexdigest())

if __name__=='__main__':
    print('{"default_off":true,"GPU_framework_Docker_calls":0,"runtime_bindings":false}')
