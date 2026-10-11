"""Passive current-row depth sweep, plus the first global attended KV window."""
from contextlib import contextmanager
from types import MethodType
from pathlib import Path
shared=__import__('baseline32k-large-grpo-layer0-attention-seam-observer-v1')
require,retain,raw,write,utc=shared.require,shared.retain,shared.raw,shared.write,shared.utc
POSITION=1609
def geometry(index):
    require(0<=index<60,'Actual original60 text layer indices')
    return dict(D=512,KV=4,window=None) if index%6==5 else dict(D=256,KV=16,window=1024)
def attended_global(torch,cache,metadata):
    require(cache.ndim==4 and tuple(cache.shape[1:])==(4,16,1024)
        and cache.dtype==torch.bfloat16,'Global physical K512+V512, four KV heads, no padding')
    positions=torch.arange(1610,dtype=torch.long,device=cache.device)
    blocks=metadata.block_table[0].index_select(0,positions//16).long()
    require(bool(((blocks>=0)&(blocks<cache.shape[0])).all()),'Actual all1610 global key block mappings')
    combined=cache[blocks,:,positions%16,:].permute(1,0,2).contiguous()
    return combined,dict(logical_positions=[0,1610],logical_pages=list(range(101)),
        actual_blocks=metadata.block_table[0,:101].cpu().tolist(),math_D=512,KV_heads=4,
        physical_last_dim=1024,physical_stride=list(cache.stride()),attended_positions=1610,
        K_slice=[0,512],V_slice=[512,1024],masked_future_or_physical_padding_values_copied=0)
def install_native(torch,runner,config):
    require(len(runner.model.language_model.model.layers)==60,'Actual native all60 text layers')
    owned=[];state=dict(rows={},unknown=[],delegations=0)
    def wrap(index,attention,implementation,original):
        shape=geometry(index)
        def observed(self,layer,query,key,value,kv_cache,metadata,output,output_scale=None,output_block_scale=None):
            target=metadata is not None and metadata.max_seq_len==1610 and metadata.num_actual_tokens==394
            if target:
                try:
                    require(index not in state['rows'],'Exactly one original target forward per layer')
                    require(not torch.is_grad_enabled() and not torch.cuda.is_current_stream_capturing(),
                        'Live eager no-grad observation, no CUDA graph capture')
                    require(metadata.use_cascade is False and metadata.causal is True
                        and metadata.seq_lens.cpu().tolist()==[1610] and metadata.query_start_loc.cpu().tolist()==[0,394],
                        'Original one-request cached1216/scheduled394 target metadata')
                    require(layer is attention and kv_cache is attention.kv_cache and output_scale is None
                        and output_block_scale is None and query.ndim==3 and query.shape[0]>=394
                        and tuple(query.shape[1:])==(32,shape['D'])
                        and tuple(key.shape)==tuple(value.shape)==(query.shape[0],shape['KV'],shape['D'])
                        and tuple(output.shape)==tuple(query.shape),'Actual mathematical head shapes, no padded row copied')
                    require(attention.kv_sharing_target_layer_name is None and attention.kv_cache_dtype=='auto'
                        and kv_cache.dtype==torch.bfloat16 and tuple(kv_cache.shape[1:])==(shape['KV'],16,2*shape['D'])
                        and float(attention._k_scale.item())==float(attention._v_scale.item())==1
                        and self.scale==1. and self.logits_soft_cap==0,'Original unquantized/nonshared cache and scale')
                    slot=int(metadata.slot_mapping[393].item());block,offset=divmod(slot,16)
                    require(slot>=0 and block<kv_cache.shape[0] and int(metadata.block_table[0,100].item())==block,
                        'Actual position1609/currentquery393 physical slot agreement')
                    current=kv_cache[block,:,offset,:]
                    require(raw(torch,current)==raw(torch,torch.cat((key[393],value[393]),dim=-1)),
                        'Already-written original current cache row equals live K/V inputs')
                    fields=dict(Q=retain(torch,config['output'],f'native-layer{index}-Q',query[393],[32,shape['D']]),
                        KV_current=retain(torch,config['output'],f'native-layer{index}-KV-current',current,[shape['KV'],2*shape['D']]))
                    row=dict(index=index,**shape,position=POSITION,query_row=393,actual_slot=slot,
                        padded_query_rows=int(query.shape[0])-394,defined_current_rows_only=True,fields=fields)
                    if index==5:
                        combined,layout=attended_global(torch,kv_cache,metadata)
                        fields['KV_attended']=retain(torch,config['output'],'native-layer5-KV-attended',combined,[4,1610,1024])
                        row['attended_layout']=layout
                    state['rows'][index]=row
                except Exception as error:state['unknown'].append(dict(index=index,stage='input',error=type(error).__name__+': '+str(error)))
            result=original(layer,query,key,value,kv_cache,metadata,output=output,
                output_scale=output_scale,output_block_scale=output_block_scale)
            state['delegations']+=1
            if target and index in state['rows']:
                try:
                    state['rows'][index]['fields']['O']=retain(torch,config['output'],f'native-layer{index}-O',output[393],[32,shape['D']])
                except Exception as error:state['unknown'].append(dict(index=index,stage='output',error=type(error).__name__+': '+str(error)))
            return result
        return MethodType(observed,implementation)
    try:
        for index,layer in enumerate(runner.model.language_model.model.layers):
            attention=layer.self_attn.attn;implementation=attention.impl;shape=geometry(index)
            require('forward' not in vars(implementation) and attention.attn_backend.get_name()=='TRITON_ATTN'
                and implementation.head_size==attention.head_size==attention.head_size_v==shape['D']
                and implementation.num_heads==32 and implementation.num_kv_heads==shape['KV']
                and implementation.sliding_window==((1023,0) if shape['window'] else (-1,-1)),
                'Actual per-layer localD256/GQA2 or globalD512/GQA8 native implementation')
            original=implementation.forward;replacement=wrap(index,attention,implementation,original)
            implementation.forward=replacement;owned.append((implementation,original,replacement))
    except BaseException:
        for implementation,original,replacement in reversed(owned):
            if implementation.forward is replacement:del implementation.forward
        raise
    runner._depth_sweep_owned=(owned,state)
    return dict(passive_native_depth_sweep_installed=True,compiled_model_return_changed=False)
def uninstall_native(runner,output):
    owned,state=runner._depth_sweep_owned;restored=[]
    for implementation,original,replacement in reversed(owned):
        if implementation.forward is replacement:del implementation.forward
        else:state['unknown'].append(dict(stage='cleanup',error='Owned instance method identity changed'))
        restored.append(implementation.forward.__func__ is original.__func__ and implementation.forward.__self__ is original.__self__)
    del runner._depth_sweep_owned
    value=dict(checked_at_UTC=utc(),rows=[state['rows'][i] for i in sorted(state['rows'])],
        unknown=state['unknown'],delegations=state['delegations'],original_methods_restored=all(restored),
        installed_layer_count=len(owned),original_math_changed=False,compiled_model_return_changed=False,
        backward_steps=0,optimizer_steps=0,numerical_qualified=False,MFU=None)
    write(Path(output)/'native-depth-sweep.json',value);require(all(restored),'Every owned native implementation restored')
    return value
@contextmanager
def learner_binding(torch,interfaces,name,segment,rank,output):
    if rank!=1:
        yield
        return
    require(not torch.is_grad_enabled() and len(segment.input_ids)==1646,'Original full1646 no-grad learner only')
    original=interfaces.get_interface(name,None);had_local=name in interfaces._local_mapping
    previous_local=interfaces._local_mapping.get(name);state=dict(rows={},unknown=[],delegations=0)
    def observed(module,query,key,value,*args,**kwargs):
        index=module.layer_idx;shape=geometry(index)
        try:
            require(index not in state['rows'] and not torch.is_grad_enabled()
                and tuple(query.shape)==(1,32,1646,shape['D'])
                and tuple(key.shape)==tuple(value.shape)==(1,shape['KV'],1646,shape['D'])
                and module.head_dim==shape['D'] and module.sliding_window==shape['window']
                and module.num_key_value_groups==32//shape['KV'] and kwargs['scaling']==1.,
                'Actual original local/global postnorm/RoPE geometry and exactly one full row')
            current=torch.cat((key[0,:,POSITION,:],value[0,:,POSITION,:]),dim=-1)
            fields=dict(Q=retain(torch,output,f'learner-depth-layer{index}-Q',query[0,:,POSITION,:],[32,shape['D']]),
                KV_current=retain(torch,output,f'learner-depth-layer{index}-KV-current',current,[shape['KV'],2*shape['D']]))
            row=dict(index=index,**shape,position=POSITION,full_learner_tokens=1646,defined_current_rows_only=True,fields=fields)
            if index==5:
                combined=torch.cat((key[0,:,:1610,:],value[0,:,:1610,:]),dim=-1)
                fields['KV_attended']=retain(torch,output,'learner-depth-layer5-KV-attended',combined,[4,1610,1024])
                row['attended_layout']=dict(logical_positions=[0,1610],math_D=512,KV_heads=4,
                    attended_positions=1610,masked_future_or_physical_padding_values_copied=0)
            state['rows'][index]=row
        except Exception as error:state['unknown'].append(dict(index=index,stage='input',error=type(error).__name__+': '+str(error)))
        result=original(module,query,key,value,*args,**kwargs);state['delegations']+=1
        if index in state['rows']:
            try:
                require(isinstance(result,tuple) and len(result)==2 and result[1] is None
                    and tuple(result[0].shape)==(1,1646,32,shape['D']),'Original B,T,H,D output returned unmodified')
                state['rows'][index]['fields']['O']=retain(torch,output,f'learner-depth-layer{index}-O',result[0][0,POSITION,:,:],[32,shape['D']])
            except Exception as error:state['unknown'].append(dict(index=index,stage='output',error=type(error).__name__+': '+str(error)))
        return result
    interfaces[name]=observed
    try:yield
    finally:
        if had_local:interfaces[name]=previous_local
        else:del interfaces[name]
        restored=interfaces.get_interface(name,None) is original
        write(Path(output)/'rank1.learner-depth-sweep.json',dict(checked_at_UTC=utc(),
            rows=[state['rows'][i] for i in sorted(state['rows'])],unknown=state['unknown'],delegations=state['delegations'],
            original_backend_restored=restored,original_math_changed=False,backward_steps=0,optimizer_steps=0,numerical_qualified=False,MFU=None))
        require(restored,'Original resident backend restored before original execution exit')
