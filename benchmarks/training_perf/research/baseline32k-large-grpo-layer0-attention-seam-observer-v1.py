"""Passive same-position attention inputs/output; no model-return or kernel edit."""
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from types import MethodType

POSITION=1609
WINDOW_START=586
WINDOW_END=1610
HEAD_DIM=256
QUERY_HEADS=32
KV_HEADS=16
WINDOW_TOKENS=1024
def require(value,message):
    if not value:raise ValueError(message)
def utc():return datetime.now(timezone.utc).isoformat()
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def raw(torch,value):return value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
def retain(torch,output,name,value,shape):
    require(value.dtype==torch.bfloat16 and list(value.shape)==shape,'Actual mathematical BF16 attention field '+name)
    data=raw(torch,value);require(len(data)==2*__import__('math').prod(shape),'Exact field byte count')
    path=Path(output)/(name+'.BF16.bin')
    with path.open('xb') as stream:stream.write(data)
    return dict(path=str(path),bytes=len(data),shape=shape,dtype='BF16',byte_order='little',
        sha256=hashlib.sha256(data).hexdigest(),original_shape=list(value.shape),original_stride=list(value.stride()),
        scope='Only defined mathematical values; physical padding and masked/future rows excluded.')
def cache_window(torch,cache,metadata,dimension):
    require(dimension==HEAD_DIM and cache.ndim==4 and cache.shape[1]==KV_HEADS and cache.shape[2]==16
        and cache.shape[3]==2*dimension and cache.dtype==torch.bfloat16,
        'Physical512 cache is exact concatenated K256+V256, not mathematicalD512/padding')
    positions=torch.arange(WINDOW_START,WINDOW_END,device=cache.device,dtype=torch.long)
    logical=positions//cache.shape[2];offsets=positions%cache.shape[2]
    blocks=metadata.block_table[0].index_select(0,logical).long()
    require(bool(((blocks>=0)&(blocks<cache.shape[0])).all()),'Actual valid request block table for every attended position')
    # Native Triton cache is B,H,N,2D. Capture only live positions in order.
    combined=cache[blocks,:,offsets,:].permute(1,0,2).contiguous()
    pages=torch.arange(WINDOW_START//16,POSITION//16+1,device=cache.device,dtype=torch.long)
    return combined,dict(logical_positions=[WINDOW_START,WINDOW_END],logical_page_range=[WINDOW_START//16,POSITION//16],
        actual_blocks=metadata.block_table[0].index_select(0,pages).cpu().tolist(),
        logical_pages=pages.cpu().tolist(),block_table_used=True,physical_cache_shape=list(cache.shape),
        physical_cache_stride=list(cache.stride()),physical_cache_storage_offset=cache.storage_offset(),
        mathematical_head_dim=dimension,physical_last_dim=cache.shape[3],K_slice=[0,dimension],V_slice=[dimension,2*dimension],
        physical_tail_values_copied=0,attended_positions=WINDOW_TOKENS)
def install_native(torch,runner,config):
    attention=runner.model.language_model.model.layers[0].self_attn.attn
    implementation=attention.impl;original=implementation.forward
    require('forward' not in vars(implementation),'No preexisting native implementation instance wrapper')
    require(attention.attn_backend.get_name()=='TRITON_ATTN' and implementation.head_size==attention.head_size==HEAD_DIM
        and attention.head_size_v==HEAD_DIM and implementation.num_heads==QUERY_HEADS
        and implementation.num_kv_heads==KV_HEADS and implementation.sliding_window==(1023,0),
        'Actual local mathematicalD256/GQA2/Triton1024 backend, independently of physical cache width')
    state=dict(target_calls=0,observations=[],unknown=[],delegations=0)
    def observed(self,layer,query,key,value,kv_cache,attn_metadata,output,output_scale=None,output_block_scale=None):
        target=(attn_metadata is not None and attn_metadata.max_seq_len==1610
            and attn_metadata.num_actual_tokens==394)
        if target:
            state['target_calls']+=1
            try:
                require(not torch.is_grad_enabled() and not torch.cuda.is_current_stream_capturing(),
                    'Live eager no-grad seam only; CUDA graph capture stays unknown')
                require(attn_metadata.use_cascade is False and attn_metadata.causal is True
                    and attn_metadata.seq_lens.cpu().tolist()==[1610]
                    and attn_metadata.query_start_loc.cpu().tolist()==[0,394]
                    and query.ndim==3 and query.shape[0]>=394 and tuple(query.shape[1:])==(QUERY_HEADS,HEAD_DIM)
                    and tuple(key.shape)==tuple(value.shape)==(query.shape[0],KV_HEADS,HEAD_DIM)
                    and tuple(output.shape)==tuple(query.shape)
                    and layer is attention and kv_cache is attention.kv_cache
                    and output_scale is None and output_block_scale is None,
                    'Actual target394 live query rows and original unquantized output')
                require(float(attention._k_scale.item())==float(attention._v_scale.item())==1
                    and self.scale==1.0 and self.logits_soft_cap==0,'Original scale1/no attention softcap/cache scales1')
                slot=int(attn_metadata.slot_mapping[393].item());block,offset=divmod(slot,16)
                require(slot>=0 and int(attn_metadata.block_table[0,POSITION//16].item())==block,
                    'Actual target query393/position1609 slot agrees with block table')
                combined,layout=cache_window(torch,kv_cache,attn_metadata,self.head_size)
                require(raw(torch,combined[:,-1,:])==raw(torch,torch.cat((key[393],value[393]),dim=-1)),
                    'Already-written mathematical current K/V equals live input; no copied undefined tail')
                fields=dict(Q=retain(torch,config['output'],'native-layer0-Q',query[393],[32,256]),
                    KV=retain(torch,config['output'],'native-layer0-attended-KV',combined,[16,1024,512]))
                state['observations'].append(dict(checked_at_UTC=utc(),prediction_position=POSITION,
                    query_row=393,query_positions=[1216,1610],layout=layout,fields=fields,
                    input_query_shape=list(query.shape),input_query_stride=list(query.stride()),
                    current_key_shape=list(key.shape),current_key_stride=list(key.stride()),
                    current_value_shape=list(value.shape),current_value_stride=list(value.stride()),
                    actual_attn_metadata_seq_lens=[1610],actual_num_actual_tokens=394,
                    padded_query_rows=int(query.shape[0])-394,padded_query_or_output_values_copied=0,
                    scale=self.scale,local_window=list(self.sliding_window),mathematical_D=HEAD_DIM))
            except Exception as error:state['unknown'].append(dict(stage='input',error=type(error).__name__+': '+str(error)))
        # Delegate exactly once even if a passive capture is unavailable.
        result=original(layer,query,key,value,kv_cache,attn_metadata,output=output,
            output_scale=output_scale,output_block_scale=output_block_scale)
        state['delegations']+=1
        if target and state['observations'] and not state['unknown']:
            try:
                state['observations'][-1]['fields']['O']=retain(torch,config['output'],'native-layer0-attention-output',output[393],[32,256])
                state['observations'][-1]['original_return_is_output']=result is output
            except Exception as error:state['unknown'].append(dict(stage='output',error=type(error).__name__+': '+str(error)))
        return result
    replacement=MethodType(observed,implementation);implementation.forward=replacement
    runner._layer0_seam_owned=(implementation,original,replacement,state)
    return dict(native_live_implementation_wrapper=True,compiled_model_returns_changed=False)
def uninstall_native(runner,output):
    implementation,original,replacement,state=runner._layer0_seam_owned
    require(implementation.forward is replacement,'Owned native instance wrapper identity')
    del implementation.forward;del runner._layer0_seam_owned
    restored=implementation.forward.__func__ is original.__func__ and implementation.forward.__self__ is original.__self__
    value=dict(checked_at_UTC=utc(),**state,original_impl_method_restored=restored,
        compiled_model_returns_changed=False,original_math_changed=False,actual_native_live_tensors=True,
        optimizer_steps=0,new_rollouts=0,numerical_qualified=False,MFU=None)
    write(Path(output)/'native-layer0-attention-seam.json',value)
    require(restored,'Original native class method restored')
    return value
@contextmanager
def learner_binding(torch,interfaces,name,segment,rank,output):
    if rank!=1:
        yield
        return
    require(not torch.is_grad_enabled() and len(segment.input_ids)==1646,'Original full1646 no-grad row')
    original=interfaces.get_interface(name,None);had_local=name in interfaces._local_mapping
    previous_local=interfaces._local_mapping.get(name);state=dict(observations=[],unknown=[],target_calls=0)
    def observed(module,query,key,value,*args,**kwargs):
        target=module.layer_idx==0
        if target:
            state['target_calls']+=1
            try:
                require(not torch.is_grad_enabled() and tuple(query.shape)==(1,32,1646,256)
                    and tuple(key.shape)==tuple(value.shape)==(1,16,1646,256)
                    and module.head_dim==HEAD_DIM and module.sliding_window==1024 and kwargs['scaling']==1.0,
                    'Original full row/postnorm mathematical localD256 inputs')
                combined=torch.cat((key[0,:,WINDOW_START:WINDOW_END,:],value[0,:,WINDOW_START:WINDOW_END,:]),dim=-1)
                fields=dict(Q=retain(torch,output,'learner-layer0-Q',query[0,:,POSITION,:],[32,256]),
                    KV=retain(torch,output,'learner-layer0-attended-KV',combined,[16,1024,512]))
                state['observations'].append(dict(prediction_position=POSITION,full_row_tokens=1646,
                    logical_key_positions=[WINDOW_START,WINDOW_END],mathematical_D=HEAD_DIM,
                    physical_padding_or_masked_future_rows_copied=0,fields=fields,
                    actual_query_stride=list(query.stride()),actual_key_stride=list(key.stride()),actual_value_stride=list(value.stride())))
            except Exception as error:state['unknown'].append(dict(stage='input',error=type(error).__name__+': '+str(error)))
        result=original(module,query,key,value,*args,**kwargs)
        if target and state['observations'] and not state['unknown']:
            try:
                require(isinstance(result,tuple) and len(result)==2 and result[1] is None
                    and tuple(result[0].shape)==(1,1646,32,256),'Actual original resident output layout B,T,H,D')
                state['observations'][-1]['fields']['O']=retain(torch,output,'learner-layer0-attention-output',result[0][0,POSITION,:,:],[32,256])
            except Exception as error:state['unknown'].append(dict(stage='output',error=type(error).__name__+': '+str(error)))
        return result
    interfaces[name]=observed
    try:yield
    finally:
        if had_local:interfaces[name]=previous_local
        else:del interfaces[name]
        restored=interfaces.get_interface(name,None) is original
        write(Path(output)/'rank1.learner-layer0-attention-seam.json',dict(checked_at_UTC=utc(),**state,
            original_backend_restored=restored,original_math_changed=False,optimizer_steps=0,new_rollouts=0,numerical_qualified=False,MFU=None))
        require(restored,'Original resident backend restored before its exit guard')
if __name__=='__main__':print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
