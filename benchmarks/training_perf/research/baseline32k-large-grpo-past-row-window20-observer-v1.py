"""Only local20/1431 full defined keys; preserve all earned two-past-row callbacks."""
import ast
previous=__import__('baseline32k-large-grpo-past-row-stage-observer-v1')
require,retain,raw=previous.require,previous.retain,previous.raw
POSITIONS=previous.POSITIONS
def native_inputs(torch,index,config,metadata,query,key,value,cache):
    rows=previous.native_inputs(torch,index,config,metadata,query,key,value,cache)
    if index==20:
        require(previous.geometry(index)==dict(D=256,KV=16,window=1024,block_tokens=16),
            'Actual original local20, no global/sharedKV substitution')
        positions=torch.arange(408,1432,dtype=torch.long,device=cache.device)
        blocks=metadata.block_table[0].index_select(0,positions//16).long()
        require(bool(((blocks>=0)&(blocks<cache.shape[0])).all()),'Actual all1024 past local20 key block mappings')
        combined=cache[blocks,:,positions%16,:].permute(1,0,2).contiguous()
        require(raw(torch,combined[:,-1,:])==raw(torch,torch.cat((key[215],value[215]),dim=-1)),
            'Full1431window last row equals actual live target K/V')
        rows[1]['fields']['KV_attended']=retain(torch,config['output'],'native-layer20-position1431-KV-attended',combined,[16,1024,512])
        rows[1]['attended_layout']=dict(logical_positions=[408,1432],logical_pages=list(range(25,90)),
            actual_blocks=metadata.block_table[0,25:90].cpu().tolist(),attended_positions=1024,
            actual_prediction_position=1431,actual_live_query_row=215,math_D=256,KV_heads=16,
            physical_cache_shape=list(cache.shape),physical_cache_stride=list(cache.stride()),
            physical_cache_storage_offset=cache.storage_offset(),first_page_offset=8,last_page_offset=7,
            K_slice=[0,256],V_slice=[256,512],masked_future_or_physical_padding_values_copied=0)
    return rows
def learner_inputs(torch,index,segment,output,query,key,value):
    rows=previous.learner_inputs(torch,index,segment,output,query,key,value)
    if index==20:
        combined=torch.cat((key[0,:,408:1432,:],value[0,:,408:1432,:]),dim=-1)
        require(raw(torch,combined[:,-1,:])==raw(torch,torch.cat((key[0,:,1431,:],value[0,:,1431,:]),dim=-1)),
            'Original full1646 local20 last defined1431 key matches same current row')
        rows[1]['fields']['KV_attended']=retain(torch,output,'learner-layer20-position1431-KV-attended',combined,[16,1024,512])
        rows[1]['attended_layout']=dict(logical_positions=[408,1432],attended_positions=1024,
            actual_prediction_position=1431,math_D=256,KV_heads=16,full_learner_tokens=1646,
            masked_future_or_physical_padding_values_copied=0)
    return rows
source=previous.revised
namespace=dict(previous.namespace,__file__=__file__,__name__='private_window20_observer',
    _native_inputs=native_inputs,_learner_inputs=learner_inputs)
exec(compile(ast.parse(source),__file__+':unchanged_past_callbacks','exec'),namespace)
globals().update({name:value for name,value in namespace.items()if not name.startswith('__')})
