"""Two live past-row attention stages; original1609/current/window observations stay."""
import ast
previous=__import__('baseline32k-large-grpo-depth-window-observer-v1')
POSITIONS=(1430,1431)
require,retain,raw=previous.require,previous.retain,previous.raw
def native_inputs(torch,index,config,metadata,query,key,value,cache):
    shape=previous.geometry(index);context=int(metadata.seq_lens[0].item())-metadata.num_actual_tokens
    require(context==1216 and metadata.num_actual_tokens==394,'Actual same cached1216/394 target batch')
    rows=[]
    for position in POSITIONS:
        row=position-context;slot=int(metadata.slot_mapping[row].item());block,offset=divmod(slot,shape['block_tokens'])
        require(0<=row<394 and offset==position%shape['block_tokens']
            and block==int(metadata.block_table[0,position//shape['block_tokens']].item()),
            'Fresh past-row actualslot/absolute-position/blocktable calibration')
        combined=cache[block,:,offset,:]
        require(raw(torch,combined)==raw(torch,torch.cat((key[row],value[row]),dim=-1)),
            'Past-row cache values equal same live postnorm/RoPE K/V inputs')
        prefix=f'native-past-layer{index}-position{position}'
        fields=dict(Q=retain(torch,config['output'],prefix+'-Q',query[row],[32,shape['D']]),
            KV_current=retain(torch,config['output'],prefix+'-KV',combined,[shape['KV'],2*shape['D']]))
        rows.append(dict(position=position,query_row=row,expected_token_id=config['fixture']['prompt_token_ids'][position],
            actual_slot=slot,actual_block=block,actual_offset=offset,block_tokens=shape['block_tokens'],
            input_token_and_position_verification_required_after_forward=True,fields=fields))
    return rows
def native_outputs(torch,index,config,rows,output):
    D=previous.geometry(index)['D']
    for row in rows:
        row['fields']['O']=retain(torch,config['output'],f"native-past-layer{index}-position{row['position']}-O",
            output[row['query_row']],[32,D])
def learner_inputs(torch,index,segment,output,query,key,value):
    shape=previous.geometry(index);rows=[]
    for position in POSITIONS:
        prefix=f'learner-past-layer{index}-position{position}'
        combined=torch.cat((key[0,:,position,:],value[0,:,position,:]),dim=-1)
        rows.append(dict(position=position,actual_segment_token_id=segment.input_ids[position],full_learner_tokens=1646,
            fields=dict(Q=retain(torch,output,prefix+'-Q',query[0,:,position,:],[32,shape['D']]),
                KV_current=retain(torch,output,prefix+'-KV',combined,[shape['KV'],2*shape['D']]))))
    return rows
def learner_outputs(torch,index,output,rows,result):
    D=previous.geometry(index)['D']
    for row in rows:
        row['fields']['O']=retain(torch,output,f"learner-past-layer{index}-position{row['position']}-O",
            result[0][0,row['position'],:,:],[32,D])
changes=[
    ("                    state['rows'][index]=row", "                    row['past_rows']=_native_inputs(torch,index,config,metadata,query,key,value,kv_cache)\n                    state['rows'][index]=row"),
    ("                    state['rows'][index]['fields']['O']=retain(torch,config['output'],f'native-layer{index}-O',output[393],[32,shape['D']])",
     "                    state['rows'][index]['fields']['O']=retain(torch,config['output'],f'native-layer{index}-O',output[393],[32,shape['D']])\n"
     "                    _native_outputs(torch,index,config,state['rows'][index]['past_rows'],output)"),
    ("\n            state['rows'][index]=row", "\n            row['past_rows']=_learner_inputs(torch,index,segment,output,query,key,value)\n            state['rows'][index]=row"),
    ("                state['rows'][index]['fields']['O']=retain(torch,output,f'learner-depth-layer{index}-O',result[0][0,POSITION,:,:],[32,shape['D']])",
     "                state['rows'][index]['fields']['O']=retain(torch,output,f'learner-depth-layer{index}-O',result[0][0,POSITION,:,:],[32,shape['D']])\n"
     "                _learner_outputs(torch,index,output,state['rows'][index]['past_rows'],result)")]
source=previous.revised;revised=source
for before,after in changes:
    require(revised.count(before)==1,'Exactly one passive fresh-past observation seam '+before[:65])
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
require(inverse==source,'Whole original observer inverse; math/delegates/returns/currentwindow guards unchanged')
namespace=dict(__file__=__file__,__name__='private_past_row_stage',_native_inputs=native_inputs,
    _native_outputs=native_outputs,_learner_inputs=learner_inputs,_learner_outputs=learner_outputs)
exec(compile(ast.parse(revised),__file__+':two_fresh_past_rows','exec'),namespace)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
