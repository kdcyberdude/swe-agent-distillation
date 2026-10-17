# Insert in PersistentKernel; globals use its actual imported TBGraph/CyTBGraph
# and bfloat16/int64 type objects. No CUDA action occurs while building the graph.
def gemma4_attention_layer(self, query, keys, values, position, output, head_dim, window):
    if self.target_cc not in (89,120) or (head_dim,window) not in ((256,512),(512,0)):
        raise ValueError('original E2B target/head/window required')
    for x,shape,stride,dtype in [(query,(8,head_dim),(head_dim,1),bfloat16),
        (keys,(32768,head_dim),(head_dim,1),bfloat16),
        (values,(32768,head_dim),(head_dim,1),bfloat16),
        (position,(1,),(1,),int64),
        (output,(8,head_dim),(head_dim,1),bfloat16)]:
        if x.shape!=shape or x.stride!=stride or x.dtype!=dtype:
            raise ValueError('Gemma4 attention requires original contiguous offline KV ABI')
    if output.guid in (query.guid,keys.guid,values.guid,position.guid):
        raise ValueError('attention output must be disjoint from original readonly inputs')
    tb=TBGraph(CyTBGraph((8,1,1),(128,1,1),1,64))
    tb.new_input(query,(0,-1,-1),1,True)
    tb.new_input(keys,(-1,-1,-1),1,True)
    tb.new_input(values,(-1,-1,-1),1,True)
    tb.new_input(position,(-1,-1,-1),0,True)
    tb.new_input(output,(0,-1,-1),1,True)
    self.kn_graph.customized([query,keys,values,position,output],tb)
    self.kn_graph.register_task(tb,'gemma4_attention',[head_dim,window])
