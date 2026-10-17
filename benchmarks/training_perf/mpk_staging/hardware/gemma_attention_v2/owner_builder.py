def gemma4_kv_store_layer(self, key, value, position, keys, values, head_dim):
    if self.target_cc not in (89,120) or head_dim not in (256,512):
        raise ValueError('original E2B owner target/head required')
    for x,shape,stride,dtype in [(key,(1,head_dim),(head_dim,1),bfloat16),
        (value,(1,head_dim),(head_dim,1),bfloat16),
        (position,(1,),(1,),int64),
        (keys,(32768,head_dim),(head_dim,1),bfloat16),
        (values,(32768,head_dim),(head_dim,1),bfloat16)]:
        if x.shape!=shape or x.stride!=stride or x.dtype!=dtype:
            raise ValueError('Gemma4 original owner KV dtype/layout required')
    if keys.guid==values.guid or any(x.guid==y.guid for x in (key,value,position) for y in (keys,values)):
        raise ValueError('owner source/cache storage must be disjoint')
    tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
    for tensor in (key,value,position,keys,values):
        tb.new_input(tensor,(-1,-1,-1),0 if tensor is position else 1,True)
    self.kn_graph.customized([key,value,position,keys,values],tb)
    self.kn_graph.register_task(tb,'gemma4_kv_store',[head_dim])
