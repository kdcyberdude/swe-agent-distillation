    def gemma31b_multi_kv_store_layer(self,key,value,position,keys,values,d,nk):
        window=1024 if d==256 else 0
        self._gemma31b_attention_graph((key,value,position,keys,values),d,nk,window,True)

    def gemma31b_gqa_attention_layer(self,query,keys,values,position,output,d,nk,window,native_topology):
        if native_topology!=('triton-2d-tile32' if window else 'triton-2d-tile16'):raise NotImplementedError('Actual native backend/2D tile topology must be audited; segmented3D not implemented')
        self._gemma31b_attention_graph((query,keys,values,position,output),d,nk,window,False)

    def _gemma31b_attention_graph(self,tensors,d,nk,window,owner):
        if self.target_cc not in (89,120) or (d,nk,window) not in ((256,16,1024),(512,4,0)):
            raise ValueError('Original31B global heads/32K geometry required')
        if len(tensors)!=5:raise ValueError('Original31B exact tensor ABI')
        maps=[]
        for i,t in enumerate(tensors):
            pos=i==(2 if owner else 3);cache=(i>=3) if owner else i in (1,2);partition=(i<2) if owner else i in (0,4)
            shape=(1,) if pos else (((1024 if d==256 else 32768),nk,d) if cache else (nk if owner else 32,d))
            stride=(1,) if pos else ((nk*d,d,1) if cache else (d,1))
            if t.dtype!=(int64 if pos else bfloat16) or t.shape!=shape or t.stride!=stride:
                raise ValueError('Original31B BF16 cache/head or int64 position layout rejected')
            self._gemma4_byte_span(t);maps.append((0,-1,-1) if partition else (-1,-1,-1))
        for i in range(5):
            for j in range(i+1,5):self._gemma4_disjoint(tensors[i],tensors[j])
        tb=TBGraph(CyTBGraph((nk if owner else 32,1,1),(128,1,1),1,64))
        for t,mapping in zip(tensors,maps):tb.new_input(t,mapping,-1,True)
        self.kn_graph.customized(list(tensors),tb)
        self.kn_graph.register_task(tb,'gemma31b_multi_kv_store' if owner else 'gemma31b_gqa_attention',[d,nk,window,0 if owner else 1])
