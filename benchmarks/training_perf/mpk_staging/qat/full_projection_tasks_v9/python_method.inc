    def gemma31b_native_ordered_fp32_layer(self,partials,output,tile_n):
        if self.target_cc not in (89,120) or tile_n not in (64,128):raise ValueError('Native QAT reducer tile/target')
        slices=partials.shape[0]
        if not 1<=slices<=512:raise ValueError('Explicit bounded original native slice count')
        def span(tensor,shape):
            if tensor.dtype!=float32 or tensor.shape!=shape or tensor.stride!=(shape[1],1):raise ValueError('Native C_tmp FP32 contiguous fragment layout')
            offset=tensor.view_offset;root=tensor.base_guid or tensor.guid
            if type(root)is not int or root<=0 or type(offset)is not int or offset<0 or offset%16 or (not tensor.base_guid and offset):raise ValueError('Native fragment root/16byte alignment')
            end=offset+shape[0]*shape[1]*4
            if end>2**63-1:raise ValueError('Native fragment span overflow')
            return root,offset,end
        a,ab,ae=span(partials,(slices,16*tile_n));b,bb,be=span(output,(1,16*tile_n))
        if a==b and ab<be and bb<ae:raise ValueError('Native reducer input/output must not overlap')
        self._gemma31b_native_ordered_fp32=True
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for tensor in (partials,output):tb.new_input(tensor,(-1,-1,-1),-1,True)
        self.kn_graph.customized([partials,output],tb)
        self.kn_graph.register_task(tb,'gemma31b.native-marlin-ordered-fp32/v1',[tile_n,slices,8])
