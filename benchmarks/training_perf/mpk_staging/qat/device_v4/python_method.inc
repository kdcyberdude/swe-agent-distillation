    def gemma31b_original_qat_tile_layer(self, activation, packed, scales, output):
        if self.target_cc not in (89,120):
            raise ValueError('Original QAT tile targets SM89/SM120 separately')
        for tensor,shape,dtype,stride in [(activation,(1,128),bfloat16,(128,1)),
                (packed,(64,16),int32,(16,1)),(scales,(64,4),bfloat16,(4,1)),
                (output,(1,64),bfloat16,(64,1))]:
            if tensor.shape!=shape or tensor.dtype!=dtype or tensor.stride!=stride:
                raise ValueError('Original QAT M1N64K128 checkpoint layout/dtype/stride required')
        base=lambda t: getattr(t,'base_guid',0) or t.guid
        if any(base(output)==base(t) for t in (activation,packed,scales)):
            raise ValueError('Original QAT tile output must not alias inputs')
        self._gemma31b_original_qat_tile=True
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for tensor in (activation,packed,scales,output):
            tb.new_input(tensor,(-1,-1,-1),-1,True)
        self.kn_graph.customized([activation,packed,scales,output],tb)
        self.kn_graph.register_task(tb,'gemma31b_original_qat_group32_v1',[1,64,128])
