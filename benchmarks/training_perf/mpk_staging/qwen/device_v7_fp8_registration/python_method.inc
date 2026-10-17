    def qwen_original_fp8_n64_layer(self, activation, weight, activation_scale, weight_scale, output):
        if self.target_cc not in (89,120):
            raise ValueError('Original Qwen FP8 task requires SM89 or SM120')
        m,k=activation.shape
        if m!=5 or k not in (128,17408):
            raise ValueError('Qualified task preparation only covers M5 K128/fullK17408')
        for tensor,shape,dtype,stride in [(activation,(m,k),uint8,(k,1)),
                (weight,(64,k),uint8,(k,1)),(activation_scale,(m,k//128),float32,(k//128,1)),
                (weight_scale,(1,k//128),float32,(k//128,1)),(output,(m,64),bfloat16,(64,1))]:
            if tensor.shape!=shape or tensor.dtype!=dtype or tensor.stride!=stride:
                raise ValueError('Original FP8 raw-byte/block128 shape, dtype or stride changed')
        base=lambda t: getattr(t,'base_guid',0) or t.guid
        if any(base(output)==base(t) for t in (activation,weight,activation_scale,weight_scale)):
            raise ValueError('Original FP8 task output must not alias inputs')
        self._qwen_original_fp8_n64=True
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for tensor in (activation,weight,activation_scale,weight_scale,output):
            tb.new_input(tensor,(-1,-1,-1),-1,True)
        self.kn_graph.customized([activation,weight,activation_scale,weight_scale,output],tb)
        self.kn_graph.register_task(tb,'qwen.original-fp8-block128-n64/v1',[m,64,k])
