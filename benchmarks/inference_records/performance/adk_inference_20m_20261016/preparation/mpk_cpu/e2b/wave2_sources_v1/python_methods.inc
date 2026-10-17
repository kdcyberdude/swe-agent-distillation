    def gemma4_rmsnorm_layer(self, input, weight, output):
        # Ordinary vLLM RMSNorm, with explicit BF16 normalized intermediate.
        if self.target_cc not in (89, 120):
            raise ValueError('Gemma4 primitive target must be SM89/SM120')
        if input.num_dims != 2 or output.shape != input.shape:
            raise ValueError('Gemma4 norm requires matching row matrices')
        rows, width = input.shape
        if rows < 1 or width < 1 or width % 128:
            raise ValueError('Gemma4 norm width must be positive/multiple128')
        if input.dtype != bfloat16 or output.dtype != bfloat16:
            raise ValueError('Gemma4 norm requires BF16')
        if input.stride != (width,1) or output.stride != (width,1):
            raise ValueError('Gemma4 norm requires contiguous rows')
        if weight is not None and (weight.shape != (width,) or weight.dtype != bfloat16 or weight.stride != (1,)):
            raise ValueError('Gemma4 learned weight must be contiguous BF16[width]')
        tb = TBGraph(CyTBGraph((rows,1,1),(128,1,1),1,64))
        tb.new_input(input,(0,-1,-1),1,True)
        tensors=[input]
        if weight is not None:
            tb.new_input(weight,(-1,-1,-1),0,True)
            tensors.append(weight)
        tb.new_input(output,(0,-1,-1),1,True)
        self.kn_graph.customized(tensors+[output],tb)
        self.kn_graph.register_task(tb,'gemma4_rmsnorm',[0 if weight is not None else 1,width,1])

    def gemma4_rope_layer(self, input, cos_sin, position, output, head_dim):
        if self.target_cc not in (89,120) or head_dim not in (256,512):
            raise ValueError('Gemma4 RoPE requires SM89/120 and head256/512')
        if input.num_dims != 2 or input.shape[0] != 1 or output.shape != input.shape:
            raise ValueError('Gemma4 RoPE supports one current token')
        width=input.shape[1]
        if width < head_dim or width % head_dim:
            raise ValueError('Gemma4 RoPE requires whole heads')
        if input.dtype != bfloat16 or output.dtype != bfloat16 or cos_sin.dtype != bfloat16:
            raise ValueError('Gemma4 RoPE requires original BF16 cache and activations')
        if input.stride != (width,1) or output.stride != (width,1):
            raise ValueError('Gemma4 RoPE requires contiguous rows')
        if cos_sin.num_dims != 2 or cos_sin.shape[1] != head_dim or cos_sin.shape[0] < 32768 or cos_sin.stride != (head_dim,1):
            raise ValueError('Gemma4 RoPE requires original complete32K cache')
        if position.shape != (1,) or position.dtype != int64 or position.stride != (1,):
            raise ValueError('Gemma4 RoPE requires validated device int64 position')
        if input.guid == output.guid:
            raise ValueError('Gemma4 RoPE requires disjoint input/output')
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for tensor in (input,cos_sin,position,output):
            tb.new_input(tensor,(-1,-1,-1),-1,True)
        self.kn_graph.customized([input,cos_sin,position,output],tb)
        self.kn_graph.register_task(tb,'gemma4_rope',[2,head_dim,width//head_dim])
