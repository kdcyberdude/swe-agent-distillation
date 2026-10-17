    def gemma4_elementwise_layer(self, mode, input, output, other=None, aux=0):
        if self.target_cc not in (89,120) or mode not in range(10):
            raise ValueError('Gemma4 elementwise target/mode')
        if output.num_dims!=2 or output.shape[0]!=1 or output.dtype!=bfloat16 or output.stride!=(output.shape[1],1):
            raise ValueError('Gemma4 elementwise requires contiguous BF16 B1 output')
        n=output.shape[1]
        if n<1 or input.num_dims!=2 and mode!=7:
            raise ValueError('Gemma4 elementwise input shape')
        binary=mode in (0,1,7,9)
        if (other is not None)!=binary:
            raise ValueError('Gemma4 elementwise operand arity')
        if mode==7:
            if input.shape!=(1,) or input.dtype!=int64 or input.stride!=(1,):
                raise ValueError('Gemma4 lookup token must be int64[1]')
            if other.num_dims!=2 or other.shape[1]!=n or other.dtype!=bfloat16 or other.stride!=(n,1):
                raise ValueError('Gemma4 lookup table shape/dtype')
            if abs(aux)!=other.shape[0]:
                raise ValueError('Gemma4 lookup vocab bound must match table')
        else:
            width=input.shape[1]
            if input.dtype!=bfloat16 or input.shape[0]!=1 or input.stride!=(width,1):
                raise ValueError('Gemma4 elementwise contiguous BF16 input')
            expected=2*n if mode==6 else n
            if mode==8:
                if aux<0 or aux+n>width:raise ValueError('Gemma4 slice bounds')
            elif width!=expected:raise ValueError('Gemma4 elementwise width')
            if mode in (0,1) and (other.shape!=input.shape or other.dtype!=bfloat16 or other.stride!=input.stride):
                raise ValueError('Gemma4 binary operand must match')
            if mode==9:
                if other.shape != (1,) or other.dtype not in (bfloat16,float32):
                    raise ValueError('Gemma4 original scalar BF16/FP32 required')
                if aux!=(1 if other.dtype==float32 else 0):
                    raise ValueError('Gemma4 scalar dtype selector')
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        tensors=[input]+([other] if binary else [])+[output]
        for tensor in tensors:tb.new_input(tensor,(-1,-1,-1),-1,True)
        self.kn_graph.customized(tensors,tb)
        self.kn_graph.register_task(tb,'gemma4_elementwise',[mode,n,aux])
