    def gemma4_linear_layer(self,input,weight,output):
        if self.target_cc not in (89,120):
            raise ValueError('Gemma4 dense linear requires SM89/SM120')
        if input.num_dims!=2 or weight.num_dims!=2 or output.num_dims!=2:
            raise ValueError('Gemma4 dense linear matrices required')
        k=input.shape[1];n=weight.shape[0]
        if input.shape!=(1,k) or weight.shape!=(n,k) or output.shape!=(1,n) or n%64 or k%128:
            raise ValueError('Gemma4 dense linear B1/N64/K128 tiles required')
        if any(t.dtype!=bfloat16 for t in (input,weight,output)):
            raise ValueError('Gemma4 dense linear original BF16 required')
        if input.stride!=(k,1) or weight.stride!=(k,1) or output.stride!=(n,1):
            raise ValueError('Gemma4 dense linear contiguous matrices required')
        tb=TBGraph(CyTBGraph((n//64,1,1),(128,1,1),1,64))
        tb.new_input(input,(-1,-1,-1),1,True)
        tb.new_input(weight,(0,-1,-1),1,True)
        tb.new_input(output,(1,-1,-1),-1,True)
        self.kn_graph.customized([input,weight,output],tb)
        self.kn_graph.register_task(tb,'linear')
