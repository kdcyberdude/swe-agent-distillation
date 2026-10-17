    def gemma4_greedy_layer(self,logits,max_values,max_indices,next_token):
        if self.target_cc not in (89,120):raise ValueError('SM89/120 original BF16 greedy only')
        expected=[(logits,(1,262144),bfloat16),(max_values,(1,256),float32),(max_indices,(1,256),int64),(next_token,(1,),int64)]
        for t,shape,dtype in expected:
            if t.shape!=shape or t.dtype!=dtype or t.stride!=((shape[1],1) if len(shape)==2 else (1,)):
                raise ValueError('original BF16 B1 greedy shape/dtype/layout required')
        if len({t.guid for t,_,_ in expected})!=4:raise ValueError('greedy inputs/scratch/next token must be distinct')
        partial=TBGraph(CyTBGraph((256,1,1),(128,1,1),1,64))
        for t in (logits,max_values,max_indices):partial.new_input(t,(1,-1,-1),1,True)
        self.kn_graph.customized([logits,max_values,max_indices],partial)
        self.kn_graph.register_task(partial,'gemma4_greedy_partial',[0])
        final=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for t in (max_values,max_indices):final.new_input(t,(-1,-1,-1),1,True)
        final.new_input(next_token,(-1,-1,-1),0,True)
        self.kn_graph.customized([max_values,max_indices,next_token],final)
        self.kn_graph.register_task(final,'gemma4_greedy_final',[1])
