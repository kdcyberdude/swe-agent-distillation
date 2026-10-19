    def qwen_original_gdn_mtp5_layer(self, qkv, abgate, a_log, dt_bias, norm, control, state, output):
        if self.target_cc not in (89,120):raise ValueError('Original GDN SM89/SM120 required')
        slots=state.shape[0]
        if not 2<=slots<=6:raise ValueError('Original compact state requires reserved null slot0')
        if dt_bias.dtype not in (bfloat16,float32) or norm.dtype not in (bfloat16,float32):raise ValueError('Preserve native bias/norm dtype')
        tensors=[qkv,abgate,a_log,dt_bias,norm,control,state,output]
        for t,shape,dtype in zip(tensors,[(5,10240),(5,6240),(1,48),(1,48),(1,128),(1,8),(slots,786432),(5,6144)],
                [bfloat16,bfloat16,float32,dt_bias.dtype,norm.dtype,int32,float32,bfloat16],strict=True):
            if t.shape!=shape or t.dtype!=dtype or t.stride!=(shape[1],1):raise ValueError('Original GDN exact matrix ABI required')
        base=lambda t:getattr(t,'base_guid',0) or t.guid
        if len({base(t) for t in tensors})!=8:raise ValueError('GDN descriptor buffers must be distinct')
        self._qwen_original_gdn_mtp5=True
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for t in tensors:tb.new_input(t,(-1,-1,-1),-1,True)
        self.kn_graph.customized(tensors,tb)
        self.kn_graph.register_task(tb,'qwen.original-gdn-fp32-mtp5/v1',[slots,1 if dt_bias.dtype==bfloat16 else 0,1 if norm.dtype==bfloat16 else 0])
