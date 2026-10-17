    def _gemma31b_native_span(self,tensor,shape,dtype,stride):
        if tensor.shape!=shape or tensor.dtype!=dtype or tensor.stride!=stride:raise ValueError('Original native QAT shape/dtype/stride contract')
        width={bfloat16:2,int32:4,float32:4}[dtype];root=tensor.base_guid or tensor.guid;offset=tensor.view_offset
        if type(root)is not int or root<=0 or type(offset)is not int or offset<0 or offset%16 or (not tensor.base_guid and offset):raise ValueError('Native16byte root/alignment')
        span=1+sum((d-1)*s for d,s in zip(shape,stride));end=offset+span*width
        if end>2**63-1:raise ValueError('Original native QAT span overflow')
        return root,offset,end

    def _gemma31b_native_projection_bindings(self,A,B,scales,output,partials,reduced,n,k,rows,tile_n):
        specs=[(A,(1,k),bfloat16),(B,(k//16,n*2),int32),(scales,(k//32,n),bfloat16),(output,(1,n),bfloat16),(partials,(rows,16*tile_n),float32),(reduced,(n//tile_n,16*tile_n),float32)]
        spans=[self._gemma31b_native_span(t,shape,dtype,(shape[1],1)) for t,shape,dtype in specs]
        for i,(root,begin,end) in enumerate(spans):
            if any(root==r and begin<e and b<end for r,b,e in spans[:i]):raise ValueError('Full original projection operands/workspaces must be disjoint')

    def gemma31b_native_CTA_layer(self,A,B,scales,native_output,partials,params):
        if self.target_cc not in (89,120) or len(params)!=8 or any(type(p)is not int for p in params):raise ValueError('Original native CTA target/configuration')
        n,k,sms,smem,cta,tn,tk,count=params
        if not (64<=n<=65536 and n%64==0 and k in (5376,21504) and 1<=sms<=512 and 512<=smem<=101376 and 0<=cta<sms and tn in (64,128) and tk in (64,128) and 1<=count<=3 and len(partials)==count):raise ValueError('Exact original native CTA parameters')
        cd=lambda a,b:(a+b-1)//b
        def cache(kk,nn):
            b=4*kk*nn//8*4;red=16*(nn+8)*2
            return max(b,red,min(b,red)+nn*2)+4*16*kk*2+4*cd(kk,32)*nn*2
        configs=[c for c in ((128,128,256),(64,128,128),(128,64,128)) if k%c[0]==0 and n%c[1]==0 and cache(c[0],c[1])<=smem-512]
        if not configs:raise ValueError('Original native configuration unavailable')
        selected=configs[0]
        if n//selected[1]*4<=sms and cache(128,64)<=smem:selected=(128,64,128)
        if selected!=(tk,tn,128):raise ValueError('Native-selected256 or changed native dispatch')
        nt=n//tn;kt=k//tk;part2=nt;part1=0
        if nt>sms:
            part2=nt%sms
            if part2*3<=sms:part2+=sms
            part1=(nt-part2)//sms
        iters=cd(kt*part2,sms);begin=iters*cta;end=min(iters*(cta+1),kt*part2);actual=part1
        while begin<end:
            row=begin%kt;length=min(end-begin,kt-row);actual+=1;begin+=length
        if actual!=count:raise ValueError('WholevirtualCTA output count, not one callback per chunk')
        spans=[self._gemma31b_native_span(t,shape,dtype,(shape[1],1)) for t,shape,dtype in [(A,(1,k),bfloat16),(B,(k//16,n*2),int32),(scales,(k//32,n),bfloat16),(native_output,(1,n),bfloat16)]+[(t,(1,16*tn),float32) for t in partials]]
        for i in range(4,len(spans)):
            r,a,b=spans[i]
            if any(r==rr and a<bb and aa<b for rr,aa,bb in spans[:i]):raise ValueError('Native partial output overlaps operand/other row')
        self._gemma31b_native_projection=True
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for tensor in [A,B,scales,native_output]+list(partials):tb.new_input(tensor,(-1,-1,-1),-1,True)
        self.kn_graph.customized([A,B,scales,native_output]+list(partials),tb)
        self.kn_graph.register_task(tb,'gemma31b.native-CTA-partials/v1',list(params))

    def gemma31b_native_BF16_epilogue_layer(self,reduced,output,tile_n):
        if self.target_cc not in (89,120) or tile_n not in (64,128):raise ValueError('Native epilogue target/tile')
        if len(output.stride)!=2 or output.stride[0]<tile_n or output.stride[0]>65536 or output.stride[0]%tile_n:raise ValueError('Original native B1 output stride')
        a=self._gemma31b_native_span(reduced,(1,16*tile_n),float32,(16*tile_n,1));b=self._gemma31b_native_span(output,(1,tile_n),bfloat16,(output.stride[0],1))
        if a[0]==b[0] and a[1]<b[2] and b[1]<a[2]:raise ValueError('Native epilogue overlap')
        self._gemma31b_native_projection=True
        tb=TBGraph(CyTBGraph((1,1,1),(128,1,1),1,64))
        for tensor in (reduced,output):tb.new_input(tensor,(-1,-1,-1),-1,True)
        self.kn_graph.customized([reduced,output],tb);self.kn_graph.register_task(tb,'gemma31b.native-BF16-epilogue/v1',[tile_n])
