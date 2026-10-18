    def vjp(torch,incoming,query,key,value,output,lse):
        if incoming.stride(-1)!=1:incoming=incoming.contiguous()
        length=query.shape[1]
        full_q=query.transpose(1,2).squeeze(0)
        dq=torch.empty_like(full_q,memory_format=torch.contiguous_format)
        dk_all=torch.empty_like(dq);dv_all=torch.empty_like(dq)
        scratch=_compressible_arena.get(torch,'scratch',(2,group_heads,4096,length),torch.bfloat16)
        for head in range(0,8,group_heads):
            stop=head+group_heads
            qg,kg,vg,gg,og=[t[:,:,head:stop] for t in (query,key,value,incoming,output)]
            local_lse=lse[:,head:stop]
            delta=torch.empty((group_heads,length),device=query.device,dtype=torch.float32)
            parent.kernels()[0][((length+15)//16,group_heads)](og,gg,delta,length,
                *og.stride()[1:3],*gg.stride()[1:3],16,num_warps=4,enable_fp_fusion=False)
            q,k,v,g=[t.transpose(1,2).squeeze(0) for t in (qg,kg,vg,gg)]
            dk=_compressible_arena.get(torch,'dk',(group_heads,length,512),torch.float32,zero=True)
            dv=_compressible_arena.get(torch,'dv',(group_heads,length,512),torch.float32,zero=True)
            for start in range(0,length,4096):
                end=min(start+4096,length);rows=end-start
                count=group_heads*rows*end
                p=scratch[0].view(-1)[:count].view(group_heads,rows,end)
                ds=scratch[1].view(-1)[:count].view(group_heads,rows,end)
                kernel()[((rows+63)//64,(end+127)//128,group_heads)](
                    qg,kg,vg,gg,local_lse,delta,p,ds,length,rows,end,start,
                    *qg.stride()[1:3],*kg.stride()[1:3],*vg.stride()[1:3],*gg.stride()[1:3],
                    local_lse.stride(1),64,128,32,num_warps=8,num_stages=2,enable_fp_fusion=False)
                dq[head:stop,start:end].copy_(torch.bmm(ds,k[:,:end]))
                _accumulate(torch,dk[:,:end],ds,q[:,start:end])
                _accumulate(torch,dv[:,:end],p,g[:,start:end])
                del p,ds
            dk_all[head:stop].copy_(dk);dv_all[head:stop].copy_(dv)
            del dk,dv,delta
        return tuple(t.unsqueeze(0).transpose(1,2) for t in (dq,dk_all,dv_all))
