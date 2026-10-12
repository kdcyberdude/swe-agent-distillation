"""Default-off D256 banded core; no router install or import-time framework use."""

def block_contract(sequence, window):
    assert type(sequence) is int and 0 < sequence <= 32768
    assert type(window) is int and 0 < window <= 1024
    return [(start, min(start+window, sequence), max(0,start-window),
             min(start+window,sequence)) for start in range(0,sequence,window)]


def create_candidate(torch):
    def streamed(query,key,value,w,scaling,dropout,num_key_value_groups):
        # Exact original-core interface. Only call after the UNCHANGED native
        # plain-band predicate accepted its full mask; this core never bypasses it.
        assert not torch.compiler.is_compiling(), 'Held compiled banded integration'
        B,H,S,D=query.shape
        assert B in (1,2) and H==32 and D==256 and key.shape==(B,16,S,D)
        assert value.shape==key.shape and num_key_value_groups==2
        assert query.dtype==key.dtype==value.dtype==torch.bfloat16
        assert query.is_cuda and query.device==key.device==value.device
        assert all(x.stride(-1)==1 for x in (query,key,value))
        assert scaling==1.0 and dropout==0.0, 'Only original deterministic native contract'
        blocks=[]
        for q0,q1,k0,k1 in block_contract(S,w):
            # Views preserve native absolute positions; no whole-sequence padding,
            # repeated heads, overlap-window fold/reshape, or square score matrix.
            q=query[:,:,q0:q1,:]
            k=key[:,:,k0:k1,:].repeat_interleave(num_key_value_groups,dim=1)
            v=value[:,:,k0:k1,:].repeat_interleave(num_key_value_groups,dim=1)
            qi=torch.arange(q0,q1,device=query.device)[:,None]
            ki=torch.arange(k0,k1,device=query.device)[None,:]
            mask=((ki<=qi)&(ki>qi-w))[None,None,:,:]
            out=torch.nn.functional.scaled_dot_product_attention(q,k,v,
                attn_mask=mask,dropout_p=dropout,scale=scaling)
            # Native result is B,S,H,D. Concatenate already-transposed block
            # views directly to avoid a second whole-output permutation copy.
            blocks.append(out.transpose(1,2))
        return torch.cat(blocks,dim=1).contiguous()
    return streamed


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"router_installed":false}')
