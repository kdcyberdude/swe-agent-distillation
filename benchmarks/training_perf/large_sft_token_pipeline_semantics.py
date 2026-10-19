"""CPU semantic prototype of full-prefix token streaming and its autograd.

This small dense model is not a Gemma provider or benchmark. Verify causal
cross-block K/V gradients and global masked-loss weighting before designing a
distributed native-QAT executor. Caches retain their computation graphs.
"""


def project(hidden,weights,heads,kv_heads,dim):
    length=hidden.shape[1]
    q=(hidden@weights['q']+(hidden@weights['qa'])@weights['qb']*2).reshape(1,length,heads,dim).transpose(1,2)
    k=(hidden@weights['k']).reshape(1,length,kv_heads,dim).transpose(1,2)
    v=(hidden@weights['v']+(hidden@weights['va'])@weights['vb']*2).reshape(1,length,kv_heads,dim).transpose(1,2)
    return q,k,v


def finish(torch,hidden,weights,q,prefix_k,prefix_v,start,heads,kv_heads,dim):
    length=hidden.shape[1];end=start+length
    prefix_k=prefix_k.repeat_interleave(heads//kv_heads,dim=1)
    prefix_v=prefix_v.repeat_interleave(heads//kv_heads,dim=1)
    assert prefix_k.shape[2]==prefix_v.shape[2]==end
    legal=torch.arange(end,device=hidden.device)[None,:]<=torch.arange(start,end,device=hidden.device)[:,None]
    scores=(q@prefix_k.transpose(-1,-2)).masked_fill(~legal,-float('inf'))
    attention=scores.softmax(-1)@prefix_v
    hidden=hidden+attention.transpose(1,2).reshape(1,length,heads*dim)@weights['o']
    activation=torch.nn.functional.gelu(hidden@weights['gate'],approximate='tanh')*(hidden@weights['up'])
    return hidden+activation@weights['down']


def chunk(torch,hidden,weights,keys,values,start,heads,kv_heads,dim):
    q,k,v=project(hidden,weights,heads,kv_heads,dim)
    keys.append(k);values.append(v)
    return finish(torch,hidden,weights,q,torch.cat(keys,dim=2),torch.cat(values,dim=2),start,heads,kv_heads,dim)


def forward_states(torch,inputs,layers,block,heads,kv_heads,dim):
    assert inputs.ndim==3 and inputs.shape[0]==1 and heads%kv_heads==0 and block>0
    caches=[([],[]) for _ in layers]
    roots=[[] for _ in layers]
    outputs=[]
    for start in range(0,inputs.shape[1],block):
        hidden=inputs[:,start:start+block]
        for index,(weights,(keys,values)) in enumerate(zip(layers,caches)):
            roots[index].append(hidden)
            hidden=chunk(torch,hidden,weights,keys,values,start,heads,kv_heads,dim)
        outputs.append(hidden)
    return (torch.cat(outputs,dim=1),[torch.cat(parts,dim=1) for parts in roots],
        [(torch.cat(k,dim=2),torch.cat(v,dim=2)) for k,v in caches])


def stream(torch,inputs,layers,block,*,heads,kv_heads,dim):
    return forward_states(torch,inputs,layers,block,heads,kv_heads,dim)[0]


def backward_stream(torch,inputs,layers,incoming,block,*,heads,kv_heads,dim):
    """Manual reverse token/stage wave with persistent prefix dK/dV.

    The forward caches are values only. All cross-block K/V gradients are
    explicitly accumulated before their owning projection is differentiated.
    This CPU FP64 proof does not prescribe native GPU reduction order.
    """
    with torch.no_grad():_,roots,caches=forward_states(torch,inputs,layers,block,heads,kv_heads,dim)
    pending=[(torch.zeros_like(k),torch.zeros_like(v)) for k,v in caches]
    levels=[torch.zeros_like(inputs) for _ in range(len(layers)+1)]
    levels[-1].copy_(incoming)
    parameters=[{name:weight for name,weight in w.items() if weight.requires_grad} for w in layers]
    parameter_grads={(index,name):torch.zeros_like(weight) for index,p in enumerate(parameters) for name,weight in p.items()}
    for start in reversed(range(0,inputs.shape[1],block)):
        end=min(inputs.shape[1],start+block)
        for index in reversed(range(len(layers))):
            with torch.enable_grad():
                local=roots[index][:,start:end].detach().requires_grad_()
                q,k,v=project(local,layers[index],heads,kv_heads,dim)
                query=q.detach().requires_grad_()
                prefix_k=caches[index][0][:,:,:end].detach().requires_grad_()
                prefix_v=caches[index][1][:,:,:end].detach().requires_grad_()
                value=finish(torch,local,layers[index],query,prefix_k,prefix_v,start,heads,kv_heads,dim)
                direct,gq,gk,gv=torch.autograd.grad(value,(local,query,prefix_k,prefix_v),levels[index+1][:,start:end])
                pending[index][0][:,:,:end].add_(gk);pending[index][1][:,:,:end].add_(gv)
                gradients=torch.autograd.grad((q,k,v),(local,*parameters[index].values()),
                    (gq,pending[index][0][:,:,start:end],pending[index][1][:,:,start:end]))
            levels[index][:,start:end].copy_(direct+gradients[0])
            for name,gradient in zip(parameters[index],gradients[1:]):parameter_grads[index,name].add_(gradient)
            pending[index][0][:,:,start:end].zero_();pending[index][1][:,:,start:end].zero_()
    assert all(not value.count_nonzero() for pair in pending for value in pair)
    return levels[0],parameter_grads
