"""Owned compressed scratch for the original three full dense MLP VJP GEMMs."""


def product(torch,inputs,weight,out):
    torch.mm(inputs.reshape(-1,inputs.shape[-1]),weight.T,out=out.reshape(-1,out.shape[-1]))
    return out


def input_vjp(torch,fast,x,incoming,weights,*,arena,capacity):
    if (x.shape!=incoming.shape or x.shape[0]!=1 or x.shape[1]>capacity
            or x.dtype!=torch.bfloat16 or incoming.dtype!=x.dtype):
        raise ValueError('Bounded single-document BF16 MLP input/gradient required')
    indices = incoming.ne(0).any(dim=-1).reshape(-1).nonzero().flatten()
    if indices.numel()==x.shape[1]:
        return fast.input_vjp(torch,x,incoming,*weights)
    wg,wu,wd = weights
    rows = x.shape[1]
    def scratch(key,width):
        return arena.get(torch,key,(1,capacity,width),x.dtype)[:,:rows]
    gate,up = scratch('MLP.gate',wg.shape[0]),scratch('MLP.up',wg.shape[0])
    gate.zero_();up.zero_()
    if indices.numel():
        selected = x.index_select(1,indices)
        gate.index_copy_(1,indices,fast.product(torch,selected,wg))
        up.index_copy_(1,indices,fast.product(torch,selected,wu))
    dm = product(torch,incoming,wd.T,scratch('MLP.dMiddle',wg.shape[0]))
    fast.gate._kernel[((gate.numel()+511)//512,)](
        gate,up,dm,gate,gate,up,gate.numel(),True,512,enable_fp_fusion=False)
    first = product(torch,gate,wg.T,scratch('MLP.dX.gate',x.shape[-1]))
    second = product(torch,up,wu.T,scratch('MLP.dX.up',x.shape[-1]))
    # This fresh output must survive reuse of all five persistent scratch stores.
    return first+second
