"""Exact frozen worker7 guard helpers; no framework imports or model code."""
import traceback
MAX_LOSS_ROWS=400

def activation_guard(torch,result):
    def pack(value):
        count=value.numel();key=str(value.device);result['saved_tensor_devices'][key]=result['saved_tensor_devices'].get(key,0)+1
        if count and value.is_floating_point():
            if value.device.type!='cuda' and 'rejected_saved_tensor_metadata' not in result:
                try:stride=list(value.stride())
                except RuntimeError:stride=None
                result['rejected_saved_tensor_metadata']=dict(device=key,shape=list(value.shape),stride=stride,
                    dtype=str(value.dtype),numel=count,nbytes=count*value.element_size(),requires_grad=value.requires_grad,
                    layout=str(value.layout),tensor_class=type(value).__module__+'.'+type(value).__qualname__,
                    caller_stack=[dict(filename=row.filename,lineno=row.lineno,function=row.name)
                        for row in traceback.extract_stack(limit=17)[:-1]],
                    scope='First rejected nonempty floating saved tensor metadata only; logical bytes, no tensor values, copies or storage-residency inference.')
            assert value.device.type=='cuda', 'Nonempty floating activation saved onCPU'
        return value.detach()
    return torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value)

def functional_cuda_boundary(torch,values,result,label):
    """Metadata-only native functional inputs/savedgradient/outputs; no inner hooks."""
    tensors=[]
    def visit(value):
        if isinstance(value,torch.Tensor):tensors.append(value)
        elif isinstance(value,(list,tuple)):
            for item in value:visit(item)
        elif isinstance(value,dict):
            for item in value.values():visit(item)
    visit(values);assert len(tensors)<=64
    rows=[dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device),numel=value.numel(),requires_grad=value.requires_grad) for value in tensors]
    status=result.setdefault('functional_boundary_guard',dict(counts={},last={},scope='Native functional inputs, ctx.save_for_backward gradient, returned outputs/backward. Intermediate/opaque compiled-kernel residency andphysicalwire traffic unknown; no savedhooks insidetorch.func.'))
    status['counts'][label]=status['counts'].get(label,0)+1;assert status['counts'][label]<=MAX_LOSS_ROWS*16
    status['last'][label]=rows
    for value,row in zip(tensors,rows):
        if value.numel() and value.device.type!='cuda':
            result['rejected_functional_boundary']=dict(label=label,tensor=row)
            raise AssertionError('Native functional computational tensor must remainCUDA')

def functional_forward_with_guard(torch,original,ctx,args,kwargs,result):
    functional_cuda_boundary(torch,(args,kwargs),result,'forward_inputs')
    output=original(ctx,*args,**kwargs)
    functional_cuda_boundary(torch,output,result,'forward_outputs')
    return output

def functional_backward_with_guard(torch,original,ctx,args,kwargs,result):
    functional_cuda_boundary(torch,ctx.saved_tensors,result,'saved_gradient')
    functional_cuda_boundary(torch,(args,kwargs),result,'backward_inputs')
    output=original(ctx,*args,**kwargs)
    functional_cuda_boundary(torch,output,result,'backward_outputs')
    return output
