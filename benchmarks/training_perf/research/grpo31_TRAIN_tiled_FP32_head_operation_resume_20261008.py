"""FP32 constant-head primal/VJP with one transient vocabulary tile and one final cast."""


def make_head(torch, weight_BF16, vocabulary_tile=2048, trace=None):
    if weight_BF16.dtype != torch.bfloat16 or weight_BF16.ndim != 2 or weight_BF16.requires_grad:
        raise ValueError('Constant represented BF16 matrix required')
    if type(vocabulary_tile) is not int or vocabulary_tile < 1:
        raise ValueError('Positive vocabulary tile required')
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != 'highest':
        raise ValueError('Explicit TF32-off FP32 precision required')

    class ConstantTiledLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, states_FP32, weight):
            if states_FP32.dtype != torch.float32 or states_FP32.ndim != 2:
                raise ValueError('FP32 two-dimensional selected states required')
            if states_FP32.shape[1] != weight.shape[1] or states_FP32.device != weight.device:
                raise ValueError('Identical head geometry and device required')
            ctx.save_for_backward(weight)
            ctx.rows = states_FP32.shape[0]
            logits = torch.empty((ctx.rows, weight.shape[0]),dtype=torch.float32,device=states_FP32.device)
            with torch.autocast(device_type=states_FP32.device.type,enabled=False):
                for start in range(0,weight.shape[0],vocabulary_tile):
                    stop=min(start+vocabulary_tile,weight.shape[0])
                    tile=weight[start:stop].float()
                    values=torch.mm(states_FP32,tile.t())
                    logits[:,start:stop].copy_(values)
                    del values,tile
            if trace is not None:
                trace(dict(phase='forward',saved_weight_dtype=str(weight.dtype),
                    saved_weight_storage=weight.untyped_storage().data_ptr(),
                    saved_FP32_weight_tiles=0,output_dtype=str(logits.dtype),rows=ctx.rows,
                    maximum_FP32_weight_tile_bytes=min(vocabulary_tile,weight.shape[0])*weight.shape[1]*4))
            return logits

        @staticmethod
        def backward(ctx, incoming_FP32):
            weight,=ctx.saved_tensors
            if incoming_FP32.dtype != torch.float32 or incoming_FP32.shape != (ctx.rows,weight.shape[0]):
                raise ValueError('Complete FP32 incoming head cotangent required')
            gradient=torch.zeros((ctx.rows,weight.shape[1]),dtype=torch.float32,device=weight.device)
            with torch.autocast(device_type=weight.device.type,enabled=False):
                for start in range(0,weight.shape[0],vocabulary_tile):
                    stop=min(start+vocabulary_tile,weight.shape[0])
                    tile=weight[start:stop].float()
                    gradient.addmm_(incoming_FP32[:,start:stop],tile)
                    del tile
            if trace is not None:
                trace(dict(phase='backward',accumulation_dtype=str(gradient.dtype),
                    returned_gradient_dtype=str(gradient.dtype),weight_gradient=None,
                    saved_weight_storage=weight.untyped_storage().data_ptr()))
            return gradient,None

    def head(states):
        # One cast outside the custom function returns the entire gradient to
        # the original BF16 leaf once; no tile returns a partial BF16 gradient.
        return ConstantTiledLinear.apply(states.float(),weight_BF16)

    return head
