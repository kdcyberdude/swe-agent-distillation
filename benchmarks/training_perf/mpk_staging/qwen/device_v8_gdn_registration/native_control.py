"""Actual native post-conv MTP operator; caller must provide separate before state."""
def native_control(buffers,native_op):
    qkv,abgate,a_log,dt_bias,norm,control,state,out=buffers
    # Exact strided views meet native channels/head-row contiguity contracts.
    return native_op(mixed_qkv=qkv,a=abgate[:,:48],b=abgate[:,48:96],A_log=a_log.view(48),dt_bias=dt_bias.view(48),
        state_indices=control[:,3:].contiguous(),cu_seqlens=control[0,:2].contiguous(),num_accepted_tokens=control[0,2:3].contiguous(),
        state=state.view(state.shape[0],48,128,128),output_gate=abgate[:,96:].view(5,48,128),norm_weight=norm.view(128),
        out=out.view(5,48,128),scale=128**-.5,norm_eps=1.e-6,output_gate_activation='silu')
