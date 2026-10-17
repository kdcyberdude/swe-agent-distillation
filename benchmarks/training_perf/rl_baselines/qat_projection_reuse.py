"""Reuse identical native fused projection values within one decode call."""


def install(torch, native, actor, audit):
    original = native._native_forward
    forward = actor.text_model.forward
    cached = {}
    enabled = False
    audit.update(qat_decode_fused_projection_hits=0, qat_decode_fused_projection_misses=0)

    def project(inputs, spec):
        if not enabled or inputs.numel() // inputs.shape[-1] != 1:
            return original(inputs, spec)
        native.require(native.checkpoint_stat(spec['path']) == spec['checkpoint_stat'],
                       'Immutable fused projection checkpoint changed')
        key = (inputs.data_ptr(), inputs._version, tuple(inputs.shape), tuple(inputs.stride()),
               inputs.dtype, inputs.device, spec['path'], spec['group_stems'], spec['group_shape'])
        if cached.get('key') != key:
            cached.clear()
            full = dict(spec, output_slice=(0, spec['group_shape'][0]))
            cached.update(key=key, value=original(inputs, full))
            audit['qat_decode_fused_projection_misses'] += 1
        else:
            audit['qat_decode_fused_projection_hits'] += 1
        first, last = spec['output_slice']
        return cached['value'][..., first:last].contiguous()

    def decode(*args, **kwargs):
        nonlocal enabled
        if torch.is_grad_enabled():
            raise ValueError('Fused decode reuse is inference only')
        cached.clear()
        enabled = True
        try:
            return forward(*args, **kwargs)
        finally:
            enabled = False
            cached.clear()

    native._native_forward = project
    actor.text_model.forward = decode

    def restore():
        if native._native_forward is not project or actor.text_model.forward is not decode:
            raise ValueError('Fused decode bindings changed unexpectedly')
        native._native_forward = original
        actor.text_model.forward = forward
    return restore
