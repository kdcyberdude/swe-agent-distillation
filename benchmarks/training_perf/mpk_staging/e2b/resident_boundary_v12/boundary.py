"""Fresh resident request binding; no imports or device work at module import."""
def bind(runtime,bridge,epoch,token,position,logits,stream):
    from bridge import inspect_tensor,validate_bindings
    bridge._require_live()
    if bridge.epoch!=epoch or bridge.state not in ('ready','finished') or len(bridge.generated)!=1:
        raise ValueError('fresh exact native-prefill epoch required')
    if hasattr(bridge,'runtime') or runtime._model_tensors:
        raise ValueError('fresh unbound runtime required; stale descriptors forbidden')
    if stream.device.type!='cuda' or stream.device.index!=bridge.export['device_index']:
        raise ValueError('native producer/consumer device differs')
    actual=dict(bridge.bindings)
    for name,tensor in [('token',token),('position',position),('logits_softcap',logits)]:
        actual[name]=inspect_tensor(name,tensor,True)
    validate_bindings(actual)
    device=bridge.export['device_index']
    if any(b.device_index!=device for b in actual.values()):raise ValueError('mixed-device model bindings')
    for name in ('token','position'):
        b=actual[name]
        if b.dtype!='torch.int64' or b.shape!=(1,) or b.stride!=(1,):raise ValueError('original token/position layout required')
    b=actual['logits_softcap']
    if b.dtype!='torch.bfloat16' or b.shape!=(1,262144) or b.stride!=(262144,1):raise ValueError('original BF16 logits required')
    symbols=bridge.bind_runtime(runtime)
    for i in range(15):symbols[f'cache.{i}']={'k':symbols[f'cache.{i}.k'],'v':symbols[f'cache.{i}.v']}
    symbols['token']=runtime.attach_input(token,name='token')
    symbols['position']=runtime.attach_input(position,name='position')
    out=runtime.attach_input(logits,name='logits_softcap')
    bridge.wait_ready(stream)
    # Retain exact descriptors and existing tensors together, never accept a
    # caller-supplied symbol table independent of these actual attachments.
    return symbols,out,actual


def validate_before_launch(runtime,bridge,epoch,stream,actual,controls):
    from bridge import inspect_tensor,validate_bindings
    bridge._require_live()
    if bridge.epoch!=epoch or bridge.runtime is not runtime or bridge.stream is not stream or bridge.state not in ('ready','finished') or len(bridge.generated)!=1:
        raise ValueError('resident producer epoch/stream/runtime changed')
    for name,tensor in bridge.tensors.items():
        if runtime._model_tensors.get(name.replace('.', '_')) is not tensor:
            raise ValueError('canonical native runtime reference changed')
    current={name:inspect_tensor(name,t,bridge.bindings[name].writable) for name,t in bridge.tensors.items()}
    for name in ('token','position','logits_softcap'):
        current[name]=inspect_tensor(name,runtime._model_tensors[name],True)
    if current!=actual:raise ValueError('original native storage changed after binding')
    for name,tensor in controls.items():
        if runtime._model_tensors.get(name) is not tensor:raise ValueError('canonical control reference changed')
        current[name]=inspect_tensor(name,tensor,True)
    validate_bindings(current)
    if any(b.device_index!=bridge.export['device_index'] for b in current.values()):raise ValueError('mixed-device resident controls')
    bridge.wait_ready(stream)
