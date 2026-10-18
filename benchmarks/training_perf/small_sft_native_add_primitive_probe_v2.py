"""Extend the native allocator proof to primitive dispatch and actual cache modes."""
from pathlib import Path


if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_native_add_pool_probe.py').read_text()
    extra = '''    # Preserve both original checkpoint modes, adapting only the saved CUDA operation.
    import inspect as source_inspect
    import sys
    import small_sft_attention_cache23 as attention_cache
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from gpu_setup.flops import MatrixArithmetic
    a = torch.ones(65536,device='cuda',dtype=torch.bfloat16)
    with active('MatrixArithmetic_primitive_and_exception'):
        mode = MatrixArithmetic(device_type='cuda')
        mode.phase = 'backward'
        with mode:
            summed = a+a
            try:
                torch.add(a,a,alpha=1+2j)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Expected native complex-alpha rejection')
    assert contains(summed) and bool((summed==2).all())
    assert scopes[-1]['counters'][3]==2 and scopes[-1]['counters'][6]==1
    del a,summed
    factory = source_inspect.getsource(attention_cache._context_factory)
    before = 'operation = torch.ops.aten._efficient_attention_forward.default'
    after = 'operation = torch.ops.aten.mm.default'
    assert factory.count(before)==1
    changed = factory.replace(before,after,1)
    assert changed.replace(after,before,1)==factory
    namespace = dict(contextmanager=contextmanager,_output_bytes=attention_cache._output_bytes)
    exec(compile(changed,__file__+':actual-cache-context','exec'),namespace)
    metadata = dict(cached_output_bytes=0,max_output_bytes=2**20,peak_cached_output_bytes=0,
        saved_output_bytes_total=0,cached_forward_calls=0,reused_forward_calls=0)
    layers = [dict(cached_forward_calls=0,reused_forward_calls=0) for _ in range(7)]
    routing = []
    x = torch.ones((256,256),device='cuda',dtype=torch.bfloat16,requires_grad=True)
    weight = torch.eye(256,device='cuda',dtype=torch.bfloat16)
    def cached_body(value):
        for _ in range(3):
            value = value+x
            routing.append(contains(value))
        value = torch.mm(value,weight)
        return value*value
    outputs = [checkpoint(cached_body,x,use_reentrant=False,
        context_fn=namespace['_context_factory'](torch,metadata,layer)).sum() for layer in layers]
    loss = sum(outputs)
    assert routing==[False]*21
    with active('actual_two_mode_attention_cache_context'):
        loss.backward()
    assert routing==[False]*21+[True]*21
    assert bool((x.grad==224).all()) and scopes[-1]['counters'][6]==1
    assert metadata['cached_output_bytes']==0
    assert metadata['cached_forward_calls']==metadata['reused_forward_calls']==7
    assert all(layer==dict(cached_forward_calls=1,reused_forward_calls=1) for layer in layers)
    del x,weight,outputs,loss

'''
    edits = [
        ('    import small_sft_native_add_pool as candidate',
         '    import small_sft_native_add_primitive as candidate'),
        ('    replay = []\n',extra+'    replay = []\n'),
        ('scope=\'Standalone native-worker selective storage proof only.',
         "cache_replay=metadata,scope='Primitive-filtered native-worker selective storage proof only:"),
    ]
    source = original
    for before,after in edits:
        assert source.count(before)==1
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(edits): inverse = inverse.replace(after,before,1)
    assert inverse==original
    exec(compile(source,__file__+':capability','exec'))
