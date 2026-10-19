"""Same full VJP screen, with byte identity to the ordinary dP allocation."""
from pathlib import Path

if __name__=='__main__':
    # Materialize the existing full-dP receiver script without running it.
    path = Path(__file__).with_name('small_sft_full_dp_probe.py')
    prepare = path.read_text()
    before = "    exec(compile(source,__file__+':full-dp-screen','exec'))"
    assert prepare.count(before)==1
    prepare = prepare.replace(before,'    _receiver_source = source',1)
    scope = dict(__name__='__main__',__file__=str(path))
    exec(compile(prepare,__file__+':prepare','exec'),scope)
    source = scope['_receiver_source']
    edits = [
        ('import small_sft_full_dp as receiver','import small_sft_full_dp_compressed as receiver'),
        ("physical['verified_compressed_allocations']==6","physical['verified_compressed_allocations']==7"),
        ("original = Path(__file__).with_name('small_sft_gradient_layout_probe.py').read_text()",
         'original = _gradient_probe_source'),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    gradient = Path(__file__).with_name('small_sft_gradient_layout_probe.py').read_text()
    before = '    import small_sft_gradient_layout as candidate'
    assert gradient.count(before)==1
    gradient = gradient.replace(before,before+'\n    import small_sft_full_dp as ordinary',1)
    identity = '''    ordinary_dp = ordinary.build(torch,arena=changed_arena)
    ordinary_result = ordinary_dp.backward(incoming,q,k,v,y,lse)
    compressed_result = changed.backward(incoming,q,k,v,y,lse)
    torch.cuda.synchronize()
    assert all(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
               for a,b in zip(ordinary_result,compressed_result))
    del ordinary_result,compressed_result
    report['ordinary_DP_byte_identity'] = True
'''
    before = '    started = time.monotonic()'
    assert gradient.count(before)==1
    _gradient_probe_source = gradient.replace(before,identity+before,1)
    exec(compile(source,__file__+':compressed-dp','exec'))
