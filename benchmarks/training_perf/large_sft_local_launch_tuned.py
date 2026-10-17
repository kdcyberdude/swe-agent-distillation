"""Admitted local QK batching and launch-only three-pass VJP scheduling."""
import inspect

try:
    from . import large_sft_local_qk_batch as forward
    from . import large_sft_fused_local_vjp as backward
except ImportError:
    import large_sft_local_qk_batch as forward
    import large_sft_fused_local_vjp as backward

LENGTHS = forward.LENGTHS
LAUNCHES = {(8,9):((4,2),(4,1),(8,3)),(12,0):((4,1),(4,1),(8,3))}


def source():
    original = inspect.getsource(backward.create)
    before = '        options=dict(M=M,N=N,num_warps=8,num_stages=1,enable_fp_fusion=False,enable_reflect_ftz=False)\n'
    after = '        options=[dict(M=M,N=N,num_warps=w,num_stages=s,enable_fp_fusion=False,enable_reflect_ftz=False) for w,s in _launches]\n'
    seams = [(before,after)]
    for name,index in [('first',0),('second',1),('third',2)]:
        lines = [line for line in original.splitlines(True) if line.lstrip().startswith(name+'[')]
        assert len(lines) == 1 and lines[0].count('**options)') == 1
        seams.append((lines[0],lines[0].replace('**options)',f'**options[{index}])')))
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original, 'Only three launch option dictionaries change'
    return changed


def create(torch,*,enabled=False):
    assert enabled is True
    capability = torch.cuda.get_device_capability()
    launches = LAUNCHES[capability]
    namespace = {**vars(backward),'_launches':launches}
    exec(compile(source(),__file__+':launch_inverse','exec'),namespace)
    local = namespace['create'](torch,enabled=True)
    core = forward.create(torch,enabled=True)
    original = core.vjp
    def vjp(q,k,v,go,window):
        return local.vjp(q,k,v,go,window) if window == 1024 else original(q,k,v,go,window)
    core.vjp = vjp
    core.local_launches = launches
    return core
