"""Same byte/timing screen as large rows, on real local-attention planes."""
import inspect

try:
    from . import large_sft_native_softmax_probe as parent
    from . import large_sft_native_warp_pack as fused
except ImportError:
    import large_sft_native_softmax_probe as parent
    import large_sft_native_warp_pack as fused


SEAMS = (
    ("Path(plan['diagnostic_job']),59)","Path(plan['diagnostic_job']),0)"),
    ('assert window is None and total == 32212 and kv == 4',
     'assert window == 1024 and total == 32212 and kv == 16'),
    ("schema='large_sft_native_softmax_pack_screen_v1'","schema='large_sft_native_warp_pack_screen_v1'"),
    ('for end in (12288,16384,24576,32212):','for end in (1024,2048,16384,32212):'),
    ('start = (end-1)//256*256;length = end-start',
     'start = (end-1)//1024*1024;length = end-start;kstart=max(0,start-1023)'),
    ('torch.mm(q[0,:8,start:end].reshape(8*length,512),k[0,0,:end].T,\n            out_dtype=torch.float32).reshape(8,length,end)',
     'torch.mm(q[0,:2,start:end].reshape(2*length,256),k[0,0,kstart:end].T,\n            out_dtype=torch.float32).reshape(2,length,end-kstart)'),
    ("mask = torch.arange(end,device='cuda')[None,:] <= torch.arange(start,end,device='cuda')[:,None]",
     "keys=torch.arange(kstart,end,device='cuda')[None,:];queries=torch.arange(start,end,device='cuda')[:,None]\n        mask=(keys<=queries)&(keys>queries-1024)"),
    ('backend.pack(logits,start,length,True)','backend.warp_pack(logits,start,length,kstart,1024,True)'),
    ('query_length=length,classes=end,elements=', 'query_length=length,classes=end-kstart,elements='),
    ('backend.pack(logits,start,length,False)','backend.warp_pack(logits,start,length,kstart,1024,False)'))


def render(source):
    original = source
    for before,after in SEAMS:
        assert source.count(before) == 1
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return source


if __name__ == '__main__':
    namespace = {**vars(parent),'fused':fused,'__doc__':__doc__}
    exec(compile(render(inspect.getsource(parent.main)),__file__+':main','exec'),namespace)
    namespace['main']()
