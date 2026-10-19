"""Feasibility only: native forward mm and backward bmm score bytes.

Global forward and backward both use query256 with identical key ranges.
Test all four KV heads on retained actual operands before implementing a cache
of native softmax max/sum values. No cached reduction kernel exists yet.
"""
import inspect
import itertools
import linecache

try:
    from . import large_sft_native_softmax_probe as parent
except ImportError:
    import large_sft_native_softmax_probe as parent

SEAMS = (
    ('    for end in (12288,16384,24576,32212):\n',
     '    for head,end in itertools.product(range(4),(12288,16384,24576,32212)):\n'),
    ('        logits = torch.mm(q[0,:8,start:end].reshape(8*length,512),k[0,0,:end].T,\n',
     '        logits = torch.mm(q[0,head*8:head*8+8,start:end].reshape(8*length,512),k[0,head,:end].T,\n'),
    ('        high,low,probability = backend.pack(logits,start,length,True)\n',
     '        backward_logits = torch.bmm(q[0,head*8:head*8+8,start:end].reshape(1,8*length,512),\n'
     '            k[0,head,:end].T.unsqueeze(0),out_dtype=torch.float32).reshape(8,length,end)\n'
     '        score_equal = torch.equal(logits.view(torch.int32),backward_logits.view(torch.int32))\n'
     '        assert score_equal, (head,start,length,end)\n'
     '        del backward_logits\n'
     '        high,low,probability = backend.pack(logits,start,length,True)\n'),
    ('        row = dict(query_start=start,query_length=length,classes=end,elements=logits.numel(),\n',
     '        row = dict(KV_head=head,forward_mm_backward_bmm_all_FP32_score_bytes_equal=score_equal,\n'
     '            query_start=start,query_length=length,classes=end,elements=logits.numel(),\n'),
    ("    report = dict(schema='large_sft_native_softmax_pack_screen_v1',physical_gpu=gpu,\n",
     "    report = dict(schema='large_sft_probability_reuse_feasibility_v1',scope=__doc__,physical_gpu=gpu,\n"))


def source():
    original = inspect.getsource(parent.main)
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return changed


if __name__ == '__main__':
    changed = source()
    filename = __file__+':feasibility'
    linecache.cache[filename] = (len(changed),None,changed.splitlines(True),filename)
    namespace = {**vars(parent),'itertools':itertools,'__doc__':__doc__}
    exec(compile(changed,filename,'exec'),namespace)
    namespace['main']()
