"""Characterize callback nesting for native add wrapper, view and zero cases."""
import argparse
import ctypes
import json
from pathlib import Path


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    from contextlib import nullcontext
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    native = ctypes.CDLL(str(args.library))
    native.native_add_observer_enable.argtypes = [ctypes.c_uint64]
    native.native_add_observer_enable.restype = ctypes.c_int
    native.native_add_observer_disable.restype = ctypes.c_int
    native.native_add_observer_stat.argtypes = [ctypes.c_int]
    native.native_add_observer_stat.restype = ctypes.c_uint64
    a = torch.ones(65536,dtype=torch.bfloat16)
    b = a*2
    zero = torch._efficientzerotensor((65536,),dtype=torch.bfloat16,device='cpu')
    cases = [
        ('ordinary',a,b,3,False),
        ('negative_left',torch._neg_view(a),b,1,False),
        ('negative_right',a,torch._neg_view(b),-1,False),
        ('negative_both',torch._neg_view(a),torch._neg_view(b),-3,False),
        ('zero_left',zero,b,2,False),
        ('zero_right',a,zero,1,False),
        ('zero_both',zero,zero,0,False),
        ('transpose',a.view(256,256).T,b.view(256,256).T,3,False),
        ('autograd',a.clone().requires_grad_(),b.clone().requires_grad_(),3,False),
        ('autocast',a,b,3,True),
    ]
    rows = []
    for name,left,right,expected,autocast in cases:
        flags = [dict(is_neg=t.is_neg(),is_conj=t.is_conj(),zero=t._is_zerotensor(),
                      strides=list(t.stride()),requires_grad=t.requires_grad) for t in (left,right)]
        assert native.native_add_observer_enable(65536)==0
        try:
            with torch.autocast('cpu',dtype=torch.bfloat16) if autocast else nullcontext():
                value = torch.add(left,right)
        finally:
            assert native.native_add_observer_disable()==0
        counters = [native.native_add_observer_stat(i) for i in range(8)]
        assert counters[3]==counters[4] and counters[5]==counters[7]==0
        assert float(value.float().sum())==expected*65536
        rows.append(dict(name=name,flags=flags,counters=counters))
        (args.output/'partial.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
        print(json.dumps(rows[-1]),flush=True)
    assert native.native_add_observer_enable(65536)==0
    try:
        value = torch.vmap(torch.add)(a.unsqueeze(0),b.unsqueeze(0))
    finally:
        assert native.native_add_observer_disable()==0
    counters = [native.native_add_observer_stat(i) for i in range(8)]
    assert counters[3]==counters[4] and counters[5]==counters[7]==0
    assert float(value.float().sum())==3*65536
    rows.append(dict(name='vmap',counters=counters))
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,
        scope='CPU native callback nesting characterization only, not allocation support or full-model qualification.'),indent=2)+'\n')
    print(json.dumps(rows[-1]),flush=True)
