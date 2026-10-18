"""Isolate native add nesting inside the unchanged attention cache contexts."""
import argparse
from contextlib import contextmanager
import ctypes
import inspect
import json
from pathlib import Path


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    from torch.utils.checkpoint import checkpoint
    import small_sft_attention_cache23 as cache
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    native = ctypes.CDLL(str(args.library))
    native.native_add_observer_enable.argtypes = [ctypes.c_uint64]
    native.native_add_observer_enable.restype = ctypes.c_int
    native.native_add_observer_disable.restype = ctypes.c_int
    native.native_add_observer_stat.argtypes = [ctypes.c_int]
    native.native_add_observer_stat.restype = ctypes.c_uint64
    # The only CPU adaptation is the saved operation: dense mm replaces CUDA attention.
    original = inspect.getsource(cache._context_factory)
    before = 'operation = torch.ops.aten._efficient_attention_forward.default'
    after = 'operation = torch.ops.aten.mm.default'
    assert original.count(before)==1
    source = original.replace(before,after,1)
    assert source.replace(after,before,1)==original
    scope = dict(contextmanager=contextmanager,_output_bytes=cache._output_bytes)
    exec(compile(source,__file__+':actual-cache-context','exec'),scope)
    rows, reference = [], None
    for cached in (False,True):
        metadata = dict(cached_output_bytes=0,max_output_bytes=2**20,
            peak_cached_output_bytes=0,saved_output_bytes_total=0,
            cached_forward_calls=0,reused_forward_calls=0)
        layers = [dict(cached_forward_calls=0,reused_forward_calls=0) for _ in range(7)]
        x = torch.ones((256,256),dtype=torch.bfloat16,requires_grad=True)
        weight = torch.eye(256,dtype=torch.bfloat16)
        def body(value):
            value = value+value
            value = value+x
            value = value+x
            value = torch.mm(value,weight)
            return value*value
        outputs = []
        for layer in layers:
            options = dict(context_fn=scope['_context_factory'](torch,metadata,layer)) if cached else {}
            outputs.append(checkpoint(body,x,use_reentrant=False,**options).sum())
        loss = sum(outputs)
        assert native.native_add_observer_enable(65536)==0
        try:
            loss.backward()
        finally:
            assert native.native_add_observer_disable()==0
        counts = [native.native_add_observer_stat(i) for i in range(8)]
        assert counts[3]==counts[4] and counts[5]==counts[7]==0
        if reference is None:
            reference = x.grad.clone()
            assert counts[3]>0 and counts[6]==1
        else:
            assert torch.equal(x.grad,reference)
            assert counts[3]==rows[0]['counters'][3]+42 and counts[6]==3, counts
            assert metadata['cached_forward_calls']==metadata['reused_forward_calls']==7
            assert metadata['cached_output_bytes']==0
            assert all(layer==dict(cached_forward_calls=1,reused_forward_calls=1) for layer in layers)
        rows.append(dict(cached=cached,counters=counts,cache=metadata,layers=layers,
            gradients_exact=True,extra_nested_records=counts[3]-(rows[0]['counters'][3] if rows else counts[3])))
        (args.output/'partial.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
        print(json.dumps(rows[-1]),flush=True)
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,
        scope='CPU reproduction of the original two attention-cache replay modes with only the saved CUDA operation adapted to dense CPU mm. Seven checkpoints with three replay additions each produce42 extra nested native records over the measured flat control, including all ordinary backward accumulation records, and identical gradients. This mechanism is consistent with, but does not prove attribution of,42 full-model callback errors; no allocator/model/timing/MFU qualification.'),indent=2)+'\n')
