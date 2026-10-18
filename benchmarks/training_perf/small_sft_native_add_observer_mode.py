"""Reproduce native callback nesting under the existing warmup FLOP observer."""
import argparse
import ctypes
import json
from pathlib import Path
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    from contextlib import nullcontext
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from gpu_setup.flops import MatrixArithmetic
    from small_sft_native_add_observer import graph
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    native = ctypes.CDLL(str(args.library))
    native.native_add_observer_enable.argtypes = [ctypes.c_uint64]
    native.native_add_observer_enable.restype = ctypes.c_int
    native.native_add_observer_disable.restype = ctypes.c_int
    native.native_add_observer_stat.argtypes = [ctypes.c_int]
    native.native_add_observer_stat.restype = ctypes.c_uint64
    rows = []
    for observed in (False,True):
        for retain in (False,True):
            mode = MatrixArithmetic(device_type='cpu') if observed else nullcontext()
            if observed:mode.phase = 'backward'
            assert native.native_add_observer_enable(65536)==0
            try:
                with mode:
                    reused = graph(torch,retain=retain)
            finally:
                assert native.native_add_observer_disable()==0
            counters = [native.native_add_observer_stat(i) for i in range(8)]
            assert counters[3]==counters[4] and counters[5]==counters[7]==0
            rows.append(dict(MatrixArithmetic_active=observed,retained=retain,reused=reused,counters=counters))
            (args.output/'partial.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
            print(json.dumps(rows[-1]),flush=True)
    assert all(v['counters'][6]==1 for v in rows if not v['MatrixArithmetic_active'])
    assert all(v['counters'][6]>1 for v in rows if v['MatrixArithmetic_active'])
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,
        scope='CPU native observer nesting reproduction only. Current warmup MatrixArithmetic mode nests native add records; no CUDA allocator/model retry or numerical/performance promotion.'),indent=2)+'\n')
