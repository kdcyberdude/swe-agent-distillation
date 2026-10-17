"""Three full gradient GEMMs with regular or read-only aliased zero inputs.

Traffic-only operation screen, using inactive prefixes from an actual sparse
global-attention capture. It does not replace or qualify an attention VJP.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from small_sft_alias_zero import ZeroAliases, call


def gemm_arguments(*, product, rows, end, heads, left, zero, output):
    """Column-major descriptors for row-major dQ=DS@K, dK=DS.T@Q, dV=P.T@G."""
    accumulate = product != 'dQ'
    return dict(transa=0, transb=int(accumulate), m=512,
                n=end if accumulate else rows, k=rows if accumulate else end,
                a=left.data_ptr(), lda=left.stride(1), stride_a=left.stride(0),
                b=zero, ldb=end, stride_b=rows*end,
                c=output.data_ptr(), ldc=512, stride_c=output.stride(0),
                ctype=0 if accumulate else 14, beta=float(accumulate), heads=heads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU required')
    metadata = json.loads((args.capture/'metadata.json').read_text())
    path = args.capture/'operands.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == metadata['sha256'] and metadata['layer'] == 34
    import torch
    from safetensors.torch import load_file
    from small_sft_score_attention import _cublas
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    operands = load_file(str(path))
    q = operands['query'].transpose(1, 2).contiguous().to('cuda').squeeze(0).transpose(0, 1)
    k = operands['key'].to('cuda').squeeze(0).expand(8, -1, -1)
    g = operands['incoming'].to('cuda').squeeze(0).transpose(0, 1)
    assert all(bool(torch.isfinite(t).all()) for t in (q, k, g))
    heads = 4 if torch.cuda.get_device_capability()[0] == 8 else 1
    library = _cublas(torch)
    integer, pointer = C.c_int, C.c_void_p
    library.cublasGemmBatchedEx.argtypes = [
        pointer, integer, integer, integer, integer, integer,
        pointer, pointer, integer, integer, pointer, integer, integer,
        pointer, pointer, integer, integer, integer, integer, integer]
    library.cublasGemmBatchedEx.restype = integer
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(scope='Traffic-only all-zero-prefix three-full-GEMM screen. Same BF16 inputs/F32 compute and original full dimensions/alpha1. Output contributions checked over every coordinate; no attention integration, FP32 attention qualification, useful-MFU or training claim.',
                  GPU_UUID=visible[0], capability=list(torch.cuda.get_device_capability()),
                  capture_sha256=digest, heads=heads, cases=[])
    started = time.monotonic()
    for end in (8192, 16384, 30720):
        rows, start = 2048, end-2048
        assert not bool(g[:, start:end].count_nonzero())
        zeros = [torch.zeros((heads, rows, end), device='cuda', dtype=torch.bfloat16) for _ in range(2)]
        outputs = dict(dQ=torch.empty((heads, rows, 512), device='cuda', dtype=torch.bfloat16),
                       dK=torch.randn((heads, end, 512), device='cuda'),
                       dV=torch.randn((heads, end, 512), device='cuda'))
        initial = {name: t.clone() for name, t in outputs.items() if name != 'dQ'}
        with ZeroAliases(zeros[0].numel()*2) as alias:
            # Copy every logical alias byte before comparing it with regular storage.
            copy = alias.library.cuMemcpyDtoD_v2
            copy.argtypes, copy.restype = [C.c_uint64, C.c_uint64, C.c_size_t], C.c_int
            call(alias.library, 'cuMemcpyDtoD_v2', zeros[0].data_ptr(), alias.address.value, alias.logical_bytes)
            torch.cuda.synchronize()
            assert not bool(zeros[0].view(torch.uint8).count_nonzero())
            plans = {}
            for kind in ('regular_strided', 'regular_array', 'alias_strided', 'alias_array'):
                plans[kind] = []
                for product, left, zero in [('dQ', k[:heads, :end], zeros[0]),
                                             ('dK', q[:heads, start:end], zeros[0]),
                                             ('dV', g[:heads, start:end], zeros[1])]:
                    b = alias.address.value if kind.startswith('alias') else zero.data_ptr()
                    descriptor = gemm_arguments(product=product, rows=rows, end=end, heads=heads,
                                                left=left, zero=b, output=outputs[product])
                    arrays = [torch.tensor([descriptor[key]+i*descriptor[stride]*size for i in range(heads)],
                                           dtype=torch.int64, device='cuda')
                              for key, stride, size in [('a','stride_a',2), ('b','stride_b',2),
                                                       ('c','stride_c',2 if product=='dQ' else 4)]]
                    plans[kind].append((product, descriptor, arrays))

            def execute(kind, only=None):
                for product, d, arrays in plans[kind]:
                    if only is not None and product != only:
                        continue
                    alpha, beta = C.c_float(1.), C.c_float(d['beta'])
                    common = [torch.cuda.current_blas_handle(), d['transa'], d['transb'], d['m'], d['n'], d['k'], C.byref(alpha)]
                    if kind.endswith('array'):
                        status = library.cublasGemmBatchedEx(*common,
                            arrays[0].data_ptr(), 14, d['lda'], arrays[1].data_ptr(), 14, d['ldb'],
                            C.byref(beta), arrays[2].data_ptr(), d['ctype'], d['ldc'], heads, 68, 99)
                    else:
                        status = library.cublasGemmStridedBatchedEx(*common,
                            d['a'], 14, d['lda'], d['stride_a'], d['b'], 14, d['ldb'], d['stride_b'],
                            C.byref(beta), d['c'], d['ctype'], d['ldc'], d['stride_c'], heads, 68, 99)
                    if status:
                        raise RuntimeError(f'{product}/{kind} cuBLAS failed: {status}')

            timings = {}
            for label in ('control_before', 'regular_array', 'alias_strided', 'alias_array', 'control_after'):
                kind = 'regular_strided' if label.startswith('control') else label
                execute(kind)
                torch.cuda.synchronize()
                assert not bool(outputs['dQ'].count_nonzero())
                for name, before in initial.items():
                    assert torch.equal(outputs[name].view(torch.uint8), before.view(torch.uint8))
                samples = []
                for _ in range(9):
                    begin, finish = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    begin.record()
                    execute(kind)
                    finish.record(); finish.synchronize()
                    samples.append(begin.elapsed_time(finish)/1000)
                timings[label] = dict(seconds=samples, median_seconds=statistics.median(samples), all_output_coordinates_exact=True)
            report['cases'].append(dict(end=end, rows=rows, input_query_start=start,
                logical_zero_bytes_each=zeros[0].numel()*2, alias_physical_bytes=alias.page_bytes,
                alias_virtual_bytes=alias.virtual_bytes, map_count=alias.mapped, timings=timings))
        assert alias.closed
        del zeros, outputs, initial, plans
        report.update(seconds=time.monotonic()-started, allocator=torch.cuda.memory_stats())
        (args.output/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(end=end, medians={k:v['median_seconds'] for k,v in timings.items()})), flush=True)
    assert report['allocator']['num_alloc_retries'] == report['allocator']['num_ooms'] == 0
    assert torch.cuda.max_memory_allocated() <= 12*2**30


if __name__ == '__main__':
    main()
