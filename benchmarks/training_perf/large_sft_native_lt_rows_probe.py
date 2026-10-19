"""Compare cuBLASLt preference with native MLP GEMMs at identical geometry."""
import argparse
import inspect
import linecache
from pathlib import Path

try:
    from . import large_sft_native_rows_vjp_probe as parent
except ImportError:
    import large_sft_native_rows_vjp_probe as parent


def matmul(torch, incoming, weight):
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
    preferred = torch.backends.cuda.preferred_blas_library
    original = preferred()
    try:
        preferred('cublaslt')
        return incoming@weight
    finally:
        preferred(original)


SEAMS = (
    ('            value = incoming@weight\n',
     '            native = incoming@weight\n'
     '            value = _lt_matmul(torch,incoming,weight)\n'),
    ('            check = metrics.metric(torch, value, reference)\n',
     '            check = metrics.metric(torch, value, reference)\n'
     '            native_check = metrics.metric(torch,native,reference)\n'),
    ('            zero_pass = not bool((torch.zeros_like(incoming)@weight).count_nonzero())\n',
     '            passed = passed and native_check["finite"] and native_check["relative_L2"] <= .005 and native_check["max_representation_excess_over_RMS"] <= .02 and native_check["significant_outlier_count"] == 0\n'
     '            zero_pass = not bool(_lt_matmul(torch,torch.zeros_like(incoming),weight).count_nonzero())\n'),
    ('            del value, reference\n',
     '            same_bits = torch.equal(value.view(torch.int16),native.view(torch.int16))\n'
     '            del value, native, reference\n'),
    ('            timing = parent.timed(torch, lambda: incoming@weight)\n',
     '            timing = parent.timed(torch, lambda: incoming@weight)\n'
     '            lt_timing = parent.timed(torch,lambda:_lt_matmul(torch,incoming,weight))\n'),
    ('            cases.append(dict(capture=path, capture_sha256=capture[\'sha256\'],\n',
     '            cases.append(dict(native_comparison_FP64=native_check,all_BF16_bytes_equal_native=same_bits,\n'
     '                cublaslt_timing=lt_timing,cublaslt_speedup=timing["median_seconds"]/lt_timing["median_seconds"],\n'
     '                capture=path, capture_sha256=capture[\'sha256\'],\n'))


def source():
    original = inspect.getsource(parent.run)
    changed = original
    for before, after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(SEAMS):
        inverse = inverse.replace(after, before, 1)
    assert inverse == original
    return changed


def run(plan, output):
    changed = source()
    filename = __file__+':native_rows'
    linecache.cache[filename] = (len(changed),None,changed.splitlines(True),filename)
    namespace = {**vars(parent),'_lt_matmul':matmul,'__doc__':__doc__}
    exec(compile(changed,filename,'exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(parent.base.read(args.plan),args.output)
