"""Bounded scaled FP16-accumulator screen against the original BF16 operands.

Effective QAT weights are decoded/rounded to BF16 first. Power-of-two scaling
protects represented gradients during FP16 conversion. Native fixed accuracy
limits remain; a failed precision gate forbids training integration.
"""
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
import subprocess
import sys

try:
    from . import large_sft_dense_linear_probe as parent
except ImportError:
    import large_sft_dense_linear_probe as parent

base = parent.base


def scaled_operand(torch,value):
    maximum = value.float().abs().amax().clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.exp2(torch.floor(torch.log2(.5/maximum)))
    return (value.float()*scale).half(),scale


@contextmanager
def accumulator(torch):
    original = torch.backends.cuda.matmul.allow_fp16_accumulation
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = original


def matmul(torch,left,right,right_scale,*,split_k):
    left_half,left_scale = scaled_operand(torch,left)
    shape = left.shape
    matrix = left_half.reshape(-1,shape[-1])
    total = None
    with accumulator(torch):
        for start in range(0,shape[-1],split_k or shape[-1]):
            end = min(start+(split_k or shape[-1]),shape[-1])
            part = (matrix[:,start:end]@right[start:end]).float()
            total = part if total is None else total+part
    return (total/(left_scale*right_scale)).bfloat16().reshape(*shape[:-1],right.shape[-1])


REPLACEMENTS = (
    ('candidate = torch.nn.functional.linear(inputs, weight)',
     'candidate = _candidate(inputs, weight.t())'),
    ('''        x = inputs.detach().requires_grad_()
        value = torch.nn.functional.linear(x,weight)
        derivative, = torch.autograd.grad(value,x,incoming)''',
     '''        derivative = _candidate(incoming,weight)
        native_derivative = incoming @ weight'''),
    ('del reference, gradient_reference, candidate, native_output, value, x, derivative, incoming',
     'del reference, gradient_reference, candidate, native_output, derivative'),
    ('        passed &= gradient_check[\'finite\'] and gradient_check[\'relative_L2\'] <= .005\n',
     '''        checks['native_gradient_FP64'] = metrics.metric(torch,native_derivative[:,selected],gradient_reference)
        passed &= all(m['finite'] and m['relative_L2'] <= .005
            and m['max_representation_excess_over_RMS'] <= .02 and m['significant_outlier_count'] == 0
            for m in (gradient_check,checks['native_gradient_FP64']))
'''),
    ('''            dense_cached=timed(torch,lambda:torch.nn.functional.linear(inputs,weight)),
            dense_decode_each=timed(torch,lambda:torch.nn.functional.linear(inputs,decode.decode_weight(packed,scales))))''',
     '''            fp16_scaled_cached=timed(torch,lambda:_candidate(inputs,weight.t())),
            dense_bf16=timed(torch,lambda:torch.nn.functional.linear(inputs,weight)),
            native_bf16_vjp=timed(torch,lambda:incoming@weight),
            fp16_vjp=timed(torch,lambda:_candidate(incoming,weight)))'''),
    ("timings['dense_cached']['median_seconds']", "timings['fp16_scaled_cached']['median_seconds']"),
    ("            timing=timings,cached_speedup=", "            split_k=plan['fp16_split_k'], timing=timings,cached_speedup="),
    ("        native.clear_native_marlin_gpu_cache()\n", "        _clear_cache()\n        native.clear_native_marlin_gpu_cache()\n"),
    ('        del inputs, packed, scales, weight\n', '        del inputs, packed, scales, weight, incoming, native_derivative\n'),
    ("            scope=__doc__,peak_cuda_bytes=", "            scope=_scope,peak_cuda_bytes="))


def render_run(source):
    original = source
    for before,after in REPLACEMENTS:
        assert source.count(before) == 1,before
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(REPLACEMENTS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return source


def run(plan,output):
    import torch
    assert plan['fp16_split_k'] in (0,4096)
    cache = {}
    def candidate(left,right):
        key = (right.data_ptr(),right._version,tuple(right.shape),tuple(right.stride()))
        if key not in cache:
            assert len(cache) < 2
            cache[key] = scaled_operand(torch,right)
        prepared,scale = cache[key]
        return matmul(torch,left,prepared,scale,split_k=plan['fp16_split_k'])
    namespace = {**vars(parent),'_candidate':candidate,'_clear_cache':cache.clear,'_scope':__doc__}
    exec(compile(render_run(inspect.getsource(parent.run)),__file__+':run','exec'),namespace)
    namespace['run'](plan,output)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = base.read(args.plan)
    if 'members' in plan:
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
        for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest,path
        args.output.mkdir(parents=True,exist_ok=False)
        for member in plan['members']:
            selected = base.read(member)
            assert selected['gpu'] in (2,5) and selected['uuid'] == plan['GPU_UUIDs'][selected['gpu']]
            label = f"gpu{selected['gpu']}-split{selected['fp16_split_k']}"
            subprocess.run([sys.executable,__file__,'--plan',member,'--output',str(args.output/label)],
                env={**os.environ,'CUDA_VISIBLE_DEVICES':selected['uuid']},timeout=140,check=True)
    else:
        run(plan,args.output)
