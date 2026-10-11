"""CPU44 source/interface proof; no tensor arithmetic or CUDA execution."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SITE = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
PREFIX = 'baseline32k-small-sft-window-attention-'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    began = time.monotonic(); checks = []
    def check(value, label):
        assert value, label
        checks.append(label)
    def reject(function, label):
        try:
            function()
        except ValueError:
            checks.append(label)
        else:
            raise AssertionError(label)
    path = HERE / (PREFIX+'operation-v1.py')
    spec = importlib.util.spec_from_file_location('window_operation_CPUproof', path)
    operation = importlib.util.module_from_spec(spec); spec.loader.exec_module(operation)
    reject(lambda: operation.create(None), 'Actual factory default-off before framework use')

    # Only a shape/dispatch facade: this does not emulate CUDA or certify math.
    dtype = object()
    class Tensor:
        def __init__(self, shape, *, dtype=dtype, device='cuda:0', stride=1):
            self.shape = tuple(shape); self.ndim = len(shape); self.dtype = dtype
            self.device = device; self.is_cuda = device.startswith('cuda:'); self.last_stride = stride
        def stride(self, dimension):
            assert dimension == -1
            return self.last_stride
        def transpose(self, a, b):
            shape = list(self.shape); shape[a], shape[b] = shape[b], shape[a]
            return Tensor(shape)
        def __getitem__(self, indices):
            assert indices == (slice(None), slice(None), None, slice(None), slice(None))
            return Tensor(self.shape[:2]+(1,)+self.shape[2:])
        def expand(self, *shape):
            return Tensor(shape)
        def reshape(self, *shape):
            return Tensor(shape)
    calls=[]; saved={}
    def forward(*args, **kwargs):
        calls.append(('forward',args,kwargs)); output=Tensor(args[0].shape)
        return output, 'lse', 'seed', 'offset', args[0].shape[1], args[1].shape[1]
    def backward(*args, **kwargs):
        calls.append(('backward',args,kwargs))
        return 'dq', 'dk', 'dv', 'dbias'
    class Function:
        @classmethod
        def apply(cls, *args):
            context=SimpleNamespace(needs_input_grad=(True,False,True))
            context.save_for_backward=lambda *values:setattr(context,'saved_tensors',values)
            saved.update(cls=cls,context=context)
            return cls.forward(context,*args)
    torch=SimpleNamespace(bfloat16=dtype,ops=SimpleNamespace(aten=SimpleNamespace(
        _efficient_attention_forward=forward,_efficient_attention_backward=backward)),
        autograd=SimpleNamespace(Function=Function,function=SimpleNamespace(once_differentiable=lambda f:f)))
    attention=operation.create(torch,enabled=True)
    query,key,value=Tensor((1,8,8166,256)),Tensor((1,1,8166,256)),Tensor((1,1,8166,256))
    check(attention(query,key,value).shape == (1,8166,8,256), 'Actual BHTD to native BTHD FW/output dispatch')
    check(all(t.shape == (1,8166,8,256) for t in calls[0][1][:3]), 'Actual same HF8x KV expansion shape')
    check(calls[0][1][3:11] == (None,None,None,None,None,0.0,1,True)
        and calls[0][2] == dict(scale=1.0,window_size=512), 'Actual native causal FW window argument')
    check(saved['cls'].backward(saved['context'],Tensor((1,8166,8,256))) == ('dq',None,'dv'),
        'Actual first-order VJP respects input gradient requirements')
    args,kwargs=calls[1][1:]
    check(args[8:10] == (8166,8166) and args[10:] == ('lse',0.0,'seed','offset',1,False)
        and kwargs == dict(scale=1.0,num_splits_key=None,window_size=512,shared_storage_dqdkdv=False),
        'Actual native VJP carries FW LSE/max lengths and SAME window argument')
    for shape in ((1,8,0,256),(1,8,32769,256),(1,8,8166,512),(2,8,8166,256),(1,4,8166,256)):
        reject(lambda shape=shape:attention(Tensor(shape),key,value),'Reject Q geometry '+str(shape))
    for kwargs in (dict(dtype=object()),dict(device='cpu'),dict(stride=2)):
        reject(lambda kwargs=kwargs:attention(Tensor(query.shape,**kwargs),key,value),'Reject Q representation '+str(list(kwargs)))
    reject(lambda:attention(query,Tensor((1,1,8165,256)),value),'Reject cache/cross-length K/V')
    reject(lambda:attention(query,Tensor((1,8,8166,256)),Tensor((1,8,8166,256))),'Reject already-expanded KV')
    for q in range(1025):
        for k in (max(0,q-513),max(0,q-512),max(0,q-511),q,min(1024,q+1)):
            assert operation.allowed(q,k) == (0 <= q-k < 512)
    check(True,'512-window mask boundaries checked for all1025 query positions')

    sources = [path,Path(__file__).resolve(),SITE/'transformers/integrations/sdpa_attention.py',
        SITE/'transformers/masking_utils.py',SITE/'transformers/models/gemma4/modeling_gemma4.py',
        SITE/'torchgen/packaged/autograd/derivatives.yaml',
        SITE/'torch/include/ATen/ops/_efficient_attention_forward_ops.h',
        SITE/'torch/include/ATen/ops/_efficient_attention_backward_ops.h',
        SITE/'torch/include/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h',
        SITE/'torch/include/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h',
        SITE/'torch/nn/attention/flex_attention.py',SITE/'torch/_inductor/kernel/flex/flex_attention.py',
        ROOT/'models/gemma-4-E2B-it/config.json',HERE/'baseline32k-native-sft-loop-v1.py',
        HERE/'baseline32k-small-sft-profile-readout-v1.json',ROOT/'benchmarks/training_perf/attention_capture.py']
    native_forward=sources[8].read_text();native_backward=sources[9].read_text()
    derivatives=sources[5].read_text().split('- name: _efficient_attention_forward(',1)[1].split('\n- name:',1)[0]
    check('window_size=None' in derivatives and 'window_size' not in derivatives.split('query, key, value, bias:',1)[1],
        'Actual generated low-level autograd omits the FW window in backward')
    check('if (p.window_size > 0)' in native_forward and 'iter_key_start + kKeysPerBlock <' in native_forward
        and 'p.window_size == 0 ? p.num_queries + p.num_keys : p.window_size' in native_backward,
        'Installed native FW/BW window tile pruning, no inspection of dense mask values')
    tree=ast.parse(path.read_text())
    check(not any(isinstance(node,(ast.Import,ast.ImportFrom)) for node in ast.walk(tree)), 'Operation has no framework or CUDA import')
    check(not any(name in sys.modules for name in ('torch','transformers','triton','numpy')),'CPU proof framework imports zero')
    proof=dict(schema='baseline32k_small_window_attention_CPUproof_v1',passed=True,checks=checks,
        interface_facade_only=True,tensor_arithmetic_executed=False,GPU_calls=0,framework_imports=0,
        numerical_or_runtime_qualification=False,CPU=44,seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256={str(p):sha(p) for p in sources})
    (HERE/(PREFIX+'CPUproof-v1.json')).write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True,checks=len(checks),seconds=proof['seconds'],proof_sha256=sha(HERE/(PREFIX+'CPUproof-v1.json')))))


if __name__ == '__main__':
    main()
