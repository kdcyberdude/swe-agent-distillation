"""Bounded stdlib semantic/source checks; no CUDA/framework qualification."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-astra-native-cycle-resume-20261011-'


def load(suffix):
    path = HERE / (PREFIX + suffix)
    spec = importlib.util.spec_from_file_location(suffix, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rejected(call):
    try:
        call()
    except (ValueError, KeyError):
        return
    raise AssertionError('negative accepted')


def main():
    vjp = load('resident-vjp-v1.py')
    boundary = load('tp2-boundary-v1.py')
    device = SimpleNamespace(type='cuda')

    class Matrix:
        def __init__(self, rows):
            self.rows = rows
            self.shape = (len(rows), len(rows[0]))
            self.ndim, self.device, self.dtype, self.requires_grad = 2, device, 'BF16', False
        def is_contiguous(self): return True
        def numel(self): return self.shape[0] * self.shape[1]
        def element_size(self): return 2
        def reshape(self, *shape):
            assert len(shape) == 2 and shape[1] == self.shape[1] and shape[0] in (-1, self.shape[0])
            return self
        def matmul(self, other):
            assert self.shape[1] == other.shape[0]
            return Matrix([[sum(a*b for a,b in zip(row,col)) for col in zip(*other.rows)] for row in self.rows])

    torch = SimpleNamespace(Tensor=Matrix, bfloat16='BF16',
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=False))))
    weight = Matrix([[1., 2., -1.], [3., -2., .5]])
    gradient = Matrix([[2., -1.], [0.25, 4.]])
    actual = vjp.input_vjp(torch, gradient, weight, max_rows=2, max_dense_bytes=12)
    assert actual.rows == [[-1., 6., -2.5], [12.25, -7.5, 1.75]]
    # Independent scalar finite difference of sum(G * (X W.T)).
    x = [[.3, -.7, 2.], [1., .25, -1.]]
    def loss(value):
        return sum(gradient.rows[m][n] * sum(value[m][k] * weight.rows[n][k] for k in range(3))
                   for m in range(2) for n in range(2))
    for m in range(2):
        for k in range(3):
            plus, minus = copy.deepcopy(x), copy.deepcopy(x)
            plus[m][k] += 1e-5; minus[m][k] -= 1e-5
            assert abs((loss(plus)-loss(minus))/2e-5 - actual.rows[m][k]) < 1e-8
    rejected(lambda: vjp.input_vjp(torch, gradient, weight, max_rows=1, max_dense_bytes=12))
    rejected(lambda: vjp.input_vjp(torch, gradient, weight, max_rows=2, max_dense_bytes=11))
    weight.requires_grad = True
    rejected(lambda: vjp.input_vjp(torch, gradient, weight, max_rows=2, max_dense_bytes=12))
    weight.requires_grad = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    rejected(lambda: vjp.input_vjp(torch, gradient, weight, max_rows=2, max_dense_bytes=12))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    gradient.device = SimpleNamespace(type='cpu')
    rejected(lambda: vjp.input_vjp(torch, gradient, weight, max_rows=2, max_dense_bytes=12))
    gradient.device = device
    weight._version = 0
    class Function:
        @classmethod
        def apply(cls, *args):
            raise AssertionError('Fake backend never claims real autograd dispatch')
    torch.autograd = SimpleNamespace(Function=Function)
    stream = SimpleNamespace(cuda_stream=123)
    torch.cuda = SimpleNamespace(current_stream=lambda ignored: stream)
    native_output = Matrix([[1., 2.], [3., 4.]])
    calls = []
    def native_forward(inputs):
        calls.append(inputs)
        return native_output
    operation = vjp.build(torch, native_forward, max_rows=2, max_dense_bytes=12).__self__
    context = SimpleNamespace(needs_input_grad=[True, False])
    inputs = Matrix(x)
    assert operation.forward(context, inputs, weight) is native_output and calls == [inputs]
    assert context.weight is weight
    assert operation.backward(context, gradient)[0].rows == actual.rows
    assert operation.backward(context, gradient)[1] is None
    weight._version += 1
    rejected(lambda: operation.backward(context, gradient))
    weight._version -= 1
    stream.cuda_stream += 1
    rejected(lambda: operation.backward(context, gradient))
    stream.cuda_stream -= 1

    path = HERE / (PREFIX + 'resident-vjp-v1.py')
    tree = ast.parse(path.read_text())
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree))
    forbidden = {'cpu', 'numpy', 'detach', 'to', 'save_for_backward'}
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr in forbidden for node in ast.walk(tree))
    native_calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == 'native_forward']
    assert len(native_calls) == 1 and ast.unparse(native_calls[0]) == 'native_forward(inputs)'

    raw = boundary.SOURCE.read_bytes()
    argv = boundary.actor_argv(raw, 'RESUMHEADTP2TEST', 12345, {'policy_version': 'base'})
    assert argv[argv.index('--tensor-parallel-size')+1] == '2'
    assert argv[argv.index('--max-num-seqs')+1] == '6'
    rejected(lambda: boundary.actor_argv(raw+b'\n', 'RESUMHEADTP2TEST', 12345, {'policy_version': 'base'}))
    owner = dict(unit='test.service', main_pid=100, main_start_ticks=1, invocation_id='epoch', control_group='/owned')
    uuids = ['GPU-a', 'GPU-b']
    workers = [dict(pid=101+r,start_ticks=2+r,boot_id='boot',control_group='/owned',
                    invocation_id='epoch',gpu_uuid=uuids[r],tp_rank=r,pp_rank=0) for r in range(2)]
    lookup = {w['pid']: w for w in workers}
    assert len(boundary.worker_join(owner, workers, uuids, lambda: owner, lookup.__getitem__)) == 2
    stale = copy.deepcopy(lookup); stale[102]['start_ticks'] += 1
    rejected(lambda: boundary.worker_join(owner, workers, uuids, lambda: owner, stale.__getitem__))
    rejected(lambda: boundary.worker_join(owner, workers, uuids[::-1], lambda: owner, lookup.__getitem__))
    print(json.dumps({'passed': True, 'scope': 'stdlib formula finite-difference, guard negatives, source inverse and identity fakes',
        'GPU_calls': 0, 'framework_imports': 0, 'numerical_GPU_qualified': False, 'native_W4_inverse_qualified': False,
        'source_sha256': {name: hashlib.sha256((HERE / (PREFIX+name)).read_bytes()).hexdigest()
                          for name in ('resident-vjp-v1.py', 'tp2-boundary-v1.py')}}))


if __name__ == '__main__': main()
