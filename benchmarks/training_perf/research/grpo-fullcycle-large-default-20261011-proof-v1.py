"""CPU/std-lib preparation proof; no model, framework, GPU or authority access."""
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo-fullcycle-large-default-20261011-'
ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'


def load(suffix):
    path = HERE / (PREFIX + suffix)
    spec = importlib.util.spec_from_file_location('grpo_resident_' + suffix, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid preparation was accepted')


def main():
    began = time.monotonic()
    operation = load('projection-v1.py')
    learner = load('learner-v1.py')
    paths = [HERE / (PREFIX + suffix) for suffix in ('projection-v1.py', 'learner-v1.py', 'proof-v1.py')]
    paths += [ADAPTERS / name for name in ('resum_grpo_training_v1.py',
        'resum_grpo_training_native_value_v1.py', 'qat_bf16_recomputed_policy_v1.py',
        'qat_bf16_softcap_logprobs_v1.py')]
    paths.append(HERE / 'grpo31-astra-native-cycle-resume-20261011-original-weight-operation-prep-v1.py')
    source_bytes = sum(path.stat().st_size for path in paths)
    assert source_bytes < 32 * 2**20
    for path in paths:
        ast.parse(path.read_text())
    seams = learner.verify_original_seams(paths[3].read_text(), paths[4].read_text())

    # Exact AST identity of the proven Q inverse's loop after replacing only
    # its fixed dimensions with the generalized dimensions.
    original = next(n for n in ast.parse(paths[-1].read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'represented_q_weight')
    general = next(n for n in ast.parse(paths[0].read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == 'represented_weight')
    original_loop = next(n for n in original.body if isinstance(n, ast.For))
    general_loop = next(n for n in general.body if isinstance(n, ast.For))
    class Dimensions(ast.NodeTransformer):
        def visit_Constant(self, node):
            return {8192: ast.Name(id='n', ctx=ast.Load()),
                    5376: ast.Name(id='k', ctx=ast.Load()),
                    168: ast.BinOp(left=ast.Name(id='k', ctx=ast.Load()),
                                   op=ast.FloorDiv(), right=ast.Constant(value=32))}.get(node.value, node)
    assert ast.dump(Dimensions().visit(copy.deepcopy(original_loop)), include_attributes=False) == \
        ast.dump(general_loop, include_attributes=False)

    device = SimpleNamespace(type='cuda')
    class Matrix:
        def __init__(self, rows=None, *, shape=None, dtype='BF16'):
            self.rows = rows
            self.shape = tuple(shape or (len(rows), len(rows[0])))
            self.ndim, self.device, self.dtype = len(self.shape), device, dtype
            self.requires_grad, self._version = False, 0
        def is_contiguous(self): return True
        def numel(self): return self.shape[0] * self.shape[1]
        def reshape(self, *shape):
            assert len(shape) == 2 and shape[1] == self.shape[1]
            assert shape[0] in (-1, self.shape[0])
            return self
        def matmul(self, other):
            return Matrix([[sum(x*y for x, y in zip(row, column))
                            for column in zip(*other.rows)] for row in self.rows])
        def to(self, dtype): return self
        def __mul__(self, value): return Matrix([[x*value for x in row] for row in self.rows])
        def __add__(self, other):
            return Matrix([[x+y for x, y in zip(left, right)] for left, right in zip(self.rows, other.rows)])

    class Function:
        @classmethod
        def apply(cls, *args): raise AssertionError('No fake native autograd claim')
    stream = SimpleNamespace(cuda_stream=123)
    torch = SimpleNamespace(Tensor=Matrix, int32='I32', bfloat16='BF16',
        autograd=SimpleNamespace(Function=Function),
        cuda=SimpleNamespace(current_stream=lambda _: stream),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(
            allow_bf16_reduced_precision_reduction=False))))
    packed, scales = Matrix(shape=(128, 4), dtype='I32'), Matrix(shape=(128, 1))
    weight = Matrix([[(n % 7 - 3) * .125 + k * .003 for k in range(32)] for n in range(128)])
    x = Matrix([[.1 + k*.02 for k in range(32)], [-.2 + k*.03 for k in range(32)]])
    incoming = Matrix([[(n % 5 - 2) * .25 for n in range(128)],
                       [(n % 3 - 1) * .1 for n in range(128)]])
    native_output, calls = Matrix(shape=(2, 128)), []
    def native_forward(inputs):
        calls.append(inputs)
        return native_output
    reject(lambda: operation.build(torch, native_forward, packed, scales, (128, 32)))
    function = operation.build(torch, native_forward, packed, scales, (128, 32),
                               max_rows=32768, max_dense_bytes=8192, enabled=True).__self__
    context = SimpleNamespace(needs_input_grad=[True])
    assert function.forward(context, x) is native_output and calls == [x]
    decode_calls = []
    def decoded(t, p, s, shape, **kwargs):
        assert t is torch and p is packed and s is scales and shape == (128, 32)
        decode_calls.append(shape)
        return weight
    operation.represented_weight = decoded
    actual = function.backward(context, incoming)
    assert len(decode_calls) == 1 and actual.rows == incoming.matmul(weight).rows
    def loss(value):
        return sum(incoming.rows[m][n] * sum(value[m][k] * weight.rows[n][k] for k in range(32))
                   for m in range(2) for n in range(128))
    for m in range(2):
        for k in range(32):
            plus, minus = copy.deepcopy(x.rows), copy.deepcopy(x.rows)
            plus[m][k] += 1e-5; minus[m][k] -= 1e-5
            assert abs((loss(plus)-loss(minus))/2e-5 - actual.rows[m][k]) < 1e-7
    packed._version += 1
    reject(lambda: function.backward(context, incoming))
    packed._version -= 1
    stream.cuda_stream += 1
    reject(lambda: function.backward(context, incoming))
    stream.cuda_stream -= 1
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    reject(lambda: function.backward(context, incoming))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    reject(lambda: function.forward(context, Matrix(shape=(32769, 32))))
    reject(lambda: operation.build(torch, native_forward, packed, scales, (128, 32),
                                   max_rows=32769, enabled=True))
    reject(lambda: operation.build(torch, native_forward, packed, scales, (128, 32),
                                   max_dense_bytes=8191, enabled=True))

    # Execute the original BF16 LoRA formula, extracted without importing its
    # Torch-dependent factory. Scalar finite differences are an independent
    # semantic check; this fake matrix does not represent BF16 rounding.
    source = paths[5].read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                and n.name == 'bf16_lora_forward')
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(paths[5]), 'exec'), scope)
    original_lora = scope['bf16_lora_forward']
    def transpose(value): return Matrix([list(row) for row in zip(*value.rows)])
    a, b = Matrix([[.2, -.3, .4], [.1, .5, -.2]]), Matrix([[.3, -.2], [.4, .1]])
    lora_x, w, g = Matrix([[.2, -.5, .8]]), Matrix([[1., 2., -1.], [-.5, 1., .25]]), Matrix([[.6, -.4]])
    class Linear:
        def __init__(self, weight): self.weight = weight
        def __call__(self, value): return value.matmul(transpose(self.weight))
    module = SimpleNamespace(base_layer=Linear(w), lora_A=Linear(a), lora_B=Linear(b), scaling=2.)
    z = lora_x.matmul(transpose(a))
    gz = (g * 2).matmul(b)
    gradients = [g.matmul(w) + gz.matmul(a), transpose(gz).matmul(lora_x), transpose(g * 2).matmul(z)]
    def lora_loss():
        value = original_lora(module, lora_x)
        return sum(x*y for x, y in zip(g.rows[0], value.rows[0]))
    for tensor, expected in zip((lora_x, a, b), gradients):
        for i, row in enumerate(tensor.rows):
            for j in range(len(row)):
                original_value = row[j]
                row[j] = original_value + 1e-5; plus = lora_loss()
                row[j] = original_value - 1e-5; minus = lora_loss()
                row[j] = original_value
                assert abs((plus-minus)/2e-5 - expected.rows[i][j]) < 1e-9

    # Namespace seam execution with fakes proves original loss bytecode reuse,
    # private selected-score binding and the residency scope around backward.
    resum = ModuleType('original_resum_fake')
    exec('def selected_logprobs(*args, **kwargs): return "old"\n'
         'def segment_loss(*args, **kwargs): return selected_logprobs()\n'
         'def _train_collective_finite_loss(loss, device): return None\n', resum.__dict__)
    fake = ModuleType('resum_grpo_training_v1')
    fake.CONTRACT = dict(rank=32, alpha=64, clip_epsilon=.2, kl_coefficient=0., zero_variance_optimizer_steps=0)
    fake._BASE_CONTRACT = dict(fake.CONTRACT)
    fake.old = SimpleNamespace(resum=resum, assert_frozen_base=lambda policy: None)
    fake.dist = SimpleNamespace(get_world_size=lambda: 6)
    events = []
    class Loss:
        def detach(self): return self
        def item(self): return 1.25
        def __mul__(self, factor):
            assert factor == 6
            return self
        def backward(self): events.append('backward')
    fake.loss = Loss()
    exec('def paper_segment_loss(*args): return loss\n'
         'def audit_rollout_parity(*args): return "audit"\n'
         'def _parent_admission(*args):\n'
         '    registry = "resum_grpo_training_admissions_v1"\n'
         '    review = "resum_grpo_training_v1_source_review"\n'
         '    return registry, review\n', fake.__dict__)
    head = ModuleType('qat_bf16_softcap_logprobs_v1')
    head.selected_logprobs = lambda: 'native-head'
    factory = SimpleNamespace(make_policy=lambda: None, init_policy=lambda: None)
    @contextmanager
    def resident_scope(policy):
        events.append('enter')
        yield
        events.append('retire')
    guard = lambda policy: events.append('guard')
    kwargs = dict(original=fake, head_arithmetic=head, resident_factory=factory,
                  resident_execution=resident_scope, native_policy_guard=guard,
                  frozen_fingerprints=lambda p: {},
                  gradient_mean_allreduce=lambda p: events.append('mean-allreduce'), enabled=True)
    reject(lambda: learner.bind(**dict(kwargs, enabled=False)))
    bound = learner.bind(**kwargs)
    assert bound.paper_segment_loss.__code__ is fake.paper_segment_loss.__code__
    assert bound.old.resum.segment_loss() == 'native-head' and resum.segment_loss() == 'old'
    assert bound._parent_admission() == (learner.KIND + '_admissions', learner.KIND + '_source_review')
    segment = SimpleNamespace(input_ids=list(range(32768)))
    assert bound.backward_segment(object(), object(), segment, 1., device) == 1.25
    assert events == ['guard', 'enter', 'backward', 'retire']
    bound.old.assert_frozen_base(object()); bound.old.assert_frozen_base(object())
    assert events == ['guard', 'enter', 'backward', 'retire', 'mean-allreduce']
    reject(lambda: bound.backward_segment(object(), object(), SimpleNamespace(input_ids=list(range(32769))), 1., device))
    assert fake.old.resum is resum and bound.CONTRACT['kl_coefficient'] == 0.
    for path in paths[:2]:
        imports = [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, (ast.Import, ast.ImportFrom))]
        assert all((n.module if isinstance(n, ast.ImportFrom) else n.names[0].name).split('.')[0]
                   not in ('torch', 'vllm', 'transformers', 'numpy', 'requests') for n in imports)
    report = dict(schema='grpo_fullcycle_large_native_resident_CPU_preparation_v1', passed=True,
        unique_source_bytes=source_bytes, framework_imports=0, GPU_calls=0, checkpoint_payload_reads=0,
        exact_generalized_inverse_loop=True, native_output_direct_identity=True,
        scalar_dX_finite_difference_coordinates=64, scalar_original_LoRA_finite_difference_coordinates=13,
        namespace_score_and_backward_scope_seams=True, **seams,
        numerical_GPU_qualified=False, full60_owner_bound=False,
        genuine_full_policy_Adam_steps=0, complete_cycles=0, performance_promoted=False,
        CPU_affinity=sorted(os.sched_getaffinity(0)),
        CPU_AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
        CPU_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        CPU_wall_seconds=time.monotonic() - began,
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    assert report['CPU_affinity'] == [45] and report['CPU_AS_limit_bytes'] <= 2**30
    assert report['CPU_peak_RSS_bytes'] < 2**30 and report['CPU_wall_seconds'] < 180
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__': main()
