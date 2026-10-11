"""Strict stdlib fake-autograd/lifecycle tests; no CUDA or numerical claim."""
import ast
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def reject(call):
    try: call()
    except (ValueError, AssertionError, RuntimeError): return
    raise AssertionError('Invalid lifecycle accepted')


class Tensor:
    def __init__(self, shape, value=0., requires_grad=False):
        self.shape, self.value = tuple(shape), value
        self.ndim, self.device, self.dtype = len(shape), SimpleNamespace(type='cuda'), 'BF16'
        self.requires_grad, self.is_meta, self._version, self.grad = requires_grad, False, 0, None
    def numel(self): return math.prod(self.shape)
    def detach(self): return Tensor(self.shape, self.value)
    def requires_grad_(self, value): self.requires_grad = value; return self
    def clone(self): return Tensor(self.shape, self.value, self.requires_grad)


class Policy:
    def __init__(self):
        self.rows = []
        for layer in range(60):
            global_layer = layer % 6 == 5
            for stem, n in [('q_proj', 16384 if global_layer else 8192)] + ([] if global_layer else [('v_proj', 4096)]):
                for suffix, shape in [('lora_A.weight', (32, 5376)), ('lora_B.weight', (n, 32))]:
                    self.rows.append((f'text_model.layers.{layer}.self_attn.{stem}.{suffix}', Tensor(shape, requires_grad=True)))
    def named_parameters(self): return iter(self.rows)


def original_init(policy, base):
    from torch.distributed.fsdp import fully_shard
    fully_shard(policy, mesh=base, ignored_params=set())
    return policy, base


def main():
    began = time.monotonic()
    full = load(HERE / (PREFIX + 'fullmodel-v1.py'), 'grpo_fullmodel')
    cursor = load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py', 'grpo_cursor')
    old_proof = load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-proof-v1.py', 'grpo_mock_backend')
    sentinels = load(HERE / (PREFIX + 'sentinels-v1.py'), 'grpo_sentinels')
    gate = lambda event, error: (_ for _ in ()).throw(error) if error else None

    def fixture(rank=0, fault=None, starts=full.STARTS, input_grad=True, backward=True):
        policy = Policy(); backend = old_proof.Backend(rank)
        weights = cursor.GroupWeights(backend, gate, groups=starts, enabled=True)
        mode = dict(grad=True); tape = []; grad_calls = []
        @contextmanager
        def grad_mode(value):
            previous = mode['grad']; mode['grad'] = value
            try: yield
            finally: mode['grad'] = previous
        class Function:
            @classmethod
            def apply(cls, hidden, start, run, *parameters):
                ctx = SimpleNamespace(needs_input_grad=(hidden.requires_grad, False, False,
                                      *(p.requires_grad for p in parameters)))
                ctx.save_for_backward = lambda *values: setattr(ctx, 'saved_tensors', values)
                with grad_mode(False): output = cls.forward(ctx, hidden, start, run, *parameters)
                output.requires_grad = any(ctx.needs_input_grad)
                tape.append((cls, ctx)); return output
        def grad(output, targets, *, grad_outputs, retain_graph, create_graph, allow_unused):
            assert retain_graph is False and create_graph is False and allow_unused is True
            start = output.start
            parameters = tuple(p for n, p in policy.rows if start <= int(n.split('.')[2]) < start+4)
            assert targets[-len(parameters):] == parameters
            before = len(backend.collectives)
            for layer in range(start+3, start-1, -1):
                weights.enter_layer(layer)
                with weights.vjp(layer): pass
            assert len(backend.collectives) == before
            grad_calls.append((start, targets))
            result = tuple(Tensor(t.shape, grad_outputs.value * (1+start/100 if t not in parameters else 10+parameters.index(t)))
                           if t not in parameters or parameters.index(t) != 1 else None for t in targets)
            return result[:-1] if fault == 'missing_gradient_slot' else result
        torch = SimpleNamespace(bfloat16='BF16', autograd=SimpleNamespace(Function=Function, grad=grad),
                                is_grad_enabled=lambda: mode['grad'], enable_grad=lambda: grad_mode(True))
        checkpoint = full.checkpoint_function(torch, weights, policy, starts=starts, enabled=True)
        def run_group(hidden, start):
            for layer in range(start, start+4): weights.enter_layer(layer)
            result = Tensor(hidden.shape, hidden.value * (1+start/100))
            result.start = start
            return result
        hidden = Tensor((1, 32768, 5376), 1., input_grad)
        with grad_mode(backward):
            for start in starts:
                hidden = checkpoint(run_group, hidden, start, use_reentrant=False, early_stop=False)
        assert weights.cursor.index == len(starts) and len(backend.collectives) == 4*len(starts)
        return SimpleNamespace(policy=policy, weights=weights, backend=backend, torch=torch,
            mode=mode, tape=tape, checkpoint=checkpoint, grad_mode=grad_mode, grad_calls=grad_calls)

    complete = []
    for rank in range(6):
        f = fixture(rank); incoming = Tensor((1, 32768, 5376), 1.)
        returned = 0
        for cls, ctx in reversed(f.tape):
            previous_retired = len(f.backend.retired)
            with f.grad_mode(False): gradients = cls.backward(ctx, incoming)
            assert len(gradients) == 3 + len(ctx.parameters) and gradients[1:3] == (None, None)
            assert len(f.backend.retired) == previous_retired + 4
            assert not f.weights.rows and f.weights.cursor.window is None
            for index, (parameter, gradient) in enumerate(zip(ctx.parameters, gradients[3:])):
                assert (gradient is None) == (index == 1)
                if gradient is not None:
                    assert gradient.value == incoming.value * (10+index)
                    parameter.grad = gradient
            incoming = gradients[0]; returned += len(ctx.parameters)
        result = f.checkpoint.complete(backward=True)
        assert returned == 220 and len(f.grad_calls) == 15 and len(f.backend.collectives) == 120
        assert f.weights.cursor.index == 30 and len(f.backend.retired) == 120
        complete.append(dict(rank=rank, returned_parameter_slots=returned,
                             raw_gathers=120, retired_layers=120, all60=True))

    f = fixture(starts=(56,)); cls, ctx = f.tape[0]
    with f.grad_mode(False): gradients = cls.backward(ctx, Tensor((1, 32768, 5376), 1.))
    assert len(gradients[3:]) == 14 and len(f.backend.collectives) == 8
    assert f.checkpoint.complete(backward=True)['full60'] is False
    f = fixture(input_grad=False); incoming = Tensor((1, 32768, 5376), 1.)
    for cls, ctx in reversed(f.tape):
        with f.grad_mode(False): gradients = cls.backward(ctx, incoming)
        incoming = gradients[0]
    assert incoming is None and f.checkpoint.complete(backward=True)['full60'] is True
    f = fixture(backward=False)
    assert not f.tape and f.checkpoint.complete(backward=False)['windows'] == 15

    failures = []
    for fault in ('missing_gradient_slot', 'parameter_identity', 'parameter_version', 'create_graph'):
        f = fixture(fault=fault); cls, ctx = f.tape[-1]
        if fault == 'parameter_identity':
            name, p = f.policy.rows[-1]; f.policy.rows[-1] = (name, p.clone())
        if fault == 'parameter_version': ctx.parameters[-1]._version += 1
        def backward():
            with f.grad_mode(fault == 'create_graph'):
                cls.backward(ctx, Tensor((1, 32768, 5376), 1.))
        reject(backward)
        assert f.backend.failed and f.weights.failed
        if fault == 'missing_gradient_slot':
            assert len(f.weights.rows) == 4 and all(slot['state'] == 'READY' for slot in f.backend.slots)
        failures.append(dict(fault=fault, rejected=True, failed_owner_retained=True))

    policy = Policy(); shard_calls = []
    def fully_shard(module, *args, **kwargs):
        shard_calls.append(kwargs)
        assert len(kwargs['ignored_params']) == 220
        return module
    reject(lambda: full.ignored_init(original_init, fully_shard))
    initialized = full.ignored_init(original_init, fully_shard, enabled=True)
    assert initialized(policy, 'mesh6') == (policy, 'mesh6') and len(shard_calls) == 1

    # Execute the fixed-order reducer using metadata/scalar bucket fakes.
    # Six unequal local call counts and one local/global None case participate.
    policies = [Policy() for _ in range(6)]
    call_counts = [1, 4, 0, 2, 3, 5]
    local = [sum((Fraction(j+1, (j % 3+1)*7) for j in range(count)), Fraction()) for count in call_counts]
    expected = sum(local, Fraction())
    for rank, p in enumerate(policies):
        for index, (_, parameter) in enumerate(p.rows):
            parameter.grad = None if index == 7 or (index == 4 and rank == 2) else Tensor(parameter.shape, float(6*local[rank]))
    class Flags:
        def __init__(self, values): self.values = values
        def tolist(self): return self.values
    class Bucket:
        def __init__(self): self.values = {}; self.size = full.TRAINABLE_ELEMENTS
        def narrow(self, dim, offset, size):
            owner = self
            class Slot:
                def view(self, shape): self.shape = shape; return self
                def zero_(self): owner.values[offset] = 0.
                def copy_(self, gradient): owner.values[offset] = gradient.value
                def clone(self): return Tensor(self.shape, owner.values[offset])
            return Slot()
        def div_(self, divisor): self.values = {k: v/divisor for k, v in self.values.items()}
    calls = []
    def all_reduce(value, op):
        calls.append(type(value).__name__)
        if isinstance(value, Flags):
            assert op == 'sum'
            value.values = [sum(p.rows[i][1].grad is not None for p in policies) for i in range(220)]
        else:
            offset = 0
            for index, (_, parameter) in enumerate(policies[0].rows):
                assert op == 'avg'
                value.values[offset] = sum(p.rows[index][1].grad.value if p.rows[index][1].grad is not None else 0. for p in policies) / 6
                offset += parameter.numel()
    torch = SimpleNamespace(bfloat16='BF16', int32='I32',
                            tensor=lambda values, **kwargs: Flags(values), empty=lambda *args, **kwargs: Bucket())
    dist = SimpleNamespace(get_world_size=lambda: 6, ReduceOp=SimpleNamespace(SUM='sum', AVG='avg'), all_reduce=all_reduce)
    result = full.mean_allreduce(torch, dist, policies[0], enabled=True)
    assert calls == ['Flags', 'Bucket'] and result['globally_unused'] == 1
    assert abs(policies[0].rows[0][1].grad.value - float(expected)) < 1e-12
    assert policies[0].rows[7][1].grad is None and policies[0].rows[4][1].grad is not None

    # Original sentinel position spans, including overlapping slices, are exact.
    for numel in (896, 1366*5376, 681*5376):
        expected_spans = tuple((i, min(4096, numel-i)) for i in sorted({0, numel//2, numel-1}))
        assert sentinels.spans(numel) == expected_spans
    sentinel_tree = ast.parse((HERE / (PREFIX + 'sentinels-v1.py')).read_text())
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr in ('cpu', 'numpy', 'tolist') for n in ast.walk(sentinel_tree))
    operation = HERE / (PREFIX + 'native-operation-v1.py')
    operation_tree = ast.parse(operation.read_text())
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) and
                   ((isinstance(n, ast.ImportFrom) and n.module.startswith('torch')) or
                    (isinstance(n, ast.Import) and any(a.name.startswith('torch') for a in n.names)))
                   for n in ast.walk(operation_tree))
    original_fixture = HERE / 'sft31-32k-context-resume-20261011-grouped-owner-fixture-v1.py'
    old_tree = ast.parse(original_fixture.read_text())
    old_group = next(n for n in ast.walk(old_tree) if isinstance(n, ast.FunctionDef) and n.name == 'group_forward')
    new_group = next(n for n in ast.walk(operation_tree) if isinstance(n, ast.FunctionDef) and n.name == 'run_group')
    old_group.name = 'run_group'; old_group.args = new_group.args
    old_group.body[0].iter = ast.parse('range(start, start + 4)', mode='eval').body
    assert ast.dump(old_group, include_attributes=False) == ast.dump(new_group, include_attributes=False)
    paths = [Path(__file__).resolve(), HERE / (PREFIX + 'fullmodel-v1.py'), HERE / (PREFIX + 'sentinels-v1.py'),
             operation, original_fixture,
             HERE / 'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py',
             HERE / 'sft31-32k-context-resume-20261011-grouped-owner-proof-v1.py']
    for path in paths: ast.parse(path.read_text())
    report = dict(schema='grpo_full60_native_group_CPU_lifecycle_preparation_v1', passed=True,
        six_fake_ranks=complete, rejected_failures=failures, explicit_parameter_input_order=True,
        complete_group_grad_before_retirement=True, create_graph=False, stable_LoRA_elements=full.TRAINABLE_ELEMENTS,
        exact_last4_Function_slots=14, exact_last4_raw_gathers=8,
        first_boundary_without_input_grad=True, original_eval_no_grad_audit_schedule=True,
        native_decoder_operation_AST_preserved=True,
        ignored_params_public_seam=True, gradient_mean_allreduces=1, presence_allreduces=1,
        unequal_call_K6_weighting_preserved=True, globally_unused_None_preserved=True,
        original_sentinel_spans_preserved=True, sentinel_CPU_weight_bytes=0,
        framework_imports=0, GPU_calls=0, checkpoint_payload_reads=0,
        actual_CUDA_autograd_qualified=False, native_FSDP_qualified=False, full60_fit_qualified=False,
        numerical_qualified=False, quality_qualified=False, optimizer_steps=0, complete_cycles=0,
        CPU_affinity=sorted(os.sched_getaffinity(0)), CPU_AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
        CPU_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_wall_seconds=time.monotonic()-began,
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    assert report['CPU_affinity'] == [45] and report['CPU_peak_RSS_bytes'] < 2**30 and report['CPU_wall_seconds'] < 180
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__': main()
