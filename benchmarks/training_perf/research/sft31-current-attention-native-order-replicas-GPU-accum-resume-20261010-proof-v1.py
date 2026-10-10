"""Bounded source/symbolic proof only; never imports Torch or reads real fixtures."""
import ast
from contextlib import nullcontext
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-'
OLD = 'sft31-current-attention-native-order-replicas-resume-20261010-'


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def transformed(original):
    seams = [
        ("        grad_query = torch.empty_like(query, device='cpu')\n        grad_key = torch.zeros_like(key, dtype=torch.float32, device='cpu')\n        grad_value = torch.zeros_like(value, dtype=torch.float32, device='cpu')\n",
         "        grad_query = torch.empty_like(query, device=query_device)\n        grad_key = torch.zeros_like(key, dtype=torch.float32, device=key_device)\n        grad_value = torch.zeros_like(value, dtype=torch.float32, device=value_device)\n"),
        ("                    partial_key, partial_value = gradients[1].cpu(), gradients[2].cpu()\n",
         "                    partial_key, partial_value = gradients[1], gradients[2]\n"),
        ("        del query, key, value\n        gradients = _return_gradients",
         "        del query, key, value\n        # Stage completed accumulators once; original CPU casts/return stay unchanged.\n        grad_query, grad_key, grad_value = grad_query.cpu(), grad_key.cpu(), grad_value.cpu()\n        gradients = _return_gradients"),
    ]
    changed = original
    for before, after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        assert inverse.count(after) == 1
        inverse = inverse.replace(after, before, 1)
    assert inverse == original
    return changed, seams


class Tensor:
    def __init__(self, shape, name, device='cuda:0', dtype='bf16', owner=None, key=()):
        self.shape, self.name, self.device, self.dtype = tuple(shape), name, device, dtype
        self.owner, self.key = owner, key
    def __getitem__(self, key):
        shape = list(self.shape)
        for i, value in enumerate(key):
            if isinstance(value, slice):
                start, stop, step = value.indices(shape[i])
                shape[i] = len(range(start, stop, step))
        normalized = tuple((v.start, v.stop, v.step) if isinstance(v, slice) else v for v in key)
        return Tensor(shape, self.name, self.device, self.dtype, self.owner, normalized)
    def detach(self):
        return self
    def requires_grad_(self):
        return self
    def float(self):
        return Tensor(self.shape, self.name, self.device, 'fp32', self.owner, self.key)
    def repeat_interleave(self, repetitions, dim):
        shape = list(self.shape)
        shape[dim] *= repetitions
        return Tensor(shape, self.name, self.device, self.dtype, self.owner, self.key)
    def transpose(self, a, b):
        shape = list(self.shape)
        shape[a], shape[b] = shape[b], shape[a]
        return Tensor(shape, self.name, self.device, self.dtype, self.owner, self.key)
    def cpu(self):
        self.owner.copies.append((self.name, self.device, self.dtype))
        return Tensor(self.shape, self.name, 'cpu', self.dtype, self.owner, self.key)
    def copy_(self, other):
        self.owner.order.append(('copy', self.name, self.key, other.name, other.key))
        self.owner.accumulator_devices.append(self.device)
    def add_(self, other):
        assert self.dtype == other.dtype == 'fp32'
        self.owner.order.append(('add', self.name, self.key, other.name, other.key))
        self.owner.accumulator_devices.append(self.device)


def exercise(source, groups, window):
    owner = SimpleNamespace(copies=[], order=[], accumulator_devices=[], calls=0, final_CPU_casts=False)
    def allocation(tensor, *, device, dtype=None):
        return Tensor(tensor.shape, 'accum_' + tensor.name, device, dtype or tensor.dtype, owner)
    def gradients(output, inputs, incoming):
        owner.calls += 1
        return tuple(Tensor(t.shape, 'partial_' + t.name + '_' + str(owner.calls), t.device, t.dtype, owner) for t in inputs)
    fake_torch = SimpleNamespace(empty_like=allocation, zeros_like=allocation, float32='fp32',
        enable_grad=nullcontext, autograd=SimpleNamespace(grad=gradients))
    def final_return(q, k, v, qd, kd, vd, ktype, vtype):
        assert (q.device, k.device, v.device) == ('cpu',) * 3
        assert (q.dtype, k.dtype, v.dtype) == ('bf16', 'fp32', 'fp32')
        assert ktype == vtype == 'bf16'
        owner.final_CPU_casts = True
        return q, k, v
    body = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == 'backward')
    body.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[body], type_ignores=[]))
    namespace = dict(torch=fake_torch, QUERY_CHUNK=2, BACKWARD_QUERY_HEAD_CHUNK=32,
        kernel=SimpleNamespace(_attend=lambda *args: None), _return_gradients=final_return)
    exec(compile(module, '<actual_candidate_backward_with_symbolic_tensors>', 'exec'), namespace)
    inputs = [Tensor((1, 32 if name == 'Q' else 32 // groups, 3, 1), name, owner=owner) for name in ('Q', 'K', 'V')]
    namespace['backward'](SimpleNamespace(saved_tensors=inputs, window=window, scaling=.125),
        Tensor((1, 3, 32, 1), 'gO', owner=owner))
    return owner


def main():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.alarm(25)
    before = (HERE / (OLD + 'candidate-v1.py')).read_text()
    after = (HERE / (PREFIX + 'candidate-v1.py')).read_text()
    expected, seams = transformed(before)
    assert after == expected
    cases = []
    for groups, window in ((2, 2), (8, None)):
        cpu, gpu = exercise(before, groups, window), exercise(after, groups, window)
        assert cpu.order == gpu.order and cpu.calls == gpu.calls
        assert cpu.final_CPU_casts and gpu.final_CPU_casts
        assert set(cpu.accumulator_devices) == {'cpu'} and set(gpu.accumulator_devices) == {'cuda:0'}
        assert gpu.copies == [('accum_Q', 'cuda:0', 'bf16'), ('accum_K', 'cuda:0', 'fp32'), ('accum_V', 'cuda:0', 'fp32')]
        assert len(cpu.copies) == 2 * cpu.calls
        cases.append(dict(groups=groups, window=window, nested_grad_calls=cpu.calls,
            exact_symbolic_contribution_order=True, original_final_CPU_casts=True,
            CPU_control_explicit_partial_copies=len(cpu.copies), GPU_candidate_final_copies=len(gpu.copies)))
    path = HERE / (PREFIX + 'worker-v1.py')
    spec = importlib.util.spec_from_file_location('proof_actual_GPU_accum_worker', path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    inspect.signature(worker.owned_backend).bind(None, 'cpu')
    inspect.signature(worker.owned_backend).bind(None, 'gpu')
    inspect.signature(worker.admission).bind(worker.AP, Path('/held/worker'), prepared_job={})
    inspect.signature(worker.original.owned_load).bind(Path('/held/source'), 'owned_head_strict_helper')
    inspect.signature(worker.original.original_load).bind(Path('/held/source'), 'owned_candidate')
    assert worker.SOURCE_INVERSES['admission']['exact_whole_inverse'] and worker.SOURCE_INVERSES['run']['exact_whole_inverse']
    try:
        worker.owned_backend(None, 'other')
    except ValueError:
        pass
    else:
        raise AssertionError('Unsupported device did not reject before candidate import')
    plan = dict(job_label='held_R32_GPU_accumulation', source_sha256={'/held/source': 'sourceSHA'},
        root_command=['/held/python', str(path), '--run', '--plan', str(worker.AP), '--output', '{output}'])
    output = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs' / plan['job_label'] / 'worker'
    job = dict(label=plan['job_label'], kind='diagnostic', diagnostic_timing=True, gpus=[3],
        cpu_threads=1, worker_threads=1, max_ram_gib=4, timeout_seconds=120,
        max_gpu_memory_mib={'3': 4096}, max_artifact_bytes=64*2**20, command=plan['root_command'],
        source_sha256={**plan['source_sha256'], str(worker.PREP): 'PREP_SHA', str(worker.AP): 'AP_SHA'})
    saved_sha = worker.scaffold.sha
    worker.scaffold.sha = lambda p: 'PREP_SHA' if p == worker.PREP else 'AP_SHA'
    rejected = []
    try:
        command = worker.queue_contract(plan, worker.AP, output, job)
        assert command[-1] == str(output) and '{output}' not in command
        for name, changed in [('wrong_kind', {**job, 'kind': 'probe'}),
                              ('wrong_command', {**job, 'command': job['command'][:-1] + ['ROOT_ALLOCATED_WORKER_OUTPUT']}),
                              ('extra_registry', {**job, 'source_sha256': {**job['source_sha256'], '/extra': 'unbound'}})]:
            try:
                worker.queue_contract(plan, worker.AP, output, changed)
            except ValueError:
                rejected.append(name)
            else:
                raise AssertionError('Malformed prepared queue contract accepted: ' + name)
        try:
            worker.queue_contract(plan, worker.AP, output / 'worker', job)
        except ValueError:
            rejected.append('wrong_output')
        else:
            raise AssertionError('Extra worker suffix accepted')
    finally:
        worker.scaffold.sha = saved_sha
    # The source fork retains exact nested-grad call, original forward factory,
    # masks, reverse loop bodies, partial slice expressions and final-return call.
    old_ast, new_ast = ast.parse(before), ast.parse(after)
    factory_old = next(n for n in old_ast.body if isinstance(n, ast.FunctionDef) and n.name == 'create')
    factory_new = next(n for n in new_ast.body if isinstance(n, ast.FunctionDef) and n.name == 'create')
    assert ast.dump(factory_old) == ast.dump(factory_new)
    native = HERE.parents[2] / 'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py'
    native_ast = ast.parse(native.read_text())
    cast_function = next(n for n in native_ast.body if isinstance(n, ast.FunctionDef) and n.name == '_return_gradients')
    assert len([n for n in ast.walk(cast_function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'to']) == 5
    result = dict(schema='R32_GPU_accumulation_source_symbolic_proof_v1', source_proof_passed=True,
        exact_candidate_whole_inverse=True, candidate_seams=[dict(before=a, after=b) for a,b in seams],
        candidate_before_sha256=digest(before), candidate_after_sha256=digest(after),
        scaffold_inverses=worker.SOURCE_INVERSES, symbolic_cases=cases,
        factory_AST_unchanged=True, original_final_cast_function_AST_sha256=digest(ast.dump(cast_function)),
        actual_helper_signature_bindings_pass=True, wrong_device_rejected_before_import=True,
        prepared_queue_contract_tiny_valid_and_rejections=rejected,
        framework_GPU_real_payload_reads=0, actual_CPU_GPU_numeric_equivalence=False,
        runtime_CUDA_fixture_eligible=False, numerical=False, pilot=False, performance=False,
        wall_seconds=time.monotonic()-started,
        scope='Real source loops executed with symbolic tensors; validates order/lifecycle, not actual floating-point CPU/CUDA behavior.')
    (HERE / (PREFIX + 'proof-v1.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('source_proof_passed','exact_candidate_whole_inverse','wall_seconds')}))

if __name__ == '__main__':
    main()
