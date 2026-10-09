"""Bounded tiny CPU semantic and original-source proof; no retained arrays."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NATIVE = ROOT / 'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py'
KERNEL = HERE / 'sft31_causal_singleton_kernel_resume_20261008.py'
WORKER = HERE / 'sft31_causal_singleton_operation_v2_resume_20261008.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def backward(path):
    tree = ast.parse(Path(path).read_text())
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'backward')


def main():
    start = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [38, 39]
    checks = []
    def check(name, value):
        assert bool(value), name
        checks.append(name)
    original, fork = backward(NATIVE), backward(KERNEL)
    calls = [node for node in ast.walk(fork) if isinstance(node, ast.Call) and
        isinstance(node.func, ast.Name) and node.func.id == 'singleton_attend']
    check('exactly_one_backward_attend_call_replacement', len(calls) == 1)
    calls[0].func = ast.Attribute(value=ast.Name(id='kernel', ctx=ast.Load()), attr='_attend', ctx=ast.Load())
    check('original_backward_AST_exact_after_reversing_single_call',
        ast.dump(original, include_attributes=False) == ast.dump(fork, include_attributes=False))
    off = subprocess.run([sys.executable, str(WORKER)], text=True, capture_output=True, check=True)
    check('default_off_no_framework_output', json.loads(off.stdout) ==
        {'dispatch_allowed': False, 'torch_imported': False, 'output_written': False})
    spec = importlib.util.spec_from_file_location('singleton_worker_cpu_proof', WORKER)
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    check('worker_import_has_no_framework', 'torch' not in sys.modules)
    check('SM120_retained_mismatch_diagnostic_pass', worker.forward_contract(1, 'native', True, False)['retained_forward_is_gate'] is False)
    check('SM120_candidate_fresh_native_match_pass', worker.forward_contract(1, 'singleton', True, False)['same_device_native_forward_bytes_exact'])
    check('SM89_native_retained_match_gate_pass', worker.forward_contract(3, 'native', True, True)['retained_forward_is_gate'])
    for physical, mode, same, retained in [(1, 'singleton', False, True), (3, 'native', True, False), (3, 'singleton', False, True)]:
        try: worker.forward_contract(physical, mode, same, retained)
        except AssertionError: check(f'forward_scope_mismatch_rejected_{physical}_{mode}', True)
        else: raise AssertionError('Forward scope mismatch accepted')

    preparations = [HERE / f'sft31-causal-singleton-resume-20261008-{name}-preparation-v2.json'
        for name in ('sm89', 'sm120')]
    for path in preparations:
        try: worker.admitted(path)
        except AssertionError: check(path.stem + '_root_required', True)
        else: raise AssertionError('Held plan admitted')
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v8 as native
    import gemma_tiled_efficient_training_v4 as native_kernel
    import sft31_causal_singleton_kernel_resume_20261008 as prototype
    check('actual_forward_callable_inherited', prototype.SingletonBackward.forward is native._ReleasedInputsBackward.forward)
    real_attend, real_original = native_kernel._attend, prototype.original_attend
    calls = []
    def cpu_attend(q, k, v, q_start, k_start, window, scaling):
        calls.append((q_start, k_start, q.shape[2], k.shape[2], window))
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1).to(q.dtype)
        v = v.repeat_interleave(groups, dim=1).to(q.dtype)
        score = (q @ k.transpose(-1, -2)) * scaling
        qpos = torch.arange(q_start, q_start + q.shape[2])[:, None]
        kpos = torch.arange(k_start, k_start + k.shape[2])[None, :]
        mask = kpos <= qpos
        if window is not None: mask &= kpos > qpos - window
        return (score.masked_fill(~mask, -torch.inf).softmax(-1) @ v).to(q.dtype)
    prototype.original_attend = cpu_attend
    native_kernel._attend = cpu_attend
    try:
        generator = torch.Generator().manual_seed(713)
        for groups, length, width in ((4, 3, 4), (8, 5, 7)):
            q = (torch.randn((1, groups, length, width), generator=generator, dtype=torch.float64) * .25).requires_grad_()
            k = (torch.randn((1, 1, length, width), generator=generator, dtype=torch.float64) * .25).requires_grad_()
            v = torch.randn((1, 1, length, width), generator=generator, dtype=torch.float64).requires_grad_()
            go = torch.randn(q.shape, generator=generator, dtype=torch.float64)
            reference = cpu_attend(q, k, v, 0, 0, None, 1.)
            expected = torch.autograd.grad(reference, (q, k, v), go)
            observed = prototype.singleton_attend(q, k, v, 0, 0, None, 1.)
            actual = torch.autograd.grad(observed, (q, k, v), go)
            check(f'GQA{groups}_all_forward_exact', torch.equal(observed, reference))
            for name, a, b in zip(('gQ', 'gK', 'gV'), actual, expected):
                check(f'GQA{groups}_{name}_same_mathematical_VJP', torch.allclose(a, b, atol=1e-14, rtol=1e-13))
            check(f'GQA{groups}_whole_query0_zero', bool((actual[0][:, :, 0] == 0).all()))
            check(f'GQA{groups}_later_queries_key0_contributions_remain', bool((actual[1][:, :, 0] != 0).any()))
            go0 = torch.zeros_like(go); go0[:, :, 0] = go[:, :, 0]
            prefix = prototype.singleton_attend(q, k, v, 0, 0, None, 1.)
            prefix_grad = torch.autograd.grad(prefix, (q, k, v), go0)
            check(f'GQA{groups}_prefix_Q_K_exact_zero', bool((prefix_grad[0] == 0).all()) and bool((prefix_grad[1] == 0).all()))
            expected_v = torch.zeros_like(v); expected_v[:, :, 0] = go[:, :, 0].sum(dim=1, keepdim=True)
            check(f'GQA{groups}_prefix_gV_sum_exact', torch.equal(prefix_grad[2], expected_v))
            check(f'GQA{groups}_suffix_absolute_offset_and_all_keys', (1, 0, length - 1, length, None) in calls)
            for window, qstart, kstart in ((2, 0, 0), (None, 1, 0), (None, 3, 2)):
                original_output = cpu_attend(q, k, v, qstart, kstart, window, 1.)
                check(f'GQA{groups}_fallthrough_{window}_{qstart}_{kstart}',
                    torch.equal(prototype.singleton_attend(q, k, v, qstart, kstart, window, 1.), original_output))
            check(f'GQA{groups}_single_query_falls_through', torch.equal(
                prototype.singleton_attend(q[:, :, :1], k, v, 0, 0, None, 1.),
                cpu_attend(q[:, :, :1], k, v, 0, 0, None, 1.)))
        for dtype, length in ((torch.float32, 3), (torch.bfloat16, 5)):
            operands = [torch.randn((1, heads, length, 4), generator=generator).to(dtype)
                for heads in (32, 4, 4)]
            go = torch.randn((1, length, 32, 4), generator=generator).to(dtype)
            module = SimpleNamespace(is_causal=True, sliding_window=None, num_key_value_groups=8)
            outputs = []
            for implementation in (native._ReleasedInputsBackward, prototype.SingletonBackward):
                q, k, v = [x.detach().requires_grad_() for x in operands]
                y = implementation.apply(q, k, v, module, native.TrainingMask(length, None),
                    0., 1., None, None, {'sliding_window': None})
                gradients = torch.autograd.grad(y, (q, k, v), go)
                outputs.append((y, gradients))
            check(f'{dtype}_original_forward_exact', torch.equal(outputs[0][0], outputs[1][0]))
            check(f'{dtype}_whole_query0_zero', bool((outputs[1][1][0][:, :, 0] == 0).all()))
            check(f'{dtype}_full_original_output_and_gradient_shapes', all(a.shape == b.shape for a, b in
                zip(outputs[0][1], outputs[1][1])))
            check(f'{dtype}_native_CPU_F32_KV_cast_boundaries', all(g.dtype == dtype for g in outputs[1][1]))
            check(f'{dtype}_all_local_gradients_finite', all(bool(torch.isfinite(g).all()) for g in outputs[1][1]))
    finally:
        native_kernel._attend, prototype.original_attend = real_attend, real_original
    check('temporary_CPU_math_standins_restored', native_kernel._attend is real_attend and prototype.original_attend is real_original)
    check('CUDA_never_initialized', not torch.cuda.is_initialized())
    elapsed = time.monotonic() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed <= 120 and rss <= 2 * 2 ** 30
    report = {'schema': 'sft31_causal_singleton_CPU_source_semantic_proof_v1', 'status': 'PASS',
        'checks': checks, 'check_count': len(checks), 'wall_seconds': elapsed, 'peak_RSS_bytes': rss,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'CUDA_initialized': False,
        'source_sha256': {str(p): sha(p) for p in (NATIVE, KERNEL, WORKER, Path(__file__))},
        'fixture_payload_read': False, 'retained_reference_errors_assessed': False,
        'CUDA_EFFICIENT_arithmetic_proved': False, 'training_qualified': False,
        'CPU_standin_scope': 'Exact absolute causal math tiny F64 reference and original first-order scheduling/casts only; not CUDA numerical evidence.'}
    path = HERE / 'sft31-causal-singleton-resume-20261008-CPU-proof-v2.json'
    with path.open('x') as stream: json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'path': str(path), 'sha256': sha(path), 'checks': len(checks), 'wall_seconds': elapsed, 'RSS': rss}))


if __name__ == '__main__':
    main()
