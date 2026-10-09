"""Tiny CPU mathematics and passive SDPA-context observer proof; no real arrays."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    began = time.monotonic(); assert sorted(os.sched_getaffinity(0)) == [38, 39]
    checks = []
    def check(name, value): assert bool(value), name; checks.append(name)
    worker_path = HERE / 'sft31_pivot_gq_gang_operation_resume_20261008.py'
    result = subprocess.run([sys.executable, str(worker_path)], text=True, capture_output=True, check=True)
    check('default_off_zero_framework_or_output', json.loads(result.stdout) ==
        {'dispatch_allowed': False, 'Torch_imported': False, 'output_written': False})
    spec = importlib.util.spec_from_file_location('gang_operation_proof', worker_path)
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    check('worker_import_no_Torch', 'torch' not in sys.modules)
    try: worker.admitted(HERE / 'sft31-pivot-gq-gang-resume-20261008-preparation-v1.json')
    except AssertionError: check('held_preparation_requires_root_admission', True)
    else: raise AssertionError('Held plan was admitted')
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
    import gemma_tiled_efficient_training_v4 as native
    import sft31_pivot_gq_gang_kernel_resume_20261008 as arithmetic
    generator = torch.Generator().manual_seed(731)
    q, g = [torch.randn((1, 4, 1024, 7), generator=generator).mul(.125).bfloat16() for _ in range(2)]
    k, v = [torch.randn((1, 1, 1024, 7), generator=generator).mul(.125).bfloat16().float() for _ in range(2)]
    output = arithmetic.selected_gradients(q, k, v, g, [0, 511, 1023])
    check('full_selected_cohort_and_column_shape', output['preproduct_centered_gQ'].shape == (1, 4, 3, 7))
    check('shared_probability_and_fullkey_shape', output['common_probability_F32'].shape == (1, 4, 3, 1024))
    check('all_synthetic_arrays_finite', all(bool(torch.isfinite(x).all()) for x in output.values()))
    check('whole_singleton_dS_and_gQ_zero_without_final_patch',
        bool((output['centered_dS_F32'][:, :, 0] == 0).all()) and bool((output['preproduct_centered_gQ'][:, :, 0] == 0).all()))
    check('mask_preserves_absolute_query_positions', bool((output['common_probability_F32'][:, :, 0, 1:] == 0).all())
        and bool((output['common_probability_F32'][:, :, 1, 512:] == 0).all()))
    check('pivot_is_first_argmax_of_the_same_probability', torch.equal(output['pivot'], output['common_probability_F32'].argmax(-1)))
    reference_q = q[:, :, [0, 511, 1023]].double()
    reference_k, reference_v = k[:, 0].double(), v[:, 0].double()
    score = reference_q @ reference_k.transpose(-1, -2)
    allowed = torch.arange(1024)[None, :] <= torch.tensor([0, 511, 1023])[:, None]
    probability = score.masked_fill(~allowed, -torch.inf).softmax(-1)
    dp = g[:, :, [0, 511, 1023]].double() @ reference_v.transpose(-1, -2)
    ds = probability * (dp - (probability * dp).sum(-1, keepdim=True))
    expected = ds @ reference_k
    for name in ('explicit_uncentered_gQ_F32', 'preproduct_centered_gQ_F32'):
        check(name + '_tiny_synthetic_F64_mathematical_derivative', torch.allclose(output[name].double(), expected, atol=1e-9, rtol=2e-5))
    # Original attend bytecode; only the CPU test backend context is a no-op.
    scope = {**native._attend.__globals__, 'sdpa_kernel': lambda **unused: contextlib.nullcontext()}
    cpu_attend = FunctionType(native._attend.__code__, scope, native._attend.__name__, native._attend.__defaults__)
    observations = []
    observed = worker.observed_call(torch, cpu_attend, observations)
    original_values = [torch.randn((1, heads, 5, 7), generator=generator).bfloat16() for heads in (4, 1, 1)]
    incoming = torch.randn((1, 4, 5, 7), generator=generator).bfloat16()
    results = []
    for call in (cpu_attend, observed):
        q = original_values[0].detach().requires_grad_()
        k, v = [x.float().detach().requires_grad_() for x in original_values[1:]]
        y = call(q, k, v, 0, 0, None, 1.)
        gradients = torch.autograd.grad(y, (q, k, v), incoming)
        results.append((y, gradients))
    check('passive_observer_original_forward_BF16_bytes_exact', torch.equal(results[0][0].view(torch.int16), results[1][0].view(torch.int16)))
    check('passive_observer_original_all_input_VJPs_bytes_exact', all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in zip(results[0][1], results[1][1])))
    check('original_SDPA_called_once', len(observations) == 1)
    check('native_saved_output_and_actual_incoming_are_F32',
        observations[0]['output'].dtype == observations[0]['incoming'].dtype == torch.float32)
    check('observer_keeps_original_attend_bytecode', observed.__code__ is cpu_attend.__code__)
    check('actual_SDPA_callable_and_installed_source_unchanged', torch.nn.functional.scaled_dot_product_attention is
        native.torch.nn.functional.scaled_dot_product_attention)
    check('CUDA_never_initialized', not torch.cuda.is_initialized())
    elapsed = time.monotonic() - began; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed <= 120 and rss <= 2 * 2 ** 30
    paths = [worker_path, HERE / 'sft31_pivot_gq_gang_kernel_resume_20261008.py', Path(__file__)]
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    proof = {'schema': 'sft31_pivot_gQ_gang_CPU_source_semantic_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'source_sha256': {str(f): sha(f) for f in paths},
        'wall_seconds': elapsed, 'peak_RSS_bytes': rss, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'CUDA_initialized': False, 'actual_fixture_or_candidate_payload_reads': 0,
        'CPU_tiny_comparison_scope': 'Synthetic 7features only; F64 identity/reduction sanity and passive CPU MATH observer. 1e-9/2e-5 are only this synthetic source test bounds, not real fixture admission tolerances.',
        'real_fixture_policy_changed': False, 'GPU_arithmetic_or_training_qualified': False}
    target = HERE / 'sft31-pivot-gq-gang-resume-20261008-CPU-proof-v1.json'
    with target.open('x') as stream: json.dump(proof, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'sha256': sha(target), 'checks': len(checks), 'wall_seconds': elapsed, 'RSS': rss}))


if __name__ == '__main__': main()
