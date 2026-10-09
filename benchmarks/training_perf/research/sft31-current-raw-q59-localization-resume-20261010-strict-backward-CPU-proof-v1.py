"""Installed Torch decorator/flag contract only; tiny CPU surrogate, no SDPA."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HELPER = HERE / 'sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py'
BACKEND = ROOT / 'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py'


def run(output):
    started = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU contract60s')))
    signal.alarm(60)
    assert os.sched_getaffinity(0) == {46} and not output.exists()
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None
    assert hashlib.sha256(HELPER.read_bytes()).hexdigest() == '7c3f8eb21772e30345a15d7950c988975ca68b83f4c9daef4567e5e5e1fc71fb'
    assert hashlib.sha256(BACKEND.read_bytes()).hexdigest() == 'ecd19262757be22d0217a2aae561c2fb955ab92b202787960c9ad5907c61351e'
    sys.path.insert(0, str(BACKEND.parent))
    import torch
    import gemma_tiled_efficient_training_v8 as backend
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('strict_CPU_contract_helper', HELPER)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    original_flags = helper.flags(torch)
    original_backward, original_attend = backend._ReleasedInputsBackward.backward, backend.kernel._attend
    scope = None
    try:
        torch.use_deterministic_algorithms(False, warn_only=False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        assert not torch.cuda.is_initialized()
        torch.manual_seed(71)
        query = torch.randn(1, 4, 2, 2, dtype=torch.bfloat16)
        key, value = [torch.randn(1, 2, 2, 2, dtype=torch.bfloat16) for _ in range(2)]
        incoming = torch.randn(1, 2, 4, 2, dtype=torch.bfloat16)
        ctx = SimpleNamespace(saved_tensors=(query, key, value), window=None, scaling=1.)
        # Only supplies a differentiable CPU graph. The original backward loop,
        # decorators, autograd.grad, CPU accumulation and return run unchanged.
        def CPU_surrogate(q, k, v, *args):
            groups = q.shape[1] // k.shape[1]
            return q.float() + k.repeat_interleave(groups, dim=1) + v.repeat_interleave(groups, dim=1)
        backend.kernel._attend = CPU_surrogate
        reference = original_backward(ctx, incoming)
        scope = helper.Scope(backend, torch, rank=3, mode='control')
        warmup = backend._ReleasedInputsBackward.backward(ctx, incoming)
        scope.set_step(1, 0, 'a' * 64, 'b' * 64, 417)
        productive = backend._ReleasedInputsBackward.backward(ctx, incoming)
        exact = {str(i): bool(torch.equal(reference[i], warmup[i]) and torch.equal(reference[i], productive[i])) for i in range(3)}
        assert all(exact.values()) and all(torch.isfinite(t).all().item() for t in productive[:3])
        assert reference[3:] == warmup[3:] == productive[3:] == (None,) * 7
        closed = scope.finish(True); scope = None
        assert closed['strict_region_counts'] == {'warmup': 1, 'productive': 1}
        assert closed['regions_restored_before_CPU_accumulation'] == closed['False5_complete_backward_returns'] == closed['complete_backward_calls'] == 2
        assert closed['class_backward_restored'] and backend._ReleasedInputsBackward.backward is original_backward
        assert closed['flags_final'] == [False] * 5 and not torch.cuda.is_initialized()
        report = dict(status='INSTALLED_TORCH_TINY_CPU_STRICT_BACKWARD_CONTRACT_PASS',
            scope='Original v8 backward and real once_differentiable decorators, nested autograd.grad and CPU accumulation on tiny BF16 inputs; _attend substituted with CPU addition graph. Actual registered factory install, SDPA, CUDA, full geometry and checkpoint capture remain unknown.',
            exact_gradients=exact, strict_scope=closed, source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(), HELPER, BACKEND)},
            runtime=dict(torch=torch.__version__, CPU_affinity=sorted(os.sched_getaffinity(0)), math_threads=torch.get_num_threads(), CUDA_initialized=False, wall_seconds=time.monotonic()-started, max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
            actual_CUDA_fixture_eligible=False, numerical_qualified=False, pilot_qualified=False, performance_qualified=False)
        assert report['runtime']['max_RSS_bytes'] < 1024 * 2**20
        encoded = json.dumps(report, indent=2, allow_nan=False) + '\n'
        assert len(encoded) < 65536
        with output.open('x') as stream: stream.write(encoded)
        print(json.dumps(dict(status=report['status'], runtime=report['runtime'], exact=exact)))
    finally:
        if scope is not None: scope.finish(False)
        backend._ReleasedInputsBackward.backward = staticmethod(original_backward)
        backend.kernel._attend = original_attend
        torch.use_deterministic_algorithms(original_flags[0], warn_only=original_flags[1])
        torch.backends.cuda.matmul.allow_tf32 = original_flags[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original_flags[3]
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = original_flags[4]
        assert helper.flags(torch) == original_flags and not torch.cuda.is_initialized()
        signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true'); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        assert args.output is not None
        run(args.output)
