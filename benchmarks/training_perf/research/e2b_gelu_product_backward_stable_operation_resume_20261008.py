"""Bounded retained-input backward screen; no model installation or promotion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def run(plan_path, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Backward120s')))
    signal.alarm(120)
    plan = json.loads(plan_path.read_text())
    assert plan['dispatch_allowed'] is True and plan['UUID'] == UUID
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID and len(os.sched_getaffinity(0)) == 1
    assert plan['cases'] == [['captured_narrow', 7892, 1], ['duplicated_prefix_wide', 1024, 2]]
    assert plan['policy'] == {'BF16_ULP_multiplier': 1.5, 'global_RMS_allowance': 1e-6, 'row_RMSE_multiplier': .0045}
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    assert sha(plan['fixture']['path']) == plan['fixture']['sha256']
    assert not output.exists()
    output.mkdir(parents=True)
    write(output / 'executed-plan.json', plan)
    os.environ['TRITON_CACHE_DIR'] = str(output / 'triton-cache')
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((1,))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import e2b_gelu_product_backward_stable_resume_20261008 as candidate
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert torch.cuda.get_device_capability(0) == (12, 0)
    torch.cuda.set_per_process_memory_fraction(3.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    with safe_open(plan['fixture']['path'], framework='pt', device='cpu') as file:
        original = {name: file.get_tensor(name) for name in ('G', 'U', 'A', 'gZ', 'gA', 'gU')}
    assert all(t.dtype == torch.bfloat16 and list(t.shape) == [1, 7892, 6144] for t in original.values())
    stages = []
    for name, tokens, width in plan['cases']:
        values = {n: t[:, :tokens].repeat(1, 1, width).contiguous().cuda() for n, t in original.items()}
        gate, up, activation, incoming = (values[n] for n in ('G', 'U', 'A', 'gZ'))

        def native():
            da = incoming * up
            du = incoming * activation
            dg = torch.ops.aten.gelu_backward(da, gate, approximate='tanh')
            return dg, du, da

        dg, du, da = native()
        assert torch.equal(da.view(torch.int16), values['gA'].view(torch.int16))
        assert torch.equal(du.view(torch.int16), values['gU'].view(torch.int16))
        cg, cu = candidate.backward(gate, up, activation, incoming)
        tensors = {'native_gG': dg, 'native_gU': du, 'native_gA': da,
                   'candidate_gG': cg, 'candidate_gU': cu}
        assert all(bool(torch.isfinite(t).all()) for t in tensors.values())
        payload = {n: t.detach().cpu().contiguous() for n, t in tensors.items()}
        proof = output / (name + '.safetensors')
        save_file(payload, str(proof))
        metadata = {n: {'shape': list(t.shape), 'dtype': str(t.dtype),
                       'bytes_sha256': hashlib.sha256(memoryview(t.view(torch.uint8).numpy())).hexdigest()}
                    for n, t in payload.items()}
        del dg, du, da, cg, cu, tensors, payload
        for _ in range(4):
            result = native()
            del result
            result = candidate.backward(gate, up, activation, incoming)
            del result
        torch.cuda.synchronize()
        blocks = []
        for arm in ('native', 'candidate', 'candidate', 'native'):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            wall = time.perf_counter()
            start.record()
            for _ in range(32):
                result = native() if arm == 'native' else candidate.backward(gate, up, activation, incoming)
                del result
            end.record()
            end.synchronize()
            blocks.append({'arm': arm, 'calls': 32, 'CUDA_event_ms': start.elapsed_time(end),
                           'wall_seconds': time.perf_counter() - wall})
        stages.append({'case': name, 'tokens': tokens, 'repeat_width': width,
                       'proof': str(proof), 'proof_sha256': sha(proof), 'tensors': metadata,
                       'native_captured_gA_gU_exact': True, 'blocks': blocks,
                       'synthetic_input': width == 2})
        del values, gate, up, activation, incoming
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    cache = output / 'triton-cache'
    artifacts = {str(p.relative_to(output)): {'sha256': sha(p), 'bytes': p.stat().st_size}
                 for p in sorted(cache.rglob('*')) if p.is_file()}
    assert any(n.endswith('.ttir') for n in artifacts) and any(n.endswith('.ptx') for n in artifacts)
    runtime = {'schema': 'e2b_gelu_product_backward_operation_v1', 'completed': True,
               'plan_sha256': sha(plan_path), 'UUID': UUID, 'capability': [12, 0],
               'CPU_affinity': sorted(os.sched_getaffinity(0)), 'inherited_leases': leases,
               'stages': stages, 'JIT_artifacts': artifacts, 'worker_seconds': time.monotonic() - began,
               'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               'peak_allocator_reserved_bytes': torch.cuda.max_memory_reserved(),
               'timing_diagnostic_only': True, 'numerical_qualified': False,
               'training_quality_qualified': False, 'automatic_promotion': False}
    assert runtime['worker_seconds'] <= 120 and runtime['peak_RSS_bytes'] <= 8 * 2**30
    assert runtime['peak_allocator_reserved_bytes'] <= 3.5 * 2**30
    write(output / 'backward-operation.json', runtime)
    signal.alarm(0)
    print(json.dumps({'status': 'FINITE_BACKWARD_SCREEN_RETAINED', 'seconds': runtime['worker_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.plan and args.output
        run(args.plan, args.output)
    else:
        print(json.dumps({'dispatch_allowed': False, 'GPU_calls': 0, 'framework_imports': 0}))
