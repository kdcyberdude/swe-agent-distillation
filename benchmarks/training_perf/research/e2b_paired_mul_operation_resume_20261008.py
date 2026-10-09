"""Default-off full-byte paired MLP multiply operation check; no timing/model.

Native and candidate use the same admitted BF16 operands and incoming gradient.
The full original MulBackward partials remain the exact control, with no tolerance.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time


SHAPE = [1, 7892, 6144]
ARRAYS = {'G', 'A', 'U', 'Z', 'gZ', 'gA', 'gU'}
LOADED = ('A', 'U', 'gZ', 'gA', 'gU')
TARGETS = {2: ('GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', [8, 9]),
           1: ('GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', [12, 0])}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def exact_bytes(left, right):
    """Full comparison, chunked without full-array bytes copies or sampling."""
    a, b = memoryview(left).cast('B'), memoryview(right).cast('B')
    if len(a) != len(b):
        return False
    return all(a[start:start + (1 << 20)].tobytes() == b[start:start + (1 << 20)].tobytes()
               for start in range(0, len(a), 1 << 20))


def checked_metadata(case, tensors):
    require(case['module'] == 'module.text_model.layers.0.mlp' and case['shape'] == SHAPE
            and case['rank'] == 2 and case['update'] == 1 and case['multiply_scale'] == 1.,
            'Original first narrow unscaled MLP scope differs')
    require(set(tensors) == ARRAYS and set(case['original_tensor_metadata']) == ARRAYS,
            'Exactly seven original BF16 tensor witnesses required')
    for name, tensor in tensors.items():
        require(tensor['dtype'] == 'BF16' and tensor['shape'] == SHAPE and tensor['finite'] is True
                and tensor['elements'] == math.prod(SHAPE), 'Original finite represented tensor differs: ' + name)
        original = case['original_tensor_metadata'][name]
        stride = original['stride']
        require(original['shape'] == SHAPE and original['dtype'] == 'torch.bfloat16'
                and original['device'] == 'cuda:2' and len(stride) == 3
                and all(type(step) is int and step >= 0 for step in stride), 'Original tensor layout differs: ' + name)
        # This packet supports dense nonoverlapping original storage, including
        # an arbitrary singleton batch stride. Other layouts need a new packet.
        span = 1
        for step, size in sorted((step, size) for size, step in zip(SHAPE, stride) if size > 1):
            require(step >= span, 'Overlapping original layout: ' + name)
            span += (size - 1) * step
        require(span == math.prod(SHAPE), 'Only bounded dense original storage admitted: ' + name)


def admitted(plan):
    require(plan.get('dispatch_admitted') is True, 'Paired multiply operation has no root GPU admission')
    require(plan['schema'] == 'e2b_paired_mul_operation_plan_v1', 'Unknown operation plan')
    target = TARGETS.get(plan['resources']['physical_GPU'])
    require(target is not None and (plan['uuid'], plan['GPU_capability']) == target,
            'Physical GPU/UUID/architecture differs')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['uuid'], 'Exactly one admitted UUID must be visible')
    require(plan['CPU_affinity_mode'] == 'inherit_queue_exact_two' and len(os.sched_getaffinity(0)) == 2,
            'Exactly two inherited queue cores required')
    require(plan['resources'] == {'physical_GPU': plan['resources']['physical_GPU'], 'max_GPU_GiB': 2,
            'max_allocator_GiB': 1.5, 'CPU_threads': 2, 'torch_threads': 1, 'RAM_GiB': 4,
            'worker_timeout_seconds': 110, 'external_timeout_seconds': 120}, 'Resource contract differs')
    require(plan['comparison_policy'] == 'ALL_FULL_BF16_BYTES_EXACT_AND_FINITE_NO_TOLERANCE',
            'Original exact multiply contract changed')
    require(plan.get('capture_admission') is not None and plan.get('fixture') is not None,
            'Independently admitted capture and fixture pins required before framework import')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned operation source changed: ' + path)
    require(sha(__file__) == plan['worker_sha256'], 'Operation worker source differs')
    reference = plan['capture_admission']
    require(sha(reference['path']) == reference['sha256'], 'Capture admission bytes differ')
    admission = read(reference['path'])
    require(admission['schema'] == 'e2b_native_mlp_mul_capture_readout_v1'
            and admission['status'] == 'NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
            and admission['capture'] == plan['capture_job']
            and admission['eligible_for_paired_mul_operation'] is True
            and admission['candidate_arithmetic_qualified'] is False
            and admission['automatic_promotion'] is False, 'Original capture lacks source/trajectory admission')
    checked_metadata(admission['case'], admission['fixture']['tensors'])
    fixture = admission['fixture']
    require(plan['fixture'] == {'path': fixture['path'], 'sha256': fixture['file_sha256'],
                               'header_sha256': fixture['header_sha256']}, 'Pinned original fixture identity differs')
    require(fixture['path'] == str(Path(plan['capture_job']) / 'worker/rank2.mlp-mul.safetensors')
            and sha(fixture['path']) == fixture['file_sha256'] and fixture['bytes'] <= 1 << 30,
            'Full original fixture bytes differ or exceed cap')
    for path, digest in admission['evidence_sha256'].items():
        require(sha(path) == digest, 'Capture source/trajectory evidence changed: ' + path)
    return admission


def tensor_view(value, torch):
    return memoryview(value.contiguous().view(torch.uint8).numpy()).cast('B')


def tensor_sha(value, torch):
    return hashlib.sha256(tensor_view(value, torch)).hexdigest()


def finite(value, torch):
    flat = value.reshape(-1)
    return all(bool(torch.isfinite(flat[start:start + (1 << 20)]).all())
               for start in range(0, flat.numel(), 1 << 20))


def run(plan, plan_path, output, admission, began):
    require(not output.exists(), 'A fresh operation output directory is required')
    output.mkdir(parents=True)
    cache = output / 'triton-cache'
    os.environ['TRITON_CACHE_DIR'] = str(cache)
    os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
    (output / 'sources').mkdir()
    for path, digest in plan['source_sha256'].items():
        target = output / 'sources' / digest
        if not target.exists():
            target.write_bytes(Path(path).read_bytes())
    (output / 'executed-plan.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    import torch
    import triton
    from safetensors import safe_open
    from safetensors.torch import save_file
    require(str(torch.__version__) == plan['torch_version'] and torch.version.git_version == plan['torch_commit'],
            'Pinned native Torch implementation differs')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    actual_uuid = str(properties.uuid)
    require(torch.cuda.device_count() == 1 and list(torch.cuda.get_device_capability(0)) == plan['GPU_capability']
            and actual_uuid.removeprefix('GPU-').lower() == plan['uuid'].removeprefix('GPU-').lower(),
            'Actual CUDA architecture/UUID differs from allocated board')
    torch.cuda.set_per_process_memory_fraction(1.5 * 1024**3 / properties.total_memory)
    torch.cuda.reset_peak_memory_stats()
    spec = importlib.util.spec_from_file_location('_e2b_paired_mul_operation_candidate', plan['candidate'])
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    with safe_open(plan['fixture']['path'], framework='pt', device='cpu') as retained:
        require(set(retained.keys()) == ARRAYS, 'Original fixture tensor keys differ')
        cpu = {name: retained.get_tensor(name) for name in LOADED}
    source_metadata = admission['case']['original_tensor_metadata']
    for name, value in cpu.items():
        require(value.dtype == torch.bfloat16 and list(value.shape) == SHAPE and finite(value, torch)
                and tensor_sha(value, torch) == admission['fixture']['tensors'][name]['payload_sha256'],
                'Loaded original represented operand/partial differs: ' + name)
    gpu = {}
    for name in ('A', 'U', 'gZ'):
        gpu[name] = torch.empty_strided(SHAPE, source_metadata[name]['stride'], dtype=torch.bfloat16, device='cuda')
        gpu[name].copy_(cpu[name])
        require(list(gpu[name].stride()) == source_metadata[name]['stride']
                and tensor_sha(gpu[name].cpu(), torch) == admission['fixture']['tensors'][name]['payload_sha256'],
                'Original logical stride/represented GPU copy differs: ' + name)
    native_a, native_u = gpu['gZ'] * gpu['U'], gpu['gZ'] * gpu['A']
    native_output_strides = {'gA': list(native_a.stride()), 'gU': list(native_u.stride())}
    proofs = {'native.gA': native_a.cpu().contiguous(), 'native.gU': native_u.cpu().contiguous()}
    del native_a, native_u
    packed = {name: value.contiguous() for name, value in gpu.items()}
    packing = {name: {'original_stride': list(gpu[name].stride()), 'packed_stride': list(value.stride()),
                     'materialized': value.data_ptr() != gpu[name].data_ptr(),
                     'represented_bytes_exact': tensor_sha(value.cpu(), torch)
                        == admission['fixture']['tensors'][name]['payload_sha256']}
               for name, value in packed.items()}
    require(all(item['represented_bytes_exact'] for item in packing.values()), 'Packing changed original BF16 operands')
    candidate_a, candidate_u = candidate.backward(packed['gZ'], packed['A'], packed['U'])
    candidate_output_strides = {'gA': list(candidate_a.stride()), 'gU': list(candidate_u.stride())}
    require(candidate_a.dtype == candidate_u.dtype == torch.bfloat16
            and list(candidate_a.shape) == list(candidate_u.shape) == SHAPE, 'Candidate output contract differs')
    proofs.update({'candidate.gA': candidate_a.cpu().contiguous(), 'candidate.gU': candidate_u.cpu().contiguous()})
    del candidate_a, candidate_u, packed, gpu
    torch.cuda.synchronize()
    checks = {}
    for arm in ('native', 'candidate'):
        for name in ('gA', 'gU'):
            checks[arm + '.' + name + '_vs_original'] = exact_bytes(tensor_view(proofs[arm + '.' + name], torch),
                                                                  tensor_view(cpu[name], torch))
    for name in ('gA', 'gU'):
        checks['candidate_vs_native.' + name] = exact_bytes(tensor_view(proofs['candidate.' + name], torch),
                                                          tensor_view(proofs['native.' + name], torch))
    all_finite = {name: finite(value, torch) for name, value in proofs.items()}
    proof_file = output / 'paired-mul-operation.safetensors'
    save_file(proofs, str(proof_file))
    proof_metadata = {name: {'shape': SHAPE, 'dtype': 'BF16', 'elements': math.prod(SHAPE),
                            'payload_sha256': tensor_sha(value, torch), 'finite': all_finite[name]}
                      for name, value in proofs.items()}
    artifacts = {str(path.relative_to(output)): {'sha256': sha(path), 'bytes': path.stat().st_size}
                 for path in sorted(cache.rglob('*')) if path.is_file()}
    ptx = {str(path.relative_to(output)): {'sha256': sha(path),
           'FP32_multiply_instruction_count': len(re.findall(r'\bmul(?:\.[a-z0-9]+)*\.f32\b', path.read_text())),
           'BF16_RNE_conversion_present': 'cvt.rn.bf16' in path.read_text()}
           for path in sorted(cache.rglob('*.ptx'))}
    require(ptx and any(path.endswith('.cubin') for path in artifacts), 'Compiled PTX and cubin evidence required')
    runtime = {'schema': 'e2b_paired_mul_operation_runtime_v1', 'completed': True,
        'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__), 'source_sha256': plan['source_sha256'],
        'capture_admission': plan['capture_admission'], 'fixture': plan['fixture'],
        'physical_GPU': plan['resources']['physical_GPU'], 'visible_UUID': os.environ['CUDA_VISIBLE_DEVICES'],
        'actual_CUDA_UUID': actual_uuid, 'GPU_capability': list(torch.cuda.get_device_capability(0)), 'logical_device': 0,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'torch_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(), 'torch_version': str(torch.__version__),
        'torch_commit': torch.version.git_version, 'triton_version': str(triton.__version__),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'peak_allocated_GPU_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_GPU_bytes': torch.cuda.max_memory_reserved(),
        'loaded_original_tensors': list(LOADED), 'loaded_G_or_Z': False,
        'original_input_metadata': source_metadata, 'input_packing': packing,
        'native_output_strides': native_output_strides, 'candidate_output_strides': candidate_output_strides,
        'JIT_artifacts': artifacts, 'PTX_instruction_diagnostics': ptx,
        'full_model_loads': 0, 'training_calls': 0, 'optimizer_calls': 0, 'performance_timing_calls': 0,
        'kernel_integrations': 0, 'automatic_promotion': False}
    require(runtime['wall_seconds'] <= 110 and runtime['peak_RSS_bytes'] <= 4 * 1024**3
            and max(runtime['peak_allocated_GPU_bytes'], runtime['peak_reserved_GPU_bytes']) <= 1.5 * 1024**3,
            'Operation resource cap exceeded')
    (output / 'paired-mul-operation-runtime.json').write_text(json.dumps(runtime, indent=2, allow_nan=False) + '\n')
    passed = all(checks.values()) and all(all_finite.values())
    result = {'schema': 'e2b_paired_mul_operation_v1',
        'status': 'FULL_BF16_BYTES_EXACT_FINITE' if passed else 'FULL_BYTE_OR_FINITE_FAILURE_RETAINED',
        'comparison_policy': plan['comparison_policy'], 'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__),
        'capture_admission': plan['capture_admission'], 'fixture': plan['fixture'],
        'physical_GPU': runtime['physical_GPU'], 'GPU_capability': runtime['GPU_capability'],
        'full_comparisons': checks, 'finite': all_finite, 'all_required_operation_checks_pass': passed,
        'proof': {'path': str(proof_file.resolve()), 'sha256': sha(proof_file), 'tensors': proof_metadata},
        'runtime': {'path': str((output / 'paired-mul-operation-runtime.json').resolve()),
                    'sha256': sha(output / 'paired-mul-operation-runtime.json')},
        'independent_CPU_receipt_and_full_proof_readout_required': True,
        'performance_evidence': False, 'training_quality_evidence': False, 'automatic_promotion': False,
        'scope': 'Captured first narrow native-Norm compact/pointer incoming only; no wide MLP or current fused-Norm incoming identity claim.'}
    (output / 'paired-mul-operation.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': result['status'], 'automatic_promotion': False, 'output': str(output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0,
                          'tensor_payload_reads': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.output, 'Declare admitted plan and fresh output')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Paired multiply worker wall cap')))
    signal.alarm(110)
    plan = read(args.plan)
    admission = admitted(plan)  # No framework, candidate, output, or tensor engine before admission.
    run(plan, args.plan, args.output, admission, began)
    signal.alarm(0)


if __name__ == '__main__':
    main()
