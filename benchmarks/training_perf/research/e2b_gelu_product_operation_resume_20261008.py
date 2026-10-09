"""Default-off retained full-byte GELU(tanh)+product forward screen.

This has no autograd, model, speed or quality qualification. It preserves the
native BF16 activation boundary and exports full outputs plus compiler evidence.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

from e2b_paired_mul_operation_resume_20261008 import (
    ARRAYS, SHAPE, checked_metadata, exact_bytes, finite, read, require, sha, tensor_sha, tensor_view)

UUID = 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c'
RESOURCES = {'physical_GPU': 4, 'max_GPU_GiB': 3, 'max_allocator_GiB': 2.5,
    'CPU_threads': 2, 'torch_threads': 1, 'RAM_GiB': 8,
    'worker_timeout_seconds': 170, 'external_timeout_seconds': 180}
POLICY = 'ALL_FULL_BF16_A_AND_Z_BYTES_EXACT_FINITE_NO_TOLERANCE'


def admitted(plan):
    require(plan['schema'] == 'e2b_gelu_product_forward_plan_v1' and plan['dispatch_admitted'] is True,
            'Explicit root GPU admission is required before framework/fixture loads')
    require(plan['uuid'] == UUID and plan['GPU_capability'] == [8, 9] and plan['resources'] == RESOURCES,
            'Original physicalGPU4/SM89/resource scope differs')
    require(plan['comparison_policy'] == POLICY and plan['automatic_promotion'] is False
            and plan['forward_only'] is True and plan['performance_evidence'] is False,
            'Full-byte/forward-only provisional contract changed')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 2,
            'Exactly one admitted UUID and two inherited queue cores required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned worker/kernel/primary source changed: ' + path)
    require(plan['source_sha256'][str(Path(__file__).resolve())] == plan['worker_sha256'] == sha(__file__),
            'Operation worker pin changed')
    link = plan['capture_admission']
    require(sha(link['path']) == link['sha256'], 'Original capture admission bytes changed')
    capture = read(link['path'])
    require(capture['status'] == 'NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
            and capture['capture'] == plan['capture_job'] and capture['automatic_promotion'] is False
            and capture['candidate_arithmetic_qualified'] is False,
            'Source/trajectory qualified native capture required; no arithmetic inheritance')
    checked_metadata(capture['case'], capture['fixture']['tensors'])
    require(capture['case']['activation'] == 'gelu_pytorch_tanh'
            and capture['case']['multiply_scale'] == 1., 'Original GELU(tanh)/unscaled product source contract differs')
    fixture = capture['fixture']
    require(plan['fixture'] == {'path': fixture['path'], 'sha256': fixture['file_sha256'],
        'header_sha256': fixture['header_sha256']} and fixture['bytes'] <= 2**30
        and fixture['path'] == str(Path(plan['capture_job']) / 'worker/rank2.mlp-mul.safetensors'),
        'Original represented fixture identity/extent changed')
    for path, digest in capture['evidence_sha256'].items():
        require(sha(path) == digest, 'Original capture source/trajectory evidence changed: ' + path)
    require(sha(fixture['path']) == fixture['file_sha256'], 'Full original fixture bytes changed')
    with Path(fixture['path']).open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        require(0 < length <= 2**20, 'Bounded original safetensor header required')
        header = stream.read(length)
    require(hashlib.sha256(header).hexdigest() == fixture['header_sha256'], 'Original header changed')
    return capture


def native_forward(torch, gate, up):
    activation = torch.nn.functional.gelu(gate, approximate='tanh')
    return activation, activation * up


def run(plan, plan_path, output, capture, began):
    require(not output.exists(), 'Fresh operation output directory required')
    output.mkdir(parents=True)
    (output / 'sources').mkdir()
    os.environ['TRITON_CACHE_DIR'] = str(output / 'triton-cache')
    for path, digest in plan['source_sha256'].items():
        target = output / 'sources' / digest
        if not target.exists():
            target.write_bytes(Path(path).read_bytes())
    (output / 'executed-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    from e2b_actor_density_v1 import inherited_leases
    leases = inherited_leases((4,))
    import torch
    import triton
    from safetensors import safe_open
    from safetensors.torch import save_file
    require(torch.version.git_version == plan['torch_commit'] and str(torch.__version__) == plan['torch_version'],
            'Installed native Torch implementation changed')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    properties = torch.cuda.get_device_properties(0)
    actual_uuid = str(properties.uuid)
    require(torch.cuda.device_count() == 1 and list(torch.cuda.get_device_capability(0)) == [8, 9]
            and actual_uuid.removeprefix('GPU-').lower() == UUID.removeprefix('GPU-').lower(),
            'Actual CUDA device differs from admitted physicalGPU4')
    torch.cuda.set_per_process_memory_fraction(2.5 * 2**30 / properties.total_memory)
    torch.cuda.reset_peak_memory_stats()
    spec = importlib.util.spec_from_file_location('_e2b_gelu_product_candidate', plan['candidate'])
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    with safe_open(plan['fixture']['path'], framework='pt', device='cpu') as retained:
        require(set(retained.keys()) == ARRAYS, 'Original seven-array fixture keys differ')
        cpu = {name: retained.get_tensor(name) for name in ('G', 'U', 'A', 'Z')}
    for name, value in cpu.items():
        require(value.dtype == torch.bfloat16 and list(value.shape) == SHAPE and finite(value, torch)
                and tensor_sha(value, torch) == capture['fixture']['tensors'][name]['payload_sha256'],
                'Original represented input/activation/product differs: ' + name)
    gpu = {}
    for name in ('G', 'U'):
        metadata = capture['case']['original_tensor_metadata'][name]
        gpu[name] = torch.empty_strided(SHAPE, metadata['stride'], dtype=torch.bfloat16, device='cuda')
        gpu[name].copy_(cpu[name])
        require(list(gpu[name].stride()) == metadata['stride']
                and tensor_sha(gpu[name].cpu(), torch) == capture['fixture']['tensors'][name]['payload_sha256'],
                'Original actual layout/represented GPU copy differs')
    packed = {name: value.contiguous() for name, value in gpu.items()}
    packing = {name: {'original_stride': list(gpu[name].stride()), 'packed_stride': list(value.stride()),
        'materialized': value.data_ptr() != gpu[name].data_ptr(),
        'represented_bytes_exact': tensor_sha(value.cpu(), torch) == capture['fixture']['tensors'][name]['payload_sha256']}
        for name, value in packed.items()}
    require(all(value['represented_bytes_exact'] for value in packing.values()), 'Packing changed inputs')
    with torch.no_grad():
        native = native_forward(torch, gpu['G'], gpu['U'])
        actual = {'native.' + name: value.cpu().contiguous() for name, value in zip(('A', 'Z'), native)}
        del native
        fused = candidate.forward(packed['G'], packed['U'])
        require(len(fused) == 2 and all(value.dtype == torch.bfloat16 and list(value.shape) == SHAPE for value in fused),
                'Candidate must return both original-shaped BF16 activation and product')
        actual.update({'candidate.' + name: value.cpu().contiguous() for name, value in zip(('A', 'Z'), fused)})
        del fused
    torch.cuda.synchronize()
    comparisons = {arm + '.' + name + '_vs_captured': exact_bytes(tensor_view(actual[arm + '.' + name], torch), tensor_view(cpu[name], torch))
        for arm in ('native', 'candidate') for name in ('A', 'Z')}
    comparisons.update({'candidate_vs_native.' + name: exact_bytes(tensor_view(actual['candidate.' + name], torch),
        tensor_view(actual['native.' + name], torch)) for name in ('A', 'Z')})
    finiteness = {name: finite(value, torch) for name, value in actual.items()}
    proof = output / 'gelu-product-operation.safetensors'
    save_file(actual, str(proof))
    tensors = {name: {'shape': SHAPE, 'dtype': 'BF16', 'elements': 48488448,
        'payload_sha256': tensor_sha(value, torch), 'finite': finiteness[name]} for name, value in actual.items()}
    artifacts = {str(path.relative_to(output)): {'sha256': sha(path), 'bytes': path.stat().st_size}
        for path in sorted((output / 'triton-cache').rglob('*')) if path.is_file()}
    ptx = [path for path in artifacts if path.endswith('.ptx')]
    require(ptx and any(path.endswith('.cubin') for path in artifacts), 'Compiled PTX and cubin evidence required')
    runtime = {'schema': 'e2b_gelu_product_forward_runtime_v1', 'completed': True,
        'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__), 'source_sha256': plan['source_sha256'],
        'capture_admission': plan['capture_admission'], 'fixture': plan['fixture'],
        'physical_GPU': 4, 'visible_UUID': os.environ['CUDA_VISIBLE_DEVICES'], 'actual_CUDA_UUID': actual_uuid,
        'GPU_capability': [8, 9], 'CPU_affinity': sorted(os.sched_getaffinity(0)), 'inherited_leases': leases,
        'torch_threads': 1, 'torch_interop_threads': 1, 'torch_version': str(torch.__version__),
        'torch_commit': torch.version.git_version, 'triton_version': str(triton.__version__),
        'loaded_tensors': ['G', 'U', 'A', 'Z'], 'packing': packing,
        'candidate_intermediate_boundary': 'FP32 GELU -> BF16 A -> FP32 represented A times U -> BF16 Z',
        'JIT_artifacts': artifacts, 'PTX_paths': ptx,
        'compiled_native_instruction_identity_proven': False,
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'peak_allocated_GPU_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_GPU_bytes': torch.cuda.max_memory_reserved(),
        'forward_only': True, 'backward_calls': 0, 'model_loads': 0, 'timing_calls': 0, 'automatic_promotion': False}
    require(runtime['wall_seconds'] <= 170 and runtime['peak_RSS_bytes'] <= 8 * 2**30
            and max(runtime['peak_allocated_GPU_bytes'], runtime['peak_reserved_GPU_bytes']) <= 2.5 * 2**30,
            'Original operation resource bound exceeded')
    runtime_path = output / 'gelu-product-runtime.json'
    runtime_path.write_text(json.dumps(runtime, indent=2, allow_nan=False) + '\n')
    passed = all(comparisons.values()) and all(finiteness.values())
    result = {'schema': 'e2b_gelu_product_forward_operation_v1',
        'status': 'FULL_A_Z_BF16_BYTES_EXACT_FINITE' if passed else 'FULL_BYTE_OR_FINITE_FAILURE_RETAINED',
        'comparison_policy': POLICY, 'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__),
        'capture_admission': plan['capture_admission'], 'fixture': plan['fixture'],
        'full_comparisons': comparisons, 'finite': finiteness, 'all_required_operation_checks_pass': passed,
        'proof': {'path': str(proof), 'sha256': sha(proof), 'tensors': tensors},
        'runtime': {'path': str(runtime_path), 'sha256': sha(runtime_path)},
        'independent_CPU_full_proof_and_compiler_review_required': True,
        'performance_evidence': False, 'autograd_qualified': False, 'training_quality_evidence': False,
        'automatic_promotion': False,
        'scope': 'Only admitted native narrow retained G/U, both A and Z returned with BF16 A boundary. Compiler contraction/tanh lowering must be assessed; no full-training or speed claim.'}
    (output / 'gelu-product-operation.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': result['status'], 'automatic_promotion': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'framework_imports': 0,
            'fixture_payload_reads': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.output, 'Root admitted plan and fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('GELU operation170s bound')))
    signal.alarm(170)
    plan = read(args.plan)
    capture = admitted(plan)
    run(plan, args.plan, args.output, capture, began)
    signal.alarm(0)


if __name__ == '__main__':
    main()
