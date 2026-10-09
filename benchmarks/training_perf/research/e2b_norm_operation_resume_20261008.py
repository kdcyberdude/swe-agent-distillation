"""Default-off original/fused RMSNorm operation export; no accuracy or timing verdict.

The separate CPU reader owns FP64 references and the frozen numerical gates.
This worker loads four admitted operand cases, never a model or optimizer.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location('_e2b_fused_norm_operation_candidate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_geometry(case, template):
    shape = case['shape']
    require(case['module'] == template['module'] and case['eps'] == 1e-6
            and case['with_scale'] is template['with_scale']
            and case['weight_requires_grad'] is False
            and case['dtype'] == 'torch.bfloat16'
            and case['incoming_observations'] == 1, 'Actual norm metadata differs')
    tokens = shape[1]
    expected = [tokens if dimension == 'T' else dimension for dimension in template['shape_template']]
    require(shape == expected and 7168 < tokens <= 8192 and shape[-1] == template['width'],
            'Retained norm shape differs')
    for name in ('stride', 'incoming_stride'):
        stride = case[name]
        require(len(stride) == len(shape) and all(type(x) is int and x >= 0 for x in stride),
                'Invalid norm stride')
        require(all(size == 1 or step == math.prod(shape[index + 1:])
                    for index, (size, step) in enumerate(zip(shape, stride))),
                'Only actual contiguous logical norm layouts are supported')
        storage = 1 + sum((size - 1) * step for size, step in zip(shape, stride))
        require(storage == math.prod(shape), 'Unbounded or overlapping norm storage')
    names = {case['module'] + '.' + suffix for suffix in ('X', 'Y', 'gY')}
    if case['with_scale']:
        names.add(case['module'] + '.W')
    require(set(case['tensors']) == names, 'Unexpected retained norm tensors')
    for name, tensor in case['tensors'].items():
        expected = [shape[-1]] if name.endswith('.W') else shape
        require(tensor['dtype'] == 'BF16' and tensor['shape'] == expected and tensor['finite'] is True,
                'Prototype requires actual finite BF16 operands; no weight cast is admitted')
    return tokens, math.prod(shape[:-1])


def admitted(plan):
    require(plan.get('dispatch_admitted') is True, 'Norm operation has no GPU dispatch admission')
    require(plan['schema'] == 'e2b_native_fused_norm_operation_plan_v1', 'Unknown operation plan')
    targets = {2: ('GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', [8, 9]),
               1: ('GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', [12, 0])}
    target = targets.get(plan['resources']['physical_GPU'])
    require(target is not None and (plan['uuid'], plan['GPU_capability']) == target,
            'Unsupported physical GPU/UUID/architecture tuple')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['uuid'], 'Exactly the admitted GPU UUID must be visible')
    require(plan['CPU_affinity_mode'] == 'inherit_queue_exact_two'
            and len(os.sched_getaffinity(0)) == 2, 'Exactly two inherited queue CPU cores required')
    require(plan['resources'] == {'physical_GPU': plan['resources']['physical_GPU'], 'max_GPU_GiB': 4, 'max_allocator_GiB': 3,
            'CPU_threads': 2, 'RAM_GiB': 4, 'external_timeout_seconds': 120,
            'worker_timeout_seconds': 110}, 'Resource contract differs')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned source/admission changed: ' + path)
    require(sha(__file__) == plan['worker_sha256'], 'Worker differs from frozen source')
    policy = read(plan['policy'])
    require(sha(plan['policy']) == plan['policy_sha256']
            and policy['prospective_accuracy_policy'] == plan['prospective_accuracy_policy'],
            'Frozen FP64 policy differs')
    require(plan['supplementary_cohorts'] == {'scope': 'separate_per_case_output',
            'largest_absolute_disagreement_coordinates': 32, 'largest_row_disagreement_RMSE': 32,
            'maximum_new_rows_per_case_output': 64, 'maximum_assessed_elements_per_output': 277504,
            'initial_cohort_RMS_and_verdict_unchanged': True}, 'Supplementary output cohorts differ')
    admission = read(plan['capture_admission'])
    require(sha(plan['capture_admission']) == plan['capture_admission_sha256']
            and admission['schema'] == 'e2b_actual_norm_capture_readout_v1'
            and admission['status'] == 'NATIVE_NORM_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
            and admission['capture'] == plan['capture_job']
            and admission['captured_rank'] == 2 and admission['captured_update'] == 1
            and admission['native_gX_retained'] is False and admission['automatic_promotion'] is False,
            'Original norm fixture has no exact source/trajectory admission')
    require(len(admission['cases']) == len(plan['cases']) == 4, 'Exactly four cases required')
    for observed, template in zip(admission['cases'], plan['cases']):
        checked_geometry(observed, template)
        require(observed == template['admitted_metadata'], 'Pinned actual module metadata differs')
    fixture = Path(plan['capture_job']) / 'worker/rank2.norm-cases.safetensors'
    require(str(fixture) == plan['fixture'] and sha(fixture) == plan['fixture_sha256']
            == admission['fixture']['file_sha256'], 'Original norm fixture bytes differ')
    for path, digest in admission['evidence_sha256'].items():
        require(sha(path) == digest, 'Admitted capture evidence changed: ' + path)
    return admission


def tensor_sha(value):
    view = memoryview(value.contiguous().view(__import__('torch').uint8).numpy()).cast('B')
    digest = hashlib.sha256()
    for begin in range(0, len(view), 1 << 20):
        digest.update(view[begin:begin + (1 << 20)])
    return digest.hexdigest()


def run(plan, plan_path, output, admission):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Norm operation wall cap')))
    signal.alarm(plan['resources']['worker_timeout_seconds'])
    require(not output.exists(), 'Output must be a fresh directory')
    output.mkdir(parents=True)
    cache = output / 'triton-cache'
    os.environ['TRITON_CACHE_DIR'] = str(cache)
    os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '2'
    sources = output / 'sources'
    sources.mkdir()
    for path, digest in plan['source_sha256'].items():
        target = sources / digest
        if not target.exists():
            target.write_bytes(Path(path).read_bytes())
    (output / 'executed-plan.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n')
    import torch
    import triton
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    require(str(torch.__version__) == plan['native_versions']['torch']
            and sys.modules['transformers'].__version__ == plan['native_versions']['transformers'],
            'Captured native framework versions differ')
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    require(torch.cuda.device_count() == 1 and list(torch.cuda.get_device_capability(0)) == plan['GPU_capability'],
            'Only the admitted single architecture/board is supported')
    torch.cuda.set_per_process_memory_fraction(3 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    candidate = load(plan['candidate'])
    cases = []
    with safe_open(plan['fixture'], framework='pt', device='cpu') as retained:
        for index, (template, observed) in enumerate(zip(plan['cases'], admission['cases'])):
            module_name, shape = observed['module'], observed['shape']
            tokens, rows = checked_geometry(observed, template)
            cpu = {suffix: retained.get_tensor(module_name + '.' + suffix) for suffix in ('X', 'Y', 'gY')}
            if observed['with_scale']:
                cpu['W'] = retained.get_tensor(module_name + '.W')
            for suffix, value in cpu.items():
                require(value.dtype == torch.bfloat16 and tensor_sha(value)
                        == observed['tensors'][module_name + '.' + suffix]['payload_sha256'],
                        'Loaded represented operand differs')
            value = torch.empty_strided(shape, observed['stride'], dtype=torch.bfloat16, device='cuda')
            incoming = torch.empty_strided(shape, observed['incoming_stride'], dtype=torch.bfloat16, device='cuda')
            value.copy_(cpu['X']); incoming.copy_(cpu['gY'])
            value.requires_grad_(True)
            weight = cpu['W'].to('cuda') if observed['with_scale'] else None
            operand_hashes = {'X': tensor_sha(value.detach().cpu()), 'gY': tensor_sha(incoming.cpu())}
            if weight is not None:
                operand_hashes['W'] = tensor_sha(weight.cpu())
            require(all(digest == observed['tensors'][module_name + '.' + name]['payload_sha256']
                        for name, digest in operand_hashes.items()), 'GPU represented operands differ')
            original = Gemma4RMSNorm(shape[-1], eps=observed['eps'], with_scale=observed['with_scale'])
            original = original.to(device='cuda', dtype=torch.bfloat16)
            if weight is not None:
                original.weight.requires_grad_(False)
                with torch.no_grad():
                    original.weight.copy_(weight)
                require(original.weight.dtype == torch.bfloat16 and not original.weight.requires_grad
                        and tensor_sha(original.weight.cpu()) == operand_hashes['W'], 'Native W copy differs')
            native_y = original(value)
            native_gx, = torch.autograd.grad(native_y, value, incoming)
            proofs = {'native.Y': native_y.detach().cpu().contiguous(),
                      'native.gX': native_gx.detach().cpu().contiguous()}
            del native_y, native_gx, original
            candidate_x = value.detach().contiguous()
            candidate_gy = incoming.contiguous()
            packing = {name: {'original_stride': list(raw.stride()), 'candidate_stride': list(packed.stride()),
                             'materialized': raw.data_ptr() != packed.data_ptr(),
                             'represented_bytes_exact': tensor_sha(packed.cpu()) == operand_hashes[name]}
                       for name, raw, packed in (('X', value.detach(), candidate_x),
                                                 ('gY', incoming, candidate_gy))}
            require(all(item['represented_bytes_exact'] for item in packing.values()), 'Candidate packing changes operands')
            with torch.no_grad():
                candidate_y, mean, rstd = candidate.forward(candidate_x, weight, observed['eps'])
                candidate_gx = candidate.backward(candidate_x, candidate_gy, weight, mean, rstd)
            require(candidate_y.shape == candidate_gx.shape == value.shape
                    and candidate_y.dtype == candidate_gx.dtype == torch.bfloat16
                    and mean.shape == rstd.shape == (rows,)
                    and mean.dtype == rstd.dtype == torch.float32, 'Candidate return contract differs')
            proofs.update({'candidate.Y': candidate_y.cpu().contiguous(),
                           'candidate.gX': candidate_gx.cpu().contiguous(),
                           'candidate.Mean': mean.cpu().contiguous(), 'candidate.Rstd': rstd.cpu().contiguous()})
            finite = {name: bool(torch.isfinite(array).all()) for name, array in proofs.items()}
            native_exact = torch.equal(proofs['native.Y'].view(torch.uint16), cpu['Y'].view(torch.uint16))
            path = output / (template['kind'] + '.norm-operation.safetensors')
            save_file(proofs, str(path))
            tensor_metadata = {name: {'shape': list(array.shape), 'dtype': 'BF16' if array.dtype == torch.bfloat16 else 'F32',
                                     'payload_sha256': tensor_sha(array), 'finite': finite[name]} for name, array in proofs.items()}
            cases.append({'case_index': index, 'kind': template['kind'], 'module': module_name,
                'shape': shape, 'tokens': tokens, 'rows': rows, 'width': shape[-1], 'eps': observed['eps'],
                'with_scale': observed['with_scale'], 'actual_weight_requires_grad': observed['weight_requires_grad'],
                'source_tensor_metadata': observed['tensors'], 'GPU_operand_payload_sha256': operand_hashes,
                'restored_X_stride': list(value.stride()), 'restored_gY_stride': list(incoming.stride()),
                'candidate_packing': packing, 'native_Y_equals_full_captured_Y_bytes': native_exact,
                'finite': finite, 'all_outputs_finite': all(finite.values()),
                'proof': {'path': str(path.resolve()), 'sha256': sha(path), 'tensors': tensor_metadata},
                'candidate_statistics': {'Mean': 'FP32 tl.sum(x*x)/actual_width + original_eps',
                    'Rstd': 'FP32 libdevice.rsqrt(Mean)', 'shape': [rows], 'dtype': 'F32',
                    'source_sha256': plan['source_sha256'][plan['candidate']]},
                'accuracy_verdict': 'UNMEASURED_SEPARATE_PRESPECIFIED_CPU_READER_REQUIRED'})
            del proofs, cpu, value, incoming, weight, candidate_x, candidate_gy, candidate_y, candidate_gx, mean, rstd
            torch.cuda.synchronize()
    cache_files = {str(path.relative_to(output)): {'sha256': sha(path), 'bytes': path.stat().st_size}
                   for path in sorted(cache.rglob('*')) if path.is_file()}
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    runtime = {'schema': 'e2b_native_fused_norm_runtime_v1', 'completed': True,
        'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__),
        'source_sha256': plan['source_sha256'], 'capture_admission_sha256': plan['capture_admission_sha256'],
        'fixture_sha256': plan['fixture_sha256'], 'visible_UUID': os.environ['CUDA_VISIBLE_DEVICES'],
        'physical_GPU': plan['resources']['physical_GPU'],
        'GPU_capability': list(torch.cuda.get_device_capability(0)), 'logical_device': 0,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'torch_threads': torch.get_num_threads(),
        'torch_version': str(torch.__version__), 'triton_version': str(triton.__version__),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'peak_allocated_GPU_bytes': peak_allocated, 'peak_reserved_GPU_bytes': peak_reserved,
        'cases_completed': len(cases), 'source_storage_offsets_and_pointer_alignment_unrecorded': True,
        'full_model_loads': 0, 'optimizer_calls': 0, 'training_calls': 0, 'performance_timing_calls': 0,
        'kernel_integrations': 0, 'automatic_promotion': False, 'JIT_artifacts': cache_files}
    require(runtime['wall_seconds'] <= 110 and runtime['peak_RSS_bytes'] <= 4 * 1024**3
            and max(peak_allocated, peak_reserved) <= 3 * 1024**3, 'Operation exceeds its resource bounds')
    runtime_path = output / 'norm-operation-runtime.json'
    runtime_path.write_text(json.dumps(runtime, indent=2, allow_nan=False) + '\n')
    result = {'schema': 'e2b_native_fused_norm_operation_v1',
        'status': 'OPERATION_OUTPUTS_EXPORTED_NO_ACCURACY_VERDICT' if all(case['all_outputs_finite'] for case in cases)
                  else 'NONFINITE_OPERATION_OUTPUTS_RETAINED',
        'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__),
        'capture_admission': plan['capture_admission'], 'capture_admission_sha256': plan['capture_admission_sha256'],
        'fixture': plan['fixture'], 'fixture_sha256': plan['fixture_sha256'],
        'policy_sha256': plan['policy_sha256'], 'supplementary_cohorts': plan['supplementary_cohorts'],
        'cases': cases, 'runtime': {'path': str(runtime_path.resolve()), 'sha256': sha(runtime_path)},
        'native_and_candidate_accuracy': 'UNMEASURED', 'performance_evidence': False,
        'training_quality_evidence': False, 'automatic_promotion': False,
        'fixture_scope':'Captured selected pointer QK/dP with original dense backward incoming gY; exact incoming identity for later combined compact configuration is not claimed.'}
    (output / 'norm-operation.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    signal.alarm(0)
    print(json.dumps({'status': result['status'], 'cases': len(cases), 'output': str(output),
                      'wall_seconds': runtime['wall_seconds'], 'automatic_promotion': False}))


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
    plan = read(args.plan)
    admission = admitted(plan)  # Before framework/candidate import, payload loading or output creation.
    run(plan, args.plan, args.output, admission)


if __name__ == '__main__':
    main()
