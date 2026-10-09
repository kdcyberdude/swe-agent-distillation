"""Default-off independent full-byte GELU/product and compiler-boundary readout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time

from e2b_paired_mul_operation_readout_v2_resume_20261008 import ORIGINAL, scan
from e2b_gelu_product_operation_resume_20261008 import POLICY, RESOURCES, SHAPE, UUID, read, require, sha

OUTPUTS = {'native.A', 'native.Z', 'candidate.A', 'candidate.Z'}


def ir_boundary(source):
    """Require actual compiled TTIR A16 to feed both A store and Z product.

    This is intermediate compiler evidence, not final native/PTX identity.
    Unsupported SSA forms fail closed rather than guessing a register relation.
    """
    require(len(source) <= 2**20, 'Bounded compiled TTIR required')
    signatures = list(re.finditer(r'(?m)^\s*tt\.func(?:\s+\w+)*\s+@_forward\s*\(', source))
    require(len(signatures) == 1, 'Unique compiled _forward signature required')
    start, depth = signatures[0].end(), 1
    end = start
    while end < len(source) and depth:
        depth += int(source[end] == '(') - int(source[end] == ')')
        end += 1
    require(depth == 0, 'Incomplete compiled function signature')
    header = source[start:end - 1]
    token = r'%[A-Za-z_0-9]+'
    args = re.findall('(' + token + r')\s*:\s*!tt\.ptr<bf16>', header)
    all_args = re.findall('(' + token + r')\s*:', header)
    require(len(args) == len(set(args)) == 4 and all_args == args,
            'Exactly four ordered BF16 pointer arguments required')
    gate_arg, up_arg, activation_arg, product_arg = args
    definitions, stores = {}, []
    for line in source.splitlines():
        match = re.match(r'\s*(' + token + r')\s*=\s*(.+)', line)
        if match:
            require(match[1] not in definitions, 'Duplicate TTIR SSA definition')
            definitions[match[1]] = match[2]
        store = re.search(r'\btt.store\s+(' + token + r'),\s*(' + token + r')', line)
        if store:
            stores.append((store[1], store[2]))
    def dependencies(value, seen=None):
        seen = set() if seen is None else seen
        if value in seen:
            return seen
        require(len(seen) < 10000, 'TTIR dependency bound exceeded')
        seen.add(value)
        for operand in re.findall(token, definitions.get(value, '')):
            dependencies(operand, seen)
        return seen
    activation_stores = [(pointer, value) for pointer, value in stores if activation_arg in dependencies(pointer)]
    product_stores = [(pointer, value) for pointer, value in stores if product_arg in dependencies(pointer)]
    require(len(activation_stores) == len(product_stores) == 1, 'Unique ordered A/Z output pointers required')
    activation, product = activation_stores[0][1], product_stores[0][1]
    require('arith.truncf' in definitions.get(activation, '') and re.search(r'f32[^\n]*\bto\b[^\n]*bf16', definitions[activation]),
            'Compiled A store must consume explicit FP32-to-BF16 activation')
    product_dependencies = dependencies(product)
    require(activation in product_dependencies and up_arg in product_dependencies,
            'Compiled Z must depend on rounded A and original U')
    multiplications = [value for value in product_dependencies if 'arith.mulf' in definitions.get(value, '')
        and activation in dependencies(value) and up_arg in dependencies(value)]
    require(multiplications, 'Compiled product must multiply rounded activation and up operand')
    return {'ordered_BF16_pointer_arguments': args, 'activation_BF16_SSA': activation, 'product_store_SSA': product,
        'rounded_activation_product_dependencies': sorted(multiplications),
        'scope': 'Actual TTIR intermediate activation dependency only; final native/PTX instruction identity is not asserted.'}


def admit(plan):
    binding = plan['operation']
    job = Path(binding['job']).resolve()
    for name in ('manifest', 'admitted_plan', 'preparation'):
        require(sha(binding[name]['path']) == binding[name]['sha256'], 'Frozen GPU launch contract changed')
    actual, launch, receipt = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(job / 'job.json') == launch['job_sha256'] == binding['manifest']['sha256']
            and actual == read(binding['manifest']['path']) and actual['label'] == job.name == receipt['label'],
            'Exact queued GELU manifest differs')
    command = [arg.replace('{output}', str(job / 'worker')) for arg in actual['command']]
    require(command == launch['command'] == receipt['command'] and actual['source_sha256'] == launch['source_sha256']
            and actual['decision'] == launch['decision'] == receipt['decision'], 'Actual argv/source/decision differs')
    require(actual['gpus'] == launch['gpus'] == receipt['gpus'] == [4] and launch['uuids'] == [UUID]
            and len(launch['cores']) == len(set(launch['cores'])) == 2
            and launch['environment']['CUDA_VISIBLE_DEVICES'] == UUID, 'One physicalGPU4/two inherited CPU allocation differs')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 180,
            'Original180s completion/resource cost gate failed')
    for digest in set(actual['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived GELU source changed')
    digest = binding['admitted_plan']['sha256']
    require(actual['source_sha256'][binding['admitted_plan']['path']] == digest, 'Actual archived plan pin differs')
    executed = read(job / 'sources' / digest)
    prep = read(binding['preparation']['path'])
    require(executed['dispatch_admitted'] is True and executed['default_off'] is False and prep['dispatch_admitted'] is False,
            'GPU defaultoff/root admission contract differs')
    for key, value in prep.items():
        if key not in ('dispatch_admitted', 'default_off', 'source_sha256'):
            require(executed[key] == value, 'Protected GPU preparation differs: ' + key)
    require(set(executed) - set(prep) == {'root_source_admission'} and executed['root_source_admission'] == plan['root_admission']
            and all(executed['source_sha256'].get(name) == value for name, value in prep['source_sha256'].items())
            and actual['source_sha256'] == {**executed['source_sha256'], binding['admitted_plan']['path']: digest},
            'Exact root metadata/source closure differs')
    require(executed['resources'] == RESOURCES and executed['comparison_policy'] == POLICY
            and actual['cpu_threads'] == 2 and actual['worker_threads'] == 1 and actual['max_ram_gib'] == 8
            and actual['timeout_seconds'] == 180 and actual['max_gpu_memory_mib'] == {'4': 3072}, 'Original resources/policy changed')
    worker = job / 'worker'
    runtime, result = [read(worker / name) for name in ('gelu-product-runtime.json', 'gelu-product-operation.json')]
    require(runtime['schema'] == 'e2b_gelu_product_forward_runtime_v1' and runtime['completed'] is True
            and result['schema'] == 'e2b_gelu_product_forward_operation_v1'
            and runtime['plan_sha256'] == result['plan_sha256'] == digest
            and runtime['worker_sha256'] == result['worker_sha256'] == executed['worker_sha256']
            and runtime['source_sha256'] == executed['source_sha256'], 'Actual source/runtime result witness differs')
    require(runtime['physical_GPU'] == 4 and runtime['visible_UUID'] == UUID
            and runtime['actual_CUDA_UUID'].removeprefix('GPU-').lower() == UUID.removeprefix('GPU-').lower()
            and runtime['GPU_capability'] == [8, 9] and runtime['CPU_affinity'] == launch['cores']
            and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
            and runtime['torch_commit'] == executed['torch_commit'] and runtime['torch_version'] == executed['torch_version'],
            'Actual physical architecture/CPU/native implementation differs')
    require(runtime['wall_seconds'] <= 170 and runtime['peak_RSS_bytes'] <= 8 * 2**30
            and max(runtime['peak_allocated_GPU_bytes'], runtime['peak_reserved_GPU_bytes']) <= 2.5 * 2**30
            and runtime['forward_only'] is True and runtime['loaded_tensors'] == ['G', 'U', 'A', 'Z']
            and all(runtime[key] == 0 for key in ('backward_calls', 'model_loads', 'timing_calls'))
            and runtime['automatic_promotion'] is False, 'Actual forward-only/resource scope differs')
    require(runtime['capture_admission'] == result['capture_admission'] == executed['capture_admission']
            and runtime['fixture'] == result['fixture'] == executed['fixture'], 'Original represented input scope differs')
    require(len(runtime['inherited_leases']) == len(set(runtime['inherited_leases'])) == 2
            and all(type(fd) is int and fd >= 3 for fd in runtime['inherited_leases']),
            'Source-bound inherited shared-lab/exclusive-GPU lease witnesses missing')
    for name, value in executed['source_sha256'].items():
        require(sha(worker / 'sources' / value) == value, 'Worker imported source snapshot differs: ' + name)
    require(sha(worker / 'gelu-product-runtime.json') == result['runtime']['sha256'], 'Runtime result pin differs')
    return job, executed, runtime, result, receipt


def analyze(plan):
    job, executed, runtime, result, receipt = admit(plan)
    worker = job / 'worker'
    cache = worker / 'triton-cache'
    require(not any(path.is_symlink() for path in cache.rglob('*')), 'Compiled artifact symlink rejected')
    artifacts = {str(path.relative_to(worker)): {'sha256': sha(path), 'bytes': path.stat().st_size}
        for path in sorted(cache.rglob('*')) if path.is_file()}
    require(artifacts == runtime['JIT_artifacts'] and any(name.endswith('.cubin') for name in artifacts),
            'Actual compiled artifact closure differs')
    boundaries, ptx = {}, {}
    for name, metadata in artifacts.items():
        require(metadata['bytes'] <= 64 * 2**20, 'Compiled artifact cap exceeded')
        if name.endswith('.ttir'):
            boundaries[name] = ir_boundary((worker / name).read_text())
        if name.endswith('.ptx'):
            text = (worker / name).read_text()
            require(re.search(r'\.target\s+sm_89\b', text), 'Actual PTX architecture differs')
            ptx[name] = {'sha256': metadata['sha256'], 'BF16_RNE_conversion_present': 'cvt.rn.bf16' in text,
                'packed_BF16_arithmetic_present': '.bf16x2' in text, 'final_native_instruction_identity_proven': False}
    require(boundaries and ptx and sorted(ptx) == sorted(runtime['PTX_paths']), 'Compiled TTIR boundary/PTX evidence absent')
    capture_pin = executed['capture_admission']
    require(sha(capture_pin['path']) == capture_pin['sha256'], 'Native capture admission changed')
    capture = read(capture_pin['path'])
    for name in ('G', 'U'):
        packing = runtime['packing'][name]
        require(packing['original_stride'] == capture['case']['original_tensor_metadata'][name]['stride']
                and packing['packed_stride'] == [48488448, 6144, 1]
                and packing['represented_bytes_exact'] is True and type(packing['materialized']) is bool,
                'Actual original GPU input layout/packing witness differs')
    fixture = executed['fixture']
    require(sha(fixture['path']) == fixture['sha256'] == capture['fixture']['file_sha256'], 'Original full fixture changed')
    original = scan(fixture['path'], ORIGINAL, {'A', 'Z'})
    require(original['header_sha256'] == fixture['header_sha256'] == capture['fixture']['header_sha256'], 'Original header differs')
    for name, tensor in original['tensors'].items():
        require(tensor['payload_sha256'] == capture['fixture']['tensors'][name]['payload_sha256'] and tensor['finite'],
                'Original A/Z finite represented bytes differ')
    proof = worker / 'gelu-product-operation.safetensors'
    require(str(proof) == result['proof']['path'] and sha(proof) == result['proof']['sha256'], 'Actual full output proof changed')
    outputs = scan(proof, OUTPUTS, OUTPUTS)
    require(set(result['proof']['tensors']) == OUTPUTS, 'Worker full output metadata coverage differs')
    for name, tensor in outputs['tensors'].items():
        require({key: tensor[key] for key in ('shape', 'dtype', 'elements', 'payload_sha256', 'finite')}
                == result['proof']['tensors'][name], 'Actual full output header/hash/finite metadata differs')
    comparisons = {arm + '.' + name + '_vs_captured': outputs['tensors'][arm + '.' + name]['payload_sha256'] == original['tensors'][name]['payload_sha256']
        for arm in ('native', 'candidate') for name in ('A', 'Z')}
    comparisons.update({'candidate_vs_native.' + name: outputs['tensors']['candidate.' + name]['payload_sha256']
        == outputs['tensors']['native.' + name]['payload_sha256'] for name in ('A', 'Z')})
    finiteness = {name: tensor['finite'] for name, tensor in outputs['tensors'].items()}
    require(comparisons == result['full_comparisons'] and finiteness == result['finite'], 'Full-byte/finite worker verdict differs')
    passed = all(comparisons.values()) and all(finiteness.values())
    require(result['all_required_operation_checks_pass'] == passed and result['comparison_policy'] == POLICY
            and result['status'] == ('FULL_A_Z_BF16_BYTES_EXACT_FINITE' if passed else 'FULL_BYTE_OR_FINITE_FAILURE_RETAINED')
            and result['independent_CPU_full_proof_and_compiler_review_required'] is True
            and all(result[key] is False for key in ('performance_evidence', 'autograd_qualified', 'training_quality_evidence', 'automatic_promotion')),
            'Worker whole-output status/scope differs')
    return {'schema': 'e2b_gelu_product_independent_operation_readout_v1',
        'status': 'FULL_A_Z_BYTES_EXACT_RETAINED_SCOPE' if passed else 'FULL_BYTE_OR_FINITE_FAILURE_RETAINED',
        'job': str(job), 'all_required_operation_checks_pass': passed, 'full_comparisons': comparisons, 'finite': finiteness,
        'original': original, 'outputs': outputs, 'compiled_TTIR_activation_boundary': boundaries, 'PTX_diagnostics': ptx,
        'source_plan_sha256': plan['operation']['admitted_plan']['sha256'], 'queue_seconds': receipt['wall_seconds'],
        'independently_compared_elements_per_output': 48488448, 'native_final_instruction_identity_proven': False,
        'same_retained_inputs_only': True, 'autograd_qualified': False, 'performance_qualified': False,
        'imported_source_limitation': plan['imported_source_limitation'],
        'lease_evidence_scope': 'Actual runtime exports two held descriptor numbers and physical GPU4/UUID only. Path/flock exclusion checks are source-bound to the reviewed inherited_leases routine; no actual worker FD-to-path map or omitted-helper archive is fabricated.',
        'helper_source_attestation': plan.get('helper_source_attestation'),
        'training_quality_qualified': False, 'automatic_promotion': False,
        'limits': ['Only actual retained G/U narrow forward outputs. No tolerance, sampling or backward/reference reconstruction.',
            'Actual compiled TTIR BF16 dependency is checked, PTX/cubin hashes retained. Final native instruction correspondence is not inferred from mnemonic counts.',
            'No component speed, training integration or quality promotion from this arithmetic screen.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'actual_output_reads': 0}))
        return
    require(args.plan and args.output, 'Explicit admitted CPU plan and fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('GELU CPU120s bound')))
    signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    plan = read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['schema'] == 'e2b_gelu_product_CPU_readout_plan_v1', 'Default-off CPU root admission required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'CPU readout/helper source changed')
    report = analyze(plan)
    report['CPU'] = {'seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'framework_imports': 0, 'reader_sha256': sha(__file__)}
    require('torch' not in sys.modules and 'triton' not in sys.modules, 'CPU readout imported a framework/compiler')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps({'status': report['status'], 'all_required_operation_checks_pass': report['all_required_operation_checks_pass'], 'automatic_promotion': False}))


if __name__ == '__main__':
    main()
