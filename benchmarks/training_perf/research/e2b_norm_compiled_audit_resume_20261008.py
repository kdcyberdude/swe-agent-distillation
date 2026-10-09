"""CPU-only retained norm JIT audit and logical-traffic engineering model."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
JOBS = HERE.parents[1] / 'results/training_perf/gpu_queue/jobs'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def audit(label):
    path = JOBS / label
    runtime = read(path / 'worker/norm-operation-runtime.json')
    plan = read(path / 'worker/executed-plan.json')
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    assert receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and not receipt['timed_out']
    assert 0 < receipt['wall_seconds'] <= 120 and not receipt.get('resource_violation')
    assert sha(path / 'job.json') == launch['job_sha256']
    assert runtime['completed'] and runtime['plan_sha256'] == job['source_sha256'][job['command'][job['command'].index('--plan') + 1]]
    assert runtime['visible_UUID'] == plan['uuid'] and runtime['GPU_capability'] == plan['GPU_capability']
    assert runtime['physical_GPU'] == plan['resources']['physical_GPU']
    assert launch['uuids'] == [plan['uuid']] and launch['gpus'] == [runtime['physical_GPU']]
    assert runtime['source_sha256'] == plan['source_sha256']
    for name, digest in job['source_sha256'].items():
        assert sha(path / 'sources' / digest) == digest
    for name, digest in plan['source_sha256'].items():
        assert sha(path / 'worker/sources' / digest) == digest
    artifacts, kernels = {}, []
    for relative, spec in runtime['JIT_artifacts'].items():
        artifact = (path / 'worker' / relative).resolve()
        assert artifact.is_relative_to((path / 'worker').resolve())
        assert artifact.stat().st_size == spec['bytes'] and sha(artifact) == spec['sha256']
        artifacts[relative] = dict(spec)
        if not relative.endswith('.cubin'):
            continue
        metadata_path = artifact.with_suffix('.json')
        metadata = read(metadata_path)
        ptx_path, ir_path = artifact.with_suffix('.ptx'), artifact.with_suffix('.ttir')
        ptx, ir = ptx_path.read_text(), ir_path.read_text()
        width, block = map(int, re.search(r'%valid = arith.constant dense<(\d+)> : tensor<(\d+)xi32>', ir).groups())
        scaled = bool(re.search(r'%weight\w* = tt.load', ir))
        phase = artifact.stem.removeprefix('_')
        assert phase in ('forward', 'backward') and width in (256, 512, 1536)
        assert block == 1 << (width - 1).bit_length()
        assert metadata['target']['arch'] == runtime['GPU_capability'][0] * 10 + runtime['GPU_capability'][1]
        assert metadata['num_warps'] == 4 and metadata['num_ctas'] == 1 and metadata['enable_fp_fusion'] is False
        assert metadata['shared'] == 16
        signature = next(line.strip() for line in ir.splitlines() if 'tt.func public' in line)
        assert all(name + ': !tt.ptr<bf16>' in signature for name in (('%X', '%Y') if phase == 'forward' else ('%X', '%DY', '%DX')))
        assert all(name + ': !tt.ptr<f32>' in signature for name in ('%Mean', '%Rstd'))
        arithmetic = [line for line in ir.splitlines() if re.search(r'arith\.(addf|mulf)', line)]
        assert arithmetic and all('f32' in line and 'bf16' not in line for line in arithmetic)
        assert 'tt.reduce.return' in ir and all('f32' in line for line in ir.splitlines() if 'tt.reduce.return' in line)
        opcodes = Counter(re.findall(r'\b(?:cvt|ld|st|fma|mul|add|rsqrt|div|lg2|ex2|shfl|bar)\.[a-zA-Z0-9_.]+', ptx))
        assert opcodes['cvt.f32.bf16'] > 0 and opcodes['cvt.rn.bf16x2.f32'] > 0
        location, fma_locations, round_locations = None, Counter(), Counter()
        for line in ptx.splitlines():
            match = re.search(r'\.loc\s+(\d+)\s+(\d+)\s+(\d+)', line)
            if match:
                location = ','.join(match.groups())
            if 'fma.' in line:
                fma_locations[location] += 1
            if 'cvt.rn.bf16' in line:
                round_locations[location] += 1
        assert (fma_locations == {'1,47,40': 9}) if phase == 'backward' else not fma_locations
        command = ['/usr/local/cuda-13/bin/cuobjdump', '--dump-resource-usage', str(artifact)]
        resource_output = subprocess.run(command, text=True, capture_output=True, check=True, timeout=5).stdout.strip()
        physical_resources = dict((key, int(value)) for key, value in re.findall(r'\b(REG|STACK|SHARED|LOCAL):([0-9]+)', resource_output))
        assert physical_resources['STACK'] == physical_resources['LOCAL'] == 0
        kernels.append({'phase': phase, 'N': width, 'BLOCK': block, 'scaled': scaled,
            'case': next(case['kind'] for case in plan['cases'] if case['width'] == width and case['with_scale'] == scaled),
            'cache_directory': str(artifact.parent.relative_to(path / 'worker')),
            'metadata': {key: metadata[key] for key in ('target', 'name', 'num_warps', 'num_ctas', 'num_stages', 'enable_fp_fusion',
                'enable_reflect_ftz', 'extern_libs', 'shared', 'global_scratch_size', 'triton_version')},
            'ptx_version_target': re.findall(r'^\.(?:version|target|address_size).*', ptx, re.M),
            'typed_signature': signature, 'FP32_reduction_and_arithmetic_verified': True,
            'PTX_static_instruction_counts': dict(opcodes), 'fma_debug_locations': dict(fma_locations),
            'BF16_RNE_debug_locations': dict(round_locations), 'compiled_resources': physical_resources,
            'resource_tool_command': command, 'resource_tool_output': resource_output,
            'hashes': {str(file.relative_to(path / 'worker')): sha(file) for file in (artifact, metadata_path, ptx_path, ir_path)}})
    assert len(kernels) == 8 and {(item['phase'], item['N'], item['scaled']) for item in kernels} == {
        (phase, width, scaled) for phase in ('forward', 'backward') for width, scaled in ((1536, True), (512, True), (256, True), (256, False))}
    return {'job': str(path), 'physical_GPU': runtime['physical_GPU'], 'UUID': runtime['visible_UUID'],
        'GPU_capability': runtime['GPU_capability'], 'worker_sha256': runtime['worker_sha256'], 'plan_sha256': runtime['plan_sha256'],
        'candidate_kernel_sha256': plan['source_sha256'][plan['candidate']], 'fixture_sha256': runtime['fixture_sha256'],
        'capture_admission_sha256': runtime['capture_admission_sha256'], 'torch_version': runtime['torch_version'],
        'triton_version': runtime['triton_version'], 'runtime_SHA': sha(path / 'worker/norm-operation-runtime.json'),
        'archive_evidence_sha256': {str(path / name): sha(path / name) for name in ('job.json', 'launch.json', 'receipt.json', 'worker/executed-plan.json')},
        'artifact_count': len(artifacts), 'artifact_total_bytes': sum(item['bytes'] for item in artifacts.values()),
        'all_artifact_hashes_verified': True, 'artifacts': artifacts, 'kernels': sorted(kernels, key=lambda item: (item['case'], item['phase']))}, plan


def traffic(case):
    shape = case['admitted_metadata']['shape']
    rows, width = math.prod(shape[:-1]), shape[-1]
    weight = 2 * rows * width if case['with_scale'] else 0
    unique_weight = 2 * width if case['with_scale'] else 0
    forward = {'X_read': 2 * rows * width, 'Y_write': 2 * rows * width,
        'Mean_write': 4 * rows, 'Rstd_write': 4 * rows, 'W_logical_read_per_row': weight}
    backward = {'X_read': 2 * rows * width, 'gY_read': 2 * rows * width,
        'gX_write': 2 * rows * width, 'Mean_read': 4 * rows, 'Rstd_read': 4 * rows, 'W_logical_read_per_row': weight}
    return {'kind': case['kind'], 'module': case['module'], 'shape': shape, 'rows': rows, 'width': width, 'scaled': case['with_scale'],
        'forward_logical_tensor_access_bytes': forward, 'forward_total_logical_bytes': sum(forward.values()),
        'backward_logical_tensor_access_bytes': backward, 'backward_total_logical_bytes': sum(backward.values()),
        'pair_total_logical_bytes': sum(forward.values()) + sum(backward.values()),
        'forward_compulsory_payload_plus_one_unique_W_bytes': sum(forward.values()) - weight + unique_weight,
        'backward_compulsory_payload_plus_one_unique_W_bytes': sum(backward.values()) - weight + unique_weight,
        'pair_payload_with_unique_W_reused_across_phases_bytes': sum(forward.values()) + sum(backward.values()) - 2 * weight + unique_weight,
        'unique_W_bytes': unique_weight, 'padding_columns': (1 << (width - 1).bit_length()) - width}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [46, 47] and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    records = [audit(label) for label in ('e2b_norm_operation_resume_20261008_gpu2_sm89_v1', 'e2b_norm_operation_resume_20261008_gpu1_sm120_v1')]
    assert records[0][1]['cases'] == records[1][1]['cases']
    assert records[0][0]['candidate_kernel_sha256'] == records[1][0]['candidate_kernel_sha256']
    cases = [traffic(case) for case in records[0][1]['cases']]
    logical = sum(item['pair_total_logical_bytes'] for item in cases)
    unique = sum(item['pair_payload_with_unique_W_reused_across_phases_bytes'] for item in cases)
    memory_reference_path = HERE / 'e2b-sft-resume-20261008-roofline-headroom-v1.json'
    memory_reference = read(memory_reference_path)
    references = []
    for observed in memory_reference['selected_PM_observations']:
        # Historical copy/nominal references only; no new norm DRAM observation.
        physical = observed['physical_GPU'] if 'physical_GPU' in observed else observed['rank']
        nominal = observed['official_DRAM_GB_s']
        tested = observed['same_board_counter_copy_GB_s']
        references.append({'historical_board': physical, 'nominal_GB_s': nominal, 'same_board_tested_copy_GB_s': tested,
            'all_four_case_pair_logical_bytes_div_nominal_ms': logical / (nominal * 1e9) * 1e3,
            'all_four_case_pair_unique_W_payload_div_nominal_ms': unique / (nominal * 1e9) * 1e3,
            'all_four_case_pair_logical_bytes_div_tested_copy_ms': logical / (tested * 1e9) * 1e3 if tested else None,
            'all_four_case_pair_unique_W_payload_div_tested_copy_ms': unique / (tested * 1e9) * 1e3 if tested else None})
    report = {'schema': 'e2b_fused_norm_compiled_artifact_traffic_audit_v1', 'status': 'COMPILED_SOURCE_AND_LOGICAL_TRAFFIC_AUDITED',
        'audit_source_sha256': sha(__file__), 'GPU_jobs': [item[0] for item in records], 'logical_traffic': cases,
        'all_four_case_forward_backward_logical_bytes': logical, 'all_four_case_unique_W_payload_bytes': unique,
        'memory_reference': {'path': str(memory_reference_path), 'sha256': sha(memory_reference_path), 'engineering_envelopes': references},
        'findings': ['All16specializations: four warps/128threads, one CTA per norm row, FP32 arithmetic/reductions, BF16 source loads and packed cvt.rn.bf16x2.f32 output casts.',
            'Forward stores Mean and Rstd as FP32, backward loads those FP32 statistics. Forward uses rsqrt.approx; backward libdevice.pow expands to9fma.rn.ftz.f32 instructions at kernel source line47 on both architectures.',
            'enable_fp_fusionFalse applies to general generated arithmetic; it does not remove explicit fused operations inside the libdevice.pow implementation. All9FP32FMAs map to that call; forward contains noFMA.',
            'No local-memory spills or stack reported by cuobjdump. Physical register use differs by architecture. Metadata requests16dynamic shared bytes; cubin resource report static shared is0SM89/1024SM120. Preserve both facts rather than equating PTX virtual registers with allocated registers.',
            'Global loads/stores are packed b32/vectors with BF16 conversions; full-feature traffic models ignore transaction/cache-line alignment and count only necessary valid logical tensor elements.',
            'N1536 uses BLOCK2048 with512masked columns; N256/512 have no padding. NoWload in unscaled specializations. Source reads each X once per row and reuses it within the fused kernel.'],
        'limits': ['PTX static instruction counts are code evidence, not dynamic FLOP/traffic/latency measurements or a replacement for the independent FP64 screen.',
            'W is logically loaded for every row; it may be cache-resident. Neither per-row Wloads nor uniqueWbytes imply DRAM byte counts. Output and input cache lifetime/writeback, repeated timing allocator reuse and coldness are unmeasured.',
            'Mean/Rstd scalar logical accesses are counted once per row. Actual instruction issues/cache transactions can differ because of broadcast/coalescing.',
            'B/reference_bandwidth values are engineering envelopes, not measured norm DRAM bandwidth or a physical lower bound on time. No cache-residency/required-DRAM proof exists.',
            'Reference copy rate is exactGPU2only; GPU1 has no same-board PM-copy reference in the retained report. Do notborrow GPU2/GPU0 copy bandwidth for GPU1.',
            'No GPU calls, numerical tensor/error inspection, model/framework imports, speed, quality, training, integration, promotion or hardware-limit claim.'],
        'numerical_tensor_or_error_inspection': False, 'GPU_calls': 0, 'framework_imports': [], 'automatic_promotion': False,
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'RAM_cap_GiB': 2, 'timeout_seconds': 120},
        'tool_provenance': {'path': '/usr/local/cuda-13/bin/cuobjdump', 'sha256': sha('/usr/local/cuda-13/bin/cuobjdump'),
            'use': 'CPU-only ELF resource inspection; no GPUdriver API/device calls'}}
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    assert report['CPU_resources']['wall_seconds'] <= 120 and report['CPU_resources']['peak_RSS_bytes'] <= 2 * 1024**3
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': report['status'], 'output': str(args.output), 'sha256': sha(args.output),
        'logical_bytes': logical, 'unique_W_payload_bytes': unique, 'CPU_resources': report['CPU_resources']}))


if __name__ == '__main__':
    main()
