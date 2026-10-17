"""Compile/audit the real full E2B worker in its serving image without GPUs."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
STAGE = ART / 'mpk_staging_v3/source'
GENERATED = STAGE.parent / 'generated_full_e2b_fixed_view_v1'
OUT = STAGE.parent / 'full_e2b_scheduler_compile_image_v1'
PREP = Path(__file__).resolve().parent
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def docker_base():
    cmd = ['docker', 'run', '--rm', '--network', 'none', '--cpuset-cpus', '30',
           '--cpus', '1', '--memory', '4g', '-e', 'CUDA_VISIBLE_DEVICES=']
    for p in [STAGE, GENERATED, (STAGE/'deps/cutlass').resolve(),
              (STAGE/'deps/json').resolve()]:
        cmd += ['--mount', f'type=bind,source={p},target={p},readonly']
    return cmd + ['--mount', f'type=bind,source={OUT},target={OUT}']


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    OUT.mkdir(exist_ok=False)
    prior = json.loads((PREP/'mpk_cpu/staging_v3_full_e2b_scheduler_compile_v2.json').read_text())
    receipt = {'image': IMAGE, 'GPU_runtime_calls': 0, 'model_startups': 0,
               'full_model_compiled': True, 'completed': False,
               'GPU_admission_allowed': False, 'results': []}
    version = subprocess.run(docker_base() + ['--entrypoint', '/usr/local/cuda/bin/nvcc',
                             IMAGE, '--version'], capture_output=True, text=True, timeout=30)
    assert version.returncode == 0, version.stderr
    receipt['compiler_version'] = version.stdout
    (OUT/'nvcc_version.txt').write_text(version.stdout)
    for entry in prior['results']:
        arch = entry['target']
        output = OUT/f'chain_sm{arch}.so'
        args = entry['command'][1:]
        args = [str(output) if x == entry['command'][entry['command'].index('-o')+1]
                else str(output)+'.d' if x.endswith(f'chain_sm{arch}.so.d')
                else '-I/usr/include/python3.12' if x.startswith('-I/home/kd/anaconda3/include/python')
                else '-L/usr/local/cuda/lib64/stubs' if x.startswith('-L/usr/local/cuda-13/')
                else x for x in args]
        cmd = docker_base() + ['--entrypoint', '/usr/bin/timeout', IMAGE, '120s',
                              '/usr/local/cuda/bin/nvcc'] + args
        start = time.monotonic()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=140)
        (OUT/f'sm{arch}.stdout').write_text(result.stdout)
        (OUT/f'sm{arch}.stderr').write_text(result.stderr)
        row = {'arch': arch, 'command': cmd, 'returncode': result.returncode,
               'wall_seconds': time.monotonic()-start, 'current_resource_gate_passed': False}
        if result.returncode == 0:
            resource_cmd = docker_base()+['--entrypoint', '/usr/local/cuda/bin/cuobjdump',
                                          IMAGE, '--dump-resource-usage', str(output)]
            resources = subprocess.run(resource_cmd, capture_output=True, text=True, timeout=30)
            assert resources.returncode == 0, resources.stderr
            (OUT/f'sm{arch}.resources').write_text(resources.stdout)
            match = re.search(r'Function _Z13worker_kernel[^\n]*:\n\s*([^\n]+)', resources.stdout)
            assert match, resources.stdout
            static = int(re.search(r'SHARED:(\d+)', match[1])[1])
            reserved = (4 if arch == 89 else 5)*1024
            row.update(binary_sha256=sha(output), worker_static_shared_bytes=static,
                       current_reserved_static_bytes=reserved,
                       current_dynamic_bytes=99*1024-reserved,
                       current_per_block_total=static+99*1024-reserved,
                       actual_arch_per_block_limit=99*1024,
                       current_resource_gate_passed=static <= reserved,
                       resource_output_sha256=sha(OUT/f'sm{arch}.resources'))
        receipt['results'].append(row)
        (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print(json.dumps(row), flush=True)
        if result.returncode:
            print(result.stderr[-6000:], flush=True)
            break
    receipt['completed'] = len(receipt['results']) == 2
    receipt['GPU_admission_allowed'] = receipt['completed'] and all(
        r['returncode'] == 0 and r['current_resource_gate_passed'] for r in receipt['results'])
    receipt['scope'] = 'Whole-worker resource gate only. Numerical, dispatch, source freeze, actual input, scheduling and full quality gates remain mandatory.'
    receipt['sources'] = {str(p):sha(p) for p in [Path(__file__), GENERATED/'full_e2b.cu',
                         STAGE/'include/mirage/persistent_kernel/runtime_header.h']}
    for p in [OUT/'receipt.json', PREP/'mpk_cpu/staging_v3_full_resource_audit_v2.json']:
        p.write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
