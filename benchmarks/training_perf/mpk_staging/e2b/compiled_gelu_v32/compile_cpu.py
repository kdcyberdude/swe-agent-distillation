"""Compile the actual candidate callback in the pinned image, with no GPU."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

from prepare import HEADER, NEW, ROOT, STAGE

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
OUT = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/compiled_gelu_candidate_v32')
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/compiled_gelu_v32'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report_path = OUT / 'compile_v1.json'
    if report_path.exists(): raise ValueError('Never repeat a closed compile')
    source = OUT / 'compile_gelu.cu'
    source.write_text('#include "tasks/ampere/gemma4_elementwise.cuh"\nusing T=type::bfloat16_t;\n'
        'extern "C" __global__ void gelu6144(void const *x,void *y){kernel::gemma4_elementwise_task_impl<T,10,6144>(x,nullptr,y);}\n'
        'extern "C" __global__ void gelu12288(void const *x,void *y){kernel::gemma4_elementwise_task_impl<T,10,12288>(x,nullptr,y);}\n')
    report = dict(scope='CPU-only real callback compilation; no model/whole-worker/GPU/numerical/performance qualification',
        image=IMAGE, GPU_calls=0, Torch_imports=0, fast_math=False, source_sha256={str(p): sha(p) for p in (source, OUT / 'source' / HEADER, OUT / 'source' / NEW, Path(__file__))}, results=[])
    for arch in (89, 120):
        work = OUT / f'compile_sm{arch}'; work.mkdir(exist_ok=False)
        (work / 'tmp').mkdir()
        include = STAGE / 'include/mirage/persistent_kernel'
        native = ['/usr/local/cuda/bin/nvcc', '--threads=1', '--expt-relaxed-constexpr', '-std=c++17', f'-arch=sm_{arch}',
            f'-DMPK_TARGET_CC={arch}', '-DMODE_OFFLINE', '-DMIRAGE_BACKEND_USE_CUDA', '--ftz=false',
            '-I' + str(OUT / 'source/include/mirage/persistent_kernel'), '-I' + str(STAGE / 'include'),
            '-I' + str(include), '-I' + str(include / 'tasks/common'), '-I' + str(include / 'tasks/ampere'),
            '--keep', '--keep-dir', str(work / 'tmp'), '-MMD', '-MF', str(work / 'callback.d'), '-c', str(source), '-o', str(work / 'callback.o')]
        command = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '31', '--memory', '3g',
            '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'TMPDIR=' + str(work / 'tmp'),
            '--mount', f'type=bind,source={OUT},target={OUT}', '--mount', f'type=bind,source={STAGE},target={STAGE},readonly',
            '--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=5s', '60s'] + native
        start = time.monotonic(); result = subprocess.run(command, capture_output=True, text=True, timeout=70)
        (work / 'stdout.txt').write_text(result.stdout); (work / 'stderr.txt').write_text(result.stderr)
        row = dict(arch=arch, returncode=result.returncode, seconds=time.monotonic() - start, command=command)
        if result.returncode == 0:
            row['object_sha256'] = sha(work / 'callback.o')
            dependencies = (work / 'callback.d').read_text().replace('\\\n', ' ').split()
            row['local_dependency_sha256'] = {str(p): sha(p) for name in dependencies if (p := Path(name)).is_file() and (p.is_relative_to(STAGE) or p.is_relative_to(OUT))}
            row['retained_PTX'] = {str(p): sha(p) for p in (work / 'tmp').glob('*.ptx')}
        report['results'].append(row)
        report_path.write_text(json.dumps(report, indent=2) + '\n')
        (PREP / 'compile_v1.json').write_text(json.dumps(report, indent=2) + '\n')
        if result.returncode: raise SystemExit(result.returncode)
    print(json.dumps(dict(compiled=True, architectures=[89, 120], GPU_calls=0, fast_math=False)))


if __name__ == '__main__': main()
