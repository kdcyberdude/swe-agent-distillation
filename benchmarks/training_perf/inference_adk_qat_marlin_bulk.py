"""CPU-only compilation of the isolated native-arithmetic bulk-copy variant."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from inference_adk_qat_marlin_launch import IMAGE, sha


def compile_kernel(headers, output):
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    output.mkdir(exist_ok=True)
    kept = output / 'intermediates'
    kept.mkdir()
    site = Path(torch.__file__).resolve().parent.parent
    cuda = site / 'nvidia/cu13'
    source = Path(__file__).with_suffix('.cu')
    library = output / 'adapter.so'
    linker = output / 'runtime_link'
    linker.mkdir()
    (linker / 'libcudart.so').symlink_to(cuda / 'lib/libcudart.so.13')
    argv = [str(cuda / 'bin/nvcc'), '-std=c++20', '-O3', '--expt-relaxed-constexpr', '-shared', '--cudart=shared',
        '-gencode=arch=compute_120,code=sm_120', '-Xcompiler=-fPIC', '-Xptxas=-v',
        '--keep', '--keep-dir=' + str(kept), '-I' + str(headers), '-I' + str(cuda / 'include'),
        '-I' + str(site / 'torch/include'), str(source), '-L' + str(linker), '-L' + str(cuda / 'lib'),
        '-Xlinker', '-rpath', '-Xlinker', str(cuda / 'lib'), '-ldl', '-o', str(library)]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=240)
    (output / 'compiler_stdout.txt').write_text(completed.stdout)
    (output / 'compiler_stderr.txt').write_text(completed.stderr)
    (output / 'compiler_command.json').write_text(json.dumps(argv, indent=2) + '\n')
    completed.check_returncode()
    ptx_files = list(kept.glob('*.ptx'))
    assert len(ptx_files) == 1
    ptx = ptx_files[0].read_text()
    assert 'cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes' in ptx
    assert 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32' in ptx
    assert '.f16.f16.f16.f16' not in ptx and '.e4m3.' not in ptx
    exports = subprocess.check_output(['nm', '-D', '--defined-only', str(library)], text=True)
    assert all(name in {line.split()[-1] for line in exports.splitlines()}
        for name in ('launch_init', 'launch_run', 'launch_last_resident_blocks'))
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, CUDA_initialized=False, adapter_sha256=sha(library),
        source_sha256=sha(source), header_sha256=sha(headers / 'marlin_bulk_template.h'),
        native_library_sha256=sha(site / 'vllm/_C_stable_libtorch.abi3.so'),
        compiler_command=argv, compiler_version=subprocess.check_output([argv[0], '--version'], text=True),
        PTX_sha256=sha(ptx_files[0]), BF16_FP32_MMA_present=True, bulk_copy_present=True,
        scope='Device-free compile/PTX/export check only. No library load, CUDA initialization, '
            'synchronization correctness, numerical output, timing or model/serving qualification.')
    (output / 'build.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, CUDA_initialized=False)))


def build(plan, output):
    spec = json.loads(plan.read_text())
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir(exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    name = f'e2b-marlin-bulk-build-v381-{os.getpid()}'
    argv = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--name', name, '--cpus=1', '--memory=8g',
        '--memory-swap=8g', '--pids-limit=128', '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))),
        '--tmpfs', '/tmp:rw,size=512m', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["headers"]},dst=/headers,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--entrypoint=/usr/bin/python3', IMAGE,
        '-B', '/code/inference_adk_qat_marlin_bulk.py', '--compile', '--headers', '/headers', '--output', '/work']
    (output / 'launch.json').write_text(json.dumps(dict(command=argv), indent=2) + '\n')
    start = time.monotonic()
    try:
        with (output / 'build.log').open('x') as stream:
            completed = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=265)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    result = json.loads((work / 'build.json').read_text()) if (work / 'build.json').exists() else None
    receipt = dict(passed=completed.returncode == 0 and bool(result and result['passed']),
        exit_code=completed.returncode, wall_seconds=time.monotonic() - start,
        work=str(work), result=result)
    (output / 'completion.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if not receipt['passed']:
        raise RuntimeError('CPU compilation failed; retain build log and all partial compiler outputs')
    print(json.dumps(dict(passed=True, seconds=receipt['wall_seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--headers', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compile_kernel(args.headers, args.output) if args.compile else build(args.plan, args.output)
