"""GPU-hidden compilation gate for the isolated global-attention value split."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(output):
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from vllm.v1.attention.ops import triton_unified_attention as native
    from inference_adk_qat_prefill_reuse import build

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_initialized()
    assert sha(inspect.getsourcefile(native)) == '65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'
    proof = json.loads(Path('/candidate/source_derivation.json').read_text())
    path = Path('/candidate/generated_attention.py')
    assert proof['passed'] and sha(path) == proof['candidate_sha256']
    spec = importlib.util.spec_from_file_location('qat_global_vo_candidate', path)
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = candidate
    spec.loader.exec_module(candidate)

    def deny(*args, **kwargs):
        raise AssertionError('No CUDA sensing or initialization in offline compilation')

    for name in ('_lazy_init', 'init', 'is_available', 'device_count', 'current_device',
                 'get_device_capability', 'get_device_properties'):
        setattr(torch.cuda, name, deny)

    q = torch.empty((64, 8, 512), dtype=torch.bfloat16)
    k, v = [torch.empty((4, 16, 1, 512), dtype=torch.bfloat16) for _ in range(2)]
    arguments = dict(q=q, k=k, v=v, out=torch.empty_like(q),
        cu_seqlens_q=torch.tensor([0, 64], dtype=torch.int32), max_seqlen_q=64,
        seqused_k=torch.tensor([64], dtype=torch.int32), max_seqlen_k=64,
        softmax_scale=512**-.5, causal=True, window_size=(-1, -1),
        block_table=torch.arange(4, dtype=torch.int32).reshape(1, 4),
        softcap=0.0, q_descale=None, k_descale=None, v_descale=None)
    reports = []
    for label, host, expected in [('M32_control', build(native.unified_attention), (32, 32, 4, 3)),
                                  ('M64_K16_V256', candidate.unified_attention, (64, 16, 8, 1))]:
        kernel = host.__globals__['kernel_unified_attention']
        captured = {}

        class Recorder:
            def __getitem__(self, grid):
                captured['grid'] = grid
                return lambda **kwargs: captured.update(kwargs)

        host.__globals__['kernel_unified_attention'] = Recorder()
        try:
            host(**arguments)
        finally:
            host.__globals__['kernel_unified_attention'] = kernel
        grid = captured.pop('grid')
        options = dict(num_warps=captured.pop('num_warps', 4),
                       num_stages=captured.pop('num_stages', 3))
        assert (captured['BLOCK_M'], captured['TILE_SIZE'], options['num_warps'], options['num_stages']) == expected
        assert not captured['IS_3D'] and captured['KV_QUANT_MODE'] == 0
        assert not captured['USE_TD'] and not captured['USE_TD_QO']
        assert grid[-1] == (2 if label == 'M64_K16_V256' else 1)
        bound = inspect.signature(kernel.fn).bind(**captured)
        bound.apply_defaults()
        signature, constants = {}, {}
        for index, name in enumerate(kernel.arg_names):
            value = bound.arguments[name]
            if index in kernel.constexprs or value is None:
                constants[name] = value
            elif isinstance(value, torch.Tensor):
                signature[name] = {torch.bfloat16: '*bf16', torch.int32: '*i32'}[value.dtype]
            elif isinstance(value, float):
                signature[name] = 'fp32'
            elif isinstance(value, int):
                signature[name] = 'i32' if name == 'num_seqs' else 'i64'
            else:
                raise TypeError((name, type(value)))
        for arch in (89, 120):
            folder = output / f'{label}_sm{arch}'
            folder.mkdir()
            compiled = triton.compile(ASTSource(kernel, signature, constexprs=constants),
                                     target=GPUTarget('cuda', arch, 32), options=options)
            assert compiled.module is None and compiled.function is None
            for extension in ('ttgir', 'ptx', 'cubin'):
                payload = compiled.asm[extension]
                target = folder / ('attention.' + extension)
                target.write_bytes(payload) if isinstance(payload, bytes) else target.write_text(payload)
            mma = [line for line in compiled.asm['ptx'].splitlines() if 'mma.sync.' in line]
            assert mma and all('.f32.bf16.bf16.f32' in line for line in mma)
            row = dict(label=label, arch=arch, grid=grid, options=options,
                shared_bytes=compiled.metadata.shared, shared_limit_bytes=101376,
                shared_fits=compiled.metadata.shared <= 101376,
                BF16_FP32_MMA_only=True, CUDA_module_loaded=False,
                cubin_sha256=sha(folder / 'attention.cubin'))
            reports.append(row)
            (folder / 'result.json').write_text(json.dumps(row, indent=2) + '\n')
            print(json.dumps(row), flush=True)
    assert not torch.cuda.is_initialized()
    result = dict(compile_completed=True, rows=reports, CUDA_initialized=False,
        eligible_for_numerical_probe=all(r['shared_fits'] for r in reports),
        numerical_qualified=False, performance_qualified=False, quality_qualified=False,
        scope='Device-free explicitSM89/SM120 compilation with real native/candidate host '
              'argument capture on CPU tensors. No cubin loaded and no GPU input or kernel '
              'executed. Shared-memory fit alone does not qualify registers, residency, '
              'numerical output, timing, serving compatibility, MFU or task quality.')
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


def run(plan, output):
    spec = json.loads(plan.read_text())
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir(exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    name = 'e2b-qat-vo-cpu-' + str(os.getpid())
    command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--name', name,
        '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--cpus=1', '--memory=8g', '--memory-swap=8g', '--pids-limit=128',
        '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))), '--tmpfs', '/tmp:rw,size=256m',
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
        '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'TRITON_CACHE_DIR=/work/triton',
        '-e', 'XDG_CACHE_HOME=/work/cache', '-e', 'TORCHINDUCTOR_CACHE_DIR=/work/inductor',
        '--mount', f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount', f'type=bind,src={spec["candidate"]},dst=/candidate,readonly',
        '--mount', f'type=bind,src={work},dst=/work', '--entrypoint=/usr/bin/python3', IMAGE,
        '-B', '/code/' + Path(__file__).name, '--worker', '--output', '/work']
    (output / 'launch.json').write_text(json.dumps(dict(command=command), indent=2) + '\n')
    start = time.monotonic()
    try:
        with (output / 'compile.log').open('x') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    (output / 'completion.json').write_text(json.dumps(dict(exit_code=result.returncode,
        wall_seconds=time.monotonic() - start, work=str(work), CUDA_devices_requested=False), indent=2) + '\n')
    result.check_returncode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    worker(args.output) if args.worker else run(args.plan, args.output)
