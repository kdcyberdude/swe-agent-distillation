"""Real mode10 metadata generation and whole-worker build, never GPU execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time

from runtime_v33 import ART, OUT, PREP, SOURCE, sha, write

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def worker(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise ValueError('CPU-only metadata generation')
    sys.path.insert(0, str(SOURCE / 'python'))
    import torch
    if torch.cuda.is_initialized(): raise ValueError('CUDA already initialized')
    def prohibited(*args, **kwargs): raise RuntimeError('Metadata generation attempted CUDA access')
    for name in ('_lazy_init', 'init', 'is_available', 'device_count', 'current_device', 'get_device_capability', 'get_device_properties', 'set_device'):
        setattr(torch.cuda, name, prohibited)
    import mirage
    from mirage.mpk.persistent_kernel import PersistentKernel, get_compile_command
    if not Path(mirage.__file__).resolve().is_relative_to(SOURCE): raise ValueError('Wrong Mirage source stage')
    runtime = PersistentKernel.__new__(PersistentKernel)
    runtime.__finalized__ = True
    runtime._is_compiled = False; runtime.target_cc = 120
    runtime.kn_graph = mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
    for n in (6144, 12288):
        x = runtime.new_tensor((1, 2 * n), dtype=mirage.bfloat16, name=f'native_gate_up_{n}')
        y = runtime.new_tensor((1, n), dtype=mirage.bfloat16, name=f'compiled_gelu_up_{n}')
        runtime.gemma4_elementwise_layer(10, x, y)
    generated = runtime.kn_graph.generate_task_graph(num_gpus=1, my_gpu_id=0)
    output.mkdir(exist_ok=False)
    cuda = output / 'gelu.cu'; cuda.write_text(generated['cuda_code'])
    (output / 'task_graph.json').write_text(generated['json_file'])
    if any(f'gemma4_elementwise_task_impl<bfloat16, 10, {n}, 0>' not in generated['cuda_code'] for n in (6144, 12288)):
        raise ValueError('Actual registrar did not emit both mode10 callbacks')
    if not runtime._gemma4_compiled_gelu: raise ValueError('Actual builder did not select precise compiler policy')
    runtime.mode = 'onepass'; runtime.max_num_batched_requests = 1; runtime.max_num_batched_tokens = 1
    runtime.max_tokens_per_request = 1; runtime.max_num_pages = 1024; runtime.max_seq_length = 32768
    runtime.kv_groups = [None]; runtime.spec_decode_config = None
    keys = ('step', 'tokens', 'input_tokens', 'output_tokens', 'num_new_tokens', 'prompt_lengths', 'qo_indptr_buffer',
        'paged_kv_indptr_buffer_0', 'paged_kv_indices_buffer_0', 'paged_kv_last_page_len_buffer_0', 'paged_kv_indices_snapshot_0')
    runtime.meta_tensors = dict.fromkeys(keys)
    report = dict(symbolic=True, original_model_inputs_bound=False, NEVER_EXECUTE_GENERATED_BINDINGS=True,
        CUDA_initialized=False, actual_builder_precise_flag=True, source_stage=str(SOURCE), results=[],
        generated_sha256={p.name: sha(p) for p in (cuda, output / 'task_graph.json')})
    for target in (89, 120):
        binary = output / f'gelu_sm{target}.so'
        command = get_compile_command(runtime, target, '/usr/local/cuda/bin/nvcc', str(cuda), sysconfig.get_path('include'),
            str(SOURCE), str(SOURCE / 'include'), str(SOURCE / 'deps'), '', '', '', '', str(binary), True, False,
            num_workers=4, num_local_schedulers=4, num_remote_schedulers=0, use_cutlass_kernel=False, test_mode=False)
        if any(x in command for x in ('-use_fast_math', '--use_fast_math')): raise ValueError('Wrong actual compiler policy')
        command += ['--threads', '1', '-MMD', '-MF', str(binary) + '.d', '-Xptxas=-v', '-L/usr/local/cuda/lib64/stubs']
        start = time.monotonic(); result = subprocess.run(command, capture_output=True, text=True, timeout=75)
        (output / f'sm{target}.stdout').write_text(result.stdout); (output / f'sm{target}.stderr').write_text(result.stderr)
        row = dict(target=target, command=command, returncode=result.returncode, seconds=time.monotonic() - start)
        if result.returncode == 0:
            row['binary_sha256'] = sha(binary)
            resource = subprocess.run(['/usr/local/cuda/bin/cuobjdump', '--dump-resource-usage', str(binary)], capture_output=True, text=True, timeout=10)
            (output / f'sm{target}.resources').write_text(resource.stdout)
            row['resource_returncode'] = resource.returncode
        report['results'].append(row); write(output / 'receipt.json', report)
        print(json.dumps(dict(target=target, returncode=result.returncode)), flush=True)
        if result.returncode: raise RuntimeError('Whole-worker CPU compile failed')
    if torch.cuda.is_initialized(): raise ValueError('CUDA initialized during CPU checks')
    return report


def outer():
    output = OUT / 'CPU_codegen_v1'; output.mkdir(exist_ok=False)
    (output / 'tmp').mkdir()
    helper = Path(__file__).resolve()
    cmd = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '30', '--memory', '4g',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'TMPDIR=' + str(output / 'tmp'),
        '-e', 'PYTHONPATH=' + str(helper.parent) + ':' + str(SOURCE / 'python') + ':' + str(ART / 'runtime_dependencies_v2/python_deps')]
    mounts = [(SOURCE, True), (helper.parent, True), (ART / 'runtime_dependencies_v2/python_deps', True), (output, False)]
    mounts += [((SOURCE / 'deps' / n).resolve(), True) for n in ('cutlass', 'json', 'z3')]
    for path, readonly in mounts:
        cmd += ['--mount', f'type=bind,source={path},target={path}' + (',readonly' if readonly else '')]
    cmd += ['--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=5s', '180s', '/usr/bin/python3', '-B', str(helper), '--worker', '--output', str(output / 'generated')]
    start = time.monotonic(); result = subprocess.run(cmd, capture_output=True, text=True, timeout=190)
    (output / 'stdout.txt').write_text(result.stdout); (output / 'stderr.txt').write_text(result.stderr)
    report = dict(returncode=result.returncode, seconds=time.monotonic() - start, command=cmd, helper_sha256=sha(helper), GPU_jobs=0,
        source_sha256={str(p): sha(p) for p in (SOURCE / 'python/mirage/core.cpython-312-x86_64-linux-gnu.so', SOURCE / 'python/mirage/mpk/persistent_kernel.py')})
    write(output / 'outer_receipt.json', report); write(PREP / 'runtime_v33_codegen.json', report)
    print(result.stdout, end='')
    if result.returncode:
        print(result.stderr[-5000:]); raise SystemExit(result.returncode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--worker', action='store_true'); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker: worker(args.output)
    else: outer()
