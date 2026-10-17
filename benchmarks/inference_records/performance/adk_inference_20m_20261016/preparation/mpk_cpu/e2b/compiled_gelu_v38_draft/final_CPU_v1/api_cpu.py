"""Actual Torch attachment API and SM120 host bindings; never load the result."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

SOURCE = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/compiled_gelu_runtime_v33/source')


def run(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise ValueError('CPU-only API probe')
    sys.path[:0] = [str(SOURCE / 'python'), str(SOURCE.parents[1] / 'runtime_dependencies_v2/python_deps')]
    import torch
    def guard(name):
        def forbidden(*args, **kwargs): raise RuntimeError('CPU attachment attempted CUDA: ' + name)
        return forbidden
    for name in ('_lazy_init', 'init', 'is_available', 'device_count', 'current_device', 'get_device_capability', 'get_device_properties', 'set_device'):
        setattr(torch.cuda, name, guard(name))
    import mirage
    from mirage.mpk.persistent_kernel import PersistentKernel, get_compile_command
    runtime = PersistentKernel.__new__(PersistentKernel); runtime.__finalized__ = True
    runtime._is_compiled = False; runtime.target_cc = 120
    runtime._model_tensors = {}; runtime._torch_tensor_refs = []
    runtime.kn_graph = mirage.KNGraph(mirage.CyKNGraph(disable_fingerprint=True))
    for width in (6144, 12288):
        x = runtime.attach_input(torch.empty((1, 2 * width), dtype=torch.bfloat16), name=f'native_gate_up_{width}')
        y = runtime.attach_input(torch.empty((1, width), dtype=torch.bfloat16), name=f'compiled_gelu_up_{width}')
        runtime.gemma4_elementwise_layer(10, x, y)
    if len(runtime._torch_tensor_refs) != 4 or not runtime._gemma4_compiled_gelu: raise ValueError('Actual attachment ownership/precision policy differs')
    generated = runtime.kn_graph.generate_task_graph(num_gpus=1, my_gpu_id=0)
    graph = json.loads(generated['json_file']); tasks = [r for r in graph['all_tasks'] if r['task_type'] == 125]
    if len(tasks) != 2: raise ValueError('Actual attached operation graph differs')
    output.mkdir(exist_ok=False)
    cuda = output / 'NEVER_EXECUTE_CPU_addresses.cu'; cuda.write_text(generated['cuda_code'])
    (output / 'task_graph.json').write_text(generated['json_file'])
    runtime.mode = 'onepass'; runtime.max_num_batched_requests = 1; runtime.max_num_batched_tokens = 1
    runtime.max_tokens_per_request = 1; runtime.max_num_pages = 1024; runtime.max_seq_length = 32768
    runtime.kv_groups = [None]; runtime.spec_decode_config = None
    runtime.meta_tensors = dict.fromkeys(('step', 'tokens', 'input_tokens', 'output_tokens', 'num_new_tokens', 'prompt_lengths',
        'qo_indptr_buffer', 'paged_kv_indptr_buffer_0', 'paged_kv_indices_buffer_0', 'paged_kv_last_page_len_buffer_0', 'paged_kv_indices_snapshot_0'))
    binary = output / 'NEVER_EXECUTE_CPU_addresses_sm120.so'
    command = get_compile_command(runtime, 120, '/usr/local/cuda/bin/nvcc', str(cuda), sysconfig.get_path('include'),
        str(SOURCE), str(SOURCE / 'include'), str(SOURCE / 'deps'), '', '', '', '', str(binary), True, False,
        num_workers=4, num_local_schedulers=4, num_remote_schedulers=0, use_cutlass_kernel=False, test_mode=False)
    if any(arg in ('--use_fast_math', '-use_fast_math') for arg in command): raise ValueError('Precise compiler policy lost')
    command += ['--threads', '1', '-L/usr/local/cuda/lib64/stubs', '-Xptxas=-v']
    result = subprocess.run(command, capture_output=True, text=True, timeout=75)
    (output / 'compile.stdout').write_text(result.stdout); (output / 'compile.stderr').write_text(result.stderr)
    report = dict(passed=result.returncode == 0, returncode=result.returncode, command=command,
        actual_attached_Torch_CPU_tensor_owners=4, actual_mode10_tasks=2, CUDA_calls=0, GPU_model_inputs=False,
        NEVER_EXECUTE_GENERATED_BINDINGS=True, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'command'})); return result.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    raise SystemExit(run(parser.parse_args().output))
