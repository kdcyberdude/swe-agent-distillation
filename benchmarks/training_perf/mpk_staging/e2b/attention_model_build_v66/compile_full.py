"""Compile the full generated worker without device access or execution."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sysconfig
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def compile_worker(runtime, output, stage):
    import torch
    from mirage.mpk.persistent_kernel import get_compile_command
    cuda = output / 'full_e2b.cu'
    code = cuda.read_text()
    task_graph = json.loads((output / 'full_e2b_task_graph.json').read_text())
    variants = re.findall(r'TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id == (\d+)\) \{\s*kernel::gemma4_elementwise_task_impl<bfloat16, (\d+), (\d+), (-?\d+)>', code)
    modes = {int(variant): (int(mode), int(width), int(aux)) for variant, mode, width, aux in variants}
    assert modes and all(mode != 6 for mode, _, _ in modes.values())
    activations = [row for row in task_graph['all_tasks'] if row['task_type'] == 125
        and modes[row['variant_id']][0] == 10]
    counts = {width: sum(modes[row['variant_id']][1] == width for row in activations) for width in (6144, 12288)}
    assert counts == {6144: 15, 12288: 20}
    assert runtime._gemma4_compiled_gelu
    runtime.mode = 'onepass'
    runtime.max_num_batched_requests = runtime.max_num_batched_tokens = runtime.max_tokens_per_request = 1
    runtime.max_num_pages = 1024
    runtime.max_seq_length = 32768
    runtime.kv_groups = [None]
    runtime.spec_decode_config = None
    keys = ('step', 'tokens', 'input_tokens', 'output_tokens', 'num_new_tokens', 'prompt_lengths',
        'qo_indptr_buffer', 'paged_kv_indptr_buffer_0', 'paged_kv_indices_buffer_0',
        'paged_kv_last_page_len_buffer_0', 'paged_kv_indices_snapshot_0')
    runtime.meta_tensors = dict.fromkeys(keys)
    report = dict(scope='Full E2B CPU graph/codegen and worker compile only', symbolic=True,
        NEVER_EXECUTE_GENERATED_BINDINGS=True, native_weight_bytes_loaded=False, CUDA_initialized=False,
        emitted_logical_nodes=909, actual_tasks=len(task_graph['all_tasks']), actual_events=len(task_graph['all_events']),
        verified_mode10_tasks_by_width=counts, actual_precise_compiler_flag=True,
        runtime_geometry=dict(workers=64, local_schedulers=4, remote_schedulers=0, use_cutlass_kernel=True),
        source_stage=str(stage), generated_sha256={p.name: sha(p) for p in (cuda, output / 'full_e2b_task_graph.json')},
        results=[], GPU_admitted=False, full_model_qualified=False, speed_qualified=False)
    write(output / 'compile_receipt.json', report)
    for target in (89, 120):
        binary = output / f'full_e2b_sm{target}.so'
        command = get_compile_command(runtime, target, '/usr/local/cuda/bin/nvcc', str(cuda),
            sysconfig.get_path('include'), str(stage), str(stage / 'include'), str(stage / 'deps'),
            '', '', '', '', str(binary), True, False,
            num_workers=64, num_local_schedulers=4, num_remote_schedulers=0,
            use_cutlass_kernel=True, test_mode=False)
        assert not any(flag in command for flag in ('-use_fast_math', '--use_fast_math'))
        command += ['--threads', '1', '-MMD', '-MF', str(binary) + '.d', '-Xptxas=-v', '-L/usr/local/cuda/lib64/stubs']
        started = time.monotonic()
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
        (output / f'sm{target}.stdout').write_text(result.stdout)
        (output / f'sm{target}.stderr').write_text(result.stderr)
        row = dict(target=target, command=command, returncode=result.returncode, seconds=time.monotonic() - started)
        report['results'].append(row)
        write(output / 'compile_receipt.json', report)
        if result.returncode:
            raise RuntimeError('Full worker compilation failed')
        resources = subprocess.check_output(['/usr/local/cuda/bin/cuobjdump', '--dump-resource-usage', str(binary)], text=True, timeout=15)
        (output / f'sm{target}.resources').write_text(resources)
        worker = re.search(r'Function [^\n]*worker_kernel[^\n]*:\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', resources)
        assert worker, 'Actual compiled worker resources missing'
        registers, stack, shared, local = map(int, worker.groups())
        dynamic = 99 * 1024 - (5 if target == 120 else 4) * 1024
        spills = re.findall(r'(\d+) bytes spill (?:stores|loads)', result.stderr)
        row.update(binary_sha256=sha(binary), worker_registers=registers, worker_stack_bytes=stack,
            worker_static_shared_bytes=shared, worker_dynamic_shared_bytes=dynamic,
            worker_total_shared_bytes=shared + dynamic, per_block_shared_limit_bytes=101376,
            worker_local_bytes=local, spills_reported=bool(spills), all_reported_spills_zero=bool(spills) and all(int(n) == 0 for n in spills),
            launch_memory_budget_passed=shared + dynamic <= 101376 and registers * 128 <= 65536,
            GPU_occupancy_measured=False)
        write(output / 'compile_receipt.json', report)
        assert row['launch_memory_budget_passed']
        print(json.dumps(dict(target=target, returncode=0, worker_registers=registers,
            total_shared_bytes=shared + dynamic, all_reported_spills_zero=row['all_reported_spills_zero'])), flush=True)
    assert not torch.cuda.is_initialized()
    report['passed'] = True
    write(output / 'compile_receipt.json', report)
