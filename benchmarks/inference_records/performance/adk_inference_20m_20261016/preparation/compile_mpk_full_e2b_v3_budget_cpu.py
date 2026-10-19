"""CPU-only compilation of the real generated MPK scheduler translation unit."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sysconfig
import time
from types import SimpleNamespace

STAGE = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source')
GENERATED = STAGE.parent / 'generated_full_e2b_fixed_view_v1'
OUT = STAGE.parent / 'full_e2b_scheduler_compile_v2'
PREP = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def limits():
    os.sched_setaffinity(0, {30})
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    OUT.mkdir(exist_ok=False)
    source = STAGE / 'python/mirage/mpk/persistent_kernel.py'
    tree = ast.parse(source.read_text())
    names = {'get_compile_command', '_detect_cxx_standard', '_spec_decode_enabled'}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    namespace = dict(os=os, subprocess=subprocess)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    mpk = SimpleNamespace(mode='onepass', max_num_batched_requests=1, max_num_batched_tokens=1,
        max_tokens_per_request=1, max_num_pages=1024, kv_groups=[None], meta_tensors={}, max_seq_length=32768)
    receipt = dict(status='CPU generated scheduler compilation pending',
        actual_compile_function_source_sha256=sha(source), generated_source_sha256=sha(GENERATED/'full_e2b.cu'),
        mode='onepass', model_shape='originalE2B35layers909semanticnodes20167tasks', GPU_runtime_calls=0, results=[])
    for target in (89, 120):
        output = OUT / ('chain_sm' + str(target) + '.so')
        command = namespace['get_compile_command'](mpk, target, '/usr/local/cuda-13/bin/nvcc',
            str(GENERATED/'full_e2b.cu'), sysconfig.get_path('include'), str(STAGE/'python/mirage'),
            str(STAGE/'include'), str(STAGE/'deps'), None, None, None, None,
            str(output), True, False, num_workers=64, num_local_schedulers=4, num_remote_schedulers=0)
        command += ['--threads', '1', '-MMD', '-MF', str(output)+'.d', '-Xptxas=-v',
            '-L/usr/local/cuda-13/lib64/stubs']
        started = time.monotonic()
        result = subprocess.run(command, capture_output=True, text=True, timeout=120,
            preexec_fn=limits, env=os.environ.copy())
        (OUT / ('sm'+str(target)+'.stdout')).write_text(result.stdout)
        (OUT / ('sm'+str(target)+'.stderr')).write_text(result.stderr)
        entry = dict(target=target, command=command, returncode=result.returncode,
            wall_seconds=time.monotonic()-started)
        if result.returncode == 0:
            entry['binary_sha256'] = sha(output)
            entry['dependency_file_sha256'] = sha(Path(str(output)+'.d'))
        receipt['results'].append(entry)
        (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        (PREP/'mpk_cpu/staging_v3_full_e2b_scheduler_compile_v2.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print(json.dumps({key:entry[key] for key in ('target','returncode','wall_seconds')}), flush=True)
        if result.returncode:
            print(result.stderr[-8000:], flush=True)
            break
    receipt['status'] = 'both ISA schedulers compiled; GPU runtime/numerics untested' if len(receipt['results']) == 2 and all(r['returncode']==0 for r in receipt['results']) else 'failed CPU scheduler compile; retain reproduction'
    (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    (PREP/'mpk_cpu/staging_v3_full_e2b_scheduler_compile_v2.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
