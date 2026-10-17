"""Isolated mode10 registrar/compiler integration; CPU builds only."""
import argparse
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

from prepare import HEADER, NEW, PYTHON, REGISTER, ROOT, STAGE, replace_once, variants

ART = STAGE.parents[1]
OUT = ART / 'compiled_gelu_runtime_v33'
SOURCE = OUT / 'source'
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/compiled_gelu_v32'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, data): Path(path).write_text(json.dumps(data, indent=2) + '\n')


def runtime_sources():
    old, new = variants()
    p = new[PYTHON]
    tree = ast.parse(p)
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'gemma4_elementwise_layer')
    lines = p.splitlines(True)
    original_method = ''.join(lines[method.lineno - 1:method.end_lineno])
    changed = replace_once(original_method, '        tb=TBGraph(', '        if mode==10: self._gemma4_compiled_gelu=True\n        tb=TBGraph(')
    p = ''.join(lines[:method.lineno - 1]) + changed + ''.join(lines[method.end_lineno:])
    p = replace_once(p, '    return common_cmd + specific_cmd + flags',
        '    if getattr(mpk,"_gemma4_compiled_gelu",False):\n'
        '        flags=[f for f in flags if f not in ("-use_fast_math","--use_fast_math")]\n'
        '    return common_cmd + specific_cmd + flags')
    new[PYTHON] = p
    return old, new


def prepare():
    if OUT.exists(): raise ValueError('New immutable runtime path required')
    original, updated = runtime_sources()
    prior = json.loads((ART / 'compiled_gelu_candidate_v32/preparation.json').read_text())
    for name, text in original.items():
        if hashlib.sha256(text.encode()).hexdigest() != prior['original_sources'][name]:
            raise ValueError('Sealed original stage9 source changed')
    shutil.copytree(STAGE, SOURCE, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    patch = ''.join(''.join(difflib.unified_diff(original.get(n, '').splitlines(True), text.splitlines(True),
        fromfile='a/' + n if n in original else '/dev/null', tofile='b/' + n)) for n, text in updated.items())
    patch_path = OUT / 'mode10_runtime.patch'; patch_path.write_text(patch)
    subprocess.run(['git', 'apply', '--check', str(patch_path)], cwd=SOURCE, check=True)
    subprocess.run(['git', 'apply', str(patch_path)], cwd=SOURCE, check=True)
    for name, text in updated.items():
        if (SOURCE / name).read_text() != text: raise ValueError('Applied runtime patch differs')
    write(OUT / 'preparation.json', dict(prepared=True, original_stage_modified=False, GPU_calls=0,
        original_source_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n, s in original.items()},
        updated_source_sha256={n: sha(SOURCE / n) for n in updated}, precise_compiler_policy_plumbed=True,
        host_registrar_built=False, device_callback_compile_evidence=str(ART / 'compiled_gelu_candidate_v32/compile_v1.json')))


def limits():
    os.sched_setaffinity(0, {31})
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def build():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise ValueError('Explicit CPU-only build')
    target = OUT / 'host_build'; target.mkdir(exist_ok=False)
    old_build = STAGE.parent / 'host_build_v9'
    prior = json.loads((old_build / 'receipt.json').read_text())
    old_archive = old_build / 'libmirage_runtime.a'
    if sha(old_archive) != prior['archive_sha256']: raise ValueError('Closed original archive changed')
    for name in ('src/kernel/graph.cc', 'src/kernel/runtime.cc'):
        if sha(SOURCE / name) != prior['changed_source_sha256'][name]: raise ValueError('Unchanged host unit differs')
    report = dict(status='CPU host build started', original_archive_sha256=sha(old_archive), GPU_calls=0,
        CPU_core=31, address_space_GiB=4, command_timeout_seconds=90, commands=[], source_sha256={str(SOURCE / n): sha(SOURCE / n) for n in (HEADER, NEW, REGISTER, PYTHON)})
    def run(cmd, name):
        started = time.monotonic()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=90, preexec_fn=limits)
        (target / (name + '.stdout')).write_text(result.stdout); (target / (name + '.stderr')).write_text(result.stderr)
        report['commands'].append(dict(command=cmd, returncode=result.returncode, seconds=time.monotonic() - started))
        write(target / 'receipt.json', report)
        print(json.dumps(dict(step=name, returncode=result.returncode)), flush=True)
        if result.returncode: raise RuntimeError('CPU build failed: ' + name)
    def relocate(arg): return arg.replace(str(STAGE), str(SOURCE)).replace(str(old_build), str(target))
    compile_cmd = next(r['command'] for r in prior['commands'] if '-c' in r['command'] and str(STAGE / REGISTER) in r['command'])
    run([relocate(arg) for arg in compile_cmd], 'task_register')
    members = subprocess.check_output(['ar', 't', str(old_archive)], text=True).splitlines()
    if members.count('task_register.cc.o') != 1: raise ValueError('Original archive member binding ambiguous')
    archive = target / 'libmirage_runtime.a'; shutil.copyfile(old_archive, archive)
    run(['ar', 'r', str(archive), str(target / 'task_register.cc.o')], 'archive')
    run(['ranlib', str(archive)], 'ranlib')
    link_cmd = next(r['command'] for r in prior['commands'] if r['command'][0] == 'g++' and '-shared' in r['command'])
    run([relocate(arg) for arg in link_cmd], 'extension_link')
    extension = SOURCE / 'python/mirage/core.cpython-312-x86_64-linux-gnu.so'
    report.update(status='actual host registrar linked; graph/worker/GPU checks remain',
        archive_sha256=sha(archive), extension_sha256=sha(extension), precise_compiler_policy_plumbed=True,
        original_stage_modified=False, GPU_admission_allowed=False)
    write(target / 'receipt.json', report); write(PREP / 'runtime_v33_host_build.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=('prepare', 'build'))
    args = parser.parse_args()
    (prepare if args.mode == 'prepare' else build)()
