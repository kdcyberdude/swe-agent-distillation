"""Rebuild changed MPK host units, reusing pinned unchanged build objects."""
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import subprocess
import time

ORIGINAL = Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
STAGE = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source')
OUT = STAGE.parent / 'host_build_v3'
PREP = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def limits():
    os.sched_setaffinity(0, {30})
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    OUT.mkdir(exist_ok=False)
    includes = [STAGE / 'include', ORIGINAL / 'build',
        Path('/usr/local/cuda-13/targets/x86_64-linux/include'),
        Path('/usr/local/cuda-13/targets/x86_64-linux/include/cccl'),
        ORIGINAL / 'deps/cutlass/include', ORIGINAL / 'deps/cutlass/tools/util/include',
        ORIGINAL.parent / 'venv/lib/python3.12/site-packages/z3/include',
        ORIGINAL / 'build/abstract_subexpr/release',
        ORIGINAL / 'build/formal_verifier/release', ORIGINAL / 'deps/json/include']
    common = ['g++', '-std=c++17', '-DMIRAGE_BACKEND_USE_CUDA',
        '-DMIRAGE_FINGERPRINT_USE_CUDA', '-fopenmp', '-O2', '-Wall', '-fPIC', '-O3', '-DNDEBUG']
    common += [arg for path in includes for arg in ('-I', str(path))]
    changed = ['src/kernel/task_register.cc', 'src/kernel/graph.cc', 'src/kernel/runtime.cc', 'src/kernel/view.cc']
    commands, replacements = [], {}
    receipt = dict(status='running CPU host build', commands=commands,
        helper_sha256=sha(Path(__file__)), CUDA_visible_devices='', core=30,
        max_virtual_RAM_GiB=4, max_command_seconds=90, compiler_threads=1,
        changed_source_sha256={name: sha(STAGE / name) for name in changed})

    def run(command, name):
        started = time.monotonic()
        result = subprocess.run(command, capture_output=True, text=True,
            timeout=90, preexec_fn=limits, env=os.environ.copy())
        (OUT / (name + '.stdout')).write_text(result.stdout)
        (OUT / (name + '.stderr')).write_text(result.stderr)
        commands.append(dict(command=command, returncode=result.returncode,
            wall_seconds=time.monotonic()-started))
        (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(dict(step=name, returncode=result.returncode, wall_seconds=commands[-1]["wall_seconds"])), flush=True)
        assert result.returncode == 0, name

    for name in changed:
        output = OUT / (Path(name).name + '.o')
        run(common + ['-MMD', '-MF', str(output) + '.d', '-c', str(STAGE/name), '-o', str(output)], Path(name).stem)
        replacements['CMakeFiles/mirage_runtime.dir/' + name + '.o'] = output
    link = shlex.split((ORIGINAL / 'build/CMakeFiles/mirage_runtime.dir/link.txt').read_text().splitlines()[0])
    assert link[:3] == ['/usr/bin/ar', 'qc', 'libmirage_runtime.a']
    objects = [replacements.get(name, ORIGINAL / 'build' / name) for name in link[3:]]
    receipt['input_object_sha256'] = {str(p): sha(p) for p in objects}
    archive = OUT / 'libmirage_runtime.a'
    run(['ar', 'qc', str(archive)] + list(map(str, objects)), 'archive')
    run(['ranlib', str(archive)], 'ranlib')
    for lib in ('abstract_subexpr', 'formal_verifier'):
        source = ORIGINAL / 'build' / lib / 'release' / ('lib' + lib + '.so')
        target = STAGE / 'python/mirage/lib' / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(source) == sha(target)
    core = ORIGINAL / 'build/temp.linux-x86_64-cpython-312/python/mirage/_cython/core.o'
    for name in ('core.pyx', 'CCore.pxd'):
        assert sha(ORIGINAL/'python/mirage/_cython'/name) == sha(STAGE/'python/mirage/_cython'/name)
    receipt['unchanged_Cython_object_sha256'] = sha(core)
    extension = STAGE / 'python/mirage/core.cpython-312-x86_64-linux-gnu.so'
    z3lib = ORIGINAL.parent / 'venv/lib/python3.12/site-packages/z3/lib'
    command = ['g++', '-shared', '-fopenmp', str(core), str(archive), '-L'+str(z3lib),
        '-L'+str(STAGE/'python/mirage/lib'), '-L/usr/local/cuda-13/lib64',
        '-L/usr/local/cuda-13/lib64/stubs', '-lz3', '-lcudart', '-lcuda',
        '-labstract_subexpr', '-lformal_verifier', '-lrt',
        '-Wl,-rpath,$ORIGIN/lib', '-Wl,-rpath,'+str(z3lib), '-o', str(extension)]
    run(command, 'extension_link')
    receipt.update(status='host registrar linked; metadata generation/runtime not yet tested',
        extension_sha256=sha(extension), archive_sha256=sha(archive), GPU_execution=False)
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    (PREP / 'mpk_cpu/staging_v3_host_build_v1.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
