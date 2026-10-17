"""Rebuild only changed runtime codegen; reuse hash-verified stage3 objects."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
OLD = ART/'mpk_staging_v3'
NEW = ART/'mpk_staging_v4'
OUT = NEW/'host_build_v4'
PREP = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def limits():
    os.sched_setaffinity(0, {30})
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    prior = json.loads((OLD/'host_build_v3/receipt.json').read_text())
    OUT.mkdir(exist_ok=False)
    receipt = {'GPU_execution': False, 'commands': [], 'status': 'CPU build pending',
               'helper_sha256': sha(Path(__file__)), 'reused_object_sha256': {}}

    def run(cmd, label):
        start = time.monotonic()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=90,
                                preexec_fn=limits)
        (OUT/(label+'.stdout')).write_text(result.stdout)
        (OUT/(label+'.stderr')).write_text(result.stderr)
        receipt['commands'].append({'command': cmd, 'returncode': result.returncode,
                                    'wall_seconds': time.monotonic()-start})
        (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print(json.dumps({'step': label, 'returncode': result.returncode}), flush=True)
        assert result.returncode == 0, result.stderr[-4000:]

    compile_entry = next(e for e in prior['commands'] if '-c' in e['command'] and
                         e['command'][e['command'].index('-c')+1].endswith('/runtime.cc'))
    command = [s.replace(str(OLD/'source'), str(NEW/'source'))
               .replace(str(OLD/'host_build_v3'), str(OUT)) for s in compile_entry['command']]
    run(command, 'runtime')
    objects = []
    for p, expected in prior['input_object_sha256'].items():
        assert sha(Path(p)) == expected, p
        if p == str(OLD/'host_build_v3/runtime.cc.o'):
            objects.append(str(OUT/'runtime.cc.o'))
        else:
            objects.append(p)
            receipt['reused_object_sha256'][p] = expected
    for name in ('task_register.cc', 'graph.cc', 'view.cc'):
        assert sha(OLD/'source/src/kernel'/name) == sha(NEW/'source/src/kernel'/name)
    # Verify the staged header dependencies of the reused changed units.
    for name in ('task_register.cc', 'graph.cc', 'view.cc'):
        dep = OLD/'host_build_v3'/(name+'.o.d')
        for token in dep.read_text().replace('\\\n', ' ').split():
            p = Path(token)
            if p.is_file() and p.is_relative_to(OLD/'source'):
                assert sha(p) == sha(NEW/'source'/p.relative_to(OLD/'source')), str(p)
    archive = OUT/'libmirage_runtime.a'
    run(['ar', 'qc', str(archive)]+objects, 'archive')
    run(['ranlib', str(archive)], 'ranlib')
    link = prior['commands'][-1]['command']
    assert '-shared' in link
    link = [s.replace(str(OLD/'source'), str(NEW/'source'))
            .replace(str(OLD/'host_build_v3'), str(OUT)) for s in link]
    core = Path(link[link.index('-fopenmp')+1])
    assert sha(core) == prior['unchanged_Cython_object_sha256']
    run(link, 'extension_link')
    extension = NEW/'source/python/mirage/core.cpython-312-x86_64-linux-gnu.so'
    receipt.update(status='changed runtime codegen rebuilt; GPU untested',
                   changed_runtime_sha256=sha(NEW/'source/src/kernel/runtime.cc'),
                   extension_sha256=sha(extension), archive_sha256=sha(archive))
    for p in (OUT/'receipt.json', PREP/'mpk_cpu/staging_v4_host_build_v1.json'):
        p.write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
