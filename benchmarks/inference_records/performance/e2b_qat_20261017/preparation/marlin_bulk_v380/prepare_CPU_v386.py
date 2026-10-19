"""Provide an owned linker alias for the installed versioned CUDA runtime."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    old = json.loads((HERE / 'CPU_job_v384.json').read_text())
    plan = json.loads((HERE / 'build_plan_v384.json').read_text())
    failure = json.loads((HERE / 'failure_v384.json').read_text())
    assert failure['exit_code'] == 1 and failure['device_assembly_and_host_compile_passed']
    module = CODE / 'inference_adk_qat_marlin_bulk.py'
    snapshot = Path(failure['record']) / 'sources' / old['source_sha256'][str(module)]
    derived = snapshot.read_text().replace("    library = output / 'adapter.so'\n",
        "    library = output / 'adapter.so'\n    linker = output / 'runtime_link'\n    linker.mkdir()\n    (linker / 'libcudart.so').symlink_to(cuda / 'lib/libcudart.so.13')\n")
    derived = derived.replace("str(source), '-L' + str(cuda / 'lib'),", "str(source), '-L' + str(linker), '-L' + str(cuda / 'lib'),")
    assert derived == module.read_text()
    plan['work'] = plan['work'].replace('_v384', '_v386')
    added = (module, Path(__file__), HERE / 'failure_v384.json')
    plan['source_sha256'].update({str(p): sha(p) for p in added})
    assert all(sha(path) == digest for path, digest in plan['source_sha256'].items())
    path = HERE / 'build_plan_v386.json'
    write(path, plan)
    old.update(label=old['label'].replace('-v384', '-v386'),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(module), '--plan', str(path), '--output', '{output}'],
        decision=old['decision'] + ' Retry384 only supplies a private output-directory linker alias to existing libcudart.so.13. No runtime bytes, package or kernel changed; exact source derivation checked.')
    old['source_sha256'].update({str(p): sha(p) for p in (*added, path)})
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(old)
    write(HERE / 'CPU_job_v386.json', old)
    print(json.dumps(dict(prepared=True, source_pins=len(old['source_sha256']))))
